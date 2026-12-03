"""Tests for the compact chunk caches, on-the-fly padding, cache names,
parallel extraction and the split-identity check."""
import importlib.util
import os
import re
import sys

import pytest

torch_available = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not torch_available, reason="torch not installed")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class FakeTokenizer:
    """Deterministic stand-in tokenizer: one id per word."""
    unk_token_id = 100

    def __call__(self, text, max_length=None, padding=None, truncation=None,
                 return_tensors=None):
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        ids_rows, attn_rows = [], []
        for t in texts:
            words = t.split()[:max_length]
            ids = [101] + [2000 + (len(w) % 500) for w in words] + [102]
            ids = ids[:max_length]
            attn = [1] * len(ids)
            while max_length is not None and len(ids) < max_length:
                ids.append(0)
                attn.append(0)
            ids_rows.append(ids)
            attn_rows.append(attn)
        if return_tensors == "pt":
            import torch
            return {"input_ids": torch.tensor(ids_rows),
                    "attention_mask": torch.tensor(attn_rows)}
        if single:
            return {"input_ids": ids_rows[0], "attention_mask": attn_rows[0]}
        return {"input_ids": ids_rows, "attention_mask": attn_rows}


class Cfg:
    def __init__(self, max_chunks, max_length=16):
        self.max_chunks = max_chunks
        self.max_length = max_length


def _old_tokenize(text, tokenizer, config):
    """The old padded tokenize: one tokenizer call per chunk, zero rows up
    to max_chunks."""
    import torch
    from preprocessing.preprocessing import smart_split_chunks
    chunks = smart_split_chunks(text, config.max_chunks)
    ids_list, attn_list = [], []
    for chunk in chunks[:config.max_chunks]:
        enc = tokenizer(chunk, max_length=config.max_length,
                        padding="max_length", truncation=True,
                        return_tensors="pt")
        ids_list.append(enc["input_ids"].squeeze(0))
        attn_list.append(enc["attention_mask"].squeeze(0))
    num_chunks = len(ids_list)
    while len(ids_list) < config.max_chunks:
        ids_list.append(torch.zeros(config.max_length, dtype=torch.long))
        attn_list.append(torch.zeros(config.max_length, dtype=torch.long))
    chunk_mask = torch.zeros(config.max_chunks)
    chunk_mask[:num_chunks] = 1
    return torch.stack(ids_list), torch.stack(attn_list), chunk_mask


def _old_process(text, tokenizer, config):
    """The old process_document: padded masked + unmasked samples."""
    import torch
    from preprocessing.citations import normalize
    from preprocessing.labeler import label_document, mask_document
    vec, _ = label_document(text)
    labels = torch.tensor(vec, dtype=torch.float32)
    ids, attn, cmask = _old_tokenize(mask_document(text), tokenizer, config)
    ids_u, attn_u, cmask_u = _old_tokenize(normalize(text), tokenizer, config)
    return ({"input_ids": ids, "attention_mask": attn, "chunk_mask": cmask, "labels": labels},
            {"input_ids": ids_u, "attention_mask": attn_u, "chunk_mask": cmask_u,
             "labels": labels.clone()})


STATUTES = ["the income tax act, 1961 applies to this assessment",
            "section 302 ipc was invoked against the accused",
            "the arms act, 1959 and section 302 ipc were invoked"]


def _doc(k, n_words):
    """A labelled synthetic judgment of exactly n_words words; the first
    words differ per document."""
    prefix = STATUTES[k % len(STATUTES)]
    n_fill = n_words - len(prefix.split())
    filler = " ".join("w" * ((i * 7 + k) % 9 + 1) + str(i) for i in range(n_fill))
    return f"{prefix} {filler}"


def _corpus(n_docs=12):
    """Documents spanning 1, 3, 6 and 12 overlapping windows."""
    sizes = [300, 900, 2000, 4000]
    return [_doc(k, sizes[k % len(sizes)]) for k in range(n_docs)]


# compact _tokenize

def test_compact_tokenize_stores_only_real_chunks():
    import torch
    from dataset.build_cache_pdf import _tokenize
    from preprocessing.preprocessing import smart_split_chunks
    cfg = Cfg(max_chunks=8)
    text = _doc(0, 2000)                       # 6 overlapping windows < cap 8
    ids, attn, n = _tokenize(text, FakeTokenizer(), cfg)
    assert n == len(smart_split_chunks(text, cfg.max_chunks)) == 6
    assert ids.dtype == torch.int32 and attn.dtype == torch.uint8
    assert ids.shape == (n, cfg.max_length) and attn.shape == (n, cfg.max_length)
    assert bool((attn.sum(dim=1) > 0).all()), "a padding row leaked into the cache"


def test_compact_tokenize_caps_long_documents():
    from dataset.build_cache_pdf import _tokenize
    cfg = Cfg(max_chunks=8)
    ids, attn, n = _tokenize(_doc(1, 4000), FakeTokenizer(), cfg)   # 12 windows, capped at 8
    assert n == 8 and ids.shape == (8, cfg.max_length)


def test_process_document_yields_compact_samples_with_num_chunks():
    import torch
    from dataset.build_cache_pdf import process_document
    out = process_document(_doc(0, 900), FakeTokenizer(), Cfg(8), want_unmasked=True)
    for regime in ("masked", "unmasked"):
        s = out[regime]
        assert set(s) == {"input_ids", "attention_mask", "num_chunks", "labels"}
        assert s["num_chunks"] == 3
        assert s["input_ids"].dtype == torch.int32
        assert s["labels"].dtype == torch.float32
    assert torch.equal(out["masked"]["labels"], out["unmasked"]["labels"])


# padding on the fly

@pytest.mark.parametrize("n_words, n_chunks", [(900, 3), (2000, 6), (3200, 8), (4000, 8)])
def test_dataset_pads_a_compact_sample_to_the_old_padded_tensors(n_words, n_chunks):
    import torch
    from dataset.build_cache_pdf import LabelledDataset, process_document
    cfg, tok = Cfg(max_chunks=8), FakeTokenizer()
    text = _doc(2, n_words)
    new = process_document(text, tok, cfg, want_unmasked=True)
    old_m, old_u = _old_process(text, tok, cfg)
    ds = LabelledDataset([new["masked"]], pad_to=cfg.max_chunks, max_length=cfg.max_length)
    ds_u = LabelledDataset([new["unmasked"]], pad_to=cfg.max_chunks, max_length=cfg.max_length)
    assert ds.pad_to == 8 and ds.max_length == 16
    for served, old in ((ds[0], old_m), (ds_u[0], old_u)):
        assert set(served) == {"input_ids", "attention_mask", "chunk_mask", "labels"}
        for key in old:
            assert served[key].dtype == old[key].dtype, key
            assert served[key].shape == old[key].shape, key
            assert torch.equal(served[key], old[key]), key
        assert int(served["chunk_mask"].sum()) == n_chunks


def test_dataset_pads_an_empty_compact_sample_safely():
    import torch
    from dataset.build_cache_pdf import LabelledDataset
    empty = {"input_ids": torch.zeros((0, 16), dtype=torch.int32),
             "attention_mask": torch.zeros((0, 16), dtype=torch.uint8),
             "num_chunks": 0, "labels": torch.zeros(10)}
    s = LabelledDataset([empty], pad_to=4, max_length=16)[0]
    assert s["input_ids"].shape == (4, 16) and s["input_ids"].dtype == torch.int64
    assert s["attention_mask"].shape == (4, 16) and s["attention_mask"].dtype == torch.int64
    assert s["chunk_mask"].shape == (4,) and float(s["chunk_mask"].sum()) == 0.0


def test_dataset_refuses_more_real_chunks_than_the_pad_width():
    from dataset.build_cache_pdf import LabelledDataset, process_document
    new = process_document(_doc(2, 4000), FakeTokenizer(), Cfg(8))     # 8 real chunks
    ds = LabelledDataset([new["masked"]], pad_to=4, max_length=16)
    with pytest.raises(ValueError):
        ds[0]


# backward compatibility

def test_old_style_padded_sample_passes_through_unchanged():
    from dataset.build_cache_pdf import LabelledDataset
    old_m, _ = _old_process(_doc(3, 900), FakeTokenizer(), Cfg(4))
    ds = LabelledDataset([old_m])                      # an old cache: no pad_to
    assert ds[0] is old_m
    ds2 = LabelledDataset([old_m], pad_to=8, max_length=16)
    assert ds2[0] is old_m                             # padded input is never re-padded


def test_dataset_unpickled_without_the_new_attributes_still_works():
    """An old pickle has no pad_to / max_length and must still load."""
    import torch
    from dataset.build_cache_pdf import LabelledDataset, process_document
    from utils.config import Config
    old_m, _ = _old_process(_doc(3, 900), FakeTokenizer(), Cfg(4))
    ds = LabelledDataset([old_m], pad_to=8, max_length=16)
    del ds.__dict__["pad_to"]
    del ds.__dict__["max_length"]
    assert "pad_to" not in ds.__dict__
    assert ds[0] is old_m
    compact = process_document(_doc(3, 900), FakeTokenizer(), Cfg(8))["masked"]
    ds_c = LabelledDataset([compact], pad_to=8, max_length=16)
    del ds_c.__dict__["pad_to"]
    del ds_c.__dict__["max_length"]
    s = ds_c[0]
    assert s["input_ids"].shape == (Config.max_chunks, 16)
    assert s["input_ids"].dtype == torch.int64
    assert int(s["chunk_mask"].sum()) == 3


def test_compact_dataset_survives_a_pickle_round_trip(tmp_path):
    import torch
    from dataset.build_cache_pdf import LabelledDataset, process_document
    compact = process_document(_doc(4, 900), FakeTokenizer(), Cfg(8))["masked"]
    ds = LabelledDataset([compact], pad_to=8, max_length=16)
    p = tmp_path / "ds.pt"
    torch.save({"splits": {"sc_train": ds}}, p)
    back = torch.load(p, weights_only=False)["splits"]["sc_train"]
    assert back.pad_to == 8 and back.max_length == 16
    assert torch.equal(back[0]["input_ids"], ds[0]["input_ids"])
    assert back.data[0]["input_ids"].dtype == torch.int32     # stored compact


# MixedRegimeDataset

def test_mixed_regime_over_compact_datasets_yields_padded_batches():
    import torch
    from dataset.build_cache_pdf import LabelledDataset, tokenize_split
    from dataset.dataset import MixedRegimeDataset, make_dataloader
    cfg = Cfg(max_chunks=8)
    items = [(f"doc{k}.pdf", t, None) for k, t in enumerate(_corpus(6))]
    masked, unmasked = tokenize_split(items, FakeTokenizer(), cfg, True, "t")
    assert isinstance(masked, LabelledDataset) and masked.pad_to == 8
    mixed = MixedRegimeDataset(masked, unmasked, 0.5)
    for i in range(len(mixed)):
        s = mixed[i]
        assert s["input_ids"].shape == (8, 16) and s["input_ids"].dtype == torch.int64
        assert s["attention_mask"].shape == (8, 16) and s["attention_mask"].dtype == torch.int64
        assert s["chunk_mask"].shape == (8,) and s["chunk_mask"].dtype == torch.float32
    batch = next(iter(make_dataloader(mixed, 4, shuffle=False)))
    assert batch["input_ids"].shape == (4, 8, 16)
    assert batch["attention_mask"].shape == (4, 8, 16)
    assert batch["chunk_mask"].shape == (4, 8)
    assert batch["labels"].shape == (4, 10)


# cache names

def test_cache_names_follow_max_chunks_in_the_builder():
    from dataset.build_cache_pdf import CACHE_VERSION, cache_filenames
    assert CACHE_VERSION == 3
    assert cache_filenames(24) == ("o2_sc_cache_v3.pt", "o2_delhi_cache_v3.pt")
    assert cache_filenames(48) == ("o2_sc_cache_v3_c48.pt", "o2_delhi_cache_v3_c48.pt")
    assert cache_filenames(8) == ("o2_sc_cache_v3_c8.pt", "o2_delhi_cache_v3_c8.pt")


def test_main_cache_defaults_follow_this_folders_config(monkeypatch):
    import main as o2main
    from utils.config import Config
    assert o2main.default_cache_names(24) == ("o2_sc_cache_v3.pt", "o2_delhi_cache_v3.pt")
    assert o2main.default_cache_names(48) == ("o2_sc_cache_v3_c48.pt", "o2_delhi_cache_v3_c48.pt")
    monkeypatch.setattr(sys, "argv", ["main.py"])
    args = o2main.parse_args()
    assert Config.max_chunks == 48
    assert args.sc_cache == "o2_sc_cache_v3_c48.pt"
    assert args.delhi_cache == "o2_delhi_cache_v3_c48.pt"
    assert args.workers is None                        # builder default unless given


# synthetic PDF tree

PDF_DOCS = {
    # path under root -> lines
    "2019/01/a.pdf": ["The Income Tax Act, 1961 governs this assessment.",
                      "The assessee appealed the order of the tribunal."],
    "2019/01/b.pdf": ["Section 302 IPC was invoked against the accused.",
                      "The trial court convicted him after hearing the witnesses."],
    "2019/02/c.pdf": ["hi"],                                        # too short
    "2020/03/d.pdf": ["The Arms Act, 1959 and Section 302 IPC were invoked.",
                      "The High Court affirmed the conviction and the sentence."],
    "2020/03/e.pdf": ["A plain narrative mentioning no statute whatsoever at all.",
                      "Nothing in this document names any act or section."],
    "2021/04/f.pdf": ["The Income Tax Act, 1961 applies to this assessment year.",
                      "The revenue's appeal raises a substantial question of law."],
}


PDF_WORDS_PER_LINE = 8
PDF_LINES_PER_PAGE = 60


def _make_pdf_tree(root, docs=PDF_DOCS):
    """Write every document as a multi-page PDF and check that extraction
    returns exactly its words (a single long line would be clipped)."""
    fitz = pytest.importorskip("fitz")
    from preprocessing.preprocessing import extract_text_from_pdf
    for rel, lines in docs.items():
        p = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        words = " ".join(lines).split()
        rows = [" ".join(words[i:i + PDF_WORDS_PER_LINE])
                for i in range(0, len(words), PDF_WORDS_PER_LINE)]
        doc = fitz.open()
        for start in range(0, max(len(rows), 1), PDF_LINES_PER_PAGE):
            page = doc.new_page()
            y = 36
            for row in rows[start:start + PDF_LINES_PER_PAGE]:
                page.insert_text((36, y), row, fontsize=8)
                y += 11
        doc.save(p)
        doc.close()
        got = extract_text_from_pdf(p).split()
        assert got == words, (f"{rel}: PDF extraction returned {len(got)} of "
                              f"{len(words)} words -- the synthetic PDF is clipped")
    return root


def _controller(seed=101):
    from preprocessing.preprocessing import DataController
    return DataController(max_files=None, train_frac=0.8, val_frac=0.1,
                          test_frac=0.1, seed=seed)


# parallel extraction

def test_parallel_extraction_matches_the_sequential_loop(tmp_path):
    from dataset.build_cache_pdf import extract_corpus
    root = _make_pdf_tree(str(tmp_path / "pdfs"))
    seq = extract_corpus(root, _controller(), Cfg(8), None, "seq", workers=1)
    par = extract_corpus(root, _controller(), Cfg(8), None, "par", workers=2)
    assert len(seq) == 4                                 # c too short, e no label
    assert [p for p, _, _ in seq] == [p for p, _, _ in par]
    assert [t for _, t, _ in seq] == [t for _, t, _ in par]
    assert [v for _, _, v in seq] == [v for _, _, v in par]
    assert all(any(v) for _, _, v in par)


def _many_docs(n=26):
    """n labelled PDFs of pairwise-unequal length."""
    return {f"20{10 + k % 5:02d}/{1 + k % 4:02d}/many{k:02d}.pdf": [_doc(k, 60 + (k * 353) % 1400)]
            for k in range(n)}


def test_parallel_extraction_preserves_the_discovery_order(tmp_path, monkeypatch):
    """Workers finish out of order; the kept list must still be in
    discovery order."""
    import multiprocessing.pool
    from dataset import build_cache_pdf
    from dataset.build_cache_pdf import extract_corpus

    def _never(self, *a, **k):
        raise AssertionError("extract_corpus used imap_unordered: the kept order "
                             "would depend on timing")
    monkeypatch.setattr(multiprocessing.pool.Pool, "imap_unordered", _never)
    monkeypatch.setattr(build_cache_pdf, "POOL_CHUNKSIZE", 1)
    root = _make_pdf_tree(str(tmp_path / "pdfs"), _many_docs())
    seq = extract_corpus(root, _controller(), Cfg(8), None, "seq", workers=1)
    par = extract_corpus(root, _controller(), Cfg(8), None, "par", workers=2)
    assert len(seq) == 26
    assert len({len(t.split()) for _, t, _ in seq}) == 26        # all sizes differ
    assert [p for p, _, _ in seq] == [p for p, _, _ in par]
    assert [t for _, t, _ in seq] == [t for _, t, _ in par]
    assert [v for _, _, v in seq] == [v for _, _, v in par]


def test_extraction_worker_is_a_module_level_function():
    """A Pool pickles the worker by reference, so it must be module-level."""
    import pickle
    from dataset import build_cache_pdf
    fn = build_cache_pdf.extract_one
    assert fn.__module__ == "build_cache_pdf" and fn.__qualname__ == "extract_one"
    assert pickle.loads(pickle.dumps(fn)) is fn


def test_default_workers_is_bounded_by_32_and_the_cpu_count():
    from dataset.build_cache_pdf import default_workers
    assert 1 <= default_workers() <= min(32, os.cpu_count() or 1)


# batched tokenization

def test_batched_tokenization_equals_per_chunk_tokenization():
    import torch
    from dataset.build_cache_pdf import _tokenize
    cfg, tok = Cfg(max_chunks=8), FakeTokenizer()
    for text in _corpus(4):
        ids, attn, n = _tokenize(text, tok, cfg)
        old_ids, old_attn, old_cmask = _old_tokenize(text, tok, cfg)
        assert n == int(old_cmask.sum())
        assert torch.equal(ids.to(torch.int64), old_ids[:n])
        assert torch.equal(attn.to(torch.int64), old_attn[:n])


# end to end: builder main()

def _run_builder(tmp_path, monkeypatch, max_chunks, sc_root, delhi_root=None, workers=1):
    """Run build_cache_pdf.main() on the synthetic tree with the fake
    tokenizer and a small Config."""
    from dataset import build_cache_pdf
    import transformers

    class SmallConfig(build_cache_pdf.Config):
        pass
    SmallConfig.max_chunks = max_chunks
    SmallConfig.max_length = 16
    monkeypatch.setattr(build_cache_pdf, "Config", SmallConfig)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        staticmethod(lambda *a, **k: FakeTokenizer()))
    out = str(tmp_path / f"out_c{max_chunks}")
    os.makedirs(out, exist_ok=True)
    argv = ["build_cache_pdf.py", "--sc-path", sc_root, "--seed", "101",
            "--out", out, "--workers", str(workers)]
    if delhi_root:
        argv += ["--delhi-path", delhi_root]
    monkeypatch.setattr(sys, "argv", argv)
    build_cache_pdf.main()
    return out


LONG_SIZES = [300, 900, 2000, 4000]           # short through capped document lengths
STORED_AT = {8: [1, 3, 6, 8],                  # overlapping windows; long documents are capped
             4: [1, 3, 4, 4]}                  # at cap 4: first 2 + last 5, cut to 4


def _long_docs():
    """12 multi-page PDFs from short to capped lengths."""
    return {f"2020/{1 + k % 3:02d}/doc{k}.pdf": [_doc(k, n)]
            for k, n in enumerate(LONG_SIZES * 3)}


def test_builder_writes_compact_c_suffixed_caches(tmp_path, monkeypatch):
    import torch
    from dataset import build_cache_pdf
    docs = _long_docs()
    sc_root = _make_pdf_tree(str(tmp_path / "sc"), docs)
    delhi_root = _make_pdf_tree(str(tmp_path / "delhi"), docs)
    out = _run_builder(tmp_path, monkeypatch, 8, sc_root, delhi_root, workers=2)
    assert sorted(os.listdir(out)) == ["o2_delhi_cache_v3_c8.pt", "o2_sc_cache_v3_c8.pt"]
    blob = torch.load(os.path.join(out, "o2_sc_cache_v3_c8.pt"), weights_only=False)
    assert set(blob["splits"]) == {"sc_train", "sc_val", "sc_test"}
    assert set(blob["unmasked"]) == {"sc_train", "sc_val", "sc_test"}
    total = sum(len(d) for d in blob["splits"].values())
    assert total == 12
    for name, ds in blob["splits"].items():
        assert isinstance(ds, build_cache_pdf.LabelledDataset)
        assert ds.pad_to == 8 and ds.max_length == 16
        for raw in ds.data:
            assert raw["input_ids"].dtype == torch.int32
            assert raw["attention_mask"].dtype == torch.uint8
            assert raw["input_ids"].shape[0] == raw["num_chunks"] <= 8
        served = ds[0]
        assert served["input_ids"].shape == (8, 16) and served["input_ids"].dtype == torch.int64
    # every size class is stored at its expected chunk count, in both regimes
    for key in ("splits", "unmasked"):
        counts = sorted(raw["num_chunks"] for ds in blob[key].values() for raw in ds.data)
        assert counts == sorted(STORED_AT[8] * 3), key
    delhi = torch.load(os.path.join(out, "o2_delhi_cache_v3_c8.pt"), weights_only=False)
    assert len(delhi["splits"]["delhi"]) == 12 and delhi["splits"]["delhi"].pad_to == 8
    for key in ("splits", "unmasked"):
        counts = sorted(raw["num_chunks"] for raw in delhi[key]["delhi"].data)
        assert counts == sorted(STORED_AT[8] * 3), key


# split-identity check


SUMMARY_RE = re.compile(
    r"^\s+(?P<split>\w+)\s+(?P<regime>masked|unmasked)\s+docs\s+(?P<docs>[\d,]+)\s+"
    r"below old cap\s+(?P<below>[\d,]+) \(equal (?P<equal>[\d,]+), grew (?P<below_grew>[\d,]+)\)\s+"
    r"at old cap (?P<cap>\d+):\s+(?P<at_cap>[\d,]+) \(grew (?P<grew>[\d,]+), max new (?P<max_new>\d+)\)\s+"
    r"real chunks (?P<old>[\d,]+) -> (?P<new>[\d,]+)")


# the two count rules, each failing alone


# Config invariant

def test_config_keeps_the_optimizer_step_schedule_at_effective_batch_28():
    """Batch 14 x accumulation 2 keeps the effective batch size at 28."""
    from utils.config import Config
    assert Config.max_chunks == 48
    assert Config.batch_size == 14
    assert Config.gradient_accumulation_steps == 2
    assert Config.batch_size * Config.gradient_accumulation_steps == 28
    assert Config.max_length == 512


def test_smoke_stage_still_overrides_max_chunks_to_four():
    import inspect
    import main as o2main
    src = inspect.getsource(o2main.stage_smoke)
    assert "config.max_chunks = 4" in src
