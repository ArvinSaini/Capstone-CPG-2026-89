"""Tests for build_cache_pdf.process_document: the per-document filters and
tokenization, without reading any PDF."""
import importlib.util

import pytest

torch_available = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not torch_available, reason="torch not installed")


class FakeTokenizer:
    """Fake tokenizer: one id per word. Accepts a string or a list of chunks."""
    unk_token_id = 100

    def __call__(self, text, max_length=None, padding=None, truncation=None,
                 return_tensors=None):
        import torch
        texts = [text] if isinstance(text, str) else list(text)
        rows_ids, rows_attn = [], []
        for t in texts:
            words = t.split()[:max_length]
            ids = [101] + [2000 + (len(w) % 500) for w in words] + [102]
            ids = ids[:max_length]
            attn = [1] * len(ids)
            while len(ids) < max_length:
                ids.append(0)
                attn.append(0)
            rows_ids.append(ids)
            rows_attn.append(attn)
        return {"input_ids": torch.tensor(rows_ids),
                "attention_mask": torch.tensor(rows_attn)}


class Cfg:
    max_chunks = 3
    max_length = 16


def process(text, want_unmasked=False):
    from dataset.build_cache_pdf import process_document
    return process_document(text, FakeTokenizer(), Cfg(), want_unmasked)


def served(sample):
    """The compact sample padded by LabelledDataset, as the models see it."""
    from dataset.build_cache_pdf import LabelledDataset
    return LabelledDataset([sample], pad_to=Cfg.max_chunks, max_length=Cfg.max_length)[0]


# filters

def test_document_without_a_verdict_is_KEPT():
    """No verdict, but a clear area of law."""
    text = ("this interim order concerns the income tax act, 1961 and the "
            "assessment year in question. no final order is passed today.")
    out = process(text)
    assert out is not None
    from preprocessing.taxonomy import AREAS
    assert out["labels"][AREAS.index("tax")] == 1


def test_document_without_any_area_is_dropped():
    out = process("a plain narrative mentioning no statute whatsoever at all")
    assert out is None


def test_empty_document_is_dropped():
    assert process("") is None


# outputs

def test_masked_sample_has_the_objective_one_shape():
    """The dataset pads the compact sample to [max_chunks, max_length]."""
    out = process("the income tax act, 1961 governs this assessment entirely")
    s = served(out["masked"])
    assert set(s) == {"input_ids", "attention_mask", "chunk_mask", "labels"}
    assert s["input_ids"].shape == (Cfg.max_chunks, Cfg.max_length)
    assert s["attention_mask"].shape == (Cfg.max_chunks, Cfg.max_length)
    assert s["chunk_mask"].shape == (Cfg.max_chunks,)
    assert s["labels"].shape == (10,)
    assert s["labels"].dtype.is_floating_point


def test_unmasked_is_only_built_when_asked():
    text = "the income tax act, 1961 governs this assessment entirely"
    assert process(text, want_unmasked=False)["unmasked"] is None
    assert process(text, want_unmasked=True)["unmasked"] is not None


def test_masked_and_unmasked_share_identical_labels():
    import torch
    out = process("section 302 ipc and the arms act, 1959 were invoked here",
                  want_unmasked=True)
    assert torch.equal(out["masked"]["labels"], out["unmasked"]["labels"])


def test_masked_and_unmasked_token_ids_differ():
    """If they were identical the masking would not have happened."""
    import torch
    out = process("the income tax act, 1961 governs this assessment entirely",
                  want_unmasked=True)
    assert not torch.equal(out["masked"]["input_ids"],
                           out["unmasked"]["input_ids"])


def test_unmasked_tokenization_is_normalization_invariant():
    """The unmasked branch tokenizes normalize(text), like the masked branch,
    so the two differ only by citation visibility."""
    import torch
    from preprocessing.citations import normalize
    messy = ("The  Income Tax Act , 1961 governs THIS assessment entirely "
             "and the appeal raises a substantial question of law")
    out_messy = process(messy, want_unmasked=True)
    out_clean = process(normalize(messy), want_unmasked=True)
    assert torch.equal(out_messy["unmasked"]["input_ids"],
                       out_clean["unmasked"]["input_ids"])


def test_chunk_mask_marks_real_chunks_only():
    out = process("the income tax act, 1961 applies")     # one short chunk
    assert out["masked"]["num_chunks"] == 1
    s = served(out["masked"])
    assert s["chunk_mask"][0] == 1
    assert s["chunk_mask"][1] == 0
