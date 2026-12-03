#!/usr/bin/env python
"""Build the Objective 2 dataset straight from the PDFs, without Objective 1's
verdict filter (a judgment with no clear verdict still has an area of law).

Each document is labelled from the raw text, then tokenized in masked form
(citations removed) and, where needed, in unmasked form. Only the real chunks
are stored; LabelledDataset pads them when they are read.

Usage:

    python dataset/build_cache_pdf.py --sc-path <supreme-court-pdf-dir> \
                              --delhi-path <delhi-high-court-pdf-dir> \
                              --seed 101 --workers 32
"""
import argparse
import functools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.citations import normalize  # noqa: E402
from utils.config import Config  # noqa: E402
from preprocessing.labeler import label_document, mask_document  # noqa: E402
from preprocessing.taxonomy import AREAS  # noqa: E402

CACHE_VERSION = 3      # v3: masked and unmasked text are both normalized
DEFAULT_MAX_CHUNKS = 24    # cap of the unsuffixed caches
TOKENIZER = "law-ai/InLegalBERT"
POOL_CHUNKSIZE = 16        # PDFs per worker task


def cache_filenames(max_chunks, version=CACHE_VERSION):
    """(sc, delhi) cache file names; caps other than 24 get a `_c{max_chunks}` suffix."""
    suffix = "" if max_chunks == DEFAULT_MAX_CHUNKS else f"_c{max_chunks}"
    return (f"o2_sc_cache_v{version}{suffix}.pt",
            f"o2_delhi_cache_v{version}{suffix}.pt")


def _tokenize(text, tokenizer, config):
    """Chunk the text and tokenize all chunks in one call.

    Returns input_ids int32 [n_real, max_length], attention_mask uint8
    [n_real, max_length] and n_real (no padding rows)."""
    import torch
    from preprocessing.preprocessing import smart_split_chunks

    chunks = smart_split_chunks(text, config.max_chunks)[:config.max_chunks]
    if not chunks:
        return (torch.zeros((0, config.max_length), dtype=torch.int32),
                torch.zeros((0, config.max_length), dtype=torch.uint8), 0)
    enc = tokenizer(chunks, max_length=config.max_length,
                    padding="max_length", truncation=True,
                    return_tensors="pt")
    ids = enc["input_ids"].to(torch.int32).contiguous()
    attn = enc["attention_mask"].to(torch.uint8).contiguous()
    return ids, attn, int(ids.shape[0])


def process_document(text, tokenizer, config, want_unmasked=False):
    """Return {"masked", "unmasked", "labels"} or None if the document is
    unusable. No verdict is required."""
    import torch

    if not text or not text.strip():
        return None
    vec, _ = label_document(text)
    if not any(vec):
        return None
    labels = torch.tensor(vec, dtype=torch.float32)

    ids, attn, n = _tokenize(mask_document(text), tokenizer, config)
    masked = {"input_ids": ids, "attention_mask": attn,
              "num_chunks": n, "labels": labels}

    unmasked = None
    if want_unmasked:
        # normalize like mask_document does, so the two versions differ
        # only by the citations
        ids_u, attn_u, n_u = _tokenize(normalize(text), tokenizer, config)
        unmasked = {"input_ids": ids_u, "attention_mask": attn_u,
                    "num_chunks": n_u, "labels": labels.clone()}
    return {"masked": masked, "unmasked": unmasked, "labels": vec}


def is_compact(sample):
    """Compact samples have no chunk_mask; padded samples do."""
    return "chunk_mask" not in sample


def pad_sample(sample, pad_to):
    """Expand a compact sample to the padded layout the models expect:
    input_ids / attention_mask int64 [pad_to, max_length] and chunk_mask
    float32 [pad_to] with 1 for real chunks."""
    import torch

    ids_c, attn_c = sample["input_ids"], sample["attention_mask"]
    n = int(sample.get("num_chunks", ids_c.shape[0]))
    if n > pad_to:
        raise ValueError(
            f"compact sample holds {n} real chunks but the dataset pads to "
            f"{pad_to}: a cache built at a wider cap cannot be served under a "
            f"narrower Config.max_chunks")
    width = ids_c.shape[1]
    ids = torch.zeros((pad_to, width), dtype=torch.int64)
    attn = torch.zeros((pad_to, width), dtype=torch.int64)
    if n:
        ids[:n] = ids_c[:n]
        attn[:n] = attn_c[:n]
    chunk_mask = torch.zeros(pad_to, dtype=torch.float32)
    chunk_mask[:n] = 1
    return {"input_ids": ids, "attention_mask": attn,
            "chunk_mask": chunk_mask, "labels": sample["labels"]}


class LabelledDataset:
    """Plain in-memory dataset.

    Padded samples are returned as-is; compact samples are padded to
    `pad_to` rows when read."""

    def __init__(self, samples, pad_to=None, max_length=None):
        self.data = samples
        self.pad_to = pad_to
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        sample = self.data[i]
        if not is_compact(sample):
            return sample
        pad_to = getattr(self, "pad_to", None) or Config.max_chunks
        return pad_sample(sample, pad_to)


def extract_one(path, min_text_length=50):
    """One PDF -> ("kept", path, text, vec) or ("short" | "nolabel", path,
    None, None). Kept at module level so a process pool can pickle it."""
    from preprocessing.preprocessing import extract_text_from_pdf

    text = extract_text_from_pdf(path)
    if len(text) < min_text_length:
        return "short", path, None, None
    vec, _ = label_document(text)
    if not any(vec):
        return "nolabel", path, None, None
    return "kept", path, text, vec


def default_workers():
    return max(1, min(32, os.cpu_count() or 1))


def extract_corpus(root, controller, config, tokenizer, label, workers=1):
    """Walk the PDF tree and return the kept (path, text, vec) list in
    discovery order. workers > 1 uses a process pool (imap keeps the order)."""
    from tqdm import tqdm

    paths = controller.discover_pdfs(root)
    work = functools.partial(extract_one, min_text_length=controller.min_text_length)
    kept, counts = [], {"short": 0, "nolabel": 0}

    def _sink(outcomes):
        for status, path, text, vec in tqdm(outcomes, total=len(paths),
                                            desc=f"  {label}", ncols=100):
            if status == "kept":
                kept.append((path, text, vec))
            else:
                counts[status] += 1

    if workers and workers > 1 and paths:
        import multiprocessing
        n_proc = min(workers, len(paths))
        with multiprocessing.get_context("spawn").Pool(n_proc) as pool:
            _sink(pool.imap(work, paths, chunksize=POOL_CHUNKSIZE))
    else:
        n_proc = 1
        _sink(map(work, paths))
    print(f"    PDFs: {len(paths):,}   too short: {counts['short']:,}   "
          f"no area label: {counts['nolabel']:,}   KEPT: {len(kept):,}   "
          f"(workers: {n_proc})")
    return kept


def tokenize_split(items, tokenizer, config, want_unmasked, label):
    from tqdm import tqdm
    masked, unmasked = [], []
    for _, text, _ in tqdm(items, desc=f"  tokenizing {label}", ncols=100):
        out = process_document(text, tokenizer, config, want_unmasked)
        if out is None:
            continue
        masked.append(out["masked"])
        if want_unmasked:
            unmasked.append(out["unmasked"])
    make = functools.partial(LabelledDataset, pad_to=config.max_chunks,
                             max_length=config.max_length)
    return make(masked), (make(unmasked) if want_unmasked else None)


def report_distribution(name, items):
    from collections import Counter
    c = Counter()
    per_doc = Counter()
    for _, _, vec in items:
        tags = [a for a, v in zip(AREAS, vec) if v]
        c.update(tags)
        per_doc[len(tags)] += 1
    n = max(len(items), 1)
    print(f"\n  {name} label distribution ({len(items):,} documents)")
    for area in sorted(AREAS, key=lambda a: -c[a]):
        print(f"    {area:<16} {c[area]:>7,}  {100.0 * c[area] / n:>6.2f}%")
    mean = sum(k * v for k, v in per_doc.items()) / n
    print(f"    mean labels per document: {mean:.2f}")


def _describe(path, datasets):
    """One line per saved cache: documents, real chunks and file size."""
    n_docs = sum(len(d) for d in datasets)
    n_chunks = sum(int(s.get("num_chunks", 0)) for d in datasets for s in d.data)
    size = os.path.getsize(path) / 1e9
    print(f"  saved {path}  ({n_docs:,} samples, {n_chunks:,} real chunks, "
          f"{size:.2f} GB, compact storage)")


def main():
    import torch
    from transformers import AutoTokenizer
    from dataset.dataset import verify_tokenizer
    from preprocessing.preprocessing import DataController

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sc-path", default=None, help="Supreme Court PDF root")
    p.add_argument("--delhi-path", default=None, help="Delhi High Court PDF root")
    p.add_argument("--seed", type=int, default=16911)
    p.add_argument("--out", default=".")
    p.add_argument("--force", action="store_true",
                   help="rebuild even if the cache file already exists")
    p.add_argument("--workers", type=int, default=None,
                   help="PDF extraction processes (default: min(32, cpu_count)); "
                        "1 = the sequential loop. Order and content of the kept "
                        "documents do not depend on this.")
    p.add_argument("--train-unmasked", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="also store unmasked tokenizations for sc_train and "
                        "sc_val (enables mixed-regime training and "
                        "regime-matched thresholds; roughly doubles the SC "
                        "cache). --no-train-unmasked for the lean cache.")
    args = p.parse_args()
    if not (args.sc_path or args.delhi_path):
        p.error("give at least one of --sc-path / --delhi-path")
    workers = args.workers if args.workers is not None else default_workers()
    if workers < 1:
        p.error("--workers must be at least 1")

    def _skip(path):
        """Reuse an existing cache unless --force is given."""
        if os.path.exists(path) and not args.force:
            print(f"  SKIPPING: '{path}' already exists (use --force to rebuild)")
            return True
        return False

    config = Config()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    verify_tokenizer(tokenizer)

    sc_name, delhi_name = cache_filenames(config.max_chunks)
    sc_out = os.path.join(args.out, sc_name)
    delhi_out = os.path.join(args.out, delhi_name)
    print(f"  max_chunks={config.max_chunks}  max_length={config.max_length}  "
          f"seed={args.seed}  workers={workers}  ->  {sc_name} / {delhi_name}")

    if args.sc_path and not _skip(sc_out):
        ctrl = DataController(max_files=None, train_frac=config.train_split,
                              val_frac=config.val_split, test_frac=config.test_split,
                              seed=args.seed)
        items = extract_corpus(args.sc_path, ctrl, config, tokenizer, "SC PDFs",
                               workers=workers)
        report_distribution("SUPREME COURT", items)

        # split on the kept documents
        import random
        random.seed(args.seed)
        order = list(range(len(items)))
        random.shuffle(order)
        n_train = int(len(order) * config.train_split)
        n_val = int(len(order) * config.val_split)
        parts = {"sc_train": [items[i] for i in order[:n_train]],
                 "sc_val": [items[i] for i in order[n_train:n_train + n_val]],
                 "sc_test": [items[i] for i in order[n_train + n_val:]]}
        splits, unmasked_splits = {}, {}
        for name, part in parts.items():
            # test always needs the unmasked form; train/val only with --train-unmasked
            want = name == "sc_test" or args.train_unmasked
            m, u = tokenize_split(part, tokenizer, config, want, name)
            splits[name] = m
            if u is not None:
                unmasked_splits[name] = u
            print(f"    {name}: {len(m):,}")
        torch.save({"areas": list(AREAS), "splits": splits,
                    "unmasked": unmasked_splits}, sc_out)
        _describe(sc_out, list(splits.values()) + list(unmasked_splits.values()))

    if args.delhi_path and not _skip(delhi_out):
        ctrl = DataController(max_files=None, train_frac=0.0, val_frac=0.0,
                              test_frac=1.0, seed=args.seed)
        items = extract_corpus(args.delhi_path, ctrl, config, tokenizer, "Delhi PDFs",
                               workers=workers)
        report_distribution("DELHI HIGH COURT", items)
        m, u = tokenize_split(items, tokenizer, config, True, "delhi")
        torch.save({"areas": list(AREAS), "splits": {"delhi": m},
                    "unmasked": {"delhi": u}}, delhi_out)
        _describe(delhi_out, [m, u])

    print("\nDone. Objective 1 kept only judgments with an identifiable verdict; "
          "this cache does not, so the corpus is larger and matches the real docket.")


if __name__ == "__main__":
    main()
