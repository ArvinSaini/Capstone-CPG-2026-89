"""List the role-corpus judgments that overlap with the extractor's training and validation judgments, so the gold test can exclude them."""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.role_labeller import Config
from preprocessing.role_corpus import load_split
from preprocessing.overlap import OverlapIndex

TRAINED_SPLITS = ("sc_train", "sc_val")
_INDEX = None


def exclusions(matches):
    best = {}
    kept = []
    for m in matches:
        if m["o3_split"] in TRAINED_SPLITS:
            cur = best.get(m["legal_id"])
            if cur is None or m["containment"] > cur["containment"]:
                best[m["legal_id"]] = m
        else:
            kept.append(m)
    exclude = []
    for key, m in best.items():
        split, doc_id = key.split(":", 1)
        exclude.append({"split": split, "doc_id": doc_id, "o3_doc": m["o3_doc"],
                        "o3_split": m["o3_split"], "containment": m["containment"]})
    return exclude, kept


def cache_items(splits, cached_text=False, exists=os.path.exists):
    for split, ds in splits.items():
        for path, paras in zip(ds.paths, ds.texts):
            if not cached_text and path and exists(path):
                yield path, split, path, None
            else:
                yield path, split, None, " ".join(paras)


def _init(index):
    global _INDEX
    _INDEX = index


def _scan(item):
    key, split, pdf, text = item
    if pdf is not None:
        import fitz
        try:
            with fitz.open(pdf) as doc:
                text = "\n".join(page.get_text() for page in doc)
        except Exception as e:
            return key, split, None, str(e)
    hits = {d: s for d, s in _INDEX.scan(text).items()}
    return key, split, hits, None


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    p = argparse.ArgumentParser(description="Find role-corpus judgments that also appear in the extractor's training data.")
    p.add_argument("--o3-cache", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cached-text", action="store_true")
    p.add_argument("--out", default="o3_overlap.json")
    args = p.parse_args(argv)
    cfg = Config()
    t0 = time.time()

    legal = []
    for split in ("train", "dev", "test"):
        path = os.path.join(args.data_dir, f"{split}.json")
        if os.path.exists(path):
            legal += [(f"{split}:{d.doc_id}", d.text) for d in load_split(path, split)]
    index = OverlapIndex(legal, n=cfg.shingle_words, k=cfg.sketch_size)
    print(f"LegalEval judgments indexed: {len(legal)}")

    import torch
    splits = torch.load(args.o3_cache, map_location="cpu", weights_only=False)["splits"]
    items = list(cache_items(splits, args.cached_text))
    print(f"cache judgments: {len(items)} ({', '.join(f'{k} {len(v.paths)}' for k, v in splits.items())})")

    matches, errors = [], []
    from multiprocessing import Pool
    with Pool(args.workers, initializer=_init, initargs=(index,)) as pool:
        for i, (key, split, hits, err) in enumerate(pool.imap_unordered(_scan, items, chunksize=16)):
            if err:
                errors.append({"o3_doc": key, "error": err})
                continue
            for legal_id, share in hits.items():
                if share >= cfg.overlap_threshold:
                    matches.append({"legal_id": legal_id, "o3_doc": key, "o3_split": split,
                                    "containment": round(share, 4)})
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(items)} scanned ({time.time() - t0:.0f}s)")
    exclude, kept = exclusions(matches)
    out = {"threshold": cfg.overlap_threshold, "shingle_words": cfg.shingle_words,
           "sketch_size": cfg.sketch_size, "text_source": "cache" if args.cached_text else "pdf",
           "o3_cache": os.path.basename(args.o3_cache), "n_legal": len(legal),
           "n_cache_docs": len(items), "exclude": exclude, "kept_test_matches": kept,
           "matches": matches, "read_errors": errors, "seconds": round(time.time() - t0, 1)}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"excluded (trained/validation duplicates): {len(exclude)}   kept test-split matches: "
          f"{len(kept)}   read errors: {len(errors)}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
