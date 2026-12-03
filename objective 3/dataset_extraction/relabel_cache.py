"""Relabel a paragraph cache with the greedy ROUGE-2 oracle (top-k paragraphs against the headnote)."""
import argparse
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from preprocessing.labels import greedy_rouge_labels


def _labels_for(job):
    texts, headnote, k = job
    return greedy_rouge_labels(headnote or "", list(texts), k=k)


def relabel(src, out, k=3, workers=None):
    import torch
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists, refusing to overwrite a cache")
    obj = torch.load(src, weights_only=False)
    stats = {}
    for name, ds in obj["splits"].items():
        t0 = time.time()
        jobs = [(ds.texts[i], ds.headnotes[i], k) for i in range(len(ds))]
        if workers and workers > 1:
            from multiprocessing import Pool
            with Pool(workers) as pool:
                labs = pool.map(_labels_for, jobs, chunksize=16)
        else:
            labs = [_labels_for(j) for j in jobs]
        jac, npos = [], []
        for i, lab in enumerate(labs):
            old = ds.data[i]["labels"]
            new = torch.zeros_like(old)
            new[:len(lab)] = torch.tensor(lab, dtype=old.dtype)
            before = {j for j in range(len(lab)) if old[j] > 0}
            after = {j for j, v in enumerate(lab) if v}
            jac.append(len(before & after) / max(1, len(before | after)))
            npos.append(len(after))
            ds.data[i]["labels"] = new
        stats[name] = {"docs": len(ds),
                       "mean_positives": statistics.mean(npos) if npos else 0.0,
                       "mean_jaccard_with_old": statistics.mean(jac) if jac else 0.0,
                       "seconds": round(time.time() - t0, 1)}
        print(f"  {name}: {stats[name]}")
    obj["label_mode"] = f"greedy_rouge2_top{k}"
    obj["source_cache"] = os.path.abspath(src)
    torch.save(obj, out)
    print(f"wrote {out} ({obj['label_mode']}, from {src})")
    return stats


def main():
    p = argparse.ArgumentParser(description="Replace the labels of a paragraph cache with greedy ROUGE-2 oracle labels.")
    p.add_argument("--src", required=True)
    p.add_argument("--out", default="o3_sc_cache_lex_v1.pt")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    relabel(args.src, args.out, k=args.k, workers=args.workers)


if __name__ == "__main__":
    main()
