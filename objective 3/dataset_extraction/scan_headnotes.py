"""Scan the Supreme Court PDFs for editor headnotes and report how many are usable."""
import argparse
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from config.extractor import Config
from preprocessing.headnote import has_usable_headnote, split_headnote, split_paragraphs


def year_of(path):
    for part in reversed(os.path.normpath(path).split(os.sep)):
        if part.isdigit() and 1900 <= int(part) <= 2100:
            return int(part)
    return None


def main():
    from tqdm import tqdm
    from preprocessing.pdf_text import DataController, extract_text_from_pdf

    p = argparse.ArgumentParser(description="Count the judgments that carry a usable headnote, by decade.")
    p.add_argument("--sc-path", default=None, help="Supreme Court PDF root")
    p.add_argument("--max-files", type=int, default=None,
                   help="scan only this many PDFs (quick pass)")
    p.add_argument("--seed", type=int, default=16911)
    p.add_argument("--out", default="headnote_scan.tsv")
    args = p.parse_args()

    config = Config()
    root = args.sc_path or config.dataset_path
    ctrl = DataController(max_files=args.max_files, seed=args.seed)
    paths = ctrl.discover_pdfs(root)

    stats = Counter()
    lengths = []
    para_counts = []
    by_decade = {}

    for path in tqdm(paths, desc="  scanning", ncols=100):
        text = extract_text_from_pdf(path)
        stats["total"] += 1
        if len(text) < ctrl.min_text_length:
            stats["too_short"] += 1
            continue
        headnote, body = split_headnote(text)
        year = year_of(path)
        decade = f"{(year // 10) * 10}s" if year else "unknown"
        row = by_decade.setdefault(decade, Counter())
        row["docs"] += 1
        if headnote is None:
            stats["no_marker"] += 1
        elif not has_usable_headnote(headnote, config.min_headnote_chars):
            stats["marker_but_empty"] += 1
            row["marker_but_empty"] += 1
        else:
            stats["usable"] += 1
            row["usable"] += 1
            lengths.append(len(headnote))
            paras, _, fallback = split_paragraphs(body)
            para_counts.append(len(paras))
            if fallback:
                stats["usable_unnumbered"] += 1
            if len(paras) < config.min_paragraphs:
                stats["usable_but_few_paras"] += 1

    print(f"\nHeadnote scan ({stats['total']:,} PDFs)")
    for key in ("too_short", "no_marker", "marker_but_empty", "usable",
                "usable_unnumbered", "usable_but_few_paras"):
        print(f"  {key:<24} {stats[key]:>8,}")
    if lengths:
        lengths.sort()
        para_counts.sort()
        print(f"\n  headnote chars   median={lengths[len(lengths)//2]:,}  "
              f"p90={lengths[int(len(lengths)*0.9)]:,}")
        print(f"  body paragraphs  median={para_counts[len(para_counts)//2]}  "
              f"p90={para_counts[int(len(para_counts)*0.9)]}  "
              f"(max_paragraphs is {config.max_paragraphs})")
        trainable = stats["usable"] - stats["usable_but_few_paras"]
        print(f"\n  trainable (usable headnote and at least {config.min_paragraphs} "
              f"paragraphs): {trainable:,}")

    print(f"\n  {'decade':<10} {'docs':>8} {'usable':>8} {'empty-marker':>13}")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("decade\tdocs\tusable\tmarker_but_empty\n")
        for decade in sorted(by_decade):
            row = by_decade[decade]
            print(f"  {decade:<10} {row['docs']:>8,} {row['usable']:>8,} "
                  f"{row['marker_but_empty']:>13,}")
            f.write(f"{decade}\t{row['docs']}\t{row['usable']}\t"
                    f"{row['marker_but_empty']}\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
