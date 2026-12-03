#!/usr/bin/env python
"""Count which statutes / Articles the judgments cite, and how often.

Decodes the Objective 1 token caches back to text, extracts the citations
with preprocessing/citations.py and writes frequency tables to scan_output/
(acts.tsv, articles.tsv, short.tsv, summary.txt).

    python dataset/scan_statutes.py --sc "../objective 1/dataset_cache_v4_*.pt" \
                            --delhi "../objective 1/delhi_dataset_cache_v4_*.pt"
"""
import argparse
import glob
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.citations import extract_citations  # noqa: E402

TOKENIZER = "law-ai/InLegalBERT"


def count_document(text):
    """Counter of (kind, canonical) -> number of mentions in one document."""
    return Counter(extract_citations(text))


def aggregate(texts, desc=None):
    """Return (mention_counts, document_frequency, n_without_any) over texts."""
    mentions, doc_freq, n_none = Counter(), Counter(), 0
    if desc:
        from tqdm import tqdm
        texts = tqdm(texts, desc=desc, ncols=100)
    for text in texts:
        c = count_document(text)
        if not c:
            n_none += 1
        mentions.update(c)
        doc_freq.update(c.keys())
    return mentions, doc_freq, n_none


def _decode_dataset(ds, tokenizer, label):
    """Yield decoded full-document text for every sample in a cached dataset."""
    from tqdm import tqdm
    for i in tqdm(range(len(ds)), desc=f"  decoding {label}", ncols=100):
        item = ds[i]
        n = int(item["chunk_mask"].sum())
        parts = []
        for c in range(n):
            ids = item["input_ids"][c][item["attention_mask"][c].bool()]
            parts.append(tokenizer.decode(ids, skip_special_tokens=True))
        yield " ".join(parts)


def load_texts(sc_glob, delhi_glob):
    import torch
    from transformers import AutoTokenizer
    # the caches are pickled dataset objects, so dataset.dataset must be importable
    import dataset.dataset  # noqa: F401
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    corpora = {}
    if sc_glob:
        files = glob.glob(sc_glob)
        if not files:
            sys.exit(f"no SC cache matches {sc_glob}")
        d = torch.load(max(files, key=os.path.getmtime), weights_only=False)
        for split in ("train", "val", "test"):
            corpora[f"sc_{split}"] = list(_decode_dataset(d[split], tok, f"sc {split}"))
    if delhi_glob:
        files = glob.glob(delhi_glob)
        if not files:
            sys.exit(f"no Delhi cache matches {delhi_glob}")
        ds = torch.load(max(files, key=os.path.getmtime), weights_only=False)
        corpora["delhi"] = list(_decode_dataset(ds, tok, "delhi"))
    return corpora


def write_table(path, kind, mentions, doc_freq, n_docs):
    rows = [(k[1], mentions[k], doc_freq[k]) for k in mentions if k[0] == kind]
    rows.sort(key=lambda r: -r[2])
    with open(path, "w", encoding="utf-8") as f:
        f.write("name\tmentions\tdocs\tdoc_pct\n")
        for name, m, d in rows:
            f.write(f"{name}\t{m}\t{d}\t{100.0 * d / max(n_docs, 1):.2f}\n")
    return len(rows)


def run(corpora, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    # one pass per corpus; the global tables are merged from the counters
    per_corpus = {name: aggregate(texts, desc=f"  scanning {name}")
                  for name, texts in corpora.items()}
    mentions, doc_freq, n_none = Counter(), Counter(), 0
    for m, df, nn in per_corpus.values():
        mentions.update(m)
        doc_freq.update(df)
        n_none += nn
    n = sum(len(t) for t in corpora.values())

    counts = {kind: write_table(os.path.join(out_dir, f"{kind}s.tsv" if kind != "short"
                                             else "short.tsv"),
                                kind, mentions, doc_freq, n)
              for kind in ("act", "article", "short")}

    lines = [f"documents scanned: {n}"]
    lines += [f"  {name}: {len(texts)}" for name, texts in corpora.items()]
    lines.append(f"documents with NO citation of any kind: {n_none} "
                 f"({100.0 * n_none / max(n, 1):.1f}%)")
    lines.append(f"distinct act names: {counts['act']}   "
                 f"distinct articles: {counts['article']}   "
                 f"distinct short forms: {counts['short']}")
    # top 15 acts per corpus
    for name, (_, df, _) in per_corpus.items():
        top = sorted(((k[1], df[k]) for k in df if k[0] == "act"),
                     key=lambda r: -r[1])[:15]
        lines.append(f"\ntop acts in {name} (docs):")
        lines += [f"  {d:>6}  {a}" for a, d in top]
    summary = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)
    print(f"\nwrote {out_dir}/acts.tsv, articles.tsv, short.tsv, summary.txt")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sc", default=None, help="glob for the SC dataset_cache_v4_*.pt")
    p.add_argument("--delhi", default=None, help="glob for delhi_dataset_cache_v4_*.pt")
    p.add_argument("--out", default="scan_output")
    args = p.parse_args()
    if not (args.sc or args.delhi):
        p.error("give at least one of --sc / --delhi")
    run(load_texts(args.sc, args.delhi), args.out)


if __name__ == "__main__":
    main()
