"""Build the tokenised paragraph cache: Supreme Court judgments with headnote labels, and a Delhi High Court sample."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from config.extractor import Config
from dataset_extraction.paragraph_dataset import ParagraphDataset, tokenize_paragraphs
from preprocessing.headnote import has_usable_headnote, split_headnote, split_paragraphs

CACHE_VERSION = 1


def build_sc(root, config, tokenizer, embedder, seed):
    import random
    import torch
    from tqdm import tqdm
    from preprocessing.pdf_text import DataController, extract_text_from_pdf
    from preprocessing.labels import silver_labels

    ctrl = DataController(max_files=None, seed=seed)
    paths = ctrl.discover_pdfs(root)
    kept = []
    n_short = n_nohead = n_fewparas = n_pos_beyond = 0
    for path in tqdm(paths, desc="  SC PDFs", ncols=100):
        text = extract_text_from_pdf(path)
        if len(text) < ctrl.min_text_length:
            n_short += 1
            continue
        headnote, body = split_headnote(text)
        if not has_usable_headnote(headnote, config.min_headnote_chars):
            n_nohead += 1
            continue
        paras, numbers, _ = split_paragraphs(body)
        if len(paras) < config.min_paragraphs:
            n_fewparas += 1
            continue
        labels, sims = silver_labels(headnote, paras, embedder,
                                     config.silver_top_k)
        if any(l and i >= config.max_paragraphs for i, l in enumerate(labels)):
            n_pos_beyond += 1
            continue
        paras = paras[:config.max_paragraphs]
        numbers = numbers[:config.max_paragraphs]
        labels = labels[:config.max_paragraphs]
        kept.append((path, headnote, paras, numbers, labels))
    print(f"    PDFs: {len(paths):,}  too short: {n_short:,}  "
          f"no usable headnote: {n_nohead:,}  <{config.min_paragraphs} paras: "
          f"{n_fewparas:,}  positive beyond window: {n_pos_beyond:,}  "
          f"KEPT: {len(kept):,}")
    if not kept:
        sys.exit("ERROR: no usable headnote documents found.")

    random.seed(seed)
    order = list(range(len(kept)))
    random.shuffle(order)
    n_train = int(len(order) * config.train_split)
    n_val = int(len(order) * config.val_split)
    parts = {"sc_train": order[:n_train],
             "sc_val": order[n_train:n_train + n_val],
             "sc_test": order[n_train + n_val:]}

    splits = {}
    for name, idxs in parts.items():
        samples, texts, numbers_all, paths_all, heads = [], [], [], [], []
        for i in tqdm(idxs, desc=f"  tokenizing {name}", ncols=100):
            path, headnote, paras, numbers, labels = kept[i]
            ids, attn, pmask = tokenize_paragraphs(paras, tokenizer, config)
            lab = torch.zeros(config.max_paragraphs)
            lab[:len(labels)] = torch.tensor(labels, dtype=torch.float32)
            samples.append({"input_ids": ids, "attention_mask": attn,
                            "para_mask": pmask, "labels": lab})
            texts.append(paras)
            numbers_all.append(numbers)
            paths_all.append(path)
            heads.append(headnote)
        splits[name] = ParagraphDataset(samples, texts, numbers_all,
                                        paths_all, heads)
        print(f"    {name}: {len(samples):,}")
    return splits


def build_delhi_sample(root, config, tokenizer, seed):
    import torch
    from tqdm import tqdm
    from preprocessing.pdf_text import DataController, extract_text_from_pdf

    ctrl = DataController(max_files=None, seed=seed)
    paths = ctrl.discover_pdfs(root)
    samples, texts, numbers_all, paths_all, heads = [], [], [], [], []
    scanned = 0
    for path in tqdm(paths, desc="  Delhi sample", ncols=100):
        if len(samples) >= config.delhi_sample_docs:
            break
        scanned += 1
        text = extract_text_from_pdf(path)
        if len(text) < ctrl.min_text_length:
            continue
        _, body = split_headnote(text)
        paras, numbers, _ = split_paragraphs(body)
        if len(paras) < config.min_paragraphs:
            continue
        paras = paras[:config.max_paragraphs]
        numbers = numbers[:config.max_paragraphs]
        ids, attn, pmask = tokenize_paragraphs(paras, tokenizer, config)
        samples.append({"input_ids": ids, "attention_mask": attn,
                        "para_mask": pmask,
                        "labels": torch.zeros(config.max_paragraphs)})
        texts.append(paras)
        numbers_all.append(numbers)
        paths_all.append(path)
        heads.append(None)
    print(f"    scanned {scanned:,} Delhi PDFs, sample of {len(samples):,}")
    return ParagraphDataset(samples, texts, numbers_all, paths_all, heads)


def main():
    import torch
    from models.extractors import load_tokenizer
    from preprocessing.labels import ParagraphEmbedder

    p = argparse.ArgumentParser(description="Build the paragraph cache from the judgment PDFs.")
    p.add_argument("--sc-path", default=None, help="Supreme Court PDF root")
    p.add_argument("--delhi-path", default=None, help="Delhi High Court PDF root")
    p.add_argument("--seed", type=int, default=16911)
    p.add_argument("--out", default=".")
    p.add_argument("--force", action="store_true",
                   help="rebuild even if the cache file already exists")
    args = p.parse_args()
    if not (args.sc_path or args.delhi_path):
        p.error("give at least one of --sc-path / --delhi-path")

    def _skip(path):
        if os.path.exists(path) and not args.force:
            print(f"  SKIPPING: '{path}' already exists (use --force to rebuild)")
            return True
        return False

    config = Config()
    tokenizer = load_tokenizer(config.pretrained_model)

    sc_out = os.path.join(args.out, f"o3_sc_cache_v{CACHE_VERSION}.pt")
    delhi_out = os.path.join(args.out, f"o3_delhi_sample_v{CACHE_VERSION}.pt")

    if args.sc_path and not _skip(sc_out):
        embedder = ParagraphEmbedder(config)
        splits = build_sc(args.sc_path, config, tokenizer, embedder, args.seed)
        torch.save({"splits": splits, "version": CACHE_VERSION}, sc_out)
        print(f"  saved {sc_out}")

    if args.delhi_path and not _skip(delhi_out):
        sample = build_delhi_sample(args.delhi_path, config, tokenizer, args.seed)
        torch.save({"delhi": sample, "version": CACHE_VERSION}, delhi_out)
        print(f"  saved {delhi_out}")

    print("Done.")


if __name__ == "__main__":
    main()
