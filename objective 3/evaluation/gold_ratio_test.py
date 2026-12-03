"""Gold test: rank each judgment's paragraphs with the trained extractors and score them against the annotated RATIO sentences."""
import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from preprocessing.role_corpus import RATIO, ROLES, is_labelled, load_split
from evaluation.role_metrics import (doc_metrics, mean_doc_metrics, paired_bootstrap,
                         summarize, verdict)
from evaluation.metrics import position_scores, topk_indices
from preprocessing.paragraph_alignment import (assign_sentences, gold_paragraph_labels,
                            paragraph_scores_from_sentences, segment_judgment)

HELD_OUT = ("dev", "test")
WINDOW = 64


def doc_key(split, doc_id):
    return f"{split}:{doc_id}"


def build_gold_docs(docs, min_paragraphs, exclude=None):
    exclude = exclude or set()
    counts = {"n_input": len(docs), "excluded_overlap": 0, "unaligned": 0,
              "too_few_paragraphs": 0, "no_ratio_paragraph": 0, "scored": 0,
              "ratio_sentences": 0, "ratio_sentences_outside": 0}
    gold = []
    for d in docs:
        key = doc_key(d.split, d.doc_id)
        if key in exclude:
            counts["excluded_overlap"] += 1
            continue
        try:
            seg = segment_judgment(d.text)
        except ValueError:
            counts["unaligned"] += 1
            continue
        n = len(seg["paragraphs"])
        assignment = assign_sentences(seg["spans"], d.spans) if n else [None] * len(d.spans)
        for k, lab in zip(assignment, d.labels):
            if lab == RATIO:
                counts["ratio_sentences"] += 1
                counts["ratio_sentences_outside"] += k is None
        if n < min_paragraphs:
            counts["too_few_paragraphs"] += 1
            continue
        labels = gold_paragraph_labels(assignment, d.labels, n)
        if not any(labels):
            counts["no_ratio_paragraph"] += 1
            continue
        gold.append({"key": key, "doc_id": d.doc_id, "split": d.split, "n": n,
                     "paragraphs": seg["paragraphs"], "numbers": seg["numbers"],
                     "labels": labels, "assignment": assignment, "sent_labels": list(d.labels)})
    counts["scored"] = len(gold)
    return gold, counts


def position_doc_metrics(labels, kind, draws, seed, key):
    n = len(labels)
    if kind in ("first", "last"):
        return doc_metrics(position_scores(n, kind), labels)
    rng = random.Random(f"{seed}-{key}")
    return mean_doc_metrics([doc_metrics(position_scores(n, "random", rng), labels)
                             for _ in range(draws)])


def system_table(per_doc, gold):
    subsets = {"all": lambda g: True, "le64": lambda g: g["n"] <= WINDOW,
               "heldout": lambda g: g["split"] in HELD_OUT}
    return {name: {sub: summarize([m for m, g in zip(ms, gold) if keep(g)])
                   for sub, keep in subsets.items()}
            for name, ms in per_doc.items()}


def readings(per_doc, focus, against, n_boot, seed, bar):
    out = {}
    for other in against:
        if other not in per_doc or focus not in per_doc:
            continue
        a = [m["ap"] if m else None for m in per_doc[focus]]
        b = [m["ap"] if m else None for m in per_doc[other]]
        pb = paired_bootstrap(a, b, n_boot=n_boot, seed=seed)
        pb["verdict"] = verdict([pb], bar) if pb["n_docs"] else "NO_DATA"
        out[f"{focus}_vs_{other}"] = pb
    return out


def role_composition(gold, scores, k=3):
    top_counts = {r: 0 for r in ROLES}
    all_counts = {r: 0 for r in ROLES}
    for g, s in zip(gold, scores):
        top = set(topk_indices(s, k))
        for para, lab in zip(g["assignment"], g["sent_labels"]):
            if para is None:
                continue
            all_counts[ROLES[lab]] += 1
            if para in top:
                top_counts[ROLES[lab]] += 1

    def shares(c):
        n = sum(c.values())
        return {"n_sentences": n, "shares": {r: (v / n if n else 0.0) for r, v in c.items()}}
    return {"top": shares(top_counts), "all": shares(all_counts)}


def load_rr_preds(path, model, docs_by_split):
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    out = {}
    for split, by_model in obj.get("splits", {}).items():
        docs = docs_by_split.get(split)
        if docs is None:
            continue
        recs = by_model.get(model, [])
        if len(recs) != len(docs):
            raise ValueError(f"{path} {split}: {len(recs)} {model} records for {len(docs)} judgments")
        for rec, d in zip(recs, docs):
            if rec["gold"] != list(d.labels) or len(rec["p_ratio"]) != len(d.labels):
                raise ValueError(f"{path} {split}: gold labels differ at judgment {d.doc_id}; "
                                 "the records are not in file order")
            out[doc_key(d.split, d.doc_id)] = rec["p_ratio"]
    return obj.get("tag") or os.path.basename(path), out


def gold_reference(gold, o3_scores, rr_by_tag, n_boot, seed, bar):
    per_seed, docs_used = {}, None
    for tag, preds in rr_by_tag.items():
        rr_ap, o3_ap, used = [], [], []
        for g, s in zip(gold, o3_scores):
            p = preds.get(g["key"])
            if g["split"] not in HELD_OUT or p is None or len(p) != len(g["assignment"]):
                continue
            rr = paragraph_scores_from_sentences(g["assignment"], p, g["n"])
            rr_ap.append(doc_metrics(rr, g["labels"])["ap"])
            o3_ap.append(doc_metrics(s, g["labels"])["ap"])
            used.append(g["key"])
        pb = paired_bootstrap(rr_ap, o3_ap, n_boot=n_boot, seed=seed)
        pb.update({"rr_map": sum(rr_ap) / len(rr_ap) if rr_ap else None,
                   "o3_map": sum(o3_ap) / len(o3_ap) if o3_ap else None})
        per_seed[tag] = pb
        docs_used = used if docs_used is None else docs_used
    usable = [s for s in per_seed.values() if s["n_docs"]]
    return {"n_docs": len(docs_used or []), "per_seed": per_seed,
            "verdict": verdict(usable, bar) if usable else "NO_DATA",
            "reading": "A is the role labeller trained on gold labels, B is the extractor"}


def _parse_checkpoints(items):
    out = {}
    for item in items or []:
        if "=" not in item:
            sys.exit(f"ERROR: --checkpoint takes name=path (got {item!r})")
        name, path = item.split("=", 1)
        out[name.strip()] = path.strip()
    return out


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    p = argparse.ArgumentParser(description="Score trained extractors against the gold RATIO annotations of the role corpus.")
    p.add_argument("--checkpoint", action="append", required=True,
                   help="name=path of an extractor checkpoint (repeatable)")
    p.add_argument("--focus", default="integral", help="checkpoint name the readings use")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--splits", default="train,dev,test")
    p.add_argument("--exclude", default=None, help="output of dataset_extraction/overlap_check.py")
    p.add_argument("--rr-preds", action="append", default=[], help="role-labeller prediction files")
    p.add_argument("--rr-model", default="integral")
    p.add_argument("--no-centroid", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="o3_gold_results.json")
    p.add_argument("--scores-out", default="o3_gold_scores.json")
    args = p.parse_args(argv)

    import torch
    from config.role_labeller import Config
    from evaluation.frozen_extractor import (CentroidScorer, ExtractorConfig, fill_unscored, load_extractor,
                                  scores_for_mode, window_outputs)
    from models.extractors import MODEL_REGISTRY as O3_MODELS, load_tokenizer

    cfg = Config()
    t0 = time.time()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device == "cuda"
    checkpoints = _parse_checkpoints(args.checkpoint)
    if args.focus not in checkpoints:
        sys.exit(f"ERROR: --focus {args.focus} is not one of the checkpoints {list(checkpoints)}")

    docs, labelled, docs_by_split = [], {}, {}
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        path = os.path.join(args.data_dir, f"{split}.json")
        if not os.path.exists(path):
            print(f"  {path} missing; skipped")
            continue
        these = load_split(path, split)
        labelled[split] = is_labelled(these)
        if labelled[split]:
            docs += these
            docs_by_split[split] = these
        else:
            print(f"  {split}: unlabelled, not scored")
    exclude = set()
    if args.exclude:
        with open(args.exclude, encoding="utf-8") as f:
            exclude = {doc_key(x["split"], x["doc_id"]) for x in json.load(f)["exclude"]}
    gold, counts = build_gold_docs(docs, cfg.gold_min_paragraphs, exclude)
    print(f"Judgments: {counts}")
    if not gold:
        sys.exit("ERROR: no judgment left to score")

    scores = {}
    o3cfg = ExtractorConfig()
    tok = load_tokenizer(o3cfg.pretrained_model)
    infos = {}
    for name, path in checkpoints.items():
        known = name if name in O3_MODELS else None
        model, arch, info = load_extractor(path, model_name=known, config=o3cfg, device=device)
        infos[name] = info
        win, first = [], []
        for i, g in enumerate(gold):
            windows, per = window_outputs(model, arch, g["paragraphs"], tok, o3cfg, device, use_fp16)
            win.append(fill_unscored(scores_for_mode(g["n"], windows, per, "window")))
            first.append(fill_unscored(scores_for_mode(g["n"], windows, per, "first")))
            if (i + 1) % 50 == 0:
                print(f"  {name}: {i + 1}/{len(gold)} judgments ({time.time() - t0:.0f}s)")
        scores[f"o3_{name}"] = win
        scores[f"o3_{name}@first"] = first
        del model
    if not args.no_centroid:
        centroid = CentroidScorer(o3cfg, device)
        scores["centroid"] = [centroid.score(g["paragraphs"]) for g in gold]
        del centroid

    per_doc = {s: [doc_metrics(sc, g["labels"]) for sc, g in zip(lists, gold)]
               for s, lists in scores.items()}
    for kind in ("first", "last", "random"):
        per_doc[f"{kind}-k"] = [position_doc_metrics(g["labels"], kind, cfg.random_draws,
                                                     cfg.split_seed, g["key"]) for g in gold]
    focus = f"o3_{args.focus}"
    table = system_table(per_doc, gold)
    result = {
        "device": device,
        "checkpoints": infos, "focus": focus, "splits_labelled": labelled,
        "counts": counts, "params": {"min_paragraphs": cfg.gold_min_paragraphs,
                                     "random_draws": cfg.random_draws, "seed": cfg.split_seed,
                                     "bootstrap": cfg.bootstrap_resamples, "bar": cfg.bar,
                                     "gold_rule": "paragraph contains the midpoint of at least one RATIO sentence"},
        "tables": table,
        "readings": readings(per_doc, focus, ["last-k", "first-k", "random-k", "centroid"],
                             cfg.bootstrap_resamples, cfg.bootstrap_seed, cfg.bar),
        "role_composition": {s: role_composition(gold, scores[s] if s in scores else
                                                 [position_scores(g["n"], s.split("-")[0]) for g in gold])
                             for s in list(scores) + ["last-k", "first-k"]},
    }
    if args.rr_preds:
        rr = dict(load_rr_preds(path, args.rr_model, docs_by_split) for path in args.rr_preds)
        result["gold_reference"] = gold_reference(gold, scores[focus], rr, cfg.bootstrap_resamples,
                                                  cfg.bootstrap_seed, cfg.bar)
    result["seconds"] = round(time.time() - t0, 1)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(args.scores_out, "w", encoding="utf-8") as f:
        json.dump({"docs": [{"key": g["key"], "n": g["n"], "labels": g["labels"]} for g in gold],
                   "scores": scores}, f)
    _print(result)
    print(f"wrote {args.out} and {args.scores_out} in {result['seconds']}s")
    return 0


def _print(r):
    print(f"\n{'system':22s} {'MAP':>7s} {'P@1':>7s} {'P@3':>7s} {'Hit@3':>7s} {'MRR':>7s}  docs")
    for name, subs in r["tables"].items():
        s = subs["all"]
        print(f"{name:22s} {s['map']:7.4f} {s['p@1']:7.4f} {s['p@3']:7.4f} "
              f"{s['hit@3']:7.4f} {s['mrr']:7.4f}  {s['n_docs']}")
    for name, rd in r["readings"].items():
        print(f"  {name}: {rd['mean_diff']:+.4f} [{rd['ci_low']:+.4f}, {rd['ci_high']:+.4f}] {rd['verdict']}")
    if "gold_reference" in r:
        g = r["gold_reference"]
        print(f"  gold reference (held-out, {g['n_docs']} judgments): {g['verdict']}")


if __name__ == "__main__":
    sys.exit(main())
