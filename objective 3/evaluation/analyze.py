"""Analyse saved test scores: MRR, hit@k, where the picks sit in the judgment, and agreement between systems."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evaluation import analysis as an
from evaluation.aggregate_seeds import mean_std

MODELS = ("integral", "self_attention", "truncation", "meanpool", "integral_nogate",
          "integral_noposbias", "integral_singlescale", "integral_noattn")
POSITION_RULES = ("first-k", "last-k", "random-k")
SCALARS = {"extra": ("mrr", "hit@1", "hit@3"),
           "position": ("top1_pos", "topk_pos", "picks_in_last_k", "final_para_picked")}


def _load(folder, tag):
    with open(os.path.join(folder, f"o3_scores_{tag}.json"), encoding="utf-8") as f:
        scores = json.load(f)
    path = os.path.join(folder, f"o3_results_{tag}.json")
    meta = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            meta = json.load(f).get("meta", {})
    return scores, meta


def _load_cache(path):
    import torch
    return torch.load(path, weights_only=False)["splits"]["sc_test"]


def analyze(folder, tags, k=3, sc_cache=None):
    loaded = {t: _load(folder, t) for t in tags}
    labels = loaded[tags[0]][0]["sc_test"]["labels"]
    for t in tags[1:]:
        if loaded[t][0]["sc_test"]["labels"] != labels:
            raise ValueError(f"{t}: test labels differ from {tags[0]}'s; not the same split")

    test = _load_cache(sc_cache) if sc_cache else None
    if test is not None and len(test.texts) != len(labels):
        raise ValueError(f"{sc_cache}: {len(test.texts)} test documents, the scores "
                         f"files have {len(labels)}; not the cache this run used")
    years = [an.year_from_path(p) for p in test.paths] if test is not None else None

    per_tag, systems_by_tag = {}, {}
    for t in tags:
        payload, meta = loaded[t]
        split_seed = meta.get("split_seed", 16911)
        systems = dict(payload["sc_test"]["scores"])
        for b in POSITION_RULES:
            systems[b] = an.position_system_scores(labels, b, split_seed)
        systems_by_tag[t] = systems
        sc = {}
        for name, scores in systems.items():
            docs = list(zip(scores, labels))
            sc[name] = {"extra": an.extra_ranking(docs),
                        "position": an.position_profile(scores, labels, k),
                        "length": an.length_buckets(docs)}
            if years is not None:
                sc[name]["decade"] = an.by_decade(docs, years)
        delhi = {name: {"position": an.position_profile(s, None, k)}
                 for name, s in payload.get("delhi", {}).get("scores", {}).items()}
        agreement = {}
        if "integral" in systems and "self_attention" in systems:
            agreement["integral_vs_self_attention"] = {
                "sc": an.topk_overlap(systems["integral"], systems["self_attention"], k)}
        for name in MODELS:
            if name in systems:
                agreement[f"{name}_vs_last-k"] = {
                    "sc": an.topk_overlap(systems[name], systems["last-k"], k)}
        per_tag[t] = {"meta": meta, "sc": sc, "delhi": delhi, "agreement": agreement}

    summary = {}
    for name in MODELS + POSITION_RULES:
        if not all(name in per_tag[t]["sc"] for t in tags):
            continue
        summary[name] = {}
        for block, metrics in SCALARS.items():
            for m in metrics:
                vals = [per_tag[t]["sc"][name][block][m] for t in tags]
                if all(v is not None for v in vals):
                    mean, std = mean_std(vals)
                    summary[name][m] = {"mean": mean, "std": std, "values": vals}

    stability = {}
    for name in MODELS:
        pairs = [(a, b) for i, a in enumerate(tags) for b in tags[i + 1:]
                 if name in systems_by_tag[a] and name in systems_by_tag[b]]
        if not pairs:
            continue
        a, b = pairs[0]
        entry = {"tags": [a, b],
                 "sc": an.topk_overlap(systems_by_tag[a][name], systems_by_tag[b][name], k)}
        da = loaded[a][0].get("delhi", {}).get("scores", {}).get(name)
        db = loaded[b][0].get("delhi", {}).get("scores", {}).get(name)
        if da and db:
            entry["delhi"] = an.topk_overlap(da, db, k)
        stability[name] = entry

    silver = an.position_profile(labels, labels, k)
    silver_position = {"n_docs": silver["n_docs"], "silver_pos": silver["silver_pos"],
                       "silver_in_last_k": silver["silver_in_last_k"]}
    ceilings = (an.rouge_ceilings(test.texts, test.headnotes, labels, k)
                if test is not None else None)
    return {"tags": list(tags), "k": k, "per_tag": per_tag, "summary": summary,
            "stability": stability, "silver_position": silver_position,
            "rouge_ceiling": ceilings}


def _f(v):
    return "    na" if v is None else f"{v:.4f}"


def print_report(out):
    tags = out["tags"]
    print(f"\nAnalysis, seeds: {', '.join(tags)}")
    cols = ("mrr", "hit@1", "hit@3", "top1_pos", "picks_in_last_k", "final_para_picked")
    print(f"\nSC test, mean over seeds   (positions: 0 = first paragraph, 1 = last)")
    print(f"{'System':<12}" + "".join(f"{c:>19}" for c in cols))
    for name, row in out["summary"].items():
        cells = [(f"{row[c]['mean']:.4f} (sd {row[c]['std']:.4f})" if c in row else "").rjust(19)
                 for c in cols]
        print(f"{name.upper():<12}" + "".join(cells))
    s = out["silver_position"]
    print(f"\nsilver positives: mean position {_f(s['silver_pos'])}, "
          f"share in the last {out['k']} paragraphs {_f(s['silver_in_last_k'])} "
          f"(n={s['n_docs']})")

    first = out["per_tag"][tags[0]]
    print(f"\nMAP by paragraph count ({tags[0]})")
    names = list(first["sc"])
    buckets = [r["bucket"] for r in first["sc"][names[0]]["length"]]
    print(f"{'System':<12}" + "".join(f"{b:>14}" for b in buckets))
    for name in names:
        rows = first["sc"][name]["length"]
        print(f"{name.upper():<12}" + "".join(f"{_f(r['map']):>14}" for r in rows))
    print(f"{'n docs':<12}" + "".join(f"{r['n_docs']:>14}" for r in first["sc"][names[0]]["length"]))

    print("\nagreement (top-k Jaccard / top-1 agreement, SC test)")
    for t in tags:
        for key, v in out["per_tag"][t]["agreement"].items():
            print(f"  {t:<16} {key:<24} {_f(v['sc']['jaccard'])} / {_f(v['sc']['top1_agree'])}")
    if out["stability"]:
        print("\nstability across seeds (same model, same documents)")
        for name, v in out["stability"].items():
            line = f"  {name.upper():<12} SC {_f(v['sc']['jaccard'])} / {_f(v['sc']['top1_agree'])}"
            if "delhi" in v:
                line += f"   Delhi {_f(v['delhi']['jaccard'])} / {_f(v['delhi']['top1_agree'])}"
            print(line)
    if first["delhi"]:
        print(f"\nDelhi sample position profile ({tags[0]})")
        for name, v in first["delhi"].items():
            p = v["position"]
            print(f"  {name.upper():<12} top-1 at {_f(p['top1_pos'])}, picks in last k "
                  f"{_f(p['picks_in_last_k'])}, final paragraph picked {_f(p['final_para_picked'])}")
    c = out.get("rouge_ceiling")
    if c:
        print(f"\nROUGE ceilings vs the headnote (n={c['n_docs']}): silver top-k "
              f"R1 {c['silver']['rouge1']:.4f} / RL {c['silver']['rougeL']:.4f};  "
              f"greedy ROUGE-1 oracle R1 {c['greedy']['rouge1']:.4f} / RL {c['greedy']['rougeL']:.4f}")
    if "decade" in first["sc"].get("integral", {}):
        print(f"\nMAP by decade ({tags[0]})")
        decades = list(first["sc"]["integral"]["decade"])
        print(f"{'System':<12}" + "".join(f"{d:>10}" for d in decades))
        for name in names:
            dec = first["sc"][name]["decade"]
            print(f"{name.upper():<12}" + "".join(f"{_f(dec[d]['map']):>10}" for d in decades))
        print(f"{'n docs':<12}" + "".join(f"{first['sc']['integral']['decade'][d]['n_docs']:>10}"
                                          for d in decades))


def main():
    p = argparse.ArgumentParser(description="MRR, hit@k, position profile and related analyses from saved score files.")
    p.add_argument("--dir", default=".")
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--sc-cache", default=None,
                   help="paragraph cache of the run (ROUGE ceilings and decades)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = analyze(args.dir, args.tags, k=args.k, sc_cache=args.sc_cache)
    print_report(out)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
