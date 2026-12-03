"""Mean and standard deviation over seeds, and paired bootstrap comparisons between systems."""
import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from evaluation.metrics import average_precision, position_scores, precision_at_k

MODELS = ("integral", "self_attention", "truncation", "meanpool", "integral_nogate",
          "integral_noposbias", "integral_singlescale", "integral_noattn")
POSITION_RULES = ("first-k", "last-k", "random-k")
COMPARISONS = (
    ("integral", "self_attention"),
    ("self_attention", "meanpool"),
    ("meanpool", "truncation"),
    ("integral", "last-k"),
    ("self_attention", "last-k"),
)
BAR = 0.010
BOOT_SEED = 16911


def mean_std(values):
    n = len(values)
    m = sum(values) / n
    if n < 2:
        return m, 0.0
    return m, math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))


def per_doc(scores, labels, metric):
    out = []
    for s, lab in zip(scores, labels):
        if sum(lab) == 0:
            out.append(None)
        elif metric == "ap":
            out.append(average_precision(s, lab))
        elif metric.startswith("p@"):
            out.append(precision_at_k(s, lab, int(metric[2:])))
        else:
            raise ValueError(f"unknown metric {metric}")
    return out


def paired_bootstrap(a, b, n_boot=10000, seed=BOOT_SEED, chunk=500):
    import numpy as np
    d = np.array([x - y for x, y in zip(a, b) if x is not None and y is not None],
                 dtype=np.float64)
    n = len(d)
    if n == 0:
        return {"mean_diff": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "n_docs": 0}
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        means.append(d[rng.integers(0, n, size=(size, n))].mean(axis=1))
    means = np.concatenate(means)
    return {"mean_diff": float(d.mean()),
            "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)),
            "n_docs": n}


def verdict(per_seed, bar=BAR):
    diffs = [s["mean_diff"] for s in per_seed]
    mean = sum(diffs) / len(diffs)
    if mean >= bar and all(d > 0 for d in diffs) and all(s["ci_low"] > 0 for s in per_seed):
        return "A_AHEAD"
    if mean <= -bar and all(d < 0 for d in diffs) and all(s["ci_high"] < 0 for s in per_seed):
        return "B_AHEAD"
    return "INDISTINGUISHABLE"


def _load(folder, tag):
    with open(os.path.join(folder, f"o3_results_{tag}.json"), encoding="utf-8") as f:
        results = json.load(f)
    with open(os.path.join(folder, f"o3_scores_{tag}.json"), encoding="utf-8") as f:
        scores = json.load(f)
    return results, scores


def _system_scores(scores, name):
    sc = scores["sc_test"]
    if name in sc["scores"]:
        return sc["scores"][name]
    if name in ("first-k", "last-k"):
        kind = name.split("-")[0]
        return [position_scores(len(lab), kind) for lab in sc["labels"]]
    return None


def _metric_rows(r):
    row = {k: r[k] for k in ("map", "p@1", "p@3") if k in r}
    for k, v in (r.get("rouge") or {}).items():
        if k != "n_docs":
            row[k] = v
    for where in ("sc", "delhi"):
        f = r.get(f"faithfulness_{where}")
        if f:
            for k in ("comprehensiveness", "comp_random", "sufficiency", "suff_random"):
                row[f"{k}_{where}"] = f[k]
    return row


def aggregate(folder, tags, n_boot=10000, bar=BAR):
    loaded = [_load(folder, t) for t in tags]
    labels0 = loaded[0][1]["sc_test"]["labels"]
    for tag, (_, sc) in zip(tags[1:], loaded[1:]):
        if sc["sc_test"]["labels"] != labels0:
            raise ValueError(f"{tag}: test labels differ from {tags[0]}'s; the seeds "
                             "are not on the same split")

    table = {}
    for name in MODELS + POSITION_RULES:
        if not all(name in res for res, _ in loaded):
            continue
        rows = [_metric_rows(res[name]) for res, _ in loaded]
        table[name] = {}
        for metric in rows[0]:
            if all(metric in r for r in rows):
                vals = [r[metric] for r in rows]
                m, s = mean_std(vals)
                table[name][metric] = {"mean": m, "std": s, "values": vals}

    comparisons = {}
    for a, b in COMPARISONS:
        per_metric = {}
        for metric in ("ap", "p@1"):
            per_seed = []
            for tag, (_, sc) in zip(tags, loaded):
                sa, sb = _system_scores(sc, a), _system_scores(sc, b)
                if sa is None or sb is None:
                    per_seed = None
                    break
                labels = sc["sc_test"]["labels"]
                r = paired_bootstrap(per_doc(sa, labels, metric),
                                     per_doc(sb, labels, metric),
                                     n_boot=n_boot, seed=BOOT_SEED)
                r["tag"] = tag
                per_seed.append(r)
            if per_seed is None:
                break
            per_metric[metric] = {"per_seed": per_seed, "verdict": verdict(per_seed, bar)}
        if per_metric:
            key = f"{a}_vs_{b}"
            comparisons[key] = dict(per_metric["ap"], p_at_1=per_metric["p@1"],
                                    a=a, b=b, bar=bar)
    return {"tags": list(tags), "n_boot": n_boot, "bar": bar,
            "meta": [res.get("meta", {}) for res, _ in loaded],
            "table": table, "comparisons": comparisons}


def print_report(out):
    tags = out["tags"]
    print(f"\n{len(tags)} seeds: {', '.join(tags)}")
    for meta in out["meta"]:
        print(f"  {meta.get('run_tag')}: seed {meta.get('seed')}, split seed "
              f"{meta.get('split_seed')}, judge {meta.get('judge')}")
    cols = ("map", "p@1", "p@3", "rouge1", "rouge2", "rougeL")
    print(f"\n{'System':<12}" + "".join(f"{c:>20}" for c in cols))
    for name, row in out["table"].items():
        cells = []
        for c in cols:
            v = row.get(c)
            cells.append(f"{v['mean']:.4f} (sd {v['std']:.4f})".rjust(20) if v else " " * 20)
        print(f"{name.upper():<12}" + "".join(cells))
    print("\nper-seed MAP: " + "; ".join(
        f"{n} " + " / ".join(f"{v:.4f}" for v in r["map"]["values"])
        for n, r in out["table"].items() if "map" in r))

    faith = [(n, r) for n, r in out["table"].items() if "comprehensiveness_sc" in r]
    if faith:
        print("\nfaithfulness (mean over seeds; extracted vs random-k control)")
        for n, r in faith:
            for where in ("sc", "delhi"):
                if f"comprehensiveness_{where}" in r:
                    g = lambda k: r[f"{k}_{where}"]["mean"]
                    print(f"  {n.upper():<10} {where:<6} comprehensiveness {g('comprehensiveness'):+.4f} "
                          f"(random {g('comp_random'):+.4f})   sufficiency {g('sufficiency'):+.4f} "
                          f"(random {g('suff_random'):+.4f})")

    print(f"\npaired per-document comparisons (bar {out['bar']:.3f}, "
          f"{out['n_boot']} bootstrap resamples, 95% CI)")
    for key, c in out["comparisons"].items():
        print(f"\n  {c['a'].upper()} - {c['b'].upper()}")
        for label, block in (("AP ", c), ("P@1", c["p_at_1"])):
            seeds = "   ".join(f"{s['tag']}: {s['mean_diff']:+.4f} [{s['ci_low']:+.4f}, "
                               f"{s['ci_high']:+.4f}] n={s['n_docs']}" for s in block["per_seed"])
            print(f"    {label} {seeds}   {block['verdict']}")


def main():
    p = argparse.ArgumentParser(description="Aggregate the results of several seeds and compare systems with a paired bootstrap.")
    p.add_argument("--dir", default=".")
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--out", default=None, help="write the aggregate as JSON too")
    args = p.parse_args()
    out = aggregate(args.dir, args.tags, n_boot=args.n_boot)
    print_report(out)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
