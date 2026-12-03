"""Classification metrics for roles, per-document ranking metrics and the paired bootstrap."""
import numpy as np

from preprocessing.role_corpus import RATIO, ROLES
from evaluation.metrics import average_precision, precision_at_k, topk_indices


def confusion_matrix(gold, pred, n_classes):
    cm = [[0] * n_classes for _ in range(n_classes)]
    for g, p in zip(gold, pred):
        cm[g][p] += 1
    return cm


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def classification_report(gold, pred, n_classes=len(ROLES), names=ROLES):
    cm = np.array(confusion_matrix(gold, pred, n_classes))
    total = int(cm.sum())
    per_class, f1s, weighted = {}, [], 0.0
    for c in range(n_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum()) - tp
        fn = int(cm[c, :].sum()) - tp
        p, r, f = _prf(tp, fp, fn)
        support = tp + fn
        per_class[names[c]] = {"precision": p, "recall": r, "f1": f, "support": support}
        if support or tp + fp:
            f1s.append(f)
        weighted += f * support
    ratio_name = ROLES[RATIO] if len(names) == len(ROLES) else None
    return {"n": total,
            "micro_f1": float(np.trace(cm)) / total if total else 0.0,
            "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
            "weighted_f1": weighted / total if total else 0.0,
            "ratio_f1": per_class[ratio_name]["f1"] if ratio_name else None,
            "per_class": per_class,
            "confusion": cm.tolist()}


def doc_confusions(gold_docs, pred_docs, n_classes=len(ROLES)):
    out = np.zeros((len(gold_docs), n_classes, n_classes), dtype=np.int64)
    for d, (gold, pred) in enumerate(zip(gold_docs, pred_docs)):
        for g, p in zip(gold, pred):
            out[d, g, p] += 1
    return out


def metric_from_confusion(cm, metric):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    pred = cm.sum(axis=-2)
    gold = cm.sum(axis=-1)
    if metric == "micro_f1":
        total = cm.sum(axis=(-2, -1))
        out = np.divide(tp.sum(axis=-1), total, out=np.zeros_like(total), where=total > 0)
    else:
        p = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
        r = np.divide(tp, gold, out=np.zeros_like(tp), where=gold > 0)
        f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
        if metric == "ratio_f1":
            out = f[..., RATIO]
        elif metric == "macro_f1":
            present = (gold + pred) > 0
            n = present.sum(axis=-1)
            out = np.divide((f * present).sum(axis=-1), n,
                            out=np.zeros(n.shape, dtype=np.float64), where=n > 0)
        else:
            raise ValueError(f"unknown metric {metric!r}")
    return float(out) if np.ndim(out) == 0 else out


def paired_bootstrap_confusion(conf_a, conf_b, metric, n_boot=10_000, seed=16911, chunk=500):
    conf_a, conf_b = np.asarray(conf_a), np.asarray(conf_b)
    n = conf_a.shape[0]
    if n == 0:
        return {"mean_diff": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "n_docs": 0}
    full = metric_from_confusion(conf_a.sum(0), metric) - metric_from_confusion(conf_b.sum(0), metric)
    rng = np.random.default_rng(seed)
    diffs = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - start), n))
        diffs.append(metric_from_confusion(conf_a[idx].sum(1), metric)
                     - metric_from_confusion(conf_b[idx].sum(1), metric))
    diffs = np.concatenate(diffs)
    return {"mean_diff": float(full), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "n_docs": int(n)}


def reciprocal_rank(scores, labels):
    order = topk_indices(scores, len(scores))
    for rank, i in enumerate(order, start=1):
        if labels[i]:
            return 1.0 / rank
    return None


def doc_metrics(scores, labels):
    ap = average_precision(scores, labels)
    if ap is None:
        return None
    top3 = topk_indices(scores, 3)
    return {"ap": ap, "p@1": precision_at_k(scores, labels, 1),
            "p@3": precision_at_k(scores, labels, 3),
            "hit@3": 1.0 if any(labels[i] for i in top3) else 0.0,
            "rr": reciprocal_rank(scores, labels)}


def mean_doc_metrics(per_draw):
    per_draw = [m for m in per_draw if m is not None]
    if not per_draw:
        return None
    return {k: sum(m[k] for m in per_draw) / len(per_draw) for k in per_draw[0]}


def summarize(per_doc):
    docs = [m for m in per_doc if m is not None]
    n = len(docs)

    def mean(key):
        return sum(m[key] for m in docs) / n if n else 0.0

    return {"n_docs": n, "map": mean("ap"), "p@1": mean("p@1"), "p@3": mean("p@3"),
            "hit@3": mean("hit@3"), "mrr": mean("rr")}


def paired_bootstrap(a, b, n_boot=10_000, seed=16911, chunk=500):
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
    return {"mean_diff": float(d.mean()), "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)), "n_docs": n}


def verdict(per_seed, bar=0.010):
    diffs = [s["mean_diff"] for s in per_seed]
    mean = sum(diffs) / len(diffs)
    if mean >= bar and all(d > 0 for d in diffs) and all(s["ci_low"] > 0 for s in per_seed):
        return "A_AHEAD"
    if mean <= -bar and all(d < 0 for d in diffs) and all(s["ci_high"] < 0 for s in per_seed):
        return "B_AHEAD"
    return "INDISTINGUISHABLE"
