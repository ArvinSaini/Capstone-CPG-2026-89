"""Further ranking analyses: MRR, hit@k, position profile, length and decade breakdowns, top-k overlap."""
import random
import re

from evaluation.metrics import (position_scores, ranking_metrics, rouge_n,
                         rouge_scores, topk_indices)

LENGTH_EDGES = (6, 16, 31, 46, 65)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _rel(i, n):
    return 0.0 if n <= 1 else i / (n - 1)


def reciprocal_rank(scores, labels):
    if not any(labels):
        return None
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    for rank, i in enumerate(order, start=1):
        if labels[i]:
            return 1.0 / rank
    return None


def hit_at_k(scores, labels, k):
    if not any(labels):
        return None
    return 1.0 if any(labels[i] for i in topk_indices(scores, k)) else 0.0


def extra_ranking(docs, ks=(1, 3)):
    rr, hits = [], {k: [] for k in ks}
    for scores, labels in docs:
        r = reciprocal_rank(scores, labels)
        if r is None:
            continue
        rr.append(r)
        for k in ks:
            hits[k].append(hit_at_k(scores, labels, k))
    out = {"n_docs": len(rr), "mrr": _mean(rr)}
    for k in ks:
        out[f"hit@{k}"] = _mean(hits[k])
    return out


def position_profile(scores_list, labels_list=None, k=3):
    top1, picks, in_last, final = [], [], [], []
    silver, silver_last = [], []
    for d, scores in enumerate(scores_list):
        n = len(scores)
        if n == 0:
            continue
        top = topk_indices(scores, k)
        top1.append(_rel(top[0], n))
        picks += [_rel(i, n) for i in top]
        in_last += [1.0 if i >= n - k else 0.0 for i in top]
        final.append(1.0 if (n - 1) in top else 0.0)
        if labels_list is not None:
            pos = [i for i, lab in enumerate(labels_list[d]) if lab]
            silver += [_rel(i, n) for i in pos]
            silver_last += [1.0 if i >= n - k else 0.0 for i in pos]
    out = {"n_docs": len(top1), "top1_pos": _mean(top1), "topk_pos": _mean(picks),
           "picks_in_last_k": _mean(in_last), "final_para_picked": _mean(final)}
    if labels_list is not None:
        out["silver_pos"] = _mean(silver)
        out["silver_in_last_k"] = _mean(silver_last)
    return out


def _bucket_names(edges):
    return [f"{lo}-{hi - 1}" for lo, hi in zip(edges[:-1], edges[1:])]


def length_buckets(docs, edges=LENGTH_EDGES):
    names = _bucket_names(edges)
    groups = {name: [] for name in names}
    for scores, labels in docs:
        n = len(labels)
        for name, lo, hi in zip(names, edges[:-1], edges[1:]):
            if lo <= n < hi:
                groups[name].append((scores, labels))
                break
    rows = []
    for name in names:
        g = groups[name]
        m = ranking_metrics(g) if g else {"n_docs": 0}
        rows.append({"bucket": name, "n_docs": m["n_docs"], "map": m.get("map"),
                     "p@1": m.get("p@1"), "p@3": m.get("p@3")})
    return rows


_YEAR_RE = re.compile(r"^(19[4-9]\d|20[0-3]\d)$")


def year_from_path(path):
    parts = re.split(r"[\\/]+", path or "")[:-1]
    years = [int(p) for p in parts if _YEAR_RE.match(p)]
    return years[-1] if years else None


def by_decade(docs, years):
    groups = {}
    for doc, year in zip(docs, years):
        key = f"{year // 10 * 10}s" if year else "unknown"
        groups.setdefault(key, []).append(doc)
    out = {}
    for key in sorted(groups):
        m = ranking_metrics(groups[key])
        out[key] = {"n_docs": m["n_docs"], "map": m["map"], "p@1": m["p@1"]}
    return out


def topk_overlap(scores_a, scores_b, k=3):
    if len(scores_a) != len(scores_b):
        raise ValueError("topk_overlap: the two lists cover different documents")
    jac, top1 = [], []
    for a, b in zip(scores_a, scores_b):
        if len(a) != len(b):
            raise ValueError("topk_overlap: paragraph counts differ for a document")
        ta, tb = topk_indices(a, k), topk_indices(b, k)
        sa, sb = set(ta), set(tb)
        jac.append(len(sa & sb) / len(sa | sb) if sa | sb else 1.0)
        top1.append(1.0 if ta[:1] == tb[:1] else 0.0)
    return {"n_docs": len(jac), "jaccard": _mean(jac), "top1_agree": _mean(top1)}


def position_system_scores(labels, name, split_seed=16911):
    kind = {"first-k": "first", "last-k": "last", "random-k": "random"}[name]
    rng = random.Random(split_seed) if kind == "random" else None
    return [position_scores(len(lab), kind, rng) for lab in labels]


def greedy_rouge_oracle(paras, headnote, k):
    chosen = []
    for _ in range(min(k, len(paras))):
        best, best_f = None, -1.0
        for i in range(len(paras)):
            if i in chosen:
                continue
            cand = " ".join(paras[j] for j in sorted(chosen + [i]))
            f = rouge_n(cand, headnote, 1)
            if f > best_f:
                best, best_f = i, f
        chosen.append(best)
    return chosen


def rouge_ceilings(texts, headnotes, labels_list, k=3):
    sums = {"silver": {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0},
            "greedy": {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}}
    n = 0
    for paras, head, labels in zip(texts, headnotes, labels_list):
        if not head:
            continue
        silver = [i for i, lab in enumerate(labels[:len(paras)]) if lab]
        greedy = greedy_rouge_oracle(paras, head, k)
        for key, idx in (("silver", silver), ("greedy", greedy)):
            for m, v in rouge_scores(" ".join(paras[i] for i in idx), head).items():
                sums[key][m] += v
        n += 1
    return {key: {m: (v / n if n else 0.0) for m, v in d.items()}
            for key, d in sums.items()} | {"n_docs": n}
