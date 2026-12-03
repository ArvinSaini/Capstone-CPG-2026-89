"""Ranking metrics (P@k, average precision), ROUGE, and the position-only rankings."""
import re

_WORD_RE = re.compile(r"[a-z0-9]+")


def topk_indices(scores, k):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order[:k]


def precision_at_k(scores, labels, k):
    if not scores:
        return 0.0
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    top = order[:k]
    return sum(labels[i] for i in top) / max(len(top), 1)


def average_precision(scores, labels):
    n_pos = sum(labels)
    if n_pos == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    hits, total = 0, 0.0
    for rank, i in enumerate(order, start=1):
        if labels[i]:
            hits += 1
            total += hits / rank
    return total / n_pos


def ranking_metrics(docs, ks=(1, 3)):
    ps = {k: [] for k in ks}
    aps = []
    for scores, labels in docs:
        ap = average_precision(scores, labels)
        if ap is None:
            continue
        aps.append(ap)
        for k in ks:
            ps[k].append(precision_at_k(scores, labels, k))
    n = len(aps)
    out = {'n_docs': n, 'map': sum(aps) / n if n else 0.0}
    for k in ks:
        out[f'p@{k}'] = sum(ps[k]) / n if n else 0.0
    return out


def _tokens(text):
    return _WORD_RE.findall((text or "").lower())


def _ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def rouge_n(candidate, reference, n=1):
    cand, ref = _ngrams(_tokens(candidate), n), _ngrams(_tokens(reference), n)
    if not cand or not ref:
        return 0.0
    ref_counts = {}
    for g in ref:
        ref_counts[g] = ref_counts.get(g, 0) + 1
    overlap = 0
    for g in cand:
        if ref_counts.get(g, 0) > 0:
            overlap += 1
            ref_counts[g] -= 1
    precision = overlap / len(cand)
    recall = overlap / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def rouge_l(candidate, reference):
    a, b = _tokens(candidate), _tokens(reference)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0]
        for j, y in enumerate(b, start=1):
            curr.append(prev[j - 1] + 1 if x == y else max(prev[j], curr[-1]))
        prev = curr
    lcs = prev[-1]
    precision, recall = lcs / len(a), lcs / len(b)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def rouge_scores(candidate, reference):
    return {'rouge1': rouge_n(candidate, reference, 1),
            'rouge2': rouge_n(candidate, reference, 2),
            'rougeL': rouge_l(candidate, reference)}


def position_scores(n_paragraphs, kind, rng=None):
    if kind == 'first':
        return [float(n_paragraphs - i) for i in range(n_paragraphs)]
    if kind == 'last':
        return [float(i) for i in range(n_paragraphs)]
    if kind == 'random':
        if rng is None:
            raise ValueError("the random ranking needs a seeded rng")
        return [rng.random() for _ in range(n_paragraphs)]
    raise ValueError(f"unknown position rule: {kind}")
