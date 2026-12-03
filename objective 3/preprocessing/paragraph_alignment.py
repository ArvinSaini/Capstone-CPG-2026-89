"""Aligning role-labelled sentences with the paragraphs of a judgment."""
import bisect
import re

from preprocessing.role_corpus import RATIO, ROLES
from preprocessing.headnote import split_headnote, split_paragraphs

_WS = re.compile(r"\s+")


def _normalized_with_map(text):
    chars, index = [], []
    prev_ws = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_ws:
                chars.append(" ")
                index.append(i)
            prev_ws = True
        else:
            chars.append(ch)
            index.append(i)
            prev_ws = False
    return "".join(chars), index


def locate_paragraphs(text, paragraphs, start=0):
    norm, index = _normalized_with_map(text)
    cur = bisect.bisect_left(index, start)
    spans = []
    for k, para in enumerate(paragraphs):
        needle = _WS.sub(" ", para).strip()
        pos = norm.find(needle, cur)
        if pos < 0 or not needle:
            raise ValueError(f"paragraph {k} not found in the text")
        end = pos + len(needle)
        spans.append((index[pos], index[end - 1] + 1))
        cur = end
    return spans


def segment_judgment(text):
    _, body = split_headnote(text)
    paragraphs, numbers, unnumbered = split_paragraphs(body)
    offset = max(text.find(body), 0) if body else 0
    spans = locate_paragraphs(text, paragraphs, start=offset)
    return {"paragraphs": paragraphs, "numbers": numbers,
            "unnumbered": unnumbered, "spans": spans}


def assign_sentences(para_spans, sent_spans):
    starts = [s for s, _ in para_spans]
    out = []
    for s, e in sent_spans:
        mid = (s + max(e, s + 1) - 1) // 2
        k = bisect.bisect_right(starts, mid) - 1
        out.append(k if k >= 0 and para_spans[k][0] <= mid < para_spans[k][1] else None)
    return out


def gold_paragraph_labels(assignment, sent_labels, n_paras, positive=RATIO):
    labels = [0] * n_paras
    for k, lab in zip(assignment, sent_labels):
        if k is not None and lab == positive:
            labels[k] = 1
    return labels


def paragraph_scores_from_sentences(assignment, values, n_paras, empty=-1.0):
    out = [None] * n_paras
    for k, v in zip(assignment, values):
        if k is not None and (out[k] is None or v > out[k]):
            out[k] = v
    return [empty if v is None else v for v in out]


def role_shares(assignment, sent_labels, paragraphs=None):
    counts = {r: 0 for r in ROLES}
    n = 0
    for k, lab in zip(assignment, sent_labels):
        if k is None or (paragraphs is not None and k not in paragraphs):
            continue
        counts[ROLES[lab]] += 1
        n += 1
    return {"n_sentences": n,
            "shares": {r: (c / n if n else 0.0) for r, c in counts.items()}}
