"""Turn judgment text into (a) multi-hot area-of-law labels and (b) the masked
text the model is allowed to see.

Labels are read from the raw text first, then the citations that produced
them are masked out, so the model has to infer the area of law from the facts
and arguments.
"""
from collections import Counter

from preprocessing.citations import extract_citations, normalize
from preprocessing.taxonomy import AREAS, area_of_citation, is_auxiliary, is_maskable

# Lowercase because normalize() lowercases the text; keeps masking idempotent.
MASK_TOKEN = "[statute]"

# Auxiliary statutes (CPC, Limitation, Evidence, a lone Article) need two
# citations; one is enough for an area-defining statute.
MIN_AUXILIARY_CITATIONS = 2


def label_document(text, backoff=True):
    """Return (multi-hot tuple over AREAS, info dict).

    An area is tagged when it has >=1 strong citation or
    >= MIN_AUXILIARY_CITATIONS citations of any kind. With backoff, a document
    left with no label accepts a single auxiliary citation.
    """
    cites = extract_citations(text)
    counts, strong = Counter(), Counter()
    for kind, canonical in cites:
        area = area_of_citation(kind, canonical)
        if not area:
            continue
        counts[area] += 1
        if not is_auxiliary(kind, canonical):
            strong[area] += 1

    labels = tuple(
        1 if (strong.get(a, 0) >= 1 or counts.get(a, 0) >= MIN_AUXILIARY_CITATIONS)
        else 0 for a in AREAS)

    used_backoff = False
    if backoff and not any(labels) and counts:
        labels = tuple(1 if counts.get(a, 0) >= 1 else 0 for a in AREAS)
        used_backoff = any(labels)

    return labels, {"area_counts": dict(counts), "strong_counts": dict(strong),
                    "n_citations": len(cites), "backoff_used": used_backoff}


def mask_document(text):
    """Replace every maskable citation span with MASK_TOKEN.
    Spans are replaced right-to-left to keep earlier offsets valid."""
    norm = normalize(text)
    spans = [(start, end) for kind, canonical, (start, end)
             in extract_citations(norm, with_spans=True)
             if is_maskable(kind, canonical)]
    if not spans:
        return norm
    # merge overlapping spans (article lists give one span per number)
    spans.sort()
    merged = [list(spans[0])]
    for start, end in spans[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    out = norm
    for start, end in reversed(merged):
        out = out[:start] + MASK_TOKEN + out[end:]
    return out


def label_and_mask(text, backoff=True):
    """Labels from the raw text, plus the masked text."""
    labels, info = label_document(text, backoff=backoff)
    return labels, mask_document(text), info
