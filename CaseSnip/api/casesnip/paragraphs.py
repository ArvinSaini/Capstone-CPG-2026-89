"""Splitting a judgment into its headnote (if it has one) and numbered paragraphs.

Older Supreme Court reports print an editor's summary before the judgment:

    ... ACT: <catchwords> HEADNOTE: <summary> JUDGMENT: <body>

The headnote is removed so that only the court's own text is scored.
"""
import re

# "JUDGMENT" must be followed by a colon (or be letter-spaced) to count as the marker,
# because the plain word appears all through the text.
_HEADNOTE = re.compile(r"\bHEADNOTE\s*:", re.IGNORECASE)
_JUDGMENT = re.compile(r"\bJUDGMENT\s*:|\bJ\s+U\s+D\s+G\s+M\s+E\s+N\s+T\b\s*:?", re.IGNORECASE)
_PARA_NUMBER = re.compile(r"(?:(?<=\s)|^)(\d{1,3})\s*\.(?=\s)")
_SENTENCE_END = re.compile(r"(?<=[.;?])\s+")


def split_headnote(text):
    """(headnote or None, body)."""
    if not text:
        return None, ""
    head = _HEADNOTE.search(text)
    if head is None:
        judg = _JUDGMENT.search(text)
        body = text[judg.end():] if judg else text
        return None, body.strip()
    judg = _JUDGMENT.search(text, head.end())
    if judg is None:
        return None, text.strip()
    return text[head.end():judg.start()].strip(), text[judg.end():].strip()


def has_usable_headnote(headnote, min_chars):
    # some reports carry an empty HEADNOTE: block
    return headnote is not None and len(headnote) >= min_chars


def _numbered_cuts(body):
    """Start positions of paragraphs numbered 1, 2, 3, ... Only numbers that continue
    the sequence are accepted (one gap allowed), which skips dates and section numbers."""
    cuts, expected = [], 1
    for m in _PARA_NUMBER.finditer(body):
        num = int(m.group(1))
        if not cuts:
            if num == 1:
                cuts.append((m.start(), num))
                expected = 2
            continue
        if num in (expected, expected + 1):
            cuts.append((m.start(), num))
            expected = num + 1
    return cuts


def _sentence_groups(body, words_per_group):
    groups, current, count = [], [], 0
    for sentence in _SENTENCE_END.split(body):
        words = sentence.split()
        if not words:
            continue
        current.append(sentence.strip())
        count += len(words)
        if count >= words_per_group:
            groups.append(" ".join(current))
            current, count = [], 0
    if current:
        groups.append(" ".join(current))
    return groups


def split_paragraphs(body, min_words=5, fallback_words=120):
    """(paragraphs, their numbers, used_fallback).

    Uses the printed paragraph numbers when the judgment has them; the text before
    paragraph 1 (cause title, appearances) is dropped. A judgment without numbers is
    cut into groups of sentences of about fallback_words words, numbered from 1.
    """
    body = (body or "").strip()
    if not body:
        return [], [], False
    cuts = _numbered_cuts(body)
    if len(cuts) >= 3:
        paragraphs, numbers = [], []
        for i, (pos, num) in enumerate(cuts):
            end = cuts[i + 1][0] if i + 1 < len(cuts) else len(body)
            para = body[pos:end].strip()
            if len(para.split()) >= min_words:
                paragraphs.append(para)
                numbers.append(num)
        if len(paragraphs) >= 3:
            return paragraphs, numbers, False
    paragraphs = [p for p in _sentence_groups(body, fallback_words) if len(p.split()) >= min_words]
    return paragraphs, list(range(1, len(paragraphs) + 1)), True
