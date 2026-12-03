"""Split a judgment into its headnote and body, and the body into paragraphs."""
import re

_HEAD_RE = re.compile(r"\bHEADNOTE\s*:", re.IGNORECASE)
_JUDG_RE = re.compile(
    r"\bJUDGMENT\s*:|\bJ\s+U\s+D\s+G\s+M\s+E\s+N\s+T\b\s*:?", re.IGNORECASE)

_PARA_NUM_RE = re.compile(r"(?:(?<=\s)|^)(\d{1,3})\s*\.(?=\s)")

_SENT_SPLIT_RE = re.compile(r"(?<=[.;?])\s+")


def split_headnote(text):
    if not text:
        return None, ""
    head = _HEAD_RE.search(text)
    if head is None:
        judg = _JUDG_RE.search(text)
        body = text[judg.end():] if judg else text
        return None, body.strip()
    judg = _JUDG_RE.search(text, head.end())
    if judg is None:
        return None, text.strip()
    headnote = text[head.end():judg.start()].strip()
    body = text[judg.end():].strip()
    return headnote, body


def has_usable_headnote(headnote, min_chars):
    return headnote is not None and len(headnote) >= min_chars


def _numbered_cuts(body):
    cuts, expected = [], 1
    for m in _PARA_NUM_RE.finditer(body):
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


def _fallback_paragraphs(body, fallback_words):
    paras, current, count = [], [], 0
    for sent in _SENT_SPLIT_RE.split(body):
        words = sent.split()
        if not words:
            continue
        current.append(sent.strip())
        count += len(words)
        if count >= fallback_words:
            paras.append(" ".join(current))
            current, count = [], 0
    if current:
        paras.append(" ".join(current))
    return paras


def split_paragraphs(body, min_words=5, fallback_words=120):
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
    paras = [p for p in _fallback_paragraphs(body, fallback_words)
             if len(p.split()) >= min_words]
    return paras, list(range(1, len(paras) + 1)), True
