"""Reading a judgment PDF: its text, its stored title, the outcome it states, and the
word chunks the outcome and areas models read."""
import re

import numpy as np
import pymupdf

MIN_TEXT_CHARS = 50


class NoText(ValueError):
    pass

_ALLOWED = [
    r"appeal\s+allowed\.", r"appeals\s+allowed\.", r"petition\s+allowed\.",
    r"petitions\s+allowed\.", r"appeal\s+accepted\.", r"appeals\s+accepted\.",
    r"petition\s+accepted\.", r"petitions\s+accepted\.",
    r"appeal\s+partly\s+allowed\.", r"appeals\s+partly\s+allowed\.",
]
_DISMISSED = [
    r"appeal\s+dismissed\.", r"appeals\s+dismissed\.", r"petition\s+dismissed\.",
    r"petitions\s+dismissed\.", r"appeal\s+rejected\.", r"appeals\s+rejected\.",
    r"petition\s+rejected\.", r"petitions\s+rejected\.",
    r"appeal\s+disposed\.", r"appeals\s+disposed\.",
    r"petition\s+disposed\.", r"petitions\s+disposed\.",
]
_SUBJECT = r"\b(appeal|petition|appeals|petitions)\b"
_NEGATION = r"\b(not|no)\b"
_ALLOW_WORDS = r"\b(allowed|accepted|granted|succeeded|succeeds|in favour of|favor of)\b"
_DISMISS_WORDS = r"\b(dismissed|rejected|disposed|failed|fails|upheld|affirmed|lacks merit|devoid of merit)\b"


def extract_text(pdf_path):
    """All page text of the PDF, or "" if it cannot be read."""
    text = ""
    try:
        doc = pymupdf.open(pdf_path)
        for page in doc:
            page_text = page.get_text()
            if page_text:
                text += page_text + "\n"
        doc.close()
    except Exception:
        pass
    return text.strip()


def pdf_title(pdf_path):
    """The title stored in the PDF's metadata, if any."""
    try:
        with pymupdf.open(pdf_path) as doc:
            return (doc.metadata or {}).get("title") or None
    except Exception:
        return None


def stated_outcome(text):
    """1 if the judgment's closing words allow the appeal, 0 if they dismiss it, -1 if
    it does not say."""
    tail = text[-500:].lower() if len(text) > 500 else text.lower()
    for pattern in _ALLOWED:
        if re.search(pattern, tail):
            return 1
    for pattern in _DISMISSED:
        if re.search(pattern, tail):
            return 0

    tail = text[-3000:].lower() if len(text) > 3000 else text.lower()
    sentences = [s for s in re.split(r"\.\s+", tail) if len(s) > 10]
    sentences.reverse()
    for sentence in sentences[:20]:
        if not re.search(_SUBJECT, sentence):
            continue
        allowed = bool(re.search(_ALLOW_WORDS, sentence))
        dismissed = bool(re.search(_DISMISS_WORDS, sentence))
        if re.search(_NEGATION, sentence) and (allowed or dismissed):
            continue
        if allowed and not dismissed:
            return 1
        if dismissed and not allowed:
            return 0
    return -1


def closing_words(text):
    """(1 or 0, the quoted words) for the place where the judgment states its outcome,
    or None."""
    tail = text[-500:] if len(text) > 500 else text
    for label, patterns in ((1, _ALLOWED), (0, _DISMISSED)):
        for pattern in patterns:
            m = re.search(pattern, tail, re.IGNORECASE)
            if m:
                return label, " ".join(m.group(0).split())
    tail = text[-3000:] if len(text) > 3000 else text
    sentences = [s for s in re.split(r"\.\s+", tail) if len(s) > 10]
    for s in reversed(sentences[-20:] if len(sentences) > 20 else sentences):
        if not re.search(_SUBJECT, s, re.I):
            continue
        allowed = bool(re.search(_ALLOW_WORDS, s, re.I))
        dismissed = bool(re.search(_DISMISS_WORDS, s, re.I))
        if re.search(_NEGATION, s, re.I) and (allowed or dismissed):
            continue
        if allowed != dismissed:
            quote = " ".join(s.split())
            return (1 if allowed else 0), (quote if len(quote) <= 240 else "…" + quote[-239:])
    return None


def split_chunks(text, max_chunks, chunk_size=400):
    """Cut the text into chunks of chunk_size words, in document order. A judgment with
    more than max_chunks keeps its first 2, its last 5 and evenly spaced ones between."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    if len(chunks) <= max_chunks:
        return chunks

    first, last = 2, 5
    middle = []
    if len(chunks) - last > first and max_chunks - first - last > 0:
        seen = set()
        for idx in np.linspace(first, len(chunks) - last - 1, max_chunks - first - last, dtype=int):
            if idx not in seen:
                seen.add(idx)
                middle.append(chunks[idx])
    selected = list(dict.fromkeys(chunks[:first] + middle + chunks[-last:]))
    return selected[:max_chunks]
