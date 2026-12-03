"""Sentence handling for the role corpus."""
import re

ABBREVIATIONS = {
    "no", "nos", "v", "vs", "sec", "secs", "s", "ss", "art", "arts", "cl", "para", "paras",
    "mr", "mrs", "ms", "dr", "sh", "smt", "shri", "km", "ltd", "co", "pvt", "inc", "corpn",
    "m/s", "etc", "viz", "ie", "eg", "i.e", "e.g", "p", "pp", "r", "o", "ord", "j", "jj",
    "cj", "hon'ble", "cr", "crl", "cri", "civ", "govt", "deptt", "dept", "ors", "anr",
    "st", "a.i.r", "air", "scc", "scr", "vol", "ch", "sub", "w.e.f", "approx", "illus",
    "u/s", "r/w", "addl", "asstt", "dy", "supdt", "mfg", "bros", "w.p", "s.l.p", "slp",
}
_BLOCK = re.compile(r"\n[ \t\r\f\v]*\n")
_END = re.compile(r"[.?!][\"')\]]*(?=\s+[\"'(\[]?[A-Z0-9])")
_TOKEN = re.compile(r"([A-Za-z0-9'/&]+(?:\.[A-Za-z0-9'/&]+)*)$")


def _blocks(text):
    start = 0
    for m in _BLOCK.finditer(text):
        yield start, m.start()
        start = m.end()
    yield start, len(text)


def _is_boundary(text, sent_start, dot):
    if text[dot] != ".":
        return True
    m = _TOKEN.search(text, sent_start, dot)
    if m is None or m.end() != dot:
        return True
    token = m.group(1)
    low = token.lower()
    if low in ABBREVIATIONS or (len(token) == 1 and token.isalpha()):
        return False
    if token.isdigit() and len(token) <= 3 and not text[sent_start:m.start()].strip():
        return False
    return True


def _trimmed(text, s, e):
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return (s, e) if e > s else None


def split_sentences(text):
    spans = []
    for b_start, b_end in _blocks(text):
        sent_start = b_start
        while sent_start < b_end and text[sent_start].isspace():
            sent_start += 1
        for m in _END.finditer(text, b_start, b_end):
            if m.start() < sent_start or not _is_boundary(text, sent_start, m.start()):
                continue
            span = _trimmed(text, sent_start, m.end())
            if span:
                spans.append(span)
            sent_start = m.end()
            while sent_start < b_end and text[sent_start].isspace():
                sent_start += 1
        span = _trimmed(text, sent_start, b_end)
        if span:
            spans.append(span)
    return spans
