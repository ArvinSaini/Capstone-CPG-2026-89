"""Find statute / Article citations in judgment text.

Shared by the corpus scan, the labeler and the masker so they agree on what
counts as a citation.
"""
import re

_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:)\]])")
_SPACE_AFTER_OPEN = re.compile(r"([(\[])\s+")
_SPACED_HYPHEN = re.compile(r"\s*-\s*")
_SPACED_DOTS = re.compile(r"\b(?:[a-z]{1,2}\s*\.\s*){2,}")   # "i . p . c ." -> "i.p.c."
_MULTI_SPACE = re.compile(r"\s+")


def normalize(text):
    text = text.lower()
    # keep one space after the final dot so the abbreviation doesn't fuse with the next word
    text = _SPACED_DOTS.sub(lambda m: m.group(0).replace(" ", "") + " ", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN.sub(r"\1", text)
    text = _SPACED_HYPHEN.sub("-", text)
    return _MULTI_SPACE.sub(" ", text).strip()


# Words that may precede an Act name and must not be swallowed into it.
_STOP = ("the", "of", "under", "in", "and", "or", "by", "to", "said", "this",
         "that", "any", "such", "an", "a", "per", "vide", "with", "read")
_STOP_RE = "|".join(_STOP)

# An Act name: either "code of <1-3 words> procedure" or 1-6 words ending in
# act/rules/regulations/ordinance/code, with an optional year. Leading context
# words are stripped afterwards by _clean_act_name.
# 'code' only counts as a tail when not followed by 'of', so that
# "code of civil procedure" falls to the dedicated branch.
_TAIL = r"(?:act|rules|regulations|ordinance|code(?!\s+of\s))"
# No '.' in words: an Act name never spans a sentence boundary or abbreviation.
_WORD = r"[a-z][a-z'&\-]*"
ACT_RE = re.compile(
    r"\b("
    r"code\s+of\s+(?:[a-z]+\s+){1,3}procedure"                  # code of civil/criminal procedure
    r"|(?:" + _WORD + r"\s+){0,6}?" + _TAIL +                   # generic: up to 6 words + tail
    r")"
    r"(?:\s*,?\s*\(?\s*(1[89]\d\d|20\d\d)\s*\)?)?"              # optional year
    r"\b")

# Common short forms (dots/spaces already handled by normalize()).
SHORT_FORM_RE = re.compile(
    r"\b(?:"
    r"(?P<ipc>i\.?p\.?c\.?)|"
    r"(?P<crpc>cr\.?p\.?c\.?)|"
    r"(?P<cpc>c\.?p\.?c\.?)|"
    r"(?P<niact>n\.?i\.?\s*act)|"
    r"(?P<mvact>m\.?v\.?\s*act)|"
    r"(?P<ndps>ndps\s*act)|"
    r"(?P<pocso>pocso\s*act)|"
    r"(?P<pmla>pmla)|"
    r"(?P<sarfaesi>sarfaesi\s*act)|"
    r"(?P<ibc>i\.?b\.?c\.?)|"
    r"(?P<uapa>uapa)|"
    r"(?P<tada>tada)|"
    r"(?P<pota>pota)|"
    r"(?P<idact>i\.?d\.?\s*act)"
    r")\b")
_SHORT_CANON = {"ipc": "ipc", "crpc": "crpc", "cpc": "cpc", "niact": "ni act",
                "mvact": "mv act", "ndps": "ndps act", "pocso": "pocso act",
                "pmla": "pmla", "sarfaesi": "sarfaesi act", "ibc": "ibc",
                "uapa": "uapa", "tada": "tada", "pota": "pota", "idact": "id act"}

# Institutional litigants ("Commissioner of Income-Tax") give the area away
# like a statute does, so they are masked too. Only unambiguous offices are listed.
OFFICE_RE = re.compile(
    r"\b(?:"
    r"(?P<tax>(?:commissioner|collector|director|deputy commissioner|"
    r"assistant commissioner|additional commissioner|"
    r"commissioner of)?\s*"
    r"(?:income[- ]?tax|wealth[- ]?tax|gift[- ]?tax|expenditure[- ]?tax|"
    r"agricultural income[- ]?tax|central excise|customs|sales tax)\s+"
    r"(?:officer|commissioner|collector|department|appellate tribunal))"
    r"|(?P<tax2>(?:commissioner|collector|director)\s+of\s+"
    r"(?:income[- ]?tax|wealth[- ]?tax|gift[- ]?tax|expenditure[- ]?tax|"
    r"agricultural income[- ]?tax|central excise|customs|sales tax))"
    r"|(?P<corporate>registrar of companies|official liquidator)"
    r")\b")
_OFFICE_CANON = {"tax": "tax office", "tax2": "tax office",
                 "corporate": "corporate office"}

# Docket / jurisdiction markers from the caption ("criminal appeal", "civil appeal").
# Only docket phrases are matched: 'criminal' must be followed by a filing word,
# so substantive uses like "criminal conspiracy" are left alone.
_FILING = (r"(?:appellate jurisdiction|original jurisdiction|appeals?|"
           r"miscellaneous|revisions?|writ petitions?|petitions?|"
           r"reference|suits?|cases?)")
# No leading \b on the whole group: some alternatives begin with '(',
# which is not a word character.
DOCKET_RE = re.compile(
    r"(?:"
    r"(?P<criminal>\bcriminal\s+" + _FILING + r"\b"
    r"|\(\s*crl\.?\s*\)"                       # "(crl.)" docket suffix
    r"|\bcrl\.?\s*(?:a|m\.?c|rev\.?\s*p|o\.?p)?\.?\s*(?:no|nos)?\.?\s*(?=\d)"
    r"|\bspecial leave petition\s*\(\s*crl)"
    r"|(?P<civil>\bcivil\s+" + _FILING + r"\b"
    r"|\(\s*c\.?\s*\)\s*(?:no|nos)?\.?\s*(?=\d)"   # "(c) nos. 6177"
    r"|\bspecial leave petition\s*\(\s*c\s*\))"
    r")")
_DOCKET_CANON = {"criminal": "criminal docket", "civil": "civil docket"}

# "article 14", "articles 14, 19 and 21", "article 21a", "article 226(2)"
ARTICLE_RE = re.compile(
    r"\barticles?\s+((?:\d{1,3}[a-z]?(?:\s*\(\d+\))?)"
    r"(?:\s*(?:,|and|&|to|/)\s*\d{1,3}[a-z]?(?:\s*\(\d+\))?)*)")
# Article numbers within a match; the "(clause)" is consumed so "22 (2)" gives only "22".
_ART_NUM_RE = re.compile(r"(\d{1,3}[a-z]?)(?:\s*\(\d+\))?")


# Stop words that never appear inside a real Act name. 'of' and 'and' are
# excluded because they do ("prevention of corruption act").
_HARD_STOP = frozenset(_STOP) - {"of", "and"}


def _clean_act_name(name):
    """Strip leading context words: cut after the last hard stop word,
    then drop any dangling leading 'of'/'and'."""
    words = name.split()
    if words and words[0] == "code":
        return " ".join(words)
    last_hard = max((i for i, w in enumerate(words) if w in _HARD_STOP), default=-1)
    words = words[last_hard + 1:]
    while words and words[0] in ("of", "and"):
        words = words[1:]
    return " ".join(words)


def extract_citations(text, with_spans=False):
    """Return citations found in text as (kind, canonical) tuples.

    With with_spans=True each tuple also carries (start, end) in
    normalized-text coordinates.
    """
    norm = normalize(text)
    out = []

    for m in ACT_RE.finditer(norm):
        raw = m.group(1)
        name = _clean_act_name(raw)
        if not name or name in ("act", "code", "rules", "regulations", "ordinance"):
            continue
        year = m.group(2)
        canon = f"{name}, {year}" if year else name
        # span starts at the Act name, not at the swallowed context words
        start = m.start(1) + (len(raw) - len(name)) if raw.endswith(name) else m.start(1)
        # the year group ends in \s*; trim it so the mask token doesn't fuse with the next word
        end = m.end()
        while end > start and norm[end - 1].isspace():
            end -= 1
        out.append(("act", canon, (start, end)))

    for m in SHORT_FORM_RE.finditer(norm):
        key = m.lastgroup
        out.append(("short", _SHORT_CANON[key], (m.start(), m.end())))

    for m in OFFICE_RE.finditer(norm):
        out.append(("office", _OFFICE_CANON[m.lastgroup], (m.start(), m.end())))

    for m in DOCKET_RE.finditer(norm):
        out.append(("docket", _DOCKET_CANON[m.lastgroup], (m.start(), m.end())))

    for m in ARTICLE_RE.finditer(norm):
        for num in _ART_NUM_RE.findall(m.group(1)):
            out.append(("article", num, (m.start(), m.end())))

    if with_spans:
        return out
    return [(k, c) for k, c, _ in out]
