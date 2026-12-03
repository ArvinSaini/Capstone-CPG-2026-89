"""Finding the statutes, Articles, offices and docket types a judgment cites."""
import re

_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:)\]])")
_SPACE_AFTER_OPEN = re.compile(r"([(\[])\s+")
_SPACED_HYPHEN = re.compile(r"\s*-\s*")
_SPACED_DOTS = re.compile(r"\b(?:[a-z]{1,2}\s*\.\s*){2,}")
_MULTI_SPACE = re.compile(r"\s+")


def normalize(text):
    """Lowercase, with spacing around punctuation tidied ("i . p . c ." -> "i.p.c.")."""
    text = text.lower()
    # keep one space after the abbreviation so it does not run into the next word
    text = _SPACED_DOTS.sub(lambda m: m.group(0).replace(" ", "") + " ", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN.sub(r"\1", text)
    text = _SPACED_HYPHEN.sub("-", text)
    return _MULTI_SPACE.sub(" ", text).strip()


# Words that come before an Act's name but are not part of it.
_STOP = ("the", "of", "under", "in", "and", "or", "by", "to", "said", "this",
         "that", "any", "such", "an", "a", "per", "vide", "with", "read")
# "of" and "and" can be inside a name (Prevention of Corruption Act).
_HARD_STOP = frozenset(_STOP) - {"of", "and"}

# An Act name is either "code of ... procedure", or up to six words ending in
# act / rules / regulations / ordinance / code, with an optional year.
_TAIL = r"(?:act|rules|regulations|ordinance|code(?!\s+of\s))"
_WORD = r"[a-z][a-z'&\-]*"
ACT_RE = re.compile(
    r"\b("
    r"code\s+of\s+(?:[a-z]+\s+){1,3}procedure"
    r"|(?:" + _WORD + r"\s+){0,6}?" + _TAIL +
    r")"
    r"(?:\s*,?\s*\(?\s*(1[89]\d\d|20\d\d)\s*\)?)?"
    r"\b")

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
_SHORT_NAME = {"ipc": "ipc", "crpc": "crpc", "cpc": "cpc", "niact": "ni act",
               "mvact": "mv act", "ndps": "ndps act", "pocso": "pocso act",
               "pmla": "pmla", "sarfaesi": "sarfaesi act", "ibc": "ibc",
               "uapa": "uapa", "tada": "tada", "pota": "pota", "idact": "id act"}

# Offices named in the cause title, e.g. "Commissioner of Income-Tax".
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
_OFFICE_NAME = {"tax": "tax office", "tax2": "tax office", "corporate": "corporate office"}

# How the case was filed: "criminal appeal", "civil appellate jurisdiction", "(crl.)".
# "criminal" counts only before a filing word, so "criminal conspiracy" is not matched.
_FILING = (r"(?:appellate jurisdiction|original jurisdiction|appeals?|"
           r"miscellaneous|revisions?|writ petitions?|petitions?|"
           r"reference|suits?|cases?)")
DOCKET_RE = re.compile(
    r"(?:"
    r"(?P<criminal>\bcriminal\s+" + _FILING + r"\b"
    r"|\(\s*crl\.?\s*\)"
    r"|\bcrl\.?\s*(?:a|m\.?c|rev\.?\s*p|o\.?p)?\.?\s*(?:no|nos)?\.?\s*(?=\d)"
    r"|\bspecial leave petition\s*\(\s*crl)"
    r"|(?P<civil>\bcivil\s+" + _FILING + r"\b"
    r"|\(\s*c\.?\s*\)\s*(?:no|nos)?\.?\s*(?=\d)"
    r"|\bspecial leave petition\s*\(\s*c\s*\))"
    r")")
_DOCKET_NAME = {"criminal": "criminal docket", "civil": "civil docket"}

# "article 14", "articles 14, 19 and 21", "article 226(2)"
ARTICLE_RE = re.compile(
    r"\barticles?\s+((?:\d{1,3}[a-z]?(?:\s*\(\d+\))?)"
    r"(?:\s*(?:,|and|&|to|/)\s*\d{1,3}[a-z]?(?:\s*\(\d+\))?)*)")
_ARTICLE_NUMBER = re.compile(r"(\d{1,3}[a-z]?)(?:\s*\(\d+\))?")


def _act_name(match):
    """The Act's name without the words that led up to it ("provisions of the ...")."""
    words = match.split()
    if words and words[0] == "code":
        return " ".join(words)
    last_stop = max((i for i, w in enumerate(words) if w in _HARD_STOP), default=-1)
    words = words[last_stop + 1:]
    while words and words[0] in ("of", "and"):
        words = words[1:]
    return " ".join(words)


def extract_citations(text):
    """[(kind, name), ...] with kind one of act, short, office, docket, article."""
    norm = normalize(text)
    out = []
    for m in ACT_RE.finditer(norm):
        name = _act_name(m.group(1))
        if not name or name in ("act", "code", "rules", "regulations", "ordinance"):
            continue
        year = m.group(2)
        out.append(("act", f"{name}, {year}" if year else name))
    for m in SHORT_FORM_RE.finditer(norm):
        out.append(("short", _SHORT_NAME[m.lastgroup]))
    for m in OFFICE_RE.finditer(norm):
        out.append(("office", _OFFICE_NAME[m.lastgroup]))
    for m in DOCKET_RE.finditer(norm):
        out.append(("docket", _DOCKET_NAME[m.lastgroup]))
    for m in ARTICLE_RE.finditer(norm):
        for number in _ARTICLE_NUMBER.findall(m.group(1)):
            out.append(("article", number))
    return out
