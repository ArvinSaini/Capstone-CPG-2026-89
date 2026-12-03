"""The case title ("A vs B on 26 November, 1976"), read from the PDF itself."""
import re

_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"]
_VS = r"(?:vs\.?|v\.|v/s\.?|versus)"
_DATE = r"\d{1,2}\s+[A-Za-z]+,?\s+\d{4}"
_TITLE_RE = re.compile(rf"^\s*(?P<a>.+?)\s+{_VS}\s+(?P<b>.+?)(?:\s+on\s+(?P<d>{_DATE}))?\s*$", re.I)
_SCR_RE = re.compile(rf"PETITIONER:\s*(?P<a>.+?)\s+{_VS}\s+RESPONDENT:\s*(?P<b>.+?)\s+DATE OF JUDGMENT:?\s*"
                     r"(?P<d>\d{1,2})/(?P<m>\d{1,2})/(?P<y>\d{4})", re.I)
_VS_LINE = re.compile(rf"[-\s]*{_VS}[-\s]*", re.I)
_ROLE_RE = re.compile(r"\s*(?:\.{2,}|\s)\s*(?P<role>appellants?|petitioners?|applicants?|plaintiffs?|"
                      r"respondents?|defendants?)\s*(?:\(s\))?\s*$", re.I)
_SKIP_RE = re.compile(r"^(?:through|advocates?|counsel|mr\.|ms\.|mrs\.|dr\.)\b", re.I)


def _plausible(name):
    return 2 <= len(name) <= 160 and sum(c.isalpha() for c in name) >= 2


def _tidy(name):
    """Single spaces; names in capitals become Title Case, initials like U.P. stay."""
    name = " ".join(name.split()).strip(" ,:;-")
    letters = [c for c in name if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        words = []
        for w in name.split(" "):
            if re.fullmatch(r"(?:[A-Z]\.){2,}[A-Z]?\.?,?", w):
                words.append(w)
            elif re.fullmatch(r"M/S\.?,?", w):
                words.append("M/s" + w[3:])
            else:
                words.append(w[:1] + w[1:].lower())
        name = " ".join(words)
    return name


def _date_words(text):
    m = re.match(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", text)
    return f"{int(m[1])} {m[2]}, {m[3]}" if m else None


def _title(a, b, date=None):
    return f"{_tidy(a)} vs {_tidy(b)}" + (f" on {date}" if date else "")


def _party(lines, i, step):
    """The party named next to a "versus" line, and its role if one is printed."""
    j = i + step
    for _ in range(6):
        if not 0 <= j < len(lines):
            return None, None
        line = lines[j]
        if line and not _SKIP_RE.match(line):
            m = _ROLE_RE.search(line)
            name = line[:m.start()] if m else line
            role = m["role"].lower().rstrip("s").capitalize() if m else None
            return (name if _plausible(name.strip(" .")) else None), role
        j += step
    return None, None


def case_title(text, pdf_title=None):
    """{"title", "roles", "source"}, or None if the parties cannot be found.

    Tried in order: the title stored in the PDF, the first lines of the text, the
    PETITIONER / RESPONDENT block of older reports, and a "X ... versus ... Y" cause title.
    """
    roles = ["Appellant", "Respondent"]
    m = _TITLE_RE.match(pdf_title or "")
    if m and _plausible(m["a"]) and _plausible(m["b"]):
        date = _date_words(m["d"]) if m["d"] else None
        return {"title": _title(m["a"], m["b"], date), "roles": roles, "source": "pdf-title"}

    start = (text or "")[:6000]
    lines = [line.strip() for line in start.splitlines()]
    head = [line for line in lines if line][:3]
    for k in range(1, len(head) + 1):
        m = _TITLE_RE.match(" ".join(head[:k]))
        if m and m["d"] and _plausible(m["a"]) and _plausible(m["b"]):
            return {"title": _title(m["a"], m["b"], _date_words(m["d"])), "roles": roles,
                    "source": "first-line"}

    m = _SCR_RE.search(" ".join(start.split()))
    if m and _plausible(m["a"]) and _plausible(m["b"]):
        date = f"{int(m['d'])} {_MONTHS[int(m['m']) - 1]}, {m['y']}" if 1 <= int(m["m"]) <= 12 else None
        return {"title": _title(m["a"], m["b"], date), "roles": roles, "source": "cause-title"}

    for i, line in enumerate(lines):
        if _VS_LINE.fullmatch(line):
            a, role_a = _party(lines, i, -1)
            b, role_b = _party(lines, i, +1)
            if a and b and (role_a or role_b):
                return {"title": _title(a, b), "roles": [role_a or "Appellant", role_b or "Respondent"],
                        "source": "cause-title"}
    return None
