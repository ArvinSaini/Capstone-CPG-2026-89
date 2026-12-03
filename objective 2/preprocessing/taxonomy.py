"""Statute -> area-of-law dictionary for multi-label issue identification.

The patterns were chosen from the surface forms found in a scan of the corpus.

Two separate jobs:
  * area_of_citation / area_of_article -> labels (what the document is about)
  * is_maskable                        -> masking (what is hidden from the model)
A statute with a year that we do not model gets no label but is still masked;
generic phrases ("overt act", "these rules") are neither labelled nor masked.
"""
import re

AREAS = ("constitutional", "criminal", "civil", "tax", "service",
         "property", "family", "corporate", "arbitration", "consumer")

# area -> list of regexes, matched against the canonical name from
# extract_citations (lowercase, ", YYYY" suffix when present). Across areas
# the first match wins, in the order given by _AREA_ORDER.

_STATUTES = {
    "criminal": [
        r"^(indian )?penal code",
        r"^code of criminal procedure",
        r"^criminal procedure code",
        r"^(indian )?evidence act",
        r"^arms act",
        r"^narcotic drugs",
        r"^prevention of corruption act",
        r"^pc act$",                                    # Prevention of Corruption
        r"^protection of children from sexual offences",
        r"^prevention of money[- ]laundering",
        r"^unlawful activities",
        r"^terrorist and disruptive",
        r"^juvenile justice act",
        r"^probation of offenders act",
        r"^dowry prohibition act",
        r"^immoral traffic",
        r"^essential commodities act",
        r"^prevention of food adulteration",
        r"^conservation of foreign exchange",           # COFEPOSA
        r"^exchange and prevention of smuggling",       # COFEPOSA
        r"^national security act",
        r"^explosives? (substances )?act",
        r"^prevention of damage to public property",
    ],
    "civil": [
        r"^code of civil procedure",
        r"^civil procedure code",
        r"^limitation act",
        r"^(indian )?contract act",
        r"^specific relief act",
        r"^(indian )?easements? act",
        r"^court fees act",
        r"^suits valuation act",
        r"^civil courts act",
        r"^contempt of courts act",
        r"^(indian )?partnership act",
        r"^sale of goods act",
        r"^tort",
    ],
    "constitutional": [
        r"^government of india act",
        r"^representation of the people act",
        r"^people act",                                 # truncated form
        r"^right to information act",
        r"^information act",                            # truncated RTI form
        r"^protection of human rights act",
        r"^scheduled castes and scheduled tribes",      # atrocities/reservation
        r"^citizenship act",
        r"^official languages? act",
    ],
    "tax": [
        r"^(indian )?income[- ]tax act",
        r"^it act$",
        r"^customs act",
        r"^central excises? (and salt )?act",
        r"^central excise rules",
        r"^(central )?sales tax act",
        r"^finance act",
        r"^wealth[- ]tax act",
        r"^gift[- ]tax act",
        r"^estate duty act",
        r"^expenditure[- ]tax act",
        r"^service tax",
        r"^value added tax",
        r"^goods and services tax",
        r"^cgst act", r"^sgst act", r"^igst act",
        r"^foreign exchange (regulation|management) act",
        r"^tariff act",
    ],
    "service": [
        r"^industrial disputes act",
        r"^industrial employment",
        r"^factories act",
        r"^minimum wages act",
        r"^payment of (wages|gratuity|bonus) act",
        r"^employees'? (state insurance|provident fund)",
        r"^workmen'?s compensation act",
        r"^recruitment rules",
        r"^service rules",
        r"^fundamental rules",
        r"^central civil services",
        r"^army act", r"^navy act", r"^air force act",
        r"^administrative tribunals act",
        r"^trade unions? act",
        r"^contract labour",
        r"^apprentices act",
        r"^maternity benefit act",
        r"^equal remuneration act",
    ],
    "property": [
        r"^land acquisition act",
        r"^(right to fair compensation|rehabilitation and resettlement)",  # 2013 Act
        r"^transfer of property act",
        r"^registration act",
        r"^(delhi )?rent control act",
        r"^drc act$",
        r"^rent act$",
        r"^rent restriction act",
        r"^slum areas",
        r"^urban land \(ceiling",
        r"^land reforms? act",
        r"^tenancy act",
        r"^land revenue (code|act)",
        r"^(delhi )?development act",
        r"^municipal corporation act",
        r"^dmc act$",
        r"^apartment ownership",
        r"^partition act",
    ],
    "family": [
        r"^hindu marriage act",
        r"^hindu succession act",
        r"^(indian )?succession act",
        r"^hindu (minority|adoptions?|guardianship)",
        r"^special marriage act",
        r"^guardians and wards act",
        r"^protection of women from domestic violence",
        r"^muslim (women|personal law)",
        r"^(indian )?divorce act",
        r"^parsi marriage",
        r"^family courts act",
        r"^maintenance and welfare of parents",
    ],
    "corporate": [
        r"^(indian )?companies act",
        r"^negotiable instruments act",
        r"^securitisation and reconstruction",          # SARFAESI
        r"^sarfaesi act$",
        r"^recovery of debts",
        r"^insolvency and bankruptcy code",
        r"^(provincial )?insolvency act",
        r"^securities (and exchange board|contracts)",
        r"^sebi act",
        r"^competition act",
        r"^monopolies and restrictive",
        r"^chartered accountants act",
        r"^societies registration act",
        r"^co[- ]?operative societies act",
        r"^banking regulation act",
        r"^reserve bank of india act",
        r"^patents act", r"^trade marks? act", r"^copyright act",
        r"^designs act",
    ],
    "arbitration": [
        r"^arbitration and conciliation act",
        r"^arbitration act",
        r"^conciliation act",                           # truncated form
    ],
    "consumer": [
        r"^motor vehicles act",
        r"^consumer protection act",
        r"^insurance act",
        r"^carriage by (air|road)",
        r"^railways act",
        r"^electricity act",
        r"^telegraph act",
    ],
}

# Tie-breaks for ambiguous names: an area listed earlier wins.
_AREA_ORDER = ("arbitration", "criminal", "tax", "service", "family",
               "property", "corporate", "consumer", "constitutional", "civil")

_COMPILED = {area: [re.compile(p) for p in _STATUTES[area]] for area in _STATUTES}

# Short forms
_SHORT = {
    "ipc": "criminal", "crpc": "criminal", "ndps act": "criminal",
    "pocso act": "criminal", "tada": "criminal", "pota": "criminal",
    "uapa": "criminal", "pmla": "criminal",
    "cpc": "civil",
    "id act": "service",
    "ni act": "corporate", "sarfaesi act": "corporate", "ibc": "corporate",
    "mv act": "consumer",
}

# Substantive articles: the case is about a constitutional right.
SUBSTANTIVE_ARTICLES = frozenset({
    "12",                       # definition of 'State'
    "13", "14", "15", "16", "17", "18",
    "19", "20", "21", "21a", "22", "23", "24",
    "25", "26", "27", "28", "29", "30",
    "31", "300a",               # property (31 pre-1978, 300A after)
    "38", "39", "39a", "41", "42", "43", "44", "45", "46",   # directive principles
    "243", "245", "246", "254", "265", "286",                # legislative competence / tax
    "356", "370",
})
# Service law expressed through the Constitution.
_SERVICE_ARTICLES = frozenset({"309", "310", "311", "312", "320"})

# Procedural articles: how the case reached the court (writ, SLP). Never a label.
PROCEDURAL_ARTICLES = frozenset({
    "32", "131", "132", "133", "134", "136", "137", "139a",
    "141", "142", "143", "144", "226", "227",
})

# Institutional litigants from the case caption (see citations.OFFICE_RE).
_OFFICE = {"tax office": "tax", "corporate office": "corporate"}

# Docket / jurisdiction markers (see citations.DOCKET_RE). A "criminal appeal"
# is subject-specific, but a "civil appeal" is the residual category (tax,
# service, property and arbitration matters all arrive as civil appeals), so
# the civil docket gives no label. It is still masked.
_DOCKET = {"criminal docket": "criminal", "civil docket": None}

# Auxiliary statutes are cited incidentally in every kind of case (CPC for
# procedure, Limitation Act for delay), so two citations are needed. Everything
# else is area-defining and one citation is enough. The CrPC is area-defining
# because criminal procedure applies only to criminal cases.
_AUXILIARY_PATTERNS = [
    r"^code of civil procedure", r"^civil procedure code",
    r"^limitation act",
    r"^(indian )?evidence act",          # used in civil trials too
    r"^general clauses act",
    r"^court fees act",
    r"^(indian )?contract act",          # incidental in most commercial disputes
    r"^registration act",
    r"^specific relief act",
    r"^suits valuation act",
]
_AUXILIARY_RE = [re.compile(p) for p in _AUXILIARY_PATTERNS]

_ACT_YEAR_RE = re.compile(r",\s*(1[89]\d\d|20\d\d)$")


def is_auxiliary(kind, canonical):
    """True when one citation is too weak to label (see _AUXILIARY_PATTERNS).
    Constitutional Articles count as auxiliary too."""
    if kind in ("article", "docket"):
        return True
    if kind == "short":
        return canonical == "cpc"             # 'crpc' is area-defining
    if kind != "act":
        return False
    name = _ACT_YEAR_RE.sub("", canonical)
    return any(p.search(name) for p in _AUXILIARY_RE)


def area_of_citation(kind, canonical):
    """Return the area of law for one citation, or None if it carries none."""
    if kind == "short":
        return _SHORT.get(canonical)
    if kind == "article":
        return area_of_article(canonical)
    if kind == "office":
        return _OFFICE.get(canonical)
    if kind == "docket":
        return _DOCKET.get(canonical)
    if kind != "act":
        return None
    name = _ACT_YEAR_RE.sub("", canonical)      # ignore the year
    for area in _AREA_ORDER:
        for pat in _COMPILED[area]:
            if pat.search(name):
                return area
    return None


def area_of_article(number):
    """Area for a Constitutional Article, or None."""
    number = number.lower()
    if number in PROCEDURAL_ARTICLES:
        return None
    if number in _SERVICE_ARTICLES:
        return "service"
    if number in SUBSTANTIVE_ARTICLES:
        return "constitutional"
    return None


def is_maskable(kind, canonical):
    """Should this citation be hidden from the model?

    Masked: every Article, short form, office and docket marker, every
    dictionary statute, and any Act name carrying a year. Generic phrases
    ("overt act", "these rules") are not masked.
    """
    if kind in ("article", "short", "office", "docket"):
        return True
    if kind != "act":
        return False
    if _ACT_YEAR_RE.search(canonical):
        return True
    return area_of_citation("act", canonical) is not None
