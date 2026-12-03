"""Which area of law a cited statute, Article, office or docket type belongs to."""
import re

AREAS = ("constitutional", "criminal", "civil", "tax", "service",
         "property", "family", "corporate", "arbitration", "consumer")

# Matched against the lowercase Act name with its year removed.
_STATUTES = {
    "criminal": [
        r"^(indian )?penal code",
        r"^code of criminal procedure",
        r"^criminal procedure code",
        r"^(indian )?evidence act",
        r"^arms act",
        r"^narcotic drugs",
        r"^prevention of corruption act",
        r"^pc act$",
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
        r"^conservation of foreign exchange",
        r"^exchange and prevention of smuggling",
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
        r"^people act",
        r"^right to information act",
        r"^information act",
        r"^protection of human rights act",
        r"^scheduled castes and scheduled tribes",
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
        r"^(right to fair compensation|rehabilitation and resettlement)",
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
        r"^securitisation and reconstruction",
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
        r"^conciliation act",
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

# When a name could match two areas, the area listed first wins.
_AREA_ORDER = ("arbitration", "criminal", "tax", "service", "family",
               "property", "corporate", "consumer", "constitutional", "civil")
_COMPILED = {area: [re.compile(p) for p in patterns] for area, patterns in _STATUTES.items()}

_SHORT = {
    "ipc": "criminal", "crpc": "criminal", "ndps act": "criminal",
    "pocso act": "criminal", "tada": "criminal", "pota": "criminal",
    "uapa": "criminal", "pmla": "criminal",
    "cpc": "civil",
    "id act": "service",
    "ni act": "corporate", "sarfaesi act": "corporate", "ibc": "corporate",
    "mv act": "consumer",
}

# Articles that show the case is about a constitutional right.
_RIGHTS_ARTICLES = frozenset({
    "12", "13", "14", "15", "16", "17", "18",
    "19", "20", "21", "21a", "22", "23", "24",
    "25", "26", "27", "28", "29", "30",
    "31", "300a",
    "38", "39", "39a", "41", "42", "43", "44", "45", "46",
    "243", "245", "246", "254", "265", "286",
    "356", "370",
})
_SERVICE_ARTICLES = frozenset({"309", "310", "311", "312", "320"})
# Articles that only say how the case reached the court (writs, appeals): no area.
_PROCEDURAL_ARTICLES = frozenset({
    "32", "131", "132", "133", "134", "136", "137", "139a",
    "141", "142", "143", "144", "226", "227",
})

_OFFICE = {"tax office": "tax", "corporate office": "corporate"}
# Matters of every kind are filed as civil appeals, so only the criminal docket counts.
_DOCKET = {"criminal docket": "criminal", "civil docket": None}

_YEAR = re.compile(r",\s*(1[89]\d\d|20\d\d)$")


def area_of_article(number):
    number = number.lower()
    if number in _PROCEDURAL_ARTICLES:
        return None
    if number in _SERVICE_ARTICLES:
        return "service"
    if number in _RIGHTS_ARTICLES:
        return "constitutional"
    return None


def area_of_citation(kind, name):
    """The area of law one citation points to, or None."""
    if kind == "short":
        return _SHORT.get(name)
    if kind == "article":
        return area_of_article(name)
    if kind == "office":
        return _OFFICE.get(name)
    if kind == "docket":
        return _DOCKET.get(name)
    if kind != "act":
        return None
    name = _YEAR.sub("", name)
    for area in _AREA_ORDER:
        for pattern in _COMPILED[area]:
            if pattern.search(name):
                return area
    return None
