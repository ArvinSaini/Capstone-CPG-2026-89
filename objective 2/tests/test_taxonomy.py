"""Tests for preprocessing/taxonomy.py, the statute -> area-of-law dictionary.
The inputs are surface forms found in the corpus scan, including noise phrases."""
import pytest

from preprocessing.taxonomy import (AREAS, PROCEDURAL_ARTICLES, SUBSTANTIVE_ARTICLES,
                          area_of_article, area_of_citation)


def test_areas_are_the_agreed_ten():
    assert AREAS == ("constitutional", "criminal", "civil", "tax", "service",
                     "property", "family", "corporate", "arbitration",
                     "consumer")


# surface-form variants

@pytest.mark.parametrize("name,area", [
    # spelling variants of the same statutes found in the corpus
    ("income tax act, 1961", "tax"),
    ("income-tax act", "tax"),
    ("income tax act", "tax"),
    ("indian income-tax act, 1922", "tax"),
    ("it act", "tax"),
    ("customs act, 1962", "tax"),
    ("central excises and salt act, 1944", "tax"),
    ("central sales tax act, 1956", "tax"),

    ("code of criminal procedure", "criminal"),
    ("code of criminal procedure, 1973", "criminal"),
    ("criminal procedure code", "criminal"),
    ("code of criminal procedure, 1898", "criminal"),
    ("indian evidence act, 1872", "criminal"),
    ("evidence act", "criminal"),
    ("arms act, 1959", "criminal"),
    ("narcotic drugs and psychotropic substances act, 1985", "criminal"),
    ("prevention of corruption act, 1988", "criminal"),
    ("pc act", "criminal"),

    ("code of civil procedure", "civil"),
    ("civil procedure code, 1908", "civil"),
    ("limitation act, 1963", "civil"),
    ("indian contract act, 1872", "civil"),
    ("specific relief act", "civil"),

    ("industrial disputes act, 1947", "service"),
    ("minimum wages act", "service"),
    ("recruitment rules", "service"),

    ("land acquisition act, 1894", "property"),
    ("transfer of property act, 1882", "property"),
    ("delhi rent control act, 1958", "property"),
    ("drc act", "property"),
    ("rent act", "property"),
    ("registration act", "property"),

    ("hindu marriage act, 1955", "family"),
    ("hindu succession act, 1956", "family"),
    ("indian succession act, 1925", "family"),

    ("companies act, 1956", "corporate"),
    ("companies act, 2013", "corporate"),
    ("negotiable instruments act, 1881", "corporate"),
    ("sarfaesi act", "corporate"),

    ("arbitration and conciliation act, 1996", "arbitration"),
    ("arbitration act, 1940", "arbitration"),
    ("conciliation act, 1996", "arbitration"),

    ("motor vehicles act, 1988", "consumer"),
    ("motor vehicles act, 1939", "consumer"),
    ("consumer protection act, 1986", "consumer"),
])
def test_known_statutes_map_to_their_area(name, area):
    assert area_of_citation("act", name) == area


@pytest.mark.parametrize("short,area", [
    ("ipc", "criminal"), ("crpc", "criminal"), ("ndps act", "criminal"),
    ("pocso act", "criminal"), ("tada", "criminal"), ("uapa", "criminal"),
    ("pota", "criminal"), ("pmla", "criminal"),
    ("cpc", "civil"),
    ("id act", "service"),
    ("ni act", "corporate"), ("sarfaesi act", "corporate"), ("ibc", "corporate"),
    ("mv act", "consumer"),
])
def test_short_forms_map_to_their_area(short, area):
    assert area_of_citation("short", short) == area


# noise must not map

@pytest.mark.parametrize("noise", [
    "these rules", "relevant rules", "amendment act", "amending act",
    "central act", "make rules", "statutory rules", "new act", "old act",
    "principal act", "impugned act", "particular act", "aforesaid act",
    "same act", "special act", "other act", "present act", "state act",
    "amended act", "earlier act", "bombay act", "c act", "criminal act",
    "overt act", "illegal act", "wrongful act", "general rules",
    "applicable rules", "frame rules", "those rules", "aforesaid rules",
])
def test_generic_phrases_are_not_statutes(noise):
    """Common in the corpus scan, but they must never produce a label."""
    assert area_of_citation("act", noise) is None


def test_overt_act_is_not_criminal_despite_the_word_criminal_nearby():
    # 'overt act' is a criminal-law concept, not a statute
    assert area_of_citation("act", "overt act") is None


# articles

def test_substantive_articles_map_to_constitutional():
    for art in ("14", "15", "16", "19", "21", "21a", "22", "25", "30", "300a"):
        assert area_of_article(art) == "constitutional", art


def test_service_articles_map_to_service():
    # 311 (dismissal of civil servants) and 309 (service rules) are service law
    assert area_of_article("311") == "service"
    assert area_of_article("309") == "service"


def test_procedural_articles_produce_no_label():
    # these say how a case reached the court, not what it is about
    for art in ("32", "136", "141", "142", "226", "227"):
        assert area_of_article(art) is None, art


def test_procedural_and_substantive_sets_are_disjoint():
    assert not (set(PROCEDURAL_ARTICLES) & set(SUBSTANTIVE_ARTICLES))


def test_unknown_article_produces_no_label():
    assert area_of_article("540") is None
    assert area_of_article("366") is None


# masking policy

def test_year_bearing_unknown_act_is_maskable_but_unlabelled():
    from preprocessing.taxonomy import is_maskable
    # not in the dictionary, but the year shows it is a real statute: mask it, no label
    assert area_of_citation("act", "delhi school education act, 1973") is None
    assert is_maskable("act", "delhi school education act, 1973") is True


def test_generic_phrase_without_year_is_not_maskable():
    from preprocessing.taxonomy import is_maskable
    assert is_maskable("act", "overt act") is False
    assert is_maskable("act", "these rules") is False


def test_dictionary_statutes_and_articles_and_shorts_are_maskable():
    from preprocessing.taxonomy import is_maskable
    assert is_maskable("act", "income tax act, 1961") is True
    assert is_maskable("short", "ipc") is True
    assert is_maskable("article", "226") is True      # procedural: masked, unlabelled
    assert is_maskable("article", "21") is True
