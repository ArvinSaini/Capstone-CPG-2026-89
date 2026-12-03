"""Tests for preprocessing/citations.py (extraction) and scan_statutes.py (aggregation).
Decoded text is wordpiece-spaced ("income - tax act , 1961"), so both forms are tested."""
from collections import Counter

import pytest

from preprocessing.citations import (ACT_RE, ARTICLE_RE, SHORT_FORM_RE, extract_citations,
                           normalize)


# normalize

def test_normalize_collapses_wordpiece_spacing():
    assert normalize("income - tax act , 1961") == "income-tax act, 1961"
    assert normalize("i . p . c .") == "i.p.c."
    assert normalize("section 302 of the  indian   penal code") == \
        "section 302 of the indian penal code"


def test_normalize_lowercases():
    assert normalize("Income Tax Act, 1961") == "income tax act, 1961"


# acts

def test_act_with_year_is_extracted():
    cites = extract_citations("under the income tax act, 1961 the assessee")
    assert ("act", "income tax act, 1961") in cites


def test_act_with_year_in_wordpiece_form():
    cites = extract_citations("under the income - tax act , 1961 the assessee")
    assert ("act", "income-tax act, 1961") in cites


def test_act_without_year_is_extracted():
    cites = extract_citations("provisions of the land acquisition act were")
    assert ("act", "land acquisition act") in cites


def test_act_name_stops_at_leading_article_words():
    # 'the'/'of the'/'under the' must not be swallowed into the act name
    cites = extract_citations("proceedings under the specific relief act, 1963.")
    names = [c[1] for c in cites if c[0] == "act"]
    assert names == ["specific relief act, 1963"]


def test_multiword_act_names():
    text = ("the code of criminal procedure, 1973 and the negotiable "
            "instruments act, 1881 and the arbitration and conciliation act, 1996")
    names = {c[1] for c in extract_citations(text) if c[0] == "act"}
    assert "code of criminal procedure, 1973" in names
    assert "negotiable instruments act, 1881" in names
    assert "arbitration and conciliation act, 1996" in names


@pytest.mark.parametrize("text,expected", [
    ("charged under the prevention of corruption act, 1988", "prevention of corruption act, 1988"),
    ("the transfer of property act, 1882 provides", "transfer of property act, 1882"),
    ("dues under the payment of gratuity act", "payment of gratuity act"),
    ("appeal under the protection of women from domestic violence act, 2005",
     "protection of women from domestic violence act, 2005"),
])
def test_of_and_inside_real_act_names_are_kept(text, expected):
    names = [c[1] for c in extract_citations(text) if c[0] == "act"]
    assert names == [expected]


def test_code_and_rules_are_treated_like_acts():
    text = "section 9 of the code of civil procedure, 1908 and the central excise rules"
    names = {c[1] for c in extract_citations(text) if c[0] == "act"}
    assert "code of civil procedure, 1908" in names
    assert "central excise rules" in names


# short forms

@pytest.mark.parametrize("text,expected", [
    ("under section 302 ipc the accused", "ipc"),
    ("section 302 of i.p.c. read with", "ipc"),
    ("bail under section 439 cr.p.c.", "crpc"),
    ("cr . p . c . section 482", "crpc"),
    ("order 7 rule 11 cpc", "cpc"),
    ("complaint under section 138 ni act", "ni act"),
    ("claim under the mv act", "mv act"),
    ("under section 20 of the ndps act", "ndps act"),
])
def test_short_forms(text, expected):
    cites = extract_citations(text)
    assert ("short", expected) in cites


def test_short_form_ipc_does_not_match_inside_words():
    # 'ipc' inside 'municipal' or 'principal' must not fire
    cites = extract_citations("the municipal corporation and the principal")
    assert not any(c[0] == "short" for c in cites)


# articles

def test_article_number_extracted():
    cites = extract_citations("violative of article 14 and article 21 of the constitution")
    assert ("article", "14") in cites
    assert ("article", "21") in cites


def test_article_with_suffix_and_clause():
    cites = extract_citations("under article 21a and article 226 ( 2 ) of the constitution")
    assert ("article", "21a") in cites
    assert ("article", "226") in cites


def test_articles_plural_list():
    cites = extract_citations("articles 14, 19 and 21 of the constitution of india")
    nums = {c[1] for c in extract_citations(
        "articles 14, 19 and 21 of the constitution of india") if c[0] == "article"}
    assert nums == {"14", "19", "21"}


def test_article_clause_number_is_not_a_separate_article():
    # "article 22 ( 2 )" is Article 22 clause 2, not also article 2
    nums = [c[1] for c in extract_citations("under article 22 ( 2 ) and article 226 ( 1 )")
            if c[0] == "article"]
    assert nums == ["22", "226"]


def test_act_name_does_not_cross_sentence_boundary():
    # both acts must be found separately: no name may span the sentence
    # boundary or fuse with the abbreviation before it
    text = "section 34 i . p . c . the indian penal code provides . evidence act , 1872 section 27"
    names = [c[1] for c in extract_citations(text) if c[0] == "act"]
    assert names == ["indian penal code", "evidence act, 1872"]
    assert ("short", "ipc") in extract_citations(text)


def test_penal_code_full_name_is_extracted():
    """Regression: 'indian penal code' was not extracted, so it survived masking."""
    text = "under sections 341 and 120b of the indian penal code , 1860 the accused"
    names = [c[1] for c in extract_citations(text) if c[0] == "act"]
    assert names == ["indian penal code, 1860"]


def test_penal_code_without_year():
    names = [c[1] for c in extract_citations("an offence under the penal code was")
             if c[0] == "act"]
    assert names == ["penal code"]


def test_code_of_x_procedure_still_wins_over_bare_code():
    names = {c[1] for c in extract_citations(
        "section 9 of the code of civil procedure , 1908") if c[0] == "act"}
    assert names == {"code of civil procedure, 1908"}


def test_bare_the_code_is_not_a_statute():
    assert [c for c in extract_citations("the code says so") if c[0] == "act"] == []


def test_procedure_code_word_order():
    # "civil procedure code" (code last) is as common as "code of civil procedure"
    text = "section 9 of the civil procedure code , 1908 and the criminal procedure code"
    names = {c[1] for c in extract_citations(text) if c[0] == "act"}
    assert "civil procedure code, 1908" in names
    assert "criminal procedure code" in names


def test_article_of_a_non_constitution_instrument_still_extracted():
    # the extractor reports any article; the labeler decides what to do with it
    cites = extract_citations("article 9 ( 5 ) of the international covenant")
    assert ("article", "9") in cites


# aggregation

def test_counter_from_document_counts_each_mention():
    from dataset.scan_statutes import count_document
    text = ("the income tax act, 1961. again the income tax act, 1961 says. "
            "section 302 ipc and section 34 ipc. article 14.")
    c = count_document(text)
    assert c[("act", "income tax act, 1961")] == 2
    assert c[("short", "ipc")] == 2
    assert c[("article", "14")] == 1


def test_document_frequency_counts_once_per_doc():
    from dataset.scan_statutes import aggregate
    docs = ["the income tax act, 1961 and the income tax act, 1961",
            "the income tax act, 1961", "section 302 ipc"]
    mentions, doc_freq, n_none = aggregate(docs)
    assert mentions[("act", "income tax act, 1961")] == 3
    assert doc_freq[("act", "income tax act, 1961")] == 2
    assert doc_freq[("short", "ipc")] == 1
    assert n_none == 0


def test_aggregate_counts_documents_with_no_citations():
    from dataset.scan_statutes import aggregate
    docs = ["the appeal is dismissed with no costs.",
            "section 302 ipc", "plain narrative text"]
    _, _, n_none = aggregate(docs)
    assert n_none == 2
