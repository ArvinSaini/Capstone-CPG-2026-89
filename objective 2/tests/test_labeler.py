"""Tests for preprocessing/labeler.py: area-of-law labels from document text, and masking."""
import pytest

from preprocessing.labeler import label_document, mask_document, MASK_TOKEN
from preprocessing.taxonomy import AREAS


def vec(*areas):
    return tuple(1 if a in areas else 0 for a in AREAS)


# thresholding

def test_one_area_defining_statute_is_enough():
    """Nobody cites the Income Tax Act in passing, so one mention labels."""
    labels, _ = label_document("the appeal cites the income tax act, 1961 once.")
    assert labels == vec("tax")


def test_single_auxiliary_citation_does_not_label_when_others_exist():
    """A tax appeal citing the CPC once for procedure is not a civil case."""
    labels, _ = label_document(
        "under the income tax act, 1961 the assessee. section 151 of the "
        "code of civil procedure, 1908 for procedure.")
    assert labels == vec("tax")


def test_two_auxiliary_citations_do_label():
    labels, _ = label_document(
        "order 7 rule 11 of the code of civil procedure, 1908 and again the "
        "code of civil procedure, 1908 applies.")
    assert labels == vec("civil")


def test_two_different_statutes_of_one_area_label_it():
    """The threshold is per area, not per statute name."""
    labels, _ = label_document("the customs act, 1962 and the finance act, 1994 apply.")
    assert labels == vec("tax")


def test_excise_case_gets_tax_even_with_one_citation():
    """Regression: an excise case was labelled corporate but not tax because
    the excise act appeared only once."""
    text = ("the companies act, 1956 and the companies act, 1956 on corporate "
            "veil. section 4 of the central excises and salt act, 1944.")
    labels, _ = label_document(text)
    assert labels == vec("tax", "corporate")


# backoff

def test_backoff_labels_a_document_that_would_otherwise_be_dropped():
    """One lone auxiliary citation: without backoff the doc is unusable."""
    text = "the only reference here is to the limitation act for delay."
    assert label_document(text, backoff=False)[0] == vec()
    labels, info = label_document(text)
    assert labels == vec("civil")
    assert info["backoff_used"] is True


def test_backoff_does_not_fire_when_a_label_already_exists():
    labels, info = label_document("the income tax act, 1961 and the limitation act.")
    assert labels == vec("tax")          # civil not added by backoff
    assert info["backoff_used"] is False


def test_backoff_cannot_rescue_a_document_with_no_citations():
    labels, info = label_document("a plain narrative with nothing to cite.")
    assert labels == vec()
    assert info["backoff_used"] is False


# offices

def test_tax_office_in_the_caption_labels_and_is_masked():
    """'X vs Commissioner of Wealth-Tax' gives the area away in the caption."""
    text = "r.k. deo vs commissioner of wealth-tax, orissa on 12 may, 1992"
    labels, _ = label_document(text)
    assert labels == vec("tax")
    masked = mask_document(text)
    assert "wealth-tax" not in masked
    assert "commissioner" not in masked


def test_collector_of_central_excise_is_masked():
    masked = mask_document("calcutta chromotype ltd. vs collector of central excise")
    assert "central excise" not in masked


def test_registrar_of_companies_is_corporate():
    labels, _ = label_document("petition before the registrar of companies")
    assert labels == vec("corporate")


def test_body_vocabulary_is_not_masked():
    """'assessee' and 'assessing officer' are reasoning material, not captions."""
    text = "the assessee filed a return and the assessing officer disallowed it"
    assert mask_document(text) == text


# docket markers

@pytest.mark.parametrize("caption", [
    "in the supreme court of india criminal appellate jurisdiction",
    "criminal appeal no. 8 of 1991",
    "criminal appeals nos. 691-692 of 1990",
    "transfer petition (crl.) no. 225 of 2020",
    "crl.a. no. 1031 of 1987",
    "w.p. (crl) 45 of 2019",
    "criminal miscellaneous no. 28525 of 2023",
    "criminal revision no. 12 of 2004",
])
def test_criminal_docket_markers_are_masked(caption):
    """The caption would otherwise give away the criminal label."""
    masked = mask_document(caption)
    assert "criminal" not in masked
    assert "crl" not in masked


@pytest.mark.parametrize("caption", [
    "civil appellate jurisdiction",
    "civil appeal nos. 6748-6749 of 2013",
    "w.p. (c) 6177 of 2012",
    "special leave petition (c) nos. 6177-6178 of 2012",
])
def test_civil_docket_markers_are_masked(caption):
    masked = mask_document(caption)
    assert "civil" not in masked


@pytest.mark.parametrize("phrase", [
    "the accused entered into a criminal conspiracy",
    "criminal intent must be proved beyond reasonable doubt",
    "convicted of criminal breach of trust",
    "the civil consequences of the order were severe",
    "his civil rights were affected",
])
def test_substantive_uses_of_criminal_and_civil_survive(phrase):
    """Only docket phrases are masked, not substantive uses of the words."""
    assert mask_document(phrase) == phrase


def test_criminal_docket_is_auxiliary_evidence():
    """One 'criminal appeal' alone should not label; two should."""
    once, _ = label_document("criminal appeal no. 8 of 1991 was filed", backoff=False)
    assert once == vec()
    twice, _ = label_document(
        "criminal appellate jurisdiction. criminal appeal no. 8 of 1991.")
    assert twice == vec("criminal")


def test_civil_docket_never_labels_but_is_masked():
    """Tax, service, property and arbitration matters all arrive as 'civil
    appeals', so the civil docket labels nothing. It is still masked."""
    text = ("civil appellate jurisdiction. civil appeal nos. 6748-6749 of 2013. "
            "civil appeal no. 12 of 2011.")
    labels, _ = label_document(text)
    assert labels == vec()
    assert "civil" not in mask_document(text)


def test_civil_docket_does_not_dilute_a_real_area():
    """A tax appeal filed as a civil appeal is a tax case, not a civil one."""
    text = ("civil appellate jurisdiction civil appeal no. 55 of 2001. "
            "the income tax act, 1961 governs the assessment.")
    labels, _ = label_document(text)
    assert labels == vec("tax")


def test_crpc_is_area_defining():
    """Criminal procedure applies only to criminal matters, unlike the CPC."""
    labels, _ = label_document("bail under section 439 cr.p.c. was granted")
    assert labels == vec("criminal")


def test_cpc_still_needs_two_citations():
    once, _ = label_document(
        "the income tax act, 1961 applies. order 7 rule 11 cpc was invoked.")
    assert once == vec("tax")          # a single CPC mention adds nothing


def test_surface_variants_of_one_statute_count_together():
    labels, _ = label_document(
        "the income tax act, 1961 provides. the income-tax act says. it act too.")
    assert labels == vec("tax")


# multi-label

def test_document_gets_several_labels():
    # Art 21 (substantive) twice, CrPC twice, Motor Vehicles Act twice
    text = ("article 21 of the constitution. articles 21 and 22 of the constitution. "
            "section 176 cr.p.c. and section 357 cr.p.c. "
            "the motor vehicles act, 1988 and the motor vehicles act, 1988.")
    labels, _ = label_document(text)
    assert labels == vec("constitutional", "criminal", "consumer")


def test_procedural_articles_alone_give_no_constitutional_label():
    text = ("writ petition under article 226 of the constitution. article 226 again. "
            "under article 227 and article 136 as well.")
    labels, _ = label_document(text)
    assert labels == vec()


def test_service_writ_is_service_not_constitutional():
    text = ("petition under article 226. article 311 of the constitution protects. "
            "article 311 again. the industrial disputes act, 1947 and the "
            "industrial disputes act, 1947.")
    labels, _ = label_document(text)
    assert labels == vec("service")


def test_noise_phrases_never_label():
    text = ("these rules and these rules. the amendment act and the amending act. "
            "an overt act and another overt act. the impugned act, the impugned act.")
    labels, _ = label_document(text)
    assert labels == vec()


def test_unlabelled_document_is_reported():
    labels, info = label_document("a plain narrative with no citations at all.")
    assert labels == vec()
    assert info["n_citations"] == 0


def test_info_reports_per_area_counts():
    text = "section 302 ipc and section 34 ipc and the arms act, 1959 twice: arms act, 1959."
    _, info = label_document(text)
    assert info["area_counts"]["criminal"] >= 3


# masking

def test_masking_hides_statutes_articles_and_short_forms():
    text = ("under section 302 ipc and the income tax act, 1961 and article 21 "
            "of the constitution")
    masked = mask_document(text)
    assert "ipc" not in masked
    assert "income tax act" not in masked
    assert "article 21" not in masked
    assert MASK_TOKEN in masked


def test_masking_hides_procedural_articles_too():
    masked = mask_document("writ petition under article 226 of the constitution")
    assert "226" not in masked


def test_masking_hides_year_bearing_statutes_outside_the_dictionary():
    masked = mask_document("under the delhi school education act, 1973 the school")
    assert "delhi school education act" not in masked
    assert MASK_TOKEN in masked


def test_masking_keeps_generic_legal_phrases():
    """'overt act' is legal reasoning, not a citation."""
    text = "there must be an overt act in furtherance of the common intention"
    assert mask_document(text) == text


def test_masking_keeps_ordinary_words():
    masked = mask_document("the appellant filed an appeal and the court allowed it")
    assert masked == "the appellant filed an appeal and the court allowed it"


def test_masked_text_yields_no_labels():
    """After masking, the labeler finds nothing to label."""
    text = ("the income tax act, 1961 and the income tax act, 1961 and "
            "section 302 ipc and section 34 ipc")
    assert label_document(text)[0] != vec()
    assert label_document(mask_document(text))[0] == vec()


def test_masking_is_idempotent():
    text = "section 302 ipc and the income tax act, 1961"
    once = mask_document(text)
    assert mask_document(once) == once


def test_masking_preserves_surrounding_text():
    masked = mask_document("convicted under section 302 ipc for murder")
    assert "convicted under" in masked
    assert "for murder" in masked


def test_mask_token_does_not_fuse_with_the_next_word():
    """The year pattern ends in \\s*, which would swallow the following space
    and produce '[statute]again'."""
    masked = mask_document("the income tax act, 1961 again applies here")
    assert "[statute] again" in masked
    assert "[statute]again" not in masked


def test_masking_does_not_swallow_connectives_before_an_act():
    """Only the act name is masked, not the words before it."""
    masked = mask_document("section 302 ipc and the income tax act, 1961 applies")
    assert "and the" in masked
    assert "applies" in masked
    assert "income tax act" not in masked


# label + mask together

def test_label_from_raw_then_train_on_masked():
    """Labels are extracted before masking, so they survive it."""
    text = ("the arbitration and conciliation act, 1996. section 34 of the "
            "arbitration and conciliation act, 1996 petition.")
    labels, _ = label_document(text)
    masked = mask_document(text)
    assert labels == vec("arbitration")
    assert "arbitration and conciliation" not in masked
