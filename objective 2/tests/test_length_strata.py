"""Tests for length-stratified evaluation (multilabel.stratify_by_length):
metrics are reported per chunk-count bucket instead of only corpus-wide."""
import importlib.util

import numpy as np
import pytest

sklearn_available = importlib.util.find_spec("sklearn") is not None
pytestmark = pytest.mark.skipif(not sklearn_available, reason="sklearn not installed")

BINS = ((1, 2), (3, 6), (7, 12), (13, 10_000))


def _perfect_on_long_only(n_short=20, n_long=20):
    """Short docs predicted wrongly, long docs predicted perfectly."""
    labels = np.zeros((n_short + n_long, 2), dtype=np.int64)
    labels[:, 0] = 1
    probs = np.zeros((n_short + n_long, 2))
    probs[:n_short, 0] = 0.1              # short: wrong
    probs[n_short:, 0] = 0.9              # long: right
    counts = np.array([2] * n_short + [15] * n_long)
    return probs, labels, counts


def test_each_bucket_scores_only_its_own_documents():
    from training.multilabel import stratify_by_length
    probs, labels, counts = _perfect_on_long_only()
    strata = stratify_by_length(probs, labels, counts, 0.5, BINS)
    assert strata["1-2"]["micro_f1"] == 0.0
    assert strata["13+"]["micro_f1"] == 1.0


def test_bucket_sizes_are_reported_and_sum_to_the_corpus():
    from training.multilabel import stratify_by_length
    probs, labels, counts = _perfect_on_long_only()
    strata = stratify_by_length(probs, labels, counts, 0.5, BINS)
    assert strata["1-2"]["n"] == 20
    assert strata["13+"]["n"] == 20
    assert sum(s["n"] for s in strata.values()) == len(counts)


def test_empty_buckets_are_omitted_not_scored_as_zero():
    """An empty bin reported as F1=0 would look like a failure."""
    from training.multilabel import stratify_by_length
    probs, labels, counts = _perfect_on_long_only()
    strata = stratify_by_length(probs, labels, counts, 0.5, BINS)
    assert "3-6" not in strata and "7-12" not in strata


def test_boundaries_are_inclusive_on_both_ends():
    from training.multilabel import stratify_by_length
    labels = np.ones((4, 1), dtype=np.int64)
    probs = np.full((4, 1), 0.9)
    counts = np.array([2, 3, 6, 7])
    strata = stratify_by_length(probs, labels, counts, 0.5, BINS)
    assert strata["1-2"]["n"] == 1        # 2 lands in (1,2)
    assert strata["3-6"]["n"] == 2        # 3 and 6 both land in (3,6)
    assert strata["7-12"]["n"] == 1


def test_per_area_thresholds_are_applied_inside_each_bucket():
    """The tuned per-area cuts are used, not a fallback to 0.5."""
    from training.multilabel import stratify_by_length
    labels = np.array([[1, 0], [1, 0]])
    probs = np.array([[0.6, 0.6], [0.6, 0.6]])
    counts = np.array([1, 1])
    strata = stratify_by_length(probs, labels, counts, [0.5, 0.9], BINS)
    assert strata["1-2"]["subset_accuracy"] == 1.0     # area 1's 0.9 cut rejects 0.6


def test_mismatched_count_vector_is_refused():
    """A length mismatch means counts and probs came from different passes."""
    from training.multilabel import stratify_by_length
    probs, labels, counts = _perfect_on_long_only()
    with pytest.raises(ValueError):
        stratify_by_length(probs, labels, counts[:-1], 0.5, BINS)


def test_documents_above_every_bin_still_land_in_the_last_bucket():
    """No document may be dropped, even if max_chunks is raised later."""
    from training.multilabel import stratify_by_length
    labels = np.ones((1, 1), dtype=np.int64)
    probs = np.full((1, 1), 0.9)
    strata = stratify_by_length(probs, labels, np.array([9999]), 0.5, BINS)
    assert sum(s["n"] for s in strata.values()) == 1
