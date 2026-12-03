"""Tests for validation-tuned decision thresholds (multilabel.tune_thresholds).
pos_weight inflates the sigmoids of rare areas, so a fixed 0.5 cut over-predicts them."""
import numpy as np
import pytest


def _recall_biased_val_set():
    """A rare class with inflated probabilities: positives near 0.9 and half
    the negatives near 0.7, so it separates at ~0.8 but not at 0.5."""
    labels = np.zeros((100, 2), dtype=np.int64)
    labels[:50, 0] = 1                       # class 0: balanced, calibrated
    labels[:10, 1] = 1                       # class 1: rare, inflated
    probs = np.full((100, 2), 0.1)
    probs[:50, 0] = 0.9
    probs[:10, 1] = 0.9                      # true positives
    probs[10:55, 1] = 0.7                    # inflated negatives
    return probs, labels


def test_tuned_threshold_rises_above_half_for_inflated_class():
    from training.multilabel import tune_thresholds
    probs, labels = _recall_biased_val_set()
    th = tune_thresholds(probs, labels)
    assert len(th) == 2
    assert th[1] > 0.7                       # must clear the inflated negatives
    assert all(0.0 < t < 1.0 for t in th)


def test_tuned_thresholds_never_lose_to_fixed_half_on_the_fit_set():
    """Each area's F1 depends only on its own cut, so tuning cannot do worse
    than 0.5 on the data it was fitted on."""
    from training.multilabel import metrics_at, tune_thresholds
    probs, labels = _recall_biased_val_set()
    th = tune_thresholds(probs, labels)
    assert (metrics_at(probs, labels, th)["macro_f1"]
            >= metrics_at(probs, labels, 0.5)["macro_f1"])


def test_tuning_recovers_the_f1_the_miscalibration_hid():
    from training.multilabel import metrics_at, tune_thresholds
    probs, labels = _recall_biased_val_set()
    at_half = metrics_at(probs, labels, 0.5)["per_class_f1"]["criminal"]
    tuned = metrics_at(probs, labels, tune_thresholds(probs, labels))
    assert at_half < 0.4                     # 45 false positives at 0.5
    assert tuned["per_class_f1"]["criminal"] == pytest.approx(1.0)


def test_metrics_at_scalar_and_per_area_thresholds_agree():
    from training.multilabel import metrics_at
    probs, labels = _recall_biased_val_set()
    scalar = metrics_at(probs, labels, 0.5)
    vector = metrics_at(probs, labels, [0.5, 0.5])
    assert scalar["micro_f1"] == vector["micro_f1"]
    assert scalar["macro_f1"] == vector["macro_f1"]


def test_metrics_at_applies_each_area_its_own_cut():
    from training.multilabel import metrics_at
    probs = np.array([[0.6, 0.6]])
    labels = np.array([[1, 0]])
    m = metrics_at(probs, labels, [0.5, 0.9])   # area 1's higher cut rejects 0.6
    assert m["subset_accuracy"] == 1.0
