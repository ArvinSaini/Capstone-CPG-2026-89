"""Tests for the multi-label pieces: metrics, thresholding, pos_weight and the loss."""
import importlib.util

import pytest

torch_available = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not torch_available, reason="torch not installed")


# metrics

def test_perfect_prediction_scores_one():
    from training.multilabel import multilabel_metrics
    y_true = [[1, 0, 0], [0, 1, 1]]
    m = multilabel_metrics(y_true, y_true)
    assert m["micro_f1"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["subset_accuracy"] == 1.0
    assert m["hamming_loss"] == 0.0


def test_hamming_loss_counts_wrong_bits():
    from training.multilabel import multilabel_metrics
    m = multilabel_metrics([[1, 0, 0]], [[1, 1, 0]])   # one bit wrong of three
    assert m["hamming_loss"] == pytest.approx(1 / 3)


def test_subset_accuracy_needs_every_label_right():
    from training.multilabel import multilabel_metrics
    m = multilabel_metrics([[1, 1, 0], [1, 0, 0]], [[1, 0, 0], [1, 0, 0]])
    assert m["subset_accuracy"] == pytest.approx(0.5)   # only the 2nd doc exact


def test_per_class_f1_is_reported_for_every_area():
    from training.multilabel import multilabel_metrics
    from preprocessing.taxonomy import AREAS
    y = [[0] * len(AREAS)]
    y[0][0] = 1
    m = multilabel_metrics(y, y)
    assert set(m["per_class_f1"]) == set(AREAS)


def test_absent_class_counts_as_zero_not_ignored():
    """A class with no positives scores 0 and still counts in macro-F1."""
    from training.multilabel import multilabel_metrics
    m = multilabel_metrics([[1, 0]], [[1, 0]])
    assert m["per_class_f1"]["constitutional"] == pytest.approx(1.0)
    assert m["per_class_f1"]["criminal"] == 0.0        # never positive
    assert m["macro_f1"] == pytest.approx(0.5)
    assert m["micro_f1"] == pytest.approx(1.0)         # micro sees only real decisions


def test_all_zero_prediction_scores_zero_not_crash():
    from training.multilabel import multilabel_metrics
    m = multilabel_metrics([[1, 1, 0]], [[0, 0, 0]])
    assert m["micro_f1"] == 0.0
    assert m["macro_f1"] == 0.0


# thresholding

def test_logits_to_predictions_uses_threshold():
    import torch
    from training.multilabel import predict_from_logits
    logits = torch.tensor([[2.0, -2.0, 0.1]])      # sigmoid: .88, .12, .52
    preds = predict_from_logits(logits, threshold=0.5)
    assert preds.tolist() == [[1, 0, 1]]


def test_higher_threshold_predicts_less():
    import torch
    from training.multilabel import predict_from_logits
    logits = torch.tensor([[0.1, 3.0]])            # sigmoid: .52, .95
    assert predict_from_logits(logits, threshold=0.5).tolist() == [[1, 1]]
    assert predict_from_logits(logits, threshold=0.9).tolist() == [[0, 1]]


# pos_weight

def test_pos_weight_up_weights_rare_classes():
    import torch
    from training.multilabel import compute_pos_weight
    # class 0 positive in 8/10 docs, class 1 in 1/10 -> class 1 weighted more
    labels = torch.tensor([[1, 0]] * 8 + [[1, 1]] + [[0, 0]])
    w = compute_pos_weight(labels, cap=100.0)
    assert w[1] > w[0]
    assert w[0] == pytest.approx(1 / 9, rel=0.2)       # neg/pos = 1/9


def test_pos_weight_is_capped():
    import torch
    from training.multilabel import compute_pos_weight
    labels = torch.tensor([[1, 0]] * 999 + [[1, 1]])   # class 1: 1 positive in 1000
    w = compute_pos_weight(labels, cap=20.0)
    assert w[1] == pytest.approx(20.0)


def test_pos_weight_handles_a_class_with_no_positives():
    import torch
    from training.multilabel import compute_pos_weight
    labels = torch.tensor([[1, 0], [1, 0]])
    w = compute_pos_weight(labels, cap=20.0)
    assert torch.isfinite(w).all()


# loss

def test_bce_loss_shape_and_finiteness():
    import torch
    from training.multilabel import build_criterion
    crit = build_criterion(torch.ones(10))
    logits = torch.randn(4, 10)
    targets = torch.randint(0, 2, (4, 10)).float()
    loss = crit(logits, targets)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_loss_is_lower_for_better_predictions():
    import torch
    from training.multilabel import build_criterion
    crit = build_criterion(torch.ones(3))
    targets = torch.tensor([[1.0, 0.0, 1.0]])
    good = crit(torch.tensor([[5.0, -5.0, 5.0]]), targets)
    bad = crit(torch.tensor([[-5.0, 5.0, -5.0]]), targets)
    assert good < bad
