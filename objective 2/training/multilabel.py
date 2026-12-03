"""Multi-label loss, decision rule and metrics for the ten areas of law.

A document can belong to several areas, so the model uses one sigmoid per area
(BCEWithLogitsLoss with pos_weight for the rare areas), thresholds each
sigmoid, and reports micro/macro-F1, per-class F1, Hamming loss and subset
accuracy.
"""
from preprocessing.taxonomy import AREAS


def predict_from_logits(logits, threshold=0.5):
    """Sigmoid each logit and threshold it. Returns an int tensor of 0/1."""
    import torch
    return (torch.sigmoid(logits) >= threshold).to(torch.int64)


def compute_pos_weight(labels, cap=20.0):
    """BCEWithLogitsLoss pos_weight = negatives / positives per class, capped.
    A class with no positives falls back to the cap."""
    import torch
    labels = labels.to(torch.float32)
    pos = labels.sum(dim=0)
    neg = labels.shape[0] - pos
    weight = torch.where(pos > 0, neg / pos.clamp(min=1.0),
                         torch.full_like(pos, cap))
    return weight.clamp(max=cap)


def build_criterion(pos_weight=None):
    """BCEWithLogitsLoss (more stable than sigmoid + BCELoss)."""
    import torch.nn as nn
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def multilabel_metrics(y_true, y_pred, areas=AREAS):
    """Return micro/macro-F1, micro precision/recall, per-class F1,
    Hamming loss and subset accuracy (exact label-set match)."""
    from sklearn.metrics import (f1_score, hamming_loss, accuracy_score,
                                 precision_score, recall_score)
    import numpy as np

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_cols = y_true.shape[1]
    names = list(areas)[:n_cols]

    per_class = f1_score(y_true, y_pred, average=None,
                         labels=range(n_cols), zero_division=0)
    return {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro",
                                                 zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro",
                                           zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": {name: float(v) for name, v in zip(names, per_class)},
    }


def evaluate_multilabel(model, loader, device, use_fp16, criterion,
                        threshold=0.5):
    """Evaluate with thresholded sigmoids.
    Returns (mean_loss, metrics_dict, preds, labels)."""
    import torch
    from torch.amp import autocast

    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            cmask = batch["chunk_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True).float()
            with autocast("cuda", enabled=use_fp16):
                logits = model(ids, mask, cmask)
                loss = criterion(logits.float(), labels)
            total_loss += loss.item()
            all_preds.extend(predict_from_logits(logits.float(),
                                                 threshold).cpu().tolist())
            all_labels.extend(labels.to(torch.int64).cpu().tolist())
    if not all_labels:
        raise RuntimeError("evaluate_multilabel: loader produced no batches "
                           "-- the dataset is empty.")
    return (total_loss / max(len(loader), 1),
            multilabel_metrics(all_labels, all_preds),
            all_preds, all_labels)


def collect_probs(model, loader, device, use_fp16, criterion):
    """Run the model over a loader once and keep the raw sigmoid probabilities,
    so metrics at any threshold need no second forward pass.
    Returns (mean_loss, probs, labels, chunk_counts)."""
    import numpy as np
    import torch
    from torch.amp import autocast

    model.eval()
    total_loss = 0.0
    all_probs, all_labels, all_counts = [], [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            cmask = batch["chunk_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True).float()
            with autocast("cuda", enabled=use_fp16):
                logits = model(ids, mask, cmask)
                loss = criterion(logits.float(), labels)
            total_loss += loss.item()
            all_probs.append(torch.sigmoid(logits.float()).cpu().numpy())
            all_labels.append(labels.to(torch.int64).cpu().numpy())
            all_counts.append(cmask.sum(dim=1).to(torch.int64).cpu().numpy())
    if not all_labels:
        raise RuntimeError("collect_probs: loader produced no batches "
                           "-- the dataset is empty.")
    return (total_loss / max(len(loader), 1),
            np.concatenate(all_probs), np.concatenate(all_labels),
            np.concatenate(all_counts))


def stratify_by_length(probs, labels, chunk_counts, thresholds, bins):
    """Metrics computed separately for each document-length bucket.

    Returns {label: metrics + "n"}, omitting empty buckets. Documents above
    the last bin's upper edge fall into the last bin.
    """
    import numpy as np

    probs = np.asarray(probs)
    labels = np.asarray(labels)
    counts = np.asarray(chunk_counts)
    if counts.shape[0] != probs.shape[0]:
        raise ValueError(
            f"chunk_counts has {counts.shape[0]} entries but probs has "
            f"{probs.shape[0]} -- they came from different passes.")

    out = {}
    for i, (lo, hi) in enumerate(bins):
        last = i == len(bins) - 1
        sel = (counts >= lo) & ((counts <= hi) | last)
        n = int(sel.sum())
        if n == 0:
            continue
        name = f"{lo}+" if last else f"{lo}-{hi}"
        m = metrics_at(probs[sel], labels[sel], thresholds)
        m["n"] = n
        out[name] = m
    return out


def format_strata(name, strata):
    """Compact per-bucket table with n beside every score."""
    lines = [f"    {name} by document length (chunks):",
             f"      {'chunks':<8} {'n':>8} {'microF1':>9} {'macroF1':>9} "
             f"{'subsetAcc':>10}"]
    for bucket, m in strata.items():
        lines.append(f"      {bucket:<8} {m['n']:>8,} {m['micro_f1']:>9.4f} "
                     f"{m['macro_f1']:>9.4f} {m['subset_accuracy']:>10.4f}")
    return "\n".join(lines)


def tune_thresholds(probs, labels):
    """Per-area decision thresholds fitted on validation probabilities.

    pos_weight pushes the sigmoids of rare areas upward, so 0.5 over-predicts
    them. Each area's threshold is chosen to maximise that area's F1.
    """
    import numpy as np
    from sklearn.metrics import f1_score

    probs = np.asarray(probs)
    labels = np.asarray(labels)
    grid = np.arange(0.05, 0.96, 0.01)
    out = []
    for k in range(labels.shape[1]):
        scores = [f1_score(labels[:, k], (probs[:, k] >= t).astype(int),
                           zero_division=0) for t in grid]
        out.append(float(grid[int(np.argmax(scores))]))
    return out


def metrics_at(probs, labels, thresholds):
    """Metrics with a scalar threshold or one threshold per area."""
    import numpy as np
    preds = (np.asarray(probs) >= np.asarray(thresholds)).astype(np.int64)
    return multilabel_metrics(labels, preds)


def format_metrics(name, m, areas=AREAS):
    """One-line summary plus a per-area table."""
    lines = [f"  {name} -> microF1={m['micro_f1']:.4f}, macroF1={m['macro_f1']:.4f}, "
             f"subsetAcc={m['subset_accuracy']:.4f}, hamming={m['hamming_loss']:.4f}"]
    lines.append(f"    {'area':<16} {'F1':>8}")
    for area in areas:
        if area in m["per_class_f1"]:
            lines.append(f"    {area:<16} {m['per_class_f1'][area]:>8.4f}")
    return "\n".join(lines)
