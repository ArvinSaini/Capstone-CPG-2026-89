"""Score one model on the test sets: fixed-0.5 metrics, val-tuned thresholds
and length strata, with the raw probabilities saved as npz.
"""
import numpy as np

from dataset.dataset import make_dataloader
from training.multilabel import (build_criterion, collect_probs, format_metrics,
                            format_strata, metrics_at, stratify_by_length,
                            tune_thresholds)


def score_model(model, config, val_sets, test_sets, npz_prefix, eval_batch_size=8):
    """Return {tag, tag_tuned, tag_by_length} for every tag in `test_sets`.

    val_sets: {"masked": ds or None, "unmasked": ds or None}. Thresholds are
    fitted per regime on the validation split, falling back to the masked
    ones; with no validation split the tuned rows are skipped.
    """
    device = config.device
    use_fp16 = getattr(config, "use_fp16", False) and device == "cuda"
    threshold = getattr(config, "decision_threshold", 0.5)
    criterion = build_criterion(None)      # plain BCE, no pos_weight
    model.to(device)

    thresholds = {}
    for regime, vds in val_sets.items():
        if vds is None:
            continue
        vloader = make_dataloader(vds, eval_batch_size, shuffle=False)
        _, vprobs, vlabels, _ = collect_probs(model, vloader, device, use_fp16, criterion)
        thresholds[regime] = tune_thresholds(vprobs, vlabels)
        print(f"  val-tuned thresholds ({regime}): "
              + ", ".join(f"{t:.2f}" for t in thresholds[regime]))

    results = {}
    for tag, ds in test_sets.items():
        loader = make_dataloader(ds, eval_batch_size, shuffle=False)
        loss, probs, labels, counts = collect_probs(model, loader, device, use_fp16, criterion)
        np.savez_compressed(f"{npz_prefix}_{tag}.npz",
                            probs=probs, labels=labels, chunk_counts=counts)
        m = metrics_at(probs, labels, threshold)
        m["loss"] = loss
        results[tag] = m
        print(format_metrics(tag, m))
        regime = "unmasked" if tag.endswith("unmasked") else "masked"
        th = thresholds.get(regime) or thresholds.get("masked")
        if th is not None:
            mt = metrics_at(probs, labels, th)
            mt["loss"] = loss
            mt["thresholds"] = th
            results[tag + "_tuned"] = mt
            print(f"    tuned -> microF1={mt['micro_f1']:.4f}, "
                  f"macroF1={mt['macro_f1']:.4f}, "
                  f"subsetAcc={mt['subset_accuracy']:.4f}, "
                  f"hamming={mt['hamming_loss']:.4f}")
        strata = stratify_by_length(probs, labels, counts, threshold, config.length_bins)
        results[tag + "_by_length"] = strata
        print(format_strata(tag, strata))
    return results
