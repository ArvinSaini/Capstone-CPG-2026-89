#!/usr/bin/env python
"""Objective 2: legal issue identification (multi-label area of law).

    python main.py --stage data     # build the labelled+masked cache
    python main.py --stage train    # train all four architectures
    python main.py --stage eval     # masked + unmasked, SC + Delhi
    python main.py                  # data -> train -> eval
    python main.py --stage smoke    # CPU architecture check

Models are trained on citation-masked Supreme Court documents (a fraction of
them shown unmasked) and tested on SC and Delhi documents, masked and unmasked.
"""
import argparse
import datetime
import glob
import hashlib
import os
import sys

# The caches depend only on the files and Config values below, so a sibling
# folder's caches are reused when these match and refused when they differ.
CACHE_SOURCE_FILES = ("dataset/build_cache_pdf.py", "preprocessing/citations.py", "preprocessing/labeler.py",
                      "preprocessing/taxonomy.py", "preprocessing/preprocessing.py", "dataset/dataset.py")
CACHE_CONFIG_KEYS = ("pretrained_model", "max_chunks", "max_length",
                     "train_split", "val_split", "test_split")


def _here():
    return os.path.dirname(os.path.abspath(__file__))


def sibling_cache_dirs(here=None):
    here = here or _here()
    parent = os.path.dirname(here)
    return [os.path.join(parent, "objective 2"),
            "/workspace/Capstone/objective 2"]


def cache_fingerprint(folder, config_values=None):
    """sha1 over the data-pipeline sources of `folder` plus the cache-relevant
    Config values."""
    h = hashlib.sha1()
    for rel in CACHE_SOURCE_FILES:
        p = os.path.join(folder, rel)
        h.update(rel.encode())
        if os.path.exists(p):
            with open(p, "rb") as f:
                h.update(f.read().replace(b"\r\n", b"\n"))
        else:
            h.update(b"<missing>")
    if config_values is None:
        from utils.config import Config
        config_values = {k: getattr(Config, k, None) for k in CACHE_CONFIG_KEYS}
    for k in sorted(config_values):
        h.update(f"{k}={config_values[k]!r}".encode())
    return h.hexdigest()


def resolve_cache(name, here=None, candidates=None):
    """Path of cache `name`: local if present, else the sibling folder's copy
    when the pipeline code matches, else the local name (to be built)."""
    here = here or _here()
    local = os.path.join(here, name)
    if os.path.exists(local) or glob.glob(local):
        return local
    candidates = sibling_cache_dirs(here) if candidates is None else candidates
    for d in candidates:
        p = os.path.join(d, name)
        if not (os.path.exists(p) or glob.glob(p)):
            continue
        if cache_fingerprint(here) != cache_fingerprint(d):
            differing = [rel for rel in CACHE_SOURCE_FILES
                         if _file_bytes(os.path.join(here, rel)) != _file_bytes(os.path.join(d, rel))]
            sys.exit(f"ERROR: '{p}' exists but the data-pipeline code that built it "
                     f"differs from this folder's ({', '.join(differing) or 'Config values'} differ). "
                     f"Reusing it would pair the cache with different labelling / masking / "
                     f"chunking. Either restore those files or build a fresh cache here "
                     f"with --stage data.")
        print(f"  reusing cache from sibling folder: {p}  (data-pipeline code identical)")
        return p
    return local


def _file_bytes(p):
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return f.read().replace(b"\r\n", b"\n")


def default_cache_names(max_chunks=None):
    """(sc, delhi) cache file names for this folder's Config.max_chunks."""
    from dataset.build_cache_pdf import cache_filenames
    if max_chunks is None:
        from utils.config import Config
        max_chunks = Config.max_chunks
    return cache_filenames(max_chunks)


class Tee:
    """Mirror stdout into a log file."""

    def __init__(self, stream, logfile):
        self.stream, self.logfile = stream, logfile

    def write(self, text):
        self.stream.write(text)
        self.logfile.write(text)
        self.logfile.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.logfile.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def setup_logging(stage):
    os.makedirs("logs", exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = os.path.join("logs", f"o2_{stage}_{stamp}.log")
    logfile = open(path, "w", encoding="utf-8")
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    sys.stdout = Tee(sys.stdout, logfile)
    print(f"Console output is being saved to: {path}")
    return path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="all",
                   choices=["all", "data", "train", "eval", "smoke"])
    p.add_argument("--sc-path", default=None,
                   help="Supreme Court PDF root (default: config.dataset_path)")
    p.add_argument("--delhi-path", default=None,
                   help="Delhi High Court PDF root (default: config.delhi_path)")
    # Keep in sync with build_cache_pdf.CACHE_VERSION; the names follow
    # Config.max_chunks.
    sc_default, delhi_default = default_cache_names()
    p.add_argument("--sc-cache", default=sc_default)
    p.add_argument("--delhi-cache", default=delhi_default)
    p.add_argument("--workers", type=int, default=None,
                   help="PDF extraction processes for --stage data (default: "
                        "build_cache_pdf's min(32, cpu_count); 1 = sequential). "
                        "Speed only: the kept documents and their order do not "
                        "depend on it.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=16911)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--train-unmasked-p", type=float, default=None,
                   help="probability a TRAINING document is presented unmasked "
                        "(citation-visibility augmentation; default: "
                        "config.train_unmasked_p; 0 = the pure-masked "
                        "design-doc protocol)")
    p.add_argument("--integration-mode", default=None,
                   choices=["serial", "parallel", "additive"],
                   help="how the integration kernel composes with attention "
                        "(default: config.integration_mode = serial). "
                        "'parallel' applies both paths to the block input; "
                        "'additive' uses parallel paths with an additive "
                        "sum, zero-initialised kernel projection")
    p.add_argument("--integration-lr", type=float, default=None,
                   help="learning rate of the kernel parameters (default: "
                        "config.integration_lr = 5e-4, 25x the encoder LR; "
                        "2e-5 is the parity ablation)")
    p.add_argument("--chunk-dropout", type=float, default=None,
                   help="training-time chunk dropout: each real chunk of a "
                        "TRAINING document with >= 4 chunks is hidden from the "
                        "model with this probability (at least 2 always "
                        "survive); validation, checkpoint selection and eval "
                        "see every chunk (default: config.chunk_dropout = "
                        "0.0, today's protocol). Not part of the run suffix: "
                        "name the run with --run-tag, and pass this flag to "
                        "--stage train only")
    p.add_argument("--models", type=_model_list, default=None,
                   help="comma-separated subset of integral,self_attention,truncation,"
                        "meanpool to train / evaluate (default: all four)")
    p.add_argument("--gate-init-bias", type=float, default=None,
                   help="AdaptiveGate bias at init (default: "
                        "config.gate_init_bias = -1.0, kernel starts quiet; "
                        "0.0 reproduces the run-2 50/50 start)")
    p.add_argument("--kernel-v2", action="store_true",
                   help="turn on kernel fixes 1-4 -- "
                        "L2-normalised Q/K with the bandwidth bounded inside an "
                        "informative range, a relative (i-j) position bias, a "
                        "softmax over keys instead of division by the chunk "
                        "count, and a normalised delta scaled by one learned "
                        "scalar. Answers the probe finding that the v1 branch "
                        "computes a per-document constant. Off by default, so "
                        "the v1 model stays bit-reproducible")
    p.add_argument("--gate-fast-lr", action="store_true",
                   help="train the AdaptiveGate parameters at "
                        "integration_lr (5e-4) instead of the 2e-5 encoder rate. "
                        "Both readouts found the gates still on their "
                        "initialisation after 20+ epochs because they fell into "
                        "the slow group")
    p.add_argument("--centre-delta", action="store_true",
                   help="falsification control (not one of the five "
                        "fixes): subtract each document's mean delta over its "
                        "real chunks, so a per-document constant becomes exactly "
                        "zero and the degenerate solution is unreachable")
    p.add_argument("--readout", default=None, choices=["max", "mean", "per-area"],
                   help="how the chunk stack becomes logits (default: "
                        "config.readout = max, max-pool + classifier). "
                        "'per-area' is label-wise "
                        "attention, one learned query per area of law over the "
                        "real chunks, so the classifier can consume chunk-level "
                        "differences that a pooled readout discards. Applies to "
                        "INTEGRAL and SELF-ATTENTION; pass it to train and eval (the "
                        "checkpoint records it and eval refuses a mismatch). "
                        "Not a suffix part: name the run with --run-tag")
    p.add_argument("--run-tag", default="",
                   help="suffix for checkpoints and result files so runs never "
                        "overwrite each other (e.g. 'seed2' for a multi-seed "
                        "rerun)")
    return p.parse_args()


def check_readout_record(config, ck, path):
    """A checkpoint trained with one readout must not be scored through a
    model built with another. Checkpoints without a record pass."""
    rec = ck.get("readout") if isinstance(ck, dict) else None
    want = getattr(config, "readout", "max")
    if isinstance(rec, str) and rec != want:
        sys.exit(f"ERROR: {path} was trained with readout={rec!r} but this run is "
                 f"configured with readout={want!r}; pass --readout "
                 f"{rec.replace('_', '-')}")


def load_eval_model(name, config, ck, path):
    """Build `name` for scoring and load its checkpoint. The readout check uses
    the model actually built, not the config, because --readout only changes
    INTEGRAL and SELF-ATTENTION."""
    from models.models import MODEL_REGISTRY
    model = MODEL_REGISTRY[name](config)
    check_readout_record(model, ck, path)
    model.load_state_dict(ck.get("model_state_dict", ck))
    return model


def _model_list(text):
    from utils.constants import MODEL_NAMES
    names = [t.strip() for t in text.split(",") if t.strip()]
    bad = [n for n in names if n not in MODEL_NAMES]
    if bad or not names:
        raise argparse.ArgumentTypeError(
            f"unknown model(s) {bad}; choose from {','.join(MODEL_NAMES)}")
    return names


def build_config(args):
    from utils.config import Config, set_seed
    config = Config()
    if args.epochs is not None:
        config.num_epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.train_unmasked_p is not None:
        config.train_unmasked_p = args.train_unmasked_p
    if args.integration_mode is not None:
        config.integration_mode = args.integration_mode
    if args.gate_init_bias is not None:
        config.gate_init_bias = args.gate_init_bias
    if args.integration_lr is not None:
        config.integration_lr = args.integration_lr
    if args.chunk_dropout is not None:
        config.chunk_dropout = args.chunk_dropout
    if getattr(args, 'kernel_v2', False):
        config.kernel_v2 = True
    if getattr(args, 'gate_fast_lr', False):
        config.gate_fast_lr = True
    if getattr(args, 'centre_delta', False):
        config.centre_delta = True
    if getattr(config, 'centre_delta', False) and not getattr(config, 'kernel_v2', False):
        sys.exit("ERROR: --centre-delta is defined only for the v2 kernel; "
                 "pass --kernel-v2 as well")
    if getattr(args, 'readout', None) is not None:
        config.readout = args.readout.replace("-", "_")     # per-area -> per_area
    if not 0.0 <= float(getattr(config, "chunk_dropout", 0.0)) <= 1.0:
        sys.exit(f"ERROR: --chunk-dropout must be in [0, 1], got {config.chunk_dropout}")
    config.resume_checkpoint = args.resume
    # runs under different protocols or seeds get their own suffix so they
    # never overwrite each other's checkpoints or results
    parts = []
    p_unmasked = getattr(config, "train_unmasked_p", 0.0)
    if p_unmasked > 0:
        parts.append(f"mix{int(round(p_unmasked * 100))}")
    # an ablation run must not land on the main run's checkpoints
    if getattr(config, "integration_mode", "serial") != "serial":
        parts.append(config.integration_mode)
    if float(getattr(config, "gate_init_bias", -1.0)) != -1.0:
        parts.append(f"gb{config.gate_init_bias:g}".replace(".", "p"))
    if float(getattr(config, "integration_lr", 5e-4)) != 5e-4:
        parts.append(f"ilr{config.integration_lr:g}")
    # chunk_dropout is not a suffix part: it is training-only, and eval must
    # still resolve the files that train wrote
    if args.run_tag:
        parts.append(args.run_tag)
    config.run_suffix = ("_" + "_".join(parts)) if parts else ""
    if parts:
        config.save_dir = os.path.join(config.save_dir, "_".join(parts))
    set_seed(args.seed)
    return config


def newest(pattern, what):
    files = glob.glob(pattern)
    if not files:
        sys.exit(f"ERROR: no {what} matches '{pattern}'. Run --stage data first "
                 f"or pass the right path.")
    return max(files, key=os.path.getmtime)


def stage_data(config, args):
    """Build the caches from the PDFs directly."""
    from dataset import build_cache_pdf
    out_dir = os.path.dirname(resolve_cache(args.sc_cache)) or "."
    sys.argv = ["build_cache_pdf.py",
                "--sc-path", args.sc_path or config.dataset_path,
                "--delhi-path", args.delhi_path or config.delhi_path,
                "--seed", str(args.seed),
                "--out", out_dir]
    if args.workers is not None:
        sys.argv += ["--workers", str(args.workers)]
    build_cache_pdf.main()


def _load(args, which="masked"):
    """Load the dataset caches. which="masked" or "unmasked" returns
    {split: dataset}; "both" returns (masked, unmasked) from one read of each
    cache file."""
    import torch
    from dataset import build_cache_pdf  # noqa: F401 -- registers LabelledDataset for unpickling
    keys = ("splits", "unmasked") if which == "both" else (
        ("splits",) if which == "masked" else ("unmasked",))
    out = {k: {} for k in keys}
    for pattern, what in ((args.sc_cache, "SC cache"),
                          (args.delhi_cache, "Delhi cache")):
        files = glob.glob(pattern) or glob.glob(resolve_cache(pattern))
        if not files:
            if what == "Delhi cache":
                print(f"  note: no {what} matching '{pattern}' -- skipping Delhi")
                continue
            sys.exit(f"ERROR: no {what} matches '{pattern}'. Run --stage data first.")
        blob = torch.load(max(files, key=os.path.getmtime), weights_only=False)
        for k in keys:
            out[k].update(blob.get(k, {}))
    if which == "both":
        return out["splits"], out["unmasked"]
    return out[keys[0]]


def stage_train(config, args):
    import gc
    import torch
    from dataset.dataset import MixedRegimeDataset, make_dataloader
    from models.models import MODEL_NAMES, MODEL_REGISTRY
    from training.training import train_model

    p_unmasked = getattr(config, "train_unmasked_p", 0.0)
    if p_unmasked > 0:
        splits, unmasked = _load(args, "both")
        if "sc_train" not in unmasked:
            sys.exit("ERROR: train_unmasked_p > 0 needs a cache built with "
                     "dataset/build_cache_pdf.py --train-unmasked (this cache has no "
                     "unmasked sc_train split). Rebuild with --stage data "
                     "--force, or pass --train-unmasked-p 0 for the "
                     "pure-masked protocol.")
    else:
        splits = _load(args, "masked")
    train_ds, val_ds = splits["sc_train"], splits["sc_val"]
    if p_unmasked > 0:
        # validation stays masked; only training sees unmasked documents
        train_ds = MixedRegimeDataset(train_ds, unmasked["sc_train"], p_unmasked)
        print(f"mixed-regime training: p_unmasked={p_unmasked} "
              f"(checkpoints -> {config.save_dir})")
    print(f"train: {len(train_ds):,} docs   val: {len(val_ds):,} docs")
    train_loader = make_dataloader(train_ds, config.batch_size, shuffle=True)
    val_loader = make_dataloader(val_ds, config.batch_size, shuffle=False)

    for name in (args.models or MODEL_NAMES):
        model = MODEL_REGISTRY[name](config)
        # mode/n_remove name the checkpoints
        train_model(model, name, config, train_loader, val_loader, "masked", 0)
        del model
        torch.cuda.empty_cache()
        gc.collect()


def stage_eval(config, args):
    """Score every checkpoint on all four test sets."""
    import gc
    import json
    import torch
    from utils.config import probs_path, results_path
    from dataset.dataset import make_dataloader
    from models.models import MODEL_NAMES, MODEL_REGISTRY
    from training.multilabel import (build_criterion, collect_probs, format_metrics,
                                format_strata, metrics_at, stratify_by_length,
                                tune_thresholds)
    from training.training import ckpt_names

    device = config.device
    use_fp16 = getattr(config, "use_fp16", False) and device == "cuda"
    threshold = getattr(config, "decision_threshold", 0.5)

    masked, unmasked = _load(args, "both")
    # without sc_val the tuned numbers are skipped; without an unmasked
    # sc_val the unmasked test sets reuse the masked thresholds
    val_sets = {"masked": masked.get("sc_val"), "unmasked": unmasked.get("sc_val")}
    test_sets = {}
    for tag, split in (("sc_masked", "sc_test"), ("delhi_masked", "delhi")):
        if split in masked:
            test_sets[tag] = masked[split]
    for tag, split in (("sc_unmasked", "sc_test"), ("delhi_unmasked", "delhi")):
        if split in unmasked:
            test_sets[tag] = unmasked[split]
    print("test sets: " + ", ".join(f"{k}={len(v):,}" for k, v in test_sets.items()))

    criterion = build_criterion(None)      # plain BCE, so losses are comparable
    suffix = getattr(config, "run_suffix", "")
    results = {}
    for name in (args.models or MODEL_NAMES):
        best, _ = ckpt_names("masked", 0, name, getattr(config, "save_dir", None))
        if not os.path.exists(best):
            print()
            print(f"{name.upper()}: '{best}' not found -- skipping.")
            continue
        ck = torch.load(best, map_location="cpu", weights_only=False)
        model = load_eval_model(name, config, ck, best)
        del ck
        model.to(device)
        results[name] = {}
        print()
        print("=" * 70)
        print(f"{name.upper()}  ({best})")
        print("=" * 70)
        # per-area thresholds are fitted on the validation split and applied
        # unchanged to the test sets; the fixed-0.5 numbers stay the headline
        thresholds = {}
        for regime, vds in val_sets.items():
            if vds is None:
                continue
            vloader = make_dataloader(vds, 8, shuffle=False)
            _, vprobs, vlabels, _ = collect_probs(model, vloader, device,
                                                  use_fp16, criterion)
            thresholds[regime] = tune_thresholds(vprobs, vlabels)
            print(f"  val-tuned thresholds ({regime}): "
                  + ", ".join(f"{t:.2f}" for t in thresholds[regime]))
        for tag, ds in test_sets.items():
            loader = make_dataloader(ds, 8, shuffle=False)
            loss, probs, labels, counts = collect_probs(model, loader, device,
                                                        use_fp16, criterion)
            # save raw probabilities and chunk counts for offline analysis
            import numpy as np
            np.savez_compressed(probs_path(f"o2_probs{suffix}_{name}_{tag}.npz"),
                                probs=probs, labels=labels, chunk_counts=counts)
            m = metrics_at(probs, labels, threshold)
            m["loss"] = loss
            results[name][tag] = m
            print(format_metrics(tag, m))
            regime = "unmasked" if tag.endswith("unmasked") else "masked"
            th = thresholds.get(regime) or thresholds.get("masked")
            if th is not None:
                mt = metrics_at(probs, labels, th)
                mt["loss"] = loss
                mt["thresholds"] = th
                results[name][tag + "_tuned"] = mt
                print(f"    tuned -> microF1={mt['micro_f1']:.4f}, "
                      f"macroF1={mt['macro_f1']:.4f}, "
                      f"subsetAcc={mt['subset_accuracy']:.4f}, "
                      f"hamming={mt['hamming_loss']:.4f}")
            # length strata at the fixed cut, so they line up with the row above
            strata = stratify_by_length(probs, labels, counts, threshold,
                                        config.length_bins)
            results[name][tag + "_by_length"] = strata
            print(format_strata(tag, strata))
        del model
        torch.cuda.empty_cache()
        gc.collect()

    results_file = results_path(f"o2_results{suffix}.json")
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    for tag in ("sc_masked", "sc_unmasked", "delhi_masked", "delhi_unmasked",
                "sc_masked_tuned", "sc_unmasked_tuned",
                "delhi_masked_tuned", "delhi_unmasked_tuned"):
        if not any(tag in r for r in results.values()):
            continue
        print()
        print("=" * 70)
        print(tag.upper())
        print("=" * 70)
        print(f"{'Model':<14} {'Loss':>8} {'microF1':>9} {'macroF1':>9} "
              f"{'subsetAcc':>10} {'hamming':>9}")
        print("-" * 62)
        for name in MODEL_NAMES:
            if name in results and tag in results[name]:
                r = results[name][tag]
                print(f"{name.upper():<14} {r['loss']:>8.4f} {r['micro_f1']:>9.4f} "
                      f"{r['macro_f1']:>9.4f} {r['subset_accuracy']:>10.4f} "
                      f"{r['hamming_loss']:>9.4f}")

    # model x length-bucket micro-F1
    for tag in ("sc_masked", "sc_unmasked", "delhi_masked", "delhi_unmasked"):
        key = tag + "_by_length"
        present = [n for n in MODEL_NAMES if n in results and key in results[n]]
        if not present:
            continue
        buckets = list(results[present[0]][key].keys())
        print()
        print("=" * 70)
        print(f"{tag.upper()} - microF1 BY DOCUMENT LENGTH (chunks)")
        print("=" * 70)
        header = "".join(f"{b:>12}" for b in buckets)
        print(f"{'Model':<14}{header}")
        counts = results[present[0]][key]
        print(f"{'n':<14}" + "".join(f"{counts[b]['n']:>12,}" for b in buckets))
        print("-" * (14 + 12 * len(buckets)))
        for name in present:
            row = results[name][key]
            print(f"{name.upper():<14}"
                  + "".join(f"{row[b]['micro_f1']:>12.4f}" for b in buckets))

    print()
    print(f"wrote {results_file}")


def stage_smoke(config, args):
    import torch
    from models.models import MODEL_NAMES, MODEL_REGISTRY
    from training.multilabel import build_criterion, predict_from_logits
    from training.training import apply_chunk_dropout
    config.max_chunks = 4
    cmask = torch.ones(2, 4)
    # chunk dropout check: something is dropped and every row keeps >= 2
    # real chunks; the holed mask is then run through every architecture
    g = torch.Generator().manual_seed(0)
    draws = [apply_chunk_dropout(cmask, 0.5, generator=g) for _ in range(8)]
    n_dropped = [int((cmask - d).sum()) for d in draws]
    assert sum(n_dropped) >= 1, "chunk dropout p=0.5 dropped nothing"
    assert all(bool((d.sum(dim=1) >= 2).all()) for d in draws), \
        "chunk dropout left a row with fewer than 2 real chunks"
    holed = draws[max(range(len(draws)), key=n_dropped.__getitem__)]
    print(f"  OK chunk dropout p=0.5: dropped {sum(n_dropped)}/{int(cmask.sum()) * len(draws)} "
          f"chunks over {len(draws)} draws, every row keeps >= 2; holed mask "
          f"{holed.int().tolist()} (config.chunk_dropout={config.chunk_dropout:g})")
    print(f"  readout={getattr(config, 'readout', 'max')} "
          f"integration_mode={getattr(config, 'integration_mode', 'serial')}")
    for name in MODEL_NAMES:
        model = MODEL_REGISTRY[name](config)
        ids = torch.randint(0, 1000, (2, 4, 512))
        mask = torch.ones(2, 4, 512, dtype=torch.long)
        with torch.no_grad():
            logits = model(ids, mask, cmask)
            logits_holed = model(ids, mask, holed)
        assert logits.shape == (2, config.num_classes), f"{name}: {logits.shape}"
        assert logits_holed.shape == logits.shape and bool(torch.isfinite(logits_holed).all()), \
            f"{name}: forward on the chunk-dropped mask failed"
        preds = predict_from_logits(logits)
        loss = build_criterion(None)(logits, torch.zeros_like(logits))
        print(f"  OK {name}: logits {tuple(logits.shape)}, preds {tuple(preds.shape)}, "
              f"loss {loss.item():.4f}; finite on the holed mask")
        del model
    print(f"\nSmoke test passed for all {len(MODEL_NAMES)} architectures "
          f"({config.num_classes} areas).")


def main():
    args = parse_args()
    setup_logging(args.stage)
    config = build_config(args)
    stages = {"data": stage_data, "train": stage_train,
              "eval": stage_eval, "smoke": stage_smoke}
    if args.stage == "all":
        for s in ("data", "train", "eval"):
            print(f"\n{'#' * 70}\n# STAGE: {s}\n{'#' * 70}")
            stages[s](config, args)
    else:
        stages[args.stage](config, args)


if __name__ == "__main__":
    main()
