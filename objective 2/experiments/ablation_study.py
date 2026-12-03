#!/usr/bin/env python
"""Component ablation of the INTEGRAL model: remove one component at a time,
retrain, and score every arm on the same four test sets as main.py.

    python experiments/ablation_study.py --stage train   # train every ablation arm
    python experiments/ablation_study.py --stage eval    # score full + every arm, print table
    python experiments/ablation_study.py                 # train -> eval
    python experiments/ablation_study.py --arms no_pos_bias,single_scale   # a subset

The full model is not retrained; its existing checkpoint is the reference.

Arms:
    no_adaptive_gate  gate replaced by a fixed 0.5 blend
    single_scale      only the fine RBF kernel
    no_pos_bias       kernel position bias frozen at zero
    label_smoothing   adds label smoothing (the full model uses plain BCE)

All other main.py flags are accepted; pass the same ones the full model was
trained with.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main as o2  # noqa: E402

FULL = "integral"
PREFIX = "abl_"
ARMS = {
    "no_adaptive_gate": "No adaptive gate",
    "single_scale": "Single-scale kernel",
    "no_pos_bias": "No position bias",
    "label_smoothing": "+ Label smoothing",
}
TABLE_SETS = ("sc_masked", "delhi_masked", "sc_unmasked", "delhi_unmasked")


def model_name(arm):
    return PREFIX + arm


def _fixed_gate_cls():
    import torch.nn as nn

    class FixedGate(nn.Module):
        """Constant 0.5 gate, returned as a tensor shaped like the attention output."""

        def __init__(self, value=0.5):
            super().__init__()
            self.value = float(value)

        def forward(self, attn, integ):
            return attn.new_full(attn.shape, self.value)

    return FixedGate


def build_arm(arm, config):
    """The full IntegralTransformerModel with one component removed."""
    import torch
    import torch.nn as nn
    from models.models import IntegralTransformerModel

    model = IntegralTransformerModel(config)
    if arm == "no_adaptive_gate":
        FixedGate = _fixed_gate_cls()
        model.gates = nn.ModuleList([FixedGate(0.5) for _ in model.gates])
    elif arm == "single_scale":
        for k in model.integration_layers:
            # sigmoid(1e4) == 1.0, so only the fine kernel is used;
            # a buffer so it cannot be trained
            del k.scale_mix
            k.register_buffer("scale_mix", torch.full((k.num_heads,), 1e4))
            k.scale_coarse.requires_grad_(False)
    elif arm == "no_pos_bias":
        for k in model.integration_layers:
            emb = k.rel_pos_bias if k.kernel_v2 else k.pos_bias
            nn.init.zeros_(emb.weight)
            emb.weight.requires_grad_(False)
    elif arm == "label_smoothing":
        pass                                   # only the loss differs
    else:
        raise ValueError(f"unknown arm {arm!r}; choose from {list(ARMS)}")
    return model


class SmoothedBCE:
    """BCEWithLogitsLoss on smoothed targets y*(1-eps) + eps/2."""

    def __init__(self, pos_weight, eps):
        import torch.nn as nn
        self.inner = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.eps = float(eps)

    def __call__(self, logits, labels):
        return self.inner(logits, labels * (1.0 - self.eps) + 0.5 * self.eps)


def full_ckpt_path(config):
    from training.training import ckpt_names
    best, _ = ckpt_names("masked", 0, FULL, config.save_dir)
    return best


def sync_with_full(config):
    """Take the kernel flags and readout from the full model's checkpoint so
    the arms match it."""
    import torch
    path = full_ckpt_path(config)
    if not os.path.exists(path):
        sys.exit(f"ERROR: full INTEGRAL checkpoint '{path}' not found. Train it with "
                 f"`python main.py --stage train --models integral` (same flags) or "
                 f"pass the flags/--run-tag it was trained with.")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    flags = ck.get("kernel_flags") or {}
    readout = ck.get("readout")
    del ck
    for key in ("kernel_v2", "centre_delta"):
        if key in flags and bool(flags[key]) != bool(getattr(config, key, False)):
            print(f"  note: full checkpoint has {key}={flags[key]}; using it for the arms")
            setattr(config, key, bool(flags[key]))
    if isinstance(readout, str) and readout != getattr(config, "readout", "max"):
        print(f"  note: full checkpoint has readout={readout!r}; using it for the arms")
        config.readout = readout
    print(f"full INTEGRAL: {path}  (kernel_v2={config.kernel_v2}, "
          f"centre_delta={config.centre_delta}, readout={config.readout}, "
          f"integration_mode={config.integration_mode})")


def stage_train(config, args):
    import gc
    import torch
    import training.multilabel
    import training.training
    from utils.config import set_seed
    from dataset.dataset import MixedRegimeDataset, make_dataloader

    p_unmasked = getattr(config, "train_unmasked_p", 0.0)
    if p_unmasked > 0:
        splits, unmasked = o2._load(args, "both")
        if "sc_train" not in unmasked:
            sys.exit("ERROR: train_unmasked_p > 0 needs a cache built with --train-unmasked.")
        train_ds = MixedRegimeDataset(splits["sc_train"], unmasked["sc_train"], p_unmasked)
    else:
        splits = o2._load(args, "masked")
        train_ds = splits["sc_train"]
    val_ds = splits["sc_val"]
    print(f"train: {len(train_ds):,} docs   val: {len(val_ds):,} docs")
    train_loader = make_dataloader(train_ds, config.batch_size, shuffle=True)
    val_loader = make_dataloader(val_ds, config.batch_size, shuffle=False)

    real_opt = training.training.build_optimizer
    real_crit = training.multilabel.build_criterion

    def build_optimizer(model, name, cfg):
        # arms use the full model's optimizer groups
        return real_opt(model, FULL if name.startswith(PREFIX) else name, cfg)

    training.training.build_optimizer = build_optimizer
    try:
        for arm in args.arms:
            print(f"\n{'#' * 70}\n# ABLATION ARM: {arm}  ({ARMS[arm]})\n{'#' * 70}")
            set_seed(args.seed)            # same init as the full model
            model = build_arm(arm, config)
            if arm == "label_smoothing":
                training.multilabel.build_criterion = (
                    lambda pw=None: SmoothedBCE(pw, args.smoothing))
            try:
                training.training.train_model(model, model_name(arm), config,
                                         train_loader, val_loader, "masked", 0)
            finally:
                training.multilabel.build_criterion = real_crit
            del model
            torch.cuda.empty_cache()
            gc.collect()
    finally:
        training.training.build_optimizer = real_opt


def stage_eval(config, args):
    import models.models
    registry = models.models.MODEL_REGISTRY
    added = []
    for arm in args.arms:
        registry[model_name(arm)] = (lambda cfg, _a=arm: build_arm(_a, cfg))
        added.append(model_name(arm))
    base_suffix = config.run_suffix
    config.run_suffix = f"{base_suffix}_ablation"
    models_before = args.models
    args.models = [FULL] + added
    try:
        o2.stage_eval(config, args)
    finally:
        for n in added:
            registry.pop(n, None)
        args.models = models_before
        config.run_suffix = base_suffix

    from utils.config import results_path
    with open(results_path(f"o2_results{base_suffix}_ablation.json"), encoding="utf-8") as f:
        results = json.load(f)
    table = print_table(results, args.arms)
    out = results_path(f"o2_ablation_table{base_suffix}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2)
    print(f"\nwrote {out}")


def print_table(results, arms):
    full = results.get(FULL)
    if not full:
        sys.exit("ERROR: the full INTEGRAL model was not scored; nothing to compare against.")
    rows = [("Full Integral", FULL)] + [(ARMS[a], model_name(a)) for a in arms]
    table = {}
    for tag in TABLE_SETS:
        if tag not in full:
            continue
        ref = full[tag]["micro_f1"]
        print(f"\n{'=' * 70}\nABLATION - {tag.upper()}  (threshold 0.5)\n{'=' * 70}")
        print(f"{'Variant':<22} {'microF1':>9} {'macroF1':>9} {'d microF1':>11} {'d macroF1':>11}")
        print("-" * 66)
        table[tag] = []
        for label, name in rows:
            r = results.get(name, {}).get(tag)
            if r is None:
                print(f"{label:<22} {'(not trained)':>9}")
                continue
            dmi = r["micro_f1"] - ref
            dma = r["macro_f1"] - full[tag]["macro_f1"]
            print(f"{label:<22} {r['micro_f1']:>9.4f} {r['macro_f1']:>9.4f} "
                  f"{dmi:>+11.4f} {dma:>+11.4f}")
            table[tag].append({"variant": label, "model": name,
                               "micro_f1": r["micro_f1"], "macro_f1": r["macro_f1"],
                               "delta_micro_f1": dmi, "delta_macro_f1": dma})
    if "label_smoothing" in arms:
        print("\nnote: the full model is trained WITHOUT label smoothing (plain BCE), "
              "so '+ Label smoothing' measures the effect of ADDING it.")
    return table


def _arm_list(text):
    names = [t.strip() for t in text.split(",") if t.strip()]
    bad = [n for n in names if n not in ARMS]
    if bad or not names:
        raise argparse.ArgumentTypeError(f"unknown arm(s) {bad}; choose from {','.join(ARMS)}")
    return names


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                add_help=False)
    p.add_argument("--stage", default="all", choices=["all", "train", "eval"])
    p.add_argument("--arms", type=_arm_list, default=list(ARMS),
                   help=f"comma-separated subset of {','.join(ARMS)} (default: all)")
    p.add_argument("--smoothing", type=float, default=0.1,
                   help="label-smoothing eps for the label_smoothing arm (default 0.1)")
    p.add_argument("--patience", type=int, default=None,
                   help="early-stopping patience for the arms (default: "
                        "config.early_stopping_patience = 4, the same as the "
                        "full model; change it only if the full model was "
                        "trained with a different value)")
    p.add_argument("-h", "--help", action="store_true")
    mine, rest = p.parse_known_args()
    if mine.help:
        p.print_help()
        print("\nAll main.py options below are accepted too:\n")
        rest = ["--help"]
    sys.argv = [sys.argv[0]] + rest
    args = o2.parse_args()
    for k, v in vars(mine).items():
        setattr(args, k, v)
    return args


def main():
    args = parse_args()
    o2.setup_logging(f"ablation_{args.stage}")
    config = o2.build_config(args)
    if args.patience is not None:
        config.early_stopping_patience = args.patience
    print(f"checkpoints folder: {config.save_dir}   arms: {args.arms}   "
          f"epochs: {config.num_epochs}   patience: {config.early_stopping_patience}")
    sync_with_full(config)
    if args.stage in ("all", "train"):
        stage_train(config, args)
    if args.stage in ("all", "eval"):
        stage_eval(config, args)


if __name__ == "__main__":
    main()
