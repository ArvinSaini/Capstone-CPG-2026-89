"""Entry point for the ratio extractors. Stages: scan, data, train, eval, smoke."""
import argparse
import datetime
import os
import sys


class Tee:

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
    path = os.path.join("logs", f"o3_{stage}_{stamp}.log")
    logfile = open(path, "w", encoding="utf-8")
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    sys.stdout = Tee(sys.stdout, logfile)
    print(f"Console output is being saved to: {path}")
    return path


MODEL_ORDER = ("integral", "self_attention", "truncation", "meanpool",
               "integral_nogate", "integral_noposbias",
               "integral_singlescale", "integral_noattn")
DEFAULT_MODELS = "integral,self_attention,truncation,meanpool"


def parse_models(text):
    names = [n.strip() for n in (text or "").split(",") if n.strip()]
    bad = [n for n in names if n not in MODEL_ORDER]
    if not names or bad:
        sys.exit(f"ERROR: --models must name some of {', '.join(MODEL_ORDER)} (got {text!r})")
    return names


def output_names(run_tag):
    sfx = f"_{run_tag}" if run_tag else ""
    return {"results": f"o3_results{sfx}.json",
            "scores": f"o3_scores{sfx}.json",
            "extractions_sc": f"o3_extractions_sc{sfx}.json",
            "extractions_delhi": f"o3_extractions_delhi{sfx}.json"}


def scores_payload(model_docs, delhi_docs):
    labels = None
    sc = {}
    for name, docs in model_docs.items():
        these = [list(lab) for _, lab in docs]
        if labels is None:
            labels = these
        elif these != labels:
            raise ValueError(f"scores_payload: {name} labels differ from the first model's")
        sc[name] = [list(s) for s, _ in docs]
    delhi = {n: [list(s) for s, _ in d] for n, d in (delhi_docs or {}).items()}
    return {"sc_test": {"labels": labels or [], "scores": sc},
            "delhi": {"scores": delhi}}


def parse_args():
    p = argparse.ArgumentParser(description="Train and evaluate the ratio extractors.")
    p.add_argument("--stage", default="all",
                   choices=["all", "scan", "data", "train", "eval", "smoke"])
    p.add_argument("--sc-path", default=None,
                   help="Supreme Court PDF root (default: config.dataset_path)")
    p.add_argument("--delhi-path", default=None,
                   help="Delhi High Court PDF root (default: config.delhi_path)")
    p.add_argument("--sc-cache", default="o3_sc_cache_v1.pt")
    p.add_argument("--delhi-cache", default="o3_delhi_sample_v1.pt")
    p.add_argument("--judge", default=None,
                   help="outcome classifier checkpoint for the faithfulness "
                        "metric (skipped when the file is absent)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=16911,
                   help="training seed (weights init, shuffling, dropout)")
    p.add_argument("--split-seed", type=int, default=16911,
                   help="seed of the data split, the random-k ranking and the "
                        "faithfulness sample")
    p.add_argument("--run-tag", default=None,
                   help="suffix for checkpoints, histories and outputs")
    p.add_argument("--models", default=DEFAULT_MODELS,
                   help="comma-separated subset of " + ",".join(MODEL_ORDER))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None,
                   help="gradient accumulation steps")
    return p.parse_args()


def build_config(args):
    from config.extractor import Config, set_seed
    config = Config()
    if args.epochs is not None:
        config.num_epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.grad_accum is not None:
        config.gradient_accumulation_steps = args.grad_accum
    if args.judge is not None:
        config.judge_checkpoint = args.judge
    config.resume_checkpoint = args.resume
    config.run_tag = args.run_tag
    config.seed = args.seed
    config.split_seed = args.split_seed
    if args.run_tag:
        config.save_dir = os.path.join(config.save_dir, args.run_tag)
    set_seed(args.seed)
    return config


def make_dataloader(dataset, batch_size, shuffle=False):
    import torch
    from torch.utils.data import DataLoader
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def _load_sc(args):
    import torch
    if not os.path.exists(args.sc_cache):
        sys.exit(f"ERROR: '{args.sc_cache}' not found. Run --stage data first.")
    return torch.load(args.sc_cache, weights_only=False)["splits"]


def _load_delhi(args):
    import torch
    if not os.path.exists(args.delhi_cache):
        print(f"note: '{args.delhi_cache}' not found, skipping Delhi")
        return None
    return torch.load(args.delhi_cache, weights_only=False)["delhi"]


def stage_scan(config, args):
    from dataset_extraction import scan_headnotes
    sys.argv = ["scan_headnotes.py", "--seed", str(args.split_seed)]
    if args.sc_path or config.dataset_path:
        sys.argv += ["--sc-path", args.sc_path or config.dataset_path]
    scan_headnotes.main()


def stage_data(config, args):
    from dataset_extraction import build_paragraph_cache
    if args.run_tag:
        sys.exit("ERROR: run --stage data without --run-tag; the cache is shared by all runs.")
    sys.argv = ["build_paragraph_cache.py",
                "--sc-path", args.sc_path or config.dataset_path,
                "--delhi-path", args.delhi_path or config.delhi_path,
                "--seed", str(args.split_seed)]
    build_paragraph_cache.main()


def stage_train(config, args):
    import gc
    import torch
    from models.extractors import MODEL_NAMES, MODEL_REGISTRY
    from training.extractor_trainer import train_model

    splits = _load_sc(args)
    train_ds, val_ds = splits["sc_train"], splits["sc_val"]
    print(f"train: {len(train_ds):,} docs   val: {len(val_ds):,} docs")
    train_loader = make_dataloader(train_ds, config.batch_size, shuffle=True)
    val_loader = make_dataloader(val_ds, config.batch_size, shuffle=False)

    for name in [n for n in MODEL_NAMES if n in parse_models(args.models)]:
        model = MODEL_REGISTRY[name](config)
        train_model(model, name, config, train_loader, val_loader)
        del model
        torch.cuda.empty_cache()
        gc.collect()


def stage_eval(config, args):
    import gc
    import json
    import torch
    from evaluation.ranking import (collect_ranking, faithfulness,
                                position_rule_docs, print_ranking_table,
                                rouge_against_headnotes)
    from evaluation.extraction import add_outcomes, extract_topk, write_extractions
    from evaluation.metrics import ranking_metrics
    from models.extractors import MODEL_NAMES, MODEL_REGISTRY, load_tokenizer
    from training.extractor_trainer import ckpt_names, history_path, run_summary

    device = config.device
    use_fp16 = getattr(config, "use_fp16", False) and device == "cuda"
    k = config.extract_top_k
    names = output_names(args.run_tag)

    splits = _load_sc(args)
    test_ds = splits["sc_test"]
    delhi_ds = _load_delhi(args)
    print(f"test: {len(test_ds):,} SC docs"
          + (f"   delhi sample: {len(delhi_ds):,}" if delhi_ds else ""))

    criterion = torch.nn.BCEWithLogitsLoss(reduction='none')
    test_loader = make_dataloader(test_ds, 8, shuffle=False)
    delhi_loader = make_dataloader(delhi_ds, 8, shuffle=False) if delhi_ds else None

    outcome_model = tokenizer = None
    try:
        from models.outcome_judge import load_outcome_model
        outcome_model = load_outcome_model(config, config.judge_checkpoint, device)
        tokenizer = load_tokenizer(config.pretrained_model)
        print(f"faithfulness judge: {config.judge_checkpoint}")
    except OSError as e:
        print(f"note: faithfulness and outcome skipped: {e}")

    results = {"meta": {
        "run_tag": args.run_tag, "seed": args.seed, "split_seed": args.split_seed,
        "num_epochs": config.num_epochs,
        "patience": config.early_stopping_patience,
        "batch_size": config.batch_size,
        "sc_cache": os.path.abspath(args.sc_cache),
        "delhi_cache": os.path.abspath(args.delhi_cache),
        "judge": config.judge_checkpoint if outcome_model is not None else None,
        "n_test_docs": len(test_ds),
        "n_delhi_docs": len(delhi_ds) if delhi_ds else 0,
    }}
    model_docs = {}
    delhi_docs = {}
    for name in [n for n in MODEL_NAMES if n in parse_models(args.models)]:
        best, _ = ckpt_names(name, getattr(config, "save_dir", None))
        if not os.path.exists(best):
            print(f"\n{name.upper()}: '{best}' not found, skipping")
            continue
        model = MODEL_REGISTRY[name](config)
        ck = torch.load(best, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("model_state_dict", ck))
        selection = run_summary(history_path(name, args.run_tag),
                                ck.get("epoch", -1),
                                ck.get("best_val_map", float("nan")))
        del ck
        model.to(device)
        print(f"\n{name.upper()} ({best}, kept epoch "
              f"{selection['best_epoch']}, val MAP {selection['best_val_map']:.4f})")
        loss, m, docs = collect_ranking(model, test_loader, device, use_fp16,
                                        criterion)
        m["loss"] = loss
        m["rouge"] = rouge_against_headnotes(docs, test_ds, k)
        m["selection"] = selection
        results[name] = m
        model_docs[name] = docs
        print(f"  sc_test: P@1={m['p@1']:.4f}  P@3={m['p@3']:.4f}  "
              f"MAP={m['map']:.4f}  ROUGE-L={m['rouge']['rougeL']:.4f}  "
              f"(loss={loss:.4f}, {m['n_docs']} docs with positives)")
        if delhi_loader is not None:
            _, _, ddocs = collect_ranking(model, delhi_loader, device, use_fp16)
            delhi_docs[name] = ddocs
        del model
        torch.cuda.empty_cache()
        gc.collect()

    if not model_docs:
        sys.exit("ERROR: no trained checkpoints found. Run --stage train first.")

    ref_docs = next(iter(model_docs.values()))
    position_rules = ("first-k", "last-k", "random-k")
    for kind, tag in (("first", "first-k"), ("last", "last-k"),
                      ("random", "random-k")):
        bdocs = position_rule_docs(ref_docs, kind, seed=args.split_seed)
        bm = ranking_metrics(bdocs)
        bm["rouge"] = rouge_against_headnotes(bdocs, test_ds, k)
        results[tag] = bm

    print_ranking_table(results, [n for n in MODEL_NAMES if n in model_docs],
                        position_rules)

    if outcome_model is not None:
        for name in config.faithfulness_models:
            if name not in model_docs:
                continue
            f = faithfulness(outcome_model, tokenizer, model_docs[name],
                             test_ds, config, device, use_fp16, k,
                             config.faithfulness_docs, seed=args.split_seed)
            results[name]["faithfulness_sc"] = f
            print(f"\n  {name.upper()} faithfulness (SC, n={f['n_docs']}): "
                  f"comprehensiveness={f['comprehensiveness']:+.4f} "
                  f"(random {f['comp_random']:+.4f})  "
                  f"sufficiency={f['sufficiency']:+.4f} "
                  f"(random {f['suff_random']:+.4f})")
            if name in delhi_docs:
                fd = faithfulness(outcome_model, tokenizer, delhi_docs[name],
                                  delhi_ds, config, device, use_fp16, k,
                                  config.faithfulness_docs, seed=args.split_seed)
                results[name]["faithfulness_delhi"] = fd
                print(f"  {name.upper()} faithfulness (Delhi, n={fd['n_docs']}): "
                      f"comprehensiveness={fd['comprehensiveness']:+.4f} "
                      f"(random {fd['comp_random']:+.4f})  "
                      f"sufficiency={fd['sufficiency']:+.4f} "
                      f"(random {fd['suff_random']:+.4f})")

    best_name = max(model_docs, key=lambda n: results[n]["map"])
    results["meta"]["extractions_from"] = best_name
    print(f"\nextractions from {best_name.upper()} (best MAP)")
    records = extract_topk(model_docs[best_name], test_ds, k)[:config.demo_extractions]
    if outcome_model is not None:
        records = add_outcomes(records, test_ds, outcome_model, tokenizer,
                               config, device, use_fp16)
    write_extractions(records, names["extractions_sc"])
    if best_name in delhi_docs:
        drecords = extract_topk(delhi_docs[best_name], delhi_ds, k)[:config.demo_extractions]
        if outcome_model is not None:
            drecords = add_outcomes(drecords, delhi_ds, outcome_model,
                                    tokenizer, config, device, use_fp16)
        write_extractions(drecords, names["extractions_delhi"])

    with open(names["scores"], "w", encoding="utf-8") as f:
        json.dump(scores_payload(model_docs, delhi_docs), f)
    print(f"wrote {names['scores']}")
    with open(names["results"], "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {names['results']}")


def stage_smoke(config, args):
    import torch
    from models.extractors import MODEL_NAMES, MODEL_REGISTRY, NEG_SCORE
    config.max_paragraphs = 4
    config.para_max_length = 32
    for name in MODEL_NAMES:
        model = MODEL_REGISTRY[name](config)
        ids = torch.randint(0, 1000, (2, 4, 32))
        mask = torch.ones(2, 4, 32, dtype=torch.long)
        pmask = torch.ones(2, 4)
        pmask[1, 3] = 0
        with torch.no_grad():
            logits, valid = model(ids, mask, pmask)
        assert logits.shape == (2, 4), f"{name}: {logits.shape}"
        assert valid.shape == (2, 4)
        assert logits[1, 3] == NEG_SCORE, f"{name}: padding slot not sentinel"
        print(f"  OK {name}: logits {tuple(logits.shape)}, "
              f"valid slots {int(valid.sum())}")
        del model
    print(f"\nSmoke test passed for all {len(MODEL_NAMES)} architectures.")


def main():
    args = parse_args()
    setup_logging(args.stage)
    config = build_config(args)
    stages = {"scan": stage_scan, "data": stage_data, "train": stage_train,
              "eval": stage_eval, "smoke": stage_smoke}
    if args.stage == "all":
        for s in ("data", "train", "eval"):
            print(f"\nStage: {s}")
            stages[s](config, args)
    else:
        stages[args.stage](config, args)


if __name__ == "__main__":
    main()
