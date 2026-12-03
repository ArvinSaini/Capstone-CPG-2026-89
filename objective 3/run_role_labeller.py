"""Entry point for the rhetorical-role labellers. Stages: data, train, eval, smoke."""
import argparse
import datetime
import json
import os
import sys
from types import SimpleNamespace


MODEL_ORDER = ("integral", "self_attention", "nocontext", "integral_crf", "self_attention_crf", "nocontext_crf")
EVAL_SPLITS = ("val", "dev", "test")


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


def setup_logging(stage, tag):
    os.makedirs("logs", exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = os.path.join("logs", f"rr_{stage}{'_' + tag if tag else ''}_{stamp}.log")
    logfile = open(path, "w", encoding="utf-8")
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    sys.stdout = Tee(sys.stdout, logfile)
    print(f"Console output is being saved to: {path}")


def parse_models(text):
    names = [n.strip() for n in (text or "").split(",") if n.strip()]
    bad = [n for n in names if n not in MODEL_ORDER]
    if not names or bad:
        sys.exit(f"ERROR: --models must name some of {', '.join(MODEL_ORDER)} (got {text!r})")
    return names


def output_names(tag):
    sfx = f"_{tag}" if tag else ""
    return {"results": f"rr_results{sfx}.json",
            "preds": os.path.join("predictions", f"rr_preds{sfx}.json"),
            "ckpt_dir": os.path.join("checkpoints", tag) if tag else "checkpoints"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train and evaluate the rhetorical-role labellers.")
    p.add_argument("--stage", default="all",
                   choices=["all", "data", "train", "eval", "smoke"])
    p.add_argument("--seed", type=int, default=None, help="training seed")
    p.add_argument("--run-tag", default=None)
    p.add_argument("--models", default=",".join(MODEL_ORDER))
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force", action="store_true", help="rebuild the data cache")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    args.models = parse_models(args.models)
    if args.stage in ("train", "eval", "all") and args.seed is None:
        p.error("--seed is required for train and eval")
    return args


def make_config(args):
    from config.role_labeller import Config
    c = Config()
    if args.batch_size:
        c.batch_size = args.batch_size
    if args.grad_accum:
        c.gradient_accumulation_steps = args.grad_accum
    if args.data_dir:
        c.data_dir = args.data_dir
    if args.device:
        c.device = args.device
    c.resume_checkpoint = args.resume
    c.run_tag = args.run_tag
    c.save_dir = output_names(args.run_tag)["ckpt_dir"]
    return c


def stage_data(config, force=False):
    import torch
    from preprocessing.role_corpus import corpus_stats, load_split, split_train_val
    from dataset_extraction.role_dataset import CACHE_VERSION, encode_docs, truncated_share
    from models.role_labeller import load_tokenizer
    if os.path.exists(config.cache_path) and not force:
        print(f"{config.cache_path} exists (use --force to rebuild)")
        return
    paths = {s: os.path.join(config.data_dir, f"{s}.json") for s in ("train", "dev", "test")}
    for s in ("train", "dev"):
        if not os.path.exists(paths[s]):
            sys.exit(f"ERROR: {paths[s]} missing. Run dataset_extraction/download_role_corpus.py first.")
    train_all = load_split(paths["train"], "train")
    train, val = split_train_val(train_all, config.val_frac, config.split_seed)
    docs = {"train": train, "val": val, "dev": load_split(paths["dev"], "dev")}
    if os.path.exists(paths["test"]):
        docs["test"] = load_split(paths["test"], "test")
    for s in ("train", "val", "dev"):
        if any(d.labels is None for d in docs[s]):
            sys.exit(f"ERROR: the {s} split has unlabelled judgments; it must be fully labelled.")
    tok = load_tokenizer(config.pretrained_model)
    stats = {}
    for s, ds in docs.items():
        stats[s] = corpus_stats(ds)
        stats[s]["truncated_share"] = truncated_share(ds, tok, config.sent_max_length)
        print(f"  {s:5s}: {stats[s]['n_docs']:4d} judgments, {stats[s]['n_sentences']:6d} sentences "
              f"(max {stats[s]['max_sentences']}), labelled={stats[s]['labelled']}, "
              f"> {config.sent_max_length} tokens: {stats[s]['truncated_share']:.1%}")
    cache = {"version": CACHE_VERSION, "pretrained_model": config.pretrained_model,
             "sent_max_length": config.sent_max_length, "split_seed": config.split_seed,
             "val_frac": config.val_frac, "stats": stats,
             "splits": {s: encode_docs(ds, tok, config.sent_max_length) for s, ds in docs.items()}}
    torch.save(cache, config.cache_path)
    with open("rr_data_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"wrote {config.cache_path} and rr_data_stats.json")


def load_cache(config):
    import torch
    if not os.path.exists(config.cache_path):
        sys.exit(f"ERROR: {config.cache_path} missing; run --stage data first.")
    cache = torch.load(config.cache_path, weights_only=False)
    if cache.get("split_seed") != config.split_seed or cache.get("sent_max_length") != config.sent_max_length:
        sys.exit("ERROR: the cache was built with a different split seed or sentence length.")
    return cache


def meta_docs(enc_docs):
    return [SimpleNamespace(doc_id=d["doc_id"], split=d["split"],
                            labels=None if d["labels"] is None else d["labels"].tolist())
            for d in enc_docs]


def _validator(config, val_docs):
    from evaluation.role_evaluation import decode_docs, evaluate_records, prediction_records
    use_fp16 = config.use_fp16 and config.device == "cuda"
    meta = meta_docs(val_docs)

    def validate(model):
        probs, roles = decode_docs(model, val_docs, config, config.device, use_fp16)
        return evaluate_records(prediction_records(meta, probs, roles))
    return validate


def stage_train(config, models, seed):
    import gc
    import torch
    from torch.utils.data import DataLoader
    from config.role_labeller import set_seed
    from dataset_extraction.role_dataset import WindowDataset
    from models.role_labeller import MODEL_REGISTRY
    from training.role_trainer import slim_checkpoint, train_model
    cache = load_cache(config)
    train_ds = WindowDataset(cache["splits"]["train"], config.max_sentences, config.max_sentences)
    validate = _validator(config, cache["splits"]["val"])
    print(f"Train windows: {len(train_ds)}  batch {config.batch_size} x {config.gradient_accumulation_steps}")
    for name in models:
        set_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, generator=gen,
                            num_workers=0, pin_memory=config.device == "cuda")
        model = MODEL_REGISTRY[name](config)
        summary = train_model(model, name, config, loader, validate)
        print(f"  {name}: {summary}")
        if not summary.get("skipped"):
            freed = slim_checkpoint(name, config.save_dir)
            print(f"  {name}: checkpoint slimmed (optimiser state dropped, {freed / 1024 ** 3:.2f} GB freed)")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def stage_eval(config, models, seed, tag):
    import gc
    import torch
    from evaluation.role_evaluation import decode_docs, evaluate_records, prediction_records
    from models.role_labeller import MODEL_REGISTRY
    from training.role_trainer import ckpt_names
    cache = load_cache(config)
    use_fp16 = config.use_fp16 and config.device == "cuda"
    names = output_names(tag)
    results = {"tag": tag, "seed": seed, "split_seed": config.split_seed, "models": {}}
    preds = {"tag": tag, "seed": seed, "splits": {}}
    for name in models:
        best, _ = ckpt_names(name, config.save_dir)
        if not os.path.exists(best):
            print(f"{best} missing; {name} not evaluated")
            continue
        model = MODEL_REGISTRY[name](config)
        ck = torch.load(best, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        model.to(config.device)
        entry = {"best_epoch": ck["best_epoch"] + 1, "best_val_micro_f1": ck["best_val_micro_f1"],
                 "params": sum(p.numel() for p in model.parameters())}
        del ck
        for split in EVAL_SPLITS:
            if split not in cache["splits"]:
                continue
            enc = cache["splits"][split]
            probs, roles = decode_docs(model, enc, config, config.device, use_fp16)
            recs = prediction_records(meta_docs(enc), probs, roles)
            report = evaluate_records(recs)
            entry[split] = report
            if report:
                print(f"  {name:9s} {split:4s}: micro-F1 {report['micro_f1']:.4f}  "
                      f"macro-F1 {report['macro_f1']:.4f}  weighted {report['weighted_f1']:.4f}  "
                      f"RATIO F1 {report['ratio_f1']:.4f}")
            else:
                print(f"  {name:9s} {split:4s}: unlabelled, predictions only")
            if split != "val":
                preds["splits"].setdefault(split, {})[name] = recs
        results["models"][name] = entry
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    with open(names["results"], "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    os.makedirs("predictions", exist_ok=True)
    with open(names["preds"], "w", encoding="utf-8") as f:
        json.dump(preds, f)
    print(f"wrote {names['results']} and {names['preds']}")


def stage_smoke(models):
    import torch
    from config.role_labeller import Config
    from preprocessing.role_corpus import Doc
    from dataset_extraction.role_dataset import WindowDataset, encode_docs
    from evaluation.role_evaluation import decode_docs, evaluate_records, prediction_records
    from models.role_labeller import MODEL_REGISTRY, load_tokenizer
    from training.role_trainer import build_optimizer, window_loss
    c = Config()
    c.device, c.use_fp16 = "cpu", False
    c.max_sentences, c.eval_stride, c.sent_max_length = 6, 3, 16
    c.batch_size = c.eval_batch_size = 2
    words = ["The appellant was convicted under section 302.", "The High Court dismissed the appeal.",
             "Whether the confession is admissible is the question.", "We hold that it is not.",
             "The appeal is allowed.", "Learned counsel relied on Sharad Birdhichand Sarda."]
    docs = [Doc(str(i), "", words * (i + 1), [(0, 1)] * (6 * (i + 1)),
                [(j + i) % 13 for j in range(6 * (i + 1))], None, "dev") for i in range(2)]
    enc = encode_docs(docs, load_tokenizer(c.pretrained_model), c.sent_max_length)
    loader = torch.utils.data.DataLoader(WindowDataset(enc, c.max_sentences, c.max_sentences),
                                         batch_size=c.batch_size)
    for name in models:
        torch.manual_seed(0)
        model = MODEL_REGISTRY[name](c)
        opt = build_optimizer(model, c)
        batch = next(iter(loader))
        logits = model(batch["input_ids"], batch["attention_mask"], batch["sent_mask"])
        loss = window_loss(model, logits, batch["labels"], batch["sent_mask"],
                           torch.nn.CrossEntropyLoss(ignore_index=-100))
        loss.backward()
        opt.step()
        probs, roles = decode_docs(model, enc, c, "cpu", False)
        report = evaluate_records(prediction_records(docs, probs, roles))
        n = sum(p.numel() for p in model.parameters())
        print(f"SMOKE {name}: params {n:,}  loss {loss.item():.3f}  micro-F1 {report['micro_f1']:.3f}")
    print("SMOKE_OK")


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    args = parse_args(argv)
    if args.stage != "smoke":
        setup_logging(args.stage, args.run_tag)
    config = make_config(args)
    if args.stage == "smoke":
        stage_smoke(args.models)
        return 0
    if args.stage in ("data", "all"):
        stage_data(config, force=args.force)
    if args.stage in ("train", "all"):
        stage_train(config, args.models, args.seed)
    if args.stage in ("eval", "all"):
        stage_eval(config, args.models, args.seed, args.run_tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
