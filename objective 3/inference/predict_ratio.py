"""Command line tool: run a trained extractor on judgment files and write JSON, Markdown and optional HTML."""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MODEL_ORDER = ("integral", "self_attention", "truncation", "meanpool", "integral_nogate",
               "integral_noposbias", "integral_singlescale", "integral_noattn")


def resolve_checkpoint(checkpoint=None, run_tag=None, model=None,
                       save_dir="checkpoints"):
    if checkpoint:
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        return checkpoint
    name = model or "integral"
    if run_tag:
        path = os.path.join(save_dir, run_tag, f"ratio_{name}_best.pt")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"no {name} checkpoint for run tag {run_tag!r}: {path}")
        return path
    found = sorted(glob.glob(os.path.join(save_dir, f"ratio_{name}_best.pt"))
                   + glob.glob(os.path.join(save_dir, "*", f"ratio_{name}_best.pt")))
    if len(found) == 1:
        return found[0]
    if not found:
        raise FileNotFoundError(f"no ratio_{name}_best.pt under {save_dir}/; pass --checkpoint PATH")
    raise ValueError("several checkpoints found, pick one with --run-tag or "
                     "--checkpoint:\n  " + "\n  ".join(found))


def resolve_judge(arg, config_path):
    if arg == "none":
        return None
    if arg != "auto":
        if not os.path.isfile(arg):
            raise FileNotFoundError(f"judge checkpoint not found: {arg}")
        return arg
    if config_path and os.path.isfile(config_path):
        return config_path
    print("note: no outcome classifier checkpoint found (give one with --judge PATH); "
          "outcome and faithfulness will be skipped")
    return None


def output_stem(path, used):
    base = os.path.splitext(os.path.basename(path))[0] + ".ratio"
    stem, i = base, 2
    while stem in used:
        stem, i = f"{base}{i}", i + 1
    used.add(stem)
    return stem


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Extract the ratio paragraphs of one or more judgments with a trained extractor.")
    p.add_argument("inputs", nargs="+", help="judgment files (.pdf/.txt) or folders")
    p.add_argument("--checkpoint", default=None, help="trained extractor checkpoint")
    p.add_argument("--run-tag", default=None,
                   help="resolve checkpoints/<tag>/ratio_<model>_best.pt")
    p.add_argument("--model", default=None, choices=MODEL_ORDER,
                   help="architecture (default: from the checkpoint, else integral)")
    p.add_argument("--judge", default="auto",
                   help="outcome classifier checkpoint, 'auto' (default) or 'none'")
    p.add_argument("--top-k", type=int, default=None,
                   help="paragraphs to extract (default: config.extract_top_k = 3)")
    p.add_argument("--long-docs", default="window", choices=("window", "first"),
                   help="judgments over 64 paragraphs: overlapping windows (default) "
                        "or the first 64 only, as evaluated")
    p.add_argument("--no-faithfulness", action="store_true")
    p.add_argument("--no-reference", action="store_true",
                   help="skip the headnote comparison (saves loading a second encoder)")
    p.add_argument("--random-draws", type=int, default=5,
                   help="random-paragraph draws for the faithfulness control")
    p.add_argument("--out-dir", default="predictions")
    p.add_argument("--html", action="store_true", help="also write the shaded HTML page")
    p.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    p.add_argument("--quiet", action="store_true", help="do not print the reports")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from inference.predictor import collect_inputs

    files = collect_inputs(args.inputs)
    if not files:
        sys.exit("ERROR: no .pdf/.txt files in " + ", ".join(args.inputs))
    try:
        ckpt = resolve_checkpoint(args.checkpoint, args.run_tag, args.model)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"ERROR: {e}")

    from config.extractor import Config
    from inference.predictor import RatioPredictor
    from inference.report import to_html, to_markdown
    config = Config()
    try:
        judge = resolve_judge(args.judge, config.judge_checkpoint)
    except FileNotFoundError as e:
        sys.exit(f"ERROR: {e}")

    print(f"extractor: {ckpt}\njudge:     {judge or '(none)'}\nfiles:     {len(files)}")
    predictor = RatioPredictor(ckpt, model_name=args.model, judge_checkpoint=judge,
                               config=config, device=args.device, top_k=args.top_k,
                               long_docs=args.long_docs,
                               faithfulness=not args.no_faithfulness,
                               reference=not args.no_reference,
                               random_draws=args.random_draws)
    os.makedirs(args.out_dir, exist_ok=True)
    used, rows, failed = set(), [], []
    for path in files:
        try:
            result = predictor.predict_file(path)
        except Exception as e:
            print(f"\nFAILED {path}: {e}")
            failed.append(path)
            continue
        stem = os.path.join(args.out_dir, output_stem(path, used))
        md = to_markdown(result)
        with open(stem + ".json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        with open(stem + ".md", "w", encoding="utf-8") as f:
            f.write(md)
        written = [stem + ".json", stem + ".md"]
        if args.html:
            with open(stem + ".html", "w", encoding="utf-8") as f:
                f.write(to_html(result))
            written.append(stem + ".html")
        if not args.quiet:
            print("\n" + md)
        print("wrote " + ", ".join(written))
        o = result["outcome"]
        rows.append((os.path.basename(path), o["predicted"] if o else "-",
                     ", ".join(str(p["para_no"]) for p in result["ratio"]),
                     result["seconds"]))

    if len(files) > 1:
        print(f"\n{'file':<40} {'outcome':<10} {'ratio paras':<16} seconds")
        for name, outcome, paras, secs in rows:
            print(f"{name[:40]:<40} {outcome:<10} {paras:<16} {secs}")
    print(f"\n{len(rows)} of {len(files)} judgments done"
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
