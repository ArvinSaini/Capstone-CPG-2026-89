"""Download the rhetorical-role corpus (opennyaiorg/InRhetoricalRoles) into a data folder."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

REPO = "opennyaiorg/InRhetoricalRoles"
FILES = ("train.json", "dev.json", "test.json")


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    p = argparse.ArgumentParser(description="Download the OpenNyAI rhetorical-role corpus from the Hugging Face Hub.")
    p.add_argument("--out", default="data")
    p.add_argument("--token", default=None, help="HF token (default: the logged-in one)")
    args = p.parse_args(argv)

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    from preprocessing.role_corpus import corpus_stats, load_split

    os.makedirs(args.out, exist_ok=True)
    for name in FILES:
        try:
            path = hf_hub_download(REPO, name, repo_type="dataset", local_dir=args.out,
                                   token=args.token)
        except (GatedRepoError, RepositoryNotFoundError) as e:
            sys.exit(f"ERROR: no access to {REPO} ({type(e).__name__}).\n"
                     f"Accept the terms at https://huggingface.co/datasets/{REPO} with the "
                     "account you are logged in with, then rerun.")
        st = corpus_stats(load_split(path, name.split(".")[0]))
        print(f"{name}: {st['n_docs']} judgments, {st['n_sentences']} sentences, "
              f"labelled={st['labelled']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
