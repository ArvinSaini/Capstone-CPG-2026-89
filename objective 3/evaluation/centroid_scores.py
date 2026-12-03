"""The untrained centroid ranking: each paragraph scored by cosine similarity to the judgment's mean embedding."""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def centrality_scores(emb):
    import torch
    centre = torch.nn.functional.normalize(emb.mean(dim=0), dim=-1)
    return (emb @ centre).tolist()


def score_split(ds, embedder, with_labels):
    scores, labels = [], []
    for i, paras in enumerate(ds.texts):
        scores.append(centrality_scores(embedder.embed(list(paras))))
        if with_labels:
            labels.append(ds.data[i]["labels"][:len(paras)].long().tolist())
    return scores, labels


def main():
    import torch
    from config.extractor import Config
    from evaluation.metrics import ranking_metrics
    from preprocessing.labels import ParagraphEmbedder

    p = argparse.ArgumentParser(description="Score paragraphs by closeness to the judgment's mean embedding (no training).")
    p.add_argument("--sc-cache", required=True)
    p.add_argument("--delhi-cache", default=None)
    p.add_argument("--out", default="o3_centroid_scores.json")
    args = p.parse_args()

    t0 = time.time()
    config = Config()
    embedder = ParagraphEmbedder(config)
    test = torch.load(args.sc_cache, weights_only=False)["splits"]["sc_test"]
    sc_scores, labels = score_split(test, embedder, True)
    m = ranking_metrics(list(zip(sc_scores, labels)))
    print(f"CENTROID sc_test: MAP {m['map']:.4f}  P@1 {m['p@1']:.4f}  P@3 {m['p@3']:.4f}  "
          f"({m['n_docs']} docs)")
    delhi_scores = []
    if args.delhi_cache and os.path.exists(args.delhi_cache):
        delhi = torch.load(args.delhi_cache, weights_only=False)["delhi"]
        delhi_scores, _ = score_split(delhi, embedder, False)
        print(f"CENTROID delhi: {len(delhi_scores)} judgments scored")
    payload = {"sc_test": {"labels": labels, "scores": {"centroid": sc_scores}},
               "delhi": {"scores": {"centroid": delhi_scores} if delhi_scores else {}},
               "meta": {"sc_cache": os.path.abspath(args.sc_cache),
                        "embed_max_length": config.embed_max_length,
                        "encoder": config.pretrained_model}}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"wrote {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
