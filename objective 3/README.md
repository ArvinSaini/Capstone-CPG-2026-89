# Ratio Decidendi Extraction (Objective 3)

## Overview

This project extracts the ratio decidendi of Indian Supreme Court judgments: the paragraphs
that carry the reasoning behind the decision. A judgment is split into numbered paragraphs,
every paragraph is scored, and the three highest-scoring paragraphs are returned verbatim.

Training uses weak labels. Older Supreme Court reports print an editor's headnote before the
judgment. The headnote is removed from the input and used only to label the three paragraphs
that best match it (greedy ROUGE-2 selection).

The project also contains a rhetorical-role labeller trained on the OpenNyAI corpus
(13 sentence roles, one of which is RATIO) and a test of the extractors against the
annotated RATIO sentences of that corpus.

## Models

All models use the `law-ai/InLegalBERT` encoder.

Ratio extractors (64 paragraphs of 160 tokens per judgment):

| Name | Description |
|---|---|
| `integral` | Self-attention and a learned two-scale RBF integration kernel across paragraphs, combined by a gate |
| `self_attention` | Self-attention layers across paragraphs |
| `truncation` | Only the paragraphs within the first 512 tokens are scored |
| `meanpool` | Each paragraph scored from its own representation, with no interaction between paragraphs |
| `integral_nogate` | `integral` with the gate replaced by a fixed average |
| `integral_noposbias` | `integral` with the kernel position bias fixed at zero |
| `integral_singlescale` | `integral` with a single kernel scale |
| `integral_noattn` | `integral` without the attention path |

Role labellers (windows of 128 sentences of 128 tokens): `integral`, `self_attention` and
`nocontext`, each also available with a linear-chain CRF output layer (`integral_crf`,
`self_attention_crf`, `nocontext_crf`).

## Folder structure

```
config/               hyperparameters (extractor.py, role_labeller.py)
dataset_extraction/   headnote scan, paragraph cache, relabelling, role corpus download,
                      overlap check, dataset classes
preprocessing/        PDF text, headnote and paragraph splitting, label construction,
                      sentence and window handling for the role corpus
models/               extractors, outcome classifier used as judge, role labellers, CRF
training/             training loops for the extractors and the role labellers
evaluation/           metrics, test evaluation, analysis, seed aggregation, centroid
                      ranking, gold RATIO test
inference/            prediction for a single judgment and its report
run_extractor.py      stages: scan, data, train, eval, smoke
run_role_labeller.py  stages: data, train, eval, smoke
```

## Requirements

Python 3.10 and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

A CUDA GPU is used when available, with mixed precision. Judgment PDFs are expected under
`data/Supreme_Court_of_India/<year>/<month>/` and `data/Delhi_High_Court/<year>/<month>/`.

## Run commands

Run all commands from this folder.

Ratio extractors:

```
python dataset_extraction/scan_headnotes.py --sc-path data/Supreme_Court_of_India
python run_extractor.py --stage data --sc-path data/Supreme_Court_of_India --delhi-path data/Delhi_High_Court
python dataset_extraction/relabel_cache.py --src o3_sc_cache_v1.pt --out o3_sc_cache_lex_v1.pt
python run_extractor.py --stage train --sc-cache o3_sc_cache_lex_v1.pt --seed 101 --run-tag s101
python run_extractor.py --stage eval --sc-cache o3_sc_cache_lex_v1.pt --seed 101 --run-tag s101
```

The data stage labels paragraphs by embedding similarity to the headnote and keeps the
judgments with a usable headnote; `relabel_cache.py` then replaces the labels with the
greedy ROUGE-2 selection. `--models` selects the models (default
`integral,self_attention,truncation,meanpool`). `--judge PATH` gives the outcome classifier
checkpoint for the faithfulness metric; the metric is skipped when the file is absent.
Evaluation writes `o3_results_s101.json`, `o3_scores_s101.json` and the extracted paragraphs.

```
python evaluation/centroid_scores.py --sc-cache o3_sc_cache_lex_v1.pt
python evaluation/analyze.py --tags s101 --sc-cache o3_sc_cache_lex_v1.pt
python evaluation/aggregate_seeds.py --tags s101 s202
python inference/predict_ratio.py judgment.pdf --checkpoint checkpoints/s101/ratio_integral_best.pt --judge none --html
```

Role labellers and the gold RATIO test:

```
python dataset_extraction/download_role_corpus.py --out data
python run_role_labeller.py --stage data
python run_role_labeller.py --stage train --seed 101 --run-tag s101
python run_role_labeller.py --stage eval --seed 101 --run-tag s101
python dataset_extraction/overlap_check.py --o3-cache o3_sc_cache_lex_v1.pt --data-dir data
python evaluation/gold_ratio_test.py --checkpoint integral=checkpoints/s101/ratio_integral_best.pt --exclude o3_overlap.json
```
