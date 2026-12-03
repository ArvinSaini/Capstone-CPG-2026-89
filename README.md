# Architectural Optimization of Transformers for Long Legal Documents

Capstone Project, CPG No. 89 (2026)

Indian court judgments are long: a single decision often runs to tens of thousands of
tokens, far beyond the 512-token window of a BERT-style encoder. This project designs
the **Integral Transformer**, a hierarchical model for long legal documents, and applies
it to three tasks on Indian judgments. It also includes **CaseSnip**, a web application
that serves the trained models.

| Folder | Task | Output |
|---|---|---|
| [`objective 1/`](objective%201/) | Appeal outcome prediction | Accepted or rejected |
| [`objective 2/`](objective%202/) | Area-of-law identification | One or more of ten areas of law |
| [`objective 3/`](objective%203/) | Ratio decidendi extraction | The three paragraphs that carry the reasoning |
| [`CaseSnip/`](CaseSnip/) | Web application | All three results for an uploaded judgment PDF |

Each folder has its own README with full details and run commands.

## The Integral Transformer

All three tasks share one idea. A judgment is split into pieces (chunks or paragraphs)
that fit the encoder, each piece is encoded independently with
[InLegalBERT](https://huggingface.co/law-ai/InLegalBERT), and the sequence of piece
representations is then combined by blocks that have two pathways:

- **Self-attention pathway.** Standard attention across the pieces. Its weights are
  normalised to sum to one, so pieces compete for weight. This suits documents that
  turn on one decisive passage.
- **Integration pathway.** A learned multi-scale RBF kernel that accumulates evidence
  across pieces. Its weights are not normalised, so several pieces can count as
  strongly relevant at the same time. A learnable position bias lets it use where a
  piece sits in the document.
- **Adaptive gate.** A learned gate combines the two pathways, so the model decides
  from data how much of each to use.

Every task compares the Integral Transformer with the same three baselines, which use
the same encoder, data and training settings:

| Model | What it does |
|---|---|
| Truncation | Reads only the opening of the judgment |
| Mean Pool | Encodes every piece and averages them, with no interaction between pieces |
| Self-Attention | Self-attention across pieces, without the integration pathway |
| Integral Transformer | Self-attention and the integration pathway, combined by the gate |

## Data

The models are trained on judgments of the **Supreme Court of India** and tested, without
any retraining, on judgments of the **Delhi High Court** to measure how well they
transfer to another court. Judgments are collected as PDF files and their text is
extracted with PyMuPDF. The judgment PDFs, dataset caches and trained model files are
not part of this repository.

## Objective 1: Appeal outcome prediction

Predicts whether an appeal was accepted or rejected.

- **Input.** Each judgment is split into 400-word chunks kept in document order,
  up to 24 chunks per judgment.
- **Verdict-hidden protocol.** A judgment states its own outcome near the end, so a
  model can score well by spotting phrases such as "appeal dismissed". To test
  reasoning instead, the last chunk is removed during training and evaluation.
- **Evaluation.** Supreme Court test split with the verdict hidden; Delhi High Court
  full documents; Delhi High Court with the closing chunks removed.
- **Ablation study.** The gate, the multi-scale kernel, the position bias and label
  smoothing are each removed in turn.

```bash
cd "objective 1"
pip install -r requirements.txt
python main.py --sc-path <supreme-court-pdf-dir> --delhi-path <delhi-high-court-pdf-dir>
python experiments/ablation.py
```

## Objective 2: Area-of-law identification

Assigns each judgment to one or more of ten areas of law: constitutional, criminal,
civil, tax, service, property, family, corporate, arbitration and consumer.

- **Weak supervision.** Labelling judgments by hand is impractical, so labels are read
  from the statutes and constitutional articles a judgment cites, using a curated
  dictionary that maps each statute or article to an area.
- **Citation masking.** The cited statute names are replaced by a placeholder in the
  training text, so the model cannot simply memorise the dictionary.
- **Input.** Each judgment is split into 400-word chunks kept in document order,
  up to 48 chunks per judgment.
- **Model.** A serial Integral Transformer: the integration kernel refines the output
  of the attention layer, and the gate controls how much of that refinement is kept.
- **Ablation study.** No adaptive gate, single-scale kernel, no position bias, and
  added label smoothing.

```bash
cd "objective 2"
pip install -r requirements.txt
python main.py --stage data --sc-path <supreme-court-pdf-dir> --delhi-path <delhi-high-court-pdf-dir>
python main.py --stage train
python main.py --stage eval
python experiments/ablation_study.py
```

## Objective 3: Ratio decidendi extraction

Finds the ratio decidendi of a judgment: the paragraphs that carry the reasoning behind
the decision.

- **Method.** A judgment is split into numbered paragraphs, every paragraph is scored,
  and the three highest-scoring paragraphs are returned word for word.
- **Weak labels.** Older Supreme Court reports print an editor's headnote before the
  judgment. The headnote is removed from the input and used only to label the three
  paragraphs that best match it.
- **Input.** 64 paragraphs of 160 tokens per judgment.
- **Rhetorical-role labeller.** A second model labels each sentence with one of 13
  roles (one of which is the ratio), trained on the OpenNyAI corpus. It is used to test
  the extractors against sentences that annotators marked as the ratio.

```bash
cd "objective 3"
pip install -r requirements.txt
python run_extractor.py --stage data --sc-path data/Supreme_Court_of_India --delhi-path data/Delhi_High_Court
python run_extractor.py --stage train --sc-cache o3_sc_cache_lex_v1.pt --seed 101 --run-tag s101
python run_extractor.py --stage eval --sc-cache o3_sc_cache_lex_v1.pt --seed 101 --run-tag s101
```

The full sequence of commands, including relabelling and the role labeller, is in
[`objective 3/README.md`](objective%203/README.md).

## CaseSnip: the web application

CaseSnip puts the three models behind one page. A user uploads a judgment as a PDF and
receives the three ratio paragraphs, the outcome and the areas of law with the
citations found for each.

Live site: https://casesnip.vercel.app

- `CaseSnip/site/` is the website: static HTML, CSS and JavaScript with no build step.
- `CaseSnip/api/` is the model service: a FastAPI application that runs the three
  models on CPU, packaged with a Dockerfile.

```bash
cd CaseSnip/site
python -m http.server 8766
```

Open http://127.0.0.1:8766/#sample to view the bundled sample result without uploading
anything. Running the model service needs the three trained model files, which are not
in this repository; see [`CaseSnip/README.md`](CaseSnip/README.md).

## Repository layout

```
objective 1/      appeal outcome prediction
objective 2/      area-of-law identification
objective 3/      ratio decidendi extraction
CaseSnip/
  site/           website
  api/            model service
```

The three objective folders follow the same stage-wise layout:

| Folder | Contents |
|---|---|
| `dataset/` or `dataset_extraction/` | Building and loading the dataset |
| `preprocessing/` | Text extraction, chunking or paragraph splitting, labelling |
| `models/` | Model architectures |
| `training/` | Training loops |
| `evaluation/` | Metrics and evaluation |
| `experiments/` | Ablation studies (objectives 1 and 2) |
| `inference/` | Prediction for a single judgment (objective 3) |
| `utils/` or `config/` | Configuration |
| `tests/` | Unit tests (objectives 1 and 2) |

## Requirements

Python 3 with PyTorch, Hugging Face Transformers, NumPy and PyMuPDF. Each folder lists
its exact packages in its own `requirements.txt`. Training uses a CUDA GPU with mixed
precision when one is available; the CaseSnip model service runs on CPU.

## Notes

- Judgment PDFs, dataset caches and trained model files are not included.
- The models and the CaseSnip application are research prototypes and do not give
  legal advice.

## Licence

Copyright (c) 2026 the authors. All rights reserved. See [`LICENSE`](LICENSE).
