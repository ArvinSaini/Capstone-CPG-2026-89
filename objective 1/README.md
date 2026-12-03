# Objective 1: Appeal Outcome Prediction with the Integral Transformer

Binary classification of Indian court judgments by appeal outcome (accepted or
rejected). Each judgment is split into 400-word chunks kept in document order
(up to 24 per document), encoded with InLegalBERT, and
classified by the Integral Transformer, which combines chunk-level
self-attention with a learned RBF integration kernel through an adaptive gate.

Models are trained on Supreme Court of India judgments with the last chunk
removed, so that the stated verdict is hidden, and are evaluated on the
Supreme Court test split and, without retraining, on Delhi High Court
judgments.

Four models are trained and compared:

| Model | Description |
|---|---|
| Integral Transformer | Chunk-level self-attention combined with a gated integration kernel |
| Self-Attention | Chunk-level self-attention only |
| Mean Pool | Average of all chunk embeddings |
| Truncation | First chunk only |

## Folder structure

| Folder | Contents |
|---|---|
| `dataset/` | Tokenisation, dataset caching and verdict hiding |
| `preprocessing/` | PDF text extraction, outcome labelling and chunking |
| `models/` | Model architectures |
| `training/` | Training loop, checkpoints and early stopping |
| `evaluation/` | Metrics, comparison tables and plots |
| `experiments/` | Ablation study |
| `utils/` | Configuration |
| `tests/` | Unit tests |

## Requirements

Python 3 with `torch`, `transformers`, `numpy`, `scikit-learn`, `tqdm`,
`PyMuPDF` and `matplotlib`. `pytest` is needed only for the tests.

```bash
pip install -r requirements.txt
```

## Usage

Run all commands from this folder.

```bash
# full pipeline: data, train, Supreme Court evaluation, Delhi High Court evaluation
python main.py --sc-path <supreme-court-pdf-dir> --delhi-path <delhi-high-court-pdf-dir>

# single stages
python main.py --stage data
python main.py --stage train
python main.py --stage eval-sc
python main.py --stage eval-delhi

# ablation study
python experiments/ablation.py

# quick architecture check
python main.py --stage smoke

# unit tests
python -m pytest tests
```

Settings such as the number of chunks, learning rates and batch size are in
`utils/config.py`.
