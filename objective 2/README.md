# Objective 2: Area-of-Law Identification for Indian Court Judgments

Multi-label classification of Indian court judgments into ten areas of law.
Labels are derived by weak supervision from the statutes and constitutional
articles a judgment cites, and the cited spans are masked in the training text.
Each judgment is split into 400-word chunks kept in document order (up to 48
per document), encoded with InLegalBERT, and classified by a serial Integral
Transformer.

Four models are trained and compared:

| Model | Description |
|---|---|
| Integral Transformer | Chunk-level self-attention followed by a gated integration kernel |
| Self-Attention | Chunk-level self-attention only |
| Mean Pool | Average of all chunk embeddings |
| Truncation | First chunk only |

## Folder structure

| Folder | Contents |
|---|---|
| `dataset/` | Dataset construction from judgment PDFs and the PyTorch dataset |
| `preprocessing/` | Text extraction, chunking, citation extraction, labelling and masking |
| `models/` | Model architectures |
| `training/` | Training loop, loss and metrics |
| `evaluation/` | Test-set evaluation and plots |
| `experiments/` | Ablation study |
| `utils/` | Configuration and GPU monitoring |
| `tests/` | Unit tests |

## Requirements

Python 3 with `torch`, `transformers`, `numpy`, `scikit-learn`,
`tqdm`, `PyMuPDF` and `matplotlib`. `pytest` is needed only for the tests.

```bash
pip install -r requirements.txt
```

## Usage

Run all commands from this folder.

```bash
# build the dataset from the judgment PDFs
python main.py --stage data --sc-path <supreme-court-pdf-dir> --delhi-path <delhi-high-court-pdf-dir>

# train and evaluate the four models
python main.py --stage train
python main.py --stage eval

# ablation study
python experiments/ablation_study.py

# quick architecture check on CPU
python main.py --stage smoke

# unit tests
python -m pytest tests
```

Settings such as the number of chunks, learning rates and batch size are in
`utils/config.py`.
