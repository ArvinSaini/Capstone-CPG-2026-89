"""Decoding whole judgments with the role labeller and scoring the predictions."""
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader

from preprocessing.role_corpus import RATIO
from dataset_extraction.role_dataset import WindowDataset
from evaluation.role_metrics import classification_report
from preprocessing.windows import merge_window_probs


def _window_rows(model, docs, config, device, use_fp16, transform):
    ds = WindowDataset(docs, config.max_sentences, config.eval_stride)
    loader = DataLoader(ds, batch_size=config.eval_batch_size, shuffle=False)
    per_doc = [[] for _ in docs]
    model.eval()
    with torch.no_grad():
        for batch in loader:
            with autocast("cuda", enabled=use_fp16):
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                               batch["sent_mask"].to(device))
            rows = transform(logits.float()).cpu()
            for b in range(rows.shape[0]):
                d, s, n = int(batch["doc"][b]), int(batch["start"][b]), int(batch["length"][b])
                per_doc[d].append(((s, s + n), rows[b, :n].tolist()))
    out = []
    for doc, wins in zip(docs, per_doc):
        windows = [w for w, _ in wins]
        out.append(merge_window_probs(doc["input_ids"].shape[0], windows, [p for _, p in wins]))
    return out


def _argmax(row):
    return max(range(len(row)), key=row.__getitem__)


def decode_docs(model, docs, config, device, use_fp16):
    crf = getattr(model, "crf", None)
    if crf is None:
        probs = _window_rows(model, docs, config, device, use_fp16,
                             lambda x: torch.softmax(x, dim=-1))
        return probs, [[_argmax(row) for row in p] for p in probs]
    emissions = _window_rows(model, docs, config, device, use_fp16, lambda x: x)
    probs, preds = [], []
    with torch.no_grad():
        for e in emissions:
            t = torch.tensor(e, dtype=torch.float32, device=crf.transitions.device)
            probs.append(crf.marginals(t).cpu().tolist())
            preds.append(crf.viterbi(t))
    return probs, preds


def predict_docs(model, docs, config, device, use_fp16):
    return decode_docs(model, docs, config, device, use_fp16)[0]


def prediction_records(docs, probs, preds=None):
    recs = []
    for i, (d, p) in enumerate(zip(docs, probs)):
        recs.append({"doc_id": d.doc_id, "split": d.split, "gold": d.labels,
                     "pred": preds[i] if preds is not None else [_argmax(row) for row in p],
                     "p_ratio": [round(row[RATIO], 5) for row in p],
                     "probs": [[round(v, 4) for v in row] for row in p]})
    return recs


def evaluate_records(records):
    if not records or any(r["gold"] is None for r in records):
        return None
    gold = [g for r in records for g in r["gold"]]
    pred = [p for r in records for p in r["pred"]]
    return classification_report(gold, pred)
