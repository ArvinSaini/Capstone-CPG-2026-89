"""Top-k paragraph extraction records for a scored dataset."""
import json


def extract_topk(docs, dataset, k):
    from evaluation.metrics import topk_indices
    records = []
    for idx, (scores, _) in enumerate(docs):
        paras = dataset.texts[idx]
        numbers = dataset.numbers[idx]
        top = topk_indices(scores, k)
        records.append({
            "file": dataset.paths[idx],
            "paragraphs": [
                {"para_no": numbers[i], "score": round(float(scores[i]), 4),
                 "text": paras[i]}
                for i in top
            ],
        })
    return records


def add_outcomes(records, dataset, outcome_model, tokenizer, config, device,
                 use_fp16):
    import torch
    from torch.amp import autocast
    from evaluation.ranking import _tokenize_doc

    labels = {0: "dismissed", 1: "accepted"}
    with torch.no_grad():
        for idx, record in enumerate(records):
            text = " ".join(dataset.texts[idx])
            ids, attn, cmask = _tokenize_doc(text, tokenizer, config)
            ids = ids.unsqueeze(0).to(device)
            attn = attn.unsqueeze(0).to(device)
            cmask = cmask.unsqueeze(0).to(device)
            with autocast('cuda', enabled=use_fp16):
                logits = outcome_model(ids, attn, cmask)
            probs = torch.softmax(logits.float(), dim=-1)[0]
            cls = int(probs.argmax())
            record["outcome"] = labels.get(cls, str(cls))
            record["outcome_confidence"] = round(float(probs[cls]), 4)
    return records


def write_extractions(records, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"  wrote {path}  ({len(records)} judgments)")
