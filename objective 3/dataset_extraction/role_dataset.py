"""Tokenised role-corpus documents and the sentence-window dataset."""
import torch
from torch.utils.data import Dataset

from preprocessing.windows import plan_windows

CACHE_VERSION = 1
IGNORE = -100


def encode_docs(docs, tokenizer, max_length, batch=256):
    out = []
    for d in docs:
        ids, attn = [], []
        for s in range(0, len(d.sentences), batch):
            enc = tokenizer(list(d.sentences[s:s + batch]), max_length=max_length,
                            padding="max_length", truncation=True, return_tensors="pt")
            ids.append(enc["input_ids"])
            attn.append(enc["attention_mask"])
        out.append({"doc_id": d.doc_id, "split": d.split,
                    "input_ids": torch.cat(ids).long(),
                    "attention_mask": torch.cat(attn).long(),
                    "labels": None if d.labels is None else torch.tensor(d.labels, dtype=torch.long)})
    return out


def truncated_share(docs, tokenizer, max_length):
    n = over = 0
    for d in docs:
        lengths = [len(x) for x in tokenizer(list(d.sentences))["input_ids"]]
        n += len(lengths)
        over += sum(1 for x in lengths if x > max_length)
    return over / n if n else 0.0


class WindowDataset(Dataset):
    def __init__(self, docs, window, stride):
        self.docs = docs
        self.window = window
        self.items = [(d, s, e) for d, doc in enumerate(docs)
                      for s, e in plan_windows(doc["input_ids"].shape[0], window, stride)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        d, s, e = self.items[i]
        doc = self.docs[d]
        n, w = e - s, self.window
        length = doc["input_ids"].shape[1]
        ids = torch.zeros(w, length, dtype=torch.long)
        attn = torch.zeros(w, length, dtype=torch.long)
        ids[:n] = doc["input_ids"][s:e]
        attn[:n] = doc["attention_mask"][s:e]
        smask = torch.zeros(w)
        smask[:n] = 1
        labels = torch.full((w,), IGNORE, dtype=torch.long)
        if doc["labels"] is not None:
            labels[:n] = doc["labels"][s:e]
        return {"input_ids": ids, "attention_mask": attn, "sent_mask": smask,
                "labels": labels, "doc": d, "start": s, "length": n}
