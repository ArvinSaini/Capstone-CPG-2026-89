"""Loading the rhetorical-role corpus: judgments, sentence spans and role labels."""
import json
import random
from dataclasses import dataclass, replace

ROLES = ("PREAMBLE", "FAC", "RLC", "ISSUE", "ARG_PETITIONER", "ARG_RESPONDENT",
         "ANALYSIS", "STA", "PRE_RELIED", "PRE_NOT_RELIED", "RATIO", "RPC", "NONE")
ROLE_INDEX = {r: i for i, r in enumerate(ROLES)}
RATIO = ROLE_INDEX["RATIO"]


@dataclass
class Doc:
    doc_id: str
    text: str
    sentences: list
    spans: list
    labels: list | None
    group: str | None
    split: str


def _group(meta):
    if isinstance(meta, dict):
        return meta.get("group")
    if isinstance(meta, str):
        return meta
    return None


def parse_record(rec, split, fallback_id=None):
    text = (rec.get("data") or {}).get("text") or ""
    anns = rec.get("annotations") or []
    result = anns[0].get("result", []) if anns else []
    items = sorted((r["value"] for r in result if "value" in r),
                   key=lambda v: (int(v["start"]), int(v["end"])))
    sentences, spans, labels = [], [], []
    labelled = True
    for v in items:
        s, e = int(v["start"]), int(v["end"])
        sentences.append(v.get("text") if v.get("text") is not None else text[s:e])
        spans.append((s, e))
        labs = v.get("labels") or []
        if not labs:
            labelled = False
            continue
        if labs[0] not in ROLE_INDEX:
            raise ValueError(f"record {rec.get('id')}: unknown role {labs[0]!r}")
        labels.append(ROLE_INDEX[labs[0]])
    doc_id = str(rec["id"]) if rec.get("id") is not None else str(fallback_id)
    return Doc(doc_id=doc_id, text=text, sentences=sentences, spans=spans,
               labels=labels if labelled and items else None,
               group=_group(rec.get("meta")), split=split)


def load_split(path, split):
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    stripped = raw.lstrip()
    if stripped.startswith("["):
        records = json.loads(stripped)
    else:
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    docs = [parse_record(r, split, f"{split}-{i:04d}") for i, r in enumerate(records)]
    docs = [d for d in docs if d.sentences]
    ids = [d.doc_id for d in docs]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"{path}: duplicate judgment IDs {dup[:5]}")
    return docs


def is_labelled(docs):
    return bool(docs) and all(d.labels is not None for d in docs)


def split_train_val(docs, val_frac, seed):
    idx = list(range(len(docs)))
    random.Random(seed).shuffle(idx)
    n_val = max(1, int(len(docs) * val_frac))
    val_idx = set(idx[:n_val])
    train = [replace(d, split="train") for i, d in enumerate(docs) if i not in val_idx]
    val = [replace(d, split="val") for i, d in enumerate(docs) if i in val_idx]
    return train, val


def corpus_stats(docs):
    counts = {r: 0 for r in ROLES}
    for d in docs:
        for lab in d.labels or []:
            counts[ROLES[lab]] += 1
    lengths = [len(d.sentences) for d in docs]
    return {"n_docs": len(docs), "n_sentences": sum(lengths),
            "max_sentences": max(lengths) if lengths else 0,
            "mean_sentences": sum(lengths) / len(lengths) if lengths else 0.0,
            "labelled": is_labelled(docs), "label_counts": counts}
