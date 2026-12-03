"""The areas of law a judgment deals with, and the citations that support each one."""
import json
from collections import Counter

import torch
from torch import nn

from casesnip.citations import extract_citations, normalize
from casesnip.layers import DROPOUT, HIDDEN, IntegralBackbone, chunk_inputs, load_weights
from casesnip.taxonomy import AREAS, area_of_citation
from casesnip.text import split_chunks

MAX_CHUNKS = 48
CHUNK_TOKENS = 512


class PerAreaReadout(nn.Module):
    """Each area has its own query that attends over the chunks, so every area reads the
    parts of the judgment that matter to it."""

    def __init__(self, num_areas):
        super().__init__()
        self.key = nn.Linear(HIDDEN, HIDDEN)
        self.query = nn.Parameter(torch.zeros(num_areas, HIDDEN))
        self.hidden = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT))
        self.out_weight = nn.Parameter(torch.zeros(num_areas, HIDDEN))
        self.out_bias = nn.Parameter(torch.zeros(num_areas))

    def forward(self, x, chunk_mask):
        scores = (torch.tanh(self.key(x)) @ self.query.t()).transpose(1, 2)
        keep = (chunk_mask > 0).unsqueeze(1)
        scores = scores.masked_fill(~keep, torch.finfo(scores.dtype).min)
        alpha = torch.softmax(scores, dim=-1) * keep.to(scores.dtype)
        h = self.hidden(torch.bmm(alpha, x))
        return (h * self.out_weight).sum(dim=-1) + self.out_bias


class AreasClassifier(IntegralBackbone):
    def __init__(self):
        super().__init__(MAX_CHUNKS, additive=True)
        self.classifier = PerAreaReadout(len(AREAS))

    def forward(self, input_ids, attention_mask, chunk_mask):
        return self.classifier(self.chunk_states(input_ids, attention_mask, chunk_mask), chunk_mask)


class AreasPredictor:
    def __init__(self, weights, thresholds, tokenizer):
        saved = load_weights(weights)
        if saved.get("readout") != "per_area" or any(saved.get("kernel_flags", {}).values()):
            raise ValueError("these weights were trained for a different model layout")
        self.model = AreasClassifier()
        self.model.load_state_dict(saved["model_state_dict"])
        self.model.eval()
        self.tokenizer = tokenizer
        with open(thresholds, encoding="utf-8") as f:
            spec = json.load(f)
        if spec["areas"] != list(AREAS):
            raise ValueError("thresholds were tuned for a different list of areas")
        self.thresholds = spec["thresholds"]

    def probs(self, text):
        """Probability of each area, in AREAS order."""
        chunks = split_chunks(normalize(text), MAX_CHUNKS)
        ids, attn, mask = chunk_inputs(chunks, self.tokenizer, MAX_CHUNKS, CHUNK_TOKENS)
        if not mask.any():
            return None
        with torch.no_grad():
            logits = self.model(ids.unsqueeze(0), attn.unsqueeze(0), mask.unsqueeze(0))
        return torch.sigmoid(logits.float())[0].tolist()


def citation_evidence(text):
    """{area: [{"kind", "name", "count"}, ...]}, most cited first."""
    counts = Counter()
    for kind, name in extract_citations(text or ""):
        area = area_of_citation(kind, name)
        if area:
            counts[(area, kind, name)] += 1
    out = {}
    for (area, kind, name), n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        out.setdefault(area, []).append({"kind": kind, "name": name, "count": n})
    return out


def assemble_areas(probs, thresholds, evidence):
    """Areas whose probability reaches their threshold, most likely first, each with its
    citations. Areas that are cited but not predicted are listed separately."""
    predicted, also_cited = [], []
    for i, area in enumerate(AREAS):
        if probs[i] >= thresholds[i]:
            predicted.append({"area": area, "probability": round(float(probs[i]), 4),
                              "citations": evidence.get(area, [])})
        elif evidence.get(area):
            also_cited.append({"area": area, "citations": evidence[area]})
    predicted.sort(key=lambda a: -a["probability"])
    return {"predicted": predicted, "also_cited": also_cited}
