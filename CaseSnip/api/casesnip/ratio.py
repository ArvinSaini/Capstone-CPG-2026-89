"""The ratio extractor: scores every paragraph of a judgment and returns the top ones
in the court's own words."""
import time

import torch
from torch import nn

from casesnip.layers import DROPOUT, HIDDEN, IntegralBackbone, load_weights
from casesnip.paragraphs import has_usable_headnote, split_headnote, split_paragraphs
from casesnip.text import stated_outcome

MAX_PARAGRAPHS = 64
PARAGRAPH_TOKENS = 160
MIN_HEADNOTE_CHARS = 200
STATED = {0: "dismissed", 1: "accepted"}


class NoParagraphs(ValueError):
    pass


class RatioExtractor(IntegralBackbone):
    """One score per paragraph."""

    def __init__(self):
        super().__init__(MAX_PARAGRAPHS)
        self.scorer = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT),
                                    nn.Linear(HIDDEN, 1))

    def forward(self, input_ids, attention_mask, para_mask):
        return self.scorer(self.chunk_states(input_ids, attention_mask, para_mask)).squeeze(-1)


def tokenize_paragraphs(paragraphs, tokenizer):
    ids, attn = [], []
    for para in paragraphs[:MAX_PARAGRAPHS]:
        enc = tokenizer(para, max_length=PARAGRAPH_TOKENS, padding="max_length", truncation=True,
                        return_tensors="pt")
        ids.append(enc["input_ids"].squeeze(0))
        attn.append(enc["attention_mask"].squeeze(0))
    n = len(ids)
    while len(ids) < MAX_PARAGRAPHS:
        ids.append(torch.zeros(PARAGRAPH_TOKENS, dtype=torch.long))
        attn.append(torch.zeros(PARAGRAPH_TOKENS, dtype=torch.long))
    mask = torch.zeros(MAX_PARAGRAPHS)
    mask[:n] = 1
    return torch.stack(ids), torch.stack(attn), mask


def plan_windows(n, size, mode):
    """(start, end) paragraph ranges to score. A judgment longer than `size` is read in
    half-overlapping windows ("window") or only up to `size` paragraphs ("first")."""
    if mode not in ("window", "first"):
        raise ValueError(f"unknown long-document mode {mode!r}")
    if n <= size or mode == "first":
        return [(0, min(n, size))]
    stride = max(size // 2, 1)
    starts = list(range(0, n - size + 1, stride))
    if starts[-1] + size < n:
        starts.append(n - size)
    return [(s, s + size) for s in starts]


def merge_window_scores(n, windows, window_scores):
    """Mean score of each paragraph over the windows that read it, None if none did."""
    sums, counts = [0.0] * n, [0] * n
    for (start, _), scores in zip(windows, window_scores):
        for offset, s in enumerate(scores):
            sums[start + offset] += s
            counts[start + offset] += 1
    return [sums[i] / counts[i] if counts[i] else None for i in range(n)]


def top_paragraphs(scores, k):
    """Indices of the k best scored paragraphs; the earlier one wins a tie."""
    scored = [i for i, s in enumerate(scores) if s is not None]
    return sorted(scored, key=lambda i: (-scores[i], i))[:k]


class RatioPredictor:
    def __init__(self, weights, tokenizer):
        saved = load_weights(weights)
        self.model = RatioExtractor()
        self.model.load_state_dict(saved["model_state_dict"])
        self.model.eval()
        epoch = saved.get("epoch")
        self.model_info = {"name": "integral",
                           "kept_epoch": int(epoch) + 1 if isinstance(epoch, int) else None,
                           "val_map": saved.get("best_val_map")}
        self.tokenizer = tokenizer

    def predict(self, text, top_k=3, long_docs="window"):
        started = time.perf_counter()
        headnote, body = split_headnote(text)
        paragraphs, numbers, unnumbered = split_paragraphs(body)
        n = len(paragraphs)
        if n == 0:
            raise NoParagraphs("no paragraphs found")
        scores, windows, mode = self._score(paragraphs, long_docs)
        top = top_paragraphs(scores, top_k)
        rank = {i: r for r, i in enumerate(top, start=1)}

        records = [{"index": i, "para_no": numbers[i],
                    "score": None if scores[i] is None else round(scores[i], 4),
                    "rank": rank.get(i),
                    "position": round(0.0 if n <= 1 else i / (n - 1), 4),
                    "text": paragraphs[i]} for i in range(n)]
        reading_order = sorted(top)
        result = {
            "model": dict(self.model_info),
            "document": {"n_paragraphs": n,
                         "numbering": "fallback" if unnumbered else "printed",
                         "headnote_found": headnote is not None,
                         "headnote_usable": has_usable_headnote(headnote, MIN_HEADNOTE_CHARS),
                         "stated_verdict": STATED.get(stated_outcome(text))},
            "scoring": {"mode": mode, "windows": [list(w) for w in windows],
                        "n_scored": sum(s is not None for s in scores),
                        "window_size": MAX_PARAGRAPHS},
            "outcome": None,
            "ratio": [records[i] for i in top],
            "summary": {"para_nos": [numbers[i] for i in reading_order],
                        "text": "\n\n".join(paragraphs[i] for i in reading_order)},
            "faithfulness": None,
            "reference": None,
            "paragraphs": records,
        }
        result["caveats"] = self._caveats(result, top_k)
        result["seconds"] = round(time.perf_counter() - started, 2)
        return result

    def _score(self, paragraphs, long_docs):
        windows = plan_windows(len(paragraphs), MAX_PARAGRAPHS, long_docs)
        per_window = []
        with torch.no_grad():
            for start, end in windows:
                ids, attn, mask = tokenize_paragraphs(paragraphs[start:end], self.tokenizer)
                scores = self.model(ids.unsqueeze(0), attn.unsqueeze(0), mask.unsqueeze(0))
                per_window.append(scores[0, :end - start].float().tolist())
        scores = merge_window_scores(len(paragraphs), windows, per_window)
        if len(windows) > 1:
            mode = f"windowed ({len(windows)} windows of {MAX_PARAGRAPHS}, stride {MAX_PARAGRAPHS // 2})"
        elif len(paragraphs) > MAX_PARAGRAPHS:
            mode = f"first {MAX_PARAGRAPHS} paragraphs only (as evaluated)"
        else:
            mode = "single pass (as evaluated)"
        return scores, windows, mode

    def _caveats(self, result, top_k):
        doc, scoring = result["document"], result["scoring"]
        n = doc["n_paragraphs"]
        notes = ["Scores rank paragraphs within this judgment; they are not probabilities "
                 "(the extractor was trained with an up-weighted positive class)."]
        if len(scoring["windows"]) > 1:
            notes.append(f"The judgment has {n} paragraphs (> {MAX_PARAGRAPHS}); it was scored in "
                         "overlapping windows and the scores averaged. The evaluated protocol read "
                         f"the first {MAX_PARAGRAPHS} paragraphs only (use --long-docs first to "
                         "reproduce it).")
        elif scoring["n_scored"] < n:
            notes.append(f"Only {scoring['n_scored']} of {n} paragraphs were scored; the rest "
                         "were never read by the model.")
        if doc["numbering"] == "fallback":
            notes.append("The judgment has no printed paragraph numbers; 'para' numbers are "
                         "~120-word sentence groups counted from 1.")
        if doc["headnote_found"]:
            notes.append("An editor's headnote was found and removed before scoring: the model "
                         "never saw it.")
        if n <= top_k:
            notes.append(f"The judgment has only {n} paragraphs; every one is returned.")
        notes.append("No outcome model given (--judge): outcome and faithfulness were not computed.")
        return notes
