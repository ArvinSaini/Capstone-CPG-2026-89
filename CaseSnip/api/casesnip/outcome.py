"""The outcome of the appeal. The judgment's own closing words are used when it states
the result; the model is asked only when it does not."""
import torch
from torch import nn

from casesnip.layers import (DROPOUT, HIDDEN, IntegralBackbone, chunk_inputs, load_weights,
                             masked_max)
from casesnip.text import closing_words, split_chunks, stated_outcome

MAX_CHUNKS = 24
CHUNK_TOKENS = 512
LABELS = {1: "allowed", 0: "dismissed"}


class OutcomeClassifier(IntegralBackbone):
    def __init__(self):
        super().__init__(MAX_CHUNKS)
        self.classifier = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT),
                                        nn.Linear(HIDDEN, len(LABELS)))

    def forward(self, input_ids, attention_mask, chunk_mask):
        states = self.chunk_states(input_ids, attention_mask, chunk_mask)
        return self.classifier(masked_max(states, chunk_mask))


class OutcomePredictor:
    def __init__(self, weights, tokenizer):
        self.model = OutcomeClassifier()
        self.model.load_state_dict(load_weights(weights)["model_state_dict"])
        self.model.eval()
        self.tokenizer = tokenizer

    def predict(self, text):
        """(label, confidence) from the whole judgment."""
        ids, attn, mask = chunk_inputs(split_chunks(text, MAX_CHUNKS), self.tokenizer,
                                       MAX_CHUNKS, CHUNK_TOKENS)
        with torch.no_grad():
            logits = self.model(ids.unsqueeze(0), attn.unsqueeze(0), mask.unsqueeze(0))
        p = torch.softmax(logits.float(), dim=-1)[0]
        cls = int(torch.argmax(p))
        return LABELS[cls], round(float(p[cls]), 4)


def decide_outcome(text, predict):
    """What the judgment says, else the model's prediction (predict(text) -> (label,
    confidence)), else nothing."""
    label = stated_outcome(text) if text else -1
    if label in LABELS:
        found = closing_words(text)
        return {"source": "judgment", "label": LABELS[label],
                "evidence": found[1] if found and found[0] == label else None, "confidence": None}
    if predict is None or not text:
        return {"source": None, "label": None, "evidence": None, "confidence": None}
    label, confidence = predict(text)
    return {"source": "model", "label": label, "evidence": None, "confidence": confidence}
