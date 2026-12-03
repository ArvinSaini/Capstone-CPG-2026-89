"""Paragraph labels from the headnote: embedding similarity and the greedy ROUGE-2 oracle."""
import re

_SENT_RE = re.compile(r"(?<=[.;?])\s+")


def labels_from_sims(sims, k):
    order = sorted(range(len(sims)), key=lambda i: (-sims[i], i))
    positive = set(order[:k])
    return [1 if i in positive else 0 for i in range(len(sims))]


def headnote_sentences(headnote, min_words=4, max_sentences=40):
    sents = [s.strip() for s in _SENT_RE.split(headnote or "")]
    sents = [s for s in sents if len(s.split()) >= min_words]
    return sents[:max_sentences]


class ParagraphEmbedder:

    def __init__(self, config, device=None):
        import torch
        from models.extractors import load_encoder, load_tokenizer
        self.device = device or config.device
        self.tokenizer = load_tokenizer(config.pretrained_model)
        self.encoder = load_encoder(config.pretrained_model).to(self.device)
        self.encoder.eval()
        self.max_length = config.embed_max_length
        self.batch_size = config.embed_batch_size
        self.use_fp16 = getattr(config, "use_fp16", False) and self.device == "cuda"
        self._torch = torch

    def embed(self, texts):
        torch = self._torch
        from torch.amp import autocast
        out = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                enc = self.tokenizer(batch, max_length=self.max_length,
                                     padding=True, truncation=True,
                                     return_tensors="pt").to(self.device)
                with autocast("cuda", enabled=self.use_fp16):
                    hidden = self.encoder(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / (mask.sum(1) + 1e-8)
                out.append(pooled.float().cpu())
        emb = torch.cat(out) if out else torch.zeros(0, 768)
        return torch.nn.functional.normalize(emb, dim=-1)


def silver_labels(headnote, paragraphs, embedder, k):
    sents = headnote_sentences(headnote)
    if not sents or not paragraphs:
        return [0] * len(paragraphs), [0.0] * len(paragraphs)
    torch = embedder._torch
    head_emb = embedder.embed(sents).mean(dim=0)
    head_emb = torch.nn.functional.normalize(head_emb, dim=-1)
    para_emb = embedder.embed(list(paragraphs))
    sims = (para_emb @ head_emb).tolist()
    return labels_from_sims(sims, min(k, len(paragraphs))), sims


def greedy_rouge_labels(headnote, paragraphs, k=3, n_gram=2):
    from evaluation.metrics import _tokens, rouge_n
    n = len(paragraphs)
    if n == 0:
        return []
    if not _tokens(headnote or ""):
        return [0] * n
    chosen = []
    for _ in range(min(k, n)):
        best, best_f = None, -1.0
        for i in range(n):
            if i in chosen:
                continue
            f = rouge_n(" ".join(paragraphs[j] for j in sorted(chosen + [i])), headnote, n_gram)
            if f > best_f:
                best, best_f = i, f
        chosen.append(best)
    picked = set(chosen)
    return [1 if i in picked else 0 for i in range(n)]
