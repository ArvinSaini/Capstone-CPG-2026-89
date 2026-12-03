"""Scoring paragraphs with a trained extractor checkpoint, and the untrained centroid scorer."""
import os

from config.extractor import Config as ExtractorConfig
from dataset_extraction.paragraph_dataset import tokenize_paragraphs
from inference.predictor import infer_model_name, merge_window_scores, plan_windows


def scores_for_mode(n, windows, per_window, mode):
    if mode == "window":
        return merge_window_scores(n, windows, per_window)
    if mode == "first":
        return merge_window_scores(n, windows[:1], per_window[:1])
    raise ValueError(f"unknown mode {mode!r}")


def fill_unscored(scores, floor=-1e4):
    return [floor if s is None else s for s in scores]


def load_extractor(path, model_name=None, config=None, device="cpu"):
    import torch
    from models.extractors import MODEL_REGISTRY
    config = config or ExtractorConfig()
    if not os.path.isfile(path):
        raise FileNotFoundError(f"extractor checkpoint not found: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    recorded = ck.get("model_name") if isinstance(ck, dict) else None
    if model_name and recorded and model_name != recorded:
        raise ValueError(f"{path}: asked for {model_name} but the checkpoint records {recorded}")
    name = model_name or recorded or infer_model_name(path) or "integral"
    model = MODEL_REGISTRY[name](config)
    model.load_state_dict(ck.get("model_state_dict", ck))
    model.to(device).eval()
    info = {"name": name, "checkpoint": os.path.abspath(path),
            "epoch": ck.get("epoch") if isinstance(ck, dict) else None,
            "best_val_map": ck.get("best_val_map") if isinstance(ck, dict) else None}
    return model, name, info


def window_outputs(model, model_name, paras, tokenizer, config, device, use_fp16=False):
    import torch
    from torch.amp import autocast
    size = config.max_paragraphs
    windows = plan_windows(len(paras), size, "first" if model_name == "truncation" else "window")
    per_window = []
    with torch.no_grad():
        for start, end in windows:
            ids, attn, pmask = tokenize_paragraphs(paras[start:end], tokenizer, config)
            with autocast("cuda", enabled=use_fp16):
                logits, valid = model(ids.unsqueeze(0).to(device), attn.unsqueeze(0).to(device),
                                      pmask.unsqueeze(0).to(device))
            lg = logits[0, :end - start].float().cpu().tolist()
            ok = valid[0, :end - start].cpu().tolist()
            per_window.append([s if v else None for s, v in zip(lg, ok)])
    return windows, per_window


class CentroidScorer:

    def __init__(self, config=None, device="cpu"):
        from models.extractors import load_encoder, load_tokenizer
        self.config = config or ExtractorConfig()
        self.device = device
        self.tokenizer = load_tokenizer(self.config.pretrained_model)
        self.encoder = load_encoder(self.config.pretrained_model).to(device).eval()

    def embed(self, texts):
        import torch
        out = []
        with torch.no_grad():
            for s in range(0, len(texts), self.config.embed_batch_size):
                enc = self.tokenizer(texts[s:s + self.config.embed_batch_size],
                                     max_length=self.config.embed_max_length, padding=True,
                                     truncation=True, return_tensors="pt").to(self.device)
                hidden = self.encoder(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                out.append(((hidden * mask).sum(1) / (mask.sum(1) + 1e-8)).float().cpu())
        emb = torch.cat(out) if out else torch.zeros(0, self.config.hidden_size)
        return torch.nn.functional.normalize(emb, dim=-1)

    def score(self, paras):
        import torch
        emb = self.embed(list(paras))
        centre = torch.nn.functional.normalize(emb.mean(dim=0), dim=-1)
        return (emb @ centre).tolist()
