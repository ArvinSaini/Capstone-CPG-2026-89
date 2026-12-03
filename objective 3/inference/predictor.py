"""Ratio extraction for a single judgment (PDF or text): top paragraphs, optional outcome, faithfulness and headnote comparison."""
import os
import random
import re
import time

from preprocessing.headnote import has_usable_headnote, split_headnote, split_paragraphs

TEXT_EXTENSIONS = (".txt", ".text")
SUPPORTED_EXTENSIONS = (".pdf",) + TEXT_EXTENSIONS
MIN_TEXT_CHARS = 50
OUTCOME_LABELS = {0: "dismissed", 1: "accepted"}


def read_document(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        from preprocessing.pdf_text import extract_text_from_pdf
        text = extract_text_from_pdf(path)
    elif ext in TEXT_EXTENSIONS:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    else:
        raise ValueError(f"unsupported file type {ext!r} ({path}): give a "
                         + " / ".join(SUPPORTED_EXTENSIONS) + " file")
    if len(text.strip()) < MIN_TEXT_CHARS:
        raise ValueError(f"no extractable text in {path}; a scanned PDF "
                         "needs OCR before prediction")
    return text


def collect_inputs(paths):
    out, seen = [], set()
    for p in paths:
        if os.path.isdir(p):
            found = []
            for root, _, files in os.walk(p):
                found += [os.path.join(root, f) for f in files
                          if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS]
            items = sorted(found)
        else:
            items = [p]
        for item in items:
            key = os.path.abspath(item)
            if key not in seen:
                seen.add(key)
                out.append(item)
    return out


def prepare_document(text, config):
    headnote, body = split_headnote(text)
    paragraphs, numbers, unnumbered = split_paragraphs(body)
    usable = has_usable_headnote(headnote, config.min_headnote_chars)
    return {"headnote_found": headnote is not None,
            "headnote_usable": usable,
            "headnote": headnote if usable else None,
            "paragraphs": paragraphs, "numbers": numbers,
            "unnumbered": unnumbered}


def plan_windows(n, size, mode):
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
    sums, counts = [0.0] * n, [0] * n
    for (start, _), scores in zip(windows, window_scores):
        for offset, s in enumerate(scores):
            if s is not None:
                sums[start + offset] += s
                counts[start + offset] += 1
    return [sums[i] / counts[i] if counts[i] else None for i in range(n)]


def rank_scored(scores, k):
    cand = [i for i, s in enumerate(scores) if s is not None]
    return sorted(cand, key=lambda i: (-scores[i], i))[:k]


def relative_position(i, n):
    return 0.0 if n <= 1 else i / (n - 1)


def infer_model_name(checkpoint_path):
    m = re.match(r"ratio_(integral_nogate|integral_noposbias|"
                 r"integral_singlescale|integral_noattn|integral|self_attention|truncation|meanpool)_",
                 os.path.basename(checkpoint_path or ""))
    return m.group(1) if m else None


def random_subsets(n, k, draws, seed):
    rng = random.Random(seed)
    return [sorted(rng.sample(range(n), k)) for _ in range(draws)]


def faithfulness_variants(paras, top, random_sets):
    def keep(idx):
        idx = set(idx)
        return " ".join(p for i, p in enumerate(paras) if i in idx)

    def drop(idx):
        idx = set(idx)
        return " ".join(p for i, p in enumerate(paras) if i not in idx)

    out = [" ".join(paras), drop(top), keep(top)]
    for r in random_sets:
        out += [drop(r), keep(r)]
    return out


def faithfulness_from_probs(p, draws):
    full = p[0]
    rand_comp = [full - p[3 + 2 * d] for d in range(draws)]
    rand_suff = [full - p[4 + 2 * d] for d in range(draws)]
    comp, suff = full - p[1], full - p[2]
    rc = sum(rand_comp) / draws if draws else 0.0
    rs = sum(rand_suff) / draws if draws else 0.0
    return {"p_full": full, "p_without_extracted": p[1], "p_only_extracted": p[2],
            "comprehensiveness": comp, "sufficiency": suff,
            "random": {"draws": draws, "comprehensiveness": rc, "sufficiency": rs},
            "shown": bool(draws) and comp > rc and suff < rs}


class RatioPredictor:

    def __init__(self, checkpoint, model_name=None, judge_checkpoint=None,
                 config=None, device=None, top_k=None, long_docs="window",
                 faithfulness=True, reference=True, random_draws=5,
                 seed=16911, judge_batch=4):
        import torch
        from models.extractors import MODEL_REGISTRY, load_tokenizer
        if config is None:
            from config.extractor import Config
            config = Config()
        if device:
            config.device = device
        self.config = config
        self.device = config.device
        self.use_fp16 = getattr(config, "use_fp16", False) and self.device == "cuda"
        self.top_k = top_k or config.extract_top_k
        self.long_docs = long_docs
        plan_windows(1, 1, long_docs)
        self.do_faithfulness = faithfulness
        self.do_reference = reference
        self.random_draws = random_draws
        self.seed = seed
        self.judge_batch = judge_batch

        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"extractor checkpoint not found: {checkpoint}")
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        recorded = ck.get("model_name") if isinstance(ck, dict) else None
        if model_name and recorded and model_name != recorded:
            raise ValueError(f"--model {model_name} but the checkpoint records {recorded}")
        name = model_name or recorded or infer_model_name(checkpoint) or "integral"
        if name not in MODEL_REGISTRY:
            raise ValueError(f"unknown model {name!r}; one of {', '.join(MODEL_REGISTRY)}")
        self.model_name = name
        model = MODEL_REGISTRY[name](config)
        try:
            model.load_state_dict(ck.get("model_state_dict", ck))
        except RuntimeError as e:
            raise RuntimeError(f"{checkpoint} does not match the {name.upper()} "
                               f"architecture (pass the right --model): {e}") from e
        model.to(self.device).eval()
        self.model = model
        epoch = ck.get("epoch") if isinstance(ck, dict) else None
        self.model_info = {
            "name": name, "checkpoint": os.path.abspath(checkpoint),
            "kept_epoch": int(epoch) + 1 if isinstance(epoch, int) else None,
            "val_map": ck.get("best_val_map") if isinstance(ck, dict) else None}
        del ck
        self.tokenizer = load_tokenizer(config.pretrained_model)

        self.judge = None
        self.judge_path = None
        if judge_checkpoint:
            from models.outcome_judge import load_outcome_model
            self.judge = load_outcome_model(config, judge_checkpoint, self.device)
            self.judge_path = os.path.abspath(judge_checkpoint)
        self._embedder = None

    def predict_file(self, path):
        result = self.predict_text(read_document(path), source=path)
        result["file"] = os.path.abspath(path)
        return result

    def predict_text(self, text, source="<text>"):
        from preprocessing.pdf_text import extract_judgment_label
        t0 = time.perf_counter()
        doc = prepare_document(text, self.config)
        paras, numbers = doc["paragraphs"], doc["numbers"]
        n = len(paras)
        if n == 0:
            raise ValueError(f"{source}: no paragraphs found after the headnote split")
        scores, windows, mode = self._score(paras)
        top = rank_scored(scores, self.top_k)
        rank_of = {i: r for r, i in enumerate(top, start=1)}

        records = [{"index": i, "para_no": numbers[i],
                    "score": None if scores[i] is None else round(scores[i], 4),
                    "rank": rank_of.get(i),
                    "position": round(relative_position(i, n), 4),
                    "text": paras[i]} for i in range(n)]
        reading = sorted(top)
        stated = extract_judgment_label(text)

        outcome = faith = None
        if self.judge is not None:
            outcome, faith = self._judge(paras, top)
        reference = None
        if self.do_reference and doc["headnote"]:
            reference = self._reference(doc["headnote"], paras, numbers, scores, top)

        result = {
            "file": source,
            "model": dict(self.model_info),
            "document": {"n_paragraphs": n,
                         "numbering": "fallback" if doc["unnumbered"] else "printed",
                         "headnote_found": doc["headnote_found"],
                         "headnote_usable": doc["headnote_usable"],
                         "stated_verdict": OUTCOME_LABELS.get(stated)},
            "scoring": {"mode": mode, "windows": [list(w) for w in windows],
                        "n_scored": sum(s is not None for s in scores),
                        "window_size": self.config.max_paragraphs},
            "outcome": outcome,
            "ratio": [records[i] for i in top],
            "summary": {"para_nos": [numbers[i] for i in reading],
                        "text": "\n\n".join(paras[i] for i in reading)},
            "faithfulness": faith,
            "reference": reference,
            "paragraphs": records,
        }
        result["caveats"] = self._caveats(result)
        result["seconds"] = round(time.perf_counter() - t0, 2)
        return result

    def _score(self, paras):
        import torch
        from torch.amp import autocast
        from dataset_extraction.paragraph_dataset import tokenize_paragraphs

        size = self.config.max_paragraphs
        mode = "first" if self.model_name == "truncation" else self.long_docs
        windows = plan_windows(len(paras), size, mode)
        per_window = []
        with torch.no_grad():
            for start, end in windows:
                ids, attn, pmask = tokenize_paragraphs(paras[start:end],
                                                       self.tokenizer, self.config)
                with autocast("cuda", enabled=self.use_fp16):
                    logits, valid = self.model(ids.unsqueeze(0).to(self.device),
                                               attn.unsqueeze(0).to(self.device),
                                               pmask.unsqueeze(0).to(self.device))
                lg = logits[0, :end - start].float().cpu().tolist()
                ok = valid[0, :end - start].cpu().tolist()
                per_window.append([s if v else None for s, v in zip(lg, ok)])
        scores = merge_window_scores(len(paras), windows, per_window)
        if len(windows) > 1:
            label = f"windowed ({len(windows)} windows of {size}, stride {size // 2})"
        elif len(paras) > size:
            label = f"first {size} paragraphs only (as evaluated)"
        else:
            label = "single pass (as evaluated)"
        if self.model_name == "truncation":
            label = f"first {self.config.trunc_token_budget} tokens only (TRUNCATION)"
        return scores, windows, label

    def _judge_probs(self, texts):
        import torch
        from torch.amp import autocast
        from evaluation.ranking import _tokenize_doc
        out = []
        with torch.no_grad():
            for s in range(0, len(texts), self.judge_batch):
                parts = [_tokenize_doc(t, self.tokenizer, self.config)
                         for t in texts[s:s + self.judge_batch]]
                ids, attn, cmask = (torch.stack(x).to(self.device) for x in zip(*parts))
                with autocast("cuda", enabled=self.use_fp16):
                    logits = self.judge(ids, attn, cmask)
                out += torch.softmax(logits.float(), dim=-1).cpu().tolist()
        return out

    def _judge(self, paras, top):
        k = len(top)
        can_faith = self.do_faithfulness and 0 < k < len(paras)
        draws = self.random_draws if can_faith else 0
        rand = random_subsets(len(paras), k, draws, self.seed) if draws else []
        texts = (faithfulness_variants(paras, top, rand) if can_faith
                 else [" ".join(paras)])
        probs = self._judge_probs(texts)
        cls = max(range(len(probs[0])), key=lambda c: probs[0][c])
        outcome = {"predicted": OUTCOME_LABELS.get(cls, str(cls)),
                   "confidence": round(probs[0][cls], 4), "judge": self.judge_path}
        if not can_faith:
            return outcome, None
        faith = faithfulness_from_probs([p[cls] for p in probs], draws)
        faith["k"] = k
        faith["class"] = outcome["predicted"]
        faith["includes_final_paragraph"] = (len(paras) - 1) in top
        return outcome, faith

    def _reference(self, headnote, paras, numbers, scores, top):
        from evaluation.metrics import (average_precision, position_scores,
                                 precision_at_k, rouge_scores, topk_indices)
        from models.extractors import NEG_SCORE
        from preprocessing.labels import ParagraphEmbedder, silver_labels
        k = self.top_k
        last = topk_indices(position_scores(len(paras), "last"), k)

        def rouge(idx):
            return {m: round(v, 4) for m, v in
                    rouge_scores(" ".join(paras[i] for i in idx), headnote).items()}

        out = {"headnote": headnote, "rouge_model": rouge(top), "rouge_last_k": rouge(last)}
        if self._embedder is None:
            self._embedder = ParagraphEmbedder(self.config, self.device)
        labels, _ = silver_labels(headnote, paras, self._embedder, self.config.silver_top_k)
        model_scores = [NEG_SCORE if s is None else s for s in scores]
        last_scores = position_scores(len(paras), "last")

        def ranking(s):
            return {"ap": round(average_precision(s, labels) or 0.0, 4),
                    "p@1": round(precision_at_k(s, labels, 1), 4),
                    "p@3": round(precision_at_k(s, labels, 3), 4)}

        out["silver_para_nos"] = [numbers[i] for i, lab in enumerate(labels) if lab]
        out["silver_model"] = ranking(model_scores)
        out["silver_last_k"] = ranking(last_scores)
        return out

    def _caveats(self, r):
        size = self.config.max_paragraphs
        n = r["document"]["n_paragraphs"]
        notes = ["Scores rank paragraphs within this judgment; they are not "
                 "probabilities (the extractor was trained with an up-weighted "
                 "positive class)."]
        if len(r["scoring"]["windows"]) > 1:
            notes.append(f"The judgment has {n} paragraphs (> {size}); it was scored "
                         f"in overlapping windows and the scores averaged. The "
                         f"evaluated protocol read the first {size} paragraphs only "
                         "(use --long-docs first to reproduce it).")
        elif r["scoring"]["n_scored"] < n:
            notes.append(f"Only {r['scoring']['n_scored']} of {n} paragraphs were "
                         "scored; the rest were never read by the model.")
        if r["document"]["numbering"] == "fallback":
            notes.append("The judgment has no printed paragraph numbers; 'para' "
                         "numbers are ~120-word sentence groups counted from 1.")
        if r["document"]["headnote_found"]:
            notes.append("An editor's headnote was found and removed before "
                         "scoring: the model never saw it.")
        if n <= self.top_k:
            notes.append(f"The judgment has only {n} paragraphs; every one is returned.")
        f = r["faithfulness"]
        if f and f.get("includes_final_paragraph"):
            notes.append("The extraction includes the final paragraph, which usually "
                         "states the order itself; part of the judge's confidence "
                         "drop can come from deleting the verdict, not the reasoning.")
        o, stated = r["outcome"], r["document"]["stated_verdict"]
        if o and stated and o["predicted"] != stated:
            notes.append(f"The judge predicts '{o['predicted']}' but the text "
                         f"states '{stated}'; trust the text.")
        if o is None:
            notes.append("No outcome model given (--judge): outcome and "
                         "faithfulness were not computed.")
        return notes
