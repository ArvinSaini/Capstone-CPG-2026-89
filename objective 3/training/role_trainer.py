"""Training loop for the role labeller: cross-entropy or CRF loss, early stopping on validation micro-F1."""
import gc
import json
import os

import torch
from torch.amp import GradScaler, autocast
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup


def ckpt_names(model_name, save_dir=None):
    best, latest = f"rr_{model_name}_best.pt", f"rr_{model_name}_latest.pt"
    if save_dir:
        best, latest = os.path.join(save_dir, best), os.path.join(save_dir, latest)
    return best, latest


def history_path(model_name, run_tag=None):
    suffix = f"_{run_tag}" if run_tag else ""
    return os.path.join("history", f"rr_{model_name}{suffix}_history.json")


def build_optimizer(model, config):
    enc = list(model.encoder.parameters())
    integ = list(model.integration_layers.parameters()) if hasattr(model, "integration_layers") else []
    crf = list(model.crf.parameters()) if hasattr(model, "crf") else []
    grouped = {id(p) for p in enc} | {id(p) for p in integ} | {id(p) for p in crf}
    other = [p for p in model.parameters() if id(p) not in grouped]
    groups = [{"params": enc, "lr": config.learning_rate}]
    if integ:
        groups.append({"params": integ, "lr": config.integration_lr})
    groups.append({"params": other, "lr": config.head_lr})
    if crf:
        groups.append({"params": crf, "lr": config.crf_lr})
    return torch.optim.AdamW(groups, weight_decay=config.weight_decay)


def window_loss(model, logits, labels, sent_mask, criterion):
    crf = getattr(model, "crf", None)
    if crf is None:
        return criterion(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))
    return crf.nll(logits.float(), labels, sent_mask) / sent_mask.sum().clamp(min=1)


def train_model(model, model_name, config, train_loader, validate):
    device = config.device
    use_fp16 = getattr(config, "use_fp16", False) and device == "cuda"
    save_dir = getattr(config, "save_dir", None)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    ckpt_best, ckpt_latest = ckpt_names(model_name, save_dir)
    hist_file = history_path(model_name, getattr(config, "run_tag", None))

    resuming = config.resume_checkpoint and os.path.exists(ckpt_latest)
    if os.path.exists(ckpt_best) and not resuming:
        print(f"Skipping {model_name.upper()}: '{ckpt_best}' exists. Delete it to retrain.")
        return {"skipped": True}

    model.to(device)
    optimizer = build_optimizer(model, config)
    accum = config.gradient_accumulation_steps
    total_steps = max(-(-len(train_loader) // accum) * config.num_epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * config.warmup_ratio), total_steps)
    scaler = GradScaler("cuda", enabled=use_fp16)
    patience = config.early_stopping_patience

    best, best_epoch, no_improve, start_epoch = -1.0, -1, 0, 0
    history = {"train_loss": [], "val_micro_f1": [], "val_macro_f1": []}

    if resuming:
        print(f"  Resuming from {ckpt_latest}")
        try:
            ck = torch.load(ckpt_latest, map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state_dict"])
            optimizer.load_state_dict(ck["optimizer_state_dict"])
            scheduler.load_state_dict(ck["scheduler_state_dict"])
            scaler.load_state_dict(ck["scaler_state_dict"])
            start_epoch = ck["epoch"] + 1
            best, best_epoch = ck["best_val_micro_f1"], ck["best_epoch"]
            no_improve = ck.get("no_improve", 0)
            del ck
            gc.collect()
        except Exception as e:
            print(f"  Could not resume from '{ckpt_latest}' ({e}); starting fresh.")
            best, best_epoch, no_improve, start_epoch = -1.0, -1, 0, 0
        if os.path.exists(hist_file) and start_epoch:
            with open(hist_file, encoding="utf-8") as f:
                prev = json.load(f)
            history = {k: prev.get(k, [])[:start_epoch] for k in history}
        if no_improve >= patience or start_epoch >= config.num_epochs:
            print("  Training already finished; nothing to resume.")
            return _summary(hist_file, best_epoch, best)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nTraining {model_name.upper()} (FP16={use_fp16}, params={n_params:,})")
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)

    for epoch in range(start_epoch, config.num_epochs):
        model.train()
        total = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(tqdm(train_loader, desc=f"  Epoch {epoch + 1}", leave=False)):
            ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            smask = batch["sent_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with autocast("cuda", enabled=use_fp16):
                logits = model(ids, attn, smask)
            loss = window_loss(model, logits, labels, smask, criterion) / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
            total += loss.item() * accum

        train_loss = total / max(len(train_loader), 1)
        val = validate(model)
        vf1 = val["micro_f1"]
        print(f"  Epoch {epoch + 1}/{config.num_epochs}: train loss {train_loss:.4f}, "
              f"val micro-F1 {vf1:.4f}, macro-F1 {val['macro_f1']:.4f}")
        history["train_loss"].append(train_loss)
        history["val_micro_f1"].append(vf1)
        history["val_macro_f1"].append(val["macro_f1"])
        os.makedirs(os.path.dirname(hist_file), exist_ok=True)
        with open(hist_file, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        improved = vf1 > best + 1e-4
        if improved:
            best, best_epoch, no_improve = vf1, epoch, 0
        else:
            no_improve += 1
        state = {"model_name": model_name, "epoch": epoch, "best_epoch": best_epoch,
                 "best_val_micro_f1": best, "no_improve": no_improve,
                 "model_state_dict": model.state_dict(),
                 "optimizer_state_dict": optimizer.state_dict(),
                 "scheduler_state_dict": scheduler.state_dict(),
                 "scaler_state_dict": scaler.state_dict()}
        torch.save(state, ckpt_latest)
        if improved:
            torch.save(state, ckpt_best)
            print(f"  New best micro-F1 {vf1:.4f}")
        else:
            print(f"  No improvement ({no_improve}/{patience})")
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break
    return _summary(hist_file, best_epoch, best)


def slim_checkpoint(model_name, save_dir=None):
    best, latest = ckpt_names(model_name, save_dir)
    before = sum(os.path.getsize(p) for p in (best, latest) if os.path.exists(p))
    if os.path.exists(best):
        ck = torch.load(best, map_location="cpu", weights_only=False)
        keep = {k: ck[k] for k in ("model_name", "epoch", "best_epoch", "best_val_micro_f1",
                                   "model_state_dict") if k in ck}
        del ck
        tmp = best + ".tmp"
        torch.save(keep, tmp)
        os.replace(tmp, best)
    if os.path.exists(latest):
        os.remove(latest)
    after = os.path.getsize(best) if os.path.exists(best) else 0
    return before - after


def _summary(hist_file, best_epoch0, best):
    epochs_run = None
    if os.path.exists(hist_file):
        with open(hist_file, encoding="utf-8") as f:
            epochs_run = len(json.load(f).get("val_micro_f1", []))
    return {"skipped": False, "best_epoch": int(best_epoch0) + 1,
            "best_val_micro_f1": float(best), "epochs_run": epochs_run}
