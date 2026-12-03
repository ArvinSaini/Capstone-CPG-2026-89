"""Training loop for the paragraph extractors: weighted BCE, warm-up schedule, early stopping on validation MAP."""
import gc
import json
import os

import torch
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from evaluation.ranking import collect_ranking


def ckpt_names(model_name, save_dir=None):
    best, latest = f"ratio_{model_name}_best.pt", f"ratio_{model_name}_latest.pt"
    if save_dir:
        best = os.path.join(save_dir, best)
        latest = os.path.join(save_dir, latest)
    return best, latest


def history_path(model_name, run_tag=None):
    suffix = f"_{run_tag}" if run_tag else ""
    return os.path.join('history', f"ratio_{model_name}{suffix}_history.json")


def run_summary(hist_file, best_epoch0, best_val_map):
    epochs_run = None
    if os.path.exists(hist_file):
        with open(hist_file, encoding='utf-8') as f:
            epochs_run = len(json.load(f).get('val_map', []))
    return {'best_epoch': int(best_epoch0) + 1, 'best_val_map': float(best_val_map),
            'epochs_run': epochs_run}


def build_optimizer(model, model_name, config):
    if model_name.startswith('integral'):
        enc = list(model.encoder.parameters())
        integ = list(model.integration_layers.parameters())
        grouped = {id(p) for p in enc} | {id(p) for p in integ}
        other = [p for p in model.parameters() if id(p) not in grouped]
        return torch.optim.AdamW([
            {'params': enc, 'lr': config.learning_rate},
            {'params': integ, 'lr': config.integration_lr},
            {'params': other, 'lr': config.learning_rate},
        ], weight_decay=config.weight_decay)
    return torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                             weight_decay=config.weight_decay)


def compute_pos_weight(dataset, cap=20.0):
    pos = real = 0.0
    for i in range(len(dataset)):
        item = dataset[i]
        mask = item['para_mask']
        pos += float((item['labels'] * mask).sum())
        real += float(mask.sum())
    if pos <= 0:
        return torch.tensor(cap)
    return torch.tensor(min((real - pos) / pos, cap))


def masked_bce(criterion, logits, labels, valid):
    per_slot = criterion(logits, labels) * valid.float()
    return per_slot.sum() / valid.float().sum().clamp(min=1.0)


def train_model(model, model_name, config, train_loader, val_loader):
    device = config.device
    use_fp16 = getattr(config, 'use_fp16', False) and device == 'cuda'
    save_dir = getattr(config, 'save_dir', None)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    ckpt_best, ckpt_latest = ckpt_names(model_name, save_dir)

    resuming = config.resume_checkpoint and os.path.exists(ckpt_latest)
    if os.path.exists(ckpt_best) and not resuming:
        print(f"Skipping {model_name.upper()}: '{ckpt_best}' exists. Delete it to retrain.")
        return model

    model.to(device)
    optimizer = build_optimizer(model, model_name, config)

    accum = config.gradient_accumulation_steps
    total_steps = len(train_loader) * config.num_epochs // accum
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * config.warmup_ratio), total_steps)

    pos_weight = None
    if getattr(config, 'use_pos_weight', True):
        pos_weight = compute_pos_weight(
            train_loader.dataset, cap=getattr(config, 'max_pos_weight', 20.0)).to(device)
        print(f"  pos_weight: {float(pos_weight):.2f}")
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
    scaler = GradScaler('cuda', enabled=use_fp16)

    best_map = 0
    patience = getattr(config, 'early_stopping_patience', 999)
    no_improve = 0
    start_epoch = 0

    hist_file = history_path(model_name, getattr(config, 'run_tag', None))
    history = {'train_loss': [], 'val_loss': [], 'val_map': [], 'val_p1': [], 'val_p3': []}

    if resuming:
        print(f"  Resuming from {ckpt_latest}")
        try:
            ck = torch.load(ckpt_latest, map_location=device, weights_only=False)
            model.load_state_dict(ck['model_state_dict'])
            optimizer.load_state_dict(ck['optimizer_state_dict'])
            scheduler.load_state_dict(ck['scheduler_state_dict'])
            scaler.load_state_dict(ck['scaler_state_dict'])
            start_epoch = ck['epoch'] + 1
            best_map = ck['best_val_map']
            no_improve = ck.get('no_improve', 0)
            del ck; gc.collect()
        except Exception as e:
            print(f"  Could not resume from '{ckpt_latest}' ({e}), starting fresh.")
            start_epoch, best_map, no_improve = 0, 0, 0
            resuming = False
            gc.collect()
        if resuming and no_improve >= patience:
            print(f"  Early stopping already triggered ({no_improve}/{patience}), nothing to resume.")
            return model
        if start_epoch >= config.num_epochs:
            print(f"  Training already completed ({start_epoch}/{config.num_epochs} epochs).")
            return model
        if os.path.exists(hist_file):
            with open(hist_file, encoding='utf-8') as f:
                prev = json.load(f)
            history = {k: prev.get(k, [])[:start_epoch] for k in history}

    print(f"\nTraining {model_name.upper()} (FP16={use_fp16}, params={sum(p.numel() for p in model.parameters()):,})")

    for epoch in range(start_epoch, config.num_epochs):
        model.train()
        total_loss = 0
        optimizer.zero_grad()
        for step, batch in enumerate(tqdm(train_loader, desc=f"  Epoch {epoch+1}", leave=False)):
            ids = batch['input_ids'].to(device, non_blocking=True)
            mask = batch['attention_mask'].to(device, non_blocking=True)
            pmask = batch['para_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True).float()
            with autocast('cuda', enabled=use_fp16):
                logits, valid = model(ids, mask, pmask)
                loss = masked_bce(criterion, logits.float(), labels, valid) / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
            total_loss += loss.item() * accum

        train_loss = total_loss / max(len(train_loader), 1)
        vl, vm, _ = collect_ranking(model, val_loader, device, use_fp16, criterion)
        vmap = vm['map']

        print(f"  Epoch {epoch+1}/{config.num_epochs}: "
              f"Train Loss={train_loss:.4f}, Val Loss={vl:.4f}, "
              f"Val MAP={vmap:.4f}, P@1={vm['p@1']:.4f}, P@3={vm['p@3']:.4f}")

        history['train_loss'].append(train_loss)
        history['val_loss'].append(vl)
        history['val_map'].append(vmap)
        history['val_p1'].append(vm['p@1'])
        history['val_p3'].append(vm['p@3'])
        os.makedirs(os.path.dirname(hist_file), exist_ok=True)
        with open(hist_file, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2)

        improved = vmap > best_map + 1e-4
        if improved:
            best_map = vmap
            no_improve = 0
        else:
            no_improve += 1

        state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'best_val_map': best_map,
            'no_improve': no_improve,
        }
        torch.save(state, ckpt_latest)

        if improved:
            torch.save(state, ckpt_best)
            print(f"  New best MAP={vmap:.4f}")
        else:
            print(f"  No improvement ({no_improve}/{patience})")
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    return model
