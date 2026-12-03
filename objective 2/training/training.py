"""Single training loop shared by all models and both regimes (full / verdict-hidden)."""

import gc
import json
import os
import time

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from evaluation.evaluation import evaluate_model, history_path


def ckpt_prefix(mode, n_remove):
    return "full" if mode == "full" else f"hidden{n_remove}"


def ckpt_names(mode, n_remove, model_name, save_dir=None):
    p = ckpt_prefix(mode, n_remove)
    best, latest = f"{p}_{model_name}_best.pt", f"{p}_{model_name}_latest.pt"
    if save_dir:
        best = os.path.join(save_dir, best)
        latest = os.path.join(save_dir, latest)
    return best, latest


def kernel_flags_of(model):
    """Kernel flags saved in the checkpoint so eval rebuilds the same forward
    pass (centre_delta leaves no trace in the state_dict). Read from the model."""
    layers = getattr(model, 'integration_layers', None)
    if not layers:
        return {'kernel_v2': False, 'centre_delta': False}
    k = layers[0]
    return {'kernel_v2': bool(getattr(k, 'kernel_v2', False)),
            'centre_delta': bool(getattr(k, 'centre_delta', False))}


def readout_of(model):
    """The readout saved in the checkpoint: 'max', 'mean' or 'per_area'."""
    return str(getattr(model, 'readout', 'max'))


def build_optimizer(model, model_name, config):
    if model_name == 'integral':
        # group parameters by module reference, not by name substring
        enc = list(model.encoder.parameters())
        integ = list(model.integration_layers.parameters())
        # optionally train the gates at the kernel's learning rate
        if getattr(config, 'gate_fast_lr', False) and getattr(model, 'gates', None) is not None:
            integ = integ + list(model.gates.parameters())
        grouped = {id(p) for p in enc} | {id(p) for p in integ}
        other = [p for p in model.parameters() if id(p) not in grouped]
        return torch.optim.AdamW([
            {'params': enc, 'lr': config.learning_rate},
            {'params': integ, 'lr': config.integration_lr},
            {'params': other, 'lr': config.learning_rate},
        ], weight_decay=config.weight_decay)
    return torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                             weight_decay=config.weight_decay)


def apply_chunk_dropout(cmask, p, generator=None):
    """Training-time chunk dropout on a (B, C) chunk mask.

    For documents with at least 4 real chunks, drop each real chunk with
    probability p, keeping at least 2. Shorter documents are unchanged and
    surviving chunks keep their slot.
    """
    if p <= 0:
        return cmask
    if not (0.0 <= p <= 1.0):                    # also catches NaN
        raise ValueError(f"chunk_dropout must be in [0, 1], got {p}")
    real = cmask > 0
    eligible = real.sum(dim=1) >= 4
    if not bool(eligible.any()):
        return cmask
    B, C = real.shape
    draw_device = generator.device if generator is not None else cmask.device
    u = torch.rand(B, C, 2, generator=generator, device=draw_device).to(cmask.device)
    keep = real & (u[..., 0] >= p)
    # fallback pair: the two highest random scores among the real chunks
    scores = u[..., 1].masked_fill(~real, -1.0)
    pair = torch.zeros_like(real).scatter_(1, scores.topk(2, dim=1).indices, True)
    need_pair = (keep.sum(dim=1) < 2).unsqueeze(1)
    dropped = torch.where(need_pair, pair, keep)
    return torch.where(eligible.unsqueeze(1), dropped.to(cmask.dtype), cmask)


# GB here means 1e9 bytes.
def reset_peak_memory():
    """Clear torch's peak allocated / reserved counters (no-op without CUDA)."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb():
    """(peak allocated GB, peak reserved GB) since the last reset, or
    (None, None) without CUDA."""
    if not torch.cuda.is_available():
        return None, None
    return (torch.cuda.max_memory_allocated() / 1e9,
            torch.cuda.max_memory_reserved() / 1e9)


def format_peak(peak_alloc_gb, peak_reserved_gb):
    """The epoch-line segment, e.g. " peak 29.5/32.6 GB"; empty on CPU."""
    if peak_alloc_gb is None or peak_reserved_gb is None:
        return ""
    return f" peak {peak_alloc_gb:.1f}/{peak_reserved_gb:.1f} GB"


def train_model(model, model_name, config, train_loader, val_loader, mode, n_remove):
    """Train one model with early stopping; skip if best checkpoint exists."""
    device = config.device
    use_fp16 = getattr(config, 'use_fp16', False) and device == 'cuda'
    save_dir = getattr(config, 'save_dir', None)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    ckpt_best, ckpt_latest = ckpt_names(mode, n_remove, model_name, save_dir)

    # skip if already trained, unless a resume was requested
    resuming = config.resume_checkpoint and os.path.exists(ckpt_latest)
    if os.path.exists(ckpt_best) and not resuming:
        print(f"\nSkipping {model_name.upper()}: '{ckpt_best}' exists. Delete it to retrain.")
        return model

    model.to(device)

    optimizer = build_optimizer(model, model_name, config)

    accum = config.gradient_accumulation_steps
    total_steps = len(train_loader) * config.num_epochs // accum
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * config.warmup_ratio), total_steps)
    # pos_weight is computed from the training labels only
    from training.multilabel import build_criterion, compute_pos_weight
    pos_weight = None
    if getattr(config, 'use_pos_weight', True):
        train_labels = torch.stack([train_loader.dataset[i]['labels']
                                    for i in range(len(train_loader.dataset))])
        pos_weight = compute_pos_weight(
            train_labels, cap=getattr(config, 'max_pos_weight', 20.0)).to(device)
        print("  pos_weight:", [round(float(w), 2) for w in pos_weight])
    criterion = build_criterion(pos_weight)
    scaler = GradScaler('cuda', enabled=use_fp16)

    best_f1 = 0
    patience = getattr(config, 'early_stopping_patience', 999)
    no_improve = 0
    start_epoch = 0

    # per-epoch history, written to disk every epoch
    hist_file = history_path(ckpt_prefix(mode, n_remove), model_name,
                             getattr(config, 'run_suffix', ''))
    # resume keeps only the keys named here
    history = {'train_loss': [], 'val_loss': [], 'val_f1': [], 'val_acc': [],
               'peak_alloc_gb': [], 'peak_reserved_gb': []}
    # kernel-activity diagnostics on a fixed validation subset (models with gates only)
    from training.diagnostics import branch_stats, format_branch_stats
    diag_loader = None
    if getattr(model, 'gates', None) is not None:
        from torch.utils.data import Subset
        from dataset.dataset import make_dataloader
        n_diag = min(getattr(config, 'branch_stats_docs', 200), len(val_loader.dataset))
        diag_loader = make_dataloader(Subset(val_loader.dataset, range(n_diag)), 8)

    if resuming:
        print(f"  \U0001f504 Resuming from {ckpt_latest}...")
        try:
            # a truncated latest checkpoint falls back to fresh training
            ck = torch.load(ckpt_latest, map_location=device, weights_only=False)
            model.load_state_dict(ck['model_state_dict'])
            optimizer.load_state_dict(ck['optimizer_state_dict'])
            scheduler.load_state_dict(ck['scheduler_state_dict'])
            scaler.load_state_dict(ck['scaler_state_dict'])
            start_epoch = ck['epoch'] + 1
            best_f1 = ck['best_val_f1']
            no_improve = ck.get('no_improve', 0)
            del ck; gc.collect()
        except Exception as e:
            print(f"  Warning: could not resume from '{ckpt_latest}' ({e}) - starting fresh.")
            start_epoch, best_f1, no_improve = 0, 0, 0
            resuming = False
            gc.collect()
        if resuming and no_improve >= patience:
            print(f"  Early stopping already triggered ({no_improve}/{patience}) - nothing to resume.")
            return model
        if start_epoch >= config.num_epochs:
            print(f"  Training already completed ({start_epoch}/{config.num_epochs} epochs).")
            return model
        if os.path.exists(hist_file):
            with open(hist_file, encoding='utf-8') as f:
                prev = json.load(f)
            # keep only epochs before the resume point, in case of a crash mid-save
            history = {k: prev.get(k, [])[:start_epoch] for k in history}

    # chunk dropout is applied to training batches only
    chunk_dropout = float(getattr(config, 'chunk_dropout', 0.0))

    print(f"\n{'='*60}")
    print(f"Training: {model_name.upper()} (FP16={use_fp16}, "
          f"params={sum(p.numel() for p in model.parameters()):,}, "
          f"chunk_dropout={chunk_dropout:g})")
    print(f"{'='*60}")

    for epoch in range(start_epoch, config.num_epochs):
        model.train()
        total_loss = 0
        t_epoch = time.time()
        reset_peak_memory()
        optimizer.zero_grad()
        for step, batch in enumerate(tqdm(train_loader, desc=f"  Epoch {epoch+1}", leave=False)):
            ids = batch['input_ids'].to(device, non_blocking=True)
            mask = batch['attention_mask'].to(device, non_blocking=True)
            cmask = batch['chunk_mask'].to(device, non_blocking=True)
            if chunk_dropout > 0:
                cmask = apply_chunk_dropout(cmask, chunk_dropout)
            labels = batch['labels'].to(device, non_blocking=True).float()
            with autocast('cuda', enabled=use_fp16):
                logits = model(ids, mask, cmask)
                # BCEWithLogitsLoss is unsafe under fp16 autocast; compute in fp32
                loss = criterion(logits.float(), labels) / accum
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
        from training.multilabel import evaluate_multilabel
        vl, vm, _, _ = evaluate_multilabel(
            model, val_loader, device, use_fp16, criterion,
            threshold=getattr(config, 'decision_threshold', 0.5))
        # early stopping tracks macro-F1 so rare areas count
        vf1, vacc = vm['macro_f1'], vm['subset_accuracy']

        lrs = scheduler.get_last_lr()
        stats = branch_stats(model, diag_loader, device, use_fp16) if diag_loader else None
        peak_alloc_gb, peak_reserved_gb = peak_memory_gb()
        print(f"  Epoch {epoch+1}/{config.num_epochs} - "
              f"Train Loss={train_loss:.4f}, Val Loss={vl:.4f}, "
              f"Val macroF1={vf1:.4f}, microF1={vm['micro_f1']:.4f}, "
              f"subsetAcc={vacc:.4f}  "
              f"[lr={lrs[0]:.2e}" + (f"/{lrs[1]:.2e}" if len(lrs) > 1 else "")
              + f" {(time.time() - t_epoch) / 60:.1f} min"
              + format_peak(peak_alloc_gb, peak_reserved_gb)
              + (f" {format_branch_stats(stats)}" if stats else "") + "]")

        history['train_loss'].append(train_loss)
        history.setdefault('lr', []).append([float(v) for v in lrs])
        history.setdefault('epoch_minutes', []).append((time.time() - t_epoch) / 60)
        history['peak_alloc_gb'].append(peak_alloc_gb)
        history['peak_reserved_gb'].append(peak_reserved_gb)
        if stats:
            history.setdefault('branch_ratio', []).append(stats['branch_ratio'])
            history.setdefault('gate_mean', []).append(stats['gate_mean'])
            history.setdefault('output_proj_norm', []).append(stats['output_proj_norm'])
        history['val_loss'].append(vl)
        history['val_f1'].append(vf1)
        history['val_acc'].append(vacc)
        history.setdefault('val_micro_f1', []).append(vm['micro_f1'])
        history.setdefault('val_per_class_f1', []).append(vm['per_class_f1'])
        os.makedirs(os.path.dirname(hist_file), exist_ok=True)
        with open(hist_file, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2)

        # update best/patience before building the checkpoint state, so a
        # resumed run restores the true best F1 and patience counter
        improved = vf1 > best_f1 + 1e-4
        if improved:
            best_f1 = vf1
            no_improve = 0
        else:
            no_improve += 1

        state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'best_val_f1': best_f1,
            'no_improve': no_improve,
            'kernel_flags': kernel_flags_of(model),
            'readout': readout_of(model),
        }
        torch.save(state, ckpt_latest)

        if improved:
            torch.save(state, ckpt_best)
            print(f"  New best: F1={vf1:.4f}")
        else:
            print(f"  No improvement ({no_improve}/{patience})")
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    return model
