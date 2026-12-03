"""Per-epoch kernel-activity diagnostics.

Recorded per layer on a fixed validation subset:
  branch_ratio      mean over real chunks of |g * branch| / |attn_out|
  gate_mean         mean gate value over real chunks and dimensions
  output_proj_norm  Frobenius norm of the kernel's output projection
"""
import torch


def _default_forward(batch, model):
    return model(batch["input_ids"], batch["attention_mask"], batch["chunk_mask"])


def branch_stats(model, loader, device, use_fp16, forward=None, cmask_key="chunk_mask"):
    """Hook every gate, run `loader` once, return the per-layer statistics.
    Returns None for models without gates."""
    gates = getattr(model, "gates", None)
    if gates is None:
        return None
    forward = forward or _default_forward
    n_layers = len(gates)
    ratio_sum = [0.0] * n_layers
    gate_sum = [0.0] * n_layers
    count = [0] * n_layers
    holder = {}

    def make_hook(i):
        def hook(gate, inp, out):
            attn, branch, g = inp[0].float(), inp[1].float(), out.float()
            real = holder["cmask"].bool()
            with torch.autocast(device_type=attn.device.type, enabled=False):
                ratio = (g * branch).norm(dim=-1) / attn.norm(dim=-1).clamp(min=1e-12)
                ratio_sum[i] += float(ratio[real].sum())
                gate_sum[i] += float(g.mean(-1)[real].sum())
                count[i] += int(real.sum())
        return hook

    handles = [g.register_forward_hook(make_hook(i)) for i, g in enumerate(gates)]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in loader:
                batch = {k: (v.to(device, non_blocking=True) if hasattr(v, "to") else v)
                         for k, v in batch.items()}
                holder["cmask"] = batch[cmask_key]
                with torch.autocast("cuda", enabled=use_fp16 and device == "cuda"):
                    forward(batch, model)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()
    norms = [float(k.output_proj.weight.detach().float().norm())
             for k in getattr(model, "integration_layers", [])]
    return {"branch_ratio": [ratio_sum[i] / count[i] if count[i] else 0.0 for i in range(n_layers)],
            "gate_mean": [gate_sum[i] / count[i] if count[i] else 0.0 for i in range(n_layers)],
            "output_proj_norm": norms}


def format_branch_stats(stats):
    if not stats:
        return ""
    r = "/".join(f"{v:.3f}" for v in stats["branch_ratio"])
    g = "/".join(f"{v:.3f}" for v in stats["gate_mean"])
    w = "/".join(f"{v:.2f}" for v in stats["output_proj_norm"])
    return f"branch|g*d|/|attn|={r} gate={g} |Wo|={w}"
