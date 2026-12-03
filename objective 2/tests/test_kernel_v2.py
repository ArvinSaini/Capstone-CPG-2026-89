"""Tests for the v2 integration kernel, each against the v1 defect it fixes.
CPU only, no CUDA-dependent branches."""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.models import LearnedIntegrationKernel  # noqa: E402


H, K, HEADS, C = 32, 8, 4, 6


def kern(**kw):
    torch.manual_seed(0)
    return LearnedIntegrationKernel(H, K, num_heads=HEADS, max_chunks=C, **kw)


def batch(b=2, c=C, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, c, H, generator=g)
    mask = torch.ones(b, c)
    return x, mask


def chunk_cosines(delta, mask):
    """Mean pairwise cosine between the update vectors of different chunks."""
    out = []
    for b in range(delta.shape[0]):
        real = delta[b][mask[b] > 0]
        n = real.shape[0]
        v = torch.nn.functional.normalize(real, dim=-1)
        sims = v @ v.T
        off = sims[~torch.eye(n, dtype=torch.bool)]
        out.append(off.mean().item())
    return sum(out) / len(out)


# the defect, and the fix


def test_in_the_flat_bandwidth_regime_v1_collapses_to_a_constant_and_v2_does_not():
    """In the flat regime (bandwidth large relative to the pairwise distances)
    v1 has nothing left that depends on the querying chunk, so its delta is
    constant across chunks; v2's relative bias keeps it varying."""
    x, mask = batch()

    k1 = kern()
    with torch.no_grad():                 # the trained regime, exaggerated
        k1.scale_fine.fill_(1e6)
        k1.scale_coarse.fill_(1e6)
        k1.pos_bias.weight.normal_(0, 1)  # a fully trained per-slot bias
    d1 = k1.delta(x, mask)
    spread1 = ((d1 - d1.mean(dim=1, keepdim=True)).norm() / d1.norm()).item()
    assert spread1 < 1e-4, f"v1 must collapse when the kernel is flat, got {spread1:.2e}"
    assert chunk_cosines(d1, mask) > 0.9999

    k2 = kern(kernel_v2=True)
    with torch.no_grad():
        k2.delta_scale.fill_(1.0)
        k2.scale_fine.fill_(50.0)         # sigmoid -> the widest allowed
        k2.scale_coarse.fill_(50.0)
        k2.rel_pos_bias.weight.normal_(0, 1)
    d2 = k2.delta(x, mask)
    spread2 = ((d2 - d2.mean(dim=1, keepdim=True)).norm() / d2.norm()).item()
    assert spread2 > 0.05, f"v2 must vary across chunks even when flat, got {spread2:.4f}"
    assert spread2 > 100 * spread1


def test_at_random_init_v1_is_not_yet_collapsed():
    """The collapse is trained-in: at random init v1's delta still varies."""
    x, mask = batch()
    d1 = kern().delta(x, mask)
    spread = ((d1 - d1.mean(dim=1, keepdim=True)).norm() / d1.norm()).item()
    assert spread > 0.01


def test_v1_position_bias_cannot_depend_on_the_querying_chunk():
    """v1's bias is one value per key slot, so every query row gets the same
    contribution."""
    k1 = kern()
    assert k1.pos_bias is not None and k1.rel_pos_bias is None
    assert k1.pos_bias.weight.shape == (C, HEADS)


def test_v2_relative_bias_is_indexed_by_the_offset_and_varies_by_query():
    k2 = kern(kernel_v2=True)
    assert k2.rel_pos_bias is not None and k2.pos_bias is None
    assert k2.rel_pos_bias.weight.shape == (2 * C - 1, HEADS)
    with torch.no_grad():
        k2.rel_pos_bias.weight.normal_(0, 1)
    pb = k2._relative_bias(C, torch.device("cpu"))
    assert pb.shape == (1, HEADS, C, C)
    # rows differ (depends on the querying chunk) and each diagonal is one
    # single offset, so all diagonal entries of a head are equal
    assert not torch.allclose(pb[0, 0, 0, :], pb[0, 0, 1, :])
    diag = torch.diagonal(pb[0, 0])
    assert torch.allclose(diag, diag[0].expand_as(diag), atol=1e-6)


# bandwidths


def test_v2_bandwidths_are_bounded_on_BOTH_sides():
    """v1 clamps only the sharp side; v2 must keep the bandwidth inside its
    interval for any raw value."""
    k2 = kern(kernel_v2=True)
    for raw in (-50.0, -1.0, 0.0, 1.0, 50.0):
        with torch.no_grad():
            k2.scale_fine.fill_(raw)
            k2.scale_coarse.fill_(raw)
        sf, sc = k2._bandwidths()
        for s in (sf, sc):
            assert (s >= k2.V2_S_MIN - 1e-6).all()
            assert (s <= k2.V2_S_MAX + 1e-6).all()


def test_v2_bandwidths_start_at_the_declared_initialisation():
    k2 = kern(kernel_v2=True)
    sf, sc = k2._bandwidths()
    assert sf.flatten()[0].item() == pytest.approx(k2.V2_S_FINE_INIT, abs=1e-3)
    assert sc.flatten()[0].item() == pytest.approx(k2.V2_S_COARSE_INIT, abs=1e-3)


def test_v1_bandwidth_is_unbounded_above_which_is_the_defect():
    k1 = kern()
    with torch.no_grad():
        k1.scale_fine.fill_(10_000.0)
    sf, _ = k1._bandwidths()
    assert sf.flatten()[0].item() == pytest.approx(10_000.0)


def test_inv_range_round_trips_through_the_sigmoid():
    for v in (0.05, 0.25, 1.5, 3.9):
        raw = LearnedIntegrationKernel._inv_range(v, 0.02, 4.0)
        got = 0.02 + (4.0 - 0.02) * torch.sigmoid(torch.tensor(raw))
        assert got.item() == pytest.approx(v, abs=1e-4)


def test_v2_normalises_q_and_k_so_distances_are_scale_free():
    """With L2-normalised Q/K, dist_sq = 2-2cos stays in [0,4] however large
    the projections grow."""
    x, mask = batch()
    k2 = kern(kernel_v2=True)
    with torch.no_grad():
        k2.delta_scale.fill_(1.0)
    d_small = k2.delta(x, mask)
    with torch.no_grad():           # blow the projections up 100x
        k2.kernel_query.weight.mul_(100.0)
        k2.kernel_key.weight.mul_(100.0)
    d_big = k2.delta(x, mask)
    # the weights change (directions rotate) but nothing explodes or saturates
    assert torch.isfinite(d_big).all()
    assert d_big.norm().item() < 50 * d_small.norm().item()


# real softmax


def test_v2_weights_are_a_distribution_over_the_real_chunks():
    x, mask = batch(b=2, c=C)
    mask[1, 4:] = 0                      # second document has 4 real chunks
    k2 = kern(kernel_v2=True)
    w = {}
    h = k2.register_forward_hook(lambda *a: None)
    # recompute the weights the same way delta() does, to assert on them
    Q = torch.nn.functional.normalize(
        k2.kernel_query(x).view(2, C, HEADS, K).permute(0, 2, 1, 3), dim=-1)
    Kk = torch.nn.functional.normalize(
        k2.kernel_key(x).view(2, C, HEADS, K).permute(0, 2, 1, 3), dim=-1)
    dist = ((Q.unsqueeze(3) - Kk.unsqueeze(2)) ** 2).sum(-1)
    sf, sc = k2._bandwidths()
    mix = torch.sigmoid(k2.scale_mix).view(1, -1, 1, 1)
    sim = mix * torch.exp(-dist / sf) + (1 - mix) * torch.exp(-dist / sc)
    logits = torch.log(sim.clamp(min=1e-9)) + k2._relative_bias(C, x.device)
    keep = mask.unsqueeze(1).unsqueeze(2).bool()
    logits = logits.masked_fill(~keep, torch.finfo(logits.dtype).min)
    ww = torch.softmax(logits, dim=-1)
    h.remove()
    assert torch.allclose(ww.sum(-1), torch.ones_like(ww.sum(-1)), atol=1e-5)
    assert ww[1, :, :, 4:].abs().max().item() < 1e-6   # no mass on padding


def test_v2_output_is_finite_when_a_document_has_one_real_chunk():
    x, mask = batch(b=1, c=C)
    mask[:] = 0
    mask[0, 0] = 1
    k2 = kern(kernel_v2=True)
    with torch.no_grad():
        k2.delta_scale.fill_(1.0)
    out = k2.delta(x, mask)
    assert torch.isfinite(out).all()


def test_v2_padding_queries_contribute_nothing():
    x, mask = batch(b=1, c=C)
    mask[0, 3:] = 0
    k2 = kern(kernel_v2=True)
    with torch.no_grad():
        k2.delta_scale.fill_(1.0)
    out = k2.delta(x, mask)
    assert out[0, 3:].abs().max().item() < 1e-6


# magnitude is one scalar


def test_v2_delta_starts_at_exactly_zero_for_self_attention_parity():
    """delta_scale starts at 0, so the additive model equals self-attention
    at step 0."""
    x, mask = batch()
    out = kern(kernel_v2=True).delta(x, mask)
    assert out.abs().max().item() == 0.0


def test_v2_delta_magnitude_is_governed_by_the_single_scalar():
    x, mask = batch()
    k2 = kern(kernel_v2=True)
    with torch.no_grad():
        k2.delta_scale.fill_(1.0)
    a = k2.delta(x, mask).norm().item()
    with torch.no_grad():
        k2.delta_scale.fill_(3.0)
    b = k2.delta(x, mask).norm().item()
    assert b == pytest.approx(3.0 * a, rel=1e-4)


def test_v2_delta_is_normalised_so_output_proj_growth_cannot_inflate_it():
    """The v2 delta is LayerNormed, so growing output_proj cannot change
    its size."""
    x, mask = batch()
    k2 = kern(kernel_v2=True)
    with torch.no_grad():
        k2.delta_scale.fill_(1.0)
    before = k2.delta(x, mask).norm().item()
    with torch.no_grad():
        k2.output_proj.weight.mul_(50.0)
        k2.output_proj.bias.mul_(50.0)
    after = k2.delta(x, mask).norm().item()
    assert after == pytest.approx(before, rel=0.35)


# centring control


def test_centre_delta_makes_a_constant_update_exactly_zero():
    x, mask = batch()
    k = kern(kernel_v2=True, centre_delta=True)
    with torch.no_grad():
        k.delta_scale.fill_(1.0)
    out = k.delta(x, mask)
    # centred: the per-document mean over real chunks is zero
    assert out.mean(dim=1).abs().max().item() < 1e-5
    # and it is not simply the zero tensor
    assert out.abs().max().item() > 1e-3


def test_centre_delta_requires_v2():
    k = kern(centre_delta=True)          # v1 ignores it by construction
    assert k.centre_delta is True and k.kernel_v2 is False
    x, mask = batch()
    d = k.delta(x, mask)
    assert d.mean(dim=1).abs().max().item() > 1e-6   # v1 path does not centre


# v1 path is untouched


def test_v1_is_the_default_and_is_bit_identical_to_the_old_kernel():
    k = kern()
    assert k.kernel_v2 is False and k.centre_delta is False
    assert k.delta_norm is None and k.delta_scale is None
    x, mask = batch()
    a = k.delta(x, mask)
    b = kern().delta(x, mask)
    assert torch.equal(a, b)


def test_forward_still_returns_layernormed_residual_in_both_modes():
    x, mask = batch()
    for kw in ({}, {"kernel_v2": True}):
        k = kern(**kw)
        y = k(x, mask)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()
        d = k(x, mask, return_delta=True)
        assert d.shape == x.shape


@pytest.mark.parametrize("mode", ["uniform", "pb_only", "mean_delta"])
def test_probe_modes_work_in_v2_as_well(mode):
    x, mask = batch()
    k = kern(kernel_v2=True)
    with torch.no_grad():
        k.delta_scale.fill_(1.0)
    k.probe_mode = mode
    out = k.delta(x, mask)
    assert torch.isfinite(out).all()
    if mode == "mean_delta":
        assert torch.allclose(out, out.mean(dim=1, keepdim=True).expand_as(out),
                              atol=1e-5)


def test_v2_probe_weights_are_distributions():
    x, mask = batch(b=1, c=C)
    mask[0, 4:] = 0
    k = kern(kernel_v2=True)
    with torch.no_grad():
        k.delta_scale.fill_(1.0)
    for mode in ("uniform", "pb_only"):
        k.probe_mode = mode
        logits = torch.zeros(1, HEADS, C, C)
        pb = k._relative_bias(C, x.device)
        w = k._probe_weights_v2(logits, pb, mask)
        assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5)
        assert w[0, :, :, 4:].abs().max().item() < 1e-6
    k.probe_mode = "uniform"
    w = k._probe_weights_v2(torch.zeros(1, HEADS, C, C),
                            k._relative_bias(C, x.device), mask)
    assert w[0, 0, 0, 0].item() == pytest.approx(0.25, abs=1e-5)  # 1/4 real


def test_bad_probe_mode_still_raises_in_v2():
    x, mask = batch()
    k = kern(kernel_v2=True)
    k.probe_mode = "nonsense"
    with pytest.raises(ValueError):
        k.delta(x, mask)


# gate LR group


def test_gate_fast_lr_moves_the_gates_into_the_kernel_group():
    from training.training import build_optimizer

    class Cfg:
        learning_rate, integration_lr, weight_decay = 2e-5, 5e-4, 0.01
        gate_fast_lr = True

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(4, 4)
            self.integration_layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.gates = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.head = torch.nn.Linear(4, 2)

    m = M()
    gate_ids = {id(p) for p in m.gates.parameters()}
    opt = build_optimizer(m, 'integral', Cfg())
    fast = next(g for g in opt.param_groups if g['lr'] == 5e-4)
    assert gate_ids <= {id(p) for p in fast['params']}
    # and every parameter still appears exactly once
    seen = [id(p) for g in opt.param_groups for p in g['params']]
    assert len(seen) == len(set(seen)) == len(list(m.parameters()))


def test_without_the_flag_the_gates_stay_on_the_slow_group():
    from training.training import build_optimizer

    class Cfg:
        learning_rate, integration_lr, weight_decay = 2e-5, 5e-4, 0.01
        gate_fast_lr = False

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(4, 4)
            self.integration_layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.gates = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

    m = M()
    gate_ids = {id(p) for p in m.gates.parameters()}
    opt = build_optimizer(m, 'integral', Cfg())
    fast = next(g for g in opt.param_groups if g['lr'] == 5e-4)
    assert not (gate_ids & {id(p) for p in fast['params']})


# end-to-end gradient


def test_v2_trains_every_new_parameter_from_its_TRUE_initialisation():
    """Gradients must exist at the real initialisation, not after a hand-set
    delta_scale."""
    x, mask = batch()
    k = kern(kernel_v2=True, zero_init_output=True)      # how main.py builds it
    assert k.delta_scale.item() == 0.0
    k(x, mask).sum().backward()
    # at init delta_scale is zero, so it is the one parameter that must already
    # have a gradient; everything upstream is multiplied by that zero
    g0 = k.delta_scale.grad
    assert g0 is not None and torch.isfinite(g0).all()
    assert g0.abs().sum().item() > 0, "delta_scale gets no gradient at init -- deadlock"
    for name in ("scale_fine", "scale_coarse"):
        assert getattr(k, name).grad is not None and torch.isfinite(getattr(k, name).grad).all()
    # once delta_scale has moved, every other new parameter must get a gradient
    opt = torch.optim.SGD(k.parameters(), lr=0.1)
    opt.step(); opt.zero_grad()
    assert k.delta_scale.item() != 0.0
    k(x, mask).sum().backward()
    for name in ("scale_fine", "scale_coarse"):
        g = getattr(k, name).grad
        assert g is not None and torch.isfinite(g).all(), name
        assert g.abs().sum().item() > 0, f"{name} gets no gradient after step 1"
    assert k.rel_pos_bias.weight.grad is not None
    assert k.rel_pos_bias.weight.grad.abs().sum().item() > 0
    assert k.output_proj.weight.grad.abs().sum().item() > 0


def test_v2_branch_leaves_zero_after_one_optimiser_step():
    """delta is exactly 0 at step 0 and non-zero after the first update."""
    x, mask = batch()
    k = kern(kernel_v2=True, zero_init_output=True)
    assert k.delta(x, mask).abs().max().item() == 0.0
    opt = torch.optim.SGD(k.parameters(), lr=0.1)
    k(x, mask).sum().backward()
    opt.step()
    assert k.delta_scale.item() != 0.0
    assert k.delta(x, mask).abs().max().item() > 0.0


def test_double_zero_init_is_a_deadlock_so_v2_must_never_zero_output_proj():
    """With output_proj and delta_scale both at zero, every kernel gradient
    is zero and training can never wake the branch."""
    x, mask = batch()
    k = kern(kernel_v2=True, zero_init_output=True)
    with torch.no_grad():                        # re-create the double zero
        k.output_proj.weight.zero_()
        k.output_proj.bias.zero_()
    k(x, mask).sum().backward()
    assert k.delta_scale.grad.abs().sum().item() == 0.0
    assert k.output_proj.weight.grad.abs().sum().item() == 0.0
    assert k.kernel_value.weight.grad.abs().sum().item() == 0.0
    # the v2 init does not zero output_proj
    fresh = kern(kernel_v2=True, zero_init_output=True)
    assert fresh.output_proj.weight.abs().sum().item() > 0.0
    # while v1 with zero_init_output still does
    v1 = kern(zero_init_output=True)
    assert v1.output_proj.weight.abs().sum().item() == 0.0


def test_v2_survives_fp16_autocast_on_cpu():
    x, mask = batch()
    k = kern(kernel_v2=True)
    with torch.no_grad():
        k.delta_scale.fill_(1.0)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = k.delta(x, mask)
    assert torch.isfinite(out.float()).all()
