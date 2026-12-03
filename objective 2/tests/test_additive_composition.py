"""Tests for the additive zero-init composition: chunk_repr = attn_out + g * delta,
with the kernel's output_proj zero-initialised. CPU only, real modules at toy size."""
import importlib.util
import math

import pytest

torch_available = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not torch_available, reason="torch not installed")

HIDDEN, CHUNKS, HEADS, KSIZE = 32, 5, 4, 8


def _stack(mode, zero_init, seed=0):
    """Attention + kernel + gate stack built from the real modules."""
    import torch
    import torch.nn as nn
    from models.models import AdaptiveGate, LearnedIntegrationKernel, integrate_layers

    class Stack(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention_layers = nn.ModuleList([
                nn.TransformerEncoderLayer(HIDDEN, nhead=HEADS, dim_feedforward=HIDDEN * 4,
                                           dropout=0.0, batch_first=True) for _ in range(2)])
            self.integration_layers = nn.ModuleList([
                LearnedIntegrationKernel(HIDDEN, KSIZE, HEADS, max_chunks=CHUNKS,
                                         zero_init_output=zero_init) for _ in range(2)])
            self.gates = nn.ModuleList([AdaptiveGate(HIDDEN, init_bias=-1.0) for _ in range(2)])
            self.integration_mode = mode

        def forward(self, x, cmask):
            return integrate_layers(x, cmask == 0, cmask, self.attention_layers,
                                    self.integration_layers, self.gates,
                                    mode=self.integration_mode)

    torch.manual_seed(seed)
    return Stack()


def _self_attention_loop(stack, x, cmask):
    h = x
    for attn in stack.attention_layers:
        h = attn(h, src_key_padding_mask=(cmask == 0))
    return h


def _inputs(seed=1):
    import torch
    torch.manual_seed(seed)
    x = torch.randn(3, CHUNKS, HIDDEN)
    cmask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
    return x, cmask


def test_additive_zero_init_is_bit_identical_to_self_attention_with_the_real_gate():
    import torch
    stack = _stack("additive", zero_init=True).eval()
    x, cmask = _inputs()
    with torch.no_grad():
        out = stack(x, cmask)
        ref = _self_attention_loop(stack, x, cmask)
    assert torch.equal(out, ref)


def test_additive_without_zero_init_differs_from_self_attention():
    """Makes sure the test above cannot pass trivially."""
    import torch
    stack = _stack("additive", zero_init=False).eval()
    x, cmask = _inputs()
    with torch.no_grad():
        out = stack(x, cmask)
        ref = _self_attention_loop(stack, x, cmask)
    assert not torch.equal(out, ref)


def test_serial_and_parallel_modes_are_unchanged_by_the_refactor():
    """The kernel's forward is LN(x + delta(x))."""
    import torch
    from models.models import LearnedIntegrationKernel
    torch.manual_seed(3)
    k = LearnedIntegrationKernel(HIDDEN, KSIZE, HEADS, max_chunks=CHUNKS).eval()
    x, cmask = _inputs()
    with torch.no_grad():
        full = k(x, cmask)
        delta = k(x, cmask, return_delta=True)
        manual = k.layer_norm(x + delta)
    assert torch.equal(full, manual)
    # additive mode uses the same delta path
    stack = _stack("additive", zero_init=False).eval()
    with torch.no_grad():
        h = x
        for attn, integ, gate in zip(stack.attention_layers, stack.integration_layers, stack.gates):
            a = attn(h, src_key_padding_mask=(cmask == 0))
            d = integ(h, cmask, return_delta=True)
            h = a + gate(a, d) * d
        assert torch.equal(stack(x, cmask), h)


def test_zero_init_blocks_kernel_gradients_for_exactly_one_step():
    """At step 0 only output_proj gets gradient; after one step the rest does too."""
    import torch
    stack = _stack("additive", zero_init=True).train()
    x, cmask = _inputs()
    out = stack(x, cmask)
    out.pow(2).sum().backward()
    k0, g0 = stack.integration_layers[0], stack.gates[0]
    assert torch.count_nonzero(k0.kernel_query.weight.grad) == 0
    assert torch.count_nonzero(k0.kernel_value.weight.grad) == 0
    assert torch.count_nonzero(g0.gate_proj.weight.grad) == 0
    assert torch.count_nonzero(k0.output_proj.weight.grad) > 0
    opt = torch.optim.SGD(stack.parameters(), lr=1e-2)
    opt.step()
    opt.zero_grad()
    out = stack(x, cmask)
    out.pow(2).sum().backward()
    assert torch.count_nonzero(k0.kernel_query.weight.grad) > 0
    assert torch.count_nonzero(g0.gate_proj.weight.grad) > 0


def test_additive_keeps_attention_at_full_strength_at_any_gate():
    """Parallel at g=1 drops attention; additive at g=1 keeps it."""
    import torch
    import torch.nn as nn
    from models.models import integrate_layers

    class Shift(nn.Module):
        def forward(self, x, src_key_padding_mask=None):
            return x + 1.0

    class Gain(nn.Module):
        def forward(self, x, mask=None, return_delta=False):
            return x * 10.0

    class One(nn.Module):
        def forward(self, attn, integ):
            return torch.ones_like(attn)

    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    par = integrate_layers(x, None, None, nn.ModuleList([Shift()]), nn.ModuleList([Gain()]),
                           nn.ModuleList([One()]), mode="parallel")
    add = integrate_layers(x, None, None, nn.ModuleList([Shift()]), nn.ModuleList([Gain()]),
                           nn.ModuleList([One()]), mode="additive")
    torch.testing.assert_close(par, x * 10.0)              # attention gone
    torch.testing.assert_close(add, (x + 1.0) + x * 10.0)  # attention kept


def test_integral_model_config_wires_additive_and_zero_init():
    """integration_mode must be read before the kernels are built, so that
    zero-init follows the mode."""
    import torch
    import torch.nn as nn
    from models import models

    class FakeEncoder(nn.Module):
        def gradient_checkpointing_enable(self):
            pass

    class Cfg:
        pretrained_model = "x"; hidden_size = HIDDEN; num_attention_heads = HEADS
        num_integration_heads = HEADS; integration_kernel_size = KSIZE; num_classes = 3
        dropout = 0.0; max_chunks = CHUNKS; integration_layers = 2; integration_dropout = 0.0
        integration_mode = "additive"; gate_init_bias = -1.0

    orig = models.load_encoder
    models.load_encoder = lambda name: FakeEncoder()
    try:
        m = models.IntegralTransformerModel(Cfg())
    finally:
        models.load_encoder = orig
    assert m.integration_mode == "additive"
    for k in m.integration_layers:
        assert torch.count_nonzero(k.output_proj.weight) == 0
        assert torch.count_nonzero(k.output_proj.bias) == 0
    Cfg.integration_mode = "serial"
    models.load_encoder = lambda name: FakeEncoder()
    try:
        m2 = models.IntegralTransformerModel(Cfg())
    finally:
        models.load_encoder = orig
    assert torch.count_nonzero(m2.integration_layers[0].output_proj.weight) > 0


def test_branch_stats_zero_at_init_and_positive_once_the_kernel_moves():
    import torch
    from training.diagnostics import branch_stats
    from dataset.dataset import make_dataloader

    stack = _stack("additive", zero_init=True).eval()
    x, cmask = _inputs()

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return x.shape[0]

        def __getitem__(self, i):
            return {"x": x[i], "cmask": cmask[i]}

    def fwd(batch, model):
        return model(batch["x"], batch["cmask"])

    loader = make_dataloader(DS(), 2)
    s = branch_stats(stack, loader, "cpu", False, forward=fwd, cmask_key="cmask")
    assert s["branch_ratio"] == [0.0, 0.0]
    assert all(0.0 < g < 1.0 for g in s["gate_mean"])
    assert s["output_proj_norm"] == [0.0, 0.0]
    with torch.no_grad():
        for k in stack.integration_layers:
            k.output_proj.weight.add_(0.05)
    s2 = branch_stats(stack, loader, "cpu", False, forward=fwd, cmask_key="cmask")
    assert all(r > 0.0 for r in s2["branch_ratio"])
    assert all(n > 0.0 for n in s2["output_proj_norm"])


def test_history_path_carries_the_run_suffix():
    from evaluation.evaluation import history_path
    assert history_path("hidden0", "integral") == "history/hidden0_integral_history.json".replace("/", __import__("os").sep)
    assert history_path("hidden0", "integral", "_mix30_additive_seed1").endswith(
        "hidden0_integral_mix30_additive_seed1_history.json")


def test_cli_models_subset_and_integration_lr_tag():
    import sys
    sys.argv = ["main.py", "--models", "integral,self_attention", "--integration-mode", "additive",
                "--integration-lr", "2e-5", "--run-tag", "seed1", "--seed", "101"]
    import main as o2main
    args = o2main.parse_args()
    assert args.models == ["integral", "self_attention"]
    config = o2main.build_config(args)
    assert config.integration_mode == "additive"
    assert math.isclose(config.integration_lr, 2e-5)
    assert config.run_suffix == "_mix30_additive_ilr2e-05_seed1"
    assert config.save_dir.endswith("mix30_additive_ilr2e-05_seed1")
    sys.argv = ["main.py", "--models", "integral,nosuch"]
    with pytest.raises(SystemExit):
        o2main.parse_args()
