"""Tests for how the integration kernel is composed with attention
(serial vs parallel mode) and for the gate's initial bias."""
import importlib.util

import pytest

torch_available = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not torch_available, reason="torch not installed")

ATTENTION_SHIFT = 1.0      # ShiftAttention's recognisable update
KERNEL_GAIN = 10.0         # ScalingKernel's gain


def _stubs(gate_value, hidden=4, chunks=3, batch=2):
    """Stub attention, kernel and gate modules. The kernel records its input
    and must depend on it, or serial and parallel would give the same output."""
    import torch
    import torch.nn as nn

    class ScalingKernel(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = None

        def forward(self, x, mask=None):
            self.seen = x.clone()
            return x * KERNEL_GAIN

    class ShiftAttention(nn.Module):
        def forward(self, x, src_key_padding_mask=None):
            return x + ATTENTION_SHIFT

    class ConstantGate(nn.Module):
        def forward(self, attn, integ):
            return torch.full_like(attn, gate_value)

    x = torch.arange(batch * chunks * hidden, dtype=torch.float32)
    x = x.reshape(batch, chunks, hidden)
    return x, ShiftAttention(), ScalingKernel(), ConstantGate()


def _run(mode, gate_value):
    from models.models import integrate_layers
    import torch.nn as nn
    x, attn, integ, gate = _stubs(gate_value)
    out = integrate_layers(x, None, None,
                           nn.ModuleList([attn]), nn.ModuleList([integ]),
                           nn.ModuleList([gate]), mode=mode)
    return x, integ, out


def test_serial_mode_feeds_the_attention_output_to_the_kernel():
    import torch
    x, integ, _ = _run("serial", 0.5)
    torch.testing.assert_close(integ.seen, x + ATTENTION_SHIFT)


def test_parallel_mode_still_feeds_the_pre_attention_representation():
    import torch
    x, integ, _ = _run("parallel", 0.5)
    torch.testing.assert_close(integ.seen, x)


def test_serial_gate_zero_is_bit_identical_to_the_self_attention_path():
    """With g = 0 there is no kernel contribution at all."""
    import torch
    x, _, out = _run("serial", 0.0)
    torch.testing.assert_close(out, x + ATTENTION_SHIFT)


def test_parallel_gate_zero_also_reduces_to_attention():
    import torch
    x, _, out = _run("parallel", 0.0)
    torch.testing.assert_close(out, x + ATTENTION_SHIFT)


def test_parallel_at_full_gate_throws_the_attention_update_away():
    """The kernel branch never sees attention, so at g=1 its update is lost."""
    import torch
    x, _, out = _run("parallel", 1.0)
    torch.testing.assert_close(out, x * KERNEL_GAIN)     # no ATTENTION_SHIFT


def test_serial_at_full_gate_still_carries_the_attention_update():
    """Even at g=1 the attention update survives inside the kernel's input."""
    import torch
    x, _, out = _run("serial", 1.0)
    torch.testing.assert_close(out, (x + ATTENTION_SHIFT) * KERNEL_GAIN)


def test_the_two_modes_actually_differ_at_partial_gate():
    """Checks the fixture: the tests above need the two modes to differ."""
    _, _, serial = _run("serial", 0.5)
    _, _, parallel = _run("parallel", 0.5)
    assert (serial - parallel).abs().max().item() > 0.0


def test_unknown_mode_is_refused():
    from models.models import integrate_layers
    import torch.nn as nn
    x, attn, integ, gate = _stubs(0.5)
    with pytest.raises(ValueError):
        integrate_layers(x, None, None, nn.ModuleList([attn]),
                         nn.ModuleList([integ]), nn.ModuleList([gate]),
                         mode="sideways")


# gate init

def test_adaptive_gate_starts_conservative():
    """A negative init bias keeps the mean gate below 0.5."""
    import torch
    from models.models import AdaptiveGate
    torch.manual_seed(0)
    gate = AdaptiveGate(8, init_bias=-1.0)
    assert gate(torch.randn(4, 3, 8), torch.randn(4, 3, 8)).mean().item() < 0.5


def test_adaptive_gate_init_bias_zero_reproduces_the_fifty_fifty_start():
    from models.models import AdaptiveGate
    assert float(AdaptiveGate(8, init_bias=0.0).gate_proj.bias.detach().mean()) == pytest.approx(0.0)


def test_adaptive_gate_default_matches_its_docstring():
    from models.models import AdaptiveGate
    assert float(AdaptiveGate(8).gate_proj.bias.detach().mean()) == pytest.approx(-1.0)
