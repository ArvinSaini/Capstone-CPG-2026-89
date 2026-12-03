"""Tests for the per-epoch GPU peak-memory record in train_model.
The torch.cuda calls are faked so the CUDA branch runs on a CPU machine."""
import importlib.util
import json
import os
import re

import pytest

torch_available = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not torch_available, reason="torch not installed")

HIDDEN, CHUNKS, SEQ, VOCAB = 32, 4, 8, 200

# the epoch line train_model prints
EPOCH_LINE = re.compile(
    r"Epoch (?P<epoch>\d+)/(?P<total>\d+) - "
    r"Train Loss=(?P<train>[\d.]+), Val Loss=(?P<val>[\d.]+), "
    r"Val macroF1=(?P<macro>[\d.]+), microF1=(?P<micro>[\d.]+), "
    r"subsetAcc=(?P<acc>[\d.]+)\s+"
    r"\[lr=(?P<lr>[\d.e+-]+(?:/[\d.e+-]+)?) (?P<minutes>[\d.]+) min"
    r"(?P<rest>.*)\]$")
PEAK = re.compile(r" peak (?P<alloc>[\d.]+)/(?P<reserved>[\d.]+) GB")
BASE_KEYS = {"train_loss", "val_loss", "val_f1", "val_acc", "lr", "epoch_minutes",
             "val_micro_f1", "val_per_class_f1"}


@pytest.fixture
def tiny(monkeypatch):
    from transformers import BertConfig, BertModel
    import models.models as models
    from utils.config import Config

    def fake_encoder(name):
        return BertModel(BertConfig(vocab_size=VOCAB, hidden_size=HIDDEN,
                                    num_hidden_layers=1, num_attention_heads=4,
                                    intermediate_size=64,
                                    max_position_embeddings=SEQ + 2))
    monkeypatch.setattr(models, "load_encoder", fake_encoder)
    cfg = Config()
    cfg.hidden_size = HIDDEN
    cfg.max_chunks = CHUNKS
    cfg.integration_kernel_size = 8
    cfg.num_integration_heads = 2
    cfg.num_attention_heads = 4
    cfg.integration_mode = "additive"
    cfg.device = "cpu"
    cfg.use_fp16 = False
    cfg.num_epochs = 2
    return cfg


class _Docs:
    def __init__(self, n, seed):
        import torch
        g = torch.Generator().manual_seed(seed)
        self.items = []
        for i in range(n):
            cmask = torch.zeros(CHUNKS)
            cmask[: 1 + i % CHUNKS] = 1
            self.items.append({
                "input_ids": torch.randint(1, VOCAB, (CHUNKS, SEQ), generator=g),
                "attention_mask": torch.ones(CHUNKS, SEQ, dtype=torch.long),
                "chunk_mask": cmask,
                "labels": (torch.rand(10, generator=g) > 0.6).long()})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def _train(name, cfg, tmp_path, monkeypatch, epochs=2, resume=False):
    """Run train_model on CPU and return the history JSON it wrote."""
    import torch
    from dataset.dataset import make_dataloader
    from evaluation.evaluation import history_path
    from models.models import MODEL_REGISTRY
    from training.training import train_model
    monkeypatch.chdir(tmp_path)
    cfg.save_dir = str(tmp_path / "checkpoints")
    cfg.num_epochs = epochs
    cfg.resume_checkpoint = resume
    cfg.run_suffix = "_t"
    train_loader = make_dataloader(_Docs(6, 1), 3, shuffle=False)
    val_loader = make_dataloader(_Docs(4, 2), 2, shuffle=False)
    torch.manual_seed(0)
    model = MODEL_REGISTRY[name](cfg)
    train_model(model, name, cfg, train_loader, val_loader, "masked", 0)
    with open(history_path("hidden0", name, "_t"), encoding="utf-8") as f:
        return json.load(f)


def _epoch_lines(out):
    lines = [l.strip() for l in out.splitlines() if l.strip().startswith("Epoch ")]
    assert lines, "no epoch line printed"
    return lines


class _FakeCuda:
    """Fake torch.cuda peak counters: one peak per epoch, and every call is
    recorded so the reset order can be checked."""

    def __init__(self, alloc, reserved):
        self.alloc, self.reserved = list(alloc), list(reserved)
        self.resets = 0
        self.calls = []

    def is_available(self):
        return True

    def reset_peak_memory_stats(self, device=None):
        self.resets += 1
        self.calls.append("reset")

    def max_memory_allocated(self, device=None):
        self.calls.append("alloc")
        return int(self.alloc[min(self.resets, len(self.alloc)) - 1] * 1e9)

    def max_memory_reserved(self, device=None):
        self.calls.append("reserved")
        return int(self.reserved[min(self.resets, len(self.reserved)) - 1] * 1e9)


@pytest.mark.parametrize("name", ["integral", "self_attention"])
def test_history_holds_none_for_the_peaks_on_cpu_and_the_epoch_line_still_parses(
        tiny, name, tmp_path, monkeypatch, capsys):
    # force the CPU path even on a GPU machine; the plain DataLoader avoids pin_memory
    import torch
    import dataset.dataset as dataset
    from torch.utils.data import DataLoader
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(dataset, "make_dataloader",
                        lambda ds, bs, shuffle=False: DataLoader(ds, batch_size=bs, shuffle=shuffle))
    hist = _train(name, tiny, tmp_path, monkeypatch, epochs=2)
    assert "peak_alloc_gb" in hist and "peak_reserved_gb" in hist
    assert hist["peak_alloc_gb"] == [None, None]
    assert hist["peak_reserved_gb"] == [None, None]
    # the other keys still have two entries each
    for k in BASE_KEYS:
        assert len(hist[k]) == 2, k
    if name == "integral":
        for k in ("branch_ratio", "gate_mean", "output_proj_norm"):
            assert len(hist[k]) == 2, k
    for line in _epoch_lines(capsys.readouterr().out):
        m = EPOCH_LINE.search(line)
        assert m, line
        assert PEAK.search(m.group("rest")) is None        # no peak segment on CPU
        if name == "integral":
            assert "branch|g*d|/|attn|=" in m.group("rest")


def _install_fake_cuda(monkeypatch, alloc, reserved):
    """Patch torch.cuda's peak counters with fakes (the model stays on CPU).
    The loader factory is replaced too, since a CPU build cannot pin memory."""
    import torch
    import dataset.dataset as dataset
    from torch.utils.data import DataLoader
    fake = _FakeCuda(alloc=alloc, reserved=reserved)
    monkeypatch.setattr(torch.cuda, "is_available", fake.is_available)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", fake.reset_peak_memory_stats)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", fake.max_memory_allocated)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", fake.max_memory_reserved)
    monkeypatch.setattr(dataset, "make_dataloader",
                        lambda ds, bs, shuffle=False: DataLoader(ds, batch_size=bs, shuffle=shuffle))
    return fake


def test_cuda_peaks_are_reset_per_epoch_recorded_in_gb_and_printed(
        tiny, tmp_path, monkeypatch, capsys):
    import torch
    fake = _install_fake_cuda(monkeypatch, alloc=[29.5, 30.25], reserved=[32.6, 33.0])
    hist = _train("self_attention", tiny, tmp_path, monkeypatch, epochs=2)
    assert fake.resets == 2                                 # once per epoch
    # reset happens before the epoch's reads, every epoch
    assert fake.calls[0] == "reset"
    assert fake.calls.index("reset", 1) > fake.calls.index("alloc")
    assert hist["peak_alloc_gb"] == [29.5, 30.25]
    assert hist["peak_reserved_gb"] == [32.6, 33.0]
    lines = _epoch_lines(capsys.readouterr().out)
    assert len(lines) == 2
    for line, a, r in zip(lines, ("29.5", "30.2"), ("32.6", "33.0")):
        m = EPOCH_LINE.search(line)
        assert m, line
        p = PEAK.search(m.group("rest"))
        assert p, line
        assert p.group("alloc") == a and p.group("reserved") == r
    # checkpoint keys, including the kernel_flags and readout records;
    # self-attention has no kernel branch, so both flags are False
    ck = torch.load(os.path.join(tiny.save_dir, "hidden0_self_attention_latest.pt"),
                    map_location="cpu", weights_only=False)
    assert set(ck) == {"epoch", "model_state_dict", "optimizer_state_dict",
                       "scheduler_state_dict", "scaler_state_dict", "best_val_f1",
                       "no_improve", "kernel_flags", "readout"}
    assert ck["kernel_flags"] == {"kernel_v2": False, "centre_delta": False}
    assert ck["readout"] == "max"


def test_resume_keeps_the_earlier_epochs_peaks(tiny, tmp_path, monkeypatch, capsys):
    """After a resume the peak lists stay aligned with train_loss."""
    _install_fake_cuda(monkeypatch, alloc=[29.5], reserved=[32.6])
    first = _train("self_attention", tiny, tmp_path, monkeypatch, epochs=1)
    assert first["peak_alloc_gb"] == [29.5] and first["peak_reserved_gb"] == [32.6]
    _install_fake_cuda(monkeypatch, alloc=[30.25], reserved=[33.0])
    hist = _train("self_attention", tiny, tmp_path, monkeypatch, epochs=2, resume=True)
    assert "Resuming" in capsys.readouterr().out
    assert len(hist["train_loss"]) == 2
    assert hist["peak_alloc_gb"] == [29.5, 30.25]
    assert hist["peak_reserved_gb"] == [32.6, 33.0]


def test_peak_helpers_are_importable_and_return_none_without_cuda(monkeypatch):
    """The two memory helpers train_model uses."""
    import torch
    from training.training import peak_memory_gb, reset_peak_memory
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    reset_peak_memory()                                     # a no-op, must not raise
    assert peak_memory_gb() == (None, None)
