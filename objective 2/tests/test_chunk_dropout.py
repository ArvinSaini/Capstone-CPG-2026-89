"""Tests for chunk dropout (--chunk-dropout): hiding whole chunks of a
training document from the chunk mask, during training only."""
import importlib.util
import sys

import pytest

torch_available = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not torch_available, reason="torch not installed")

HIDDEN, CHUNKS, SEQ, VOCAB = 32, 6, 8, 200


@pytest.fixture
def tiny(monkeypatch):
    """A Config at toy size with a fake 1-layer BERT standing in for InLegalBERT."""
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
    return cfg


@pytest.fixture
def smoke_tiny(monkeypatch):
    """Like `tiny` but sized for main.stage_smoke's batch: ids in [0, 1000),
    512 tokens per chunk."""
    from transformers import BertConfig, BertModel
    import models.models as models
    from utils.config import Config

    def fake_encoder(name):
        return BertModel(BertConfig(vocab_size=1000, hidden_size=HIDDEN,
                                    num_hidden_layers=1, num_attention_heads=4,
                                    intermediate_size=64,
                                    max_position_embeddings=512))
    monkeypatch.setattr(models, "load_encoder", fake_encoder)
    cfg = Config()
    cfg.hidden_size = HIDDEN
    cfg.integration_kernel_size = 8
    cfg.num_integration_heads = 2
    cfg.num_attention_heads = 4
    cfg.integration_mode = "additive"
    cfg.device = "cpu"
    cfg.use_fp16 = False
    return cfg


def _prefix_mask(real_counts, slots=CHUNKS, dtype=None):
    """(B, slots) chunk masks with the first n slots real."""
    import torch
    m = torch.zeros(len(real_counts), slots)
    for i, n in enumerate(real_counts):
        m[i, :n] = 1
    return m if dtype is None else m.to(dtype)


def _build(name, cfg, seed=0):
    import torch
    from models.models import MODEL_REGISTRY
    torch.manual_seed(seed)
    return MODEL_REGISTRY[name](cfg)


class _Docs:
    """A few pre-tokenised documents with the given number of real chunks."""

    def __init__(self, real_counts, seed=3):
        import torch
        g = torch.Generator().manual_seed(seed)
        self.items = []
        for n in real_counts:
            self.items.append({
                "input_ids": torch.randint(1, VOCAB, (CHUNKS, SEQ), generator=g),
                "attention_mask": torch.ones(CHUNKS, SEQ, dtype=torch.long),
                "chunk_mask": _prefix_mask([n])[0],
                "labels": (torch.rand(10, generator=g) > 0.6).long()})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


# the function

def test_p_zero_and_short_documents_are_returned_unchanged():
    import torch
    from training.training import apply_chunk_dropout
    m = _prefix_mask([6, 4, 3, 1])
    assert apply_chunk_dropout(m, 0.0) is m
    assert apply_chunk_dropout(m, -0.2) is m
    short = _prefix_mask([3, 2, 1, 3])                 # every row < 4 real chunks
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        assert torch.equal(apply_chunk_dropout(short, 0.5, generator=g), short)
    # in a mixed batch the short rows are untouched while the long ones change
    mixed = _prefix_mask([6, 2, 5, 3])
    for _ in range(20):
        out = apply_chunk_dropout(mixed, 1.0, generator=g)
        assert torch.equal(out[1], mixed[1]) and torch.equal(out[3], mixed[3])
        assert float(out[0].sum()) == 2.0 and float(out[2].sum()) == 2.0


def test_out_of_range_p_is_refused():
    """p > 1 and NaN must raise instead of behaving like p = 1."""
    from training.training import apply_chunk_dropout
    m = _prefix_mask([6, 4, 3, 1])
    for bad in (1.5, float("nan")):
        with pytest.raises(ValueError):
            apply_chunk_dropout(m, bad)


def test_ineligible_rows_come_back_verbatim_in_a_mixed_batch():
    """A short row whose values are not 0/1 keeps them exactly."""
    import torch
    from training.training import apply_chunk_dropout
    mixed = _prefix_mask([6, 2, 5, 3])
    mixed[1, 0] = 2.0
    mixed[3, 2] = 0.5
    g = torch.Generator().manual_seed(0)
    for _ in range(10):
        out = apply_chunk_dropout(mixed, 0.5, generator=g)
        assert torch.equal(out[1], mixed[1]) and torch.equal(out[3], mixed[3])
        assert out.dtype == mixed.dtype
        assert bool(((out[0] == 0) | (out[0] == 1)).all())      # eligible rows are 0/1


def test_padding_never_becomes_real():
    import torch
    from training.training import apply_chunk_dropout
    g = torch.Generator().manual_seed(1)
    # arbitrary patterns, holes included, not just cache-style prefixes
    m = (torch.rand(32, CHUNKS, generator=g) > 0.35).float()
    padding = m == 0
    for p in (0.3, 0.5, 1.0):
        for _ in range(100):
            out = apply_chunk_dropout(m, p, generator=g)
            assert not bool((out[padding] > 0).any())
            assert bool(((out > 0) <= (m > 0)).all())   # survivors are a subset of the real chunks


def test_at_least_two_real_chunks_survive_even_at_p_one():
    """At p=1.0 every eligible row keeps a random 2 of its real chunks;
    rows with < 4 are untouched."""
    import torch
    from training.training import apply_chunk_dropout
    m = _prefix_mask([6, 5, 4, 3, 2, 1, 6, 4])
    eligible = m.sum(dim=1) >= 4
    g = torch.Generator().manual_seed(2)
    chosen = set()
    for _ in range(100):
        out = apply_chunk_dropout(m, 1.0, generator=g)
        assert bool((out.sum(dim=1)[eligible] == 2).all())
        assert torch.equal(out[~eligible], m[~eligible])
        assert bool(((out > 0) <= (m > 0)).all())
        chosen.add(tuple(out[0].nonzero().flatten().tolist()))
    assert len(chosen) > 1                        # the fallback pair is random, not always [0, 1]


def test_drop_fraction_matches_p():
    import torch
    from training.training import apply_chunk_dropout
    m = _prefix_mask([10] * 16, slots=12)          # 10 real chunks, 2 padding slots per row
    g = torch.Generator().manual_seed(7)
    dropped, total, draws = 0.0, 0.0, 200
    for _ in range(draws):
        out = apply_chunk_dropout(m, 0.3, generator=g)
        dropped += float((m - out).sum())
        total += float(m.sum())
    assert abs(dropped / total - 0.3) < 0.03


def test_holes_stay_in_place_and_dtype_device_are_preserved():
    import torch
    from training.training import apply_chunk_dropout
    m = _prefix_mask([10] * 8, slots=12)
    g = torch.Generator().manual_seed(3)
    saw_hole_before_survivor = False
    for _ in range(50):
        out = apply_chunk_dropout(m, 0.5, generator=g)
        assert out.shape == m.shape and out.dtype == m.dtype and out.device == m.device
        assert bool(((out > 0) <= (m > 0)).all())         # survivors keep their own index
        for row in range(m.shape[0]):
            real_idx = (out[row] > 0).nonzero().flatten().tolist()
            holes = ((out[row] == 0) & (m[row] > 0)).nonzero().flatten().tolist()
            if holes and real_idx and min(holes) < max(real_idx):
                saw_hole_before_survivor = True
    assert saw_hole_before_survivor                    # never compacted to a prefix
    for dtype in (torch.bool, torch.long, torch.float16):
        out = apply_chunk_dropout(m.to(dtype), 0.5, generator=g)
        assert out.dtype == dtype and out.shape == m.shape and out.device == m.device


def test_a_seeded_generator_makes_it_deterministic():
    import torch
    from training.training import apply_chunk_dropout
    m = _prefix_mask([6, 6, 5, 4, 3, 6])
    a = [apply_chunk_dropout(m, 0.5, generator=torch.Generator().manual_seed(11)) for _ in range(1)]
    b = [apply_chunk_dropout(m, 0.5, generator=torch.Generator().manual_seed(11)) for _ in range(1)]
    assert torch.equal(a[0], b[0])
    ga, gb = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    for _ in range(10):
        assert torch.equal(apply_chunk_dropout(m, 0.4, generator=ga),
                           apply_chunk_dropout(m, 0.4, generator=gb))
    assert not torch.equal(a[0], apply_chunk_dropout(m, 0.5, generator=torch.Generator().manual_seed(12)))


# the models

@pytest.mark.parametrize("name", ["integral", "self_attention"])
@pytest.mark.parametrize("mode", ["eval_no_grad", "eval_grad", "train"])
def test_a_dropped_chunk_slot_cannot_reach_the_output(tiny, name, mode, monkeypatch):
    """A chunk with chunk_mask 0 is excluded from the attention keys, the
    kernel keys and the readout, so noise in a dropped slot must not change
    the logits (or the classifier gradient in train mode)."""
    import torch
    import models.models as models
    m = _build(name, tiny)
    m.train(mode == "train")
    g = torch.Generator().manual_seed(9)
    ids = torch.randint(1, VOCAB, (3, CHUNKS, SEQ), generator=g)
    mask = torch.ones(3, CHUNKS, SEQ, dtype=torch.long)
    cmask = torch.tensor([[1, 1, 0, 1, 1, 0],
                          [1, 0, 1, 1, 0, 1],
                          [0, 1, 1, 0, 1, 1]], dtype=torch.float)
    real_encode = models.encode_chunks
    holder = {"noise": 0.0}

    def perturbed_encode(encoder, input_ids, attention_mask, chunk_mask):
        h = real_encode(encoder, input_ids, attention_mask, chunk_mask)
        noise = holder["noise"] * torch.randn(h.shape, generator=g)
        return h + noise * (chunk_mask == 0).unsqueeze(-1).to(h.dtype)
    monkeypatch.setattr(models, "encode_chunks", perturbed_encode)

    def run(input_ids):
        """Returns (logits, classifier weight grad or None). The RNG is
        re-seeded so dropout draws match between passes."""
        torch.manual_seed(21)
        m.zero_grad(set_to_none=True)
        if mode == "eval_no_grad":
            with torch.no_grad():
                return m(input_ids, mask, cmask).detach(), None
        logits = m(input_ids, mask, cmask)
        logits.sum().backward()
        return logits.detach(), m.classifier[-1].weight.grad.detach().clone()
    clean, grad_clean = run(ids)
    holder["noise"] = 10.0
    noisy, grad_noisy = run(ids)
    assert torch.isfinite(noisy).all()
    assert torch.allclose(clean, noisy, atol=1e-6)
    if grad_clean is not None:
        assert torch.allclose(grad_clean, grad_noisy, atol=1e-6)
    # perturbing a real slot does change the logits
    holder["noise"] = 0.0
    ids2 = ids.clone()
    ids2[:, 1, :] = torch.randint(1, VOCAB, (3, SEQ), generator=g)
    other, _ = run(ids2)
    assert not torch.allclose(clean, other, atol=1e-6)


def test_tokens_of_a_dropped_chunk_are_never_encoded(tiny):
    """encode_chunks runs the encoder on the real chunks only."""
    import torch
    from models.models import encode_chunks
    m = _build("self_attention", tiny).eval()
    g = torch.Generator().manual_seed(4)
    ids = torch.randint(1, VOCAB, (2, CHUNKS, SEQ), generator=g)
    mask = torch.ones(2, CHUNKS, SEQ, dtype=torch.long)
    cmask = torch.tensor([[1, 0, 1, 1, 1, 0], [1, 1, 0, 0, 1, 1]], dtype=torch.float)
    ids2 = ids.clone()
    ids2[cmask == 0] = torch.randint(1, VOCAB, (int((cmask == 0).sum()), SEQ), generator=g)
    with torch.no_grad():
        h1 = encode_chunks(m.encoder, ids, mask, cmask)
        h2 = encode_chunks(m.encoder, ids2, mask, cmask)
    assert torch.equal(h1, h2)
    assert bool((h1[cmask == 0] == 0).all())


# the training loop

def _one_epoch(name, cfg, p, tmp_path, monkeypatch):
    """Run train_model for one epoch on CPU; return (loader masks, masks the
    model received in training mode)."""
    import torch
    from dataset.dataset import make_dataloader
    from training.training import train_model
    monkeypatch.chdir(tmp_path)                  # history/ and checkpoints/ land here
    cfg.save_dir = str(tmp_path / "checkpoints")
    cfg.num_epochs = 1
    cfg.chunk_dropout = p
    train_ds = _Docs([6, 6, 4, 5, 3, 2, 6, 4])
    val_ds = _Docs([6, 2, 4, 1], seed=5)
    train_loader = make_dataloader(train_ds, 4, shuffle=False)
    val_loader = make_dataloader(val_ds, 4, shuffle=False)
    expected = [b["chunk_mask"].clone() for b in train_loader]
    model = _build(name, cfg)
    received = []

    def hook(module, args):
        if module.training:                      # validation and branch_stats run in eval mode
            received.append(args[2].detach().clone())
    model.register_forward_pre_hook(hook)
    torch.manual_seed(0)
    train_model(model, name, cfg, train_loader, val_loader, "masked", 0)
    return expected, received


@pytest.mark.parametrize("name", ["integral", "self_attention"])
def test_train_model_applies_chunk_dropout_to_the_training_batches_only(tiny, name, tmp_path, monkeypatch):
    import torch
    expected, received = _one_epoch(name, tiny, 1.0, tmp_path, monkeypatch)
    assert len(received) == len(expected) == 2
    for want, got in zip(expected, received):
        assert got.shape == want.shape and got.dtype == want.dtype
        long_rows = want.sum(dim=1) >= 4
        assert bool((got.sum(dim=1)[long_rows] <= 2).all())      # p=1.0: only the fallback pair survives
        assert torch.equal(got[~long_rows], want[~long_rows])
        assert bool(((got > 0) <= (want > 0)).all())


@pytest.mark.parametrize("name", ["integral", "self_attention"])
def test_train_model_with_chunk_dropout_zero_passes_the_batch_mask_through(tiny, name, tmp_path, monkeypatch):
    import torch
    expected, received = _one_epoch(name, tiny, 0.0, tmp_path, monkeypatch)
    assert len(received) == len(expected) == 2
    for want, got in zip(expected, received):
        assert torch.equal(got, want)


def test_train_model_prints_the_chunk_dropout_value_in_its_banner(tiny, tmp_path, monkeypatch, capsys):
    _one_epoch("self_attention", tiny, 0.15, tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert "chunk_dropout=0.15" in out


# main.py

def test_cli_chunk_dropout_sets_the_config_and_leaves_the_naming_to_the_tag(tmp_path, monkeypatch):
    """--chunk-dropout sets the config but does not enter the run suffix, so
    the eval line (without the flag) resolves the files the train line wrote."""
    import main as o2main
    monkeypatch.chdir(tmp_path)                  # set_seed appends to seed_log.txt in the cwd

    def cfg(argv):
        monkeypatch.setattr(sys, "argv", ["main.py"] + argv)
        args = o2main.parse_args()
        return args, o2main.build_config(args)

    common = ["--integration-mode", "additive", "--seed", "101",
              "--run-tag", "cd_seed1", "--models", "integral,self_attention"]
    # the train line
    args, train = cfg(["--stage", "train"] + common + ["--chunk-dropout", "0.15"])
    assert args.chunk_dropout == 0.15
    assert train.chunk_dropout == 0.15
    assert train.integration_mode == "additive"
    assert train.run_suffix == "_mix30_additive_cd_seed1"
    assert train.save_dir.replace("\\", "/").endswith("checkpoints/mix30_additive_cd_seed1")
    # the eval line: no flag, same files
    _, ev = cfg(["--stage", "eval"] + common)
    assert ev.chunk_dropout == 0.0
    assert ev.run_suffix == train.run_suffix
    assert ev.save_dir == train.save_dir
    # without the flag: the config default, 0.0, and the usual suffix
    _, plain = cfg(["--integration-mode", "additive", "--run-tag", "seed1"])
    assert plain.chunk_dropout == 0.0
    assert plain.run_suffix == "_mix30_additive_seed1"
    # out-of-range values are refused before anything runs
    with pytest.raises(SystemExit):
        cfg(["--chunk-dropout", "1.5"])


def test_smoke_stage_exercises_chunk_dropout_on_its_batch(smoke_tiny, capsys):
    """stage_smoke applies chunk dropout at p=0.5 to its own batch."""
    import main as o2main
    o2main.stage_smoke(smoke_tiny, None)
    out = capsys.readouterr().out
    assert "chunk dropout p=0.5" in out
    assert "dropped" in out
    assert "Smoke test passed" in out


def test_smoke_stage_fails_when_chunk_dropout_drops_nothing(smoke_tiny, monkeypatch):
    """With apply_chunk_dropout replaced by the identity the smoke stage fails."""
    import main as o2main
    import training.training as training
    monkeypatch.setattr(training, "apply_chunk_dropout",
                        lambda cmask, p, generator=None: cmask)
    with pytest.raises(AssertionError, match="dropped nothing"):
        o2main.stage_smoke(smoke_tiny, None)
