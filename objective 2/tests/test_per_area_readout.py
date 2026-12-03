"""Tests for the per-area attention readout: the head, its wiring into the
models, the checkpoint record and the command-line flag."""

import os
import sys
import types

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

HIDDEN, VOCAB, SEQ, CHUNKS, AREAS = 32, 50, 8, 6, 10


@pytest.fixture
def tiny(monkeypatch):
    """Toy-size Config with a fake 1-layer BERT as the encoder."""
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


def _batch(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (b, CHUNKS, SEQ), generator=g)
    mask = torch.ones(b, CHUNKS, SEQ, dtype=torch.long)
    cmask = torch.zeros(b, CHUNKS)
    cmask[0, :4] = 1            # a 4-chunk document
    cmask[1, :1] = 1            # a 1-chunk document
    return ids, mask, cmask


def _build(name, cfg, seed=0):
    from models.models import MODEL_REGISTRY
    torch.manual_seed(seed)
    return MODEL_REGISTRY[name](cfg)


# the head itself


def _head(dropout=0.0, seed=0):
    from models.models import PerAreaReadout
    torch.manual_seed(seed)
    return PerAreaReadout(HIDDEN, AREAS, dropout=dropout)


def _chunks(b=2, c=CHUNKS, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, c, HIDDEN, generator=g)


def test_head_returns_one_logit_per_area():
    head = _head()
    x = _chunks()
    mask = torch.ones(2, CHUNKS)
    logits = head(x, mask)
    assert logits.shape == (2, AREAS)
    assert torch.isfinite(logits).all()


def test_head_attention_is_one_distribution_per_area_over_real_chunks():
    head = _head()
    x = _chunks()
    mask = torch.zeros(2, CHUNKS)
    mask[0, :4] = 1
    mask[1, :1] = 1
    alpha = head.attention(x, mask)                  # (B, areas, chunks)
    assert alpha.shape == (2, AREAS, CHUNKS)
    assert torch.allclose(alpha.sum(dim=-1), torch.ones(2, AREAS), atol=1e-6)
    assert alpha[0, :, 4:].abs().max().item() == 0.0     # padding gets no weight
    assert torch.allclose(alpha[1, :, 0], torch.ones(AREAS))   # one real chunk -> weight 1


def test_head_ignores_the_content_of_padding_slots():
    head = _head()
    x = _chunks()
    mask = torch.zeros(2, CHUNKS)
    mask[:, :3] = 1
    y = x.clone()
    y[:, 3:] = 100.0                                # garbage where the padding is
    assert torch.allclose(head(x, mask), head(y, mask), atol=1e-6)


def test_head_areas_attend_differently():
    """Two areas can weight the same chunks differently."""
    head = _head()
    x = _chunks(b=1)
    mask = torch.ones(1, CHUNKS)
    with torch.no_grad():
        head.query[0].zero_(); head.query[0, 0] = 5.0
        head.query[1].zero_(); head.query[1, 1] = -5.0
    alpha = head.attention(x, mask)
    assert not torch.allclose(alpha[0, 0], alpha[0, 1])


def test_head_without_a_mask_treats_every_slot_as_real():
    head = _head()
    x = _chunks()
    alpha = head.attention(x, None)
    assert torch.allclose(alpha.sum(dim=-1), torch.ones(2, AREAS), atol=1e-6)
    assert (alpha > 0).all()


def test_head_gradient_reaches_queries_and_output():
    head = _head()
    x = _chunks()
    head(x, torch.ones(2, CHUNKS)).sum().backward()
    assert head.query.grad is not None and head.query.grad.abs().sum().item() > 0
    assert head.out_weight.grad is not None and head.out_weight.grad.abs().sum().item() > 0


# wiring into the models


@pytest.mark.parametrize("name", ["self_attention", "integral"])
def test_models_default_to_the_max_pool_and_the_old_classifier(name, tiny):
    m = _build(name, tiny)
    assert m.readout == "max"
    assert isinstance(m.classifier, nn.Sequential)


@pytest.mark.parametrize("name", ["self_attention", "integral"])
def test_models_build_the_per_area_head_when_asked(name, tiny):
    from models.models import PerAreaReadout
    tiny.readout = "per_area"
    m = _build(name, tiny)
    assert m.readout == "per_area"
    assert isinstance(m.classifier, PerAreaReadout)
    ids, mask, cmask = _batch()
    with torch.no_grad():
        logits = m(ids, mask, cmask)
    assert logits.shape == (2, tiny.num_classes)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("name", ["self_attention", "integral"])
def test_per_area_model_ignores_padding_chunks(name, tiny):
    """Padding chunk content must not reach the logits."""
    tiny.readout = "per_area"
    m = _build(name, tiny).eval()
    ids, mask, cmask = _batch()
    ids2 = ids.clone()
    ids2[0, 4:] = (ids2[0, 4:] + 7) % VOCAB
    with torch.no_grad():
        a, b = m(ids, mask, cmask), m(ids2, mask, cmask)
    assert torch.allclose(a, b, atol=1e-5)


def test_max_pool_model_is_unchanged_by_the_new_code(tiny):
    """With the flag off the forward pass is the old max-pool one."""
    from models.models import pool_chunks
    m = _build("self_attention", tiny).eval()
    ids, mask, cmask = _batch()
    with torch.no_grad():
        got = m(ids, mask, cmask)
        # recompute by hand through the public pieces
        from models.models import encode_chunks
        h = encode_chunks(m.encoder, ids, mask, cmask)
        h = h + m.chunk_position(torch.arange(CHUNKS))
        pad = cmask == 0
        for layer in m.attention_layers:
            h = layer(h, src_key_padding_mask=pad)
        want = m.classifier(pool_chunks(h, cmask, "max"))
    assert torch.allclose(got, want, atol=1e-6)


def test_unknown_readout_is_rejected(tiny):
    tiny.readout = "attention"
    with pytest.raises(ValueError):
        _build("self_attention", tiny)


def test_per_area_head_parameters_train_in_the_head_group(tiny):
    """The head belongs in the `other` optimiser group, at the encoder rate."""
    from training.training import build_optimizer
    tiny.readout = "per_area"
    m = _build("integral", tiny)
    opt = build_optimizer(m, "integral", tiny)
    head_ids = {id(p) for p in m.classifier.parameters()}
    other = opt.param_groups[2]
    assert head_ids <= {id(p) for p in other["params"]}
    assert other["lr"] == tiny.learning_rate


# checkpoint record


def test_readout_of_reads_the_model_not_the_config(tiny):
    from training.training import readout_of
    tiny.readout = "per_area"
    assert readout_of(_build("self_attention", tiny)) == "per_area"
    tiny.readout = "max"
    assert readout_of(_build("integral", tiny)) == "max"
    assert readout_of(nn.Linear(2, 2)) == "max"


class _Cfg:
    kernel_v2 = False
    centre_delta = False
    readout = "max"


def test_eval_refuses_a_checkpoint_whose_readout_differs_from_the_config():
    """A readout mismatch should exit cleanly, not fail inside the strict load."""
    import main
    cfg = _Cfg()
    with pytest.raises(SystemExit):
        main.check_readout_record(cfg, {"readout": "per_area"}, "x.pt")
    main.check_readout_record(cfg, {"readout": "max"}, "x.pt")        # matches
    main.check_readout_record(cfg, {}, "x.pt")                        # old checkpoint: no record


@pytest.mark.parametrize("name", ["meanpool", "truncation"])
def test_eval_loads_a_readout_free_architecture_under_the_per_area_flag(name, tiny):
    """MEANPOOL and TRUNCATION have no readout, so their checkpoints record
    'max' even in a per-area run; eval must still load them."""
    import main
    from training.training import readout_of
    tiny.readout = "per_area"
    trained = _build(name, tiny, seed=0)
    ck = {"model_state_dict": trained.state_dict(), "readout": readout_of(trained)}
    assert ck["readout"] == "max"
    model = main.load_eval_model(name, tiny, ck, "x.pt")
    assert type(model) is type(trained)
    for key, value in trained.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), key


def test_eval_still_refuses_a_max_pool_self_attention_under_the_per_area_flag(tiny):
    """A max-pool checkpoint is refused in a per-area run; a per-area one loads."""
    import main
    from training.training import readout_of
    old = _build("self_attention", tiny, seed=0)                  # tiny.readout defaults to max
    ck_max = {"model_state_dict": old.state_dict(), "readout": readout_of(old)}
    tiny.readout = "per_area"
    with pytest.raises(SystemExit):
        main.load_eval_model("self_attention", tiny, ck_max, "x.pt")
    new = _build("self_attention", tiny, seed=0)
    ck_area = {"model_state_dict": new.state_dict(), "readout": readout_of(new)}
    assert ck_area["readout"] == "per_area"
    assert main.load_eval_model("self_attention", tiny, ck_area, "x.pt").readout == "per_area"


# command-line flags


def _args(**kw):
    base = dict(epochs=None, batch_size=None, train_unmasked_p=None,
                integration_mode="additive", gate_init_bias=None, integration_lr=None,
                chunk_dropout=None, kernel_v2=False, gate_fast_lr=False,
                centre_delta=False, resume=False, run_tag="par_seed1", seed=101,
                readout=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_build_config_maps_the_readout_flag(tmp_path, monkeypatch):
    import main
    monkeypatch.chdir(tmp_path)                       # set_seed writes seed_log.txt
    assert main.build_config(_args()).readout == "max"
    cfg = main.build_config(_args(readout="per-area"))
    assert cfg.readout == "per_area"
    # the readout is not part of the run suffix
    assert cfg.run_suffix == "_mix30_additive_par_seed1"


def test_cli_accepts_readout_per_area(monkeypatch):
    import main
    monkeypatch.setattr(sys, "argv", ["main.py", "--stage", "smoke", "--readout", "per-area"])
    assert main.parse_args().readout == "per-area"
    monkeypatch.setattr(sys, "argv", ["main.py", "--stage", "smoke", "--readout", "attention"])
    with pytest.raises(SystemExit):
        main.parse_args()


# end to end: train, record, reload


class _Docs:
    """Toy documents with 1..CHUNKS real chunks."""

    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.items = []
        for i in range(n):
            cmask = torch.zeros(CHUNKS)
            cmask[: 1 + i % CHUNKS] = 1
            self.items.append({
                "input_ids": torch.randint(1, VOCAB, (CHUNKS, SEQ), generator=g),
                "attention_mask": torch.ones(CHUNKS, SEQ, dtype=torch.long),
                "chunk_mask": cmask,
                "labels": (torch.rand(AREAS, generator=g) > 0.6).long()})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


