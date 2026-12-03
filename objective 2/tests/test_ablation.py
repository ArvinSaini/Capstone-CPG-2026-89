"""Tests for the component ablation of the Integral Transformer: every arm
removes one component from the full model. CPU, toy size, fake encoder."""
import importlib.util
import json

import pytest

torch_available = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not torch_available, reason="torch not installed")

# The study order. `full`, `serial_gate` and `no_kernel` reuse existing
# checkpoints and are scored first; the arms in between train from scratch.
ORDER = ["full", "parallel_gate", "no_attention", "mean_readout", "frozen_encoder",
         "single_layer", "no_chunk_position", "no_adaptive_gate", "no_pos_bias",
         "single_scale", "no_kernel_dropout", "serial_gate", "no_kernel"]
REFERENCES = ["full", "serial_gate", "no_kernel"]
TRAINED = ORDER[1:-2]
ADDITIVE_ARMS = [v for v in TRAINED if v not in ("parallel_gate", "no_adaptive_gate")]

HIDDEN, CHUNKS, SEQ, VOCAB = 32, 4, 8, 200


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
    cfg.device = "cpu"
    cfg.use_fp16 = False
    cfg.save_dir = "./checkpoints"
    return cfg


def _batch(seed=1):
    import torch
    torch.manual_seed(seed)
    ids = torch.randint(1, VOCAB, (2, CHUNKS, SEQ))
    mask = torch.ones(2, CHUNKS, SEQ, dtype=torch.long)
    cmask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.float)
    return ids, mask, cmask


def _build(variant, cfg, seed=0):
    import torch
    import ablation
    torch.manual_seed(seed)
    return ablation.make_variant(variant, ablation.variant_config(variant, cfg)).eval()


def _pre_stack(model, ids, mask, cmask):
    """encoder + chunk position: the tensor the attention/kernel stack reads."""
    import torch
    from models.models import encode_chunks
    h = encode_chunks(model.encoder, ids, mask, cmask)
    return h + model.chunk_position(torch.arange(CHUNKS))


def _variant_a_loop(m, h, cmask):
    """Variant A: both branches read x; attn keeps coefficient 1; gated delta added."""
    for attn, integ, gate in zip(m.attention_layers, m.integration_layers, m.gates):
        attn_out = attn(h, src_key_padding_mask=(cmask == 0))
        delta = integ(h, cmask, return_delta=True)
        g = gate(attn_out, delta)
        h = attn_out + g * delta
    return h


def _objective1_loop(m, h, cmask):
    """Objective 1's stack: both branches read x, convex blend by the gate."""
    for attn, integ, gate in zip(m.attention_layers, m.integration_layers, m.gates):
        attn_out = attn(h, src_key_padding_mask=(cmask == 0))
        int_out = integ(h, cmask)
        g = gate(attn_out, int_out)
        h = (1 - g) * attn_out + g * int_out
    return h


# the table

def test_variants_follow_the_fixed_order():
    import ablation
    assert list(ablation.ABLATIONS) == ORDER
    assert list(ablation.REFERENCES) == REFERENCES
    assert ablation.TRAINED_VARIANTS == TRAINED


def test_checkpoint_names_reuse_the_existing_files_only_for_the_references():
    import ablation
    assert ablation.ckpt_model_name("full") == "integral"            # variant A's file
    assert ablation.ckpt_model_name("serial_gate") == "abl_serial_gate"
    assert ablation.ckpt_model_name("no_kernel") == "self_attention"
    assert ablation.ckpt_model_name("no_attention") == "abl_no_attention"


def test_study_order_scores_every_reference_before_any_training():
    import ablation
    assert ablation.study_order(["mean_readout", "no_attention"]) == \
        REFERENCES + ["no_attention", "mean_readout"]
    assert ablation.study_order(ablation.TRAINED_VARIANTS) == REFERENCES + TRAINED


# the base

def test_full_is_variant_a_the_objective_2_variant_model(tiny):
    import torch
    from models.models import IntegralTransformerModel, masked_max
    m = _build("full", tiny)
    assert isinstance(m, IntegralTransformerModel)
    assert m.integration_mode == "additive"
    assert m.readout == "max"
    assert len(m.attention_layers) == 2
    assert all(torch.all(k.output_proj.weight == 0) for k in m.integration_layers)   # zero-init delta
    assert all(torch.all(g.gate_proj.bias == -1.0) for g in m.gates)
    assert all(float(k.weight_dropout.p) == 0.1 for k in m.integration_layers)
    ids, mask, cmask = _batch()
    with torch.no_grad():
        h = _variant_a_loop(m, _pre_stack(m, ids, mask, cmask), cmask)
        want = m.classifier(masked_max(h, cmask))
        got = m(ids, mask, cmask)
    assert torch.allclose(got, want, atol=1e-6)


@pytest.mark.parametrize("variant", ADDITIVE_ARMS)
def test_every_removal_arm_keeps_variant_as_wiring(tiny, variant):
    import torch
    m = _build(variant, tiny)
    assert m.integration_mode == "additive", variant
    assert all(torch.all(g.gate_proj.bias == -1.0) for g in m.gates), variant
    assert all(torch.all(k.output_proj.weight == 0) for k in m.integration_layers), variant


def test_parallel_gate_is_objective_1s_convex_blend_on_the_pre_attention_input(tiny):
    import torch
    from models.models import masked_max
    m = _build("parallel_gate", tiny)
    assert m.integration_mode == "parallel"
    assert all(torch.all(g.gate_proj.bias == 0) for g in m.gates)
    ids, mask, cmask = _batch()
    with torch.no_grad():
        h = _objective1_loop(m, _pre_stack(m, ids, mask, cmask), cmask)
        want = m.classifier(masked_max(h, cmask))
        got = m(ids, mask, cmask)
    assert torch.allclose(got, want, atol=1e-6)


# references

def test_serial_gate_is_the_sweep_model(tiny):
    import torch
    m = _build("serial_gate", tiny)
    assert m.integration_mode == "serial"
    assert all(torch.all(g.gate_proj.bias == -1.0) for g in m.gates)
    assert m.readout == "max"


def test_no_kernel_is_the_self_attention_model(tiny):
    from models.models import SelfAttentionModel
    assert isinstance(_build("no_kernel", tiny), SelfAttentionModel)


# surgery

def test_no_attention_leaves_the_kernel_as_the_only_cross_chunk_path(tiny):
    import torch
    from models.models import masked_max
    m = _build("no_attention", tiny)
    ids, mask, cmask = _batch()
    with torch.no_grad():
        h = _pre_stack(m, ids, mask, cmask)
        for layer in m.attention_layers:
            assert torch.equal(layer(h, src_key_padding_mask=(cmask == 0)), h)
        for integ, gate in zip(m.integration_layers, m.gates):
            delta = integ(h, cmask, return_delta=True)
            g = gate(h, delta)
            h = h + g * delta                      # variant A with attention = identity
        want = m.classifier(masked_max(h, cmask))
        got = m(ids, mask, cmask)
    assert torch.allclose(got, want, atol=1e-6)
    assert not any(p.numel() for layer in m.attention_layers for p in layer.parameters())


def test_masked_mean_ignores_padded_chunk_slots():
    import torch
    from models.models import masked_mean
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
    cmask = torch.tensor([[1.0, 1.0, 0.0]])
    assert torch.allclose(masked_mean(x, cmask), torch.tensor([[2.0, 3.0]]))


def test_mean_readout_pools_the_masked_mean_of_the_stack_output(tiny):
    import torch
    from models.models import masked_mean
    m = _build("mean_readout", tiny)
    assert m.readout == "mean"
    ids, mask, cmask = _batch()
    with torch.no_grad():
        h = _variant_a_loop(m, _pre_stack(m, ids, mask, cmask), cmask)
        want = m.classifier(masked_mean(h, cmask))
        got = m(ids, mask, cmask)
    assert torch.allclose(got, want, atol=1e-6)


def _train_step(model, cfg, variant):
    import training.training as training
    ids, mask, cmask = _batch()
    model.train()
    opt = training.build_optimizer(model, ablation_name(variant), cfg)
    model(ids, mask, cmask).sum().backward()
    opt.step()
    return opt


def ablation_name(variant):
    import ablation
    return ablation.ckpt_model_name(variant)


def test_frozen_encoder_keeps_encoder_weights_fixed_while_the_head_trains(tiny):
    import torch
    m = _build("frozen_encoder", tiny)
    assert not any(p.requires_grad for p in m.encoder.parameters())
    enc_before = m.encoder.embeddings.word_embeddings.weight.detach().clone()
    head_before = m.classifier[0].weight.detach().clone()
    _train_step(m, tiny, "frozen_encoder")
    assert torch.equal(m.encoder.embeddings.word_embeddings.weight, enc_before)
    assert not torch.equal(m.classifier[0].weight, head_before)


def test_frozen_encoder_forward_builds_no_autograd_graph(tiny):
    """The frozen encoder's output must carry no autograd graph (a leftover
    gradient-checkpointing hook on the embeddings made this arm run out of
    memory)."""
    from models.models import encode_chunks
    m = _build("frozen_encoder", tiny)
    m.train()
    ids, mask, cmask = _batch()
    h = encode_chunks(m.encoder, ids, mask, cmask)
    assert not h.requires_grad and h.grad_fn is None
    assert not m.encoder.get_input_embeddings()._forward_hooks
    # the fine-tuned arms keep their graph (and their checkpointing)
    ft = _build("mean_readout", tiny)
    ft.train()
    assert encode_chunks(ft.encoder, ids, mask, cmask).requires_grad


def test_no_chunk_position_stays_zero_after_an_optimizer_step(tiny):
    import torch
    m = _build("no_chunk_position", tiny)
    assert not m.chunk_position.weight.requires_grad
    _train_step(m, tiny, "no_chunk_position")
    assert torch.all(m.chunk_position.weight == 0)


def test_single_layer_has_one_layer_of_each_kind(tiny):
    m = _build("single_layer", tiny)
    assert len(m.attention_layers) == len(m.integration_layers) == len(m.gates) == 1


def test_no_adaptive_gate_mixes_fifty_fifty(tiny):
    import torch
    m = _build("no_adaptive_gate", tiny)
    assert m.integration_mode == "additive"
    a, b = torch.randn(2, CHUNKS, HIDDEN), torch.randn(2, CHUNKS, HIDDEN)
    assert all(torch.all(g(a, b) == 0.5) and g(a, b).shape == a.shape for g in m.gates)
    assert not any(p.numel() for g in m.gates for p in g.parameters())


def test_no_adaptive_gate_survives_the_per_epoch_branch_diagnostics(tiny):
    """A fixed gate must produce a per-chunk tensor in branch_stats like the
    real one does."""
    from dataset.dataset import make_dataloader
    from training.diagnostics import branch_stats
    m = _build("no_adaptive_gate", tiny)
    stats = branch_stats(m, make_dataloader(_Docs(4), 2), "cpu", False)
    assert stats["gate_mean"] == pytest.approx([0.5, 0.5])
    assert len(stats["branch_ratio"]) == 2      # zero-init delta: ratio 0 at init is correct


def test_no_pos_bias_is_zero_and_frozen(tiny):
    import torch
    m = _build("no_pos_bias", tiny)
    for k in m.integration_layers:
        assert torch.all(k.pos_bias.weight == 0) and not k.pos_bias.weight.requires_grad


def test_single_scale_pins_the_fine_scale(tiny):
    import torch
    m = _build("single_scale", tiny)
    for k in m.integration_layers:
        assert float(torch.sigmoid(k.scale_mix).min()) > 0.999
        assert not k.scale_mix.requires_grad


def test_no_kernel_dropout_turns_both_kernel_dropouts_off(tiny):
    m = _build("no_kernel_dropout", tiny)
    for k in m.integration_layers:
        assert float(k.weight_dropout.p) == 0.0 and float(k.output_dropout.p) == 0.0


def test_unknown_variant_is_refused(tiny):
    import ablation
    with pytest.raises(ValueError):
        ablation.make_variant("no_such_thing", tiny)


# optimizer

def test_every_integral_arm_keeps_the_three_learning_rate_groups(tiny):
    import ablation  # noqa: F401  (installs the routing)
    import training.training as training
    for variant in ["full"] + TRAINED + ["serial_gate"]:
        m = _build(variant, tiny)
        opt = training.build_optimizer(m, ablation_name(variant), tiny)
        assert len(opt.param_groups) == 3, variant
        assert opt.param_groups[1]["lr"] == tiny.integration_lr, variant
    opt = training.build_optimizer(_build("no_kernel", tiny), "self_attention", tiny)
    assert len(opt.param_groups) == 1


# bookkeeping

def test_done_marker_round_trip(tmp_path):
    import ablation
    path = ablation.write_done_marker("no_attention", "x_best.pt", str(tmp_path))
    assert path == ablation.done_marker("no_attention", str(tmp_path))
    with open(path, encoding="utf-8") as f:
        assert json.load(f)["variant"] == "no_attention"


def test_reading_rule_is_one_point_on_either_masked_set():
    import ablation
    assert ablation.role(-0.0100, 0.0) == "matters"
    assert ablation.role(0.0, 0.0123) == "matters"
    assert ablation.role(0.0099, -0.0099) == "within seed noise"


def _fake_results():
    def block(micro, m13):
        return {"micro_f1": micro, "macro_f1": micro - 0.02,
                "subset_accuracy": 0.7, "hamming_loss": 0.03, "loss": 0.2}
    def entry(sc, delhi, sc13, d13):
        return {"sc_masked": block(sc, sc13),
                "sc_masked_by_length": {"1-2": {"micro_f1": 0.95, "n": 10},
                                        "13+": {"micro_f1": sc13, "n": 5}},
                "delhi_masked": block(delhi, d13),
                "delhi_masked_by_length": {"13+": {"micro_f1": d13, "n": 7}}}
    return {"full": entry(0.8998, 0.8862, 0.8615, 0.8532),
            "no_attention": entry(0.8775, 0.8689, 0.8258, 0.8285),
            "no_pos_bias": entry(0.8985, 0.8869, 0.8608, 0.8535)}


def test_summary_rows_measure_each_arm_against_full():
    import ablation
    rows = {r["variant"]: r for r in ablation.summary_rows(_fake_results())}
    assert rows["full"]["d_sc"] == 0.0 and rows["full"]["role"] == "reference"
    assert rows["no_attention"]["d_sc"] == pytest.approx(-0.0223)
    assert rows["no_attention"]["d_delhi"] == pytest.approx(-0.0173)
    assert rows["no_attention"]["d_sc_13"] == pytest.approx(-0.0357)
    assert rows["no_attention"]["role"] == "matters"
    assert rows["no_pos_bias"]["role"] == "within seed noise"
    assert "single_scale" not in rows            # arms without results are absent


def test_summary_table_prints_every_row_with_its_role(capsys):
    import ablation
    ablation.print_summary(_fake_results())
    out = capsys.readouterr().out
    assert "No cross-chunk attention" in out and "matters" in out
    assert "-0.0223" in out


# scoring

class _Docs:
    """A handful of pre-tokenised documents shaped like the real cache items."""

    def __init__(self, n, seed=3):
        import torch
        g = torch.Generator().manual_seed(seed)
        self.items = []
        for i in range(n):
            real = 1 + i % CHUNKS
            cmask = torch.zeros(CHUNKS)
            cmask[:real] = 1
            self.items.append({
                "input_ids": torch.randint(1, VOCAB, (CHUNKS, SEQ), generator=g),
                "attention_mask": torch.ones(CHUNKS, SEQ, dtype=torch.long),
                "chunk_mask": cmask,
                "labels": (torch.rand(10, generator=g) > 0.6).long()})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def test_score_model_returns_headline_tuned_and_length_strata(tiny, tmp_path):
    import os
    from evaluation.scoring import score_model
    m = _build("full", tiny)
    val, test = _Docs(8), _Docs(6, seed=4)
    res = score_model(m, tiny, {"masked": val, "unmasked": None},
                      {"sc_masked": test}, npz_prefix=str(tmp_path / "abl_probs_x"))
    assert set(res) == {"sc_masked", "sc_masked_tuned", "sc_masked_by_length"}
    assert 0.0 <= res["sc_masked"]["micro_f1"] <= 1.0
    assert len(res["sc_masked_tuned"]["thresholds"]) == 10
    assert sum(b["n"] for b in res["sc_masked_by_length"].values()) == 6
    assert os.path.exists(tmp_path / "abl_probs_x_sc_masked.npz")


def test_score_model_without_a_validation_split_skips_the_tuned_rows(tiny, tmp_path):
    from evaluation.scoring import score_model
    res = score_model(_build("no_kernel", tiny), tiny, {"masked": None, "unmasked": None},
                      {"sc_masked": _Docs(4)}, npz_prefix=str(tmp_path / "p"))
    assert set(res) == {"sc_masked", "sc_masked_by_length"}
