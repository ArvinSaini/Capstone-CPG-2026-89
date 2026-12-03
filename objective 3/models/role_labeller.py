"""Sentence role labellers: Integral, self-attention and no-context layers, each with an optional CRF."""
import torch
import torch.nn as nn

from models.extractors import (AdaptiveGate, LearnedIntegrationKernel, encode_chunks,
                           load_encoder, load_tokenizer)
from models.crf import LinearChainCRF

MODEL_NAMES = ["integral", "self_attention", "nocontext", "integral_crf", "self_attention_crf", "nocontext_crf"]


def _head(config):
    return nn.Sequential(
        nn.Linear(config.hidden_size, config.hidden_size), nn.GELU(),
        nn.Dropout(config.dropout), nn.Linear(config.hidden_size, config.num_classes))


def _attention_layers(config):
    return nn.ModuleList([
        nn.TransformerEncoderLayer(
            d_model=config.hidden_size, nhead=config.num_attention_heads,
            dim_feedforward=config.hidden_size * 4, dropout=config.dropout,
            batch_first=True)
        for _ in range(config.integration_layers)])


class _RoleModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = load_encoder(config.pretrained_model)
        if getattr(config, "gradient_checkpointing", True):
            self.encoder.gradient_checkpointing_enable()
        self.head = _head(config)

    def encode(self, input_ids, attention_mask, sent_mask):
        return encode_chunks(self.encoder, input_ids, attention_mask, sent_mask)


class RoleNoContext(_RoleModel):

    def forward(self, input_ids, attention_mask, sent_mask):
        return self.head(self.encode(input_ids, attention_mask, sent_mask))


class RoleSelfAttention(_RoleModel):

    def __init__(self, config):
        super().__init__(config)
        self.sentence_position = nn.Embedding(config.max_sentences, config.hidden_size)
        self.attention_layers = _attention_layers(config)

    def forward(self, input_ids, attention_mask, sent_mask):
        h = self.encode(input_ids, attention_mask, sent_mask)
        h = h + self.sentence_position(torch.arange(h.shape[1], device=h.device))
        padding = sent_mask == 0
        for layer in self.attention_layers:
            h = layer(h, src_key_padding_mask=padding)
        return self.head(h)


class RoleIntegral(_RoleModel):

    def __init__(self, config):
        super().__init__(config)
        self.sentence_position = nn.Embedding(config.max_sentences, config.hidden_size)
        self.attention_layers = _attention_layers(config)
        self.integration_layers = nn.ModuleList([
            LearnedIntegrationKernel(config.hidden_size, config.integration_kernel_size,
                                     config.num_integration_heads,
                                     max_chunks=config.max_sentences,
                                     dropout=getattr(config, "integration_dropout", 0.0))
            for _ in range(config.integration_layers)])
        self.gates = nn.ModuleList([AdaptiveGate(config.hidden_size)
                                    for _ in range(config.integration_layers)])

    def forward(self, input_ids, attention_mask, sent_mask):
        h = self.encode(input_ids, attention_mask, sent_mask)
        h = h + self.sentence_position(torch.arange(h.shape[1], device=h.device))
        padding = sent_mask == 0
        for attn, integ, gate in zip(self.attention_layers, self.integration_layers, self.gates):
            a = attn(h, src_key_padding_mask=padding)
            k = integ(h, sent_mask)
            g = gate(a, k)
            h = (1 - g) * a + g * k
        return self.head(h)


class RoleIntegralCRF(RoleIntegral):

    def __init__(self, config):
        super().__init__(config)
        self.crf = LinearChainCRF(config.num_classes)


class RoleSelfAttentionCRF(RoleSelfAttention):

    def __init__(self, config):
        super().__init__(config)
        self.crf = LinearChainCRF(config.num_classes)


class RoleNoContextCRF(RoleNoContext):

    def __init__(self, config):
        super().__init__(config)
        self.crf = LinearChainCRF(config.num_classes)


MODEL_REGISTRY = {"integral": RoleIntegral, "self_attention": RoleSelfAttention,
                  "nocontext": RoleNoContext, "integral_crf": RoleIntegralCRF,
                  "self_attention_crf": RoleSelfAttentionCRF, "nocontext_crf": RoleNoContextCRF}

assert MODEL_NAMES == list(MODEL_REGISTRY), "MODEL_NAMES out of sync with MODEL_REGISTRY"
