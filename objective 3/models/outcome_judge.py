"""The document-level outcome classifier, loaded frozen as the judge for the faithfulness metric."""
import torch
import torch.nn as nn

from models.extractors import (AdaptiveGate, LearnedIntegrationKernel, encode_chunks,
                        load_encoder)


def masked_max(x, chunk_mask):
    if chunk_mask is None:
        return x.max(dim=1).values
    fill = torch.finfo(x.dtype).min
    return x.masked_fill(chunk_mask.unsqueeze(-1) == 0, fill).max(dim=1).values


class JudgeConfig:

    def __init__(self, config):
        self.pretrained_model = config.pretrained_model
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_integration_heads = config.num_integration_heads
        self.integration_kernel_size = config.integration_kernel_size
        self.integration_layers = config.integration_layers
        self.integration_dropout = getattr(config, 'integration_dropout', 0.0)
        self.dropout = config.dropout
        self.max_chunks = config.judge_max_chunks
        self.max_length = config.judge_max_length
        self.num_classes = config.judge_num_classes


class IntegralTransformerModel(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.encoder = load_encoder(config.pretrained_model)
        self.encoder.gradient_checkpointing_enable()
        self.chunk_position = nn.Embedding(config.max_chunks, config.hidden_size)
        self.attention_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.hidden_size, nhead=config.num_attention_heads,
                dim_feedforward=config.hidden_size * 4, dropout=config.dropout,
                batch_first=True)
            for _ in range(config.integration_layers)
        ])
        self.integration_layers = nn.ModuleList([
            LearnedIntegrationKernel(config.hidden_size, config.integration_kernel_size,
                                     config.num_integration_heads,
                                     max_chunks=config.max_chunks,
                                     dropout=getattr(config, 'integration_dropout', 0.0))
            for _ in range(config.integration_layers)
        ])
        self.gates = nn.ModuleList([
            AdaptiveGate(config.hidden_size)
            for _ in range(config.integration_layers)
        ])
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(config.hidden_size, config.num_classes)
        )

    def forward(self, input_ids, attention_mask, chunk_mask=None):
        batch_size, num_chunks, seq_len = input_ids.shape
        chunk_repr = encode_chunks(self.encoder, input_ids, attention_mask, chunk_mask)
        positions = torch.arange(num_chunks, device=input_ids.device)
        chunk_repr = chunk_repr + self.chunk_position(positions)
        padding = (chunk_mask == 0) if chunk_mask is not None else None
        for attn, integ, gate in zip(self.attention_layers, self.integration_layers, self.gates):
            attn_out    = attn(chunk_repr, src_key_padding_mask=padding)
            int_out     = integ(chunk_repr, chunk_mask)
            gate_weight = gate(attn_out, int_out)
            chunk_repr  = (1 - gate_weight) * attn_out + gate_weight * int_out
        doc_repr = masked_max(chunk_repr, chunk_mask)
        return self.classifier(doc_repr)


def load_outcome_model(config, checkpoint_path, device):
    import os
    if not os.path.exists(checkpoint_path):
        raise OSError(f"outcome classifier checkpoint not found: {checkpoint_path}")
    model = IntegralTransformerModel(JudgeConfig(config))
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck.get("model_state_dict", ck))
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
