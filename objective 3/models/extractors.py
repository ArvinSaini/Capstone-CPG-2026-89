"""Paragraph extractors: Integral, self-attention, mean-pool and truncation models, and the Integral ablations."""
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

MODEL_NAMES = ['integral', 'self_attention', 'truncation', 'meanpool',
               'integral_nogate', 'integral_noposbias',
               'integral_singlescale', 'integral_noattn']

NEG_SCORE = -1e4


def load_encoder(model_name):
    try:
        return AutoModel.from_pretrained(model_name, local_files_only=True)
    except OSError:
        print(f"Encoder '{model_name}' not in local cache, downloading")
        return AutoModel.from_pretrained(model_name)


def load_tokenizer(model_name):
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        print(f"Tokenizer '{model_name}' not in local cache, downloading")
        return AutoTokenizer.from_pretrained(model_name)


def encode_chunks(encoder, input_ids, attention_mask, chunk_mask):
    batch_size, num_chunks, seq_len = input_ids.shape
    flat_ids = input_ids.reshape(batch_size * num_chunks, seq_len)
    flat_attn = attention_mask.reshape(batch_size * num_chunks, seq_len)
    if chunk_mask is None:
        real = torch.ones(batch_size * num_chunks, dtype=torch.bool,
                          device=input_ids.device)
    else:
        real = chunk_mask.reshape(batch_size * num_chunks) > 0
    if not bool(real.any()):
        raise ValueError("encode_chunks: batch contains no real chunks")
    hidden = encoder(input_ids=flat_ids[real],
                     attention_mask=flat_attn[real]).last_hidden_state
    mask_f = flat_attn[real].unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask_f).sum(dim=1) / (mask_f.sum(dim=1) + 1e-8)
    out = torch.zeros(batch_size * num_chunks, pooled.shape[-1],
                      dtype=pooled.dtype, device=pooled.device)
    out[real] = pooled
    return out.view(batch_size, num_chunks, -1)


class LearnedIntegrationKernel(nn.Module):

    def __init__(self, hidden_size, kernel_size, num_heads=4, max_chunks=16, dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.kernel_query = nn.Linear(hidden_size, kernel_size * num_heads)
        self.kernel_key   = nn.Linear(hidden_size, kernel_size * num_heads)
        self.kernel_value = nn.Linear(hidden_size, hidden_size)

        self.scale_fine   = nn.Parameter(torch.full((num_heads,), float(kernel_size)))
        self.scale_coarse = nn.Parameter(torch.full((num_heads,), float(kernel_size * 4)))
        self.scale_mix    = nn.Parameter(torch.zeros(num_heads))

        self.pos_bias = nn.Embedding(max_chunks, num_heads)
        nn.init.zeros_(self.pos_bias.weight)

        self.output_proj = nn.Linear(hidden_size, hidden_size)
        self.layer_norm  = nn.LayerNorm(hidden_size)

        self.weight_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        self.single_scale = False

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        Q = self.kernel_query(x)
        K = self.kernel_key(x)
        V = self.kernel_value(x)

        Q = Q.view(batch_size, seq_len, self.num_heads, self.kernel_size).permute(0, 2, 1, 3)
        K = K.view(batch_size, seq_len, self.num_heads, self.kernel_size).permute(0, 2, 1, 3)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        Q_expanded = Q.unsqueeze(3)
        K_expanded = K.unsqueeze(2)
        dist_sq = ((Q_expanded - K_expanded) ** 2).sum(dim=-1)

        sf = self.scale_fine.clamp(min=1.0).view(1, -1, 1, 1)
        sc = self.scale_coarse.clamp(min=1.0).view(1, -1, 1, 1)
        mix = torch.sigmoid(self.scale_mix).view(1, -1, 1, 1)

        kernel_fine   = torch.exp(-dist_sq / sf)
        kernel_coarse = torch.exp(-dist_sq / sc)
        kernel_weights = mix * kernel_fine + (1.0 - mix) * kernel_coarse
        if getattr(self, 'single_scale', False):
            kernel_weights = kernel_fine

        positions = torch.arange(seq_len, device=x.device)
        pb = self.pos_bias(positions)
        pb = pb.permute(1, 0).unsqueeze(0).unsqueeze(2)
        kernel_weights = kernel_weights + pb

        if mask is not None:
            mask_expanded = mask.unsqueeze(1).unsqueeze(2)
            kernel_weights = kernel_weights * mask_expanded
            denom = mask.sum(dim=1).clamp(min=1.0).view(-1, 1, 1, 1)
        else:
            denom = seq_len + 1e-6

        kernel_weights = kernel_weights / denom
        kernel_weights = self.weight_dropout(kernel_weights)
        integrated = torch.matmul(kernel_weights, V)
        integrated = integrated.permute(0, 2, 1, 3).contiguous()
        integrated = integrated.view(batch_size, seq_len, self.hidden_size)
        integrated = self.output_proj(integrated)
        return self.layer_norm(x + self.output_dropout(integrated))


class AdaptiveGate(nn.Module):

    def __init__(self, hidden_size):
        super().__init__()
        self.norm        = nn.LayerNorm(hidden_size * 2)
        self.gate_proj   = nn.Linear(hidden_size * 2, hidden_size)
        self.temperature = nn.Parameter(torch.ones(1) * 2.0)
        nn.init.constant_(self.gate_proj.bias, 0.0)

    def forward(self, attn, integ):
        combined = self.norm(torch.cat([attn, integ], dim=-1))
        return torch.sigmoid(self.gate_proj(combined) / self.temperature.clamp(min=0.1))


def _scorer(config):
    return nn.Sequential(
        nn.Linear(config.hidden_size, config.hidden_size), nn.GELU(),
        nn.Dropout(config.dropout), nn.Linear(config.hidden_size, 1))


def _masked_logits(scores, valid):
    return torch.where(valid, scores, torch.full_like(scores, NEG_SCORE))


class SelfAttentionExtractor(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.encoder = load_encoder(config.pretrained_model)
        self.encoder.gradient_checkpointing_enable()
        self.chunk_position = nn.Embedding(config.max_paragraphs, config.hidden_size)
        self.attention_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.hidden_size, nhead=config.num_attention_heads,
                dim_feedforward=config.hidden_size * 4, dropout=config.dropout,
                batch_first=True)
            for _ in range(config.integration_layers)
        ])
        self.scorer = _scorer(config)

    def forward(self, input_ids, attention_mask, chunk_mask=None):
        batch_size, num_paras, seq_len = input_ids.shape
        para_repr = encode_chunks(self.encoder, input_ids, attention_mask, chunk_mask)
        positions = torch.arange(num_paras, device=input_ids.device)
        para_repr = para_repr + self.chunk_position(positions)
        padding = (chunk_mask == 0) if chunk_mask is not None else None
        for layer in self.attention_layers:
            para_repr = layer(para_repr, src_key_padding_mask=padding)
        scores = self.scorer(para_repr).squeeze(-1)
        valid = (chunk_mask > 0) if chunk_mask is not None else torch.ones_like(scores, dtype=torch.bool)
        return _masked_logits(scores, valid), valid


class IntegralExtractor(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.encoder = load_encoder(config.pretrained_model)
        self.encoder.gradient_checkpointing_enable()
        self.chunk_position = nn.Embedding(config.max_paragraphs, config.hidden_size)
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
                                     max_chunks=config.max_paragraphs,
                                     dropout=getattr(config, 'integration_dropout', 0.0))
            for _ in range(config.integration_layers)
        ])
        self.gates = nn.ModuleList([
            AdaptiveGate(config.hidden_size)
            for _ in range(config.integration_layers)
        ])
        self.scorer = _scorer(config)

    def forward(self, input_ids, attention_mask, chunk_mask=None):
        batch_size, num_paras, seq_len = input_ids.shape
        para_repr = encode_chunks(self.encoder, input_ids, attention_mask, chunk_mask)
        positions = torch.arange(num_paras, device=input_ids.device)
        para_repr = para_repr + self.chunk_position(positions)
        padding = (chunk_mask == 0) if chunk_mask is not None else None
        for attn, integ, gate in zip(self.attention_layers, self.integration_layers, self.gates):
            attn_out    = attn(para_repr, src_key_padding_mask=padding)
            int_out     = integ(para_repr, chunk_mask)
            gate_weight = gate(attn_out, int_out)
            para_repr   = (1 - gate_weight) * attn_out + gate_weight * int_out
        scores = self.scorer(para_repr).squeeze(-1)
        valid = (chunk_mask > 0) if chunk_mask is not None else torch.ones_like(scores, dtype=torch.bool)
        return _masked_logits(scores, valid), valid


class MeanPoolExtractor(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.encoder = load_encoder(config.pretrained_model)
        self.encoder.gradient_checkpointing_enable()
        self.scorer = _scorer(config)

    def forward(self, input_ids, attention_mask, chunk_mask=None):
        para_repr = encode_chunks(self.encoder, input_ids, attention_mask, chunk_mask)
        scores = self.scorer(para_repr).squeeze(-1)
        valid = (chunk_mask > 0) if chunk_mask is not None else torch.ones_like(scores, dtype=torch.bool)
        return _masked_logits(scores, valid), valid


class TruncationExtractor(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.encoder = load_encoder(config.pretrained_model)
        self.encoder.gradient_checkpointing_enable()
        self.token_budget = config.trunc_token_budget
        self.scorer = _scorer(config)

    def visible_mask(self, attention_mask, chunk_mask):
        lengths = attention_mask.sum(dim=-1)
        if chunk_mask is not None:
            lengths = lengths * (chunk_mask > 0)
        visible = lengths.cumsum(dim=-1) <= self.token_budget
        visible[:, 0] = True
        if chunk_mask is not None:
            visible = visible & (chunk_mask > 0)
        return visible

    def forward(self, input_ids, attention_mask, chunk_mask=None):
        visible = self.visible_mask(attention_mask, chunk_mask)
        para_repr = encode_chunks(self.encoder, input_ids, attention_mask,
                                  visible.to(input_ids.dtype))
        scores = self.scorer(para_repr).squeeze(-1)
        return _masked_logits(scores, visible), visible


class IntegralNoGateExtractor(IntegralExtractor):

    def __init__(self, config):
        super().__init__(config)
        del self.gates

    def forward(self, input_ids, attention_mask, chunk_mask=None):
        para_repr = encode_chunks(self.encoder, input_ids, attention_mask, chunk_mask)
        positions = torch.arange(para_repr.shape[1], device=input_ids.device)
        para_repr = para_repr + self.chunk_position(positions)
        padding = (chunk_mask == 0) if chunk_mask is not None else None
        for attn, integ in zip(self.attention_layers, self.integration_layers):
            para_repr = 0.5 * attn(para_repr, src_key_padding_mask=padding) + \
                0.5 * integ(para_repr, chunk_mask)
        scores = self.scorer(para_repr).squeeze(-1)
        valid = (chunk_mask > 0) if chunk_mask is not None else torch.ones_like(scores, dtype=torch.bool)
        return _masked_logits(scores, valid), valid


class IntegralNoPosBiasExtractor(IntegralExtractor):

    def __init__(self, config):
        super().__init__(config)
        for k in self.integration_layers:
            nn.init.zeros_(k.pos_bias.weight)
            k.pos_bias.weight.requires_grad_(False)


class IntegralSingleScaleExtractor(IntegralExtractor):

    def __init__(self, config):
        super().__init__(config)
        for k in self.integration_layers:
            k.single_scale = True
            k.scale_coarse.requires_grad_(False)
            k.scale_mix.requires_grad_(False)


class IntegralNoAttnExtractor(IntegralExtractor):

    def __init__(self, config):
        super().__init__(config)
        del self.attention_layers
        del self.gates

    def forward(self, input_ids, attention_mask, chunk_mask=None):
        para_repr = encode_chunks(self.encoder, input_ids, attention_mask, chunk_mask)
        positions = torch.arange(para_repr.shape[1], device=input_ids.device)
        para_repr = para_repr + self.chunk_position(positions)
        for integ in self.integration_layers:
            para_repr = integ(para_repr, chunk_mask)
        scores = self.scorer(para_repr).squeeze(-1)
        valid = (chunk_mask > 0) if chunk_mask is not None else torch.ones_like(scores, dtype=torch.bool)
        return _masked_logits(scores, valid), valid


MODEL_REGISTRY = {
    'integral': IntegralExtractor,
    'self_attention': SelfAttentionExtractor,
    'truncation': TruncationExtractor,
    'meanpool': MeanPoolExtractor,
    'integral_nogate': IntegralNoGateExtractor,
    'integral_noposbias': IntegralNoPosBiasExtractor,
    'integral_singlescale': IntegralSingleScaleExtractor,
    'integral_noattn': IntegralNoAttnExtractor,
}

assert MODEL_NAMES == list(MODEL_REGISTRY), "MODEL_NAMES out of sync with MODEL_REGISTRY"
