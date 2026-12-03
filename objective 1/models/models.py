"""Model architectures: Integral Transformer and the three baselines."""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


def load_encoder(model_name):
    """Load the pretrained encoder from the local cache, downloading it if
    it is not there."""
    try:
        return AutoModel.from_pretrained(model_name, local_files_only=True)
    except OSError:
        print(f"  Encoder '{model_name}' not in local cache, downloading...")
        return AutoModel.from_pretrained(model_name)


def load_tokenizer(model_name):
    """Load the tokenizer with the same local-first policy as load_encoder."""
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        print(f"  Tokenizer '{model_name}' not in local cache, downloading...")
        return AutoTokenizer.from_pretrained(model_name)


def encode_chunks(encoder, input_ids, attention_mask, chunk_mask):
    """Encode only the real chunks (chunk_mask == 1) and mean-pool each chunk's
    tokens.

    Padding chunk slots stay exact zero vectors, so they cost no encoder
    compute and cannot influence the prediction.
    """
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


def masked_max(x, chunk_mask):
    """Max-pool over chunk slots, ignoring masked slots.

    Masked slots are filled with the dtype minimum; multiplying by the mask
    instead would let a masked 0 win whenever every real value is negative.
    """
    if chunk_mask is None:
        return x.max(dim=1).values
    fill = torch.finfo(x.dtype).min
    return x.masked_fill(chunk_mask.unsqueeze(-1) == 0, fill).max(dim=1).values


class LearnedIntegrationKernel(nn.Module):
    """
    Learned RBF kernel that integrates over all chunks without a softmax.

    Each head mixes a fine and a coarse RBF scale, adds a learned position
    bias, and applies dropout to the kernel weights and to the output.
    """

    def __init__(self, hidden_size, kernel_size, num_heads=4, max_chunks=16, dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.kernel_query = nn.Linear(hidden_size, kernel_size * num_heads)
        self.kernel_key   = nn.Linear(hidden_size, kernel_size * num_heads)
        self.kernel_value = nn.Linear(hidden_size, hidden_size)

        # Multi-scale RBF: fine and coarse scales with a learned mixture
        self.scale_fine   = nn.Parameter(torch.full((num_heads,), float(kernel_size)))
        self.scale_coarse = nn.Parameter(torch.full((num_heads,), float(kernel_size * 4)))
        self.scale_mix    = nn.Parameter(torch.zeros(num_heads))  # logit; 0 gives an equal mix

        # Learned position bias, so chunks near the end (the conclusion of a
        # judgment) can receive a higher kernel weight
        self.pos_bias = nn.Embedding(max_chunks, num_heads)
        nn.init.zeros_(self.pos_bias.weight)  # starts neutral

        self.output_proj = nn.Linear(hidden_size, hidden_size)
        self.layer_norm  = nn.LayerNorm(hidden_size)

        self.weight_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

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
        dist_sq = ((Q_expanded - K_expanded) ** 2).sum(dim=-1)  # (B, H, seq, seq)

        # Clamped scales prevent degenerate (flat or delta) kernels
        sf = self.scale_fine.clamp(min=1.0).view(1, -1, 1, 1)
        sc = self.scale_coarse.clamp(min=1.0).view(1, -1, 1, 1)
        mix = torch.sigmoid(self.scale_mix).view(1, -1, 1, 1)

        kernel_fine   = torch.exp(-dist_sq / sf)
        kernel_coarse = torch.exp(-dist_sq / sc)
        kernel_weights = mix * kernel_fine + (1.0 - mix) * kernel_coarse

        # Position bias, broadcast over the query dimension
        positions = torch.arange(seq_len, device=x.device)
        pb = self.pos_bias(positions)            # (seq_len, num_heads)
        pb = pb.permute(1, 0).unsqueeze(0).unsqueeze(2)  # (1, H, 1, seq_len)
        kernel_weights = kernel_weights + pb

        if mask is not None:
            mask_expanded = mask.unsqueeze(1).unsqueeze(2)
            kernel_weights = kernel_weights * mask_expanded
            # Normalize by the real chunk count, not the padded slot count, so
            # the integration signal has the same scale for every document.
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
    """
    Gate that mixes the attention and integration outputs.
    The concatenated inputs are layer-normalised, and a learnable temperature
    controls how sharp the gate is.
    """
    def __init__(self, hidden_size):
        super().__init__()
        self.norm        = nn.LayerNorm(hidden_size * 2)
        self.gate_proj   = nn.Linear(hidden_size * 2, hidden_size)
        self.temperature = nn.Parameter(torch.ones(1) * 2.0)
        nn.init.constant_(self.gate_proj.bias, 0.0)  # neutral start: equal mix

    def forward(self, attn, integ):
        combined = self.norm(torch.cat([attn, integ], dim=-1))
        return torch.sigmoid(self.gate_proj(combined) / self.temperature.clamp(min=0.1))


class SelfAttentionModel(nn.Module):
    """Self-attention baseline: attention over chunk representations only."""

    def __init__(self, config):
        super().__init__()
        self.encoder = load_encoder(config.pretrained_model)
        self.encoder.gradient_checkpointing_enable()
        self.chunk_position = nn.Embedding(config.max_chunks, config.hidden_size)
        self.attention_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.hidden_size, nhead=config.num_attention_heads,
                dim_feedforward=config.hidden_size * 4, dropout=config.dropout, batch_first=True
            ) for _ in range(config.integration_layers)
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
        # Padding chunks are excluded from attention and from the max-pool,
        # as in the integral model.
        padding = (chunk_mask == 0) if chunk_mask is not None else None
        for layer in self.attention_layers:
            chunk_repr = layer(chunk_repr, src_key_padding_mask=padding)
        doc_repr = masked_max(chunk_repr, chunk_mask)
        return self.classifier(doc_repr)


class TruncationModel(nn.Module):
    """
    Truncation baseline: uses only the first chunk (first 512 tokens) and
    discards the rest, like truncating a long document to fit BERT's window.
    """

    def __init__(self, config):
        super().__init__()
        self.encoder = load_encoder(config.pretrained_model)
        self.encoder.gradient_checkpointing_enable()
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(config.hidden_size, config.num_classes)
        )

    def forward(self, input_ids, attention_mask, chunk_mask=None):
        first_ids  = input_ids[:, 0, :]    # (batch, seq_len)
        first_mask = attention_mask[:, 0, :]  # (batch, seq_len)
        outputs = self.encoder(input_ids=first_ids, attention_mask=first_mask)
        hidden = outputs.last_hidden_state  # (batch, seq_len, hidden)
        # Masked mean-pool over tokens
        mask_f = first_mask.unsqueeze(-1).float()
        doc_repr = (hidden * mask_f).sum(dim=1) / (mask_f.sum(dim=1) + 1e-8)
        return self.classifier(doc_repr)


class MeanPoolModel(nn.Module):
    """
    Mean-pool baseline: encodes all chunks and averages them, with no
    cross-chunk interaction (no attention, no integration).
    """

    def __init__(self, config):
        super().__init__()
        self.encoder = load_encoder(config.pretrained_model)
        self.encoder.gradient_checkpointing_enable()
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(config.hidden_size, config.num_classes)
        )

    def forward(self, input_ids, attention_mask, chunk_mask=None):
        chunk_repr = encode_chunks(self.encoder, input_ids, attention_mask, chunk_mask)
        # Masked mean over chunks
        if chunk_mask is not None:
            mask_2d = chunk_mask.unsqueeze(-1)  # (B, C, 1)
            chunk_repr = chunk_repr * mask_2d
            doc_repr = chunk_repr.sum(dim=1) / (mask_2d.sum(dim=1) + 1e-8)
        else:
            doc_repr = chunk_repr.mean(dim=1)
        return self.classifier(doc_repr)


class IntegralTransformerModel(nn.Module):
    """Proposed model: self-attention and the integration kernel, combined by
    a learned gate."""

    def __init__(self, config):
        super().__init__()
        self.encoder = load_encoder(config.pretrained_model)
        self.encoder.gradient_checkpointing_enable()
        self.chunk_position = nn.Embedding(config.max_chunks, config.hidden_size)
        self.attention_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.hidden_size, nhead=config.num_attention_heads,
                dim_feedforward=config.hidden_size * 4, dropout=config.dropout, batch_first=True
            ) for _ in range(config.integration_layers)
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


MODEL_REGISTRY = {
    'integral': IntegralTransformerModel,
    'self_attention': SelfAttentionModel,
    'truncation': TruncationModel,
    'meanpool': MeanPoolModel,
}

# MODEL_NAMES is defined in utils/constants.py (no torch dependency) and
# re-exported here after checking it against the registry.
from utils.constants import MODEL_NAMES

assert MODEL_NAMES == list(MODEL_REGISTRY), (
    "utils/constants.py MODEL_NAMES is out of sync with MODEL_REGISTRY")
