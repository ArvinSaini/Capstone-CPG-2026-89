"""Model architectures: Integral Transformer and the three baselines."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def load_encoder(model_name):
    """Load the pretrained encoder from the local HF cache, downloading if missing."""
    try:
        return AutoModel.from_pretrained(model_name, local_files_only=True)
    except OSError:
        print(f"  Encoder '{model_name}' not in local cache - downloading...")
        return AutoModel.from_pretrained(model_name)


def load_tokenizer(model_name):
    """Load the tokenizer from the local HF cache, downloading if missing."""
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        print(f"  Tokenizer '{model_name}' not in local cache - downloading...")
        return AutoTokenizer.from_pretrained(model_name)


def encode_chunks(encoder, input_ids, attention_mask, chunk_mask):
    """Encode only the real chunks (chunk_mask == 1) and mean-pool each chunk's
    tokens; padding chunk slots stay zero vectors."""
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
    """Max-pool over chunk slots, ignoring masked slots (filled with dtype min
    so a masked 0 can't win when all real values are negative)."""
    if chunk_mask is None:
        return x.max(dim=1).values
    fill = torch.finfo(x.dtype).min
    return x.masked_fill(chunk_mask.unsqueeze(-1) == 0, fill).max(dim=1).values


def masked_mean(x, chunk_mask):
    """Mean over the real chunk slots only."""
    if chunk_mask is None:
        return x.mean(dim=1)
    m = chunk_mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def pool_chunks(x, chunk_mask, readout="max"):
    """Document vector from the chunk stack: masked max or masked mean."""
    if readout == "max":
        return masked_max(x, chunk_mask)
    if readout == "mean":
        return masked_mean(x, chunk_mask)
    raise ValueError(f"readout must be 'max' or 'mean', got {readout!r}")


# Readouts over chunks: max-pool, masked mean, label-wise attention.
READOUTS = ("max", "mean", "per_area")


class PerAreaReadout(nn.Module):
    """Label-wise attention readout.

    Each area of law has a learned query; its scores are softmaxed over the
    document's real chunks, and the area's logit is a linear map of the
    weighted sum of chunk vectors. Padding chunks get zero weight.
    """

    def __init__(self, hidden_size, num_classes, dropout=0.1, attn_dim=None):
        super().__init__()
        attn_dim = attn_dim or hidden_size
        self.key = nn.Linear(hidden_size, attn_dim)
        self.query = nn.Parameter(torch.empty(num_classes, attn_dim))
        nn.init.xavier_uniform_(self.query)
        self.hidden = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.Dropout(dropout))
        # one output vector per area, initialised like nn.Linear
        self.out_weight = nn.Parameter(torch.empty(num_classes, hidden_size))
        self.out_bias = nn.Parameter(torch.empty(num_classes))
        nn.init.kaiming_uniform_(self.out_weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(hidden_size)
        nn.init.uniform_(self.out_bias, -bound, bound)

    def attention(self, x, chunk_mask=None):
        """(B, areas, chunks): one distribution per area over the real chunks."""
        scores = torch.tanh(self.key(x)) @ self.query.t()        # (B, C, A)
        scores = scores.transpose(1, 2)                            # (B, A, C)
        keep = None
        if chunk_mask is not None:
            keep = (chunk_mask > 0).unsqueeze(1)                   # (B, 1, C)
            scores = scores.masked_fill(~keep, torch.finfo(scores.dtype).min)
        alpha = torch.softmax(scores, dim=-1)
        if keep is not None:
            alpha = alpha * keep.to(alpha.dtype)
        return alpha

    def forward(self, x, chunk_mask=None):
        alpha = self.attention(x, chunk_mask)
        z = torch.bmm(alpha, x)                                    # (B, A, hidden)
        h = self.hidden(z)
        return (h * self.out_weight).sum(dim=-1) + self.out_bias   # (B, A)


def build_classifier(config, readout):
    """The head that turns the chunk stack into logits: the per-area attention
    readout, or an MLP classifier applied to a pooled document vector."""
    if readout not in READOUTS:
        raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")
    if readout == "per_area":
        return PerAreaReadout(config.hidden_size, config.num_classes,
                              dropout=config.dropout)
    return nn.Sequential(
        nn.Linear(config.hidden_size, config.hidden_size), nn.GELU(),
        nn.Dropout(config.dropout), nn.Linear(config.hidden_size, config.num_classes)
    )


class LearnedIntegrationKernel(nn.Module):
    """Learned multi-scale RBF kernel over chunks (fine + coarse bandwidths,
    learned mixture, position bias, dropout on weights and output)."""

    def __init__(self, hidden_size, kernel_size, num_heads=4, max_chunks=16, dropout=0.0,
                 zero_init_output=False, kernel_v2=False, centre_delta=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.max_chunks = max_chunks

        # kernel_v2: L2-normalised Q/K with bounded bandwidths, relative position
        # bias, softmax over keys, and a normalised delta with one learned scale.
        # centre_delta subtracts the per-document mean from the update.
        self.kernel_v2 = bool(kernel_v2)
        self.centre_delta = bool(centre_delta)

        self.kernel_query = nn.Linear(hidden_size, kernel_size * num_heads)
        self.kernel_key   = nn.Linear(hidden_size, kernel_size * num_heads)
        self.kernel_value = nn.Linear(hidden_size, hidden_size)

        if self.kernel_v2:
            # dist_sq is in [0, 4] on normalised Q/K; bandwidths are learned
            # through a sigmoid inside [S_MIN, S_MAX]
            self.scale_fine = nn.Parameter(
                torch.full((num_heads,), self._inv_range(self.V2_S_FINE_INIT,
                                                         self.V2_S_MIN, self.V2_S_MAX)))
            self.scale_coarse = nn.Parameter(
                torch.full((num_heads,), self._inv_range(self.V2_S_COARSE_INIT,
                                                         self.V2_S_MIN, self.V2_S_MAX)))
        else:
            # multi-scale RBF: fine + coarse, learned mix
            self.scale_fine   = nn.Parameter(torch.full((num_heads,), float(kernel_size)))
            self.scale_coarse = nn.Parameter(torch.full((num_heads,), float(kernel_size * 4)))
        self.scale_mix    = nn.Parameter(torch.zeros(num_heads))  # logit; 0 = 50/50 mix

        if self.kernel_v2:
            # relative bias over offsets i-j in [-(C-1), +(C-1)]
            self.rel_pos_bias = nn.Embedding(2 * max_chunks - 1, num_heads)
            nn.init.zeros_(self.rel_pos_bias.weight)
            self.pos_bias = None
        else:
            # position bias per chunk slot (the conclusion is usually in the last chunks)
            self.pos_bias = nn.Embedding(max_chunks, num_heads)
            nn.init.zeros_(self.pos_bias.weight)  # start neutral
            self.rel_pos_bias = None

        self.output_proj = nn.Linear(hidden_size, hidden_size)
        self.layer_norm  = nn.LayerNorm(hidden_size)
        if self.kernel_v2:
            # normalise the update, then scale it by one learned number;
            # delta_scale starts at 0 so the branch starts switched off
            self.delta_norm  = nn.LayerNorm(hidden_size)
            self.delta_scale = nn.Parameter(torch.zeros(1))
        else:
            self.delta_norm = None
            self.delta_scale = None
        self.zero_init_output = zero_init_output
        # Zero output_proj (weight and bias) so the additive composition starts
        # with delta == 0. Not done for v2: delta_scale is already zero, and
        # zeroing both would leave neither with any gradient.
        if zero_init_output and not self.kernel_v2:
            nn.init.zeros_(self.output_proj.weight)
            nn.init.zeros_(self.output_proj.bias)

        # same two dropout sites as the attention pathway
        self.weight_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

        # Eval-time probe: None is the live kernel; see PROBE_MODES.
        # Not a parameter and not used in training.
        self.probe_mode = None

    PROBE_MODES = ("uniform", "pb_only", "mean_delta")

    # v2 bandwidth range, on L2-normalised Q/K where dist_sq is in [0, 4]
    V2_S_MIN = 0.02
    V2_S_MAX = 4.0
    V2_S_FINE_INIT = 0.25
    V2_S_COARSE_INIT = 1.5

    @staticmethod
    def _inv_range(value, lo, hi):
        """The raw parameter whose sigmoid maps to `value` inside (lo, hi)."""
        t = (float(value) - lo) / (hi - lo)
        t = min(max(t, 1e-4), 1 - 1e-4)
        return math.log(t / (1.0 - t))

    def _bandwidths(self):
        """(fine, coarse) bandwidths, shaped (1, H, 1, 1)."""
        if self.kernel_v2:
            span = self.V2_S_MAX - self.V2_S_MIN
            sf = self.V2_S_MIN + span * torch.sigmoid(self.scale_fine)
            sc = self.V2_S_MIN + span * torch.sigmoid(self.scale_coarse)
        else:
            sf = self.scale_fine.clamp(min=1.0)
            sc = self.scale_coarse.clamp(min=1.0)
        return sf.view(1, -1, 1, 1), sc.view(1, -1, 1, 1)

    def _relative_bias(self, seq_len, device):
        """(1, H, S, S) bias indexed by the offset i-j."""
        idx = torch.arange(seq_len, device=device)
        offsets = idx.view(-1, 1) - idx.view(1, -1) + (self.max_chunks - 1)
        offsets = offsets.clamp(0, 2 * self.max_chunks - 2)
        return self.rel_pos_bias(offsets).permute(2, 0, 1).unsqueeze(0)

    def forward(self, x, mask=None, return_delta=False):
        """LN(x + delta(x)), or with return_delta=True just the update delta(x)
        with no residual and no LayerNorm."""
        delta = self.delta(x, mask)
        if return_delta:
            return delta
        return self.layer_norm(x + delta)

    def delta(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        Q = self.kernel_query(x)
        K = self.kernel_key(x)
        V = self.kernel_value(x)

        Q = Q.view(batch_size, seq_len, self.num_heads, self.kernel_size).permute(0, 2, 1, 3)
        K = K.view(batch_size, seq_len, self.num_heads, self.kernel_size).permute(0, 2, 1, 3)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.kernel_v2:
            # L2-normalise per head so dist_sq = 2 - 2*cos stays in [0, 4]
            Q = F.normalize(Q, dim=-1, eps=1e-6)
            K = F.normalize(K, dim=-1, eps=1e-6)

        Q_expanded = Q.unsqueeze(3)
        K_expanded = K.unsqueeze(2)
        dist_sq = ((Q_expanded - K_expanded) ** 2).sum(dim=-1)  # (B, H, seq, seq)

        # clamped / bounded scales prevent degenerate kernels
        sf, sc = self._bandwidths()
        mix = torch.sigmoid(self.scale_mix).view(1, -1, 1, 1)

        kernel_fine   = torch.exp(-dist_sq / sf)
        kernel_coarse = torch.exp(-dist_sq / sc)
        kernel_weights = mix * kernel_fine + (1.0 - mix) * kernel_coarse

        if self.kernel_v2:
            # log space: log of the Gaussian mixture + relative bias, padding
            # masked out, then a softmax over keys
            pb = self._relative_bias(seq_len, x.device).to(kernel_weights.dtype)
            logits = torch.log(kernel_weights.clamp(min=1e-9)) + pb
            if mask is not None:
                keep = mask.unsqueeze(1).unsqueeze(2).bool()
                neg = torch.finfo(logits.dtype).min
                logits = logits.masked_fill(~keep, neg)
            if self.probe_mode in ("uniform", "pb_only"):
                kernel_weights = self._probe_weights_v2(logits, pb, mask)
            elif self.probe_mode is not None and self.probe_mode != "mean_delta":
                raise ValueError(f"probe_mode must be one of {self.PROBE_MODES} or "
                                 f"None, got {self.probe_mode!r}")
            else:
                kernel_weights = torch.softmax(logits, dim=-1)
            if mask is not None:
                # a fully padded row softmaxes to uniform; zero it
                kernel_weights = kernel_weights * mask.unsqueeze(1).unsqueeze(2).to(
                    kernel_weights.dtype)
        else:
            # add position bias, broadcast over the query dim
            positions = torch.arange(seq_len, device=x.device)
            pb = self.pos_bias(positions)            # (seq_len, num_heads)
            pb = pb.permute(1, 0).unsqueeze(0).unsqueeze(2)  # (1, H, 1, seq_len)
            kernel_weights = kernel_weights + pb

            if mask is not None:
                mask_expanded = mask.unsqueeze(1).unsqueeze(2)
                kernel_weights = kernel_weights * mask_expanded
                # normalize by the real chunk count, not the padded slot count
                denom = mask.sum(dim=1).clamp(min=1.0).view(-1, 1, 1, 1)
            else:
                denom = seq_len + 1e-6

            kernel_weights = kernel_weights / denom
            if self.probe_mode in ("uniform", "pb_only"):
                kernel_weights = self._probe_weights(kernel_weights, pb, mask, denom)
            elif self.probe_mode is not None and self.probe_mode != "mean_delta":
                raise ValueError(f"probe_mode must be one of {self.PROBE_MODES} or None, "
                                 f"got {self.probe_mode!r}")
        kernel_weights = self.weight_dropout(kernel_weights)
        integrated = torch.matmul(kernel_weights, V)
        integrated = integrated.permute(0, 2, 1, 3).contiguous()
        integrated = integrated.view(batch_size, seq_len, self.hidden_size)
        integrated = self.output_proj(integrated)
        out = self.output_dropout(integrated)
        if self.kernel_v2:
            # direction from the branch, magnitude from one scalar
            out = self.delta_norm(out) * self.delta_scale
            if self.centre_delta:
                # remove the per-document constant part of the update
                out = out - self._mean_over_real(out, mask)
            if mask is not None:
                # padding slots get no update; applied last because delta_norm's
                # bias and the centring would otherwise put a value back here
                out = out * mask.unsqueeze(-1).to(out.dtype)
        if self.probe_mode == "mean_delta":
            out = self._mean_over_real(out, mask)
        return out

    def _probe_weights(self, live, pb, mask, denom):
        """Substitute kernel weights shaped like `live` (B, H, S, S): uniform
        1/N over the real chunks, or the position bias alone."""
        shape = live.shape
        if self.probe_mode == "uniform":
            base = torch.ones(shape, dtype=live.dtype, device=live.device)
        else:                                            # "pb_only"
            base = pb.to(live.dtype).expand(shape)
        if mask is not None:
            base = base * mask.unsqueeze(1).unsqueeze(2).to(live.dtype)
        return base / denom

    def _probe_weights_v2(self, logits, pb, mask):
        """Probe weights for the v2 softmax path: `uniform` is a uniform
        distribution over the real chunks, `pb_only` softmaxes the relative
        bias alone."""
        if self.probe_mode == "uniform":
            base = torch.zeros_like(logits)
        else:                                            # "pb_only"
            base = pb.to(logits.dtype).expand_as(logits).clone()
        if mask is not None:
            keep = mask.unsqueeze(1).unsqueeze(2).bool()
            base = base.masked_fill(~keep, torch.finfo(base.dtype).min)
        return torch.softmax(base, dim=-1)

    @staticmethod
    def _mean_over_real(out, mask):
        """Replace every chunk slot by the document's mean delta over its real chunks."""
        if mask is None:
            mean = out.mean(dim=1, keepdim=True)
        else:
            m = mask.unsqueeze(-1).to(out.dtype)
            mean = (out * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp(min=1.0)
        return mean.expand_as(out).contiguous()


class AdaptiveGate(nn.Module):
    """Gate with LayerNorm on the concatenated inputs and a learnable
    temperature. A negative initial bias starts it trusting attention first."""
    def __init__(self, hidden_size, init_bias=-1.0):
        super().__init__()
        self.norm        = nn.LayerNorm(hidden_size * 2)
        self.gate_proj   = nn.Linear(hidden_size * 2, hidden_size)
        self.temperature = nn.Parameter(torch.ones(1) * 2.0)
        nn.init.constant_(self.gate_proj.bias, init_bias)

    def forward(self, attn, integ):
        combined = self.norm(torch.cat([attn, integ], dim=-1))
        return torch.sigmoid(self.gate_proj(combined) / self.temperature.clamp(min=0.1))


def integrate_layers(chunk_repr, padding, chunk_mask,
                     attention_layers, integration_layers, gates,
                     mode="serial"):
    """Run the attention + integration stack, composing the two pathways.

    serial:   chunk_repr = (1 - g) * attn_out + g * integ(attn_out)
    parallel: chunk_repr = (1 - g) * attn_out + g * integ(chunk_repr)
    additive: chunk_repr = attn_out + g * kernel.delta(chunk_repr)
    """
    if mode not in ("serial", "parallel", "additive"):
        raise ValueError(f"integration_mode must be 'serial', 'parallel' or "
                         f"'additive', got {mode!r}")
    for attn, integ, gate in zip(attention_layers, integration_layers, gates):
        attn_out = attn(chunk_repr, src_key_padding_mask=padding)
        if mode == "additive":
            delta = integ(chunk_repr, chunk_mask, return_delta=True)
            gate_weight = gate(attn_out, delta)
            chunk_repr = attn_out + gate_weight * delta
            continue
        kernel_in = attn_out if mode == "serial" else chunk_repr
        int_out = integ(kernel_in, chunk_mask)
        gate_weight = gate(attn_out, int_out)
        chunk_repr = (1 - gate_weight) * attn_out + gate_weight * int_out
    return chunk_repr


class SelfAttentionModel(nn.Module):
    """Self-attention baseline: attention over chunks only."""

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
        self.readout = getattr(config, 'readout', 'max')
        self.classifier = build_classifier(config, self.readout)

    def forward(self, input_ids, attention_mask, chunk_mask=None):
        batch_size, num_chunks, seq_len = input_ids.shape
        chunk_repr = encode_chunks(self.encoder, input_ids, attention_mask, chunk_mask)
        positions = torch.arange(num_chunks, device=input_ids.device)
        chunk_repr = chunk_repr + self.chunk_position(positions)
        # padding chunks are excluded from attention and from the readout
        padding = (chunk_mask == 0) if chunk_mask is not None else None
        for layer in self.attention_layers:
            chunk_repr = layer(chunk_repr, src_key_padding_mask=padding)
        if self.readout == "per_area":
            return self.classifier(chunk_repr, chunk_mask)
        doc_repr = pool_chunks(chunk_repr, chunk_mask, self.readout)
        return self.classifier(doc_repr)


class TruncationModel(nn.Module):
    """Truncation baseline: uses only the first chunk (first 512 tokens)."""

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
        # masked mean-pool over tokens
        mask_f = first_mask.unsqueeze(-1).float()
        doc_repr = (hidden * mask_f).sum(dim=1) / (mask_f.sum(dim=1) + 1e-8)
        return self.classifier(doc_repr)


class MeanPoolModel(nn.Module):
    """Mean-pool baseline: encodes all chunks and averages them, with no
    cross-chunk interaction."""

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
        # masked mean pool across chunks
        if chunk_mask is not None:
            mask_2d = chunk_mask.unsqueeze(-1)  # (B, C, 1)
            chunk_repr = chunk_repr * mask_2d
            doc_repr = chunk_repr.sum(dim=1) / (mask_2d.sum(dim=1) + 1e-8)
        else:
            doc_repr = chunk_repr.mean(dim=1)
        return self.classifier(doc_repr)


class IntegralTransformerModel(nn.Module):
    """Integral Transformer: attention plus the integration kernel."""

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
        self.integration_mode = getattr(config, 'integration_mode', 'serial')
        self.integration_layers = nn.ModuleList([
            LearnedIntegrationKernel(config.hidden_size, config.integration_kernel_size,
                                     config.num_integration_heads,
                                     max_chunks=config.max_chunks,
                                     dropout=getattr(config, 'integration_dropout', 0.0),
                                     zero_init_output=(self.integration_mode == 'additive'),
                                     kernel_v2=getattr(config, 'kernel_v2', False),
                                     centre_delta=getattr(config, 'centre_delta', False))
            for _ in range(config.integration_layers)
        ])
        self.gates = nn.ModuleList([
            AdaptiveGate(config.hidden_size,
                         init_bias=getattr(config, 'gate_init_bias', -1.0))
            for _ in range(config.integration_layers)
        ])
        self.readout = getattr(config, 'readout', 'max')
        self.classifier = build_classifier(config, self.readout)

    def forward(self, input_ids, attention_mask, chunk_mask=None):
        batch_size, num_chunks, seq_len = input_ids.shape
        chunk_repr = encode_chunks(self.encoder, input_ids, attention_mask, chunk_mask)
        positions = torch.arange(num_chunks, device=input_ids.device)
        chunk_repr = chunk_repr + self.chunk_position(positions)

        padding = (chunk_mask == 0) if chunk_mask is not None else None
        chunk_repr = integrate_layers(chunk_repr, padding, chunk_mask,
                                      self.attention_layers,
                                      self.integration_layers, self.gates,
                                      mode=self.integration_mode)

        if self.readout == "per_area":
            return self.classifier(chunk_repr, chunk_mask)
        doc_repr = pool_chunks(chunk_repr, chunk_mask, self.readout)
        return self.classifier(doc_repr)


MODEL_REGISTRY = {
    'integral': IntegralTransformerModel,
    'self_attention': SelfAttentionModel,
    'truncation': TruncationModel,
    'meanpool': MeanPoolModel,
}

# MODEL_NAMES lives in utils/constants.py so it can be imported without torch
from utils.constants import MODEL_NAMES

assert MODEL_NAMES == list(MODEL_REGISTRY), (
    "utils/constants.py MODEL_NAMES is out of sync with MODEL_REGISTRY")
