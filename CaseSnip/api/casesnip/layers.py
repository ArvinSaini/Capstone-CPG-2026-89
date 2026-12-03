"""Network parts shared by the three models."""
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

ENCODER = "law-ai/InLegalBERT"
HIDDEN = 768
ATTENTION_HEADS = 8
KERNEL_HEADS = 4
KERNEL_SIZE = 64
LAYERS = 2
DROPOUT = 0.1


def _pretrained(cls):
    # use the local copy when there is one, download otherwise
    try:
        return cls.from_pretrained(ENCODER, local_files_only=True)
    except OSError:
        return cls.from_pretrained(ENCODER)


def load_encoder():
    return _pretrained(AutoModel)


def load_tokenizer():
    return _pretrained(AutoTokenizer)


def load_weights(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def chunk_inputs(chunks, tokenizer, max_chunks, max_length):
    """Token ids, attention mask and chunk mask, padded to max_chunks rows."""
    ids = torch.zeros((max_chunks, max_length), dtype=torch.long)
    attn = torch.zeros((max_chunks, max_length), dtype=torch.long)
    chunks = chunks[:max_chunks]
    if chunks:
        enc = tokenizer(chunks, max_length=max_length, padding="max_length", truncation=True,
                        return_tensors="pt")
        ids[:len(chunks)] = enc["input_ids"]
        attn[:len(chunks)] = enc["attention_mask"]
    mask = torch.zeros(max_chunks)
    mask[:len(chunks)] = 1
    return ids, attn, mask


def encode_chunks(encoder, input_ids, attention_mask, chunk_mask):
    """One vector per chunk (mean of its token states). Padding chunks are not encoded
    and stay zero."""
    batch, chunks, length = input_ids.shape
    flat_ids = input_ids.reshape(batch * chunks, length)
    flat_attn = attention_mask.reshape(batch * chunks, length)
    real = chunk_mask.reshape(batch * chunks) > 0
    if not bool(real.any()):
        raise ValueError("no text to encode")
    hidden = encoder(input_ids=flat_ids[real], attention_mask=flat_attn[real]).last_hidden_state
    token_mask = flat_attn[real].unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * token_mask).sum(dim=1) / (token_mask.sum(dim=1) + 1e-8)
    out = torch.zeros(batch * chunks, pooled.shape[-1], dtype=pooled.dtype, device=pooled.device)
    out[real] = pooled
    return out.view(batch, chunks, -1)


def masked_max(x, chunk_mask):
    """Max over the real chunks only."""
    fill = torch.finfo(x.dtype).min
    return x.masked_fill(chunk_mask.unsqueeze(-1) == 0, fill).max(dim=1).values


class IntegrationKernel(nn.Module):
    """Two-scale RBF kernel between chunks with a learned position bias. Every chunk is
    updated with a kernel-weighted sum of all the chunks in the document."""

    def __init__(self, max_chunks):
        super().__init__()
        self.head_dim = HIDDEN // KERNEL_HEADS
        self.kernel_query = nn.Linear(HIDDEN, KERNEL_SIZE * KERNEL_HEADS)
        self.kernel_key = nn.Linear(HIDDEN, KERNEL_SIZE * KERNEL_HEADS)
        self.kernel_value = nn.Linear(HIDDEN, HIDDEN)
        self.scale_fine = nn.Parameter(torch.full((KERNEL_HEADS,), float(KERNEL_SIZE)))
        self.scale_coarse = nn.Parameter(torch.full((KERNEL_HEADS,), float(KERNEL_SIZE * 4)))
        self.scale_mix = nn.Parameter(torch.zeros(KERNEL_HEADS))
        self.pos_bias = nn.Embedding(max_chunks, KERNEL_HEADS)
        self.output_proj = nn.Linear(HIDDEN, HIDDEN)
        self.layer_norm = nn.LayerNorm(HIDDEN)

    def delta(self, x, mask):
        """The update the kernel adds to each chunk."""
        batch, n, _ = x.shape
        q = self.kernel_query(x).view(batch, n, KERNEL_HEADS, KERNEL_SIZE).permute(0, 2, 1, 3)
        k = self.kernel_key(x).view(batch, n, KERNEL_HEADS, KERNEL_SIZE).permute(0, 2, 1, 3)
        v = self.kernel_value(x).view(batch, n, KERNEL_HEADS, self.head_dim).permute(0, 2, 1, 3)
        dist_sq = ((q.unsqueeze(3) - k.unsqueeze(2)) ** 2).sum(dim=-1)

        fine = self.scale_fine.clamp(min=1.0).view(1, -1, 1, 1)
        coarse = self.scale_coarse.clamp(min=1.0).view(1, -1, 1, 1)
        mix = torch.sigmoid(self.scale_mix).view(1, -1, 1, 1)
        weights = mix * torch.exp(-dist_sq / fine) + (1.0 - mix) * torch.exp(-dist_sq / coarse)

        bias = self.pos_bias(torch.arange(n, device=x.device))
        weights = weights + bias.permute(1, 0).unsqueeze(0).unsqueeze(2)
        weights = weights * mask.unsqueeze(1).unsqueeze(2)
        weights = weights / mask.sum(dim=1).clamp(min=1.0).view(-1, 1, 1, 1)

        out = torch.matmul(weights, v).permute(0, 2, 1, 3).contiguous().view(batch, n, HIDDEN)
        return self.output_proj(out)

    def forward(self, x, mask):
        return self.layer_norm(x + self.delta(x, mask))


class AdaptiveGate(nn.Module):
    """Per-dimension weight for mixing the attention and kernel outputs."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(HIDDEN * 2)
        self.gate_proj = nn.Linear(HIDDEN * 2, HIDDEN)
        self.temperature = nn.Parameter(torch.ones(1) * 2.0)

    def forward(self, attn, integ):
        combined = self.norm(torch.cat([attn, integ], dim=-1))
        return torch.sigmoid(self.gate_proj(combined) / self.temperature.clamp(min=0.1))


class IntegralBackbone(nn.Module):
    """Encoder followed by attention and kernel integration across the chunks of one
    document. Subclasses add the output head."""

    def __init__(self, max_chunks, additive=False):
        super().__init__()
        self.additive = additive
        self.encoder = load_encoder()
        self.chunk_position = nn.Embedding(max_chunks, HIDDEN)
        self.attention_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=HIDDEN, nhead=ATTENTION_HEADS,
                                       dim_feedforward=HIDDEN * 4, dropout=DROPOUT,
                                       batch_first=True)
            for _ in range(LAYERS)])
        self.integration_layers = nn.ModuleList([IntegrationKernel(max_chunks) for _ in range(LAYERS)])
        self.gates = nn.ModuleList([AdaptiveGate() for _ in range(LAYERS)])

    def chunk_states(self, input_ids, attention_mask, chunk_mask):
        x = encode_chunks(self.encoder, input_ids, attention_mask, chunk_mask)
        x = x + self.chunk_position(torch.arange(x.shape[1], device=x.device))
        padding = chunk_mask == 0
        for attn, kernel, gate in zip(self.attention_layers, self.integration_layers, self.gates):
            attn_out = attn(x, src_key_padding_mask=padding)
            if self.additive:
                update = kernel.delta(x, chunk_mask)
                x = attn_out + gate(attn_out, update) * update
            else:
                integ_out = kernel(x, chunk_mask)
                g = gate(attn_out, integ_out)
                x = (1 - g) * attn_out + g * integ_out
        return x
