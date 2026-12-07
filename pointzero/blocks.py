"""Pre-norm transformer blocks with self-attention and cross-attention.

The formulation follows the standard Vision Transformer block as implemented in
timm and DINOv2 (Apache-2.0): pre-LayerNorm, residual attention, residual MLP
with a 4x GELU hidden layer. Parameter names are fixed by the released weights.
"""

import torch.nn.functional as F
from torch import nn


class Mlp(nn.Module):
    """Two-layer feed-forward network with a 4x GELU hidden dimension."""

    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, tokens):
        return self.fc2(F.gelu(self.fc1(tokens)))


class Attention(nn.Module):
    """Multi-head self-attention from a single fused query/key/value projection."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens):
        batch, count, dim = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, count, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(query, key, value, scale=self.scale)
        return self.proj(attended.transpose(1, 2).reshape(batch, count, dim))


class CrossAttention(nn.Module):
    """Multi-head attention with queries from tokens and keys/values from memory."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.projq = nn.Linear(dim, dim, bias=False)
        self.projk = nn.Linear(dim, dim, bias=False)
        self.projv = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim)

    def heads(self, projected, batch):
        return projected.reshape(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, tokens, memory, mask=None):
        batch, count, dim = tokens.shape
        query = self.heads(self.projq(tokens), batch)
        key = self.heads(self.projk(memory), batch)
        value = self.heads(self.projv(memory), batch)
        # The released weights expect an additive 0/1 bias, not a Boolean padding
        # mask. Changing this convention changes predictions and needs new weights.
        bias = None if mask is None else mask[:, None, None, :].to(query.dtype)
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=bias, scale=self.scale
        )
        return self.proj(attended.transpose(1, 2).reshape(batch, count, dim))


class DecoderBlock(nn.Module):
    """Self-attention, then cross-attention into memory, then the feed-forward network."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.cross_attn = CrossAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim)
        self.norm_y = nn.LayerNorm(dim)

    def forward(self, tokens, memory, mask=None):
        tokens = tokens + self.attn(self.norm1(tokens))
        tokens = tokens + self.cross_attn(self.norm2(tokens), self.norm_y(memory), mask)
        return tokens + self.mlp(self.norm3(tokens))
