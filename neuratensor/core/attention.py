"""
Sliding-window attention with rotary position embeddings and a KV cache.

Each query attends to itself and the previous ``window - 1`` positions.
The cache keeps exactly those keys/values plus the absolute position, so
token-by-token streaming produces the same outputs as one full forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .norm import RMSNorm


@dataclass
class AttentionCache:
    """Streaming state of one attention layer.

    k, v: [B, n_heads, L, head_dim] keys/values of the last L ≤ window-1 tokens
    pos:  number of tokens processed so far (RoPE offset of the next token)
    """
    k: Tensor
    v: Tensor
    pos: int

    def detach(self) -> "AttentionCache":
        return AttentionCache(self.k.detach(), self.v.detach(), self.pos)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)."""

    def __init__(self, dim: int, max_seq_len: int = 8192, base: float = 10000.0) -> None:
        super().__init__()
        if dim % 2:
            raise ValueError(f"RoPE dimension must be even, got {dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self.dim = dim
        self.base = base

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        # Recomputed in float32 from scratch: module.to(bfloat16) would otherwise
        # have rounded inv_freq and the cached tables.
        inv_freq = 1.0 / (self.base ** (
            torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim
        ))
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        emb = torch.outer(t, inv_freq).repeat(1, 2)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()

    def forward(self, x: Tensor, offset: int = 0) -> Tuple[Tensor, Tensor]:
        """Returns (cos, sin) for positions [offset, offset + T), in x's dtype."""
        end = offset + x.shape[-2]
        cached = self.cos_cached
        if end > cached.shape[0] or cached.device != x.device or cached.dtype != torch.float32:
            self._build_cache(max(end, 2 * cached.shape[0], 256), x.device)
        return (
            self.cos_cached[offset:end].to(x.dtype),
            self.sin_cached[offset:end].to(x.dtype),
        )


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply RoPE to x: [B, n_heads, T, head_dim]."""
    return x * cos + _rotate_half(x) * sin


class SlidingWindowAttention(nn.Module):
    """Pre-norm multi-head causal attention over a sliding window, with residual.

    Used every ``attn_every`` layers for long-range retrieval that a pure SSM
    struggles with. The window bounds cost at O(T·W) and the cache at W tokens.
    """

    def __init__(self, d_model: int, n_heads: int = 4, window: int = 256, max_seq_len: int = 8192) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window

        self.norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=min(max_seq_len, 8192))

    def forward(
        self,
        x: Tensor,
        cache: Optional[AttentionCache] = None,
        use_cache: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, AttentionCache]]:
        """
        Args:
            x:         [B, T, d_model]
            cache:     state from a previous call (streaming)
            use_cache: also return the updated cache

        Returns:
            out  [B, T, d_model], plus the new AttentionCache if use_cache
        """
        B, T, _ = x.shape
        residual = x
        h = self.norm(x)

        q, k, v = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B, H, T, hd]

        pos = cache.pos if cache is not None else 0
        cos, sin = self.rope(q, offset=pos)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)

        if cache is not None and cache.k.shape[2] > 0:
            k_all = torch.cat([cache.k.to(k.dtype), k], dim=2)
            v_all = torch.cat([cache.v.to(v.dtype), v], dim=2)
        else:
            k_all, v_all = k, v

        n_past = k_all.shape[2] - T
        if n_past == 0 and T <= self.window:
            attn = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
        else:
            q_idx = torch.arange(T, device=x.device).unsqueeze(1) + n_past
            k_idx = torch.arange(k_all.shape[2], device=x.device).unsqueeze(0)
            dist = q_idx - k_idx
            mask = (dist >= 0) & (dist < self.window)
            attn = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)

        out = self.o_proj(attn.transpose(1, 2).reshape(B, T, self.d_model)) + residual

        if not use_cache:
            return out
        keep = self.window - 1
        start = max(k_all.shape[2] - keep, 0)
        new_cache = AttentionCache(k=k_all[:, :, start:], v=v_all[:, :, start:], pos=pos + T)
        return out, new_cache

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, n_heads={self.n_heads}, window={self.window}"
