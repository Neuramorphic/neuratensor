"""
Selective State Space Model — input-dependent B, C, Δ with HiPPO initialization.

The recurrence (time-varying, diagonal A):
    h_t = Ā_t · h_{t-1} + B̄_t · u_t       (state update)
    y_t =  C_t · h_t    +  D   · u_t       (readout)

A is diagonal and parameterized as A = -exp(log_A) for guaranteed stability.
ZOH discretization converts continuous (A, B) → discrete (Ā, B̄):
    Ā = exp(Δ·A)
    B̄ = (Ā − I) / A · B

Scan
----
The sequence is processed in chunks. Inside a chunk the linear recurrence is
solved with a log-depth parallel prefix scan (Hillis–Steele) over the affine
maps h ↦ a·h + b; chunks are chained sequentially through the carried state.
Every quantity involved is a product of decays in (0, 1] or a sum, so the scan
is exact and numerically stable for any Δ — unlike cumulative-product tricks
that divide by vanishing decays.

Only one chunk of [B, chunk, d_model, d_state] tensors exists at a time, so
inference memory no longer grows with T·d_model·d_state. During training each
chunk is wrapped in activation checkpointing: only the chunk inputs and the
carried state are kept, and backward recomputes the chunk's internals.

Works on CPU, CUDA, and MPS. No compiled extensions required.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as _checkpoint


def _hippo_init_log_A(d_model: int, d_state: int) -> Tensor:
    """HiPPO-inspired diagonal initialization: eigenvalue n = -(n+1).

    Each state dimension captures a different temporal scale.
    Stored as log(|A|) so that A = -exp(log_A) stays negative.
    """
    A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_model, 1)
    return A.log()


def _inverse_softplus(x: Tensor) -> Tensor:
    """softplus⁻¹(x) = log(exp(x) − 1), computed stably for small x."""
    return x + torch.log(-torch.expm1(-x))


# ── Scan kernels ─────────────────────────────────────────────────────────────

def _scan_chunk(
    u: Tensor,
    dt: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    h0: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Exact selective scan over one chunk.

    Args:
        u:  [B, c, d]   input
        dt: [B, c, d]   timescales Δ (positive)
        A:  [d, n]      continuous-time diagonal A (negative)
        B:  [B, c, n]   input projection
        C:  [B, c, n]   output projection
        h0: [B, d, n]   state entering the chunk

    Returns:
        y:  [B, c, d]   C·h (without the D skip term)
        h:  [B, d, n]   state leaving the chunk
    """
    c = u.shape[1]
    dA = dt.unsqueeze(-1) * A                                   # [B, c, d, n]
    a = torch.exp(dA)
    b = torch.expm1(dA) / A * (B.unsqueeze(2) * u.unsqueeze(-1))  # ZOH B̄·u

    inplace = not torch.is_grad_enabled()
    if inplace:
        b[:, 0].addcmul_(a[:, 0], h0)
    else:
        b = torch.cat([b[:, :1] + a[:, :1] * h0.unsqueeze(1), b[:, 1:]], dim=1)

    # Hillis–Steele inclusive scan of affine maps (a, b): after the loop,
    # b[:, t] is the state h_t.
    off = 1
    while off < c:
        if inplace:
            b[:, off:] += a[:, off:] * b[:, :-off]
            if 2 * off < c:
                a[:, off:] = a[:, off:] * a[:, :-off]
        else:
            b = torch.cat([b[:, :off], torch.addcmul(b[:, off:], a[:, off:], b[:, :-off])], dim=1)
            if 2 * off < c:
                a = torch.cat([a[:, :off], a[:, off:] * a[:, :-off]], dim=1)
        off *= 2

    y = torch.einsum("bcdn,bcn->bcd", b, C)
    return y, b[:, -1]


def selective_scan(
    u: Tensor,
    dt: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor,
    state: Optional[Tensor] = None,
    chunk_size: int = 32,
    use_checkpoint: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Chunked selective scan. All math in float32.

    Args:
        u:     [B, T, d]
        dt:    [B, T, d]
        A:     [d, n]
        B, C:  [B, T, n]
        D:     [d]
        state: [B, d, n] or None
        chunk_size:     timesteps per chunk
        use_checkpoint: recompute chunks in backward instead of storing them

    Returns:
        y:     [B, T, d] float32
        state: [B, d, n] float32
    """
    u, dt, A, B, C, D = (t.float() for t in (u, dt, A, B, C, D))
    Bsz, T, d = u.shape
    if state is None:
        state = u.new_zeros(Bsz, d, A.shape[1])
    else:
        state = state.float()

    ckpt = use_checkpoint and torch.is_grad_enabled() and any(
        t.requires_grad for t in (u, dt, A, B, C, state)
    )

    ys = []
    for s in range(0, T, chunk_size):
        e = min(s + chunk_size, T)
        args = (u[:, s:e], dt[:, s:e], A, B[:, s:e], C[:, s:e], state)
        if ckpt:
            y, state = _checkpoint(_scan_chunk, *args, use_reentrant=False)
        else:
            y, state = _scan_chunk(*args)
        ys.append(y)

    y = ys[0] if len(ys) == 1 else torch.cat(ys, dim=1)
    return y + u * D, state


def selective_scan_reference(
    u: Tensor,
    dt: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor,
    state: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Plain O(T) loop with the same signature as :func:`selective_scan`.

    Slow; kept as a correctness oracle for tests.
    """
    u, dt, A, B, C, D = (t.float() for t in (u, dt, A, B, C, D))
    Bsz, T, d = u.shape
    h = u.new_zeros(Bsz, d, A.shape[1]) if state is None else state.float()
    ys = []
    for t in range(T):
        dA = dt[:, t].unsqueeze(-1) * A
        h = torch.exp(dA) * h + torch.expm1(dA) / A * B[:, t].unsqueeze(1) * u[:, t].unsqueeze(-1)
        ys.append((h * C[:, t].unsqueeze(1)).sum(-1))
    return torch.stack(ys, dim=1) + u * D, h


# ── Layer ────────────────────────────────────────────────────────────────────

class SelectiveSSMLayer(nn.Module):
    """
    Selective diagonal State Space Model with input-dependent parameters.

    B, C, and Δ are linear projections of the input — the model learns to
    select what information enters and leaves the recurrent state based on
    the current token.

    Args:
        d_model:        feature dimension (number of independent SSM channels)
        d_state:        SSM state size per channel
        dt_min:         minimum timescale Δ at initialization
        dt_max:         maximum timescale Δ at initialization
        bidirectional:  run a second scan in reverse (disables streaming)
        chunk_size:     timesteps per scan chunk
        use_checkpoint: activation checkpointing of scan chunks during training
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        bidirectional: bool = False,
        chunk_size: int = 32,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        if not 0.0 < dt_min <= dt_max:
            raise ValueError(f"Need 0 < dt_min <= dt_max, got {dt_min}, {dt_max}")
        self.d_model = d_model
        self.d_state = d_state
        self.bidirectional = bidirectional
        self.chunk_size = chunk_size
        self.use_checkpoint = use_checkpoint

        # A: diagonal, HiPPO-initialized, parameterized as -exp(log_A)
        self.log_A = nn.Parameter(_hippo_init_log_A(d_model, d_state))

        # D: learnable skip connection
        self.D = nn.Parameter(torch.ones(d_model))

        # Selective projections: B, C, Δ are functions of the input
        self.B_proj = nn.Linear(d_model, d_state, bias=False)
        self.C_proj = nn.Linear(d_model, d_state, bias=False)

        # dt_proj bias initialized so that softplus(bias) is log-uniform in [dt_min, dt_max]
        self.dt_proj = nn.Linear(d_model, d_model, bias=True)
        with torch.no_grad():
            dt_init = torch.exp(
                torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            )
            self.dt_proj.bias.copy_(_inverse_softplus(dt_init))

        if bidirectional:
            self.B_proj_rev = nn.Linear(d_model, d_state, bias=False)
            self.C_proj_rev = nn.Linear(d_model, d_state, bias=False)

    @property
    def A(self) -> Tensor:
        """Continuous-time diagonal A in float32, strictly negative."""
        return -torch.exp(self.log_A.float()).clamp_min(1e-12)

    def _scan(self, u, dt, B, C, state):
        return selective_scan(
            u, dt, self.A, B, C, self.D, state,
            chunk_size=self.chunk_size,
            use_checkpoint=self.use_checkpoint,
        )

    def forward(
        self,
        x: Tensor,
        state: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            x:     [B, T, d_model]
            state: [B, d_model, d_state] or None

        Returns:
            y:     [B, T, d_model]          same dtype as x
            state: [B, d_model, d_state]    float32
        """
        B = self.B_proj(x)
        C = self.C_proj(x)
        dt = F.softplus(self.dt_proj(x).float())

        y, state = self._scan(x, dt, B, C, state)

        if self.bidirectional:
            B_rev = self.B_proj_rev(x)
            C_rev = self.C_proj_rev(x)
            y_bwd, _ = self._scan(x.flip(1), dt.flip(1), B_rev.flip(1), C_rev.flip(1), None)
            y = y + y_bwd.flip(1)

        return y.to(x.dtype), state

    def extra_repr(self) -> str:
        return (f"d_model={self.d_model}, d_state={self.d_state}, "
                f"selective=True, bidirectional={self.bidirectional}, "
                f"chunk_size={self.chunk_size}")


# Backward-compat alias
SSMLayer = SelectiveSSMLayer
