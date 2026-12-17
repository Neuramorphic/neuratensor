"""
FusedSpikeBlock — the core building block of NeuraTensor.

Data flow:
    x ──► RMSNorm ──► Linear(2×) ──► [main, gate]
                                       │      │
                                       ▼      │
                                  LIF neurons │
                                  (binary spikes)
                                       │      │
                                       ▼      │
                              Selective SSM   │
                       (B, C, Δ from spikes)  │
                                       │      │
                                       ▼      ▼
                              ssm_out × SiLU(gate)
                                       │
                                       ▼
                              Linear ──► × out_scale ──► + residual
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .norm import RMSNorm
from .snn import LIFLayer
from .ssm import SelectiveSSMLayer

if TYPE_CHECKING:
    from .attention import AttentionCache


@dataclass
class BlockState:
    """Streaming state carried between forward calls.

    membrane:  [B, d_inner]            LIF membrane potential
    ssm_state: [B, d_inner, d_state]   SSM hidden state
    attn:      KV cache of the attention layer that follows this block, if any
    """
    membrane: Optional[Tensor] = None
    ssm_state: Optional[Tensor] = None
    attn: Optional["AttentionCache"] = None

    def detach(self) -> "BlockState":
        """Cut the autograd graph (truncated BPTT across streaming calls)."""
        return BlockState(
            membrane=None if self.membrane is None else self.membrane.detach(),
            ssm_state=None if self.ssm_state is None else self.ssm_state.detach(),
            attn=None if self.attn is None else self.attn.detach(),
        )


class FusedSpikeBlock(nn.Module):
    """
    Fused Spiking Neural Network → Selective State Space Model residual block.

    Args:
        d_model:       block input / output dimension
        d_state:       SSM state size
        expand:        expansion factor for inner dimension
        beta_init:     initial LIF membrane decay
        learn_beta:    make β learnable
        dropout:       spike dropout (training only)
        surrogate:     surrogate gradient of the neurons, "fast_sigmoid" or "rectangular"
        surrogate_slope: sharpness of the fast-sigmoid surrogate
        surrogate_width: half-width of the rectangular surrogate
        beta_init_high: if set, initial decays are spread from beta_init to this value
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        expand: int = 2,
        beta_init: float = 0.9,
        learn_beta: bool = True,
        dropout: float = 0.0,
        surrogate: str = "fast_sigmoid",
        surrogate_slope: float = 10.0,
        surrogate_width: float = 2.5,
        beta_init_high: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand

        self.norm = RMSNorm(d_model)

        # Two-way projection: main branch (into the LIF neurons) and gate
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        self.snn = LIFLayer(
            size=self.d_inner,
            beta_init=beta_init,
            learn_beta=learn_beta,
            dropout=dropout,
            surrogate=surrogate,
            surrogate_slope=surrogate_slope,
            surrogate_width=surrogate_width,
            beta_init_high=beta_init_high,
        )

        self.ssm = SelectiveSSMLayer(
            d_model=self.d_inner,
            d_state=d_state,
        )

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Learnable output scale — small init for stable residual streams
        self.out_scale = nn.Parameter(torch.ones(1) * 0.1)

    def forward(
        self,
        x: Tensor,
        state: Optional[BlockState] = None,
    ) -> Tuple[Tensor, BlockState, Dict[str, Tensor]]:
        """
        Args:
            x:     [B, T, d_model]
            state: BlockState for streaming (None = start fresh)

        Returns:
            out:     [B, T, d_model]
            state:   updated BlockState (``attn`` is filled in by the model)
            metrics: ``spike_rate`` (0-dim tensor, differentiable through the
                     surrogate gradient) and ``mean_beta`` (0-dim, detached)
        """
        residual = x

        h, gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)

        spikes, membrane = self.snn(h, state.membrane if state else None)
        ssm_out, ssm_state = self.ssm(spikes, state.ssm_state if state else None)

        out = self.out_proj(ssm_out * F.silu(gate))
        out = out * self.out_scale + residual

        metrics = {
            "spike_rate": spikes.float().mean(),
            "mean_beta": self.snn.beta.detach().float().mean(),
        }
        return out, BlockState(membrane=membrane, ssm_state=ssm_state), metrics

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, d_inner={self.d_inner}, d_state={self.ssm.d_state}"


# Backward-compat alias
FusedSNNSSMBlock = FusedSpikeBlock
