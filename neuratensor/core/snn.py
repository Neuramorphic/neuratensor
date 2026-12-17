"""
Spiking neuron layers.

LIFLayer:         Leaky Integrate-and-Fire neurons with a learnable per-neuron decay.
AdaptiveLIFLayer: LIF with learnable per-neuron thresholds.

The membrane recurrence with soft reset is inherently sequential: a spike at
step t changes the membrane at every later step, so the scan loops over time.
The loop body is a handful of element-wise ops and always runs in float32,
whatever the input dtype. Under ``torch.no_grad()`` an in-place fast path is
used that skips autograd bookkeeping entirely.

Gradients flow through the non-differentiable spike via a fast-sigmoid
surrogate (SuperSpike, Zenke & Ganguli 2018).
"""

from __future__ import annotations

import math
import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

# ── Surrogate gradient ───────────────────────────────────────────────────────

class SurrogateGradient(torch.autograd.Function):
    """
    Fast-sigmoid surrogate gradient for spike backpropagation.

    Forward:  S(V) = 1 if V >= threshold else 0   (Heaviside)
    Backward: dS/dV ≈ k / (1 + k·|V - threshold|)²
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        membrane: Tensor,
        threshold: Tensor,
        slope: float,
    ) -> Tensor:
        ctx.save_for_backward(membrane, threshold)
        ctx.slope = slope
        return (membrane >= threshold).to(membrane.dtype)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: Tensor,
    ) -> Tuple[Tensor, Optional[Tensor], None]:
        membrane, threshold = ctx.saved_tensors
        k = ctx.slope
        sg = k / (1.0 + k * (membrane - threshold).abs()) ** 2
        grad_membrane = grad_output * sg
        grad_threshold = None
        if ctx.needs_input_grad[1]:
            grad_threshold = -grad_membrane
            # Reduce broadcast dimensions back to the threshold's shape
            while grad_threshold.dim() > threshold.dim():
                grad_threshold = grad_threshold.sum(0)
        return grad_membrane, grad_threshold, None


def spike_function(membrane: Tensor, threshold: Tensor, slope: float = 10.0) -> Tensor:
    """Apply spike function with surrogate gradient."""
    return SurrogateGradient.apply(membrane, threshold, slope)


# ── LIF scan ─────────────────────────────────────────────────────────────────

def lif_scan(
    x: Tensor,
    membrane: Tensor,
    beta: Tensor,
    threshold: Tensor,
    slope: float = 10.0,
) -> Tuple[Tensor, Tensor]:
    """
    Run LIF dynamics over a sequence::

        V(t)  = β · V(t-1) + I(t)          # integrate
        S(t)  = Heaviside(V(t) - θ)         # spike
        V(t) -= θ · S(t)                    # soft reset (not differentiated)

    Args:
        x:         [B, T, N] input currents
        membrane:  [B, N]    initial membrane potential
        beta:      [N]       decay constants in (0, 1)
        threshold: [N]       spike thresholds
        slope:     surrogate gradient sharpness

    Returns:
        spikes:   [B, T, N] binary spike train (float32)
        membrane: [B, N]    final membrane potential (float32)
    """
    x = x.float()
    membrane = membrane.float()
    beta = beta.float()
    threshold = threshold.float()
    T = x.shape[1]

    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad or membrane.requires_grad
        or beta.requires_grad or threshold.requires_grad
    )

    if not needs_grad:
        spikes = torch.empty_like(x)
        mem = membrane.clone()
        for t in range(T):
            mem.mul_(beta).add_(x[:, t])
            spk = (mem >= threshold).to(mem.dtype)
            mem.sub_(spk * threshold)
            spikes[:, t] = spk
        return spikes, mem

    out = []
    mem = membrane
    for t in range(T):
        mem = beta * mem + x[:, t]
        spk = spike_function(mem, threshold, slope)
        mem = mem - threshold * spk.detach()
        out.append(spk)
    return torch.stack(out, dim=1), mem


def _warn_chunked() -> None:
    warnings.warn(
        "use_chunked is deprecated and ignored: the chunked LIF scan gave no speedup "
        "over the sequential scan. It will be removed in a future release.",
        DeprecationWarning,
        stacklevel=3,
    )


# ── LIFLayer ─────────────────────────────────────────────────────────────────

class LIFLayer(nn.Module):
    """
    Leaky Integrate-and-Fire layer.

    β  (membrane decay) is learnable per neuron, parameterised in logit space.
    θ  (threshold) is fixed at init (use AdaptiveLIFLayer for learnable θ).

    Parameters
    ----------
    size            : number of neurons
    beta_init       : initial membrane decay (0 < β < 1)
    threshold       : spike threshold
    learn_beta      : make β a learnable parameter
    surrogate_slope : sharpness of surrogate gradient
    dropout         : spike dropout probability (training regularisation)
    use_chunked     : deprecated, ignored
    chunk_size      : deprecated, ignored
    multi_threshold : if True, neurons get thresholds drawn from
                      {θ, 1.5θ, 2θ} for richer spike patterns
    """

    def __init__(
        self,
        size: int,
        beta_init: float = 0.9,
        threshold: float = 1.0,
        learn_beta: bool = True,
        surrogate_slope: float = 10.0,
        dropout: float = 0.0,
        use_chunked: bool = False,
        chunk_size: int = 64,
        multi_threshold: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 < beta_init < 1.0:
            raise ValueError(f"beta_init must be in (0, 1), got {beta_init}")
        if use_chunked:
            _warn_chunked()
        self.size = size
        self.surrogate_slope = surrogate_slope

        # β in logit space so sigmoid keeps it in (0, 1)
        beta_logit = math.log(beta_init / (1.0 - beta_init))
        if learn_beta:
            self.beta_logit = nn.Parameter(torch.full((size,), beta_logit))
        else:
            self.register_buffer("beta_logit", torch.full((size,), beta_logit))

        # θ — per-neuron threshold (not learnable here; see AdaptiveLIFLayer)
        if multi_threshold:
            scales = torch.ones(size)
            third = size // 3
            scales[third: 2 * third] = 1.5
            scales[2 * third:] = 2.0
            self.register_buffer("threshold", threshold * scales)
        else:
            self.register_buffer("threshold", torch.full((size,), threshold))

        self.drop = nn.Dropout(dropout) if dropout > 0.0 else None

    @property
    def beta(self) -> Tensor:
        return torch.sigmoid(self.beta_logit)

    def forward(
        self,
        x: Tensor,
        membrane: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Parameters
        ----------
        x        : [B, T, size]  input currents
        membrane : [B, size]     initial membrane potential (zeros if None)

        Returns
        -------
        spikes   : [B, T, size]  binary spike train, same dtype as x
        membrane : [B, size]     final membrane potential, float32 (for streaming)
        """
        return _lif_forward(self, x, membrane, self.beta, self.threshold)

    def extra_repr(self) -> str:
        beta_mean = torch.sigmoid(self.beta_logit).mean().item()
        theta_mean = self.threshold.mean().item()
        multi = self.threshold.unique().numel() > 1
        return f"size={self.size}, β≈{beta_mean:.3f}, θ≈{theta_mean:.2f}, multi_θ={multi}"


# ── AdaptiveLIFLayer ─────────────────────────────────────────────────────────

class AdaptiveLIFLayer(nn.Module):
    """
    LIF with **learnable per-neuron thresholds**.

    Threshold is parameterised as ``θ = softplus(θ_raw)`` to stay positive.
    The gradient through the spike function flows to both V *and* θ,
    letting the network learn which neurons should be sensitive (low θ)
    vs. selective (high θ).

    API-compatible with LIFLayer.
    """

    def __init__(
        self,
        size: int,
        beta_init: float = 0.9,
        threshold_init: float = 1.0,
        learn_beta: bool = True,
        surrogate_slope: float = 10.0,
        dropout: float = 0.0,
        use_chunked: bool = False,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        if not 0.0 < beta_init < 1.0:
            raise ValueError(f"beta_init must be in (0, 1), got {beta_init}")
        if use_chunked:
            _warn_chunked()
        self.size = size
        self.surrogate_slope = surrogate_slope

        beta_logit = math.log(beta_init / (1.0 - beta_init))
        if learn_beta:
            self.beta_logit = nn.Parameter(torch.full((size,), beta_logit))
        else:
            self.register_buffer("beta_logit", torch.full((size,), beta_logit))

        # θ — learnable, parameterised via inverse-softplus so softplus(raw) = init
        raw_init = math.log(math.expm1(threshold_init))
        self.threshold_raw = nn.Parameter(torch.full((size,), raw_init))

        self.drop = nn.Dropout(dropout) if dropout > 0.0 else None

    @property
    def beta(self) -> Tensor:
        return torch.sigmoid(self.beta_logit)

    @property
    def threshold(self) -> Tensor:
        return nn.functional.softplus(self.threshold_raw)

    def forward(
        self,
        x: Tensor,
        membrane: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        return _lif_forward(self, x, membrane, self.beta, self.threshold)


def _lif_forward(
    layer: nn.Module,
    x: Tensor,
    membrane: Optional[Tensor],
    beta: Tensor,
    threshold: Tensor,
) -> Tuple[Tensor, Tensor]:
    B, T, sz = x.shape
    if sz != layer.size:
        raise ValueError(f"Expected last dim {layer.size}, got {sz}")

    if membrane is None:
        membrane = torch.zeros(B, sz, device=x.device, dtype=torch.float32)
    else:
        membrane = membrane.to(device=x.device)

    spikes, membrane = lif_scan(x, membrane, beta, threshold, layer.surrogate_slope)
    spikes = spikes.to(x.dtype)

    if layer.drop is not None and layer.training:
        spikes = layer.drop(spikes)

    return spikes, membrane
