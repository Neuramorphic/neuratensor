"""
Spiking neuron layers.

LIFLayer:         Leaky Integrate-and-Fire neurons with a learnable per-neuron decay.
AdaptiveLIFLayer: LIF with learnable per-neuron thresholds.

The membrane recurrence with soft reset is inherently sequential: a spike at
step t changes the membrane at every later step, so the scan loops over time.
The loop body is a handful of element-wise ops and always runs in float32,
whatever the input dtype. Under ``torch.no_grad()`` an in-place fast path is
used that skips autograd bookkeeping entirely.

Gradients flow through the non-differentiable spike via a surrogate derivative.
Two are available; they change the backward pass only, the spikes are the same:

  "fast_sigmoid"  k / (1 + k·|V - θ|)²          (SuperSpike, Zenke & Ganguli 2018)
  "rectangular"   1 / (2w) for |V - θ| < w, else 0   (Wu et al. 2018)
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


class RectangularSurrogate(torch.autograd.Function):
    """
    Rectangular surrogate gradient for spike backpropagation.

    Forward:  S(V) = 1 if V >= threshold else 0   (Heaviside, same as SurrogateGradient)
    Backward: dS/dV ≈ 1 / (2w) if |V - threshold| < w else 0

    ``w`` is the half-width of the window, in the units of the membrane potential.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        membrane: Tensor,
        threshold: Tensor,
        width: float,
    ) -> Tensor:
        ctx.save_for_backward(membrane, threshold)
        ctx.width = width
        return (membrane >= threshold).to(membrane.dtype)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: Tensor,
    ) -> Tuple[Tensor, Optional[Tensor], None]:
        membrane, threshold = ctx.saved_tensors
        w = ctx.width
        inside = ((membrane - threshold).abs() < w).to(grad_output.dtype)
        grad_membrane = grad_output * inside / (2.0 * w)
        grad_threshold = None
        if ctx.needs_input_grad[1]:
            grad_threshold = -grad_membrane
            while grad_threshold.dim() > threshold.dim():
                grad_threshold = grad_threshold.sum(0)
        return grad_membrane, grad_threshold, None


SURROGATES = ("fast_sigmoid", "rectangular")


def spike_function(
    membrane: Tensor,
    threshold: Tensor,
    slope: float = 10.0,
    surrogate: str = "fast_sigmoid",
    width: float = 2.5,
) -> Tensor:
    """Apply spike function with surrogate gradient."""
    if surrogate == "rectangular":
        return RectangularSurrogate.apply(membrane, threshold, width)
    return SurrogateGradient.apply(membrane, threshold, slope)


# ── LIF scan ─────────────────────────────────────────────────────────────────

def lif_scan(
    x: Tensor,
    membrane: Tensor,
    beta: Tensor,
    threshold: Tensor,
    slope: float = 10.0,
    surrogate: str = "fast_sigmoid",
    width: float = 2.5,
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
        slope:     sharpness of the fast-sigmoid surrogate
        surrogate: "fast_sigmoid" or "rectangular" (backward pass only)
        width:     half-width of the rectangular surrogate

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
        spk = spike_function(mem, threshold, slope, surrogate, width)
        mem = mem - threshold * spk.detach()
        out.append(spk)
    return torch.stack(out, dim=1), mem


def _initial_decay_logits(beta_init: float, size: int, beta_init_high: Optional[float] = None) -> Tensor:
    """
    Initial membrane decays of a layer in logit space, shape [size].

    With ``beta_init_high`` unset every neuron starts at ``beta_init``. With it set, the
    decays are spread evenly from ``beta_init`` to ``beta_init_high`` across the neurons,
    so that a layer starts with a range of membrane time constants.
    """
    if not 0.0 < beta_init < 1.0:
        raise ValueError(f"beta_init must be in (0, 1), got {beta_init}")
    if beta_init_high is None:
        return torch.full((size,), math.log(beta_init / (1.0 - beta_init)))
    if not beta_init <= beta_init_high < 1.0:
        raise ValueError(
            f"beta_init_high must satisfy beta_init <= beta_init_high < 1, got {beta_init_high} (beta_init={beta_init})"
        )
    beta = torch.linspace(float(beta_init), float(beta_init_high), size, dtype=torch.float64)
    return torch.log(beta / (1.0 - beta)).float()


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
    surrogate_slope : sharpness of the fast-sigmoid surrogate gradient
    surrogate       : "fast_sigmoid" (default) or "rectangular"
    surrogate_width : half-width of the rectangular surrogate
    beta_init_high  : if set, the initial decays are spread evenly from beta_init
                      to beta_init_high across the neurons of the layer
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
        surrogate: str = "fast_sigmoid",
        surrogate_width: float = 2.5,
        beta_init_high: Optional[float] = None,
        multi_threshold: bool = False,
    ) -> None:
        super().__init__()
        beta_logit = _initial_decay_logits(beta_init, size, beta_init_high)
        if use_chunked:
            _warn_chunked()
        if surrogate not in SURROGATES:
            raise ValueError(f"surrogate must be one of {SURROGATES}, got {surrogate!r}")
        if surrogate_width <= 0.0:
            raise ValueError(f"surrogate_width must be positive, got {surrogate_width}")
        self.size = size
        self.surrogate_slope = surrogate_slope
        self.surrogate = surrogate
        self.surrogate_width = surrogate_width

        # β in logit space so sigmoid keeps it in (0, 1)
        if learn_beta:
            self.beta_logit = nn.Parameter(beta_logit)
        else:
            self.register_buffer("beta_logit", beta_logit)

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
        surrogate: str = "fast_sigmoid",
        surrogate_width: float = 2.5,
        beta_init_high: Optional[float] = None,
    ) -> None:
        super().__init__()
        beta_logit = _initial_decay_logits(beta_init, size, beta_init_high)
        if use_chunked:
            _warn_chunked()
        if surrogate not in SURROGATES:
            raise ValueError(f"surrogate must be one of {SURROGATES}, got {surrogate!r}")
        if surrogate_width <= 0.0:
            raise ValueError(f"surrogate_width must be positive, got {surrogate_width}")
        self.size = size
        self.surrogate_slope = surrogate_slope
        self.surrogate = surrogate
        self.surrogate_width = surrogate_width

        if learn_beta:
            self.beta_logit = nn.Parameter(beta_logit)
        else:
            self.register_buffer("beta_logit", beta_logit)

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

    spikes, membrane = lif_scan(
        x, membrane, beta, threshold, layer.surrogate_slope,
        getattr(layer, "surrogate", "fast_sigmoid"), getattr(layer, "surrogate_width", 2.5),
    )
    spikes = spikes.to(x.dtype)

    if layer.drop is not None and layer.training:
        spikes = layer.drop(spikes)

    return spikes, membrane
