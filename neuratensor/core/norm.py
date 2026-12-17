"""RMSNorm with identical parameters and numerics on every supported torch version."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class RMSNorm(nn.Module):
    """Root-mean-square layer norm.

    State-dict compatible with ``torch.nn.RMSNorm`` (single ``weight`` tensor).
    Older torch releases fell back to ``nn.LayerNorm``, which has an extra
    ``bias`` and made checkpoints non-portable; this module avoids that.

    ``eps`` is a fixed constant, deliberately *not* ``torch.finfo(x.dtype).eps`` (the
    ``nn.RMSNorm`` default): in bfloat16 that is 7.8e-3, which dwarfs the mean square of
    small-scale activations and made outputs depend heavily on the dtype.

    Args:
        dim: normalized feature size
        eps: numerical floor added to the mean square
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x32 = x.float()
        out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(x.dtype)

    def extra_repr(self) -> str:
        return f"{self.dim}, eps={self.eps}"
