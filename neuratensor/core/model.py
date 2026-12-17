"""
NeuraTensorModel — autoregressive language model built from FusedSpikeBlocks.

Architecture:
    TokenEmbedding(vocab, d_model)
    ──► N × FusedSpikeBlock(d_model, d_state, expand)
    ──► [Optional: SlidingWindowAttention after every attn_every-th block]
    ──► RMSNorm(d_model)
    ──► Linear(d_model, vocab)   [weight-tied to embedding]

Every component carries streaming state (LIF membrane, SSM state, attention
KV cache), so feeding a sequence token by token gives the same logits as one
full forward pass.
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from .attention import AttentionCache, RotaryEmbedding, SlidingWindowAttention, apply_rotary
from .fused import BlockState, FusedSpikeBlock
from .norm import RMSNorm

__all__ = [
    "ModelConfig",
    "NeuraTensorModel",
    "NeuraTensor",
    "SlidingWindowAttention",
    "RotaryEmbedding",
    "AttentionCache",
    "apply_rotary",
]

# Keys written by save_pretrained that are not config fields
_CONFIG_METADATA_KEYS = {"model_type", "neuratensor_version", "architectures"}


@dataclass
class ModelConfig:
    """Full model configuration."""
    vocab_size: int = 32_000
    d_model: int = 512
    n_layers: int = 8
    d_state: int = 16
    expand: int = 2
    beta_init: float = 0.9
    beta_init_high: Optional[float] = None   # if set, initial decays are spread from beta_init to this value
    learn_beta: bool = True
    dropout: float = 0.0
    tie_weights: bool = True
    max_seq_len: int = 2048

    # Surrogate gradient of the spiking neurons (training only; the spikes do not depend on it)
    surrogate: str = "fast_sigmoid"      # "fast_sigmoid" | "rectangular"
    surrogate_slope: float = 10.0        # sharpness of the fast sigmoid
    surrogate_width: float = 2.5         # half-width of the rectangular window

    # Hybrid attention
    attn_every: int = 0
    attn_heads: int = 4
    attn_window: int = 256

    # Metadata
    model_name: str = "custom"

    def __post_init__(self) -> None:
        for name in ("vocab_size", "d_model", "n_layers", "d_state", "expand", "max_seq_len"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"ModelConfig.{name} must be a positive int, got {value!r}")
        if not 0.0 < self.beta_init < 1.0:
            raise ValueError(f"ModelConfig.beta_init must be in (0, 1), got {self.beta_init}")
        if self.beta_init_high is not None and not self.beta_init <= self.beta_init_high < 1.0:
            raise ValueError(
                "ModelConfig.beta_init_high must satisfy beta_init <= beta_init_high < 1, "
                f"got {self.beta_init_high} (beta_init={self.beta_init})"
            )
        if self.surrogate not in ("fast_sigmoid", "rectangular"):
            raise ValueError(
                f"ModelConfig.surrogate must be 'fast_sigmoid' or 'rectangular', got {self.surrogate!r}"
            )
        if self.surrogate_slope <= 0.0 or self.surrogate_width <= 0.0:
            raise ValueError("ModelConfig.surrogate_slope and surrogate_width must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"ModelConfig.dropout must be in [0, 1), got {self.dropout}")
        if self.attn_every > 0:
            if self.d_model % self.attn_heads:
                raise ValueError(
                    f"d_model={self.d_model} must be divisible by attn_heads={self.attn_heads}"
                )
            if (self.d_model // self.attn_heads) % 2:
                raise ValueError("attention head_dim (d_model / attn_heads) must be even for RoPE")
            if self.attn_window < 1:
                raise ValueError(f"attn_window must be >= 1, got {self.attn_window}")

    @property
    def n_attn_layers(self) -> int:
        if self.attn_every <= 0:
            return 0
        return self.n_layers // self.attn_every

    def n_params_estimate(self) -> int:
        """Exact parameter count (tied weights counted once), without building the model."""
        d, n, V = self.d_model, self.d_state, self.vocab_size
        di = d * self.expand

        per_spike_block = (
            d                                  # RMSNorm
            + d * 2 * di                       # in_proj (main + gate)
            + di * d                           # out_proj
            + (di if self.learn_beta else 0)   # LIF beta_logit
            + 2 * di * n                       # SSM B_proj, C_proj
            + di * di + di                     # SSM dt_proj (weight + bias)
            + di * n                           # SSM log_A
            + di                               # SSM D
            + 1                                # out_scale
        )
        per_attn = d + 4 * d * d               # norm + qkv + o_proj

        head = 0 if self.tie_weights else V * d
        return (
            V * d
            + self.n_layers * per_spike_block
            + self.n_attn_layers * per_attn
            + d                                # final RMSNorm
            + head
        )

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        """Build a config, ignoring metadata keys and warning about unknown ones."""
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - names - _CONFIG_METADATA_KEYS
        if unknown:
            warnings.warn(f"Ignoring unknown ModelConfig keys: {sorted(unknown)}", stacklevel=2)
        return cls(**{k: v for k, v in data.items() if k in names})


class NeuraTensorModel(nn.Module):
    """
    NeuraTensor — neuromorphic language model.

    Hybrid architecture: FusedSpikeBlocks (SNN→SSM) with optional
    sliding-window attention after every ``attn_every``-th block.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self._warned_seq_len = False

        self.embedding = nn.Embedding(config.vocab_size, config.d_model)

        self.blocks = nn.ModuleList()
        self.attn_layers = nn.ModuleDict()

        for i in range(config.n_layers):
            self.blocks.append(
                FusedSpikeBlock(
                    d_model=config.d_model,
                    d_state=config.d_state,
                    expand=config.expand,
                    beta_init=config.beta_init,
                    learn_beta=config.learn_beta,
                    dropout=config.dropout,
                    surrogate=config.surrogate,
                    surrogate_slope=config.surrogate_slope,
                    surrogate_width=config.surrogate_width,
                    beta_init_high=config.beta_init_high,
                )
            )
            if config.attn_every > 0 and (i + 1) % config.attn_every == 0:
                self.attn_layers[str(i)] = SlidingWindowAttention(
                    d_model=config.d_model,
                    n_heads=config.attn_heads,
                    window=config.attn_window,
                    max_seq_len=config.max_seq_len,
                )

        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embedding.weight, std=0.02)
        for block in self.blocks:
            nn.init.xavier_uniform_(block.in_proj.weight)
            nn.init.xavier_uniform_(block.out_proj.weight)
        for attn in self.attn_layers.values():
            nn.init.xavier_uniform_(attn.qkv.weight)
            nn.init.xavier_uniform_(attn.o_proj.weight)

    # ------------------------------------------------------------------ #
    #  Construction & persistence                                          #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> "NeuraTensorModel":
        """Randomly initialised model from a named preset, e.g. ``"small"``.

        Keyword overrides replace preset fields: ``from_preset("nano", vocab_size=256)``.
        """
        from neuratensor.config.presets import get_preset
        config = get_preset(name)
        if overrides:
            config = dataclasses.replace(config, **overrides)
        return cls(config)

    def save_pretrained(self, save_directory: Union[str, Path]) -> Path:
        """Write ``config.json`` + ``model.safetensors`` to a directory."""
        from neuratensor.serialization import save_pretrained
        return save_pretrained(self, save_directory)

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: Union[str, Path],
        *,
        map_location: Union[str, torch.device] = "cpu",
        revision: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ) -> "NeuraTensorModel":
        """Load from a local directory, a legacy ``.pt`` checkpoint, or a
        Hugging Face Hub repo id (needs ``pip install 'neuratensor[hub]'``)."""
        from neuratensor.serialization import load_pretrained
        return load_pretrained(
            cls, name_or_path, map_location=map_location, revision=revision, cache_dir=cache_dir,
        )

    # ------------------------------------------------------------------ #
    #  Forward                                                             #
    # ------------------------------------------------------------------ #

    def forward(
        self,
        input_ids: Tensor,
        states: Optional[Sequence[Optional[BlockState]]] = None,
    ) -> Tuple[Tensor, List[BlockState], Dict[str, Any]]:
        """
        Args:
            input_ids: [B, T]  token IDs
            states:    per-block BlockState from a previous call (None = fresh start)

        Returns:
            logits:  [B, T, vocab_size]
            states:  updated list of BlockState
            metrics: ``spike_rate`` (float), ``per_layer_spike_rate`` (list),
                     ``estimated_sparsity_pct`` (float) and ``spike_rate_tensor``
                     (0-dim tensor with gradient, for spike regularisation)
        """
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be [batch, seq], got shape {tuple(input_ids.shape)}")
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids has zero length")
        n_blocks = len(self.blocks)
        if states is None:
            states = [None] * n_blocks
        elif len(states) != n_blocks:
            raise ValueError(f"Expected {n_blocks} states, got {len(states)}")

        seq_len = input_ids.shape[1]
        if seq_len > self.config.max_seq_len and not self._warned_seq_len:
            self._warned_seq_len = True
            warnings.warn(
                f"Sequence length {seq_len} exceeds config.max_seq_len={self.config.max_seq_len}. "
                "The model still runs, but quality beyond the training context is untested.",
                UserWarning,
                stacklevel=2,
            )

        x = self.embedding(input_ids)

        new_states: List[BlockState] = []
        rates: List[Tensor] = []
        for i, (block, state) in enumerate(zip(self.blocks, states)):
            x, new_state, m = block(x, state)
            key = str(i)
            if key in self.attn_layers:
                x, new_state.attn = self.attn_layers[key](
                    x, cache=state.attn if state is not None else None, use_cache=True,
                )
            new_states.append(new_state)
            rates.append(m["spike_rate"])

        logits = self.lm_head(self.norm(x))

        rates_t = torch.stack(rates)
        per_layer = rates_t.detach().float().cpu().tolist()
        mean_rate = sum(per_layer) / len(per_layer)
        metrics: Dict[str, Any] = {
            "spike_rate": mean_rate,
            "per_layer_spike_rate": per_layer,
            "estimated_sparsity_pct": (1.0 - mean_rate) * 100.0,
            "spike_rate_tensor": rates_t.mean(),
        }
        return logits, new_states, metrics

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ------------------------------------------------------------------ #
    #  Generation                                                          #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        stop_tokens: Optional[List[int]] = None,
        states: Optional[Sequence[Optional[BlockState]]] = None,
        pad_token_id: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[Tensor, List[BlockState]]:
        """
        Autoregressive generation with streaming state.

        Args:
            input_ids:          [B, T]  prompt token IDs
            max_new_tokens:     how many tokens to generate
            temperature:        sampling temperature; ``0`` = greedy decoding
            top_k:              keep the k most likely tokens (0 = disabled)
            top_p:              nucleus sampling threshold (1.0 = disabled)
            repetition_penalty: penalise tokens already in the sequence (1.0 = disabled)
            stop_tokens:        a row stops after emitting one of these
            states:             initial streaming states
            pad_token_id:       filler for rows that already stopped
                                (default: the first stop token)
            generator:          torch.Generator for reproducible sampling

        Returns:
            tokens: [B, T + n_generated]
            states: streaming state after consuming every returned token
        """
        chunks = [input_ids]
        final_states: Optional[List[BlockState]] = None
        for token, final_states in self.generate_iter(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_tokens=stop_tokens,
            states=states,
            pad_token_id=pad_token_id,
            generator=generator,
        ):
            chunks.append(token)
        if final_states is None:  # max_new_tokens == 0
            _, final_states, _ = self(input_ids, states)
        return torch.cat(chunks, dim=1), final_states

    @torch.no_grad()
    def generate_iter(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        stop_tokens: Optional[List[int]] = None,
        states: Optional[Sequence[Optional[BlockState]]] = None,
        pad_token_id: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Iterator[Tuple[Tensor, List[BlockState]]]:
        """Like :meth:`generate`, but yields ``(token [B, 1], states)`` as each token is produced."""
        was_training = self.training
        self.eval()
        try:
            device = input_ids.device
            stop = torch.tensor(sorted(set(stop_tokens or [])), dtype=torch.long, device=device)
            if pad_token_id is None and stop.numel():
                pad_token_id = int(stop[0])
            finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=device)
            history = input_ids

            logits, cur_states, _ = self(input_ids, states)
            next_logits = logits[:, -1, :]

            for _ in range(max_new_tokens):
                token = _sample_next_token(
                    next_logits,
                    history if repetition_penalty != 1.0 else None,
                    temperature, top_k, top_p, repetition_penalty, generator,
                )
                if stop.numel():
                    token = torch.where(finished.unsqueeze(1), torch.full_like(token, pad_token_id), token)
                    finished |= torch.isin(token.squeeze(1), stop)
                if repetition_penalty != 1.0:
                    history = torch.cat([history, token], dim=1)

                logits, cur_states, _ = self(token, cur_states)
                next_logits = logits[:, -1, :]
                yield token, cur_states

                if stop.numel() and bool(finished.all()):
                    break
        finally:
            self.train(was_training)

    def info(self) -> str:
        c = self.config
        lines = [
            "=" * 60,
            f"  NeuraTensor — {c.model_name.upper()}",
            "=" * 60,
            f"  Parameters:    {self.count_parameters():>14,}",
            f"  Layers:        {c.n_layers:>14}",
            f"  d_model:       {c.d_model:>14}",
            f"  d_state:       {c.d_state:>14}",
            f"  expand:        {c.expand:>14}",
            f"  vocab:         {c.vocab_size:>14,}",
            f"  max_seq_len:   {c.max_seq_len:>14}",
        ]
        if c.attn_every > 0:
            lines.append(f"  attn_every:    {c.attn_every:>14}")
            lines.append(f"  attn_heads:    {c.attn_heads:>14}")
            lines.append(f"  attn_window:   {c.attn_window:>14}")
            lines.append(f"  attn_layers:   {c.n_attn_layers:>14}")
        lines.append("=" * 60)
        return "\n".join(lines)


def _sample_next_token(
    logits: Tensor,
    history: Optional[Tensor],
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    generator: Optional[torch.Generator],
) -> Tensor:
    """Pick the next token from [B, V] logits. Returns [B, 1]."""
    logits = logits.float().clone()

    if history is not None:
        score = logits.gather(1, history)
        score = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
        logits.scatter_(1, history, score)

    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    if temperature != 1.0:
        logits = logits / temperature

    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        remove = probs.cumsum(dim=-1) - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


# Convenience alias
NeuraTensor = NeuraTensorModel
