"""
Inference engine for NeuraTensorModel.

Features:
  • Auto device placement (CUDA > MPS > CPU) and dtype selection
  • torch.compile (opt-in)
  • Streaming state — carried between ``run`` calls until ``reset_state``
  • Token streaming with ``stream``
  • Latency benchmarking with warmup
  • Loading from save_pretrained directories, legacy .pt files or the HF Hub
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

import torch
from torch import Tensor

from neuratensor import telemetry as _telemetry
from neuratensor.config.presets import get_preset
from neuratensor.core.fused import BlockState
from neuratensor.core.model import NeuraTensorModel


@dataclass
class InferenceResult:
    """Single inference output."""
    logits: Tensor
    states: List[Optional[BlockState]]
    latency_ms: float
    metrics: Dict[str, Any]
    device: str


class InferenceEngine:
    """
    Wraps NeuraTensorModel with device management, precision, and compilation.

    Example::

        engine = InferenceEngine.from_preset("small")
        result = engine.run(input_ids)
        print(f"Latency: {result.latency_ms:.2f} ms")
        print(f"Spike rate: {result.metrics['spike_rate']:.3f}")
    """

    def __init__(
        self,
        model: NeuraTensorModel,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        compile_model: bool = False,
    ) -> None:
        self.device = device or _best_device()
        self.dtype = dtype or _best_dtype(self.device)

        model = model.to(device=self.device, dtype=self.dtype)
        model.eval()
        self._model = model
        self._states: List[Optional[BlockState]] = [None] * len(model.blocks)

        self.model = torch.compile(model) if compile_model and hasattr(torch, "compile") else model
        _telemetry.track_import()

    @property
    def config(self):
        return self._model.config

    # ------------------------------------------------------------------ #
    #  Factory methods                                                     #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_preset(
        cls,
        name: str,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        compile_model: bool = False,
    ) -> "InferenceEngine":
        """Randomly initialised model from a preset — for benchmarking and as a training starting point."""
        return cls(NeuraTensorModel(get_preset(name)), device=device, dtype=dtype, compile_model=compile_model)

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        compile_model: bool = False,
    ) -> "InferenceEngine":
        """Load a ``.pt`` checkpoint (``InferenceEngine.save`` / ``Trainer``) or a pretrained directory."""
        model = NeuraTensorModel.from_pretrained(path)
        return cls(model, device=device, dtype=dtype, compile_model=compile_model)

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str,
        cache_dir: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        revision: Optional[str] = None,
        compile_model: bool = False,
    ) -> "InferenceEngine":
        """Load from a ``save_pretrained`` directory, a ``.pt`` file, or a Hugging Face
        Hub repo id such as ``"org/model"`` (needs ``pip install 'neuratensor[hub]'``)."""
        model = NeuraTensorModel.from_pretrained(name_or_path, revision=revision, cache_dir=cache_dir)
        return cls(model, device=device, dtype=dtype, compile_model=compile_model)

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def run(
        self,
        input_ids: Tensor,
        reset_state: bool = False,
    ) -> InferenceResult:
        """Forward pass that continues from the engine's streaming state."""
        if reset_state:
            self.reset_state()

        ids = input_ids.to(self.device)
        t0 = _timer(self.device)
        logits, new_states, metrics = self.model(ids, self._states)
        latency_ms = _elapsed_ms(t0, self.device)
        self._states = new_states

        _telemetry.track_inference(
            preset=self.config.model_name,
            latency_ms=latency_ms,
            spike_rate=metrics["spike_rate"],
            device=self.device,
            batch_size=int(ids.shape[0]),
            seq_length=int(ids.shape[1]),
        )
        metrics = {k: v for k, v in metrics.items() if k != "spike_rate_tensor"}
        return InferenceResult(
            logits=logits,
            states=new_states,
            latency_ms=latency_ms,
            metrics=metrics,
            device=self.device,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        stop_tokens: Optional[List[int]] = None,
        reset_state: bool = True,
        seed: Optional[int] = None,
    ) -> Tensor:
        """Generate tokens autoregressively. Returns [B, T + n_generated].

        ``temperature=0`` gives greedy decoding; ``seed`` makes sampling reproducible.
        """
        if reset_state:
            self.reset_state()
        ids = input_ids.to(self.device)
        t0 = time.perf_counter()
        generated, self._states = self._model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_tokens=stop_tokens,
            states=self._states,
            generator=self._generator(seed),
        )
        _telemetry.track_generate(
            preset=self.config.model_name,
            n_tokens=int(generated.shape[1] - ids.shape[1]),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return generated

    @torch.no_grad()
    def stream(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        stop_tokens: Optional[List[int]] = None,
        reset_state: bool = True,
        seed: Optional[int] = None,
    ) -> Iterator[Tensor]:
        """Yield each new token ([B, 1]) as soon as it is sampled."""
        if reset_state:
            self.reset_state()
        for token, states in self._model.generate_iter(
            input_ids.to(self.device),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_tokens=stop_tokens,
            states=self._states,
            generator=self._generator(seed),
        ):
            self._states = states
            yield token

    def _generator(self, seed: Optional[int]) -> Optional[torch.Generator]:
        if seed is None:
            return None
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)
        return gen

    # ------------------------------------------------------------------ #
    #  Benchmarking                                                        #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def benchmark(
        self,
        batch_size: int = 1,
        seq_length: int = 64,
        n_iter: int = 50,
        n_warmup: int = 10,
    ) -> Dict[str, Any]:
        """Latency of a full forward pass over random tokens (state reset each time)."""
        if n_iter < 1:
            raise ValueError("n_iter must be >= 1")
        vocab = self.config.vocab_size
        ids = torch.randint(0, vocab, (batch_size, seq_length), device=self.device)

        for _ in range(n_warmup):
            self.run(ids, reset_state=True)

        latencies = []
        spike_rates = []
        for _ in range(n_iter):
            result = self.run(ids, reset_state=True)
            latencies.append(result.latency_ms)
            spike_rates.append(result.metrics["spike_rate"])
        self.reset_state()

        ordered = sorted(latencies)
        mean_ms = statistics.mean(latencies)
        stats = {
            "mean_ms": mean_ms,
            "std_ms": statistics.stdev(latencies) if n_iter > 1 else 0.0,
            "min_ms": ordered[0],
            "p50_ms": ordered[(n_iter - 1) // 2],
            "p99_ms": ordered[min(n_iter - 1, math.ceil(0.99 * n_iter) - 1)],
            "throughput_seq_per_s": batch_size * 1000.0 / mean_ms,
            "throughput_tok_per_s": batch_size * seq_length * 1000.0 / mean_ms,
            "spike_rate": statistics.mean(spike_rates),
            "sparsity_pct": (1.0 - statistics.mean(spike_rates)) * 100,
            "batch_size": batch_size,
            "seq_length": seq_length,
            "device": self.device,
            "dtype": str(self.dtype),
            "n_params": self._model.count_parameters(),
            "preset": self.config.model_name,
        }
        _telemetry.track_benchmark(stats)
        return stats

    # ------------------------------------------------------------------ #
    #  State management                                                    #
    # ------------------------------------------------------------------ #

    def reset_state(self) -> None:
        self._states = [None] * len(self._model.blocks)

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #

    def save(self, path: str) -> None:
        """Single-file ``.pt`` checkpoint, loadable with ``weights_only=True``."""
        from neuratensor import __version__
        torch.save({
            "config": self.config.to_dict(),
            "model": self._model.state_dict(),
            "version": __version__,
        }, path)

    def save_pretrained(self, save_directory: Union[str, Path]) -> Path:
        return self._model.save_pretrained(save_directory)

    def print_info(self) -> None:
        print(self._model.info())
        print(f"  Device:  {self.device}")
        print(f"  Dtype:   {self.dtype}")
        print(f"  Compiled:{self.model is not self._model}")
        print()


# ──────────────────────────────────────────────────────────────────────── #
#  Helpers                                                                  #
# ──────────────────────────────────────────────────────────────────────── #

def _best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _best_dtype(device: str) -> torch.dtype:
    if device.startswith("cuda"):
        index = torch.device(device).index or 0
        props = torch.cuda.get_device_properties(index)
        return torch.bfloat16 if props.major >= 8 else torch.float16
    if device.startswith("mps"):
        return torch.bfloat16
    return torch.float32


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        torch.mps.synchronize()


def _timer(device: str) -> float:
    _sync(device)
    return time.perf_counter()


def _elapsed_ms(t0: float, device: str) -> float:
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0
