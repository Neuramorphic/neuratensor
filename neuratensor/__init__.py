"""
NeuraTensor — neuromorphic sequence models in pure PyTorch
===========================================================

Hybrid SNN-SSM architecture:
  • Leaky Integrate-and-Fire neurons with surrogate gradients
  • Selective State Space Model (input-dependent B, C, Δ — Mamba-style)
  • HiPPO-inspired A initialization for multi-scale temporal memory
  • Optional sliding-window attention with RoPE and KV cache
  • Exact streaming inference: token-by-token == full forward
  • CPU / CUDA / MPS — no compiled extensions required

Quick start::

    from neuratensor import NeuraTensor

    model = NeuraTensor.from_preset("small")       # 74M params, random init
    logits, states, metrics = model(input_ids)
    print(f"Spike rate: {metrics['spike_rate']:.3f}")

Inference engine::

    from neuratensor import InferenceEngine

    engine = InferenceEngine.from_pretrained("path/to/model")
    result = engine.run(input_ids)
    stats  = engine.benchmark()

Training::

    from neuratensor.training import Trainer, TrainConfig

    model = NeuraTensor.from_preset("nano", vocab_size=256)
    trainer = Trainer(model, TrainConfig(max_steps=1000), train_data="data.txt")
    trainer.train()
    model.save_pretrained("my-model")

© 2024-2026 Neuramorphic, Inc. — Apache 2.0
"""


__version__ = "4.3.0"
__author__ = "Neuramorphic, Inc."
__email__ = "info@neuramorphic.ai"
__license__ = "Apache-2.0"

from neuratensor import telemetry as _telemetry

_telemetry._VERSION = __version__

from neuratensor.backends.detect import detect_backend  # noqa: E402
from neuratensor.config.presets import PRESETS, get_preset, list_presets  # noqa: E402
from neuratensor.core.attention import (  # noqa: E402
    AttentionCache,
    RotaryEmbedding,
    SlidingWindowAttention,
)
from neuratensor.core.fused import BlockState, FusedSNNSSMBlock, FusedSpikeBlock  # noqa: E402
from neuratensor.core.model import ModelConfig, NeuraTensorModel  # noqa: E402
from neuratensor.core.norm import RMSNorm  # noqa: E402
from neuratensor.core.snn import AdaptiveLIFLayer, LIFLayer  # noqa: E402
from neuratensor.core.ssm import SelectiveSSMLayer, SSMLayer  # noqa: E402
from neuratensor.inference.engine import InferenceEngine, InferenceResult  # noqa: E402

# Top-level convenience alias
NeuraTensor = NeuraTensorModel

__all__ = [
    # Model
    "NeuraTensor",
    "NeuraTensorModel",
    "ModelConfig",
    # Layers
    "LIFLayer",
    "AdaptiveLIFLayer",
    "SelectiveSSMLayer",
    "SSMLayer",
    "FusedSpikeBlock",
    "FusedSNNSSMBlock",
    "BlockState",
    "RMSNorm",
    # Attention
    "SlidingWindowAttention",
    "RotaryEmbedding",
    "AttentionCache",
    # Config
    "get_preset",
    "list_presets",
    "PRESETS",
    # Inference
    "InferenceEngine",
    "InferenceResult",
    # Backend
    "detect_backend",
    # Version
    "__version__",
]
