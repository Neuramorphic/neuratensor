"""
Saving and loading models.

Format written by :func:`save_pretrained` (one directory)::

    config.json         ModelConfig fields + metadata
    model.safetensors   weights (tied lm_head stored once)

:func:`load_pretrained` also accepts legacy ``.pt`` checkpoints written by
``InferenceEngine.save`` / ``Trainer.save_checkpoint``, and Hugging Face Hub
repo ids when ``huggingface_hub`` is installed. Nothing is ever unpickled
with ``weights_only=False``.
"""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Type, Union

import torch
from torch import Tensor

if TYPE_CHECKING:
    from neuratensor.core.model import NeuraTensorModel

CONFIG_NAME = "config.json"
SAFE_WEIGHTS_NAME = "model.safetensors"
TORCH_WEIGHTS_NAME = "pytorch_model.bin"

PathLike = Union[str, Path]


def save_pretrained(model: "NeuraTensorModel", save_directory: PathLike) -> Path:
    from safetensors.torch import save_file

    from neuratensor import __version__

    state = model.state_dict()
    if any("lora_" in k for k in state):
        raise ValueError(
            "Model still has LoRA adapters. Call neuratensor.training.merge_lora(model) "
            "before save_pretrained()."
        )

    out = Path(save_directory)
    out.mkdir(parents=True, exist_ok=True)

    config = {
        "model_type": "neuratensor",
        "architectures": ["NeuraTensorModel"],
        "neuratensor_version": __version__,
        **model.config.to_dict(),
    }
    (out / CONFIG_NAME).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    tensors = {k: v.detach().cpu().contiguous() for k, v in state.items()}
    if model.config.tie_weights:
        tensors.pop("lm_head.weight", None)
    save_file(tensors, str(out / SAFE_WEIGHTS_NAME), metadata={"format": "pt"})
    return out


def load_pretrained(
    cls: Type["NeuraTensorModel"],
    name_or_path: PathLike,
    *,
    map_location: Union[str, torch.device] = "cpu",
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> "NeuraTensorModel":
    from neuratensor.core.model import ModelConfig

    path = _resolve(name_or_path, revision=revision, cache_dir=cache_dir)

    if path.is_file():
        ckpt = safe_torch_load(path, map_location=map_location)
        config = ckpt.get("config")
        if config is None:
            raise ValueError(f"{path} has no 'config' entry; cannot rebuild the model")
        if isinstance(config, dict):
            config = ModelConfig.from_dict(config)
        model = cls(config)
        load_state_dict_compat(model, ckpt["model"])
        return model

    config_file = path / CONFIG_NAME
    if not config_file.exists():
        raise FileNotFoundError(f"No {CONFIG_NAME} in {path}")
    model = cls(ModelConfig.from_dict(json.loads(config_file.read_text(encoding="utf-8"))))

    if (path / SAFE_WEIGHTS_NAME).exists():
        from safetensors.torch import load_file
        state = load_file(str(path / SAFE_WEIGHTS_NAME), device=str(map_location))
    elif (path / TORCH_WEIGHTS_NAME).exists():
        state = safe_torch_load(path / TORCH_WEIGHTS_NAME, map_location=map_location)
    else:
        raise FileNotFoundError(f"No {SAFE_WEIGHTS_NAME} or {TORCH_WEIGHTS_NAME} in {path}")

    load_state_dict_compat(model, state)
    return model


def load_state_dict_compat(model: "NeuraTensorModel", state: Dict[str, Tensor]) -> None:
    """Strict load that tolerates a tied ``lm_head.weight`` being absent and
    drops LayerNorm biases left by checkpoints made on torch < 2.4."""
    state = dict(state)
    own = model.state_dict()
    legacy_bias = [k for k in state if k.endswith("norm.bias") and k not in own]
    for k in legacy_bias:
        del state[k]
    if legacy_bias:
        warnings.warn(
            "Checkpoint was created with the LayerNorm fallback of older torch versions; "
            "its norm biases were dropped and outputs may differ slightly.",
            stacklevel=3,
        )

    missing, unexpected = model.load_state_dict(state, strict=False)
    if model.config.tie_weights:
        missing = [k for k in missing if k != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint does not match the model config. Missing: {missing}. Unexpected: {unexpected}."
        )


def safe_torch_load(path: PathLike, map_location: Union[str, torch.device] = "cpu") -> Any:
    """``torch.load(weights_only=True)`` that also accepts this package's config dataclasses."""
    from neuratensor.core.model import ModelConfig
    from neuratensor.training.trainer import TrainConfig

    allowed = [ModelConfig, TrainConfig]
    ser = torch.serialization
    try:
        if hasattr(ser, "safe_globals"):
            with ser.safe_globals(allowed):
                return torch.load(path, map_location=map_location, weights_only=True)
        if hasattr(ser, "add_safe_globals"):
            ser.add_safe_globals(allowed)
        return torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError as exc:
        raise RuntimeError(
            f"{path} contains objects that cannot be loaded safely. Old checkpoints that "
            "pickle ModelConfig need torch >= 2.4. If you fully trust the file, load it "
            "yourself with torch.load(path, weights_only=False)."
        ) from exc


def _resolve(name_or_path: PathLike, revision: Optional[str], cache_dir: Optional[str]) -> Path:
    path = Path(name_or_path).expanduser()
    if path.exists():
        return path

    name = str(name_or_path)
    if name.count("/") != 1 or name.startswith((".", "/", "~")):
        raise FileNotFoundError(f"No such file or directory: '{name}'")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise FileNotFoundError(
            f"'{name}' is not a local path. To download it from the Hugging Face Hub "
            "run: pip install 'neuratensor[hub]'"
        ) from exc
    local = snapshot_download(
        repo_id=name,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=[CONFIG_NAME, SAFE_WEIGHTS_NAME, TORCH_WEIGHTS_NAME, "*.md"],
    )
    return Path(local)
