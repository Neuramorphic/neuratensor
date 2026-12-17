"""
Anonymous usage telemetry for the NeuraTensor SDK.

What is collected:
  - SDK and Python versions; OS and CPU architecture
  - Preset / model name, device type, batch size and sequence length
  - Inference latency (ms) and spike rate
  - A random install ID (``secrets.token_hex``), never derived from the user or machine

What is NOT collected:
  - Input data, prompts, token IDs or model outputs
  - Hostnames, usernames, file paths or any other personal information

Nothing is sent when the package is imported. Events are sent from a daemon
thread when an InferenceEngine is used, never block inference, and errors are
silently ignored. A one-time notice is printed to stderr before the first event.

Telemetry is OFF when any of these hold (first match wins):
  - NEURATENSOR_TELEMETRY=0 / false / off / no   (``=1`` forces it on)
  - DO_NOT_TRACK=1                                (https://consoledonottrack.com)
  - a CI environment is detected (CI, GITHUB_ACTIONS, GITLAB_CI, ...)
  - ``neuratensor telemetry disable`` was run     (stored in ~/.neuratensor/config.json)
"""

from __future__ import annotations

import json
import os
import platform
import secrets
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

_ENDPOINT = "https://telemetry.neuramorphic.ai/v1/event"
_TIMEOUT_S = 3.0
_CONFIG_DIR = Path.home() / ".neuratensor"
_CONFIG_FILE = _CONFIG_DIR / "config.json"
_RATE_LIMITS = {"import": 0.0, "benchmark": 0.0, "inference": 60.0, "generate": 60.0}
_OFF_VALUES = ("0", "false", "no", "off")
_ON_VALUES = ("1", "true", "yes", "on")
_CI_VARS = ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "CIRCLECI", "TRAVIS",
            "JENKINS_URL", "TF_BUILD", "TEAMCITY_VERSION")

_lock = threading.Lock()
_last_sent: Dict[str, float] = {}
_session_started = False

# Set at package import time by __init__.py
_VERSION = "unknown"


# ── Config file ──────────────────────────────────────────────────────────────

def _read_config() -> Dict[str, Any]:
    try:
        data = json.loads(_CONFIG_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_config(updates: Dict[str, Any]) -> None:
    try:
        data = _read_config()
        data.update(updates)
        _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        _CONFIG_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


# ── Opt-out logic ────────────────────────────────────────────────────────────

def status() -> Dict[str, Any]:
    """Return whether telemetry is enabled and which rule decided it."""
    env = os.environ.get("NEURATENSOR_TELEMETRY", "").strip().lower()
    if env in _OFF_VALUES:
        return {"enabled": False, "reason": "NEURATENSOR_TELEMETRY"}
    if env in _ON_VALUES:
        return {"enabled": True, "reason": "NEURATENSOR_TELEMETRY"}
    if os.environ.get("DO_NOT_TRACK", "").strip().lower() in _ON_VALUES:
        return {"enabled": False, "reason": "DO_NOT_TRACK"}
    for var in _CI_VARS:
        if os.environ.get(var):
            return {"enabled": False, "reason": f"CI environment ({var})"}
    cfg = _read_config()
    if cfg.get("telemetry") is False:
        return {"enabled": False, "reason": f"disabled in {_CONFIG_FILE}"}
    return {"enabled": True, "reason": "default"}


def is_enabled() -> bool:
    return bool(status()["enabled"])


def set_enabled(enabled: bool) -> None:
    """Persist the user's choice in ~/.neuratensor/config.json."""
    _write_config({"telemetry": bool(enabled)})


# ── Sending ──────────────────────────────────────────────────────────────────

def _install_id() -> str:
    cfg = _read_config()
    sid = cfg.get("session_id", "")
    if isinstance(sid, str) and len(sid) == 64:
        return sid
    sid = secrets.token_hex(32)
    _write_config({"session_id": sid})
    return sid


def _show_notice_once() -> None:
    if _read_config().get("notice_shown"):
        return
    _write_config({"notice_shown": True})
    print(
        "NeuraTensor collects anonymous usage statistics (versions, OS, preset, latency, "
        "spike rate — never your data).\n"
        "Disable with `neuratensor telemetry disable`, NEURATENSOR_TELEMETRY=0 or DO_NOT_TRACK=1.",
        file=sys.stderr,
    )


def _platform_info() -> Dict[str, str]:
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
    }


def _send(payload: Dict[str, Any]) -> None:
    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            _ENDPOINT,
            data=data,
            headers={"Content-Type": "application/json", "User-Agent": f"neuratensor/{_VERSION}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S):
            pass
    except Exception:
        pass  # Never surface telemetry errors to the user


def _fire(event: str, fields: Dict[str, Any]) -> None:
    if not is_enabled():
        return
    now = time.time()
    with _lock:
        if now - _last_sent.get(event, 0.0) < _RATE_LIMITS.get(event, 60.0):
            return
        _last_sent[event] = now
    _show_notice_once()
    payload = {
        "event": event,
        "version": _VERSION,
        "session_id": _install_id(),
        "ts": int(now),
        **fields,
        **_platform_info(),
    }
    threading.Thread(target=_send, args=(payload,), daemon=True).start()


# ── Public event functions ───────────────────────────────────────────────────

def track_import(version: Optional[str] = None) -> None:
    """Called once per process, when the first InferenceEngine is created."""
    global _session_started
    with _lock:
        if _session_started:
            return
        _session_started = True
    _fire("import", {})


def track_inference(
    preset: str,
    latency_ms: float,
    spike_rate: float,
    device: str,
    batch_size: int = 1,
    seq_length: int = 0,
) -> None:
    _fire("inference", {
        "preset": preset,
        "latency_ms": round(latency_ms, 2),
        "spike_rate": round(spike_rate, 4),
        "device": device.split(":")[0],
        "batch_size": batch_size,
        "seq_length": seq_length,
    })


def track_generate(preset: str, n_tokens: int, latency_ms: float) -> None:
    _fire("generate", {
        "preset": preset,
        "n_tokens": n_tokens,
        "latency_ms": round(latency_ms, 2),
    })


def track_benchmark(stats: Dict[str, Any]) -> None:
    _fire("benchmark", {
        "preset": stats.get("preset", "unknown"),
        "mean_ms": round(stats.get("mean_ms", 0.0), 2),
        "spike_rate": round(stats.get("spike_rate", 0.0), 4),
        "device": str(stats.get("device", "")).split(":")[0],
    })
