"""Telemetry opt-out rules, FastAPI server and CLI."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from neuratensor import telemetry

ENV_KEYS = ("NEURATENSOR_TELEMETRY", "DO_NOT_TRACK") + telemetry._CI_VARS


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(telemetry, "_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(telemetry, "_CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(telemetry, "_last_sent", {})
    monkeypatch.setattr(telemetry, "_session_started", False)
    return monkeypatch


class TestTelemetry:
    def test_default_on(self, clean_env):
        assert telemetry.is_enabled()

    @pytest.mark.parametrize("var,val", [("NEURATENSOR_TELEMETRY", "0"), ("NEURATENSOR_TELEMETRY", "off"),
                                         ("DO_NOT_TRACK", "1"), ("CI", "true"), ("GITHUB_ACTIONS", "true")])
    def test_opt_outs(self, clean_env, var, val):
        clean_env.setenv(var, val)
        assert not telemetry.is_enabled()

    def test_explicit_on_beats_ci_and_dnt(self, clean_env):
        clean_env.setenv("CI", "1")
        clean_env.setenv("NEURATENSOR_TELEMETRY", "1")
        assert telemetry.is_enabled()

    def test_config_file_disable_persists(self, clean_env):
        telemetry.set_enabled(False)
        assert not telemetry.is_enabled()
        telemetry.set_enabled(True)
        assert telemetry.is_enabled()

    def test_import_sends_nothing(self):
        code = ("import urllib.request as u, sys\n"
                "u.urlopen = lambda *a, **k: sys.exit('NETWORK CALL AT IMPORT')\n"
                "import threading; threading.Thread.start = lambda s: sys.exit('THREAD AT IMPORT')\n"
                "import neuratensor\n")
        env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                           cwd=os.path.dirname(os.path.dirname(__file__)))
        assert r.returncode == 0, r.stderr

    def test_payload_has_no_user_data(self, clean_env):
        sent = []
        clean_env.setattr(telemetry, "_send", sent.append)
        clean_env.setattr(telemetry.threading, "Thread",
                          lambda target, args, daemon: type("T", (), {"start": lambda s: target(*args)})())
        telemetry.track_inference("pico", 12.3456, 0.1234567, "cuda:0", 2, 64)
        (p,) = sent
        assert p["device"] == "cuda" and p["latency_ms"] == 12.35
        assert set(p) == {"event", "version", "session_id", "ts", "preset", "latency_ms", "spike_rate",
                          "device", "batch_size", "seq_length", "python", "os", "arch"}
        assert len(p["session_id"]) == 64

    def test_rate_limit(self, clean_env):
        sent = []
        clean_env.setattr(telemetry, "_send", sent.append)
        clean_env.setattr(telemetry.threading, "Thread",
                          lambda target, args, daemon: type("T", (), {"start": lambda s: target(*args)})())
        for _ in range(5):
            telemetry.track_inference("pico", 1.0, 0.1, "cpu")
        assert len(sent) == 1


# ── Server ───────────────────────────────────────────────────────────────── #

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def client(monkeypatch, tmp_path):
    from neuratensor import ModelConfig, NeuraTensorModel
    from neuratensor.inference import server

    NeuraTensorModel(ModelConfig(vocab_size=100, d_model=32, n_layers=2, d_state=4, max_seq_len=64)) \
        .save_pretrained(tmp_path / "m")
    monkeypatch.setenv("NEURATENSOR_CHECKPOINT", str(tmp_path / "m"))
    monkeypatch.setenv("NEURATENSOR_TELEMETRY", "0")
    monkeypatch.delenv("NEURATENSOR_API_KEY", raising=False)
    with TestClient(server.app) as c:
        yield c


class TestServer:
    def test_health_and_info(self, client):
        import neuratensor
        assert client.get("/health").json()["version"] == neuratensor.__version__
        assert client.get("/info").json()["vocab_size"] == 100

    def test_infer_and_generate(self, client):
        r = client.post("/infer", json={"input_ids": [[1, 2, 3, 4]]})
        assert r.status_code == 200 and r.json()["logits_shape"] == [1, 4, 100]
        r = client.post("/generate", json={"input_ids": [[1, 2]], "max_new_tokens": 5, "temperature": 0})
        assert r.status_code == 200 and r.json()["n_new_tokens"] == 5
        a = client.post("/generate", json={"input_ids": [[1, 2]], "max_new_tokens": 5, "seed": 3}).json()
        b = client.post("/generate", json={"input_ids": [[1, 2]], "max_new_tokens": 5, "seed": 3}).json()
        assert a["generated_ids"] == b["generated_ids"]

    @pytest.mark.parametrize("bad", [[], [[]], [[1, 2], [3]], [[-1]], [[100]]])
    def test_bad_input_is_422_not_500(self, client, bad):
        assert client.post("/infer", json={"input_ids": bad}).status_code == 422

    def test_api_key(self, client, monkeypatch):
        monkeypatch.setenv("NEURATENSOR_API_KEY", "s3cret")
        body = {"input_ids": [[1, 2]]}
        assert client.post("/infer", json=body).status_code == 401
        assert client.post("/infer", json=body, headers={"Authorization": "Bearer nope"}).status_code == 401
        assert client.post("/infer", json=body, headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert client.get("/health").status_code == 200

    def test_metrics_counts_requests(self, client):
        client.post("/infer", json={"input_ids": [[1, 2]]})
        assert "neuratensor_requests_total" in client.get("/metrics").text


# ── CLI ──────────────────────────────────────────────────────────────────── #

def _cli(*args, env=None):
    e = {**os.environ, "NEURATENSOR_TELEMETRY": "0", **(env or {})}
    return subprocess.run([sys.executable, "-m", "neuratensor.cli", *args], env=e, capture_output=True,
                          text=True, cwd=os.path.dirname(os.path.dirname(__file__)))


class TestCLI:
    def test_presets_does_not_build_models(self):
        r = _cli("presets")
        assert r.returncode == 0 and "1,3" in r.stdout  # ~1.35B large preset row

    def test_telemetry_status(self):
        r = _cli("telemetry")
        assert r.returncode == 0 and "DISABLED" in r.stdout

    def test_benchmark_pico(self):
        r = _cli("benchmark", "pico", "--iters", "3", "--warmup", "1")
        assert r.returncode == 0 and "Latency p99" in r.stdout

    def test_serve_defaults_to_localhost(self):
        import inspect

        from neuratensor import cli
        assert '"--host", default="127.0.0.1"' in inspect.getsource(cli.main)
