"""Regression tests for the correctness bugs found in the v4.0.4 review.

Each test pins down a documented behaviour that used to be silently wrong.
"""

from __future__ import annotations

import json
import math
import os

import pytest
import torch
import torch.nn.functional as F

os.environ.setdefault("NEURATENSOR_TELEMETRY", "0")

from neuratensor import (  # noqa: E402
    AdaptiveLIFLayer,
    InferenceEngine,
    LIFLayer,
    ModelConfig,
    NeuraTensorModel,
    SelectiveSSMLayer,
    SlidingWindowAttention,
    get_preset,
)
from neuratensor.core.snn import lif_scan  # noqa: E402
from neuratensor.core.ssm import selective_scan, selective_scan_reference  # noqa: E402

CONFIGS = {
    "pure": dict(attn_every=0),
    "hybrid": dict(attn_every=2, attn_heads=2, attn_window=8),
}


def tiny(**kw) -> NeuraTensorModel:
    cfg = dict(vocab_size=100, d_model=32, n_layers=4, d_state=4, max_seq_len=64)
    cfg.update(kw)
    torch.manual_seed(0)
    return NeuraTensorModel(ModelConfig(**cfg)).eval()


# ── SSM ──────────────────────────────────────────────────────────────────── #

class TestSSM:
    @pytest.mark.parametrize("T,chunk,dt_max", [(1, 32, 0.1), (33, 32, 0.1), (200, 16, 5.0), (64, 7, 1.0)])
    def test_scan_matches_reference(self, T, chunk, dt_max):
        torch.manual_seed(1)
        B, d, n = 2, 6, 8
        u = torch.randn(B, T, d)
        dt = torch.rand(B, T, d) * dt_max + 1e-3
        A = -torch.arange(1, n + 1).float().repeat(d, 1)
        Bm, C = torch.randn(B, T, n), torch.randn(B, T, n)
        D, h0 = torch.ones(d), torch.randn(B, d, n)
        y1, s1 = selective_scan(u, dt, A, Bm, C, D, h0, chunk_size=chunk)
        y2, s2 = selective_scan_reference(u, dt, A, Bm, C, D, h0)
        torch.testing.assert_close(y1, y2, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s1, s2, atol=1e-5, rtol=1e-5)

    def test_dt_init_in_documented_range(self):
        ssm = SelectiveSSMLayer(256, 8, dt_min=0.001, dt_max=0.1)
        dt = F.softplus(ssm.dt_proj.bias)
        assert dt.min() >= 0.001 * 0.999 and dt.max() <= 0.1 * 1.001
        assert dt.std() > 0, "timescales must be spread across channels"

    def test_checkpointed_grads_match_plain(self):
        torch.manual_seed(2)
        ref = SelectiveSSMLayer(16, 4, use_checkpoint=False)
        ckpt = SelectiveSSMLayer(16, 4, use_checkpoint=True)
        ckpt.load_state_dict(ref.state_dict())
        x = torch.randn(2, 70, 16)
        for m in (ref, ckpt):
            m(x)[0].square().sum().backward()
        for (n1, p1), (_, p2) in zip(ref.named_parameters(), ckpt.named_parameters()):
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-4, rtol=1e-4, msg=n1)

    def test_bf16_input_stays_finite(self):
        ssm = SelectiveSSMLayer(16, 4).to(torch.bfloat16)
        y, state = ssm(torch.randn(1, 100, 16, dtype=torch.bfloat16))
        assert y.dtype == torch.bfloat16 and torch.isfinite(y).all() and state.dtype == torch.float32


# ── LIF ──────────────────────────────────────────────────────────────────── #

class TestLIF:
    def test_nograd_path_matches_grad_path(self):
        torch.manual_seed(3)
        x = torch.randn(2, 50, 8) * 1.5
        beta, th = torch.full((8,), 0.9), torch.ones(8)
        s_ng, m_ng = lif_scan(x, torch.zeros(2, 8), beta, th)
        with torch.enable_grad():
            s_g, m_g = lif_scan(x.clone().requires_grad_(), torch.zeros(2, 8), beta, th)
        assert torch.equal(s_ng, s_g)
        torch.testing.assert_close(m_ng, m_g)

    def test_known_dynamics(self):
        # constant input 0.6, beta=0.5, theta=1: V = .6, .9, 1.05(spike->.05), .625, .9125, 1.056(spike)
        lif = LIFLayer(1, beta_init=0.5, learn_beta=False)
        spikes, _ = lif(torch.full((1, 6, 1), 0.6))
        assert spikes.flatten().tolist() == [0, 0, 1, 0, 0, 1]

    def test_threshold_gradient_shape_and_flow(self):
        lif = AdaptiveLIFLayer(8)
        lif(torch.randn(3, 10, 8, requires_grad=True))[0].sum().backward()
        assert lif.threshold_raw.grad.shape == (8,)
        assert lif.threshold_raw.grad.abs().sum() > 0

    def test_membrane_stays_float32_and_streams(self):
        lif = LIFLayer(8)
        x = torch.randn(1, 20, 8)
        full, _ = lif(x)
        a, m = lif(x[:, :9])
        b, _ = lif(x[:, 9:], m)
        assert torch.equal(full, torch.cat([a, b], 1)) and m.dtype == torch.float32

    def test_chunked_flag_is_deprecated_not_broken(self):
        with pytest.warns(DeprecationWarning):
            lif = LIFLayer(4, use_chunked=True)
        assert lif(torch.randn(1, 200, 4))[0].shape == (1, 200, 4)


# ── Streaming / generation ───────────────────────────────────────────────── #

class TestStreaming:
    @pytest.mark.parametrize("name", CONFIGS)
    def test_token_by_token_equals_full_forward(self, name):
        m = tiny(**CONFIGS[name])
        ids = torch.randint(0, 100, (2, 40))
        with torch.no_grad():
            full, _, _ = m(ids)
            st, outs = None, []
            for t in range(ids.shape[1]):
                lo, st, _ = m(ids[:, t:t + 1], st)
                outs.append(lo)
        torch.testing.assert_close(full, torch.cat(outs, 1), atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("name", CONFIGS)
    def test_split_prefill_equals_full_forward(self, name):
        m = tiny(**CONFIGS[name])
        ids = torch.randint(0, 100, (1, 33))
        with torch.no_grad():
            full, _, _ = m(ids)
            _, st, _ = m(ids[:, :20])
            tail, _, _ = m(ids[:, 20:], st)
        torch.testing.assert_close(full[:, 20:], tail, atol=1e-4, rtol=1e-4)

    def test_attention_cache_is_bounded_by_window(self):
        m = tiny(**CONFIGS["hybrid"])
        st = None
        with torch.no_grad():
            for _ in range(30):
                _, st, _ = m(torch.randint(0, 100, (1, 1)), st)
        caches = [s.attn for s in st if s.attn is not None]
        assert caches and all(c.k.shape[2] <= 7 and c.pos == 30 for c in caches)

    def test_generate_matches_manual_greedy(self):
        m = tiny(**CONFIGS["hybrid"])
        prompt = torch.randint(0, 100, (1, 5))
        out, _ = m.generate(prompt, max_new_tokens=12, temperature=0)
        seq = prompt
        with torch.no_grad():
            for _ in range(12):
                seq = torch.cat([seq, m(seq)[0][:, -1].argmax(-1, keepdim=True)], 1)
        assert torch.equal(out, seq)

    def test_generate_is_seed_reproducible(self):
        m = tiny()
        p = torch.randint(0, 100, (2, 4))

        def g():
            return m.generate(p, 10, generator=torch.Generator().manual_seed(7))[0]

        assert torch.equal(g(), g())

    def test_stop_tokens_are_per_row_and_padded(self):
        m = tiny()
        p = torch.randint(0, 100, (3, 4))
        greedy, _ = m.generate(p, max_new_tokens=6, temperature=0)
        stop = int(greedy[0, 4])  # first token row 0 would emit
        out, _ = m.generate(p, max_new_tokens=6, temperature=0, stop_tokens=[stop])
        assert (out[0, 5:] == stop).all(), "finished row must be padded"
        assert out.shape[1] <= 4 + 6

    def test_generate_restores_training_mode(self):
        m = tiny()
        m.train()
        m.generate(torch.randint(0, 100, (1, 3)), 2)
        assert m.training

    def test_repetition_penalty_changes_greedy_output(self):
        m = tiny()
        p = torch.randint(0, 100, (1, 6))
        a, _ = m.generate(p, 20, temperature=0)
        b, _ = m.generate(p, 20, temperature=0, repetition_penalty=3.0)
        assert not torch.equal(a, b)

    def test_does_not_truncate_long_inputs(self):
        m = tiny(max_seq_len=16)
        with pytest.warns(UserWarning, match="max_seq_len"):
            logits, _, _ = m(torch.randint(0, 100, (1, 40)))
        assert logits.shape[1] == 40


# ── Training-related ─────────────────────────────────────────────────────── #

class TestTraining:
    def test_spike_rate_tensor_has_gradient(self):
        m = tiny()
        m.train()
        _, _, metrics = m(torch.randint(0, 100, (2, 12)))
        metrics["spike_rate_tensor"].backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.blocks[0].in_proj.parameters())

    def test_spike_regularization_lowers_spike_rate(self, tmp_path):
        from neuratensor.training import TextDataset, TrainConfig, Trainer
        data = tmp_path / "d.txt"
        data.write_text("the quick brown fox jumps over the lazy dog\n" * 200)

        def final_rate(reg):
            torch.manual_seed(0)
            m = NeuraTensorModel(ModelConfig(vocab_size=256, d_model=32, n_layers=2, d_state=4, max_seq_len=32))
            cfg = TrainConfig(max_steps=40, batch_size=4, max_seq_len=32, learning_rate=3e-3, warmup_steps=2,
                              log_every=1000, save_every=0, eval_every=0, spike_regularization=reg,
                              output_dir=str(tmp_path / f"o{reg}"), mixed_precision=False)
            Trainer(m, cfg, TextDataset(str(data), 32)).train()
            m.eval().cpu()
            # measure on training-distribution inputs: firing on never-seen bytes is unconstrained
            ds = TextDataset(str(data), 32)
            ids = torch.stack([ds[i]["input_ids"] for i in range(8)])
            return m(ids)[2]["spike_rate"]

        assert final_rate(0.5) < 0.8 * final_rate(0.0)

    def test_learns_long_range_copy_task(self):
        """v4.0.4 stayed at chance on this task (loss 2.59 vs ln16 = 2.77 after 250 steps);
        the fixed SSM carries memory (1.83). Threshold sits between the two."""
        torch.manual_seed(0)
        V, lag = 16, 8
        m = NeuraTensorModel(ModelConfig(vocab_size=V, d_model=64, n_layers=2, d_state=16, max_seq_len=64))
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        for _ in range(250):
            x = torch.randint(0, V, (32, 40))
            logits, _, _ = m(x)
            loss = F.cross_entropy(logits[:, lag:].reshape(-1, V), x[:, :-lag].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert loss.item() < 0.75 * math.log(V), f"stuck near chance: {loss.item():.3f}"

    def test_checkpoint_resume_roundtrip(self, tmp_path):
        from neuratensor.training import TrainConfig, Trainer
        data = tmp_path / "d.txt"
        data.write_text("abcdefgh " * 500)
        def mk():
            m = NeuraTensorModel(ModelConfig(vocab_size=256, d_model=16, n_layers=1, d_state=4, max_seq_len=16))
            cfg = TrainConfig(max_steps=4, batch_size=2, max_seq_len=16, warmup_steps=1, log_every=100,
                              save_every=2, eval_every=0, output_dir=str(tmp_path / "ck"), mixed_precision=False)
            return Trainer(m, cfg, str(data))
        t = mk()
        t.train()
        t2 = mk()
        t2.load_checkpoint(str(tmp_path / "ck" / "step_2.pt"))
        assert t2.global_step == 2


# ── Engine / config / serialization ──────────────────────────────────────── #

class TestSerialization:
    def test_pretrained_roundtrip_is_exact(self, tmp_path):
        m = tiny(**CONFIGS["hybrid"])
        m.save_pretrained(tmp_path / "m")
        assert (tmp_path / "m" / "model.safetensors").exists()
        cfg = json.loads((tmp_path / "m" / "config.json").read_text())
        assert cfg["model_type"] == "neuratensor" and cfg["d_model"] == 32
        loaded = NeuraTensorModel.from_pretrained(tmp_path / "m").eval()
        ids = torch.randint(0, 100, (1, 10))
        assert torch.equal(m(ids)[0], loaded(ids)[0])
        assert loaded.lm_head.weight.data_ptr() == loaded.embedding.weight.data_ptr()

    def test_engine_pt_checkpoint_loads_with_weights_only(self, tmp_path):
        eng = InferenceEngine(tiny(), device="cpu", dtype=torch.float32)
        eng.save(str(tmp_path / "x.pt"))
        loaded = InferenceEngine.from_checkpoint(str(tmp_path / "x.pt"), device="cpu", dtype=torch.float32)
        ids = torch.randint(0, 100, (1, 6))
        assert torch.equal(eng.run(ids).logits, loaded.run(ids).logits)

    def test_malicious_pickle_is_rejected(self, tmp_path):

        class Evil:
            def __reduce__(self):
                return (os.system, ("echo pwned > " + str(tmp_path / "pwned"),))

        path = tmp_path / "evil.pt"
        torch.save({"config": Evil(), "model": {}}, str(path))
        with pytest.raises(Exception):
            InferenceEngine.from_checkpoint(str(path))
        assert not (tmp_path / "pwned").exists()

    def test_missing_path_is_a_clear_error(self):
        with pytest.raises(FileNotFoundError):
            NeuraTensorModel.from_pretrained("/definitely/not/here")

    def test_save_pretrained_refuses_unmerged_lora(self, tmp_path):
        from neuratensor.training import LoRAConfig, apply_lora, merge_lora
        m = tiny()
        apply_lora(m, LoRAConfig(r=2))
        with pytest.raises(ValueError, match="merge_lora"):
            m.save_pretrained(tmp_path / "x")
        merge_lora(m)
        m.save_pretrained(tmp_path / "x")

    def test_lora_merge_preserves_function(self):
        from neuratensor.training import LoRAConfig, apply_lora, merge_lora
        m = tiny()
        apply_lora(m, LoRAConfig(r=4))
        for mod in m.modules():
            if hasattr(mod, "lora_B"):
                torch.nn.init.normal_(mod.lora_B, std=0.1)
        ids = torch.randint(0, 100, (1, 8))
        before = m(ids)[0]
        merge_lora(m)
        torch.testing.assert_close(before, m(ids)[0], atol=1e-4, rtol=1e-4)


class TestConfig:
    def test_param_estimate_is_exact(self):
        for name in ("pico", "nano"):
            cfg = get_preset(name)
            assert NeuraTensorModel(cfg).count_parameters() == cfg.n_params_estimate()
        cfg = ModelConfig(vocab_size=50, d_model=24, n_layers=3, d_state=4, tie_weights=False,
                          attn_every=3, attn_heads=3)
        assert NeuraTensorModel(cfg).count_parameters() == cfg.n_params_estimate()

    @pytest.mark.parametrize("kw", [dict(d_model=0), dict(beta_init=1.0), dict(dropout=1.0),
                                    dict(attn_every=2, attn_heads=3, d_model=32)])
    def test_invalid_config_rejected(self, kw):
        with pytest.raises(ValueError):
            ModelConfig(**kw)

    def test_get_preset_returns_copy(self):
        a = get_preset("pico")
        a.d_model = 1
        assert get_preset("pico").d_model == 96

    def test_preset_param_counts_match_readme(self):
        counts = {n: get_preset(n).n_params_estimate() / 1e6 for n in ("pico", "nano", "small", "medium")}
        assert counts["pico"] == pytest.approx(3.5, abs=0.1)
        assert counts["nano"] == pytest.approx(14.7, abs=0.1)
        assert counts["small"] == pytest.approx(74.4, abs=0.1)
        assert counts["medium"] == pytest.approx(333, abs=3)

    def test_rmsnorm_state_dict_matches_torch(self):
        if not hasattr(torch.nn, "RMSNorm"):
            pytest.skip("torch too old")
        from neuratensor.core.norm import RMSNorm
        mine, ref = RMSNorm(16), torch.nn.RMSNorm(16, eps=1e-6)
        assert mine.state_dict().keys() == ref.state_dict().keys()
        x = torch.randn(3, 16)
        torch.testing.assert_close(mine(x), ref(x))

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_spike_rate_does_not_depend_on_dtype(self, dtype):
        """bf16 used to give 0.0003 vs 0.073 in fp32 (RMSNorm eps = finfo(bf16).eps)."""
        m = NeuraTensorModel(get_preset("pico")).eval()
        ids = torch.randint(0, 32000, (1, 32))
        with torch.no_grad():
            ref = m(ids)[2]["spike_rate"]
            low = NeuraTensorModel(get_preset("pico"))
            low.load_state_dict(m.state_dict())
            got = low.to(dtype).eval()(ids)[2]["spike_rate"]
        assert got == pytest.approx(ref, abs=0.03), (ref, got)


class TestAttention:
    def test_window_is_respected(self):
        torch.manual_seed(0)
        attn = SlidingWindowAttention(16, n_heads=2, window=4).eval()
        x = torch.randn(1, 20, 16)
        with torch.no_grad():
            base = attn(x)
            x2 = x.clone()
            x2[:, 3] += 10.0  # position 3 is outside the window of positions >= 7
            changed = attn(x2)
        assert torch.allclose(base[:, 7:], changed[:, 7:], atol=1e-5)
        assert not torch.allclose(base[:, 3:7], changed[:, 3:7], atol=1e-3)

    def test_rope_survives_dtype_cast(self):
        attn = SlidingWindowAttention(16, n_heads=2, window=8).to(torch.bfloat16).eval()
        out = attn(torch.randn(1, 12, 16, dtype=torch.bfloat16))
        assert torch.isfinite(out).all()


class TestEngine:
    def test_run_continues_state_and_reset_restarts(self):
        eng = InferenceEngine(tiny(**CONFIGS["hybrid"]), device="cpu", dtype=torch.float32)
        ids = torch.randint(0, 100, (1, 12))
        full = eng.run(ids, reset_state=True).logits
        eng.reset_state()
        a = eng.run(ids[:, :5]).logits
        b = eng.run(ids[:, 5:]).logits
        torch.testing.assert_close(full, torch.cat([a, b], 1), atol=1e-4, rtol=1e-4)

    def test_stream_yields_same_tokens_as_generate(self):
        eng = InferenceEngine(tiny(), device="cpu", dtype=torch.float32)
        p = torch.randint(0, 100, (1, 4))
        full = eng.generate(p, max_new_tokens=8, temperature=0)
        toks = torch.cat(list(eng.stream(p, max_new_tokens=8, temperature=0)), 1)
        assert torch.equal(full[:, 4:], toks)

    def test_benchmark_percentiles_ordered(self):
        s = InferenceEngine(tiny(), device="cpu", dtype=torch.float32).benchmark(1, 8, n_iter=7, n_warmup=1)
        assert s["min_ms"] <= s["p50_ms"] <= s["p99_ms"]
        assert s["throughput_tok_per_s"] == pytest.approx(s["throughput_seq_per_s"] * 8)

    def test_bad_input_shape_is_clear_error(self):
        with pytest.raises(ValueError, match="batch, seq"):
            tiny()(torch.randint(0, 100, (5,)))
