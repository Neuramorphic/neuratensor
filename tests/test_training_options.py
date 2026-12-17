"""Tests for the surrogate-gradient and decay-initialisation options added in 4.4.0."""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F

from neuratensor import LIFLayer, ModelConfig, NeuraTensor, NeuraTensorModel

V = 256


def _fire(model: NeuraTensorModel) -> NeuraTensorModel:
    """Scale the input projections so a freshly initialised model spikes at a realistic rate."""
    with torch.no_grad():
        for block in model.blocks:
            block.in_proj.weight.mul_(4.0)
    return model


def _loss_and_grads(model: NeuraTensorModel, ids: torch.Tensor, targets: torch.Tensor):
    model.zero_grad()
    logits = model(ids)[0]
    F.cross_entropy(logits.float().reshape(-1, V), targets.reshape(-1)).backward()
    grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


@pytest.fixture(scope="module")
def batch():
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, V, (3, 96), generator=g), torch.randint(0, V, (3, 96), generator=g)


# ── defaults ───────────────────────────────────────────────────────────── #

class TestDefaults:
    def test_default_config_is_the_4_3_behaviour(self):
        cfg = ModelConfig(vocab_size=V)
        assert cfg.surrogate == "fast_sigmoid"
        assert cfg.surrogate_slope == 10.0
        assert cfg.beta_init == 0.9
        assert cfg.beta_init_high is None

    def test_default_decays_are_uniform(self):
        model = NeuraTensor.from_preset("pico", vocab_size=V)
        beta = model.blocks[0].snn.beta.detach()
        assert torch.allclose(beta, torch.full_like(beta, 0.9), atol=1e-5)

    def test_pico_parameter_count(self):
        model = NeuraTensor.from_preset("pico", vocab_size=V)
        assert sum(p.numel() for p in model.parameters()) == 414_436

    def test_config_without_new_keys_loads(self, tmp_path):
        """A checkpoint written by 4.3.0 has none of the new keys and must load with the old defaults."""
        model = NeuraTensor.from_preset("pico", vocab_size=V).eval()
        model.save_pretrained(tmp_path)
        cfg_path = tmp_path / "config.json"
        cfg = json.loads(cfg_path.read_text())
        holder = cfg["config"] if isinstance(cfg.get("config"), dict) else cfg
        for key in ("surrogate", "surrogate_slope", "surrogate_width", "beta_init_high"):
            assert key in holder
            del holder[key]
        cfg_path.write_text(json.dumps(cfg))
        again = NeuraTensorModel.from_pretrained(tmp_path).eval()
        assert again.config.surrogate == "fast_sigmoid" and again.config.beta_init_high is None
        ids = torch.randint(0, V, (1, 32))
        assert torch.equal(again(ids)[0], model(ids)[0])


# ── surrogate gradient ─────────────────────────────────────────────────── #

class TestSurrogate:
    def test_same_forward_different_gradients(self, batch):
        ids, targets = batch
        torch.manual_seed(1)
        base = _fire(NeuraTensor.from_preset("pico", vocab_size=V))
        rect = NeuraTensor.from_preset("pico", vocab_size=V, surrogate="rectangular", surrogate_width=2.5)
        rect.load_state_dict(base.state_dict())

        logits_a, grads_a = _loss_and_grads(base, ids, targets)
        logits_b, grads_b = _loss_and_grads(rect, ids, targets)

        assert torch.equal(logits_a, logits_b)            # the surrogate only acts in the backward pass
        assert any(not torch.allclose(grads_a[k], grads_b[k]) for k in grads_a)

    def test_rectangular_derivative(self):
        layer = LIFLayer(4, learn_beta=False, surrogate="rectangular", surrogate_width=2.5)
        current = torch.tensor([[[-4.0, 0.0, 1.5, 6.0]]], requires_grad=True)   # one step: v = current
        spikes, _ = layer(current)
        spikes.sum().backward()
        # 1/(2w) inside |v - threshold| < w with threshold 1, zero outside
        assert torch.allclose(current.grad.flatten(), torch.tensor([0.0, 0.2, 0.2, 0.0]))

    def test_spikes_stay_binary(self):
        layer = LIFLayer(64, surrogate="rectangular")
        spikes, _ = layer(torch.randn(2, 50, 64) * 2)
        assert set(spikes.unique().tolist()) <= {0.0, 1.0}

    @pytest.mark.parametrize("kwargs", [
        {"surrogate": "boxcar"},
        {"surrogate_width": 0.0},
        {"surrogate_slope": -1.0},
    ])
    def test_bad_values_rejected(self, kwargs):
        with pytest.raises(ValueError):
            NeuraTensor.from_preset("pico", vocab_size=V, **kwargs)


# ── spread of initial decays ───────────────────────────────────────────── #

class TestDecaySpread:
    def test_spread_covers_the_range_in_every_layer(self):
        model = NeuraTensor.from_preset("pico", vocab_size=V, beta_init=0.05, beta_init_high=0.95)
        for block in model.blocks:
            beta = block.snn.beta.detach()
            assert abs(beta[0].item() - 0.05) < 1e-4 and abs(beta[-1].item() - 0.95) < 1e-4
            assert torch.all(beta[1:] > beta[:-1])

    def test_parameter_count_unchanged(self):
        model = NeuraTensor.from_preset(
            "pico", vocab_size=V, surrogate="rectangular", beta_init=0.05, beta_init_high=0.95
        )
        assert sum(p.numel() for p in model.parameters()) == 414_436

    @pytest.mark.parametrize("kwargs", [
        {"beta_init": 0.5, "beta_init_high": 0.2},
        {"beta_init": 0.1, "beta_init_high": 1.0},
    ])
    def test_bad_ranges_rejected(self, kwargs):
        with pytest.raises(ValueError):
            NeuraTensor.from_preset("pico", vocab_size=V, **kwargs)

    def test_save_load_keeps_options(self, tmp_path):
        model = NeuraTensor.from_preset(
            "pico", vocab_size=V, surrogate="rectangular", surrogate_width=2.5,
            beta_init=0.05, beta_init_high=0.95,
        ).eval()
        model.save_pretrained(tmp_path)
        again = NeuraTensorModel.from_pretrained(tmp_path).eval()
        assert again.config.surrogate == "rectangular"
        assert again.config.surrogate_width == 2.5
        assert (again.config.beta_init, again.config.beta_init_high) == (0.05, 0.95)
        assert again.blocks[0].snn.surrogate == "rectangular"
        ids = torch.randint(0, V, (2, 40))
        assert torch.equal(again(ids)[0], model(ids)[0])


# ── streaming with the new options ─────────────────────────────────────── #

def test_streaming_matches_full_pass_with_new_options():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=V, d_model=64, n_layers=4, d_state=8, max_seq_len=128,
                      attn_every=2, attn_heads=2, attn_window=16,
                      surrogate="rectangular", beta_init=0.05, beta_init_high=0.95)
    model = _fire(NeuraTensorModel(cfg)).eval()
    ids = torch.randint(0, V, (2, 80))
    with torch.no_grad():
        full = model(ids)[0]
        states, pieces = None, []
        for t in range(ids.shape[1]):
            out, states, _ = model(ids[:, t:t + 1], states)
            pieces.append(out)
        stream = torch.cat(pieces, dim=1)
        states, pieces = None, []
        for lo, hi in ((0, 7), (7, 8), (8, 41), (41, 80)):
            out, states, _ = model(ids[:, lo:hi], states)
            pieces.append(out)
        chunked = torch.cat(pieces, dim=1)
    assert (stream - full).abs().max().item() < 1e-4
    assert (chunked - full).abs().max().item() < 1e-4


def test_learns_recall_task_with_new_options():
    """The first token must be reproduced after a gap of filler tokens."""
    torch.manual_seed(0)
    n_keys, gap, filler = 8, 48, 8
    cfg = ModelConfig(vocab_size=n_keys + 1, d_model=48, n_layers=2, d_state=8, max_seq_len=64,
                      attn_every=0, surrogate="rectangular", beta_init=0.05, beta_init_high=0.95)
    model = NeuraTensorModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    def make(n):
        keys = torch.randint(0, n_keys, (n,))
        ids = torch.full((n, gap + 1), filler)
        ids[:, 0] = keys
        return ids, keys

    for _ in range(200):
        ids, keys = make(32)
        loss = F.cross_entropy(model(ids)[0][:, -1].float(), keys)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        ids, keys = make(256)
        accuracy = (model(ids)[0][:, -1].argmax(-1) == keys).float().mean().item()
    assert accuracy > 0.9
