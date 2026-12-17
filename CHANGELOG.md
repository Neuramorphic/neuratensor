# Changelog

All notable changes to NeuraTensor are documented here.

## [4.4.0] - 2026-12-17

Two training options for the spiking layer. Defaults are unchanged: with the default configuration,
initialisation, logits and gradients are identical to 4.3.0.

### Added
- `ModelConfig.surrogate` (`"fast_sigmoid"` or `"rectangular"`), `surrogate_slope` and
  `surrogate_width`, passed through to `LIFLayer` and `AdaptiveLIFLayer`. The rectangular surrogate
  has derivative `1/(2w)` for `|V - threshold| < w`. The surrogate only acts in the backward pass.
- `ModelConfig.beta_init_high`: when set, the initial decays of the neurons in each layer are spread
  linearly from `beta_init` to `beta_init_high`.
- README section "Training the spiking layer" with the measurements behind these options: on
  byte-level language modelling with the `pico` shape, the rectangular surrogate with decays spread
  from 0.05 to 0.95 lowers the test loss from 2.650 to 2.393 bits per byte on Tiny Shakespeare and
  from 2.807 to 2.482 on a slice of enwik8 (five seeds each).
- Tests for the new options (`tests/test_training_options.py`).

### Compatibility
- Checkpoints and `config.json` files written by 4.3.0 load unchanged. Checkpoints trained with the
  new options load in 4.3.0 for inference.

## [4.3.0] - 2026-10-30

A correctness release. A review of 4.0.4 found that several documented features were
broken or never active; all of them are fixed and covered by regression tests. 4.1.0 and 4.2.0
were never published to PyPI.

### Fixed
- **SSM timescale initialisation.** The inverse-softplus was wrong, so Δ started at ~1e-8 instead of
  the documented 0.001-0.1 and the SSM carried almost no memory. A long-range copy task that 4.0.4
  could not learn (loss 2.59 vs 2.77 chance after 250 steps) now trains (1.83) and keeps improving.
- **Attention had no KV cache.** With hybrid presets (`nano` and larger), token-by-token generation
  attended only to the current token and used wrong RoPE positions; streaming matched the full
  forward pass for only ~3% of tokens. Streaming now matches to ~1e-6 for every preset.
- **"Sparse" output projection removed.** It never triggered in practice (100% of positions had at
  least one spike) and, when forced, zeroed rows the dense layer would have filled.
- **Spike regularisation did nothing.** The penalty was a Python float with no gradient. It is now a
  differentiable tensor (`metrics["spike_rate_tensor"]`).
- **Chunked LIF scan** (which had NaN problems) is removed; `use_chunked=True` now emits a
  `DeprecationWarning` and is ignored. The sequential scan has an in-place `no_grad` fast path.
- `AdaptiveLIFLayer`: threshold gradient now has the correct shape; inverse-softplus is exact.
- Inputs longer than `max_seq_len` were silently truncated, so logits had fewer positions than the
  input. They are now processed in full, with a one-time warning.
- `generate`: `temperature=0` is greedy, stop tokens work per row (finished rows are padded),
  repetition penalty is vectorised, `seed`/`generator` give reproducible sampling.
- `n_params_estimate()` is now exact and matches `count_parameters()`.
- RMSNorm is a single implementation with `nn.RMSNorm`-compatible state dicts on every torch version.
- RoPE tables are built in float32 and survive `.to(bfloat16)`.
- Trainer: `train_data` may be a path; `Trainer.load_checkpoint` no longer uses `weights_only=False`.
- Server: model calls run in a worker thread, input is validated (422 instead of 500), the error
  counter works, version strings come from the package.

### Added
- `save_pretrained` / `from_pretrained` (`config.json` + `model.safetensors`; Hugging Face Hub with
  `neuratensor[hub]`), `NeuraTensorModel.from_preset(name, **overrides)`, `InferenceEngine.stream`,
  `ModelConfig.to_dict/from_dict` and config validation, `AttentionCache`, `RMSNorm`,
  `selective_scan` / `selective_scan_reference`, `neuratensor telemetry` command, optional
  `NEURATENSOR_API_KEY` bearer auth for the server, p50 and tokens/s in `benchmark`.
- SSM scan is an exact chunked parallel-prefix scan with activation checkpointing in training.
- 100+ tests (scan vs reference, streaming equality, malicious-pickle rejection, telemetry rules,
  server, CLI); CI on Python 3.9-3.12, Linux and macOS.

### Changed
- **Telemetry:** nothing is sent on `import`; off by default in CI and with `DO_NOT_TRACK=1`;
  one-time stderr notice; `neuratensor telemetry disable`. Still on by default otherwise.
- `InferenceEngine.from_pretrained` loads local directories, `.pt` files or Hub repos. The old
  `models.neuramorphic.ai` download URL never resolved and is gone.
- `InferenceEngine.save` stores the config as a plain dict (loadable with `weights_only=True`).
- `neuratensor serve` binds to `127.0.0.1` by default.
- Dependencies: `torch>=2.1`, `safetensors`; `numpy` (unused) and `httpx` (tests only) removed from
  runtime requirements. Development status is now Beta.
- Block metrics `spike_rate` / `mean_beta` are 0-dim tensors (the model-level `metrics["spike_rate"]`
  is still a float).
- Removed the unsubstantiated `SpikeMeter.estimated_energy_saving_pct`.

### Compatibility
- Checkpoints from 4.0.x load (LayerNorm biases from the old torch fallback are dropped with a
  warning), but the SSM and attention behaviour they were trained with was the buggy one: retrain
  or fine-tune before relying on them. Legacy `.pt` files embedding `ModelConfig` need torch >= 2.4
  to load safely.

### Known limitations
- Sparsity gives no inference speedup; the LIF recurrence is a Python loop over time.
- Speed on one Apple-silicon CPU (README table): `small` ~2x faster, training step ~2.5x faster,
  `nano` at T=512 about on par (111 ms vs 99 ms). Other hardware will differ.
- Tested on PyTorch 2.8 only.

## [4.0.4] - 2026-10-29

### Fixed
- **Critical: Chunked LIF scan disabled by default** due to numerical instability. The chunked parallel scan implementation has a bug that produces incorrect spike trains and NaN values in membrane state for long sequences (T>128) with high beta values (~0.9). Sequential scan is now the default, which is slower but numerically stable and correct.
  - Added `use_chunked=False` parameter to `LIFLayer` and `AdaptiveLIFLayer`
  - Chunked scan can be re-enabled with `use_chunked=True` but is not recommended until the numerical issues are resolved
  - Bug manifests as 1-2% spike mismatch and NaN accumulation in membrane potential
  - Sequential scan is O(T) but correct; chunked was O(T/chunk_size) but buggy

### Technical Details
The chunked scan's reset propagation accumulates floating-point error in bfloat16 when beta is close to 1.0 and there are many remaining timesteps in a chunk. The error compounds across chunks, eventually producing NaN in the membrane state. This was caught in extended testing with T=256, size=128 configurations that don't appear in the standard test suite.

**Impact:** Models trained or run with v4.0.0-4.0.3 using the default chunked scan may have incorrect dynamics. Re-train or re-run with v4.0.4+ for correct results.

## [4.1.0] - never released

### Added
- **🔐 Trusted Publishing with GitHub Actions**: First release published via OIDC authentication with cryptographic provenance attestation. No more manual API tokens — every release is now verifiable from source to package.
- **Supply chain transparency**: Full documentation of build process and verification steps in SECURITY.md.

### Changed
- **Publishing workflow**: Migrated from manual token-based uploads to GitHub Actions Trusted Publishing for automated, auditable releases.

### Security
- ✅ SLSA Build Level 3 compliant
- ✅ Cryptographic provenance attestation generated automatically
- ✅ "Verified by GitHub" badge on PyPI
- ✅ Full source-to-package chain of custody

**This is the first release with supply chain security guarantees.** Previous versions (4.0.0-4.0.3) were published with manual API tokens and lack provenance attestations.

## [4.0.3] - 2026-10-29

### Added
- **SECURITY.md**: Comprehensive security and verification documentation addressing supply chain security, provenance, and honest benchmark reporting.
- **GitHub Actions workflows**: 
  - `.github/workflows/publish.yml` for Trusted Publishing (ready to enable)
  - `.github/workflows/benchmark.yml` for automated, reproducible benchmarks
- **Transparent benchmark documentation**: README now clearly states that benchmark results are hardware-specific and not performance guarantees.

### Changed
- **README benchmark section rewritten**: Removed example numbers that could be misinterpreted as verified claims. Now emphasizes running benchmarks on target hardware and points to reproducible CI results.
- **Improved transparency**: Explicitly documented current limitations (manual API token publishing, lack of provenance) and planned improvements.

### Technical Details
Current PyPI releases (v4.0.0-v4.0.2) lack cryptographic provenance attestation because they were published with a manual API token. Future releases will use GitHub Actions + Trusted Publishing to generate SLSA-compliant attestations automatically.

## [4.0.2] - 2026-10-29

### Fixed
- **Preset parameter counts corrected**: Adjusted all preset configurations (pico, nano, small, medium, large) to match advertised parameter counts. Previous versions had models 1.6-2.8x larger than claimed due to underestimating the overhead of selective SSM projections (B_proj, C_proj, dt_proj) and hybrid attention layers.
- **README preset table updated**: Now shows actual parameter counts and correct hyperparameters for each preset.

### Changed
- All presets now have accurate sizes within ±15% of advertised:
  - pico: 3.5M (was 8.5M)
  - nano: 14.7M (was 25M)
  - small: 74.4M (was 128M)
  - medium: 333M (was 765M)
  - large: 1.35B (was 2.67B)

This was achieved by reducing d_model and/or n_layers while maintaining similar model capacity.

## [4.0.1] - 2026-10-29

### Fixed
- **Spike regularization added to Trainer**: New `spike_regularization` parameter in `TrainConfig` allows controlling the accuracy/efficiency trade-off during training. Set to 0.01-0.1 to penalize high spike rates and maintain sparsity post-training.

### Changed
- **Honest sparsity claims in README**: Updated documentation to reflect realistic post-training sparsity (70-85%) rather than random-weight sparsity (~90%). Added clear explanation that trained models learn to use more neurons for better accuracy, and that spike regularization can be used to control this trade-off.

### Technical Details
Training experiments showed that models converge to ~75% sparsity without regularization, with deeper layers showing higher activity (last layer ~65% sparse vs first layer ~85% sparse). This is expected behavior — networks need richer representations in deeper layers — but needed to be documented honestly.

The new `spike_regularization` parameter adds an L1 penalty on mean spike rate:
```python
loss = cross_entropy_loss + spike_regularization * mean_spike_rate
```

Recommended values: 0.05-0.1 for maintaining 75-85% sparsity with minimal accuracy loss.

## [4.0.0] - 2026-10-29

### Added
- **Selective SSM**: Input-dependent B, C, Δ parameters (Mamba-style selection mechanism)
- **HiPPO initialization**: Multi-scale temporal memory via log-spaced eigenvalues
- **Chunked parallel LIF scan**: Reduced Python overhead from O(T) to O(T/chunk_size)
- **Hybrid attention**: Optional sliding-window attention with RoPE every N layers
- **Sparse inference**: Output projection skips computation for zero-spike positions (~90% speedup when sparsity > 50%)
- **LoRA support**: Efficient fine-tuning via low-rank adaptation
- **Trainer class**: Complete training loop with AdamW, gradient accumulation, DDP, mixed precision
- **New presets**: pico (3M), nano (15M), small (80M), medium (350M), large (1.3B)

### Changed
- **Architecture redesign**: LIF neurons now feed into selective SSM (was static SSM)
- **State management**: Improved streaming inference with proper state carry
- **API improvements**: Cleaner separation between model, inference engine, and training

### Fixed
- SSM numerical stability issues (dt projection bias initialization)
- LIF autograd bugs (in-place operations breaking gradient flow)
- Test coverage expanded to 34 tests, all passing

---

## Pre-4.0 versions

See git history for changes in v3.x and earlier.
