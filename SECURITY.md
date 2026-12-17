# Security & Verification

## Supply Chain

Releases are built and published by `.github/workflows/publish.yml` using PyPI Trusted Publishing
(OIDC): the workflow runs the test suite, builds, checks the tag against the package version and
uploads without any stored API token. PyPI attaches a provenance attestation to each such release.
Releases before 4.3.0 were uploaded manually and have none.

Verify what you install:

```bash
pip download neuratensor==4.3.0 --no-deps
pip hash neuratensor-4.3.0-py3-none-any.whl   # compare with the hashes in the release's workflow log
```

or build from source (`git checkout v4.3.0 && python -m build`).

## Model files

NeuraTensor loads weights with `torch.load(weights_only=True)` and safetensors, never
`weights_only=False`, so loading a file cannot execute code. Do not call
`torch.load(..., weights_only=False)` on files you did not create.

## Telemetry

Anonymous usage statistics are described in the README and in `neuratensor/telemetry.py`; they
can be disabled with `neuratensor telemetry disable`, `NEURATENSOR_TELEMETRY=0` or `DO_NOT_TRACK=1`.

## Inference server

`neuratensor serve` binds to localhost by default. Before exposing it, set `NEURATENSOR_API_KEY`,
put it behind TLS, and keep `NEURATENSOR_MAX_BATCH` / `NEURATENSOR_MAX_PROMPT_TOKENS` at sane limits.

## Benchmarks

Numbers in the README were measured on the stated hardware and are not guarantees. Run
`neuratensor benchmark small` on your own target.

## Reporting Security Issues

**Do not report security vulnerabilities in public issues.**

Email: **security@neuramorphic.ai**

Include:
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

We aim to respond within 48 hours and will credit reporters in security advisories (unless you prefer to remain anonymous).

## Security Best Practices

When using NeuraTensor in production:

- **Pin versions:** Use `neuratensor==4.3.0` in requirements.txt, not `neuratensor>=4.0`
- **Verify checksums:** Check SHA256 hashes against release notes
- **Audit dependencies:** Review PyTorch and safetensors versions for known CVEs
- **Sandboxing:** Run untrusted model inference in isolated environments
- **Input validation:** Validate tensor shapes and ranges before model.forward()

---

**Contact:** security@neuramorphic.ai
