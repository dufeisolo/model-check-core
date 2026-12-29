# Changelog

## [2.0.0] - 2026-12-29

### Breaking Changes (Hard Fork from L1 to L2)
- Refocused `model-check-core` exclusively on **L2 multilingual short-answer behavioral fingerprinting** and bank building, decoupled from hosted web services.
- Removed legacy L1 protocol probe modules (`probes.py`, `model_profiles.py`, L1 `runner.py`, L1 `verdict.py`). Legacy L1 remains archived on the `v1-legacy` branch and `v1.0.0` tag.

### Added
- `model_check.fingerprint`: Weighted Laplace-smoothed log-likelihood scoring, `questions_sha256` integrity validation, single-round early stopping + multi-round pooled aggregation, two-tier (`strict` / `relay`) verification, conservative mismatch red-card boundary, `inspect_banks()`, and `run_demo_quiz()`.
- `model_check.compare`: Real-time multi-round A/B behavioral comparator (`model-check compare`) comparing a trusted official endpoint directly against a candidate proxy without pre-building a bank.
- `model_check.builder`: End-to-end bank-building pipeline (`collect`, `select`, `freeze`, `validate`) reusing the multi-protocol `ApiClient` (OpenAI Chat, OpenAI Responses, Anthropic Messages, Gemini OpenAI-compatible).
- Network flexibility in CLI and `ApiClient`: `--trust-env-proxy`, `--allow-private-network`, and `--strict-public`.
- `docs/methodology.md`, `examples/` templates, bilingual READMEs, academic references, and 100% offline test suite.

## [1.0.0] - Legacy L1 Archive
- Archived L1 protocol/capability diagnostic core (commit `b1ad2904`) on branch `v1-legacy`.
