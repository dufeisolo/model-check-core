# Model Check Core v2.0

[![CI](https://github.com/dufeisolo/model-check-core/actions/workflows/ci.yml/badge.svg)](https://github.com/dufeisolo/model-check-core/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)
[![Release v2.0.0](https://img.shields.io/badge/release-v2.0.0-059669.svg)](https://github.com/dufeisolo/model-check-core/releases/tag/v2.0.0)

> [!TIP]
> **中文用户请点击这里 👉 [查看完整中文说明文档 (README.zh-CN.md)](./README.zh-CN.md)**
>
> 也可以直接访问在线验真平台体验已托管的官方多语言行为指纹库：**[model-check.org/models](https://model-check.org/models)**

[中文文档 (README.zh-CN.md)](./README.zh-CN.md) · [Methodology & Probe Crafting Guide](./docs/methodology.md) · [Live Online Verifier (model-check.org)](https://model-check.org/models)

**Model Check Core** is an open-source, lightweight **L2 black-box LLM behavioral fingerprinting engine and bank-building toolkit**. It verifies whether an OpenAI- or Anthropic-compatible API endpoint genuinely serves the declared model using low-cost multilingual short-answer probes and weighted Laplace-smoothed log-likelihood scoring—with zero vector models, zero database dependencies, and zero API key retention.

> **v2.0 Hard-Fork Notice:** Starting with `v2.0.0`, `model-check-core` is an independent project focused exclusively on **L2 behavioral fingerprinting** and no longer maintains backwards compatibility with legacy L1 protocol probes. Looking for the legacy `v0.1` / `v1.0` L1 protocol checker? See the [`v1-legacy`](https://github.com/dufeisolo/model-check-core/tree/v1-legacy) branch or [`v1.0.0`](https://github.com/dufeisolo/model-check-core/releases/tag/v1.0.0) tag.

---

## Why No Production Question Bank Is Bundled

Publishing exact production verification prompts lets dishonest relays configure trivial bypass rules (`if prompt in known_prompts: route_to_official() else: route_to_cheap_model()`). Therefore, `model-check-core` follows a strict **anti-gaming Open Core boundary**:

- **100% open & auditable**: Scoring engine, multi-protocol client, A/B live comparator, submodular greedy bank builder, calibration/validation pipeline, and probe-crafting methodology.
- **Zero private banks exposed**: Build and rotate your own private fingerprint banks with `model-check bank`, or try an instant A/B check with `model-check compare`.
- **Hosted official banks**: Want to test a relay immediately without building your own bank? Try the hosted verifier and inspect model profiles at [model-check.org/models](https://model-check.org/models).

---

## Features

- **Zero-Key Offline Demo (`model-check demo`)**: Inspect strict pass, relay-compatible pass, and mismatch red-card scoring in 3 seconds without an API key.
- **Instant Live A/B Comparison (`model-check compare`)**: Compare a trusted official endpoint directly against a candidate relay across multiple rounds (default: 3) without pre-building a bank.
- **Full Bank-Building Pipeline (`model-check bank`)**: `collect` (resumable JSONL) → `select` (two-stage submodular greedy) → `freeze` (calibrated single & pooled thresholds + `questions_sha256`) → `validate` (blind + out-of-bank negative controls) → `inspect` (desensitized health metrics).
- **Multi-Protocol Transport**: Auto-detects **OpenAI Chat Completions**, **OpenAI Responses**, **Anthropic Messages**, and **Google Gemini OpenAI-compatible** endpoints.
- **Flexible Network Controls**:
  - Safe HTTPS public-only default;
  - `--trust-env-proxy` for local CLI users behind `HTTP_PROXY` / `HTTPS_PROXY`;
  - `--allow-private-network` for auditing internal corporate LLM gateways or local Ollama/vLLM servers;
  - `--strict-public` for DNS-pinned SSRF-hardened web service deployments.

---

## Quick Start

### Install

```bash
git clone https://github.com/dufeisolo/model-check-core.git
cd model-check-core
uv sync --extra dev
# or: pip install -e ".[dev]"
```

### 1. Run the Zero-Key Offline Demo (3 seconds)

```bash
model-check demo
```

### 2. Run a Live A/B Comparison Against an Official Endpoint

```bash
export OFFICIAL_API_KEY="sk-official-..."
export TARGET_API_KEY="sk-relay-..."

model-check compare \
  --official-url https://api.openai.com/v1 \
  --official-model gpt-4o \
  --target-url https://relay.example.com/v1 \
  --target-model gpt-4o \
  --probes examples/demo_probes.example.json \
  --rounds 3 \
  --trust-env-proxy
```

### 3. Build Your Own Private L2 Fingerprint Bank

Craft a private pool of 30–40 multilingual short-answer probes using the 5 patterns in [docs/methodology.md](./docs/methodology.md), configure `catalog.json` (see `examples/catalog.example.json`), then run:

```bash
export OPENROUTER_API_KEY="sk-or-..."

# 1. Collect fitting samples (3-5 rounds, resumable)
model-check bank collect \
  --catalog my_bank/catalog.json \
  --probes my_bank/candidate_probes.json \
  --journal my_bank/fit.jsonl \
  --split fit --rounds 5 --batch-prefix fit --concurrency 3

# 2. Submodular greedy probe selection
model-check bank select \
  --catalog my_bank/catalog.json \
  --probes my_bank/candidate_probes.json \
  --journal my_bank/fit.jsonl \
  --output my_bank/selected_probes.json \
  --target 12 --min-per-language 2

# 3. Collect independent calibration samples (4 rounds) & freeze
model-check bank collect \
  --catalog my_bank/catalog.json \
  --probes my_bank/selected_probes.json \
  --journal my_bank/cal.jsonl \
  --split calibration --rounds 4 --batch-prefix cal --concurrency 3

model-check bank freeze \
  --catalog my_bank/catalog.json \
  --selected my_bank/selected_probes.json \
  --fit-journal my_bank/fit.jsonl \
  --cal-journal my_bank/cal.jsonl \
  --out-dir my_banks/my_family --pool-rounds 3

# 4. Validate on blind & negative-control journals, then inspect
model-check bank validate \
  --questions my_banks/my_family/questions.json \
  --library my_banks/my_family/fingerprints.json \
  --journal my_bank/blind.jsonl --split blind --pool-rounds 3

model-check bank inspect --banks-dir my_banks
```

### 4. Verify Any Endpoint Against Your Frozen Bank

```bash
export MODEL_CHECK_API_KEY="sk-relay-..."

model-check verify \
  --base-url https://relay.example.com/v1 \
  --model claude-sonnet-4-5 \
  --banks-dir ./my_banks \
  --json
```

Exit codes for CI/CD canary integration: `0` = matched/consistent, `1` = insufficient/inconclusive/error, `2` = high-confidence mismatch / strong divergence.

---

## Academic References

The behavioral fingerprinting methodology in this repository is grounded in and informed by:

1. **LLMmap: Fingerprinting For Large Language Models** — Pasquini, Kornaropoulos, Ateniese (*USENIX Security*) · [arXiv:2407.15847](https://arxiv.org/abs/2407.15847)
2. **Model Equality Testing: Which Model Is This API Serving?** — Gao, Liang, Guestrin (*Stanford / ICLR*) · [arXiv:2410.20247](https://arxiv.org/abs/2410.20247)
3. **Are You Getting What You Pay For? Auditing Model Substitution in LLM APIs** — Cai, Shi, Zhao, Song (*UC Berkeley*) · [arXiv:2504.04715](https://arxiv.org/abs/2504.04715)
4. **Reading Between the Lines: Towards Reliable Black-box LLM Fingerprinting via Zeroth-order Gradient Estimation (ZeroPrint)** — Shao et al. · [arXiv:2510.06605](https://arxiv.org/abs/2510.06605)

---

## Development & Tests

All tests run 100% offline without API keys:

```bash
uv run --extra dev pytest -q
```

## Evidence Boundary & License

Behavioral fingerprinting verifies statistical consistency of an endpoint's responses during a test run; it is **not** a cryptographic proof of underlying weights or vendor certification. Licensed under the [Apache License 2.0](./LICENSE).
