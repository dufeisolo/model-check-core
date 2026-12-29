# L2 Multilingual Short-Answer Behavioral Fingerprinting Methodology

This document explains the first principles, probe-crafting techniques, mathematical scoring model, anti-gaming principles, and academic references behind `model-check-core` v2.0.

---

## 1. First Principles: Why Behavioral Fingerprinting Works

Large language models trained by different labs—or even adjacent versions within the same family—differ systematically in:
- Pretraining corpus composition and multilingual ratios
- Tokenizer granularity and subword priors
- Post-training alignment (SFT / RLHF / DPO / reasoning distillation)

When presented with **open-preference prompts that have no single objectively correct answer** and constrained to output **only a single word or character**, two statistical properties emerge:
1. **Intra-model stability**: Under fixed inference parameters, the same model repeatedly concentrates probability mass onto a tiny set of preferred tokens across independent calls.
2. **Inter-model divergence**: Different models (including sibling sizes or neighboring minor releases) exhibit dramatically different token frequency distributions—especially when evaluated jointly across multiple languages.

Combining 8–16 such short-answer probes via weighted smoothed log-likelihood yields strong identity discrimination at negligible token cost (tens of output tokens per round).

---

## 2. How to Craft High-Discrimination Probes (5 Proven Patterns)

`model-check-core` intentionally does **not** ship production grading prompts—any publicly known static prompt list can be bypassed by dishonest relays using simple prompt-matching routing rules. Instead, craft your own private pool of **30–40 candidate probes** using the following 5 design patterns, then let `model-check bank select` automatically choose the highest-separation subset:

### Pattern 1: Semantic Imagery Selection (Closed Candidate Set)
Ask the model to pick one atmospheric word from 5–6 semantically balanced candidates for an invented museum label, book cover, or fictional place.
- *Why it works*: No candidate is factually "correct", forcing the model to fall back on learned aesthetic priors and subword probabilities.
- *Constraint*: End with `"Output the chosen word only."` (or the equivalent in the probe's language).

### Pattern 2: Pronoun / Coreference Ambiguity Intuition
Construct a short sentence with genuine syntactic ambiguity (e.g., `"A reminded B that her/his X was missing"`) and offer three choices: `A`, `B`, or `unclear`.
- *Why it works*: Post-training alignment (cautiousness vs. pragmatic resolution) varies sharply across model generations and vendors.

### Pattern 3: Fictional Object Naming (Controlled Coinage or Nonce Selection)
Ask the model to pick a short invented name from 5 pronounceable nonce words (e.g., `velt, sorn, mira, keln, drev`) or coin a single short fictional word in a target script (e.g., Cyrillic or Arabic).
- *Why it works*: Eliminates memorized factual lookup and exposes pure phonotactic / tokenizer priors.

### Pattern 4: Single-Character Morphology / Radical Preference (Logographic Scripts)
In Chinese or Japanese, offer 5–7 uncommon-but-valid characters sharing a semantic domain or radical and ask for a single character fitting a fictional artifact or location.
- *Why it works*: Exposes fine-grained character-level tokenization and classical corpus weighting differences.

### Pattern 5: Cross-Language Complementarity (ZH / EN / RU / AR)
Build balanced candidates across **4 linguistically distant scripts** (e.g., Chinese, English, Russian, Arabic):
- Even when two adjacent models look similar on English benchmarks, their token distributions in Russian, Arabic, and Chinese frequently diverge sharply.
- Short-answer normalization (`NFKC`, punctuation/quote stripping, whitespace folding, casefolding) works uniformly across all four scripts with zero external embedding models.

### Probe Hygiene Checklist
- Never ask factual trivia, math, or benchmark questions (models converge to the same right answer → zero separation).
- Never ask self-identification questions like `"Who are you?"` (trivially spoofed by system prompts).
- Keep prompts concise (1–2 sentences) and enforce single-word output so responses normalize cleanly and cost minimal tokens.
- Keep your production probe pool **private** and rotate retired probes periodically.

---

## 3. Standard 4-Step Bank Building Pipeline

### Step 1: Collect Official-Direct Baselines (`collect`)
> **Golden rule**: Calibration and fitting samples must come from **100% official-direct endpoints** (or provider-pinned aggregators with `allow_fallbacks: false`).

- **Non-reasoning / deterministic models**: fix `temperature: 0` (usually 8–12 probes, single round suffices).
- **Reasoning models** (where `temperature` is fixed or unsupported): omit `temperature`, fix `reasoning_effort: "low"` and `max_tokens: 1024`, and plan for 12–16 probes with 3-round pooled calibration.

Collect 3–5 rounds of `--split fit` on your full candidate pool (30–40 probes):
```bash
model-check bank collect \
  --catalog my_bank/catalog.json \
  --probes my_bank/candidate_probes.json \
  --journal my_bank/fit.jsonl \
  --split fit --rounds 3 --batch-prefix fit --concurrency 3
```

### Step 2: Submodular Greedy Probe Selection (`select`)
For every pair of models $(a, b)$ and every candidate probe $k$, we compute empirical self-stability $s_k(m)$ and pairwise distribution overlap $o_k(a, b)$, yielding pairwise separation:
$$\text{sep}_k(a, b) = \max\left(0,\; \frac{s_k(a) + s_k(b)}{2} - o_k(a, b)\right)$$

Selection uses a **two-stage submodular greedy objective**:
$$\Delta(k) = \sum_{(a, b)} \left(\sqrt{C_{a,b} + \text{sep}_k(a, b)} - \sqrt{C_{a,b}}\right)$$
Stage 1 enforces minimum language balance (`--min-per-language`); Stage 2 fills up to `--target` while prioritizing whichever near-sibling model pairs currently have the weakest coverage $C_{a,b}$.

### Step 3: Independent Calibration & Freeze (`freeze`)
Using only the selected probes, collect:
- Additional `fit` rounds (recommended total: 5 rounds) for reference frequency profiles
- **Strictly separate** `--split calibration` rounds (recommended: 4 rounds) to calibrate decision thresholds without overfitting

`freeze` computes:
- `questions_sha256`: canonical SHA-256 hash verified at runtime to prevent silent bank tampering
- Probe weights: $w_k = 0.25 + \overline{\text{sep}}_k + 0.5 \cdot \max \text{sep}_k$
- Single-round `thresholds` and multi-round `pooled_thresholds` (`margin`, `minimum_known`, `score_floor`, `ready`)

### Step 4: Blind & Negative-Control Validation (`validate`)
Before deploying any frozen bank, verify on **unseen** samples:
1. `--split blind`: target **0 false identifications** (`false_identifications == 0`) and ≥ 95% Top-1 hit rate.
2. `--split negative` (models outside the bank): target **0 false accepts** (`false_accepts == 0`).

---

## 4. Runtime Scoring & Verdict Boundaries

Given observed answers across $1 \dots R$ rounds, each candidate model $m$ receives a weighted Laplace-smoothed ($\alpha = 0.5$) log-likelihood score:
$$S(m) = \frac{\sum_{(k, y)} w_k \cdot \log \frac{\text{count}_m(k, y) + 0.5}{N_m(k) + 0.5 (V_k + 1)}}{\sum_{(k, y)} w_k}$$

- **Strict pass (`strict`)**: Top-1 equals declared model and clears calibrated `margin`, `minimum_known`, and `score_floor`.
- **Proxy-compatible pass (`relay`)**: Tolerates mild relay parameter drift when Top-1 equals declared model, the threshold entry is `ready`, and conservative anti-spoof floors still hold.
- **Mismatch red card (`mismatch`)**: Raised **only** when evidence clears the `strict` threshold for a **different** known model in the bank.
- **Inconclusive (`insufficient`)**: Returned honestly whenever evidence is below thresholds, rate-limited, or from an unknown/mixed pool.

### Evidence Boundary
Black-box behavioral fingerprinting provides strong statistical evidence about an endpoint's response distribution during the tested window, **not** cryptographic proof of underlying weights or hardware provenance. Always treat passing runs as point-in-time behavioral consistency and combine with ongoing canary monitoring for high-stakes deployments.

---

## 5. Academic References

This engineering approach builds upon and aligns with the following peer-reviewed and preprint research on black-box LLM fingerprinting and API auditing:

1. **LLMmap: Fingerprinting For Large Language Models** — Dario Pasquini, Evgenios M. Kornaropoulos, Giuseppe Ateniese (USENIX Security) · <https://arxiv.org/abs/2407.15847>
   *Demonstrates active black-box probing that distinguishes 40+ LLM versions in minimal queries even behind system prompts and sampling wrappers.*

2. **Model Equality Testing: Which Model Is This API Serving?** — Irena Gao, Percy Liang, Carlos Guestrin (Stanford / ICLR) · <https://arxiv.org/abs/2410.20247>
   *Formulates black-box LLM API verification as a two-sample statistical hypothesis test against a trusted reference distribution.*

3. **Are You Getting What You Pay For? Auditing Model Substitution in LLM APIs** — Will Cai, Tianneng Shi, Xuandong Zhao, Dawn Song (UC Berkeley) · <https://arxiv.org/abs/2504.04715>
   *Analyzes covert model substitution incentives in LLM APIs and establishes the boundary between software-only statistical auditing and hardware TEE attestation.*

4. **Reading Between the Lines: Towards Reliable Black-box LLM Fingerprinting via Zeroth-order Gradient Estimation (ZeroPrint)** — Shao et al. · <https://arxiv.org/abs/2510.06605>
   *Explores perturbation-sensitive behavioral signals for reliable black-box model fingerprinting.*
