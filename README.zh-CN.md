# Model Check Core v2.0

[English README](./README.md) · [方法论与探针提炼指南](./docs/methodology.md) · [在线验真平台 (model-check.org)](https://model-check.org/models)

**Model Check Core** 是一个轻量、可审计的开源 **L2 黑盒大模型行为指纹检测引擎与自建库工具链**。通过低成本多语言短答探针与加权 Laplace 平滑对数似然模型，帮助你验证第三方 OpenAI / Anthropic 兼容中转接口是否真实提供所声明的模型——零向量模型、零数据库依赖、API Key 零留存。

> **v2.0 硬分叉说明**：自 `v2.0.0` 起，`model-check-core` 彻底聚焦 **L2 多语言行为指纹检测**，与在线站点解耦独立演进，不再向后兼容旧版 L1 协议探针。如需旧版 `v0.1` / `v1.0` L1 协议检测工具，请切换至 [`v1-legacy`](https://github.com/dufeisolo/model-check-core/tree/v1-legacy) 分支或 [`v1.0.0`](https://github.com/dufeisolo/model-check-core/releases/tag/v1.0.0) 标签。

---

## 为什么开源仓库不内置线上生产题库？

如果直接公开线上正在裁决的 12~16 道静态题干原文，黑心中转商无需参考答案就能在网关配置针对性路由规则（命中检测题转官方正版、日常用户流量切假模型），直接击穿检测防线。因此本项目坚持严格的 **反作弊 Open Core 边界**：

- **100% 开源可审计**：核验判分引擎、多协议采样客户端、实时 A/B 对照器、次模贪心选题与阈值标定流水线、以及完整的探针提炼方法论。
- **生产题库严格隔离**：你可以按 [docs/methodology.md](./docs/methodology.md) 中的 5 类提炼手法构造自己的私有题库，或直接用 `model-check compare` 做实时官方对照。
- **开箱体验托管指纹库**：若想直接一键检测主流中转渠道，可访问 [model-check.org/models](https://model-check.org/models) 查看官方模型指纹档案并在线验真。

---

## 核心特性

- **零 Key 离线演示（`model-check demo`）**：3 秒直观看到严格一致（`strict`）、中转漂移兼容（`relay`）与掉包红牌（`mismatch`）三种判分结果。
- **实时 A/B 官方对照（`model-check compare`）**：无需提前建库，拿官方直连与待测中转并发跑 3 轮对照，输出自洽度、重合度与保守结论。
- **端到端自建库流水线（`model-check bank`）**：`collect`（断点续采 JSONL）→ `select`（两阶段次模贪心选题）→ `freeze`（自动计算权重、单轮/多轮门槛与 `questions_sha256`）→ `validate`（盲测与库外反例验收）→ `inspect`（脱敏健康画像）。
- **多协议自动适配**：统一支持 **OpenAI Chat Completions**、**OpenAI Responses**、**Anthropic Messages** 及 **Google Gemini OpenAI 兼容端点**。
- **面向开发者的网络控制**：
  - 默认公网 HTTPS 安全校验；
  - `--trust-env-proxy`：尊重 `HTTP_PROXY` / `HTTPS_PROXY` 环境变量，方便国内/企业代理环境直连官方 API；
  - `--allow-private-network`：允许检测 `localhost` 与企业内网网关（LiteLLM / One API / vLLM / Ollama）；
  - `--strict-public`：启用 DNS 重绑定防护与响应体限额，适合二次封装公网 Web 服务。

---

## 快速开始

```bash
git clone https://github.com/dufeisolo/model-check-core.git
cd model-check-core
uv sync --extra dev

# 1. 零 Key 离线演示
model-check demo

# 2. 实时 A/B 对照（官方直连 vs 待测中转）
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

# 3. 使用自建指纹库验真（退出码：0=通过，1=不确定/异常，2=高置信度不符）
export MODEL_CHECK_API_KEY="sk-relay-..."
model-check verify \
  --base-url https://relay.example.com/v1 \
  --model claude-sonnet-4-5 \
  --banks-dir ./my_banks \
  --json
```

完整 4 步自建库命令与 5 类高区分度探针提炼手法，请阅读 [docs/methodology.md](./docs/methodology.md)。

---

## 学术参考论文

1. **LLMmap: Fingerprinting For Large Language Models** — Pasquini, Kornaropoulos, Ateniese (*USENIX Security*) · [arXiv:2407.15847](https://arxiv.org/abs/2407.15847)
2. **Model Equality Testing: Which Model Is This API Serving?** — Gao, Liang, Guestrin (*Stanford / ICLR*) · [arXiv:2410.20247](https://arxiv.org/abs/2410.20247)
3. **Are You Getting What You Pay For? Auditing Model Substitution in LLM APIs** — Cai, Shi, Zhao, Song (*UC Berkeley*) · [arXiv:2504.04715](https://arxiv.org/abs/2504.04715)
4. **Reading Between the Lines: Towards Reliable Black-box LLM Fingerprinting via Zeroth-order Gradient Estimation (ZeroPrint)** — Shao et al. · [arXiv:2510.06605](https://arxiv.org/abs/2510.06605)

---

## 证据边界与开源协议

行为指纹反映的是本次黑盒采样窗口内接口输出分布的统计一致性，不构成底层权重的密码学证明或厂商官方认证。本项目基于 [Apache-2.0](./LICENSE) 协议开源。
