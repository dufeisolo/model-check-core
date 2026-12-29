"""Real-time A/B behavioral comparator between a trusted reference and a target relay.

Allows developers to compare an official/trusted endpoint directly against a
candidate proxy endpoint without pre-building a full calibrated fingerprint bank.
Defaults to 3 independent sampling rounds and reports internal self-consistency
alongside cross-endpoint distribution overlap with conservative verdict zones.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any

from model_check.config import Settings, async_timeout, get_settings
from model_check.fingerprint import normalize_answer


async def _sample_rounds(
    client,
    model: str,
    probes: list[dict[str, Any]],
    request_cfg: dict[str, Any],
    *,
    rounds: int,
    concurrency: int,
    timeout_s: float,
) -> dict[str, list[str]]:
    max_tokens = int(request_cfg.get("max_tokens", 1024))
    temperature = request_cfg.get("temperature", None)
    extra: dict[str, Any] = {"model": model}
    if "thinking" in request_cfg:
        extra["thinking"] = request_cfg["thinking"]
    if "reasoning_effort" in request_cfg:
        extra["reasoning_effort"] = request_cfg["reasoning_effort"]

    sem = asyncio.Semaphore(max(1, concurrency))
    collected: dict[str, list[str]] = {p["id"]: [] for p in probes}

    async def run_one(probe: dict[str, Any]) -> None:
        async with sem:
            try:
                async with async_timeout(timeout_s):
                    resp = await client.complete(
                        [{"role": "user", "content": probe["prompt"]}],
                        max_tokens=max_tokens,
                        temperature=temperature,
                        extra=extra,
                    )
                stop = resp.get("stop_reason")
                stop_norm = stop.casefold() if isinstance(stop, str) else stop
                if stop_norm in ("stop", "end_turn", "completed", "eos", None) and not resp.get("refused"):
                    ans = normalize_answer(resp.get("text"))
                    if ans:
                        collected[probe["id"]].append(ans)
            except Exception:
                return

    tasks = [asyncio.create_task(run_one(probe)) for _ in range(max(1, rounds)) for probe in probes]
    await asyncio.gather(*tasks, return_exceptions=True)
    return collected


def _self_consistency(samples: dict[str, list[str]]) -> float | None:
    vals: list[float] = []
    for answers in samples.values():
        if not answers:
            continue
        counts = Counter(answers)
        vals.append(max(counts.values()) / len(answers))
    return (sum(vals) / len(vals)) if vals else None


def _distribution_overlap(a: dict[str, list[str]], b: dict[str, list[str]]) -> tuple[float | None, int]:
    overlaps: list[float] = []
    for pid, ans_a in a.items():
        ans_b = b.get(pid) or []
        if not ans_a or not ans_b:
            continue
        ca, cb = Counter(ans_a), Counter(ans_b)
        ta, tb = len(ans_a), len(ans_b)
        ov = sum(min(ca.get(k, 0) / ta, cb.get(k, 0) / tb) for k in set(ca) | set(cb))
        overlaps.append(ov)
    if not overlaps:
        return None, 0
    return sum(overlaps) / len(overlaps), len(overlaps)


async def compare_endpoints(
    official_client,
    target_client,
    probes: list[dict[str, Any]],
    *,
    official_model: str,
    target_model: str,
    request_cfg: dict[str, Any] | None = None,
    rounds: int = 3,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Concurrently sample official and target endpoints and compute behavioral overlap."""
    cfg = settings or get_settings()
    req = dict(request_cfg or {"max_tokens": 1024})
    off_samples, tgt_samples = await asyncio.gather(
        _sample_rounds(
            official_client,
            official_model,
            probes,
            req,
            rounds=rounds,
            concurrency=cfg.CONCURRENCY,
            timeout_s=cfg.REQUEST_TIMEOUT_S,
        ),
        _sample_rounds(
            target_client,
            target_model,
            probes,
            req,
            rounds=rounds,
            concurrency=cfg.CONCURRENCY,
            timeout_s=cfg.REQUEST_TIMEOUT_S,
        ),
    )

    off_cons = _self_consistency(off_samples)
    tgt_cons = _self_consistency(tgt_samples)
    overlap, compared_probes = _distribution_overlap(off_samples, tgt_samples)
    min_required_probes = max(3, len(probes) // 2)

    if overlap is None or compared_probes < min_required_probes or off_cons is None or tgt_cons is None:
        verdict = "insufficient"
        summary = "Too few overlapping valid short answers to compare the two endpoints reliably."
    elif overlap >= 0.72 and overlap >= 0.75 * min(off_cons, tgt_cons):
        verdict = "consistent"
        summary = (
            f"Behavioral distributions align closely (overlap {overlap:.1%} across {compared_probes} probes, "
            f"{rounds} rounds each)."
        )
    elif overlap <= 0.35 and off_cons >= 0.65 and tgt_cons >= 0.65:
        verdict = "strong_divergence"
        summary = (
            f"Both endpoints are internally consistent (official {off_cons:.1%}, target {tgt_cons:.1%}) "
            f"yet strongly diverge in token preferences (overlap {overlap:.1%})."
        )
    else:
        verdict = "drift_or_inconclusive"
        summary = (
            f"Moderate behavioral overlap ({overlap:.1%}); may indicate sampling parameter drift, "
            "system prompt injection, mixed routing pools, or an adjacent model variant."
        )

    caveat = None
    if len(probes) < 8 or rounds < 3:
        caveat = (
            f"Quick comparison used {len(probes)} probe(s) x {rounds} round(s). "
            "For production-grade auditing with calibrated false-positive control, "
            "build an 8-16 probe bank via `model-check bank`."
        )

    return {
        "verdict": verdict,
        "official_model": official_model,
        "target_model": target_model,
        "rounds": rounds,
        "planned_probes": len(probes),
        "compared_probes": compared_probes,
        "official_consistency": round(off_cons, 4) if off_cons is not None else None,
        "target_consistency": round(tgt_cons, 4) if tgt_cons is not None else None,
        "distribution_overlap": round(overlap, 4) if overlap is not None else None,
        "summary": summary,
        "caveat": caveat,
    }
