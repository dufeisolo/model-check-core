"""L2 multilingual short-answer behavioral fingerprinting engine.

Evaluates black-box LLM endpoints against read-only JSON fingerprint banks
using weighted Laplace-smoothed log-likelihood scoring, single-round early
stopping with multi-round pooled aggregation, and two-tier acceptance gates
(``strict`` official match vs. ``relay`` proxy-drift compatibility) with a
conservative mismatch red-card boundary.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from hashlib import sha256
import json
from math import log
from pathlib import Path
import re
from typing import Any
import unicodedata

from model_check.clients import ProtocolError
from model_check.config import Settings, async_timeout, get_settings

RATE_LIMIT_STOP_THRESHOLD = 4
RATE_LIMIT_RETRY_DELAYS = (2.0, 4.0)
RELAY_MIN_MARGIN = 0.08
RELAY_MAX_MARGIN = 0.15
RELAY_MIN_KNOWN = 0.55
RELAY_KNOWN_SLACK = 0.30
RELAY_SCORE_FLOOR = -1.35
RELAY_SCORE_SLACK = 0.60

_LEADING_TAG_RE = re.compile(r"^(?:\[[^\]]{1,48}\]\s*[-:]?\s*)+")
_TRAILING_ROUTING_RE = re.compile(
    r"-(?:20\d{2}-?\d{2}-?\d{2}|\d{6}|\d{4}|latest|preview|tiered|fast|direct|official|discount|free|thinking|high|medium|low|xhigh|max)$"
)


def digest(value: Any) -> str:
    """Compute canonical SHA-256 hex digest for tamper-detection of question banks."""
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(serialized.encode("utf-8")).hexdigest()


def normalize_answer(raw: str | None) -> str:
    """Normalize a short-answer probe response consistently across build and verify."""
    if not isinstance(raw, str):
        return ""
    text = unicodedata.normalize("NFKC", raw).strip()
    text = text.strip(" \t\n\"'“”‘’「」『』。.!！*" + chr(96))
    text = re.sub(r"\s+", " ", text).casefold()
    text = text.strip("：:！!？?،؛. -—")
    return text if text and len(text) <= 100 and len(text.split()) <= 12 else ""


@dataclass(frozen=True)
class LoadedBank:
    bank_id: str
    provider: str
    display_name: str
    default_rounds: int
    max_rounds: int
    questions: dict[str, Any]
    fingerprints: dict[str, Any]
    model_displays: dict[str, str]
    alias_to_canonical: dict[str, str]


@dataclass(frozen=True)
class BankMatch:
    bank: LoadedBank
    canonical_model: str
    display_name: str


@dataclass
class FingerprintOutcome:
    status: str  # matched | mismatch | insufficient | not_applicable
    bank_id: str | None = None
    bank_display: str | None = None
    declared_canonical: str | None = None
    declared_display: str | None = None
    matched_model: str | None = None
    matched_display: str | None = None
    nearest_model: str | None = None
    nearest_display: str | None = None
    runner_up_model: str | None = None
    rounds_executed: int = 0
    answered: int = 0
    planned_per_round: int = 0
    margin: float | None = None
    known_fraction: float | None = None
    score: float | None = None
    mode: str = "single"  # single | pooled
    match_tier: str | None = None  # strict | relay | None
    error_code: str | None = None
    rate_limited: bool = False
    summary: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        """Desensitized public payload: never contains probe texts, raw answers, or keys."""
        return {
            "status": self.status,
            "match_tier": self.match_tier,
            "bank": self.bank_id,
            "bank_display": self.bank_display,
            "declared_canonical": self.declared_canonical,
            "declared_display": self.declared_display,
            "matched_model": self.matched_model,
            "matched_display": self.matched_display,
            "nearest_model": self.nearest_model,
            "nearest_display": self.nearest_display,
            "rounds_executed": self.rounds_executed,
            "answered": self.answered,
            "planned_per_round": self.planned_per_round,
            "mode": self.mode,
            "margin": round(self.margin, 4) if self.margin is not None else None,
            "known_fraction": round(self.known_fraction, 4) if self.known_fraction is not None else None,
            "score": round(self.score, 4) if self.score is not None else None,
            "error_code": self.error_code,
            "rate_limited": self.rate_limited,
            "summary": self.summary,
        }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_registry(banks_dir: str | Path) -> tuple[LoadedBank, ...]:
    """Load and SHA-256 verify all fingerprint banks declared in ``registry.json``."""
    root = Path(banks_dir)
    reg_path = root / "registry.json"
    if not reg_path.is_file():
        return ()
    reg = _load_json(reg_path)
    loaded: list[LoadedBank] = []
    for bank_id, cfg in (reg.get("banks") or {}).items():
        q_path = root / cfg["questions_file"]
        f_path = root / cfg["fingerprints_file"]
        if not q_path.is_file() or not f_path.is_file():
            continue
        questions = _load_json(q_path)
        fingerprints = _load_json(f_path)
        expected_hash = fingerprints.get("questions_sha256")
        if expected_hash and digest(questions) != expected_hash:
            raise ValueError(f"Bank '{bank_id}' failed questions_sha256 integrity check")
        model_displays: dict[str, str] = {}
        alias_map: dict[str, str] = {}
        for canonical, meta in (cfg.get("models") or {}).items():
            display = meta.get("display_name") or canonical
            model_displays[canonical] = display
            alias_map[canonical.casefold()] = canonical
            for alias in meta.get("aliases") or []:
                alias_map[str(alias).casefold()] = canonical
        loaded.append(
            LoadedBank(
                bank_id=bank_id,
                provider=cfg.get("provider", bank_id),
                display_name=cfg.get("display_name", bank_id),
                default_rounds=int(cfg.get("default_rounds", 1)),
                max_rounds=int(cfg.get("max_rounds", 1)),
                questions=questions,
                fingerprints=fingerprints,
                model_displays=model_displays,
                alias_to_canonical=alias_map,
            )
        )
    return tuple(loaded)


def _candidate_alias_keys(declared_model: str) -> list[str]:
    raw = (declared_model or "").strip().casefold()
    if not raw:
        return []
    keys: list[str] = []

    def _add(candidate: str) -> None:
        cleaned = candidate.strip()
        if cleaned and cleaned not in keys:
            keys.append(cleaned)

    _add(raw)
    stripped = raw.rsplit("/", 1)[-1]
    _add(stripped)
    untagged = _LEADING_TAG_RE.sub("", stripped).strip()
    if untagged:
        _add(untagged)
        _add(untagged.rsplit("/", 1)[-1])
    for seed in list(keys):
        if " " in seed or "\t" in seed:
            _add(re.sub(r"\s+", "-", seed))
    for seed in list(keys):
        base = seed
        while _TRAILING_ROUTING_RE.search(base):
            base = _TRAILING_ROUTING_RE.sub("", base)
            _add(base)
    return keys


def resolve_bank_model(declared_model: str, banks_dir: str | Path) -> BankMatch | None:
    """Resolve a declared model ID or relay alias to its registered bank and canonical ID."""
    banks = load_registry(Path(banks_dir))
    if not banks:
        return None
    for key in _candidate_alias_keys(declared_model):
        for bank in banks:
            canonical = bank.alias_to_canonical.get(key)
            if canonical and canonical in (bank.fingerprints.get("models") or []):
                return BankMatch(
                    bank=bank,
                    canonical_model=canonical,
                    display_name=bank.model_displays.get(canonical, canonical),
                )
    return None


def list_bank_models(banks_dir: str | Path) -> list[dict[str, Any]]:
    """List registered models grouped by bank without exposing prompts or answer profiles."""
    banks = load_registry(Path(banks_dir))
    groups: list[dict[str, Any]] = []
    for bank in banks:
        fp_models = set(bank.fingerprints.get("models") or [])
        models_in_bank = [m for m in bank.model_displays if m in fp_models]
        aliases_by_canonical: dict[str, list[str]] = {m: [] for m in models_in_bank}
        for alias_key, canonical in bank.alias_to_canonical.items():
            if canonical in aliases_by_canonical and alias_key not in aliases_by_canonical[canonical]:
                aliases_by_canonical[canonical].append(alias_key)
        items = [
            {
                "id": canonical,
                "display_name": bank.model_displays.get(canonical, canonical),
                "aliases": aliases_by_canonical.get(canonical, []),
            }
            for canonical in models_in_bank
        ]
        if items:
            groups.append(
                {
                    "bank_id": bank.bank_id,
                    "provider": bank.provider,
                    "display_name": bank.display_name,
                    "models": items,
                }
            )
    return groups


def inspect_banks(banks_dir: str | Path) -> list[dict[str, Any]]:
    """Return desensitized health and separation metrics for every bank in ``banks_dir``."""
    reports: list[dict[str, Any]] = []
    for bank in load_registry(Path(banks_dir)):
        probes = bank.questions.get("probes") or []
        fp = bank.fingerprints
        profiles = fp.get("profiles") or {}
        weights = fp.get("weights") or {}
        thresholds = fp.get("thresholds") or {}
        pooled = fp.get("pooled_thresholds") or {}
        registered = [m for m in bank.model_displays if m in profiles]
        probe_langs = {p["id"]: str(p.get("language") or "en").lower() for p in probes if p.get("id")}
        active_langs = sorted(set(probe_langs.values()))

        model_rows: list[dict[str, Any]] = []
        for mid in registered:
            prof = profiles[mid]
            cons_vals: list[float] = []
            unanimous = 0
            for p in probes:
                pid = p["id"]
                counts = prof.get(pid) or {}
                tot = sum(counts.values())
                if tot > 0:
                    mx = max(counts.values())
                    cons_vals.append(mx / tot)
                    if mx == tot:
                        unanimous += 1

            peers = [other for other in registered if other != mid]
            nearest_sib = None
            best_ov = -1.0
            for other in peers:
                ovs = []
                for p in probes:
                    pid = p["id"]
                    c1 = prof.get(pid) or {}
                    c2 = (profiles.get(other) or {}).get(pid) or {}
                    t1, t2 = sum(c1.values()), sum(c2.values())
                    if t1 > 0 and t2 > 0:
                        ovs.append(sum(min(c1.get(k, 0) / t1, c2.get(k, 0) / t2) for k in set(c1) | set(c2)))
                if ovs:
                    avg_ov = sum(ovs) / len(ovs)
                    if avg_ov > best_ov:
                        best_ov = avg_ov
                        nearest_sib = {
                            "id": other,
                            "display_name": bank.model_displays.get(other, other),
                            "overlap_pct": round(avg_ov * 100, 1),
                        }

            lang_raw = {l: 0.0 for l in active_langs}
            for p in probes:
                pid = p["id"]
                plang = probe_langs[pid]
                w = float(weights.get(pid, 1.0))
                if peers:
                    c1 = prof.get(pid) or {}
                    t1 = sum(c1.values())
                    seps = []
                    for other in peers:
                        c2 = (profiles.get(other) or {}).get(pid) or {}
                        t2 = sum(c2.values())
                        if t1 > 0 and t2 > 0:
                            ov = sum(min(c1.get(k, 0) / t1, c2.get(k, 0) / t2) for k in set(c1) | set(c2))
                            seps.append(1.0 - ov)
                    lang_raw[plang] += max(sum(seps) / len(seps) if seps else 1.0, 0.05) * w
                else:
                    lang_raw[plang] += w
            tot_l = sum(lang_raw.values()) or 1.0
            lang_pct = {l: round((v / tot_l) * 100, 1) for l, v in lang_raw.items() if v > 0}

            th = thresholds.get(mid) or {}
            pth = pooled.get(mid) or {}
            model_rows.append(
                {
                    "id": mid,
                    "display_name": bank.model_displays.get(mid, mid),
                    "consistency_pct": round((sum(cons_vals) / len(cons_vals)) * 100, 1) if cons_vals else None,
                    "unanimous_probes": unanimous,
                    "total_probes": len(probes),
                    "nearest_sibling": nearest_sib,
                    "language_contribution_pct": lang_pct,
                    "single_ready": bool(th.get("ready")),
                    "pooled_ready": bool(pth.get("ready")),
                }
            )

        reports.append(
            {
                "bank_id": bank.bank_id,
                "provider": bank.provider,
                "display_name": bank.display_name,
                "probe_count": len(probes),
                "languages": active_langs,
                "frozen_at": fp.get("frozen_at"),
                "models": model_rows,
            }
        )
    return reports


def score_multi(library: dict[str, Any], obs_list: list[dict[str, str]]) -> dict[str, Any]:
    """Compute weighted Laplace-smoothed log-likelihood across 1..N observation rounds."""
    models = library["models"]
    weights = library["weights"]
    valid_pairs: list[tuple[str, str]] = []
    for obs in obs_list:
        for key, value in obs.items():
            if value and key in weights:
                valid_pairs.append((key, value))
    min_required = int(library.get("minimum_answers", 6)) * max(1, len(obs_list))
    if len(valid_pairs) < min_required or len(models) < 2:
        return {
            "answered": len(valid_pairs),
            "nearest": None,
            "runner_up": None,
            "margin": None,
            "known_fraction": {},
            "scores": {},
        }
    scores: dict[str, float] = {}
    known: dict[str, float] = {}
    total_weight = sum(weights[key] for key, _ in valid_pairs)
    for model in models:
        total_score = 0.0
        observed_weight = 0.0
        profile = library["profiles"][model]
        for key, answer in valid_pairs:
            counts = profile[key]
            vocab = library["vocab_sizes"][key]
            probability = (counts.get(answer, 0) + 0.5) / (sum(counts.values()) + 0.5 * (vocab + 1))
            total_score += weights[key] * log(probability)
            observed_weight += weights[key] * (answer in counts)
        scores[model] = total_score / total_weight
        known[model] = observed_weight / total_weight
    ranked = sorted(models, key=lambda m: (-scores[m], m))
    first, second = ranked[0], ranked[1]
    margin = scores[first] - scores[second]
    nearest = first if margin > 1e-12 else None
    return {
        "answered": len(valid_pairs),
        "nearest": nearest,
        "runner_up": second if nearest is not None else None,
        "margin": margin,
        "known_fraction": known,
        "scores": scores,
    }


def classify_evidence(library: dict[str, Any], evidence: dict[str, Any], threshold_key: str = "thresholds") -> str | None:
    """Apply strict triple-gate verification (margin, score floor, known-vocabulary floor)."""
    nearest = evidence.get("nearest")
    margin = evidence.get("margin")
    if nearest is None or margin is None:
        return None
    table = library.get(threshold_key) or {}
    threshold = table.get(nearest)
    if not threshold or not threshold.get("ready"):
        return None
    if abs(margin) < float(threshold["margin"]):
        return None
    score_floor = threshold.get("score_floor")
    if score_floor is not None and evidence["scores"][nearest] < float(score_floor):
        return None
    if evidence["known_fraction"][nearest] < float(threshold["minimum_known"]):
        return None
    return nearest


def classify_with_tier(
    library: dict[str, Any],
    evidence: dict[str, Any],
    declared_canonical: str,
    threshold_key: str = "thresholds",
) -> tuple[str | None, str | None]:
    """Two-tier verification decision:

    1. ``strict``: Passes official-direct calibrated gates (can confirm a match or raise a mismatch).
    2. ``relay``: Proxy-compatible pass when ``nearest == declared_canonical``, the threshold
       entry is ``ready``, and relaxed anti-spoof floors still hold. Never raises a mismatch.
    """
    strict_verdict = classify_evidence(library, evidence, threshold_key)
    if strict_verdict is not None:
        return strict_verdict, "strict"

    nearest = evidence.get("nearest")
    margin = evidence.get("margin")
    if nearest != declared_canonical or margin is None:
        return None, None
    table = library.get(threshold_key) or {}
    threshold = table.get(declared_canonical)
    if not threshold or not threshold.get("ready"):
        return None, None

    strict_margin = float(threshold["margin"])
    relay_margin = min(strict_margin, max(RELAY_MIN_MARGIN, min(RELAY_MAX_MARGIN, strict_margin * 0.65)))
    if abs(margin) < relay_margin:
        return None, None

    strict_known = float(threshold["minimum_known"])
    relay_known = min(strict_known, max(RELAY_MIN_KNOWN, strict_known - RELAY_KNOWN_SLACK))
    if evidence["known_fraction"][declared_canonical] < relay_known:
        return None, None

    score_floor = threshold.get("score_floor")
    if score_floor is not None:
        strict_score = float(score_floor)
        relay_floor = min(strict_score, max(RELAY_SCORE_FLOOR, strict_score - RELAY_SCORE_SLACK))
    else:
        relay_floor = RELAY_SCORE_FLOOR
    if evidence["scores"][declared_canonical] < relay_floor:
        return None, None

    return declared_canonical, "relay"


def _build_request_kwargs(bank_request: dict[str, Any], declared_model: str) -> tuple[int, float | None, dict[str, Any]]:
    max_tokens = int(bank_request.get("max_tokens", 1024))
    temperature = bank_request.get("temperature", None)
    extra: dict[str, Any] = {"model": declared_model}
    if "thinking" in bank_request:
        extra["thinking"] = bank_request["thinking"]
    if "reasoning_effort" in bank_request:
        extra["reasoning_effort"] = bank_request["reasoning_effort"]
    return max_tokens, temperature, extra


async def _query_single_round(
    client,
    declared_model: str,
    probes: list[dict[str, Any]],
    bank_request: dict[str, Any],
    *,
    concurrency: int,
    per_request_timeout_s: float,
    deadline: float,
) -> tuple[dict[str, str], int, str | None]:
    max_tokens, temperature, extra = _build_request_kwargs(bank_request, declared_model)
    sem = asyncio.Semaphore(max(1, concurrency))
    rate_limited = 0
    consecutive_429 = 0
    first_error: str | None = None
    stopped = False
    cooldown_until = 0.0
    answers: dict[str, str] = {}

    async def ask_one(probe: dict[str, Any]) -> None:
        nonlocal rate_limited, consecutive_429, first_error, stopped, cooldown_until
        pid = probe["id"]
        max_attempts = len(RATE_LIMIT_RETRY_DELAYS) + 1
        for attempt in range(max_attempts):
            if stopped:
                answers[pid] = ""
                return
            loop = asyncio.get_running_loop()
            now = loop.time()
            if cooldown_until > now:
                wait_s = min(cooldown_until - now, max(0.0, deadline - now - 1.5))
                if wait_s > 0:
                    await asyncio.sleep(wait_s)
            async with sem:
                if stopped:
                    answers[pid] = ""
                    return
                now = loop.time()
                if cooldown_until > now:
                    wait_s = min(cooldown_until - now, max(0.0, deadline - now - 1.5))
                    if wait_s > 0:
                        await asyncio.sleep(wait_s)
                remaining = deadline - loop.time()
                if remaining <= 1.5:
                    stopped = True
                    first_error = first_error or "probe_deadline"
                    answers[pid] = ""
                    return
                req_timeout = min(per_request_timeout_s, remaining)
                try:
                    async with async_timeout(req_timeout):
                        resp = await client.complete(
                            [{"role": "user", "content": probe["prompt"]}],
                            max_tokens=max_tokens,
                            temperature=temperature,
                            extra=extra,
                        )
                    consecutive_429 = 0
                    stop_reason = resp.get("stop_reason")
                    stop_norm = stop_reason.casefold() if isinstance(stop_reason, str) else stop_reason
                    if stop_norm in ("stop", "end_turn", "completed", "eos", None) and not resp.get("refused"):
                        answers[pid] = normalize_answer(resp.get("text"))
                    else:
                        answers[pid] = ""
                        if resp.get("refused"):
                            first_error = first_error or "safety_refusal"
                        elif stop_norm in ("length", "max_tokens", "max_output_tokens"):
                            first_error = first_error or "output_budget_exhausted"
                    return
                except TimeoutError:
                    answers[pid] = ""
                    first_error = first_error or "probe_timeout"
                    return
                except ProtocolError as exc:
                    answers[pid] = ""
                    status = getattr(exc, "status", None)
                    if status == 429:
                        first_error = "rate_limited"
                        consecutive_429 += 1
                        if consecutive_429 >= RATE_LIMIT_STOP_THRESHOLD * 2:
                            rate_limited = max(rate_limited, RATE_LIMIT_STOP_THRESHOLD)
                            stopped = True
                            return
                        if attempt < len(RATE_LIMIT_RETRY_DELAYS):
                            delay = RATE_LIMIT_RETRY_DELAYS[attempt]
                            now_after = loop.time()
                            if deadline - now_after > delay + 2.0:
                                cooldown_until = max(cooldown_until, now_after + delay)
                                continue
                        rate_limited += 1
                        if rate_limited >= RATE_LIMIT_STOP_THRESHOLD:
                            stopped = True
                        return
                    if status in (401, 403):
                        first_error = first_error or "upstream_rejected"
                    elif status in (400, 404, 422):
                        first_error = first_error or "unsupported_request"
                    else:
                        first_error = first_error or "upstream"
                    return
                except Exception:
                    answers[pid] = ""
                    first_error = first_error or "transport"
                    return

    tasks = [asyncio.create_task(ask_one(probe)) for probe in probes]
    try:
        remaining = max(0.0, deadline - asyncio.get_running_loop().time())
        _, pending = await asyncio.wait(tasks, timeout=remaining)
        for task in pending:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    return answers, rate_limited, first_error


def _display_name(bank: LoadedBank, model_id: str | None) -> str | None:
    if not model_id:
        return None
    return bank.model_displays.get(model_id, model_id.rsplit("/", 1)[-1])


def _finalize_outcome(
    match: BankMatch,
    evidence: dict[str, Any],
    verdict: str | None,
    *,
    rounds_executed: int,
    mode: str,
    match_tier: str | None = None,
    error_code: str | None,
    rate_limited: bool,
) -> FingerprintOutcome:
    bank = match.bank
    nearest = evidence.get("nearest")
    nearest_disp = _display_name(bank, nearest)
    matched_disp = _display_name(bank, verdict)
    target_for_stats = verdict or nearest or match.canonical_model
    known = (evidence.get("known_fraction") or {}).get(target_for_stats)
    score = (evidence.get("scores") or {}).get(target_for_stats)
    margin = evidence.get("margin")
    planned = len(bank.questions.get("probes") or [])

    if verdict == match.canonical_model:
        if match_tier == "relay":
            summary = (
                f"Behavioral fingerprint matches {match.display_name} with minor proxy/parameter drift "
                f"({evidence['answered']} valid answers across {rounds_executed} round(s))."
            )
        else:
            summary = (
                f"Behavioral fingerprint closely matches official {match.display_name} reference "
                f"({evidence['answered']} valid answers across {rounds_executed} round(s))."
            )
        status = "matched"
    elif verdict is not None:
        summary = (
            f"Behavioral fingerprint strongly matches {matched_disp} instead of declared {match.display_name} "
            f"({evidence['answered']} valid answers across {rounds_executed} round(s))."
        )
        status = "mismatch"
    else:
        if rate_limited:
            summary = "Verification hit upstream rate limits before collecting enough valid answers."
        elif evidence.get("answered", 0) < int(bank.fingerprints.get("minimum_answers", 6)):
            summary = "Insufficient valid short-answer responses (timeouts, truncation, or refusals)."
        elif nearest_disp:
            summary = (
                f"Behavioral fingerprint did not meet acceptance thresholds (nearest reference: {nearest_disp}); "
                "may reflect parameter overrides, prompt injection, or an out-of-bank model."
            )
        else:
            summary = "Insufficient behavioral fingerprint evidence to reach a conclusion."
        status = "insufficient"

    return FingerprintOutcome(
        status=status,
        bank_id=bank.bank_id,
        bank_display=bank.display_name,
        declared_canonical=match.canonical_model,
        declared_display=match.display_name,
        matched_model=verdict,
        matched_display=matched_disp,
        nearest_model=nearest,
        nearest_display=nearest_disp,
        runner_up_model=evidence.get("runner_up"),
        rounds_executed=rounds_executed,
        answered=int(evidence.get("answered", 0)),
        planned_per_round=planned,
        margin=margin,
        known_fraction=known,
        score=score,
        mode=mode,
        match_tier=match_tier if status == "matched" else ("strict" if status == "mismatch" else None),
        error_code=error_code if status == "insufficient" else None,
        rate_limited=rate_limited,
        summary=summary,
    )


async def run_fingerprint_quiz(
    client,
    declared_model: str,
    banks_dir: str | Path,
    *,
    target_model: str | None = None,
    settings: Settings | None = None,
    deadline: float | None = None,
) -> FingerprintOutcome:
    """Run adaptive L2 behavioral fingerprint verification against a local read-only bank."""
    cfg = settings or get_settings()
    lookup_name = (target_model or "").strip() or declared_model
    match = resolve_bank_model(lookup_name, banks_dir=Path(banks_dir))
    if match is None:
        return FingerprintOutcome(
            status="not_applicable",
            summary=f"Model '{lookup_name}' is not registered in {banks_dir}.",
        )

    bank = match.bank
    library = bank.fingerprints
    probes = bank.questions.get("probes") or []
    bank_request = bank.questions.get("request") or {}
    now_mono = asyncio.get_running_loop().time()
    effective_deadline = (
        min(deadline, now_mono + cfg.FINGERPRINT_TIMEOUT_S)
        if deadline is not None
        else now_mono + cfg.FINGERPRINT_TIMEOUT_S
    )

    rounds_obs: list[dict[str, str]] = []
    total_429 = 0
    last_error: str | None = None

    obs1, rl1, err1 = await _query_single_round(
        client,
        declared_model,
        probes,
        bank_request,
        concurrency=cfg.CONCURRENCY,
        per_request_timeout_s=cfg.REQUEST_TIMEOUT_S,
        deadline=effective_deadline,
    )
    rounds_obs.append(obs1)
    total_429 += rl1
    last_error = err1 or last_error

    ev1 = score_multi(library, rounds_obs)
    verdict1, tier1 = classify_with_tier(library, ev1, match.canonical_model, "thresholds")

    has_pooled = bool(library.get("pooled_thresholds")) and bank.max_rounds > 1
    if verdict1 is not None or not has_pooled:
        return _finalize_outcome(
            match,
            ev1,
            verdict1,
            rounds_executed=1,
            mode="single",
            match_tier=tier1,
            error_code=last_error,
            rate_limited=total_429 >= RATE_LIMIT_STOP_THRESHOLD,
        )

    weights = library["weights"]
    min_per_round = int(library.get("minimum_answers", 6))
    if total_429 >= RATE_LIMIT_STOP_THRESHOLD or ev1.get("answered", 0) < min_per_round:
        return _finalize_outcome(
            match,
            ev1,
            None,
            rounds_executed=1,
            mode="single",
            match_tier=None,
            error_code=last_error,
            rate_limited=total_429 >= RATE_LIMIT_STOP_THRESHOLD,
        )

    for _ in range(2, bank.max_rounds + 1):
        remaining = effective_deadline - asyncio.get_running_loop().time()
        if remaining < 8.0 or total_429 >= RATE_LIMIT_STOP_THRESHOLD:
            break
        obs_r, rl_r, err_r = await _query_single_round(
            client,
            declared_model,
            probes,
            bank_request,
            concurrency=cfg.CONCURRENCY,
            per_request_timeout_s=cfg.REQUEST_TIMEOUT_S,
            deadline=effective_deadline,
        )
        rounds_obs.append(obs_r)
        total_429 += rl_r
        last_error = err_r or last_error

    valid_rounds = [
        obs for obs in rounds_obs
        if sum(1 for k, v in obs.items() if v and k in weights) >= min_per_round
    ]
    if len(valid_rounds) >= 2:
        pooled_ev = score_multi(library, valid_rounds)
        pooled_verdict, pooled_tier = classify_with_tier(
            library, pooled_ev, match.canonical_model, "pooled_thresholds"
        )
        return _finalize_outcome(
            match,
            pooled_ev,
            pooled_verdict,
            rounds_executed=len(valid_rounds),
            mode="pooled",
            match_tier=pooled_tier,
            error_code=last_error,
            rate_limited=total_429 >= RATE_LIMIT_STOP_THRESHOLD,
        )

    return _finalize_outcome(
        match,
        ev1,
        None,
        rounds_executed=len(rounds_obs),
        mode="single",
        match_tier=None,
        error_code=last_error or "probe_deadline",
        rate_limited=total_429 >= RATE_LIMIT_STOP_THRESHOLD,
    )


def run_demo_quiz() -> dict[str, Any]:
    """Run an offline, zero-key simulation illustrating strict, relay, and mismatch verdicts."""
    probes = [
        {"id": f"p{i}", "language": lang, "prompt": f"synthetic demo probe {i}"}
        for i, lang in enumerate(("zh", "zh", "en", "en", "ru", "ru", "ar", "ar"), 1)
    ]
    alpha_ans = {f"p{i}": f"alpha_{i}" for i in range(1, 9)}
    beta_ans = {f"p{i}": f"beta_{i}" for i in range(1, 9)}
    library: dict[str, Any] = {
        "models": ["synthetic/model-alpha", "synthetic/model-beta"],
        "profiles": {
            "synthetic/model-alpha": {k: {v: 5} for k, v in alpha_ans.items()},
            "synthetic/model-beta": {k: {v: 5} for k, v in beta_ans.items()},
        },
        "weights": {f"p{i}": 1.5 for i in range(1, 9)},
        "vocab_sizes": {f"p{i}": 2 for i in range(1, 9)},
        "minimum_answers": 6,
        "thresholds": {
            "synthetic/model-alpha": {"ready": True, "margin": 0.40, "minimum_known": 0.85, "score_floor": -0.60},
            "synthetic/model-beta": {"ready": True, "margin": 0.40, "minimum_known": 0.85, "score_floor": -0.60},
        },
        "pooled_thresholds": {},
    }
    bank = LoadedBank(
        bank_id="synthetic_demo",
        provider="synthetic",
        display_name="Synthetic Offline Demo Bank",
        default_rounds=1,
        max_rounds=1,
        questions={"request": {"temperature": 0, "max_tokens": 256}, "probes": probes},
        fingerprints=library,
        model_displays={
            "synthetic/model-alpha": "Model Alpha (Synthetic)",
            "synthetic/model-beta": "Model Beta (Synthetic)",
        },
        alias_to_canonical={
            "synthetic/model-alpha": "synthetic/model-alpha",
            "synthetic/model-beta": "synthetic/model-beta",
        },
    )
    match = BankMatch(bank=bank, canonical_model="synthetic/model-alpha", display_name="Model Alpha (Synthetic)")

    scenarios = {
        "strict_official_match": dict(alpha_ans),
        "relay_minor_drift": {**alpha_ans, "p2": "unseen_drift_word", "p6": "another_drift_word"},
        "substituted_model_mismatch": dict(beta_ans),
    }
    outputs: dict[str, Any] = {}
    for label, obs in scenarios.items():
        ev = score_multi(library, [obs])
        verdict, tier = classify_with_tier(library, ev, match.canonical_model, "thresholds")
        outcome = _finalize_outcome(
            match, ev, verdict, rounds_executed=1, mode="single", match_tier=tier, error_code=None, rate_limited=False
        )
        outputs[label] = outcome.to_public_dict()
    return {
        "mode": "offline_synthetic_demo",
        "note": "Zero API calls made. Illustrates L2 weighted log-likelihood verdicts on synthetic profiles.",
        "scenarios": outputs,
    }
