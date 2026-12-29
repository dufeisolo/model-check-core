"""End-to-end L2 fingerprint bank building pipeline (collect / select / freeze / validate).

Reuses the multi-protocol ``ApiClient`` so developers can collect official
baselines directly from OpenAI (Chat / Responses), Anthropic (Messages),
Google Gemini OpenAI-compatible endpoints, OpenRouter provider-pinned endpoints,
or local vLLM / Ollama servers.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import combinations
import json
from math import sqrt
import os
from pathlib import Path
import random
from statistics import mean
import time
from typing import Any

from model_check.clients import ApiClient, ProtocolError
from model_check.config import Settings, async_timeout
from model_check.fingerprint import (
    classify_evidence,
    digest,
    normalize_answer,
    score_multi,
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@contextmanager
def _file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        if not handle.tell():
            handle.write(b"\x00")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Journal is currently locked by another process: {lock_path}") from exc
        yield


def read_journal(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError(f"Incomplete trailing line in journal file: {path}")
    return [json.loads(line) for line in raw.splitlines() if line]


def append_row(handle, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def latest_samples(journal: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the most recent sample per (split, batch, model, probe) for resumable runs."""
    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in journal:
        if row.get("event") != "sample":
            continue
        key = (row["split"], row["batch"], row["model"], row["probe"])
        latest[key] = row
    return list(latest.values())


def _group_split(
    samples: list[dict[str, Any]],
    models: list[str],
    probe_ids: list[str],
    split: str,
    batches: list[str] | None = None,
) -> tuple[dict[tuple[str, str], dict[str, str]], list[str]]:
    relevant = [r for r in samples if r["split"] == split and r["model"] in models and r["probe"] in probe_ids]
    found_batches = sorted({r["batch"] for r in relevant})
    use_batches = batches or found_batches
    if not use_batches:
        raise ValueError(f"No valid samples found in journal for split='{split}'")
    grouped: dict[tuple[str, str], dict[str, str]] = {(b, m): {} for b in use_batches for m in models}
    for row in relevant:
        key = (row["batch"], row["model"])
        if key in grouped:
            grouped[key][row["probe"]] = normalize_answer(row.get("answer") or row.get("content"))
    return grouped, use_batches


async def collect_samples(
    *,
    catalog_path: Path,
    probes_path: Path,
    journal_path: Path,
    split: str,
    api_key: str,
    rounds: int = 3,
    start_batch: int = 1,
    batch_prefix: str = "b",
    only_models: list[str] | None = None,
    concurrency: int = 3,
    timeout_s: float = 60.0,
    pause_s: float = 0.0,
    seed: int = 42,
    retry_errors: bool = False,
    allow_private_network: bool = False,
    trust_env_proxy: bool = False,
    public_mode: bool = False,
    transport=None,
) -> dict[str, Any]:
    """Collect multi-round reference samples into a resumable JSONL journal."""
    catalog = load_json(catalog_path)
    probes_doc = load_json(probes_path)
    base_url = str(catalog["official_base_url"])
    request_cfg = probes_doc.get("request") or catalog.get("request") or {"max_tokens": 1024}
    extra_body = catalog.get("extra_body") or {}
    protocol_override = catalog.get("protocol")
    models = [m["id"] for m in catalog["models"]]
    if only_models:
        wanted = set(only_models)
        models = [m for m in models if m in wanted]
        if not models:
            raise ValueError("None of the specified --models exist in catalog")
    probes = probes_doc["probes"]
    batches = [f"{batch_prefix}{i:02d}" for i in range(start_batch, start_batch + rounds)]

    max_tokens = int(request_cfg.get("max_tokens", 1024))
    temperature = request_cfg.get("temperature", None)
    base_extra: dict[str, Any] = {}
    if "thinking" in request_cfg:
        base_extra["thinking"] = request_cfg["thinking"]
    if "reasoning_effort" in request_cfg:
        base_extra["reasoning_effort"] = request_cfg["reasoning_effort"]

    meta = {
        "event": "meta",
        "base_url": base_url,
        "bank_id": catalog.get("bank_id", "custom"),
        "request_sha256": digest(request_cfg),
    }

    with _file_lock(journal_path.with_suffix(".lock")):
        existing = read_journal(journal_path)
        done: set[tuple[str, str, str, str]] = set()
        for row in latest_samples(existing):
            if not retry_errors or not row.get("error"):
                done.add((row["split"], row["batch"], row["model"], row["probe"]))
        todo = [
            (batch, model, probe)
            for batch in batches
            for model in models
            for probe in probes
            if (split, batch, model, probe["id"]) not in done
        ]
        random.Random(seed).shuffle(todo)
        completed = 0
        errors = 0
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        write_lock = asyncio.Lock()

        with journal_path.open("a", encoding="utf-8") as handle:
            if not existing:
                append_row(handle, meta)
            if todo:
                sem = asyncio.Semaphore(max(1, concurrency))
                client_settings = Settings(TIMEOUT_S=timeout_s, REQUEST_TIMEOUT_S=timeout_s, CONCURRENCY=concurrency)
                async with ApiClient(
                    base_url,
                    api_key,
                    default_model=models[0],
                    extra_body=extra_body,
                    public_mode=public_mode,
                    allow_private_network=allow_private_network,
                    trust_env_proxy=trust_env_proxy,
                    protocol=protocol_override,
                    transport=transport,
                    settings=client_settings,
                    timeout_s=timeout_s,
                ) as client:
                    async def sample_one(batch: str, model: str, probe: dict[str, Any]) -> None:
                        nonlocal completed, errors
                        async with sem:
                            started = time.monotonic()
                            res: dict[str, Any] = {}
                            try:
                                async with async_timeout(timeout_s):
                                    resp = await client.complete(
                                        [{"role": "user", "content": probe["prompt"]}],
                                        max_tokens=max_tokens,
                                        temperature=temperature,
                                        extra={**base_extra, "model": model},
                                    )
                                stop = resp.get("stop_reason")
                                stop_norm = stop.casefold() if isinstance(stop, str) else stop
                                raw_content = str(resp.get("text") or "")
                                answer = (
                                    normalize_answer(raw_content)
                                    if stop_norm in ("stop", "end_turn", "completed", "eos", None) and not resp.get("refused")
                                    else ""
                                )
                                res.update(
                                    content=raw_content,
                                    finish_reason=stop,
                                    answer=answer,
                                    usage={"in": resp.get("usage_in", 0), "out": resp.get("usage_out", 0)},
                                )
                                if not answer:
                                    res["error"] = "empty" if stop_norm in ("stop", "end_turn", "completed", "eos", None) else f"finish:{stop}"
                            except ProtocolError as exc:
                                res["error"] = f"HTTP {exc.status}" if exc.status else "ProtocolError"
                                res["detail"] = str(exc)[:240]
                            except TimeoutError:
                                res["error"] = "TimeoutError"
                            except Exception as exc:
                                res["error"] = type(exc).__name__
                            res["seconds"] = round(time.monotonic() - started, 3)

                            row = {
                                "event": "sample",
                                "at": now_iso(),
                                "split": split,
                                "batch": batch,
                                "model": model,
                                "probe": probe["id"],
                                **res,
                            }
                            async with write_lock:
                                append_row(handle, row)
                                completed += 1
                                if res.get("error"):
                                    errors += 1
                            if pause_s > 0:
                                await asyncio.sleep(pause_s)

                    await asyncio.gather(*(sample_one(b, m, p) for b, m, p in todo))

    return {
        "journal": str(journal_path),
        "split": split,
        "batches": batches,
        "models": len(models),
        "probes": len(probes),
        "newly_collected": completed,
        "errors": errors,
    }


def select_probes(
    *,
    catalog_path: Path,
    probes_path: Path,
    journal_path: Path,
    output_path: Path,
    target: int = 16,
    min_per_language: int = 2,
) -> dict[str, Any]:
    """Select high-discrimination probes via two-stage submodular greedy optimization."""
    catalog = load_json(catalog_path)
    probes_doc = load_json(probes_path)
    models = [m["id"] for m in catalog["models"]]
    if len(models) < 2:
        raise ValueError("Probe selection requires at least 2 models in the catalog")
    all_probes = probes_doc["probes"]
    probe_ids = [p["id"] for p in all_probes]
    samples = latest_samples(read_journal(journal_path))
    fit, fit_batches = _group_split(samples, models, probe_ids, split="fit")
    pairs = list(combinations(models, 2))
    pair_keys = [f"{a}__vs__{b}" for a, b in pairs]

    quality: dict[str, dict[str, Any]] = {}
    for probe in all_probes:
        pid = probe["id"]
        dists, stabs, raw_counts = {}, {}, {}
        for model in models:
            counts = Counter(ans[pid] for (_, lbl), ans in fit.items() if lbl == model and ans.get(pid))
            raw_counts[model] = dict(counts)
            size = sum(counts.values())
            agreement = sum(n * (n - 1) for n in counts.values()) / (size * (size - 1)) if size >= 2 else 0.0
            stabs[model] = agreement * size / len(fit_batches)
            dists[model] = {a: c / size for a, c in counts.items()} if size else {}
        pair_ov, pair_sep = {}, {}
        for (a, b), pk in zip(pairs, pair_keys):
            ov = sum(v * dists[b].get(ans, 0.0) for ans, v in dists[a].items())
            pair_ov[pk] = ov
            pair_sep[pk] = max(0.0, 0.5 * (stabs[a] + stabs[b]) - ov)
        quality[pid] = {
            "language": probe["language"],
            "stability": mean(stabs.values()),
            "mean_overlap": mean(pair_ov.values()),
            "mean_separation": mean(pair_sep.values()),
            "max_pair_separation": max(pair_sep.values()),
            "pairwise_overlap": pair_ov,
            "pairwise_separation": pair_sep,
            "counts": raw_counts,
        }

    target_n = min(target, len(all_probes))
    coverage = {pk: 0.0 for pk in pair_keys}
    lang_counts: Counter[str] = Counter()
    chosen_ids: list[str] = []
    remaining = set(probe_ids)
    langs = {p["language"] for p in all_probes}
    phase1_target = min(target_n, len(langs) * min_per_language)

    for phase_target, enforce_lang_cap in ((phase1_target, True), (target_n, False)):
        while len(chosen_ids) < phase_target and remaining:
            best_id = None
            best_key = (-1.0, -1.0, -1.0)
            for pid in sorted(remaining):
                lang = quality[pid]["language"]
                if enforce_lang_cap and lang_counts[lang] >= min_per_language:
                    continue
                seps = quality[pid]["pairwise_separation"]
                gain = sum(sqrt(coverage[pk] + seps[pk]) - sqrt(coverage[pk]) for pk in pair_keys)
                key = (gain, quality[pid]["mean_separation"], quality[pid]["stability"])
                if best_id is None or key > best_key:
                    best_id, best_key = pid, key
            if best_id is None:
                break
            chosen_ids.append(best_id)
            remaining.remove(best_id)
            lang_counts[quality[best_id]["language"]] += 1
            for pk in pair_keys:
                coverage[pk] += quality[best_id]["pairwise_separation"][pk]

    chosen_set = set(chosen_ids)
    selected = [p for p in all_probes if p["id"] in chosen_set]
    request_cfg = probes_doc.get("request") or catalog.get("request") or {"max_tokens": 1024}
    write_json(output_path, {"request": request_cfg, "probes": selected})
    weakest = sorted(pair_keys, key=lambda pk: coverage[pk])[:5]
    return {
        "output": str(output_path),
        "selected_count": len(selected),
        "language_counts": dict(lang_counts),
        "selected_ids": [p["id"] for p in selected],
        "weakest_pairs": {pk: round(coverage[pk], 4) for pk in weakest},
    }


def _calibrate_table(
    score_list: list[tuple[str, dict[str, Any]]],
    models: list[str],
    total_cal: int,
    *,
    min_margin_floor: float,
    known_slack: float,
    score_slack: float,
    margin_ratio: float,
) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for model in models:
        own = [res for actual, res in score_list if actual == model and res.get("nearest") == model]
        min_known = max(0.5, min((res["known_fraction"][model] for res in own), default=0.5) - known_slack)
        score_floor = min((res["scores"][model] for res in own), default=-1.0) - score_slack
        min_own_margin = min((res["margin"] for res in own), default=0.0)
        highest_impostor = max(
            (
                res["margin"]
                for actual, res in score_list
                if actual != model
                and res.get("nearest") == model
                and res["known_fraction"][model] >= min_known
            ),
            default=0.0,
        )
        margin = max(min_margin_floor, highest_impostor + 0.05, margin_ratio * min_own_margin)
        accepted = sum(
            res["margin"] >= margin
            and res["known_fraction"][model] >= min_known
            and res["scores"][model] >= score_floor
            for res in own
        )
        ready_needed = max(1, total_cal - 1) if total_cal >= 3 else total_cal
        table[model] = {
            "ready": accepted >= ready_needed and total_cal > 0,
            "margin": margin,
            "minimum_known": min_known,
            "score_floor": score_floor,
            "official_calibration_accepted": accepted,
            "official_calibration_total": total_cal,
        }
    return table


def freeze_bank(
    *,
    catalog_path: Path,
    selected_path: Path,
    fit_journal_path: Path,
    cal_journal_path: Path | None,
    out_dir: Path,
    pool_rounds: int = 3,
    minimum_answers: int | None = None,
) -> dict[str, Any]:
    """Freeze calibrated ``questions.json`` and ``fingerprints.json`` from fit + calibration journals."""
    catalog = load_json(catalog_path)
    selected_doc = load_json(selected_path)
    models = [m["id"] for m in catalog["models"]]
    if len(models) < 2:
        raise ValueError("Freezing a fingerprint bank requires at least 2 models")
    probes = selected_doc["probes"]
    ids = [p["id"] for p in probes]
    request_cfg = selected_doc.get("request") or catalog.get("request") or {"max_tokens": 1024}

    fit_samples = latest_samples(read_journal(fit_journal_path))
    cal_samples = latest_samples(read_journal(cal_journal_path or fit_journal_path))
    fit, fit_batches = _group_split(fit_samples, models, ids, split="fit")
    cal, cal_batches = _group_split(cal_samples, models, ids, split="calibration")

    profiles = {
        model: {
            pid: dict(Counter(ans[pid] for (_, lbl), ans in fit.items() if lbl == model and ans.get(pid)))
            for pid in ids
        }
        for model in models
    }
    pairs = list(combinations(models, 2))
    weights: dict[str, float] = {}
    for pid in ids:
        dists, stabs = {}, {}
        for model in models:
            counts = profiles[model][pid]
            size = sum(counts.values())
            agreement = sum(n * (n - 1) for n in counts.values()) / (size * (size - 1)) if size >= 2 else 0.0
            stabs[model] = agreement * size / len(fit_batches)
            dists[model] = {a: c / size for a, c in counts.items()} if size else {}
        seps = [
            max(0.0, 0.5 * (stabs[a] + stabs[b]) - sum(v * dists[b].get(ans, 0.0) for ans, v in dists[a].items()))
            for a, b in pairs
        ]
        weights[pid] = 0.25 + mean(seps) + 0.5 * max(seps)

    vocab_sizes = {pid: len(set().union(*(profiles[m][pid] for m in models))) for pid in ids}
    questions_payload = {"request": request_cfg, "probes": probes}
    min_answers = minimum_answers or max(6, round(len(ids) * 0.75))
    library: dict[str, Any] = {
        "models": models,
        "profiles": profiles,
        "weights": weights,
        "vocab_sizes": vocab_sizes,
        "questions_sha256": digest(questions_payload),
        "frozen_at": now_iso(),
        "minimum_answers": min_answers,
        "recommended_rounds": pool_rounds if pool_rounds > 1 else 1,
        "thresholds": {},
        "pooled_thresholds": {},
    }

    cal_scores = [(actual, score_multi(library, [ans])) for (_, actual), ans in cal.items()]
    library["thresholds"] = _calibrate_table(
        cal_scores, models, len(cal_batches), min_margin_floor=0.10, known_slack=0.06, score_slack=0.14, margin_ratio=0.45
    )

    if pool_rounds > 1 and len(cal_batches) >= pool_rounds:
        pooled_combos = list(combinations(cal_batches, pool_rounds))
        pooled_scores = [
            (model, score_multi(library, [cal[(b, model)] for b in combo]))
            for model in models
            for combo in pooled_combos
        ]
        library["pooled_thresholds"] = _calibrate_table(
            pooled_scores,
            models,
            len(pooled_combos),
            min_margin_floor=0.05,
            known_slack=0.05,
            score_slack=0.12,
            margin_ratio=0.50,
        )

    write_json(out_dir / "questions.json", questions_payload)
    write_json(out_dir / "fingerprints.json", library)
    return {
        "out_dir": str(out_dir),
        "questions_sha256": library["questions_sha256"],
        "models": models,
        "probe_count": len(ids),
        "single_ready": {m: t["ready"] for m, t in library["thresholds"].items()},
        "pooled_ready": {m: t["ready"] for m, t in library["pooled_thresholds"].items()},
    }


def validate_bank(
    *,
    questions_path: Path,
    library_path: Path,
    journal_path: Path,
    split: str = "blind",
    pool_rounds: int = 3,
) -> dict[str, Any]:
    """Validate a frozen bank on independent blind or out-of-bank negative journals."""
    questions = load_json(questions_path)
    library = load_json(library_path)
    if digest(questions) != library.get("questions_sha256"):
        raise ValueError("questions.json and fingerprints.json questions_sha256 mismatch")
    ids = [p["id"] for p in questions["probes"]]
    models = library["models"]
    samples = latest_samples(read_journal(journal_path))

    report: dict[str, Any] = {}
    if split == "negative":
        neg_models = sorted({r["model"] for r in samples if r["split"] == "negative"})
        neg, batches = _group_split(samples, neg_models, ids, split="negative")
        single_fp = sum(
            classify_evidence(library, score_multi(library, [ans]), "thresholds") is not None
            for ans in neg.values()
        )
        report["negative_single"] = {"total": len(neg), "false_accepts": single_fp}
        if library.get("pooled_thresholds") and len(batches) >= pool_rounds:
            combos = list(combinations(batches, pool_rounds))
            pooled_fp = sum(
                classify_evidence(library, score_multi(library, [neg[(b, m)] for b in c]), "pooled_thresholds") is not None
                for m in neg_models
                for c in combos
            )
            report["negative_pooled"] = {"total": len(neg_models) * len(combos), "false_accepts": pooled_fp}
        return report

    blind, batches = _group_split(samples, models, ids, split=split)
    single_top1 = single_strict = single_wrong = 0
    for (_, actual), ans in blind.items():
        ev = score_multi(library, [ans])
        verdict = classify_evidence(library, ev, "thresholds")
        if ev.get("nearest") == actual:
            single_top1 += 1
        if verdict == actual:
            single_strict += 1
        elif verdict is not None:
            single_wrong += 1
    report["single"] = {
        "total": len(blind),
        "top1_hits": single_top1,
        "strict_accepted": single_strict,
        "false_identifications": single_wrong,
    }
    if library.get("pooled_thresholds") and len(batches) >= pool_rounds:
        combos = list(combinations(batches, pool_rounds))
        p_top1 = p_strict = p_wrong = 0
        for model in models:
            for c in combos:
                ev = score_multi(library, [blind[(b, model)] for b in c])
                verdict = classify_evidence(library, ev, "pooled_thresholds")
                if ev.get("nearest") == model:
                    p_top1 += 1
                if verdict == model:
                    p_strict += 1
                elif verdict is not None:
                    p_wrong += 1
        report["pooled"] = {
            "rounds": pool_rounds,
            "total": len(models) * len(combos),
            "top1_hits": p_top1,
            "strict_accepted": p_strict,
            "false_identifications": p_wrong,
        }
    return report
