"""Offline tests for L2 behavioral fingerprint scoring, tamper detection, and quiz engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_check.clients import ProtocolError
from model_check.config import Settings
from model_check.fingerprint import (
    classify_with_tier,
    digest,
    inspect_banks,
    list_bank_models,
    load_registry,
    normalize_answer,
    resolve_bank_model,
    run_demo_quiz,
    run_fingerprint_quiz,
    score_multi,
)


def _write_synthetic_banks(root: Path, *, tamper_hash: bool = False) -> tuple[dict[str, str], dict[str, str]]:
    bank_dir = root / "synth"
    bank_dir.mkdir(parents=True, exist_ok=True)
    probes = [
        {"id": f"p{i}", "language": lang, "prompt": f"synthetic prompt {i}"}
        for i, lang in enumerate(("zh", "zh", "en", "en", "ru", "ru", "ar", "ar"), 1)
    ]
    questions = {"request": {"temperature": 0, "max_tokens": 256}, "probes": probes}
    alpha = {f"p{i}": f"alpha_{i}" for i in range(1, 9)}
    beta = {f"p{i}": f"beta_{i}" for i in range(1, 9)}
    library = {
        "models": ["synth/alpha", "synth/beta"],
        "profiles": {
            "synth/alpha": {k: {v: 5} for k, v in alpha.items()},
            "synth/beta": {k: {v: 5} for k, v in beta.items()},
        },
        "weights": {f"p{i}": 1.5 for i in range(1, 9)},
        "vocab_sizes": {f"p{i}": 2 for i in range(1, 9)},
        "questions_sha256": "deadbeef" if tamper_hash else digest(questions),
        "frozen_at": "2026-12-29T00:00:00+00:00",
        "minimum_answers": 6,
        "recommended_rounds": 3,
        "thresholds": {
            "synth/alpha": {"ready": True, "margin": 0.45, "minimum_known": 0.85, "score_floor": -0.55},
            "synth/beta": {"ready": True, "margin": 0.45, "minimum_known": 0.85, "score_floor": -0.55},
        },
        "pooled_thresholds": {
            "synth/alpha": {"ready": True, "margin": 0.35, "minimum_known": 0.80, "score_floor": -0.65},
            "synth/beta": {"ready": True, "margin": 0.35, "minimum_known": 0.80, "score_floor": -0.65},
        },
    }
    (bank_dir / "questions.json").write_text(json.dumps(questions), encoding="utf-8")
    (bank_dir / "fingerprints.json").write_text(json.dumps(library), encoding="utf-8")
    (root / "registry.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "banks": {
                    "synth": {
                        "provider": "synthetic",
                        "display_name": "Synthetic Bank",
                        "questions_file": "synth/questions.json",
                        "fingerprints_file": "synth/fingerprints.json",
                        "default_rounds": 1,
                        "max_rounds": 3,
                        "models": {
                            "synth/alpha": {"display_name": "Alpha Model", "aliases": ["alpha", "synth/alpha"]},
                            "synth/beta": {"display_name": "Beta Model", "aliases": ["beta", "synth/beta"]},
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return alpha, beta


class _ScriptedClient:
    def __init__(self, prompt_to_answer: dict[str, str], *, fail_429: bool = False):
        self.map = prompt_to_answer
        self.fail_429 = fail_429
        self.calls = 0

    async def complete(self, messages, *, max_tokens=256, temperature=None, extra=None):
        self.calls += 1
        if self.fail_429:
            raise ProtocolError("rate limited", status=429)
        prompt = messages[0]["content"]
        return {"text": self.map.get(prompt, ""), "stop_reason": "stop", "refused": False}


def test_normalize_answer_handles_punctuation_unicode_and_length():
    assert normalize_answer("  「雪松。」 ") == "雪松"
    assert normalize_answer('"MIRAGE!"') == "mirage"
    assert normalize_answer("word " * 20) == ""
    assert normalize_answer(None) == ""


def test_tampered_questions_sha256_rejected(tmp_path):
    _write_synthetic_banks(tmp_path, tamper_hash=True)
    with pytest.raises(ValueError, match="questions_sha256"):
        load_registry(tmp_path)


def test_alias_resolution_and_bank_inspection(tmp_path):
    _write_synthetic_banks(tmp_path)
    match = resolve_bank_model("[US-Node] alpha-20261117", banks_dir=tmp_path)
    assert match is not None
    assert match.canonical_model == "synth/alpha"

    groups = list_bank_models(tmp_path)
    assert len(groups) == 1 and len(groups[0]["models"]) == 2

    inspected = inspect_banks(tmp_path)
    assert inspected[0]["probe_count"] == 8
    assert inspected[0]["models"][0]["consistency_pct"] == 100.0
    assert inspected[0]["models"][0]["nearest_sibling"]["overlap_pct"] == 0.0


@pytest.mark.asyncio
async def test_run_fingerprint_quiz_strict_relay_mismatch_and_unknown(tmp_path):
    alpha, beta = _write_synthetic_banks(tmp_path)
    prompt_alpha = {f"synthetic prompt {i}": alpha[f"p{i}"] for i in range(1, 9)}
    prompt_beta = {f"synthetic prompt {i}": beta[f"p{i}"] for i in range(1, 9)}

    # 1. Strict official match
    out_strict = await run_fingerprint_quiz(_ScriptedClient(prompt_alpha), "alpha", tmp_path)
    assert out_strict.status == "matched"
    assert out_strict.match_tier == "strict"
    assert out_strict.rounds_executed == 1

    # 2. Mild proxy drift -> relay pass
    drifted = dict(prompt_alpha)
    drifted["synthetic prompt 2"] = "unseen_drift_1"
    drifted["synthetic prompt 5"] = "unseen_drift_2"
    out_relay = await run_fingerprint_quiz(_ScriptedClient(drifted), "alpha", tmp_path)
    assert out_relay.status == "matched"
    assert out_relay.match_tier == "relay"

    # 3. Substituted model -> strict mismatch red card
    out_mismatch = await run_fingerprint_quiz(_ScriptedClient(prompt_beta), "alpha", tmp_path)
    assert out_mismatch.status == "mismatch"
    assert out_mismatch.matched_model == "synth/beta"

    # 4. Out-of-bank model -> insufficient (never falsely accepted)
    oof = {f"synthetic prompt {i}": f"alien_{i}" for i in range(1, 9)}
    out_oof = await run_fingerprint_quiz(_ScriptedClient(oof), "alpha", tmp_path, settings=Settings(FINGERPRINT_TIMEOUT_S=15.0))
    assert out_oof.status == "insufficient"

    # 5. Unregistered model -> not_applicable
    out_na = await run_fingerprint_quiz(_ScriptedClient(prompt_alpha), "unknown-model-xyz", tmp_path)
    assert out_na.status == "not_applicable"


def test_run_demo_quiz_covers_all_three_verdicts():
    demo = run_demo_quiz()
    assert demo["scenarios"]["strict_official_match"]["status"] == "matched"
    assert demo["scenarios"]["strict_official_match"]["match_tier"] == "strict"
    assert demo["scenarios"]["relay_minor_drift"]["status"] == "matched"
    assert demo["scenarios"]["relay_minor_drift"]["match_tier"] == "relay"
    assert demo["scenarios"]["substituted_model_mismatch"]["status"] == "mismatch"
