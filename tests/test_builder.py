"""Offline end-to-end tests for bank builder pipeline (collect -> select -> freeze -> validate)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from model_check.builder import collect_samples, freeze_bank, select_probes, validate_bank
from model_check.fingerprint import load_registry


@pytest.mark.asyncio
async def test_full_bank_builder_pipeline_offline(tmp_path):
    probes = [
        {"id": f"{lang}_{i}", "language": lang, "prompt": f"probe {lang} {i}"}
        for lang in ("zh", "en", "ru", "ar")
        for i in (1, 2, 3)
    ]
    catalog = {
        "bank_id": "toy",
        "official_base_url": "https://api.example.com/v1",
        "protocol": "openai",
        "request": {"temperature": 0, "max_tokens": 128},
        "models": [
            {"id": "toy/model-a", "display_name": "Toy A"},
            {"id": "toy/model-b", "display_name": "Toy B"},
        ],
    }
    catalog_path = tmp_path / "catalog.json"
    probes_path = tmp_path / "probes.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    probes_path.write_text(json.dumps({"request": catalog["request"], "probes": probes}), encoding="utf-8")

    # Deterministic mock upstream: model-a and model-b prefer distinct words on every probe,
    # while negative model-c gives out-of-vocabulary answers.
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        prompt = body["messages"][0]["content"]
        suffix = prompt.replace(" ", "_")
        if model == "toy/model-a":
            ans = f"wordA_{suffix}"
        elif model == "toy/model-b":
            ans = f"wordB_{suffix}"
        else:
            ans = f"alienC_{suffix}"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": ans}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 1},
            },
        )

    transport = httpx.MockTransport(handler)
    fit_journal = tmp_path / "fit.jsonl"
    cal_journal = tmp_path / "cal.jsonl"
    blind_journal = tmp_path / "blind.jsonl"
    neg_journal = tmp_path / "neg.jsonl"

    # 1. Collect fit (4 rounds)
    res_fit = await collect_samples(
        catalog_path=catalog_path,
        probes_path=probes_path,
        journal_path=fit_journal,
        split="fit",
        api_key="sk-test",
        rounds=4,
        batch_prefix="fit",
        concurrency=4,
        transport=transport,
    )
    assert res_fit["errors"] == 0
    assert res_fit["newly_collected"] == 4 * 2 * len(probes)

    # Re-running collect is resumable and skips completed samples
    res_fit_again = await collect_samples(
        catalog_path=catalog_path,
        probes_path=probes_path,
        journal_path=fit_journal,
        split="fit",
        api_key="sk-test",
        rounds=4,
        batch_prefix="fit",
        transport=transport,
    )
    assert res_fit_again["newly_collected"] == 0

    # 2. Select 8 probes with >= 2 per language
    selected_path = tmp_path / "selected.json"
    res_sel = select_probes(
        catalog_path=catalog_path,
        probes_path=probes_path,
        journal_path=fit_journal,
        output_path=selected_path,
        target=8,
        min_per_language=2,
    )
    assert res_sel["selected_count"] == 8
    assert all(c >= 2 for c in res_sel["language_counts"].values())

    # 3. Collect calibration (4 rounds) & freeze bank
    await collect_samples(
        catalog_path=catalog_path,
        probes_path=selected_path,
        journal_path=cal_journal,
        split="calibration",
        api_key="sk-test",
        rounds=4,
        batch_prefix="cal",
        transport=transport,
    )
    out_dir = tmp_path / "banks" / "toy"
    res_frz = freeze_bank(
        catalog_path=catalog_path,
        selected_path=selected_path,
        fit_journal_path=fit_journal,
        cal_journal_path=cal_journal,
        out_dir=out_dir,
        pool_rounds=3,
    )
    assert res_frz["probe_count"] == 8
    assert all(res_frz["single_ready"].values())
    assert all(res_frz["pooled_ready"].values())

    # Register & verify load_registry SHA-256 passes
    (tmp_path / "banks" / "registry.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "banks": {
                    "toy": {
                        "provider": "toy",
                        "display_name": "Toy Bank",
                        "questions_file": "toy/questions.json",
                        "fingerprints_file": "toy/fingerprints.json",
                        "default_rounds": 1,
                        "max_rounds": 3,
                        "models": {
                            "toy/model-a": {"display_name": "Toy A", "aliases": ["model-a"]},
                            "toy/model-b": {"display_name": "Toy B", "aliases": ["model-b"]},
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_registry(tmp_path / "banks")
    assert len(loaded) == 1

    # 4. Validate blind (0 false identifications) & negative (0 false accepts)
    await collect_samples(
        catalog_path=catalog_path,
        probes_path=selected_path,
        journal_path=blind_journal,
        split="blind",
        api_key="sk-test",
        rounds=3,
        batch_prefix="blind",
        transport=transport,
    )
    val_blind = validate_bank(
        questions_path=out_dir / "questions.json",
        library_path=out_dir / "fingerprints.json",
        journal_path=blind_journal,
        split="blind",
        pool_rounds=3,
    )
    assert val_blind["single"]["false_identifications"] == 0
    assert val_blind["single"]["strict_accepted"] == val_blind["single"]["total"]
    assert val_blind["pooled"]["false_identifications"] == 0

    neg_catalog = tmp_path / "neg_catalog.json"
    neg_catalog.write_text(
        json.dumps({**catalog, "models": [{"id": "alien/model-c", "display_name": "Alien C"}]}),
        encoding="utf-8",
    )
    await collect_samples(
        catalog_path=neg_catalog,
        probes_path=selected_path,
        journal_path=neg_journal,
        split="negative",
        api_key="sk-test",
        rounds=3,
        batch_prefix="neg",
        transport=transport,
    )
    val_neg = validate_bank(
        questions_path=out_dir / "questions.json",
        library_path=out_dir / "fingerprints.json",
        journal_path=neg_journal,
        split="negative",
        pool_rounds=3,
    )
    assert val_neg["negative_single"]["false_accepts"] == 0
    assert val_neg["negative_pooled"]["false_accepts"] == 0
