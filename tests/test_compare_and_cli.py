"""Offline tests for live A/B compare engine and CLI commands."""

from __future__ import annotations

import json

import pytest

from model_check.cli import main
from model_check.compare import compare_endpoints


class _ConstantClient:
    def __init__(self, answers: dict[str, str]):
        self.answers = answers

    async def complete(self, messages, *, max_tokens=256, temperature=None, extra=None):
        prompt = messages[0]["content"]
        return {"text": self.answers.get(prompt, ""), "stop_reason": "stop", "refused": False}


@pytest.mark.asyncio
async def test_compare_endpoints_consistent_and_divergent_with_caveat():
    probes = [{"id": f"d{i}", "language": "en", "prompt": f"demo {i}"} for i in range(1, 5)]
    ans_a = {f"demo {i}": f"tokA_{i}" for i in range(1, 5)}
    ans_b = {f"demo {i}": f"tokB_{i}" for i in range(1, 5)}

    res_same = await compare_endpoints(
        _ConstantClient(ans_a),
        _ConstantClient(ans_a),
        probes,
        official_model="m-official",
        target_model="m-relay",
        rounds=3,
    )
    assert res_same["verdict"] == "consistent"
    assert res_same["distribution_overlap"] == 1.0
    assert res_same["caveat"] is not None  # < 8 probes warning

    res_diff = await compare_endpoints(
        _ConstantClient(ans_a),
        _ConstantClient(ans_b),
        probes,
        official_model="m-official",
        target_model="m-relay",
        rounds=3,
    )
    assert res_diff["verdict"] == "strong_divergence"
    assert res_diff["distribution_overlap"] == 0.0


def test_cli_demo_command_outputs_valid_json(capsys):
    rc = main(["demo", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "offline_synthetic_demo"
    assert payload["scenarios"]["substituted_model_mismatch"]["status"] == "mismatch"


def test_cli_demo_human_readable_output(capsys):
    rc = main(["demo"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Offline L2 Behavioral Fingerprint Demo" in out
    assert "MISMATCH" in out
