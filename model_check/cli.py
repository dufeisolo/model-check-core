"""Command-line interface for model-check-core v2.0 (L2 Behavioral Fingerprinting)."""

from __future__ import annotations

import argparse
import asyncio
from getpass import getpass
import json
import os
from pathlib import Path
import sys
from typing import Any

from model_check import __version__
from model_check.builder import collect_samples, freeze_bank, load_json, select_probes, validate_bank
from model_check.clients import ApiClient
from model_check.compare import compare_endpoints
from model_check.config import Settings
from model_check.fingerprint import inspect_banks, run_demo_quiz, run_fingerprint_quiz


def _read_api_key(direct_value: str | None, env_name: str) -> str:
    if direct_value and direct_value.strip():
        return direct_value.strip()
    env_val = os.environ.get(env_name, "").strip()
    if env_val:
        return env_val
    if sys.stdin.isatty():
        entered = getpass(f"Enter {env_name} (hidden): ").strip()
        if entered:
            return entered
    raise ValueError(f"Missing API key: set environment variable {env_name} or pass key interactively.")


def _emit(payload: Any, *, as_json: bool, formatter=None) -> None:
    if as_json or formatter is None:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(formatter(payload))


def _format_verify(data: dict[str, Any]) -> str:
    status = str(data.get("status") or "unknown").upper()
    tier = f" ({data['match_tier']})" if data.get("match_tier") else ""
    lines = [
        f"Status:   {status}{tier}",
        f"Declared: {data.get('declared_display') or data.get('declared_canonical') or '-'}",
        f"Nearest:  {data.get('nearest_display') or data.get('nearest_model') or '-'}",
        f"Rounds:   {data.get('rounds_executed')} ({data.get('mode')}) · Answered: {data.get('answered')}",
        f"Metrics:  margin={data.get('margin')} · known={data.get('known_fraction')} · score={data.get('score')}",
        f"Summary:  {data.get('summary')}",
    ]
    return "\n".join(lines)


def _format_compare(data: dict[str, Any]) -> str:
    lines = [
        f"Verdict:  {str(data.get('verdict') or '').upper()}",
        f"Official: {data.get('official_model')} (self-consistency={data.get('official_consistency')})",
        f"Target:   {data.get('target_model')} (self-consistency={data.get('target_consistency')})",
        f"Overlap:  {data.get('distribution_overlap')} across {data.get('compared_probes')}/{data.get('planned_probes')} probes x {data.get('rounds')} rounds",
        f"Summary:  {data.get('summary')}",
    ]
    if data.get("caveat"):
        lines.append(f"Note:     {data['caveat']}")
    return "\n".join(lines)


def _format_demo(data: dict[str, Any]) -> str:
    lines = [f"Model Check Core v{__version__} — Offline L2 Behavioral Fingerprint Demo", data["note"], ""]
    for name, res in data["scenarios"].items():
        tier = f" [{res['match_tier']}]" if res.get("match_tier") else ""
        lines.append(
            f"- {name}: {str(res['status']).upper()}{tier} | margin={res['margin']} | known={res['known_fraction']} | {res['summary']}"
        )
    return "\n".join(lines)


def _add_network_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--trust-env-proxy",
        action="store_true",
        help="Honor HTTP_PROXY / HTTPS_PROXY environment variables (ignored under --strict-public).",
    )
    parser.add_argument(
        "--allow-private-network",
        action="store_true",
        help="Permit localhost, private IPs, and plain HTTP endpoints for internal gateway auditing.",
    )
    parser.add_argument(
        "--strict-public",
        action="store_true",
        help="Enforce DNS-pinned public HTTPS transport and ignore proxy env vars (recommended for web services).",
    )


async def _cmd_verify(args: argparse.Namespace) -> int:
    key = _read_api_key(args.api_key, args.api_key_env)
    cfg = Settings(
        CONCURRENCY=args.concurrency,
        TIMEOUT_S=args.timeout,
        REQUEST_TIMEOUT_S=min(args.timeout, 30.0),
        FINGERPRINT_TIMEOUT_S=max(args.timeout * 1.5, 90.0),
    )
    async with ApiClient(
        args.base_url,
        key,
        default_model=args.model,
        public_mode=args.strict_public,
        allow_private_network=args.allow_private_network,
        trust_env_proxy=args.trust_env_proxy,
        settings=cfg,
        timeout_s=args.timeout,
    ) as client:
        outcome = await run_fingerprint_quiz(
            client,
            args.model,
            Path(args.banks_dir),
            target_model=args.target_model,
            settings=cfg,
        )
    payload = outcome.to_public_dict()
    _emit(payload, as_json=args.json, formatter=_format_verify)
    if outcome.status == "mismatch":
        return 2
    if outcome.status in ("insufficient", "not_applicable"):
        return 1
    return 0


async def _cmd_compare(args: argparse.Namespace) -> int:
    official_key = _read_api_key(args.official_api_key, args.official_key_env)
    target_key = _read_api_key(args.target_api_key, args.target_key_env)
    probes_doc = load_json(Path(args.probes))
    probes = probes_doc.get("probes") or []
    if not probes:
        raise ValueError(f"No probes found in {args.probes}")
    request_cfg = probes_doc.get("request") or {"max_tokens": 1024}
    cfg = Settings(CONCURRENCY=args.concurrency, TIMEOUT_S=args.timeout, REQUEST_TIMEOUT_S=min(args.timeout, 30.0))

    async with ApiClient(
        args.official_url,
        official_key,
        default_model=args.official_model,
        public_mode=args.strict_public,
        allow_private_network=args.allow_private_network,
        trust_env_proxy=args.trust_env_proxy,
        settings=cfg,
        timeout_s=args.timeout,
    ) as official_client, ApiClient(
        args.target_url,
        target_key,
        default_model=args.target_model,
        public_mode=args.strict_public,
        allow_private_network=args.allow_private_network,
        trust_env_proxy=args.trust_env_proxy,
        settings=cfg,
        timeout_s=args.timeout,
    ) as target_client:
        result = await compare_endpoints(
            official_client,
            target_client,
            probes,
            official_model=args.official_model,
            target_model=args.target_model,
            request_cfg=request_cfg,
            rounds=args.rounds,
            settings=cfg,
        )
    _emit(result, as_json=args.json, formatter=_format_compare)
    if result["verdict"] == "strong_divergence":
        return 2
    if result["verdict"] in ("insufficient", "drift_or_inconclusive"):
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-check",
        description="Model Check Core v2.0 — Black-box L2 LLM behavioral fingerprinting engine & bank builder.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # demo
    p_demo = sub.add_parser("demo", help="Run a zero-key offline L2 behavioral fingerprint simulation.")
    p_demo.add_argument("--json", action="store_true", help="Output structured JSON.")

    # verify
    p_ver = sub.add_parser("verify", help="Verify an LLM API endpoint against a local L2 fingerprint bank.")
    p_ver.add_argument("--base-url", required=True, help="Target API base URL.")
    p_ver.add_argument("--model", required=True, help="Declared model ID sent in the request body.")
    p_ver.add_argument("--banks-dir", required=True, help="Directory containing registry.json and frozen bank files.")
    p_ver.add_argument("--target-model", help="Optional reference model ID if the proxy uses a custom alias.")
    p_ver.add_argument("--api-key", help="API key (prefer --api-key-env to avoid shell history exposure).")
    p_ver.add_argument("--api-key-env", default="MODEL_CHECK_API_KEY", help="Environment variable holding the API key.")
    p_ver.add_argument("--concurrency", type=int, default=4)
    p_ver.add_argument("--timeout", type=float, default=60.0)
    p_ver.add_argument("--json", action="store_true", help="Output structured JSON.")
    _add_network_args(p_ver)

    # compare
    p_cmp = sub.add_parser("compare", help="Live A/B behavioral comparison between a trusted official endpoint and a target relay.")
    p_cmp.add_argument("--official-url", required=True, help="Trusted official/reference API base URL.")
    p_cmp.add_argument("--official-model", required=True, help="Model ID on the official endpoint.")
    p_cmp.add_argument("--target-url", required=True, help="Target relay API base URL to audit.")
    p_cmp.add_argument("--target-model", required=True, help="Model ID on the target relay.")
    p_cmp.add_argument("--probes", required=True, help="Path to probes JSON (e.g. examples/demo_probes.example.json).")
    p_cmp.add_argument("--rounds", type=int, default=3, help="Independent sampling rounds per endpoint (default: 3).")
    p_cmp.add_argument("--official-api-key")
    p_cmp.add_argument("--official-key-env", default="OFFICIAL_API_KEY")
    p_cmp.add_argument("--target-api-key")
    p_cmp.add_argument("--target-key-env", default="TARGET_API_KEY")
    p_cmp.add_argument("--concurrency", type=int, default=4)
    p_cmp.add_argument("--timeout", type=float, default=60.0)
    p_cmp.add_argument("--json", action="store_true")
    _add_network_args(p_cmp)

    # bank subcommands
    p_bank = sub.add_parser("bank", help="Build, calibrate, validate, and inspect your own L2 fingerprint banks.")
    bsub = p_bank.add_subparsers(dest="bank_cmd", required=True)

    b_col = bsub.add_parser("collect", help="Collect official multi-round samples into a resumable JSONL journal.")
    b_col.add_argument("--catalog", required=True)
    b_col.add_argument("--probes", required=True)
    b_col.add_argument("--journal", required=True)
    b_col.add_argument("--split", choices=("fit", "calibration", "blind", "negative"), required=True)
    b_col.add_argument("--rounds", type=int, default=3)
    b_col.add_argument("--start-batch", type=int, default=1)
    b_col.add_argument("--batch-prefix", default="b")
    b_col.add_argument("--models", nargs="*")
    b_col.add_argument("--api-key")
    b_col.add_argument("--api-key-env")
    b_col.add_argument("--concurrency", type=int, default=3)
    b_col.add_argument("--timeout", type=float, default=60.0)
    b_col.add_argument("--pause", type=float, default=0.0)
    b_col.add_argument("--seed", type=int, default=42)
    b_col.add_argument("--retry-errors", action="store_true")
    _add_network_args(b_col)

    b_sel = bsub.add_parser("select", help="Select high-discrimination probes via submodular greedy optimization.")
    b_sel.add_argument("--catalog", required=True)
    b_sel.add_argument("--probes", required=True)
    b_sel.add_argument("--journal", required=True)
    b_sel.add_argument("--output", required=True)
    b_sel.add_argument("--target", type=int, default=16)
    b_sel.add_argument("--min-per-language", type=int, default=2)

    b_frz = bsub.add_parser("freeze", help="Freeze calibrated questions.json and fingerprints.json.")
    b_frz.add_argument("--catalog", required=True)
    b_frz.add_argument("--selected", required=True)
    b_frz.add_argument("--fit-journal", required=True)
    b_frz.add_argument("--cal-journal")
    b_frz.add_argument("--out-dir", required=True)
    b_frz.add_argument("--pool-rounds", type=int, default=3)
    b_frz.add_argument("--minimum-answers", type=int)

    b_val = bsub.add_parser("validate", help="Evaluate a frozen bank on blind or out-of-bank negative journals.")
    b_val.add_argument("--questions", required=True)
    b_val.add_argument("--library", required=True)
    b_val.add_argument("--journal", required=True)
    b_val.add_argument("--split", choices=("blind", "negative"), default="blind")
    b_val.add_argument("--pool-rounds", type=int, default=3)

    b_ins = bsub.add_parser("inspect", help="Print desensitized consistency and separation metrics for local banks.")
    b_ins.add_argument("--banks-dir", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            _emit(run_demo_quiz(), as_json=args.json, formatter=_format_demo)
            return 0
        if args.command == "verify":
            return asyncio.run(_cmd_verify(args))
        if args.command == "compare":
            return asyncio.run(_cmd_compare(args))
        if args.command == "bank":
            if args.bank_cmd == "collect":
                catalog = load_json(Path(args.catalog))
                env_name = args.api_key_env or catalog.get("api_key_env", "OPENAI_API_KEY")
                key = _read_api_key(args.api_key, env_name)
                res = asyncio.run(
                    collect_samples(
                        catalog_path=Path(args.catalog),
                        probes_path=Path(args.probes),
                        journal_path=Path(args.journal),
                        split=args.split,
                        api_key=key,
                        rounds=args.rounds,
                        start_batch=args.start_batch,
                        batch_prefix=args.batch_prefix,
                        only_models=args.models,
                        concurrency=args.concurrency,
                        timeout_s=args.timeout,
                        pause_s=args.pause,
                        seed=args.seed,
                        retry_errors=args.retry_errors,
                        allow_private_network=args.allow_private_network,
                        trust_env_proxy=args.trust_env_proxy,
                        public_mode=args.strict_public,
                    )
                )
                _emit(res, as_json=True)
                return 0
            if args.bank_cmd == "select":
                res = select_probes(
                    catalog_path=Path(args.catalog),
                    probes_path=Path(args.probes),
                    journal_path=Path(args.journal),
                    output_path=Path(args.output),
                    target=args.target,
                    min_per_language=args.min_per_language,
                )
                _emit(res, as_json=True)
                return 0
            if args.bank_cmd == "freeze":
                res = freeze_bank(
                    catalog_path=Path(args.catalog),
                    selected_path=Path(args.selected),
                    fit_journal_path=Path(args.fit_journal),
                    cal_journal_path=Path(args.cal_journal) if args.cal_journal else None,
                    out_dir=Path(args.out_dir),
                    pool_rounds=args.pool_rounds,
                    minimum_answers=args.minimum_answers,
                )
                _emit(res, as_json=True)
                return 0
            if args.bank_cmd == "validate":
                res = validate_bank(
                    questions_path=Path(args.questions),
                    library_path=Path(args.library),
                    journal_path=Path(args.journal),
                    split=args.split,
                    pool_rounds=args.pool_rounds,
                )
                _emit(res, as_json=True)
                return 0
            if args.bank_cmd == "inspect":
                res = inspect_banks(Path(args.banks_dir))
                _emit(res, as_json=True)
                return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
