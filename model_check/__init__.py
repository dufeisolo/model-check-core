"""Model Check Core v2.0 — Black-box L2 LLM behavioral fingerprinting toolkit."""

from model_check.builder import collect_samples, freeze_bank, select_probes, validate_bank
from model_check.clients import ApiClient, ProtocolError
from model_check.compare import compare_endpoints
from model_check.config import Settings, get_settings
from model_check.fingerprint import (
    BankMatch,
    FingerprintOutcome,
    LoadedBank,
    classify_evidence,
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
from model_check.security import (
    PublicOnlyTransport,
    ResponseTooLarge,
    UnsafeTargetError,
    normalize_base_url,
    normalize_public_base_url,
    validate_public_target,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "ApiClient",
    "BankMatch",
    "FingerprintOutcome",
    "LoadedBank",
    "ProtocolError",
    "PublicOnlyTransport",
    "ResponseTooLarge",
    "Settings",
    "UnsafeTargetError",
    "classify_evidence",
    "classify_with_tier",
    "collect_samples",
    "compare_endpoints",
    "digest",
    "freeze_bank",
    "get_settings",
    "inspect_banks",
    "list_bank_models",
    "load_registry",
    "normalize_answer",
    "normalize_base_url",
    "normalize_public_base_url",
    "resolve_bank_model",
    "run_demo_quiz",
    "run_fingerprint_quiz",
    "score_multi",
    "select_probes",
    "validate_bank",
    "validate_public_target",
]
