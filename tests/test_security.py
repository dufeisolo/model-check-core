"""Offline tests for URL validation, SSRF guard, and private network override."""

from __future__ import annotations

import pytest

from model_check.security import (
    UnsafeTargetError,
    normalize_base_url,
    normalize_public_base_url,
)


def test_public_url_blocks_http_localhost_and_private_ips():
    assert normalize_public_base_url("https://api.example.com/v1/") == "https://api.example.com/v1"

    for bad in (
        "http://api.example.com/v1",
        "https://localhost/v1",
        "https://127.0.0.1:8000/v1",
        "https://10.0.0.5/v1",
        "https://192.168.1.10/v1",
        "https://user:pass@api.example.com/v1",
        "https://api.example.com/v1?foo=bar",
        "https://gw.internal/v1",
    ):
        with pytest.raises(UnsafeTargetError):
            normalize_public_base_url(bad)


def test_allow_private_network_permits_localhost_and_http_but_still_blocks_creds():
    assert normalize_base_url("http://127.0.0.1:8000/v1/", allow_private_network=True) == "http://127.0.0.1:8000/v1"
    assert normalize_base_url("http://10.1.2.3:4000/v1", allow_private_network=True) == "http://10.1.2.3:4000/v1"
    assert normalize_base_url("http://localhost:11434/v1", allow_private_network=True) == "http://localhost:11434/v1"

    with pytest.raises(UnsafeTargetError):
        normalize_base_url("http://user:pass@localhost:8000/v1", allow_private_network=True)
    with pytest.raises(UnsafeTargetError):
        normalize_base_url("ftp://127.0.0.1/v1", allow_private_network=True)
