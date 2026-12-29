"""Lightweight multi-protocol LLM client for L2 behavioral fingerprint sampling.

Supports automatic protocol detection and unified completion across:
- Anthropic Messages API (``/v1/messages``)
- OpenAI Chat Completions API (``/v1/chat/completions``)
- OpenAI Responses API (``/v1/responses``)
- Google Gemini OpenAI-compatible endpoints (``/v1beta/openai/chat/completions``)
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import httpx

from model_check.config import Settings, get_settings
from model_check.security import PublicOnlyTransport, normalize_base_url


class ProtocolError(Exception):
    """Raised when an upstream API request fails or returns a non-200 status."""

    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


ANTHROPIC_HEADERS = {
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
}
_REASONING_EFFORTS = {"minimal", "low", "medium", "high", "max"}
_O_SERIES_RE = re.compile(r"(?:^|[/:_-])o[134](?:$|[.-]|-mini|-pro|-preview)", re.IGNORECASE)
_GPT_COMPLETION_TOKEN_RE = re.compile(r"(?:^|[/:_-])gpt-[5-9]", re.IGNORECASE)


def _prefers_anthropic(model: str) -> bool:
    low = (model or "").casefold()
    return "claude" in low or low.startswith("anthropic/")


def _prefers_max_completion_tokens(model: str) -> bool:
    low = (model or "").casefold()
    return bool(_O_SERIES_RE.search(low) or _GPT_COMPLETION_TOKEN_RE.search(low))


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _extract_responses_text(data: dict) -> tuple[str, bool]:
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"], False
    parts: list[str] = []
    refused = False
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for block in item.get("content") or []:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype in {"output_text", "text"} and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif btype == "refusal":
                    refused = True
    return "".join(parts), refused


def _openai_messages(messages: list[dict], system: Any = None) -> list[dict]:
    out: list[dict] = []
    if system:
        sys_text = system if isinstance(system, str) else _extract_text_from_content(system)
        if sys_text:
            out.append({"role": "system", "content": sys_text})
    out.extend(messages)
    return out


def _openai_like(resp: httpx.Response) -> bool:
    try:
        data = resp.json()
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    if resp.status_code == 200:
        return "choices" in data or "object" in data
    err = data.get("error")
    return isinstance(err, dict) and ("message" in err or "type" in err or "code" in err)


def _responses_like(resp: httpx.Response) -> bool:
    try:
        data = resp.json()
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    if resp.status_code == 200:
        return data.get("object") == "response" or "output" in data or "output_text" in data
    err = data.get("error")
    return isinstance(err, dict) and ("message" in err or "type" in err or "code" in err)


def _anthropic_error_shape(text: str) -> bool:
    try:
        data = json.loads(text)
        err = data.get("error")
        return (
            isinstance(data, dict)
            and data.get("type") == "error"
            and isinstance(err, dict)
            and "type" in err
            and "message" in err
        )
    except Exception:
        return False


def _anthropic_message_shape(text: str) -> bool:
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            return False
        if data.get("type") == "message" and isinstance(data.get("content"), list):
            return True
        msg_id = str(data.get("id") or "")
        if msg_id.startswith(("msg_", "req_vrtx_", "msg_bdrk_")):
            return True
        return data.get("role") == "assistant" and ("content" in data or "usage" in data)
    except Exception:
        return any(prefix in text for prefix in ("msg_", "req_vrtx_", "msg_bdrk_"))


class ApiClient:
    """Async multi-protocol client for black-box behavioral fingerprint sampling.

    Args:
        base_url: API root or endpoint URL (trailing ``/v1``, ``/chat/completions``,
            ``/responses``, or ``/messages`` suffixes are normalized automatically).
        api_key: API key kept in memory only and redacted from error details.
        default_model: Model identifier sent in upstream request bodies.
        extra_body: Optional dict merged into OpenAI/Responses request bodies
            (e.g. OpenRouter ``{"provider": {"only": ["Anthropic"], "allow_fallbacks": False}}``).
        public_mode: Enforce strict DNS-pinned public HTTPS transport (SSRF guard)
            and ignore system proxy environment variables.
        allow_private_network: Permit localhost/private IPs and HTTP when ``public_mode`` is False.
        trust_env_proxy: Honor ``HTTP_PROXY`` / ``HTTPS_PROXY`` env vars when ``public_mode`` is False.
        protocol: Optional explicit protocol override (``"openai"``, ``"anthropic"``, ``"responses"``).
        transport: Optional custom ``httpx.AsyncBaseTransport`` (e.g. ``httpx.MockTransport`` in tests).
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        default_model: str = "gpt-4o",
        extra_body: dict[str, Any] | None = None,
        public_mode: bool = False,
        allow_private_network: bool = False,
        trust_env_proxy: bool = False,
        protocol: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        settings: Settings | None = None,
        timeout_s: float | None = None,
    ):
        self.public_mode = bool(public_mode)
        effective_allow_private = False if self.public_mode else bool(allow_private_network)
        normalized = normalize_base_url(base_url, allow_private_network=effective_allow_private)
        self.base_url = normalized.rstrip("/")

        for suffix in ("/messages/count_tokens", "/chat/completions", "/completions", "/responses", "/messages"):
            while self.base_url.endswith(suffix):
                self.base_url = self.base_url[: -len(suffix)].rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[: -len("/v1")]

        self._chat_url = f"{self.base_url}/v1/chat/completions"
        self._responses_url = f"{self.base_url}/v1/responses"
        self._messages_url = f"{self.base_url}/v1/messages"
        if "generativelanguage.googleapis.com" in self.base_url:
            root = self.base_url.split("generativelanguage.googleapis.com", 1)[0] + "generativelanguage.googleapis.com"
            self._chat_url = f"{root}/v1beta/openai/chat/completions"
            self._messages_url = f"{root}/v1/messages"

        self.api_key = api_key
        self.default_model = default_model
        self.extra_body = dict(extra_body or {})
        self.settings = settings or get_settings()
        self._proto_cache: str | None = protocol
        self._proto_probe_log: list[dict[str, Any]] = []

        if transport is None and self.public_mode:
            transport = PublicOnlyTransport(
                max_response_bytes=self.settings.MAX_UPSTREAM_RESPONSE_BYTES
            )
        use_trust_env = False if (self.public_mode or transport is not None) else bool(trust_env_proxy)
        self._client = httpx.AsyncClient(
            transport=transport,
            timeout=timeout_s or self.settings.TIMEOUT_S,
            trust_env=use_trust_env,
            follow_redirects=False,
        )

    def _redact(self, text: str) -> str:
        if self.api_key and self.api_key in text:
            return text.replace(self.api_key, "[REDACTED]")
        return text

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> ApiClient:
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    async def _request_with_retry(self, method: str, url: str, *, retry_rejected: bool = False, **kw) -> httpx.Response:
        last: Exception | None = None
        retries = min(self.settings.RETRIES, 1) if self.public_mode else self.settings.RETRIES
        for attempt in range(retries + 1):
            try:
                response = await self._client.request(method, url, **kw)
                if retry_rejected and response.status_code in (401, 403) and attempt == 0:
                    await asyncio.sleep(self.settings.RETRY_BACKOFF[0])
                    continue
                return response
            except httpx.HTTPError as exc:
                last = exc
                if attempt < retries:
                    backoff = self.settings.RETRY_BACKOFF[min(attempt, len(self.settings.RETRY_BACKOFF) - 1)]
                    await asyncio.sleep(backoff)
        raise ProtocolError(self._redact(f"request failed after retries: {last}"))

    async def detect_protocol(self) -> str:
        """Detect whether the endpoint speaks Anthropic Messages, OpenAI Chat, or Responses."""
        if self._proto_cache is not None:
            return self._proto_cache

        self._proto_probe_log = []

        async def probe_anthropic() -> bool:
            try:
                r = await self._client.post(
                    self._messages_url,
                    headers={"x-api-key": self.api_key, **ANTHROPIC_HEADERS},
                    json={
                        "model": self.default_model,
                        "max_tokens": 1,
                        "messages": [{"role": "user", "content": "OK"}],
                    },
                    timeout=self.settings.PROTOCOL_TIMEOUT_S,
                )
                text = r.text[:2000]
                shape_ok = _anthropic_error_shape(text)
                msg_ok = _anthropic_message_shape(text) if r.status_code == 200 else False
                self._proto_probe_log.append(
                    {"endpoint": "/v1/messages", "status": r.status_code, "shape_ok": shape_ok or msg_ok}
                )
                return (r.status_code == 200 and msg_ok) or (r.status_code in (400, 401, 403, 429) and shape_ok)
            except httpx.HTTPError as exc:
                self._proto_probe_log.append({"endpoint": "/v1/messages", "status": None, "error": type(exc).__name__})
                return False

        async def probe_openai() -> bool:
            try:
                r = await self._client.post(
                    self._chat_url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.default_model, "messages": [{"role": "user", "content": "OK"}]},
                    timeout=self.settings.PROTOCOL_TIMEOUT_S,
                )
                shape_ok = _openai_like(r)
                self._proto_probe_log.append(
                    {"endpoint": "/v1/chat/completions", "status": r.status_code, "shape_ok": shape_ok}
                )
                return r.status_code in (200, 400, 401, 429) and shape_ok
            except httpx.HTTPError as exc:
                self._proto_probe_log.append(
                    {"endpoint": "/v1/chat/completions", "status": None, "error": type(exc).__name__}
                )
                return False

        async def probe_responses() -> bool:
            try:
                r = await self._client.post(
                    self._responses_url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.default_model, "input": "OK"},
                    timeout=self.settings.PROTOCOL_TIMEOUT_S,
                )
                shape_ok = _responses_like(r)
                self._proto_probe_log.append(
                    {"endpoint": "/v1/responses", "status": r.status_code, "shape_ok": shape_ok}
                )
                return r.status_code in (200, 400, 401, 429) and shape_ok
            except httpx.HTTPError as exc:
                self._proto_probe_log.append({"endpoint": "/v1/responses", "status": None, "error": type(exc).__name__})
                return False

        probes = {
            "anthropic": probe_anthropic,
            "openai": probe_openai,
            "responses": probe_responses,
        }
        order = ("anthropic", "openai", "responses") if _prefers_anthropic(self.default_model) else ("openai", "responses", "anthropic")
        for proto in order:
            if await probes[proto]():
                self._proto_cache = proto
                return proto
        self._proto_cache = "unknown"
        return "unknown"

    def proto_probe_log(self) -> list[dict[str, Any]]:
        return list(self._proto_probe_log)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 1024,
        temperature: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a single non-streaming completion across the detected protocol."""
        extra = dict(extra or {})
        proto = await self.detect_protocol()
        request_model = str(extra.get("model") or self.default_model)

        if proto == "anthropic":
            body: dict[str, Any] = {
                "model": request_model,
                "max_tokens": max_tokens,
                "messages": messages,
            }
            if temperature is not None:
                body["temperature"] = temperature
            if "system" in extra:
                body["system"] = extra["system"]
            if extra.get("reasoning_effort") in _REASONING_EFFORTS:
                body["output_config"] = {"effort": extra["reasoning_effort"]}
            if self.extra_body:
                body.update(self.extra_body)
            r = await self._request_with_retry(
                "POST",
                self._messages_url,
                headers={"x-api-key": self.api_key, **ANTHROPIC_HEADERS},
                json=body,
                retry_rejected=True,
            )
            if r.status_code == 400 and "temperature" in body:
                body = {k: v for k, v in body.items() if k != "temperature"}
                r = await self._request_with_retry(
                    "POST",
                    self._messages_url,
                    headers={"x-api-key": self.api_key, **ANTHROPIC_HEADERS},
                    json=body,
                    retry_rejected=True,
                )
            if r.status_code != 200:
                raise ProtocolError(self._redact(f"anthropic {r.status_code}: {r.text[:300]}"), status=r.status_code)
            data = r.json()
            text = _extract_text_from_content(data.get("content"))
            usage = data.get("usage") or {}
            return {
                "text": self._redact(text),
                "usage_in": usage.get("input_tokens", 0),
                "usage_out": usage.get("output_tokens", 0),
                "stop_reason": data.get("stop_reason"),
                "refused": data.get("stop_reason") == "refusal",
                "raw": data,
            }

        if proto == "openai":
            token_field = "max_completion_tokens" if _prefers_max_completion_tokens(request_model) else "max_tokens"
            body = {
                "model": request_model,
                token_field: max_tokens,
                "messages": _openai_messages(messages, extra.get("system")),
            }
            if temperature is not None:
                body["temperature"] = temperature
            if extra.get("reasoning_effort") in _REASONING_EFFORTS:
                body["reasoning_effort"] = extra["reasoning_effort"]
            if "thinking" in extra:
                body["thinking"] = extra["thinking"]
            if self.extra_body:
                body.update(self.extra_body)

            r = await self._request_with_retry(
                "POST",
                self._chat_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=body,
                retry_rejected=True,
            )
            if r.status_code == 400 and "temperature" in body:
                body = {k: v for k, v in body.items() if k != "temperature"}
                r = await self._request_with_retry(
                    "POST",
                    self._chat_url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=body,
                    retry_rejected=True,
                )
            if r.status_code == 400 and ("max_tokens" in body or "max_completion_tokens" in body):
                if "max_tokens" in body:
                    body["max_completion_tokens"] = body.pop("max_tokens")
                else:
                    body["max_tokens"] = body.pop("max_completion_tokens")
                r = await self._request_with_retry(
                    "POST",
                    self._chat_url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=body,
                    retry_rejected=True,
                )
            if r.status_code != 200:
                raise ProtocolError(self._redact(f"openai {r.status_code}: {r.text[:300]}"), status=r.status_code)
            data = r.json()
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            text = _extract_text_from_content(msg.get("content"))
            usage = data.get("usage") or {}
            return {
                "text": self._redact(text),
                "usage_in": usage.get("prompt_tokens", 0),
                "usage_out": usage.get("completion_tokens", 0),
                "stop_reason": choice.get("finish_reason"),
                "refused": bool(msg.get("refusal")),
                "raw": data,
            }

        if proto == "responses":
            body = {
                "model": request_model,
                "max_output_tokens": max_tokens,
                "input": _openai_messages(messages, extra.get("system")),
            }
            if temperature is not None:
                body["temperature"] = temperature
            if extra.get("reasoning_effort") in _REASONING_EFFORTS:
                body["reasoning"] = {"effort": extra["reasoning_effort"]}
            if self.extra_body:
                body.update(self.extra_body)
            r = await self._request_with_retry(
                "POST",
                self._responses_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=body,
                retry_rejected=True,
            )
            if r.status_code == 400 and "temperature" in body:
                body = {k: v for k, v in body.items() if k != "temperature"}
                r = await self._request_with_retry(
                    "POST",
                    self._responses_url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=body,
                    retry_rejected=True,
                )
            if r.status_code != 200:
                raise ProtocolError(self._redact(f"responses {r.status_code}: {r.text[:300]}"), status=r.status_code)
            data = r.json()
            text, refused = _extract_responses_text(data)
            usage = data.get("usage") or {}
            stop_reason = data.get("status")
            if stop_reason == "incomplete":
                reason = (data.get("incomplete_details") or {}).get("reason")
                if reason == "max_output_tokens":
                    stop_reason = "max_output_tokens"
            return {
                "text": self._redact(text),
                "usage_in": usage.get("input_tokens", 0),
                "usage_out": usage.get("output_tokens", 0),
                "stop_reason": stop_reason,
                "refused": refused,
                "raw": data,
            }

        raise ProtocolError(f"protocol detection failed for {self.base_url}")
