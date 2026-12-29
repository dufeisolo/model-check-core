"""Target URL validation, SSRF protection, and size-limited HTTP transport.

In strict public mode (recommended for multi-tenant web services), targets must
use public HTTPS hosts and every connection re-resolves DNS and pins the socket
to a verified public IP while preserving Host headers and TLS SNI.

For local CLI / enterprise gateway auditing, callers may explicitly enable
``allow_private_network=True`` to inspect localhost or internal gateways.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urlsplit, urlunsplit

import httpx

from model_check.config import async_timeout


class UnsafeTargetError(ValueError):
    """Raised when a target URL violates the active network security policy."""


class ResponseTooLarge(httpx.StreamError):
    """Raised when an upstream response exceeds the configured byte cap."""


_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home", ".lan")
DNS_TIMEOUT_S = 5.0


def _is_public_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        address.is_global
        and not address.is_multicast
        and not address.is_unspecified
        and not address.is_reserved
    )


def normalize_base_url(value: str, *, allow_private_network: bool = False) -> str:
    """Validate and normalize an API base URL.

    By default only public HTTPS targets are accepted. Set
    ``allow_private_network=True`` to permit HTTP and loopback/private targets
    for local or internal enterprise gateway testing.
    """
    raw = (value or "").strip()
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError as exc:
        raise UnsafeTargetError("Invalid API base URL syntax") from exc

    scheme = parsed.scheme.lower()
    allowed_schemes = ("https", "http") if allow_private_network else ("https",)
    if scheme not in allowed_schemes:
        msg = "API URL must use HTTP or HTTPS" if allow_private_network else "API URL must use HTTPS"
        raise UnsafeTargetError(msg)
    if not parsed.hostname:
        raise UnsafeTargetError("API URL is missing a valid hostname")
    if parsed.username or parsed.password:
        raise UnsafeTargetError("API URL must not embed credentials")
    if parsed.query or parsed.fragment:
        raise UnsafeTargetError("API URL must not contain query parameters or fragments")
    if port is not None and not 1 <= port <= 65535:
        raise UnsafeTargetError("API URL port is out of range")

    host = parsed.hostname.rstrip(".").lower()
    if not allow_private_network:
        if host == "localhost" or host.endswith(_BLOCKED_HOST_SUFFIXES):
            raise UnsafeTargetError("Localhost and internal hostnames are blocked (use --allow-private-network to override)")
        try:
            literal = ipaddress.ip_address(host.strip("[]"))
        except ValueError:
            literal = None
        if literal is not None and not _is_public_ip(literal):
            raise UnsafeTargetError("Private, loopback, or reserved IP targets are blocked (use --allow-private-network to override)")

    netloc = f"[{host}]" if (":" in host and not host.startswith("[")) else host
    default_port = 443 if scheme == "https" else 80
    if port is not None and port != default_port:
        netloc = f"{netloc}:{port}"
    path = parsed.path.rstrip("/")
    return urlunsplit((scheme, netloc, path, "", ""))


def normalize_public_base_url(value: str) -> str:
    """Strict public HTTPS URL validator (blocks localhost and private IPs)."""
    return normalize_base_url(value, allow_private_network=False)


async def resolve_public_ips(host: str, port: int = 443) -> tuple[str, ...]:
    """Resolve ``host`` and require every returned IP address to be public."""
    try:
        async with async_timeout(DNS_TIMEOUT_S):
            infos = await asyncio.get_running_loop().getaddrinfo(
                host, port, type=socket.SOCK_STREAM
            )
    except (OSError, TimeoutError) as exc:
        raise UnsafeTargetError("Unable to resolve API hostname") from exc

    addresses: list[str] = []
    for info in infos:
        raw = info[4][0]
        try:
            address = ipaddress.ip_address(raw)
        except ValueError as exc:
            raise UnsafeTargetError("DNS resolution returned an invalid IP address") from exc
        if not _is_public_ip(address):
            raise UnsafeTargetError("API hostname resolved to a non-public IP address")
        normalized = str(address)
        if normalized not in addresses:
            addresses.append(normalized)
    if not addresses:
        raise UnsafeTargetError("No public IP addresses found for API hostname")
    # Prefer IPv4 first to avoid broken AAAA-only routes on some relays.
    addresses.sort(key=lambda item: 1 if ":" in item else 0)
    return tuple(addresses)


async def validate_public_target(value: str) -> str:
    """Validate syntax and DNS resolution for a public HTTPS target."""
    normalized = normalize_public_base_url(value)
    parsed = urlsplit(normalized)
    await resolve_public_ips(parsed.hostname or "", parsed.port or 443)
    return normalized


class _LimitedResponseStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream, max_bytes: int):
        self._stream = stream
        self._max_bytes = max_bytes

    async def __aiter__(self):
        received = 0
        async for chunk in self._stream:
            received += len(chunk)
            if received > self._max_bytes:
                await self._stream.aclose()
                raise ResponseTooLarge("upstream response exceeded size limit")
            yield chunk

    async def aclose(self) -> None:
        await self._stream.aclose()


class PublicOnlyTransport(httpx.AsyncBaseTransport):
    """Connect only to DNS-verified public HTTPS IPs with a response size cap."""

    def __init__(self, max_response_bytes: int = 2_000_000):
        self._transport = httpx.AsyncHTTPTransport(trust_env=False)
        self._max_response_bytes = max_response_bytes

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.scheme != "https":
            raise httpx.ConnectError("public transport requires HTTPS", request=request)

        host = request.url.host
        port = request.url.port or 443
        try:
            ips = await resolve_public_ips(host, port)
        except UnsafeTargetError as exc:
            raise httpx.ConnectError("connection target is not public", request=request) from exc

        pinned_url = request.url.copy_with(host=ips[0])
        extensions = dict(request.extensions)
        extensions["sni_hostname"] = host
        outbound_request = httpx.Request(
            request.method,
            pinned_url,
            headers=request.headers,
            stream=request.stream,
            extensions=extensions,
        )
        response = await self._transport.handle_async_request(outbound_request)
        length = response.headers.get("content-length")
        if length and length.isdigit() and int(length) > self._max_response_bytes:
            await response.aclose()
            raise ResponseTooLarge("upstream response exceeded size limit")
        return httpx.Response(
            response.status_code,
            headers=response.headers,
            stream=_LimitedResponseStream(response.stream, self._max_response_bytes),
            extensions=response.extensions,
        )

    async def aclose(self) -> None:
        await self._transport.aclose()
