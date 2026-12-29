"""Core runtime configuration and Python 3.10+ async timeout compatibility."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import sys


@dataclass(frozen=True)
class Settings:
    """Default operational budgets for L2 behavioral fingerprint sampling."""

    CONCURRENCY: int = 4
    TIMEOUT_S: float = 60.0
    REQUEST_TIMEOUT_S: float = 30.0
    PROTOCOL_TIMEOUT_S: float = 30.0
    FINGERPRINT_TIMEOUT_S: float = 90.0
    MAX_UPSTREAM_RESPONSE_BYTES: int = 2_000_000
    RETRIES: int = 2
    RETRY_BACKOFF: tuple[float, ...] = (1.0, 4.0)


_DEFAULT_SETTINGS = Settings()


def get_settings() -> Settings:
    return _DEFAULT_SETTINGS


if sys.version_info >= (3, 11):
    async_timeout = asyncio.timeout
else:
    @asynccontextmanager
    async def async_timeout(delay: float | None):
        """Python 3.10 compatible equivalent of asyncio.timeout."""
        if delay is None:
            yield
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + delay
        task = asyncio.current_task()
        handle = loop.call_at(deadline, task.cancel) if task is not None else None
        try:
            yield
        except asyncio.CancelledError:
            if loop.time() >= deadline:
                raise TimeoutError() from None
            raise
        finally:
            if handle is not None:
                handle.cancel()
