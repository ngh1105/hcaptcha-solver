from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass

from curl_cffi.requests import AsyncSession
from loguru import logger

_FALLBACK_VERSION = "7b1b32f"
_VERSION_RE = re.compile(r"https://newassets\.hcaptcha\.com/captcha/v1/([a-f0-9]+)/static")
_ALT_VERSION_RE = re.compile(r"/captcha/v1/([a-f0-9]{6,16})/")


@dataclass(slots=True)
class CachedVersion:
    version: str
    fetched_at: float


class AssetVersionResolver:
    """Dynamically fetches and caches the active hCaptcha widget version `v`."""

    def __init__(self, ttl_seconds: int = 900, impersonate: str = "chrome146") -> None:
        self._ttl = ttl_seconds
        self._impersonate = impersonate
        self._cache: CachedVersion | None = None
        self._lock = asyncio.Lock()

    async def get_version(self, proxy: str | None = None, force_refresh: bool = False) -> str:
        now = time.monotonic()
        if not force_refresh and self._cache and (now - self._cache.fetched_at) < self._ttl:
            return self._cache.version

        async with self._lock:
            now = time.monotonic()
            if not force_refresh and self._cache and (now - self._cache.fetched_at) < self._ttl:
                return self._cache.version

            urls = [
                "https://js.hcaptcha.com/1/api.js?render=explicit",
                "https://hcaptcha.com/1/api.js",
            ]
            async with AsyncSession(impersonate=self._impersonate, timeout=15) as session:
                for url in urls:
                    try:
                        resp = await session.get(url, proxy=proxy)
                        if resp.status_code == 200:
                            text = resp.text
                            match = _VERSION_RE.search(text) or _ALT_VERSION_RE.search(text)
                            if match:
                                version = match.group(1)
                                self._cache = CachedVersion(version=version, fetched_at=now)
                                logger.debug(f"Resolved active hCaptcha asset version: {version}")
                                return version
                    except Exception as exc:
                        logger.warning(f"Failed fetching hCaptcha api.js from {url}: {exc}")

            if self._cache:
                return self._cache.version
            logger.warning(f"Using fallback hCaptcha asset version: {_FALLBACK_VERSION}")
            return _FALLBACK_VERSION
