from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass
from typing import Any

from curl_cffi.requests import AsyncSession
from loguru import logger

from solver.hsw.pool import BrowserIdentity


def _pick_impersonate(chrome_major: str, fallback: str) -> str:
    supported = {
        "146": "chrome146",
        "145": "chrome145",
        "142": "chrome142",
        "136": "chrome136",
        "133": "chrome133a",
        "131": "chrome131",
        "124": "chrome124",
        "120": "chrome120",
    }
    return supported.get(chrome_major, fallback)


@dataclass(slots=True)
class HCaptchaProtocolError(Exception):
    message: str
    status_code: int | None = None
    payload: dict[str, Any] | None = None

    def __str__(self) -> str:
        return f"HCaptchaProtocolError(status={self.status_code}, msg={self.message})"


class HCaptchaProtocolClient:
    """Async Chrome-TLS-impersonated HTTP protocol client for api.hcaptcha.com."""

    BASE_URL = "https://api.hcaptcha.com"

    def __init__(
        self,
        identity: BrowserIdentity,
        impersonate: str = "chrome146",
        timeout: float = 20.0,
        proxy: str | None = None,
    ) -> None:
        self._identity = identity
        self._impersonate = _pick_impersonate(identity.chrome_major, impersonate)
        self._timeout = timeout
        self._proxy = proxy
        self._session: AsyncSession | None = None

    async def __aenter__(self) -> HCaptchaProtocolClient:
        self._session = AsyncSession(
            impersonate=self._impersonate,
            timeout=self._timeout,
            proxy=self._proxy,
            headers={
                "User-Agent": self._identity.user_agent,
                "Accept-Language": self._identity.accept_language,
                "sec-ch-ua": self._identity.sec_ch_ua,
                "sec-ch-ua-mobile": self._identity.sec_ch_ua_mobile,
                "sec-ch-ua-platform": self._identity.sec_ch_ua_platform,
                "Referer": "https://newassets.hcaptcha.com/",
            },
        )
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    @property
    def session(self) -> AsyncSession:
        if self._session is None:
            raise RuntimeError("HCaptchaProtocolClient must be used inside 'async with'")
        return self._session

    async def _post_with_retry(self, url: str, **kwargs: Any) -> Any:
        resp = await self.session.post(url, **kwargs)
        if resp.status_code in (429, 502, 503, 504):
            retry_after = 1.5
            try:
                hdr = resp.headers.get("retry-after")
                if hdr:
                    retry_after = max(0.5, min(4.0, float(hdr)))
            except Exception:
                pass
            logger.debug(f"Transient HTTP {resp.status_code} from {url}; retrying once after {retry_after:.1f}s")
            await asyncio.sleep(retry_after)
            resp = await self.session.post(url, **kwargs)
        return resp

    async def check_site_config(
        self,
        sitekey: str,
        host: str,
        version: str,
    ) -> dict[str, Any]:
        params = {
            "v": version,
            "host": host,
            "sitekey": sitekey,
            "sc": "1",
            "swa": "1",
            "spst": "1",
        }
        resp = await self._post_with_retry(
            f"{self.BASE_URL}/checksiteconfig",
            params=params,
            headers={
                "Accept": "application/json",
                "Content-Type": "text/plain; charset=utf-8",
                "Origin": "https://newassets.hcaptcha.com",
            },
        )
        data = self._parse_json(resp, "checksiteconfig")
        if not data.get("pass", True) and "c" not in data:
            raise HCaptchaProtocolError("checksiteconfig rejected request", resp.status_code, data)
        return data

    async def get_captcha(
        self,
        sitekey: str,
        host: str,
        version: str,
        hsw_proof: str,
        c_obj: dict[str, Any],
        motion_data: dict[str, Any],
        hl: str = "en",
        rqdata: str | None = None,
    ) -> dict[str, Any]:
        form_data: dict[str, str] = {
            "v": version,
            "sitekey": sitekey,
            "host": host,
            "hl": hl,
            "motionData": json.dumps(motion_data, separators=(",", ":")),
            "n": hsw_proof,
            "c": json.dumps(c_obj, separators=(",", ":")),
        }
        if rqdata:
            form_data["rqdata"] = rqdata

        resp = await self._post_with_retry(
            f"{self.BASE_URL}/getcaptcha/{sitekey}",
            data=form_data,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
                "Origin": "https://newassets.hcaptcha.com",
            },
        )
        return self._parse_json(resp, "getcaptcha")

    async def check_captcha(
        self,
        sitekey: str,
        challenge_key: str,
        host: str,
        version: str,
        job_mode: str,
        answers: dict[str, Any],
        hsw_proof: str,
        c_obj: dict[str, Any],
        motion_data: dict[str, Any],
        pdc: dict[str, Any] | None = None,
        ws: list[Any] | None = None,
        client_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "v": version,
            "job_mode": job_mode,
            "answers": answers,
            "serverdomain": host,
            "sitekey": sitekey,
            "motionData": json.dumps(motion_data, separators=(",", ":")),
            "n": hsw_proof,
            "e": None,
            "c": json.dumps(c_obj, separators=(",", ":")),
        }
        if pdc is not None:
            payload["pdc"] = json.dumps(pdc, separators=(",", ":"))
        if ws is not None:
            payload["ws"] = json.dumps(ws, separators=(",", ":"))
        if client_options is not None:
            payload["clientOptions"] = json.dumps(client_options, separators=(",", ":"))
        resp = await self.session.post(
            f"{self.BASE_URL}/checkcaptcha/{sitekey}/{challenge_key}",
            json=payload,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json; charset=UTF-8",
                "Origin": "https://newassets.hcaptcha.com",
            },
        )
        return self._parse_json(resp, "checkcaptcha", allow_400=True)

    async def fetch_image(self, uri: str) -> bytes:
        if not uri:
            return b""
        if uri.startswith("data:"):
            _, encoded = uri.split(",", 1)
            return base64.b64decode(encoded)
        resp = await self.session.get(
            uri,
            headers={
                "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
                "Referer": "https://newassets.hcaptcha.com/",
                "Sec-Fetch-Dest": "image",
                "Sec-Fetch-Mode": "no-cors",
                "Sec-Fetch-Site": "same-site",
            },
        )
        if resp.status_code == 403:
            async with AsyncSession(impersonate=self._impersonate, timeout=self._timeout, proxy=self._proxy) as fresh:
                resp = await fresh.get(
                    uri,
                    headers={
                        "User-Agent": self._identity.user_agent,
                        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                    },
                )
        if resp.status_code == 403:
            import httpx

            async with httpx.AsyncClient(timeout=self._timeout, proxy=self._proxy) as hc:
                h_resp = await hc.get(uri, headers={"User-Agent": self._identity.user_agent})
                if h_resp.status_code == 200:
                    return bytes(h_resp.content)
        if resp.status_code != 200:
            raise HCaptchaProtocolError(f"Failed downloading challenge asset {uri}", resp.status_code)
        return bytes(resp.content)

    async def fetch_images(self, uris: list[str]) -> list[bytes]:
        if not uris:
            return []
        return list(await asyncio.gather(*(self.fetch_image(u) for u in uris)))

    @staticmethod
    def _parse_json(resp: Any, stage: str, allow_400: bool = False) -> dict[str, Any]:
        if resp.status_code == 429:
            raise HCaptchaProtocolError(
                f"{stage} rate limited (HTTP 429): {(resp.text or '')[:160]}",
                status_code=429,
            )
        if resp.status_code >= 500:
            raise HCaptchaProtocolError(
                f"{stage} upstream error (HTTP {resp.status_code}): {(resp.text or '')[:160]}",
                status_code=resp.status_code,
            )
        try:
            data = resp.json()
        except Exception as exc:
            raise HCaptchaProtocolError(
                f"{stage} returned non-JSON response: {(resp.text or '')[:240]}",
                resp.status_code,
            ) from exc
        if resp.status_code >= 400:
            if allow_400 and resp.status_code == 400 and isinstance(data, dict):
                logger.debug(f"{stage} HTTP 400 JSON: {data.get('error') or data.get('pass')}")
                data["_http_status"] = resp.status_code
                return data
            logger.warning(f"{stage} HTTP {resp.status_code}: {data}")
            raise HCaptchaProtocolError(f"{stage} HTTP {resp.status_code}", resp.status_code, data)
        if isinstance(data, dict) and data.get("error"):
            logger.debug(f"{stage} response error field: {data.get('error')}")
        return data
