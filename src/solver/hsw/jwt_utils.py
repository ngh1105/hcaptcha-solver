from __future__ import annotations

import base64
import json
from dataclasses import dataclass


@dataclass(slots=True)
class HSWJwtPayload:
    issuer_url: str
    raw: dict

    @property
    def hsw_script_url(self) -> str:
        base = self.issuer_url.rstrip("/")
        if base.endswith("/hsw.js"):
            return base
        return f"{base}/hsw.js"


def decode_jwt_payload(token: str) -> dict:
    parts = token.split(".")
    if len(parts) < 2:
        raise ValueError("Invalid JWT format in hCaptcha c.req")
    payload_b64 = parts[1]
    padding = "=" * (-len(payload_b64) % 4)
    decoded = base64.urlsafe_b64decode(payload_b64 + padding)
    return json.loads(decoded.decode("utf-8"))


def parse_hsw_req(req_jwt: str) -> HSWJwtPayload:
    data = decode_jwt_payload(req_jwt)
    # hCaptcha c.req JWT stores base path in "l" (e.g. "https://newassets.hcaptcha.com/c/<hash>")
    issuer = data.get("l") or data.get("iss") or "https://newassets.hcaptcha.com/c/static"
    if not str(issuer).startswith("http"):
        issuer = f"https://newassets.hcaptcha.com{issuer}"
    return HSWJwtPayload(issuer_url=str(issuer), raw=data)
