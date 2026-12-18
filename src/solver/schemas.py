from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from urllib.parse import quote, unquote, urlparse

from pydantic import BaseModel, Field, model_validator


def parse_playwright_proxy(proxy_url: str) -> dict[str, str]:
    """Split a proxy URL with embedded credentials into Playwright/Patchright's {server, username, password} dict."""
    parsed = urlparse(proxy_url if "://" in proxy_url else f"http://{proxy_url}")
    scheme = parsed.scheme or "http"
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port_part = f":{parsed.port}" if parsed.port else ""
    cfg: dict[str, str] = {"server": f"{scheme}://{host}{port_part}"}
    if parsed.username is not None:
        cfg["username"] = unquote(parsed.username)
    if parsed.password is not None:
        cfg["password"] = unquote(parsed.password)
    return cfg


class TaskStatus(str, Enum):
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class ChallengeType(str, Enum):
    IMAGE_LABEL_BINARY = "image_label_binary"
    IMAGE_LABEL_AREA_SELECT = "image_label_area_select"
    IMAGE_DRAG_DROP = "image_drag_drop"


# --- CapSolver-Compatible Public API Schemas ---


class HCaptchaTaskPayload(BaseModel):
    type: Literal[
        "HCaptchaTask",
        "HCaptchaTaskProxyless",
        "HCaptchaEnterpriseTask",
        "HCaptchaEnterpriseTaskProxyless",
    ] = "HCaptchaTaskProxyless"
    websiteURL: str
    websiteKey: str
    proxy: str | None = None  # e.g. "http://user:pass@ip:port" or "socks5://ip:port"
    proxyType: str | None = None  # CapSolver split fields: http | https | socks4 | socks5
    proxyAddress: str | None = None
    proxyPort: int | str | None = None
    proxyLogin: str | None = None
    proxyPassword: str | None = None
    userAgent: str | None = None
    isInvisible: bool = False
    enterprisePayload: dict[str, Any] | None = None  # supports {"rqdata": "..."}
    solveMode: Literal["hybrid", "browser"] = "hybrid"

    @model_validator(mode="after")
    def _normalize_fields(self) -> HCaptchaTaskPayload:
        if self.userAgent is not None and not self.userAgent.strip():
            self.userAgent = None
        if self.proxy is not None and not self.proxy.strip():
            self.proxy = None
        if not self.proxy and self.proxyAddress and self.proxyPort:
            scheme = (self.proxyType or "http").strip().lower().rstrip(":/")
            host = self.proxyAddress.strip()
            port = str(self.proxyPort).strip()
            if self.proxyLogin:
                user_q = quote(self.proxyLogin, safe="")
                pwd_q = quote(self.proxyPassword or "", safe="")
                creds = f"{user_q}:{pwd_q}@"
            else:
                creds = ""
            self.proxy = f"{scheme}://{creds}{host}:{port}"
        return self


class CreateTaskRequest(BaseModel):
    clientKey: str = ""
    task: HCaptchaTaskPayload
    callbackUrl: str | None = None


class CreateTaskResponse(BaseModel):
    errorId: int = 0
    errorCode: str | None = None
    errorDescription: str | None = None
    taskId: str = ""


class GetTaskResultRequest(BaseModel):
    clientKey: str = ""
    taskId: str


class HCaptchaSolution(BaseModel):
    gRecaptchaResponse: str
    respKey: str | None = None
    userAgent: str
    challengeType: str | None = None
    rounds: int = 0
    solveTimeMs: int = 0


class GetTaskResultResponse(BaseModel):
    errorId: int = 0
    errorCode: str | None = None
    errorDescription: str | None = None
    status: TaskStatus = TaskStatus.PROCESSING
    solution: HCaptchaSolution | None = None


class GetBalanceRequest(BaseModel):
    clientKey: str = ""


class GetBalanceResponse(BaseModel):
    errorId: int = 0
    errorCode: str | None = None
    errorDescription: str | None = None
    balance: float = 9999.0


# --- Direct Local Vision API Schemas (for testing / external workers) ---


class DirectVisionRequest(BaseModel):
    clientKey: str = ""
    challenge_type: ChallengeType = ChallengeType.IMAGE_LABEL_BINARY
    question: str = Field(..., min_length=1)
    images_b64: list[str]
    example_images_b64: list[str] = Field(default_factory=list)
    piece_images_b64: list[str] = Field(default_factory=list)
    entities: list[dict[str, Any]] = Field(default_factory=list)
    top_k: int = Field(default=1, ge=1, le=20)


class PointPrediction(BaseModel):
    x: int
    y: int
    confidence: float
    bbox: list[float] | None = None
    label: str | None = None


class DragPrediction(BaseModel):
    start_x: int
    start_y: int
    end_x: int
    end_y: int
    confidence: float
    entity_id: str | None = None


class DirectVisionResponse(BaseModel):
    challenge_type: ChallengeType
    parsed_target: str
    backend_used: str
    latency_ms: float
    binary_decisions: list[bool] = Field(default_factory=list)
    binary_scores: list[float] = Field(default_factory=list)
    points: list[PointPrediction] = Field(default_factory=list)
    points_per_image: list[list[PointPrediction]] = Field(default_factory=list)
    drags: list[DragPrediction] = Field(default_factory=list)
