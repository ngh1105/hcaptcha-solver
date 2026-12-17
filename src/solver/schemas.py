from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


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
    userAgent: str | None = None
    isInvisible: bool = False
    enterprisePayload: dict[str, Any] | None = None  # supports {"rqdata": "..."}
    solveMode: Literal["hybrid", "browser"] = "hybrid"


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
