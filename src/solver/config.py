from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HCAPTCHA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Server
    host: str = "127.0.0.1"
    port: int = 8000
    api_keys: list[str] = Field(default_factory=list)
    log_level: str = "INFO"

    # Hybrid Engine (Type 3: HSW Browser Pool + curl_cffi HTTP Workers)
    worker_concurrency: int = 8
    hsw_pool_size: int = 2
    hsw_headless: bool = True
    browser_backend: Literal["patchright", "playwright", "cloakbrowser"] = "patchright"
    chrome_executable_path: str | None = None
    curl_impersonate: str = "chrome146"
    max_challenge_rounds: int = 4
    task_timeout_seconds: float = 120.0
    request_timeout_seconds: float = 20.0
    default_proxy: str | None = None
    asset_ttl_seconds: int = 900
    hsw_call_timeout_seconds: float = 18.0
    allow_browser_fallback: bool = True
    hybrid_fallback_rounds: int = 2

    # Vision Backend (RTX 3050 Ti 4GB optimized)
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    use_fp16: bool = True
    onnx_use_cuda: bool = True
    clip_model_name: str = "ViT-B-16"
    clip_pretrained: str = "laion2b_s34b_b88k"
    clip_threshold: float = 0.52
    clip_batch_size: int = 9
    yolo_model: str = "yolov8s-worldv2.pt"
    yolo_conf: float = 0.18
    custom_models_dir: Path = Path("models/custom")
    model_cache_dir: Path = Path("models/weights")
    eager_load_models: bool = False

    # Training / Active Data Collector
    collect_data: bool = False
    collect_dir: Path = Path("data/collected")

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"


def get_settings() -> Settings:
    return Settings()
