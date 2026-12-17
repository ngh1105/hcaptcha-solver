from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from loguru import logger


class DataCollector:
    """Saves solved/attempted challenge images & metadata for offline GPU training."""

    def __init__(self, collect_dir: Path, enabled: bool = False) -> None:
        self._dir = collect_dir
        self._enabled = enabled

    def save_round(
        self,
        challenge_type: str,
        question: str,
        image_bytes: list[bytes],
        predictions: dict[str, Any],
        passed: bool | None = None,
    ) -> None:
        if not self._enabled or not image_bytes:
            return
        try:
            slug = re.sub(r"[^a-z0-9]+", "_", question.lower()).strip("_")[:64] or "unknown"
            ts = int(time.time() * 1000)
            round_dir = self._dir / challenge_type / slug / str(ts)
            round_dir.mkdir(parents=True, exist_ok=True)

            saved_files: list[str] = []
            for idx, raw in enumerate(image_bytes):
                digest = hashlib.sha1(raw).hexdigest()[:12]
                fname = f"tile_{idx}_{digest}.jpg"
                (round_dir / fname).write_bytes(raw)
                saved_files.append(fname)

            meta = {
                "challenge_type": challenge_type,
                "question": question,
                "slug": slug,
                "timestamp_ms": ts,
                "passed": passed,
                "files": saved_files,
                "predictions": predictions,
            }
            (round_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug(f"DataCollector write skipped: {exc}")
