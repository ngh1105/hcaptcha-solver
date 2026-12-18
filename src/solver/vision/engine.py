from __future__ import annotations

import asyncio
import base64
import binascii
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
from loguru import logger
from PIL import Image, UnidentifiedImageError

from solver.config import Settings
from solver.schemas import ChallengeType, DirectVisionResponse, DragPrediction, PointPrediction
from solver.vision.area_detector import AreaDetector
from solver.vision.clip_classifier import ClipTileClassifier
from solver.vision.custom_onnx import CustomOnnxRegistry
from solver.vision.drag_solver import DragDropSolver
from solver.vision.prompt_parser import parse_prompt


def decode_image_bytes(raw: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGBA")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid image bytes: {exc}") from exc


def decode_image_b64(b64_str: str) -> Image.Image:
    if not isinstance(b64_str, str) or not b64_str.strip():
        raise ValueError("Empty base64 image string")
    if "," in b64_str and b64_str.startswith("data:"):
        _, b64_str = b64_str.split(",", 1)
    try:
        raw = base64.b64decode(b64_str, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 encoding: {exc}") from exc
    return decode_image_bytes(raw)


class VisionEngine:
    """Thread-safe local GPU Vision Engine tuned for RTX 3050 Ti (4GB VRAM)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._device = settings.resolve_device()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-vision")
        self._lifecycle_lock = threading.Lock()

        self.custom_registry = CustomOnnxRegistry(
            models_dir=settings.custom_models_dir,
            use_cuda=settings.onnx_use_cuda and self._device == "cuda",
        )
        self.clip = ClipTileClassifier(
            model_name=settings.clip_model_name,
            pretrained=settings.clip_pretrained,
            device=self._device,
            use_fp16=settings.use_fp16,
            default_threshold=settings.clip_threshold,
            batch_size=settings.clip_batch_size,
            cache_dir=settings.model_cache_dir,
        )
        self.area = AreaDetector(
            clip_classifier=self.clip,
            yolo_model_name=settings.yolo_model,
            device=self._device,
            conf_threshold=settings.yolo_conf,
            weights_dir=settings.model_cache_dir,
        )
        self.drag = DragDropSolver(area_detector=self.area, clip_classifier=self.clip)

    @property
    def device(self) -> str:
        return self._device

    def warmup(self, load_yolo: bool = False) -> None:
        with self._lifecycle_lock:
            self.clip.load()
            if load_yolo:
                self.area.load()

    def close(self) -> None:
        with self._lifecycle_lock:
            self.clip.unload()
            self.area.unload()
            self._executor.shutdown(wait=False)

    def get_gpu_stats(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "device": self._device,
            "cuda_available": torch.cuda.is_available(),
            "clip_loaded": self.clip.is_loaded,
            "yolo_loaded": self.area.is_loaded,
            "custom_models": self.custom_registry.list_models(),
        }
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.update(
                {
                    "gpu_name": props.name,
                    "vram_total_mb": round(props.total_memory / (1024 * 1024), 1),
                    "vram_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1),
                    "vram_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1),
                }
            )
        return info

    def solve_sync(
        self,
        challenge_type: ChallengeType,
        question: str,
        images: list[Image.Image],
        example_images: list[Image.Image] | None = None,
        entities: list[dict[str, Any]] | None = None,
        piece_images: list[Image.Image] | None = None,
        top_k: int = 1,
    ) -> DirectVisionResponse:
        t0 = time.perf_counter()
        parsed = parse_prompt(question)
        example_images = example_images or []
        entities = entities or []
        piece_images = piece_images or []

        if challenge_type == ChallengeType.IMAGE_LABEL_BINARY:
            custom_sess = self.custom_registry.get_binary_session(parsed.slug, parsed.base_noun)
            if custom_sess is not None:
                scores = custom_sess.predict_binary(images)
                decisions = [s >= custom_sess.spec.threshold for s in scores]
                backend = f"custom_onnx:{custom_sess.spec.slug}({custom_sess.active_provider})"
            elif example_images and (parsed.is_visual_match or "example" in question.lower()):
                decisions, scores = self.clip.classify_by_example(images, example_images, parsed)
                backend = f"clip_example_match:{self._settings.clip_model_name}"
            else:
                decisions, scores = self.clip.classify_tiles(images, parsed)
                backend = f"open_clip:{self._settings.clip_model_name}({self._device})"

            latency = (time.perf_counter() - t0) * 1000
            return DirectVisionResponse(
                challenge_type=challenge_type,
                parsed_target=parsed.target,
                backend_used=backend,
                latency_ms=round(latency, 2),
                binary_decisions=decisions,
                binary_scores=[round(s, 4) for s in scores],
            )

        if challenge_type == ChallengeType.IMAGE_LABEL_AREA_SELECT:
            custom_yolo = self.custom_registry.get_yolo_model_path(parsed.slug, parsed.base_noun)
            points: list[PointPrediction] = []
            points_per_image: list[list[PointPrediction]] = []
            for img in images:
                preds = self.area.solve(
                    image=img,
                    parsed=parsed,
                    example_images=example_images,
                    custom_yolo_path=custom_yolo,
                    top_k=max(1, top_k),
                )
                points_per_image.append(preds)
                points.extend(preds)
            if custom_yolo:
                backend = f"custom_yolo:{custom_yolo.name}"
            elif parsed.is_matching_cluster and not example_images:
                backend = "dihedral_morphology(cpu)"
            elif parsed.is_pattern_outlier:
                backend = f"outlier_grid+clip({self._device})"
            else:
                backend = f"yolo_world+clip({self._device})"
            latency = (time.perf_counter() - t0) * 1000
            return DirectVisionResponse(
                challenge_type=challenge_type,
                parsed_target=parsed.target,
                backend_used=backend,
                latency_ms=round(latency, 2),
                points=points,
                points_per_image=points_per_image,
            )

        # ChallengeType.IMAGE_DRAG_DROP
        drags: list[DragPrediction] = []
        if images:
            if len(images) == 1 or not entities:
                drags = self.drag.solve(
                    background=images[0],
                    question=question,
                    piece_images=piece_images or example_images,
                    entities=entities,
                )
            elif any(isinstance(e, dict) and "_task_idx" in e for e in entities):
                # Exact entity partitioning tagged by HybridSolver for multi-page drag_drop
                for idx_img, bg_img in enumerate(images):
                    sub_ents = []
                    sub_pcs = []
                    for pos, ent in enumerate(entities):
                        if isinstance(ent, dict) and ent.get("_task_idx") == idx_img:
                            sub_ents.append(ent)
                            if pos < len(piece_images):
                                sub_pcs.append(piece_images[pos])
                    drags.extend(
                        self.drag.solve(
                            background=bg_img,
                            question=question,
                            piece_images=(sub_pcs if sub_pcs else example_images),
                            entities=sub_ents,
                        )
                    )
            else:
                per_img = max(1, len(entities) // len(images))
                for idx_img, bg_img in enumerate(images):
                    s_i = idx_img * per_img
                    e_i = len(entities) if idx_img == len(images) - 1 else (idx_img + 1) * per_img
                    drags.extend(
                        self.drag.solve(
                            background=bg_img,
                            question=question,
                            piece_images=(piece_images[s_i:e_i] if piece_images else example_images),
                            entities=entities[s_i:e_i],
                        )
                    )
        latency = (time.perf_counter() - t0) * 1000
        return DirectVisionResponse(
            challenge_type=challenge_type,
            parsed_target=parsed.target,
            backend_used=f"drag_cv_hybrid({self._device})",
            latency_ms=round(latency, 2),
            drags=drags,
        )

    async def solve(
        self,
        challenge_type: ChallengeType,
        question: str,
        images: list[Image.Image],
        example_images: list[Image.Image] | None = None,
        entities: list[dict[str, Any]] | None = None,
        piece_images: list[Image.Image] | None = None,
        top_k: int = 1,
    ) -> DirectVisionResponse:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            self.solve_sync,
            challenge_type,
            question,
            images,
            example_images,
            entities,
            piece_images,
            top_k,
        )

    async def solve_from_bytes(
        self,
        challenge_type: ChallengeType,
        question: str,
        image_bytes: list[bytes],
        example_bytes: list[bytes] | None = None,
        entities: list[dict[str, Any]] | None = None,
        piece_bytes: list[bytes] | None = None,
        top_k: int = 1,
    ) -> DirectVisionResponse:
        imgs = [decode_image_bytes(b) for b in image_bytes if b]
        ex_imgs = [decode_image_bytes(b) for b in (example_bytes or []) if b]
        pc_imgs = [decode_image_bytes(b) for b in (piece_bytes or []) if b]
        return await self.solve(
            challenge_type=challenge_type,
            question=question,
            images=imgs,
            example_images=ex_imgs,
            entities=entities,
            piece_images=pc_imgs,
            top_k=top_k,
        )
