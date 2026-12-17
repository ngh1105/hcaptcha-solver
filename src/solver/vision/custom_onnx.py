from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from PIL import Image


def _ensure_cuda_dlls_on_windows() -> None:
    """Ensure PyTorch's bundled CUDA/cuDNN DLLs are discoverable by onnxruntime-gpu on Windows."""
    if sys.platform != "win32":
        return
    try:
        import torch

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            os.add_dll_directory(str(torch_lib))
    except Exception:
        pass
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True)
    except Exception:
        pass


@dataclass(slots=True)
class CustomModelSpec:
    slug: str
    onnx_path: Path
    kind: str = "binary_cls"  # "binary_cls" | "yolo_det"
    input_size: tuple[int, int] = (224, 224)
    positive_index: int = 1
    threshold: float = 0.5
    mean: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
    std: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)


class CustomOnnxSession:
    def __init__(self, spec: CustomModelSpec, use_cuda: bool = True) -> None:
        import onnxruntime as ort

        if use_cuda:
            _ensure_cuda_dlls_on_windows()

        providers: list[str] = []
        avail = ort.get_available_providers()
        if use_cuda and "CUDAExecutionProvider" in avail:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.spec = spec
        self.session = ort.InferenceSession(str(spec.onnx_path), sess_options=opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.active_provider = self.session.get_providers()[0]
        logger.info(f"Loaded custom ONNX model '{spec.slug}' ({self.active_provider}) from {spec.onnx_path}")

    def predict_binary(self, images: list[Image.Image]) -> list[float]:
        if not images:
            return []
        w, h = self.spec.input_size
        mean = np.array(self.spec.mean, dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.array(self.spec.std, dtype=np.float32).reshape(1, 3, 1, 1)

        batch = np.stack(
            [
                np.asarray(img.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32).transpose(
                    2, 0, 1
                )
                / 255.0
                for img in images
            ],
            axis=0,
        )
        batch = (batch - mean) / std
        # Cast to float16 if the ONNX input expects fp16
        expected_type = self.session.get_inputs()[0].type
        if "float16" in expected_type:
            batch = batch.astype(np.float16)

        outputs = self.session.run(None, {self.input_name: batch})[0]
        logits = np.asarray(outputs, dtype=np.float32)

        if logits.ndim == 1 or (logits.ndim == 2 and logits.shape[1] == 1):
            flat = logits.reshape(-1)
            probs = 1.0 / (1.0 + np.exp(-np.clip(flat, -30.0, 30.0)))
            return [float(p) for p in probs]

        # Softmax for multi-class logits
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs_mat = exps / np.sum(exps, axis=1, keepdims=True)
        idx = min(self.spec.positive_index, probs_mat.shape[1] - 1)
        return [float(row[idx]) for row in probs_mat]


class CustomOnnxRegistry:
    """Discovers and caches fine-tuned ONNX models from models/custom/."""

    def __init__(self, models_dir: Path, use_cuda: bool = True) -> None:
        self._dir = models_dir
        self._use_cuda = use_cuda
        self._specs: dict[str, CustomModelSpec] = {}
        self._sessions: dict[str, CustomOnnxSession] = {}
        self.refresh()

    def refresh(self) -> None:
        self._specs.clear()
        if not self._dir.exists():
            return

        manifest_path = self._dir / "manifest.json"
        if manifest_path.is_file():
            try:
                raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                for slug, entry in raw.items():
                    onnx_path = (self._dir / entry["onnx_file"]).resolve()
                    if onnx_path.is_file():
                        self._specs[slug] = CustomModelSpec(
                            slug=slug,
                            onnx_path=onnx_path,
                            kind=entry.get("type", "binary_cls"),
                            input_size=tuple(entry.get("input_size", [224, 224])),
                            positive_index=int(entry.get("positive_index", 1)),
                            threshold=float(entry.get("threshold", 0.5)),
                            mean=tuple(entry.get("mean", [0.48145466, 0.4578275, 0.40821073])),
                            std=tuple(entry.get("std", [0.26862954, 0.26130258, 0.27577711])),
                        )
            except Exception as exc:
                logger.warning(f"Failed reading custom models manifest: {exc}")

        for onnx_file in self._dir.glob("*.onnx"):
            slug = onnx_file.stem
            if slug in self._specs:
                continue
            meta_file = onnx_file.with_suffix(".json")
            meta: dict[str, Any] = {}
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            self._specs[slug] = CustomModelSpec(
                slug=slug,
                onnx_path=onnx_file.resolve(),
                kind=meta.get("type", "binary_cls"),
                input_size=tuple(meta.get("input_size", [224, 224])),
                positive_index=int(meta.get("positive_index", 1)),
                threshold=float(meta.get("threshold", 0.5)),
            )

    def get_binary_session(self, slug: str, base_noun: str | None = None) -> CustomOnnxSession | None:
        for key in (slug, base_noun):
            if not key:
                continue
            spec = self._specs.get(key)
            if spec and spec.kind == "binary_cls":
                if key not in self._sessions:
                    self._sessions[key] = CustomOnnxSession(spec, use_cuda=self._use_cuda)
                return self._sessions[key]
        return None

    def get_yolo_model_path(self, slug: str, base_noun: str | None = None) -> Path | None:
        for key in (slug, base_noun):
            if not key:
                continue
            spec = self._specs.get(key)
            if spec and spec.kind == "yolo_det":
                return spec.onnx_path
        return None

    def list_models(self) -> list[str]:
        return sorted(self._specs.keys())
