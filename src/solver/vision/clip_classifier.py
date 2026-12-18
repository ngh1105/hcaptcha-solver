from __future__ import annotations

import inspect
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from PIL import Image

from solver.vision.prompt_parser import ParsedPrompt

_WHEEL_GROUPS: dict[str, list[str]] = {
    "0_wheels": [
        "a ship or cargo boat on water",
        "a sailboat or fishing yacht on the sea",
        "an airplane or helicopter in flight",
    ],
    "2_wheels": [
        "a bicycle",
        "a motorcycle on a road",
        "a motorbike or motor scooter",
        "a two-wheeled vehicle",
    ],
    "3_wheels": [
        "a child tricycle",
        "a three-wheeled auto rickshaw or tuk-tuk",
    ],
    "4_wheels": [
        "a passenger car or sedan",
        "a white van or delivery minivan",
        "a white cargo van seen from the side in profile",
        "a four-wheeled SUV or pickup truck",
        "a small white commercial van",
    ],
    "many_wheels": [
        "a large public passenger bus or city coach with many windows",
        "an eighteen-wheeler tractor-trailer semi truck",
        "a freight locomotive train on tracks",
    ],
}

_LEG_GROUPS: dict[str, list[str]] = {
    "0_legs": ["a fish swimming", "a snake or snail", "a dolphin or whale"],
    "2_legs": ["a bird or duck or owl", "a chicken or penguin", "a human person"],
    "4_legs": ["a dog or cat", "a horse or cow or deer", "a lion or bear or elephant"],
    "many_legs": ["an insect or butterfly or bee", "a spider or crab or ant"],
}

_MEDIUM_GROUPS: dict[str, list[str]] = {
    "water": ["a boat or ship on water", "a fish or dolphin in the ocean", "a marine animal or watercraft"],
    "air": ["an airplane or helicopter in the sky", "a flying bird or butterfly", "a hot air balloon in the sky"],
    "land": ["a car or bus or bicycle on a road", "a dog or horse or land animal on the ground"],
}


class ClipTileClassifier:
    """Zero-shot CLIP/SigLIP FP16 classifier + image-embedding matcher for 4GB VRAM GPUs."""

    def __init__(
        self,
        model_name: str = "ViT-B-16",
        pretrained: str = "laion2b_s34b_b88k",
        device: str = "cuda",
        use_fp16: bool = True,
        default_threshold: float = 0.52,
        batch_size: int = 9,
        cache_dir: Path | None = None,
    ) -> None:
        self._model_name = model_name
        self._pretrained = pretrained
        self._device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._use_fp16 = use_fp16 and self._device == "cuda"
        self._default_threshold = default_threshold
        self._default_batch_size = max(1, batch_size)
        self._cache_dir = str(cache_dir) if cache_dir else None

        self._model: Any = None
        self._preprocess: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()
        self._text_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._taxonomy_cache: dict[str, tuple[list[str], torch.Tensor]] = {}
        self._max_cache = 128

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> str:
        return self._device

    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import open_clip

            logger.info(
                f"Loading OpenCLIP '{self._model_name}' ({self._pretrained}) on {self._device} "
                f"(fp16={self._use_fp16})"
            )
            kwargs: dict[str, Any] = {}
            if self._cache_dir:
                Path(self._cache_dir).mkdir(parents=True, exist_ok=True)
                kwargs["cache_dir"] = self._cache_dir

            model, _, preprocess = open_clip.create_model_and_transforms(
                self._model_name,
                pretrained=self._pretrained,
                **kwargs,
            )
            model.eval().to(self._device)
            if self._use_fp16:
                model = model.half()

            self._model = model
            self._preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(self._model_name)

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._preprocess = None
            self._tokenizer = None
            self._text_cache.clear()
            self._taxonomy_cache.clear()
            if self._device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _encode_prompts(self, parsed: ParsedPrompt) -> tuple[torch.Tensor, torch.Tensor]:
        cache_key = parsed.raw_question.lower().strip() or parsed.target
        with self._lock:
            if cache_key in self._text_cache:
                self._text_cache.move_to_end(cache_key)
                return self._text_cache[cache_key]

        assert self._model is not None and self._tokenizer is not None
        pos_list = parsed.positive_prompts or [parsed.target or "object"]
        neg_list = parsed.negative_prompts or ["unrelated background"]
        with torch.inference_mode():
            pos_tokens = self._tokenizer(pos_list).to(self._device)
            neg_tokens = self._tokenizer(neg_list).to(self._device)

            pos_feat = F.normalize(self._model.encode_text(pos_tokens), dim=-1)
            neg_feat = F.normalize(self._model.encode_text(neg_tokens), dim=-1)

            pos_proto = F.normalize(pos_feat.mean(dim=0, keepdim=True), dim=-1)
            neg_proto = F.normalize(neg_feat.mean(dim=0, keepdim=True), dim=-1)

        with self._lock:
            self._text_cache[cache_key] = (pos_proto, neg_proto)
            while len(self._text_cache) > self._max_cache:
                self._text_cache.popitem(last=False)
        return pos_proto, neg_proto

    def _get_taxonomy_prototypes(self, cache_key: str, groups: dict[str, list[str]]) -> tuple[list[str], torch.Tensor]:
        with self._lock:
            cached = self._taxonomy_cache.get(cache_key)
            if cached is not None:
                return cached

        assert self._model is not None and self._tokenizer is not None
        g_names = list(groups.keys())
        with torch.inference_mode():
            g_protos = []
            for gname in g_names:
                toks = self._tokenizer(groups[gname]).to(self._device)
                tf = F.normalize(self._model.encode_text(toks).float(), dim=-1)
                g_protos.append(F.normalize(tf.mean(dim=0, keepdim=True), dim=-1))
            proto_mat = torch.cat(g_protos, dim=0)  # [G, D] float32

        with self._lock:
            self._taxonomy_cache[cache_key] = (g_names, proto_mat)
        return g_names, proto_mat

    def encode_images(self, images: list[Image.Image], batch_size: int | None = None) -> np.ndarray:
        if not images:
            return np.zeros((0, 512), dtype=np.float32)
        self.load()
        assert self._model is not None and self._preprocess is not None

        feats: list[torch.Tensor] = []
        dtype = torch.float16 if self._use_fp16 else torch.float32
        step = max(1, batch_size if batch_size is not None else max(16, self._default_batch_size))
        with torch.inference_mode():
            for start in range(0, len(images), step):
                chunk = images[start : start + step]
                tensors = torch.stack([self._preprocess(img.convert("RGB")) for img in chunk]).to(
                    device=self._device,
                    dtype=dtype,
                )
                emb = F.normalize(self._model.encode_image(tensors).float(), dim=-1)
                feats.append(emb.cpu())
        return torch.cat(feats, dim=0).numpy()

    def score_tiles(self, images: list[Image.Image], parsed: ParsedPrompt, batch_size: int | None = None) -> list[float]:
        """Return calibrated [0..1] probability that each tile matches `parsed`."""
        if not images:
            return []
        self.load()
        assert self._model is not None and self._preprocess is not None

        pos_proto, neg_proto = self._encode_prompts(parsed)
        text_pair = torch.cat([pos_proto, neg_proto], dim=0).float()

        logit_scale = getattr(self._model, "logit_scale", None)
        scale = float(logit_scale.exp().clamp(max=100.0).item()) if logit_scale is not None else 45.0
        temp_scale = min(scale, 38.0)

        dtype = torch.float16 if self._use_fp16 else torch.float32
        scores: list[float] = []
        step = max(1, batch_size if batch_size is not None else self._default_batch_size)
        with torch.inference_mode():
            for start in range(0, len(images), step):
                chunk = images[start : start + step]
                tensors = torch.stack([self._preprocess(img.convert("RGB")) for img in chunk]).to(
                    device=self._device,
                    dtype=dtype,
                )
                img_feat = F.normalize(self._model.encode_image(tensors).float(), dim=-1)
                logits = temp_scale * (img_feat @ text_pair.T)
                probs = F.softmax(logits, dim=-1)[:, 0]
                scores.extend(float(p) for p in probs.cpu().tolist())
        return scores

    def classify_tiles(
        self,
        images: list[Image.Image],
        parsed: ParsedPrompt,
        threshold: float | None = None,
    ) -> tuple[list[bool], list[float]]:
        scores = self.score_tiles(images, parsed)
        th = self._default_threshold if threshold is None else threshold
        decisions = [s >= th for s in scores]
        # Avoid empty submission on standard 3x3 grids ONLY when top candidates have meaningful confidence
        if len(images) >= 9 and not any(decisions) and scores:
            max_s = max(scores)
            if max_s >= 0.40:
                order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
                for idx in order[:2]:
                    if scores[idx] >= max_s * 0.88:
                        decisions[idx] = True
        return decisions, scores

    def similarity_to_examples(
        self,
        candidates: list[Image.Image],
        examples: list[Image.Image],
    ) -> list[float]:
        """Compute max cosine similarity of each candidate crop against example reference images."""
        if not candidates or not examples:
            return [0.0] * len(candidates)
        cand_emb = self.encode_images(candidates)
        ex_emb = self.encode_images(examples)
        sim_matrix = cand_emb @ ex_emb.T
        max_sim = np.max(sim_matrix, axis=1)
        return [float((s + 1.0) * 0.5) for s in max_sim.tolist()]

    @staticmethod
    def _unpack_example_strips(example_images: list[Image.Image]) -> list[Image.Image]:
        """Split tall hCaptcha cr=true vertical sprite strips and filter out random static noise frames."""
        cleaned: list[Image.Image] = []
        for img in example_images:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w <= 0 or h <= 0:
                continue
            if h >= w * 1.8 and w >= 32:
                n_slices = max(2, round(h / w))
                sh = h / n_slices
                candidates = [rgb.crop((0, int(i * sh), w, int((i + 1) * sh))) for i in range(n_slices)]
            else:
                candidates = [rgb]

            for cand in candidates:
                gray = np.asarray(cand.convert("L"), dtype=np.float32)
                dx = float(np.abs(np.diff(gray, axis=1)).mean()) if gray.shape[1] > 1 else 0.0
                dy = float(np.abs(np.diff(gray, axis=0)).mean()) if gray.shape[0] > 1 else 0.0
                if dx < 30.0 and dy < 30.0:
                    cleaned.append(cand)
        return cleaned or [img.convert("RGB") for img in example_images]

    def _classify_by_taxonomy(
        self,
        images: list[Image.Image],
        clean_examples: list[Image.Image],
        cache_key: str,
        groups: dict[str, list[str]],
        forbid_example_groups: set[str] | None = None,
    ) -> tuple[list[bool], list[float]]:
        self.load()
        g_names, proto_mat = self._get_taxonomy_prototypes(cache_key, groups)

        # Batch tiles + examples in a single forward pass for lower GPU overhead
        all_emb = torch.from_numpy(self.encode_images(images + clean_examples)).to(self._device)
        n_tiles = len(images)
        tile_emb = all_emb[:n_tiles]
        ex_emb = all_emb[n_tiles:]

        with torch.inference_mode():
            tile_probs = F.softmax(35.0 * (tile_emb @ proto_mat.T), dim=-1).cpu().numpy()
            ex_probs = F.softmax(35.0 * (ex_emb @ proto_mat.T), dim=-1).cpu().numpy()

        tile_preds = tile_probs.argmax(axis=1)

        def _pick_group_for_example(row: np.ndarray) -> int:
            order = np.argsort(-row)
            for idx in order:
                if not forbid_example_groups or g_names[int(idx)] not in forbid_example_groups:
                    return int(idx)
            return int(order[0])

        # hCaptcha cr=true sprite strips display the bottom-most valid frame (margin-top: -315px)
        t_idx = _pick_group_for_example(ex_probs[-1])
        scores = [float(row[t_idx]) for row in tile_probs]
        decisions = [bool(tile_preds[i] == t_idx and scores[i] >= 0.34) for i in range(n_tiles)]

        # If sprite strip has multiple non-noise frames and the bottom frame matches 0 tiles (max < 0.30),
        # check whether an alternate non-noise slice strongly matches multiple tiles in the grid.
        if len(clean_examples) >= 2 and (not scores or max(scores) < 0.30):
            for alt_i in range(len(clean_examples) - 2, -1, -1):
                alt_idx = _pick_group_for_example(ex_probs[alt_i])
                if alt_idx == t_idx:
                    continue
                alt_scores = [float(row[alt_idx]) for row in tile_probs]
                alt_strong = sum(1 for i in range(n_tiles) if tile_preds[i] == alt_idx and alt_scores[i] >= 0.50)
                if alt_strong >= 3:
                    t_idx = alt_idx
                    scores = alt_scores
                    decisions = [bool(tile_preds[i] == t_idx and scores[i] >= 0.34) for i in range(n_tiles)]
                    break

        # Never force-click a boat/unrelated tile (score ~0.06) on a genuine 0-match grid (Skip).
        if n_tiles >= 9 and not any(decisions) and scores and max(scores) >= 0.32:
            best_i = int(np.argmax(scores))
            decisions[best_i] = True
        return decisions, scores

    def classify_by_example(
        self,
        images: list[Image.Image],
        example_images: list[Image.Image],
        parsed: ParsedPrompt,
    ) -> tuple[list[bool], list[float]]:
        """Classify 3x3 binary tiles using unpacked example image(s) + cached taxonomy inference."""
        if not images:
            return [], []
        if not example_images:
            return self.classify_tiles(images, parsed)

        clean_examples = self._unpack_example_strips(example_images)
        q_low = parsed.raw_question.lower()

        if "wheel" in q_low:
            return self._classify_by_taxonomy(
                images,
                clean_examples,
                cache_key="wheels_v2",
                groups=_WHEEL_GROUPS,
                forbid_example_groups={"0_wheels"},
            )

        if "leg" in q_low:
            return self._classify_by_taxonomy(
                images,
                clean_examples,
                cache_key="legs_v1",
                groups=_LEG_GROUPS,
            )

        if any(k in q_low for k in ("habitat", "environment", "travel", "medium")):
            return self._classify_by_taxonomy(
                images,
                clean_examples,
                cache_key="medium_v1",
                groups=_MEDIUM_GROUPS,
            )

        ex_img = clean_examples[-1]
        aug_examples = [ex_img, ex_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
        vis_scores = self.similarity_to_examples(images, aug_examples)
        raw_cos = np.array([s * 2.0 - 1.0 for s in vis_scores], dtype=np.float32)
        mean_c = float(np.mean(raw_cos))
        std_c = float(np.std(raw_cos))
        adaptive_cos = max(0.24, mean_c + 0.18 * std_c)
        decisions = [bool(c >= adaptive_cos) for c in raw_cos]
        if len(images) >= 9:
            n_pos = sum(decisions)
            order = np.argsort(-raw_cos)
            if n_pos == 0 and float(raw_cos[int(order[0])]) >= 0.22:
                for idx in order[:2]:
                    decisions[int(idx)] = True
            elif n_pos > 6:
                decisions = [False] * len(images)
                for idx in order[:4]:
                    decisions[int(idx)] = True
        return decisions, vis_scores

    def export_image_encoder_onnx(self, output_path: Path) -> Path:
        """Export the visual backbone to ONNX for standalone onnxruntime-gpu deployment."""
        self.load()
        assert self._model is not None
        output_path.parent.mkdir(parents=True, exist_ok=True)
        visual = self._model.visual.eval().float().cpu()
        dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
        export_kw: dict[str, Any] = {
            "input_names": ["image"],
            "output_names": ["embedding"],
            "dynamic_axes": {"image": {0: "batch"}, "embedding": {0: "batch"}},
            "opset_version": 18,
        }
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kw["dynamo"] = False
        torch.onnx.export(visual, dummy, str(output_path), **export_kw)
        logger.info(f"Exported CLIP visual encoder ONNX to {output_path}")
        return output_path
