from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from loguru import logger
from PIL import Image

from solver.schemas import PointPrediction
from solver.vision.clip_classifier import ClipTileClassifier
from solver.vision.prompt_parser import ParsedPrompt


@dataclass(slots=True)
class CandidateBox:
    x1: float
    y1: float
    x2: float
    y2: float
    det_conf: float
    label: str = ""
    click_point: tuple[int, int] | None = None
    mask: np.ndarray | None = None

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


def _iou(a: CandidateBox, b: CandidateBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0


def _nms_boxes(boxes: list[CandidateBox], iou_thresh: float = 0.45) -> list[CandidateBox]:
    ordered = sorted(boxes, key=lambda b: b.det_conf, reverse=True)
    kept: list[CandidateBox] = []
    for box in ordered:
        if all(_iou(box, k) < iou_thresh for k in kept):
            kept.append(box)
    return kept


def _largest_cc(mask_u8: np.ndarray) -> np.ndarray:
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_lbl <= 1:
        return mask_u8
    best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == best_lbl, np.uint8(255), np.uint8(0))


def _interior_pole(mask_u8: np.ndarray) -> tuple[int, int]:
    """Return the deepest interior pixel (pole of inaccessibility) inside a concave L/U/T/Z mask."""
    padded = cv2.copyMakeBorder(mask_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)
    if max_val > 0:
        px = max(0, min(mask_u8.shape[1] - 1, int(max_loc[0]) - 1))
        py = max(0, min(mask_u8.shape[0] - 1, int(max_loc[1]) - 1))
        return px, py
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) > 0:
        return int(round(float(xs.mean()))), int(round(float(ys.mean())))
    return mask_u8.shape[1] // 2, mask_u8.shape[0] // 2


def _split_if_merged(mask_u8: np.ndarray, min_px: float) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Split adjacent shapes touching via faint border halos using distance-transform watershed."""
    padded = cv2.copyMakeBorder(mask_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    max_d = float(dist.max())
    if max_d < 6.0:
        return [(0, 0, mask_u8.shape[1], mask_u8.shape[0], mask_u8)]
    dil = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    peaks = ((dist == dil) & (dist >= max(5.5, max_d * 0.58))).astype(np.uint8) * 255
    peaks = cv2.dilate(peaks, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n_m, markers = cv2.connectedComponents(peaks)
    if n_m <= 2:
        return [(0, 0, mask_u8.shape[1], mask_u8.shape[0], mask_u8)]

    elev = np.clip(255.0 - (dist / max_d) * 255.0, 0, 255).astype(np.uint8)
    ws = markers.astype(np.int32) + 1
    ws[mask_u8 == 0] = 0
    cv2.watershed(cv2.cvtColor(elev, cv2.COLOR_GRAY2BGR), ws)
    parts: list[tuple[int, int, int, int, np.ndarray]] = []
    for lid in range(2, n_m + 1):
        part = _largest_cc(((ws == lid) & (mask_u8 > 0)).astype(np.uint8) * 255)
        if np.count_nonzero(part) < min_px:
            continue
        ys, xs = np.where(part > 0)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        parts.append((x0, y0, x1 - x0, y1 - y0, part[y0:y1, x0:x1]))
    return parts if len(parts) >= 2 else [(0, 0, mask_u8.shape[1], mask_u8.shape[0], mask_u8)]


@lru_cache(maxsize=8)
def _get_rotation_matrices(canvas_px: int, step_deg: int = 6) -> tuple[np.ndarray, ...]:
    center = (canvas_px * 0.5, canvas_px * 0.5)
    return tuple(cv2.getRotationMatrix2D(center, a, 1.0) for a in range(0, 360, step_deg))


@lru_cache(maxsize=1)
def _yolo_fp16_arg_name() -> str | None:
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            return "quantize"
        if "half" in DEFAULT_CFG_DICT:
            return "half"
    except Exception:
        pass
    return None


def _build_shape_descriptors(
    boxes: list[CandidateBox],
    canvas_px: int = 48,
) -> list[tuple[np.ndarray, np.ndarray, float, float, float]]:
    if not boxes:
        return []
    valid_masks = [b.mask for b in boxes if b.mask is not None and b.mask.size > 0]
    if len(valid_masks) != len(boxes):
        return []

    max_span = max(max(m.shape[1], m.shape[0]) for m in valid_masks) + 8
    global_scale = (canvas_px - 6) / max(1.0, float(max_span))
    raw_areas = [max(16.0, float(np.count_nonzero(m))) for m in valid_masks]
    med_area = float(np.median(raw_areas))

    descs: list[tuple[np.ndarray, np.ndarray, float, float, float]] = []
    for m, raw_px in zip(valid_masks, raw_areas):
        bh, bw = m.shape[:2]
        # Mild 22% area-damping compensates 1px white-vs-black border halo while preserving true 4-cube vs 9-cube scale
        scale = global_scale * float((med_area / raw_px) ** 0.22)
        max_dim = max(bw, bh) * scale
        if max_dim > canvas_px - 6:
            scale *= (canvas_px - 6) / max_dim
        sw = max(5, int(round(bw * scale)))
        sh = max(5, int(round(bh * scale)))
        resized = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA)
        canv = np.zeros((canvas_px, canvas_px), dtype=np.float32)
        ox, oy = (canvas_px - sw) // 2, (canvas_px - sh) // 2
        canv[oy : oy + sh, ox : ox + sw] = resized.astype(np.float32) / 255.0

        ys, xs = np.where(canv > 0.35)
        if len(xs) > 0:
            mat = np.float32([[1, 0, canvas_px * 0.5 - float(xs.mean())], [0, 1, canvas_px * 0.5 - float(ys.mean())]])
            canv = cv2.warpAffine(canv, mat, (canvas_px, canvas_px))

        bin_u8 = (canv > 0.35).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(bin_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_u8 = np.zeros_like(bin_u8)
        if cnts:
            cv2.drawContours(hull_u8, [cv2.convexHull(np.vstack(cnts))], -1, 255, -1)
        pocket = np.clip(hull_u8.astype(np.float32) / 255.0 - canv, 0.0, 1.0)

        fg_area = float(canv.sum())
        hull_area = max(1.0, float(hull_u8.sum()) / 255.0)
        solidity = fg_area / hull_area

        ys2, xs2 = np.where(canv > 0.35)
        if len(xs2) >= 5:
            pts = np.stack([xs2.astype(np.float32), ys2.astype(np.float32)], axis=1)
            eigvals = np.sort(np.maximum(1e-3, np.linalg.eigvalsh(np.cov(pts, rowvar=False))))
            elong = float(np.sqrt(eigvals[1] / eigvals[0]))
        else:
            elong = 1.0

        descs.append(
            (
                cv2.GaussianBlur(canv, (3, 3), 0.55),
                cv2.GaussianBlur(pocket, (3, 3), 0.55),
                raw_px,
                solidity,
                elong,
            )
        )
    return descs


def _dihedral_similarity_matrix(
    descs: list[tuple[np.ndarray, np.ndarray, float, float, float]],
) -> np.ndarray:
    """BLAS-GEMM vectorized 120-transform Dihedral Soft-Dice + smooth Concavity-Pocket matcher."""
    n = len(descs)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    sz = descs[0][0].shape[0]
    rot_mats = _get_rotation_matrices(sz, 6)
    t_cnt = len(rot_mats) * 2

    fg_orig = np.stack([d[0].reshape(-1) for d in descs], axis=0)  # [N, D]
    pk_orig = np.stack([d[1].reshape(-1) for d in descs], axis=0)  # [N, D]
    fg_sq_o = np.sum(fg_orig * fg_orig, axis=1)
    pk_sq_o = np.sum(pk_orig * pk_orig, axis=1)

    fg_var = np.empty((n * t_cnt, sz * sz), dtype=np.float32)
    pk_var = np.empty((n * t_cnt, sz * sz), dtype=np.float32)
    row = 0
    for fg, pk, _, _, _ in descs:
        for flip_flag in (False, True):
            b_fg = cv2.flip(fg, 1) if flip_flag else fg
            b_pk = cv2.flip(pk, 1) if flip_flag else pk
            for rm in rot_mats:
                fg_var[row] = cv2.warpAffine(b_fg, rm, (sz, sz)).reshape(-1)
                pk_var[row] = cv2.warpAffine(b_pk, rm, (sz, sz)).reshape(-1)
                row += 1

    fg_sq_v = np.sum(fg_var * fg_var, axis=1).reshape(n, t_cnt)
    pk_sq_v = np.sum(pk_var * pk_var, axis=1).reshape(n, t_cnt)
    fg_dots = (fg_var @ fg_orig.T).reshape(n, t_cnt, n)
    pk_dots = (pk_var @ pk_orig.T).reshape(n, t_cnt, n)

    sim = np.eye(n, dtype=np.float32)
    for i in range(n):
        area_i, sol_i, el_i = descs[i][2], descs[i][3], descs[i][4]
        for j in range(i + 1, n):
            area_j, sol_j, el_j = descs[j][2], descs[j][3], descs[j][4]
            fg_dice = (2.0 * fg_dots[j, :, i]) / (fg_sq_v[j] + fg_sq_o[i] + 1e-5)

            # Smooth concavity weight: convex 2x2 cubes (solidity >= 0.86) use pure fg_dice without
            # getting penalized by tiny diagonal staircase noise; concave L/T/U/Z shapes get 32% pocket Dice.
            conc_w = float(np.clip((0.86 - min(sol_i, sol_j)) / 0.14, 0.0, 1.0)) * 0.32
            if conc_w > 0.01:
                pk_dice = (2.0 * pk_dots[j, :, i]) / (pk_sq_v[j] + pk_sq_o[i] + 4.0)
                aligned_score = float(np.max((1.0 - conc_w) * fg_dice + conc_w * pk_dice))
            else:
                aligned_score = float(np.max(fg_dice))

            raw_ratio = min(area_i, area_j) / max(1.0, max(area_i, area_j))
            size_gate = 0.42 + 0.58 * raw_ratio
            sol_sim = max(0.0, 1.0 - abs(sol_i - sol_j) * 1.5)
            el_ratio = min(el_i, el_j) / max(1e-3, max(el_i, el_j))
            sim[i, j] = sim[j, i] = float(
                aligned_score * size_gate * (0.72 + 0.28 * sol_sim) * (0.72 + 0.28 * el_ratio)
            )
    return sim


class AreaDetector:
    """Open-vocabulary YOLO-World + CLIP + Dihedral Morphological Silhouette area_select localizer."""

    def __init__(
        self,
        clip_classifier: ClipTileClassifier,
        yolo_model_name: str = "yolov8s-worldv2.pt",
        device: str = "cuda",
        conf_threshold: float = 0.18,
        weights_dir: Path | None = None,
    ) -> None:
        self._clip = clip_classifier
        self._yolo_model_name = yolo_model_name
        self._device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._conf = conf_threshold
        self._weights_dir = weights_dir
        self._yolo: Any = None
        self._custom_yolos: dict[str, Any] = {}
        self._rng = random.Random()

    @property
    def is_loaded(self) -> bool:
        return self._yolo is not None

    def load(self) -> None:
        if self._yolo is not None:
            return
        from ultralytics import YOLO, YOLOWorld

        model_ref = self._yolo_model_name
        if self._weights_dir and not Path(model_ref).is_absolute():
            self._weights_dir.mkdir(parents=True, exist_ok=True)
            model_ref = str(self._weights_dir / model_ref)

        logger.info(f"Loading open-vocab detector '{model_ref}' on {self._device}")
        if "world" in Path(model_ref).name.lower():
            self._yolo = YOLOWorld(model_ref)
        else:
            self._yolo = YOLO(model_ref)

    def unload(self) -> None:
        self._yolo = None
        self._custom_yolos.clear()
        if self._device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _get_detector(self, custom_yolo_path: Path | None) -> Any:
        if custom_yolo_path and custom_yolo_path.is_file():
            key = str(custom_yolo_path)
            if key not in self._custom_yolos:
                from ultralytics import YOLO

                logger.info(f"Loading custom fine-tuned YOLO model: {custom_yolo_path}")
                self._custom_yolos[key] = YOLO(key, task="detect")
            return self._custom_yolos[key]
        self.load()
        return self._yolo

    def _propose_saliency_boxes(self, image: Image.Image, include_grid: bool = True) -> list[CandidateBox]:
        """Contour-based object proposals + optional overlapping grid fallback."""
        arr = np.asarray(image.convert("RGB"))
        h, w = arr.shape[:2]
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 35, 130)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        dilated = cv2.dilate(edges, kernel, iterations=2)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[CandidateBox] = []
        img_area = float(w * h)
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area < img_area * 0.008 or area > img_area * 0.72:
                continue
            boxes.append(CandidateBox(float(x), float(y), float(x + bw), float(y + bh), 0.35, "contour"))

        if include_grid:
            grid_cols, grid_rows = 3, 3
            cell_w, cell_h = w / grid_cols, h / grid_rows
            for r in range(grid_rows):
                for c in range(grid_cols):
                    x1 = max(0.0, c * cell_w - cell_w * 0.12)
                    y1 = max(0.0, r * cell_h - cell_h * 0.12)
                    x2 = min(float(w), (c + 1) * cell_w + cell_w * 0.12)
                    y2 = min(float(h), (r + 1) * cell_h + cell_h * 0.12)
                    boxes.append(CandidateBox(x1, y1, x2, y2, 0.22, "grid"))
        return boxes

    def detect_candidates(
        self,
        image: Image.Image,
        classes: list[str],
        custom_yolo_path: Path | None = None,
        conf: float | None = None,
    ) -> list[CandidateBox]:
        detector = self._get_detector(custom_yolo_path)
        if hasattr(detector, "set_classes") and custom_yolo_path is None:
            unique_classes = list(dict.fromkeys([c for c in classes if c]))
            if unique_classes:
                detector.set_classes(unique_classes)

        pred_kw: dict[str, Any] = {
            "source": image.convert("RGB"),
            "conf": self._conf if conf is None else conf,
            "device": 0 if self._device == "cuda" else "cpu",
            "verbose": False,
        }
        fp16_arg = _yolo_fp16_arg_name()
        if fp16_arg == "half" and self._device == "cuda":
            pred_kw["half"] = True
        results = detector.predict(**pred_kw)
        boxes: list[CandidateBox] = []
        if results:
            res = results[0]
            names = res.names or {}
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for coords, score, cid in zip(xyxy, confs, clss):
                    boxes.append(
                        CandidateBox(
                            x1=float(coords[0]),
                            y1=float(coords[1]),
                            x2=float(coords[2]),
                            y2=float(coords[3]),
                            det_conf=float(score),
                            label=str(names.get(int(cid), "")),
                        )
                    )
        return _nms_boxes(boxes, iou_thresh=0.5)

    def _jittered_interior_point(self, box: CandidateBox, img_w: int, img_h: int) -> tuple[int, int]:
        """Click guaranteed inside concave L/U/T/Z shapes when silhouette mask is available."""
        if box.click_point is not None:
            px0, py0 = box.click_point
            # Apply tiny human micro-jitter (±2px) while verifying pixel stays strictly inside mask
            if box.mask is not None and box.mask.size > 0:
                mh, mw = box.mask.shape[:2]
                ox, oy = int(round(box.x1)), int(round(box.y1))
                for _ in range(6):
                    jx = self._rng.randint(-1, 1)
                    jy = self._rng.randint(-1, 1)
                    tx, ty = px0 + jx, py0 + jy
                    rx, ry = tx - ox, ty - oy
                    if 0 <= rx < mw and 0 <= ry < mh and box.mask[ry, rx] > 0:
                        return max(2, min(img_w - 3, tx)), max(2, min(img_h - 3, ty))
            return max(2, min(img_w - 3, px0)), max(2, min(img_h - 3, py0))

        cx, cy = box.center
        jx = self._rng.uniform(-0.12, 0.12) * box.width
        jy = self._rng.uniform(-0.12, 0.12) * box.height
        px = int(max(2, min(img_w - 3, round(cx + jx))))
        py = int(max(2, min(img_h - 3, round(cy + jy))))
        return px, py

    def _extract_grid_tile_boxes(self, image: Image.Image) -> list[CandidateBox]:
        """Detect a centered 3x3 puzzle grid (e.g. pattern outlier challenges) via morphological line extraction."""
        arr = np.asarray(image.convert("RGB"))
        h, w = arr.shape[:2]
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
        _, bw = cv2.threshold(tophat, 25, 255, cv2.THRESH_BINARY)
        horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, int(w * 0.25)), 1)))
        vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(24, int(h * 0.25)))))
        grid_mask = cv2.bitwise_or(horiz, vert)

        ys, xs = np.where(grid_mask > 0)
        if len(xs) < 40 or len(ys) < 40:
            return []

        gx0, gx1 = int(xs.min()), int(xs.max())
        gy0, gy1 = int(ys.min()), int(ys.max())
        gw, gh = gx1 - gx0, gy1 - gy0
        if gw < w * 0.38 or gh < h * 0.55 or not (0.75 <= (gw / max(1, gh)) <= 1.35):
            return []

        cell_w = gw / 3.0
        cell_h = gh / 3.0
        pad_x = cell_w * 0.08
        pad_y = cell_h * 0.08
        boxes: list[CandidateBox] = []
        for r in range(3):
            for c in range(3):
                bx1 = gx0 + c * cell_w + pad_x
                by1 = gy0 + r * cell_h + pad_y
                bx2 = gx0 + (c + 1) * cell_w - pad_x
                by2 = gy0 + (r + 1) * cell_h - pad_y
                boxes.append(CandidateBox(bx1, by1, bx2, by2, 0.9, f"grid_{r}_{c}"))
        return boxes

    def _dual_scale_similarity(self, image: Image.Image, obj_boxes: list[CandidateBox]) -> np.ndarray:
        """Compute dual-scale CLIP similarity matrix across candidate boxes."""
        img_w, img_h = image.size
        crops: list[Image.Image] = []
        inner_crops: list[Image.Image] = []
        for b in obj_boxes:
            # Pad tight masks slightly so CLIP sees full context
            px, py = b.width * 0.10, b.height * 0.10
            cx1 = max(0, int(round(b.x1 - px)))
            cy1 = max(0, int(round(b.y1 - py)))
            cx2 = min(img_w, max(cx1 + 4, int(round(b.x2 + px))))
            cy2 = min(img_h, max(cy1 + 4, int(round(b.y2 + py))))
            crops.append(image.crop((cx1, cy1, cx2, cy2)))

            mx, my = b.width * 0.14, b.height * 0.14
            ix1 = max(0, int(round(b.x1 + mx)))
            iy1 = max(0, int(round(b.y1 + my)))
            ix2 = min(img_w, max(ix1 + 4, int(round(b.x2 - mx))))
            iy2 = min(img_h, max(iy1 + 4, int(round(b.y2 - my))))
            inner_crops.append(image.crop((ix1, iy1, ix2, iy2)))

        e_full = self._clip.encode_images(crops)
        e_inner = self._clip.encode_images(inner_crops)
        return 0.5 * (e_full @ e_full.T) + 0.5 * (e_inner @ e_inner.T)

    def _propose_foreground_shapes(self, image: Image.Image, pad_px: float = 0.0) -> list[CandidateBox]:
        """Extract compact 3D polycubes / foreground icons over multi-colored geometric & ring backgrounds."""
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        if min(h, w) < 24:
            return []
        med = cv2.medianBlur(rgb, 3)
        gray = cv2.cvtColor(med, cv2.COLOR_RGB2GRAY)
        span = (med.max(axis=2).astype(np.int16) - med.min(axis=2).astype(np.int16)).astype(np.uint8)

        k_sz = max(33, int(round(min(h, w) * 0.106)) | 1)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))

        gray_th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, se).astype(np.float32)
        gray_bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se).astype(np.float32)
        gray_tb = np.maximum(gray_th, gray_bh)

        span_bh = cv2.morphologyEx(span, cv2.MORPH_BLACKHAT, se).astype(np.float32)
        span_th = cv2.morphologyEx(span, cv2.MORPH_TOPHAT, se).astype(np.float32)
        chroma_term = np.maximum(0.0, 1.25 * span_bh - 0.80 * span_th)

        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))).astype(np.float32)
        grad_box = cv2.boxFilter(grad, -1, (9, 9))
        bg_grad = float(np.percentile(grad_box, 65))
        edge_excess = np.maximum(0.0, grad_box - bg_grad) * 1.15

        response = np.maximum(np.maximum(gray_tb, chroma_term), edge_excess)
        # Adaptive tail-suppression kills both vivid and pale-pastel flat background polygon interiors
        span_bg_floor = max(16.0, float(np.percentile(span, 20)) * 0.72)
        flat_bg = (span > span_bg_floor) & (grad_box < max(20.0, bg_grad * 1.35)) & (gray_tb < 28.0) & (span_bh < 14.0)
        response[flat_bg] = 0.0
        response[(span > 35) & (grad_box < max(20.0, bg_grad * 1.25))] = 0.0

        th = max(14.0, float(np.percentile(response, 86)))
        mask = (response > th).astype(np.uint8) * 255
        se3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        se5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, se5)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[CandidateBox] = []
        img_area = float(w * h)
        min_px = img_area * 0.0014

        for cnt in cnts:
            x, y, bw, bh = cv2.boundingRect(cnt)
            bbox_area = bw * bh
            if bbox_area < img_area * 0.0020 or bbox_area > img_area * 0.65:
                continue
            if (x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1) and min(bw, bh) < 16:
                continue

            sub_cnt = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(sub_cnt, [cnt - np.array([[[x, y]]])], -1, 255, -1)
            local_resp = response[y : y + bh, x : x + bw]
            local_gb = grad_box[y : y + bh, x : x + bw]
            p96 = float(np.percentile(local_resp[sub_cnt > 0], 96))
            box_th = max(th * 0.88, min(26.0, 0.30 * p96))
            if bbox_area > img_area * 0.032:
                raw_clean = (
                    (sub_cnt > 0)
                    & (local_resp > box_th)
                    & ((local_gb >= max(16.0, bg_grad * 1.15)) | (local_resp > box_th * 1.35))
                ).astype(np.uint8) * 255
            else:
                raw_clean = cv2.bitwise_and(sub_cnt, (local_resp > box_th).astype(np.uint8) * 255)
            raw_clean = cv2.morphologyEx(raw_clean, cv2.MORPH_OPEN, se3)
            raw_clean = cv2.morphologyEx(raw_clean, cv2.MORPH_CLOSE, se5)

            n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(raw_clean, connectivity=8)
            for cid in range(1, n_cc):
                if cc_stats[cid, cv2.CC_STAT_AREA] < min_px:
                    continue
                cx0 = int(cc_stats[cid, cv2.CC_STAT_LEFT])
                cy0 = int(cc_stats[cid, cv2.CC_STAT_TOP])
                cbw = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
                cbh = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
                comp_mask = (cc_labels[cy0 : cy0 + cbh, cx0 : cx0 + cbw] == cid).astype(np.uint8) * 255

                parts = (
                    _split_if_merged(comp_mask, min_px)
                    if (cbw * cbh) > img_area * 0.032
                    else [(0, 0, cbw, cbh, comp_mask)]
                )
                for sx, sy, _, _, smask in parts:
                    smask = _largest_cc(smask)
                    area_px = np.count_nonzero(smask)
                    if area_px < min_px:
                        continue
                    ys, xs = np.where(smask > 0)
                    tx0, tx1 = int(xs.min()), int(xs.max()) + 1
                    ty0, ty1 = int(ys.min()), int(ys.max()) + 1
                    tw, th_box = tx1 - tx0, ty1 - ty0
                    if (tw * th_box) > img_area * 0.16:
                        continue
                    tight = smask[ty0:ty1, tx0:tx1]
                    fx, fy = x + cx0 + sx + tx0, y + cy0 + sy + ty0

                    sub_grad = grad[fy : fy + th_box, fx : fx + tw][tight > 0]
                    if float(np.percentile(sub_grad, 90)) < max(18.0, bg_grad * 1.15):
                        continue
                    if float(np.percentile(sub_grad, 70)) < max(8.0, bg_grad * 0.65) and (area_px / (tw * th_box)) < 0.32:
                        continue

                    px_rel, py_rel = _interior_pole(tight)
                    click_pt = (fx + px_rel, fy + py_rel)
                    if pad_px > 0.0:
                        boxes.append(
                            CandidateBox(
                                max(0.0, float(fx) - pad_px),
                                max(0.0, float(fy) - pad_px),
                                min(float(w), float(fx + tw) + pad_px),
                                min(float(h), float(fy + th_box) + pad_px),
                                0.85,
                                "fg_shape",
                                click_point=click_pt,
                                mask=None,
                            )
                        )
                    else:
                        boxes.append(
                            CandidateBox(
                                float(fx),
                                float(fy),
                                float(fx + tw),
                                float(fy + th_box),
                                0.85,
                                "fg_shape",
                                click_point=click_pt,
                                mask=tight,
                            )
                        )
        return _nms_boxes(boxes, iou_thresh=0.55)

    def _collect_object_boxes(
        self,
        image: Image.Image,
        custom_yolo_path: Path | None,
        min_required: int = 3,
    ) -> list[CandidateBox]:
        img_w, img_h = image.size
        grid_boxes = self._extract_grid_tile_boxes(image)
        if len(grid_boxes) == 9:
            return grid_boxes
        fg_boxes = self._propose_foreground_shapes(image, pad_px=0.0)
        if len(fg_boxes) >= max(3, min_required):
            return fg_boxes
        generic_classes = ["object", "item", "icon", "shape", "animal", "toy", "fruit", "vehicle"]
        boxes = self.detect_candidates(image, generic_classes, custom_yolo_path=custom_yolo_path, conf=0.10)
        contour_boxes = self._propose_saliency_boxes(image, include_grid=(len(fg_boxes) + len(boxes) < min_required))
        all_boxes = _nms_boxes(fg_boxes + boxes + contour_boxes, iou_thresh=0.45)
        canvas_area = float(img_w * img_h)
        return [b for b in all_boxes if b.area < canvas_area * 0.65] or all_boxes

    def _pad_distinct_predictions(
        self,
        preds: list[PointPrediction],
        fallback_boxes: list[CandidateBox],
        top_k: int,
        img_w: int,
        img_h: int,
        label: str,
    ) -> list[PointPrediction]:
        """Guarantee `top_k` distinct click points so multi-click widgets always unlock Next/Verify."""
        if len(preds) >= top_k:
            return preds[:top_k]

        chosen_pts = [(p.x, p.y) for p in preds]
        for box in fallback_boxes:
            if len(preds) >= top_k:
                break
            px, py = self._jittered_interior_point(box, img_w, img_h)
            if all((px - cx) ** 2 + (py - cy) ** 2 >= 22 * 22 for cx, cy in chosen_pts):
                chosen_pts.append((px, py))
                preds.append(
                    PointPrediction(
                        x=px,
                        y=py,
                        confidence=0.25,
                        bbox=[round(box.x1, 1), round(box.y1, 1), round(box.x2, 1), round(box.y2, 1)],
                        label=label,
                    )
                )

        # Last-resort well-spaced fallback anchors if fewer than top_k boxes existed
        anchors = [
            (img_w // 4, img_h // 4),
            ((3 * img_w) // 4, img_h // 4),
            (img_w // 2, img_h // 2),
            (img_w // 4, (3 * img_h) // 4),
            ((3 * img_w) // 4, (3 * img_h) // 4),
        ]
        for ax, ay in anchors:
            if len(preds) >= top_k:
                break
            if all((ax - cx) ** 2 + (ay - cy) ** 2 >= 22 * 22 for cx, cy in chosen_pts):
                chosen_pts.append((ax, ay))
                preds.append(PointPrediction(x=ax, y=ay, confidence=0.15, label=label))
        return preds[:top_k]

    def _solve_pattern_outliers(
        self,
        image: Image.Image,
        custom_yolo_path: Path | None,
        top_k: int,
    ) -> list[PointPrediction]:
        """Detect foreground tiles/objects and select the `top_k` true singletons (lowest nearest-neighbor similarity)."""
        img_w, img_h = image.size
        obj_boxes = self._collect_object_boxes(image, custom_yolo_path=custom_yolo_path, min_required=top_k + 1)
        if len(obj_boxes) <= 1:
            base = [PointPrediction(x=img_w // 2, y=img_h // 2, confidence=0.25, label="pattern_outlier")]
            return self._pad_distinct_predictions(base, obj_boxes, top_k, img_w, img_h, "pattern_outlier")

        clip_sim = self._dual_scale_similarity(image, obj_boxes)
        descs = _build_shape_descriptors(obj_boxes)
        if len(descs) == len(obj_boxes):
            dih_sim = _dihedral_similarity_matrix(descs)
            sim_mat = 0.55 * clip_sim + 0.45 * dih_sim
        else:
            sim_mat = clip_sim

        outlier_scores: list[tuple[CandidateBox, float]] = []
        for idx, box in enumerate(obj_boxes):
            others = np.delete(sim_mat[idx], idx)
            max_neighbor_sim = float(np.max(others))
            outlier_score = max(0.0, min(1.0, 1.0 - max_neighbor_sim))
            outlier_scores.append((box, outlier_score))

        outlier_scores.sort(key=lambda item: item[1], reverse=True)
        preds: list[PointPrediction] = []
        for box, score in outlier_scores[:top_k]:
            px, py = self._jittered_interior_point(box, img_w, img_h)
            preds.append(
                PointPrediction(
                    x=px,
                    y=py,
                    confidence=round(score, 4),
                    bbox=[round(box.x1, 1), round(box.y1, 1), round(box.x2, 1), round(box.y2, 1)],
                    label="pattern_outlier",
                )
            )
        return self._pad_distinct_predictions(preds, obj_boxes, top_k, img_w, img_h, "pattern_outlier")

    def _solve_matching_cluster(
        self,
        image: Image.Image,
        custom_yolo_path: Path | None,
        top_k: int,
        pure_geometric: bool = False,
    ) -> list[PointPrediction]:
        """Find the tightest `top_k` clique of matching 3D shapes/icons using Dihedral Concavity Soft-Dice."""
        img_w, img_h = image.size
        if pure_geometric:
            obj_boxes = self._propose_foreground_shapes(image, pad_px=0.0)
            if len(obj_boxes) < min(3, top_k):
                # Avoid loading heavy 800MB YOLO-World unless morphological extractor found almost nothing
                obj_boxes = self._collect_object_boxes(image, custom_yolo_path=custom_yolo_path, min_required=top_k)
        else:
            obj_boxes = self._collect_object_boxes(image, custom_yolo_path=custom_yolo_path, min_required=top_k)

        if len(obj_boxes) <= 1:
            base = [PointPrediction(x=img_w // 2, y=img_h // 2, confidence=0.25, label="matching_cluster")]
            return self._pad_distinct_predictions(base, obj_boxes, top_k, img_w, img_h, "matching_cluster")

        k = min(top_k, len(obj_boxes))
        descs = _build_shape_descriptors(obj_boxes, canvas_px=48)
        if len(descs) == len(obj_boxes):
            dih_sim = _dihedral_similarity_matrix(descs)
            if pure_geometric:
                # Pure geometry prevents CLIP color-bias (e.g. matching 4 black shapes over 2 black + 2 white L-shapes)
                sim_mat = dih_sim
            else:
                clip_sim = np.clip((self._dual_scale_similarity(image, obj_boxes) + 1.0) * 0.5, 0.0, 1.0)
                sim_mat = 0.78 * dih_sim + 0.22 * clip_sim
        else:
            sim_mat = self._dual_scale_similarity(image, obj_boxes)

        indices = list(range(len(obj_boxes)))
        best_indices: list[int] = indices[:k]
        best_score = -1.0

        if len(indices) <= 15 and k >= 2:
            # Exact maximum-cohesion k-clique search (mean + min pairwise similarity rejects stray shapes!)
            for comb in combinations(indices, k):
                sub = sim_mat[np.ix_(comb, comb)]
                off_diag = sub[np.triu_indices(k, k=1)]
                sc = 0.50 * float(off_diag.mean()) + 0.50 * float(off_diag.min())
                if sc > best_score:
                    best_score = sc
                    best_indices = list(comb)
        else:
            for idx in indices:
                sims = [(j, float(sim_mat[idx, j])) for j in indices if j != idx]
                sims.sort(key=lambda item: item[1], reverse=True)
                group = [idx] + [j for j, _ in sims[: k - 1]]
                sub = sim_mat[np.ix_(group, group)]
                pair_mean = float((sub.sum() - np.trace(sub)) / max(1, k * (k - 1))) if k > 1 else 1.0
                if pair_mean > best_score:
                    best_score = pair_mean
                    best_indices = group

        preds: list[PointPrediction] = []
        for idx in best_indices:
            box = obj_boxes[idx]
            px, py = self._jittered_interior_point(box, img_w, img_h)
            preds.append(
                PointPrediction(
                    x=px,
                    y=py,
                    confidence=round(max(0.0, min(1.0, best_score)), 4),
                    bbox=[round(box.x1, 1), round(box.y1, 1), round(box.x2, 1), round(box.y2, 1)],
                    label="matching_cluster",
                )
            )
        return self._pad_distinct_predictions(preds, obj_boxes, top_k, img_w, img_h, "matching_cluster")

    def solve(
        self,
        image: Image.Image,
        parsed: ParsedPrompt,
        example_images: list[Image.Image] | None = None,
        custom_yolo_path: Path | None = None,
        top_k: int = 1,
    ) -> list[PointPrediction]:
        img_w, img_h = image.size

        # 0. Pattern outlier / matching cluster challenges
        if parsed.is_pattern_outlier:
            return self._solve_pattern_outliers(image, custom_yolo_path=custom_yolo_path, top_k=top_k)
        if parsed.is_matching_cluster and not example_images:
            q_low = parsed.raw_question.lower()
            is_geom = any(w in q_low for w in ("shape", "form"))
            return self._solve_matching_cluster(
                image,
                custom_yolo_path=custom_yolo_path,
                top_k=top_k,
                pure_geometric=is_geom,
            )

        # 1. Visual-match mode (example image given)
        if example_images and (parsed.is_visual_match or parsed.base_noun in {"object", "item", "image", "icon"}):
            fg_boxes = self._propose_foreground_shapes(image, pad_px=6.0)
            generic_classes = ["object", "animal", "vehicle", "icon", "toy", "food", "plant"]
            yolo_boxes = self.detect_candidates(image, generic_classes, custom_yolo_path=custom_yolo_path, conf=0.12)
            boxes = _nms_boxes(fg_boxes + yolo_boxes, iou_thresh=0.45)
            if len(boxes) < max(3, top_k):
                boxes = _nms_boxes(boxes + self._propose_saliency_boxes(image), iou_thresh=0.45)
            if not boxes:
                return self._pad_distinct_predictions([], [], top_k, img_w, img_h, "visual_match")

            crops = [image.crop((int(b.x1), int(b.y1), int(b.x2), int(b.y2))) for b in boxes]
            clean_ex = self._clip._unpack_example_strips(example_images)
            sims = self._clip.similarity_to_examples(crops, [clean_ex[-1]])
            ranked = sorted(
                zip(boxes, sims),
                key=lambda item: item[1] * 0.82 + item[0].det_conf * 0.18,
                reverse=True,
            )
            preds: list[PointPrediction] = []
            for box, sim in ranked[:top_k]:
                px, py = self._jittered_interior_point(box, img_w, img_h)
                preds.append(
                    PointPrediction(
                        x=px,
                        y=py,
                        confidence=round(float(sim), 4),
                        bbox=[round(box.x1, 1), round(box.y1, 1), round(box.x2, 1), round(box.y2, 1)],
                        label="visual_match",
                    )
                )
            return self._pad_distinct_predictions(preds, boxes, top_k, img_w, img_h, "visual_match")

        # 2. Check if image contains a clean 3x3 puzzle grid before invoking heavy detector
        grid_boxes = self._extract_grid_tile_boxes(image)
        if len(grid_boxes) == 9:
            boxes = grid_boxes
            used_fallback = True
        else:
            classes = [parsed.target]
            if parsed.base_noun != parsed.target:
                classes.append(parsed.base_noun)
            boxes = self.detect_candidates(image, classes, custom_yolo_path=custom_yolo_path)

            # Augment descriptive prompts or sparse detections with clean foreground shape proposals + generic YOLO
            is_descriptive = len(parsed.target.split()) >= 3
            if len(boxes) < top_k or is_descriptive:
                fg_boxes = self._propose_foreground_shapes(image, pad_px=8.0)
                generic_boxes = self.detect_candidates(
                    image,
                    ["object", "item", "icon", "animal", "tool", "ball", "vehicle"],
                    custom_yolo_path=custom_yolo_path,
                    conf=0.12,
                )
                contour_boxes = self._propose_saliency_boxes(
                    image,
                    include_grid=(len(boxes) + len(fg_boxes) + len(generic_boxes) < max(3, top_k)),
                )
                boxes = _nms_boxes(boxes + fg_boxes + generic_boxes + contour_boxes, iou_thresh=0.45)
                used_fallback = True
            else:
                used_fallback = False

        if not boxes:
            return self._pad_distinct_predictions([], [], top_k, img_w, img_h, parsed.target)

        crops = [image.crop((int(b.x1), int(b.y1), int(b.x2), int(b.y2))) for b in boxes]
        clip_scores = self._clip.score_tiles(crops, parsed)

        scored: list[tuple[CandidateBox, float]] = []
        for box, c_score in zip(boxes, clip_scores):
            if used_fallback and box.label not in (parsed.target, parsed.base_noun):
                combined = c_score
            else:
                alpha = 0.55 if parsed.attributes else 0.40
                combined = (1.0 - alpha) * box.det_conf + alpha * c_score
            scored.append((box, combined))

        if parsed.spatial_selector and len(scored) > 1:
            scored.sort(key=lambda item: item[1], reverse=True)
            pool = [item for item in scored if item[1] >= max(0.28, scored[0][1] * 0.65)] or scored[:3]
            sel = parsed.spatial_selector
            if sel == "smallest":
                pool.sort(key=lambda item: item[0].area)
            elif sel == "largest":
                pool.sort(key=lambda item: item[0].area, reverse=True)
            elif sel == "leftmost":
                pool.sort(key=lambda item: item[0].center[0])
            elif sel == "rightmost":
                pool.sort(key=lambda item: item[0].center[0], reverse=True)
            elif sel == "top":
                pool.sort(key=lambda item: item[0].center[1])
            elif sel == "bottom":
                pool.sort(key=lambda item: item[0].center[1], reverse=True)
            ordered = pool
        else:
            scored.sort(key=lambda item: item[1], reverse=True)
            ordered = scored

        preds = []
        for box, conf in ordered[:top_k]:
            px, py = self._jittered_interior_point(box, img_w, img_h)
            preds.append(
                PointPrediction(
                    x=px,
                    y=py,
                    confidence=round(float(conf), 4),
                    bbox=[round(box.x1, 1), round(box.y1, 1), round(box.x2, 1), round(box.y2, 1)],
                    label=box.label or parsed.target,
                )
            )
        return self._pad_distinct_predictions(preds, [b for b, _ in ordered], top_k, img_w, img_h, parsed.target)
