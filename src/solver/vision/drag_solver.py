from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np
from PIL import Image

from solver.schemas import DragPrediction
from solver.vision.area_detector import AreaDetector
from solver.vision.clip_classifier import ClipTileClassifier
from solver.vision.prompt_parser import parse_prompt


def _extract_piece_mask(piece_rgba: np.ndarray) -> np.ndarray:
    """Extract foreground mask from alpha channel or border-color estimation."""
    if piece_rgba.shape[2] == 4:
        alpha = piece_rgba[:, :, 3]
        if np.min(alpha) < 245:
            return (alpha > 32).astype(np.uint8) * 255

    # Estimate background color from outer 2-pixel border
    rgb = piece_rgba[:, :, :3]
    border = np.concatenate(
        [
            rgb[:2, :, :].reshape(-1, 3),
            rgb[-2:, :, :].reshape(-1, 3),
            rgb[:, :2, :].reshape(-1, 3),
            rgb[:, -2:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(border, axis=0)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg_color.astype(np.float32), axis=2)
    mask = (dist > 18.0).astype(np.uint8) * 255
    if np.count_nonzero(mask) < mask.size * 0.05:
        mask = np.full(mask.shape, 255, dtype=np.uint8)
    return mask


def _edge_map(bgr_or_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr_or_rgb[:, :, :3], cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mx = float(np.max(mag))
    if mx > 1e-5:
        mag /= mx
    return mag.astype(np.float32)


class DragDropSolver:
    """Solves hCaptcha image_drag_drop via edge-masked template matching and semantic detection."""

    def __init__(self, area_detector: AreaDetector, clip_classifier: ClipTileClassifier) -> None:
        self._area = area_detector
        self._clip = clip_classifier

    def match_puzzle_slot(
        self,
        background: Image.Image,
        piece: Image.Image,
        scales: tuple[float, ...] = (0.75, 0.85, 0.95, 1.0, 1.05, 1.15, 1.25),
        exclude_points: list[tuple[int, int]] | None = None,
        min_x: int = 0,
    ) -> tuple[int, int, float]:
        """Locate the (center_x, center_y, confidence) where `piece` fits inside `background`."""
        bg_rgb = np.asarray(background.convert("RGB"))
        bg_h, bg_w = bg_rgb.shape[:2]
        if bg_h < 16 or bg_w < 16:
            return bg_w // 2, bg_h // 2, 0.0
        bg_edges = _edge_map(bg_rgb)

        piece_rgba = np.asarray(piece.convert("RGBA"))
        if piece_rgba.shape[0] < 4 or piece_rgba.shape[1] < 4:
            return bg_w // 2, bg_h // 2, 0.0
        raw_mask = _extract_piece_mask(piece_rgba)

        # Tighten crop around foreground mask with 2px padding so Canny captures full outline
        ys, xs = np.where(raw_mask > 0)
        if len(xs) > 0 and len(ys) > 0:
            x0 = max(0, int(xs.min()) - 2)
            x1 = min(piece_rgba.shape[1], int(xs.max()) + 3)
            y0 = max(0, int(ys.min()) - 2)
            y1 = min(piece_rgba.shape[0], int(ys.max()) + 3)
            piece_rgba = piece_rgba[y0:y1, x0:x1]
            raw_mask = raw_mask[y0:y1, x0:x1]

        bg_gray = cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        piece_gray = cv2.cvtColor(piece_rgba[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        piece_edges = _edge_map(piece_rgba)
        p_h, p_w = piece_edges.shape[:2]

        best_score = -1.0
        best_cx, best_cy = bg_w // 2, bg_h // 2

        for scale in scales:
            tw = max(12, int(round(p_w * scale)))
            th = max(12, int(round(p_h * scale)))
            if tw >= bg_w - 4 or th >= bg_h - 4:
                continue

            scaled_gray = cv2.resize(piece_gray, (tw, th), interpolation=cv2.INTER_AREA)
            scaled_edges = cv2.resize(piece_edges, (tw, th), interpolation=cv2.INTER_AREA)
            scaled_mask = cv2.resize(raw_mask, (tw, th), interpolation=cv2.INTER_NEAREST)

            # Pad 2px around scaled_mask so boundary Canny captures the full closed perimeter
            padded = np.pad(scaled_mask, 2, mode="constant", constant_values=0)
            outline = cv2.Canny(padded, 50, 150)[2:-2, 2:-2].astype(np.float32) / 255.0
            outline = cv2.GaussianBlur(outline, (3, 3), 0)
            outline_mx = float(outline.max())
            if outline_mx > 1e-5:
                outline /= outline_mx

            mask_f = (scaled_mask > 0).astype(np.float32)
            # Zero-mean normalized cross-correlation for interior texture & edge template
            res_tex = cv2.matchTemplate(bg_gray, scaled_gray, cv2.TM_CCOEFF_NORMED, mask=mask_f)
            res_edge = cv2.matchTemplate(bg_edges, scaled_edges, cv2.TM_CCOEFF_NORMED, mask=mask_f)
            res_outline = cv2.matchTemplate(bg_edges, outline, cv2.TM_CCOEFF_NORMED)

            res_tex = np.nan_to_num(res_tex, nan=0.0, posinf=0.0, neginf=0.0)
            res_edge = np.nan_to_num(res_edge, nan=0.0, posinf=0.0, neginf=0.0)
            res_outline = np.nan_to_num(res_outline, nan=0.0, posinf=0.0, neginf=0.0)

            combined = 0.45 * np.maximum(res_tex, 0.0) + 0.30 * np.maximum(res_edge, 0.0) + 0.35 * np.maximum(res_outline, 0.0)
            if min_x > 0:
                cut_col = max(0, min(combined.shape[1] - 1, min_x - tw // 2))
                combined[:, :cut_col] = -1.0
            if exclude_points:
                for ex_pt, ey_pt in exclude_points:
                    gx0 = max(0, ex_pt - tw // 2 - 22)
                    gx1 = min(combined.shape[1], ex_pt - tw // 2 + 22)
                    gy0 = max(0, ey_pt - th // 2 - 22)
                    gy1 = min(combined.shape[0], ey_pt - th // 2 + 22)
                    if gx1 > gx0 and gy1 > gy0:
                        combined[gy0:gy1, gx0:gx1] = -1.0

            _, max_val, _, max_loc = cv2.minMaxLoc(combined)
            if max_val > best_score:
                best_score = float(max_val)
                best_cx = int(max_loc[0] + tw // 2)
                best_cy = int(max_loc[1] + th // 2)

        conf = max(0.0, min(1.0, best_score))
        return best_cx, best_cy, round(conf, 4)

    def solve(
        self,
        background: Image.Image,
        question: str,
        piece_images: list[Image.Image] | None = None,
        entities: list[dict[str, Any]] | None = None,
    ) -> list[DragPrediction]:
        bg_w, bg_h = background.size
        parsed = parse_prompt(question)
        entities = entities or []
        piece_images = piece_images or []

        # Case 1: Piece / character sprite template matching whenever entity piece images are provided!
        predictions: list[DragPrediction] = []
        if piece_images:
            used_targets: list[tuple[int, int]] = []
            for idx, piece in enumerate(piece_images):
                ent = entities[idx] if idx < len(entities) else {}
                coords = ent.get("coords") if isinstance(ent, dict) else None
                if isinstance(coords, list) and len(coords) >= 2:
                    sx, sy = int(coords[0]), int(coords[1])
                else:
                    sx = min(bg_w - 30, 50 + idx * 80)
                    sy = max(30, bg_h - 45)

                # Exclude left entity tray if source piece starts inside left tray
                tray_min_x = int(bg_w * 0.28) if sx < bg_w * 0.28 else 0
                ex, ey, conf = self.match_puzzle_slot(
                    background,
                    piece,
                    exclude_points=used_targets,
                    min_x=tray_min_x,
                )
                used_targets.append((ex, ey))
                ent_name = None
                if isinstance(ent, dict):
                    ent_name = ent.get("entity_name") if ent.get("entity_name") is not None else ent.get("entity_id")
                predictions.append(
                    DragPrediction(
                        start_x=sx,
                        start_y=sy,
                        end_x=ex,
                        end_y=ey,
                        confidence=conf,
                        entity_id=str(ent_name) if ent_name is not None else None,
                    )
                )
            return predictions

        # Case 2: Explicit semantic "drag <source> to <destination>" (no piece_images given)
        m = re.search(r"drag\s+(?:the\s+)?(.+?)\s+(?:to|into|onto)\s+(?:the\s+)?(.+?)$", question.strip(), re.I)
        if m and not parsed.is_drag_puzzle:
            src_phrase = m.group(1).strip(" .!?")
            dst_phrase = m.group(2).strip(" .!?")
            if not any(k in dst_phrase.lower() for k in ("complete", "image", "matching")):
                src_parsed = parse_prompt(src_phrase)
                dst_parsed = parse_prompt(dst_phrase)
                src_pts = self._area.solve(background, src_parsed, top_k=1)
                dst_pts = self._area.solve(background, dst_parsed, top_k=1)
                if src_pts and dst_pts:
                    sx, sy = src_pts[0].x, src_pts[0].y
                    if entities and isinstance(entities[0].get("coords"), list) and len(entities[0]["coords"]) >= 2:
                        sx, sy = int(entities[0]["coords"][0]), int(entities[0]["coords"][1])
                    return [
                        DragPrediction(
                            start_x=sx,
                            start_y=sy,
                            end_x=dst_pts[0].x,
                            end_y=dst_pts[0].y,
                            confidence=round((src_pts[0].confidence + dst_pts[0].confidence) * 0.5, 4),
                            entity_id=str(entities[0].get("entity_id")) if entities else None,
                        )
                    ]

        # Case 3: No separate piece image; split puzzle tray vs background or detect hole
        pts = self._area.solve(background, parsed, top_k=1)
        ex, ey, conf = (pts[0].x, pts[0].y, pts[0].confidence) if pts else (bg_w // 2, bg_h // 2, 0.25)
        sx, sy = max(25, bg_w // 6), max(25, bg_h - 45)
        if entities and isinstance(entities[0].get("coords"), list) and len(entities[0]["coords"]) >= 2:
            sx, sy = int(entities[0]["coords"][0]), int(entities[0]["coords"][1])
        return [
            DragPrediction(
                start_x=sx,
                start_y=sy,
                end_x=ex,
                end_y=ey,
                confidence=conf,
                entity_id=str(entities[0].get("entity_id")) if entities else None,
            )
        ]
