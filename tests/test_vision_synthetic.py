from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

from solver.vision.custom_onnx import CustomOnnxRegistry
from solver.vision.drag_solver import DragDropSolver


def test_custom_onnx_registry_and_inference(tmp_path: Path):
    # Export a tiny deterministic binary classifier to tmp_path/airplane.onnx
    class TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(3, 2)
            with torch.no_grad():
                self.fc.weight.zero_()
                self.fc.bias.zero_()
                # Strongly favor class 1 when red channel > blue channel
                self.fc.weight[1, 0] = 3.0
                self.fc.weight[0, 2] = 3.0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.pool(x).flatten(1)
            return self.fc(feat)

    net = TinyNet().eval()
    onnx_path = tmp_path / "airplane.onnx"
    torch.onnx.export(
        net,
        torch.randn(1, 3, 64, 64),
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    (tmp_path / "airplane.json").write_text(
        '{"type": "binary_cls", "input_size": [64, 64], "positive_index": 1, "threshold": 0.5}',
        encoding="utf-8",
    )

    reg = CustomOnnxRegistry(models_dir=tmp_path, use_cuda=False)
    sess = reg.get_binary_session("airplane")
    assert sess is not None

    red_img = Image.new("RGB", (64, 64), (240, 20, 20))
    blue_img = Image.new("RGB", (64, 64), (20, 20, 240))
    probs = sess.predict_binary([red_img, blue_img])
    assert len(probs) == 2
    assert probs[0] > 0.85
    assert probs[1] < 0.15


def test_drag_puzzle_slot_matcher():
    # Create textured background with an authentic missing-slot cutout at (260, 150)
    rng = np.random.default_rng(7)
    bg_arr = rng.integers(40, 210, size=(300, 400, 3), dtype=np.uint8)
    bg_img = Image.fromarray(bg_arr, mode="RGB")

    # Extract 60x60 piece from (230..290, 120..180) center=(260, 150)
    piece_patch = bg_img.crop((230, 120, 290, 180)).convert("RGBA")
    mask = Image.new("L", (60, 60), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((4, 4, 55, 55), radius=10, fill=255)
    piece_patch.putalpha(mask)

    # Darken cutout slot slightly on background to simulate real puzzle hole
    bg_with_hole = bg_img.copy()
    hole_overlay = Image.new("RGBA", (60, 60), (0, 0, 0, 110))
    bg_with_hole.paste(hole_overlay, (230, 120), mask=mask)

    solver = DragDropSolver(area_detector=None, clip_classifier=None)  # type: ignore[arg-type]
    cx, cy, conf = solver.match_puzzle_slot(bg_with_hole, piece_patch, scales=(1.0,))
    assert abs(cx - 260) <= 6
    assert abs(cy - 150) <= 6
    assert conf > 0.3

    # Also test solid opaque cutout silhouette on smooth gradient background
    grad_x = np.linspace(40, 220, 400, dtype=np.uint8)[None, :]
    grad_bg = np.repeat(grad_x, 300, axis=0)
    smooth_bg = Image.fromarray(np.stack([grad_bg, grad_bg, grad_bg], axis=-1), mode="RGB")
    solid_hole = Image.new("RGBA", (60, 60), (20, 20, 20, 255))
    smooth_bg.paste(solid_hole, (140, 90), mask=mask)
    cx2, cy2, conf2 = solver.match_puzzle_slot(smooth_bg, piece_patch, scales=(1.0,))
    assert abs(cx2 - 170) <= 6
    assert abs(cy2 - 120) <= 6
    assert conf2 > 0.25


def test_unpack_example_strips_filters_noise():
    from solver.vision.clip_classifier import ClipTileClassifier

    rng = np.random.default_rng(1)
    noise = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    smooth = np.full((64, 64, 3), 180, dtype=np.uint8)
    strip = np.vstack([noise, smooth, noise])
    slices = ClipTileClassifier._unpack_example_strips([Image.fromarray(strip, mode="RGB")])
    assert len(slices) == 1
    assert np.asarray(slices[0]).mean() > 150


def test_dihedral_matching_cluster_concave_l_shapes():
    import cv2
    from solver.vision.area_detector import AreaDetector

    # Build colorful multi-polygon background (330x330) mimicking hCaptcha 3D shape canvas
    canvas = np.zeros((330, 330, 3), dtype=np.uint8)
    canvas[:, :] = (225, 130, 75)  # orange
    cv2.fillPoly(canvas, [np.array([[0, 0], [190, 0], [130, 210], [0, 170]])], (210, 95, 165))  # pink
    cv2.fillPoly(canvas, [np.array([[180, 120], [330, 90], [330, 330], [140, 330]])], (125, 110, 215))  # purple

    def make_polycube(cells: list[tuple[int, int]], shade: int, unit: int = 12) -> np.ndarray:
        patch = np.zeros((72, 72), dtype=np.uint8)
        for gx, gy in cells:
            x0, y0 = 12 + gx * unit, 12 + gy * unit
            patch[y0 : y0 + unit, x0 : x0 + unit] = shade
        return patch

    # 4-cell L-shape vs 4-cell T-shape vs 5-cell U-shape vs 4-cell 2x2 square
    l_cells = [(0, 0), (0, 1), (0, 2), (1, 2)]
    t_cells = [(0, 0), (1, 0), (2, 0), (1, 1)]
    u_cells = [(0, 0), (0, 1), (1, 1), (2, 1), (2, 0)]
    sq_cells = [(0, 0), (1, 0), (0, 1), (1, 1)]

    l_base = make_polycube(l_cells, 235)
    placements = [
        ("L", (22, 22), l_base, 235),
        ("L", (130, 20), cv2.rotate(l_base, cv2.ROTATE_90_CLOCKWISE), 40),
        ("L", (235, 28), cv2.flip(cv2.rotate(l_base, cv2.ROTATE_180), 1), 135),
        ("L", (28, 215), cv2.rotate(l_base, cv2.ROTATE_90_COUNTERCLOCKWISE), 230),
        ("T", (135, 130), make_polycube(t_cells, 45), 45),
        ("U", (230, 140), make_polycube(u_cells, 235), 235),
        ("SQ", (155, 228), make_polycube(sq_cells, 45, unit=14), 45),
    ]

    gt_l_mask = np.zeros((330, 330), dtype=np.uint8)
    for kind, (ox, oy), mask_patch, shade in placements:
        ys, xs = np.where(mask_patch > 0)
        # Extruded dark 3D shadow (3px down-right) + main face
        canvas[oy + ys + 3, ox + xs + 2] = (22, 22, 24)
        canvas[oy + ys, ox + xs] = (shade, shade, shade)
        if kind == "L":
            gt_l_mask[oy + ys + 3, ox + xs + 2] = 255
            gt_l_mask[oy + ys, ox + xs] = 255

    class DummyClip:
        def encode_images(self, imgs):
            # Constant unit embeddings so geometric Dihedral matcher does 100% of discrimination
            arr = np.ones((len(imgs), 8), dtype=np.float32)
            return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    det = AreaDetector(clip_classifier=DummyClip(), device="cpu")  # type: ignore[arg-type]
    preds = det._solve_matching_cluster(Image.fromarray(canvas, mode="RGB"), custom_yolo_path=None, top_k=4)
    assert len(preds) == 4
    # Every predicted click point must land strictly inside one of the 4 L-shapes (never in concave void or distractors)
    hits = sum(1 for p in preds if gt_l_mask[p.y, p.x] > 0)
    assert hits == 4

    # Pure-geometric mode must work without even invoking CLIP (zero color bias)
    det_no_clip = AreaDetector(clip_classifier=None, device="cpu")  # type: ignore[arg-type]
    preds_geom = det_no_clip._solve_matching_cluster(
        Image.fromarray(canvas, mode="RGB"), custom_yolo_path=None, top_k=4, pure_geometric=True
    )
    assert len(preds_geom) == 4
    assert sum(1 for p in preds_geom if gt_l_mask[p.y, p.x] > 0) == 4


def test_vision_edge_cases_and_invalid_decode():
    import pytest
    from solver.vision.area_detector import AreaDetector
    from solver.vision.clip_classifier import ClipTileClassifier
    from solver.vision.engine import decode_image_b64

    # Empty image list returns empty predictions without loading weights
    clip = ClipTileClassifier(device="cpu")
    assert clip.score_tiles([], None) == []  # type: ignore[arg-type]
    assert clip.encode_images([]).shape == (0, 512)
    assert clip.is_loaded is False

    # Tiny image (<24px) never crashes morphological extractor or drag matcher
    tiny = Image.new("RGB", (12, 12), (100, 120, 140))
    det = AreaDetector(clip_classifier=clip, device="cpu")
    assert det._propose_foreground_shapes(tiny) == []

    drag = DragDropSolver(area_detector=det, clip_classifier=clip)
    cx, cy, conf = drag.match_puzzle_slot(tiny, tiny, scales=(1.0,))
    assert conf == 0.0 and 0 <= cx <= 12 and 0 <= cy <= 12

    # Invalid base64 / corrupt image raises ValueError cleanly
    with pytest.raises(ValueError):
        decode_image_b64("")
    with pytest.raises(ValueError):
        decode_image_b64("aGVsbG8=")  # valid base64 "hello", not an image
