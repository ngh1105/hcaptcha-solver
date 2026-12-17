"""Fine-tune YOLO11 / YOLOv8 object detector on a rented GPU for hCaptcha area_select / drag_drop
and export to ONNX for drop-in use in models/custom/.

Example:
    python -m solver.training.train_yolo \
        --data-yaml data/hcaptcha_area/data.yaml \
        --slug elephant \
        --base-model yolo11s.pt \
        --epochs 40 --imgsz 512 \
        --out-dir models/custom
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def train_and_export_yolo(
    data_yaml: Path,
    slug: str,
    out_dir: Path,
    base_model: str = "yolo11s.pt",
    epochs: int = 40,
    imgsz: int = 512,
    batch: int = 32,
) -> Path:
    from ultralytics import YOLO
    from solver.vision.area_detector import _yolo_fp16_arg_name

    if not data_yaml.is_file():
        raise FileNotFoundError(f"YOLO dataset yaml not found: {data_yaml}")

    model = YOLO(base_model)
    train_kw = {
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "project": "runs/hcaptcha_yolo",
        "name": slug,
        "exist_ok": True,
    }
    if _yolo_fp16_arg_name() == "half":
        train_kw["half"] = True
    results = model.train(**train_kw)
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))
    exported = Path(best_model.export(format="onnx", imgsz=imgsz, dynamic=False, simplify=True))

    out_dir.mkdir(parents=True, exist_ok=True)
    target_onnx = out_dir / f"{slug}.onnx"
    shutil.copy2(exported, target_onnx)
    target_onnx.with_suffix(".json").write_text(
        json.dumps({"type": "yolo_det", "imgsz": imgsz, "base_model": base_model}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved drop-in YOLO ONNX detector -> {target_onnx}")
    return target_onnx


def main() -> None:
    p = argparse.ArgumentParser(description="Train & export YOLO detector for hCaptcha area/drag")
    p.add_argument("--data-yaml", type=Path, required=True)
    p.add_argument("--slug", type=str, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("models/custom"))
    p.add_argument("--base-model", type=str, default="yolo11s.pt")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    train_and_export_yolo(
        data_yaml=args.data_yaml,
        slug=args.slug,
        out_dir=args.out_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )


if __name__ == "__main__":
    main()
