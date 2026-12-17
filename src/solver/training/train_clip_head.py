"""Fine-tune a fast binary tile classifier (ConvNeXt / ViT / ResNet via timm) on a rented GPU
and export directly to FP16/FP32 ONNX for drop-in inference on local RTX 3050.

Expected dataset structure:
    dataset_dir/
      train/
        0_neg/   (negative tiles)
        1_pos/   (positive tiles)
      val/
        0_neg/
        1_pos/

Example on rented GPU (A100/4090):
    python -m solver.training.train_clip_head \
        --data-dir data/airplane \
        --slug airplane \
        --backbone convnext_tiny.fb_in22k_ft_in1k \
        --epochs 12 --batch-size 64 \
        --out-dir models/custom
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def train_and_export(
    data_dir: Path,
    slug: str,
    out_dir: Path,
    backbone: str = "convnext_tiny.fb_in22k_ft_in1k",
    img_size: int = 224,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> Path:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)

    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(f"Expected train/ and val/ folders inside {data_dir}")

    train_ds = datasets.ImageFolder(str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(str(val_dir), transform=val_tf)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(f"Training/validation datasets inside {data_dir} must not be empty")
    workers = 0 if sys.platform == "win32" else 4
    pin = device == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin)

    model = timm.create_model(backbone, pretrained=True, num_classes=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_acc = 0.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.inference_mode():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += int((preds == labels).sum().item())
                total += len(labels)
        acc = correct / max(1, total)
        print(f"Epoch {epoch:02d}/{epochs} | val_acc={acc:.4f}")
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().cpu()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{slug}.onnx"
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    export_kw = {
        "input_names": ["image"],
        "output_names": ["logits"],
        "dynamic_axes": {"image": {0: "batch"}, "logits": {0: "batch"}},
        "opset_version": 18,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kw["dynamo"] = False
    torch.onnx.export(model, dummy, str(onnx_path), **export_kw)

    pos_idx = train_ds.class_to_idx.get("1_pos", train_ds.class_to_idx.get("pos", 1))
    meta = {
        "type": "binary_cls",
        "input_size": [img_size, img_size],
        "positive_index": int(pos_idx),
        "threshold": 0.5,
        "val_acc": round(best_acc, 4),
        "backbone": backbone,
    }
    onnx_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved drop-in ONNX classifier -> {onnx_path} (val_acc={best_acc:.4f})")
    return onnx_path


def main() -> None:
    p = argparse.ArgumentParser(description="Train & export hCaptcha tile binary classifier to ONNX")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--slug", type=str, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("models/custom"))
    p.add_argument("--backbone", type=str, default="convnext_tiny.fb_in22k_ft_in1k")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    args = p.parse_args()
    train_and_export(
        data_dir=args.data_dir,
        slug=args.slug,
        out_dir=args.out_dir,
        backbone=args.backbone,
        img_size=args.img_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
