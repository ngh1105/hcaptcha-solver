# Custom Drop-In ONNX Models (`models/custom/`)

Drop fine-tuned `.onnx` weights (trained locally or on a rented A100/4090 GPU) into this folder to automatically override zero-shot CLIP/YOLO-World for specific hCaptcha prompt slugs.

## Auto-Discovery Rules
1. Place `<slug>.onnx` (e.g. `airplane.onnx`, `smiling_dog.onnx`) and optional `<slug>.json` here, **or**
2. Define a `manifest.json` mapping slugs to model configs:

```json
{
  "airplane": {
    "onnx_file": "airplane.onnx",
    "type": "binary_cls",
    "input_size": [224, 224],
    "positive_index": 1,
    "threshold": 0.52
  },
  "elephant": {
    "onnx_file": "elephant_yolo.onnx",
    "type": "yolo_det"
  }
}
```

All custom binary `.onnx` models execute via `onnxruntime-gpu` (`CUDAExecutionProvider` on RTX 3050 Ti, with automatic `CPUExecutionProvider` fallback).
