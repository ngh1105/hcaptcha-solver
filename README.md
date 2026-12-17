# Hybrid hCaptcha Solver System (Type 3 + RTX 3050 CUDA)

Kiến trúc **Hybrid (Loại 3)** giống các dịch vụ API giải captcha thực chiến:
1. **HSW Browser Pool (`CloakBrowser` / `Patchright`):** Chạy ngầm 1–2 tab Chromium nhẹ để thực thi `hsw.js` gốc và trích xuất đúng fingerprint/User-Agent trình duyệt (không cần reverse-engineer WASM mỗi tuần).
2. **HTTP Worker Pool (`curl_cffi` Chrome TLS impersonation):** Giao tiếp trực tiếp `checksiteconfig` → `getcaptcha` → tải ảnh song song + chạy `hsw(req)` song song → `checkcaptcha`, đi kèm bộ tổng hợp quỹ đạo chuột Bezier + Fitts's Law (`motionData`).
3. **Local GPU Vision Pipeline (RTX 3050 Ti 4GB VRAM):**
   - `image_label_binary` (lưới 3×3): **Custom ONNX (`onnxruntime-gpu` CUDA)** nếu có trong `models/custom/`, fallback **OpenCLIP FP16** zero-shot contrastive + attribute negatives.
   - `image_label_area_select`: **YOLO-World open-vocab** + CLIP re-ranking + contour/grid fallback + bộ lọc không gian (`smallest`, `largest`, `leftmost`, `rightmost`) + so khớp ảnh mẫu (`visual_match`).
   - `image_drag_drop`: Canny/Sobel masked template matching đa tỉ lệ + semantic drag.
4. **CapSolver-Compatible FastAPI Server & CLI:** `/createTask`, `/getTaskResult`, `/getBalance`, `/v1/vision/solve`, `/health`, `/metrics`.
5. **Training Toolkit (cho GPU thuê):** `solver.training.train_clip_head` và `solver.training.train_yolo` export thẳng ra `.onnx` drop-in.

## Cài đặt & Khởi chạy nhanh

```powershell
# Kích hoạt venv
.\.venv\Scripts\Activate.ps1

# 1. Benchmark GPU RTX 3050 (CLIP + YOLO-World)
hcaptcha-solver benchmark-gpu

# 2. Smoke-test HSW Browser Pool + checksiteconfig trực tiếp
hcaptcha-solver test-hsw

# 3. Chạy FastAPI server chuẩn CapSolver
hcaptcha-solver serve --host 127.0.0.1 --port 8000 --workers 8 --hsw-pool 2

# 4. Giải 1 captcha trực tiếp bằng CLI
hcaptcha-solver solve --sitekey <SITEKEY> --url https://example.com
```
