# Hybrid hCaptcha Solver System (Type 3 + Local GPU/CPU Vision)

Hệ thống giải hCaptcha kiến trúc **Type-3 Hybrid** chạy hoàn toàn cục bộ trên GPU **4GB VRAM** (tự động fallback CPU khi không có GPU), không phụ thuộc VLM API bên thứ ba:

1. **HSW Browser Pool (`Patchright` / `Playwright`, optional `CloakBrowser`):** Duy trì 1–2 tab Chromium ấm (`--headless=new`, auto-detect Chrome/Chromium trên Windows, Linux, macOS) để thực thi `hsw.js` gốc và đồng bộ động User-Agent + `sec-ch-ua`.
2. **HTTP Protocol Worker Pool (`curl_cffi` Chrome 146 TLS):** Luồng `checksiteconfig` → `getcaptcha` → tải ảnh + chạy `hsw(req)` song song → `checkcaptcha`, hỗ trợ HTTP 429 retry/backoff, quỹ đạo chuột Bezier + Fitts's Law đồng bộ thời gian thực (quét lưới 3×3 + đa trang `Next → Verify`).
3. **Warm Browser Widget Fallback (`BrowserWidgetSolver`):** Trình duyệt Chromium ấm dùng chung giữa các task (hỗ trợ proxy auth `user:pass`, `isInvisible`, 2-page `<canvas>` và DOM-first).
4. **Local Vision Pipeline (~307 MB VRAM allocated trên RTX 3050 Ti):**
   - `image_label_binary` (lưới 3×3): **Custom ONNX (`onnxruntime-gpu` CUDA / CPU)** từ `models/custom/`, fallback **OpenCLIP `ViT-B-16` FP16** kèm bộ tách dải ảnh mẫu `cr=true` + cached taxonomy (`wheels`, `legs`, `habitat`) (~`40 ms`/round).
   - `image_label_area_select`:
     - **3D Polycube Matching (`Click the FOUR matching shapes` / `same form` / `shapes that match`):** Bộ tách hình thái học vô sắc + **BLAS-GEMM 120-góc Dihedral Soft-Dice & Concavity-Pocket** + tâm nội tiếp hình lõm (`~110–136 ms` cho 2 ảnh/round, không load thừa YOLO-World).
     - **Pattern Outliers (`do not follow the pattern` / `do not belong`):** Tách lưới 3×3 + dual-scale CLIP singleton.
     - **Semantic / Spatial Area Select:** **YOLOv8s-Worldv2** + OpenCLIP re-ranking + bộ lọc vị trí (`smallest`, `largest`, `leftmost`, `rightmost`).
   - `image_drag_drop`: Khớp mẫu đa tỷ lệ (`0.75x – 1.25x`) `TM_CCOEFF_NORMED` hỗ trợ đa nhân vật/nhiều mảnh ghép.
5. **CapSolver-Compatible FastAPI Server & CLI:** `/createTask` (hỗ trợ cả `proxy` chuỗi URL lẫn `proxyType`/`proxyAddress`/`proxyPort`/`proxyLogin`/`proxyPassword`), `/getTaskResult`, `/getBalance`, `/v1/vision/solve` (bảo vệ bằng `clientKey` / header `X-API-Key` + `top_k`), `/health`, `/metrics`.
6. **Offline Training Toolkit:** `solver.training.collector`, `solver.training.train_clip_head`, `solver.training.train_yolo` export thẳng ra `.onnx` drop-in.

## Cài đặt từ đầu

### Máy có GPU NVIDIA (CUDA 12.x)

```powershell
git clone https://github.com/ngh1105/hcaptcha-solver.git
cd hcaptcha-solver
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
# Nếu máy chưa cài sẵn Google Chrome:
patchright install chromium
Copy-Item .env.example .env
```

### Máy không có GPU (CPU-only / Linux VPS)

```bash
git clone https://github.com/ngh1105/hcaptcha-solver.git
cd hcaptcha-solver
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install onnxruntime
pip install -e ".[dev]" --no-deps
# Trong .env khuyến nghị cho VPS CPU:
# HCAPTCHA_CLIP_MODEL_NAME=ViT-B-32
# HCAPTCHA_WORKER_CONCURRENCY=2
```

## Khởi chạy & Kiểm thử

```powershell
# Chạy unit test (15+ test)
pytest -v

# 1. Benchmark GPU/CPU (OpenCLIP + YOLO-World)
hcaptcha-solver benchmark-gpu

# 2. Smoke-test HSW Browser Pool + checksiteconfig trực tiếp
hcaptcha-solver test-hsw

# 3. Chạy FastAPI server chuẩn CapSolver
hcaptcha-solver serve --host 127.0.0.1 --port 8000 --workers 8 --hsw-pool 2

# 4. Giải 1 captcha trực tiếp bằng CLI (mode: hybrid | browser)
hcaptcha-solver solve --sitekey <SITEKEY> --url https://example.com --mode hybrid

# 5. Đánh giá live nhiều lượt
python scripts/eval_live.py 5 hybrid
```
