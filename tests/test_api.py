import asyncio
import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from solver.api.app import create_app
from solver.config import Settings
from solver.schemas import ChallengeType, DirectVisionResponse, HCaptchaSolution


def _img_b64(color=(255, 0, 0)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_capsolver_api_lifecycle_and_auth(monkeypatch):
    cfg = Settings(api_keys=["secret-key-1"], eager_load_models=False)
    app = create_app(settings=cfg, warm_hsw=False)

    with TestClient(app) as client:
        # Auth failure
        r_bad = client.post("/getBalance", json={"clientKey": "wrong"})
        assert r_bad.status_code == 200
        assert r_bad.json()["errorId"] == 1
        assert r_bad.json()["errorCode"] == "ERROR_KEY_DOES_NOT_EXIST"

        # Balance ok
        r_bal = client.post("/getBalance", json={"clientKey": "secret-key-1"})
        assert r_bal.json()["errorId"] == 0
        assert r_bal.json()["balance"] > 0

        # Invalid task id
        r_inv = client.post("/getTaskResult", json={"clientKey": "secret-key-1", "taskId": "missing"})
        assert r_inv.json()["errorCode"] == "ERROR_TASKID_INVALID"

        # Mock orchestrator solve execution
        async def _fake_solve(payload):
            await asyncio.sleep(0.02)
            return HCaptchaSolution(
                gRecaptchaResponse="P1_api_test_token",
                userAgent="Mozilla/5.0 Chrome/146.0.0.0",
                challengeType="image_label_binary",
                rounds=1,
                solveTimeMs=20,
            )

        monkeypatch.setattr(app.state.orchestrator, "_execute_solve", _fake_solve)

        r_create = client.post(
            "/createTask",
            json={
                "clientKey": "secret-key-1",
                "task": {
                    "type": "HCaptchaTaskProxyless",
                    "websiteURL": "https://example.com",
                    "websiteKey": "a5f74b19-9e45-40e0-b45d-47ff91b7a6c2",
                },
            },
        )
        assert r_create.json()["errorId"] == 0
        task_id = r_create.json()["taskId"]
        assert task_id

        # Poll until ready
        data = {}
        for _ in range(25):
            r_res = client.post("/getTaskResult", json={"clientKey": "secret-key-1", "taskId": task_id})
            data = r_res.json()
            if data["status"] == "ready":
                break
            import time

            time.sleep(0.02)

        assert data["status"] == "ready"
        assert data["solution"]["gRecaptchaResponse"] == "P1_api_test_token"

        # Direct vision endpoint auth + validation + success
        async def _fake_vis(**kw):
            return DirectVisionResponse(
                challenge_type=ChallengeType.IMAGE_LABEL_BINARY,
                parsed_target="cat",
                backend_used="mock",
                latency_ms=1.2,
                binary_decisions=[True],
                binary_scores=[0.91],
            )

        monkeypatch.setattr(app.state.orchestrator.vision, "solve", _fake_vis)
        # Direct vision endpoint auth + validation + success
        r_vis_unauth = client.post(
            "/v1/vision/solve",
            json={"question": "cat", "images_b64": [_img_b64()]},
        )
        assert r_vis_unauth.status_code == 401

        r_vis_empty = client.post(
            "/v1/vision/solve",
            headers={"X-API-Key": "secret-key-1"},
            json={"question": "cat", "images_b64": []},
        )
        assert r_vis_empty.status_code == 400

        r_vis_bad = client.post(
            "/v1/vision/solve",
            headers={"X-API-Key": "secret-key-1"},
            json={"question": "cat", "images_b64": ["not-valid-base64!!!"]},
        )
        assert r_vis_bad.status_code == 400

        r_vis = client.post(
            "/v1/vision/solve",
            json={
                "clientKey": "secret-key-1",
                "challenge_type": "image_label_binary",
                "question": "Please click each image containing a cat",
                "images_b64": [_img_b64()],
                "top_k": 2,
            },
        )
        assert r_vis.status_code == 200
        assert r_vis.json()["binary_decisions"] == [True]

        # Health & metrics
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/metrics").json()["tasks"]["ready"] == 1


def test_proxy_normalization_and_playwright_split():
    from solver.schemas import HCaptchaTaskPayload, parse_playwright_proxy
    from solver.vision.engine import VisionEngine

    # CapSolver split proxy fields with special characters in password
    payload = HCaptchaTaskPayload(
        type="HCaptchaTask",
        websiteURL="https://example.com",
        websiteKey="site-1",
        proxyType="http",
        proxyAddress="192.0.2.10",
        proxyPort=8080,
        proxyLogin="user@domain",
        proxyPassword="p@ss:word/1",
        userAgent="   ",
    )
    assert payload.userAgent is None
    assert payload.proxy == "http://user%40domain:p%40ss%3Aword%2F1@192.0.2.10:8080"

    pw_proxy = parse_playwright_proxy(payload.proxy)
    assert pw_proxy == {
        "server": "http://192.0.2.10:8080",
        "username": "user@domain",
        "password": "p@ss:word/1",
    }

    # Plain proxy without credentials
    assert parse_playwright_proxy("socks5://10.0.0.5:1080") == {"server": "socks5://10.0.0.5:1080"}

    # Verify Settings.clip_batch_size propagates to ClipTileClassifier
    eng = VisionEngine(Settings(clip_batch_size=4, device="cpu"))
    assert eng.clip._default_batch_size == 4
    eng.close()
