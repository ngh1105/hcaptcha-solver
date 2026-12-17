import base64
import json
from types import SimpleNamespace

import pytest

from solver.config import Settings
from solver.hsw.jwt_utils import parse_hsw_req
from solver.hsw.pool import BrowserIdentity
from solver.schemas import (
    ChallengeType,
    DirectVisionResponse,
    DragPrediction,
    HCaptchaTaskPayload,
    PointPrediction,
)
from solver.worker.hybrid_solver import HybridSolver


def _make_fake_jwt(payload: dict) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').rstrip(b"=").decode()
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    return f"{header}.{body}.sig"


def test_parse_hsw_req_jwt():
    jwt = _make_fake_jwt({"l": "https://newassets.hcaptcha.com/c/abc12345", "s": 1})
    parsed = parse_hsw_req(jwt)
    assert parsed.hsw_script_url == "https://newassets.hcaptcha.com/c/abc12345/hsw.js"


class _FakeHswPool:
    is_started = True
    identity = BrowserIdentity(
        user_agent="Mozilla/5.0 Chrome/146.0.0.0",
        sec_ch_ua='"Chromium";v="146"',
        sec_ch_ua_platform='"Windows"',
        chrome_major="146",
    )

    async def start(self) -> None:
        return None

    async def solve_hsw(self, req_jwt: str, version: str | None = None) -> str:
        return f"proof_for_{req_jwt[:10]}"


class _FakeVersions:
    async def get_version(self, proxy=None, force_refresh=False) -> str:
        return "deadbeef"


class _FakeVision:
    async def solve_from_bytes(
        self, challenge_type, question, image_bytes, example_bytes=None, entities=None, piece_bytes=None, top_k=1
    ):
        if challenge_type == ChallengeType.IMAGE_LABEL_BINARY:
            return DirectVisionResponse(
                challenge_type=challenge_type,
                parsed_target="airplane",
                backend_used="mock",
                latency_ms=1.0,
                binary_decisions=[i % 2 == 0 for i in range(len(image_bytes))],
                binary_scores=[0.9 if i % 2 == 0 else 0.1 for i in range(len(image_bytes))],
            )
        if challenge_type == ChallengeType.IMAGE_LABEL_AREA_SELECT:
            pts = [PointPrediction(x=123, y=87, confidence=0.92)]
            return DirectVisionResponse(
                challenge_type=challenge_type,
                parsed_target="elephant",
                backend_used="mock",
                latency_ms=1.0,
                points=pts,
                points_per_image=[pts],
            )
        return DirectVisionResponse(
            challenge_type=challenge_type,
            parsed_target="piece",
            backend_used="mock",
            latency_ms=1.0,
            drags=[DragPrediction(start_x=40, start_y=250, end_x=210, end_y=140, confidence=0.88, entity_id="ent0")],
        )


@pytest.mark.asyncio
async def test_hybrid_solver_passive_pass(monkeypatch):
    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

        async def check_site_config(self, sitekey, host, version):
            return {"pass": True, "c": {"type": "hsw", "req": _make_fake_jwt({"l": "https://newassets.hcaptcha.com/c/1"})}}

        async def get_captcha(self, **kw):
            return {"generated_pass_UUID": "P1_passive_token_123"}

    monkeypatch.setattr("solver.worker.hybrid_solver.HCaptchaProtocolClient", _FakeClient)
    solver = HybridSolver(Settings(), _FakeHswPool(), _FakeVision(), _FakeVersions())  # type: ignore[arg-type]
    sol = await solver.solve(HCaptchaTaskPayload(websiteURL="https://example.com/login", websiteKey="site-1"))
    assert sol.gRecaptchaResponse == "P1_passive_token_123"
    assert sol.challengeType == "passive"
    assert sol.rounds == 0


@pytest.mark.asyncio
async def test_hybrid_solver_multi_round_binary_and_area(monkeypatch):
    submitted_payloads = []

    class _FakeClient:
        def __init__(self, *a, **kw):
            self.round = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

        async def check_site_config(self, sitekey, host, version):
            return {"pass": True, "c": {"type": "hsw", "req": _make_fake_jwt({"l": "https://newassets.hcaptcha.com/c/1"})}}

        async def get_captcha(self, **kw):
            return {
                "key": "chal-1",
                "request_type": "image_label_binary",
                "requester_question": {"en": "Please click each image containing an airplane"},
                "tasklist": [{"task_key": f"t{i}", "datapoint_uri": f"https://img/{i}.jpg"} for i in range(9)],
                "c": {"type": "hsw", "req": _make_fake_jwt({"l": "https://newassets.hcaptcha.com/c/2"})},
            }

        async def fetch_images(self, uris):
            return [b"img" for _ in uris]

        async def check_captcha(self, **kw):
            submitted_payloads.append(kw)
            self.round += 1
            if self.round == 1:
                return {
                    "pass": False,
                    "key": "chal-2",
                    "request_type": "image_label_area_select",
                    "requester_question": {"en": "Please click on the elephant"},
                    "requester_restricted_answer_set": {"elephant": {}},
                    "tasklist": [{"task_key": "area_0", "datapoint_uri": "https://img/area.jpg"}],
                    "c": {"type": "hsw", "req": _make_fake_jwt({"l": "https://newassets.hcaptcha.com/c/3"})},
                }
            return {"pass": True, "generated_pass_UUID": "P1_solved_round_2"}

    monkeypatch.setattr("solver.worker.hybrid_solver.HCaptchaProtocolClient", _FakeClient)
    solver = HybridSolver(Settings(), _FakeHswPool(), _FakeVision(), _FakeVersions())  # type: ignore[arg-type]
    sol = await solver.solve(HCaptchaTaskPayload(websiteURL="https://example.com", websiteKey="site-2"))
    assert sol.gRecaptchaResponse == "P1_solved_round_2"
    assert sol.rounds == 2
    assert len(submitted_payloads) == 2
    assert submitted_payloads[0]["answers"]["t0"] == "true"
    assert submitted_payloads[0]["answers"]["t1"] == "false"
    assert submitted_payloads[1]["answers"]["area_0"] == [
        {"entity_name": 0, "entity_type": "elephant", "entity_coords": [123, 87]}
    ]
