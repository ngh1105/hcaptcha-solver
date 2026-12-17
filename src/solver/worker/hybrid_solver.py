from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import Any
from urllib.parse import urlparse

from loguru import logger

from solver.config import Settings
from solver.hsw.pool import HSWBrowserPool
from solver.protocol.assets import AssetVersionResolver
from solver.protocol.client import HCaptchaProtocolClient, HCaptchaProtocolError
from solver.protocol.motion import MotionSynthesizer
from solver.schemas import ChallengeType, HCaptchaSolution, HCaptchaTaskPayload
from solver.training.collector import DataCollector
from solver.vision.engine import VisionEngine


def _extract_host(website_url: str) -> str:
    parsed = urlparse(website_url if "://" in website_url else f"https://{website_url}")
    return parsed.hostname or website_url


def _extract_question(challenge: dict[str, Any]) -> str:
    rq = challenge.get("requester_question") or {}
    if isinstance(rq, dict):
        if "en" in rq and rq["en"]:
            return str(rq["en"])
        for val in rq.values():
            if val:
                return str(val)
    elif isinstance(rq, str):
        return rq
    return "object"


def _map_challenge_type(raw_type: str) -> ChallengeType:
    low = (raw_type or "").lower()
    if "area_select" in low:
        return ChallengeType.IMAGE_LABEL_AREA_SELECT
    if "drag_drop" in low:
        return ChallengeType.IMAGE_DRAG_DROP
    return ChallengeType.IMAGE_LABEL_BINARY


def _extract_shapes_per_image(challenge: dict[str, Any], question: str) -> int:
    low = question.lower()
    if " two " in f" {low} " or " 2 " in f" {low} ":
        return 2
    if " three " in f" {low} " or " 3 " in f" {low} ":
        return 3
    if " four " in f" {low} " or " 4 " in f" {low} ":
        return 4
    if " five " in f" {low} " or " 5 " in f" {low} ":
        return 5
    if " six " in f" {low} " or " 6 " in f" {low} ":
        return 6
    req_cfg = challenge.get("request_config") or {}
    if isinstance(req_cfg, dict):
        val = req_cfg.get("min_shapes_per_image") or req_cfg.get("max_shapes_per_image")
        if val:
            return max(1, int(val))
    return 1


class HybridSolver:
    """Type-3 Hybrid hCaptcha solver: HSW Browser Pool + curl_cffi HTTP + RTX 3050 GPU Vision."""

    def __init__(
        self,
        settings: Settings,
        hsw_pool: HSWBrowserPool,
        vision_engine: VisionEngine,
        version_resolver: AssetVersionResolver,
        collector: DataCollector | None = None,
    ) -> None:
        self._settings = settings
        self._hsw_pool = hsw_pool
        self._vision = vision_engine
        self._versions = version_resolver
        self._collector = collector

    async def solve(self, task: HCaptchaTaskPayload, max_rounds: int | None = None) -> HCaptchaSolution:
        t0 = time.perf_counter()
        rounds_limit = max(1, max_rounds if max_rounds is not None else self._settings.max_challenge_rounds)
        host = _extract_host(task.websiteURL)
        proxy = task.proxy or self._settings.default_proxy
        rqdata = (task.enterprisePayload or {}).get("rqdata") if task.enterprisePayload else None
        motion = MotionSynthesizer()

        if not self._hsw_pool.is_started:
            await self._hsw_pool.start()
        identity = self._hsw_pool.identity
        if task.userAgent:
            identity = replace(identity, user_agent=task.userAgent)
        identity_ua = identity.user_agent

        version = await self._versions.get_version(proxy=proxy)

        async with HCaptchaProtocolClient(
            identity=identity,
            impersonate=self._settings.curl_impersonate,
            timeout=self._settings.request_timeout_seconds,
            proxy=proxy,
        ) as client:
            # 1. checksiteconfig
            site_cfg = await client.check_site_config(
                sitekey=task.websiteKey,
                host=host,
                version=version,
            )
            c_obj = site_cfg.get("c")
            if not isinstance(c_obj, dict) or not c_obj.get("req"):
                raise HCaptchaProtocolError("Missing c.req JWT from checksiteconfig", payload=site_cfg)

            # 2. Initial HSW PoW + checkbox motionData -> getcaptcha
            hsw_proof = await self._hsw_pool.solve_hsw(c_obj["req"], version=version)
            checkbox_motion = motion.build_checkbox_motion(user_agent=identity_ua, referer=task.websiteURL)

            challenge = await client.get_captcha(
                sitekey=task.websiteKey,
                host=host,
                version=version,
                hsw_proof=hsw_proof,
                c_obj=c_obj,
                motion_data=checkbox_motion,
                rqdata=rqdata,
            )

            # Passive pass check
            if challenge.get("generated_pass_UUID"):
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                return HCaptchaSolution(
                    gRecaptchaResponse=str(challenge["generated_pass_UUID"]),
                    respKey=challenge.get("resp_key"),
                    userAgent=identity_ua,
                    challengeType="passive",
                    rounds=0,
                    solveTimeMs=elapsed_ms,
                )

            # 3. Challenge loop (up to rounds_limit)
            last_type = "unknown"
            for round_idx in range(1, rounds_limit + 1):
                round_t0 = time.perf_counter()
                challenge_key = challenge.get("key")
                tasklist = challenge.get("tasklist") or []
                next_c = challenge.get("c") or c_obj
                req_type_str = str(challenge.get("request_type") or "image_label_binary")
                last_type = req_type_str
                ctype = _map_challenge_type(req_type_str)
                question = _extract_question(challenge)
                top_k = _extract_shapes_per_image(challenge, question)

                if not challenge_key or not tasklist:
                    raise HCaptchaProtocolError(
                        f"Incomplete challenge payload on round {round_idx}",
                        payload=challenge,
                    )

                img_uris = [str(item.get("datapoint_uri", "")) for item in tasklist]
                example_uris: list[str] = []
                raw_examples = challenge.get("requester_question_example") or []
                if isinstance(raw_examples, str):
                    example_uris.append(raw_examples)
                elif isinstance(raw_examples, list):
                    example_uris.extend(str(u) for u in raw_examples if u)

                entities: list[dict[str, Any]] = []
                piece_uris: list[str] = []
                for t_idx, item in enumerate(tasklist):
                    for ent in item.get("entities") or []:
                        if isinstance(ent, dict):
                            entities.append({**ent, "_task_idx": t_idx})
                            if ent.get("entity_uri"):
                                piece_uris.append(str(ent["entity_uri"]))

                # Parallel: fetch challenge assets + compute HSW proof for checkcaptcha
                hsw_task = self._hsw_pool.solve_hsw(next_c["req"], version=version)
                imgs_task = client.fetch_images(img_uris)
                ex_task = client.fetch_images(example_uris)
                pc_task = client.fetch_images(piece_uris)

                next_hsw_proof, img_bytes, ex_bytes, pc_bytes = await asyncio.gather(
                    hsw_task, imgs_task, ex_task, pc_task
                )

                vis_resp = await self._vision.solve_from_bytes(
                    challenge_type=ctype,
                    question=question,
                    image_bytes=img_bytes,
                    example_bytes=ex_bytes,
                    entities=entities,
                    piece_bytes=pc_bytes,
                    top_k=top_k,
                )

                # Pace submission so server-measured dwell matches realistic human motion duration
                if ctype == ChallengeType.IMAGE_LABEL_BINARY:
                    n_actions = sum(1 for d in vis_resp.binary_decisions if d)
                    # Humans still inspect all 9 tiles even when only 0-2 tiles match
                    target_dwell_s = min(2.6, max(2.15, 1.45 + 0.16 * n_actions))
                else:
                    n_actions = max(1, len(tasklist) * top_k)
                    target_dwell_s = min(2.6, 1.35 + 0.14 * n_actions)
                rem_s = target_dwell_s - (time.perf_counter() - round_t0)
                if rem_s > 0.02:
                    await asyncio.sleep(rem_s)

                answers, challenge_motion = self._build_answers_and_motion(
                    ctype=ctype,
                    tasklist=tasklist,
                    challenge=challenge,
                    vis_resp=vis_resp,
                    motion=motion,
                    user_agent=identity_ua,
                    referer=task.websiteURL,
                    sitekey=task.websiteKey,
                    image_bytes=img_bytes,
                    top_k=top_k,
                )

                logger.info(
                    f"Round {round_idx} [{req_type_str}] '{question}' (k={top_k}) -> "
                    f"backend={vis_resp.backend_used} ({vis_resp.latency_ms}ms)"
                )

                solve_span_ms = (
                    int(challenge_motion["mu"][-1][2] - challenge_motion["st"])
                    if challenge_motion.get("mu")
                    else 1800
                )
                pdc = motion.build_pdc(
                    challenge_motion["st"],
                    job_mode=req_type_str,
                    round_idx=round_idx,
                    solve_span_ms=solve_span_ms,
                )
                ws = [[19, 1, 2, 5, 5], [1, 1, 1, 1], 20, [36, 37, 40, 35, 37]]
                client_opts = {
                    "sentry": True,
                    "reportapi": "https://accounts.hcaptcha.com",
                    "recaptchacompat": "true",
                    "custom": False,
                    "hl": "en-US",
                    "tplinks": "on",
                    "andint": "off",
                    "pat": "on",
                    "pstissuer": "https://pst-issuer.hcaptcha.com",
                    "endpoint": "https://api.hcaptcha.com",
                    "theme": "light",
                    "size": "normal",
                    "confirm-nav": False,
                }

                submit_resp = await client.check_captcha(
                    sitekey=task.websiteKey,
                    challenge_key=str(challenge_key),
                    host=host,
                    version=version,
                    job_mode=req_type_str,
                    answers=answers,
                    hsw_proof=next_hsw_proof,
                    c_obj=next_c,
                    motion_data=challenge_motion,
                    pdc=pdc,
                    ws=ws,
                    client_options=client_opts,
                )

                passed = bool(submit_resp.get("pass"))
                logger.info(
                    f"Round {round_idx} result [{req_type_str}] '{question}' -> pass={passed}"
                )
                if self._collector:
                    self._collector.save_round(
                        challenge_type=req_type_str,
                        question=question,
                        image_bytes=img_bytes,
                        predictions=vis_resp.model_dump(),
                        passed=passed,
                    )

                if passed and submit_resp.get("generated_pass_UUID"):
                    elapsed_ms = int((time.perf_counter() - t0) * 1000)
                    return HCaptchaSolution(
                        gRecaptchaResponse=str(submit_resp["generated_pass_UUID"]),
                        respKey=submit_resp.get("resp_key"),
                        userAgent=identity_ua,
                        challengeType=last_type,
                        rounds=round_idx,
                        solveTimeMs=elapsed_ms,
                    )

                # Multi-round continuation if checkcaptcha directly gave next tasklist
                if submit_resp.get("tasklist") and submit_resp.get("c"):
                    challenge = submit_resp
                    continue

                # Or if checkcaptcha returned updated c without tasklist, fetch next getcaptcha round
                if isinstance(submit_resp.get("c"), dict) and submit_resp["c"].get("req") and round_idx < rounds_limit:
                    refresh_c = submit_resp["c"]
                    refresh_hsw = await self._hsw_pool.solve_hsw(refresh_c["req"], version=version)
                    refresh_motion = motion.build_checkbox_motion(user_agent=identity_ua, referer=task.websiteURL)
                    challenge = await client.get_captcha(
                        sitekey=task.websiteKey,
                        host=host,
                        version=version,
                        hsw_proof=refresh_hsw,
                        c_obj=refresh_c,
                        motion_data=refresh_motion,
                        rqdata=rqdata,
                    )
                    if challenge.get("generated_pass_UUID"):
                        elapsed_ms = int((time.perf_counter() - t0) * 1000)
                        return HCaptchaSolution(
                            gRecaptchaResponse=str(challenge["generated_pass_UUID"]),
                            respKey=challenge.get("resp_key"),
                            userAgent=identity_ua,
                            challengeType=last_type,
                            rounds=round_idx,
                            solveTimeMs=elapsed_ms,
                        )
                    continue

                raise HCaptchaProtocolError(
                    f"Challenge rejected on round {round_idx}: {submit_resp.get('error') or 'pass=false'}",
                    status_code=submit_resp.get("_http_status"),
                    payload=submit_resp,
                )

            raise HCaptchaProtocolError(
                f"Exceeded max challenge rounds ({rounds_limit})"
            )

    @staticmethod
    def _build_answers_and_motion(
        ctype: ChallengeType,
        tasklist: list[dict[str, Any]],
        challenge: dict[str, Any],
        vis_resp: Any,
        motion: MotionSynthesizer,
        user_agent: str,
        referer: str,
        sitekey: str = "",
        image_bytes: list[bytes] | None = None,
        top_k: int = 1,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        imd_b64 = motion.build_imd_thumbnail(image_bytes or [])
        if ctype == ChallengeType.IMAGE_LABEL_BINARY:
            answers: dict[str, Any] = {}
            selected_indices: list[int] = []
            for idx, (task_item, decision) in enumerate(zip(tasklist, vis_resp.binary_decisions)):
                tkey = str(task_item["task_key"])
                answers[tkey] = "true" if decision else "false"
                if decision:
                    selected_indices.append(idx)
            mdata = motion.build_binary_motion(
                selected_indices=selected_indices,
                user_agent=user_agent,
                referer=referer,
                sitekey=sitekey,
                imd_b64=imd_b64,
            )
            return answers, mdata

        if ctype == ChallengeType.IMAGE_LABEL_AREA_SELECT:
            restricted = challenge.get("requester_restricted_answer_set") or {}
            entity_type: str = str(next(iter(restricted.keys()), "default")) if isinstance(restricted, dict) else "default"
            answers = {}
            pts: list[tuple[int, int]] = []
            per_img = getattr(vis_resp, "points_per_image", None) or []

            for idx, task_item in enumerate(tasklist):
                tkey = str(task_item["task_key"])
                if idx < len(per_img) and per_img[idx]:
                    img_pts = per_img[idx][:top_k]
                elif idx < len(vis_resp.points):
                    img_pts = [vis_resp.points[idx]]
                else:
                    img_pts = []

                if not img_pts:
                    pts.append((250, 180))
                    answers[tkey] = [{"entity_name": 0, "entity_type": entity_type, "entity_coords": [250, 180]}]
                else:
                    entries = []
                    for shape_idx, pt in enumerate(img_pts):
                        pts.append((pt.x, pt.y))
                        entries.append(
                            {
                                "entity_name": shape_idx,
                                "entity_type": entity_type,
                                "entity_coords": [pt.x, pt.y],
                            }
                        )
                    answers[tkey] = entries

            mdata = motion.build_area_motion(
                points=pts,
                user_agent=user_agent,
                referer=referer,
                sitekey=sitekey,
                imd_b64=imd_b64,
                clicks_per_page=top_k if len(tasklist) > 1 else None,
            )
            return answers, mdata

        # IMAGE_DRAG_DROP (supports both 1-entity-per-task and multi-entity character matching per task)
        answers = {}
        drags_coords: list[tuple[int, int, int, int]] = []
        drag_cursor = 0
        for idx, task_item in enumerate(tasklist):
            tkey = str(task_item["task_key"])
            item_ents = [e for e in (task_item.get("entities") or []) if isinstance(e, dict)]
            n_ents = max(1, len(item_ents))
            task_entries = []
            for e_idx in range(n_ents):
                if drag_cursor < len(vis_resp.drags):
                    d = vis_resp.drags[drag_cursor]
                    drag_cursor += 1
                    drags_coords.append((d.start_x, d.start_y, d.end_x, d.end_y))
                    raw_ent = item_ents[e_idx] if e_idx < len(item_ents) else {}
                    ent_name = (
                        raw_ent.get("entity_name")
                        if raw_ent.get("entity_name") is not None
                        else (raw_ent.get("entity_id") if raw_ent.get("entity_id") is not None else (d.entity_id or e_idx))
                    )
                    ent_type = str(raw_ent.get("entity_type") or "default")
                    task_entries.append(
                        {
                            "entity_name": ent_name,
                            "entity_type": ent_type,
                            "entity_coords": [d.end_x, d.end_y],
                        }
                    )
                else:
                    drags_coords.append((100, 300, 250, 180))
                    task_entries.append({"entity_name": e_idx, "entity_type": "default", "entity_coords": [250, 180]})
            answers[tkey] = task_entries
        mdata = motion.build_drag_motion(
            drags=drags_coords,
            user_agent=user_agent,
            referer=referer,
            sitekey=sitekey,
            imd_b64=imd_b64,
        )
        return answers, mdata
