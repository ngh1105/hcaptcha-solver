from __future__ import annotations

import asyncio
import hashlib
import io
import random
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx
from loguru import logger
from PIL import Image

from solver.config import Settings
from solver.hsw.pool import HSWBrowserPool, find_stealth_chrome_executable
from solver.protocol.motion import generate_human_trajectory
from solver.schemas import ChallengeType, HCaptchaSolution, HCaptchaTaskPayload, parse_playwright_proxy
from solver.vision.engine import VisionEngine
from solver.vision.prompt_parser import parse_prompt


class BrowserWidgetSolver:
    """Warm persistent Chromium widget solver powered by the local RTX 3050 VisionEngine (DOM-first)."""

    def __init__(self, settings: Settings, vision_engine: VisionEngine) -> None:
        self._settings = settings
        self._vision = vision_engine
        self._lock = asyncio.Lock()
        self._browser: Any = None
        self._pw_cm: Any = None
        self._browser_proxy: str | None = None
        self._cached_ua: str = ""

    async def _get_shared_browser(self, proxy: str | None) -> tuple[Any, bool]:
        """Return `(browser, is_ephemeral)` reusing a warm persistent Chromium process whenever proxy matches."""
        default_proxy = self._settings.default_proxy
        if proxy != default_proxy and proxy is not None:
            # Dedicated ephemeral instance for custom per-task proxy
            browser, pw_cm = await self._launch(proxy=proxy)
            browser._ephemeral_pw = pw_cm  # type: ignore[attr-defined]
            return browser, True

        async with self._lock:
            if self._browser is not None:
                try:
                    if hasattr(self._browser, "is_connected") and not self._browser.is_connected():
                        await self._close_unlocked()
                except Exception:
                    await self._close_unlocked()

            if self._browser is None:
                t0 = time.perf_counter()
                self._browser, self._pw_cm = await self._launch(proxy=default_proxy)
                self._browser_proxy = default_proxy
                logger.info(
                    f"Warm BrowserWidgetSolver Chromium ready in {(time.perf_counter() - t0) * 1000:.0f}ms"
                )
            return self._browser, False

    async def _close_unlocked(self) -> None:
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._pw_cm is not None:
            try:
                await self._pw_cm.stop()
            except Exception:
                pass
            self._pw_cm = None

    async def close(self) -> None:
        async with self._lock:
            await self._close_unlocked()

    async def solve(self, task: HCaptchaTaskPayload) -> HCaptchaSolution:
        t0 = time.perf_counter()
        parsed_url = urlparse(task.websiteURL if "://" in task.websiteURL else f"https://{task.websiteURL}")
        base_origin = f"{parsed_url.scheme}://{parsed_url.netloc}"
        harness_url = f"{base_origin}/__hcaptcha_solver_harness"
        proxy = task.proxy or self._settings.default_proxy
        rqdata = (task.enterprisePayload or {}).get("rqdata") if task.enterprisePayload else None

        browser, is_ephemeral = await self._get_shared_browser(proxy=proxy)
        context = None
        last_ctype = "browser_widget"
        try:
            ua_to_use = (
                task.userAgent
                or self._cached_ua
                or (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36"
                )
            )
            context = await browser.new_context(
                viewport={"width": 1280, "height": 840},
                locale="en-US",
                user_agent=ua_to_use,
            )
            page = await context.new_page()
            ua = await HSWBrowserPool._eval_main(page, "() => navigator.userAgent")
            if not task.userAgent and ua:
                self._cached_ua = str(ua)

            rq_attr = f' data-rqdata="{rqdata}"' if rqdata else ""
            size_attr = ' data-size="invisible"' if task.isInvisible else ""
            html = (
                "<!doctype html><html><head><meta charset='utf-8'>"
                "<script src='https://js.hcaptcha.com/1/api.js' async defer></script></head>"
                "<body><form>"
                f"<div id='hc' class='h-captcha' data-sitekey='{task.websiteKey}'{size_attr}{rq_attr}></div>"
                "</form></body></html>"
            )

            async def _serve_harness(route: Any) -> None:
                await route.fulfill(status=200, content_type="text/html; charset=utf-8", body=html)

            await page.route(harness_url, _serve_harness)
            await page.goto(harness_url, wait_until="domcontentloaded")

            if task.isInvisible:
                await page.wait_for_function(
                    "() => window.hcaptcha && typeof window.hcaptcha.execute === 'function'",
                    timeout=18000,
                )
                await HSWBrowserPool._eval_main(page, "() => window.hcaptcha.execute()")
            else:
                checkbox_frame = page.frame_locator("iframe[src*='hcaptcha.com'][src*='checkbox']")
                checkbox = checkbox_frame.locator("#checkbox")
                await checkbox.wait_for(state="visible", timeout=18000)
                box = await checkbox.bounding_box()
                if box:
                    await self._human_click(page, box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
                else:
                    await checkbox.click(timeout=5000)

            challenge_frame = page.frame_locator("iframe[src*='hcaptcha.com'][src*='challenge']")
            prompt_loc = challenge_frame.locator(".prompt-text")

            max_rounds = max(3, self._settings.max_challenge_rounds + 1)
            for round_idx in range(1, max_rounds + 1):
                token = await self._wait_token_or_prompt(page, prompt_loc, timeout=6.5)
                if token:
                    return HCaptchaSolution(
                        gRecaptchaResponse=token,
                        userAgent=ua,
                        challengeType=last_ctype,
                        rounds=round_idx - 1,
                        solveTimeMs=int((time.perf_counter() - t0) * 1000),
                    )

                # Solve 1 or more sub-pages (e.g. Page 1 "Next" -> Page 2 "Verify") within the same round
                try:
                    for _sub_page in range(4):
                        submitted_action, last_ctype, prev_sig = await self._solve_challenge_dom(
                            page,
                            challenge_frame,
                            proxy=proxy,
                        )
                        if submitted_action == "next":
                            await self._wait_for_subpage_transition(challenge_frame, prev_sig, timeout=2.2)
                            continue
                        break
                except Exception as dom_exc:
                    # Challenge iframe often detaches mid-read right as hCaptcha issues the P1_ pass token!
                    token = await self._poll_token(page, timeout=1.5)
                    if token:
                        return HCaptchaSolution(
                            gRecaptchaResponse=token,
                            userAgent=ua,
                            challengeType=last_ctype,
                            rounds=round_idx,
                            solveTimeMs=int((time.perf_counter() - t0) * 1000),
                        )
                    logger.debug(f"Transient DOM detach on round {round_idx}: {dom_exc}")

                # Wait after Verify for either token emission or refreshed next-round challenge
                token = await self._poll_token(page, timeout=2.2)
                if token:
                    return HCaptchaSolution(
                        gRecaptchaResponse=token,
                        userAgent=ua,
                        challengeType=last_ctype,
                        rounds=round_idx,
                        solveTimeMs=int((time.perf_counter() - t0) * 1000),
                    )

            token = await self._poll_token(page, timeout=3.5)
            if not token:
                raise RuntimeError("Browser solver did not obtain hCaptcha response token within max rounds")
            return HCaptchaSolution(
                gRecaptchaResponse=token,
                userAgent=ua,
                challengeType=last_ctype,
                rounds=max_rounds,
                solveTimeMs=int((time.perf_counter() - t0) * 1000),
            )
        finally:
            if context is not None:
                try:
                    await context.close()
                except Exception:
                    pass
            if is_ephemeral and browser is not None:
                epw = getattr(browser, "_ephemeral_pw", None)
                try:
                    await browser.close()
                except Exception:
                    pass
                if epw is not None:
                    try:
                        await epw.stop()
                    except Exception:
                        pass

    async def _launch(self, proxy: str | None) -> tuple[Any, Any]:
        if self._settings.browser_backend == "cloakbrowser":
            try:
                from cloakbrowser import launch_async

                kwargs: dict[str, Any] = {"headless": self._settings.hsw_headless}
                if proxy:
                    kwargs["proxy"] = proxy
                return await launch_async(**kwargs), None
            except Exception as exc:
                logger.warning(f"cloakbrowser failed in browser solver ({exc}); trying patchright")

        exec_path = find_stealth_chrome_executable(self._settings.chrome_executable_path)
        launch_args = ["--disable-blink-features=AutomationControlled", "--no-sandbox", "--disable-dev-shm-usage"]
        if self._settings.hsw_headless:
            launch_args.append("--headless=new")

        launch_kw: dict[str, Any] = {
            "headless": False if (self._settings.hsw_headless and exec_path) else self._settings.hsw_headless,
            "args": launch_args,
        }
        if exec_path:
            launch_kw["executable_path"] = exec_path
        else:
            launch_kw["channel"] = "chromium"
        if proxy:
            launch_kw["proxy"] = parse_playwright_proxy(proxy)

        if self._settings.browser_backend in ("patchright", "cloakbrowser"):
            try:
                from patchright.async_api import async_playwright

                pw = await async_playwright().start()
                browser = await pw.chromium.launch(**launch_kw)
                return browser, pw
            except Exception as exc:
                logger.warning(f"patchright failed in browser solver ({exc}); trying playwright")

        from playwright.async_api import async_playwright

        pw = await async_playwright().start()
        browser = await pw.chromium.launch(**launch_kw)
        return browser, pw

    @classmethod
    async def _wait_token_or_prompt(cls, page: Any, prompt_loc: Any, timeout: float = 6.5) -> str:
        """Return `P1_...` token immediately if solved, or `''` as soon as `.prompt-text` becomes visible."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            token = await HSWBrowserPool._eval_main(
                page,
                """() => {
                    const el = document.querySelector('textarea[name="h-captcha-response"], [name="h-captcha-response"]');
                    return el ? (el.value || '') : '';
                }""",
            )
            if token and str(token).startswith("P1_"):
                return str(token)
            try:
                if await prompt_loc.is_visible():
                    txt = (await prompt_loc.inner_text(timeout=400)).strip()
                    if txt:
                        return ""
            except Exception:
                pass
            await asyncio.sleep(0.14)

        token = await cls._poll_token(page, timeout=0.6)
        if token:
            return token
        raise RuntimeError("Timed out waiting for hCaptcha challenge prompt or passive token")

    @staticmethod
    async def _poll_token(page: Any, timeout: float = 1.5) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            token = await HSWBrowserPool._eval_main(
                page,
                """() => {
                    const el = document.querySelector('textarea[name="h-captcha-response"], [name="h-captcha-response"]');
                    return el ? (el.value || '') : '';
                }""",
            )
            if token and str(token).startswith("P1_"):
                return str(token)
            await asyncio.sleep(0.10)
        return ""

    @staticmethod
    async def _capture_painted_canvas(canvas: Any, timeout: float = 3.5) -> tuple[bytes, int, int]:
        """Wait until the hCaptcha <canvas> finishes loading & painting the challenge image (non-blank variance)."""
        import numpy as np

        deadline = time.monotonic() + timeout
        last_png = b""
        last_size = (330, 330)
        while time.monotonic() < deadline:
            raw = await canvas.screenshot()
            with Image.open(io.BytesIO(raw)) as cim:
                rgb = cim.convert("RGB")
                last_size = rgb.size
                std_val = float(np.asarray(rgb, dtype=np.float32).std())
            last_png = raw
            if std_val >= 14.0:
                return raw, last_size[0], last_size[1]
            await asyncio.sleep(0.12)
        return last_png, last_size[0], last_size[1]

    @staticmethod
    async def _wait_for_subpage_transition(challenge_frame: Any, prev_sig: str, timeout: float = 2.5) -> None:
        """Wait for canvas or binary grid media to update AND finish painting after clicking 'Next'."""
        import numpy as np

        deadline = time.monotonic() + timeout
        await asyncio.sleep(0.18)
        while time.monotonic() < deadline:
            try:
                tiles = challenge_frame.locator(".task-image")
                if await tiles.count() > 0:
                    style0 = await tiles.nth(0).locator(".image").get_attribute("style", timeout=800) or ""
                    sig = hashlib.md5(style0.encode("utf-8", errors="ignore")).hexdigest()
                    if sig and sig != prev_sig:
                        await asyncio.sleep(0.08)
                        return
                else:
                    canvas = challenge_frame.locator("canvas").first
                    raw = await canvas.screenshot(timeout=800)
                    sig = hashlib.md5(raw).hexdigest()
                    if sig and sig != prev_sig:
                        with Image.open(io.BytesIO(raw)) as cim:
                            std_val = float(np.asarray(cim.convert("RGB"), dtype=np.float32).std())
                        if std_val >= 14.0:
                            await asyncio.sleep(0.06)
                            return
            except Exception:
                pass
            await asyncio.sleep(0.12)

    @staticmethod
    async def _human_click(page: Any, x: float, y: float) -> None:
        pts, _ = generate_human_trajectory((x - random.randint(35, 105), y + random.randint(-35, 35)), (x, y), 0)
        for px, py, _ in pts[::3]:
            await page.mouse.move(px, py)
            await asyncio.sleep(0.008)
        await page.mouse.move(x, y)
        await page.mouse.down()
        await asyncio.sleep(random.uniform(0.045, 0.095))
        await page.mouse.up()

    @staticmethod
    async def _human_drag(page: Any, sx: float, sy: float, tx: float, ty: float) -> None:
        await page.mouse.move(sx, sy)
        await asyncio.sleep(random.uniform(0.05, 0.09))
        await page.mouse.down()
        await asyncio.sleep(random.uniform(0.06, 0.10))
        pts, _ = generate_human_trajectory((sx, sy), (tx, ty), 0)
        for px, py, _ in pts[::2]:
            await page.mouse.move(px, py)
            await asyncio.sleep(0.010)
        await page.mouse.move(tx, ty)
        await asyncio.sleep(random.uniform(0.07, 0.12))
        await page.mouse.up()

    async def _solve_challenge_dom(
        self,
        page: Any,
        challenge_frame: Any,
        proxy: str | None = None,
    ) -> tuple[str, str, str]:
        """Solve the currently visible sub-page and return `(submit_action, challenge_type, media_sig)`."""
        question = (await challenge_frame.locator(".prompt-text").inner_text(timeout=5000)).strip()
        ex_bytes: list[bytes] = []
        ex_loc = challenge_frame.locator(".challenge-example")
        if await ex_loc.count() > 0:
            try:
                if await ex_loc.first.is_visible():
                    ex_bytes.append(await ex_loc.first.screenshot())
            except Exception:
                pass

        tiles = challenge_frame.locator(".task-image")
        tile_count = await tiles.count()
        media_sig = ""
        ctype_label = "browser_widget"

        if tile_count > 0:
            ctype_label = ChallengeType.IMAGE_LABEL_BINARY.value
            urls: list[str | None] = []
            for idx in range(tile_count):
                style = await tiles.nth(idx).locator(".image").get_attribute("style", timeout=2500) or ""
                if idx == 0:
                    media_sig = hashlib.md5(style.encode("utf-8", errors="ignore")).hexdigest()
                m = re.search(r'url\(["\']?(.*?)["\']?\)', style)
                urls.append(m.group(1) if (m and m.group(1).startswith("http")) else None)

            # Route tile fetches through the same proxy to avoid leaking the host IP; fallback to DOM screenshot on error
            img_bytes: list[bytes] = []
            try:
                async with httpx.AsyncClient(timeout=12.0, proxy=proxy) as hc:
                    async def _fetch_tile(i: int, u: str | None) -> bytes:
                        if u:
                            try:
                                resp = await hc.get(u)
                                if resp.status_code == 200 and resp.content:
                                    return resp.content
                            except Exception:
                                pass
                        return await tiles.nth(i).screenshot()

                    img_bytes = list(await asyncio.gather(*[_fetch_tile(i, u) for i, u in enumerate(urls)]))
            except Exception as exc:
                logger.debug(f"Proxy httpx client unavailable ({exc}); capturing tile screenshots from browser DOM")
                img_bytes = [await tiles.nth(i).screenshot() for i in range(tile_count)]

            vis = await self._vision.solve_from_bytes(
                ChallengeType.IMAGE_LABEL_BINARY,
                question=question,
                image_bytes=img_bytes,
                example_bytes=ex_bytes,
            )
            logger.info(f"Browser DOM [binary] '{question}' -> picks={sum(vis.binary_decisions)}/{tile_count}")
            for idx, pick in enumerate(vis.binary_decisions):
                if pick:
                    box = await tiles.nth(idx).bounding_box()
                    if box:
                        await self._human_click(
                            page,
                            box["x"] + box["width"] * random.uniform(0.35, 0.65),
                            box["y"] + box["height"] * random.uniform(0.35, 0.65),
                        )
                        await asyncio.sleep(random.uniform(0.05, 0.11))
        else:
            canvas = challenge_frame.locator("canvas").first
            await canvas.wait_for(state="visible", timeout=5000)
            box = await canvas.bounding_box()
            canvas_png, c_w, c_h = await self._capture_painted_canvas(canvas, timeout=3.5)
            media_sig = hashlib.md5(canvas_png).hexdigest()

            sx_ratio = (box["width"] / max(1.0, float(c_w))) if box else 1.0
            sy_ratio = (box["height"] / max(1.0, float(c_h))) if box else 1.0

            parsed_q = parse_prompt(question)
            if "drag" in question.lower() or parsed_q.is_drag_puzzle:
                ctype_label = ChallengeType.IMAGE_DRAG_DROP.value
                vis = await self._vision.solve_from_bytes(
                    ChallengeType.IMAGE_DRAG_DROP,
                    question=question,
                    image_bytes=[canvas_png],
                    example_bytes=ex_bytes,
                )
                logger.info(f"Browser DOM [drag] '{question}' -> paths={len(vis.drags)}")
                if box and vis.drags:
                    for dp in vis.drags:
                        await self._human_drag(
                            page,
                            box["x"] + dp.start_x * sx_ratio,
                            box["y"] + dp.start_y * sy_ratio,
                            box["x"] + dp.end_x * sx_ratio,
                            box["y"] + dp.end_y * sy_ratio,
                        )
                        await asyncio.sleep(random.uniform(0.08, 0.16))
            else:
                ctype_label = ChallengeType.IMAGE_LABEL_AREA_SELECT.value
                top_k = 1
                q_low = f" {question.lower()} "
                for word, num in (("two", 2), ("2", 2), ("three", 3), ("3", 3), ("four", 4), ("4", 4)):
                    if f" {word} " in q_low:
                        top_k = num
                        break
                vis = await self._vision.solve_from_bytes(
                    ChallengeType.IMAGE_LABEL_AREA_SELECT,
                    question=question,
                    image_bytes=[canvas_png],
                    example_bytes=ex_bytes,
                    top_k=top_k,
                )
                logger.info(f"Browser DOM [canvas] '{question}' (k={top_k}) -> pts={len(vis.points)}")
                if box and vis.points:
                    for pt in vis.points[:top_k]:
                        await self._human_click(
                            page,
                            box["x"] + pt.x * sx_ratio,
                            box["y"] + pt.y * sy_ratio,
                        )
                        await asyncio.sleep(random.uniform(0.10, 0.22))

        submit_btn = challenge_frame.locator(".button-submit")
        try:
            btn_label = (await submit_btn.inner_text(timeout=1000)).strip().lower()
        except Exception:
            btn_label = "verify"
        action = "next" if ("next" in btn_label or "tiếp" in btn_label) else "verify"

        sbox = await submit_btn.bounding_box()
        if sbox:
            await self._human_click(page, sbox["x"] + sbox["width"] * 0.5, sbox["y"] + sbox["height"] * 0.5)
        else:
            await submit_btn.click(timeout=5000)
        return action, ctype_label, media_sig
