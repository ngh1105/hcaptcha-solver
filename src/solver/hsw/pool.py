from __future__ import annotations

import asyncio
import inspect
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from solver.hsw.jwt_utils import parse_hsw_req


def find_stealth_chrome_executable(explicit_path: str | None = None) -> str | None:
    """Locate a full Chrome/Chromium binary on Windows, Linux, or macOS for --headless=new."""
    if explicit_path and Path(explicit_path).is_file():
        return explicit_path

    for sys_path in (
        # Windows
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        # Linux
        Path("/usr/bin/google-chrome-stable"),
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
        Path("/snap/bin/chromium"),
        # macOS
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
    ):
        if sys_path.is_file():
            return str(sys_path)

    for bin_name in ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(bin_name)
        if found:
            return found

    pw_env = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "")) if os.environ.get("PLAYWRIGHT_BROWSERS_PATH") else None
    pw_roots = [
        p
        for p in (
            pw_env,
            Path.home() / "AppData" / "Local" / "ms-playwright",
            Path.home() / ".cache" / "ms-playwright",
            Path.home() / "Library" / "Caches" / "ms-playwright",
        )
        if p and p.is_dir()
    ]
    for root in pw_roots:
        for pattern in (
            "chromium-*/chrome-win*/chrome.exe",
            "chromium-*/chrome-linux*/chrome",
            "chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium",
        ):
            for cand in sorted(root.glob(pattern), reverse=True):
                if cand.is_file():
                    return str(cand)
    return None


@dataclass(slots=True)
class BrowserIdentity:
    user_agent: str
    sec_ch_ua: str
    sec_ch_ua_platform: str
    sec_ch_ua_mobile: str = "?0"
    accept_language: str = "en-US,en;q=0.9"
    chrome_major: str = "146"


@dataclass
class _HSWPageWorker:
    worker_id: int
    context: Any
    page: Any
    loaded_script_url: str | None = None
    harness_url: str = ""
    solve_count: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class HSWBrowserPool:
    """Pool of stealth Chromium pages dedicated exclusively to running hCaptcha's native hsw.js."""

    def __init__(
        self,
        pool_size: int = 2,
        headless: bool = True,
        backend: str = "patchright",
        call_timeout: float = 18.0,
        executable_path: str | None = None,
    ) -> None:
        self._pool_size = max(1, pool_size)
        self._headless = headless
        self._backend = backend
        self._call_timeout = call_timeout
        self._executable_path = find_stealth_chrome_executable(executable_path)
        self._browser: Any = None
        self._playwright_cm: Any = None
        self._workers: list[_HSWPageWorker] = []
        self._queue: asyncio.Queue[_HSWPageWorker] = asyncio.Queue()
        self._started = False
        self._start_lock = asyncio.Lock()
        self.identity = BrowserIdentity(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36"
            ),
            sec_ch_ua='"Chromium";v="146", "Not-A.Brand";v="24", "Google Chrome";v="146"',
            sec_ch_ua_platform='"Windows"',
            chrome_major="146",
        )

    @property
    def is_started(self) -> bool:
        return self._started

    async def start(self) -> None:
        async with self._start_lock:
            if self._started:
                return
            await self._launch_browser()
            for idx in range(self._pool_size):
                worker = await self._create_worker(idx)
                self._workers.append(worker)
                await self._queue.put(worker)
            if self._workers:
                await self._capture_identity(self._workers[0].page)
            self._started = True
            logger.info(
                f"HSWBrowserPool ready ({self._pool_size} workers, backend={self._backend}, "
                f"Chrome/{self.identity.chrome_major})"
            )

    async def _launch_browser(self) -> None:
        backend = self._backend
        if backend == "cloakbrowser":
            try:
                from cloakbrowser import launch_async

                self._browser = await launch_async(headless=self._headless)
                return
            except Exception as exc:
                logger.warning(f"cloakbrowser launch failed ({exc}); falling back to patchright")
                backend = "patchright"

        launch_args = [
            "--disable-blink-features=AutomationControlled",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            f"--user-agent={self.identity.user_agent}",
        ]
        if self._headless:
            launch_args.append("--headless=new")

        launch_kwargs: dict[str, Any] = {
            "headless": False if self._headless and self._executable_path else self._headless,
            "args": launch_args,
        }
        if self._executable_path:
            launch_kwargs["executable_path"] = self._executable_path
            logger.debug(f"Using Chromium binary: {self._executable_path}")
        else:
            launch_kwargs["channel"] = "chromium"

        if backend == "patchright":
            try:
                from patchright.async_api import async_playwright

                self._playwright_cm = await async_playwright().start()
                self._browser = await self._playwright_cm.chromium.launch(**launch_kwargs)
                return
            except Exception as exc:
                logger.warning(f"patchright launch failed ({exc}); falling back to playwright")

        from playwright.async_api import async_playwright

        self._playwright_cm = await async_playwright().start()
        self._browser = await self._playwright_cm.chromium.launch(**launch_kwargs)

    async def _create_worker(self, idx: int, version: str = "7b1b32f") -> _HSWPageWorker:
        context = await self._browser.new_context(
            viewport={"width": 1280, "height": 800},
            locale="en-US",
            user_agent=self.identity.user_agent,
        )
        page = await context.new_page()
        harness_url = f"https://newassets.hcaptcha.com/captcha/v1/{version}/static/hcaptcha-hsw.html"

        async def _fulfill_harness(route: Any) -> None:
            await route.fulfill(
                status=200,
                content_type="text/html; charset=utf-8",
                body=(
                    "<!doctype html><html><head><meta charset='utf-8'>"
                    "<title>hCaptcha</title></head><body></body></html>"
                ),
            )

        await page.route("https://newassets.hcaptcha.com/captcha/v1/*/static/hcaptcha-hsw.html", _fulfill_harness)
        await page.goto(harness_url, wait_until="domcontentloaded")
        return _HSWPageWorker(
            worker_id=idx,
            context=context,
            page=page,
            loaded_script_url=None,
            harness_url=harness_url,
        )

    _eval_isolated_cache: dict[type, bool] = {}

    @classmethod
    async def _eval_main(cls, page: Any, expr: str, arg: Any = None) -> Any:
        pt = type(page)
        supports_iso = cls._eval_isolated_cache.get(pt)
        if supports_iso is None:
            supports_iso = "isolated_context" in inspect.signature(page.evaluate).parameters
            cls._eval_isolated_cache[pt] = supports_iso
        if supports_iso:
            if arg is None:
                return await page.evaluate(expr, isolated_context=False)
            return await page.evaluate(expr, arg, isolated_context=False)
        if arg is None:
            return await page.evaluate(expr)
        return await page.evaluate(expr, arg)

    async def _capture_identity(self, page: Any) -> None:
        try:
            info = await self._eval_main(
                page,
                """() => {
                    const ua = navigator.userAgent;
                    let brands = '';
                    let platform = '"Windows"';
                    let mobile = '?0';
                    if (navigator.userAgentData) {
                        brands = navigator.userAgentData.brands
                            .map(b => `"${b.brand}";v="${b.version}"`)
                            .join(', ');
                        platform = `"${navigator.userAgentData.platform || 'Windows'}"`;
                        mobile = navigator.userAgentData.mobile ? '?1' : '?0';
                    }
                    return { ua, brands, platform, mobile };
                }"""
            )
            ua = (info.get("ua") or self.identity.user_agent).replace("HeadlessChrome/", "Chrome/")
            major = "146"
            if "Chrome/" in ua:
                major = ua.split("Chrome/", 1)[1].split(".", 1)[0]
            brands = info.get("brands") or (
                f'"Chromium";v="{major}", "Not-A.Brand";v="24", "Google Chrome";v="{major}"'
            )
            brands = brands.replace("HeadlessChrome", "Google Chrome")
            self.identity = BrowserIdentity(
                user_agent=ua,
                sec_ch_ua=brands,
                sec_ch_ua_platform=info.get("platform") or '"Windows"',
                sec_ch_ua_mobile=info.get("mobile") or "?0",
                chrome_major=major,
            )
        except Exception as exc:
            logger.debug(f"Could not inspect browser identity dynamically: {exc}")

    async def _ensure_script(self, worker: _HSWPageWorker, hsw_script_url: str, version: str | None) -> None:
        if worker.loaded_script_url == hsw_script_url:
            has_fn = await self._eval_main(worker.page, "() => typeof window.hsw === 'function'")
            if has_fn:
                return

        v = version or "7b1b32f"
        target_harness = f"https://newassets.hcaptcha.com/captcha/v1/{v}/static/hcaptcha-hsw.html"
        worker.harness_url = target_harness
        await worker.page.goto(target_harness, wait_until="domcontentloaded")
        await self._eval_main(
            worker.page,
            """(scriptUrl) => new Promise((resolve, reject) => {
                const s = document.createElement('script');
                s.src = scriptUrl;
                s.async = true;
                s.onload = () => {
                    const t0 = Date.now();
                    const check = () => {
                        if (typeof window.hsw === 'function') return resolve(true);
                        if (Date.now() - t0 > 8000) return reject(new Error('window.hsw missing after load'));
                        setTimeout(check, 20);
                    };
                    check();
                };
                s.onerror = () => reject(new Error('Failed to load hsw.js: ' + scriptUrl));
                document.head.appendChild(s);
            })""",
            hsw_script_url,
        )
        worker.loaded_script_url = hsw_script_url
        logger.debug(f"HSW worker #{worker.worker_id} loaded {hsw_script_url}")

    async def solve_hsw(self, req_jwt: str, version: str | None = None) -> str:
        if not self._started:
            await self.start()

        payload = parse_hsw_req(req_jwt)
        hsw_url = payload.hsw_script_url

        worker = await self._queue.get()
        t0 = time.perf_counter()
        try:
            async with worker.lock:
                # Auto-recycle crashed/disconnected worker page or browser
                browser_dead = self._browser is None or (
                    hasattr(self._browser, "is_connected") and not self._browser.is_connected()
                )
                page_dead = worker.page is None or (
                    hasattr(worker.page, "is_closed") and worker.page.is_closed()
                )
                if browser_dead:
                    logger.warning(f"HSW browser disconnected; restarting before worker #{worker.worker_id}")
                    async with self._start_lock:
                        still_dead = self._browser is None or (
                            hasattr(self._browser, "is_connected") and not self._browser.is_connected()
                        )
                        if still_dead:
                            await self._launch_browser()
                    fresh = await self._create_worker(worker.worker_id)
                    worker.context = fresh.context
                    worker.page = fresh.page
                    worker.loaded_script_url = None
                    worker.harness_url = fresh.harness_url
                elif page_dead:
                    logger.warning(f"HSW worker #{worker.worker_id} page closed; recreating")
                    try:
                        await worker.context.close()
                    except Exception:
                        pass
                    fresh = await self._create_worker(worker.worker_id)
                    worker.context = fresh.context
                    worker.page = fresh.page
                    worker.loaded_script_url = None
                    worker.harness_url = fresh.harness_url

                await asyncio.wait_for(
                    self._ensure_script(worker, hsw_url, version),
                    timeout=self._call_timeout,
                )
                proof = await asyncio.wait_for(
                    self._eval_main(worker.page, "async (token) => await window.hsw(token)", req_jwt),
                    timeout=self._call_timeout,
                )
                if not isinstance(proof, str) or not proof:
                    raise RuntimeError(f"Empty HSW proof returned: {proof!r}")
                worker.solve_count += 1
                elapsed = (time.perf_counter() - t0) * 1000
                logger.debug(f"HSW proof generated in {elapsed:.1f}ms (worker #{worker.worker_id})")
                return proof
        except Exception:
            worker.loaded_script_url = None
            raise
        finally:
            await self._queue.put(worker)

    async def close(self) -> None:
        for w in self._workers:
            try:
                await w.context.close()
            except Exception:
                pass
        self._workers.clear()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._playwright_cm is not None:
            try:
                await self._playwright_cm.stop()
            except Exception:
                pass
            self._playwright_cm = None
        # Allow Windows Proactor pipes to flush cleanly before event loop shutdown
        await asyncio.sleep(0.08)
        self._started = False
