from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx
from loguru import logger

from solver.config import Settings
from solver.hsw.pool import HSWBrowserPool
from solver.protocol.assets import AssetVersionResolver
from solver.schemas import HCaptchaSolution, HCaptchaTaskPayload, TaskStatus
from solver.training.collector import DataCollector
from solver.vision.engine import VisionEngine
from solver.worker.browser_solver import BrowserWidgetSolver
from solver.worker.hybrid_solver import HybridSolver


@dataclass
class TaskRecord:
    task_id: str
    payload: HCaptchaTaskPayload
    callback_url: str | None = None
    status: TaskStatus = TaskStatus.PROCESSING
    solution: HCaptchaSolution | None = None
    error_code: str | None = None
    error_description: str | None = None
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None


class SolverOrchestrator:
    """Manages HSW browser pool, GPU VisionEngine, worker semaphore, and task lifecycle."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.vision = VisionEngine(settings)
        self.hsw_pool = HSWBrowserPool(
            pool_size=settings.hsw_pool_size,
            headless=settings.hsw_headless,
            backend=settings.browser_backend,
            call_timeout=settings.hsw_call_timeout_seconds,
            executable_path=settings.chrome_executable_path,
        )
        self.version_resolver = AssetVersionResolver(
            ttl_seconds=settings.asset_ttl_seconds,
            impersonate=settings.curl_impersonate,
        )
        self.collector = DataCollector(
            collect_dir=settings.collect_dir,
            enabled=settings.collect_data,
        )
        self.hybrid_solver = HybridSolver(
            settings=settings,
            hsw_pool=self.hsw_pool,
            vision_engine=self.vision,
            version_resolver=self.version_resolver,
            collector=self.collector,
        )
        self.browser_solver = BrowserWidgetSolver(
            settings=settings,
            vision_engine=self.vision,
        )

        self._semaphore = asyncio.Semaphore(max(1, settings.worker_concurrency))
        self._tasks: dict[str, TaskRecord] = {}
        self._bg_jobs: set[asyncio.Task[Any]] = set()
        self._stats = {
            "submitted": 0,
            "ready": 0,
            "failed": 0,
            "passive_passes": 0,
            "total_solve_ms": 0,
        }

    async def start(self, warm_hsw: bool = True, warm_vision: bool | None = None) -> None:
        if warm_vision is None:
            warm_vision = self.settings.eager_load_models
        if warm_vision:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.vision.warmup, False)
        if warm_hsw:
            await self.hsw_pool.start()
        logger.info("SolverOrchestrator started")

    async def close(self) -> None:
        for job in list(self._bg_jobs):
            job.cancel()
        if self._bg_jobs:
            await asyncio.gather(*self._bg_jobs, return_exceptions=True)
        self._bg_jobs.clear()
        for closer in (self.hsw_pool.close, self.browser_solver.close):
            try:
                await closer()
            except Exception as exc:
                logger.warning(f"Error closing browser pool: {exc}")
        try:
            self.vision.close()
        except Exception as exc:
            logger.warning(f"Error closing vision engine: {exc}")
        logger.info("SolverOrchestrator stopped")

    def submit_task(self, payload: HCaptchaTaskPayload, callback_url: str | None = None) -> str:
        task_id = str(uuid.uuid4())
        rec = TaskRecord(task_id=task_id, payload=payload, callback_url=callback_url)
        self._tasks[task_id] = rec
        self._stats["submitted"] += 1

        job = asyncio.create_task(self._run_task(rec))
        self._bg_jobs.add(job)
        job.add_done_callback(self._bg_jobs.discard)
        self._prune_old_tasks()
        return task_id

    def get_task(self, task_id: str) -> TaskRecord | None:
        return self._tasks.get(task_id)

    async def solve_immediate(self, payload: HCaptchaTaskPayload) -> HCaptchaSolution:
        async with self._semaphore:
            return await asyncio.wait_for(
                self._execute_solve(payload),
                timeout=self.settings.task_timeout_seconds,
            )

    async def _execute_solve(self, payload: HCaptchaTaskPayload) -> HCaptchaSolution:
        if payload.solveMode == "browser":
            return await self.browser_solver.solve(payload)
        max_rounds = (
            self.settings.hybrid_fallback_rounds
            if self.settings.allow_browser_fallback
            else self.settings.max_challenge_rounds
        )
        try:
            return await self.hybrid_solver.solve(payload, max_rounds=max_rounds)
        except Exception as exc:
            if self.settings.allow_browser_fallback:
                logger.warning(f"Hybrid solver failed ({exc}); escalating to warm browser widget solver")
                return await self.browser_solver.solve(payload)
            raise

    async def _run_task(self, rec: TaskRecord) -> None:
        async with self._semaphore:
            try:
                sol = await asyncio.wait_for(
                    self._execute_solve(rec.payload),
                    timeout=self.settings.task_timeout_seconds,
                )
                rec.solution = sol
                rec.status = TaskStatus.READY
                rec.completed_at = time.time()
                self._stats["ready"] += 1
                self._stats["total_solve_ms"] += sol.solveTimeMs
                if sol.challengeType == "passive":
                    self._stats["passive_passes"] += 1
            except asyncio.TimeoutError:
                rec.status = TaskStatus.FAILED
                rec.error_code = "ERROR_CAPTCHA_UNSOLVABLE"
                rec.error_description = f"Task timed out after {self.settings.task_timeout_seconds}s"
                rec.completed_at = time.time()
                self._stats["failed"] += 1
            except Exception as exc:
                logger.error(f"Task {rec.task_id} failed: {exc}")
                rec.status = TaskStatus.FAILED
                rec.error_code = "ERROR_CAPTCHA_UNSOLVABLE"
                rec.error_description = str(exc)
                rec.completed_at = time.time()
                self._stats["failed"] += 1

        if rec.callback_url:
            await self._send_callback(rec)

    async def _send_callback(self, rec: TaskRecord) -> None:
        try:
            body = {
                "taskId": rec.task_id,
                "status": rec.status.value,
                "errorId": 0 if rec.status == TaskStatus.READY else 1,
                "errorCode": rec.error_code,
                "errorDescription": rec.error_description,
                "solution": rec.solution.model_dump() if rec.solution else None,
            }
            async with httpx.AsyncClient(timeout=10.0) as client:
                await client.post(rec.callback_url, json=body)  # type: ignore[arg-type]
        except Exception as exc:
            logger.warning(f"Callback delivery failed for {rec.task_id}: {exc}")

    def _prune_old_tasks(self, max_records: int = 2000) -> None:
        if len(self._tasks) <= max_records:
            return
        completed = [
            (tid, r.completed_at or r.created_at)
            for tid, r in self._tasks.items()
            if r.status != TaskStatus.PROCESSING
        ]
        completed.sort(key=lambda item: item[1])
        for tid, _ in completed[: len(self._tasks) - max_records]:
            self._tasks.pop(tid, None)

    def metrics(self) -> dict[str, Any]:
        ready = self._stats["ready"]
        avg_ms = round(self._stats["total_solve_ms"] / ready, 1) if ready else 0.0
        active = sum(1 for t in self._tasks.values() if t.status == TaskStatus.PROCESSING)
        return {
            "tasks": {
                **self._stats,
                "active_or_queued": active,
                "avg_solve_ms": avg_ms,
            },
            "hsw_pool": {
                "started": self.hsw_pool.is_started,
                "pool_size": self.settings.hsw_pool_size,
                "chrome_major": self.hsw_pool.identity.chrome_major,
            },
            "gpu": self.vision.get_gpu_stats(),
        }
