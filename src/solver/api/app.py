from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from solver.api.auth import verify_client_key
from solver.config import Settings, get_settings
from solver.schemas import (
    CreateTaskRequest,
    CreateTaskResponse,
    DirectVisionRequest,
    DirectVisionResponse,
    GetBalanceRequest,
    GetBalanceResponse,
    GetTaskResultRequest,
    GetTaskResultResponse,
    TaskStatus,
)
from solver.vision.engine import decode_image_b64
from solver.worker.pool import SolverOrchestrator


def create_app(
    settings: Settings | None = None,
    warm_hsw: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        orchestrator = SolverOrchestrator(cfg)
        app.state.orchestrator = orchestrator
        await orchestrator.start(warm_hsw=warm_hsw)
        try:
            yield
        finally:
            await orchestrator.close()

    app = FastAPI(
        title="Hybrid hCaptcha Solver API",
        version="0.1.0",
        description="CapSolver-compatible Hybrid Type-3 hCaptcha solver powered by CloakBrowser HSW + curl_cffi + local RTX 3050 CUDA Vision.",
        lifespan=lifespan,
    )

    def _orc(request: Request) -> SolverOrchestrator:
        orc = getattr(request.app.state, "orchestrator", None)
        if orc is None:
            raise HTTPException(status_code=503, detail="Solver orchestrator is not initialized")
        return orc

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        orc = _orc(request)
        return {
            "status": "ok",
            "device": orc.vision.device,
            "hsw_started": orc.hsw_pool.is_started,
            "custom_models": orc.vision.custom_registry.list_models(),
        }

    @app.get("/metrics")
    async def metrics(request: Request) -> dict[str, Any]:
        return _orc(request).metrics()

    @app.post("/createTask", response_model=CreateTaskResponse)
    async def create_task(body: CreateTaskRequest, request: Request) -> CreateTaskResponse:
        ok, err_code, err_desc = verify_client_key(body.clientKey, cfg)
        if not ok:
            return CreateTaskResponse(errorId=1, errorCode=err_code, errorDescription=err_desc)

        task_id = _orc(request).submit_task(body.task, callback_url=body.callbackUrl)
        return CreateTaskResponse(errorId=0, taskId=task_id)

    @app.post("/getTaskResult", response_model=GetTaskResultResponse)
    async def get_task_result(body: GetTaskResultRequest, request: Request) -> GetTaskResultResponse:
        ok, err_code, err_desc = verify_client_key(body.clientKey, cfg)
        if not ok:
            return GetTaskResultResponse(
                errorId=1,
                errorCode=err_code,
                errorDescription=err_desc,
                status=TaskStatus.FAILED,
            )

        rec = _orc(request).get_task(body.taskId)
        if rec is None:
            return GetTaskResultResponse(
                errorId=1,
                errorCode="ERROR_TASKID_INVALID",
                errorDescription="Task ID not found",
                status=TaskStatus.FAILED,
            )

        if rec.status == TaskStatus.READY:
            return GetTaskResultResponse(
                errorId=0,
                status=TaskStatus.READY,
                solution=rec.solution,
            )
        if rec.status == TaskStatus.FAILED:
            return GetTaskResultResponse(
                errorId=1,
                errorCode=rec.error_code or "ERROR_CAPTCHA_UNSOLVABLE",
                errorDescription=rec.error_description,
                status=TaskStatus.FAILED,
            )
        return GetTaskResultResponse(errorId=0, status=TaskStatus.PROCESSING)

    @app.post("/getBalance", response_model=GetBalanceResponse)
    async def get_balance(body: GetBalanceRequest) -> GetBalanceResponse:
        ok, err_code, err_desc = verify_client_key(body.clientKey, cfg)
        if not ok:
            return GetBalanceResponse(errorId=1, errorCode=err_code, errorDescription=err_desc, balance=0.0)
        return GetBalanceResponse(errorId=0, balance=9999.0)

    @app.post("/v1/vision/solve", response_model=DirectVisionResponse)
    async def vision_solve(body: DirectVisionRequest, request: Request) -> DirectVisionResponse:
        key = body.clientKey or request.headers.get("X-API-Key", "")
        ok, _, err_desc = verify_client_key(key, cfg)
        if not ok:
            raise HTTPException(status_code=401, detail=err_desc or "Invalid API key")
        if not body.images_b64:
            raise HTTPException(status_code=400, detail="images_b64 must not be empty")
        try:
            imgs = [decode_image_b64(b) for b in body.images_b64]
            ex_imgs = [decode_image_b64(b) for b in body.example_images_b64]
            pc_imgs = [decode_image_b64(b) for b in body.piece_images_b64]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return await _orc(request).vision.solve(
            challenge_type=body.challenge_type,
            question=body.question,
            images=imgs,
            example_images=ex_imgs,
            entities=body.entities,
            piece_images=pc_imgs,
            top_k=body.top_k,
        )

    return app


app = create_app()
