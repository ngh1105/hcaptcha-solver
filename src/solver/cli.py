from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import typer
import uvicorn
from PIL import Image
from rich.console import Console
from rich.table import Table

from solver.config import get_settings
from solver.hsw.pool import HSWBrowserPool
from solver.protocol.assets import AssetVersionResolver
from solver.schemas import ChallengeType, HCaptchaTaskPayload
from solver.vision.engine import VisionEngine
from solver.worker.pool import SolverOrchestrator

app = typer.Typer(help="Hybrid Type-3 hCaptcha Solver CLI (RTX 3050 CUDA + HSW + FastAPI)")
console = Console()


@app.command()
def serve(
    host: str = typer.Option(None, help="Bind host (overrides HCAPTCHA_HOST)"),
    port: int = typer.Option(None, help="Bind port (overrides HCAPTCHA_PORT)"),
    workers: int = typer.Option(None, help="Concurrent solver workers"),
    hsw_pool: int = typer.Option(None, help="Number of warm HSW browser tabs"),
    eager_gpu: bool = typer.Option(False, help="Pre-load vision models at startup"),
) -> None:
    """Start the CapSolver-compatible FastAPI server."""
    cfg = get_settings()
    if host:
        cfg.host = host
    if port:
        cfg.port = port
    if workers:
        cfg.worker_concurrency = workers
    if hsw_pool:
        cfg.hsw_pool_size = hsw_pool
    if eager_gpu:
        cfg.eager_load_models = True

    from solver.api.app import create_app

    fastapi_app = create_app(settings=cfg, warm_hsw=True)
    uvicorn.run(fastapi_app, host=cfg.host, port=cfg.port, log_level=cfg.log_level.lower())


@app.command()
def solve(
    sitekey: str = typer.Option(..., help="Target hCaptcha sitekey"),
    url: str = typer.Option(..., help="Target website URL"),
    proxy: str = typer.Option(None, help="Optional proxy URL (http://user:pass@host:port)"),
    rqdata: str = typer.Option(None, help="Optional enterprise rqdata"),
    mode: str = typer.Option("hybrid", help="hybrid or browser"),
) -> None:
    """Solve a live hCaptcha challenge directly from the CLI."""
    cfg = get_settings()

    async def _run() -> None:
        orc = SolverOrchestrator(cfg)
        await orc.start(warm_hsw=(mode == "hybrid"), warm_vision=True)
        try:
            payload = HCaptchaTaskPayload(
                type="HCaptchaEnterpriseTask" if rqdata else "HCaptchaTaskProxyless",
                websiteURL=url,
                websiteKey=sitekey,
                proxy=proxy,
                enterprisePayload={"rqdata": rqdata} if rqdata else None,
                solveMode="browser" if mode == "browser" else "hybrid",
            )
            sol = await orc.solve_immediate(payload)
            console.print_json(data=sol.model_dump())
        finally:
            await orc.close()

    asyncio.run(_run())


@app.command("solve-local")
def solve_local(
    question: str = typer.Option(..., help="Challenge question prompt"),
    images: list[Path] = typer.Argument(..., help="Paths to tile or canvas image files"),
    challenge_type: ChallengeType = typer.Option(ChallengeType.IMAGE_LABEL_BINARY, help="Challenge type"),
    example: list[Path] = typer.Option([], help="Optional example reference image(s)"),
    piece: list[Path] = typer.Option([], help="Optional drag puzzle piece image(s)"),
) -> None:
    """Test local RTX 3050 GPU vision solver on local image files."""
    cfg = get_settings()
    engine = VisionEngine(cfg)
    try:
        pil_imgs = [Image.open(p).convert("RGBA") for p in images]
        ex_imgs = [Image.open(p).convert("RGBA") for p in example]
        pc_imgs = [Image.open(p).convert("RGBA") for p in piece]
        res = engine.solve_sync(
            challenge_type=challenge_type,
            question=question,
            images=pil_imgs,
            example_images=ex_imgs,
            piece_images=pc_imgs,
        )
        console.print_json(data=res.model_dump())
    finally:
        engine.close()


@app.command("benchmark-gpu")
def benchmark_gpu(
    rounds: int = typer.Option(10, help="Number of 9-tile batches to benchmark"),
    load_yolo: bool = typer.Option(True, help="Also load YOLO-World and benchmark area_select"),
) -> None:
    """Benchmark RTX 3050 CUDA CLIP + YOLO-World inference latency and VRAM footprint."""
    cfg = get_settings()
    engine = VisionEngine(cfg)
    try:
        t0 = time.perf_counter()
        engine.warmup(load_yolo=load_yolo)
        load_ms = (time.perf_counter() - t0) * 1000

        dummy_tiles = [Image.new("RGB", (128, 128), color=(40 * (i % 5), 80, 140)) for i in range(9)]
        latencies: list[float] = []
        for _ in range(rounds):
            resp = engine.solve_sync(
                challenge_type=ChallengeType.IMAGE_LABEL_BINARY,
                question="Please click each image containing an airplane",
                images=dummy_tiles,
            )
            latencies.append(resp.latency_ms)

        area_ms = 0.0
        if load_yolo:
            dummy_canvas = Image.new("RGB", (500, 300), color=(90, 120, 90))
            aresp = engine.solve_sync(
                challenge_type=ChallengeType.IMAGE_LABEL_AREA_SELECT,
                question="Please click on the elephant",
                images=[dummy_canvas],
            )
            area_ms = aresp.latency_ms

        stats = engine.get_gpu_stats()
        table = Table(title="RTX 3050 Local Vision Benchmark")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_row("Device", str(stats.get("device")))
        table.add_row("GPU Name", str(stats.get("gpu_name", "CPU")))
        table.add_row("Model Load Time", f"{load_ms:.1f} ms")
        table.add_row("9-Tile CLIP Median", f"{sorted(latencies)[len(latencies) // 2]:.2f} ms")
        table.add_row("9-Tile CLIP Min / Max", f"{min(latencies):.2f} / {max(latencies):.2f} ms")
        if load_yolo:
            table.add_row("Area Select (YOLO-World+CLIP)", f"{area_ms:.2f} ms")
        table.add_row(
            "VRAM Allocated / Total",
            f"{stats.get('vram_allocated_mb', 0)} / {stats.get('vram_total_mb', 0)} MB",
        )
        console.print(table)
    finally:
        engine.close()


@app.command("export-onnx")
def export_onnx(
    output: Path = typer.Option(Path("models/weights/clip_visual.onnx"), help="Output ONNX path"),
) -> None:
    """Export the OpenCLIP visual encoder backbone to ONNX."""
    cfg = get_settings()
    engine = VisionEngine(cfg)
    try:
        out = engine.clip.export_image_encoder_onnx(output)
        console.print(f"[green]Exported visual ONNX model to {out}[/green]")
    finally:
        engine.close()


@app.command("test-hsw")
def test_hsw(
    sitekey: str = typer.Option("a5f74b19-9e45-40e0-b45d-47ff91b7a6c2", help="hCaptcha demo sitekey"),
    host: str = typer.Option("accounts.hcaptcha.com", help="Host domain"),
) -> None:
    """Smoke-test dynamic asset resolution, checksiteconfig, and CloakBrowser HSW proof."""
    cfg = get_settings()

    async def _run() -> None:
        from solver.protocol.client import HCaptchaProtocolClient

        pool = HSWBrowserPool(
            pool_size=1,
            headless=cfg.hsw_headless,
            backend=cfg.browser_backend,
            executable_path=cfg.chrome_executable_path,
        )
        resolver = AssetVersionResolver(impersonate=cfg.curl_impersonate)
        await pool.start()
        try:
            ver = await resolver.get_version()
            async with HCaptchaProtocolClient(
                identity=pool.identity,
                impersonate=cfg.curl_impersonate,
            ) as client:
                sc = await client.check_site_config(sitekey=sitekey, host=host, version=ver)
                req_jwt = sc["c"]["req"]
                proof = await pool.solve_hsw(req_jwt, version=ver)
                console.print(
                    json.dumps(
                        {
                            "version": ver,
                            "chrome_major": pool.identity.chrome_major,
                            "user_agent": pool.identity.user_agent,
                            "hsw_proof_prefix": proof[:48] + "...",
                            "hsw_proof_len": len(proof),
                        },
                        indent=2,
                    )
                )
        finally:
            await pool.close()

    asyncio.run(_run())


if __name__ == "__main__":
    app()
