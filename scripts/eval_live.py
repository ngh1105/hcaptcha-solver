"""Live multi-trial evaluation & FastAPI + Royal Mail form submission verification."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

from rich.console import Console
from rich.table import Table

from solver.config import get_settings
from solver.schemas import HCaptchaTaskPayload
from solver.worker.pool import SolverOrchestrator

console = Console()

TARGETS = [
    (
        "royalmail",
        "0a3e79fc-62f5-4bd8-ba87-710a4b81ac4b",
        "https://help.royalmail.com/resource/1736330734000/RMG_HCaptcha_Next",
    ),
    (
        "hcaptcha_demo",
        "a5f74b19-9e45-40e0-b45d-47ff91b7a6c2",
        "https://accounts.hcaptcha.com/demo",
    ),
]


async def run_eval(trials_per_target: int = 5, mode: str = "hybrid") -> None:
    cfg = get_settings()
    cfg.allow_browser_fallback = (mode != "hybrid_strict")
    cfg.eager_load_models = True
    cfg.max_challenge_rounds = 4

    orc = SolverOrchestrator(cfg)
    await orc.start(warm_hsw=(mode != "browser"), warm_vision=True)

    results: list[dict] = []
    try:
        for name, sitekey, url in TARGETS:
            for idx in range(1, trials_per_target + 1):
                t0 = time.perf_counter()
                payload = HCaptchaTaskPayload(
                    type="HCaptchaTaskProxyless",
                    websiteURL=url,
                    websiteKey=sitekey,
                    solveMode="browser" if mode == "browser" else "hybrid",
                )
                try:
                    sol = await orc.solve_immediate(payload)
                    results.append(
                        {
                            "target": name,
                            "trial": idx,
                            "ok": True,
                            "challenge_type": sol.challengeType,
                            "rounds": sol.rounds,
                            "ms": sol.solveTimeMs,
                            "token_prefix": sol.gRecaptchaResponse[:24],
                            "error": "",
                        }
                    )
                    console.print(
                        f"[green]PASS[/green] {name} #{idx} | type={sol.challengeType} | rounds={sol.rounds} | {sol.solveTimeMs}ms"
                    )
                except Exception as exc:
                    ms = int((time.perf_counter() - t0) * 1000)
                    results.append(
                        {
                            "target": name,
                            "trial": idx,
                            "ok": False,
                            "challenge_type": "-",
                            "rounds": cfg.max_challenge_rounds,
                            "ms": ms,
                            "token_prefix": "",
                            "error": str(exc)[:120],
                        }
                    )
                    console.print(f"[red]FAIL[/red] {name} #{idx} | {ms}ms | {str(exc)[:100]}")
                await asyncio.sleep(0.5)
    finally:
        await orc.close()

    # Print summary table
    table = Table(title=f"Live Evaluation Summary (mode={mode})")
    table.add_column("Target")
    table.add_column("Trials")
    table.add_column("Passed")
    table.add_column("Pass Rate")
    table.add_column("Avg Solve (Pass)")
    table.add_column("Challenge Types")

    for name, _, _ in TARGETS:
        sub = [r for r in results if r["target"] == name]
        passed = [r for r in sub if r["ok"]]
        rate = (len(passed) / len(sub) * 100.0) if sub else 0.0
        avg_ms = (sum(r["ms"] for r in passed) / len(passed)) if passed else 0.0
        types_cnt = dict(Counter(r["challenge_type"] for r in passed))
        table.add_row(
            name,
            str(len(sub)),
            str(len(passed)),
            f"{rate:.1f}%",
            f"{avg_ms:.0f} ms" if passed else "-",
            json.dumps(types_cnt),
        )

    total_ok = sum(1 for r in results if r["ok"])
    table.add_row(
        "TOTAL",
        str(len(results)),
        str(total_ok),
        f"{(total_ok / len(results) * 100.0):.1f}%",
        f"{(sum(r['ms'] for r in results if r['ok']) / max(1, total_ok)):.0f} ms" if total_ok else "-",
        "-",
    )
    console.print(table)

    out_path = Path("data/eval_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    m = sys.argv[2] if len(sys.argv) > 2 else "hybrid_strict"
    asyncio.run(run_eval(trials_per_target=n, mode=m))
