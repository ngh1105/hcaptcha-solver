from __future__ import annotations

import base64
import io
import math
import random
import time
from dataclasses import dataclass

from PIL import Image


@dataclass(slots=True)
class Point2D:
    x: float
    y: float


def _cubic_bezier(p0: Point2D, p1: Point2D, p2: Point2D, p3: Point2D, t: float) -> Point2D:
    u = 1.0 - t
    tt = t * t
    uu = u * u
    uuu = uu * u
    ttt = tt * t
    x = uuu * p0.x + 3.0 * uu * t * p1.x + 3.0 * u * tt * p2.x + ttt * p3.x
    y = uuu * p0.y + 3.0 * uu * t * p1.y + 3.0 * u * tt * p2.y + ttt * p3.y
    return Point2D(x, y)


def _ease_in_out(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def _mean_period(events: list[list[int | float]]) -> float:
    if len(events) < 2:
        return 0.0
    deltas = [events[i][-1] - events[i - 1][-1] for i in range(1, len(events))]
    return round(sum(deltas) / len(deltas), 3)


def _shift_ts(events: list[list[int]], delta: int) -> list[list[int]]:
    return [[ev[0], ev[1], ev[2] + delta] for ev in events]


def generate_human_trajectory(
    start: tuple[float, float],
    end: tuple[float, float],
    start_ts_ms: int,
    rng: random.Random | None = None,
    min_duration_ms: int = 160,
    max_duration_ms: int = 580,
) -> tuple[list[list[int]], int]:
    """Generate a cubic-Bezier trajectory with Fitts's law timing and micro-tremor."""
    r = rng or random.Random()
    sx, sy = start
    ex, ey = end
    dist = math.hypot(ex - sx, ey - sy)

    # Fitts's-law inspired duration scaling
    base_dur = 110.0 + 95.0 * math.log2(max(dist, 4.0) / 16.0 + 1.0)
    duration = int(max(min_duration_ms, min(max_duration_ms, base_dur * r.uniform(0.85, 1.25))))
    steps = max(8, min(42, int(duration / r.uniform(11.0, 17.0))))

    # Randomized control points perpendicular to travel vector
    dx, dy = ex - sx, ey - sy
    perp_x, perp_y = -dy, dx
    norm = math.hypot(perp_x, perp_y) or 1.0
    perp_x /= norm
    perp_y /= norm

    arc1 = r.uniform(-0.22, 0.22) * dist
    arc2 = r.uniform(-0.18, 0.18) * dist
    p0 = Point2D(sx, sy)
    p1 = Point2D(sx + dx * r.uniform(0.2, 0.4) + perp_x * arc1, sy + dy * r.uniform(0.2, 0.4) + perp_y * arc1)
    p2 = Point2D(sx + dx * r.uniform(0.6, 0.85) + perp_x * arc2, sy + dy * r.uniform(0.6, 0.85) + perp_y * arc2)
    p3 = Point2D(ex, ey)

    events: list[list[int]] = []
    t_cursor = start_ts_ms
    for i in range(1, steps + 1):
        u = _ease_in_out(i / steps)
        pt = _cubic_bezier(p0, p1, p2, p3, u)
        # Taper jitter to 0 near target
        jitter_scale = (1.0 - (i / steps) ** 2) * 1.4
        jx = r.gauss(0.0, jitter_scale) if i < steps else 0.0
        jy = r.gauss(0.0, jitter_scale) if i < steps else 0.0
        t_cursor = start_ts_ms + int(duration * (i / steps)) + r.randint(-2, 2)
        if events and t_cursor <= events[-1][2]:
            t_cursor = events[-1][2] + r.randint(4, 12)
        events.append([int(round(pt.x + jx)), int(round(pt.y + jy)), t_cursor])

    return events, (events[-1][2] if events else start_ts_ms)


class MotionSynthesizer:
    """Synthesizes human-like hCaptcha motionData payloads for checkbox, grid, area, and drag."""

    # Standard 3x3 hCaptcha tile geometry inside 400x600 challenge frame
    GRID_ORIGIN_X = 18
    GRID_ORIGIN_Y = 148
    TILE_STRIDE = 124
    TILE_SIZE = 114
    VERIFY_BTN = (332, 562)

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def _tile_target_point(self, idx: int) -> tuple[int, int]:
        row, col = divmod(idx, 3)
        cx = self.GRID_ORIGIN_X + col * self.TILE_STRIDE + self.TILE_SIZE // 2
        cy = self.GRID_ORIGIN_Y + row * self.TILE_STRIDE + self.TILE_SIZE // 2
        jx = self._rng.randint(-24, 24)
        jy = self._rng.randint(-24, 24)
        return cx + jx, cy + jy

    def _build_top_level(
        self,
        st: int,
        user_agent: str,
        referer: str = "",
        sitekey: str = "",
        screen_w: int = 1920,
        screen_h: int = 1080,
        win_w: int = 1280,
        win_h: int = 900,
    ) -> dict:
        page_st = st - self._rng.randint(1200, 4200)
        cursor = (self._rng.randint(250, 950), self._rng.randint(150, 620))
        dest = (self._rng.randint(380, 740), self._rng.randint(360, 540))
        top_mm, _ = generate_human_trajectory(cursor, dest, page_st + 250, rng=self._rng)
        pel = f'<div class="h-captcha" data-sitekey="{sitekey}"></div>' if sitekey else ""
        return {
            "inv": False,
            "theme": int(page_st // 1000) - self._rng.randint(100, 900),
            "pel": pel,
            "st": page_st,
            "sc": {
                "availWidth": screen_w,
                "availHeight": screen_h - 40,
                "width": screen_w,
                "height": screen_h,
                "colorDepth": 24,
                "pixelDepth": 24,
                "availLeft": 0,
                "availTop": 0,
                "onchange": None,
                "isExtended": False,
            },
            "or": "landscape",
            "wi": [win_w, win_h],
            "nv": {
                "vendorSub": "",
                "productSub": "20030107",
                "vendor": "Google Inc.",
                "maxTouchPoints": 0,
                "hardwareConcurrency": 8,
                "cookieEnabled": True,
                "appCodeName": "Mozilla",
                "appName": "Netscape",
                "appVersion": user_agent.removeprefix("Mozilla/"),
                "platform": "Win32",
                "product": "Gecko",
                "userAgent": user_agent,
                "language": "en-US",
                "languages": ["en-US", "en"],
                "onLine": True,
                "webdriver": False,
                "pdfViewerEnabled": True,
            },
            "dr": referer,
            "exec": "m",
            "wn": [[win_w, win_h, 1, page_st + 45]],
            "wn-mp": 0,
            "xy": [[0, 0, 1, page_st + 45]],
            "xy-mp": 0,
            "mm": top_mm,
            "mm-mp": _mean_period(top_mm),
        }

    @staticmethod
    def build_imd_thumbnail(image_bytes: list[bytes]) -> str:
        """Build 25x25 grayscale PNG base64 fingerprint matching hCaptcha widget `imd`."""
        try:
            if not image_bytes:
                img = Image.new("L", (25, 25), 128)
            elif len(image_bytes) >= 9:
                canvas = Image.new("L", (75, 75), 128)
                for idx, raw in enumerate(image_bytes[:9]):
                    if raw:
                        tile = Image.open(io.BytesIO(raw)).convert("L").resize((25, 25), Image.Resampling.BILINEAR)
                        r, c = divmod(idx, 3)
                        canvas.paste(tile, (c * 25, r * 25))
                img = canvas.resize((25, 25), Image.Resampling.BILINEAR)
            else:
                img = Image.open(io.BytesIO(image_bytes[0])).convert("L").resize((25, 25), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return ""

    def build_pdc(self, st_ms: int, job_mode: str, round_idx: int = 1, solve_span_ms: int | None = None) -> dict:
        """Build realistic `pdc` timing telemetry matching hCaptcha challenge widget."""
        gca = st_ms - self._rng.randint(1800, 3200)
        gci = gca + 1
        gcs = self._rng.randint(1400, 2600)
        gces = gcs
        gcee = gces + self._rng.randint(15, 35)
        gcad = gcee + self._rng.randint(2, 10)
        gcid = gcad - 1
        gcds = gcad + self._rng.randint(140, 280)
        gcde = gcds + self._rng.randint(3, 12)
        o = gcde + self._rng.randint(35, 80)
        span = solve_span_ms if (solve_span_ms and solve_span_ms > 400) else self._rng.randint(1400, 2700)
        c = o + span
        return {
            "s": gca - self._rng.randint(40, 160),
            "n": 0,
            "bfp": 5,
            "bfc": round_idx,
            "bfa": 2,
            "bsk": 0,
            "big": 0,
            "bpt": 2,
            "vcd": 2.7,
            "bia": 0.1,
            "gca": gca,
            "gci": gci,
            "p": 1,
            "gcs": gcs,
            "gcad": gcad,
            "gcid": gcid,
            "gces": gces,
            "gcee": gcee,
            "gcds": gcds,
            "gcde": gcde,
            "t": job_mode,
            "l": gcde,
            "o": o,
            "c": c,
        }

    def build_checkbox_motion(
        self,
        user_agent: str,
        referer: str = "",
        now_ms: int | None = None,
    ) -> dict:
        rel_dct = self._rng.randint(12, 48)
        start = (self._rng.randint(140, 290), self._rng.randint(5, 72))
        checkbox_pt = (28 + self._rng.randint(-6, 6), 38 + self._rng.randint(-6, 6))

        mm_rel, t_end = generate_human_trajectory(start, checkbox_pt, rel_dct + self._rng.randint(220, 520), rng=self._rng)
        md_rel = t_end + self._rng.randint(40, 110)
        mu_rel = md_rel + self._rng.randint(55, 115)

        st = now_ms if now_ms is not None else (int(time.time() * 1000) - mu_rel - self._rng.randint(35, 85))
        dct = st + rel_dct
        mm = _shift_ts(mm_rel, st)
        md = [[checkbox_pt[0], checkbox_pt[1], st + md_rel]]
        mu = [[checkbox_pt[0] + self._rng.randint(-1, 1), checkbox_pt[1] + self._rng.randint(-1, 1), st + mu_rel]]

        return {
            "st": st,
            "dct": dct,
            "mm": mm,
            "mm-mp": _mean_period(mm),
            "md": md,
            "md-mp": 0,
            "mu": mu,
            "mu-mp": 0,
            "v": 1,
            "topLevel": self._build_top_level(st, user_agent=user_agent, referer=referer),
        }

    def build_binary_motion(
        self,
        selected_indices: list[int],
        user_agent: str,
        referer: str = "",
        sitekey: str = "",
        imd_b64: str = "",
        now_ms: int | None = None,
    ) -> dict:
        mm_rel: list[list[int]] = []
        md_rel: list[list[int]] = []
        mu_rel: list[list[int]] = []

        cursor = (self._rng.randint(160, 260), self._rng.randint(480, 560))
        t = self._rng.randint(380, 720)

        # When 0-2 tiles match, include 1-2 natural visual scan hovers (no click) across the 3x3 grid
        if len(selected_indices) <= 2:
            scan_pool = [i for i in (1, 4, 7, 3, 5) if i not in selected_indices]
            n_scans = 2 if len(selected_indices) <= 1 else 1
            for s_idx in scan_pool[:n_scans]:
                hover_pt = self._tile_target_point(s_idx)
                h_seg, t = generate_human_trajectory(cursor, hover_pt, t, rng=self._rng, min_duration_ms=140, max_duration_ms=340)
                mm_rel.extend(h_seg)
                cursor = hover_pt
                t += self._rng.randint(160, 320)

        for idx in selected_indices:
            target = self._tile_target_point(idx)
            seg, t = generate_human_trajectory(cursor, target, t, rng=self._rng, min_duration_ms=115, max_duration_ms=340)
            mm_rel.extend(seg)
            t_down = t + self._rng.randint(30, 85)
            t_up = t_down + self._rng.randint(50, 110)
            md_rel.append([target[0], target[1], t_down])
            mu_rel.append([target[0] + self._rng.randint(-1, 1), target[1] + self._rng.randint(-1, 1), t_up])
            cursor = target
            t = t_up + self._rng.randint(110, 280)

        # Move to Verify/Next button
        btn = (self.VERIFY_BTN[0] + self._rng.randint(-18, 18), self.VERIFY_BTN[1] + self._rng.randint(-8, 8))
        seg, t = generate_human_trajectory(cursor, btn, t, rng=self._rng, min_duration_ms=150, max_duration_ms=380)
        mm_rel.extend(seg)
        t_down = t + self._rng.randint(40, 95)
        t_up = t_down + self._rng.randint(55, 115)
        md_rel.append([btn[0], btn[1], t_down])
        mu_rel.append([btn[0], btn[1], t_up])

        st = now_ms if now_ms is not None else (int(time.time() * 1000) - t_up - self._rng.randint(35, 85))
        mm = _shift_ts(mm_rel, st)
        md = _shift_ts(md_rel, st)
        mu = _shift_ts(mu_rel, st)

        payload = {
            "st": st,
            "dct": st,
            "pm": mm[::2],
            "pm-mp": _mean_period(mm[::2]),
            "mm": mm,
            "mm-mp": _mean_period(mm),
            "md": md,
            "md-mp": _mean_period(md),
            "mu": mu,
            "mu-mp": _mean_period(mu),
            "topLevel": self._build_top_level(st, user_agent=user_agent, referer=referer, sitekey=sitekey),
            "v": 1,
            "tc": {},
        }
        if imd_b64:
            payload["imd"] = imd_b64
        return payload

    def build_area_motion(
        self,
        points: list[tuple[int, int]],
        user_agent: str,
        referer: str = "",
        sitekey: str = "",
        imd_b64: str = "",
        canvas_offset: tuple[int, int] = (20, 120),
        now_ms: int | None = None,
        clicks_per_page: int | None = None,
    ) -> dict:
        mm_rel: list[list[int]] = []
        md_rel: list[list[int]] = []
        mu_rel: list[list[int]] = []

        cursor = (self._rng.randint(180, 280), self._rng.randint(500, 565))
        t = self._rng.randint(380, 720)

        for p_idx, (px, py) in enumerate(points):
            target = (canvas_offset[0] + px, canvas_offset[1] + py)
            seg, t = generate_human_trajectory(cursor, target, t, rng=self._rng, min_duration_ms=115, max_duration_ms=320)
            mm_rel.extend(seg)
            t_down = t + self._rng.randint(35, 90)
            t_up = t_down + self._rng.randint(50, 105)
            md_rel.append([target[0], target[1], t_down])
            mu_rel.append([target[0], target[1], t_up])
            cursor = target
            t = t_up + self._rng.randint(115, 260)

            # Click "Next" between sub-pages when tasklist spans 2+ images
            if clicks_per_page and clicks_per_page > 0 and (p_idx + 1) % clicks_per_page == 0 and (p_idx + 1) < len(points):
                next_btn = (self.VERIFY_BTN[0] + self._rng.randint(-15, 15), self.VERIFY_BTN[1] + self._rng.randint(-8, 8))
                n_seg, t = generate_human_trajectory(cursor, next_btn, t, rng=self._rng, min_duration_ms=140, max_duration_ms=320)
                mm_rel.extend(n_seg)
                nt_down = t + self._rng.randint(35, 90)
                nt_up = nt_down + self._rng.randint(55, 110)
                md_rel.append([next_btn[0], next_btn[1], nt_down])
                mu_rel.append([next_btn[0], next_btn[1], nt_up])
                cursor = next_btn
                t = nt_up + self._rng.randint(240, 390)

        btn = (self.VERIFY_BTN[0] + self._rng.randint(-15, 15), self.VERIFY_BTN[1] + self._rng.randint(-8, 8))
        seg, t = generate_human_trajectory(cursor, btn, t, rng=self._rng, min_duration_ms=150, max_duration_ms=360)
        mm_rel.extend(seg)
        t_down = t + self._rng.randint(40, 95)
        t_up = t_down + self._rng.randint(55, 115)
        md_rel.append([btn[0], btn[1], t_down])
        mu_rel.append([btn[0], btn[1], t_up])

        st = now_ms if now_ms is not None else (int(time.time() * 1000) - t_up - self._rng.randint(35, 85))
        mm = _shift_ts(mm_rel, st)
        md = _shift_ts(md_rel, st)
        mu = _shift_ts(mu_rel, st)

        payload = {
            "st": st,
            "dct": st,
            "pm": mm[::2],
            "pm-mp": _mean_period(mm[::2]),
            "mm": mm,
            "mm-mp": _mean_period(mm),
            "md": md,
            "md-mp": _mean_period(md),
            "mu": mu,
            "mu-mp": _mean_period(mu),
            "topLevel": self._build_top_level(st, user_agent=user_agent, referer=referer, sitekey=sitekey),
            "v": 1,
            "tc": {},
        }
        if imd_b64:
            payload["imd"] = imd_b64
        return payload

    def build_drag_motion(
        self,
        drags: list[tuple[int, int, int, int]],
        user_agent: str,
        referer: str = "",
        sitekey: str = "",
        imd_b64: str = "",
        canvas_offset: tuple[int, int] = (20, 120),
        now_ms: int | None = None,
    ) -> dict:
        mm_rel: list[list[int]] = []
        md_rel: list[list[int]] = []
        mu_rel: list[list[int]] = []

        cursor = (self._rng.randint(180, 260), self._rng.randint(460, 540))
        t = self._rng.randint(380, 720)

        for sx, sy, ex, ey in drags:
            start_pt = (canvas_offset[0] + sx, canvas_offset[1] + sy)
            end_pt = (canvas_offset[0] + ex, canvas_offset[1] + ey)
            seg1, t = generate_human_trajectory(cursor, start_pt, t, rng=self._rng, min_duration_ms=130, max_duration_ms=340)
            mm_rel.extend(seg1)
            t_down = t + self._rng.randint(35, 90)
            md_rel.append([start_pt[0], start_pt[1], t_down])
            seg2, t = generate_human_trajectory(start_pt, end_pt, t_down + 35, rng=self._rng, min_duration_ms=260, max_duration_ms=620)
            mm_rel.extend(seg2)
            t_up = t + self._rng.randint(45, 115)
            mu_rel.append([end_pt[0], end_pt[1], t_up])
            cursor = end_pt
            t = t_up + self._rng.randint(150, 320)

        btn = (self.VERIFY_BTN[0] + self._rng.randint(-15, 15), self.VERIFY_BTN[1] + self._rng.randint(-8, 8))
        seg3, t = generate_human_trajectory(cursor, btn, t, rng=self._rng, min_duration_ms=150, max_duration_ms=360)
        mm_rel.extend(seg3)
        t_down = t + self._rng.randint(40, 95)
        t_up = t_down + self._rng.randint(55, 115)
        md_rel.append([btn[0], btn[1], t_down])
        mu_rel.append([btn[0], btn[1], t_up])

        st = now_ms if now_ms is not None else (int(time.time() * 1000) - t_up - self._rng.randint(35, 85))
        mm = _shift_ts(mm_rel, st)
        md = _shift_ts(md_rel, st)
        mu = _shift_ts(mu_rel, st)

        payload = {
            "st": st,
            "dct": st,
            "pm": mm[::2],
            "pm-mp": _mean_period(mm[::2]),
            "mm": mm,
            "mm-mp": _mean_period(mm),
            "md": md,
            "md-mp": _mean_period(md),
            "mu": mu,
            "mu-mp": _mean_period(mu),
            "topLevel": self._build_top_level(st, user_agent=user_agent, referer=referer, sitekey=sitekey),
            "v": 1,
            "tc": {},
        }
        if imd_b64:
            payload["imd"] = imd_b64
        return payload
