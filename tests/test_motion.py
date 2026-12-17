from solver.protocol.motion import MotionSynthesizer, generate_human_trajectory


def test_trajectory_monotonic_and_reaches_target():
    pts, end_ts = generate_human_trajectory((10, 20), (310, 240), start_ts_ms=1_700_000_000_000)
    assert len(pts) >= 8
    timestamps = [p[2] for p in pts]
    assert timestamps == sorted(timestamps)
    assert len(set(timestamps)) == len(timestamps)
    assert abs(pts[-1][0] - 310) <= 3
    assert abs(pts[-1][1] - 240) <= 3
    assert end_ts == pts[-1][2]


def test_checkbox_and_challenge_motion_payloads():
    ms = MotionSynthesizer(seed=42)
    ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/146.0.0.0 Safari/537.36"

    cb = ms.build_checkbox_motion(user_agent=ua, referer="https://example.com")
    assert "topLevel" in cb
    assert cb["v"] == 1
    assert len(cb["md"]) == 1 and len(cb["mu"]) == 1
    assert cb["mu"][0][2] > cb["md"][0][2]

    bm = ms.build_binary_motion([0, 4, 8], user_agent=ua)
    assert len(bm["md"]) == 4  # 3 tiles + verify button
    assert len(bm["mu"]) == 4
    assert bm["mm-mp"] > 0

    am = ms.build_area_motion([(120, 95)], user_agent=ua)
    assert len(am["md"]) == 2  # 1 point + verify button

    dm = ms.build_drag_motion([(50, 260, 210, 140)], user_agent=ua)
    assert len(dm["md"]) == 2 and len(dm["mu"]) == 2

    # Past-anchored timestamp check (no future events beyond wall clock)
    import time

    now_wall = int(time.time() * 1000)
    assert bm["mu"][-1][2] <= now_wall + 5

    # Also verify sparse binary motion (0-1 selections) adds visual scan hovers so mm stays realistic
    bm_sparse = ms.build_binary_motion([4], user_agent=ua)
    assert len(bm_sparse["md"]) == 2 and len(bm_sparse["mm"]) >= 30

    # Multi-page area_select (2 pages x 4 points = 4 clicks + Next + 4 clicks + Verify = 10 clicks)
    pts_2p = [(60 + i * 20, 80 + (i % 3) * 30) for i in range(8)]
    am_2p = ms.build_area_motion(pts_2p, user_agent=ua, clicks_per_page=4)
    assert len(am_2p["md"]) == 10 and len(am_2p["mu"]) == 10
