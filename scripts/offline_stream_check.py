#!/usr/bin/env python3
"""Offline stream check: virtual Go2 driven by real DeepSeek API calls.

Replays recorded RGB/depth frames from a manual run on a *virtual* 20 Hz clock
and a virtual stream rate, integrates a unicycle robot from the commands the
engine issues, and calls the real multimodal API whenever ``should_infer``
fires. While the API is in flight the old trajectory keeps driving the robot
(latency compensation), so this checks the "low-frequency inference + continuous
motion" chain end-to-end without touching ROS or the dog.

Pure stdlib (the 16-bit PNG reader lives in offline_sample_check.py).

Usage:
  python scripts/offline_stream_check.py --run-dir ../offline_samples/run_20261214_1014 \
      --start 1281 --count 12 --model deepseek-flash --cycles 3 --seconds 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from offline_sample_check import forward_clearance, load_rows, read_png16_gray

from deepseeknav.api import ApiResult, DeepSeekAPI
from deepseeknav.engine import NavEngine, compute_tick
from deepseeknav.frames import Frame
from deepseeknav.geometry import TimedPose
from deepseeknav.settings import load_settings


class Clock:
    def __init__(self, start: float) -> None:
        self.now = float(start)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "..", "offline_samples", "run_20261214_1014"))
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "deepseeknav.yaml"))
    ap.add_argument("--start", type=int, default=1281)
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--instruction", default="走出办公室门口右转前进2m")
    ap.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"))
    ap.add_argument("--cycles", type=int, default=3, help="max real API calls in this run")
    ap.add_argument("--seconds", type=float, default=10.0, help="virtual simulation seconds")
    ap.add_argument("--fake-latency", type=float, default=0.8, help="simulated API latency when no key is available")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    settings = load_settings(args.config, {"model": args.model})
    run_dir = os.path.abspath(args.run_dir)
    rgb, depth, pairs = load_rows(run_dir)
    idxs = [args.start + k for k in range(args.count)
            if args.start + k in rgb and os.path.isfile(os.path.join(run_dir, rgb[args.start + k]["file"]))]
    if not idxs:
        print("[fail] no replayable frames")
        return 1
    dp = depth[int(pairs[str(idxs[0])])] if str(idxs[0]) in pairs else depth[idxs[0]]
    dw, dh = dp["w"], dp["h"]
    fx = 424.3775939941406 * dw / 848.0
    cx = 429.4023132324219 * dw / 848.0
    clearances = []
    jpegs = []
    for i in idxs:
        r = rgb[i]
        drow = depth[int(pairs.get(str(i), i))]
        pfile = os.path.join(run_dir, drow["file"])
        if os.path.isfile(pfile):
            w, h, rows = read_png16_gray(pfile)
            clearances.append(forward_clearance(rows, w, h, fx, cx,
                                                settings.depth_cone_deg,
                                                settings.robot_length_m * 0.5, settings.depth_valid_max_m))
        else:
            clearances.append(None)
        jpegs.append(__import__("base64").b64encode(open(os.path.join(run_dir, r["file"]), "rb").read()).decode("ascii"))

    key = os.environ.get("DEEPSEEK_API_KEY", "")
    clock = Clock(1000.0)
    if key and args.cycles > 0:
        api = DeepSeekAPI(settings.base_url, settings.model, key,
                          timeout_s=settings.api_timeout_s, max_tokens=settings.api_max_tokens,
                          retries=settings.api_retries,
                          disable_thinking=getattr(settings, "api_disable_thinking", True))
        real = True
    else:
        class _Fake:
            async def complete(self, messages, **kw):
                await asyncio.sleep(args.fake_latency)
                pts = [[0.12 * (i + 1), 0.0, 0.0] for i in range(10)]
                return ApiResult(ok=True, content=json.dumps({"waypoints": pts, "phase": "直行", "stop": False,
                                                               "target_visible": None, "done": False,
                                                               "confidence": 0.5, "note": "fake"}),
                                 latency_ms=args.fake_latency * 1000.0)
        api = _Fake()
        real = False

    engine = NavEngine(settings, api, clock=lambda: clock.now)
    engine.set_instruction(args.instruction)

    # virtual stream parameters: 15 Hz frames, 20 Hz ticks, ROS epoch base from recording
    epoch_ns = int(round(rgb[idxs[0]]["t_ros"] * 1e9)) - int(round(clock.now * 1e9))  # stamp_ns = epoch_ns + vnow_ns
    dt = 1.0 / settings.control_hz
    frame_every = 4  # 20 Hz ticks -> 15 Hz frames is 1.333 ticks; use every tick pattern below
    frame_next = 0.0  # virtual time next frame due (15 Hz)
    frame_ptr = 0
    pose_x, pose_y, pose_yaw = 0.0, 0.0, 0.0
    v_world_prev = (0.0, 0.0)
    tick_rows = []
    api_calls = []
    n_ticks = int(round(args.seconds / dt))
    k = 0
    inflight_spans = 0
    last_latency = 0.2
    # warm-up: feed 5 frames + odom before starting
    def feed_frame(vnow: float, ptr: int) -> int:
        stamp_ns = epoch_ns + int(round(vnow * 1e9))
        engine.ingest_frame(Frame(stamp_ns=stamp_ns, jpeg_b64=jpegs[ptr]))
        return (ptr + 1) % len(jpegs)

    def feed_all(vnow: float) -> None:
        # odom sample at current virtual time with the integrated pose; twist from last command
        stamp_ns = epoch_ns + int(round(vnow * 1e9))
        engine.ingest_odom(TimedPose(stamp_ns=stamp_ns, x=pose_x, y=pose_y, yaw=pose_yaw),
                           float(engine.odom_twist[0]), float(engine.odom_twist[1]))
        engine.note_depth()

    # initial fill: frames every 1/15s over last 5 slots before start
    for m in range(5):
        v0 = clock.now - (4 - m) * (1.0 / 15.0)
        stamp_ns = epoch_ns + int(round(v0 * 1e9))
        engine.ingest_frame(Frame(stamp_ns=stamp_ns, jpeg_b64=jpegs[m % len(jpegs)]))
        engine.ingest_odom(TimedPose(stamp_ns=stamp_ns, x=0.0, y=0.0, yaw=0.0), 0.0, 0.0)
    engine.note_depth()
    engine.rgb_age_at = (clock.now, epoch_ns + int(round(clock.now * 1e9)))
    engine.depth_age_at = (clock.now, 0)

    cycles_used = 0
    total_virtual_latency = 0.0

    while k < n_ticks:
        vnow = clock.now
        # depth clearance: cyclic recorded frame for this virtual time
        cl = clearances[frame_ptr % len(clearances)]

        # frame feed at 15 Hz
        if vnow >= frame_next:
            frame_ptr = feed_frame(vnow, frame_ptr)
            frame_next = vnow + 1.0 / 15.0
            engine.note_depth()

        # inference decision (only when not in flight; we call synchronously here)
        if cycles_used < args.cycles and engine.should_infer(vnow):
            t0 = time.monotonic()
            snap = asyncio.run(engine.infer_once())
            dl = time.monotonic() - t0
            cycles_used += 1
            total_virtual_latency += dl
            api_calls.append({
                "seq": engine.seq, "ok": snap is not None,
                "latency_s": round(dl, 2), "at_virtual": round(vnow - 1000.0, 2),
                "phase": snap.phase if snap else "", "stop": snap.stop if snap else None,
                "done": snap.done if snap else None, "clipped": snap.clipped if snap else None,
                "error": engine.last_error,
                "predicted_rows": [[round(p.x, 3), round(p.y, 3), round(p.yaw, 3)] for p in snap.points] if snap else [],
            })
            if snap is not None:
                # robot kept moving on the old trajectory while the API call was in
                # flight; frames keep arriving at 15 Hz (async in the real node)
                span_ticks = max(1, int(math.ceil(dl / dt)))
                for s in range(span_ticks):
                    clock.now += dt
                    v_inflight = clock.now
                    if v_inflight >= frame_next:
                        frame_ptr = feed_frame(v_inflight, frame_ptr)
                        frame_next = v_inflight + 1.0 / 15.0
                        engine.note_depth()
                    fcl = clearances[frame_ptr % len(clearances)]
                    feed_all(v_inflight)
                    r = compute_tick(engine, v_inflight, fcl, allow_motion=True)
                    tick_rows.append({"k": k, "t": round(v_inflight - 1000.0, 2), "v": round(r["v"], 3),
                                      "w": round(r["w"], 3), "reason": r["reason"],
                                      "remaining_m": round(r["remaining_m"], 2),
                                      "phase": r.get("phase", ""), "depth": r.get("depth_state", ""),
                                      "inflight": True})
                    pose_yaw += r["w"] * dt
                    pose_x += r["v"] * dt * math.cos(pose_yaw)
                    pose_y += r["v"] * dt * math.sin(pose_yaw)
                # the response arrived at clock.now: stamp received time so it is not stale
                if engine.trajectories.current is not None:
                    engine.trajectories.current.received_mono = clock.now
                inflight_spans += span_ticks
                k += span_ticks
            continue

        feed_all(vnow)
        r = compute_tick(engine, vnow, cl, allow_motion=True)
        tick_rows.append({"k": k, "t": round(vnow - 1000.0, 2), "v": round(r["v"], 3), "w": round(r["w"], 3),
                          "reason": r["reason"], "remaining_m": round(r["remaining_m"], 2),
                          "phase": r.get("phase", ""), "depth": r.get("depth_state", ""), "inflight": False})
        pose_yaw += r["w"] * dt
        pose_x += r["v"] * dt * math.cos(pose_yaw)
        pose_y += r["v"] * dt * math.sin(pose_yaw)
        clock.now += dt
        k += 1
    # summary
    reasons: dict[str, int] = {}
    for row in tick_rows:
        base = row["reason"].split("+")[0]
        reasons[base] = reasons.get(base, 0) + 1
    moving = [row for row in tick_rows if row["v"] > 0.0]
    stopped = [row["reason"] for row in tick_rows if row["v"] == 0.0]
    print("[stream] real_api=%s cycles=%d/%d ticks=%d virtual_s=%.1f" % (
        real, cycles_used, args.cycles, len(tick_rows), clock.now - 1000.0))
    print("[stream] api calls:")
    for c in api_calls:
        print("   %s" % json.dumps({k2: c[k2] for k2 in ("seq", "ok", "latency_s", "at_virtual", "phase", "stop", "done", "clipped", "error")}, ensure_ascii=False))
        print("      rows %s" % c["predicted_rows"][:10])
    print("[stream] reasons:", json.dumps(reasons, ensure_ascii=False))
    print("[stream] v range: min %.3f max %.3f, moving_ticks=%d/%d, stopped_samples=%s" % (
        min(r["v"] for r in tick_rows), max(r["v"] for r in tick_rows), len(moving), len(tick_rows),
        sorted(set(stopped))[:6]))
    print("[stream] odom endpoint: x=%.2f y=%.2f yaw=%.2f  (virtual robot integrated from commands)" % (pose_x, pose_y, pose_yaw))
    print("[stream] total virtual latency covered by old trajectory: %.1fs" % total_virtual_latency)
    print("[stream] trajectory phases seen:", sorted(set(r["phase"] for r in tick_rows if r["phase"])))
    print("[stream] depth states seen:", sorted(set(r["depth"] for r in tick_rows)))
    if args.json_out:
        json.dump({"settings_model": settings.model, "instruction": args.instruction, "cycles": cycles_used,
                   "api_calls": api_calls, "ticks": tick_rows, "reasons": reasons,
                   "endpoint": [pose_x, pose_y, pose_yaw]}, open(args.json_out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
