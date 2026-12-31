#!/usr/bin/env python3
"""Offline sample check for DeepSeekNav (pure stdlib, runs on the desktop).

Loads a recorded manual run (Adaptmodel ``run_20261214_1014``) segment that was
captured while the Go2 was actually moving, replays the real sensor stream
(RGB frames, paired depth frames, sport poses as odom) into ``NavEngine``,
calls the real multimodal API once, then:
  1. prints the parsed prediction and its timing;
  2. runs a virtual 20 Hz loop with ``allow_motion=True`` to see what the
     tracker / depth gate / accel ramp would command (virtual robot integrated
     with a unicycle model, no hardware, no ROS);
  3. runs the same loop in dry-run mode and checks every tick stays at 0.

Usage (desktop, no ROS):
  DEEPSEEK_API_KEY=... DEEPSEEK_BASE_URL=<your-endpoint> \
  python scripts/offline_sample_check.py \
     --run-dir ../offline_samples/run_20261214_1014 \
     --start 1281 --count 12 --instruction "走出办公室门口右转前进2m" \
     --model <your-model> --config ../config/deepseeknav.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from deepseeknav.api import DeepSeekAPI
from deepseeknav.engine import NavEngine, compute_tick
from deepseeknav.frames import Frame
from deepseeknav.geometry import TimedPose
from deepseeknav.settings import load_settings


# ---------------------------------------------------------------------------
# Minimal PNG reader for 16-bit gray (recorder depth frames: 16 bit, gray)
# ---------------------------------------------------------------------------
def read_png16_gray(path: str) -> tuple[int, int, list[list[int]]]:
    data = open(path, "rb").read()
    pos, idat, w = 8, [], 0
    h = bd = ct = 0
    while pos + 8 <= len(data):
        ln = int.from_bytes(data[pos:pos + 4], "big")
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        if typ == b"IHDR":
            w, h, bd, ct, _cm, _fl, _il = struct.unpack(">IIBBBBB", chunk)
        elif typ == b"IDAT":
            idat.append(chunk)
        pos += 12 + ln
    if bd != 16 or ct != 0:
        raise ValueError(f"unsupported png: bitdepth={bd} colortype={ct}")
    raw = zlib.decompress(b"".join(idat))
    bpp = 2
    stride = w * 2
    rows: list[list[int]] = []
    prev = bytearray(stride)
    i = 0
    for _y in range(h):
        ft = raw[i]
        i += 1
        line = bytearray(raw[i:i + stride])
        i += stride
        if ft == 1:
            for x in range(bpp, stride):
                line[x] = (line[x] + line[x - bpp]) & 0xFF
        elif ft == 2:
            for x in range(stride):
                line[x] = (line[x] + prev[x]) & 0xFF
        elif ft == 3:
            for x in range(stride):
                left = line[x - bpp] if x >= bpp else 0
                line[x] = (line[x] + ((left + prev[x]) >> 1)) & 0xFF
        elif ft == 4:
            for x in range(stride):
                a = line[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[x] = (line[x] + pr) & 0xFF
        rows.append([int.from_bytes(line[k:k + 2], "big") for k in range(0, stride, 2)])
        prev = line
    return w, h, rows


def forward_clearance(depth_rows: list[list[int]], w: int, h: int, fx: float, cx: float,
                      cone_deg: float, robot_half_len: float, valid_max_m: float) -> float | None:
    """Same logic as nav_node._forward_clearance, on a python list depth map (mm).
    valid_max_m is the valid-pixel upper bound (depth_valid_max_m, 5.0m)."""
    lo_col = max(0, int(cx - fx * math.tan(math.radians(cone_deg))))
    hi_col = min(w - 1, int(cx + fx * math.tan(math.radians(cone_deg))))
    r0, r1 = int(h * 0.35), int(h * 0.70)
    best = None
    for r in range(r0, r1):
        row = depth_rows[r]
        for c in range(lo_col, hi_col + 1):
            mm = row[c]
            if mm <= 50:
                continue
            d = mm / 1000.0
            if d > valid_max_m:
                continue
            if best is None or d < best:
                best = d
    if best is None:
        return None
    return best - robot_half_len


# ---------------------------------------------------------------------------
# Recording parsing
# ---------------------------------------------------------------------------
def load_rows(run_dir: str) -> tuple[dict[int, dict], dict[int, dict], dict[int, dict]]:
    rgb = {int(o["i"]): o for o in (json.loads(l) for l in open(os.path.join(run_dir, "rgb.jsonl")) if l.strip())}
    depth = {int(o["i"]): o for o in (json.loads(l) for l in open(os.path.join(run_dir, "depth.jsonl")) if l.strip())}
    pairs_path = os.path.join(run_dir, "depth_pairs.json")
    pairs = json.load(open(pairs_path)) if os.path.isfile(pairs_path) else {}
    return rgb, depth, pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "..", "offline_samples", "run_20261214_1014"))
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "deepseeknav.yaml"))
    ap.add_argument("--start", type=int, default=1281, help="first rgb frame index (i)")
    ap.add_argument("--count", type=int, default=12, help="number of rgb frames to replay")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--instruction", default="走出办公室门口右转前进2m")
    ap.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"))
    ap.add_argument("--ticks", type=int, default=160, help="virtual 20Hz ticks (160=8s)")
    ap.add_argument("--depth-fx", type=float, default=None, help="fx for the replay depth maps (they were resized 320x240)")
    ap.add_argument("--depth-cx", type=float, default=None)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    settings = load_settings(args.config, {"model": args.model})
    print(f"[cfg] api_mode={settings.api_mode} base={settings.base_url} model={settings.model} "
          f"v_max={settings.v_max} dt={settings.waypoint_dt_s} H={settings.horizon} "
          f"stale={settings.trajectory_stale_s} depth_cone={settings.depth_cone_deg}")

    run_dir = os.path.abspath(args.run_dir)
    rgb, depth, pairs = load_rows(run_dir)
    idxs = [args.start + k for k in range(args.count)
            if args.start + k in rgb and os.path.isfile(os.path.join(run_dir, rgb[args.start + k]["file"]))]
    if not idxs:
        print("[fail] no replayable rgb frames in the requested range")
        return 1
    print(f"[data] run={run_dir} frames={len(idxs)} first={idxs[0]} last={idxs[-1]} (missing files skipped)")

    # replay depth intrinsics: recorded depth is 320x240 downscaled from 848x480 raw depth
    dp = depth[int(pairs[str(idxs[0])])] if str(idxs[0]) in pairs else depth[idxs[0]]
    dw, dh = dp["w"], dp["h"]
    fx = args.depth_fx if args.depth_fx else 424.3775939941406 * dw / 848.0
    cx = args.depth_cx if args.depth_cx else 429.4023132324219 * dw / 848.0
    print(f"[depth] replay size {dw}x{dh} fx={fx:.2f} cx={cx:.2f}")

    # build engine
    engine = NavEngine(settings, api=None)
    engine.set_instruction(args.instruction)

    poses = []          # TimedPose from sport state (px/py/yaw_deg)
    for i in idxs:
        r = rgb[i]
        sp = r.get("sport")
        if isinstance(sp, str):
            sp = json.loads(sp)
        if not sp:
            continue
        poses.append(TimedPose(
            stamp_ns=int(round(sp["t"] * 1e9)),
            x=float(sp["px"]), y=float(sp["py"]),
            yaw=math.radians(float(sp["yaw_deg"])),
        ))
    # odom history must contain poses near each frame stamp; push all then frames
    for p in poses:
        engine.ingest_odom(p, 0.0, 0.0)
    for i in idxs:
        r = rgb[i]
        stamp_ns = int(round(r["t_ros"] * 1e9))
        b64 = __import__("base64").b64encode(open(os.path.join(run_dir, r["file"]), "rb").read()).decode("ascii")
        engine.ingest_frame(Frame(stamp_ns=stamp_ns, jpeg_b64=b64))

    # depth: clearance per replayed frame, stamped to the frame it belongs to
    clearances: dict[int, float | None] = {}
    for i in idxs:
        dkey = int(pairs.get(str(i), i))
        drow = depth[dkey]
        pfile = os.path.join(run_dir, drow["file"])
        if not os.path.isfile(pfile):
            clearances[int(round(rgb[i]["t_ros"] * 1e9))] = None
            continue
        w, h, rows = read_png16_gray(pfile)
        clearances[int(round(rgb[i]["t_ros"] * 1e9))] = forward_clearance(
            rows, w, h, fx, cx, settings.depth_cone_deg, settings.robot_length_m * 0.5, settings.depth_valid_max_m)

    latest_stamp = int(round(rgb[idxs[-1]]["t_ros"] * 1e9))
    engine.note_depth()

    # real API call
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        print("[warn] DEEPSEEK_API_KEY unset -> using FakeAPI straight-line prediction (no real call)")
        class _Fake:
            async def complete(self, messages, **kw):
                from deepseeknav.api import ApiResult
                pts = [[0.12 * (i + 1), 0.0, 0.0] for i in range(10)]
                return ApiResult(ok=True, content=json.dumps({"waypoints": pts, "phase": "直行", "stop": False,
                                                               "target_visible": None, "done": False,
                                                               "confidence": 0.5, "note": "fake"}), latency_ms=0.0)
        engine.api = _Fake()
    else:
        engine.api = DeepSeekAPI(settings.base_url, settings.model, key,
                                 timeout_s=settings.api_timeout_s,
                                 max_tokens=settings.api_max_tokens,
                                 disable_thinking=getattr(settings, "api_disable_thinking", True),
                                 retries=settings.api_retries)

    req = engine.build_request()
    if req is None:
        print("[fail] build_request returned None:", engine.last_error)
        return 2
    msgs, cap_stamp, pose_stamp = req
    print(f"[request] messages={len(msgs)} images={len(msgs[1]['content']) - 1} capture_stamp={cap_stamp} "
          f"pose_stamp={pose_stamp} text_len={len(msgs[1]['content'][-1]['text'])}")
    print(f"[request] rel_poses lines:\n{msgs[1]['content'][-1]['text'].split('历史相对位姿变化')[1][:400]}")

    snap = asyncio.run(engine.infer_once())
    print(f"[infer] result={engine.last_infer_result} error={engine.last_error!r} "
          f"latency_ms={engine.last_latency_ms:.1f} seq={engine.seq}")
    if snap is None:
        return 3
    print(f"[pred] phase={snap.phase!r} stop={snap.stop} done={snap.done} visible={snap.target_visible} "
          f"conf={snap.confidence} clipped={snap.clipped} note={snap.note!r}")
    print("[pred] waypoints (body frame, cumulative):")
    for k, p in enumerate(snap.points[:10]):
        print(f"   row{k}: t_rel={(p.t_s - cap_stamp / 1e9):.2f}s  ({p.x:+.3f},{p.y:+.3f},{p.yaw:+.3f})")

    # ---- virtual loop ------------------------------------------------------
    pose = TimedPose(stamp_ns=cap_stamp, x=engine.odom_pose.x, y=engine.odom_pose.y, yaw=engine.odom_pose.yaw) \
        if engine.odom_pose is not None else None
    # start from capture pose (interpolated odom at capture stamp)
    m = engine.odom.at(cap_stamp, settings.odom_match_max_gap_s)
    if m:
        pose = m[0]
    t0 = pose.stamp_ns / 1e9
    sim_stamp = int(cap_stamp)
    dt = 1.0 / settings.control_hz
    ticks = []
    for k in range(args.ticks):
        # time advance
        sim_stamp = cap_stamp + int(k * dt * 1e9)
        pose = TimedPose(stamp_ns=sim_stamp, x=pose.x, y=pose.y, yaw=pose.yaw)
        engine.odom_pose = pose
        engine.odom_age_at = (1000.0 + k * dt, pose.stamp_ns)
        # clearance from the recorded frame nearest this virtual time
        keys = sorted(clearances)
        near = min(keys, key=lambda s: abs(s - sim_stamp))
        cl = clearances.get(near)
        r = compute_tick(engine, 1000.0 + k * dt, cl, allow_motion=True)
        ticks.append({"k": k, "v": r["v"], "w": r["w"], "reason": r["reason"], "phase": r["phase"],
                      "remaining_m": r["remaining_m"], "depth": r["depth_state"]})
        # integrate virtual robot: v is forward in body, w yaw rate CCW
        pose = TimedPose(stamp_ns=sim_stamp, x=pose.x + r["v"] * dt * math.cos(pose.yaw),
                         y=pose.y + r["v"] * dt * math.sin(pose.yaw),
                         yaw=pose.yaw + r["w"] * dt)

    # summary of the virtual loop
    print("[vloop] ticks=%d start=(%.3f,%.3f) max_v=%.3f max_w=%.3f end=(%.2f,%.2f,%.2f)" % (
        len(ticks), ticks[0]["v"], ticks[0]["w"],
        max(t["v"] for t in ticks), max(abs(t["w"]) for t in ticks),
        pose.x, pose.y, pose.yaw))
    reasons = {}
    for t in ticks:
        reasons[t["reason"].split("+")[0]] = reasons.get(t["reason"].split("+")[0], 0) + 1
    print("[vloop] reason counts:", reasons)
    sample = ticks[:: max(1, len(ticks) // 10)]
    for t in sample:
        print(f"   k={t['k']:3d} t={t['k']*dt:.2f}s v={t['v']:.3f} w={t['w']:+.3f} rem={t['remaining_m']:.2f} "
              f"depth={t['depth']} reason={t['reason']}")

    # depth gate from recorded frames
    print("[depth] replays clearance (m, minus robot half length):")
    for i in idxs:
        st = int(round(rgb[i]["t_ros"] * 1e9))
        print(f"   frame i={i} stamp={st} clearance={clearances.get(st)}")

    # dry-run check
    engine.odom_age_at = (2000.0, sim_stamp)
    engine.odom_pose = TimedPose(stamp_ns=sim_stamp, x=pose.x, y=pose.y, yaw=pose.yaw)
    dr = compute_tick(engine, 2000.0, clearances.get(keys[-1]), allow_motion=False)
    print("[dry-run] v=%s w=%s dry_run=%s reason=%s" % (dr["v"], dr["w"], dr["dry_run"], dr["reason"]))
    ok_dry = dr["v"] == 0.0 and dr["w"] == 0.0 and dr["dry_run"] is True

    # basic sanity assertions for the report
    vw = [t["v"] for t in ticks]
    cruise = [v for v in vw if v > 0]
    print(f"[check] dry_run_zero={ok_dry} any_cruise={bool(cruise)} cruise_max={max(cruise) if cruise else 0.0:.3f}")
    out = {"settings_model": settings.model, "instruction": args.instruction,
           "capture_stamp": cap_stamp, "latency_ms": engine.last_latency_ms,
           "prediction": {"phase": snap.phase, "stop": snap.stop, "done": snap.done,
                          "visible": snap.target_visible, "confidence": snap.confidence,
                          "clipped": snap.clipped, "note": snap.note},
           "waypoints": [[p.x, p.y, p.yaw] for p in snap.points],
           "vloop": ticks, "dry_run": dr, "clearances": {str(k): v for k, v in clearances.items()}}
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
