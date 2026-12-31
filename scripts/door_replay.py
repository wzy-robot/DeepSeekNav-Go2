#!/usr/bin/env python3
"""Historical-data offline replay for trial_0943 (and trial_1510 supplement).

Honest data availability (what is actually saved locally):
  trial_0943/runs:  events, odom, status(1 Hz; model reply + lidar sector stats
                    + depth stats), cmd, safe, video.mp4, 5 RGB stills.
                    NO raw lidar point cloud, NO depth .npy, NO full RGB frames.
  trial_1510 archive: odom, status(1 Hz), events, 260 real aligned-depth .npy
                    frames (1280x720, mm), 962 RGB jpgs, video.
                    NO raw lidar point cloud either.

Therefore:
  * trial_0943 door-frame geometry replay is NOT possible (data insufficient).
    We replay the odom timeline, DoorPassageEvidence on the recorded 1 Hz lidar
    sector metrics, the model reply timeline, and quantify the episode-reset
    (instruction republish) bug; the new logic's final PASS time cannot be
    determined from saved data and we do NOT fake a door frame.
  * trial_1510 has real depth frames: the experimental depth-only door detector
    is run on every saved depth frame (real sensor data).  Results are reported
    as-is (sporadic detections; not a stable multi-frame lock).

Run:  python scripts/door_replay.py [--out reports]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from deepseeknav.door import detect_doors_from_depth
from deepseeknav.door_state import DoorPassageEvidence
from deepseeknav.geometry import TimedPose, pose_at_stamp
from deepseeknav.settings import Settings

RUNS = os.path.join(ROOT, "runs")
T1510 = os.path.join(RUNS, "_trial_1510_full", "trial_1510")
T0943 = os.path.join(RUNS, "trial_0943")


def _load_jsonl(path):
    out = []
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def _stamp_of_status(rec):
    try:
        return json.loads(rec["data"])
    except Exception:  # noqa: BLE001
        return {}


def _odom_summary(odom, t0):
    pts = []
    if not odom:
        return {"n": 0, "path_m": 0.0, "net_m": 0.0}
    path = 0.0
    prev = None
    for r in odom:
        p = (float(r["x"]), float(r["y"]))
        if prev is not None:
            path += math.hypot(p[0] - prev[0], p[1] - prev[1])
        prev = p
        pts.append(p)
    net = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
    return {
        "n": len(odom),
        "path_m": round(path, 2),
        "net_m": round(net, 2),
        "start": [round(pts[0][0], 2), round(pts[0][1], 2)],
        "end": [round(pts[-1][0], 2), round(pts[-1][1], 2)],
        "duration_s": round(float(odom[-1]["wall"]) - float(odom[0]["wall"]), 1),
    }



def count_model_replies(status_rows, t0: float):
    """Count DISTINCT DeepSeek replies from 1 Hz status snapshots.

    The node publishes the LAST trajectory snapshot under ``payload["model"]``
    on every 1 Hz status tick, so one API reply is repeated in many rows.
    A new reply is detected only when the (episode, seq) pair changes; rows
    with the same pair are counted as repeated snapshots of the same reply.
    Returns (replies, rows_with_model_key).
    """
    replies = []
    raw_rows = 0
    last_ident = None
    cur = None
    for r in status_rows:
        d = _stamp_of_status(r)
        if "model" not in d:
            continue
        raw_rows += 1
        m = d.get("model") or {}
        seq = d.get("seq")
        ident = (d.get("episode"), seq) if seq is not None else (
            d.get("episode"), d.get("subtask_index"), m.get("phase"), m.get("note"))
        t = round(float(r["wall"]) - t0, 1)
        if ident != last_ident:
            cur = {
                "t": t,                  # first status tick that shows this reply
                "last_seen_t": t,
                "seen_ticks": 1,
                "episode": d.get("episode"),
                "seq": seq,
                "subtask": d.get("instruction", ""),
                "subtask_index": d.get("subtask_index"),
                "done": bool(m.get("done")),
                "phase": m.get("phase", ""),
                "note": m.get("note", ""),
                "stop": bool(m.get("stop")),
                "latency_ms": d.get("latency_ms"),
                "reason": d.get("reason"),
            }
            replies.append(cur)
            last_ident = ident
        else:
            cur["last_seen_t"] = t
            cur["seen_ticks"] += 1
    return replies, raw_rows


def replay_0943(settings: Settings) -> dict:
    st = _load_jsonl(os.path.join(T0943, "status.jsonl"))
    ev = _load_jsonl(os.path.join(T0943, "events.jsonl"))
    odom = _load_jsonl(os.path.join(T0943, "odom.jsonl"))
    cmd = _load_jsonl(os.path.join(T0943, "cmd.jsonl"))
    if not st:
        return {"run": "trial_0943", "error": "status.jsonl missing"}
    t0 = float(st[0]["wall"])
    episode_series = []
    evidence = DoorPassageEvidence(settings)
    ev_samples = []
    corridors = 0
    n_s = 0
    last_done = None
    for r in st:
        d = _stamp_of_status(r)
        t = float(r["wall"]) - t0
        episode_series.append([round(t, 1), d.get("episode")])
        sc = d.get("scene") or {}
        lid = (d.get("lidar") or {}).get("metrics")
        dep = d.get("depth_open")
        if sc.get("corridor"):
            corridors += 1
        n_s += 1
        if isinstance(lid, dict):
            fl = evidence.observe(t, lid, dep)
            if n_s % 5 == 0:
                ev_samples.append({"t": round(t, 1), **{k: fl[k] for k in (
                    "available", "left_space_released", "right_space_released",
                    "side_narrowing_detected", "side_expansion_detected",
                    "corridor_detected")}})
    model_replies, model_rows_with_key = count_model_replies(st, t0)
    episodes = [e for _t, e in episode_series if e is not None]
    ep_changes = []
    prev = None
    for t, e in episode_series:
        if e != prev:
            ep_changes.append([t, e])
            prev = e
    completes = [e for e in ev if e.get("kind") == "subtask_completed"]
    run_end = next((e for e in ev if e.get("kind") == "run_end"), {})
    # door-relevant motion intervals from cmd
    moving = [c for c in cmd if abs(float(c.get("v", 0.0))) > 1e-6 or abs(float(c.get("w", 0.0))) > 1e-6]
    last_model = model_replies[-1] if model_replies else None
    done_count = sum(1 for m in model_replies if m["done"])
    out = {
        "run": "trial_0943",
        "data_availability": {
            "odom": os.path.isfile(os.path.join(T0943, "odom.jsonl")),
            "status_jsonl_with_lidar_sector_stats": True,
            "raw_lidar_point_cloud": False,
            "raw_depth_npy": False,
            "rgb_frames_full": False,
            "video_mp4": os.path.isfile(os.path.join(T0943, "video.mp4")),
            "note": "no raw lidar cloud / depth images saved locally -> door-frame geometry "
                    "detection cannot be replayed on trial_0943; only odom/status/model/evidence replay",
        },
        "odom": _odom_summary(odom, t0),
        "original_algorithm": {
            "final_subtask_index": run_end.get("subtask_index"),
            "final_subtask": run_end.get("subtask"),
            "end": run_end.get("end"),
            "seconds": run_end.get("seconds"),
            "episode_max": max(episodes) if episodes else None,
            "episode_distinct": len(set(episodes)),
            "episode_reset_count": max(0, len(ep_changes) - 1),
            "episode_change_times_first10": ep_changes[:10],
            "instruction_republish_bug": True,
            "find_completed_events": [
                {"t": round(float(e["wall"]) - t0, 1), "subtask": e.get("subtask"),
                 "evidence": e.get("evidence"), "displacement_m": e.get("displacement_m")}
                for e in completes
            ],
            "model_reply_count": len(model_replies),
            "model_status_rows_with_model_key": model_rows_with_key,
            "model_reply_count_note": (
                "DISTINCT API replies, deduplicated by (episode, seq). Each reply "
                "is repeated in the 1 Hz status.jsonl rows (payload['model'] is the "
                "last trajectory snapshot), so the raw row count "
                f"({model_rows_with_key}) is NOT the number of inferences."),
            "model_replies_timeline": model_replies,
            "model_done_true_count": done_count,
            "last_model_reply": last_model,
            "corridor_true_status_ticks": corridors,
            "status_ticks": n_s,
            "moving_cmd_ticks": len(moving),
        },
        "new_algorithm_replay": {
            "episode_resets_with_idempotency": 0,
            "evidence_replay": {
                "available": evidence.available,
                "samples_every_5s": ev_samples,
                "summary": evidence.flags(float(st[-1]["wall"]) - t0),
            },
            "door_geometry_detection": "not_available_in_saved_data",
            "local_pass_time": None,
            "note": "with no raw lidar/depth the new state machine cannot lock a real door "
                    "frame on this run; it stays in SEARCH/HOLD and never emits PASSED "
                    "(no false completion). The old algorithm instead stayed stuck at "
                    "subtask_index=1 while the model kept reporting done=false.",
        },
    }
    return out


def _depth_time(path):
    m = re.search(r"t([0-9.]+)\.npy", os.path.basename(path))
    return float(m.group(1)) if m else None


def _rgb_time(path):
    m = re.search(r"t([0-9.]+)\.jpg", os.path.basename(path))
    return float(m.group(1)) if m else None


def replay_1510(settings: Settings) -> dict:
    base = T1510 if os.path.isdir(T1510) else None
    if base is None:
        return {"run": "trial_1510", "error": "archive not extracted"}
    st = _load_jsonl(os.path.join(base, "status.jsonl"))
    ev = _load_jsonl(os.path.join(base, "events.jsonl"))
    odom = _load_jsonl(os.path.join(base, "odom.jsonl"))
    if not st:
        return {"run": "trial_1510", "error": "status.jsonl missing"}
    t0 = float(st[0]["wall"])
    hist = [TimedPose(int(float(r["stamp"]) * 1e9), float(r["x"]), float(r["y"]), float(r["yaw"]))
            for r in odom]
    dfs = sorted(glob.glob(os.path.join(base, "depth", "*.npy")))
    # fx estimated from the recorded depth_open.front_cols (|az| <= 20 deg):
    # front_cols = 2 * tan(20 deg) * fx  -> fx ~= 912 for 1280 px width
    front_cols = None
    for r in st:
        d = _stamp_of_status(r)
        dep = d.get("depth_open") or {}
        fc = dep.get("front_cols")
        if fc:
            front_cols = fc
            break
    fx = float(front_cols) / (2.0 * math.tan(math.radians(20.0))) if front_cols else 0.5 * 1280 / math.tan(math.radians(34.5))
    cx = 640.0
    depth_obs = []
    depth_stats = []
    try:
        import numpy as np
    except Exception:  # pragma: no cover
        np = None
    if np is not None:
        for f in dfs:
            ts = _depth_time(f)
            if ts is None:
                continue
            rel = ts - t0
            if rel < 0 or rel > 130:
                continue
            depth = np.load(f)
            if depth.dtype == np.uint16:
                depth = depth.astype(np.float32) * 0.001
            matched = pose_at_stamp(hist, int(ts * 1e9), 0.6)
            pose = matched[0] if matched else None
            if pose is None:
                continue
            obs = detect_doors_from_depth(depth, pose, settings, fx=fx, cx=cx, stamp_s=ts)
            band = depth[int(depth.shape[0] * 0.3):int(depth.shape[0] * 0.72)]
            valid = band[np.isfinite(band) & (band > 0.08) & (band < settings.door_depth_max_range_m * 2.0)]
            med = float(np.median(valid)) if valid.size else None
            depth_stats.append({"t": round(rel, 1), "pose": [round(pose.x, 2), round(pose.y, 2), round(pose.yaw, 2)],
                                "depth_median_m": None if med is None else round(med, 2),
                                "n_obs": len(obs)})
            for o in obs:
                depth_obs.append({"t": round(rel, 1), "free_width_m": round(o.free_width_m, 2),
                                  "center_odom": [round(o.center()[0], 2), round(o.center()[1], 2)],
                                  "left_post": [round(o.left_post_odom[0], 2), round(o.left_post_odom[1], 2)],
                                  "right_post": [round(o.right_post_odom[0], 2), round(o.right_post_odom[1], 2)]})
    # evidence replay on 1 Hz lidar metrics
    evidence = DoorPassageEvidence(settings)
    ev_samples = []
    for i, r in enumerate(st):
        d = _stamp_of_status(r)
        t = float(r["wall"]) - t0
        lid = (d.get("lidar") or {}).get("metrics")
        dep = d.get("depth_open")
        if isinstance(lid, dict):
            fl = evidence.observe(t, lid, dep)
            if i % 10 == 0:
                ev_samples.append({"t": round(t, 1), "front_p50": lid.get("front_p50"),
                                   "left_p50": lid.get("left_p50"), "right_p50": lid.get("right_p50"),
                                   "corridor": fl["corridor_detected"],
                                   "left_released": fl["left_space_released"],
                                   "right_released": fl["right_space_released"]})
    model_replies, model_rows_with_key = count_model_replies(st, t0)
    completes = [e for e in ev if e.get("kind") == "subtask_completed"]
    exit_complete = next((e for e in completes if "出" in (e.get("subtask") or "")), None)
    # manual visual annotation from RGB contact sheets (66-94 s):
    # approaching glass double door 66-72 s, passing door frame ~74-80 s,
    # corridor glass wall visible from ~84 s.
    visual_annotation = {
        "source": "manual visual annotation of RGB frames (runs/_trial_1510_full/trial_1510/rgb)",
        "approach_door_s": [66.0, 72.0],
        "cross_door_frame_s": [74.0, 80.0],
        "in_corridor_s": [84.0, 130.0],
        "confidence": "coarse (+-3 s), based on frame inspection, NOT a sensor detection",
    }
    return {
        "run": "trial_1510",
        "data_availability": {
            "odom": True,
            "depth_npy_frames": len(dfs),
            "rgb_frames": len(glob.glob(os.path.join(base, "rgb", "*.jpg"))),
            "raw_lidar_point_cloud": False,
            "status_lidar_sector_stats_1hz": True,
            "note": "real depth frames available -> experimental depth-only detector replay; "
                    "raw lidar cloud unavailable -> lidar geometry door detection NOT replayed",
        },
        "intrinsics_assumption": {"fx": round(fx, 1), "cx": cx, "front_cols_from_status": front_cols,
                                  "source": "derived from recorded depth_open.front_cols (|az|<=20deg)"},
        "odom": _odom_summary(odom, t0),
        "visual_annotation": visual_annotation,
        "original_algorithm": {
            "exit_subtask_completed_at_s": (round(float(exit_complete["wall"]) - t0, 1) if exit_complete else None),
            "exit_completion_evidence": exit_complete.get("evidence") if exit_complete else None,
            "exit_completion_displacement_m": exit_complete.get("displacement_m") if exit_complete else None,
            "visual_cross_window_s": visual_annotation["cross_door_frame_s"],
            "completion_lag_vs_visual_cross_s": (
                round(float(exit_complete["wall"]) - t0 - 77.0, 1) if exit_complete else None),
            "model_replies": len(model_replies),
            "model_replies_distinct": len(model_replies),
            "model_status_rows_with_model_key": model_rows_with_key,
            "model_replies_note": "distinct API replies by (episode, seq); repeated 1 Hz status rows deduplicated",
            "model_reply_timeline_first_seen_t": [m["t"] for m in model_replies],
            "model_done_true_count": sum(1 for m in model_replies if m["done"]),
            "first_model_done_true": next((m for m in model_replies if m["done"]), None),
            "episode_max": max((_stamp_of_status(r).get("episode", 0) for r in st), default=None),
        },
        "new_algorithm_replay": {
            "depth_only_detector": {
                "frames_processed": len(depth_stats),
                "frames_with_observation": sum(1 for x in depth_stats if x["n_obs"] > 0),
                "observations": depth_obs,
                "verdict": "sporadic / not stable: depth-only detector is experimental and not "
                           "reliable enough (glass doors, far returns) to lock a 3-frame track; "
                           "it is a fallback channel, the primary detector is 3D lidar",
            },
            "evidence_replay": {"samples_every_10s": ev_samples,
                                "summary": evidence.flags(float(st[-1]["wall"]) - t0)},
            "lidar_geometry_detection": "not_available_in_saved_data",
            "local_pass_time": None,
            "note": "only partial verification possible: real odom + real depth replay; "
                    "no raw lidar cloud saved locally so true multi-sensor door framing cannot "
                    "be validated on this historical run.",
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "deepseeknav.yaml"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    settings = Settings(door_enabled=True)   # defaults tuned for offline replay
    # keep door log path empty for replay
    from dataclasses import replace
    settings = replace(settings, door_log_path="")
    r943 = replay_0943(settings)
    r1510 = replay_1510(settings)
    p943 = os.path.join(args.out, "door_replay_0943.json")
    p1510 = os.path.join(args.out, "door_replay_1510.json")
    with open(p943, "w", encoding="utf-8") as fh:
        json.dump(r943, fh, ensure_ascii=False, indent=2)
    with open(p1510, "w", encoding="utf-8") as fh:
        json.dump(r1510, fh, ensure_ascii=False, indent=2)
    print("== trial_0943 ==")
    oa = r943.get("original_algorithm", {})
    print("  final subtask:", oa.get("final_subtask"), "idx", oa.get("final_subtask_index"),
          "episode max", oa.get("episode_max"), "resets", oa.get("episode_reset_count"),
          "model done=True", oa.get("model_done_true_count"), "/", oa.get("model_reply_count"))
    print("  odom:", r943.get("odom"))
    print("  new: geometry replay:", r943["new_algorithm_replay"]["door_geometry_detection"],
          "local_pass_time", r943["new_algorithm_replay"]["local_pass_time"])
    print("== trial_1510 ==")
    oa = r1510.get("original_algorithm", {})
    print("  exit completed at", oa.get("exit_subtask_completed_at_s"), "s; visual cross window",
          oa.get("visual_cross_window_s"), "lag", oa.get("completion_lag_vs_visual_cross_s"), "s")
    dr = r1510["new_algorithm_replay"]["depth_only_detector"]
    print("  depth detector frames processed", dr["frames_processed"], "with obs", dr["frames_with_observation"])
    print("saved:", p943, p1510)


if __name__ == "__main__":
    main()
