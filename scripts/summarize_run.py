#!/usr/bin/env python3
"""Compact timeline summary of a recorded DeepSeekNav run (status/odom/cmd/safe).

Usage: python3 scripts/summarize_run.py runs/trial_XXXX
Pure read-only analysis; no ROS needed.
"""
import json
import math
import os
import sys


def _load(path):
    out = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _status_rows(path):
    rows = []
    for o in _load(path):
        d = o.get("data")
        d = json.loads(d) if isinstance(d, str) else (d or {})
        d["wall"] = o.get("wall", d.get("t", 0.0))
        rows.append(d)
    return rows


def _pose_nearest(odom, t):
    if not odom:
        return None
    return min(odom, key=lambda r: abs(r["stamp"] - t))


def main(out_dir: str):
    status = _status_rows(os.path.join(out_dir, "status.jsonl"))
    odom = _load(os.path.join(out_dir, "odom.jsonl"))
    if not status:
        print("no status rows")
        return 1
    t0 = status[0]["t"]
    print(f"rows={len(status)} span={status[-1]['t'] - t0:.1f}s")

    # ---- batches (one per seq) ----
    seen = {}
    for r in status:
        s = r.get("seq")
        if s and r.get("model") and s not in seen:
            seen[s] = r
    print("\n== batches ==")
    print("seq  arr_t  lat_s cap_t | cap_yaw arr_yaw | row0               row_last            | obs_bear re | phase/note")
    for s in sorted(seen):
        r = seen[s]
        lat = r.get("latency_ms", 0.0) / 1000.0
        arr = r["wall"]
        cap = arr - lat
        pc = _pose_nearest(odom, cap)
        pa = _pose_nearest(odom, arr)
        yc = math.degrees(pc["yaw"]) if pc else 0.0
        ya = math.degrees(pa["yaw"]) if pa else 0.0
        b = r.get("batch") or {}
        m = r.get("model") or {}
        re = b.get("reanchored")
        print(f"{s:3d} {arr - t0:6.1f} {lat:4.1f}  {cap - t0:6.1f} | {yc:+6.0f} {ya:+6.0f} | "
              f"{str(b.get('row0')):18} {str(b.get('row_last')):22} | {r.get('bearing_deg'):+6.1f} {re} | "
              f"{r.get('phase')} :: {m.get('note', '')}")

    # ---- per-batch motion summary: v/w/bearing over the seq lifetime ----
    print("\n== seq motion ==")
    by_seq = {}
    for r in status:
        s = r.get("seq")
        if s:
            by_seq.setdefault(s, []).append(r)
    for s in sorted(by_seq):
        rs = by_seq[s]
        if not rs:
            continue
        vmax = max(r.get("v", 0.0) for r in rs)
        wmax = max(r.get("w", 0.0) for r in rs)
        wmin = min(r.get("w", 0.0) for r in rs)
        bear_min = min(r.get("bearing_deg", 0.0) for r in rs)
        bear_max = max(r.get("bearing_deg", 0.0) for r in rs)
        reasons = sorted({r.get("reason", "") for r in rs})
        t_lo = rs[0]["t"] - t0
        t_hi = rs[-1]["t"] - t0
        print(f"seq={s:3d} t={t_lo:6.1f}-{t_hi:6.1f} vmax={vmax:.2f} w=[{wmin:+.2f},{wmax:+.2f}] "
              f"bear=[{bear_min:+.1f},{bear_max:+.1f}] reasons={reasons}")

    # ---- subtask transitions ----
    print("\n== subtask handoffs ==")
    last_sub = None
    for r in status:
        si = r.get("subtask_index")
        if si != last_sub:
            last_sub = si
            p = _pose_nearest(odom, r["wall"])
            print(f"t={r['t'] - t0:6.1f} -> subtask_index={si} [{r.get('subtask')}] "
                  f"elapsed_m={r.get('subtask_elapsed_m')} pose=({p['x']:.2f},{p['y']:.2f},{math.degrees(p['yaw']):+.0f})"
                  if p else f"t={r['t'] - t0:6.1f} -> subtask_index={si} [{r.get('subtask')}]")
    lc = [r for r in status if r.get("last_completion")]
    if lc:
        print("last_completion:", json.dumps(lc[-1]["last_completion"], ensure_ascii=False))

    # ---- final state ----
    f = status[-1]
    p = _pose_nearest(odom, f["wall"])
    print("\n== final ==")
    print(f"state={f.get('state')} reason={f.get('reason')} subtask_index={f.get('subtask_index')} "
          f"subtask=[{f.get('subtask')}] seq={f.get('seq')} allow_motion={f.get('allow_motion')}")
    if p:
        print(f"odom=({p['x']:.2f},{p['y']:.2f},yaw {math.degrees(p['yaw']):+.0f})")
    print("topology:", json.dumps(f.get("topology"), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "runs/trial"))
