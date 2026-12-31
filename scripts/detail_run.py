#!/usr/bin/env python3
"""Detailed per-tick timeline for one recorded run (status/odom/cmd/safe).

Usage: python3 scripts/detail_run.py runs/trial_XXXX [from_t] [to_t]
Prints rows where (seq, reason, rounded w/v) change, joined with odom pose.
"""
import bisect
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


def main(out_dir, t_from=None, t_to=None):
    od = _load(os.path.join(out_dir, "odom.jsonl"))
    rows = []
    for o in _load(os.path.join(out_dir, "status.jsonl")):
        d = o.get("data")
        d = json.loads(d) if isinstance(d, str) else (d or {})
        d["wall"] = o.get("wall", d.get("t", 0.0))
        rows.append(d)
    if not rows:
        print("no status")
        return 1
    t0 = rows[0]["t"]
    stamps = [o["stamp"] for o in od]

    def od_at(t):
        i = bisect.bisect_left(stamps, t) - 1
        i = min(max(i, 0), len(od) - 1)
        return od[i]

    last = None
    for r in rows:
        tt = r["t"] - t0
        if t_from is not None and tt < t_from:
            continue
        if t_to is not None and tt > t_to:
            continue
        key = (r.get("seq"), r.get("reason"), round(r.get("w", 0.0), 2), round(r.get("v", 0.0), 2))
        if key == last:
            continue
        last = key
        o = od_at(r["t"])
        m = r.get("model") or {}
        note = m.get("note", "")
        print(
            f"t={tt:6.1f} seq={r.get('seq')!s:>2} reason={r.get('reason', ''):24} "
            f"bear={r.get('bearing_deg', 0.0):+6.1f} v={r.get('v', 0.0):.2f} w={r.get('w', 0.0):+.2f} "
            f"depth={r.get('depth_state', '')} sub={r.get('subtask_index')} "
            f"odom=({o['x']:.2f},{o['y']:.2f},yaw{math.degrees(o['yaw']):+.0f}) "
            f"| {r.get('phase', '')} :: {note[:46]}"
        )
    return 0


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "runs/trial"
    a = float(sys.argv[2]) if len(sys.argv) > 2 else None
    b = float(sys.argv[3]) if len(sys.argv) > 3 else None
    sys.exit(main(out, a, b))
