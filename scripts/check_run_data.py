#!/usr/bin/env python3
"""Data integrity check for one recorded DeepSeekNav door-test run directory.

Pure file read (no ROS).  Works on NX and on the desktop after copying the run.
Usage: python scripts/check_run_data.py --run-dir runs/door_test_01_... [--json out.json]
Exit code 0 = complete, 1 = missing critical data.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys


def _jsonl_count(path: str) -> int:
    n = 0
    if not os.path.isfile(path):
        return -1
    try:
        with open(path, "rb") as fh:
            for line in fh:
                if line.strip():
                    n += 1
    except OSError:
        return -1
    return n


def _first_last_wall(path: str):
    first = last = None
    if not os.path.isfile(path):
        return None, None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                w = json.loads(line).get("wall")
            except ValueError:
                continue
            if w is None:
                continue
            if first is None:
                first = float(w)
            last = float(w)
    return first, last


def _bag_topics(meta_path: str) -> list:
    """Extract topic names from rosbag2 metadata.yaml without PyYAML."""
    topics = []
    try:
        with open(meta_path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if s.startswith("- topic_metadata:") or s == "topic_metadata:":
                    continue
                if s.startswith("topic_metadata:") or line.startswith("    - topic_metadata:") or line.startswith("  - topic_metadata:"):
                    topics.append({"raw": s[:60]})
        # simpler: search 'name: /xxx' lines inside topic_metadata
        txt = open(meta_path, "r", encoding="utf-8", errors="replace").read()
        names = []
        in_tm = False
        for line in txt.splitlines():
            if "topic_metadata:" in line:
                in_tm = True
                continue
            if in_tm:
                st = line.strip()
                if st.startswith("name:"):
                    names.append(st.split(":", 1)[1].strip().strip("'\""))
                elif st.startswith("type:") and names and len(names) > 0:
                    in_tm = False
        return names
    except OSError:
        return []


def check(run_dir: str) -> dict:
    run_dir = os.path.abspath(run_dir)
    out = {"run_dir": run_dir, "counts": {}, "files": {}, "problems": [], "warnings": []}
    problems, warnings = out["problems"], out["warnings"]

    def need(rel, critical=True):
        p = os.path.join(run_dir, rel)
        ok = os.path.isfile(p)
        out["files"][rel] = ok
        if not ok:
            (problems if critical else warnings).append(f"missing {rel}")
        return p

    for rel in ("events.jsonl", "status.jsonl", "odom.jsonl", "cmd.jsonl", "safe.jsonl",
                "trial_summary.json", "meta.json"):
        need(rel, critical=rel in ("events.jsonl", "status.jsonl", "odom.jsonl"))
    counts = out["counts"]
    for rel in ("events.jsonl", "status.jsonl", "odom.jsonl", "cmd.jsonl", "safe.jsonl"):
        counts[rel] = _jsonl_count(os.path.join(run_dir, rel))
    for rel in ("status.jsonl", "odom.jsonl"):
        f, l = _first_last_wall(os.path.join(run_dir, rel))
        out["files"][f"{rel}_span_s"] = round((l - f), 1) if (f and l) else None

    # per-run logs written by nav_node
    logs_dir = os.path.join(run_dir, "logs")
    for name in ("door_transitions.jsonl", "llm_io.jsonl"):
        p = os.path.join(logs_dir, name)
        out["files"][f"logs/{name}"] = os.path.isfile(p)
        counts[f"logs/{name}"] = _jsonl_count(p)
        if not os.path.isfile(p):
            warnings.append(f"missing logs/{name}")

    # media / lidar
    for sub, ext in (("rgb", "*.jpg"), ("depth", "*.npy"), ("lidar", "*.npy")):
        files = glob.glob(os.path.join(run_dir, sub, ext))
        counts[sub] = len(files)
        out["files"][sub] = len(files) > 0
        if not files:
            (problems if sub in ("rgb", "depth", "lidar") else warnings).append(f"no files in {sub}/")
    counts["video"] = int(os.path.isfile(os.path.join(run_dir, "video.mp4")) or
                          os.path.isfile(os.path.join(run_dir, "video.avi")))
    counts["camera_info"] = int(os.path.isfile(os.path.join(run_dir, "camera_info.json")))

    # rosbag2
    bag_dir = os.path.join(run_dir, "bag")
    meta = os.path.join(bag_dir, "metadata.yaml")
    bag_info = {"exists": os.path.isdir(bag_dir), "metadata": os.path.isfile(meta), "topics": []}
    if os.path.isfile(meta):
        bag_info["topics"] = _bag_topics(meta)
        want = ["/livox/lidar", "/camera/camera/color/image_raw",
                "/camera/camera/aligned_depth_to_color/image_raw", "/odom", "/tf", "/tf_static"]
        bag_info["missing_topics"] = [t for t in want if t not in bag_info["topics"]]
        if not bag_info["topics"]:
            warnings.append("bag metadata.yaml has no parsable topic list")
    else:
        warnings.append("rosbag2 metadata.yaml not found (bag disabled or not finalized)")
    out["bag"] = bag_info
    sf = os.path.join(bag_dir, "bag_summary.json")
    if os.path.isfile(sf):
        try:
            out["bag_summary"] = json.load(open(sf, encoding="utf-8"))
        except ValueError:
            pass

    # content sanity
    if counts.get("status.jsonl", 0) <= 0:
        problems.append("status.jsonl empty")
    if counts.get("odom.jsonl", 0) <= 0:
        problems.append("odom.jsonl empty")
    if counts.get("danger", 0):
        pass
    out["ok"] = not problems
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    res = check(args.run_dir)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    print(f"[check] ok={res['ok']} problems={len(res['problems'])} warnings={len(res['warnings'])}")
    print("  counts:", json.dumps(res["counts"], ensure_ascii=False))
    for p in res["problems"]:
        print("  [PROBLEM]", p)
    for w in res["warnings"]:
        print("  [warn]", w)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
