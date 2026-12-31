#!/usr/bin/env python3
"""Generate a compact Markdown test report for a recorded door-test run dir.

Pure file read (no ROS), honest about missing data.  Uses the same dedupe rule
as scripts/door_replay.py: a status row's ``model`` field is the LAST reply
snapshot repeated at 1 Hz; distinct replies are counted by (episode, seq).

Usage: python scripts/door_test_report.py --run-dir runs/door_test_01_... [--out report.md]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from check_run_data import check as check_run_data  # noqa: E402
from door_replay import count_model_replies  # noqa: E402


def _load_jsonl(path: str) -> list:
    out = []
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def build(run_dir: str) -> tuple[str, dict]:
    run_dir = os.path.abspath(run_dir)
    events = _load_jsonl(os.path.join(run_dir, "events.jsonl"))
    status_raw = _load_jsonl(os.path.join(run_dir, "status.jsonl"))
    summary = {}
    sp = os.path.join(run_dir, "trial_summary.json")
    if os.path.isfile(sp):
        try:
            summary = json.load(open(sp, encoding="utf-8"))
        except ValueError:
            pass
    dc = check_run_data(run_dir)
    logs_dir = os.path.join(run_dir, "logs")
    door_log = _load_jsonl(os.path.join(logs_dir, "door_transitions.jsonl"))
    llm_log = _load_jsonl(os.path.join(logs_dir, "llm_io.jsonl"))

    # normalise status rows
    status = []
    t0 = status_raw[0]["wall"] if status_raw else 0.0
    for r in status_raw:
        d = r.get("data")
        if isinstance(d, str):
            try:
                d = json.loads(d)
            except ValueError:
                d = {}
        d = dict(d or {})
        d["_wall"] = float(r.get("wall", d.get("t", 0.0)))
        status.append(d)
    replies, model_rows = count_model_replies(status_raw, t0)

    # episode resets
    eps = []
    for d in status:
        e = d.get("episode")
        if e is not None and (not eps or eps[-1] != e):
            eps.append(e)
    ep_resets = max(0, len(eps) - 1)

    # state / reason counters
    states = [d.get("state") for d in status]
    reasons = Counter(d.get("reason") for d in status if d.get("reason"))
    safety_reasons = Counter(
        d.get("reason") for d in status
        if str(d.get("reason") or "").startswith(("DOOR_HOLD", "DOOR_FAILED", "TURN_SWEEP_UNSAFE",
                                                  "DEPTH_STOP", "DEPTH_UNKNOWN", "STALE_", "NO_TRAJECTORY")))
    allow_events = []
    last_am = None
    for d in status:
        am = d.get("allow_motion")
        if am != last_am:
            allow_events.append({"t": round(d["_wall"] - t0, 1), "allow_motion": am})
            last_am = am

    door_states = []
    for d in status:
        door = d.get("door") or {}
        st = door.get("state")
        if st and (not door_states or door_states[-1]["state"] != st):
            snap = door.get("last_snap") or {}
            door_states.append({
                "t": round(d["_wall"] - t0, 1), "state": st, "skill": door.get("skill"),
                "hold_reason": door.get("hold_reason"),
                "d": snap.get("signed_distance"), "dmin": snap.get("min_body_signed_distance"),
                "lateral": snap.get("lateral_error"), "width": snap.get("free_width"),
                "unc": snap.get("position_uncertainty"), "fov_coast": snap.get("fov_coast"),
            })

    transitions = [{
        "t": round(float(tr.get("timestamp", tr.get("t", 0.0))), 2),
        "from": tr.get("previous_state"), "to": tr.get("current_state"),
        "reason": tr.get("transition_reason"), "subtask_index": tr.get("subtask_index"),
        "door_id": tr.get("door_id"), "width": tr.get("free_width"),
        "d": tr.get("signed_distance"), "dmin": tr.get("min_body_signed_distance"),
        "fov_coast": tr.get("fov_coast"), "unc": tr.get("position_uncertainty"),
    } for tr in door_log]

    passed = [t for t in transitions if t["to"] == "PASSED"]
    holds = [t for t in transitions if t["to"] == "HOLD"]
    comps = [e for e in events if e.get("kind") == "subtask_completed"]
    sub_changes = [{"t": round(float(e.get("wall", 0.0)) - t0, 1), "index": e.get("index"),
                    "subtask": e.get("subtask")} for e in events if e.get("kind") == "subtask_changed"]
    comp_simple = [{"t": round(float(e.get("wall", 0.0)) - t0, 1), "subtask": e.get("subtask"),
                    "evidence": e.get("evidence"), "disp_m": e.get("displacement_m")} for e in comps]
    llm_status = Counter(r.get("status") for r in llm_log)
    lat = [float(r["latency_ms"]) for r in llm_log if r.get("latency_ms") is not None]

    data = {
        "run_dir": run_dir,
        "summary": summary,
        "data_check": {"ok": dc["ok"], "counts": dc["counts"], "problems": dc["problems"],
                       "warnings": dc["warnings"], "bag_missing_topics": dc.get("bag", {}).get("missing_topics")},
        "episode_changes": len(eps), "episode_resets": ep_resets, "episode_final": eps[-1] if eps else None,
        "model_reply_count": len(replies), "model_rows_with_key": model_rows,
        "model_done_true_count": sum(1 for r in replies if r.get("done")),
        "model_reply_times": [r.get("t") for r in replies],
        "llm_io_records": len(llm_log), "llm_io_status": dict(llm_status),
        "llm_latency_ms": {"n": len(lat), "min": min(lat) if lat else None,
                            "max": max(lat) if lat else None,
                            "avg": (sum(lat) / len(lat)) if lat else None},
        "states": dict(Counter(states)),
        "allow_motion_changes": allow_events,
        "reasons_top": reasons.most_common(12),
        "safety_reasons": safety_reasons.most_common(12),
        "door_state_changes": door_states,
        "door_transitions": transitions,
        "passed_events": passed,
        "hold_transitions": holds,
        "subtask_completed": comp_simple,
        "subtask_changes": sub_changes,
    }

    # ---- markdown
    L = []
    L.append(f"# DeepSeekNav door-test report — `{os.path.basename(run_dir)}`\n")
    L.append(f"- run dir: `{run_dir}`")
    L.append(f"- trial summary: end=`{summary.get('end')}` ok=`{summary.get('ok')}` "
             f"seconds=`{summary.get('seconds')}`")
    fin = summary.get("final") or {}
    L.append(f"- final: state=`{fin.get('state')}` subtask_index=`{fin.get('subtask_index')}` "
             f"subtask=`{fin.get('subtask')}` allow_motion=`{fin.get('allow_motion')}`")
    L.append(f"- data check: ok=`{dc['ok']}` problems={dc['problems']} warnings={dc['warnings']}")
    L.append(f"- counts: `{json.dumps(dc['counts'], ensure_ascii=False)}`\n")
    L.append("## Model / API replies (deduplicated)")
    L.append(f"- distinct replies (episode,seq): **{len(replies)}** "
             f"(raw 1 Hz status rows carrying `model`: {model_rows}; do NOT count rows as inferences)")
    L.append(f"- done=true replies: {data['model_done_true_count']}")
    L.append(f"- llm_io.jsonl records: {len(llm_log)} status={dict(llm_status)}")
    if lat:
        L.append(f"- API latency ms: min={min(lat):.0f} avg={sum(lat)/len(lat):.0f} max={max(lat):.0f}")
    L.append(f"- episode resets: {ep_resets} (episode sequence length {len(eps)}, final {data['episode_final']})")
    L.append(f"- allow_motion timeline: {allow_events}\n")
    L.append("## PASS_DOOR events")
    if passed:
        for p in passed:
            L.append(f"- PASSED at t={p['t']} s: subtask_index={p['subtask_index']} door_id={p['door_id']} "
                     f"width={p['width']} d={p['d']} dmin={p['dmin']} fov_coast={p['fov_coast']}")
    else:
        L.append("- **no PASSED event recorded**")
    if holds:
        L.append("- HOLD transitions: " + "; ".join(f"t={h['t']} {h['reason']}" for h in holds))
    L.append("\n## Subtask handoffs")
    for c in comp_simple:
        L.append(f"- t={c['t']} s: {c['subtask']} evidence={c['evidence']} disp={c['disp_m']} m")
    if not comp_simple:
        L.append("- none")
    L.append("\n## Door state timeline (1 Hz status)")
    for d in door_states:
        L.append(f"- t={d['t']} s -> {d['state']} skill={d['skill']} hold={d['hold_reason']} "
                 f"d={d['d']} dmin={d['dmin']} lat={d['lateral']} width={d['width']} "
                 f"unc={d['unc']} fov_coast={d['fov_coast']}")
    L.append("\n## Safety / top reasons")
    L.append(f"- reasons: {reasons.most_common(10)}")
    L.append(f"- safety-related: {safety_reasons.most_common(10)}")
    L.append("\n## Door transitions (door_transitions.jsonl)")
    if transitions:
        for t in transitions:
            L.append(f"- t={t['t']} {t['from']} -> {t['to']} ({t['reason']}) sub={t['subtask_index']} "
                     f"d={t['d']} dmin={t['dmin']} width={t['width']} unc={t['unc']} fov_coast={t['fov_coast']}")
    else:
        L.append("- no door_transitions.jsonl records (door skill not active or log missing)")
    return "\n".join(L) + "\n", data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    md, data = build(args.run_dir)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(md)
    else:
        print(md)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
