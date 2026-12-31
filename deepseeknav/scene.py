"""Scene evidence: radar (MID360 /livox/lidar) + depth multi-frame region judge.

Used by the slow/fast handoff to decide when the robot has actually LEFT the
office and is IN the corridor ("出办公室门" ends as soon as the corridor is
around the dog; the right turn belongs to the NEXT subtask).

This module is pure stdlib and only produces REGION EVIDENCE (which kind of
space the dog stands in).  It never outputs a steering direction: all motion
directions still come from the model's waypoint rows.

Radar metrics are computed by the ROS node (numpy, ``deepseeknav.lidar``) per
cloud and handed over as a flat dict:
  front_p10/p50    : 10th/50th percentile range of above-floor points in the
                     forward sector (|azimuth| <= lidar_sector_deg);
  left_p50/right_p50 : same for the side-wall sectors [65..115] deg each side;
  self-body returns (r < lidar_min_range_m) and floor returns (z <= z_min)
  are excluded.

Measured at the office origin while the dog faced the desks (radar probe
2026-12-20): front p10 ~1.1 m, p50 ~2.3 m, left p50 ~6 m (open glass side),
right p50 ~2.2 m -> NOT corridor.
In a corridor (looking along it): front is open (p10 >= 1.5, p50 >= 2.8) and
both sides carry nearby wall surfaces (p50 <= 3.2 m).

Depth fallback metrics (``deepseeknav.lidar.depth_front_metrics``):
  front_inf_ratio : share of forward-sector columns whose min depth is beyond
                    valid range (open space / far wall) -> high in a corridor;
  front_near_ratio: share of columns with clearance <= corridor_depth_front_m
                    -> high in the office (desks, box, door glass);
  front_valid_ratio, front_p50.
Corridor (depth): front_inf_ratio >= depth_corridor_open_ratio and
front_near_ratio <= depth_corridor_near_max.

VERDICT PRIORITY: fresh radar wins (it measures geometry directly); depth is
the fallback when the radar cloud is stale/unavailable, and is also reported
alongside.  A radar corridor verdict is NOT overridden by depth disagreement
(depth near-range saturation in corridors is common); a depth-only corridor
verdict is accepted when the radar metric for the front sector is missing.

The verdict is debounced (SceneTracker.corridor_hold): the model's "done" for
the exit stage is accepted only after exit_scene_min_s of corridor; the exit
stage is ended by perception alone after exit_scene_hold_s.  When neither radar
nor depth metrics are available, the engine falls back to the model signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


def _f(v) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


@dataclass
class SceneEval:
    corridor: bool = False
    lidar_corridor: bool = False
    depth_corridor: bool = False
    source: str = "none"          # lidar | depth | lidar+depth | none
    reason: str = ""
    hold_s: float = 0.0
    available: bool = False
    lidar_age_s: Optional[float] = None
    depth_age_s: Optional[float] = None
    front_p10: Optional[float] = None
    front_p50: Optional[float] = None
    left_p50: Optional[float] = None
    right_p50: Optional[float] = None
    depth_open_ratio: Optional[float] = None   # front_inf_ratio
    depth_near_ratio: Optional[float] = None
    verdict_source: str = ""      # channel that actually decided the verdict

    def to_dict(self) -> dict:
        return {
            "corridor": bool(self.corridor),
            "lidar_corridor": bool(self.lidar_corridor),
            "depth_corridor": bool(self.depth_corridor),
            "source": self.source,
            "verdict_source": self.verdict_source,
            "reason": self.reason,
            "hold_s": round(float(self.hold_s), 2),
            "available": bool(self.available),
            "lidar_age_s": None if self.lidar_age_s is None else round(self.lidar_age_s, 2),
            "depth_age_s": None if self.depth_age_s is None else round(self.depth_age_s, 2),
            "front_p10": self.front_p10,
            "front_p50": self.front_p50,
            "left_p50": self.left_p50,
            "right_p50": self.right_p50,
            "depth_open_ratio": self.depth_open_ratio,
            "depth_near_ratio": self.depth_near_ratio,
        }


class SceneTracker:
    """Keeps the latest radar + depth metrics and debounces the corridor verdict."""

    def __init__(self, settings) -> None:
        self.s = settings
        self._lidar: tuple[float, dict] | None = None
        self._depth: tuple[float, dict] | None = None
        self.last_eval = SceneEval()
        self._corr_since: Optional[float] = None
        self._last_obs_mono: Optional[float] = None
        self._max_gap_s = 1.5

    # ------------------------------------------------------------ inputs
    def observe(self, mono: float, lidar: dict | None = None,
                depth: dict | None = None) -> SceneEval:
        mono = float(mono)
        if lidar is not None:
            self._lidar = (mono, dict(lidar))
        if depth is not None:
            self._depth = (mono, dict(depth))
        ev = self._evaluate(mono)
        # corridor debounce: continuous corridor verdicts required
        prev = self._last_obs_mono
        if ev.corridor:
            if self._corr_since is None or prev is None or (mono - prev) > self._max_gap_s:
                self._corr_since = mono
        else:
            self._corr_since = None
        self._last_obs_mono = mono
        ev.hold_s = self.corridor_hold(mono)
        self.last_eval = ev
        return ev

    def corridor_hold(self, mono: float) -> float:
        if self._corr_since is None:
            return 0.0
        return max(0.0, float(mono) - self._corr_since)

    # ------------------------------------------------------------ verdict
    def _evaluate(self, mono: float) -> SceneEval:
        s = self.s
        ev = SceneEval()
        lidar_fresh = False
        if self._lidar is not None:
            t, m = self._lidar
            age = mono - t
            ev.lidar_age_s = age
            if age <= float(getattr(s, "lidar_stale_s", 1.2)):
                lidar_fresh = True
                ev.front_p10 = _f(m.get("front_p10"))
                ev.front_p50 = _f(m.get("front_p50"))
                ev.left_p50 = _f(m.get("left_p50"))
                ev.right_p50 = _f(m.get("right_p50"))
        depth_fresh = False
        if self._depth is not None:
            td, dm = self._depth
            dage = mono - td
            ev.depth_age_s = dage
            if dage <= float(getattr(s, "sensor_stale_s", 0.6)) and dm.get("front_inf_ratio") is not None:
                depth_fresh = True
                ev.depth_open_ratio = _f(dm.get("front_inf_ratio"))
                ev.depth_near_ratio = _f(dm.get("front_near_ratio"))

        lidar_has_front = lidar_fresh and ev.front_p50 is not None
        lidar_has_walls = lidar_fresh and ev.left_p50 is not None and ev.right_p50 is not None

        # ---- radar verdict
        if lidar_has_front:
            f10 = ev.front_p10 if ev.front_p10 is not None else -1.0
            f50 = ev.front_p50
            front_ok = (f10 >= float(s.corridor_front_p10_m)
                        and f50 >= float(s.corridor_front_p50_m))
            if lidar_has_walls:
                l50, r50 = ev.left_p50, ev.right_p50
                side_ok = (float(s.corridor_side_min_p10_m) <= l50 <= float(s.corridor_side_max_p50_m)
                           and float(s.corridor_side_min_p10_m) <= r50 <= float(s.corridor_side_max_p50_m))
                ev.lidar_corridor = bool(front_ok and side_ok)
                if ev.lidar_corridor:
                    ev.reason = "radar: front open + walls both sides"
                elif not front_ok:
                    ev.reason = f"radar: front not open (p10={f10:.2f},p50={f50:.2f})"
                else:
                    ev.reason = f"radar: no walls both sides (L={l50:.2f},R={r50:.2f})"
            else:
                ev.reason = "radar: front only, side walls missing"

        # ---- depth verdict (fallback; reported alongside)
        if depth_fresh:
            op = ev.depth_open_ratio if ev.depth_open_ratio is not None else -1.0
            nr = ev.depth_near_ratio if ev.depth_near_ratio is not None else 1.0
            ev.depth_corridor = bool(
                op >= float(getattr(s, "depth_corridor_open_ratio", 0.55))
                and nr <= float(getattr(s, "depth_corridor_near_max", 0.25))
            )
            if ev.reason:
                ev.reason += f" | depth: open={op:.2f} near={nr:.2f}"
            else:
                ev.reason = f"depth: open={op:.2f} near={nr:.2f}"

        if lidar_fresh and depth_fresh:
            ev.source = "lidar+depth"
        elif lidar_fresh:
            ev.source = "lidar"
        elif depth_fresh:
            ev.source = "depth"
        else:
            ev.source = "none"

        ev.available = bool(lidar_fresh or depth_fresh)

        # ---- final verdict: radar wins when it has a full sector view
        if lidar_has_front:
            ev.corridor = bool(ev.lidar_corridor)
            ev.verdict_source = "lidar"
        elif depth_fresh:
            ev.corridor = bool(ev.depth_corridor)
            ev.verdict_source = "depth"
        else:
            ev.corridor = False
            ev.verdict_source = ""
            ev.reason = ev.reason + " | no fresh radar/depth metrics"
        return ev

    # ------------------------------------------------------------ prompt text
    def prompt_block(self, mono: float = 0.0) -> str:
        """Short Chinese perception note for the fast-brain prompt (no directions)."""
        ev = self.last_eval
        if not ev.available:
            return "实时感知（雷达/深度）：暂无数据。"
        lines = ["实时感知（雷达/深度，只描述周围空间类型，不要据此手写转向）："]
        if ev.verdict_source == "lidar":
            f10 = "n/a" if ev.front_p10 is None else f"{ev.front_p10:.2f} m"
            f50 = "n/a" if ev.front_p50 is None else f"{ev.front_p50:.2f} m"
            lines.append(f"- 雷达前向扇区：近端 p10={f10}，中位 p50={f50}")
            l = "n/a" if ev.left_p50 is None else f"{ev.left_p50:.2f} m"
            r = "n/a" if ev.right_p50 is None else f"{ev.right_p50:.2f} m"
            lines.append(f"- 雷达左侧墙面中位距离={l}，右侧={r}")
        else:
            op = "n/a" if ev.depth_open_ratio is None else f"{ev.depth_open_ratio:.2f}"
            nr = "n/a" if ev.depth_near_ratio is None else f"{ev.depth_near_ratio:.2f}"
            lines.append(f"- 雷达无数据，深度前向视野开阔占比={op}（越大越空/越远），近距回波占比={nr}")
        lines.append(
            "- 判定：当前空间=" + ("走廊" if ev.corridor else "非走廊（办公室/门口等）")
            + "（依据：" + ev.verdict_source + "）；" + ev.reason
        )
        return "\n".join(lines)
