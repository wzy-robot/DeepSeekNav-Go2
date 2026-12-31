"""Fail-closed safety gates for the command chain.

Mirrors LightNav's guards without depending on them:
  * sensor freshness (RGB / depth / odom)
  * obstacle brake from depth image (forward cone distance)
  * stale command watchdog
  * explicit dry-run gate
"""

from __future__ import annotations

import math


class Gate:
    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail
        self.allow = False


def gate_sensors(
    rgb_age_s: float | None,
    depth_age_s: float | None,
    odom_age_s: float | None,
    settings,
) -> Gate:
    timeout = settings.sensor_stale_s
    if rgb_age_s is None or rgb_age_s > timeout:
        return Gate("STALE_RGB", f"rgb age {rgb_age_s}")
    if depth_age_s is None or depth_age_s > timeout:
        return Gate("STALE_DEPTH", f"depth age {depth_age_s}")
    if odom_age_s is None or odom_age_s > settings.odom_stale_s:
        return Gate("STALE_ODOM", f"odom age {odom_age_s}")
    return Gate("OK")


def depth_clearance_from_sector(sector_m: float | None, settings) -> tuple[str, float]:
    """Return decision for forward clearance (metres from depth pixels).

    sector_m is the minimum valid depth in the forward cone minus body radius.
    """
    if sector_m is None or not math.isfinite(sector_m):
        return ("UNKNOWN", 0.0)
    clear = max(0.0, sector_m)
    if clear <= settings.stop_gap_m:
        return ("STOP", 0.0)
    if clear <= settings.brake_gap_m:
        scale = max(0.15, (clear - settings.stop_gap_m) / max(1e-3, settings.brake_gap_m - settings.stop_gap_m))
        return ("BRAKE", scale)
    return ("PASS", 1.0)


def gate_cmd_watchdog(cmd_age_s: float | None, settings) -> Gate:
    if cmd_age_s is None or cmd_age_s > settings.cmd_watchdog_s:
        return Gate("STALE_CMD", f"command age {cmd_age_s}")
    return Gate("OK")
