"""Image conversion helpers (numpy + cv2 only, no torch).

RGB8 sensor_msgs/Image -> base64 JPEG string (quality 80, same as LightNav's
vln_client), and 16UC1 depth -> float metres with NaN for invalid pixels.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np


def rgb_array_from_image(msg) -> np.ndarray | None:
    """Extract HxWx3 uint8 array from a ROS Image (rgb8/bgr8 encoding)."""
    encoding = (msg.encoding or "").lower()
    if encoding not in ("rgb8", "bgr8", "rgb", "bgr"):
        return None
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0:
        return None
    buf = memoryview(bytes(msg.data))
    need = h * w * 3
    if len(buf) < need:
        return None
    arr = np.frombuffer(buf[:need], dtype=np.uint8).reshape(h, w, 3)
    if encoding in ("rgb8", "rgb"):
        arr = arr[:, :, ::-1]  # ROS/OpenCV RGB -> native BGR for cv2 encode
    return np.ascontiguousarray(arr)


def bgr_array_from_image(msg) -> np.ndarray | None:
    """Explicit channel-order-correct view for OpenCV encode/save operations.

    The older ``rgb_array_from_image`` name is retained for callers written
    against the existing codebase, despite its misleading history.  All new
    code should call this function and leave no ambiguity about the returned
    channel order.
    """
    return rgb_array_from_image(msg)


def image_channel_summary(arr: np.ndarray) -> dict:
    """Return RGB means/stds for a BGR array (the output of the encoder)."""
    data = np.asarray(arr, dtype=np.float32)
    if data.ndim != 3 or data.shape[2] != 3:
        return {}
    return {
        "r_mean": round(float(data[..., 2].mean()), 3),
        "g_mean": round(float(data[..., 1].mean()), 3),
        "b_mean": round(float(data[..., 0].mean()), 3),
        "r_std": round(float(data[..., 2].std()), 3),
        "g_std": round(float(data[..., 1].std()), 3),
        "b_std": round(float(data[..., 0].std()), 3),
    }


def jpeg_b64_from_rgb8(msg, quality: int = 80) -> str:
    bgr = rgb_array_from_image(msg)
    if bgr is None:
        raise ValueError(f"unsupported RGB encoding {getattr(msg, 'encoding', None)!r}")
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("JPEG encode failed")
    return base64.b64encode(enc.tobytes()).decode("ascii")


def depth_to_meters(msg) -> np.ndarray:
    """16UC1 (mm) or 32FC1 (m) depth -> float32 metres, invalid = NaN."""
    encoding = (msg.encoding or "").lower()
    h, w = int(msg.height), int(msg.width)
    if encoding == "16uc1":
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint16).reshape(h, w).astype(np.float32)
        d = arr / 1000.0
        d[d <= 0.0] = np.nan
        return d
    if encoding == "32fc1":
        arr = np.frombuffer(bytes(msg.data), dtype=np.float32).reshape(h, w).copy()
        arr[~np.isfinite(arr) | (arr <= 0.0)] = np.nan
        return arr
    raise ValueError(f"unsupported depth encoding {encoding!r}")
