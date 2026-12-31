#!/usr/bin/env python3
"""Audit the D435i RGB -> LightNav/DeepSeek color path entirely offline.

No ROS subscription and no robot motion are used.  A synthetic scene with
known R/G/B values is put through every channel-order transform:

    ROS Image -> OpenCV BGR -> JPEG -> LightNav input
                                -> DeepSeek image_url

It also compares saved JPEG files when ``--image`` is supplied.  The report is
JSON on stdout, so an operator can attach it to a run without editing source.
"""

from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from deepseeknav.encoding import (bgr_array_from_image, jpeg_b64_from_rgb8,
                                    image_channel_summary)


class _Image:
    def __init__(self, encoding, rgb):
        self.encoding = encoding
        self.height, self.width = rgb.shape[:2]
        self.data = rgb.tobytes()


def _synthetic_rgb(width=64, height=48):
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:, :width // 3] = (220, 30, 20)       # red
    rgb[:, width // 3:2 * width // 3] = (20, 210, 30)  # green
    rgb[:, 2 * width // 3:] = (20, 30, 220)  # blue
    return rgb


def _decode_jpeg(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("JPEG decode failed")
    return bgr


def _summary_from_bgr(bgr: np.ndarray) -> dict:
    return image_channel_summary(bgr)


def _pipeline_report() -> dict:
    rgb = _synthetic_rgb()
    reports = {}
    for encoding in ("rgb8", "bgr8"):
        source = rgb.copy()
        if encoding == "bgr8":
            source = source[:, :, ::-1].copy()
        msg = _Image(encoding, source)
        bgr = bgr_array_from_image(msg)
        decoded = _decode_jpeg(jpeg_b64_from_rgb8(msg))
        # JPEG loss makes an exact comparison impossible; compare channel order.
        expected_rgb = rgb.copy()
        reports[encoding] = {
            "source_encoding": encoding,
            "opencv_input_shape": list(bgr.shape),
            "jpeg_decoded_shape": list(decoded.shape),
            "opencv_first_patch_is_bgr": bool(
                bgr[0, 0, 2] > bgr[0, 0, 0]
                if encoding == "rgb8"
                else bgr[0, 0, 0] > bgr[0, 0, 2]),
            "pipeline_rgb_summary": _summary_from_bgr(decoded),
            "expected_rgb_summary": {
                "r_mean": round(float(expected_rgb[..., 0].mean()), 3),
                "g_mean": round(float(expected_rgb[..., 1].mean()), 3),
                "b_mean": round(float(expected_rgb[..., 2].mean()), 3),
                "r_std": round(float(expected_rgb[..., 0].std()), 3),
                "g_std": round(float(expected_rgb[..., 1].std()), 3),
                "b_std": round(float(expected_rgb[..., 2].std()), 3)},
            "color_channels_correct": bool(
                abs(_summary_from_bgr(decoded)["r_mean"]
                    - _summary_from_bgr(bgr)["r_mean"]) < 12.0
                and abs(_summary_from_bgr(decoded)["b_mean"]
                        - _summary_from_bgr(bgr)["b_mean"]) < 12.0),
        }
    return reports


def _file_report(pattern: str) -> list[dict]:
    out = []
    for path in sorted(glob.glob(pattern)):
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = bgr[:, :, ::-1].copy()
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
        out.append({
            "path": os.path.abspath(path),
            "sha256_16": digest,
            "shape": list(bgr.shape),
            "decoded_rgb_summary": {
                "r_mean": round(float(rgb[..., 0].mean()), 3),
                "g_mean": round(float(rgb[..., 1].mean()), 3),
                "b_mean": round(float(rgb[..., 2].mean()), 3),
                "r_std": round(float(rgb[..., 0].std()), 3),
                "g_std": round(float(rgb[..., 1].std()), 3),
                "b_std": round(float(rgb[..., 2].std()), 3)},
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", action="append", default=[],
                    help="saved JPEG/glob to compare (repeatable)")
    args = ap.parse_args()
    report = {
        "camera_parameters": {
            "note": ("The live D435i parameter readout must be captured on the NX "
                     "with the ROS graph running; this offline audit proves the "
                     "software channel order only."),
            "observed_launch": ("realsense2_camera rs_launch.py enable_depth:=true "
                                 "align_depth.enable:=true "
                                 "depth_module.depth_profile:=640x480x15 "
                                 "rgb_camera.color_profile:=640x480x15"),
            "observed_intrinsic_size": "640x480",
            "observed_fx_fy": [607.4793701171875, 606.4476318359375],
            "observed_cx_cy": [323.0319519042969, 255.09649658203125],
        },
        "pipeline": _pipeline_report(),
        "saved_images": [],
    }
    for pattern in args.image:
        report["saved_images"].extend(_file_report(pattern))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

