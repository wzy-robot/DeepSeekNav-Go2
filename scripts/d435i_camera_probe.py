#!/usr/bin/env python3
"""Read (never modify) live D435i color parameters through ROS 2.

Run only while ``realsense2_camera_node`` is active::

  source /opt/ros/humble/setup.bash
  source ~/wanyi_drivers/camera_ws/install/setup.bash
  python3 scripts/d435i_camera_probe.py

The probe calls ROS parameter services and subscribes to camera_info plus one
RGB frame.  It performs no motion and sends no camera-control write.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from rcl_interfaces.srv import GetParameters, ListParameters
from sensor_msgs.msg import CameraInfo, Image


PARAM_PREFIXES = (
    "rgb_camera.color_profile",
    "rgb_camera.color_format",
    "rgb_camera.enable_auto_exposure",
    "rgb_camera.enable_auto_white_balance",
    "rgb_camera.exposure",
    "rgb_camera.gain",
    "rgb_camera.gamma",
    "rgb_camera.white_balance",
    "rgb_camera.clip_color",
    "rgb_camera.enable_clip_color",
    "align_depth.enable",
    "depth_module.depth_profile",
    "depth_module.depth_format",
)


class _Params(Node):
    def __init__(self) -> None:
        super().__init__("dsnav_d435i_probe")


def _node_name(node: Node) -> str:
    for prefix in ("/camera/camera", "camera"):
        if prefix in node.get_fully_qualified_name():
            return node.get_fully_qualified_name()
    return node.get_fully_qualified_name()


def _list(node: Node, timeout: float) -> list[str]:
    client = node.create_client(ListParameters, f"{_node_name(node)}/list_parameters")
    deadline = time.monotonic() + timeout
    while not client.service_is_ready() and time.monotonic() < deadline:
        time.sleep(.1)
    if not client.service_is_ready():
        raise RuntimeError("camera list_parameters service is not available")
    request = ListParameters.Request()
    future = client.call_async(request)
    deadline = time.monotonic() + timeout
    while not future.done() and time.monotonic() < deadline:
        time.sleep(.05)
    if not future.done():
        raise TimeoutError("list_parameters timed out")
    return list(future.result().names)


def _get(node: Node, names: list[str], timeout: float) -> dict:
    if not names:
        return {}
    client = node.create_client(GetParameters, f"{_node_name(node)}/get_parameters")
    deadline = time.monotonic() + timeout
    while not client.service_is_ready() and time.monotonic() < deadline:
        time.sleep(.1)
    if not client.service_is_ready():
        raise RuntimeError("camera get_parameters service is not available")
    request = GetParameters.Request()
    request.names = list(names)
    future = client.call_async(request)
    deadline = time.monotonic() + timeout
    while not future.done() and time.monotonic() < deadline:
        time.sleep(.05)
    if not future.done():
        raise TimeoutError("get_parameters timed out")
    out = {}
    for name, parameter in zip(request.names, future.result().values):
        out[name] = parameter.value
    return out


class _Frames(Node):
    def __init__(self) -> None:
        super().__init__("dsnav_d435i_probe_frames")
        self.event = threading.Event()
        self.camera = {}
        self.rgb = {}
        self.create_subscription(CameraInfo, "/camera/camera/color/camera_info",
                                 self._camera, 10)
        self.create_subscription(Image, "/camera/camera/color/image_raw",
                                 self._rgb, 1)

    def _camera(self, msg: CameraInfo) -> None:
        if self.camera:
            return
        self.camera = {
            "width": int(msg.width), "height": int(msg.height),
            "distortion_model": str(msg.distortion_model),
            "k": [float(v) for v in msg.k],
            "d": [float(v) for v in msg.d],
        }
        self._signal()

    def _rgb(self, msg: Image) -> None:
        if self.rgb:
            return
        self.rgb = {
            "encoding": str(msg.encoding), "width": int(msg.width),
            "height": int(msg.height),
            "step": int(msg.step), "is_bigendian": bool(msg.is_bigendian),
            "byte_size": len(msg.data),
        }
        self._signal()

    def _signal(self) -> None:
        if self.camera and self.rgb:
            self.event.set()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    rclpy.init()
    try:
        node = _Params()
        frames = _Frames()
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(node)
        executor.add_node(frames)
        threading.Thread(target=executor.spin, daemon=True).start()
        names = _list(node, args.timeout)
        wanted = [name for name in names
                  if any(name.startswith(prefix) for prefix in PARAM_PREFIXES)]
        params = _get(node, wanted, args.timeout)
        deadline = time.monotonic() + args.timeout
        while not frames.event.is_set() and time.monotonic() < deadline:
            time.sleep(.1)
        if not frames.event.is_set():
            print("[warn] no synchronized camera_info + RGB sample before timeout",
                  file=sys.stderr)
        report = {
            "camera_node": _node_name(node),
            "requested_parameters": list(wanted),
            "parameters": params,
            "rgb_stream": frames.rgb,
            "camera_info": frames.camera,
            "read_only": True,
        }
        text = json.dumps(report, indent=2, default=str)
        if args.out:
            open(args.out, "w", encoding="utf-8").write(text + "\n")
        print(text)
        return 0
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())

