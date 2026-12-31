"""Chronological RGB frame buffer + odom history.

Pure python: frames are stored as opaque ``Frame`` objects with pre-encoded
JPEG strings (the ROS node encodes with cv2 before handing them in). This keeps
the buffer testable without numpy/cv2.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

from .geometry import TimedPose, pose_at_stamp


@dataclass(frozen=True)
class Frame:
    stamp_ns: int
    jpeg_b64: str


class FrameBuffer:
    """Keeps the last ``history_frames`` frames sampled every ``stride`` frames."""

    def __init__(self, history_frames: int = 5, stride: int = 2) -> None:
        self.history_frames = max(1, int(history_frames))
        self.stride = max(1, int(stride))
        self._buf: deque[Frame] = deque(maxlen=max(120, (self.history_frames - 1) * self.stride + 1))

    def push(self, frame: Frame) -> None:
        self._buf.append(frame)

    def reset(self) -> None:
        self._buf.clear()

    def latest_stamp_ns(self) -> int:
        return self._buf[-1].stamp_ns if self._buf else 0

    def select(self) -> list[Frame]:
        """Return up to ``history_frames`` frames, oldest -> newest, stride apart."""
        if not self._buf:
            return []
        frames = list(self._buf)
        picks: list[Frame] = []
        for k in range(self.history_frames - 1, -1, -1):
            idx = -(k * self.stride + 1)
            picks.append(frames[idx] if len(frames) >= -idx else frames[0])
        return picks

    def latest(self) -> Optional[Frame]:
        return self._buf[-1] if self._buf else None

    def get(self, stamp_ns: int) -> Optional[Frame]:
        """Return the exact immutable frame for ``stamp_ns``, if still cached."""
        stamp_ns = int(stamp_ns)
        for frame in reversed(self._buf):
            if int(frame.stamp_ns) == stamp_ns:
                return frame
        return None


class OdomHistory:
    def __init__(self, maxlen: int = 1000) -> None:
        self._hist: deque[TimedPose] = deque(maxlen=maxlen)

    def push(self, sample: TimedPose) -> None:
        if self._hist and sample.stamp_ns < self._hist[-1].stamp_ns:
            self._hist.clear()
        if self._hist and sample.stamp_ns == self._hist[-1].stamp_ns:
            self._hist[-1] = sample
        else:
            self._hist.append(sample)

    def latest(self) -> Optional[TimedPose]:
        return self._hist[-1] if self._hist else None

    def at(self, stamp_ns: int, max_gap_s: float) -> Optional[tuple[TimedPose, float]]:
        return pose_at_stamp(list(self._hist), stamp_ns, max_gap_s)

    def length(self) -> int:
        return len(self._hist)
