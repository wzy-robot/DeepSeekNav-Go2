"""Measured, translation-free control for explicit TURN_LEFT/RIGHT subtasks."""
from dataclasses import dataclass
import math
import re


def turn_angle_rad(text: str, small_deg: float = 20.0) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:度|degrees?|deg|°)", text, re.I)
    degrees = float(match.group(1)) if match else (
        small_deg if any(word in text.lower() for word in
                         ("小角度", "微调", "small angle", "slightly")) else 90.0)
    # A single turn never authorizes more than a half circle.
    return math.radians(max(5.0, min(180.0, degrees)))


@dataclass
class MeasuredTurn:
    direction: int
    angle: float
    last_stamp_ns: int
    last_yaw: float
    progress: float = 0.0
    invalid: bool = False

    def update(self, stamp_ns: int, yaw: float) -> bool:
        if stamp_ns > self.last_stamp_ns:
            delta = math.atan2(math.sin(yaw - self.last_yaw),
                               math.cos(yaw - self.last_yaw))
            # Odometry resets/jumps cannot count as completed physical turns.
            elapsed = (stamp_ns - self.last_stamp_ns) / 1e9
            if elapsed > 0.5 or abs(delta) > max(0.12, elapsed * 1.5):
                self.invalid = True
            if not self.invalid:
                self.progress += self.direction * delta
            self.last_stamp_ns, self.last_yaw = stamp_ns, yaw
        return not self.invalid and self.progress >= self.angle - math.radians(3.0)

    def angular_velocity(self, maximum: float) -> float:
        if self.invalid or self.progress >= self.angle - math.radians(3.0):
            return 0.0
        return self.direction * min(abs(maximum), 0.45)
