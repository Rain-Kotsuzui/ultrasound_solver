"""Editable synthetic poses and deterministic ray/plane dragging in metres."""

import time
import uuid
import numpy as np

from .capture import TrackingFrame
from .mano import ManoHand

JOINT_NAMES = (
    "手腕", "拇指根部", "拇指 MCP", "拇指 IP", "拇指尖",
    "食指 MCP", "食指 PIP", "食指 DIP", "食指尖",
    "中指 MCP", "中指 PIP", "中指 DIP", "中指尖",
    "无名指 MCP", "无名指 PIP", "无名指 DIP", "无名指尖",
    "小指 MCP", "小指 PIP", "小指 DIP", "小指尖",
)


def ray_plane_point(near, far, origin, normal):
    """Intersect a display ray with a fixed plane; parallel rays cannot drag."""
    direction = np.asarray(far) - near
    denominator = np.dot(direction, normal)
    if abs(denominator) < 1e-10:
        return None
    return np.asarray(near) + direction * np.dot(np.asarray(origin) - near, normal) / denominator


class OfflinePose:
    def __init__(self):
        self.session_id = uuid.uuid4().hex
        self.sequence = 0
        self.hand = ManoHand()

    def set_joint(self, index, position, *, downstream=True, whole_hand=False):
        self.hand.set_joint(index, position, whole_hand=whole_hand)

    @property
    def points(self):
        return self.hand.points

    def reset(self):
        self.hand.reset()

    def animate(self, seconds):
        self.hand.animate(seconds)

    def frame(self):
        self.sequence += 1
        return TrackingFrame(self.sequence, time.perf_counter(), self.points.copy(), None,
                             "离线 MANO · 固定骨架 / 关节限幅 · 硬件发送关闭", True,
                             session_id=self.session_id, vertices=self.hand.vertices.copy(),
                             faces=self.hand.faces.copy(),
                             joint_angles=self.hand.angles.copy(),
                             reconstruction="授权 MANO_RIGHT · 固定形状 · 关节限幅 · 封闭腕口")
