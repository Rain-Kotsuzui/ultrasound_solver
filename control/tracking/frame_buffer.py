"""Single camera frame shared by the acquisition and GUI threads."""

from dataclasses import replace
import threading


class LatestFrameBuffer:
    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
        self.overwritten = 0

    def put(self, frame):
        with self._lock:
            previous = self._frame
            if previous is not None:
                self.overwritten += 1
                if (frame.calibration is None and previous.calibration is not None
                        and previous.session_id == frame.session_id):
                    frame = replace(frame, calibration=previous.calibration)
            self._frame = frame

    def take(self):
        with self._lock:
            frame, self._frame = self._frame, None
            return frame

    def clear(self):
        with self._lock:
            self._frame = None
            self.overwritten = 0
