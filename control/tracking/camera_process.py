"""Own native camera/MediaPipe resources in a process with bounded shutdown."""

from dataclasses import replace
import multiprocessing as mp
import queue
import signal
import threading
import time
import uuid
from .capture import CameraCapture, TrackingFrame


def _camera_main(frames, commands, stopped, session_id, calibration, camera):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    frames.cancel_join_thread()
    calibration_update = [None]

    def publish(frame):
        if stopped.is_set():
            return
        if frame.calibration is not None:
            calibration_update[0] = frame.calibration
        elif calibration_update[0] is not None:
            frame = replace(frame, calibration=calibration_update[0])
        try:
            frames.put_nowait(frame)
        except queue.Full:
            try:
                frames.get_nowait()
            except queue.Empty:
                pass
            try:
                frames.put_nowait(frame)
            except queue.Full:
                pass

    capture = CameraCapture(publish, calibration=calibration, camera=camera)
    capture.session_id = session_id
    capture.stop_event = stopped

    def receive_commands():
        while not stopped.is_set():
            try:
                name, value = commands.get(timeout=0.1)
            except queue.Empty:
                continue
            if name == "calibration":
                capture.calibration = value
                calibration_update[0] = None
            elif name == "calibrate":
                capture.request_calibration(value)
            elif name == "manual_calibrate":
                calibration_update[0] = None
                capture.request_manual_calibration(value)

    threading.Thread(target=receive_commands, daemon=True, name="camera-commands").start()
    capture._run()


class ProcessCameraCapture:
    def __init__(self, callback, *, calibration=None, camera=0, _target=_camera_main):
        context = mp.get_context("spawn")
        self.session_id = uuid.uuid4().hex
        self.callback = callback
        self._calibration = calibration
        self._frames = context.Queue(maxsize=1)
        self._commands = context.Queue()
        self._commands.cancel_join_thread()
        self._stopped = context.Event()
        self.process = context.Process(
            target=_target, args=(self._frames, self._commands, self._stopped,
                                  self.session_id, calibration, camera),
            name="realsense-tracking", daemon=True)
        self.thread = threading.Thread(target=self._relay, name="camera-relay", daemon=True)
        self.forced_shutdown = False
        self._started = False
        self._closed = False
        self.pending_manual_request_id = None

    @property
    def calibration(self):
        return self._calibration

    @calibration.setter
    def calibration(self, value):
        self._calibration = value
        if not self._closed:
            self._commands.put(("calibration", value))

    def request_calibration(self, orientation):
        if not self._closed:
            self._commands.put(("calibrate", orientation))

    def request_manual_calibration(self, frame, corners, orientation):
        if self._closed or frame.session_id != self.session_id:
            raise ValueError("相机采集会话已变化，请重新选取四角")
        if frame.image_bgr is None or frame.depth_m is None:
            raise ValueError("所选帧没有彩色图或对齐深度")
        request_id = uuid.uuid4().hex
        self.pending_manual_request_id = request_id
        self._commands.put(("manual_calibrate", {
            "request_id": request_id, "sequence": frame.sequence,
            "image_bgr": frame.image_bgr, "depth_m": frame.depth_m,
            "corners": corners, "orientation": orientation,
        }))
        return request_id

    def start(self):
        self.process.start()
        self._started = True
        self.thread.start()

    def _relay(self):
        while not self._stopped.is_set():
            try:
                frame = self._frames.get(timeout=0.1)
            except queue.Empty:
                if not self.process.is_alive():
                    message = f"相机进程已退出（退出码 {self.process.exitcode}），可重新开始跟踪"
                    self.callback(TrackingFrame(
                        0, time.perf_counter(), None, None, message,
                        session_id=self.session_id,
                        calibration_request_id=self.pending_manual_request_id,
                        calibration_error=message if self.pending_manual_request_id else None))
                    return
                continue
            if not self._stopped.is_set():
                self.callback(replace(frame, session_id=self.session_id))

    def stop(self, timeout=2.0):
        if self._closed:
            return
        self._stopped.set()
        if self._started:
            self.process.join(timeout=timeout)
            if self.process.is_alive():
                self.forced_shutdown = True
                self.process.terminate()
                self.process.join(timeout=1.0)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=1.0)
            if self.process.is_alive():
                raise RuntimeError("相机进程未能结束，不能重新打开设备")
            self.thread.join(timeout=0.3)
            self.process.close()
        self._frames.close()
        self._commands.close()
        self._closed = True
