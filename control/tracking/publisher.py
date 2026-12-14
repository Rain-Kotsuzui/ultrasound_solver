"""Explicitly enabled HTTP phase streaming with loss and stale-frame shutdown."""

import threading
import time
import numpy as np
from control.sonicsurface.client import request_json


class PhasePublisher:
    def __init__(self, callback, url="http://127.0.0.1:8769", max_age=0.35):
        self.callback = callback
        self.url = url
        self.max_age = max_age
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stopped = threading.Event()
        self.latest = None
        self.active = False
        self.last_sequence = None
        self.thread = threading.Thread(target=self._run, daemon=True, name="twin-http")
        self.thread.start()

    def submit(self, result):
        if result.demo or result.phases is None:
            raise ValueError("演示帧或无相位帧不能用于硬件发送")
        if time.perf_counter() - result.captured_at > self.max_age:
            return
        with self.lock:
            self.latest = result
        self.wake.set()

    def off(self):
        with self.lock:
            self.latest = None
        self.wake.set()

    def close(self):
        self.off()
        self.stopped.set()
        self.wake.set()
        self.thread.join(timeout=1.5)

    def _run(self):
        try:
            while not self.stopped.is_set():
                self.wake.wait(0.05)
                self.wake.clear()
                with self.lock:
                    result = self.latest
                valid = result is not None and time.perf_counter() - result.captured_at <= self.max_age
                try:
                    if not valid:
                        if self.active:
                            request_json(self.url, "POST", "/v1/off", {"source": "digital-twin:lost"},
                                         timeout=0.5)
                            self.active = False
                            self.last_sequence = None
                            self.callback("已停止：跟踪丢失或相位过期")
                        continue
                    if result.sequence == self.last_sequence:
                        continue
                    self.active = True
                    response = request_json(self.url, "POST", "/v1/pattern",
                                            {"phases_rad": np.asarray(result.phases).tolist(),
                                             "source": f"digital-twin:{result.sequence}"}, timeout=0.5)
                    self.last_sequence = result.sequence
                    self.callback("已发送硬件" if response.get("transmitted") else "服务已接收（dry-run）")
                except (ValueError, RuntimeError, OSError) as exc:
                    with self.lock:
                        self.latest = None
                    self.callback(f"服务错误：{exc}")
        finally:
            if self.active:
                try:
                    request_json(self.url, "POST", "/v1/off", {"source": "digital-twin:close"}, timeout=0.5)
                except (RuntimeError, OSError):
                    pass
