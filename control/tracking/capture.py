"""Camera acquisition and upstream hand recognition, independent of the GUI."""

from dataclasses import dataclass, replace
from pathlib import Path
import json
import threading
import time
import uuid
import numpy as np

from .geometry import demo_landmarks, validate_landmarks, vendor_to_solver
from .vendor import tracker
from .depth_preview import depth_fractions
from .manual_calibration import manual_board_pose


@dataclass
class TrackingFrame:
    sequence: int
    captured_at: float
    landmarks: np.ndarray | None
    image_bgr: np.ndarray | None
    message: str
    demo: bool = False
    calibration: dict | None = None
    session_id: str = ""
    vertices: np.ndarray | None = None
    faces: np.ndarray | None = None
    reconstruction: str | None = None
    joint_angles: np.ndarray | None = None
    depth_m: np.ndarray | None = None
    hand_depth_fractions: tuple[float, float] | None = None
    calibration_request_id: str | None = None
    calibration_error: str | None = None


def load_calibration(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        tracker().validate_calibration(data, "index_tip")
    except SystemExit as exc:
        raise ValueError(str(exc)) from exc
    return data


def landmarks_from_depth(observation, source, calibration):
    """Require metric depth for every landmark; never infer height from RGB alone."""
    upstream = tracker()
    try:
        rotation, translation = upstream.validate_calibration(calibration, "index_tip")
    except SystemExit as exc:
        raise ValueError(str(exc)) from exc
    if calibration.get("serial") != source.serial:
        raise ValueError("相机序列号与标定不符")
    if calibration.get("rotation", "none") != source.rotation:
        raise ValueError("相机画面旋转与标定不符")
    coordinates = []
    for pixel in observation.landmarks:
        position = source.point_3d(pixel, observation.mask)
        if position is None:
            raise ValueError("关键点深度缺失，当前帧不参与 BEM")
        coordinates.append(position)
    camera = np.asarray(coordinates, dtype=float)
    return validate_landmarks(vendor_to_solver(camera @ rotation.T + translation))


class CameraCapture:
    def __init__(self, callback, *, demo=False, calibration=None, camera=0):
        self.session_id = uuid.uuid4().hex
        self.callback = lambda frame: callback(replace(frame, session_id=self.session_id))
        self.demo = demo
        self.calibration = calibration
        self.camera = camera
        self.stop_event = threading.Event()
        self.calibrate_event = threading.Event()
        self.orientation = "right-up"
        self.manual_request = None
        self.manual_lock = threading.Lock()
        self.manual_result_id = None
        self.manual_error = None
        self.thread = threading.Thread(target=self._run, name="hand-camera", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def request_calibration(self, orientation):
        self.orientation = orientation
        self.manual_result_id = None
        self.manual_error = None
        self.calibrate_event.set()

    def request_manual_calibration(self, request):
        with self.manual_lock:
            self.manual_request = request

    def _run(self):
        source, detector = None, None
        start = time.perf_counter()
        sequence = 0
        upstream = tracker()
        filter_ = upstream.OneEuro(min_cutoff=1.5, beta=0.02)
        previous_time = start
        candidate = None
        stable = 0
        try:
            if not self.demo:
                source, _ = upstream.open_source(self.camera, realsense=True, depth=True)
                detector = upstream.PalmDetector()
            while not self.stop_event.is_set():
                stamp = time.perf_counter()
                sequence += 1
                if self.demo:
                    self.callback(TrackingFrame(sequence, stamp, demo_landmarks(stamp-start),
                                                None, "离线演示 · 合成手部关键点", True))
                    self.stop_event.wait(1 / 12)
                    continue
                with self.manual_lock:
                    manual, self.manual_request = self.manual_request, None
                if manual is None:
                    ok, image = source.read()
                else:
                    ok, image = True, manual["image_bgr"]
                if not ok:
                    self.callback(TrackingFrame(
                        sequence, stamp, None, None, "等待相机帧",
                        calibration_request_id=self.manual_result_id,
                        calibration_error=self.manual_error))
                    self.stop_event.wait(0.03)
                    continue
                depth = (manual["depth_m"] if manual is not None else getattr(source, "depth_m", None))
                depth = depth.copy() if depth is not None else None

                def emit_camera(landmarks, message, *, calibration=None, hand_depth=None):
                    self.callback(TrackingFrame(
                        sequence, stamp, landmarks, image, message, calibration=calibration,
                        depth_m=depth, hand_depth_fractions=hand_depth,
                        calibration_request_id=self.manual_result_id, calibration_error=self.manual_error))

                if manual is not None:
                    self.calibrate_event.clear()
                    stable, candidate = 0, None
                    filter_.reset()
                    self.manual_result_id = manual["request_id"]
                    self.manual_error = None
                    try:
                        data, image = manual_board_pose(
                            source, manual["image_bgr"], manual["depth_m"], manual["corners"],
                            manual["orientation"])
                        depth = manual["depth_m"]
                        data["manual_frame_sequence"] = manual["sequence"]
                        self.calibration = data
                        emit_camera(None, f"手动四边形标定完成 · 冻结帧 #{manual['sequence']}",
                                    calibration=data)
                    except (ValueError, SystemExit) as exc:
                        self.manual_error = f"手动标定失败：{exc}"
                        emit_camera(None, self.manual_error)
                    continue
                if self.calibrate_event.is_set():
                    try:
                        data, grid = upstream.board_pose_from_frame(source, image, self.orientation)
                        stable = stable + 1 if upstream.board_poses_agree(candidate, data) else 1
                        candidate = data
                        image = upstream.draw_board_pose(image, grid, self.orientation, data)
                        if stable >= 3:
                            self.calibration = data
                            self.calibrate_event.clear()
                            emit_camera(None, "阵列标定完成", calibration=data)
                        else:
                            emit_camera(None, f"标定稳定帧 {stable}/3")
                    except (ValueError, SystemExit) as exc:
                        stable, candidate = 0, None
                        emit_camera(None, str(exc))
                    continue
                observation = detector.detect(image)
                if observation is None:
                    filter_.reset()
                    emit_camera(None, "未检测到手")
                    continue
                image = upstream.draw_hand_observation(image, observation, "palm")
                hand_depth = depth_fractions(depth, observation.mask) if depth is not None else None
                try:
                    if self.calibration is None:
                        raise ValueError("已识别手部；请先加载或执行三维阵列标定")
                    points = landmarks_from_depth(observation, source, self.calibration)
                    dt = stamp - previous_time
                    filtered = filter_(points.reshape(-1), dt).reshape(21, 3)
                    previous_time = stamp
                    emit_camera(filtered, "MediaPipe + RealSense · 21 个三维关键点", hand_depth=hand_depth)
                except ValueError as exc:
                    filter_.reset()
                    emit_camera(None, str(exc), hand_depth=hand_depth)
        except (Exception, SystemExit) as exc:
            self.callback(TrackingFrame(sequence + 1, time.perf_counter(), None, None,
                                        f"相机错误：{exc}"))
        finally:
            try:
                if source is not None:
                    source.release()
            finally:
                if detector is not None:
                    detector.close()
