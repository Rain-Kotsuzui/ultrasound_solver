"""Integrated hand tracking, built-in BEM and SonicSurface digital twin."""

from __future__ import annotations
import argparse
import json
import os
import signal
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.environ.setdefault("QT_API", "pyside6")

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyvista as pv
from pyvistaqt import QtInteractor

from control.realtime_gui import EMITTER_CENTERS
from control.tracking.capture import load_calibration
from control.tracking.camera_process import ProcessCameraCapture
from control.tracking.bem_bridge import BemTwinWorker
from control.tracking.geometry import CHAINS, fingertip_target
from control.tracking.offline import OfflinePose, JOINT_NAMES, ray_plane_point
from control.tracking.publisher import PhasePublisher
from control.tracking.field import air_grid, array_cube
from control.tracking.depth_preview import depth_rgb, depth_fractions
from control.tracking.frame_buffer import LatestFrameBuffer
from control.tracking.corner_picker import CornerCalibrationDialog


class Signals(QtCore.QObject):
    camera = QtCore.Signal(object)
    solved = QtCore.Signal(object)
    service = QtCore.Signal(str)
    field = QtCore.Signal(object)


class DigitalTwinWindow(QtWidgets.QMainWindow):
    def __init__(self, *, demo=False, calibration=None, max_faces=1800):
        super().__init__()
        self.setWindowTitle("SonicSurface · MANO 手部数字孪生 / BEM" if demo
                            else "SonicSurface · 手部数字孪生 / BEM")
        self.resize(1380, 860)
        self.demo = demo
        self.calibration = calibration
        self.capture = None
        self.result = None
        self.displayed_phase_sequence = None
        self.field_result = None
        self.field_grid = None
        self.last_frame_at = 0.0
        self.tracking_valid = False
        self.closing = False
        self.solve_count = 0
        self.minimum_sequence = 0
        self.offline = None
        self.drag = None
        self.camera_frames = LatestFrameBuffer()
        self.last_camera_frame = None
        self.manual_selecting = False
        self.pending_manual_id = None
        self.manual_dialog = None
        self.signals = Signals()
        self.signals.solved.connect(self.on_solved)
        self.signals.service.connect(self.on_service)
        self.signals.field.connect(self.on_field)
        self.publisher = PhasePublisher(self.signals.service.emit)
        self.worker = BemTwinWorker(self.signals.solved.emit, EMITTER_CENTERS, max_faces=max_faces,
                                    field_callback=self.signals.field.emit)
        self.build_ui()
        self.build_scene()
        self.edit_timer = QtCore.QTimer(self)
        self.edit_timer.setSingleShot(True)
        self.edit_timer.timeout.connect(self.submit_offline)
        self.animation_timer = QtCore.QTimer(self)
        self.animation_timer.timeout.connect(self.animate_pose)
        self.animation_timer.setInterval(150)
        self.plotter.interactor.setMouseTracking(True)
        self.plotter.interactor.installEventFilter(self)
        self.watchdog = QtCore.QTimer(self)
        self.watchdog.timeout.connect(self.check_age)
        self.watchdog.start(100)
        self.camera_timer = QtCore.QTimer(self)
        self.camera_timer.timeout.connect(self.consume_camera_frame)
        self.camera_timer.start(66)  # Up to 15 previews/s; never queue old Qt frame signals.

    def build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)
        sidebar = QtWidgets.QWidget()
        sidebar.setFixedWidth(340)
        controls = QtWidgets.QVBoxLayout(sidebar)
        title = QtWidgets.QLabel("手部数字孪生")
        title.setStyleSheet("font-size:24px;font-weight:600")
        controls.addWidget(title)
        controls.addWidget(QtWidgets.QLabel("MediaPipe / 深度跟踪 → 表面重建 → 内置 BEM"))
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(["RealSense 实时深度", "离线 MANO（关节约束）"])
        self.mode.setCurrentIndex(1 if self.demo else 0)
        controls.addWidget(self.mode)
        buttons = QtWidgets.QHBoxLayout()
        self.start_button = QtWidgets.QPushButton("开始跟踪")
        self.start_button.clicked.connect(self.start_tracking)
        self.stop_button = QtWidgets.QPushButton("停止")
        self.stop_button.clicked.connect(self.stop_tracking)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        controls.addLayout(buttons)
        field_group = QtWidgets.QGroupBox("振幅场 / Level set")
        field_form = QtWidgets.QFormLayout(field_group)
        self.field_enabled = QtWidgets.QCheckBox("显示 BEM 振幅等值面")
        self.field_enabled.setChecked(self.demo)
        self.field_enabled.toggled.connect(self.field_visibility_changed)
        field_form.addRow(self.field_enabled)
        self.field_level = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.field_level.setRange(10, 95)
        self.field_level.setValue(50)
        self.field_level.setSingleStep(1)
        self.field_level.setPageStep(5)
        self.field_level.setMinimumWidth(130)
        self.field_level.setToolTip("拖动调整等值面阈值，占本次采样峰值的百分比")
        self.field_level_value = QtWidgets.QLabel("50%")
        self.field_level_value.setMinimumWidth(40)
        self.field_level.valueChanged.connect(
            lambda value: self.field_level_value.setText(f"{value}%"))
        self.field_level.valueChanged.connect(self.draw_field)
        level_controls = QtWidgets.QHBoxLayout()
        level_controls.addWidget(self.field_level, 1)
        level_controls.addWidget(self.field_level_value)
        field_form.addRow("等值面 / 采样峰值", level_controls)
        self.field_slice = QtWidgets.QCheckBox("显示焦点高度的 XY 振幅切片")
        self.field_slice.toggled.connect(self.draw_field)
        field_form.addRow(self.field_slice)
        origin, spacing, dimensions = array_cube(EMITTER_CENTERS)
        self.field_label = QtWidgets.QLabel(
            f"阵列上方 {(dimensions[0]-1)*spacing*1000:.0f} mm 正方体 · 等待场计算")
        self.field_label.setWordWrap(True)
        field_form.addRow(self.field_label)
        controls.addWidget(field_group)
        self.edit_group = QtWidgets.QGroupBox("离线关节 / 焦点编辑")
        edit = QtWidgets.QFormLayout(self.edit_group)
        self.selection = QtWidgets.QComboBox()
        self.selection.addItems([f"{i:02d} · {name}" for i, name in enumerate(JOINT_NAMES)] + ["焦点"])
        self.selection.setCurrentIndex(8)
        self.selection.currentIndexChanged.connect(self.selection_changed)
        edit.addRow("选择", self.selection)
        self.drag_plane = QtWidgets.QComboBox()
        self.drag_plane.addItems(["XY（高度固定）", "XZ（Y 固定）", "YZ（X 固定）", "屏幕平面"])
        self.drag_plane.setCurrentIndex(3)
        edit.addRow("拖动平面", self.drag_plane)
        self.downstream = QtWidgets.QCheckBox("MANO 固定骨架 · 关节角限幅")
        self.downstream.setChecked(True)
        self.downstream.setEnabled(False)
        edit.addRow(self.downstream)
        self.whole_hand = QtWidgets.QCheckBox("平移整只手")
        edit.addRow(self.whole_hand)
        self.constraint_label = QtWidgets.QLabel("固定手形和骨长；拖动求可达姿态。\n掌指根部固定于掌面，拖动时转动手指。")
        self.constraint_label.setWordWrap(True)
        edit.addRow(self.constraint_label)
        self.joint_coordinates = []
        for axis in "XYZ":
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(-1e12 if axis == "Z" else -50, 1e12 if axis == "Z" else 350)
            spin.setDecimals(1)
            spin.setSingleStep(1)
            spin.valueChanged.connect(self.joint_coordinate_changed)
            self.joint_coordinates.append(spin)
            edit.addRow(f"{axis} (mm)", spin)
        self.animation = QtWidgets.QCheckBox("自动演示手形变化（编辑时暂停）")
        self.animation.toggled.connect(self.animation_changed)
        edit.addRow(self.animation)
        reset = QtWidgets.QPushButton("重置 MANO 手形")
        reset.clicked.connect(self.reset_pose)
        edit.addRow(reset)
        hint = QtWidgets.QLabel("左键点选青色关节 / 红色焦点并拖动。\n空白处拖动旋转视角，滚轮缩放。")
        hint.setWordWrap(True)
        edit.addRow(hint)
        self.edit_group.setEnabled(False)
        controls.addWidget(self.edit_group)
        group = QtWidgets.QGroupBox("阵列与相机标定")
        self.calibration_group = group
        form = QtWidgets.QVBoxLayout(group)
        self.orientation = QtWidgets.QComboBox()
        self.orientation.addItems(["right-up", "left-up", "right-down", "left-down",
                                   "up-right", "down-right", "up-left", "down-left"])
        form.addWidget(self.orientation)
        load = QtWidgets.QPushButton("加载同学的三维标定 JSON")
        self.load_calibration_button = load
        load.clicked.connect(self.load_calibration_file)
        form.addWidget(load)
        calibrate = QtWidgets.QPushButton("标定当前阵列（移开手）")
        self.auto_calibration_button = calibrate
        calibrate.clicked.connect(self.calibrate)
        form.addWidget(calibrate)
        self.manual_calibration_button = QtWidgets.QPushButton("手动四边形标定（选四角）")
        self.manual_calibration_button.clicked.connect(self.manual_calibrate)
        form.addWidget(self.manual_calibration_button)
        self.calibration_label = QtWidgets.QLabel("已加载标定" if self.calibration else "尚未标定")
        self.calibration_label.setWordWrap(True)
        form.addWidget(self.calibration_label)
        controls.addWidget(group)
        group = QtWidgets.QGroupBox("焦点")
        form = QtWidgets.QFormLayout(group)
        self.follow = QtWidgets.QCheckBox("跟随食指尖部（朝阵列表面外约 3 mm）")
        self.follow.setChecked(True)
        form.addRow(self.follow)
        self.coordinates = []
        for label, initial in zip(["X (mm)", "Y (mm)", "Z (mm)"], [80, 80, 90]):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(-50 if label != "Z (mm)" else 20, 350)
            spin.setValue(initial)
            spin.setSingleStep(2)
            self.coordinates.append(spin)
            form.addRow(label, spin)
        controls.addWidget(group)
        self.follow.toggled.connect(self.target_changed)
        for spin in self.coordinates:
            spin.valueChanged.connect(self.target_changed)
        self.stream = QtWidgets.QCheckBox("发送实时 BEM 相位至控制服务")
        self.stream.setEnabled(not self.demo)
        self.stream.toggled.connect(self.streaming_changed)
        controls.addWidget(self.stream)
        self.service_url = QtWidgets.QLineEdit("http://127.0.0.1:8769")
        controls.addWidget(self.service_url)
        self.service_label = QtWidgets.QLabel("硬件发送关闭")
        self.service_label.setWordWrap(True)
        controls.addWidget(self.service_label)
        export = QtWidgets.QPushButton("保存当前数字孪生帧")
        export.clicked.connect(self.export_frame)
        controls.addWidget(export)
        controls.addStretch()
        self.tracking_label = QtWidgets.QLabel("尚未开始")
        self.tracking_label.setWordWrap(True)
        self.solve_label = QtWidgets.QLabel("等待手部几何 · BEM 首次运算需要预热")
        self.solve_label.setWordWrap(True)
        controls.addWidget(self.tracking_label)
        controls.addWidget(self.solve_label)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(sidebar)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(360)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        layout.addWidget(scroll)
        viewport = QtWidgets.QWidget()
        view_layout = QtWidgets.QVBoxLayout(viewport)
        self.camera_panel = QtWidgets.QWidget()
        camera_layout = QtWidgets.QVBoxLayout(self.camera_panel)
        camera_layout.setContentsMargins(0, 0, 0, 0)
        previews = QtWidgets.QHBoxLayout()
        for title, attribute in (("彩色 / 手部检测", "video"), ("对齐深度 / 缺失检测", "depth_video")):
            column = QtWidgets.QVBoxLayout()
            column.addWidget(QtWidgets.QLabel(title))
            preview = QtWidgets.QLabel("等待相机帧")
            preview.setFixedHeight(200)
            preview.setMinimumWidth(240)
            preview.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            preview.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            preview.setStyleSheet("background:#182534;color:#b4c3d3;border-radius:8px")
            setattr(self, attribute, preview)
            column.addWidget(preview)
            previews.addLayout(column, 1)
        camera_layout.addLayout(previews)
        self.depth_label = QtWidgets.QLabel("等待深度帧")
        self.depth_label.setWordWrap(True)
        camera_layout.addWidget(self.depth_label)
        legend = QtWidgets.QLabel("固定色标 70–500 mm：暖色近 / 冷色远 · 洋红：深度缺失 · 灰色：超出跟踪深度范围")
        legend.setWordWrap(True)
        camera_layout.addWidget(legend)
        self.camera_panel.setVisible(not self.demo)
        view_layout.addWidget(self.camera_panel)
        self.scene_label = QtWidgets.QLabel("阵列坐标：X/Y 平面，Z 为高度 · 单位 m")
        view_layout.addWidget(self.scene_label)
        self.plotter = QtInteractor(viewport)
        view_layout.addWidget(self.plotter.interactor)
        note = QtWidgets.QLabel("青色：跟踪关键点  |  银色：近似闭合手部表面  |  红色：焦点  |  阵元颜色：BEM 相位")
        note.setWordWrap(True)
        view_layout.addWidget(note)
        layout.addWidget(viewport, 1)
        self.setStyleSheet(
            "QWidget{font-family:'Microsoft YaHei';font-size:12px;color:#18324c;background:#eef2f5;}"
            "QLabel{background:transparent;}"
            "QMainWindow,QWidget#central{background:#eef2f5;}"
            "QPushButton{padding:8px;border:1px solid #b4c3d3;border-radius:5px;background:white;}"
            "QPushButton:disabled{color:#7c8c9a;background:#e6ebf0;}"
            "QComboBox,QDoubleSpinBox,QLineEdit{background:white;color:#18324c;"
            "border:1px solid #b4c3d3;border-radius:4px;padding:5px;}"
            "QComboBox:disabled{color:#7c8c9a;}"
            "QCheckBox,QGroupBox{color:#18324c;}"
            "QCheckBox:disabled{color:#7c8c9a;}"
            "QGroupBox{font-weight:600;margin-top:10px;padding-top:12px;}"
            "QLabel{color:#18324c;}")

    def build_scene(self):
        self.plotter.set_background("#182534")
        self.plotter.add_axes()
        self.plotter.add_mesh(pv.Box(bounds=(-0.012, 0.172, -0.012, 0.175, -0.006, -0.002)),
                              color="#34495e", name="board")
        points = pv.PolyData(EMITTER_CENTERS)
        points["phase"] = np.zeros(256)
        cylinder = pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1),
                               radius=0.0045, height=0.002, resolution=16)
        self.emitter_vertices = cylinder.n_points
        self.emitters = points.glyph(geom=cylinder, orient=False, scale=False)
        self.plotter.add_mesh(self.emitters, scalars="phase", cmap="hsv", clim=[0, 2*np.pi],
                              name="emitters", scalar_bar_args={"title": "BEM phase (rad)",
                              "color": "#dfe8f0", "width": 0.6, "position_x": 0.25,
                              "position_y": 0.035, "title_font_size": 13, "label_font_size": 12})
        self.plotter.add_mesh(pv.Plane(center=(0.08, 0.08, -0.007), direction=(0, 0, 1),
                                      i_size=0.24, j_size=0.24), color="#223247", opacity=0.4)
        self.plotter.camera_position = [(0.36, -0.32, 0.30), (0.08, 0.09, 0.075), (0, 0, 1)]
        origin, spacing, dimensions = array_cube(EMITTER_CENTERS)
        end = origin + spacing*(np.array(dimensions)-1)
        self.plotter.add_mesh(pv.Box(bounds=np.column_stack([origin, end]).ravel()),
                              style="wireframe", color="#87adc6", line_width=1.5,
                              opacity=0.55, name="field_bounds", reset_camera=False)
        self.plotter.add_text("Live hand / 256 emitters / BEM", position="upper_left",
                              color="white", font_size=11, name="caption")
        self.plotter.render()

    def start_tracking(self):
        self.stop_tracking()
        self.demo = self.mode.currentIndex() == 1
        self.stream.setEnabled(not self.demo)
        self.mode.setEnabled(False)
        self.start_button.setEnabled(False)
        self.minimum_sequence = 0
        self.edit_group.setEnabled(self.demo)
        self.camera_panel.setVisible(not self.demo)
        self.calibration_group.setVisible(not self.demo)
        if self.demo:
            try:
                import torch
                # Small CPU MANO batches avoid the overhead of a large thread pool.
                torch.set_num_threads(1)
                self.offline = OfflinePose()
            except Exception as exc:
                self.stop_tracking()
                self.solve_label.setText(f"MANO 模型加载失败：{exc}")
                return
            self.selection_changed()
            self.submit_offline()
            self.animation_changed(self.animation.isChecked())
        else:
            self.capture = ProcessCameraCapture(self.queue_camera_frame, calibration=self.calibration)
            self.capture.start()
        self.tracking_label.setText("启动离线演示" if self.demo else "正在打开 RealSense")

    def stop_tracking(self):
        self.edit_timer.stop()
        self.animation_timer.stop()
        self.offline = None
        self.drag = None
        self.edit_group.setEnabled(False)
        if self.capture is not None:
            self.capture.stop()
            if self.capture.forced_shutdown:
                print("相机原生组件关闭超时，已结束相机进程并释放设备。", flush=True)
            self.capture = None
        self.camera_frames.clear()
        self.last_camera_frame = None
        self.pending_manual_id = None
        self.manual_selecting = False
        self.set_calibration_busy(False)
        self.worker.invalidate()
        self.publisher.off()
        self.stream.setChecked(False)
        self.tracking_valid = False
        self.result = None
        self.last_frame_at = 0.0
        self.clear_camera("采集已停止")
        self.mode.setEnabled(True)
        self.start_button.setEnabled(True)
        self.clear_hand()
        self.tracking_label.setText("已停止")

    def clear_hand(self):
        for name in ("hand", "skeleton", "landmarks", "target", "selected", "field_iso", "field_slice"):
            self.plotter.remove_actor(name, render=False)
        self.emitters["phase"] = np.zeros(self.emitters.n_points)
        self.displayed_phase_sequence = None
        self.field_result = None
        self.field_grid = None
        self.field_label.setText("振幅场等待新 BEM 帧")
        self.plotter.render()

    @property
    def active_session(self):
        source = self.offline if self.offline is not None else self.capture
        return source.session_id if source is not None else None

    def current_target(self):
        if self.follow.isChecked() and self.offline is not None:
            hand = self.offline.hand
            mesh = pv.PolyData(hand.vertices,
                               np.c_[np.full(len(hand.faces), 3), hand.faces].ravel())
            return fingertip_target(self.offline.points, mesh=mesh)
        frame = getattr(self, "last_camera_frame", None)
        if self.follow.isChecked() and frame is not None and frame.landmarks is not None:
            return fingertip_target(frame.landmarks)
        return np.array([s.value() for s in self.coordinates]) / 1000

    def selected_position(self):
        if self.selection.currentIndex() == 21:
            return self.current_target()
        return self.offline.points[self.selection.currentIndex()].copy()

    def selection_changed(self, *_):
        if self.offline is None:
            return
        position = self.selected_position()
        for spin, value in zip(self.joint_coordinates, position * 1000):
            blocker = QtCore.QSignalBlocker(spin)
            spin.setMinimum(20 if spin is self.joint_coordinates[2] and self.selection.currentIndex() == 21
                            else -1e12 if spin is self.joint_coordinates[2] else -50)
            spin.setValue(float(value))
            del blocker
        self.plotter.add_mesh(pv.Sphere(radius=0.0055, center=position), color="#ffc857",
                              opacity=0.75, name="selected", render=False)
        self.plotter.render()

    def joint_coordinate_changed(self, *_):
        if self.offline is not None:
            self.edit_selected(np.array([s.value() for s in self.joint_coordinates]) / 1000)

    def edit_selected(self, position):
        if self.offline is None:
            return
        self.animation.setChecked(False)
        try:
            if self.selection.currentIndex() == 21:
                position = np.asarray(position, float)
                if position.shape != (3,) or not np.isfinite(position).all() or position[2] < 0.02:
                    raise ValueError("焦点高度必须至少 20 mm")
                # Block signals to apply all three coordinates as one revision.
                blockers = [QtCore.QSignalBlocker(widget) for widget in [self.follow, *self.coordinates]]
                self.follow.setChecked(False)
                for spin, value in zip(self.coordinates, position * 1000):
                    spin.setValue(float(value))
                del blockers
            else:
                self.offline.set_joint(self.selection.currentIndex(), position,
                                       downstream=self.downstream.isChecked(),
                                       whole_hand=self.whole_hand.isChecked())
            self.queue_offline()
            if self.selection.currentIndex() != 21:
                error = self.offline.hand.last_target_error * 1000
                self.constraint_label.setText(f"骨长固定 · 关节角限幅\n拖动目标与可达点相差 {error:.1f} mm")
        except ValueError as exc:
            self.solve_label.setText(str(exc))
        self.selection_changed()

    def queue_offline(self):
        if self.offline is None:
            return
        self.worker.invalidate()
        # Reject even a completed result already queued in the Qt signal loop.
        self.minimum_sequence = self.offline.sequence + 1
        self.result = None
        self.plotter.remove_actor("hand", render=False)
        self.draw_pose(self.offline.points, self.current_target())
        self.selection_changed()
        phase_note = (f"阵元保留帧 #{self.displayed_phase_sequence} 的相位"
                      if self.displayed_phase_sequence is not None else "尚无已求解相位")
        self.scene_label.setText(f"离线编辑预览 · {phase_note} · 等待新 BEM 结果")
        if self.field_result is not None:
            self.field_label.setText(f"振幅图保留帧 #{self.field_result.sequence} · 等待新场")
        self.solve_label.setText("手形 / 焦点已修改 · 正在重新求解")
        self.edit_timer.start(60)

    def submit_offline(self):
        if self.offline is not None:
            self.on_frame(self.offline.frame())

    def target_changed(self, *_):
        if self.offline is not None:
            self.queue_offline()

    def reset_pose(self):
        if self.offline is not None:
            self.animation.setChecked(False)
            self.offline.reset()
            self.queue_offline()

    def animation_changed(self, enabled):
        if enabled and self.offline is not None:
            self.animation_started = time.perf_counter()
            self.animation_timer.start()
        else:
            self.animation_timer.stop()

    def animate_pose(self):
        if self.offline is not None:
            self.offline.animate(time.perf_counter() - self.animation_started)
            # Animation uses the latest-frame queue, without canceling every in-flight solve.
            self.selection_changed()
            self.submit_offline()

    def display_position(self, position):
        renderer = self.plotter.renderer
        renderer.SetWorldPoint(*position, 1)
        renderer.WorldToDisplay()
        x, y, _ = renderer.GetDisplayPoint()
        width, height = self.plotter.render_window.GetSize()
        widget = self.plotter.interactor
        return np.array([x * widget.width() / width, (height - y) * widget.height() / height])

    def mouse_plane_position(self, position, origin, normal):
        renderer = self.plotter.renderer
        width, height = self.plotter.render_window.GetSize()
        widget = self.plotter.interactor
        x = position.x() * width / widget.width()
        y = height - position.y() * height / widget.height()
        ray = []
        for depth in (0, 1):
            renderer.SetDisplayPoint(x, y, depth)
            renderer.DisplayToWorld()
            world = np.array(renderer.GetWorldPoint())
            ray.append(world[:3] / world[3])
        return ray_plane_point(*ray, origin, normal)

    def eventFilter(self, watched, event):
        if self.offline is None or watched is not self.plotter.interactor:
            return super().eventFilter(watched, event)
        kind = event.type()
        if kind == QtCore.QEvent.Type.MouseButtonPress and event.button() == QtCore.Qt.MouseButton.LeftButton:
            candidates = np.vstack([self.offline.points, self.current_target()])
            pixels = np.array([self.display_position(p) for p in candidates])
            cursor = np.array([event.position().x(), event.position().y()])
            distances = np.linalg.norm(pixels - cursor, axis=1)
            index = int(np.argmin(distances))
            if distances[index] <= 16:
                self.animation.setChecked(False)
                self.selection.setCurrentIndex(index)
                origin = candidates[index].copy()
                normals = ([0, 0, 1], [0, 1, 0], [1, 0, 0],
                           self.plotter.camera.GetDirectionOfProjection())
                normal = np.array(normals[self.drag_plane.currentIndex()], float)
                anchor = self.mouse_plane_position(event.position(), origin, normal)
                if anchor is not None:
                    self.drag = (origin, normal, anchor)
                    self.plotter.interactor.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
                    return True
        elif kind == QtCore.QEvent.Type.MouseMove and self.drag is not None:
            origin, normal, anchor = self.drag
            point = self.mouse_plane_position(event.position(), origin, normal)
            if point is not None:
                self.edit_selected(origin + point - anchor)
            return True
        elif kind == QtCore.QEvent.Type.MouseButtonRelease and self.drag is not None:
            self.drag = None
            self.plotter.interactor.unsetCursor()
            if self.edit_timer.isActive():
                self.edit_timer.stop()
                self.submit_offline()
            return True
        return super().eventFilter(watched, event)

    def load_calibration_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择三维标定", str(ROOT), "JSON (*.json)")
        if not path:
            return
        try:
            self.calibration = load_calibration(path)
            if self.capture:
                self.capture.calibration = self.calibration
            self.calibration_label.setText(f"已加载：{Path(path).name}")
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "标定文件", str(exc))

    def calibrate(self):
        if not self.capture or self.demo:
            self.calibration_label.setText("先启动 RealSense 模式，再标定阵列")
            return
        self.worker.invalidate()
        self.publisher.off()
        self.capture.request_calibration(self.orientation.currentText())
        self.calibration_label.setText("识别阵列网格中，请移开手并确认所选阵列轴向")

    def queue_camera_frame(self, frame):
        # This runs in the relay thread. Widgets are touched only by the GUI timer.
        if not self.closing and frame.session_id == self.active_session:
            self.camera_frames.put(frame)

    def set_calibration_busy(self, busy):
        for widget in (self.load_calibration_button, self.auto_calibration_button,
                       self.manual_calibration_button, self.orientation):
            widget.setEnabled(not busy)

    def manual_calibrate(self):
        frame = self.last_camera_frame
        if self.capture is None or self.demo:
            self.calibration_label.setText("请先启动 RealSense 模式，再手动选四角")
            return
        if (frame is None or frame.session_id != self.active_session
                or frame.depth_m is None or time.perf_counter()-frame.captured_at > 0.5):
            self.calibration_label.setText("暂无新鲜的彩色 / 深度帧，请等待相机画面")
            return
        self.manual_selecting = True
        self.set_calibration_busy(True)
        self.worker.invalidate()
        self.publisher.off()
        self.tracking_valid = False
        self.result = None
        self.clear_hand()
        orientation = self.orientation.currentText()
        dialog = CornerCalibrationDialog(frame, orientation, self)
        self.manual_dialog = dialog
        try:
            accepted = dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
            selected_corners = list(dialog.picker.points)
        finally:
            self.manual_selecting = False
            self.manual_dialog = None
            dialog.deleteLater()
        if self.closing or self.capture is None:
            return
        if not accepted:
            self.set_calibration_busy(False)
            self.calibration_label.setText("已取消手动标定 · 保留原标定")
            return
        try:
            self.pending_manual_id = self.capture.request_manual_calibration(
                frame, selected_corners, orientation)
            self.calibration_label.setText("正在使用所选四角及冻结深度计算三维标定")
        except ValueError as exc:
            self.pending_manual_id = None
            self.set_calibration_busy(False)
            self.calibration_label.setText(str(exc))

    def consume_camera_frame(self):
        frame = self.camera_frames.take()
        if frame is not None:
            self.on_frame(frame)

    def on_frame(self, frame):
        if self.closing or frame.session_id != self.active_session:
            return
        self.last_frame_at = frame.captured_at
        if not frame.demo and frame.image_bgr is not None:
            self.last_camera_frame = frame
        self.tracking_label.setText(frame.message)
        self.show_camera_frame(frame)
        pending = getattr(self, "pending_manual_id", None)
        if pending is not None and frame.calibration_request_id == pending:
            if frame.calibration is not None or frame.calibration_error is not None:
                self.pending_manual_id = None
                self.set_calibration_busy(False)
                if frame.calibration_error is not None:
                    self.calibration_label.setText(frame.calibration_error + " · 原标定保留，可重选")
        if frame.calibration is not None and frame.calibration != self.calibration:
            self.calibration = frame.calibration
            if self.capture is not None:
                self.capture.calibration = frame.calibration
            path = ROOT / "outputs/digital_twin/board_calibration.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(frame.calibration, indent=2), encoding="utf-8")
            self.calibration_label.setText(f"标定已保存：{path.name}")
            if frame.calibration.get("board_pose_method") == "depth_corners":
                self.calibration_label.setText(
                    f"手动标定已保存 · 深度 RMS {frame.calibration['board_depth_rms_mm']:.2f} mm")
        if getattr(self, "manual_selecting", False) or getattr(self, "pending_manual_id", None) is not None:
            self.solve_label.setText("手动标定中 · 暂停 BEM 与相位发送")
            return
        if frame.landmarks is None:
            self.minimum_sequence = frame.sequence + 1
            had_hand = self.tracking_valid or self.result is not None
            self.tracking_valid = False
            if had_hand:
                self.worker.invalidate()
                self.publisher.off()
                self.result = None
                self.clear_hand()
            self.solve_label.setText("无有效三维手形 · 不计算、不发送相位")
            return
        self.tracking_valid = True
        target = None if self.follow.isChecked() else np.array([s.value() for s in self.coordinates]) / 1000
        self.worker.submit(frame, target, with_field=self.field_enabled.isChecked())

    def clear_camera(self, message):
        for preview in (self.video, self.depth_video):
            preview.clear()
            preview.setText(message)
        self.depth_label.setText(message)

    @staticmethod
    def show_rgb(preview, rgb):
        rgb = np.ascontiguousarray(rgb)
        image = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                             QtGui.QImage.Format.Format_RGB888).copy()
        preview.setPixmap(QtGui.QPixmap.fromImage(image).scaled(
            preview.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation))

    def show_camera_frame(self, frame):
        if frame.demo:
            return
        if frame.image_bgr is None:
            self.clear_camera("无当前相机帧")
            return
        self.show_rgb(self.video, frame.image_bgr[:, :, ::-1])
        if frame.depth_m is None or frame.depth_m.size == 0:
            self.depth_video.clear()
            self.depth_video.setText("当前帧无对齐深度")
            self.depth_label.setText(f"帧 #{frame.sequence} · 深度帧缺失")
            return
        self.show_rgb(self.depth_video, depth_rgb(frame.depth_m))
        missing, supported = depth_fractions(frame.depth_m)
        text = (f"帧 #{frame.sequence} · 全图深度缺失 {missing:.1%}"
                f" · 70–500 mm 有效 {supported:.1%}")
        age_ms = (time.perf_counter() - frame.captured_at) * 1000
        text += f" · 采集到显示 {age_ms:.0f} ms"
        if frame.hand_depth_fractions is not None:
            hand_missing, hand_supported = frame.hand_depth_fractions
            text += f" | 手部区域缺失 {hand_missing:.1%} · 范围内有效 {hand_supported:.1%}"
        else:
            text += " | 手部区域暂无统计"
        self.depth_label.setText(text)

    def on_solved(self, result):
        if (self.closing or not self.tracking_valid or self.active_session is None
                or result.session_id != self.active_session
                or result.sequence < self.minimum_sequence):
            return
        if result.phases is None:
            self.solve_label.setText(result.message)
            self.publisher.off()
            self.result = None
            if self.offline is None:
                self.clear_hand()
            else:
                self.plotter.remove_actor("hand", render=False)
                self.scene_label.setText("离线求解失败 · 阵元保留最近成功的相位")
                self.plotter.render()
            return
        self.result = result
        self.solve_count += 1
        surface = result.surface
        mesh = pv.PolyData(surface.vertices, np.c_[np.full(len(surface.faces), 3), surface.faces].ravel())
        self.plotter.add_mesh(mesh, color="#cbd6df", opacity=0.45, smooth_shading=True,
                              name="hand", render=False)
        self.draw_pose(surface.landmarks, surface.target)
        self.selection_changed()
        self.emitters["phase"] = np.repeat(result.phases, self.emitter_vertices)
        self.displayed_phase_sequence = result.sequence
        if self.field_enabled.isChecked():
            self.field_label.setText(f"正在计算帧 #{result.sequence} 振幅场 · 先更新相位")
        age = (time.perf_counter() - result.captured_at) * 1000
        self.solve_label.setText(f"BEM {result.elapsed_ms:.1f} ms · {len(surface.faces):,} 面元\n"
                                f"帧 {result.sequence} · 求解时帧龄 {age:.0f} ms · 256 通道")
        self.statusBar().showMessage(self.solve_label.text().replace("\n", "   |   "))
        self.scene_label.setText(("离线 MANO（固定骨架 / 关节限幅）" if result.demo else "实时深度关键点重建（近似表面）")
                                 + f" · 显示与 BEM 同一帧 #{result.sequence}")
        self.plotter.render()
        if self.stream.isChecked() and not result.demo:
            self.publisher.submit(result)

    def field_visibility_changed(self, enabled):
        if not enabled:
            for name in ("field_iso", "field_slice"):
                self.plotter.remove_actor(name, render=False)
            self.plotter.render()
        elif self.field_result is not None:
            self.draw_field()
        if self.offline is not None:
            self.queue_offline()

    def on_field(self, field):
        if (self.closing or self.result is None or field.session_id != self.active_session
                or field.sequence != self.result.sequence or not self.field_enabled.isChecked()):
            return
        if field.pressure is None:
            self.field_label.setText(f"振幅场错误：{field.message}")
            return
        self.field_result = field
        self.field_grid, peak = air_grid(field)
        self.field_label.setText(f"振幅场帧 #{field.sequence} · {field.elapsed_ms:.0f} ms\n"
                                 f"采样峰值 {peak:.1f} (1/m) · 含手部散射\n"
                                 f"阵列上方 {(field.pressure.shape[0]-1)*field.spacing*1000:.0f} mm 正方体"
                                 f" · {field.spacing*1000:.2f} mm 采样 · 非实测 Pa")
        self.draw_field()

    def draw_field(self, *_):
        if self.field_grid is None or not self.field_enabled.isChecked():
            return
        self.plotter.remove_actor("field_iso", render=False)
        self.plotter.remove_actor("field_slice", render=False)
        level = self.field_level.value()/100
        iso = self.field_grid.contour([level], scalars="relative_amplitude")
        if iso.n_cells:
            self.plotter.add_mesh(iso, color="#ffad42", opacity=0.28, smooth_shading=True,
                                  name="field_iso", render=False, reset_camera=False)
        if self.field_slice.isChecked() and self.result is not None:
            # The retained field must use its own focus, not a later edited focus.
            z = self.field_result.target[2]
            sliced = self.field_grid.slice(normal=(0, 0, 1),
                                            origin=(*self.field_result.origin[:2], z))
            if sliced.n_cells:
                self.plotter.add_mesh(sliced, scalars="relative_amplitude", cmap="inferno",
                                      clim=(0, 1), opacity=0.65, name="field_slice",
                                      show_scalar_bar=False, render=False, reset_camera=False)
        self.plotter.render()

    def draw_pose(self, landmarks, target):
        lines = []
        for chain in CHAINS:
            lines.extend([len(chain), *chain])
        skeleton = pv.PolyData(landmarks, lines=np.array(lines))
        self.plotter.add_mesh(skeleton, color="#51dacb", line_width=6, name="skeleton", render=False)
        self.plotter.add_points(landmarks, color="#51dacb", point_size=14,
                                render_points_as_spheres=True, name="landmarks", render=False)
        self.plotter.add_mesh(pv.Sphere(radius=0.004, center=target),
                              color="#f06565", name="target", render=False)

    def check_age(self):
        # Static offline input remains valid until edited; it cannot drive hardware.
        if self.offline is not None:
            return
        if self.capture is not None and self.last_frame_at and time.perf_counter() - self.last_frame_at > 0.5:
            self.clear_camera("相机帧超时（超过 500 ms）")
        if self.tracking_valid and time.perf_counter() - self.last_frame_at > 0.5:
            self.tracking_valid = False
            self.minimum_sequence = self.result.sequence + 1 if self.result is not None else self.minimum_sequence
            self.worker.invalidate()
            self.publisher.off()
            self.result = None
            self.clear_hand()
            self.tracking_label.setText("跟踪数据超时，等待新帧")
        if self.result is not None and time.perf_counter() - self.result.captured_at > 0.35:
            self.publisher.off()
            self.solve_label.setText(f"相位已过期 · 上次 BEM {self.result.elapsed_ms:.1f} ms · 等待新结果")

    def streaming_changed(self, enabled):
        self.publisher.url = self.service_url.text().strip()
        if enabled and not self.demo and self.result is not None:
            self.publisher.submit(self.result)
        else:
            self.publisher.off()
        self.service_label.setText("等待有效实时 BEM 帧" if enabled else "硬件发送关闭")

    def on_service(self, text):
        if not self.closing:
            self.service_label.setText(text)

    def export_frame(self):
        if self.result is None:
            self.solve_label.setText("尚无可保存的 BEM 帧")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "保存数字孪生", str(ROOT / "outputs/digital_twin/frame.npz"), "NPZ (*.npz)")
        if path:
            self.save_result(path)

    def save_result(self, path):
        result = self.result
        if result is None:
            raise ValueError("No result to export")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, landmarks_m=result.surface.landmarks,
                            vertices_m=result.surface.vertices, faces=result.surface.faces,
                            target_m=result.surface.target, phases_rad=result.phases,
                            emitter_centers_m=EMITTER_CENTERS, sequence=result.sequence,
                            captured_at=result.captured_at, demo=result.demo,
                            reconstruction=result.surface.reconstruction,
                            joint_angles_rad=(result.surface.joint_angles if result.surface.joint_angles is not None
                                              else np.empty((0, 4))),
                            field_pressure_complex=(self.field_result.pressure
                                if self.field_result is not None and self.field_result.sequence == result.sequence
                                else np.empty((0, 0, 0), dtype=complex)),
                            field_origin_m=(self.field_result.origin
                                if self.field_result is not None and self.field_result.sequence == result.sequence
                                else np.empty(0)),
                            field_spacing_m=(self.field_result.spacing
                                if self.field_result is not None and self.field_result.sequence == result.sequence
                                else np.nan),
                            bem_elapsed_ms=result.elapsed_ms)

    def closeEvent(self, event):
        if not self.closing:
            self.closing = True
            if self.manual_dialog is not None:
                self.manual_dialog.reject()
            self.watchdog.stop()
            self.camera_timer.stop()
            self.stop_tracking()
            self.worker.stop()
            self.publisher.close()
        if self.worker.thread.is_alive():
            # CUDA/NVRTC cannot be interrupted safely. Keep Python and Qt alive
            # until this call returns; exiting with that daemon still running
            # can abort inside native code during interpreter finalization.
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(False)
            self.tracking_label.setText("正在退出 · 等待当前 BEM / CUDA 调用完成")
            event.ignore()
            QtCore.QTimer.singleShot(100, self.close)
            return
        self.plotter.close()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Explicit synthetic offline demonstration")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--max-faces", type=int, default=1800)
    parser.add_argument("--verify-dir", type=Path, help="Run demo until solved, export verification and exit")
    parser.add_argument("--keep-open", action="store_true",
                        help="Keep the offline editor open after successful --verify-dir checks")
    args = parser.parse_args()
    if args.max_faces < 300 or args.max_faces > 12000:
        parser.error("--max-faces must be between 300 and 12000")
    if args.verify_dir and not args.demo:
        parser.error("--verify-dir requires --demo")
    if args.keep_open and not args.verify_dir:
        parser.error("--keep-open requires --verify-dir")
    calibration = load_calibration(args.calibration) if args.calibration else None
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    window = DigitalTwinWindow(demo=args.demo, calibration=calibration, max_faces=args.max_faces)
    # Qt's native event loop otherwise postpones Python's Ctrl+C handler.
    interrupt_timer = QtCore.QTimer(window)
    interrupt_timer.setInterval(100)
    interrupt_timer.timeout.connect(lambda: None)
    interrupt_timer.start()
    previous_handlers = {}
    for kind in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[kind] = signal.signal(kind, lambda *_: window.close())
    window.show()
    state = {"saved": False}
    if args.verify_dir:
        from control.tracking.verification import OfflineVerification
        verification = OfflineVerification(window, args.verify_dir, state, keep_open=args.keep_open)
        verification.start()
        QtCore.QTimer.singleShot(150, window.start_tracking)
    elif args.demo:
        QtCore.QTimer.singleShot(150, window.start_tracking)
    try:
        status = app.exec()
    finally:
        interrupt_timer.stop()
        if not window.closing:
            window.close()
        while window.worker.thread.is_alive():
            app.processEvents()
            window.worker.thread.join(timeout=0.05)
        window.close()
        for kind, handler in previous_handlers.items():
            signal.signal(kind, handler)
        # Destroy the VTK/Qt widgets while QApplication still owns a valid
        # OpenGL context, rather than leaving them to interpreter finalization.
        window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    if args.verify_dir and not state["saved"]:
        raise SystemExit("GUI did not produce a verified BEM frame")
    return status


if __name__ == "__main__":
    main()
