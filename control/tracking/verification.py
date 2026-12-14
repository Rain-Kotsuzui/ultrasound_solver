"""Scripted Qt mouse events exercising offline editing and actual BEM solves."""

import json
import time
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets


class OfflineVerification:
    def __init__(self, window, directory, state, *, keep_open=False):
        self.window = window
        self.directory = directory
        self.state = state
        self.keep_open = keep_open
        self.results = []
        self.names = ["initial", "joint_drag", "target_drag", "whole_hand_translation"]
        self.screen_delta = None
        self.started = time.perf_counter()
        self.timer = QtCore.QTimer(window)
        self.timer.timeout.connect(self.tick)

    def start(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.timer.start(250)

    def drag_to(self, index, delta):
        window = self.window
        origin = window.offline.points[index] if index < 21 else window.current_target()
        start = window.display_position(origin)
        end = window.display_position(origin + delta)
        widget = window.plotter.interactor
        for kind, pixel, button, buttons in (
            (QtCore.QEvent.Type.MouseButtonPress, start, QtCore.Qt.MouseButton.LeftButton,
             QtCore.Qt.MouseButton.LeftButton),
            (QtCore.QEvent.Type.MouseMove, end, QtCore.Qt.MouseButton.NoButton,
             QtCore.Qt.MouseButton.LeftButton),
            (QtCore.QEvent.Type.MouseButtonRelease, end, QtCore.Qt.MouseButton.LeftButton,
             QtCore.Qt.MouseButton.NoButton),
        ):
            position = QtCore.QPointF(*pixel)
            event = QtGui.QMouseEvent(kind, position, position, button, buttons,
                                      QtCore.Qt.KeyboardModifier.NoModifier)
            QtWidgets.QApplication.sendEvent(widget, event)
        if window.selection.currentIndex() != index:
            raise AssertionError(f"Mouse picking selected {window.selection.currentIndex()}, expected {index}")

    def tick(self):
        try:
            self.advance()
        except Exception as exc:
            self.state["error"] = str(exc)
            print(f"Offline verification failed: {exc}", flush=True)
            self.finish()

    def advance(self):
        window = self.window
        if time.perf_counter() - self.started > 240:
            raise AssertionError(window.solve_label.text())
        result = window.result
        if result is None or (self.results and result.sequence <= self.results[-1].sequence):
            return
        if window.field_enabled.isChecked():
            if window.field_result is None or window.field_result.sequence != result.sequence:
                return
            from .field import array_cube
            from control.realtime_gui import EMITTER_CENTERS
            origin, spacing, dimensions = array_cube(EMITTER_CENTERS)
            assert window.field_result.pressure.shape == dimensions
            np.testing.assert_allclose(window.field_result.origin, origin)
            assert window.field_result.spacing == spacing
            assert np.isnan(window.field_result.pressure[:, :, 0]).all()
            assert "field_bounds" in window.plotter.renderer.actors
            assert np.isfinite(window.field_result.pressure).any()
            assert "field_iso" in window.plotter.renderer.actors
        if not self.results and time.perf_counter() - result.completed_at < 0.75:
            return
        assert result.phases.shape == (256,) and np.isfinite(result.phases).all()
        np.testing.assert_array_equal(window.emitters["phase"],
                                      np.repeat(result.phases, window.emitter_vertices))
        assert not window.stream.isChecked() and not window.stream.isEnabled()
        np.testing.assert_allclose(result.surface.landmarks, window.offline.points)
        np.testing.assert_allclose(result.surface.target, window.current_target())
        if self.results:
            from .geometry import CHAINS
            initial = self.results[0].surface
            np.testing.assert_array_equal(result.surface.faces, initial.faces)
            for chain in CHAINS:
                for a, b in zip(chain, chain[1:]):
                    assert abs(np.linalg.norm(result.surface.landmarks[b]-result.surface.landmarks[a])
                               - np.linalg.norm(initial.landmarks[b]-initial.landmarks[a])) < 1e-7
        rendered = window.plotter.renderer.actors["hand"].mapper.dataset
        np.testing.assert_array_equal(rendered.points, result.surface.vertices)
        np.testing.assert_array_equal(np.asarray(rendered.faces).reshape(-1, 4)[:, 1:],
                                      result.surface.faces)
        from .mano import ABDUCTION_LIMITS, FLEX_LIMITS
        angles = np.rad2deg(result.surface.joint_angles)
        assert np.all(np.abs(angles[:, 0]) <= np.array(ABDUCTION_LIMITS)+1e-6)
        assert np.all(angles[:, 1:] >= -1e-6)
        assert np.all(angles[:, 1:] <= np.array(FLEX_LIMITS)+1e-6)
        step = len(self.results)
        if step == 1:
            error = result.surface.landmarks[8]-self.results[0].surface.landmarks[8]-self.screen_delta
            # A view-plane target can be unreachable under fixed bone lengths:
            # verify progress toward it, rather than requiring the bones to stretch.
            assert np.linalg.norm(error) < 0.8*np.linalg.norm(self.screen_delta), f"IK made insufficient progress: {error}"
            assert result.surface.landmarks[8, 2] < self.results[0].surface.landmarks[8, 2]-0.003
        elif step == 2:
            np.testing.assert_allclose(result.surface.landmarks, self.results[1].surface.landmarks)
            np.testing.assert_allclose(result.surface.target - self.results[1].surface.target,
                                       [0.010, 0, 0], atol=1.1e-4)
        elif step == 3:
            np.testing.assert_allclose(result.surface.landmarks - self.results[2].surface.landmarks,
                                       np.tile([0, 0, 0.008], (21, 1)), atol=1e-5)
            np.testing.assert_allclose(result.surface.target, self.results[2].surface.target)
        self.results.append(result)
        window.save_result(self.directory / f"{self.names[step]}.npz")
        if step == 0:
            assert window.drag_plane.currentIndex() == 3, "Default drag plane is not the view plane"
            normal = np.array(window.plotter.camera.GetDirectionOfProjection())
            up = np.array(window.plotter.camera.GetViewUp())
            up -= normal * np.dot(up, normal)
            self.screen_delta = -0.010 * up / np.linalg.norm(up)
            assert abs(self.screen_delta[2]) > 0.001, "Screen-plane test must change world height"
            self.drag_to(8, self.screen_delta)
        elif step == 1:
            window.drag_plane.setCurrentIndex(0)
            self.drag_to(21, np.array([0.010, 0, 0]))
        elif step == 2:
            window.selection.setCurrentIndex(0)
            window.whole_hand.setChecked(True)
            window.edit_selected(window.offline.points[0] + [0, 0, 0.008])
        else:
            window.drag_plane.setCurrentIndex(3)
            window.save_result(self.directory / "frame.npz")
            window.grab().save(str(self.directory / "window.png"))
            cases = []
            for index, sample in enumerate(self.results):
                change = 0.0
                if index:
                    difference = np.angle(np.exp(1j * (sample.phases - self.results[index-1].phases)))
                    difference = np.angle(np.exp(1j * (difference - np.angle(np.exp(1j*difference).mean()))))
                    change = float(np.rad2deg(np.sqrt(np.mean(difference**2))))
                    assert change > 0.01, "Editing did not change relative emitter phases"
                cases.append({"case": self.names[index], "sequence": sample.sequence,
                              "bem_elapsed_ms": sample.elapsed_ms,
                              "mesh_faces": len(sample.surface.faces),
                              "relative_phase_change_rms_deg": change})
            window.field_slice.setChecked(True)
            assert "field_slice" in window.plotter.renderer.actors
            window.grab().save(str(self.directory / "window.png"))
            (self.directory / "verification.json").write_text(json.dumps({
                "demo": True, "solved_frames": window.solve_count,
                "phase_shape": list(result.phases.shape),
                "hardware_streaming_enabled": window.stream.isChecked(),
                "mouse_joint_pick_and_drag": True, "mouse_target_pick_and_drag": True,
                "screen_plane_default_and_drag": True,
                "screen_plane_joint_delta_m": self.screen_delta.tolist(),
                "rendered_mesh_matches_bem_input": True,
                "hand_model": "MANO_RIGHT", "fixed_topology_and_bone_lengths": True,
                "joint_angle_limits": True,
                "phase_colors_retained_during_edit": True,
                "bem_amplitude_level_set_and_slice": True,
                "field_shape": list(window.field_result.pressure.shape),
                "field_origin_m": window.field_result.origin.tolist(),
                "field_spacing_m": window.field_result.spacing,
                "fixed_array_cube": True,
                "field_elapsed_ms": window.field_result.elapsed_ms,
                "whole_hand_translation": True, "cases": cases}, indent=2), encoding="utf-8")
            self.state["saved"] = True
            print(f"Offline verification passed: {self.directory / 'verification.json'}", flush=True)
            self.finish()
        if step < 3:
            np.testing.assert_array_equal(window.emitters["phase"],
                                          np.repeat(result.phases, window.emitter_vertices))
            assert window.displayed_phase_sequence == result.sequence
            # A pre-edit result queued by Qt must never restore stale phases.
            window.on_solved(result)
            assert window.result is None, "A pre-edit solve was displayed after editing"

    def finish(self):
        self.timer.stop()
        if self.state["saved"] and self.keep_open:
            return
        self.window.close()
        QtWidgets.QApplication.instance().quit()
