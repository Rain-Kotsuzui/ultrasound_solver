"""Latest-frame worker joining reconstructed hand geometry to built-in BEM."""

from dataclasses import dataclass
from pathlib import Path
import queue
import sys
import threading
import time
import numpy as np

from .geometry import HandSurface, build_surface, surface_from_mesh
from .capture import TrackingFrame
from .field import FieldVolume, FieldCancelled, sample_field


# Validated for the 9 mm, 40 kHz array; all coordinates are in metres.
DIRECT_ORDER_REGION = ((-0.050, -0.050, 0.020), (0.350, 0.350, 0.350), (8, 32))


@dataclass
class TwinResult:
    sequence: int
    captured_at: float
    completed_at: float
    surface: HandSurface | None
    phases: np.ndarray | None
    elapsed_ms: float
    message: str
    demo: bool
    session_id: str = ""


class BemTwinWorker:
    def __init__(self, callback, centers, *, max_faces=1800, field_callback=None):
        self.callback = callback
        self.field_callback = field_callback
        self.centers = np.asarray(centers, float)
        self.max_faces = max_faces
        self.queue = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="hand-bem", daemon=True)
        self.generation = 0
        self.target = None
        self.session = None
        self._surface_snapshot = None
        self.thread.start()

    def submit(self, frame, target=None, *, with_field=False):
        self.target = None if target is None else np.asarray(target, float).copy()
        try:
            self.queue.get_nowait()
        except queue.Empty:
            pass
        self.queue.put_nowait((self.generation, frame, self.target, with_field))

    def invalidate(self):
        self.generation += 1
        try:
            self.queue.get_nowait()
        except queue.Empty:
            pass

    def stop(self):
        self.stop_event.set()
        self.invalidate()

    def _update_surface(self, surface, session_id):
        same_topology = False
        translation = False
        previous = self._surface_snapshot
        if previous is not None and previous[0] == session_id:
            _, vertices, faces = previous
            same_topology = (vertices.shape == surface.vertices.shape
                             and np.array_equal(faces, surface.faces))
            if same_topology:
                if np.array_equal(vertices, surface.vertices):
                    # Only the target RHS changes; retain the assembled operator and warm start.
                    self.session.timings = {"geometry": 0.0, "assemble": 0.0}
                    return
                displacement = surface.vertices - vertices
                # Allow rounding from a uniform translation, not a small relative deformation.
                translation = bool(np.max(np.abs(displacement - displacement[0])) <= 1e-10)
        # A failed update may leave the solver partially rebuilt; never reuse that snapshot.
        self._surface_snapshot = None
        self.session.set_surface(surface.vertices, surface.faces,
                                 rigid_motion=translation,
                                 deformed=same_topology and not translation)
        self._surface_snapshot = (session_id, surface.vertices.copy(), surface.faces.copy())

    def solve_frame(self, frame: TrackingFrame, target=None):
        root = Path(__file__).resolve().parents[2] / "src"
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from algorithm.bem.realtime import FocusSession
        import cupy as cp

        started = time.perf_counter()
        if frame.vertices is not None and frame.faces is not None:
            surface = surface_from_mesh(frame.landmarks, frame.vertices, frame.faces, target,
                                        frame.reconstruction or "闭合手部网格")
            surface.joint_angles = None if frame.joint_angles is None else frame.joint_angles.copy()
        else:
            surface = build_surface(frame.landmarks, max_faces=self.max_faces, target=target)
        if self.session is None:
            self.session = FocusSession(self.centers, 0.009, 2*np.pi*40000/346,
                                        block_size=256, half_precision=True,
                                        direct_order_region=DIRECT_ORDER_REGION)
        self._update_surface(surface, frame.session_id)
        phases = self.session.phases(surface.target[None])
        cp.cuda.Stream.null.synchronize()
        if phases.shape != (256,) or not np.isfinite(phases).all():
            raise ValueError("BEM 未产生 256 个有限相位")
        completed = time.perf_counter()
        return TwinResult(frame.sequence, frame.captured_at, completed, surface, phases,
                          (completed-started)*1000, "内置 BEM · 256 通道响应对齐", frame.demo,
                          frame.session_id)

    def _run(self):
        try:
            while not self.stop_event.is_set():
                try:
                    generation, frame, target, with_field = self.queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if generation != self.generation:
                    continue
                try:
                    result = self.solve_frame(frame, target)
                except Exception as exc:
                    result = TwinResult(frame.sequence, frame.captured_at, time.perf_counter(),
                                        None, None, 0, f"BEM 错误：{exc}", frame.demo, frame.session_id)
                if generation == self.generation and not self.stop_event.is_set():
                    self.callback(result)
                    if with_field and self.field_callback is not None and result.phases is not None:
                        cancelled = lambda: generation != self.generation or self.stop_event.is_set()
                        try:
                            field = sample_field(self.session, self.centers, result, cancelled)
                        except FieldCancelled:
                            continue
                        except Exception as exc:
                            field = FieldVolume(frame.sequence, frame.session_id, message=str(exc))
                        if not cancelled():
                            self.field_callback(field)
        finally:
            self.session = None
