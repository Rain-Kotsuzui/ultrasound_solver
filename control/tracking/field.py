"""Forward BEM amplitude sampling for optional level-set visualization."""

from dataclasses import dataclass
import time
import numpy as np


@dataclass
class FieldVolume:
    sequence: int
    session_id: str
    origin: np.ndarray | None = None
    spacing: float = 0.004
    pressure: np.ndarray | None = None
    elapsed_ms: float = 0.0
    target_pressure: complex = 0j
    message: str = ""
    target: np.ndarray | None = None


class FieldCancelled(Exception):
    pass


def array_cube(centers, pitch=0.0105, max_spacing=0.004):
    """Fixed logical array footprint, extended upward by the same side length."""
    centers = np.asarray(centers, dtype=float)
    if (centers.ndim != 2 or centers.shape[1] != 3 or len(centers) == 0
            or not np.isfinite(centers).all() or not np.allclose(centers[:, 2], 0)
            or pitch <= 0 or max_spacing <= 0):
        raise ValueError("振幅场需要位于 Z=0 的有效平面阵列")
    lower, upper = centers[:, :2].min(axis=0), centers[:, :2].max(axis=0)
    side = float(np.max(upper-lower) + pitch)
    origin = np.r_[(lower+upper-side)/2, 0.0]
    intervals = int(np.ceil(side/max_spacing))
    return origin, side/intervals, (intervals+1,)*3


def driven_solution(bem, centers, phases, diameter=0.009, rtol=1e-2):
    """Solve the boundary density for the actual 256 driven apertures."""
    import cupy as cp
    from algorithm.bem.solver import aperture_sources
    points, weights, count = aperture_sources(centers, diameter, 3, 16)
    weights = weights * np.repeat(np.exp(1j*np.asarray(phases)), count)
    if bem.n == 0:
        return cp.empty(0, dtype=cp.complex64), points, weights
    incident, gradient = bem.sources(bem.geo["centroids"], points, weights)
    density, info = bem.solve(bem.rhs(incident, gradient), rtol=rtol)
    if not info.converged or not bool(cp.isfinite(density).all().get()):
        raise ValueError("振幅场的正向 BEM 未收敛")
    return density, points, weights


def pressure_at(bem, points, density, sources, weights):
    """Incident plus scattered complex pressure; unit drive, not calibrated Pa."""
    import cupy as cp
    incident, _ = bem.sources(cp.asarray(points), sources, weights)
    return cp.asnumpy(incident + bem.scattered(cp.asarray(points), density))


def sample_field(session, centers, result, cancelled=lambda: False):
    import pyvista as pv
    started = time.perf_counter()
    def check():
        if cancelled():
            raise FieldCancelled()
    check()
    density, sources, weights = driven_solution(session.bem, centers, result.phases,
                                               rtol=session.rtol)
    check()
    origin, spacing, dimensions = array_cube(centers)
    axes = [origin[i] + np.arange(dimensions[i])*spacing for i in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3, order="F")
    mesh = pv.PolyData(result.surface.vertices,
                      np.c_[np.full(len(result.surface.faces), 3), result.surface.faces].ravel())
    distances = pv.PolyData(points).compute_implicit_distance(mesh)["implicit_distance"]
    # The source plane is the exact cube boundary, but is not sampled at poles.
    valid = (np.asarray(distances) > 0.0015) & (points[:, 2] > 0)
    from algorithm.bem.solver import aperture_sources
    near_sources, near_weights, count = aperture_sources(centers, 0.009, 8, 32)
    near_weights = near_weights * np.repeat(np.exp(1j*np.asarray(result.phases)), count)
    pressure = np.full(len(points), np.nan+1j*np.nan, dtype=complex)
    indices = np.flatnonzero(valid)
    for start in range(0, len(indices), 512):
        check()
        selected = indices[start:start+512]
        near = points[selected, 2] < 0.009
        for subset, source_points, source_weights in (
            (selected[near], near_sources, near_weights),
            (selected[~near], sources, weights),
        ):
            if len(subset):
                pressure[subset] = pressure_at(session.bem, points[subset], density,
                                               source_points, source_weights)
    check()
    target_pressure = pressure_at(session.bem, result.surface.target[None],
                                  density, sources, weights)[0]
    if not np.isfinite(pressure[valid]).all():
        raise ValueError("振幅场包含非有限值")
    return FieldVolume(result.sequence, result.session_id, origin, spacing,
                       pressure.reshape(dimensions, order="F"),
                       (time.perf_counter()-started)*1000, complex(target_pressure),
                       target=result.surface.target.copy())


def air_grid(volume):
    """Remove cells touching the hand mask, avoiding artificial mask-boundary shells."""
    import pyvista as pv
    grid = pv.ImageData(dimensions=volume.pressure.shape, spacing=(volume.spacing,)*3,
                        origin=volume.origin)
    amplitude = np.abs(volume.pressure)
    peak = np.nanmax(amplitude)
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("振幅场没有有效峰值")
    grid["relative_amplitude"] = (amplitude/peak).ravel(order="F")
    valid = np.isfinite(amplitude)
    cells = np.ones(np.array(valid.shape)-1, dtype=bool)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                cells &= valid[i:i+cells.shape[0], j:j+cells.shape[1], k:k+cells.shape[2]]
    return grid.extract_cells(cells.ravel(order="F")), float(peak)
