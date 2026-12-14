"""Build an approximate closed hand surface from 21 metric landmarks."""

from dataclasses import dataclass
import numpy as np

CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
          (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))


def vendor_to_solver(points):
    """Upstream: (x, height, z); solver: (x+80mm, z+80mm, height)."""
    points = np.asarray(points, dtype=float)
    return points[..., [0, 2, 1]] + [0.08, 0.08, 0.0]


def solver_to_vendor(points):
    points = np.asarray(points, dtype=float) - [0.08, 0.08, 0.0]
    return points[..., [0, 2, 1]]


def validate_landmarks(points):
    points = np.asarray(points, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("需要 21 个有效三维手部关键点")
    width = np.linalg.norm(points[5] - points[17])
    if not 0.025 < width < 0.13 or np.ptp(points, axis=0).max() > 0.30:
        raise ValueError("手部尺度异常，请检查深度和标定")
    return points


def palm_geometry(points):
    width = np.linalg.norm(points[5] - points[17])
    wrist, middle = points[0], points[9]
    longitudinal = middle - wrist
    length = np.linalg.norm(longitudinal)
    if length < 0.025:
        raise ValueError("手掌关键点退化")
    longitudinal /= length
    lateral = points[5] - points[17]
    lateral -= longitudinal * np.dot(lateral, longitudinal)
    if np.linalg.norm(lateral) < 0.015:
        raise ValueError("手掌横向关键点退化")
    lateral /= np.linalg.norm(lateral)
    normal = np.cross(lateral, longitudinal)
    return (wrist + middle) / 2, (lateral, longitudinal, normal), np.array(
        [width * 0.58, length * 0.69, width * 0.17])


def signed_hand_distance(samples, points):
    """Union of a palm ellipsoid and tapered finger capsules; inferred thickness."""
    points = validate_landmarks(points)
    samples = np.asarray(samples, dtype=float)
    width = np.linalg.norm(points[5] - points[17])
    center, basis, radii = palm_geometry(points)
    offset = samples - center
    local = np.column_stack([np.einsum("ij,j->i", offset, axis)
                             for axis in basis])
    distance = (np.linalg.norm(local / radii, axis=1) - 1) * radii.min()
    for chain in CHAINS:
        for segment, (first, second) in enumerate(zip(chain, chain[1:])):
            a, b = points[first], points[second]
            vector = b - a
            t = np.clip(np.einsum("ij,j->i", samples - a, vector)
                        / max(np.dot(vector, vector), 1e-12), 0, 1)
            radius = width * (0.15 if chain[1] == 1 else 0.125) * (1 - 0.12 * segment)
            capsule = np.linalg.norm(samples - a - t[:, None] * vector, axis=1) - radius
            distance = np.minimum(distance, capsule)
    return distance


def fingertip_target(points, *, mesh=None):
    """Follow landmark 8 on the array-facing side, 3 mm outside the hand."""
    points = validate_landmarks(points)
    candidates = np.repeat(points[8][None], 51, axis=0)
    candidates[:, 2] -= np.arange(51) * 0.001
    if mesh is None:
        distance = signed_hand_distance(candidates, points)
    else:
        import pyvista as pv
        query = pv.PolyData(candidates).compute_implicit_distance(mesh)
        distance = np.asarray(query["implicit_distance"])
    eligible = (distance >= 0.003) & (candidates[:, 2] >= 0.02)
    if not eligible.any():
        raise ValueError("食指尖朝阵列方向没有有效的表面外焦点，请调整手形或手动设置焦点")
    return candidates[np.flatnonzero(eligible)[0]].copy()


@dataclass
class HandSurface:
    landmarks: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    target: np.ndarray
    reconstruction: str = "21 个深度关键点 + 推断厚度的近似闭合表面"
    joint_angles: np.ndarray | None = None


def surface_from_mesh(points, vertices, faces, target=None, reconstruction="闭合手部网格"):
    """Validate the exact articulated mesh, including target distance to triangles."""
    import pyvista as pv
    points = validate_landmarks(points)
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, np.int64)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("手部网格顶点或面片无效")
    if vertices[:, 2].min() <= 0.005:
        raise ValueError("手部表面太接近阵列")
    mesh = pv.PolyData(vertices, np.c_[np.full(len(faces), 3), faces].ravel())
    if mesh.n_open_edges or not mesh.is_manifold:
        raise ValueError("手部网格不闭合")
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                                   triangles[:, 2]-triangles[:, 0]), axis=1)
    if np.any(areas < 1e-12):
        raise ValueError("手部网格出现退化面片")
    if target is None:
        target = fingertip_target(points, mesh=mesh)
    target = np.asarray(target, float)
    if target.shape != (3,) or not np.isfinite(target).all() or target[2] < 0.02:
        raise ValueError("焦点高度必须至少 20 mm")
    query = pv.PolyData(target[None]).compute_implicit_distance(mesh)
    if float(query["implicit_distance"][0]) < 0.002:
        raise ValueError("焦点落在 MANO 手部表面内或距离小于 2 mm")
    return HandSurface(points.copy(), vertices.copy(), faces.copy(), target.copy(), reconstruction)


def build_surface(points, spacing=0.0035, max_faces=1800, target=None):
    from skimage.measure import marching_cubes
    import pyvista as pv

    points = validate_landmarks(points)
    center, basis, radii = palm_geometry(points)
    extent = np.sqrt(np.sum((np.column_stack(basis) * radii[None])**2, axis=1))
    margin = np.linalg.norm(points[5] - points[17]) * 0.15
    origin = np.minimum(points.min(axis=0) - margin, center - extent) - 2 * spacing
    stop = np.maximum(points.max(axis=0) + margin, center + extent) + 2 * spacing
    shape = np.ceil((stop - origin) / spacing).astype(int) + 1
    if np.prod(shape) > 2_000_000:
        raise ValueError("重建网格过大，请检查手部尺度")
    axes = [origin[i] + np.arange(shape[i]) * spacing for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    field = signed_hand_distance(grid.reshape(-1, 3), points).reshape(tuple(shape))
    vertices, faces, _, _ = marching_cubes(field.astype(np.float32), 0, spacing=(spacing,) * 3,
                                          allow_degenerate=False)
    mesh = pv.PolyData(vertices + origin, np.c_[np.full(len(faces), 3), faces].ravel()).clean()
    if mesh.n_cells > max_faces:
        candidate = mesh.decimate(1 - max_faces / mesh.n_cells, volume_preservation=True).clean()
        if not candidate.n_open_edges and candidate.is_manifold:
            mesh = candidate
    mesh = mesh.triangulate().compute_normals(cell_normals=True, point_normals=False,
                                             consistent_normals=True, auto_orient_normals=True)
    if mesh.n_open_edges or not mesh.is_manifold:
        raise ValueError(f"重建表面不闭合（边 {mesh.n_open_edges}），跳过本帧")
    if mesh.volume < 0:
        mesh.flip_faces(inplace=True)
    vertices = np.asarray(mesh.points, float)
    faces = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:].astype(np.int64)
    if vertices[:, 2].min() <= 0.005:
        raise ValueError("手部表面太接近阵列")
    if target is None:
        target = fingertip_target(points)
    target = np.asarray(target, float)
    if target.shape != (3,) or not np.isfinite(target).all() or target[2] < 0.02:
        raise ValueError("焦点高度必须至少 20 mm")
    if signed_hand_distance(target[None], points)[0] < 0.002:
        raise ValueError("焦点落在手部近似表面内或太近")
    return HandSurface(points.copy(), vertices, faces, target.copy())


def demo_landmarks(seconds=0.0):
    """Explicitly synthetic input for offline GUI and pipeline verification."""
    points = np.zeros((21, 3))
    points[0] = [0.08, 0.04, 0.135]
    for chain, x, base_y, total in zip(CHAINS, [0.036, 0.047, 0.071, 0.095, 0.116],
                                     [0.067, 0.084, 0.089, 0.083, 0.073],
                                     [0.055, 0.068, 0.078, 0.070, 0.055]):
        for offset, index in enumerate(chain[1:]):
            bend = 0.005 * np.sin(seconds * 0.7 + offset * 0.6)
            points[index] = [x, base_y + offset * total / 3, 0.135 + bend]
    points[:, 0] += 0.008 * np.sin(seconds * 0.8)
    return points
