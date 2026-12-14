"""Licensed MANO mesh, fixed shape and bounded anatomical finger articulation."""

from pathlib import Path
import inspect
import pickle
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .geometry import CHAINS, validate_landmarks

MODEL_PATH = Path(__file__).resolve().parents[2] / "models/mano/MANO_RIGHT.pkl"
MANO_CHAINS = ((13, 14, 15), (1, 2, 3), (4, 5, 6), (10, 11, 12), (7, 8, 9))
TIP_VERTICES = (745, 317, 444, 556, 673)
# Engineering limits in degrees, relative to the flat pose; not patient-specific.
FLEX_LIMITS = ((60, 75, 80), (80, 105, 75), (80, 105, 75), (80, 105, 75), (80, 105, 75))
ABDUCTION_LIMITS = (40, 18, 12, 18, 25)


def load_mano_data(path):
    """Convert legacy Chumpy pickle values to arrays under temporary compatibility."""
    aliases = {"bool": bool, "int": int, "float": float, "complex": complex,
               "object": object, "unicode": str, "str": str}
    missing = {key: value for key, value in aliases.items() if key not in np.__dict__}
    old_argspec = getattr(inspect, "getargspec", None)
    try:
        if old_argspec is None:
            inspect.getargspec = inspect.getfullargspec
        for key, value in missing.items():
            setattr(np, key, value)
        with Path(path).open("rb") as stream:
            data = pickle.load(stream, encoding="latin1")
        for key in ("v_template", "shapedirs", "posedirs", "weights", "hands_mean",
                    "hands_components", "f", "kintree_table"):
            value = data[key]
            data[key] = np.asarray(value.r if hasattr(value, "r") else value)
        return data
    finally:
        if old_argspec is None:
            del inspect.getargspec
        for key in missing:
            delattr(np, key)


def cap_wrist(vertices, faces):
    """Close MANO's wrist with a fixed triangle fan; preserve all skin faces."""
    from collections import Counter
    edges = Counter(tuple(sorted(edge)) for face in faces
                    for edge in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])))
    boundary = [edge for edge, count in edges.items() if count == 1]
    neighbours = {}
    for a, b in boundary:
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    if not neighbours or any(len(adjacent) != 2 for adjacent in neighbours.values()):
        raise ValueError("MANO wrist does not contain one simple boundary loop")
    loop = [min(neighbours)]
    previous = None
    current = loop[0]
    while True:
        next_ = next(value for value in neighbours[current] if value != previous)
        if next_ == loop[0]:
            break
        if next_ in loop:
            raise ValueError("Unexpected MANO wrist topology")
        loop.append(next_)
        previous, current = current, next_
    if len(loop) != len(neighbours):
        raise ValueError("MANO has multiple boundary loops")
    index = len(vertices)
    cap = [[loop[i], loop[(i+1) % len(loop)], index] for i in range(len(loop))]
    import pyvista as pv
    points = np.vstack([vertices, vertices[loop].mean(axis=0)])
    all_faces = np.vstack([faces, cap])
    mesh = pv.PolyData(points, np.c_[np.full(len(all_faces), 3), all_faces].ravel())
    mesh = mesh.compute_normals(cell_normals=True, point_normals=False,
                                consistent_normals=True, auto_orient_normals=True)
    if mesh.n_open_edges or not mesh.is_manifold:
        raise ValueError("MANO wrist closure is not watertight")
    all_faces = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:].astype(np.int64)
    return np.array(loop), all_faces


class ManoHand:
    def __init__(self, path=MODEL_PATH):
        if not Path(path).is_file():
            raise FileNotFoundError(f"需要已有的授权 MANO 模型：{path}")
        import torch
        from smplx import MANO
        from smplx.utils import Struct
        self.torch = torch
        data = load_mano_data(path)
        self.model = MANO(str(path), data_struct=Struct(**data), is_rhand=True,
                          use_pca=False, flat_hand_mean=True).eval()
        self.angles = np.zeros((5, 4))  # MCP abduction, MCP/PIP/DIP flexion
        self.last_target_error = 0.0
        self.translation = np.zeros(3)
        with torch.no_grad():
            zero = self.model(hand_pose=torch.zeros((1, 45)))
        self.rest_joints = zero.joints[0].numpy().copy()
        rest_vertices = zero.vertices[0].numpy().copy()
        self.parents = self.model.parents.numpy()
        self.wrist_loop, self.faces = cap_wrist(rest_vertices, self.model.faces)
        wrist = self.rest_joints[0]
        forward = self.rest_joints[4] - wrist
        forward /= np.linalg.norm(forward)
        lateral = self.rest_joints[1] - self.rest_joints[7]
        lateral -= forward * np.dot(lateral, forward)
        lateral /= np.linalg.norm(lateral)
        normal = np.cross(lateral, forward)
        # Index side maps toward -X, fingers toward +Y, palm normal toward +Z.
        self.scene_rotation = np.stack([-lateral, forward, -normal])
        self.palm_normal = -normal
        self.origin = np.array([0.08, 0.04, 0.135])
        self.flex_axes = []
        self.abduction_axes = []
        for finger, chain in enumerate(MANO_CHAINS):
            tip = rest_vertices[TIP_VERTICES[finger]]
            axes = []
            for joint, child in zip(chain, [*chain[1:], None]):
                direction = (self.rest_joints[child] if child is not None else tip) - self.rest_joints[joint]
                direction /= np.linalg.norm(direction)
                axis = np.cross(direction, -self.palm_normal)
                axes.append(axis / np.linalg.norm(axis))
            self.flex_axes.append(axes)
            self.abduction_axes.append(self.palm_normal)
        self.flex_axes = np.array(self.flex_axes)
        self.tip_offsets = np.array([rest_vertices[tip] - self.rest_joints[chain[-1]]
                                     for tip, chain in zip(TIP_VERTICES, MANO_CHAINS)])
        self.update()

    def evaluate(self, angles):
        torch = self.torch
        rotations = np.repeat(np.eye(3)[None], 16, axis=0)
        for finger, chain in enumerate(MANO_CHAINS):
            for level, joint in enumerate(chain):
                local = Rotation.from_rotvec(self.flex_axes[finger, level] * angles[finger, level+1])
                if level == 0:
                    local = Rotation.from_rotvec(self.abduction_axes[finger] * angles[finger, 0]) * local
                rotations[joint] = local.as_matrix()
        pose = Rotation.from_matrix(rotations[1:]).as_rotvec().reshape(1, 45)
        with torch.no_grad():
            output = self.model(hand_pose=torch.tensor(pose, dtype=torch.float32))
        joints = output.joints[0].numpy()
        vertices = output.vertices[0].numpy()
        absolute = rotations.copy()
        for joint in range(1, 16):
            absolute[joint] = absolute[self.parents[joint]] @ rotations[joint]
        points = [joints[0]]
        for finger, chain in enumerate(MANO_CHAINS):
            points.extend(joints[list(chain)])
            # Rigid virtual fingertip: fixed offset from last articulated bone.
            points.append(joints[chain[-1]] + absolute[chain[-1]] @ self.tip_offsets[finger])
        points = (np.array(points) - self.rest_joints[0]) @ self.scene_rotation.T
        vertices = (vertices - self.rest_joints[0]) @ self.scene_rotation.T
        offset = self.origin + self.translation
        return points + offset, np.vstack([vertices, vertices[self.wrist_loop].mean(axis=0)]) + offset

    def update(self):
        self.points, self.vertices = self.evaluate(self.angles)

    def reset(self):
        self.angles[:] = 0
        self.translation[:] = 0
        self.update()

    def set_joint(self, index, position, *, whole_hand=False):
        position = np.asarray(position, float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("关节坐标必须为有限的 XYZ")
        if whole_hand or index == 0:
            delta = position - self.points[index]
            validate_landmarks(self.points + delta)
            if self.vertices[:, 2].min() + delta[2] <= 0.005:
                raise ValueError("手部表面太接近阵列")
            self.translation += delta
            self.update()
            self.last_target_error = 0.0
            return
        finger = next(i for i, chain in enumerate(CHAINS) if index in chain[1:])
        chain = CHAINS[finger]
        level = chain.index(index)
        # Palm anchors cannot leave the palm: dragging MCP rotates its next bone.
        endpoint = chain[min(level+1, 4)] if level == 1 else index
        target = self.points[endpoint] + position - self.points[index]
        old = self.angles[finger].copy()
        bounds = np.deg2rad(np.array([ABDUCTION_LIMITS[finger], *FLEX_LIMITS[finger]]))
        lower = np.array([-bounds[0], 0, 0, 0])
        candidate_angles = self.angles.copy()
        def residual(angles):
            candidate_angles[finger] = angles
            points, _ = self.evaluate(candidate_angles)
            return np.r_[points[endpoint] - target, (angles-old) * 0.00015]
        def jacobian(angles):
            step = np.eye(4) * 0.001
            return np.column_stack([(residual(angles+delta) - residual(angles-delta)) / 0.002
                                    for delta in step])
        solution = least_squares(residual, np.clip(old, lower+1e-6, bounds-1e-6),
                                 bounds=(lower, bounds), jac=jacobian,
                                 max_nfev=35, ftol=1e-6, xtol=1e-6, gtol=1e-8)
        candidate_angles[finger] = solution.x
        points, vertices = self.evaluate(candidate_angles)
        validate_landmarks(points)
        if vertices[:, 2].min() <= 0.005:
            raise ValueError("手部表面太接近阵列")
        self.angles = candidate_angles.copy()
        self.points, self.vertices = points, vertices
        self.last_target_error = float(np.linalg.norm(points[endpoint]-target))

    def animate(self, seconds):
        self.angles[:, 0] = 0
        amount = 0.5 * (1 - np.cos(seconds * 0.8))
        self.angles[:, 1:] = np.deg2rad([25, 35, 20]) * amount
        self.update()
