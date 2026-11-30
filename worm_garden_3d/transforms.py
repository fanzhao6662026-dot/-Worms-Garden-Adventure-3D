"""4x4 homogeneous transforms and small vector helpers.

Convention (handbook 5.2): column vectors, right handed axes
X = east, Y = up, Z = south.  A model matrix is applied right to left:
``p_world = T @ R @ S @ p_local``.
"""
from __future__ import annotations

import numpy as np

FLOAT = np.float64


# --------------------------------------------------------------------------
# Basic matrix builders
# --------------------------------------------------------------------------
def identity() -> np.ndarray:
    return np.eye(4, dtype=FLOAT)


def translation(tx: float, ty: float, tz: float) -> np.ndarray:
    m = np.eye(4, dtype=FLOAT)
    m[0, 3] = tx
    m[1, 3] = ty
    m[2, 3] = tz
    return m


def translation_v(v) -> np.ndarray:
    v = np.asarray(v, dtype=FLOAT)
    return translation(v[0], v[1], v[2])


def scale(sx: float, sy: float | None = None, sz: float | None = None) -> np.ndarray:
    if sy is None:
        sy = sx
    if sz is None:
        sz = sx
    return np.diag([sx, sy, sz, 1.0]).astype(FLOAT)


def rotation_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0, 0],
                     [0, c, -s, 0],
                     [0, s, c, 0],
                     [0, 0, 0, 1]], dtype=FLOAT)


def rotation_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s, 0],
                     [0, 1, 0, 0],
                     [-s, 0, c, 0],
                     [0, 0, 0, 1]], dtype=FLOAT)


def rotation_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, 0],
                     [s, c, 0, 0],
                     [0, 0, 1, 0],
                     [0, 0, 0, 1]], dtype=FLOAT)


def compose(*mats: np.ndarray) -> np.ndarray:
    """Multiply matrices left-to-right: compose(T, R, S) == T @ R @ S."""
    out = np.eye(4, dtype=FLOAT)
    for m in mats:
        out = out @ m
    return out


# --------------------------------------------------------------------------
# Vector utilities (handbook 5.1 / 5.3)
# --------------------------------------------------------------------------
def normalize(v) -> np.ndarray:
    v = np.asarray(v, dtype=FLOAT)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.zeros_like(v)
    return v / n


def transform_point(m: np.ndarray, xyz) -> np.ndarray:
    """Apply a 4x4 matrix to a *position* (w = 1)."""
    v = np.empty(4, dtype=FLOAT)
    v[:3] = np.asarray(xyz, dtype=FLOAT)
    v[3] = 1.0
    return (m @ v)[:3]


def transform_direction(m: np.ndarray, xyz) -> np.ndarray:
    """Apply a 4x4 matrix to a *direction* (w = 0): translation is ignored."""
    v = np.empty(4, dtype=FLOAT)
    v[:3] = np.asarray(xyz, dtype=FLOAT)
    v[3] = 0.0
    return (m @ v)[:3]


def transform_points(m: np.ndarray, points) -> np.ndarray:
    """Vectorised transform of an (N, 3) array of positions."""
    pts = np.asarray(points, dtype=FLOAT)
    if pts.size == 0:
        return pts.reshape(0, 3)
    return pts @ m[:3, :3].T + m[:3, 3]


def normal_matrix(m: np.ndarray) -> np.ndarray:
    """3x3 inverse-transpose for transforming normals under non-uniform scale."""
    a = m[:3, :3]
    try:
        return np.linalg.inv(a).T
    except np.linalg.LinAlgError:      # degenerate (zero) scale
        return np.eye(3)


def transform_normals(m: np.ndarray, normals) -> np.ndarray:
    n = np.asarray(normals, dtype=FLOAT) @ normal_matrix(m).T
    lengths = np.linalg.norm(n, axis=-1, keepdims=True)
    lengths[lengths < 1e-12] = 1.0
    return n / lengths


def yaw(angle: float) -> np.ndarray:
    return rotation_y(angle)


def face_matrix(position, forward_xz, up_hint=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Model matrix that places an object at ``position`` facing ``forward_xz``.

    Local convention of the procedural meshes: +Z is 'forward', +Y is 'up'.
    Returns ``T * R * S`` with identity scale (scale separately if needed).
    """
    pos = np.asarray(position, dtype=FLOAT)
    f = normalize(np.array([forward_xz[0], 0.0, forward_xz[2]], dtype=FLOAT))
    if np.linalg.norm(f) < 0.5:       # zero horizontal direction -> keep default
        f = np.array([0.0, 0.0, 1.0])
    up_hint = normalize(up_hint)
    right = normalize(np.cross(up_hint, f))
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    up = np.cross(f, right)
    r = np.eye(4, dtype=FLOAT)
    r[0, :3] = right
    r[1, :3] = up
    r[2, :3] = f
    return translation_v(pos) @ r


__all__ = [
    "identity", "translation", "translation_v", "scale",
    "rotation_x", "rotation_y", "rotation_z", "compose",
    "normalize", "transform_point", "transform_direction", "transform_points",
    "normal_matrix", "transform_normals", "yaw", "face_matrix",
]
