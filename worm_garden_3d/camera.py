"""Camera basis, view matrix, projections and near-plane clipping.

Model -> world -> camera -> screen (handbook 7).

Camera space: +X right, +Y up, +Z = distance *in front* of the camera.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import config

FLOAT = np.float64


@dataclass
class Camera:
    eye: np.ndarray
    target: np.ndarray
    up_world: np.ndarray = None          # type: ignore[assignment]
    fov_y: float = config.FOV_Y_DEG      # degrees (perspective)
    near: float = config.NEAR_PLANE
    far: float = config.FAR_PLANE
    perspective: bool = True
    # vertical world units visible in orthographic mode (like a zoom)
    ortho_height: float = 12.0

    def __post_init__(self):
        self.eye = np.asarray(self.eye, dtype=FLOAT).copy()
        self.target = np.asarray(self.target, dtype=FLOAT).copy()
        if self.up_world is None:
            self.up_world = np.array([0.0, 1.0, 0.0])
        self.up_world = np.asarray(self.up_world, dtype=FLOAT)

    # -- basis ------------------------------------------------------------
    def basis(self):
        """Return unit (forward, right, up) as used by the view matrix."""
        f = self.target - self.eye
        n = np.linalg.norm(f)
        if n < 1e-9:
            f = np.array([0.0, 0.0, 1.0])
        else:
            f = f / n
        up0 = self.up_world
        if abs(float(np.dot(up0, f))) > 0.999:      # looking straight up/down
            up0 = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        r = np.cross(up0, f)
        r /= np.linalg.norm(r)
        u = np.cross(f, r)
        return f, r, u

    def view_matrix(self) -> np.ndarray:
        """4x4 world -> camera (rotation + translation, row-major numpy)."""
        f, r, u = self.basis()
        m = np.eye(4, dtype=FLOAT)
        m[0, :3] = r
        m[1, :3] = u
        m[2, :3] = f
        m[:3, 3] = -np.array([np.dot(r, self.eye), np.dot(u, self.eye),
                              np.dot(f, self.eye)])
        return m

    # -- projections ------------------------------------------------------
    def focal_px(self, height: int) -> float:
        return (height / 2.0) / math.tan(math.radians(self.fov_y) / 2.0)

    def ortho_scale(self, height: int) -> float:
        """Pixels per world unit for orthographic projection."""
        return height / max(1e-6, self.ortho_height)

    def project_camera(self, cam_pts: np.ndarray, width: int, height: int):
        """Project camera-space points (N,3) -> screen (N,2) float64.

        Callers must clip first; points with depth <= near map to NaN.
        """
        pts = np.asarray(cam_pts, dtype=FLOAT)
        out = np.full((len(pts), 2), np.nan, dtype=FLOAT)
        z = pts[:, 2]
        ok = z > self.near
        if not ok.any():
            return out
        if self.perspective:
            f = self.focal_px(height)
            out[ok, 0] = width / 2.0 + f * pts[ok, 0] / z[ok]
            out[ok, 1] = height / 2.0 - f * pts[ok, 1] / z[ok]
        else:
            s = self.ortho_scale(height)
            out[ok, 0] = width / 2.0 + s * pts[ok, 0]
            out[ok, 1] = height / 2.0 - s * pts[ok, 1]
        return out

    def transform_to_camera(self, world_pts: np.ndarray) -> np.ndarray:
        m = self.view_matrix()
        pts = np.asarray(world_pts, dtype=FLOAT)
        return pts @ m[:3, :3].T + m[:3, 3]

    def screen_to_ray(self, sx: float, sy: float, width: int, height: int,
                      plane_y: float = 0.0):
        """Ray through a screen pixel (inverse projection).

        Returns (origin, direction) in world space.  Works for both
        projections; used by the fireworks mouse interaction.
        """
        f, r, u = self.basis()
        dx = sx - width / 2.0
        dy = sy - height / 2.0
        if self.perspective:
            foc = self.focal_px(height)
            cam_dir = np.array([dx / foc, -dy / foc, 1.0])
        else:
            s = self.ortho_scale(height)
            # parallel rays: shift the origin inside the image plane
            origin = self.eye + r * (dx / s) + u * (-dy / s)
            return origin, f.copy()
        direction = normalize_dir(r * cam_dir[0] + u * cam_dir[1] + f * cam_dir[2])
        return self.eye.copy(), direction

    def ground_intersection(self, sx: float, sy: float, width: int, height: int,
                            plane_y: float = 0.0):
        origin, direction = self.screen_to_ray(sx, sy, width, height, plane_y)
        if abs(direction[1]) < 1e-6:
            return None
        t = (plane_y - origin[1]) / direction[1]
        if t <= 0:
            return None
        return origin + direction * t


def normalize_dir(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


# --------------------------------------------------------------------------
# Near plane clipping (handbook 7.6)
# --------------------------------------------------------------------------
def clip_triangle_near(tri_cam: np.ndarray, near: float):
    """Clip one camera-space triangle against z = near.

    Returns a list of camera-space triangles (0, 1 or 2).  The interpolated
    parameter is exposed as well so callers can clip their own attributes with
    the same t values (the rasterizer keeps attributes *per output vertex*).
    """
    tri = np.asarray(tri_cam, dtype=FLOAT)
    inside = tri[:, 2] >= near
    if inside.all():
        return [(tri, None)]
    if not inside.any():
        return []
    pts = []
    attrs = []      # (source_index_pair, t) for interpolation of attributes
    for i in range(3):
        j = (i + 1) % 3
        a_in, b_in = inside[i], inside[j]
        if a_in:
            pts.append(tri[i])
            attrs.append((i, i, 0.0))
        if a_in != b_in:
            t = (near - tri[i, 2]) / (tri[j, 2] - tri[i, 2])
            pts.append(tri[i] + t * (tri[j] - tri[i]))
            attrs.append((i, j, t))
    if len(pts) == 3:
        return [(np.array(pts), attrs)]
    # 4 points -> two triangles sharing the first vertex
    return [(np.array([pts[0], pts[1], pts[2]]), [attrs[0], attrs[1], attrs[2]]),
            (np.array([pts[0], pts[2], pts[3]]), [attrs[0], attrs[2], attrs[3]])]


def clip_polygon_near(cam_pts: np.ndarray, near: float):
    """Sutherland-Hodgman clip of a convex camera-space polygon against z=near.

    Returns (points, params) where each output point is expressed as
    (i, j, t): point = lerp(cam_pts[i], cam_pts[j], t)  (i == j means an
    original vertex).  Used for wireframe edges and debug overlays.
    """
    pts = np.asarray(cam_pts, dtype=FLOAT)
    n = len(pts)
    out_pts, out_params = [], []
    for k in range(n):
        i, j = k, (k + 1) % n
        a, b = pts[i], pts[j]
        a_in, b_in = a[2] >= near, b[2] >= near
        if a_in:
            out_pts.append(a)
            out_params.append((i, i, 0.0))
        if a_in != b_in:
            t = (near - a[2]) / (b[2] - a[2])
            out_pts.append(a + t * (b - a))
            out_params.append((i, j, t))
    return np.array(out_pts).reshape(-1, 3), out_params


__all__ = ["Camera", "clip_triangle_near", "clip_polygon_near", "normalize_dir"]
