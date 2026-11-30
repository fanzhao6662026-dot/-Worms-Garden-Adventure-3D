"""Meshes: vertices, triangles, per-vertex attributes and procedural shapes.

A :class:`Mesh` stores *local* coordinates.  Triangles are listed with
counter-clockwise winding when seen from outside, so ``normalize((B-A) x (C-A))``
points outward (handbook 6.1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

FLOAT = np.float64
F32 = np.float32


@dataclass
class Mesh:
    vertices: np.ndarray                    # (N, 3) float64
    triangles: np.ndarray                   # (T, 3) int32
    uvs: np.ndarray | None = None           # (N, 2) float32, optional
    normals: np.ndarray | None = None       # (N, 3) float32, optional (smooth shading)

    def __post_init__(self):
        self.vertices = np.ascontiguousarray(self.vertices, dtype=FLOAT)
        self.triangles = np.ascontiguousarray(self.triangles, dtype=np.int32)
        if self.uvs is not None:
            self.uvs = np.ascontiguousarray(self.uvs, dtype=F32)
        if self.normals is not None:
            self.normals = np.ascontiguousarray(self.normals, dtype=F32)

    @property
    def triangle_count(self) -> int:
        return len(self.triangles)

    @property
    def vertex_count(self) -> int:
        return len(self.vertices)

    def transformed(self, model: np.ndarray) -> "Mesh":
        """Return a copy placed in world space by ``model``.

        Positions use w=1; normals use the inverse transpose of the 3x3 part so
        non-uniform scaling stays correct (handbook 5.3).
        """
        from .transforms import transform_points
        v = transform_points(model, self.vertices)
        n = None
        if self.normals is not None:
            from .transforms import normal_matrix
            n = self.normals @ normal_matrix(model).astype(F32).T
            lengths = np.linalg.norm(n, axis=1, keepdims=True)
            lengths[lengths < 1e-9] = 1.0
            n = (n / lengths).astype(F32)
        return Mesh(v, self.triangles, self.uvs, n)

    def face_normals(self) -> np.ndarray:
        a = self.vertices[self.triangles[:, 0]]
        b = self.vertices[self.triangles[:, 1]]
        c = self.vertices[self.triangles[:, 2]]
        n = np.cross(b - a, c - a)
        lengths = np.linalg.norm(n, axis=1, keepdims=True)
        lengths[lengths < 1e-12] = 1.0
        return n / lengths

    def edges(self) -> np.ndarray:
        """Unique triangle edges as an (E, 2) index array (wireframe debugging)."""
        t = self.triangles
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=0)
        e.sort(axis=1)
        return np.unique(e, axis=0)


def merge(*meshes: Mesh) -> Mesh:
    """Concatenate meshes that share the same attribute layout."""
    if len(meshes) == 1:
        return meshes[0]
    verts, tris, uvs, norms = [], [], [], []
    offset = 0
    use_uv = all(m.uvs is not None for m in meshes)
    use_n = all(m.normals is not None for m in meshes)
    for m in meshes:
        verts.append(m.vertices)
        tris.append(m.triangles + offset)
        offset += len(m.vertices)
        if use_uv:
            uvs.append(m.uvs)
        if use_n:
            norms.append(m.normals)
    return Mesh(np.concatenate(verts),
                np.concatenate(tris),
                np.concatenate(uvs) if use_uv else None,
                np.concatenate(norms) if use_n else None)


# --------------------------------------------------------------------------
# Cube (handbook 6.1) - used for walls, poles, window frames
# --------------------------------------------------------------------------
CUBE_VERTICES = np.array([
    [-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5],
    [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5],
], dtype=FLOAT)

# 2 triangles per face, counter-clockwise seen from outside
CUBE_TRIANGLES = np.array([
    (0, 2, 1), (0, 3, 2),   # -Z
    (4, 5, 6), (4, 6, 7),   # +Z
    (0, 1, 5), (0, 5, 4),   # -Y
    (3, 6, 2), (3, 7, 6),   # +Y
    (1, 2, 6), (1, 6, 5),   # +X
    (0, 4, 7), (0, 7, 3),   # -X
], dtype=np.int32)


def unit_cube() -> Mesh:
    """Cube centred on the origin, side 1, with per-face UVs."""
    uv = np.array([
        (0, 0), (1, 0), (1, 1), (0, 1),      # -Z
        (0, 0), (1, 0), (1, 1), (0, 1),      # +Z
        (0, 0), (1, 0), (1, 1), (0, 1),      # -Y
        (0, 0), (1, 0), (1, 1), (0, 1),      # +Y
        (0, 0), (1, 0), (1, 1), (0, 1),      # +X
        (0, 0), (1, 0), (1, 1), (0, 1),      # -X
    ], dtype=F32)
    # Duplicate vertices so every face owns its own UV square.
    verts = np.empty((24, 3), FLOAT)
    tris = np.empty((12, 3), np.int32)
    face_order = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                  (3, 7, 6, 2), (1, 2, 6, 5), (0, 4, 7, 3)]
    for f, quad in enumerate(face_order):
        for k in range(4):
            verts[f * 4 + k] = CUBE_VERTICES[quad[k]]
        # quad order above is CCW as a polygon; split into two CCW triangles
        base = f * 4
        tris[f * 2] = (base + 0, base + 1, base + 2)
        tris[f * 2 + 1] = (base + 0, base + 2, base + 3)
    return Mesh(verts, tris, uv)


def box_mesh(size, uv_scale=(1.0, 1.0)) -> Mesh:
    """Axis aligned box centred on the origin with explicit size."""
    m = unit_cube()
    sx, sy, sz = size
    v = m.vertices * np.array([sx, sy, sz], FLOAT)
    uv = m.uvs.copy()
    # scale the world-space UV density so small boxes do not smear textures
    uv[:, 0] *= uv_scale[0]
    uv[:, 1] *= uv_scale[1]
    return Mesh(v, m.triangles, uv)


# --------------------------------------------------------------------------
# Poles and flags
# --------------------------------------------------------------------------
def cylinder(radius: float, height: float, segments: int = 12,
             cap_top: bool = True) -> Mesh:
    """Open or capped cylinder standing on Y=0, with cylindrical UVs."""
    verts, uvs, tris = [], [], []
    for k in range(segments + 1):
        a = 2.0 * math.pi * k / segments
        x, z = math.cos(a) * radius, math.sin(a) * radius
        u = k / segments
        verts.append((x, 0.0, z))
        verts.append((x, height, z))
        uvs.append((u * 2.0, 0.0))
        uvs.append((u * 2.0, height * 2.0))
    for k in range(segments):
        i = k * 2
        tris.append((i, i + 2, i + 3))
        tris.append((i, i + 3, i + 1))
    if cap_top:
        c0 = len(verts)
        verts.append((0.0, height, 0.0))
        uvs.append((0.5, 0.5))
        ring = []
        for k in range(segments):
            a = 2.0 * math.pi * k / segments
            verts.append((math.cos(a) * radius, height, math.sin(a) * radius))
            uvs.append((0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)))
            ring.append(len(verts) - 1)
        for k in range(segments):
            tris.append((c0, ring[(k + 1) % segments], ring[k]))
    return Mesh(np.array(verts, FLOAT), np.array(tris, np.int32), np.array(uvs, F32))


def flag_quad(width: float, height: float, cols: int = 8, rows: int = 1) -> Mesh:
    """Rectangle hanging from the origin towards +X and -Y, with UVs full-face.

    Additional attribute for waving is not stored; the scene applies a
    vertex-space wave displacement each frame (see ``assets.wave_flag``).
    """
    verts, uvs, tris = [], [], []
    for r in range(rows + 1):
        for c in range(cols + 1):
            u = c / cols
            v = r / rows
            verts.append((u * width, -v * height, 0.0))
            uvs.append((u, 1.0 - v))
    for r in range(rows):
        for c in range(cols):
            i = r * (cols + 1) + c
            tris.append((i, i + cols + 1, i + cols + 2))
            tris.append((i, i + cols + 2, i + 1))
    return Mesh(np.array(verts, FLOAT), np.array(tris, np.int32), np.array(uvs, F32))


# --------------------------------------------------------------------------
# Primitive shapes for the characters
# --------------------------------------------------------------------------
_CACHE: dict = {}


def sphere(rings: int = 8, segments: int = 12) -> Mesh:
    """Unit-radius sphere with polar UVs (UV seam duplicated)."""
    key = ("sphere", rings, segments)
    if key in _CACHE:
        return _CACHE[key]
    verts, uvs, tris = [], [], []
    for r in range(rings + 1):
        phi = math.pi * r / rings              # 0 at the north pole
        y = math.cos(phi)
        rad = math.sin(phi)
        for s in range(segments + 1):
            th = 2.0 * math.pi * s / segments
            x, z = rad * math.cos(th), rad * math.sin(th)
            verts.append((x, y, z))
            uvs.append((s / segments, r / rings))
    width = segments + 1
    for r in range(rings):
        for s in range(segments):
            a = r * width + s
            b = a + width
            if r != 0:
                tris.append((a, a + 1, b))
            if r != rings - 1:
                tris.append((a + 1, b + 1, b))
    mesh = Mesh(np.array(verts, FLOAT), np.array(tris, np.int32), np.array(uvs, F32))
    normals = mesh.vertices / np.maximum(
        np.linalg.norm(mesh.vertices, axis=1, keepdims=True), 1e-9)
    mesh.normals = normals.astype(F32)
    _CACHE[key] = mesh
    return mesh


def ellipsoid(rx: float, ry: float, rz: float, rings: int = 8, segments: int = 12) -> Mesh:
    key = ("ellipsoid", rx, ry, rz, rings, segments)
    if key in _CACHE:
        return _CACHE[key]
    m = sphere(rings, segments)
    v = m.vertices * np.array([rx, ry, rz], FLOAT)
    n = m.normals.astype(FLOAT) / np.array([rx, ry, rz], FLOAT)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    mesh = Mesh(v, m.triangles, m.uvs, n.astype(F32))
    _CACHE[key] = mesh
    return mesh


def cone(radius: float, height: float, segments: int = 8) -> Mesh:
    """Cone pointing along +X: the base disc sits at x = 0, the tip at x = height."""
    verts = [(0.0, 0.0, 0.0)]                     # base centre
    uvs = [(0.0, 0.5)]
    ring_idx = []
    for k in range(segments + 1):
        a = 2.0 * math.pi * k / segments
        ring_idx.append(len(verts))
        verts.append((0.0, -math.cos(a) * radius, math.sin(a) * radius))
        uvs.append((k / segments, 0.5))
    tip_index = len(verts)
    verts.append((height, 0.0, 0.0))
    uvs.append((1.0, 0.5))
    tris = []
    for k in range(segments):
        a, b = ring_idx[k], ring_idx[k + 1]
        tris.append((0, b, a))                    # base cap (faces -X)
        tris.append((tip_index, a, b))            # side (faces outward)
    return Mesh(np.array(verts, FLOAT), np.array(tris, np.int32), np.array(uvs, F32))


def disc(radius: float, segments: int = 24) -> Mesh:
    """Flat disc in the XZ plane facing up (+Y), centred on the origin."""
    verts = [(0.0, 0.0, 0.0)]
    uvs = [(0.5, 0.5)]
    for k in range(segments + 1):
        a = 2.0 * math.pi * k / segments
        verts.append((math.cos(a) * radius, 0.0, math.sin(a) * radius))
        uvs.append((0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)))
    tris = []
    for k in range(segments):
        tris.append((0, 1 + k, 2 + k))
    return Mesh(np.array(verts, FLOAT), np.array(tris, np.int32), np.array(uvs, F32))


def ring(inner: float, outer: float, segments: int = 24) -> Mesh:
    verts, uvs, tris = [], [], []
    for k in range(segments + 1):
        a = 2.0 * math.pi * k / segments
        c, s = math.cos(a), math.sin(a)
        verts.append((c * inner, 0.0, s * inner))
        verts.append((c * outer, 0.0, s * outer))
        uvs.append((0.5 + 0.5 * c * inner / outer, 0.5 + 0.5 * s * inner / outer))
        uvs.append((0.5 + 0.5 * c, 0.5 + 0.5 * s))
    for k in range(segments):
        i = k * 2
        tris.append((i, i + 1, i + 3))
        tris.append((i, i + 3, i + 2))
    return Mesh(np.array(verts, FLOAT), np.array(tris, np.int32), np.array(uvs, F32))


def plane(width: float, depth: float, tile: float = 1.0, center=(0.0, 0.0, 0.0),
          div_x: int = 1, div_z: int = 1) -> Mesh:
    """Horizontal grid facing +Y with tiled UVs.  width along X, depth along Z.

    Subdividing the ground (``div_x``/``div_z`` > 1) is important: near-plane
    clipping and the rasteriser work per triangle, so a large floor made of a
    single quad would be clipped into enormous pieces.  Subdivision also lets
    the per-triangle mip level follow the local texture density.
    """
    cx, cy, cz = center
    hw, hd = width / 2, depth / 2
    nx, nz = max(1, int(div_x)), max(1, int(div_z))
    verts, uvs = [], []
    for j in range(nz + 1):
        for i in range(nx + 1):
            fx, fz = i / nx, j / nz
            verts.append((cx - hw + width * fx, cy, cz - hd + depth * fz))
            uvs.append((fx * width / tile, fz * depth / tile))
    tris = []
    stride = nx + 1
    for j in range(nz):
        for i in range(nx):
            a = j * stride + i
            b = a + 1
            c = a + stride + 1
            d = a + stride
            # counter-clockwise seen from +Y
            tris.append((a, d, c))
            tris.append((a, c, b))
    tris = np.array(tris, np.int32)
    normals = np.tile(np.array([0, 1, 0], F32), (len(verts), 1))
    return Mesh(np.array(verts, FLOAT), tris, np.array(uvs, F32), normals)


__all__ = [
    "Mesh", "merge", "unit_cube", "box_mesh", "cylinder", "flag_quad",
    "sphere", "ellipsoid", "cone", "disc", "ring", "plane", "CUBE_VERTICES",
]
