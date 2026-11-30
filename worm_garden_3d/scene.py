"""Scene graph: turns game state into renderable triangle batches.

Static geometry (ground, maze walls) is built once per level and cached;
dynamic geometry (worm, apples, birds, water, flags, particles) is rebuilt every
frame.  Everything lives in world space, so the renderer never needs to know
about the game rules.
"""
from __future__ import annotations

import math

import numpy as np

from . import config, geometry as G
from .raster import MATERIAL_INDEX as M, mesh_to_batch
from .transforms import (identity, rotation_y, scale, translation, translation_v,
                         face_matrix, normalize)

F32 = np.float32


# --------------------------------------------------------------------------
# Static level geometry (cached)
# --------------------------------------------------------------------------
class StaticScene:
    """Ground plane + maze walls for one level, built once."""

    def __init__(self, level, ground_margin: float = 6.0):
        self.level = level
        self.batches = []
        self._build_ground(ground_margin)
        self._build_walls()

    def _build_ground(self, margin: float) -> None:
        w = self.level.maze.cols + 2 * margin
        d = self.level.maze.rows + 2 * margin
        # subdivided so near-plane clipping and mip selection stay local
        div_x = int(max(8, w * 2))
        div_z = int(max(8, d * 2))
        mesh = G.plane(w, d, tile=1.0, center=(self.level.maze.cols / 2,
                                               -0.03, self.level.maze.rows / 2),
                       div_x=div_x, div_z=div_z)
        self.batches.append(mesh_to_batch(mesh, identity(), M["grass"],
                                          tag="ground", two_sided=True,
                                          casts_shadow=False))

    def _build_walls(self) -> None:
        """Wall prisms with world-scaled UVs.

        The unit cube has 0..1 UVs on every face.  Scaling a box without
        scaling its UVs would stretch the stone texture by the box size (a 6
        unit wall would smear one tile over six metres), so each face's UVs are
        multiplied by the two world dimensions it actually spans.
        """
        cube = G.unit_cube()
        tris, uvs = [], []
        base_uv = cube.uvs.reshape(6, 4, 2)          # 6 faces x 4 corners
        for center, size in self.level.wall_boxes:
            sx, sy, sz = size
            model = translation(*center) @ scale(sx, sy, sz)
            v = cube.vertices @ model[:3, :3].T + model[:3, 3]
            tris.append(v[cube.triangles])
            # face order in unit_cube: -Z, +Z, -Y, +Y, +X, -X
            face_scale = (sx, sy), (sx, sy), (sx, sz), (sx, sz), (sz, sy), (sz, sy)
            face_uv = np.empty((6, 4, 2), dtype=np.float32)
            for f, (su, sv) in enumerate(face_scale):
                face_uv[f] = base_uv[f] * np.array([su, sv], dtype=np.float32)
            uvs.append(face_uv.reshape(24, 2)[cube.triangles])
        if tris:
            from .raster import make_batch
            self.batches.append(make_batch(np.concatenate(tris), np.concatenate(uvs),
                                           M["stone"], tag="walls"))

    def shadow_batches(self):
        return [b for b in self.batches if b.casts_shadow]


# --------------------------------------------------------------------------
# Dynamic geometry (rebuilt each frame)
# --------------------------------------------------------------------------
_SPHERE = G.sphere(6, 10)
_SPHERE_HI = G.sphere(8, 12)
_CONE = G.cone(0.055, 0.14, 6)
_DISC = G.disc(1.0, 18)


def _batch(mesh, model, material, **kw):
    return mesh_to_batch(mesh, model, M[material], **kw)


def worm_batches(player) -> list:
    """Segmented worm with orientation, squash/stretch and eyes."""
    out = []
    trail = player.trail
    heading = player.heading
    yaw = math.atan2(heading[0], heading[1])
    # vertical squash while grounded, stretch in the air
    lift = player.height_above_ground
    squash = 1.0 + (0.10 if lift < 1e-3 else 0.16 * min(1.0, lift * 2))
    radii = config.WORM_SEGMENT_RADIUS
    n = len(radii)
    for i in range(n):
        idx = min(i * 2, len(trail) - 1)
        p = trail[idx]
        r = radii[i]
        wobble = math.sin(player.step_phase * 0.9 + i * 0.9) * 0.012 if player.moving else 0.0
        model = (translation(p[0], p[1] + wobble + 0.01, p[2])
                 @ rotation_y(yaw)
                 @ scale(r, r * squash, r * 1.05))
        mat = "skin" if i % 2 == 0 else "skin_dark"
        out.append(_batch(_SPHERE, model, mat, tag="worm", dynamic=True))
    # head is the frontmost segment, slightly larger
    head = trail[0]
    hr = radii[0] * 1.06
    head_model = (translation(head[0], head[1] + 0.012, head[2])
                  @ rotation_y(yaw) @ scale(hr, hr * squash, hr * 1.08))
    out.append(_batch(_SPHERE_HI, head_model, "skin", tag="worm", dynamic=True))
    # eyes: two small spheres offset forward/up/side of the head
    fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    side = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    for s in (-1.0, 1.0):
        eye_pos = head + fwd * hr * 0.72 + side * s * hr * 0.46 + np.array([0, hr * 0.42, 0])
        out.append(_batch(_SPHERE, translation_v(eye_pos) @ scale(hr * 0.30),
                          "eye_white", tag="worm", dynamic=True))
        pupil_pos = eye_pos + fwd * hr * 0.22 + np.array([0, 0, 0])
        out.append(_batch(_SPHERE, translation_v(pupil_pos) @ scale(hr * 0.16),
                          "eye_black", tag="worm", dynamic=True))
    return out


def apple_batches(level, t: float) -> list:
    out = []
    for apple in level.apples:
        if apple["collected"]:
            continue
        bob = math.sin(t * 3.0 + apple["pos"][0]) * 0.035
        base = apple["pos"].copy()
        base[1] += bob
        mat = "apple_red" if apple["type"] == "silver" else "apple_gold"
        spin = t * 0.8 + apple["pos"][2]
        r = config.APPLE_RADIUS
        out.append(_batch(_SPHERE_HI,
                          translation(*base) @ rotation_y(spin) @ scale(r, r * 0.92, r),
                          mat, tag="apple", dynamic=True))
        # stem + leaf
        out.append(_batch(G.cylinder(0.018, 0.10, 6),
                          translation(base[0], base[1] + r * 0.85, base[2]),
                          "stem", tag="apple", dynamic=True))
        out.append(_batch(_SPHERE,
                          translation(base[0] + 0.055, base[1] + r * 1.0, base[2])
                          @ rotation_y(spin) @ scale(0.075, 0.018, 0.045),
                          "leaf", tag="apple", dynamic=True))
        # contact shadow blob on the grass
        out.append(_batch(_DISC, translation(base[0], 0.004, base[2])
                          @ scale(r * 1.5, 1.0, r * 1.5), "stone_dark",
                          tag="shadow", two_sided=True, casts_shadow=False))
    return out


def bird_batches(level, t: float) -> list:
    out = []
    for bird in level.birds:
        p = bird["pos"]
        target = level.maze.cell_center_3d(*bird["target"], p[1])
        d = target - p
        yaw = math.atan2(d[0], d[2]) if np.linalg.norm(d[[0, 2]]) > 1e-4 else 0.0
        flap = math.sin(bird["flap"]) * 0.55
        root = translation(p[0], p[1], p[2]) @ rotation_y(yaw)
        # body
        out.append(_batch(_SPHERE, root @ scale(0.13, 0.10, 0.19),
                          "bird_body", tag="bird", dynamic=True))
        # head
        out.append(_batch(_SPHERE, root @ translation(0, 0.06, 0.15)
                          @ scale(0.085), "bird_body", tag="bird", dynamic=True))
        # beak
        out.append(_batch(_CONE, root @ translation(0, 0.05, 0.21)
                          @ rotation_y(math.pi / 2), "beak", tag="bird", dynamic=True))
        # wings
        for s in (-1.0, 1.0):
            wing = (root @ translation(s * 0.11, 0.02, 0.0)
                    @ rotation_y(0) @ rotation_z_axis(s * flap))
            out.append(_batch(_SPHERE, wing @ scale(0.16, 0.02, 0.11),
                              "bird_wing", tag="bird", dynamic=True))
        # contact shadow
        out.append(_batch(_DISC, translation(p[0], 0.005, p[2])
                          @ scale(0.17, 1.0, 0.17), "stone_dark",
                          tag="shadow", two_sided=True, casts_shadow=False))
    return out


def rotation_z_axis(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[0, 0] = c
    m[0, 1] = -s
    m[1, 0] = s
    m[1, 1] = c
    return m


def water_batches(level, t: float) -> list:
    """Animated ponds: a rippled disc plus a darker basin ring."""
    out = []
    for hole in level.water:
        pos = hole["pos"]
        ripple = math.sin(t * 3.0 + hole["phase"])
        s = 1.0 + ripple * 0.06
        r = config.WATER_HOLE_RADIUS
        # basin (slightly larger, dark)
        out.append(_batch(_DISC, translation(pos[0], 0.001, pos[2])
                          @ scale(r * 1.18, 1.0, r * 1.18), "pond_bed",
                          tag="water", two_sided=True, casts_shadow=False))
        # water surface
        out.append(_batch(_DISC, translation(pos[0], 0.012 + ripple * 0.004, pos[2])
                          @ scale(r * s, 1.0, r * s), "water",
                          tag="water", two_sided=True, casts_shadow=False))
    return out


def flag_batches(level, t: float) -> list:
    out = []
    # start flag (green, west of the start cell)
    sx, _, sz = level.start_xyz
    out.extend(_pole(sx - 0.42, sz, t, "flag_start", start=True))
    # finish flag (checkered, east of the finish cell)
    fx = level.finish_xyz[0] + 0.42
    out.extend(_pole(fx, level.finish_xyz[2], t, "flag_finish", start=False))
    return out


def _pole(x: float, z: float, t: float, material: str, start: bool) -> list:
    out = []
    height = 0.72
    out.append(_batch(G.cylinder(0.022, height, 8),
                      translation(x, 0.0, z), "wood", tag="flag"))
    out.append(_batch(G.sphere(5, 8), translation(x, height, z) @ scale(0.035),
                      "gold", tag="flag", dynamic=True))
    flag = G.flag_quad(0.34 if start else 0.30, 0.20, cols=6)
    # wave the flag in its own local space (time-dependent vertex displacement)
    v = flag.vertices.copy()
    for i in range(len(v)):
        u = v[i, 0] / max(1e-6, (0.34 if start else 0.30))
        v[i, 2] += math.sin(t * 4.0 + u * 5.0) * 0.035 * u
    wave = G.Mesh(v, flag.triangles, flag.uvs)
    model = translation(x + 0.02, height - 0.02, z)
    out.append(_batch(wave, model, material, tag="flag", dynamic=True, two_sided=True))
    return out


def build_frame(game, t: float):
    """Return (static_batches, dynamic_batches) for the current state."""
    dyn = []
    dyn.extend(water_batches(game.level, t))
    dyn.extend(flag_batches(game.level, t))
    dyn.extend(apple_batches(game.level, t))
    dyn.extend(bird_batches(game.level, t))
    dyn.extend(worm_batches(game.player))
    return dyn


__all__ = ["StaticScene", "build_frame", "worm_batches", "apple_batches",
           "bird_batches", "water_batches", "flag_batches"]
