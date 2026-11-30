"""Camera rig: presets, orbit, zoom, smoothing and follow mode.

The rig holds *intent* (preset, orbit angle, zoom) and produces the world-space
:class:`~worm_garden_3d.camera.Camera` the renderer consumes.  All presets look
at the worm or at the maze centre, and every constraint is clamped so the camera
can never flip or leave the world.
"""
from __future__ import annotations

import math

import numpy as np

from . import config
from .camera import Camera

PRESETS = ("elevated", "side", "follow", "top")


class CameraRig:
    def __init__(self, cols: int = config.COLS, rows: int = config.ROWS):
        self.cols = cols
        self.rows = rows
        self.preset = "elevated"
        self.orbit = math.radians(-90.0)     # orbit around the target (radians)
        self.pitch = math.radians(52.0)      # elevation angle
        self.zoom = 1.0
        self.perspective = True
        self.fov = config.FOV_Y_DEG
        self.ortho_height = 20.0
        self.smooth_eye = None
        self.smooth_target = None
        self.follow_offset = 1.9

    # ------------------------------------------------------------------
    def cycle_preset(self, delta: int = 1) -> str:
        i = (PRESETS.index(self.preset) + delta) % len(PRESETS)
        self.preset = PRESETS[i]
        if self.preset == "top":
            self.pitch = math.radians(88.0)
        elif self.preset == "side":
            self.pitch = math.radians(18.0)
        elif self.preset == "elevated":
            self.pitch = math.radians(52.0)
        return self.preset

    def orbit_by(self, radians: float) -> None:
        self.orbit += radians

    def zoom_by(self, factor: float) -> None:
        self.zoom = float(min(3.2, max(0.45, self.zoom * factor)))

    # ------------------------------------------------------------------
    def target_and_distance(self, player_pos: np.ndarray):
        maze_cx, maze_cz = self.cols * 0.5, self.rows * 0.5
        if self.preset == "follow":
            target = np.array([player_pos[0], 0.32, player_pos[2]], dtype=float)
            dist = max(3.2, 4.2 * self.zoom)
        elif self.preset == "side":
            target = np.array([player_pos[0], 0.30, player_pos[2]], dtype=float)
            dist = 6.0 * self.zoom
        elif self.preset == "top":
            target = np.array([maze_cx, 0.0, maze_cz], dtype=float)
            dist = 16.0 * self.zoom
        else:                                  # elevated overview
            target = np.array([maze_cx, 0.0, maze_cz], dtype=float)
            dist = 17.0 * self.zoom
        return target, dist

    # ------------------------------------------------------------------
    @staticmethod
    def _clear_of_walls(eye: np.ndarray, colliders, margin: float = 0.45) -> bool:
        """True when the eye sits outside every wall footprint (+margin)."""
        x, z = float(eye[0]), float(eye[2])
        for x0, x1, z0, z1 in colliders:
            if x0 - margin < x < x1 + margin and z0 - margin < z < z1 + margin:
                return False
        return True

    def _pull_back(self, target: np.ndarray, eye: np.ndarray, colliders,
                   min_dist: float = 1.6) -> np.ndarray:
        """Move the eye toward the target until it is outside the maze walls.

        Without this the camera can end up *inside* a wall when following the
        worm in a narrow corridor, which produces extreme near-plane geometry
        and unreadable frames.  The eye only ever moves closer to the target,
        so the view direction (and the aim) is preserved.
        """
        if colliders is None:
            return eye
        d = eye - target
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return eye
        direction = d / length
        steps = 24
        for i in range(steps + 1):
            dist = length * (1.0 - i / steps)
            if dist < min_dist:
                break
            candidate = target + direction * dist
            if self._clear_of_walls(candidate, colliders):
                return candidate
        return target + direction * min_dist

    def build(self, player_pos: np.ndarray, dt: float, colliders=None) -> Camera:
        target, dist = self.target_and_distance(player_pos)
        cp = math.cos(self.pitch)
        eye = target + np.array([math.cos(self.orbit) * cp,
                                 math.sin(self.pitch),
                                 math.sin(self.orbit) * cp]) * dist
        # keep the camera above the walls
        eye[1] = max(eye[1], 1.0)
        eye = self._pull_back(target, eye, colliders)
        if self.smooth_eye is None:
            self.smooth_eye = eye
            self.smooth_target = target
        else:
            k = 1.0 - math.exp(-8.0 * max(1e-3, dt))
            self.smooth_eye = self.smooth_eye + (eye - self.smooth_eye) * k
            self.smooth_target = self.smooth_target + (target - self.smooth_target) * k
        cam = Camera(eye=self.smooth_eye.copy(),
                     target=self.smooth_target.copy(),
                     fov_y=self.fov,
                     perspective=self.perspective,
                     ortho_height=self.ortho_height * self.zoom)
        return cam

    def snap(self) -> None:
        self.smooth_eye = None
        self.smooth_target = None


__all__ = ["CameraRig", "PRESETS"]
