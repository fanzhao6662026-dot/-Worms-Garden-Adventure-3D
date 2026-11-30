"""3D particle system: worm sparks and click fireworks.

Particles keep the original fields (pos, vel, life, max_life, size, colour) but
pos/vel are now 3-component world-space vectors, so they behave correctly when
the camera orbits.  Drawing projects each particle through the same camera and
performs a depth test against the z-buffer, so a spark behind a wall is hidden
(handbook 13.1).
"""
from __future__ import annotations

import math
import random

import numpy as np
import pygame

from . import config


class ParticleSystem:
    MAX = config.MAX_PARTICLES

    def __init__(self):
        self.items: list = []
        self._spark_accum = 0.0

    # ------------------------------------------------------------------
    def clear(self) -> None:
        self.items.clear()

    def _add(self, p) -> None:
        self.items.append(p)
        if len(self.items) > self.MAX:
            del self.items[:len(self.items) - self.MAX]

    # ------------------------------------------------------------------
    def spark(self, pos) -> None:
        """Small upward-biased sparks (2D create_spark, in 3D)."""
        self._spark_accum += 1.0 / 60.0
        if self._spark_accum < config.SPARK_INTERVAL:
            return
        self._spark_accum = 0.0
        ang = random.uniform(0.0, 2.0 * math.pi)
        speed = random.uniform(30.0, 150.0) / config.WORLD_UNIT_PX
        self._add({
            "pos": np.asarray(pos, dtype=float).copy(),
            "vel": np.array([math.cos(ang) * speed, random.uniform(0.2, 0.9),
                             math.sin(ang) * speed]),
            "life": random.uniform(0.4, 1.0),
            "max_life": 1.0,
            "size": random.randint(2, 4),
            "color": config.SPARK_COLOR,
            "gravity": 2.4,
        })

    def firework(self, pos) -> None:
        """Radial burst in 3D (original create_firework, in 3D)."""
        centre = np.asarray(pos, dtype=float)
        for _ in range(random.randint(70, 110)):
            theta = random.uniform(0.0, 2.0 * math.pi)
            phi = math.acos(random.uniform(-0.35, 1.0))
            speed = random.uniform(100.0, 350.0) / config.WORLD_UNIT_PX
            v = np.array([math.sin(phi) * math.cos(theta),
                          math.cos(phi),
                          math.sin(phi) * math.sin(theta)]) * speed
            life = random.uniform(0.8, 1.6)
            self._add({
                "pos": centre.copy(),
                "vel": v,
                "life": life,
                "max_life": life,
                "size": random.randint(2, 5),
                "color": random.choice(config.FIREWORK_COLORS),
                "gravity": 6.0,
            })

    # ------------------------------------------------------------------
    def update(self, dt: float) -> None:
        alive = []
        for p in self.items:
            p["vel"][1] -= p["gravity"] * dt
            p["vel"] *= 0.97 ** (dt * 60.0)
            p["pos"] += p["vel"] * dt
            if p["pos"][1] < 0.02:                 # bounce softly on the grass
                p["pos"][1] = 0.02
                p["vel"][1] *= -0.32
            p["life"] -= dt
            if p["life"] > 0.0:
                alive.append(p)
        self.items[:] = alive

    # ------------------------------------------------------------------
    def draw(self, surface, camera, renderer, screen_size) -> None:
        if not self.items:
            return
        sw, sh = screen_size
        bw, bh = renderer.width, renderer.height
        sx_scale, sy_scale = sw / bw, sh / bh
        pts = np.array([p["pos"] for p in self.items], dtype=float)
        camv = camera.transform_to_camera(pts)
        near = camera.near
        for i, p in enumerate(self.items):
            z = camv[i, 2]
            if z <= near:
                continue
            if camera.perspective:
                f = camera.focal_px(bh)
                px = bw * 0.5 + f * camv[i, 0] / z
                py = bh * 0.5 - f * camv[i, 1] / z
            else:
                s = camera.ortho_scale(bh)
                px = bw * 0.5 + s * camv[i, 0]
                py = bh * 0.5 - s * camv[i, 1]
            ix, iy = int(px), int(py)
            if not (0 <= ix < bw and 0 <= iy < bh):
                continue
            # depth test against the z-buffer so walls hide particles
            if z > float(renderer.depth[iy, ix]) + 0.02:
                continue
            alpha = max(0.0, p["life"] / p["max_life"])
            colour = tuple(int(c * alpha) for c in p["color"])
            size = max(1, int(p["size"] * alpha * (2.0 if camera.perspective else 1.4)))
            pygame.draw.circle(surface, colour,
                               (int(ix * sx_scale), int(iy * sy_scale)), size)


__all__ = ["ParticleSystem"]
