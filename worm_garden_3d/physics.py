"""Movement, wall collision, jumping and height-aware hazard tests.

Horizontal navigation stays on the X/Z ground plane exactly like the 2D game
(circle against axis-aligned wall rectangles, resolved one axis at a time so
the worm slides along walls).  Height (Y) is now a real physical quantity with
gravity, which replaces the 2D ``sin`` screen offset.
"""
from __future__ import annotations

import math

import numpy as np

from . import config


class Player:
    """The worm's physical state (position, velocity, animation)."""

    def __init__(self, start_xyz: np.ndarray):
        self.reset(start_xyz)

    # ------------------------------------------------------------------
    def reset(self, start_xyz: np.ndarray) -> None:
        # Assign a fresh array (never mutate ``start_xyz`` in place: callers pass
        # the level's own start vector, which must stay intact).
        p = np.array(start_xyz, dtype=float, copy=True)
        p[1] = config.BALL_RADIUS + config.WORM_SAFETY_LIFT
        self.pos = p
        self.vel_y = 0.0
        self.grounded = True
        self.jump_cooldown = 0.0
        self.heading = np.array([1.0, 0.0])          # last horizontal (dx, dz)
        self.moving = False
        self.step_phase = 0.0
        # segment trail: world positions of the previous head positions
        self.trail = [self.pos.copy() for _ in range(config.WORM_SEGMENTS + 2)]
        self.airborne_t = 0.0

    @property
    def ground_y(self) -> float:
        """Height of the worm centre when standing on the grass."""
        return config.BALL_RADIUS + config.WORM_SAFETY_LIFT

    @property
    def feet_y(self) -> float:
        return self.pos[1] - config.BALL_RADIUS

    @property
    def height_above_ground(self) -> float:
        return max(0.0, self.pos[1] - self.ground_y)

    # ------------------------------------------------------------------
    def try_jump(self) -> bool:
        if self.grounded and self.jump_cooldown <= 0.0:
            self.vel_y = config.JUMP_SPEED
            self.grounded = False
            self.jump_cooldown = config.JUMP_COOLDOWN
            return True
        return False

    # ------------------------------------------------------------------
    def update_vertical(self, dt: float) -> None:
        """Euler integration of the vertical motion (handbook 11.3)."""
        if self.jump_cooldown > 0.0:
            self.jump_cooldown = max(0.0, self.jump_cooldown - dt)
        if not self.grounded or self.vel_y != 0.0:
            self.vel_y -= config.GRAVITY * dt
            self.pos[1] += self.vel_y * dt
            if self.pos[1] <= self.ground_y:
                self.pos[1] = self.ground_y
                self.vel_y = 0.0
                self.grounded = True
            else:
                self.grounded = False
            self.airborne_t += dt
        # pushing a segment trail point every small distance keeps the body smooth
        head = self.trail[0]
        if (self.trail[0][0] != self.pos[0]) or (self.trail[0][2] != self.pos[2]) \
                or abs(self.trail[0][1] - self.pos[1]) > 1e-4:
            self.trail.insert(0, self.pos.copy())
            del self.trail[config.WORM_SEGMENTS + 2:]

    # ------------------------------------------------------------------
    def move(self, direction_xz: np.ndarray, dt: float, colliders) -> None:
        """Circle-vs-AABB collision with per-axis resolution (2D port)."""
        d = np.asarray(direction_xz, dtype=float)
        n = math.hypot(d[0], d[1])
        self.moving = n > 1e-6
        if not self.moving:
            return
        d = d / n
        self.heading = d.copy()
        self.step_phase += n * config.BALL_SPEED * dt * 3.0
        movement = d * config.BALL_SPEED * dt
        max_step = max(0.02, config.WALL_THICKNESS / 2)
        steps = max(1, int(math.ceil(max(abs(movement[0]), abs(movement[1])) / max_step)))
        step = movement / steps
        radius = config.BALL_RADIUS
        # A jumped worm whose body is above the wall top passes over walls
        # (handbook 11.4: "jumping must not pass through a wall unless the worm
        # genuinely clears its top").
        clears = self.feet_y > config.WALL_HEIGHT - config.JUMP_TOLERANCE
        for _ in range(steps):
            if not clears:
                nx = self.pos[0] + step[0]
                if not circle_hits_xz(nx, self.pos[2], radius, colliders):
                    self.pos[0] = nx
                nz = self.pos[2] + step[1]
                if not circle_hits_xz(self.pos[0], nz, radius, colliders):
                    self.pos[2] = nz
            else:
                self.pos[0] += step[0]
                self.pos[2] += step[1]
        self.heading = d.copy()


# --------------------------------------------------------------------------
# Collision primitives (handbook 11.2)
# --------------------------------------------------------------------------
def circle_hits_xz(px: float, pz: float, radius: float, boxes) -> bool:
    """Circle against rectangular footprints given as (x0, x1, z0, z1).

    ``boxes`` may be a single box or an iterable of boxes, so the handbook's
    one-box numerical test works unchanged.
    """
    r2 = radius * radius
    if len(boxes) == 4 and not hasattr(boxes[0], "__len__"):
        boxes = (boxes,)
    for x0, x1, z0, z1 in boxes:
        cx = max(x0, min(px, x1))
        cz = max(z0, min(pz, z1))
        dx = px - cx
        dz = pz - cz
        if dx * dx + dz * dz < r2:
            return True
    return False


def dist_xz(a, b) -> float:
    return math.hypot(a[0] - b[0], a[2] - b[2])


def dist3(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


# --------------------------------------------------------------------------
# Hazard rules (explicitly height aware)
# --------------------------------------------------------------------------
def in_water(player: Player, hazards) -> bool:
    """Water only hurts while the worm's feet are below the safe clearance."""
    if player.feet_y > config.WATER_SAFE_CLEARANCE:
        return False
    limit = config.BALL_RADIUS + config.WATER_HOLE_RADIUS
    for h in hazards:
        if dist_xz(player.pos, h) < limit:
            return True
    return False


def hits_bird(player: Player, bird_pos) -> bool:
    """Birds fly at a fixed band; jump over or duck under to pass safely."""
    if dist_xz(player.pos, bird_pos) >= config.BIRD_COLLIDE_RADIUS:
        return False
    lo, hi = config.BIRD_HEIGHT_BAND
    worm_lo = player.feet_y
    worm_hi = player.pos[1] + config.BALL_RADIUS
    return not (worm_hi < lo or worm_lo > hi)


def reaches_apple(player: Player, apple_pos) -> bool:
    """3D sphere test so a jumping worm collects apples it touches in the air."""
    return dist3(player.pos, apple_pos) < config.APPLE_COLLECT_RADIUS + 0.04


__all__ = ["Player", "circle_hits_xz", "in_water", "hits_bird", "reaches_apple",
           "dist_xz", "dist3"]
