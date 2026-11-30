"""Level state and game rules (ported from the 2D game with 3D collisions).

Retained rules
--------------
* procedural maze regenerated every level
* 9 water hazards placed on random cells that are neither start nor finish
* 4 apples: three at 50 points and one gold at 100 points, never on water
* birds per level = min(2 + level, 8), walking open corridors only
* the exit advances the level only after all four apples are collected
* score persists between levels; R resets score and level together
* a level timer that restarts on every level

Adapted for 3D
--------------
* positions are world-space (X east, Y up, Z south)
* jumping is physical (gravity), not a screen offset
* water is a ground hazard: safe while the worm's feet clear the surface
* bird collision uses a height band, so a jump can carry the worm over a bird
"""
from __future__ import annotations

import math
import random
import time

import numpy as np

from . import config, physics
from .maze import Maze


BIRD_LEASH = 10 ** 9    # unlimited: matches the 2D source's free roaming
                        # (set to ~6 to keep birds near home for an easier game)


def _bfs_from(maze, start) -> dict:
    """Corridor-step distance from ``start`` to every reachable cell."""
    from collections import deque
    dist = {start: 0}
    q = deque([start])
    while q:
        cell = q.popleft()
        d = dist[cell] + 1
        for n in maze.neighbours(cell):
            if n not in dist:
                dist[n] = d
                q.append(n)
    return dist


def _connected(maze, total_cells: int, blocked) -> bool:
    """True when every non-blocked cell is still reachable from the start.

    Used when placing water hazards so the ground obstacles can never split the
    maze into unreachable islands.
    """
    from collections import deque
    start = config.START_CELL
    if start in blocked:
        return False
    seen = {start}
    q = deque([start])
    while q:
        cell = q.popleft()
        for n in maze.neighbours(cell):
            if n in seen or n in blocked:
                continue
            seen.add(n)
            q.append(n)
    return len(seen) >= total_cells - len(blocked)


class Level:
    """One generated level: maze, hazards, collectibles, birds, flags."""

    def __init__(self, index: int, rng: random.Random):
        self.index = index
        self.rng = rng
        self.maze = Maze(rng=rng)
        self.colliders = self.maze.collision_boxes()
        self.wall_boxes = self.maze.border_boxes()
        self.water: list = []
        self.water_cells: set = set()
        self.apples: list = []
        self.birds: list = []
        self.start_xyz = self.maze.cell_center_3d(*config.START_CELL, config.BALL_RADIUS + 0.005)
        self.finish_xyz = self.maze.cell_center_3d(*config.FINISH_CELL, 0.0)
        self._build()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        self._generate_water()
        self._generate_apples()
        self._generate_birds()

    def _generate_water(self) -> None:
        # Exclude the start/finish cells *and* their immediate neighbours: the
        # start cell can have a single opening, so a hazard placed there would
        # trap the player before the first move (found by an automated play
        # test on seed 42, where cell (0,8) is the only neighbour of the start).
        protected = {config.START_CELL, config.FINISH_CELL}
        protected |= set(self.maze.neighbours(config.START_CELL))
        protected |= set(self.maze.neighbours(config.FINISH_CELL))
        cells = [c for c in self.maze.free_cells(exclude=protected)]
        self.rng.shuffle(cells)

        # Only place a hazard if the maze still connects every remaining cell.
        # A hazard is a *ground* obstacle, so two hazards cutting a corridor
        # would isolate a region permanently.
        total = self.maze.cols * self.maze.rows
        placed: set = set()
        for cell in cells:
            if len(placed) >= config.WATER_HOLE_COUNT:
                break
            trial = placed | {cell}
            if _connected(self.maze, total, blocked=trial):
                placed.add(cell)
        for cell in sorted(placed):
            self.water_cells.add(cell)
            self.water.append({
                "cell": cell,
                "pos": self.maze.cell_center_3d(*cell, 0.0),
                "phase": self.rng.uniform(0.0, 2.0 * math.pi),
            })

    def _generate_apples(self) -> None:
        cells = [c for c in self.maze.free_cells(
            exclude=(config.START_CELL, config.FINISH_CELL),
            extra_exclude=self.water_cells)]
        self.rng.shuffle(cells)
        rewards = [("silver", config.SILVER_VALUE)] * 3 + [("gold", config.GOLD_VALUE)]
        for cell, (kind, value) in zip(cells, rewards):
            self.apples.append({
                "cell": cell,
                "pos": self.maze.cell_center_3d(*cell, config.APPLE_HOVER),
                "type": kind,
                "value": value,
                "collected": False,
            })

    def _generate_birds(self) -> None:
        count = min(2 + self.index, 8)
        # Keep birds away from the start cell and its neighbours: a bird that
        # sits next to the spawn point kills the player before they can move
        # (an automated play test on seed 42 caught exactly this).
        protected = {config.START_CELL, config.FINISH_CELL}
        # BFS radius 3 around the spawn: birds wander, so a radius of one cell
        # is not enough to keep them from reaching the player's start.
        frontier = {config.START_CELL}
        for _ in range(3):
            protected |= frontier
            frontier = {n for c in frontier for n in self.maze.neighbours(c)}
        cells = [c for c in self.maze.free_cells(
            exclude=protected, extra_exclude=self.water_cells)]
        self.rng.shuffle(cells)
        for cell in cells[:count]:
            nbrs = self.maze.neighbours(cell)
            if not nbrs:
                continue
            self.birds.append({
                "cell": cell,
                "home": cell,
                "leash": BIRD_LEASH,
                "dist": _bfs_from(self.maze, cell),
                "target": self.rng.choice(nbrs),
                "previous": cell,
                "pos": self.maze.cell_center_3d(*cell, config.BIRD_FLY_HEIGHT),
                "speed": config.ENEMY_SPEED + self.rng.uniform(-10, 20) / config.WORLD_UNIT_PX * 50 / 50,
                "flap": self.rng.uniform(0.0, 6.28),
            })

    # ------------------------------------------------------------------
    def update_birds(self, dt: float) -> None:
        """Move each bird towards its target cell centre (2D port)."""
        for bird in self.birds:
            current = bird["pos"]
            target = self.maze.cell_center_3d(*bird["target"], config.BIRD_FLY_HEIGHT)
            delta = target - current
            distance = float(np.linalg.norm(delta))
            if distance <= 0.04:
                bird["pos"] = target.copy()
                bird["previous"] = bird["cell"]
                bird["cell"] = bird["target"]
                nbrs = self.maze.neighbours(bird["cell"])
                if nbrs:
                    alternatives = [n for n in nbrs if n != bird["previous"]]
                    choices = alternatives or nbrs
                    # Patrol a leash around the home cell: a bird that wanders
                    # the whole maze eventually camps on the spawn point and the
                    # player is knocked back before they can move (measured: one
                    # bird came within a single cell of the start).
                    # The 2D source lets birds roam the whole maze
                    # (get_available_neighbors is unrestricted), so the leash is
                    # unlimited by default to keep the rule identical.  Setting
                    # BIRD_LEASH to a small number keeps birds near their home
                    # cell, which makes the level easier but departs from the
                    # original; the report discusses the trade-off.
                    leash = bird["leash"]
                    if leash < 10 ** 8:
                        bounded = [n for n in choices
                                   if bird["dist"].get(n, 10 ** 9) <= leash]
                        if bounded:
                            choices = bounded
                    bird["target"] = self.rng.choice(choices)
            else:
                bird["pos"] = current + delta / distance * min(bird["speed"] * dt, distance)
            bird["flap"] += dt * 14.0


class Game:
    """Owns the level, the player, the score and the timer."""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.score = 0
        self.level_number = 1
        self.collected = 0
        self.player = physics.Player(np.zeros(3))
        self.particles = []
        self.pending_particles = []
        self.start_time = time.time()
        self.elapsed = 0.0
        self.flash = 0.0
        self.last_event = ""
        self.generate_level()

    # ------------------------------------------------------------------
    def generate_level(self) -> None:
        self.level = Level(self.level_number, self.rng)
        self.collected = 0
        self.player.reset(self.level.start_xyz)
        self.particles.clear()
        self.start_time = time.time()
        self.elapsed = 0.0

    def restart(self) -> None:
        self.score = 0
        self.level_number = 1
        self.particles.clear()
        self.generate_level()

    # ------------------------------------------------------------------
    @property
    def exit_open(self) -> bool:
        return self.collected >= config.TOTAL_MEDALS

    def update(self, dt: float, direction_xz: np.ndarray) -> None:
        self.elapsed = time.time() - self.start_time
        self.player.move(direction_xz, dt, self.level.colliders)
        self.player.update_vertical(dt)
        self.level.update_birds(dt)
        self._check_hazards()
        self._collect_apples()
        self._check_finish()
        self.flash = max(0.0, self.flash - dt * 2.0)

    def _check_hazards(self) -> None:
        if physics.in_water(self.player, [w["pos"] for w in self.level.water]):
            self._respawn("splash")
            return
        for bird in self.level.birds:
            if physics.hits_bird(self.player, bird["pos"]):
                self._respawn("bird")
                return

    def _respawn(self, reason: str) -> None:
        self.player.reset(self.level.start_xyz)
        self.last_event = reason
        self.flash = 1.0

    def _collect_apples(self) -> None:
        for apple in self.level.apples:
            if apple["collected"]:
                continue
            if physics.reaches_apple(self.player, apple["pos"]):
                apple["collected"] = True
                self.score += apple["value"]
                self.collected += 1
                self.last_event = "apple"
                self.flash = 0.6

    def _check_finish(self) -> None:
        if physics.dist3(self.player.pos, self.level.finish_xyz) < config.FINISH_TRIGGER_RADIUS:
            if self.exit_open:
                self.next_level()
            else:
                # Original 2D rule: reaching the exit too early sends the worm
                # back to the start (reset_ball), it is not ignored.
                self._respawn("locked")
                self.flash = 0.8

    def next_level(self) -> None:
        self.level_number += 1
        self.generate_level()
        self.last_event = "level"

    # ------------------------------------------------------------------
    @property
    def timer_text(self) -> str:
        m = int(self.elapsed // 60)
        s = int(self.elapsed % 60)
        return f"{m:02d}:{s:02d}"


__all__ = ["Game", "Level"]
