"""Maze generation and world-space conversion.

The topology is a *direct port* of the supplied 2D game (``generate_maze``):
depth-first recursive backtracking over an ``COLS x ROWS`` grid storing
``N/E/S/W`` wall flags, with the west wall of the start cell and the east wall
of the finish cell removed.  Nothing about the algorithm changes; only the
coordinate frame is new (see :mod:`config` and the report, section 2).
"""
from __future__ import annotations

import random

import numpy as np

from . import config

DIRECTIONS = {
    "N": (0, -1, "S"),
    "E": (1, 0, "W"),
    "S": (0, 1, "N"),
    "W": (-1, 0, "E"),
}


class Maze:
    """Wall-flag grid plus the 3D helpers every other module uses."""

    def __init__(self, cols: int = config.COLS, rows: int = config.ROWS,
                 rng: random.Random | None = None,
                 start_cell: tuple | None = None, finish_cell: tuple | None = None):
        self.cols = cols
        self.rows = rows
        self.rng = rng or random.Random()
        # Start/finish default to the original game's mid-row flags, but any
        # grid size can supply its own (used by the debug mazes).
        if start_cell is None:
            start_cell = (0, min(config.START_CELL[1], rows - 1))
        if finish_cell is None:
            finish_cell = (cols - 1, min(config.FINISH_CELL[1], rows - 1))
        self.start_cell = tuple(start_cell)
        self.finish_cell = tuple(finish_cell)
        self.cells = []          # list of dicts, indexed [row][col]
        self.generate()

    # ------------------------------------------------------------------
    def generate(self) -> None:
        """Depth-first backtracker (identical rules to the 2D original)."""
        self.cells = [
            [{"walls": {"N": True, "E": True, "S": True, "W": True},
              "visited": False} for _ in range(self.cols)]
            for _ in range(self.rows)
        ]
        start = self.start_cell
        stack = [start]
        sx, sy = start
        self.cells[sy][sx]["visited"] = True
        while stack:
            x, y = stack[-1]
            neighbours = []
            for direction, (dx, dy, opposite) in DIRECTIONS.items():
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.cols and 0 <= ny < self.rows \
                        and not self.cells[ny][nx]["visited"]:
                    neighbours.append((nx, ny, direction, opposite))
            if neighbours:
                nx, ny, direction, opposite = self.rng.choice(neighbours)
                self.cells[y][x]["walls"][direction] = False
                self.cells[ny][nx]["walls"][opposite] = False
                self.cells[ny][nx]["visited"] = True
                stack.append((nx, ny))
            else:
                stack.pop()
        # entrance (west of the start) and exit (east of the finish)
        self.cells[start[1]][start[0]]["walls"]["W"] = False
        fx, fy = self.finish_cell
        self.cells[fy][fx]["walls"]["E"] = False

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------
    def walls(self, col: int, row: int) -> dict:
        return self.cells[row][col]["walls"]

    def neighbours(self, cell) -> list:
        """Open (unwalled) neighbours of a cell - the bird navigation rule."""
        x, y = cell
        out = []
        for direction, (dx, dy, _opposite) in DIRECTIONS.items():
            if not self.cells[y][x]["walls"][direction]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.cols and 0 <= ny < self.rows:
                    out.append((nx, ny))
        return out

    def is_open(self, col: int, row: int, direction: str) -> bool:
        """True when the worm can walk from (col,row) through that side."""
        if not (0 <= col < self.cols and 0 <= row < self.rows):
            return False
        if self.cells[row][col]["walls"][direction]:
            return False
        dx, dy, _opp = DIRECTIONS[direction]
        return 0 <= col + dx < self.cols and 0 <= row + dy < self.rows

    # ------------------------------------------------------------------
    # 3D conversion (handbook section 4)
    # ------------------------------------------------------------------
    @staticmethod
    def cell_center_3d(col: int, row: int, height: float = 0.0) -> np.ndarray:
        """Cell centre in world units: x = col + 0.5, z = row + 0.5."""
        return np.array([col + 0.5, height, row + 0.5], dtype=float)

    def cell_of(self, x: float, z: float) -> tuple:
        """World X/Z -> integer (col, row)."""
        col = int(np.floor(x))
        row = int(np.floor(z))
        col = min(max(col, 0), self.cols - 1)
        row = min(max(row, 0), self.rows - 1)
        return col, row

    def world_bounds(self):
        return (0.0, 0.0, float(self.cols), float(self.rows))

    # ------------------------------------------------------------------
    def border_boxes(self
                     ):
        """Wall prisms generated from the *original* N/W + boundary rule.

        The 2D ``draw_maze`` draws only north and west walls for every cell and
        adds east walls in the last column and south walls in the last row.
        That rule avoids duplicates; it is reused verbatim so the 3D walls match
        the 2D openings exactly.  Returns (centre_xyz, size_xyz) pairs.
        """
        boxes = []
        t = config.WALL_THICKNESS
        h = config.WALL_HEIGHT
        # Walls stand slightly below the grass so their foot never fights the
        # ground plane in the depth buffer.
        sink = 0.06
        hh = h + sink
        yc = (h - sink) / 2
        for row in range(self.rows):
            for col in range(self.cols):
                w = self.cells[row][col]["walls"]
                if w["N"]:
                    boxes.append(((col + 0.5, yc, row + t / 2), (1.0, hh, t)))
                if w["W"]:
                    boxes.append(((col + t / 2, yc, row + 0.5), (t, hh, 1.0)))
                if col == self.cols - 1 and w["E"]:
                    boxes.append(((col + 1 - t / 2, yc, row + 0.5), (t, hh, 1.0)))
                if row == self.rows - 1 and w["S"]:
                    boxes.append(((col + 0.5, yc, row + 1 - t / 2), (1.0, hh, t)))
        return boxes

    # ------------------------------------------------------------------
    def collision_boxes(self):
        """AABBs in world X/Z used by the physics (footprint, not visuals).

        This mirrors the 2D ``get_wall_rectangles`` overlap so a wall blocks the
        worm on both sides even where two cells share it.
        """
        t = config.WALL_THICKNESS
        boxes = []
        for row in range(self.rows):
            for col in range(self.cols):
                w = self.cells[row][col]["walls"]
                if w["N"]:
                    boxes.append((col - t / 2, col + 1 + t / 2, row - t / 2, row + t / 2))
                if w["W"]:
                    boxes.append((col - t / 2, col + t / 2, row - t / 2, row + 1 + t / 2))
                if col == self.cols - 1 and w["E"]:
                    boxes.append((col + 1 - t / 2, col + 1 + t / 2,
                                  row - t / 2, row + 1 + t / 2))
                if row == self.rows - 1 and w["S"]:
                    boxes.append((col - t / 2, col + 1 + t / 2,
                                  row + 1 - t / 2, row + 1 + t / 2))
        return boxes

    # ------------------------------------------------------------------
    def free_cells(self, exclude=(), extra_exclude=()):
        """All cells except the excluded ones (start/finish/hazards)."""
        skip = set(exclude) | set(extra_exclude)
        return [(x, y) for y in range(self.rows) for x in range(self.cols)
                if (x, y) not in skip]


def cell_center_3d(col, row, height=0.0):
    """Module-level helper (handbook 4.1 worked example)."""
    return np.array([col + 0.5, height, row + 0.5], dtype=float)


def old_screen_to_world(pos2d, height=config.BALL_RADIUS):
    """Convert an original screen-space pixel position into world units."""
    old_x, old_y = pos2d
    return np.array([(old_x - 40) / config.WORLD_UNIT_PX,
                     height,
                     (old_y - 95) / config.WORLD_UNIT_PX], dtype=float)


__all__ = ["Maze", "DIRECTIONS", "cell_center_3d", "old_screen_to_world"]
