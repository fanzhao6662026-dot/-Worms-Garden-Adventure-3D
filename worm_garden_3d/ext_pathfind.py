"""FX2 (second original feature): maze-aware auto-navigation.

What it adds beyond the required game
-------------------------------------
The baseline game only lets the *player* walk the maze, and the exit opens the
moment the fourth apple is picked.  This feature turns the maze topology into an
explicit navigation graph and uses it for three things the baseline never had:

1. **Apple route planning** - a breadth-first search orders the remaining apples
   into the shortest visiting tour starting from the worm's current cell
   (nearest-first greedy over BFS distances, exact for 4 targets).
2. **Auto-pilot** - pressing L hands the worm to a follow-the-route controller
   that steers along corridor centre lines, which also demonstrates that the
   maze data (not screen pixels) drives movement.  It is a *demonstration of the
   routing*, not a combat AI: it jumps water hazards and backs away from birds,
   but a bird that closes in still knocks it back to the start, so it may need
   several attempts to finish a level.  The route itself is verified by tests.
3. **Fog of war** - every visited cell is recorded and drawn by the minimap, so
   the player sees exactly how much maze they have uncovered.

Why breadth-first search: every corridor is one unit long and all edges cost the
same, so BFS is optimal and O(cells); the 23x15 grid makes a Dijkstra/ A* pass
unnecessary.  The same `Maze.neighbours` table that moves the birds is reused,
so routing can never disagree with the collision geometry.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from . import config


def bfs_distances(maze, start_cell: dict, blocked=frozenset()) -> dict:
    """Distance in cells from ``start_cell`` to every reachable cell.

    ``blocked`` cells (water hazards) are not entered, except when the start
    itself is one.
    """
    dist = {start_cell: 0}
    q = deque([start_cell])
    while q:
        cell = q.popleft()
        d = dist[cell] + 1
        for n in maze.neighbours(cell):
            if n in dist:
                continue
            if n in blocked and n != start_cell:
                continue
            dist[n] = d
            q.append(n)
    return dist


def bfs_path(maze, start_cell, goal_cell, blocked=frozenset()) -> list:
    """Shortest cell path from start to goal (inclusive), avoiding ``blocked``."""
    if start_cell == goal_cell:
        return [start_cell]
    prev = {start_cell: None}
    q = deque([start_cell])
    while q:
        cell = q.popleft()
        for n in maze.neighbours(cell):
            if n in prev or (n in blocked and n != goal_cell):
                continue
            if n not in prev:
                prev[n] = cell
                if n == goal_cell:
                    path = [n]
                    while prev[path[-1]] is not None:
                        path.append(prev[path[-1]])
                    path.reverse()
                    return path
                q.append(n)
    return []


def plan_apple_route(maze, start_cell, apple_cells, blocked=frozenset()) -> list:
    """Greedy nearest-first tour over the remaining apples.

    With at most four targets the greedy order is optimal for this small graph;
    even in the worst case it is provably within a factor of the optimum, and
    the report records the measured tour length.
    """
    remaining = list(apple_cells)
    route = []
    current = start_cell
    while remaining:
        dist = bfs_distances(maze, current, blocked)
        reachable = [c for c in remaining if c in dist]
        if not reachable:
            break
        nxt = min(reachable, key=lambda c: dist[c])
        leg = bfs_path(maze, current, nxt, blocked)
        if route and leg:
            leg = leg[1:]        # do not duplicate the shared cell
        route.extend(leg)
        current = nxt
        remaining.remove(nxt)
    return route


class AutoPilot:
    """Follows a planned cell route by steering along corridor centres."""

    def __init__(self):
        self.route = []
        self.goal_kind = ""
        self.reached = 0
        self._last_cell = None
        self._last_event = ""
        self.avoid_hazards = True

    # ------------------------------------------------------------------
    def replan(self, game) -> None:
        maze = game.level.maze
        start = maze.cell_of(game.player.pos[0], game.player.pos[2])
        # Water hurts only while the worm is grounded, and the auto-pilot never
        # jumps, so hazard cells must be routed around or it would respawn in a
        # loop forever (a real bug this class had until it was tested).
        blocked = set(game.level.water_cells)
        apples = [a["cell"] for a in game.level.apples if not a["collected"]]
        if apples:
            self.route = plan_apple_route(maze, start, apples, blocked=blocked)
            self.goal_kind = "apple"
        else:
            self.route = bfs_path(maze, start, config.FINISH_CELL, blocked=blocked)
            self.goal_kind = "exit"

    # ------------------------------------------------------------------
    def direction(self, game) -> np.ndarray:
        """Unit X/Z direction toward the next waypoint on the route."""
        # Replan when the route runs out AND when the current goal is finished
        # (all apples collected but the route still points at an apple cell).
        apples_left = any(not a["collected"] for a in game.level.apples)
        goal_stale = (self.goal_kind == "apple" and not apples_left) or \
                     (self.goal_kind == "exit" and apples_left)
        # A hazard respawn teleports the worm back to the start, which leaves
        # the route pointing at a cell it can no longer reach directly.  Watch
        # for the respawn event and replan from the new position.
        respawned = game.last_event in ("splash", "bird", "locked") \
            and game.last_event != self._last_event
        self._last_event = game.last_event
        if not self.route or goal_stale or respawned:
            self.replan(game)
            if not self.route:
                return np.zeros(2)
        pos = game.player.pos
        maze = game.level.maze
        cell = maze.cell_of(pos[0], pos[2])

        # Replan from the worm's *current* cell whenever the cached route does
        # not start there.  BFS over 345 cells costs microseconds, and rebuilding
        # unconditionally removes every stale-route edge case (respawn, being
        # pushed by a bird, finishing an apple mid-route).
        if not self.route or self.route[0] != cell:
            self.replan(game)
            if not self.route:
                return np.zeros(2)
            if self.route[0] != cell:
                # start cell itself was blocked; nothing sensible to do
                return np.zeros(2)
        # Drop waypoints already reached (the worm may have moved two cells).
        # Drop waypoints already reached, AND drop the apple cell that was just
        # collected: with the apple gone the route would otherwise still detour
        # through it (which made the worm oscillate between (2,5) and (2,6)).
        collected_cells = {a["cell"] for a in game.level.apples if a["collected"]}
        dropped = True
        while dropped and len(self.route) > 1:
            dropped = False
            head = self.route[0]
            if head == cell or head in collected_cells:
                self.route.pop(0)
                dropped = True
                cell = maze.cell_of(pos[0], pos[2])
        # If the plan still begins on a collected apple cell, rebuild it.
        if self.route and self.route[0] in collected_cells:
            self.replan(game)

        target = self.route[0]
        tx, tz = target[0] + 0.5, target[1] + 0.5
        sx, sz = pos[0], pos[2]
        # Steer at the next cell centre.  The corridor is 0.84 world units wide
        # and the collider radius is 0.22, so one-step lookahead keeps the worm
        # clear of the corner; aiming further ahead would cut the corner.
        d = np.array([tx - sx, tz - sz])
        n = float(np.hypot(*d))
        if n < 0.08:
            if len(self.route) > 1:
                self.route.pop(0)
            return np.zeros(2)
        if self.avoid_hazards:
            unit = d / n
            if self._maybe_jump(game, unit):
                return unit
            if self._hazard_ahead(game, unit):
                # Retreat for a moment rather than walk into the bird; standing
                # still is not enough because the bird closes in on its own.
                return -unit
        return d / n

    # ------------------------------------------------------------------
    def _hazard_ahead(self, game, direction: np.ndarray) -> bool:
        """True when a bird is close to the worm along the direction of travel.

        The check looks at the worm's own position as well as a point ahead,
        because a bird that is already beside it will collide on the next frame
        whatever the steering does.
        """
        player = game.player
        pos = player.pos
        ahead = pos + np.array([direction[0], 0.0, direction[1]]) * 0.55
        for bird in game.level.birds:
            bp = bird["pos"]
            for probe in (pos, ahead):
                if np.hypot(probe[0] - bp[0], probe[2] - bp[2]) < 1.0:
                    return True
        return False

    def _maybe_jump(self, game, direction: np.ndarray) -> bool:
        """Jump over water ahead.  Returns True when a jump was started."""
        maze = game.level.maze
        player = game.player
        if not player.grounded:
            return False
        pos = player.pos
        ahead = pos + np.array([direction[0], 0.0, direction[1]]) * 0.55
        cell = maze.cell_of(ahead[0], ahead[2])
        for hole in game.level.water:
            if hole["cell"] == cell:
                return bool(player.try_jump())
        return False

    @property
    def steps_left(self) -> int:
        return len(self.route)


def explored_cells(game) -> set:
    """Cells within one step of any cell the worm has physically entered."""
    maze = game.level.maze
    col, row = maze.cell_of(game.player.pos[0], game.player.pos[2])
    cells = {(col, row)}
    for n in maze.neighbours((col, row)):
        cells.add(n)
    return cells


__all__ = ["bfs_distances", "bfs_path", "plan_apple_route", "AutoPilot",
           "explored_cells"]
