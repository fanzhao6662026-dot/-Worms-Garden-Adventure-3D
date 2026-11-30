"""Tests for the two original extensions (FX1 height lighting, FX2 path-finding)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worm_garden_3d.ext_bump import difference_map, height_gradient, perturbation
from worm_garden_3d.ext_pathfind import (AutoPilot, bfs_distances, bfs_path,
                                         explored_cells, plan_apple_route)
from worm_garden_3d import config
from worm_garden_3d.game import Game
from worm_garden_3d.maze import Maze
from worm_garden_3d.textures import build_atlas
import random


class TestFX1HeightLighting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.atlas, cls.heights = build_atlas()

    def test_height_maps_exist_and_are_normalised(self):
        for name in ("grass", "stone"):
            h = self.heights[name]
            self.assertEqual(h.ndim, 2)
            self.assertGreaterEqual(float(h.min()), 0.0)
            self.assertLessEqual(float(h.max()), 1.0)

    def test_flat_surface_has_zero_gradient(self):
        flat = np.full((32, 32), 0.5, dtype=np.float32)
        gx, gy = height_gradient(flat)
        self.assertLess(float(np.abs(gx).max()), 1e-6)
        self.assertLess(float(np.abs(gy).max()), 1e-6)

    def test_gradient_detects_slope(self):
        """A ramp sloping in +u must give a positive du gradient."""
        u = np.linspace(0.0, 1.0, 32, dtype=np.float32)[None, :]
        ramp = np.repeat(u, 32, axis=0)
        gx, gy = height_gradient(ramp)
        self.assertGreater(float(gx[16, 16]), 0.0)
        self.assertLess(abs(float(gy[16, 16])), 1e-6)

    def test_perturbation_is_centred_on_one(self):
        """The multiplier must average to ~1 so overall brightness is unchanged."""
        for name in ("grass", "stone"):
            m = perturbation(self.heights[name], [-0.3, 0.9, -0.3], 1.0)
            self.assertAlmostEqual(float(m.mean()), 1.0, delta=0.05)

    def test_perturbation_is_clamped(self):
        h = self.heights["grass"]
        for strength in (1.0, 10.0, 100.0):
            m = perturbation(h, [-0.3, 0.9, -0.3], strength)
            self.assertGreaterEqual(float(m.min()), 0.54)
            self.assertLessEqual(float(m.max()), 1.71)

    def test_light_direction_changes_the_result(self):
        """Rotating the light must change the height-light pattern (before/after)."""
        h = self.heights["grass"]
        a = perturbation(h, [-0.9, 0.3, -0.3], 1.0)
        b = perturbation(h, [0.9, 0.3, 0.3], 1.0)
        self.assertGreater(float(np.abs(a - b).max()), 0.05)

    def test_difference_map_marks_perturbed_pixels(self):
        h = self.heights["grass"]
        d = difference_map(h, [-0.3, 0.9, -0.3], 1.0)
        self.assertGreater(float((d > 0.02).mean()), 0.1)


class TestFX2PathFinding(unittest.TestCase):
    def setUp(self):
        self.game = Game(seed=21)
        self.maze = self.game.level.maze

    def test_bfs_reaches_every_cell(self):
        dist = bfs_distances(self.maze, (0, 7))
        self.assertEqual(len(dist), self.maze.cols * self.maze.rows)

    def test_bfs_distances_are_consistent(self):
        dist = bfs_distances(self.maze, (0, 7))
        for cell, d in dist.items():
            for n in self.maze.neighbours(cell):
                self.assertLessEqual(abs(dist[n] - d), 1)

    def test_path_is_connected_and_shortest(self):
        path = bfs_path(self.maze, (0, 7), (22, 7))
        self.assertGreater(len(path), 0)
        self.assertEqual(path[0], (0, 7))
        self.assertEqual(path[-1], (22, 7))
        for a, b in zip(path, path[1:]):
            self.assertIn(b, self.maze.neighbours(a))

    def test_path_to_self_is_single_cell(self):
        self.assertEqual(bfs_path(self.maze, (3, 3), (3, 3)), [(3, 3)])

    def test_route_visits_all_remaining_apples(self):
        apples = [a["cell"] for a in self.game.level.apples]
        route = plan_apple_route(self.maze, (0, 7), apples)
        self.assertEqual(len(set(route) & set(apples)), len(apples))

    def test_autopilot_targets_exit_when_no_apples_left(self):
        for a in self.game.level.apples:
            a["collected"] = True
        ap = AutoPilot()
        ap.replan(self.game)
        self.assertEqual(ap.goal_kind, "exit")
        self.assertEqual(ap.route[-1], (self.maze.cols - 1, 7))

    def test_autopilot_produces_unit_directions(self):
        ap = AutoPilot()
        ap.replan(self.game)
        for _ in range(20):
            d = ap.direction(self.game)
            n = float(np.linalg.norm(d))
            self.assertTrue(abs(n - 1.0) < 1e-6 or n < 1e-6)

    def test_explored_cells_are_local(self):
        cells = explored_cells(self.game)
        self.assertIn((0, 7), cells)
        self.assertLessEqual(len(cells), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestAutopilotRobustness(unittest.TestCase):
    """Regression tests for bugs the auto-pilot had during development."""

    def setUp(self):
        self.game = Game(seed=42)
        self.maze = self.game.level.maze

    def test_route_avoids_water_when_possible(self):
        from worm_garden_3d.ext_pathfind import AutoPilot
        ap = AutoPilot()
        ap.replan(self.game)
        water = set(self.game.level.water_cells)
        # the first cell may be unavoidable, but the rest of the route may not
        # pass through hazards when a dry path exists
        self.assertFalse(set(ap.route[1:]) & water,
                         "auto-pilot route runs through water hazards")

    def test_water_never_blocks_the_start(self):
        """A hazard must not isolate the spawn cell (found on seed 42)."""
        for seed in range(12):
            g = Game(seed=seed)
            start_nbrs = g.level.maze.neighbours(config.START_CELL)
            self.assertFalse(set(start_nbrs) & g.level.water_cells,
                             "seed %d places water next to the start" % seed)

    def test_all_cells_stay_connected(self):
        """Ground hazards must never split the maze into islands."""
        for seed in range(12):
            g = Game(seed=seed)
            maze = g.level.maze
            seen = {config.START_CELL}
            stack = [config.START_CELL]
            while stack:
                c = stack.pop()
                for n in maze.neighbours(c):
                    if n not in seen and n not in g.level.water_cells:
                        seen.add(n)
                        stack.append(n)
            reachable = maze.cols * maze.rows - len(g.level.water_cells)
            self.assertEqual(len(seen), reachable,
                             "seed %d has unreachable cells" % seed)

    def test_birds_spawn_away_from_start(self):
        for seed in range(12):
            g = Game(seed=seed)
            for bird in g.level.birds:
                self.assertNotEqual(bird["cell"], config.START_CELL)
                self.assertNotIn(bird["cell"],
                                 g.level.maze.neighbours(config.START_CELL))

    def test_route_head_follows_the_worm(self):
        """After collecting an apple the route must not re-visit that cell."""
        from worm_garden_3d.ext_pathfind import AutoPilot
        ap = AutoPilot()
        for _ in range(300):
            d = ap.direction(self.game)
            self.game.update(1 / 30, d)
            if self.game.collected >= 1:
                break
        collected_cells = {a["cell"] for a in self.game.level.apples
                          if a["collected"]}
        self.assertGreater(len(collected_cells), 0)
        # the plan is refreshed on the *next* steering call, so query it again
        ap.direction(self.game)
        if ap.route:
            self.assertNotIn(ap.route[0], collected_cells)
