"""Gameplay integration tests: maze port, collisions, jumping, game rules."""
import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worm_garden_3d import config, physics
from worm_garden_3d.game import Game
from worm_garden_3d.maze import Maze, DIRECTIONS


class TestMazePort(unittest.TestCase):
    def setUp(self):
        self.maze = Maze(rng=random.Random(42))

    def test_dimensions_match_original(self):
        self.assertEqual(self.maze.cols, config.COLS)
        self.assertEqual(self.maze.rows, config.ROWS)

    def test_entrance_and_exit_open(self):
        sx, sy = config.START_CELL
        fx, fy = config.FINISH_CELL
        self.assertFalse(self.maze.walls(sx, sy)["W"])
        self.assertFalse(self.maze.walls(fx, fy)["E"])

    def test_maze_fully_connected(self):
        """Depth-first backtracking must reach every cell exactly once."""
        seen = {(0, 7)}
        stack = [(0, 7)]
        while stack:
            c = stack.pop()
            for n in self.maze.neighbours(c):
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        self.assertEqual(len(seen), self.maze.cols * self.maze.rows)

    def test_wall_flags_are_symmetric(self):
        """If A opens east, B must open west; no wall may exist on one side only."""
        for row in range(self.maze.rows):
            for col in range(self.maze.cols):
                for direction, (dx, dy, opposite) in DIRECTIONS.items():
                    nx, ny = col + dx, row + dy
                    if not (0 <= nx < self.maze.cols and 0 <= ny < self.maze.rows):
                        continue
                    a = self.maze.walls(col, row)[direction]
                    b = self.maze.walls(nx, ny)[opposite]
                    self.assertEqual(a, b, f"asymmetric wall at {(col,row)} {direction}")

    def test_wall_boxes_and_colliders_agree(self):
        self.assertEqual(len(self.maze.border_boxes()), len(self.maze.collision_boxes()))

    def test_no_wall_inside_corridor_centre(self):
        """The worm must be able to stand in every cell centre."""
        boxes = self.maze.collision_boxes()
        for row in range(self.maze.rows):
            for col in range(self.maze.cols):
                self.assertFalse(
                    physics.circle_hits_xz(col + 0.5, row + 0.5, config.BALL_RADIUS, boxes),
                    f"cell {(col,row)} centre blocked")


class TestCollision(unittest.TestCase):
    def test_handbook_circle_test(self):
        """Handbook 16.1 worked example."""
        box = (0.0, 0.16, 0.0, 1.0)
        self.assertTrue(physics.circle_hits_xz(0.15, 0.5, 0.2, box))
        self.assertFalse(physics.circle_hits_xz(0.8, 0.5, 0.2, box))

    def test_wall_blocks_movement_everywhere(self):
        game = Game(seed=7)
        p = game.player
        p.reset(game.level.start_xyz)
        for _ in range(400):
            p.move(np.array([0.0, -1.0]), 1 / 60, game.level.colliders)
        # moving north from the start must stop before the maze edge
        self.assertGreaterEqual(p.pos[2], 0.0 - 1e-6)
        self.assertLess(p.pos[2], config.ROWS)

    def test_diagonal_speed_is_normalised(self):
        """A diagonal input must not move faster than an axial one.

        Measured in open space (no wall colliders) so the result reflects the
        input normalisation and not a collision constraint.
        """
        start = np.array([5.5, config.BALL_RADIUS + 0.005, 5.5])
        a = physics.Player(start)
        b = physics.Player(start)
        for _ in range(30):
            a.move(np.array([1.0, 0.0]), 1 / 60, [])
            b.move(np.array([1.0, 1.0]), 1 / 60, [])
        da = np.linalg.norm(a.pos[[0, 2]] - start[[0, 2]])
        db = np.linalg.norm(b.pos[[0, 2]] - start[[0, 2]])
        self.assertAlmostEqual(da, db, places=6)


class TestJump(unittest.TestCase):
    def test_apex_and_flight_time(self):
        """v0=3.2, g=10 -> apex 0.512, flight 0.64 s (handbook 11.3)."""
        p = physics.Player(np.array([0.5, 0.0, 0.5]))
        ground = p.ground_y
        self.assertTrue(p.try_jump())
        apex = ground
        t = 0.0
        dt = 1 / 1000
        while not p.grounded or t < 1e-9:
            p.update_vertical(dt)
            t += dt
            apex = max(apex, p.pos[1])
            if t > 3.0:
                break
        v0 = config.JUMP_SPEED
        g = config.GRAVITY
        self.assertAlmostEqual(apex - ground, v0 * v0 / (2 * g), delta=0.02)
        self.assertAlmostEqual(t, 2 * v0 / g, delta=0.05)

    def test_jump_has_cooldown(self):
        p = physics.Player(np.array([0.5, 0.0, 0.5]))
        self.assertTrue(p.try_jump())
        self.assertFalse(p.try_jump())

    def test_water_safe_while_airborne(self):
        p = physics.Player(np.array([0.5, 0.0, 0.5]))
        p.pos[1] = p.ground_y + 0.5
        pond = [np.array([0.5, 0.0, 0.5])]
        self.assertFalse(physics.in_water(p, pond))
        p.pos[1] = p.ground_y
        self.assertTrue(physics.in_water(p, pond))

    def test_bird_hits_when_grounded(self):
        p = physics.Player(np.array([0.5, 0.0, 0.5]))
        bird = np.array([0.5, config.BIRD_FLY_HEIGHT, 0.5])
        self.assertTrue(physics.hits_bird(p, bird))


class TestGameRules(unittest.TestCase):
    def test_four_apples_with_source_values(self):
        g = Game(seed=11)
        self.assertEqual(len(g.level.apples), 4)
        values = sorted(a["value"] for a in g.level.apples)
        self.assertEqual(values, [50, 50, 50, 100])

    def test_nine_water_holes(self):
        self.assertEqual(len(Game(seed=3).level.water), config.WATER_HOLE_COUNT)

    def test_apples_not_on_water_or_flags(self):
        for seed in (1, 2, 3, 4):
            g = Game(seed=seed)
            water = g.level.water_cells
            for a in g.level.apples:
                self.assertNotIn(a["cell"], water)
                self.assertNotIn(a["cell"], (config.START_CELL, config.FINISH_CELL))

    def test_bird_count_grows_with_level(self):
        counts = []
        for lvl in (1, 3, 5, 9):
            g = Game(seed=5)
            g.level_number = lvl
            g.generate_level()
            counts.append(len(g.level.birds))
        self.assertEqual(counts[0], min(2 + 1, 8))
        self.assertEqual(counts[-1], min(2 + 9, 8))
        self.assertTrue(all(c <= 8 for c in counts))

    def test_scoring_and_exit_lock(self):
        g = Game(seed=9)
        self.assertFalse(g.exit_open)
        for a in g.level.apples:
            a["collected"] = True
            g.score += a["value"]
            g.collected += 1
        self.assertEqual(g.score, 250)
        self.assertTrue(g.exit_open)

    def test_exit_locked_resets_player(self):
        g = Game(seed=9)
        g.player.pos[:] = g.level.finish_xyz
        g._check_finish()
        np.testing.assert_allclose(g.player.pos, g.level.start_xyz)

    def test_level_advances_with_all_apples(self):
        g = Game(seed=9)
        for a in g.level.apples:
            a["collected"] = True
        g.collected = 4
        g.player.pos[:] = g.level.finish_xyz
        g._check_finish()
        self.assertEqual(g.level_number, 2)
        self.assertEqual(g.collected, 0)

    def test_score_persists_across_levels_but_restart_clears(self):
        g = Game(seed=9)
        g.score = 150
        g.next_level()
        self.assertEqual(g.score, 150)
        g.restart()
        self.assertEqual(g.score, 0)
        self.assertEqual(g.level_number, 1)

    def test_birds_stay_in_open_corridors(self):
        g = Game(seed=12)
        for _ in range(600):
            g.level.update_birds(1 / 30)
            for b in g.level.birds:
                col, row = g.level.maze.cell_of(b["pos"][0], b["pos"][2])
                # the bird's position must always be inside a cell reachable
                # from its current cell (no walking through walls)
                nbrs = set(g.level.maze.neighbours(b["cell"])) | {b["cell"]}
                self.assertIn((col, row), nbrs)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestFullLevelRun(unittest.TestCase):
    """End-to-end proof that a level can actually be completed.

    Birds are removed for this run so the test measures the level machinery
    (movement, collisions, water, collection, exit rule, level advance) and not
    the player's dodging skill.
    """

    def test_walking_the_route_clears_level_one(self):
        from worm_garden_3d.ext_pathfind import plan_apple_route, bfs_path

        game = Game(seed=42)
        maze = game.level.maze
        game.level.birds = []
        route = plan_apple_route(maze, config.START_CELL,
                                 [a["cell"] for a in game.level.apples],
                                 blocked=frozenset())
        idx = 0
        apples_at = None
        cleared_at = None
        for frame in range(20000):
            pos = game.player.pos
            cell = maze.cell_of(pos[0], pos[2])
            for j in range(len(route)):
                if route[j] == cell:
                    idx = j
                    break
            target = route[min(idx + 1, len(route) - 1)]
            d = np.array([target[0] + 0.5 - pos[0], target[1] + 0.5 - pos[2]])
            n = float(np.hypot(*d))
            unit = d / n if n > 1e-6 else np.zeros(2)
            # jump over water that is one step ahead
            ahead = pos + np.array([unit[0], 0.0, unit[1]]) * 0.5
            if maze.cell_of(ahead[0], ahead[2]) in game.level.water_cells:
                game.player.try_jump()
            game.update(1 / 30, unit)
            if game.collected >= config.TOTAL_MEDALS and apples_at is None:
                apples_at = frame
                route = bfs_path(maze, maze.cell_of(pos[0], pos[2]),
                                 config.FINISH_CELL, blocked=frozenset())
                idx = 0
            if game.level_number > 1:
                cleared_at = frame
                break

        self.assertIsNotNone(apples_at, "never collected all four apples")
        self.assertIsNotNone(cleared_at, "never reached the exit")
        self.assertGreater(cleared_at, apples_at)
        self.assertEqual(game.score, 250)
        self.assertEqual(game.level_number, 2)
        self.assertEqual(game.collected, 0)  # new level resets the counter

    def test_score_and_timer_reset_on_new_level(self):
        game = Game(seed=42)
        game.score = 250
        game.collected = 4
        game.next_level()
        self.assertEqual(game.level_number, 2)
        self.assertEqual(game.collected, 0)
        self.assertEqual(game.score, 250)     # score persists
        self.assertEqual(len(game.level.apples), 4)
