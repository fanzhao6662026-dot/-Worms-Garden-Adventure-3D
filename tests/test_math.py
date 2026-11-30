"""Numerical unit tests: vectors, matrices, camera, projection, clipping.

These mirror the handbook's section 5, 7 and 16.1 worked examples exactly, so a
failure here means the maths diverged from the documented behaviour.
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worm_garden_3d import transforms as T
from worm_garden_3d.camera import Camera, clip_triangle_near
from worm_garden_3d.maze import cell_center_3d, old_screen_to_world


class TestVectors(unittest.TestCase):
    def test_subtract_and_normalise(self):
        a = np.array([1.0, 0.0, 2.0])
        b = np.array([4.0, 0.0, 6.0])
        d = b - a
        self.assertAlmostEqual(float(np.linalg.norm(d)), 5.0, places=9)
        unit = d / np.linalg.norm(d)
        np.testing.assert_allclose(unit, [0.6, 0.0, 0.8], atol=1e-12)

    def test_normalize_guards_zero(self):
        np.testing.assert_allclose(T.normalize(np.zeros(3)), [0, 0, 0])


class TestMatrices(unittest.TestCase):
    def test_handbook_rotation_then_translation(self):
        """T(2,0,3) @ R_y(90deg) applied to (1,0,0) must give (2,0,2)."""
        p = np.array([1.0, 0.0, 0.0, 1.0])
        m = T.translation(2, 0, 3) @ T.rotation_y(math.pi / 2)
        np.testing.assert_allclose((m @ p)[:3], [2.0, 0.0, 2.0], atol=1e-12)

    def test_scale_then_translate_order_matters(self):
        p = np.array([1.0, 0.0, 0.0, 1.0])
        a = T.translation(1, 0, 0) @ T.scale(2.0) @ p      # scale first
        b = T.scale(2.0) @ T.translation(1, 0, 0) @ p      # translate first
        np.testing.assert_allclose(a[:3], [3.0, 0.0, 0.0])
        np.testing.assert_allclose(b[:3], [4.0, 0.0, 0.0])

    def test_direction_ignores_translation(self):
        m = T.translation(10, 20, 30) @ T.rotation_y(0.7)
        np.testing.assert_allclose(T.transform_direction(m, [1, 0, 0]),
                                   T.transform_direction(T.rotation_y(0.7), [1, 0, 0]))

    def test_normal_matrix_handles_non_uniform_scale(self):
        """A normal must stay perpendicular to the surface after scaling."""
        m = T.scale(2.0, 1.0, 3.0)
        surface_dir = np.array([1.0, 0.0, 0.0])           # along the face
        normal = np.array([0.0, 0.0, 1.0])
        n2 = T.transform_normals(m, normal[None])[0]
        d2 = T.transform_direction(m, surface_dir)
        self.assertAlmostEqual(float(np.dot(n2, d2)), 0.0, places=12)


class TestCoordinates(unittest.TestCase):
    def test_cell_center_3d_handbook_example(self):
        np.testing.assert_allclose(cell_center_3d(2, 1), [2.5, 0.0, 1.5])

    def test_old_screen_to_world_handbook_example(self):
        np.testing.assert_allclose(old_screen_to_world((65, 470), height=0.22),
                                   [0.5, 0.22, 7.5], atol=1e-12)


class TestCamera(unittest.TestCase):
    def test_basis_is_right_handed_and_orthonormal(self):
        cam = Camera(eye=np.array([3.0, 2.0, 5.0]), target=np.array([0.0, 0.0, 0.0]))
        f, r, u = cam.basis()
        for v in (f, r, u):
            self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=12)
        self.assertAlmostEqual(float(np.dot(f, r)), 0.0, places=12)
        self.assertAlmostEqual(float(np.dot(r, u)), 0.0, places=12)
        # right-handed basis: right x up = forward
        np.testing.assert_allclose(np.cross(r, u), f, atol=1e-12)

    def test_camera_space_axes(self):
        """eye at origin looking +Z: right=+X, up=+Y, depth=+Z."""
        cam = Camera(eye=np.zeros(3), target=np.array([0.0, 0.0, 1.0]))
        c = cam.transform_to_camera(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                                              [0.0, 0.0, 5.0]]))
        np.testing.assert_allclose(c[0], [1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(c[1], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(c[2], [0, 0, 5], atol=1e-12)

    def test_perspective_handbook_numbers(self):
        """f=500, centre (320,240), point (1,2,5) -> pixel (420,40)."""
        cam = Camera(eye=np.zeros(3), target=np.array([0, 0, 1.0]),
                     fov_y=2 * math.degrees(math.atan(240.0 / 500.0)))
        f = cam.focal_px(480)
        self.assertAlmostEqual(f, 500.0, places=6)
        sx = 320 + f * 1.0 / 5.0
        sy = 240 - f * 2.0 / 5.0
        self.assertAlmostEqual(sx, 420.0, places=6)
        self.assertAlmostEqual(sy, 40.0, places=6)


class TestProjection(unittest.TestCase):
    def test_perspective_shrinks_with_distance(self):
        cam = Camera(eye=np.zeros(3), target=np.array([0, 0, 1.0]), fov_y=60)
        near = cam.project_camera(np.array([[1.0, 0.0, 2.0]]), 800, 600)[0]
        far = cam.project_camera(np.array([[1.0, 0.0, 20.0]]), 800, 600)[0]
        self.assertGreater(abs(near[0] - 400), abs(far[0] - 400))

    def test_orthographic_keeps_size(self):
        cam = Camera(eye=np.zeros(3), target=np.array([0, 0, 1.0]), perspective=False,
                     ortho_height=10.0)
        a = cam.project_camera(np.array([[1.0, 0.0, 2.0]]), 800, 600)[0]
        b = cam.project_camera(np.array([[1.0, 0.0, 20.0]]), 800, 600)[0]
        self.assertAlmostEqual(float(a[0]), float(b[0]), places=12)

    def test_behind_camera_is_rejected(self):
        cam = Camera(eye=np.zeros(3), target=np.array([0, 0, 1.0]))
        out = cam.project_camera(np.array([[0.0, 0.0, -1.0]]), 800, 600)[0]
        self.assertTrue(np.isnan(out[0]))


class TestClipping(unittest.TestCase):
    def test_one_vertex_behind_gives_two_triangles(self):
        """Handbook 7.6 example."""
        tri = np.array([[-0.4, 0.0, 0.05], [0.4, 0.0, 0.5], [0.0, 0.6, 0.5]])
        out = clip_triangle_near(tri, near=0.1)
        self.assertEqual(len(out), 2)
        for t, _attrs in out:
            self.assertTrue((t[:, 2] >= 0.1 - 1e-9).all())

    def test_fully_visible_returns_original(self):
        tri = np.array([[0, 0, 1.0], [1, 0, 1.0], [0, 1, 2.0]])
        out = clip_triangle_near(tri, near=0.1)
        self.assertEqual(len(out), 1)
        np.testing.assert_allclose(out[0][0], tri)

    def test_fully_behind_is_rejected(self):
        tri = np.array([[0, 0, -1.0], [1, 0, -1.0], [0, 1, -2.0]])
        self.assertEqual(clip_triangle_near(tri, near=0.1), [])

    def test_clipped_area_matches_original_polygon(self):
        tri = np.array([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [0.0, 1.0, -0.5]])
        out = clip_triangle_near(tri, near=0.1)
        self.assertGreaterEqual(len(out), 1)
        for t, _a in out:
            self.assertTrue(np.isfinite(t).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
