"""Renderer tests: occlusion, projection parity, coverage, texture sampling.

These exercise the NumPy rasteriser directly (no window), which is the same code
path the game uses.
"""
import os
import sys
import unittest

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worm_garden_3d import geometry as G
from worm_garden_3d import transforms as T
from worm_garden_3d.camera import Camera
from worm_garden_3d.raster import (MATERIAL_INDEX as M, Renderer, make_batch,
                                   mesh_to_batch)
from worm_garden_3d.textures import build_atlas


def _renderer(w=240, h=160):
    atlas, heights = build_atlas()
    r = Renderer(atlas, heights)
    r.resize(w, h)
    r.settings.bump = False
    r.settings.shadows = False
    return r


class TestOcclusion(unittest.TestCase):
    def test_nearer_cube_hides_farther(self):
        r = _renderer()
        cam = Camera(eye=np.array([0.0, 0.0, 6.0]), target=np.zeros(3))
        near = mesh_to_batch(G.unit_cube(), T.translation(0, 0, 2.0),
                             M["apple_red"])
        far = mesh_to_batch(G.unit_cube(), T.translation(0, 0, -2.0),
                            M["apple_gold"])
        r.clear()
        r.render(cam, [far, near])
        centre = r.ids[r.height // 2, r.width // 2]
        self.assertEqual(int(centre), M["apple_red"])

    def test_draw_order_does_not_matter(self):
        """A z-buffer must be order independent."""
        cam = Camera(eye=np.array([0.0, 0.0, 6.0]), target=np.zeros(3))
        a = mesh_to_batch(G.unit_cube(), T.translation(0, 0, 2.0), M["apple_red"])
        b = mesh_to_batch(G.unit_cube(), T.translation(0, 0, -2.0), M["apple_gold"])
        r1 = _renderer()
        r1.clear()
        r1.render(cam, [a, b])
        r2 = _renderer()
        r2.clear()
        r2.render(cam, [b, a])
        np.testing.assert_array_equal(r1.ids, r2.ids)

    def test_behind_camera_never_drawn(self):
        r = _renderer()
        cam = Camera(eye=np.array([0, 0, 6.0]), target=np.zeros(3))
        behind = mesh_to_batch(G.unit_cube(), T.translation(0, 0, 12.0),
                               M["apple_red"])
        r.clear()
        stats = r.render(cam, [behind])
        self.assertEqual(stats["tris_rasterized"], 0)
        self.assertTrue((r.ids == 255).all())

    def test_triangle_straddling_near_plane_is_safe(self):
        """A triangle crossing the near plane is clipped, not dropped or exploded.

        The vertices are ordered counter-clockwise as seen by the camera so the
        triangle is front-facing; one vertex lies behind the near plane.
        """
        r = _renderer()
        cam = Camera(eye=np.zeros(3), target=np.array([0, 0, 1.0]), fov_y=70)
        # Winding chosen so the geometric normal is +Z, i.e. it points back
        # toward the camera (the camera looks along +Z).
        tri = np.array([[[-1.0, -1.0, 3.0], [1.0, -1.0, 3.0], [0.0, 1.0, 3.0]]])
        n = np.cross(tri[0, 1] - tri[0, 0], tri[0, 2] - tri[0, 0])
        self.assertGreater(float(n[2]), 0.0)
        tri[0, 0, 2] = -0.5                           # move one vertex behind
        uv = np.array([[[0, 0], [1, 0], [0.5, 1]]], np.float32)
        r.clear()
        # two_sided so the test exercises clipping rather than winding
        stats = r.render(cam, [make_batch(tri, uv, M["apple_red"], two_sided=True)])
        self.assertEqual(stats["tris_clipped"], 1)
        lit = (r.ids == M["apple_red"])
        self.assertGreater(int(lit.sum()), 0)
        self.assertLess(int(lit.sum()), r.width * r.height * 0.9)


class TestProjection(unittest.TestCase):
    def test_perspective_and_ortho_both_render(self):
        cam = Camera(eye=np.array([3.0, 3.0, 5.0]), target=np.zeros(3))
        cube = mesh_to_batch(G.unit_cube(), T.translation(0, 0.5, 0), M["stone"])
        r = _renderer()
        r.clear()
        s_persp = r.render(cam, [cube])
        cam.perspective = False
        cam.ortho_height = 6.0
        r.clear()
        s_ortho = r.render(cam, [cube])
        self.assertGreater(s_persp["tris_rasterized"], 0)
        self.assertGreater(s_ortho["tris_rasterized"], 0)

    def test_ortho_size_independent_of_depth(self):
        cam = Camera(eye=np.zeros(3), target=np.array([0, 0, 1.0]),
                     perspective=False, ortho_height=8.0)
        near = cam.project_camera(np.array([[1.0, 0.0, 2.0]]), 200, 100)[0]
        far = cam.project_camera(np.array([[1.0, 0.0, 20.0]]), 200, 100)[0]
        self.assertAlmostEqual(float(near[0]), float(far[0]), places=10)


class TestCoverage(unittest.TestCase):
    def test_solid_cube_fills_its_silhouette(self):
        r = _renderer(200, 200)
        cam = Camera(eye=np.array([0.0, 0.0, 5.0]), target=np.zeros(3))
        r.clear()
        r.render(cam, [mesh_to_batch(G.unit_cube(), T.identity(), M["stone"])])
        lit = int((r.ids == M["stone"]).sum())
        self.assertGreater(lit, 1000)

    def test_depth_buffer_is_written(self):
        r = _renderer()
        cam = Camera(eye=np.array([0.0, 0.0, 5.0]), target=np.zeros(3))
        r.clear()
        r.render(cam, [mesh_to_batch(G.unit_cube(), T.identity(), M["stone"])])
        finite = np.isfinite(r.depth)
        self.assertGreater(int(finite.sum()), 100)
        self.assertGreater(float(r.depth[finite].min()), 3.0)

    def test_empty_scene_leaves_only_sky(self):
        r = _renderer()
        cam = Camera(eye=np.zeros(3), target=np.array([0, 0, 1.0]))
        r.clear()
        stats = r.render(cam, [])
        self.assertEqual(stats["tris_rasterized"], 0)
        self.assertTrue((r.ids == 255).all())


class TestTextures(unittest.TestCase):
    def test_atlas_has_all_surfaces(self):
        """Every material surface lives in the atlas; bumps exist for grass/stone."""
        atlas, heights = build_atlas()
        for name in ("grass", "stone", "wood", "checker", "water", "bark", "skin",
                     "flag_start", "flag_finish"):
            self.assertIn(name, atlas.region, name)
        self.assertEqual(set(heights), {"grass", "stone"})

    def test_mip_chain_halves(self):
        atlas, _ = build_atlas()
        sizes = [w for w, _h, _t in atlas.levels]
        for a, b in zip(sizes, sizes[1:]):
            self.assertEqual(b, max(a // 2, 1))

    def test_surface_planes_are_consistent(self):
        """Every mip level must expose exactly width*height texels per channel."""
        r = _renderer()
        for slot, surf in r.surfaces.items():
            for (w, h), planes in zip(surf.levels, surf.planes):
                self.assertEqual(len(planes), 3)
                for plane in planes:
                    self.assertEqual(plane.size, w * h)

    def test_surface_padding_wraps(self):
        """The padded border must continue the texture, not be a flat colour."""
        r = _renderer()
        surf = r.surfaces[0]
        w, h = surf.levels[0]
        plane = surf.planes[0][0]
        left = plane.reshape(h, w)[:, :4]
        right = plane.reshape(h, w)[:, -4:]
        # a flat pad would make both bands constant; wrapping keeps variance
        self.assertGreater(float(left.std()), 1.0)
        self.assertGreater(float(right.std()), 1.0)

    def test_mip_levels_reduce_detail(self):
        """Higher mip levels are box-filtered, so they have lower variance."""
        r = _renderer()
        plane0 = r.surfaces[0].planes[0][0]
        plane3 = r.surfaces[0].planes[3][0]
        self.assertGreater(float(plane0.std()), float(plane3.std()))


class TestBufferSize(unittest.TestCase):
    def test_handbook_resize_example(self):
        from worm_garden_3d.app import buffer_size
        self.assertEqual(buffer_size(1280, 800, 700), (1120, 700))

    def test_aspect_ratio_preserved(self):
        from worm_garden_3d.app import buffer_size
        for w, h in ((1920, 1080), (800, 600), (1000, 700)):
            bw, bh = buffer_size(w, h, 500)
            self.assertAlmostEqual(bw / bh, w / h, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
