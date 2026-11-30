"""Tests for the optional Numba-accelerated rasteriser.

The handbook allows Numba as an optional CPU optimisation provided a separately
runnable pure-NumPy version remains.  These tests therefore check two things:

* the pure-NumPy reference path is unchanged (it is the default), and
* when Numba is installed, the compiled path produces the same coverage as the
  reference path, so the optimisation cannot silently change the image.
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
from worm_garden_3d.raster import MATERIAL_INDEX as M, Renderer, mesh_to_batch
from worm_garden_3d.textures import build_atlas
from worm_garden_3d.raster_numby import HAVE_NUMBA


def _renderer():
    atlas, heights = build_atlas()
    r = Renderer(atlas, heights)
    r.resize(160, 120)
    st = r.settings
    st.bump = False
    st.shadows = False
    return r


class TestNumbaAvailability(unittest.TestCase):
    def test_module_degrades_gracefully(self):
        """Importing the module must never fail, with or without Numba."""
        from worm_garden_3d import raster_numby
        self.assertIn("HAVE_NUMBA", dir(raster_numby))
        self.assertIsInstance(raster_numby.HAVE_NUMBA, bool)

    def test_default_backend_is_numpy(self):
        """The reference implementation must stay the default."""
        r = _renderer()
        self.assertFalse(r.settings.use_numba)


@unittest.skipUnless(HAVE_NUMBA, "Numba is not installed")
class TestNumbaMatchesReference(unittest.TestCase):
    def setUp(self):
        self.r = _renderer()
        self.cam = Camera(eye=np.array([3.0, 3.0, 5.0]),
                          target=np.array([0.0, 0.4, 0.0]), fov_y=55)
        self.floor = mesh_to_batch(G.plane(8, 8, div_x=8, div_z=8), T.identity(),
                                   M["grass"], two_sided=True)
        self.cube = mesh_to_batch(G.unit_cube(), T.translation(0, 0.5, 0),
                                  M["stone"])

    def _coverage(self, use_numba):
        self.r.settings.use_numba = use_numba
        self.r.clear()
        self.r.render(self.cam, [self.floor, self.cube])
        return int((self.r.ids != 255).sum())

    def test_cold_start_compiles(self):
        from worm_garden_3d.raster_numby import NumbaRaster
        self.assertTrue(NumbaRaster().warm_up())

    def test_coverage_matches_numpy(self):
        numpy_px = self._coverage(False)
        numba_px = self._coverage(True)
        self.assertGreater(numpy_px, 1000)
        self.assertEqual(numpy_px, numba_px)

    def test_backend_can_be_switched_back_off(self):
        """Turning the flag off must return to the NumPy path immediately."""
        self._coverage(True)
        self.r.settings.use_numba = False
        r2 = _renderer()
        self.r.clear()
        self.r.render(self.cam, [self.floor, self.cube])
        r2.clear()
        r2.render(self.cam, [self.floor, self.cube])
        np.testing.assert_array_equal(self.r.ids, r2.ids)

    def test_orthographic_also_matches(self):
        self.cam.perspective = False
        self.cam.ortho_height = 6.0
        self.assertEqual(self._coverage(False), self._coverage(True))

    def test_depth_still_occludes(self):
        """The compiled path must keep the z-buffer working."""
        self.r.settings.use_numba = True
        near = mesh_to_batch(G.unit_cube(), T.translation(0, 0, 2.0), M["apple_red"])
        far = mesh_to_batch(G.unit_cube(), T.translation(0, 0, -2.0), M["apple_gold"])
        cam = Camera(eye=np.array([0.0, 0.0, 6.0]), target=np.zeros(3))
        self.r.clear()
        self.r.render(cam, [far, near])
        self.assertEqual(int(self.r.ids[self.r.height // 2, self.r.width // 2]),
                         M["apple_red"])


class TestNumpyReferenceUnchanged(unittest.TestCase):
    def test_numpy_path_still_occludes(self):
        r = _renderer()
        cam = Camera(eye=np.array([0.0, 0.0, 6.0]), target=np.zeros(3))
        near = mesh_to_batch(G.unit_cube(), T.translation(0, 0, 2.0), M["apple_red"])
        far = mesh_to_batch(G.unit_cube(), T.translation(0, 0, -2.0), M["apple_gold"])
        r.clear()
        r.render(cam, [far, near])
        self.assertEqual(int(r.ids[r.height // 2, r.width // 2]), M["apple_red"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
