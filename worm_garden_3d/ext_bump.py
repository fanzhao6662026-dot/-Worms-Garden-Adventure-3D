"""FX1 (graphics extension): height-field per-pixel lighting.

Question investigated
---------------------
How much surface detail can be recovered when the geometry is deliberately
low-poly (one quad per metre) and the only extra data is a *height map* that
Pillow already produces for the texture?  The answer: a tilted light source
turns the height gradient into a per-pixel brightness change, which reads as
fine grass blades and stone relief without adding any triangles.

Algorithm
---------
A height field ``H(u,v)`` is stored per surface texture.  We pre-treat it as a
continuous surface and normalise the light vector ``L`` over the height-map
coordinates, giving

    h_p = L * s * (du_repeat)          (the height in map units for one repeat)
    N_p = normalize((-dH/du, -dH/dv, 1/h_p) @ R)
    d(n.L) = dH/du * Lz - dH/dv * Lx

For a ground or wall quad whose geometric normal is (0, 1, 0) the light
perturbation therefore collapses to a *scalar multiplier* on the shading:

    per-pixel light = flat light * (1 + dH/du * Lz - dH/dv * Lx)

That is the cross-product identity of the "extruded" light vector used by
classic bump mapping, reduced to the two gradients that a height map can give
us for free.  The renderer implements exactly this in ``raster._raster_group``
(the ``bump_flat`` block), so this module only supplies the data and the
before/after comparison helpers.
"""
from __future__ import annotations

import numpy as np

F32 = np.float32


def height_gradient(height_map: np.ndarray):
    """Central-difference gradients (dH/du, dH/dv) of a normalised 1x1 map."""
    hh, hw = height_map.shape
    gx = np.zeros_like(height_map, dtype=F32)
    gy = np.zeros_like(height_map, dtype=F32)
    gx[:, 1:-1] = (height_map[:, 2:] - height_map[:, :-2]) * 0.5
    gy[1:-1, :] = (height_map[2:, :] - height_map[:-2, :]) * 0.5
    gx[:, 0] = gx[:, 1]
    gx[:, -1] = gx[:, -2]
    gy[0, :] = gy[1, :]
    gy[-1, :] = gy[-2, :]
    return gx.astype(F32), gy.astype(F32)


def perturbation(height_map: np.ndarray, light_dir, strength: float = 1.0):
    """Return the float32 multiplier map for one lighting direction.

    ``multiplier = 1 + strength * (dH/du * Lz - dH/dv * Lx)``
    """
    L = np.asarray(light_dir, dtype=F32)
    gx, gy = height_gradient(np.asarray(height_map, F32))
    m = F32(1.0) + F32(strength) * (gx * L[2] - gy * L[0])
    return np.clip(m, F32(0.55), F32(1.7))


def difference_map(height_map: np.ndarray, light_dir, strength: float = 1.0):
    """Absolute deviation of the perturbation, for the FX1 debug view."""
    m = perturbation(height_map, light_dir, strength)
    return np.abs(m - F32(1.0))


__all__ = ["height_gradient", "perturbation", "difference_map"]
