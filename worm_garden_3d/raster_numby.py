"""Optional Numba-accelerated inner loop for the software rasteriser.

The handbook (section 2) allows Numba JIT compilation as an **optional** CPU
optimisation as long as a separately runnable pure-NumPy version is retained.
That is exactly this module's role:

* ``worm_garden_3d/raster.py`` stays the reference implementation and the only
  one the tests exercise, so the project is complete and correct without Numba.
* This module compiles the per-pixel inner loop (barycentrics, depth test,
  trilinear texture fetch and shading) into machine code.  The outer pipeline
  (culling, clipping, projection, group formation) is unchanged and still in
  NumPy.

Enable it at run time with ``python main.py --numba``; if Numba is missing the
flag is simply ignored and the pure-NumPy path is used.

Design notes
------------
The compiled kernel receives *flat* arrays only (positions already projected,
per-triangle vertices, a planar texture level, the framing buffers), so no
Python objects cross the JIT boundary.
"""

from __future__ import annotations

import os

import numpy as np

F32 = np.float32

try:                                    # pragma: no cover - environment dependent
    from numba import njit
    HAVE_NUMBA = True
except Exception:                       # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):          # type: ignore[misc]
        """Decorator stub: returns the plain Python function when Numba is absent."""
        if args and callable(args[0]):
            return args[0]

        def deco(fn):
            return fn

        return deco


@njit(cache=False, fastmath=False, nogil=True)
def _shade_triangle(px0, px1, py0, py1,
                    ax, ay, bx, by, cx, cy,
                    ia, ib, ic, ar,
                    u0, v0, u1, v1, u2, v2,
                    tex_r, tex_g, tex_b,
                    sw, sh,
                    lit_r, lit_g, lit_b,
                    spec_r, spec_g, spec_b,
                    base_r, base_g, base_b,
                    tint, emis,
                    fog_r, fog_g, fog_b, fog_d, fog_s,
                    W, H,
                    out_rgb, out_depth, out_ids, material):
    """Rasterise one triangle into the flat framebuffer.

    Written without nested functions or helper closures: every value is a plain
    scalar so the compiler cannot generate an out-of-bounds access that would
    crash the process instead of raising an exception.
    """
    eps = 1e-6
    inside_any = False
    if ar >= 0.0:
        side = -1.0
    else:
        side = 1.0
    inv_ar = 1.0 / ar
    k_base = (1.0 - tint) * 0.94
    tint_half = tint * 0.5

    for py in range(py0, py1 + 1):
        if py < 0 or py >= H:
            continue
        row = py * W
        yy = py + 0.5
        for px in range(px0, px1 + 1):
            if px < 0 or px >= W:
                continue
            xx = px + 0.5
            l0 = (xx - bx) * (cy - by) - (yy - by) * (cx - bx)
            l1 = (xx - cx) * (ay - cy) - (yy - cy) * (ax - cx)
            l2 = (xx - ax) * (by - ay) - (yy - ay) * (bx - ax)
            if l0 * side < -eps or l1 * side < -eps or l2 * side < -eps:
                continue
            inside_any = True
            wa = l0 * inv_ar
            wb = l1 * inv_ar
            wc = 1.0 - wa - wb
            iz = wa * ia + wb * ib + wc * ic
            if iz <= 1e-9:
                continue
            z = 1.0 / iz
            idx = row + px
            if z >= out_depth[idx]:
                continue

            ka = wa * ia / iz
            kb = wb * ib / iz
            kc = wc * ic / iz
            uu = ka * u0 + kb * u1 + kc * u2
            vv = ka * v0 + kb * v1 + kc * v2
            uu = uu - np.floor(uu)
            vv = vv - np.floor(vv)

            tx = uu * (sw - 1)
            ty = vv * (sh - 1)
            ix = int(tx)
            iy = int(ty)
            if ix < 0:
                ix = 0
            elif ix > sw - 2:
                ix = sw - 2
            if iy < 0:
                iy = 0
            elif iy > sh - 2:
                iy = sh - 2
            fx = tx - ix
            fy = ty - iy
            i00 = iy * sw + ix
            i10 = i00 + 1
            i01 = i00 + sw
            i11 = i01 + 1

            tr0 = tex_r[i00] + (tex_r[i10] - tex_r[i00]) * fx
            tr1 = tex_r[i01] + (tex_r[i11] - tex_r[i01]) * fx
            tr = (tr0 + (tr1 - tr0) * fy) * (1.0 / 255.0)

            tg0 = tex_g[i00] + (tex_g[i10] - tex_g[i00]) * fx
            tg1 = tex_g[i01] + (tex_g[i11] - tex_g[i01]) * fx
            tg = (tg0 + (tg1 - tg0) * fy) * (1.0 / 255.0)

            tb0 = tex_b[i00] + (tex_b[i10] - tex_b[i00]) * fx
            tb1 = tex_b[i01] + (tex_b[i11] - tex_b[i01]) * fx
            tb = (tb0 + (tb1 - tb0) * fy) * (1.0 / 255.0)

            br0 = tr * k_base + base_r * tint_half
            bg0 = tg * k_base + base_g * tint_half
            bb0 = tb * k_base + base_b * tint_half

            cr = br0 * (lit_r + spec_r)
            cg = bg0 * (lit_g + spec_g)
            cb = bb0 * (lit_b + spec_b)
            if emis > 0.0:
                cr = cr + br0 * emis
                cg = cg + bg0 * emis
                cb = cb + bb0 * emis

            f = 1.0 - np.exp(-fog_d * (z - fog_s))
            if f < 0.0:
                f = 0.0
            elif f > 1.0:
                f = 1.0
            cr = cr + (fog_r - cr) * f
            cg = cg + (fog_g - cg) * f
            cb = cb + (fog_b - cb) * f

            if cr < 0.0:
                cr = 0.0
            elif cr > 1.0:
                cr = 1.0
            if cg < 0.0:
                cg = 0.0
            elif cg > 1.0:
                cg = 1.0
            if cb < 0.0:
                cb = 0.0
            elif cb > 1.0:
                cb = 1.0

            out_rgb[idx * 3] = cr
            out_rgb[idx * 3 + 1] = cg
            out_rgb[idx * 3 + 2] = cb
            out_depth[idx] = z
            out_ids[idx] = material

    return inside_any


def raster_batch_kernel(cam, uv, tri_w, material,
                        sx, sy, area, inv_z3, x0, y0, x1, y1,
                        surf, textures, lit, spec, base_rgb, tint, emis,
                        fog, W, H, out_rgb, out_depth, out_ids):
    """Rasterise a set of triangles with the compiled per-pixel kernel.

    ``textures`` is a 3-tuple of (plane_r, plane_g, plane_b) for the chosen mip
    level; ``surf`` is (level_width, level_height).  All other arguments are
    flat per-triangle arrays produced by the NumPy pipeline.
    """
    n = len(x0)
    drawn = 0
    plane_r, plane_g, plane_b = textures
    sw, sh = surf
    # Defensive shapes: a broadcast or badly-shaped input must not reach the
    # compiled kernel, because an out-of-bounds read inside a nogil JIT kernel
    # crashes the whole process instead of raising Python's IndexError.
    def _expand(arr, rows, width):
        """Coerce a per-triangle attribute to (rows, width) without guessing."""
        a = np.asarray(arr, dtype=F32)
        if a.ndim == 1:
            a = a.reshape(rows, width)
        elif a.shape != (rows, width):
            a = np.tile(a.reshape(-1)[:width], (rows, 1))
        return np.ascontiguousarray(a)

    lit = _expand(lit, n, 3)
    spec = _expand(spec, n, 3)
    base_rgb = np.ascontiguousarray(np.asarray(base_rgb, dtype=F32).reshape(3))
    uv = np.ascontiguousarray(np.asarray(uv, dtype=F32).reshape(n, 3, 2))
    sx = np.ascontiguousarray(np.asarray(sx, dtype=F32).reshape(n, 3))
    sy = np.ascontiguousarray(np.asarray(sy, dtype=F32).reshape(n, 3))
    inv_z3 = np.ascontiguousarray(np.asarray(inv_z3, dtype=F32).reshape(n, 3))
    area = np.ascontiguousarray(np.asarray(area, dtype=F32).reshape(n))
    x0 = np.ascontiguousarray(np.asarray(x0, dtype=np.int32).reshape(n))
    y0 = np.ascontiguousarray(np.asarray(y0, dtype=np.int32).reshape(n))
    x1 = np.ascontiguousarray(np.asarray(x1, dtype=np.int32).reshape(n))
    y1 = np.ascontiguousarray(np.asarray(y1, dtype=np.int32).reshape(n))
    # The compiled kernel writes the colour buffer as a flat 1-D array.
    out_rgb = out_rgb.reshape(-1)
    out_depth = out_depth.reshape(-1)
    out_ids = out_ids.reshape(-1)
    plane_r = np.ascontiguousarray(plane_r, dtype=F32)
    plane_g = np.ascontiguousarray(plane_g, dtype=F32)
    plane_b = np.ascontiguousarray(plane_b, dtype=F32)
    sw = int(sw)
    sh = int(sh)
    for k in range(n):
        # clamp boxes to the framebuffer so the kernel can never read/write
        # outside the colour, depth and id buffers
        bx0 = int(x0[k]); bx1 = int(x1[k])
        by0 = int(y0[k]); by1 = int(y1[k])
        if bx0 < 0:
            bx0 = 0
        if by0 < 0:
            by0 = 0
        if bx1 > W - 1:
            bx1 = W - 1
        if by1 > H - 1:
            by1 = H - 1
        if bx1 < bx0 or by1 < by0:
            continue
        if abs(float(area[k])) < 1e-9:
            continue
        ok = _shade_triangle(
            bx0, bx1, by0, by1,
            float(sx[k, 0]), float(sy[k, 0]),
            float(sx[k, 1]), float(sy[k, 1]),
            float(sx[k, 2]), float(sy[k, 2]),
            float(inv_z3[k, 0]), float(inv_z3[k, 1]), float(inv_z3[k, 2]),
            float(area[k]),
            float(uv[k, 0, 0]), float(uv[k, 0, 1]),
            float(uv[k, 1, 0]), float(uv[k, 1, 1]),
            float(uv[k, 2, 0]), float(uv[k, 2, 1]),
            plane_r, plane_g, plane_b, int(sw), int(sh),
            float(lit[k, 0]), float(lit[k, 1]), float(lit[k, 2]),
            float(spec[k, 0]), float(spec[k, 1]), float(spec[k, 2]),
            float(base_rgb[0]), float(base_rgb[1]), float(base_rgb[2]),
            float(tint), float(emis),
            float(fog[0]), float(fog[1]), float(fog[2]),
            float(fog[3]), float(fog[4]),
            int(W), int(H),
            out_rgb, out_depth, out_ids, int(material))
        if ok:
            drawn += 1
    return drawn


class NumbaRaster:
    """Adapter that exposes the compiled pipeline to the game."""

    available = HAVE_NUMBA

    def __init__(self):
        if not HAVE_NUMBA:
            raise RuntimeError(
                "Numba is not installed. Run 'pip install numba' or use the "
                "pure-NumPy renderer (the default).")

    def warm_up(self):
        """Compile the kernel once so the first frame is not extremely slow."""
        rgb = np.zeros(4 * 4 * 3, F32)
        dep = np.full(4 * 4, np.inf, F32)
        ids = np.full(4 * 4, 255, np.uint8)
        plane = np.full(16, 200.0, F32)
        _shade_triangle(
            0, 1, 0, 1,
            0.0, 0.0, 2.0, 0.0, 0.0, 2.0,
            0.5, 0.5, 0.5, 1.0,
            0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
            plane, plane, plane, 4, 4,
            0.8, 0.8, 0.8, 0.0, 0.0, 0.0,
            0.9, 0.9, 0.9, 0.1, 0.0,
            0.6, 0.7, 0.9, 0.01, 7.0,
            4, 4, rgb, dep, ids, 0)
        return True


__all__ = ["HAVE_NUMBA", "NumbaRaster", "_shade_triangle", "raster_batch_kernel"]
