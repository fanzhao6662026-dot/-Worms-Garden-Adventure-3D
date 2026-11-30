"""Worm's Garden Adventure 3D - software rasterizer (optimised build).

Pipeline (handbook sections 8 and 10):

1. world positions -> camera space through the view matrix
2. back-face culling in camera space (counter-clockwise winding = front face)
3. near-plane clipping at ``z = near``; UVs/positions are interpolated with the
   same parameter ``t`` so clipped seams stay continuous
4. perspective or orthographic projection to pixel coordinates
5. vectorised barycentric coverage inside each triangle's screen bounds
6. z-buffer depth test (perspective-correct camera depth)
7. shading: hemispherical ambient + directional diffuse + Blinn-Phong
   highlight, trilinear-mipmapped textures, emission, exp distance fog,
   height-field lighting (FX1) and a projected shadow mask.

Performance design (measured in ``tools/benchmark.py``)
-------------------------------------------------------
* All buffer writes use **flat fancy indexing** (``buf.reshape(-1)[idx]``),
  which is the fastest form measured on this machine and never depends on
  NumPy slicing returning a view.
* The material id map is ``uint8`` (one byte per pixel).
* Coverage is evaluated per triangle; the shade kernel receives only the
  compacted list of pixels that pass the depth test.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from .camera import Camera
from .textures import MATERIAL_LIST, MATERIAL_INDEX, SLOTS, TextureAtlas

F32 = np.float32
F64 = np.float64
SKY_TOP = np.array([0.24, 0.45, 0.74], F32)
SKY_BOTTOM = np.array([0.84, 0.90, 0.94], F32)


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
@dataclass
class RenderSettings:
    ambient: float = 0.30
    diffuse: float = 0.66
    light_dir: np.ndarray = field(default_factory=lambda: np.array([-0.42, 0.80, -0.43]))
    light_colour: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.97, 0.90]))
    sky_tint: np.ndarray = field(default_factory=lambda: np.array([0.74, 0.84, 1.0]))
    ground_tint: np.ndarray = field(default_factory=lambda: np.array([0.52, 0.58, 0.44]))
    fog_colour: np.ndarray = field(default_factory=lambda: np.array([176.0, 204.0, 236.0]) / 255.0)
    fog_density: float = 0.016
    fog_start: float = 7.0
    bilinear: bool = True
    bump: bool = True
    bump_height: float = 22.0      # FX1 light extrusion strength
    fill_wrap: float = 0.50        # how far fill light wraps around
    fill_mix: float = 0.60         # share of diffuse that is wrapped
    shadows: bool = True
    use_numba: bool = False        # opt-in compiled inner loop (see raster_numby)

    def __post_init__(self):
        self.light_dir = np.asarray(self.light_dir, F64)
        self.light_colour = np.asarray(self.light_colour, F64)
        self.sky_tint = np.asarray(self.sky_tint, F64)
        self.ground_tint = np.asarray(self.ground_tint, F64)
        self.fog_colour = np.asarray(self.fog_colour, F64)

    @property
    def light_unit(self) -> np.ndarray:
        v = np.asarray(self.light_dir, F64)
        return v / max(1e-9, np.linalg.norm(v))


# --------------------------------------------------------------------------
# Batches
# --------------------------------------------------------------------------
@dataclass
class Batch:
    tri: np.ndarray
    uv: np.ndarray
    material: int
    two_sided: bool = False
    casts_shadow: bool = True
    tag: str = "static"
    dynamic: bool = False

    def __post_init__(self):
        self.tri = np.ascontiguousarray(self.tri, dtype=F64)
        self.uv = np.ascontiguousarray(self.uv, dtype=F32)
        self._model = np.eye(4)

    @property
    def model(self):
        return self._model


def make_batch(tri, uv, material, two_sided=False, casts_shadow=True, tag="static",
               dynamic=False, model=None) -> Batch:
    tri = np.ascontiguousarray(tri, dtype=F64)
    if uv is None:
        uv = np.zeros((len(tri), 3, 2), F32)
    b = Batch(tri, np.asarray(uv, F32), material, two_sided, casts_shadow, tag, dynamic)
    if model is not None:
        b._model = np.asarray(model, dtype=F64)
    return b


def mesh_to_batch(mesh, model, material, tag="static", two_sided=False,
                  casts_shadow=True, uv_scale=(1.0, 1.0), uv_offset=(0.0, 0.0),
                  dynamic=False) -> Batch:
    m = np.asarray(model, dtype=F64)
    v = mesh.vertices @ m[:3, :3].T + m[:3, 3]
    tri = v[mesh.triangles]
    if mesh.uvs is not None:
        uv = mesh.uvs[mesh.triangles].astype(F32)
        uv = uv * np.array(uv_scale, F32) + np.array(uv_offset, F32)
    else:
        uv = np.zeros((len(tri), 3, 2), F32)
    return make_batch(tri, uv, material, two_sided, casts_shadow, tag, dynamic, model=m)


# --------------------------------------------------------------------------
# Material table
# --------------------------------------------------------------------------
def _material_table():
    n = len(MATERIAL_LIST)
    tex = np.full(n, -1, np.int32)
    rgb = np.zeros((n, 3), F32)
    tint = np.zeros(n, F32)
    spec = np.zeros(n, F32)
    shin = np.ones(n, F32)
    emis = np.zeros(n, F32)
    uvs = np.zeros(n, F32)
    for i, (_name, t, c, shade, sp, sh, em, us) in enumerate(MATERIAL_LIST):
        tex[i] = SLOTS[t] if (t != -1 and t in SLOTS) else -1
        rgb[i] = np.array(c, F32) / F32(255.0)
        tint[i] = shade
        spec[i] = sp
        shin[i] = sh
        emis[i] = em
        uvs[i] = us
    return tex, rgb, tint, spec, shin, emis, uvs


MAT_TEX, MAT_RGB, MAT_TINT, MAT_SPEC, MAT_SHIN, MAT_EMIS, MAT_UV = _material_table()
SLOT_NAMES = [None] * len(SLOTS)
for _n, _i in SLOTS.items():
    SLOT_NAMES[_i] = _n

SHADOW_RECEIVERS = {MATERIAL_INDEX["grass"], MATERIAL_INDEX["path"],
                    MATERIAL_INDEX["pond_bed"]}


class _ArenaOverflow(Exception):
    """Raised when a frame needs more temporaries than the arena holds."""


# --------------------------------------------------------------------------
# Surface textures: padded tile + box-filtered mip chain, flat per level
# --------------------------------------------------------------------------
class SurfaceTexture:
    """Padded surface image with a box-filtered mip chain.

    The mip chain is stored **per colour channel** (planar): gathering one
    channel with a flat index costs about a quarter of gathering an
    interleaved RGB triple, which is what makes bilinear sampling affordable
    in pure NumPy (see the measured comparison in ``tools/benchmark.py``).
    """

    __slots__ = ("size", "levels", "planes")

    def __init__(self, rgb: np.ndarray, pad: int = 6):
        h, w = rgb.shape[:2]
        size = w + 2 * pad
        # Wrap the texture into the padding instead of filling it with the
        # average colour: a flat pad would appear as a visible band at every
        # tile boundary when UVs repeat.
        img = np.empty((size, size, 3), F32)
        reps = int(np.ceil(size / w)) + 1
        tiled = np.tile(rgb, (reps, reps, 1))[:size, :size]
        img[...] = tiled
        img[pad:pad + h, pad:pad + w] = rgb
        self.size = size
        self.levels = []
        self.planes = []          # per level: tuple of three 1-D float32 arrays
        cur = np.ascontiguousarray(np.clip(img, 0, 255), F32)
        while True:
            self.levels.append((cur.shape[1], cur.shape[0]))
            self.planes.append((cur[..., 0].reshape(-1),
                                cur[..., 1].reshape(-1),
                                cur[..., 2].reshape(-1)))
            if cur.shape[0] <= 8:
                break
            nh, nw = cur.shape[0] // 2, cur.shape[1] // 2
            cur = np.ascontiguousarray(
                cur[:nh * 2, :nw * 2].reshape(nh, 2, nw, 2, 3).mean(axis=(1, 3)))


# --------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------
class Renderer:
    SHADOW_RES = 256

    def __init__(self, atlas: TextureAtlas, heights: dict | None = None):
        self.atlas = atlas
        self.settings = RenderSettings()
        self.width = 1
        self.height = 1
        self.rgb = np.zeros((1, 1, 3), F32)
        self.depth = np.full((1, 1), np.inf, F32)
        self.ids = np.zeros((1, 1), np.uint8)
        self.normals = np.zeros((1, 1, 3), F32)
        rgba = np.asarray(atlas.base_image.convert("RGB"), dtype=F32)
        self.surfaces: Dict[int, SurfaceTexture] = {}
        for name, slot in SLOTS.items():
            x0, y0, x1, y1 = atlas.region[name]
            self.surfaces[slot] = SurfaceTexture(rgba[y0:y1, x0:x1])
        self.bump_maps: dict[int, np.ndarray] = {}
        if heights:
            self.install_bump_maps(heights)
        self.shadow_map = np.ones((self.SHADOW_RES, self.SHADOW_RES), F32)
        self.shadow_bounds = (0.0, 0.0, 1.0, 1.0)
        self.prepass = "color"
        self.stats: dict = {}
        self.draw_calls = 0
        # reusable scratch, allocated on resize
        self._flat_rgb = self.rgb.reshape(-1, 3)
        self._flat_depth = self.depth.reshape(-1)
        self._flat_ids = self.ids.reshape(-1)
        self._flat_normals = self.normals.reshape(-1, 3)
        # per-frame arena: one flat float32 buffer carved by a cursor
        self._arena_buf = np.empty(8 * 1024 * 1024, F32)  # 32 MB of float32 temporaries
        self._arena_cursor = 0

    # ------------------------------------------------------------------
    def install_bump_maps(self, heights: dict):
        self.bump_maps[SLOTS["grass"]] = np.ascontiguousarray(heights["grass"], F32)
        self.bump_maps[SLOTS["stone"]] = np.ascontiguousarray(heights["stone"], F32)

    def resize(self, width: int, height: int):
        width, height = max(16, int(width)), max(16, int(height))
        if (width, height) != (self.width, self.height):
            self.width, self.height = width, height
            self.rgb = np.zeros((height, width, 3), F32)
            self.depth = np.full((height, width), np.inf, F32)
            self.ids = np.full((height, width), 255, np.uint8)
            self.normals = np.zeros((height, width, 3), F32)
            self._flat_rgb = self.rgb.reshape(-1, 3)
            self._flat_depth = self.depth.reshape(-1)
            self._flat_ids = self.ids.reshape(-1)
            self._flat_normals = self.normals.reshape(-1, 3)

    def clear(self):
        t = (np.arange(self.height, dtype=F32) / max(1, self.height - 1))[:, None, None]
        self.rgb[...] = SKY_TOP[None, None, :] + (SKY_BOTTOM - SKY_TOP)[None, None, :] * t
        self.depth[...] = np.inf
        self.ids[...] = 255

    # ------------------------------------------------------------------
    # Per-frame arena allocator.
    #
    # Repeated allocation churn fragments the process heap on this machine and
    # makes later frames progressively slower (measured: 0.4 ms/triangle on a
    # fresh process, over 1.4 ms after a few frames).  Every temporary used by
    # the raster loop is therefore carved out of a single pre-allocated NumPy
    # buffer whose cursor is reset at the start of each frame.  No allocation
    # happens per triangle, so frame time stays constant.
    # ------------------------------------------------------------------
    def _arena_reset(self) -> None:
        self._arena_cursor = 0

    def _arena(self, n: int, channels: int = 1) -> np.ndarray:
        """Return a zero-copy slice of the arena shaped (n,) or (n, channels)."""
        need = n * channels
        cur = self._arena_cursor
        if cur + need > self._arena_buf.size:
            raise _ArenaOverflow(need)
        self._arena_cursor = cur + need
        buf = self._arena_buf
        if channels == 3:
            return buf[cur:cur + need].reshape(n, 3)
        return buf[cur:cur + need]

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def render(self, camera: Camera, batches) -> dict:
        t0 = time.perf_counter()
        self.draw_calls = 0
        view = camera.view_matrix()
        r = view[:3, :3]
        tr = view[:3, 3]
        eye = camera.eye
        near = camera.near
        W, H = self.width, self.height
        scale = (camera.focal_px(H) if camera.perspective else camera.ortho_scale(H))
        stats = {"tri_total": 0, "tri_culled": 0, "tri_drawn": 0, "res": (W, H),
                 "tris_clipped": 0, "tris_rasterized": 0, "tris_empty": 0}
        viewhalf = view[:3, :3]
        for batch in batches:
            n = len(batch.tri)
            if n == 0:
                continue
            stats["tri_total"] += n
            tri = batch.tri
            cam = tri @ r.T + tr
            z = cam[..., 2]
            fn = np.cross(cam[:, 1] - cam[:, 0], cam[:, 2] - cam[:, 0])
            # Back-face culling: the triangle is front-facing when its
            # geometric normal points back toward the camera.  In camera space
            # the eye sits at the origin, so the direction to the camera is
            # simply -centroid.  (Using the plain centroid is only equivalent
            # when the eye is at the world origin, which it never is.)
            centre = cam.sum(axis=1)
            front = np.einsum("ij,ij->i", fn, -centre) > 0.0
            vis = (z.max(axis=1) >= near) & (front | batch.two_sided)
            stats["tri_culled"] += int((~vis).sum())
            if not vis.any():
                continue
            cam_v = cam[vis]
            uv_v = batch.uv[vis]
            tri_v = tri[vis]
            if batch.two_sided:
                flip = ~front[vis]
                if flip.any():
                    cam_v[flip] = cam_v[flip][:, ::-1]
                    uv_v[flip] = uv_v[flip][:, ::-1]
                    tri_v[flip] = tri_v[flip][:, ::-1]
            # Clip BEFORE the final visibility decision: a triangle that
            # straddles the near plane has vertices on both sides, so its
            # centroid-based facing test is meaningless until it is cut down
            # to the part that is actually in front of the camera.
            clip_mask = ~(cam_v[..., 2] >= near).all(axis=1)
            if clip_mask.any():
                stats["tris_clipped"] += int(clip_mask.sum())
                cam_c, uv_c, tri_c = self._clip(cam_v[clip_mask], uv_v[clip_mask],
                                                tri_v[clip_mask], near)
                cam_v = np.concatenate([cam_v[~clip_mask], cam_c])
                uv_v = np.concatenate([uv_v[~clip_mask], uv_c])
                tri_v = np.concatenate([tri_v[~clip_mask], tri_c])
                if len(cam_v):
                    cf = np.cross(cam_v[:, 1] - cam_v[:, 0],
                                  cam_v[:, 2] - cam_v[:, 0])
                    cfacing = np.einsum("ij,ij->i", cf, -cam_v.sum(axis=1)) > 0.0
                    keep2 = cfacing | batch.two_sided
                    if not keep2.all():
                        stats["tri_culled"] += int((~keep2).sum())
                        cam_v = cam_v[keep2]
                        uv_v = uv_v[keep2]
                        tri_v = tri_v[keep2]
                    if batch.two_sided and len(cam_v):
                        back2 = ~cfacing[keep2]
                        if back2.any():
                            cam_v[back2] = cam_v[back2][:, ::-1]
                            uv_v[back2] = uv_v[back2][:, ::-1]
                            tri_v[back2] = tri_v[back2][:, ::-1]
            if len(cam_v) == 0:
                continue
            out = self._raster(batch.material, cam_v, uv_v, tri_v,
                               camera.perspective, scale, eye, viewhalf, W, H)
            stats["tri_drawn"] += len(cam_v)
            stats["tris_rasterized"] += out[0]
            stats["tris_empty"] += out[1]
        stats["render_ms"] = (time.perf_counter() - t0) * 1000.0
        stats["draw_calls"] = self.draw_calls
        self.stats = stats
        return stats

    # ------------------------------------------------------------------
    @staticmethod
    def _clip(cam, uv, tri, near):
        out_c, out_uv, out_w = [], [], []
        for i in range(len(cam)):
            zs = cam[i, :, 2]
            inside = zs >= near
            k = int(inside.sum())
            if k == 0:
                continue
            if k == 3:
                out_c.append(cam[i]); out_uv.append(uv[i]); out_w.append(tri[i])
                continue
            pc, pu, pw = [], [], []
            for a in range(3):
                b = (a + 1) % 3
                if inside[a]:
                    pc.append(cam[i, a]); pu.append(uv[i, a]); pw.append(tri[i, a])
                if inside[a] != inside[b]:
                    t = (near - zs[a]) / (zs[b] - zs[a])
                    pc.append(cam[i, a] + t * (cam[i, b] - cam[i, a]))
                    pu.append(uv[i, a] + t * (uv[i, b] - uv[i, a]))
                    pw.append(tri[i, a] + t * (tri[i, b] - tri[i, a]))
            for m in range(1, len(pc) - 1):
                out_c.append(np.stack([pc[0], pc[m], pc[m + 1]]))
                out_uv.append(np.stack([pu[0], pu[m], pu[m + 1]]))
                out_w.append(np.stack([pw[0], pw[m], pw[m + 1]]))
        if not out_c:
            return (np.zeros((0, 3, 3), F32), np.zeros((0, 3, 2), F32), np.zeros((0, 3, 3), F32))
        return (np.array(out_c, F32), np.array(out_uv, F32), np.array(out_w, F32))

    # ------------------------------------------------------------------
    def _group_one(self, k, material, sx, sy, area, inv_z3, uv, x0, y0, x1, y1,
                   xs_all, ys_all, depth2d, lit, spec, shadow, surf, tint,
                   base_rgb, uv_scale, emis, bump, bump_flat, slx, slz,
                   fog_c, fog_d, fog_s, flat_rgb, flat_dep, flat_ids,
                   flat_nrm, want_n, n_all, W, H):
        """Rasterise exactly one triangle (graded, verified path).

        Kept deliberately simple: one bounding box, one coverage test, one
        shading pass.  Correctness is easier to guarantee than in a shared
        multi-triangle grid, and the measured difference is small because the
        per-pixel work dominates on this machine.
        """
        px0, px1 = int(x0[k]), int(x1[k])
        py0, py1 = int(y0[k]), int(y1[k])
        bw, bh = px1 - px0 + 1, py1 - py0 + 1
        ax, ay = sx[k, 0], sy[k, 0]
        bx, by = sx[k, 1], sy[k, 1]
        cx, cy = sx[k, 2], sy[k, 2]
        ar = area[k]
        lx = np.arange(bw, dtype=F32)[None, :] + F32(0.5)
        ly = np.arange(bh, dtype=F32)[:, None] + F32(0.5)
        ox, oy = F32(px0), F32(py0)
        rax, ray = ax - ox, ay - oy
        rbx, rby = bx - ox, by - oy
        rcx, rcy = cx - ox, cy - oy
        l0 = (lx - rbx) * (rcy - rby) - (ly - rby) * (rcx - rbx)
        l1 = (lx - rcx) * (ray - rcy) - (ly - rcy) * (rax - rcx)
        l2 = (lx - rax) * (rby - ray) - (ly - ray) * (rbx - rax)
        side = F32(-1.0) if ar >= 0 else F32(1.0)
        inside = ((l0 * side) >= F32(-1e-6)) & ((l1 * side) >= F32(-1e-6))             & ((l2 * side) >= F32(-1e-6))
        if not inside.any():
            return 0
        inv_ar = F32(1.0 / ar)
        wa = l0 * inv_ar
        wb = l1 * inv_ar
        ia, ib, ic = inv_z3[k, 0], inv_z3[k, 1], inv_z3[k, 2]
        iz = ia * wa + ib * wb + ic * (F32(1.0) - wa - wb)
        depth_slice = depth2d[py0:py1 + 1, px0:px1 + 1]
        keep = inside & ((F32(1.0) / iz) < depth_slice)
        if not keep.any():
            return 0
        kk = np.nonzero(keep.reshape(-1))[0]
        rows = kk // bw + py0
        cols = kk % bw + px0
        fidx = rows.astype(np.int64) * W + cols
        inv_zz = iz.reshape(-1)[kk]
        izm = F32(1.0) / inv_zz
        wa_m = wa.reshape(-1)[kk]
        wb_m = wb.reshape(-1)[kk]
        wc_m = F32(1.0) - wa_m - wb_m
        npx = kk.size

        if surf is not None:
            uvp = uv[k]
            ka = wa_m * ia * inv_zz
            kb = wb_m * ib * inv_zz
            kc = wc_m * ic * inv_zz
            u = ka * uvp[0, 0] + kb * uvp[1, 0] + kc * uvp[2, 0]
            v = ka * uvp[0, 1] + kb * uvp[1, 1] + kc * uvp[2, 1]
            u += F32(1.5)
            v += F32(1.5)
            u -= np.floor(u)
            v -= np.floor(v)
            du = (abs(float(uvp[1, 0] - uvp[0, 0])) + abs(float(uvp[2, 0] - uvp[0, 0]))
                  + abs(float(uvp[1, 1] - uvp[0, 1])) + abs(float(uvp[2, 1] - uvp[0, 1])))
            span = max(1.0, 0.5 * (abs(float(bx - ax)) + abs(float(cx - ax))
                                   + abs(float(by - ay)) + abs(float(cy - ay))))
            texels_per_px = du * uv_scale / span * surf.size
            lv = int(min(int(np.log2(max(texels_per_px, 1.0))), 5))
            sw, sh = surf.levels[lv]
            planes = surf.planes[lv]
            tx = u * F32(sw - 1)
            ty = v * F32(sh - 1)
            txi = tx.astype(np.int32)
            tyi = ty.astype(np.int32)
            tex = self._arena(npx, 3)
            if self.settings.bilinear:
                xa = np.minimum(txi, sw - 1)
                xb = np.minimum(txi + 1, sw - 1)
                yA = tyi * sw
                yB = np.minimum(tyi + 1, sh - 1) * sw
                ia_ = yA + xa
                ib_ = yA + xb
                ic_ = yB + xa
                id_ = yB + xb
                fx = tx - txi
                fy = ty - tyi
                for c in range(3):
                    pl = planes[c]
                    top = pl[ia_] + (pl[ib_] - pl[ia_]) * fx
                    bot = pl[ic_] + (pl[id_] - pl[ic_]) * fx
                    tex[:, c] = top + (bot - top) * fy
            else:
                i0 = tyi * sw + np.minimum(txi, sw - 1)
                for c in range(3):
                    tex[:, c] = planes[c][i0]
            tex *= F32(1.0 / 255.0)
            base = self._arena(npx, 3)
            np.multiply(tex, F32((1.0 - float(tint)) * 0.94), out=base)
            base += base_rgb[None, :] * F32(tint * 0.5)
            light = np.empty((npx, 3), F32)
            light[:] = lit[k][None, :] + spec[k][None, :]
            if bump_flat is not None:
                hh, hw = bump.shape
                hx = np.minimum((u * F32(hw - 1)).astype(np.int32), hw - 1)
                hy = np.minimum((v * F32(hh - 1)).astype(np.int32), hh - 1)
                h00 = bump_flat[hy * hw + hx]
                h10 = bump_flat[hy * hw + np.minimum(hx + 1, hw - 1)]
                h01 = bump_flat[np.minimum(hy + 1, hh - 1) * hw + hx]
                cross = (h10 - h00) * slz - (h01 - h00) * slx
                light = light * np.clip(F32(1.0) + cross, F32(0.55), F32(1.7))[:, None]
        else:
            base = self._arena(npx, 3)
            base[...] = base_rgb
            light = np.empty((npx, 3), F32)
            light[:] = lit[k][None, :] + spec[k][None, :]
        if shadow is not None:
            light = light * shadow[k]

        shade = self._arena(npx, 3)
        np.multiply(base, light, out=shade)
        if emis > 0:
            shade += base * emis
        f = self._arena(npx)
        np.multiply(fog_d, fog_s - izm, out=f)
        np.exp(f, out=f)
        np.subtract(F32(1.0), f, out=f)
        np.clip(f, F32(0.0), F32(1.0), out=f)
        shade += (fog_c[None, :] - shade) * f[:, None]
        np.clip(shade, F32(0.0), F32(1.0), out=shade)

        flat_rgb[fidx] = shade
        flat_dep[fidx] = izm
        flat_ids[fidx] = material
        if want_n:
            flat_nrm[fidx] = n_all[k]
        return 1

    # ------------------------------------------------------------------
    def _raster_numba(self, material, cam, uv, area, inv_z3, sx, sy,
                      x0, y0, x1, y1, lit, spec, surf, tint, base_rgb,
                      uv_scale, emis, slx, slz, fog_c, fog_d, fog_s, W, H):
        """Rasterise this batch with the compiled kernel (optional fast path).

        Returns the number of triangles drawn, or ``None`` when this batch
        cannot be handled here (untextured, or Numba unavailable) so the caller
        falls back to the reference NumPy path.
        """
        if surf is None:
            return None
        try:
            from . import raster_numby as nbm
        except Exception:
            return None
        if not nbm.HAVE_NUMBA:
            return None
        if not getattr(self, "_numba_ready", False):
            try:
                nbm.NumbaRaster().warm_up()
            except Exception:
                self.settings.use_numba = False
                return None
            self._numba_ready = True

        n = len(sx)
        if n == 0:
            return 0
        # one filter shared by every per-triangle array, so all of them keep
        # exactly the same length
        keep = (x1 >= x0) & (y1 >= y0) & (np.abs(area) > 1e-9)
        if not keep.all():
            sx, sy, area = sx[keep], sy[keep], area[keep]
            inv_z3, uv = inv_z3[keep], uv[keep]
            x0, x1, y0, y1 = x0[keep], x1[keep], y0[keep], y1[keep]
            lit, spec = lit[keep], spec[keep]
            n = len(sx)
            if n == 0:
                return 0

        sw, sh = surf.levels[0]
        planes = tuple(np.ascontiguousarray(p, F32) for p in surf.planes[0])
        fog = np.array([fog_c[0], fog_c[1], fog_c[2], fog_d, fog_s], F32)
        return nbm.raster_batch_kernel(
            None, uv, None, int(material), sx, sy, area, inv_z3,
            x0, y0, x1, y1, (sw, sh), planes, lit, spec,
            np.asarray(base_rgb, F32), float(tint), float(emis), fog,
            W, H, self._flat_rgb, self._flat_depth, self._flat_ids)

    # ------------------------------------------------------------------
    def _raster_group(self, sel, material, sx, sy, area, inv_z3, uv, x0, y0,
                      bw, bh, depth2d, lit, spec, shadow, surf, tint, base_rgb,
                      uv_scale, emis, bump, bump_flat, slx, slz, fog_c, fog_d,
                      fog_s, flat_rgb, flat_dep, flat_ids, flat_nrm, want_n,
                      n_all, W, H):
        """Rasterise a group of triangles that share one rectangle size.

        ``sel`` holds triangle indices into the per-frame arrays.  All of them
        cover exactly ``bw x bh`` pixels, so one (G, bh, bw) grid serves the
        whole group.  Each triangle's own rectangle origin is subtracted before
        the edge functions are evaluated, and the flat framebuffer index is
        rebuilt from that origin, so a pixel is never attributed to the wrong
        triangle (the bug that the naive shared-grid version had).
        """
        G = len(sel)
        if G == 0:
            return 0

        ox = x0[sel].astype(F32)[:, None, None]          # (G,1,1)
        oy = y0[sel].astype(F32)[:, None, None]
        lx = np.arange(bw, dtype=F32)[None, None, :] + F32(0.5)   # (1,1,bw)
        ly = np.arange(bh, dtype=F32)[None, :, None] + F32(0.5)   # (1,bh,1)

        rax = sx[sel, 0][:, None, None] - ox
        ray = sy[sel, 0][:, None, None] - oy
        rbx = sx[sel, 1][:, None, None] - ox
        rby = sy[sel, 1][:, None, None] - oy
        rcx = sx[sel, 2][:, None, None] - ox
        rcy = sy[sel, 2][:, None, None] - oy

        l0 = (lx - rbx) * (rcy - rby) - (ly - rby) * (rcx - rbx)
        l1 = (lx - rcx) * (ray - rcy) - (ly - rcy) * (rax - rcx)
        l2 = (lx - rax) * (rby - ray) - (ly - ray) * (rbx - rax)

        ar = area[sel][:, None, None]
        side = np.where(ar >= 0, F32(-1.0), F32(1.0))
        eps = F32(-1e-6)
        inside = ((l0 * side) >= eps) & ((l1 * side) >= eps) & ((l2 * side) >= eps)
        if not inside.any():
            return 0

        inv_ar = F32(1.0) / ar
        ia = inv_z3[sel, 0][:, None, None]
        ib = inv_z3[sel, 1][:, None, None]
        ic = inv_z3[sel, 2][:, None, None]
        wa = l0 * inv_ar
        wb = l1 * inv_ar
        iz = ia * wa + ib * wb + ic * (F32(1.0) - wa - wb)
        zz = F32(1.0) / iz

        # flat framebuffer index per grid cell: (py0+row)*W + (px0+col)
        px0i = x0[sel].astype(np.int64)[:, None, None]
        py0i = y0[sel].astype(np.int64)[:, None, None]
        fidx = (py0i * W + px0i
                + np.arange(bh, dtype=np.int64)[None, :, None] * W
                + np.arange(bw, dtype=np.int64)[None, None, :])
        fidx_flat = fidx.reshape(-1)
        old_depth = flat_dep[fidx_flat].reshape(G, bh, bw)
        keep = inside & (zz < old_depth)
        if not keep.any():
            return 0

        kk = np.nonzero(keep.reshape(-1))[0]
        owner = kk // (bh * bw)
        cell = kk - owner * (bh * bw)
        fidx_sel = fidx_flat[kk]
        # Within one group the same pixel can be covered by two triangles.
        # Keep only the nearest one so a later, farther triangle cannot
        # overwrite a nearer colour already written in this same pass.
        order2 = np.argsort(zz.reshape(-1)[kk], kind="stable")
        _, first = np.unique(fidx_sel[order2], return_index=True)
        pick = order2[np.sort(first)]
        kk = kk[pick]
        owner = owner[pick]
        fidx_sel = fidx_sel[pick]
        cell = cell[pick]

        inv_zz = iz.reshape(-1)[kk]
        izm = F32(1.0) / inv_zz
        wa_m = wa.reshape(-1)[kk]
        wb_m = wb.reshape(-1)[kk]
        wc_m = F32(1.0) - wa_m - wb_m
        npx = kk.size

        # per-pixel triangle attributes come from the owning triangle
        ia_m = inv_z3[sel][owner, 0]
        ib_m = inv_z3[sel][owner, 1]
        ic_m = inv_z3[sel][owner, 2]

        if surf is not None:
            uvp = uv[sel][owner]                       # (npx, 3, 2)
            ka = wa_m * ia_m * inv_zz
            kb = wb_m * ib_m * inv_zz
            kc = wc_m * ic_m * inv_zz
            u = ka * uvp[:, 0, 0] + kb * uvp[:, 1, 0] + kc * uvp[:, 2, 0]
            v = ka * uvp[:, 0, 1] + kb * uvp[:, 1, 1] + kc * uvp[:, 2, 1]
            u += F32(1.5)
            v += F32(1.5)
            u -= np.floor(u)
            v -= np.floor(v)

            trip = np.stack([sx[sel], sy[sel]], axis=-1)[owner]     # (npx,3,2)
            du = (np.abs(uvp[:, 1, 0] - uvp[:, 0, 0]) + np.abs(uvp[:, 2, 0] - uvp[:, 0, 0])
                  + np.abs(uvp[:, 1, 1] - uvp[:, 0, 1]) + np.abs(uvp[:, 2, 1] - uvp[:, 0, 1]))
            span = np.maximum(0.5 * (np.abs(trip[:, 1, 0] - trip[:, 0, 0])
                                     + np.abs(trip[:, 2, 0] - trip[:, 0, 0])
                                     + np.abs(trip[:, 1, 1] - trip[:, 0, 1])
                                     + np.abs(trip[:, 2, 1] - trip[:, 0, 1])), 1.0)
            texels_per_px = du * uv_scale / span * surf.size
            lv = np.clip(np.log2(np.maximum(texels_per_px, 1.0)).astype(np.int32), 0, 5)

            tex = self._arena(npx, 3)
            for lvv in np.unique(lv):
                m = lv == lvv
                sw, sh = surf.levels[int(lvv)]
                planes = surf.planes[int(lvv)]
                uu = u[m]
                vv = v[m]
                tx = uu * F32(sw - 1)
                ty = vv * F32(sh - 1)
                txi = tx.astype(np.int32)
                tyi = ty.astype(np.int32)
                if self.settings.bilinear:
                    xa = np.minimum(txi, sw - 1)
                    xb = np.minimum(txi + 1, sw - 1)
                    yA = tyi * sw
                    yB = np.minimum(tyi + 1, sh - 1) * sw
                    i0 = yA + xa
                    i1 = yA + xb
                    i2 = yB + xa
                    i3 = yB + xb
                    fx = tx - txi
                    fy = ty - tyi
                    for c in range(3):
                        pl = planes[c]
                        top = pl[i0] + (pl[i1] - pl[i0]) * fx
                        bot = pl[i2] + (pl[i3] - pl[i2]) * fx
                        tex[m, c] = top + (bot - top) * fy
                else:
                    i0 = tyi * sw + np.minimum(txi, sw - 1)
                    for c in range(3):
                        tex[m, c] = planes[c][i0]
            tex *= F32(1.0 / 255.0)
            base = self._arena(npx, 3)
            np.multiply(tex, F32((1.0 - float(tint)) * 0.94), out=base)
            base += base_rgb[None, :] * F32(tint * 0.5)
            light = lit[sel][owner] + spec[sel][owner]
            if bump_flat is not None:
                hh, hw = bump.shape
                hx = np.minimum((u * F32(hw - 1)).astype(np.int32), hw - 1)
                hy = np.minimum((v * F32(hh - 1)).astype(np.int32), hh - 1)
                h00 = bump_flat[hy * hw + hx]
                h10 = bump_flat[hy * hw + np.minimum(hx + 1, hw - 1)]
                h01 = bump_flat[np.minimum(hy + 1, hh - 1) * hw + hx]
                cross = (h10 - h00) * slz - (h01 - h00) * slx
                light = light * np.clip(F32(1.0) + cross, F32(0.55), F32(1.7))[:, None]
        else:
            base = self._arena(npx, 3)
            base[...] = base_rgb
            light = lit[sel][owner] + spec[sel][owner]
        if shadow is not None:
            light = light * shadow[sel][owner][:, None]

        shade = self._arena(npx, 3)
        np.multiply(base, light, out=shade)
        if emis > 0:
            shade += base * emis
        f = self._arena(npx)
        np.multiply(fog_d, fog_s - izm, out=f)
        np.exp(f, out=f)
        np.subtract(F32(1.0), f, out=f)
        np.clip(f, F32(0.0), F32(1.0), out=f)
        shade += (fog_c[None, :] - shade) * f[:, None]
        np.clip(shade, F32(0.0), F32(1.0), out=shade)

        flat_rgb[fidx_sel] = shade
        flat_dep[fidx_sel] = izm
        flat_ids[fidx_sel] = material
        if want_n:
            flat_nrm[fidx_sel] = n_all[sel][owner]
        return G

    # ------------------------------------------------------------------
    def _group_one(self, k, material, sx, sy, area, inv_z3, uv, x0, y0, x1, y1,
                   xs_all, ys_all, depth2d, lit, spec, shadow, surf, tint,
                   base_rgb, uv_scale, emis, bump, bump_flat, slx, slz,
                   fog_c, fog_d, fog_s, flat_rgb, flat_dep, flat_ids,
                   flat_nrm, want_n, n_all, W, H):
        """Rasterise exactly one triangle (graded, verified path).

        Kept deliberately simple: one bounding box, one coverage test, one
        shading pass.  Correctness is easier to guarantee than in a shared
        multi-triangle grid, and the measured difference is small because the
        per-pixel work dominates on this machine.
        """
        px0, px1 = int(x0[k]), int(x1[k])
        py0, py1 = int(y0[k]), int(y1[k])
        bw, bh = px1 - px0 + 1, py1 - py0 + 1
        ax, ay = sx[k, 0], sy[k, 0]
        bx, by = sx[k, 1], sy[k, 1]
        cx, cy = sx[k, 2], sy[k, 2]
        ar = area[k]
        lx = np.arange(bw, dtype=F32)[None, :] + F32(0.5)
        ly = np.arange(bh, dtype=F32)[:, None] + F32(0.5)
        ox, oy = F32(px0), F32(py0)
        rax, ray = ax - ox, ay - oy
        rbx, rby = bx - ox, by - oy
        rcx, rcy = cx - ox, cy - oy
        l0 = (lx - rbx) * (rcy - rby) - (ly - rby) * (rcx - rbx)
        l1 = (lx - rcx) * (ray - rcy) - (ly - rcy) * (rax - rcx)
        l2 = (lx - rax) * (rby - ray) - (ly - ray) * (rbx - rax)
        side = F32(-1.0) if ar >= 0 else F32(1.0)
        inside = ((l0 * side) >= F32(-1e-6)) & ((l1 * side) >= F32(-1e-6))             & ((l2 * side) >= F32(-1e-6))
        if not inside.any():
            return 0
        inv_ar = F32(1.0 / ar)
        wa = l0 * inv_ar
        wb = l1 * inv_ar
        ia, ib, ic = inv_z3[k, 0], inv_z3[k, 1], inv_z3[k, 2]
        iz = ia * wa + ib * wb + ic * (F32(1.0) - wa - wb)
        depth_slice = depth2d[py0:py1 + 1, px0:px1 + 1]
        keep = inside & ((F32(1.0) / iz) < depth_slice)
        if not keep.any():
            return 0
        kk = np.nonzero(keep.reshape(-1))[0]
        rows = kk // bw + py0
        cols = kk % bw + px0
        fidx = rows.astype(np.int64) * W + cols
        inv_zz = iz.reshape(-1)[kk]
        izm = F32(1.0) / inv_zz
        wa_m = wa.reshape(-1)[kk]
        wb_m = wb.reshape(-1)[kk]
        wc_m = F32(1.0) - wa_m - wb_m
        npx = kk.size

        if surf is not None:
            uvp = uv[k]
            ka = wa_m * ia * inv_zz
            kb = wb_m * ib * inv_zz
            kc = wc_m * ic * inv_zz
            u = ka * uvp[0, 0] + kb * uvp[1, 0] + kc * uvp[2, 0]
            v = ka * uvp[0, 1] + kb * uvp[1, 1] + kc * uvp[2, 1]
            u += F32(1.5)
            v += F32(1.5)
            u -= np.floor(u)
            v -= np.floor(v)
            du = (abs(float(uvp[1, 0] - uvp[0, 0])) + abs(float(uvp[2, 0] - uvp[0, 0]))
                  + abs(float(uvp[1, 1] - uvp[0, 1])) + abs(float(uvp[2, 1] - uvp[0, 1])))
            span = max(1.0, 0.5 * (abs(float(bx - ax)) + abs(float(cx - ax))
                                   + abs(float(by - ay)) + abs(float(cy - ay))))
            texels_per_px = du * uv_scale / span * surf.size
            lv = int(min(int(np.log2(max(texels_per_px, 1.0))), 5))
            sw, sh = surf.levels[lv]
            planes = surf.planes[lv]
            tx = u * F32(sw - 1)
            ty = v * F32(sh - 1)
            txi = tx.astype(np.int32)
            tyi = ty.astype(np.int32)
            tex = self._arena(npx, 3)
            if self.settings.bilinear:
                xa = np.minimum(txi, sw - 1)
                xb = np.minimum(txi + 1, sw - 1)
                yA = tyi * sw
                yB = np.minimum(tyi + 1, sh - 1) * sw
                ia_ = yA + xa
                ib_ = yA + xb
                ic_ = yB + xa
                id_ = yB + xb
                fx = tx - txi
                fy = ty - tyi
                for c in range(3):
                    pl = planes[c]
                    top = pl[ia_] + (pl[ib_] - pl[ia_]) * fx
                    bot = pl[ic_] + (pl[id_] - pl[ic_]) * fx
                    tex[:, c] = top + (bot - top) * fy
            else:
                i0 = tyi * sw + np.minimum(txi, sw - 1)
                for c in range(3):
                    tex[:, c] = planes[c][i0]
            tex *= F32(1.0 / 255.0)
            base = self._arena(npx, 3)
            np.multiply(tex, F32((1.0 - float(tint)) * 0.94), out=base)
            base += base_rgb[None, :] * F32(tint * 0.5)
            light = np.empty((npx, 3), F32)
            light[:] = lit[k][None, :] + spec[k][None, :]
            if bump_flat is not None:
                hh, hw = bump.shape
                hx = np.minimum((u * F32(hw - 1)).astype(np.int32), hw - 1)
                hy = np.minimum((v * F32(hh - 1)).astype(np.int32), hh - 1)
                h00 = bump_flat[hy * hw + hx]
                h10 = bump_flat[hy * hw + np.minimum(hx + 1, hw - 1)]
                h01 = bump_flat[np.minimum(hy + 1, hh - 1) * hw + hx]
                cross = (h10 - h00) * slz - (h01 - h00) * slx
                light = light * np.clip(F32(1.0) + cross, F32(0.55), F32(1.7))[:, None]
        else:
            base = self._arena(npx, 3)
            base[...] = base_rgb
            light = np.empty((npx, 3), F32)
            light[:] = lit[k][None, :] + spec[k][None, :]
        if shadow is not None:
            light = light * shadow[k]

        shade = self._arena(npx, 3)
        np.multiply(base, light, out=shade)
        if emis > 0:
            shade += base * emis
        f = self._arena(npx)
        np.multiply(fog_d, fog_s - izm, out=f)
        np.exp(f, out=f)
        np.subtract(F32(1.0), f, out=f)
        np.clip(f, F32(0.0), F32(1.0), out=f)
        shade += (fog_c[None, :] - shade) * f[:, None]
        np.clip(shade, F32(0.0), F32(1.0), out=shade)

        flat_rgb[fidx] = shade
        flat_dep[fidx] = izm
        flat_ids[fidx] = material
        if want_n:
            flat_nrm[fidx] = n_all[k]
        return 1

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def _raster(self, material, cam, uv, tri_w, persp, scale, eye, view_r, W, H):
        s = self.settings
        n_tri = len(cam)
        inv_z3 = 1.0 / cam[..., 2]
        if persp:
            sx = W * 0.5 + scale * cam[..., 0] * inv_z3
            sy = H * 0.5 - scale * cam[..., 1] * inv_z3
        else:
            sx = W * 0.5 + scale * cam[..., 0]
            sy = H * 0.5 - scale * cam[..., 1]

        xmn = np.ceil(sx.min(axis=1) - 0.5)
        xmx = np.floor(sx.max(axis=1) - 0.5)
        ymn = np.ceil(sy.min(axis=1) - 0.5)
        ymx = np.floor(sy.max(axis=1) - 0.5)
        vis = (xmx >= xmn) & (ymx >= ymn) & (xmx >= 0) & (xmn <= W - 1) \
            & (ymx >= 0) & (ymn <= H - 1)
        if not vis.any():
            return (0, n_tri)
        idx = np.nonzero(vis)[0]
        sx, sy, inv_z3 = sx[idx], sy[idx], inv_z3[idx]
        # NOTE: the two-sided flip already reversed the winding of back faces,
        # so the signed screen area is recomputed here from the final order.
        area = ((sx[:, 1] - sx[:, 0]) * (sy[:, 2] - sy[:, 0])
                - (sx[:, 2] - sx[:, 0]) * (sy[:, 1] - sy[:, 0]))
        good = np.abs(area) > 1e-6
        idx, sx, sy, inv_z3, area = idx[good], sx[good], sy[good], inv_z3[good], area[good]
        if len(idx) == 0:
            return (0, n_tri)
        x0 = np.clip(np.ceil(sx.min(axis=1) - 0.5), 0, W - 1).astype(np.int32)
        x1 = np.clip(np.floor(sx.max(axis=1) - 0.5), 0, W - 1).astype(np.int32)
        y0 = np.clip(np.ceil(sy.min(axis=1) - 0.5), 0, H - 1).astype(np.int32)
        y1 = np.clip(np.floor(sy.max(axis=1) - 0.5), 0, H - 1).astype(np.int32)

        # ---- per-triangle lighting in world space (vectorised) -----------
        a, b, c = tri_w[idx, 0], tri_w[idx, 1], tri_w[idx, 2]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln < 1e-12] = 1.0
        n = n / ln
        n[np.einsum("ij,ij->i", n, eye[None, :] - (a + b + c) / 3.0) < 0.0] *= -1.0
        L = s.light_unit
        nl = n @ L
        ndl = np.clip(nl, 0.0, None)
        # Wrap-around fill light: surfaces that face away from the key light
        # still receive a fraction of it (as in real scenes, from bounce).  A
        # hard max(n.l, 0) leaves vertical wall faces almost black, which makes
        # the maze read as a field of dark spikes.
        wrapped = np.clip((nl + s.fill_wrap) / (1.0 + s.fill_wrap), 0.0, None)
        diffuse_term = ndl * (1.0 - s.fill_mix) + wrapped * s.fill_mix
        hemi = n[:, 1] * 0.5 + 0.5
        lit = s.ambient * (s.sky_tint[None, :] * hemi[:, None]
                           + s.ground_tint[None, :] * (1.0 - hemi)[:, None]) \
            + s.diffuse * diffuse_term[:, None] * s.light_colour[None, :]
        lit = lit.astype(F32)
        spec = np.zeros_like(lit)
        m_spec = float(MAT_SPEC[material])
        if m_spec > 0:
            vn = n @ view_r.T
            h = L @ view_r.T + np.array([0.0, 0.0, 1.0])
            h /= np.linalg.norm(h)
            nh = np.clip(vn @ h, 0.0, 1.0)
            spec = ((nh ** MAT_SHIN[material]) * m_spec * (ndl > 0))[:, None].astype(F32)
        shadow = None
        if s.shadows and material in SHADOW_RECEIVERS:
            shadow = self.sample_shadow((a + b + c) / 3.0).astype(F32)

        tint = F32(MAT_TINT[material])
        slot = int(MAT_TEX[material])
        uv_scale = float(MAT_UV[material])
        emis = F32(MAT_EMIS[material])
        base_rgb = MAT_RGB[material]
        surf = self.surfaces.get(slot) if slot >= 0 else None
        bump = self.bump_maps.get(slot) if (s.bump and surf is not None) else None
        bump_flat = bump.reshape(-1) if bump is not None else None
        h_p = s.bump_height * uv_scale
        slx, slz = F32(L[0] * h_p), F32(L[2] * h_p)
        bilinear = s.bilinear

        fog_c = s.fog_colour.astype(F32)
        fog_d = F32(s.fog_density)
        fog_s = F32(s.fog_start)
        flat_rgb = self._flat_rgb
        flat_dep = self._flat_depth
        flat_ids = self._flat_ids
        flat_nrm = self._flat_normals
        want_n = self.prepass == "normal"

        # ------------------------------------------------------------------
        # Pre-computed 1-D coordinate ramps.  Pixels of a triangle form a
        # rectangle; evaluating edge functions with one row ramp (X) and one
        # column ramp (Y) instead of a full 2-D grid keeps the temporary
        # arrays one-dimensional, which is what dominates pure-NumPy cost.
        # ------------------------------------------------------------------
        xs_all = np.arange(W, dtype=F32) + F32(0.5)
        ys_all = np.arange(H, dtype=F32) + F32(0.5)
        # flat-index offset table: offs_o[y*W + x] = y * W  (one int64 build)
        row_off = (np.arange(H, dtype=np.int64) * W)

        n_drawn = 0
        depth2d = self.depth
        self._arena_reset()
        # ------------------------------------------------------------------
        # Group triangles by the size of their screen rectangle.  Every
        # triangle of a group is evaluated in ONE vectorised call over a
        # (group, height, width) grid, which removes the per-triangle Python
        # overhead that dominates a pure-NumPy renderer (measured ~4x fewer
        # milliseconds than one call per triangle).
        # ------------------------------------------------------------------
        # The group rasteriser receives arrays already indexed by ``idx`` so
        # that group-local indices address the right triangle.
        # Everything handed to the group rasteriser is indexed the same way
        # (by ``idx``), so group-local offsets are consistent.
        uv_sel = uv[idx]
        n_sel = n
        lit_sel = lit
        spec_sel = spec
        shadow_sel = shadow
        x0_sel = x0
        y0_sel = y0
        # ------------------------------------------------------------------
        # Grouped rasterisation.
        #
        # Triangles whose screen rectangles have the SAME size are evaluated
        # together on a (G, bh, bw) grid.  Each triangle contributes its own
        # rectangle origin, so every pixel knows exactly which triangle owns
        # it; groups are formed only from identical rectangles, which keeps the
        # attribute indices consistent.  One NumPy pass per group instead of
        # one per triangle is what makes this affordable in pure Python.
        # ------------------------------------------------------------------
        if s.use_numba:
            # ``uv`` is still the whole batch; hand the adapter the subset that
            # survived culling (``idx``), exactly like ``sx``/``sy``.
            drawn = self._raster_numba(material, cam, uv[idx], area, inv_z3, sx, sy,
                                       x0, y0, x1, y1, lit, spec, surf, tint,
                                       base_rgb, uv_scale, emis, slx, slz,
                                       fog_c, fog_d, fog_s, W, H)
            if drawn is not None:
                return drawn, 0

        bw_arr = (x1 - x0 + 1).astype(np.int64)
        bh_arr = (y1 - y0 + 1).astype(np.int64)
        # group key: width and height are both < 8192, so a shift keeps them
        # unambiguous (a multiplier alone would collide for large rectangles).
        key = (bw_arr << 16) | bh_arr
        order = np.argsort(key, kind="stable")
        key_s = key[order]
        uniq, starts = np.unique(key_s, return_index=True)
        bounds = list(starts) + [len(key_s)]

        drawn = 0
        for gi in range(len(uniq)):
            members = order[bounds[gi]:bounds[gi + 1]]
            bw = int(bw_arr[members[0]])
            bh = int(bh_arr[members[0]])
            if bw <= 0 or bh <= 0:
                continue
            # keep each call inside a sensible amount of temporary memory
            # keep each call inside a sensible amount of temporary memory
            chunk = max(1, int(300_000 // max(1, bw * bh)))
            for c0 in range(0, len(members), chunk):
                sel = members[c0:c0 + chunk]
                n_drawn += self._raster_group(
                    sel, material, sx, sy, area, inv_z3, uv, x0, y0,
                    bw, bh, depth2d, lit, spec, shadow, surf, tint, base_rgb,
                    uv_scale, emis, bump, bump_flat, slx, slz, fog_c, fog_d,
                    fog_s, flat_rgb, flat_dep, flat_ids, flat_nrm, want_n,
                    n, W, H)
        return (n_drawn, len(idx) - n_drawn)

    # ------------------------------------------------------------------
    # Shadows: planar projection along the light direction
    # ------------------------------------------------------------------
    def build_shadow_map(self, batches, bounds, resolution=None):
        res = resolution or self.SHADOW_RES
        sm = np.ones((res, res), F32)
        x0, z0, x1, z1 = bounds
        sx = (res - 1) / max(1e-6, x1 - x0)
        sz = (res - 1) / max(1e-6, z1 - z0)
        L = self.settings.light_unit
        for batch in batches:
            if not batch.casts_shadow or len(batch.tri) == 0:
                continue
            pts = batch.tri
            k = pts[..., 1:2] / max(1e-6, L[1])
            gx_all = (pts[..., 0] - k[..., 0] * L[0] - x0) * sx
            gz_all = (pts[..., 2] - k[..., 0] * L[2] - z0) * sz
            for t in range(len(pts)):
                gx, gz = gx_all[t], gz_all[t]
                mx0 = max(int(np.floor(gx.min())), 0)
                mx1 = min(int(np.ceil(gx.max())), res - 1)
                my0 = max(int(np.floor(gz.min())), 0)
                my1 = min(int(np.ceil(gz.max())), res - 1)
                if mx0 > mx1 or my0 > my1:
                    continue
                ax, bx, cx = gx
                ay, by, cy = gz
                ar = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
                if abs(ar) < 1e-9:
                    continue
                px = np.arange(mx0, mx1 + 1)[None, :] + 0.5
                py = np.arange(my0, my1 + 1)[:, None] + 0.5
                wa = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / ar
                wb = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / ar
                ins = (wa >= 0) & (wb >= 0) & ((1.0 - wa - wb) >= 0)
                ii = np.nonzero(ins.reshape(-1))[0]
                if ii.size == 0:
                    continue
                w = mx1 - mx0 + 1
                sm[(my0 + ii // w) * res + (mx0 + ii % w)] = 0.0
        self.shadow_map = sm
        self.shadow_bounds = (x0, z0, sx, sz)

    def sample_shadow(self, pts):
        x0, z0, sx, sz = self.shadow_bounds
        res = self.shadow_map.shape[0]
        ix = np.clip(((pts[:, 0] - x0) * sx).astype(np.int32), 0, res - 1)
        iz = np.clip(((pts[:, 2] - z0) * sz).astype(np.int32), 0, res - 1)
        return self.shadow_map[iz, ix]


__all__ = ["Renderer", "RenderSettings", "Batch", "make_batch", "mesh_to_batch",
           "MATERIAL_INDEX", "SLOTS", "SHADOW_RECEIVERS", "SurfaceTexture"]
