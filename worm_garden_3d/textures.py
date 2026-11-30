"""Pillow-generated textures, texture atlas and the surface material library.

Every surface colour in the game comes from an image produced here with Pillow
(``Image``, ``ImageDraw``, ``ImageFilter``, ``ImageMath``).  Nothing is loaded
from disk at runtime; ``tools/export_assets.py`` writes the same images to
``assets/`` as PNG evidence for the repository.

Atlas layout (512 x 512, RGBA, 9 slots of 170 x 170)
----------------------------------------------------
Row 0: grass | stone | wood        Row 1: checker | water | bark
Row 2: skin  | flag_start | flag_finish

A = emissive strength (glowing surfaces such as the water sparkle and the
start flag), sampled from the luminance of the source image.  Textures are
mipmapped (box filter) so distant geometry stays stable while moving.
"""
from __future__ import annotations

import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageMath

F32 = np.float32
ASSET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")

SLOT = 170
COLS, ROWS = 3, 3
ATLAS_SIZE = SLOT * COLS          # 510 -> padded to 512, still a power of two

# material-name -> slot index in the atlas
SLOTS = {
    "grass": 0, "stone": 1, "wood": 2,
    "checker": 3, "water": 4, "bark": 5,
    "skin": 6, "flag_start": 7, "flag_finish": 8,
}


# ==========================================================================
# Texture content (all drawn with Pillow)
# ==========================================================================
def _grass_images(size=SLOT, seed=7):
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size), (36, 112, 50))
    d = ImageDraw.Draw(img)
    for _ in range(60):                       # soft mottling
        x, y = rng.randrange(size), rng.randrange(size)
        r = rng.randint(16, 44)
        d.ellipse((x - r, y - r, x + r, y + r),
                  fill=rng.choice([(30, 96, 44), (44, 126, 56), (38, 118, 52)]))
    for _ in range(2200):                     # blades
        x, y = rng.randrange(size), rng.randrange(size)
        tone = rng.choice([(26, 86, 38), (58, 138, 62), (76, 160, 78), (96, 178, 88)])
        d.line((x, y, x + rng.randint(-2, 2), y - rng.randint(3, 7)), fill=tone)
    blades = img.filter(ImageFilter.UnsharpMask(radius=1, percent=70))
    # height field for the bump-mapping extension, built with ImageMath
    lum = img.convert("L").filter(ImageFilter.GaussianBlur(1.2))
    height = ImageMath.lambda_eval(
        lambda ops: ops["convert"](
            ops["max"](ops["min"]((ops["float"](ops["lum"]) - 82) * 3.0 + 118, 255), 0), "L"),
        lum=lum)
    return blades, height


def _stone_images(size=SLOT, seed=11):
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size), (124, 128, 132))
    d = ImageDraw.Draw(img)
    row_h = 29
    y = 0
    while y < size:
        x = -rng.randint(0, 30)
        while x < size:
            w = rng.randint(34, 60)
            t = rng.randint(-12, 12)
            base = (128 + t, 132 + t, 137 + t)
            d.rectangle((x + 1, y + 1, x + w - 1, y + row_h - 1), fill=base)
            for _ in range(36):
                sx = rng.randint(x + 2, x + w - 2)
                sy = rng.randint(y + 2, y + row_h - 2)
                k = rng.randint(-20, 20)
                d.point((sx, sy), fill=(base[0] + k, base[1] + k, base[2] + k))
            d.line((x + 1, y + 1, x + w - 1, y + 1), fill=(170, 174, 178))
            d.line((x + 1, y + row_h - 1, x + w - 1, y + row_h - 1), fill=(82, 86, 90))
            x += w
        y += row_h
    stone = img.filter(ImageFilter.GaussianBlur(0.5)).filter(
        ImageFilter.UnsharpMask(radius=2, percent=80))
    height = stone.convert("L").filter(ImageFilter.GaussianBlur(1.0))
    return stone, height


def _wood_image(size=SLOT, seed=5):
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size), (128, 92, 54))
    d = ImageDraw.Draw(img)
    for i in range(110):
        y = rng.randrange(size)
        amp = rng.uniform(1.0, 3.0)
        freq = rng.uniform(0.03, 0.11)
        tone = rng.choice([(108, 76, 44), (146, 106, 62), (120, 86, 50), (92, 64, 36)])
        pts = [(x, y + math.sin(x * freq + i) * amp) for x in range(0, size + 4, 3)]
        d.line(pts, fill=tone, width=rng.choice([1, 1, 2]))
    for _ in range(3):                        # knots
        x, y = rng.randrange(size), rng.randrange(size)
        for r in range(9, 1, -2):
            d.ellipse((x - r, y - r // 2, x + r, y + r // 2), outline=(88, 60, 34))
    return img.filter(ImageFilter.GaussianBlur(0.4))


def _checker_image(size=SLOT, cells=5):
    img = Image.new("RGB", (size, size), (244, 244, 244))
    d = ImageDraw.Draw(img)
    s = size / cells
    for r in range(cells):
        for c in range(cells):
            if (r + c) % 2:
                d.rectangle((int(c * s), int(r * s), int((c + 1) * s) - 1,
                             int((r + 1) * s) - 1), fill=(16, 16, 20))
    return img


def _water_image(size=SLOT, seed=3):
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size), (14, 84, 146))
    d = ImageDraw.Draw(img)
    for _ in range(90):
        x, y = rng.randrange(size), rng.randrange(size)
        r = rng.randint(8, 26)
        d.ellipse((x - r, y - r // 2, x + r, y + r // 2),
                  fill=rng.choice([(18, 104, 168), (30, 128, 190), (8, 70, 128)]))
    for _ in range(60):                       # caustics
        x, y = rng.randrange(size), rng.randrange(size)
        r = rng.randint(4, 12)
        d.arc((x - r, y - r, x + r, y + r), 200, 330, fill=(130, 205, 245), width=2)
    return img.filter(ImageFilter.GaussianBlur(0.7))


def _bark_image(size=SLOT, seed=9):
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size), (92, 66, 40))
    d = ImageDraw.Draw(img)
    for _ in range(200):
        x = rng.randrange(size)
        d.line((x, 0, x + rng.randint(-4, 4), size),
               fill=rng.choice([(74, 52, 30), (108, 78, 48), (64, 44, 26)]),
               width=rng.randint(1, 4))
    return img.filter(ImageFilter.GaussianBlur(0.5))


def _skin_image(size=SLOT, seed=13):
    """Mottled worm skin (the worm hue is supplied by the material colour)."""
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size), (214, 236, 205))
    d = ImageDraw.Draw(img)
    for _ in range(1300):
        x, y = rng.randrange(size), rng.randrange(size)
        r = rng.randint(2, 5)
        t = rng.randint(-22, 22)
        d.ellipse((x - r, y - r, x + r, y + r), fill=(214 + t, 236 + t, 205 + t))
    return img.filter(ImageFilter.GaussianBlur(0.8))


def _flag_images(size=SLOT):
    start = Image.new("RGB", (size, size), (40, 210, 72))
    d = ImageDraw.Draw(start)
    d.polygon([(0, size), (size * 0.5, size * 0.55), (size, size)], fill=(30, 168, 60))
    finish = _checker_image(size, cells=4)
    return start, finish


def _emissive_alpha(rgb: Image.Image, gain: float = 1.0) -> Image.Image:
    """Alpha = emissive strength derived from the texture luminance."""
    lum = rgb.convert("L")
    return ImageMath.lambda_eval(
        lambda ops: ops["convert"](ops["max"](ops["min"](ops["float"](ops["lum"]) * gain, 255), 0), "L"),
        lum=lum)


# ==========================================================================
# Atlas packing + mip chain
# ==========================================================================
class TextureAtlas:
    """Packed RGBA atlas with a full mip chain; sampling happens in the tiler."""

    def __init__(self, textures: dict[str, Image.Image], emissive: dict[str, float] | None = None):
        emissive = emissive or {}
        width = SLOT * COLS
        height = SLOT * ROWS
        base = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        self.region = {}
        for name, idx in SLOTS.items():
            r, c = divmod(idx, COLS)
            rgb = textures[name].resize((SLOT, SLOT), Image.LANCZOS)
            alpha = _emissive_alpha(rgb, emissive.get(name, 1.0))
            rgba = Image.merge("RGBA", (*rgb.split(), alpha))
            base.paste(rgba, (c * SLOT, r * SLOT))
            self.region[name] = (c * SLOT, r * SLOT, (c + 1) * SLOT, (r + 1) * SLOT)
        self.base_image = base
        self.width, self.height = width, height
        self.slot_size = SLOT

        self.levels = []                       # (w, h, flattened rgba float32*255)
        img = base
        while True:
            arr = np.asarray(img, dtype=F32).reshape(-1)
            self.levels.append((img.width, img.height, np.ascontiguousarray(arr)))
            if img.width <= 8:
                break
            img = img.resize((max(img.width // 2, 1), max(img.height // 2, 1)), Image.BOX)

    # -- UV helpers -------------------------------------------------------
    def region_uv(self, name: str, u, v):
        """Surface (0..1) tile coordinates -> atlas coordinates (mod 1)."""
        x0, y0, x1, y1 = self.region[name]
        uu = (u % 1.0) * (x1 - x0) / self.width + x0 / self.width
        vv = (v % 1.0) * (y1 - y0) / self.height + y0 / self.height
        return uu, vv

    def texel_rect(self, name: str):
        """Atlas texel rectangle (x0, y0, x1, y1)."""
        return self.region[name]

    def mip_rects(self, name: str):
        """Per mip level: (x0, y0, w, h) in texels of that level."""
        x0, y0, x1, y1 = self.region[name]
        out = []
        for w, h, _ in self.levels:
            sx, sy = w / self.width, h / self.height
            out.append((x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy))
        return out

    def average_colour(self, name: str):
        arr = np.asarray(self.base_image.convert("RGB"), dtype=np.float32)
        x0, y0, x1, y1 = self.region[name]
        patch = arr[y0:y1, x0:x1].reshape(-1, 3)
        return tuple(int(v) for v in patch.mean(axis=0))

    def sample_nearest(self, name, u, v):
        """Single-texel lookup (tests, previews)."""
        arr = np.asarray(self.base_image.convert("RGB"))
        x0, y0, x1, y1 = self.region[name]
        uu = np.clip((np.asarray(u) % 1.0) * (x1 - x0 - 1), 0, x1 - x0 - 1).astype(int)
        vv = np.clip((np.asarray(v) % 1.0) * (y1 - y0 - 1), 0, y1 - y0 - 1).astype(int)
        return arr[y0 + vv, x0 + uu]


def build_atlas() -> tuple[TextureAtlas, dict[str, np.ndarray]]:
    """Generate every image with Pillow and return the atlas plus height maps."""
    grass, grass_h = _grass_images()
    stone, stone_h = _stone_images()
    wood = _wood_image()
    checker = _checker_image()
    water = _water_image()
    bark = _bark_image()
    skin = _skin_image()
    flag_start, flag_finish = _flag_images()
    textures = {
        "grass": grass, "stone": stone, "wood": wood, "checker": checker,
        "water": water, "bark": bark, "skin": skin,
        "flag_start": flag_start, "flag_finish": flag_finish,
    }
    emissive = {"water": 0.35, "flag_start": 0.55}
    atlas = TextureAtlas(textures, emissive)
    heights = {
        "grass": np.asarray(grass_h, dtype=F32) / 255.0,
        "stone": np.asarray(stone_h, dtype=F32) / 255.0,
    }
    return atlas, heights


def save_assets(atlas: TextureAtlas, directory: str = ASSET_DIR) -> list[str]:
    """Write the individual textures and the packed atlas as PNG evidence."""
    os.makedirs(directory, exist_ok=True)
    written = []
    rgba = np.asarray(atlas.base_image)
    for name, (x0, y0, x1, y1) in atlas.region.items():
        im = Image.fromarray(rgba[y0:y1, x0:x1].copy(), "RGBA")
        path = os.path.join(directory, f"{name}.png")
        im.save(path)
        written.append(path)
    path = os.path.join(directory, "atlas.png")
    atlas.base_image.save(path)
    written.append(path)
    return written


# ==========================================================================
# Materials
# ==========================================================================
# A material is one row of plain numbers understood by the rasterizer's
# shader.  ``tex`` selects the atlas slot (-1 = untextured), ``shade`` blends
# the texture with ``rgb`` (1 = material colour only, 0 = texture only).
# ``spec`` / ``shin`` are the Phong highlight (integer exponent, tiny highlight
# for flat garden geometry), ``emis`` is additive emission, ``uv`` scales the
# surface tile per world unit.
MATERIAL_LIST = [
    # name            tex   rgb                     tint  spec   shin  emis  uv
    ("grass",         "grass", (236, 250, 226),      0.28, 0.030,   8,  0.00,  1.00),
    ("path",          "grass", (232, 214, 150),      0.62, 0.030,   8,  0.00,  1.00),
    ("stone",         "stone", (250, 250, 252),      0.06, 0.060,  14,  0.00,  1.35),
    ("stone_dark",    "stone", (110, 116, 122),      0.55, 0.040,  10,  0.00,  1.35),
    ("wood",          "wood",  (255, 236, 214),      0.15, 0.090,  16,  0.00,  0.85),
    ("checker",       "checker", (255, 255, 255),    0.00, 0.060,  14,  0.04,  0.90),
    ("water",         "water", (228, 244, 255),      0.20, 0.280,  64,  0.12,  0.90),
    ("bark",          "bark",  (255, 240, 220),      0.15, 0.030,   6,  0.00,  0.80),
    ("skin",          "skin",  (70, 196, 92),        0.62, 0.340,  40,  0.02,  0.55),
    ("skin_dark",     "skin",  (40, 140, 54),        0.62, 0.300,  36,  0.00,  0.55),
    ("flag_start",    "flag_start", (255, 255, 255), 0.00, 0.080,  16,  0.22,  1.00),
    ("flag_finish",   "flag_finish", (255, 255, 255), 0.00, 0.080,  16,  0.08,  0.55),
    ("apple_red",     -1,      (222, 36, 42),        1.00, 0.650,  36,  0.05,  0.00),
    ("apple_gold",    -1,      (255, 196, 22),       1.00, 0.700,  42,  0.10,  0.00),
    ("leaf",          -1,      (58, 168, 60),        1.00, 0.120,  10,  0.00,  0.00),
    ("stem",          -1,      (104, 64, 28),        1.00, 0.040,   6,  0.00,  0.00),
    ("bird_body",     -1,      (24, 25, 36),         1.00, 0.220,  20,  0.00,  0.00),
    ("bird_wing",     -1,      (46, 48, 66),         1.00, 0.180,  16,  0.00,  0.00),
    ("beak",          -1,      (255, 168, 26),       1.00, 0.500,  28,  0.08,  0.00),
    ("eye_white",     -1,      (252, 252, 252),      1.00, 0.600,  48,  0.06,  0.00),
    ("eye_black",     -1,      (10, 10, 14),         1.00, 0.900,  90,  0.00,  0.00),
    ("pond_bed",      "water", (70, 120, 170),       0.60, 0.020,   8,  0.00,  1.20),
    ("gold",          -1,      (255, 198, 40),       1.00, 0.800,  56,  0.18,  0.00),
]
MATERIAL_INDEX = {row[0]: i for i, row in enumerate(MATERIAL_LIST)}


def material_table() -> np.ndarray:
    """Pack MATERIAL_LIST into an (M, 8) float32 array used by the shader."""
    rows = []
    for name, tex, rgb, shade, spec, shin, emis, uv in MATERIAL_LIST:
        slot = -1 if tex == -1 or tex not in SLOTS else SLOTS[tex]
        rows.append((slot, rgb[0], rgb[1], rgb[2], shade, spec, shin, emis, uv))
    arr = np.zeros((len(rows), 9), dtype=F32)
    arr[:, :] = np.array(rows, dtype=F32)
    return arr


def mat(name: str) -> int:
    return MATERIAL_INDEX[name]


__all__ = ["TextureAtlas", "build_atlas", "save_assets", "SLOTS", "ASSET_DIR", "SLOT",
           "MATERIAL_LIST", "MATERIAL_INDEX", "material_table", "mat"]

