"""Export the Pillow-generated textures to ``assets/`` as PNG evidence.

The game generates every texture at start-up, so it needs no image files at run
time.  This tool writes the same images to disk so the repository can show what
the procedural materials actually look like (handbook §17.1 asks for the texture
assets to be included).

    python tools/export_assets.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worm_garden_3d.textures import ASSET_DIR, build_atlas, save_assets


def export_height_maps(heights: dict, directory: str) -> list:
    os.makedirs(directory, exist_ok=True)
    written = []
    for name, hm in heights.items():
        arr = np.clip(hm * 255.0, 0, 255).astype(np.uint8)
        path = os.path.join(directory, f"{name}_height.png")
        Image.fromarray(arr, "L").save(path)
        written.append(path)
    return written


def main() -> int:
    atlas, heights = build_atlas()
    written = save_assets(atlas, ASSET_DIR)
    written += export_height_maps(heights, ASSET_DIR)
    # a neighbour-preserving contact sheet for the README
    names = list(atlas.region.keys())
    cell = 128
    sheet = Image.new("RGB", (cell * len(names), cell), (24, 28, 30))
    rgba = np.asarray(atlas.base_image)
    for i, name in enumerate(names):
        x0, y0, x1, y1 = atlas.region[name]
        tile = Image.fromarray(rgba[y0:y1, x0:x1, :3].copy(), "RGB")
        sheet.paste(tile.resize((cell, cell), Image.LANCZOS), (i * cell, 0))
    path = os.path.join(ASSET_DIR, "contact_sheet.png")
    sheet.save(path)
    written.append(path)

    print(f"wrote {len(written)} files to {ASSET_DIR}")
    for w in written:
        print("  ", os.path.basename(w))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
