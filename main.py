"""Worm's Garden Adventure 3D - entry point.

Run from the project folder:

    python main.py                # normal play
    python main.py --seed 7       # reproducible maze
    python main.py --shots out/   # render the evidence screenshots and exit

Controls are listed in README.md and on screen.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

if __package__ in (None, ""):                    # allow "python main.py"
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pygame

from worm_garden_3d import config
from worm_garden_3d.app import Game3D
from worm_garden_3d.textures import build_atlas


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Worm's Garden Adventure 3D")
    parser.add_argument("--seed", type=int, default=None, help="fixed maze seed")
    parser.add_argument("--width", type=int, default=1280, help="window width")
    parser.add_argument("--height", type=int, default=800, help="window height")
    parser.add_argument("--quality", choices=("fast", "balanced", "high", "native"),
                        default="balanced", help="internal render preset")
    parser.add_argument("--shots", metavar="DIR",
                        help="render the screenshot set into DIR and exit")
    parser.add_argument("--frames", type=int, default=0,
                        help="quit after N frames (used by the demo recorder)")
    parser.add_argument("--headless", action="store_true",
                        help="render without opening a window")
    parser.add_argument("--easy", action="store_true",
                        help="demo mode: birds patrol near their home cell "
                             "(the default keeps the 2D game's free roaming)")
    parser.add_argument("--numba", action="store_true",
                        help="use the optional Numba-compiled inner loop "
                             "(needs 'pip install numba'; the pure-NumPy "
                             "renderer remains the reference implementation)")
    args = parser.parse_args(argv)

    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    if args.easy:
        from worm_garden_3d import game as game_mod
        game_mod.BIRD_LEASH = 6

    atlas, heights = build_atlas()
    game = Game3D(atlas, heights, width=args.width, height=args.height,
                  quality=args.quality, seed=args.seed)
    if args.numba:
        game.renderer.settings.use_numba = True
        try:
            from worm_garden_3d.raster_numby import HAVE_NUMBA, NumbaRaster
            if HAVE_NUMBA:
                print("compiling the Numba kernel (first run takes a few seconds)...")
                NumbaRaster().warm_up()
                print("Numba fast path enabled")
            else:
                print("Numba is not installed; using the pure-NumPy renderer")
        except Exception as exc:                    # pragma: no cover
            print("Numba unavailable (%s); using the pure-NumPy renderer" % exc)

    if args.shots:
        from tools.screenshots import capture_all
        capture_all(game, args.shots)
        game.close()
        return 0

    return game.run(max_frames=args.frames)


if __name__ == "__main__":
    raise SystemExit(main())
