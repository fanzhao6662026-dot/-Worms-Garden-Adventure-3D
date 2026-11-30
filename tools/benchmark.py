"""Measured performance comparison across render resolutions (handbook 14.7).

Fix the maze seed, camera and scene; render the same frame at several internal
framebuffer sizes and record triangles, render milliseconds and derived FPS.
Both rasterisation back-ends are measured when Numba is installed.

    python tools/benchmark.py              # prints a table, writes benchmark.json
    python tools/benchmark.py --frames 3   # more samples (slower, more stable)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from worm_garden_3d.camera import Camera
from worm_garden_3d.game import Game
from worm_garden_3d.raster import Renderer
from worm_garden_3d.scene import StaticScene, build_frame
from worm_garden_3d.textures import build_atlas

PRESETS = [("FAST", 392, 245), ("BALANCED", 672, 420),
           ("HIGH", 896, 560), ("NATIVE", 1120, 700)]
SEED = 1234
LIGHT = ([-0.30, 0.90, -0.32], 0.46, 0.70, 0.65, 0.70, 0.009)


def build_scene():
    atlas, heights = build_atlas()
    game = Game(seed=SEED)
    static = StaticScene(game.level)
    cam = Camera(eye=np.array([11.5, 12.0, 20.0]),
                 target=np.array([11.5, 0.0, 7.5]), fov_y=56)
    return atlas, heights, game, static, cam


def bench_backend(use_numba: bool, frames: int = 2):
    atlas, heights, game, static, cam = build_scene()
    rows = []
    for name, w, h in PRESETS:
        r = Renderer(atlas, heights)
        r.resize(w, h)
        st = r.settings
        st.light_dir = np.array(LIGHT[0])
        st.ambient = LIGHT[1]
        st.diffuse = LIGHT[2]
        st.fill_wrap = LIGHT[3]
        st.fill_mix = LIGHT[4]
        st.fog_density = LIGHT[5]
        st.bump = False
        st.use_numba = use_numba
        dyn = build_frame(game, 0.0)
        batches = static.batches + dyn
        if use_numba:                      # compile once, outside the timing
            try:
                r.clear()
                r.render(cam, batches)
            except Exception:
                return []
        times, stats = [], {}
        for i in range(frames + 2):
            r.clear()
            t0 = time.perf_counter()
            stats = r.render(cam, batches)
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= 2:
                times.append(dt)
        med = statistics.median(times)
        rows.append({
            "backend": "numba" if use_numba else "numpy",
            "mode": name, "width": w, "height": h, "pixels": w * h,
            "triangles": stats["tri_total"],
            "triangles_rasterised": stats["tris_rasterized"],
            "render_ms_median": round(med, 1),
            "render_ms_min": round(min(times), 1),
            "theoretical_fps": round(1000.0 / med, 2),
        })
        print("%-7s %-9s %4dx%-4d tris=%6d median=%7.1f ms (%5.2f fps)"
              % (rows[-1]["backend"], name, w, h, stats["tri_total"], med,
                 1000.0 / med), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__),
                                                  "benchmark.json"))
    args = ap.parse_args(argv)

    rows = bench_backend(False, args.frames)
    numba_rows = []
    try:
        from worm_garden_3d import raster_numby as nb
        if nb.HAVE_NUMBA:
            numba_rows = bench_backend(True, args.frames)
    except Exception as exc:
        print("numba backend skipped:", exc)

    payload = {"seed": SEED, "python": sys.version.split()[0],
               "numpy": np.__version__, "rows": rows + numba_rows}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("written:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
