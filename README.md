# Worm's Garden Adventure 3D

A guided **2D → 3D** conversion of the course's supplied 2D game (`start2d3d/Start2Dto3D_original_source.txt`) for
**Computer Graphics Programming (GEIAL31L-B2a)**.

Everything is my own code: **Python + NumPy + Pillow + Pygame**. There is no game
engine and no 3D library — every vertex transform, projection, clip, raster step,
depth test and shading equation lives in this repository and can be read line by
line.

![Elevated overview](screenshots/03_perspective.png)

---

## 1. Quick start

### 1.1 Requirements

| Item | Version tested here |
| --- | --- |
| Python | **3.14.7** (works on 3.10+) |
| NumPy | 2.4.1 (works on 2.x) |
| Pillow | 12.3.0 |
| pygame-ce | 2.5.8 (`pygame` also works) |
| OS | Windows 10/11 (also runs on Linux/macOS) |

### 1.2 Install

```bash
# Windows PowerShell / cmd, or any shell
python -m pip install --upgrade pip
python -m pip install numpy pillow pygame-ce
```

If `pygame-ce` is unavailable in your environment, `pip install pygame` also works
(the code imports `pygame` only).

### 1.3 Run

Open the project folder in VS Code and run `main.py`, or from a terminal:

```bash
python main.py
```

Useful options:

```bash
python main.py --seed 7                 # reproducible maze
python main.py --width 1600 --height 900
python main.py --quality fast           # low internal resolution (slow machines)
python main.py --headless --frames 10   # no window (CI / smoke test)
python main.py --shots screenshots      # regenerate the screenshot set
python main.py --numba                  # optional compiled inner loop (see below)
python main.py --easy                   # demo mode: birds stay near home
```

### 1.3b `--easy` demo mode

The 2D original lets every bird roam the whole maze, and a bird that bumps into
the worm sends it back to the start. I kept that rule **unchanged by default**
(so the conversion is faithful), but it makes a screen recording frustrating.
`--easy` limits each bird to six corridor steps around its home cell:

```bash
python main.py --easy --numba     # smooth demonstration
```

Nothing else changes; the default run behaves exactly like the 2D game.

### 1.4 Optional acceleration with Numba

The default renderer is the **pure-NumPy reference implementation** described in
the report; it is the one the test suite exercises. The handbook (§2) allows
Numba JIT compilation as an *optional* CPU optimisation, so a compiled inner loop
is also provided for the per-pixel work only (barycentrics, depth test, texture
fetch, shading). The outer pipeline — culling, clipping, projection, group
formation — stays in NumPy either way.

```bash
python -m pip install numba     # optional
python main.py --numba
```

The first run spends a few seconds compiling. Measured on the development
laptop, full maze, 672×420:

| Backend | Render time | Coverage |
| --- | --- | --- |
| Pure NumPy (default) | ~730 ms | 226,284 px |
| Numba (`--numba`) | ~291 ms | 226,284 px (identical) |

So the compiled path is about **2.5× faster with exactly the same coverage**.
`tests/test_numba_path.py` proves the two back-ends agree and that the NumPy
path still works when the flag is off. If Numba is not installed the flag is
ignored and the NumPy renderer is used.

> **Performance note.** This is a *software* renderer written in NumPy: the cost
> is per triangle, not per GPU shader invocation. On the development laptop
> (no dedicated GPU, pure Python) one frame of the full 23×15 maze takes roughly
> 2–3 s, i.e. about **0.3 fps** at 672×420. Start with `--quality fast` and small
> windows. Measured numbers are in `tools/benchmark.json` and in the report.
> The interesting result of this project is that the whole pipeline is correct
> and readable, not that it is fast.

---

## 2. Controls

| Key | Action |
| --- | --- |
| `W A S D` / arrow keys | Move the worm on the ground plane (X/Z) |
| `Space` | Jump (real vertical motion with gravity) |
| `P` | Toggle **perspective / orthographic** projection |
| `C` | Cycle camera preset (elevated → side → follow → top) |
| `1` `2` `3` `4` | Jump to a specific camera preset |
| `Q` / `E` | Orbit the camera around its target |
| `+` / `-` (or mouse wheel) | Zoom in / out (clamped) |
| `T` | Toggle **bilinear+mipmap** / nearest-neighbour texture sampling |
| `F` | Cycle fog: off → light → heavy |
| `B` | Toggle **FX1** (height-field per-pixel lighting) |
| `M` | Toggle the **FX2** minimap |
| `L` | Toggle the **FX2** auto-pilot (BFS route through all apples) |
| `H` | Toggle the debug information panel |
| `F1` | Wireframe overlay (projected triangle edges) |
| `F2` | Face-normal visualisation |
| `F3` | Depth-buffer visualisation |
| `F5` | Cycle render resolution (FAST → BALANCED → HIGH → NATIVE) |
| `F12` | Save a screenshot to `screenshots/` |
| Left click | Launch a 3D firework at the clicked ground point |
| `R` | Restart (score **and** level reset, as in the 2D game) |
| `Esc` | Quit |

---

## 3. What was carried over from the 2D game

| 2D feature | 3D implementation |
| --- | --- |
| `generate_maze()` — depth-first backtracking, N/E/S/W flags | `maze.py` — ported unchanged; **tested** for connectivity and symmetric walls |
| `get_wall_rectangles()` / `circle_hits_wall()` / `move_player()` | `physics.py` — circle-vs-AABB on X/Z, one axis at a time so the worm slides |
| 9 water hazards, never on start/finish | `game.py` — same rule, now a **height-aware** hazard |
| 4 apples (three × 50, one × 100) | `game.py` — same values and placement rules |
| Birds per level `min(2 + level, 8)`, corridor navigation | `game.py` — same count and the same `get_available_neighbors` routing |
| Exit advances only when all 4 apples are collected | `game.py` — reaching it early sends the worm back to the start (original rule) |
| Score persists across levels, `R` resets everything | `game.py` |
| Sparks while moving, fireworks on click | `particles.py` — both are true **3D** particles now |

Scale conversion (handbook §4.1): one world unit = one maze cell = 50 px, so
radius `11 px → 0.22`, speed `230 px/s → 4.6 units/s`, wall `8 px → 0.16`.
Y is height, the old screen-Y became world Z.

---

## 4. Project layout

```
main.py                     entry point (argparse, shots mode)
worm_garden_3d/
    config.py               constants + the 2D->3D scale table
    transforms.py           4x4 matrices, normal matrix, camera-facing frames
    geometry.py             Mesh, cube, box, cylinder, sphere, cone, disc, plane
    camera.py               view matrix, projection, near-plane clipping
    raster.py               the software rasteriser (cull, clip, project, z-test, shade)
    textures.py             Pillow-generated textures + atlas + material table
    maze.py                 maze generation (2D port) and 3D helpers
    physics.py              player, collisions, jumping, hazard rules
    game.py                 level generation, scoring, timer, rules
    scene.py                game state -> triangle batches
    particles.py            3D sparks and fireworks
    camera_rig.py           camera presets, orbit, zoom, smoothing
    hud.py                  HUD, minimap, debug panel (Pygame, screen space)
    ext_bump.py             FX1: height-field per-pixel lighting
    ext_pathfind.py         FX2: BFS routing, auto-pilot, fog of war
    app.py                  window, input, main loop
tests/                      unittest suite (71 tests)
tools/benchmark.py          measured performance comparison
tools/screenshots.py        evidence screenshot generator
assets/                     Pillow-generated textures exported as PNG
screenshots/                submission screenshots (labelled)
assets/                     Pillow-generated textures exported as PNG
statement/                  external code / asset statement
report/                     technical report: .docx and .pdf (10 pages)
docs/DEMO_SCRIPT.md         demonstration script for the recording
REPORT.md                   technical report source (Markdown)
```

---

## 5. How it renders

1. **Model → world** with a 4×4 matrix `T · R · S`.
2. **World → camera** with the view matrix built from `eye`, `target`, world-up.
3. **Back-face culling**: a triangle is front-facing when its geometric normal
   points back toward the camera. (Using the plain centroid instead is only
   correct when the eye sits at the origin — a bug I hit and fixed.)
4. **Near-plane clipping** *before* the final facing test, so a triangle that
   straddles the plane is cut, not dropped or exploded.
5. **Projection**: perspective `sx = W/2 + f·x/z`, orthographic `sx = W/2 + s·x`.
6. **Rasterisation**: barycentrics on a per-group rectangle grid, z-buffer with
   perspective-correct depth, then shade.

Shading = hemispherical ambient + wrapped directional diffuse + Blinn-Phong
highlight + mipmapped texture + emission + exp distance fog.

---

## 6. The two original extensions

### FX1 — height-field per-pixel lighting (graphics)

Pillow generates a luminance-derived height map for the grass and stone textures.
With a tilted light, the height gradient becomes a per-pixel brightness change:

```
multiplier = clip(1 + (dH/du)·Lz − (dH/dv)·Lx, 0.55, 1.7)
```

This is the classic bump-mapping cross-product identity reduced to the two
gradients a height map can supply, evaluated inside the existing shading pass so
it costs no extra geometry. Toggle with **B**; before/after screenshots are
`07_fx1_before.png` / `08_fx1_after.png`.

### FX2 — maze-aware auto-navigation (gameplay)

The maze topology is turned into an explicit graph and used for BFS:

* **route planning** orders the remaining apples into a nearest-first tour,
* **auto-pilot** (`L`) steers the worm along the planned route, proving that the
  maze data — not screen pixels — drives movement,
* **fog of war** on the minimap shows exactly how much maze has been uncovered.

Toggle with **M** / **L**; compare `09_fx2_before.png` (plain 3D view) with `09_fx2_after.png` (minimap with fog of war).

**Honest scope of the auto-pilot.** It demonstrates the *routing* (the same
neighbour table that moves the birds), not combat: it jumps water hazards and
backs away from birds, but a bird that closes in still knocks it back to the
start, so a full level may take several attempts. The route itself is verified
by `tests/test_extensions.py` (it visits every remaining apple, never runs
through water, and never splits the maze).

---

## 7. Tests and evidence

```bash
python -m unittest discover -s tests -v     # 71 tests
python tools/benchmark.py                   # writes tools/benchmark.json
python main.py --shots screenshots          # regenerates the screenshot set
python tools/export_assets.py               # writes the texture PNGs to assets/
python tools/build_report.py                # writes report/*.docx
python tools/to_pdf.py                      # converts to PDF (needs MS Word)
```

**84 tests.** Test groups: `test_math.py` (vectors, matrices, camera,
projection, clipping), `test_game.py` (maze port, collision, jump, game rules),
`test_renderer.py` (occlusion, projections, coverage, depth, textures, resize),
`test_extensions.py` (FX1, FX2 and auto-pilot robustness regressions),
`test_numba_path.py` (the optional backend matches the reference).

---

## 8. Technical report

The report is submitted in both formats:

* [`report/Worms_Garden_3D_Report.docx`](report/Worms_Garden_3D_Report.docx)
* [`report/Worms_Garden_3D_Report.pdf`](report/Worms_Garden_3D_Report.pdf)

It is **10 pages** (within the handbook's 6-10 page requirement), contains
9 figures and 9 tables, and follows the suggested structure of handbook §17.2.
`REPORT.md` holds the same content as plain Markdown for review on GitHub.

## 9. External code and assets

See [`statement/EXTERNAL_ASSETS.md`](statement/EXTERNAL_ASSETS.md).
Short version: **no** third-party code or image assets are included. All
textures are generated procedurally with Pillow at start-up.
# Worms Garden Adventure 3D

A 3D garden maze adventure game project.

## 🎬 Game Demo Video
[(https://github.com/fanzhao6662026-dot/-Worms-Garden-Adventure-3D/releases/download/v1.0/Worm.s.Garden.Adventure.3D.-.GEIAL31L-B2a.2026-12-01.05-30-58.mp4)]

## 📁 Project Structure
- `assets/`: Game assets (textures, images, etc.)
- `report/`: Project report and documentation
- `worm_garden_3d/`: Main game source code
- `tests/`: Test scripts and files
