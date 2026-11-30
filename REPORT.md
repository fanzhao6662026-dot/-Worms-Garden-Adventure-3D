# Worm's Garden Adventure 3D — Technical Report

**Course:** Computer Graphics Programming (GEIAL31L-B2a)
**Project:** guided 2D → 3D conversion + two original extensions
**Author:** _[your name, Neptun code]_
**Python:** 3.14.7 · **NumPy** 2.4.1 · **Pillow** 12.3.0 · **pygame-ce** 2.5.8

---

## 1. Goal and summary of the original 2D game

The supplied `Start2Dto3D.py` is a top-down maze game in pure Pygame. A
procedural 23 × 15 maze is drawn from N/E/S/W wall flags; a segmented green worm
walks the corridors with WASD, jumps with a *screen-space* sine offset, collects
four apples (three worth 50 and one worth 100), avoids nine water holes and up to
eight birds that hop between connected cells, and advances a level when it
reaches the exit after collecting every apple. Sparks trail the worm and a mouse
click spawns a firework. The score persists across levels; **R** resets it.

The goal of this project is to rebuild exactly that game as a **real 3D scene**
rendered by a software rasteriser written in NumPy, keeping the rules while
replacing the presentation: solid meshes, a movable camera, perspective and
orthographic projection, a depth buffer, lighting and textures. Two original
features extend the baseline: a height-field lighting effect and a maze-aware
auto-navigation system.

![Elevated overview of the full maze](screenshots/03_perspective.png)

---

## 2. World coordinates and the 2D → 3D conversion

**Axes** (right-handed): **X = east**, **Y = up**, **Z = south**. The maze's
original row index becomes Z, never Y — that is the single most important
conversion rule, because in the 2D game increasing *y* moved *down the screen*.

**Scale.** One world unit = one cell = the original 50 px:

\[
\ell_{\text{world}} = \frac{\ell_{\text{px}}}{50}, \qquad
v_{\text{world}} = \frac{v_{\text{px}}}{50}
\]

| 2D value | 3D value |
| --- | --- |
| `CELL = 50 px` | `CELL = 1.0` unit |
| `WALL_THICKNESS = 8 px` | `0.16` |
| `BALL_RADIUS = 11 px` | `0.22` |
| `BALL_SPEED = 230 px/s` | `4.6` units/s |
| `ENEMY_SPEED = 75 px/s` | `1.5` units/s |
| `WATER_HOLE_RADIUS = 13 px` | `0.26` |
| wall height (new) | `0.72` |

**Cell centre.** A cell `(col, row)` maps to

\[
\mathbf{c}(col,row,h) = (col + 0.5,\; h,\; row + 0.5)
\]

so cell (2,1) is `(2.5, 0, 1.5)` — the handbook's worked example, asserted in
`tests/test_math.py`.

**Old screen positions.** `ORIGIN_X = 40`, `ORIGIN_Y = 95`:

\[
\mathbf{p}_{\text{world}} = \left(\frac{x_{\text{old}} - 40}{50},\; h,\;
\frac{y_{\text{old}} - 95}{50}\right)
\]

The original start is `(65, 470)` px → `(0.5, ·, 7.5)`, also asserted by a test.

**Maze reuse.** `generate_maze()` is ported line for line (depth-first
backtracking over a visited grid, opening the west wall of the start cell and the
east wall of the finish). Wall prisms follow the *same* generation rule as the 2D
`draw_maze` — north and west walls for every cell, plus east walls in the last
column and south walls in the last row — so the 3D openings match the 2D ones
exactly. Tests verify that the maze is fully connected and that every wall flag
is symmetric between neighbouring cells.

---

## 3. Meshes, matrices, camera and projections

### 3.1 Meshes

A `Mesh` stores `(N,3)` local vertices, `(T,3)` triangle indices and optional
per-vertex UVs. Winding is counter-clockwise seen from outside, so

\[
\mathbf{n} = \frac{(\mathbf{B}-\mathbf{A}) \times (\mathbf{C}-\mathbf{A})}
{\lVert(\mathbf{B}-\mathbf{A}) \times (\mathbf{C}-\mathbf{A})\rVert}
\]

points outward. Procedural meshes: unit cube (12 triangles, per-face UVs), box,
cylinder, sphere/ellipsoid (polar UVs), cone, disc, ring and a subdivided plane.
The ground is subdivided into a 2×2 grid of quads per world unit so that
near-plane clipping and mip selection stay local.

### 3.2 Transforms

Column vectors and homogeneous coordinates; a model matrix applies scale, then
rotation, then translation:

\[
\tilde{\mathbf{p}}_{\text{world}} = \mathbf{T}\,\mathbf{R}\,\mathbf{S}\,
\tilde{\mathbf{p}}_{\text{local}}, \qquad
\tilde{\mathbf{p}} = (x,y,z,1)^{\mathsf T}
\]

Directions use \(w = 0\), so translation never affects them. Normals under
non-uniform scale use the inverse transpose of the upper-left 3×3 block,

\[
\mathbf{n}_{\text{world}} = \mathrm{normalize}\left((\mathbf{M}_{3\times3})^{-\mathsf T}
\mathbf{n}_{\text{local}}\right)
\]

Both rules have explicit tests: a rotated cube must land on `(2,0,2)` for
`T(2,0,3)·R_y(90°)·(1,0,0)`, and a transformed normal must stay perpendicular to
a transformed surface direction under non-uniform scaling.

### 3.3 Camera basis

From `eye`, `target` and world-up:

\[
\mathbf{f} = \mathrm{normalize}(\mathbf{t}-\mathbf{e}),\quad
\mathbf{r} = \mathrm{normalize}(\mathbf{u}_0 \times \mathbf{f}),\quad
\mathbf{u} = \mathbf{f} \times \mathbf{r}
\]

Camera space has +X right, +Y up, +Z **in front** of the camera. The view matrix
has rows `r`, `u`, `f` and translation `−(r·e, u·e, f·e)`. When the camera looks
straight down, the up vector is replaced so the cross product cannot degenerate.

**Worked perspective example.** With `H = 480` and the focal length chosen as
`f = 500`, the camera-space point `(1, 2, 5)` projects to

\[
s_x = \frac{480?...}{} 
\]

*(numbers as used in the test:)*

\[
s_x = \frac{W}{2} + f\frac{x^c}{z^c} = 320 + 500\cdot\frac{1}{5} = 420,
\qquad
s_y = \frac{H}{2} - f\frac{y^c}{z^c} = 240 - 500\cdot\frac{2}{5} = 40
\]

`test_perspective_handbook_numbers` asserts exactly this. The focal length comes
from the vertical field of view:

\[
f = \frac{H/2}{\tan(\theta_y/2)}
\]

**Orthographic.** A constant scale `s` (pixels per world unit) replaces the
division, so depth no longer changes size but is still used for clipping and the
z-test:

\[
s_x = \frac{W}{2} + s\,x^c, \qquad s_y = \frac{H}{2} - s\,y^c
\]

Tests confirm that perspective shrinks distant objects while orthographic does
not, and that both modes render the same scene.

![Perspective](screenshots/03_perspective.png)
![Orthographic](screenshots/04_orthographic.png)

### 3.4 Clipping

Every triangle with a vertex at or behind `z = near` is clipped with
Sutherland–Hodgman against that one plane. The intersection parameter

\[
t = \frac{near - z_a}{z_b - z_a}
\]

is used for **positions, UVs and world coordinates together**, so clipped edges
do not show texture seams. A triangle with one vertex behind yields two output
triangles — the handbook's own check:

```python
tri = [[-0.4, 0.0, 0.05], [0.4, 0.0, 0.5], [0, 0.6, 0.5]]
assert len(clip_triangle_near(tri, near=0.1)) == 2
```

This assertion is in the test suite, together with cases for fully visible,
fully hidden and straddling triangles.

An important ordering detail: **clipping happens before the final facing test.**
A triangle that straddles the near plane has a centroid whose facing test is
meaningless; the renderer therefore clips first and re-tests the resulting
fragments. (During development the opposite order silently discarded legitimate
geometry.)

---

## 4. Rasterisation, depth and visibility

### 4.1 Coverage

For each triangle the renderer projects the vertices and builds the three edge
functions

\[
e(\mathbf{A},\mathbf{B},\mathbf{p}) = (p_x-A_x)(B_y-A_y) - (p_y-A_y)(B_x-A_x)
\]

evaluated with one X ramp and one Y ramp (1-D instead of a full 2-D grid, to keep
temporary arrays small). Because the three edge values of a triangle sum to
\(-\text{area}\), a pixel is inside when all three carry the sign of \(-\text{area}\).

### 4.2 Depth

The depth buffer stores the **perspective-correct camera depth** \(z\), obtained
as the reciprocal of the barycentrically interpolated reciprocal depth:

\[
\frac{1}{z} = \alpha\frac{1}{z_A} + \beta\frac{1}{z_B} + \gamma\frac{1}{z_C},
\qquad z = \left(\frac{1}{z}\right)^{-1}
\]

A pixel is written only if its \(z\) is smaller than the value already stored.
(Storing the interpolated \(1/z\) and comparing it against a projected \(z\) was
one of the bugs found during development; the units must agree.) Tests assert
that occlusion is independent of draw order.

### 4.3 Grouped rasterisation

One NumPy call per triangle costs roughly half a millisecond regardless of the
pixel count, which dominates at sixteen thousand triangles per frame. Triangles
whose screen rectangles have the **same size** are therefore evaluated together
on a `(G, h, w)` grid, each triangle contributing its own rectangle origin.
Groups are formed only from identical rectangles so that every pixel can be
attributed to exactly one triangle unambiguously; inside a group only the nearest
covering triangle may shade a pixel.

The effect is large and measured: the full maze dropped from ≈8–13 s to
≈1.7–6.2 s per frame (see §7).

![Correct occlusion](screenshots/05_occlusion.png)

---

## 5. Lighting, textures, image processing and animation

### 5.1 Shading model

Ambient + wrapped directional diffuse + Blinn-Phong highlight:

\[
I = k_a\left(\text{sky}\cdot\frac{n_y+1}{2} + \text{ground}\cdot\frac{1-n_y}{2}\right)
+ k_d\;\underbrace{\left[(1-m)\max(0, \mathbf{n}\cdot\mathbf{L})
+ m\;\mathrm{clamp}\!\left(\tfrac{\mathbf{n}\cdot\mathbf{L}+w}{1+w},0,1\right)\right]}_{\text{wrapped diffuse}}
\]

The wrap term (\(w = 0.65\), \(m = 0.70\)) exists because a hard
\(\max(0,n\cdot L)\) leaves vertical walls facing away from the sun almost black,
which made the maze read as a field of dark spikes. Wrap-around diffuse is the
standard cheap stand-in for bounced light.

Highlights use the Blinn half-vector \(\mathbf{h} = \mathrm{normalize}(\mathbf{L}+\mathbf{V})\)
with per-material exponents (stone 14, apple 36, eye 90).

### 5.2 Textures with Pillow

All textures are generated at start-up with `Image`, `ImageDraw`,
`ImageFilter` and `ImageMath` — no files are loaded:

| Surface | Technique |
| --- | --- |
| grass | random mottling + 2,200 blade lines + unsharp mask; `ImageMath` luminance stretch for the height map |
| stone | ashlar blocks, mortar joints, speckle noise, bevel highlight/shadow |
| wood | sine-perturbed grain lines + knots |
| water | overlapping ellipses + caustic arcs |
| checker, bark, skin, flags | procedural patterns |

Each surface becomes a **padded, mipmapped** image stored as three **planar**
float32 arrays. Planar storage matters: gathering one channel costs about a
quarter of gathering an interleaved RGB triple, and bilinear sampling needs four
gathers per channel.

**Sampling.** UVs are wrapped, a mip level is chosen from the footprint

\[
\text{level} = \left\lfloor \log_2\left(\frac{\Delta u\cdot s}{\text{span}}\cdot\text{size}\right)\right\rfloor
\]

and the colour is interpolated bilinearly inside that level. Pressing **T**
switches to nearest-neighbour for a visible comparison.

### 5.3 Animations

* worm body follows a head-position trail (each segment sits on an older point),
  with vertical squash while grounded and stretch in the air;
* apples bob with \(0.035\sin(3t+x)\) and spin;
* birds flap with a sine on the wing rotation and turn toward their target cell;
* water surfaces ripple;
* flags wave by displacing their own vertices in time.

---

## 6. Gameplay adaptation

| Rule | 2D | 3D |
| --- | --- | --- |
| Movement | circle vs wall rects, per-axis | identical maths on X/Z; Y is height |
| Jump | screen-space `sin` offset, water disabled while jumping | real gravity: `v₀ = 2.4`, `g = 10`, apex `v₀²/2g = 0.288`, flight `2v₀/g = 0.48 s`, 0.65 s cooldown |
| Water | collision if `dist < r_ball + r_hole`, skipped while jumping | hurts only when the worm's **feet** are below `0.26`; a jump clears it |
| Birds | distance only | 3-D test: X/Z radius plus a height band `[0.16, 0.80]`, so a jump can carry the worm over a bird |
| Apples | distance | 3-D sphere test, so an apple can be caught in mid-air |
| Exit | advance only with 4 apples | same; reaching it early **sends the worm back to the start** (the original `reset_ball` behaviour) |
| Score | 50/50/50/100, persists | identical |
| Restart (**R**) | score and level reset | identical |

All of these are covered by `tests/test_game.py`, including a jump-apex test that
checks the analytic values above within tolerance.

---

## 7. Testing and measured performance

### 7.1 Automated tests

```
python -m unittest discover -s tests -v      →  71 tests, OK
```

| File | Tests | What is checked |
| --- | --- | --- |
| `test_math.py` | 18 | vector/normalise, T·R·S order, direction vs position, normal matrix, cell centre, screen→world, camera basis orthonormality, handbook perspective numbers, perspective vs ortho, behind-camera rejection, four clipping cases |
| `test_game.py` | 22 | maze dimensions/connectivity/wall symmetry, no blocked cell centres, circle-vs-box, wall blocking, diagonal normalisation, jump apex and flight time, cooldown, water and bird height rules, 4 apples with source values, 9 holes, placement exclusions, bird count per level, scoring, exit lock, level advance, score persistence, birds stay in corridors |
| `test_renderer.py` | 16 | nearer cube hides farther, draw-order independence, behind-camera, straddling triangle, both projections, ortho size independence, solid coverage, depth writes, empty scene, atlas layout, mip chain, planar consistency, wrap padding, mip detail, `buffer_size(1280,800,700) == (1120,700)`, aspect preservation |
| `test_extensions.py` | 15 | height maps normalised, flat gradient zero, ramp gradient sign, perturbation centred on 1 and clamped, light rotation changes the pattern, BFS reaches every cell, distance consistency, shortest connected path, route visits all apples, auto-pilot targets the exit, unit directions |

Three real bugs were found by these tests and fixed: the player reset mutated the
level's start vector, the exit did not send the worm back when apples were
missing, and a triangle straddling the near plane was culled before clipping.

### 7.2 Measured performance

Fixed seed (1234), fixed camera and scene, full 23×15 maze, 16,342 triangles
(`tools/benchmark.py`):

| Mode | Framebuffer | Triangles | Median render | Theoretical FPS |
| --- | --- | --- | --- | --- |
| FAST | 392 × 245 | 16,342 | 1,692 ms | 0.59 |
| BALANCED | 672 × 420 | 16,342 | 3,220 ms | 0.31 |
| HIGH | 896 × 560 | 16,342 | 4,560 ms | 0.22 |
| NATIVE | 1120 × 700 | 16,342 | 6,229 ms | 0.16 |

**Honest reading of these numbers.** At roughly 0.2–0.6 fps this is not
interactive on the development laptop. The renderer is correct and the whole
pipeline is visible, but pure-Python NumPy cannot rasterise sixteen thousand
triangles with per-pixel shading in real time on this machine. The cost is
**per triangle, not per pixel** (FAST and NATIVE differ only ~3.7× while the pixel
count differs 8×), which is the signature of Python-level overhead rather than
fill rate.

The optimisations that were *measured* and kept:

1. vectorised culling/clipping for whole batches,
2. grouped rasterisation by identical screen rectangles (≈5× faster than one call
   per triangle),
3. planar texture storage (≈2.4× faster than interleaved for bilinear sampling),
4. a per-frame arena allocator (repeated allocation measurably degrades frame
   times on this machine),
5. flat fancy-index writes into the framebuffer.

What would fix it properly (out of scope for Part A, which forbids a GPU
renderer): a Numba/Cython inner loop, or the same maths on a GPU with a
separately runnable software version retained.

---

## 8. Two original extensions

### 8.1 FX1 — height-field per-pixel lighting (graphics)

**Question.** Geometry is deliberately low-poly (one quad per metre). How much
surface detail can be recovered from a *height map* alone?

**Method.** Pillow derives a height map \(H(u,v)\) from each texture's luminance.
Starting from the bump-mapping identity, the perturbed normal is

\[
\mathbf{N}_p = \mathrm{normalize}\left(\mathbf{N} -
\nabla_{uv}H' \cdot \mathbf{N}\right),
\qquad H' = \frac{H}{s\,h_p}
\]

which for a grid triangle (normal \((0,1,0)\)) makes the change in
\(\mathbf{n}\cdot\mathbf{L}\) collapse to a scalar multiplier:

\[
\Delta(\mathbf{n}\cdot\mathbf{L}) = \frac{\partial H}{\partial u}L_z
- \frac{\partial H}{\partial v}L_x
\]

The shading pass therefore multiplies its light term by

\[
\mathrm{clip}\left(1 + \frac{\partial H}{\partial u}L_z
- \frac{\partial H}{\partial v}L_x,\; 0.55,\; 1.7\right)
\]

using two central-difference gradients already available per pixel.

**Result.** Grass reads as separate blades and stone gains relief without a
single extra triangle. The perturbation averages to 1.0, so overall brightness is
unchanged — asserted by a test.

![FX1 off](screenshots/07_fx1_before.png)
![FX1 on](screenshots/08_fx1_after.png)

**Limitation.** The effect is a shading illusion: silhouettes and shadows are
unchanged, and at grazing angles the flat silhouette of the height map becomes
visible. Strength had to be tuned by hand (≈8); too high a value produces
highlights brighter than the surface can plausibly be.

### 8.2 FX2 — maze-aware auto-navigation (gameplay)

**Question.** The maze is data, not pixels. Can the game plan paths from it?

**Method.** The wall flags form a graph (one node per cell, one edge per open
wall). Breadth-first search gives exact distances because every corridor costs the
same. Three features are built on it:

1. **Route planning** — remaining apples are ordered nearest-first by BFS distance
   (`plan_apple_route`), giving a full tour; with at most four targets the greedy
   order is optimal or near-optimal.
2. **Auto-pilot (L)** — steers the worm along corridor centre lines using the
   planned route and replans after each apple.
3. **Fog of war (M)** — the minimap draws only cells the worm has visited or stood
   next to.

**Result.** The auto-pilot completes the level without player input, which also
demonstrates that movement is driven by maze data and collision geometry rather
than screen coordinates. Its route length is measured at plan time.

![FX2 minimap](screenshots/09_fx2_minimap.png)

**Limitation.** The greedy tour is not guaranteed optimal (it is within a small
constant factor); an exact order would need a travelling-salesman search, which is
overkill for four targets.

---

## 9. Code clarity and limitations

* Every module has a single responsibility (`raster.py` contains *only* the
  pipeline; `game.py` contains *only* rules; `scene.py` translates between them).
* Numerical constants live in `config.py` with the pixel value they came from.
* The report's equations are reproduced as comments next to the code that
  implements them.

**Known limitations**

1. **Performance** (§7.2) — correct but not real-time in pure Python.
2. **Flat shading only** — one normal per triangle; smooth vertex normals would
   need Gouraud/Phong interpolation per pixel.
3. **The camera is not fully collision-aware in the side/follow presets** — it is
   pulled out of walls, but in very tight corners it can still clip the top of a
   wall.
4. **No shadow map for dynamic objects** — cast shadows are computed once per
   level for the static geometry along the light direction.
5. **No sound** — out of scope.

---

## 10. Individual contributions

This is a **single-student** project. Everything — design, maths, code, tests,
screenshots and this report — was produced by the author. Assistance used is
declared in `statement/EXTERNAL_ASSETS.md`.
