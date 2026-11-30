# Demonstration script (2–4 minutes)

The handbook (§17.3) asks for a screen recording that walks through the pipeline.
Record with any screen recorder (Windows: `Win + G`; OBS; ShareX). Keep the window
at 1280×800 and start with `--quality fast` so the recording stays responsive.

```bash
python main.py --seed 42 --quality fast --numba --easy
```

`--numba` makes the frame rate usable for recording and `--easy` keeps birds
near their home cell so one recording can actually show a complete level. Record
a second, shorter clip **without** `--easy` if you want to show the faithful
default behaviour.

| Time | Say / do | What the viewer should notice | Why it happens |
| --- | --- | --- | --- |
| 0:00 | Start on the elevated overview of the full maze | Whole 23×15 maze in perspective | Model → world → camera → projection, one pass per frame in NumPy |
| 0:10 | Press **P** | Projection label changes to ORTHOGRAPHIC; walls of different depth keep the same size | Orthographic drops the division by depth; perspective keeps it |
| 0:18 | Press **P** again, then **Q**/**E** to orbit | The same world is seen from a new angle; nothing about the maze data changes | The camera basis is rebuilt from eye/target; game state is independent of the view |
| 0:28 | Press **1** (elevated), **3** (follow), **4** (top) | Three distinct camera presets | `CameraRig` presets change eye and target only |
| 0:40 | Walk with **W A S D** down a corridor | The worm turns and slides along walls | Circle-vs-AABB on X/Z, resolved one axis at a time |
| 0:55 | Press **Space** next to the worm | A real arc: it rises and falls | Gravity integration, apex `v₀²/2g = 0.288` |
| 1:05 | Jump over a water hole | No reset — the worm is airborne | Water only hurts when the feet are below 0.26 |
| 1:15 | Collect the last apple | APPLES counter reaches 4/4 and the exit unlocks | Apple collection is a 3-D distance test; the exit rule needs all four |
| 1:25 | Walk to the checkered flag | LEVEL increments, a new maze is generated | `check_finish()` → `next_level()` |
| 1:35 | Press **L** | The worm drives itself through the maze collecting apples | **FX2**: BFS route planning over the maze graph |
| 1:45 | Press **M** | Minimap appears with unexplored cells dark | **FX2**: fog of war from visited cells |
| 1:52 | Press **B** twice | Ground and stone gain fine relief, then return to flat | **FX1**: height-field per-pixel lighting |
| 2:00 | Press **T** | Texture sampling switches between filtered and blocky | mipmapped bilinear vs nearest |
| 2:08 | Press **F** twice | Fog thickens, distant walls fade to the sky colour | exp distance fog |
| 2:15 | Click on the ground | A 3-D firework bursts behind/in front of walls correctly | Particles are projected and depth-tested against the z-buffer |
| 2:25 | Press **F1** | Wireframe of every projected triangle | Debug overlay of the same geometry |
| 2:32 | Press **F3** | Depth buffer visualisation: near surfaces bright | The z-buffer stores camera depth per pixel |
| 2:40 | Press **F2** | Face normals as colours | Lighting uses those normals |
| 2:48 | Press **H**, then **F5** | Debug panel shows resolution and ms; resolution changes | The framebuffer is regenerated at the new size |
| 2:56 | Resize the window by dragging | Geometry keeps its proportions (not stretched) | Framebuffer is recomputed from the window aspect ratio |
| 3:05 | Close with **Esc** | | |

**Points to have ready if asked:**

1. *Why is it slow?* — One NumPy call per triangle group costs ~0.35 ms regardless
   of pixel count, so the cost scales with triangle count, not resolution; the
   benchmark shows FAST and NATIVE differing only 3.7× while pixels differ 8×.
2. *Why does the wall top look flat?* — Flat shading: one normal per triangle, so
   each cube face is a single shade.
3. *What does FX1 actually calculate?* — The height gradient times the light's
   horizontal components: `1 + dH/du·Lz − dH/dv·Lx`.
4. *What does FX2 plan with?* — BFS on the connectivity graph built from the same
   wall flags the collision system uses, so the route can never disagree with the
   walls.
