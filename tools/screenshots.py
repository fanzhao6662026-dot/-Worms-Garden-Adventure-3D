"""Generate the evidence screenshot set required by the handbook (section 16.3).

Writes labelled PNGs into the requested folder:

    python main.py --shots screenshots

Covers: wireframe cube + small maze, perspective vs orthographic, correct
occlusion, textured+lit scene, gameplay with worm/apples/bird/water, FX1
before/after, FX2 minimap/path, resolution comparison and a resize test.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pygame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worm_garden_3d import geometry as G
from worm_garden_3d import transforms as T
from worm_garden_3d.camera import Camera
from worm_garden_3d.raster import MATERIAL_INDEX as M, make_batch, mesh_to_batch
from worm_garden_3d.scene import StaticScene, build_frame


def _save(surface, folder, name):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    pygame.image.save(surface, path)
    print("  ", name)
    return path


def _render_scene(app, cam, extra=(), set_bump=None):
    """Render one frame at ``cam``.  ``app`` is the Game3D application object."""
    model = getattr(app, "game", app)
    r = app.renderer
    if set_bump is not None:
        r.settings.bump = set_bump
    r.prepass = "color"
    r.clear()
    dyn = build_frame(model, getattr(app, "t", 0.0))
    stats = r.render(cam, list(app.static.batches) + list(extra) + dyn)
    return stats


# --------------------------------------------------------------------------
def shot_wireframe_cube(folder):
    atlas = build_atlas_cached()
    r = make_renderer(atlas, 520, 340)
    cam = Camera(eye=np.array([2.6, 2.0, 3.2]), target=np.array([0, 0.4, 0]), fov_y=55)
    cube = mesh_to_batch(G.unit_cube(), T.translation(0, 0.5, 0) @ T.rotation_y(0.6),
                         M["stone"])
    floor = mesh_to_batch(G.plane(8, 8, div_x=8, div_z=8), T.identity(), M["grass"],
                          two_sided=True)
    r.clear()
    r.render(cam, [floor, cube])
    # overlay the projected triangle edges in Pygame
    surf = _frame_from_buffer_r(r)
    _draw_edges(surf, cam, [floor, cube])
    _save(surf, folder, "01_wireframe_cube.png")


def shot_small_maze(folder):
    atlas = build_atlas_cached()
    r = make_renderer(atlas, 640, 400)
    # build a 6x5 maze for the milestone-6 evidence
    from worm_garden_3d.maze import Maze
    import random
    maze = Maze(cols=6, rows=5, rng=random.Random(5))
    boxes = maze.border_boxes()
    cube = G.unit_cube()
    tris, uvs = [], []
    for c, s in boxes:
        m = T.translation(*c) @ T.scale(*s)
        v = cube.vertices @ m[:3, :3].T + m[:3, 3]
        tris.append(v[cube.triangles]); uvs.append(cube.uvs[cube.triangles])
    wall = make_batch(np.concatenate(tris), np.concatenate(uvs), M["stone"])
    floor = mesh_to_batch(G.plane(6, 5, div_x=6, div_z=5, center=(3, -0.02, 2.5)),
                          T.identity(), M["grass"], two_sided=True)
    cam = Camera(eye=np.array([3.0, 5.2, 8.0]), target=np.array([3.0, 0.0, 2.5]), fov_y=52)
    r.clear()
    r.render(cam, [floor, wall])
    _save(_frame_from_buffer_r(r, "6x5 debug maze - wall flags from maze.py"),
          folder, "02_small_maze.png")


def shot_projections(app, folder):
    cam = Camera(eye=np.array([11.5, 11.0, 19.0]), target=np.array([11.5, 0.0, 7.5]),
                 fov_y=56)
    cam.perspective = True
    r = app.renderer
    r.resize(900, 560)
    _render_scene(app, cam, set_bump=False)
    _save(_frame_from_buffer_r(r, "PERSPECTIVE  fov 56 deg  (parallel lines converge)"),
          folder, "03_perspective.png")
    cam.perspective = False
    cam.ortho_height = 17.0
    _render_scene(app, cam, set_bump=False)
    _save(_frame_from_buffer_r(r, "ORTHOGRAPHIC  height 17 units  (parallel lines stay parallel)"),
          folder, "04_orthographic.png")
    cam.perspective = True


def shot_occlusion(folder):
    atlas = build_atlas_cached()
    r = make_renderer(atlas, 640, 400)
    cam = Camera(eye=np.array([5.0, 2.4, 9.5]), target=np.array([5.0, 0.4, 0.0]),
                 fov_y=50)
    boxes = []
    rng = np.random.default_rng(4)
    for i in range(6):
        x = 2.0 + (i % 3) * 2.5
        z = -1.0 - (i // 3) * 3.0
        boxes.append(mesh_to_batch(G.box_mesh((1.3, 1.1, 1.3)),
                                   T.translation(x, 0.55, z),
                                   M["stone"] if i % 2 == 0 else M["apple_red"]))
    floor = mesh_to_batch(G.plane(14, 14, div_x=14, div_z=14, center=(5, -0.02, 0)),
                          T.identity(), M["grass"], two_sided=True)
    r.clear()
    r.render(cam, [floor] + boxes)
    _save(_frame_from_buffer_r(r, "Z-BUFFER OCCLUSION - draw order does not matter"),
          folder, "05_occlusion.png")


def shot_gameplay(app, folder):
    game = app
    r = game.renderer
    r.resize(1000, 620)
    model = getattr(app, "game", app)
    pos = model.player.pos
    # high enough to look over the walls (a camera inside a corridor would be
    # pulled back by the rig, but the screenshot uses a fixed pose)
    cam = Camera(eye=pos + np.array([4.2, 6.0, 4.2]),
                 target=pos + np.array([0, 0.1, 0]), fov_y=50)
    _render_scene(game, cam, set_bump=False)
    _save(_frame_from_buffer_r(r, "GAMEPLAY - worm, apples, bird, water hazards"),
          folder, "06_gameplay.png")


def shot_fx1(app, folder):
    game = app
    """Before/after comparison for the height-field lighting extension."""
    r = game.renderer
    r.resize(800, 500)
    cam = Camera(eye=np.array([11.5, 7.5, 15.0]), target=np.array([11.5, 0.0, 7.5]),
                 fov_y=52)
    _render_scene(game, cam, set_bump=False)
    _save(_frame_from_buffer_r(r, "FX1 OFF - flat per-triangle lighting"),
          folder, "07_fx1_before.png")
    _render_scene(game, cam, set_bump=True)
    _save(_frame_from_buffer_r(r, "FX1 ON - height-field per-pixel lighting"),
          folder, "08_fx1_after.png")
    r.settings.bump = False


def shot_fx2(app, folder):
    """FX2 before/after: plain 3D view, then the same frame with the minimap."""
    from worm_garden_3d.ext_pathfind import AutoPilot
    from worm_garden_3d.hud import Hud

    model = getattr(app, "game", app)
    r = app.renderer

    ap = AutoPilot()
    ap.replan(model)
    explored = set()
    for cell in ap.route[:150]:
        explored.add(cell)
        for n in model.level.maze.neighbours(cell):
            explored.add(n)
    model.explored = explored

    r.resize(900, 600)
    cam = Camera(eye=np.array([11.5, 13.0, 20.0]), target=np.array([11.5, 0.0, 7.5]),
                 fov_y=54)

    # ---- FX2 OFF: the plain 3D view with no minimap --------------------
    _render_scene(app, cam, set_bump=False)
    off = pygame.transform.smoothscale(_frame_from_buffer_r(r), (900, 600))
    lab = pygame.font.SysFont("segoeui,arial", 14).render(
        "FX2 OFF - no minimap: the whole maze must be explored from the 3D view",
        True, (255, 255, 255))
    bar = pygame.Surface((900, lab.get_height() + 4), pygame.SRCALPHA)
    bar.fill((0, 0, 0, 175)); bar.blit(lab, (6, 2))
    off.blit(bar, (0, 0))
    _save(off, folder, "09_fx2_before.png")

    # ---- FX2 ON: the same frame with the minimap and fog of war --------
    surf = _frame_from_buffer_r(r)
    hud = Hud()
    info = {"res": (r.width, r.height), "quality": "BALANCED", "fps": 0.0,
            "debug": False, "minimap": True, "explored": explored,
            "autopilot": True}
    canvas = pygame.Surface((900, 600))
    canvas.blit(pygame.transform.smoothscale(surf, (900, 600)), (0, 0))
    stats = {"tri_drawn": 0, "tri_total": 0, "tris_rasterized": 0, "render_ms": 0.0}
    hud.draw(canvas, model, cam, r, stats, info)
    lab = pygame.font.SysFont("segoeui,arial", 14).render(
        "FX2 ON - BFS route planning + minimap with fog of war", True, (255, 255, 255))
    bar = pygame.Surface((900, lab.get_height() + 4), pygame.SRCALPHA)
    bar.fill((0, 0, 0, 175)); bar.blit(lab, (6, 2))
    canvas.blit(bar, (0, 0))
    _save(canvas, folder, "09_fx2_after.png")


def shot_resolution(app, folder):
    game = app
    """Same scene, two internal resolutions, labelled."""
    cam = Camera(eye=np.array([11.5, 11.0, 19.0]), target=np.array([11.5, 0.0, 7.5]),
                 fov_y=56)
    r = game.renderer
    for name, (w, h) in (("fast", (392, 245)), ("balanced", (672, 420))):
        r.resize(w, h)
        _render_scene(game, cam, set_bump=False)
        surf = _frame_from_buffer_r(r, f"internal render {w}x{h} ({name.upper()})")
        surf = pygame.transform.smoothscale(surf, (896, 560))
        _save(surf, folder, f"10_resolution_{name}.png")


def shot_resize(app, folder):
    game = app
    """Window resize test: the projection must keep its aspect ratio."""
    from worm_garden_3d.app import buffer_size
    cam = Camera(eye=np.array([11.5, 11.0, 19.0]), target=np.array([11.5, 0.0, 7.5]),
                 fov_y=56)
    r = game.renderer
    for name, (ww, wh) in (("wide", (1200, 500)), ("narrow", (700, 700))):
        bw, bh = buffer_size(ww, wh, 420)
        r.resize(bw, bh)
        _render_scene(game, cam, set_bump=False)
        surf = _frame_from_buffer_r(
            r, f"window {ww}x{wh} -> framebuffer {bw}x{bh} (aspect preserved)")
        _save(surf, folder, f"11_resize_{name}.png")


# --------------------------------------------------------------------------
_ATLAS = None


def build_atlas_cached():
    global _ATLAS
    if _ATLAS is None:
        from worm_garden_3d.textures import build_atlas
        _ATLAS = build_atlas()
    return _ATLAS


def make_renderer(atlas, w, h):
    from worm_garden_3d.raster import Renderer
    r = Renderer(atlas[0], atlas[1])
    r.resize(w, h)
    st = r.settings
    st.light_dir = np.array([-0.30, 0.90, -0.32])
    st.ambient = 0.46
    st.diffuse = 0.70
    st.fill_wrap = 0.65
    st.fill_mix = 0.70
    st.fog_density = 0.009
    st.bump = False
    return r


def _frame_from_buffer_r(r, label=None):
    rgb = np.clip(r.rgb, 0.0, 1.0)
    surf = pygame.image.frombuffer(
        np.ascontiguousarray((rgb * 255).astype(np.uint8)).tobytes(),
        (r.width, r.height), "RGB")
    if label:
        font = pygame.font.SysFont("segoeui,arial", 14)
        txt = font.render(label, True, (255, 255, 255))
        bar = pygame.Surface((r.width, txt.get_height() + 4), pygame.SRCALPHA)
        bar.fill((0, 0, 0, 175))
        bar.blit(txt, (6, 2))
        surf.blit(bar, (0, 0))
    return surf


def _draw_edges(surf, cam, batches):
    W, H = surf.get_size()
    view = cam.view_matrix()
    foc = cam.focal_px(H)
    for b in batches:
        if len(b.tri) == 0:
            continue
        camv = b.tri @ view[:3, :3].T + view[:3, 3]
        for t in camv:
            if (t[:, 2] <= cam.near).any():
                continue
            px = W / 2 + foc * t[:, 0] / t[:, 2]
            py = H / 2 - foc * t[:, 1] / t[:, 2]
            pts = [(float(px[i]), float(py[i])) for i in range(3)]
            pygame.draw.polygon(surf, (150, 235, 175), pts, 1)


# --------------------------------------------------------------------------
def capture_all(game, folder: str) -> list:
    """Render every evidence shot into ``folder``.  Returns written paths."""
    pygame.init()
    os.makedirs(folder, exist_ok=True)
    written = []
    print("writing screenshots to", folder)
    steps = [
        ("wireframe cube", lambda: shot_wireframe_cube(folder)),
        ("small maze", lambda: shot_small_maze(folder)),
        ("projections", lambda: shot_projections(game, folder)),
        ("occlusion", lambda: shot_occlusion(folder)),
        ("gameplay", lambda: shot_gameplay(game, folder)),
        ("FX1", lambda: shot_fx1(game, folder)),
        ("FX2", lambda: shot_fx2(game, folder)),
        ("resolution", lambda: shot_resolution(game, folder)),
        ("resize", lambda: shot_resize(game, folder)),
    ]
    for name, fn in steps:
        print(" -", name)
        fn()
    for f in sorted(os.listdir(folder)):
        if f.endswith(".png"):
            written.append(os.path.join(folder, f))
    return written


__all__ = ["capture_all"]
