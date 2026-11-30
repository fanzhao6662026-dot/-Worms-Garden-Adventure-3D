"""Window, input handling and the main loop.

Frame order (handbook F2):

    events -> simulate -> build scene -> rasterise into NumPy buffers
           -> blit the framebuffer -> draw the 2D HUD -> flip
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import pygame

from . import config
from .camera_rig import CameraRig
from .ext_pathfind import AutoPilot, explored_cells
from .game import Game
from .hud import Hud
from .particles import ParticleSystem
from .raster import Renderer
from .scene import StaticScene, build_frame

QUALITY_PRESETS = {"fast": 420, "balanced": 620, "high": 820, "native": 0}
QUALITY_ORDER = ("fast", "balanced", "high", "native")


def buffer_size(window_w: int, window_h: int, target_h: int) -> tuple:
    """Framebuffer matching the window aspect ratio (handbook 14.5)."""
    target_h = min(1200, max(160, int(target_h)))
    target_w = round(window_w * target_h / window_h)
    return int(target_w), target_h


class Game3D:
    def __init__(self, atlas, heights, width=1280, height=800,
                 quality="balanced", seed=None, use_numba=False):
        pygame.init()
        pygame.display.set_caption("Worm's Garden Adventure 3D  -  GEIAL31L-B2a")
        self.window = (int(width), int(height))
        flags = pygame.RESIZABLE
        self.screen = pygame.display.set_mode(self.window, flags)
        self.clock = pygame.time.Clock()
        self.atlas = atlas
        self.renderer = Renderer(atlas, heights)
        # Balanced outdoor lighting: a high key light, a wrap fill so vertical
        # wall faces are not black, and gentle distance fog.
        st = self.renderer.settings
        st.light_dir = np.array([-0.30, 0.90, -0.32])
        st.ambient = 0.46
        st.diffuse = 0.70
        st.fill_wrap = 0.65
        st.fill_mix = 0.70
        st.fog_density = 0.009
        st.bump = False
        st.use_numba = bool(use_numba)
        self.hud = Hud()
        self.game = Game(seed=seed)
        self.static = StaticScene(self.game.level)
        self.rig = CameraRig(self.game.level.maze.cols, self.game.level.maze.rows)
        self.particles = ParticleSystem()
        self.quality = quality
        self.apply_quality()
        self.explored = set()
        self.autopilot = AutoPilot()
        self.autopilot_on = False
        self.show_minimap = True
        self.debug_wireframe = False
        self.debug_depth = False
        self.debug_normals = False
        self.show_debug_panel = False
        self.fog_level = 1
        self.t = 0.0
        self.fps = 0.0
        self.running = True
        self.stats = {}
        self._frame_surface = None
        self._last_sim = time.perf_counter()

    # ------------------------------------------------------------------
    def apply_quality(self) -> None:
        preset_h = QUALITY_PRESETS[self.quality]
        win_w, win_h = self.screen.get_size()
        target_h = win_h if preset_h == 0 else preset_h
        bw, bh = buffer_size(win_w, win_h, target_h)
        self.renderer.resize(bw, bh)
        self._frame_surface = None

    def rebuild_level(self) -> None:
        self.static = StaticScene(self.game.level)
        self.rig = CameraRig(self.game.level.maze.cols, self.game.level.maze.rows)
        self.rig.perspective = self.rig.perspective
        self.explored = set()
        self.autopilot.route = []
        self.particles.clear()
        self.rig.snap()

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------
    def _movement(self, keys) -> np.ndarray:
        dx = float(keys[pygame.K_d] or keys[pygame.K_RIGHT]) - float(keys[pygame.K_a] or keys[pygame.K_LEFT])
        dz = float(keys[pygame.K_s] or keys[pygame.K_DOWN]) - float(keys[pygame.K_w] or keys[pygame.K_UP])
        d = np.array([dx, dz], dtype=float)
        if self.autopilot_on:
            auto = self.autopilot.direction(self.game)
            if np.linalg.norm(auto) > 1e-6:
                d = auto
        n = np.linalg.norm(d)
        return d / n if n > 1e-9 else d

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.VIDEORESIZE:
                self.screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)
                self.apply_quality()
            elif event.type == pygame.KEYDOWN:
                self._on_key(event)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    self._spawn_firework_at_mouse(event.pos)
                elif event.button == 4:
                    self.rig.zoom_by(0.92)
                elif event.button == 5:
                    self.rig.zoom_by(1.08)

    def _on_key(self, event) -> None:
        k = event.key
        if k == pygame.K_ESCAPE:
            self.running = False
        elif k == pygame.K_SPACE:
            if self.game.player.try_jump():
                self.game.flash = 0.25
        elif k == pygame.K_p:
            self.rig.perspective = not self.rig.perspective
        elif k == pygame.K_c:
            self.rig.cycle_preset()
            self.rig.snap()
        elif k in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            idx = k - pygame.K_1
            self.rig.preset = ("elevated", "side", "follow", "top")[idx]
            self.rig.pitch = {0: math.radians(52), 1: math.radians(18),
                              2: math.radians(52), 3: math.radians(88)}[idx]
            self.rig.snap()
        elif k == pygame.K_q:
            self.rig.orbit_by(-0.18)
        elif k == pygame.K_e:
            self.rig.orbit_by(0.18)
        elif k in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.rig.zoom_by(0.9)
        elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.rig.zoom_by(1.1)
        elif k == pygame.K_t:
            self.renderer.settings.bilinear = not self.renderer.settings.bilinear
        elif k == pygame.K_f:
            self.fog_level = (self.fog_level + 1) % 3
            self.renderer.settings.fog_density = (0.0, 0.010, 0.026)[self.fog_level]
        elif k == pygame.K_b:
            self.renderer.settings.bump = not self.renderer.settings.bump
        elif k == pygame.K_m:
            self.show_minimap = not self.show_minimap
        elif k == pygame.K_l:
            self.autopilot_on = not self.autopilot_on
            self.autopilot.route = []
        elif k == pygame.K_h:
            self.show_debug_panel = not self.show_debug_panel
        elif k == pygame.K_r:
            self.game.restart()
            self.rebuild_level()
        elif k == pygame.K_F1:
            self.debug_wireframe = not self.debug_wireframe
        elif k == pygame.K_F3:
            self.debug_depth = not self.debug_depth
        elif k == pygame.K_F2:
            self.debug_normals = not self.debug_normals
        elif k == pygame.K_F5:
            i = (QUALITY_ORDER.index(self.quality) + 1) % len(QUALITY_ORDER)
            self.quality = QUALITY_ORDER[i]
            self.apply_quality()
        elif k == pygame.K_F12:
            self.save_screenshot()

    # ------------------------------------------------------------------
    # Effects
    # ------------------------------------------------------------------
    def _spawn_firework_at_mouse(self, pos) -> None:
        w, h = self.screen.get_size()
        bw, bh = self.renderer.width, self.renderer.height
        sx = pos[0] * bw / max(1, w)
        sy = pos[1] * bh / max(1, h)
        cam = self.rig.build(self.game.player.pos, 0.0)
        world = cam.ground_intersection(sx, sy, bw, bh, plane_y=0.3)
        if world is None:
            world = self.game.player.pos + np.array([0, 0.6, 0])
        self.particles.firework(world)

    def save_screenshot(self) -> None:
        os.makedirs("screenshots", exist_ok=True)
        name = time.strftime("shot_%Y%m%d_%H%M%S.png")
        pygame.image.save(self.screen, os.path.join("screenshots", name))

    # ------------------------------------------------------------------
    # Frame
    # ------------------------------------------------------------------
    def step(self, dt: float) -> None:
        keys = pygame.key.get_pressed()
        direction = self._movement(keys)
        before_level = self.game.level_number
        self.game.update(dt, direction)
        if self.game.level_number != before_level:
            self.rebuild_level()
        # sparks trail the worm while it moves
        if self.game.player.moving:
            self.particles.spark(self.game.player.pos + np.array([0, -0.08, 0]))
        self.particles.update(dt)
        cell = self.game.level.maze.cell_of(self.game.player.pos[0],
                                            self.game.player.pos[2])
        self.explored.add(cell)
        for n in self.game.level.maze.neighbours(cell):
            self.explored.add(n)

    def render(self) -> None:
        cam = self.rig.build(self.game.player.pos, 1.0 / 60.0,
                             self.game.level.colliders)
        r = self.renderer
        r.prepass = "normal" if self.debug_normals else "color"
        r.clear()
        dynamic = build_frame(self.game, self.t)
        batches = list(self.static.batches) + dynamic
        self.stats = r.render(cam, batches)
        self._present()
        self._draw_overlay(batches)

    def _present(self) -> None:
        r = self.renderer
        if self.debug_depth:
            d = r.depth
            v = np.where(np.isfinite(d), 1.0 - np.clip(d / 40.0, 0.0, 1.0), 0.0)
            rgb = np.repeat(v[..., None].astype(np.float32), 3, axis=2)
        elif self.debug_normals:
            n = r.normals
            rgb = np.clip(n * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
        else:
            rgb = np.clip(r.rgb, 0.0, 1.0)
        surf = pygame.image.frombuffer(
            np.ascontiguousarray((rgb * 255).astype(np.uint8)).tobytes(),
            (r.width, r.height), "RGB")
        w, h = self.screen.get_size()
        if surf.get_size() != (w, h):
            surf = pygame.transform.smoothscale(surf, (w, h))
        self.screen.blit(surf, (0, 0))

    def _draw_overlay(self, batches) -> None:
        if self.debug_wireframe:
            self._wireframe(batches)
        stats = self.stats
        info = {
            "res": (self.renderer.width, self.renderer.height),
            "quality": self.quality.upper(),
            "fps": self.fps,
            "debug": self.show_debug_panel or self.debug_wireframe
            or self.debug_depth or self.debug_normals,
            "minimap": self.show_minimap,
            "explored": self.explored,
            "autopilot": self.autopilot_on,
        }
        self.hud.draw(self.screen, self.game, self.rig.build(
            self.game.player.pos, 1.0 / 60.0), self.renderer, stats, info)
        self.particles.draw(self.screen, self.rig.build(self.game.player.pos, 1.0 / 60.0),
                            self.renderer, self.screen.get_size())
        pygame.display.flip()

    def _wireframe(self, batches) -> None:
        """F1: draw the projected triangle edges with Pygame lines."""
        cam = self.rig.build(self.game.player.pos, 1.0 / 60.0,
                             self.game.level.colliders)
        r = self.renderer
        bw, bh = r.width, r.height
        sw, sh = self.screen.get_size()
        sx_scale, sy_scale = sw / bw, sh / bh
        view = cam.view_matrix()
        near = cam.near
        for batch in batches:
            if len(batch.tri) == 0:
                continue
            camv = batch.tri @ view[:3, :3].T + view[:3, 3]
            ok = (camv[..., 2] > near).all(axis=1)
            if not ok.any():
                continue
            c = camv[ok]
            if cam.focal_px(bh) and cam.perspective:
                f = cam.focal_px(bh)
                px = bw * 0.5 + f * c[..., 0] / c[..., 2]
                py = bh * 0.5 - f * c[..., 1] / c[..., 2]
            else:
                s = cam.ortho_scale(bh)
                px = bw * 0.5 + s * c[..., 0]
                py = bh * 0.5 - s * c[..., 1]
            pts = np.stack([px, py], axis=-1) * np.array([sx_scale, sy_scale])
            for tri in pts[::2]:
                p = [(float(tri[0, 0]), float(tri[0, 1])),
                     (float(tri[1, 0]), float(tri[1, 1])),
                     (float(tri[2, 0]), float(tri[2, 1]))]
                pygame.draw.polygon(self.screen, (170, 235, 190), p, 1)

    # ------------------------------------------------------------------
    def run(self, max_frames: int = 0) -> int:
        frames = 0
        last = time.perf_counter()
        while self.running:
            now = time.perf_counter()
            dt = min(0.05, now - last)
            last = now
            self.fps = 1.0 / max(1e-6, dt)
            self.t += dt
            self.handle_events()
            self.step(dt)
            self.render()
            frames += 1
            if max_frames and frames >= max_frames:
                break
            self.clock.tick(60)
        self.close()
        return 0

    def close(self) -> None:
        pygame.quit()


__all__ = ["Game3D", "buffer_size", "QUALITY_PRESETS", "QUALITY_ORDER"]
