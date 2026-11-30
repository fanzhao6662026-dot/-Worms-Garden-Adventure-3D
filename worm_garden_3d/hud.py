"""Screen-space HUD drawn with Pygame after the 3D framebuffer is blitted.

Everything here is 2D on purpose: the handbook (14.1) requires the score,
timer, apple counter, instructions and minimap to stay readable no matter how
the camera rotates.
"""
from __future__ import annotations

import math

import pygame

from . import config


class Hud:
    def __init__(self):
        pygame.font.init()
        self.font = pygame.font.SysFont("segoeui,arial", 20)
        self.small = pygame.font.SysFont("segoeui,arial", 15)
        self.tiny = pygame.font.SysFont("consolas,couriernew", 13)
        self.big = pygame.font.SysFont("segoeui,arial", 30, bold=True)
        self._cache = {}

    # ------------------------------------------------------------------
    def _text(self, font, text, colour):
        key = (id(font), text, colour)
        surf = self._cache.get(key)
        if surf is None:
            surf = font.render(text, True, colour)
            if len(self._cache) > 400:
                self._cache.clear()
            self._cache[key] = surf
        return surf

    def draw(self, surface, game, camera, renderer, stats, info) -> None:
        W, H = surface.get_size()
        self._top_bar(surface, game, W)
        self._message(surface, game, W)
        self._help(surface, W, H)
        self._minimap(surface, game, W, H, info)
        if info.get("debug"):
            self._debug(surface, camera, renderer, stats, info, W, H)

    # ------------------------------------------------------------------
    def _top_bar(self, surface, game, W):
        bar_h = max(44, int(W * 0.036))
        panel = pygame.Surface((W, bar_h), pygame.SRCALPHA)
        panel.fill((14, 38, 26, 208))
        surface.blit(panel, (0, 0))
        pygame.draw.line(surface, (78, 150, 92), (0, bar_h), (W, bar_h), 2)
        y = (bar_h - self.font.get_height()) // 2
        items = [
            (f"LEVEL: {game.level_number}", config.COL_UI_TEXT),
            (f"SCORE: {game.score}", config.COL_GOLD),
            (f"APPLES: {game.collected}/{config.TOTAL_MEDALS}", (255, 138, 138)),
            (f"TIME: {game.timer_text}", config.COL_UI_TEXT),
        ]
        x = 16
        for text, colour in items:
            surf = self._text(self.font, text, colour)
            surface.blit(surf, (x, y))
            x += surf.get_width() + int(W * 0.035)

    def _message(self, surface, game, W):
        if game.exit_open:
            msg, colour = "EXIT UNLOCKED - reach the checkered flag!", (120, 255, 150)
        else:
            remaining = config.TOTAL_MEDALS - game.collected
            msg = f"Collect {remaining} more apple{'s' if remaining != 1 else ''} to unlock the exit"
            colour = config.COL_GOLD
        surf = self._text(self.small, msg, colour)
        panel = pygame.Surface((surf.get_width() + 20, surf.get_height() + 8), pygame.SRCALPHA)
        panel.fill((10, 28, 18, 170))
        surface.blit(panel, (W // 2 - panel.get_width() // 2, 52))
        surface.blit(surf, (W // 2 - surf.get_width() // 2, 56))
        if game.flash > 0.05 and game.last_event in ("splash", "bird"):
            label = "SPLASH!" if game.last_event == "splash" else "OUCH - a bird!"
            fl = self._text(self.big, label, (255, 96, 96))
            fl.set_alpha(int(255 * min(1.0, game.flash)))
            surface.blit(fl, (W // 2 - fl.get_width() // 2, 92))

    def _help(self, surface, W, H):
        line1 = "WASD / ARROWS  move     SPACE  jump     P  projection     C  camera view"
        line2 = ("Q / E  orbit     +/-  zoom     T  texture filter     F  fog cycles     "
                 "B  bump FX     M  minimap     F1  wireframe     F3  depth     F5  resolution")
        line3 = "1-4 camera presets     L  auto path (auto-pilot)     CLICK/F  fireworks     R  restart     ESC  quit"
        y = H - 62
        for text, colour in ((line1, config.COL_UI_TEXT), (line2, (196, 214, 200)),
                             (line3, (160, 182, 166))):
            surf = self._text(self.tiny, text, colour)
            shadow = self._text(self.tiny, text, (8, 14, 10))
            surface.blit(shadow, (W // 2 - surf.get_width() // 2 + 1, y + 1))
            surface.blit(surf, (W // 2 - surf.get_width() // 2, y))
            y += surf.get_height() + 2

    # ------------------------------------------------------------------
    # FX2: minimap / explored-maze overlay (draws under the 3D-free HUD area)
    # ------------------------------------------------------------------
    def _minimap(self, surface, game, W, H, info):
        if not info.get("minimap"):
            return
        size = max(110, min(int(W * 0.17), 210))
        maze = game.level.maze
        cell = size / max(maze.cols, maze.rows)
        panel = pygame.Surface((size + 12, size + 12), pygame.SRCALPHA)
        panel.fill((8, 22, 14, 190))
        surface.blit(panel, (W - size - 22, 56))
        x0, y0 = W - size - 16, 62
        explored = info["explored"]
        for row in range(maze.rows):
            for col in range(maze.cols):
                seen = (col, row) in explored
                cx = x0 + col * cell
                cy = y0 + row * cell
                if seen:
                    pygame.draw.rect(surface, (60, 132, 74), (cx, cy, cell + 0.5, cell + 0.5))
                else:
                    pygame.draw.rect(surface, (18, 34, 24), (cx, cy, cell + 0.5, cell + 0.5))
                w = maze.cells[row][col]["walls"]
                line_col = (150, 160, 150) if seen else (52, 64, 56)
                if w["N"]:
                    pygame.draw.line(surface, line_col, (cx, cy), (cx + cell, cy), 2)
                if w["W"]:
                    pygame.draw.line(surface, line_col, (cx, cy), (cx, cy + cell), 2)
                if col == maze.cols - 1 and w["E"]:
                    pygame.draw.line(surface, line_col, (cx + cell, cy), (cx + cell, cy + cell), 2)
                if row == maze.rows - 1 and w["S"]:
                    pygame.draw.line(surface, line_col, (cx, cy + cell), (cx + cell, cy + cell), 2)
        # apples still available
        for apple in game.level.apples:
            if apple["collected"]:
                continue
            col, row = apple["cell"]
            colour = (255, 90, 90) if apple["type"] == "silver" else (255, 208, 60)
            pygame.draw.circle(surface, colour,
                               (int(x0 + (col + 0.5) * cell), int(y0 + (row + 0.5) * cell)),
                               max(2, int(cell * 0.28)))
        # birds
        for bird in game.level.birds:
            col, row = bird["cell"]
            pygame.draw.circle(surface, (225, 225, 235),
                               (int(x0 + (col + 0.5) * cell), int(y0 + (row + 0.5) * cell)),
                               max(1, int(cell * 0.18)))
        # worm
        px, _, pz = game.player.pos
        pygame.draw.circle(surface, (90, 255, 120),
                           (int(x0 + min(px, maze.cols) * cell), int(y0 + min(pz, maze.rows) * cell)),
                           max(3, int(cell * 0.36)))
        label = self._text(self.small, "MINIMAP (FX2)", (170, 220, 180))
        surface.blit(label, (x0, y0 + size + 1))

    # ------------------------------------------------------------------
    def _debug(self, surface, camera, renderer, stats, info, W, H):
        eye = camera.eye
        proj = "PERSPECTIVE" if camera.perspective else "ORTHOGRAPHIC"
        lines = [
            f"{proj}   fov={camera.fov_y:.0f}deg  ortho_h={camera.ortho_height:.1f}",
            f"eye=({eye[0]:.1f}, {eye[1]:.1f}, {eye[2]:.1f})",
            f"render {info['res'][0]}x{info['res'][1]}   mode={info.get('quality','BALANCED')}",
            f"triangles {stats.get('tri_drawn', 0)}/{stats.get('tri_total', 0)}  "
            f"raster {stats.get('tris_rasterized', 0)}",
            f"render {stats.get('render_ms', 0):.1f} ms   fps {info.get('fps', 0):.1f}",
            f"filter={'bilinear+mip' if renderer.settings.bilinear else 'nearest'}  "
            f"fog={renderer.settings.fog_density:.3f}",
            f"FX1 bump={'on' if renderer.settings.bump else 'off'}  "
            f"FX2 path={'on' if info.get('autopilot') else 'off'}  "
            f"backend={'numba' if renderer.settings.use_numba else 'numpy'}",
        ]
        pad = 8
        surf_w = 360
        surf_h = len(lines) * 17 + pad * 2
        panel = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)
        panel.fill((6, 12, 8, 205))
        surface.blit(panel, (12, 56))
        for i, line in enumerate(lines):
            s = self._text(self.tiny, line, (190, 240, 200))
            surface.blit(s, (12 + pad, 56 + pad + i * 17))


__all__ = ["Hud"]
