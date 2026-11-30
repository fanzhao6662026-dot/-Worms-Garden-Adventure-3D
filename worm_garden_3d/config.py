"""Global constants and the 2D -> 3D conversion.

All game logic works in **world units** (1 unit = one maze cell).
Original pixel values are divided by ``CELL = 50`` so that the conversion is a
pure scale change, exactly as described in the handbook (section 4.1).
"""
from __future__ import annotations

# --------------------------------------------------------------------------
# Original 2D values (kept for reference and for the conversion below)
# --------------------------------------------------------------------------
COLS = 23                       # 23 x 15 cells as in the supplied 2D game
ROWS = 15
CELL_PX = 50                    # px per maze cell
WALL_THICKNESS_PX = 8
BALL_RADIUS_PX = 11
BALL_SPEED_PX = 230
WATER_HOLE_COUNT = 9
WATER_HOLE_RADIUS_PX = 13
ENEMY_RADIUS_PX = 10
START_CELL = (0, ROWS // 2)     # (col, row)
FINISH_CELL = (COLS - 1, ROWS // 2)

START_POSITION_2D = (40 + CELL_PX / 2, 95 + START_CELL[1] * CELL_PX + CELL_PX / 2)

SILVER_VALUE = 50
GOLD_VALUE = 100
TOTAL_MEDALS = 4                # the game draws apples

# --------------------------------------------------------------------------
# World-unit conversion (handbook 4.1):   length_world = length_px / 50
# --------------------------------------------------------------------------
WORLD_UNIT_PX = CELL_PX         # 50 px -> 1 world unit
CELL = 1.0                      # one world unit per maze cell
WALL_THICKNESS = WALL_THICKNESS_PX / CELL_PX        # 0.16
WALL_HEIGHT = 0.72                                  # 0.75 in the handbook
CORRIDOR_WIDTH = CELL - WALL_THICKNESS              # 0.84

BALL_RADIUS = BALL_RADIUS_PX / CELL_PX              # 0.22
BALL_SPEED = BALL_SPEED_PX / CELL_PX                # 4.6 units/s
ENEMY_RADIUS = ENEMY_RADIUS_PX / CELL_PX            # 0.20
ENEMY_SPEED = 75 / CELL_PX                          # 1.5 units/s

WATER_HOLE_RADIUS = WATER_HOLE_RADIUS_PX / CELL_PX  # 0.26

APPLE_RADIUS = 0.24                                 # visual radius of an apple
APPLE_COLLECT_RADIUS = BALL_RADIUS + 12 / CELL_PX   # 0.46  (2D: BALL_RADIUS + 12)
APPLE_HOVER = 0.30                                  # centre height above grass
FINISH_TRIGGER_RADIUS = 17 / CELL_PX                # 0.34  (2D: < 17 px)
WATER_SAFE_CLEARANCE = WATER_HOLE_RADIUS            # feet above this = "in the air"

# Vertical motion (handbook 11.3)
GRAVITY = 10.0                                      # units / s^2
JUMP_SPEED = 2.4                                    # units / s  -> apex 0.288
JUMP_COOLDOWN = 0.65                                # seconds, from the 2D game
GROUND_CLEARANCE = 0.10                             # worm belly -> its vertical centre
JUMP_TOLERANCE = 0.02                               # landing tolerance

# Bird flight
BIRD_FLY_HEIGHT = 0.46                              # body centre above the grass
BIRD_COLLIDE_RADIUS = ENEMY_RADIUS + 0.10           # horizontal (X/Z) radius
BIRD_HEIGHT_BAND = (0.16, 0.80)                     # Y range that can hit the worm

# Worm body
WORM_SEGMENTS = 6
WORM_SEGMENT_RADIUS = (0.215, 0.205, 0.19, 0.175, 0.16, 0.145)
WORM_SEGMENT_SPACING = 0.115                        # distance between centres
WORM_TURN_RATE = 11.0                               # rad/s, heading smoothing

# Gameplay
MAX_PARTICLES = 900
SPARK_INTERVAL = 0.015
WORM_SAFETY_LIFT = 0.005                            # keeps the belly off the grass

# Rendering
NEAR_PLANE = 0.5         # camera near plane (walls are only 0.16 thick)
FAR_PLANE = 60.0
FOV_Y_DEG = 60.0
TEXTURE_TILE = 1.0                                  # world units per texture repeat

# Scoring / UI colours (mirroring the 2D palette)
COL_UI_PANEL = (18, 46, 30)
COL_UI_TEXT = (235, 245, 235)
COL_GOLD = (255, 195, 30)
COL_SILVER = (205, 220, 235)
COL_WATER = (40, 140, 210)
COL_BIRD = (215, 215, 225)
FIREWORK_COLORS = [(40, 140, 255), (255, 80, 150), (170, 70, 255)]
SPARK_COLOR = (255, 180, 30)
