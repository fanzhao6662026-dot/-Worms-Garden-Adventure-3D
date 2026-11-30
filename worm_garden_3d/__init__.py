"""Worm's Garden Adventure 3D - a pure-NumPy software 3D game.

Course project package (GEIAL31L-B2a).

Modules
-------
config      world constants and the 2D -> 3D scale conversion table
transforms  4x4 homogeneous matrices, vector helpers
geometry    mesh + triangle primitives and procedural meshes
camera      view matrix, perspective / orthographic projection, clipping
renderer    NumPy software rasterizer (z-buffer, lighting, textures, fog)
textures    Pillow-generated texture assets and samplers
assets      procedural material/texture library used by the scene
scene       scene graph populated from game state
particles   3D particle system (sparks and fireworks)
game        gameplay model (levels, apples, birds, water, rules)
hud         Pygame screen-space UI, minimap and debug overlays
app         window, input and main loop
"""

__version__ = "1.0.0"
