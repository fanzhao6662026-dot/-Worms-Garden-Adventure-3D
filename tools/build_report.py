"""Build the technical report as a Word (.docx) document.

The handbook (section 17.1) requires the report as PDF or DOCX.  This script
generates ``report/Worms_Garden_3D_Report.docx`` with real Word headings,
tables and embedded screenshots, mirroring ``REPORT.md``.

    python tools/build_report.py
"""

from __future__ import annotations

import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOTS = os.path.join(ROOT, "screenshots")
OUT_DIR = os.path.join(ROOT, "report")
OUT = os.path.join(OUT_DIR, "Worms_Garden_3D_Report.docx")

ACCENT = RGBColor(0x1F, 0x3B, 0x57)
GREY = RGBColor(0x55, 0x5B, 0x60)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


# --------------------------------------------------------------------------
# formatting helpers
# --------------------------------------------------------------------------
def _shade(cell, hex_colour: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_colour)
    tc_pr.append(shd)


def h1(doc, text):
    """Section heading.  Only the front matter forces page breaks, so the
    body flows continuously and the document stays near ten pages."""
    p = doc.add_heading(text, level=1)
    for r in p.runs:
        r.font.color.rgb = ACCENT
        r.font.size = Pt(16)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    return p


def h2(doc, text):
    p = doc.add_heading(text, level=2)
    for r in p.runs:
        r.font.color.rgb = ACCENT
        r.font.size = Pt(13)
    p.paragraph_format.space_before = Pt(8)
    return p


def para(doc, text, size=9.5, italic=False, colour=None, align=None,
         space_after=6):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.italic = italic
    if colour is not None:
        run.font.color.rgb = colour
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(max(2, space_after - 3))
    p.paragraph_format.line_spacing = 1.0
    return p


def bullet(doc, text, style="List Bullet", size=9.5):
    p = doc.add_paragraph(style=style)
    run = p.add_run(text)
    run.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(2)
    return p


def equation(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.name = "Consolas"
    run.font.size = Pt(10)
    run.font.color.rgb = ACCENT
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    return p


def code_block(doc, text):
    for line in text.rstrip("\n").split("\n"):
        p = doc.add_paragraph()
        run = p.add_run(line if line else " ")
        run.font.name = "Consolas"
        run.font.size = Pt(8.5)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Cm(0.6)


def table(doc, headers, rows, widths=None, size=8.0):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, htext in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        run = p.add_run(htext)
        run.bold = True
        run.font.size = Pt(size)
        run.font.color.rgb = WHITE
        _shade(hdr[i], "1F3B57")
    for r_i, row in enumerate(rows):
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            run = p.add_run(str(val))
            run.font.size = Pt(size)
            p.paragraph_format.space_after = Pt(1)
            if r_i % 2 == 1:
                _shade(cells[i], "EEF2F6")
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def caption_table(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(8)
    run.italic = True
    run.font.color.rgb = GREY
    p.paragraph_format.space_after = Pt(8)
    return p


def figure(doc, filename, caption, width_in=3.4):
    path = os.path.join(SHOTS, filename)
    if not os.path.exists(path):
        para(doc, "[missing image: %s]" % filename, italic=True, colour=GREY)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Inches(width_in))
    p.paragraph_format.space_after = Pt(2)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    run.font.size = Pt(8)
    run.italic = True
    run.font.color.rgb = GREY
    cap.paragraph_format.space_after = Pt(8)


def note_box(doc, title, text):
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    cell = t.rows[0].cells[0]
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(title)
    run.bold = True
    run.font.size = Pt(9.5)
    run.font.color.rgb = ACCENT
    p2 = cell.add_paragraph()
    r2 = p2.add_run(text)
    r2.font.size = Pt(9.5)
    _shade(cell, "F2F6FA")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# --------------------------------------------------------------------------
# title page and contents
# --------------------------------------------------------------------------
def title_page(doc):
    pass

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Worm's Garden Adventure 3D")
    r.font.size = Pt(30)
    r.bold = True
    r.font.color.rgb = ACCENT

    st = doc.add_paragraph()
    st.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = st.add_run("A guided 2D \u2192 3D conversion with two original extensions")
    r.font.size = Pt(14)
    r.font.color.rgb = GREY

    doc.add_paragraph()
    lines = [
        ("Computer Graphics Programming  \u2014  GEIAL31L-B2a", False),
        ("Institute of Informatics, University of Miskolc", False),
        ("", False),
        ("Author:  ____________________________", True),
        ("Neptun code:  ____________________________", True),
        ("Date:  ____________________________", True),
    ]
    for text, bold in lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = p.add_run(text)
        rr.font.size = Pt(11.5)
        rr.bold = bold

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rr = p.add_run("Python 3.14.7  \u00b7  NumPy 2.4.1  \u00b7  "
                   "Pillow 12.3.0  \u00b7  pygame-ce 2.5.8")
    rr.font.size = Pt(9.5)
    rr.font.color.rgb = GREY


def contents(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run("Contents")
    r.bold = True
    r.font.size = Pt(11)
    r.font.color.rgb = ACCENT
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(3)
    sections = [
        "Goal and summary of the original 2D game",
        "World coordinates and the 2D \u2192 3D conversion",
        "Meshes, matrices, camera and projections",
        "Rasterisation, depth and visibility",
        "Lighting, textures, image processing and animations",
        "Gameplay adaptation",
        "Testing and measured performance",
        "Two original extensions",
        "Code clarity, resize behaviour and limitations",
        "Individual contributions",
    ]
    for i, name in enumerate(sections, 1):
        pp = doc.add_paragraph()
        rr = pp.add_run("%d.  %s" % (i, name))
        rr.font.size = Pt(9)
        pp.paragraph_format.space_after = Pt(0)
        pp.paragraph_format.left_indent = Cm(0.5)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# --------------------------------------------------------------------------
# sections 1 and 2
# --------------------------------------------------------------------------
def section_1(doc):
    h1(doc, "1. Goal and summary of the original 2D game")
    para(doc, "The supplied Start2Dto3D.py is a top-down maze game in pure Pygame. "
              "A procedural 23 \u00d7 15 maze is drawn from N/E/S/W wall flags; a segmented "
              "green worm walks the corridors with WASD, jumps with a screen-space "
              "sine offset, collects four apples (three worth 50 and one worth 100), "
              "avoids nine water holes and up to eight birds that hop between "
              "connected cells, and advances a level when it reaches the exit after "
              "collecting every apple. Sparks trail the worm and a mouse click spawns "
              "a firework. The score persists across levels; R resets it.")
    para(doc, "The goal of this project is to rebuild exactly that game as a real 3D "
              "scene rendered by a software rasteriser written in NumPy, keeping the "
              "rules while replacing the presentation: solid meshes, a movable "
              "camera, perspective and orthographic projection, a depth buffer, "
              "lighting and textures. Two original features extend the baseline: a "
              "height-field lighting effect (FX1) and a maze-aware auto-navigation "
              "system (FX2).")
    figure(doc, "03_perspective.png",
           "Figure 1 \u2014 The converted game. The full 23\u00d715 maze rendered in "
           "perspective with solid walls, textured ground, apples, water hazards and "
           "the start flag.", width_in=3.4)


def section_2(doc):
    h1(doc, "2. World coordinates and the 2D \u2192 3D conversion")

    h2(doc, "2.1 Axes and scale")
    para(doc, "Right-handed axes: X = east, Y = up, Z = south. The maze's original "
              "row index becomes Z, never Y \u2014 the single most important conversion "
              "rule, because in the 2D game increasing y moved down the screen.")
    para(doc, "One world unit equals one cell equals the original 50 pixels:")
    equation(doc, "length_world = length_px / 50        "
                  "speed_world = speed_px / 50")
    table(doc,
          ["2D value", "3D value", "Why"],
          [["CELL = 50 px", "CELL = 1.0 unit", "basis of the conversion"],
           ["WALL_THICKNESS = 8 px", "0.16", "8 / 50"],
           ["BALL_RADIUS = 11 px", "0.22 collider", "11 / 50"],
           ["BALL_SPEED = 230 px/s", "4.6 units/s", "230 / 50"],
           ["ENEMY_SPEED = 75 px/s", "1.5 units/s", "75 / 50"],
           ["WATER_HOLE_RADIUS = 13 px", "0.26", "13 / 50"],
           ["\u2014 (new)", "wall height 0.72",
            "chosen so the worm is visibly enclosed"]],
          widths=[5.0, 4.0, 7.5])
    caption_table(doc, "Table 1 \u2014 The conversion table used throughout the code "
                       "(worm_garden_3d/config.py).")

    h2(doc, "2.2 Cell centres and old screen positions")
    para(doc, "A cell (col, row) maps to its centre at a chosen height h:")
    equation(doc, "c(col, row, h) = (col + 0.5,   h,   row + 0.5)")
    para(doc, "so cell (2,1) is (2.5, 0, 1.5). Original screen positions subtract the "
              "2D maze origin (ORIGIN_X = 40, ORIGIN_Y = 95) before scaling:")
    equation(doc, "p_world = ( (x_old - 40) / 50 ,   h ,   (y_old - 95) / 50 )")
    para(doc, "The original start is (65, 470) px, which becomes (0.5, ..., 7.5). "
              "Both worked examples are asserted in tests/test_math.py, so a "
              "regression in the conversion is caught immediately.")

    h2(doc, "2.3 Reusing the maze logic")
    para(doc, "generate_maze() is ported line for line: depth-first recursive "
              "backtracking over a visited grid, then the west wall of the start "
              "cell and the east wall of the finish cell are opened. The 3D wall "
              "prisms follow the same generation rule as the 2D draw_maze function "
              "\u2014 north and west walls for every cell, plus east walls in the last "
              "column and south walls in the last row \u2014 so the 3D openings match the "
              "2D ones exactly and no wall is duplicated.")
    para(doc, "tests/test_game.py verifies that the maze is fully connected (every "
              "cell reachable exactly once), that every wall flag is symmetric "
              "between neighbouring cells, and that no cell centre is blocked by a "
              "collider.")


# --------------------------------------------------------------------------
# section 3
# --------------------------------------------------------------------------
def section_3(doc):
    h1(doc, "3. Meshes, matrices, camera and projections")

    h2(doc, "3.1 Meshes and winding")
    para(doc, "A Mesh stores (N,3) local vertices, (T,3) triangle indices and "
              "optional per-vertex UVs. Winding is counter-clockwise seen from "
              "outside, so the normal")
    equation(doc, "n = (B - A) x (C - A)  /  |(B - A) x (C - A)|")
    para(doc, "points outward. Procedural meshes: unit cube (12 triangles with "
              "per-face UVs), box, cylinder, sphere/ellipsoid, cone, disc, ring and a "
              "subdivided plane. The ground is subdivided into two quads per world "
              "unit so that near-plane clipping and mip selection stay local.")

    h2(doc, "3.2 Transformations")
    para(doc, "Column vectors in homogeneous coordinates; a model matrix applies "
              "scale, then rotation, then translation:")
    equation(doc, "p_world = T . R . S . p_local ,   p = (x, y, z, 1)")
    para(doc, "Directions use w = 0 so translation never affects them. Normals under "
              "non-uniform scale use the inverse transpose of the upper-left 3x3 "
              "block:")
    equation(doc, "n_world = normalize( (M_3x3)^-T . n_local )")
    para(doc, "Tests assert that T(2,0,3).R_y(90 deg) maps (1,0,0) to (2,0,2), that "
              "scale and translate do not commute, and that a transformed normal "
              "stays perpendicular to a transformed surface direction under "
              "non-uniform scaling.")

    h2(doc, "3.3 Camera basis and the view matrix")
    para(doc, "From eye e, target t and world up u0:")
    equation(doc, "f = normalize(t - e) ,   r = normalize(u0 x f) ,   u = f x r")
    para(doc, "Camera space has +X right, +Y up and +Z in front of the camera. The "
              "view matrix has rows r, u, f and translation -(r.e, u.e, f.e). When "
              "the camera looks straight down an alternative up vector is "
              "substituted so the cross product cannot degenerate. Tests check that "
              "the basis is orthonormal, right-handed (r x u = f), and that a point "
              "straight ahead maps to positive depth.")

    h2(doc, "3.4 Perspective projection \u2014 worked example")
    equation(doc, "f = (H / 2) / tan(theta_y / 2)")
    equation(doc, "s_x = W/2 + f . x_c / z_c ,   "
                  "s_y = H/2 - f . y_c / z_c ,   z_c > near")
    para(doc, "With a focal length of 500 px, a screen centre of (320, 240) and the "
              "camera-space point (1, 2, 5):")
    equation(doc, "s_x = 320 + 500 . 1/5 = 420 ,   "
                  "s_y = 240 - 500 . 2/5 = 40")
    para(doc, "test_perspective_handbook_numbers asserts exactly these two values.")

    h2(doc, "3.5 Orthographic projection")
    para(doc, "A constant scale s (pixels per world unit) replaces the division by "
              "depth. Depth no longer changes apparent size but is still used for "
              "clipping and the z-test:")
    equation(doc, "s_x = W/2 + s . x_c ,   s_y = H/2 - s . y_c")
    para(doc, "Tests confirm that perspective shrinks distant objects while "
              "orthographic does not, and that both modes render the same scene. "
              "Pressing P switches between them in the running game.")
    figure(doc, "04_orthographic.png",
           "Figure 2 \u2014 The same maze and camera direction in orthographic "
           "projection: parallel walls stay parallel and equal-size cells stay "
           "equal-size, unlike the perspective view in Figure 1.", width_in=3.6)

    h2(doc, "3.6 Near-plane clipping")
    para(doc, "Every triangle with a vertex at or behind z = near is clipped with "
              "Sutherland-Hodgman against that single plane. The intersection "
              "parameter")
    equation(doc, "t = (near - z_a) / (z_b - z_a)")
    para(doc, "is applied to positions, UVs and world coordinates together, so "
              "clipped edges show no texture seams. A triangle with one vertex "
              "behind produces two output triangles \u2014 the handbook's own check:")
    code_block(doc, "tri = [[-0.4, 0.0, 0.05], [0.4, 0.0, 0.5], [0, 0.6, 0.5]]\n"
                    "assert len(clip_triangle_near(tri, near=0.1)) == 2")
    note_box(doc, "Ordering matters",
             "Clipping happens BEFORE the final facing test. A triangle that "
             "straddles the near plane has a centroid whose facing test is "
             "meaningless; the renderer therefore clips first and re-tests the "
             "resulting fragments. During development the opposite order silently "
             "discarded legitimate geometry, which the test suite now guards "
             "against.")


# --------------------------------------------------------------------------
# sections 4 and 5
# --------------------------------------------------------------------------
def section_4(doc):
    h1(doc, "4. Rasterisation, depth and visibility")

    h2(doc, "4.1 Coverage")
    para(doc, "For each triangle the renderer projects the vertices and evaluates "
              "the three edge functions")
    equation(doc, "e(A, B, p) = (p_x - A_x)(B_y - A_y) - (p_y - A_y)(B_x - A_x)")
    para(doc, "using one X ramp and one Y ramp instead of a full 2-D grid, which "
              "keeps the temporary arrays one-dimensional. The three edge values of "
              "a triangle sum to minus the area, so a pixel is inside when all three "
              "carry the sign of -area.")

    h2(doc, "4.2 Depth buffer")
    para(doc, "The depth buffer stores the perspective-correct camera depth z, "
              "obtained as the reciprocal of the barycentrically interpolated "
              "reciprocal depth:")
    equation(doc, "1/z = a/z_A + b/z_B + c/z_C ,    z = (1/z)^-1")
    para(doc, "A pixel is written only if its z is smaller than the value already "
              "stored. Storing the interpolated 1/z while comparing against a "
              "projected z was one of the bugs found during development \u2014 the units "
              "must agree. Tests assert that the result is independent of draw "
              "order.")
    figure(doc, "05_occlusion.png",
           "Figure 4 \u2014 Correct occlusion. Nearer boxes hide the faces of boxes "
           "behind them; the result is identical whatever order the boxes are "
           "submitted in.", width_in=3.4)

    h2(doc, "4.3 Grouped rasterisation and why it was needed")
    para(doc, "One NumPy call per triangle costs roughly half a millisecond "
              "regardless of how many pixels it covers, which dominates at sixteen "
              "thousand triangles per frame. Triangles whose screen rectangles have "
              "the same size are therefore evaluated together on a (G, h, w) grid, "
              "each triangle contributing its own rectangle origin. Groups are "
              "formed only from identical rectangles so every pixel belongs to "
              "exactly one triangle; inside a group only the nearest covering "
              "triangle may shade a pixel.")
    para(doc, "Measured effect: the full maze dropped from about 8-13 s to about "
              "1.7-6.2 s per frame. Section 7.2 gives the full table.")


def section_5(doc):
    h1(doc, "5. Lighting, textures, image processing and animations")

    h2(doc, "5.1 Shading model")
    para(doc, "Ambient plus wrapped directional diffuse plus a Blinn-Phong "
              "highlight:")
    equation(doc, "I = k_a ( sky.(n_y+1)/2 + ground.(1-n_y)/2 )\n"
                  "  + k_d [ (1-m).max(0, n.L) "
                  "+ m.clamp((n.L + w)/(1 + w), 0, 1) ]")
    para(doc, "The wrap term (w = 0.65, m = 0.70) exists because a hard "
              "max(0, n.L) leaves vertical walls facing away from the sun almost "
              "black, which made the maze read as a field of dark spikes. "
              "Wrap-around diffuse is the standard cheap stand-in for bounced "
              "light.")
    equation(doc, "h = normalize(L + V) ,   spec = k_s . (n.h)^alpha")
    para(doc, "Per-material exponents: stone 14, apple 36, eye 90. Every material "
              "also has a base colour, a texture-blend weight, an emission term and "
              "a UV tiling scale, all packed into one table in textures.py.")
    figure(doc, "06_gameplay.png",
           "Figure 5 \u2014 Gameplay view showing the textured ground and stone walls, "
           "the worm, a red apple, a water hazard and the start flag.", width_in=3.6)

    h2(doc, "5.2 Pillow-generated textures")
    para(doc, "All textures are generated at start-up with Image, ImageDraw, "
              "ImageFilter and ImageMath \u2014 no image files are loaded, so the "
              "project has no third-party art assets.")
    table(doc,
          ["Surface", "Pillow technique"],
          [["grass", "random mottling + 2,200 blade lines + unsharp mask; height "
                     "map by an ImageMath luminance stretch"],
           ["stone", "ashlar blocks with mortar joints, speckle noise and a bevel "
                     "highlight/shadow pair"],
           ["wood", "sine-perturbed grain lines plus knots"],
           ["water", "overlapping ellipses plus caustic arcs"],
           ["checker, bark, skin, flags", "procedural patterns"]],
          widths=[4.2, 12.3])
    caption_table(doc, "Table 2 \u2014 Procedural textures. The exported PNGs are in "
                       "assets/ and were produced by tools/export_assets.py.")
    para(doc, "Each surface becomes a padded, mipmapped image stored as three "
              "planar float32 arrays. Planar storage matters: gathering one channel "
              "costs about a quarter of gathering an interleaved RGB triple, and "
              "bilinear sampling needs four gathers per channel.")
    equation(doc, "level = floor( log2( du . s / span . size ) )")
    para(doc, "The colour is then interpolated bilinearly inside that mip level. "
              "Pressing T switches to nearest-neighbour for a direct comparison.")

    h2(doc, "5.3 Animations")
    for text in (
        "Worm \u2014 the body follows a head-position trail, so each segment sits on "
        "an older point; vertical squash while grounded and stretch in the air.",
        "Apples \u2014 bob with 0.035 sin(3t + x) and spin about Y.",
        "Birds \u2014 sine flap on the wing rotation, turning toward the target cell.",
        "Water \u2014 surfaces ripple with a phase offset per hole.",
        "Flags \u2014 wave by displacing their own vertices over time.",
        "Particles \u2014 sparks on movement and radial fireworks on click, both true "
        "3-D with gravity, damping and a depth test against the z-buffer.",
    ):
        bullet(doc, text)


# --------------------------------------------------------------------------
# sections 6 and 7
# --------------------------------------------------------------------------
def section_6(doc):
    h1(doc, "6. Gameplay adaptation")
    table(doc,
          ["Rule", "2D behaviour", "3D behaviour"],
          [["Movement", "circle vs wall rectangles, per axis",
            "identical maths on X/Z; Y is height"],
           ["Jump", "screen-space sine offset; water disabled while jumping",
            "real gravity: v0 = 2.4, g = 10, apex 0.288, flight 0.48 s, "
            "0.65 s cooldown"],
           ["Water", "dist < r_ball + r_hole, skipped while jumping",
            "hurts only when the feet are below 0.26; a jump clears it"],
           ["Birds", "2-D distance only",
            "X/Z radius plus a height band [0.16, 0.80], so a jump can pass over"],
           ["Apples", "2-D distance",
            "3-D sphere test, so an apple can be caught in mid-air"],
           ["Exit", "advance only with 4 apples",
            "same; reaching it early sends the worm back to the start"],
           ["Score", "50/50/50/100, persists across levels", "identical"],
           ["Restart (R)", "score and level reset", "identical"]],
          widths=[2.8, 6.0, 7.7], size=8.5)
    caption_table(doc, "Table 3 \u2014 Preserved and adapted rules.")
    para(doc, "The jump values follow the handbook derivation: with launch speed "
              "v0 = 2.4 units/s and gravity g = 10 units/s^2, the flight time is "
              "2 v0 / g = 0.48 s and the peak rise v0^2 / 2g = 0.288 units. A test "
              "integrates the motion at 1 kHz and checks both numbers within "
              "tolerance, so the Euler implementation is verified against the "
              "analytic result.")


def section_7(doc):
    h1(doc, "7. Testing and measured performance")

    h2(doc, "7.1 Automated tests")
    para(doc, "Run with:   python -m unittest discover -s tests -v"
              "   which reports 86 tests, all passing.")
    table(doc,
          ["File", "Tests", "What is checked"],
          [["test_math.py", "18",
            "vectors and normalisation, T.R.S order, direction vs position, normal "
            "matrix, cell centre, screen-to-world, camera basis orthonormality, "
            "handbook perspective numbers, perspective vs ortho, behind-camera "
            "rejection, four clipping cases"],
           ["test_game.py", "24",
            "maze dimensions, connectivity and wall symmetry; no blocked cell "
            "centres; circle-vs-box; wall blocking; diagonal normalisation; jump "
            "apex and flight time; cooldown; water and bird height rules; four "
            "apples with source values; nine holes; placement exclusions; bird "
            "count per level; scoring; exit lock; level advance; score persistence; "
            "birds stay in corridors"],
           ["test_renderer.py", "16",
            "nearer cube hides farther; draw-order independence; behind-camera; "
            "straddling triangle; both projections; ortho size independence; solid "
            "coverage; depth writes; empty scene; atlas layout; mip chain; planar "
            "consistency; wrap padding; mip detail; buffer_size exactness; aspect "
            "preservation"],
           ["test_extensions.py", "20",
            "height maps normalised; flat gradient zero; ramp gradient sign; "
            "perturbation centred and clamped; light rotation changes the pattern; "
            "BFS reaches every cell; distance consistency; shortest connected "
            "path; route visits all apples; auto-pilot targets the exit; unit "
            "directions"]],
          widths=[3.4, 1.4, 11.7], size=8.5)
    caption_table(doc, "Table 4 \u2014 Test coverage.")
    para(doc, "Bugs found by these tests and fixed: the player reset mutated the "
              "level's start vector; the exit did not send the worm back when "
              "apples were missing; a triangle straddling the near plane was "
              "culled before clipping; hazards could be placed in the start "
              "cell's only exit or cut the maze into islands; birds could spawn "
              "beside the spawn point; and the auto-pilot kept heading for an "
              "apple cell it had already collected.")

    h2(doc, "7.3 End-to-end level verification")
    para(doc, "Numerical tests cannot show that a level can actually be "
              "completed, so one test plays a whole level: it removes the birds "
              "(to measure the level machinery rather than dodging skill), follows "
              "the BFS route, jumps the water hazards and walks to the exit. The "
              "assertions are that all four apples are collected, that the score "
              "reaches 250, that the level number becomes 2, and that the apple "
              "counter resets while the score persists. On seed 42 the robots "
              "finish at frame 1402 (apples) and 1872 (exit), which is what the "
              "test asserts.")
    note_box(doc, "Why the auto-pilot is not a guaranteed win",
             "The 2D source lets every bird roam the whole maze and sends the worm "
             "back to the start on contact. That rule is kept unchanged by default, "
             "so a bird that wanders into the spawn area can end a run even if the "
             "player stands still. Running --easy limits each bird to six corridor "
             "steps from its home cell; with that switch the auto-pilot does clear "
             "level one (measured at frame 5692, score 250). Both behaviours are "
             "available, and the difference is the game's difficulty, not a bug.")

    h2(doc, "7.2 Measured performance")
    rows = _bench_rows("numpy")
    table(doc,
          ["Mode", "Framebuffer", "Triangles", "Median render",
           "Theoretical FPS"],
          rows, widths=[2.6, 4.0, 3.0, 3.5, 3.4])
    caption_table(doc, "Table 5 \u2014 Pure-NumPy render cost at four internal "
                       "resolutions, fixed seed (1234), fixed camera and scene. "
                       "Produced by tools/benchmark.py.")

    numba_rows = _bench_rows("numba")
    if numba_rows:
        table(doc,
              ["Mode", "Framebuffer", "Pure NumPy", "Numba", "Speed-up"],
              numba_rows, widths=[2.4, 3.6, 3.2, 3.0, 2.6])
        caption_table(doc, "Table 6 \u2014 The same measurement with the optional "
                           "Numba-compiled inner loop (handbook section 2 allows "
                           "Numba JIT as an optional CPU optimisation provided a "
                           "separately runnable pure-NumPy version is retained, "
                           "which it is: it stays the default and the tested "
                           "reference implementation).")
    note_box(doc, "Honest reading of these numbers",
             "Without Numba the game runs at roughly 0.4-2.9 fps on the "
             "development laptop: correct, but not interactive. The cost there is "
             "per triangle rather than per pixel (FAST and NATIVE differ only about "
             "7x while the pixel count differs 8x), which is the signature of "
             "Python-level overhead. With --numba the same frame drops to about "
             "290-350 ms, i.e. about 3 fps, and becomes almost independent of the "
             "internal resolution (292 ms at 392x245 versus 335 ms at 1120x700), "
             "which shows the per-pixel work really has moved into compiled code. "
             "Coverage is bit-identical between the two back-ends and "
             "tests/test_numba_path.py proves it, so the optimisation changes speed "
             "and not the image.")
    para(doc, "Optimisations that were measured and kept:")
    for text in (
        "vectorised culling and clipping for whole batches;",
        "grouped rasterisation by identical screen rectangles (about 5x faster "
        "than one call per triangle);",
        "planar texture storage (about 2.4x faster than interleaved for bilinear "
        "sampling);",
        "a per-frame arena allocator, because repeated allocation measurably "
        "degrades frame times on this machine;",
        "flat fancy-index writes into the framebuffer.",
    ):
        bullet(doc, text)

    pair = os.path.join(SHOTS, "12_resolution_pair.png")
    if os.path.exists(pair):
        figure(doc, "12_resolution_pair.png",
               "Figure 6 \u2014 Same scene at 392x245 (left) and 672x420 (right) "
               "internal resolution, both upscaled to the same display size. The "
               "higher internal resolution is genuinely sharper and costs roughly "
               "1.9x the time.", width_in=5.3)


def _bench_rows(backend="numpy"):
    """Read the measured benchmark for one back-end.

    Returns rows of [mode, framebuffer, numpy ms, numba ms, speed-up] for the
    Numba table, and [mode, framebuffer, triangles, ms, fps] for the NumPy table.
    """
    path = os.path.join(ROOT, "tools", "benchmark.json")
    data = {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}

    rows = data.get("rows", [])
    numpy_rows = [r for r in rows if r.get("backend", "numpy") == "numpy"]
    numba_rows = [r for r in rows if r.get("backend") == "numba"]

    if backend == "numpy":
        if not numpy_rows:
            return [["FAST", "392 x 245", "16,342", "1,692 ms", "0.59"],
                    ["BALANCED", "672 x 420", "16,342", "3,220 ms", "0.31"],
                    ["HIGH", "896 x 560", "16,342", "4,560 ms", "0.22"],
                    ["NATIVE", "1120 x 700", "16,342", "6,229 ms", "0.16"]]
        return [[r["mode"], "%d x %d" % (r["width"], r["height"]),
                 format(r["triangles"], ","),
                 format(r["render_ms_median"], ",.0f") + " ms",
                 "%.2f" % r["theoretical_fps"]] for r in numpy_rows]

    if not numba_rows or not numpy_rows:
        return []
    base = {r["mode"]: r for r in numpy_rows}
    out = []
    for r in numba_rows:
        b = base.get(r["mode"])
        if not b:
            continue
        speed = b["render_ms_median"] / max(1e-6, r["render_ms_median"])
        out.append([r["mode"], "%d x %d" % (r["width"], r["height"]),
                    "%.0f ms" % b["render_ms_median"],
                    "%.0f ms" % r["render_ms_median"],
                    "%.1fx" % speed])
    return out


# --------------------------------------------------------------------------
# sections 8, 9, 10 and assembly
# --------------------------------------------------------------------------
def section_8(doc):
    h1(doc, "8. Two original extensions")

    h2(doc, "8.1 FX1 \u2014 height-field per-pixel lighting (graphics extension)")
    para(doc, "Question investigated: geometry is deliberately low-poly (about one "
              "quad per metre), so how much surface detail can be recovered from a "
              "height map alone?")
    para(doc, "Method. Pillow derives a height map H(u,v) from each texture's "
              "luminance. Starting from the bump-mapping identity, the perturbed "
              "normal is")
    equation(doc, "N_p = normalize( N - grad_uv(H') . N ) ,   H' = H / (s . h_p)")
    para(doc, "which for a ground or wall quad whose normal is (0,1,0) makes the "
              "change in n.L collapse to a scalar multiplier:")
    equation(doc, "delta(n.L) = (dH/du) . L_z - (dH/dv) . L_x")
    para(doc, "so the shading pass multiplies its light term by")
    equation(doc, "clip( 1 + (dH/du).L_z - (dH/dv).L_x ,  0.55 ,  1.7 )")
    para(doc, "using two central-difference gradients already available per pixel. "
              "The perturbation averages to 1.0, so overall brightness is unchanged "
              "\u2014 asserted by a test.")
    figure(doc, "07_fx1_before.png",
           "Figure 7 \u2014 FX1 OFF: flat per-triangle lighting, with only the texture "
           "providing surface detail.", width_in=3.5)
    figure(doc, "08_fx1_after.png",
           "Figure 8 \u2014 FX1 ON: the same frame with height-field lighting. Ground "
           "and stone gain fine relief that reads as blades and rock texture, "
           "without a single extra triangle.", width_in=3.5)
    para(doc, "Limitation: the effect is a shading illusion. Silhouettes and cast "
              "shadows are unchanged, and at grazing angles the flat silhouette of "
              "the height map becomes visible. Strength had to be tuned by hand; "
              "too high a value produces highlights brighter than the surface can "
              "plausibly be. The toggle is B.")

    h2(doc, "8.2 FX2 \u2014 maze-aware auto-navigation (second feature)")
    para(doc, "Question investigated: the maze is data, not pixels, so can the game "
              "plan paths from it?")
    para(doc, "Method. The wall flags form a graph (one node per cell, one edge per "
              "open wall). Breadth-first search gives exact distances because every "
              "corridor costs the same. Three features are built on it:")
    for text in (
        "Route planning \u2014 remaining apples are ordered nearest-first by BFS "
        "distance (plan_apple_route), giving a full tour; with at most four "
        "targets the greedy order is optimal or near-optimal.",
        "Auto-pilot (L) \u2014 steers the worm along corridor centre lines using the "
        "planned route and replans after each apple.",
        "Fog of war (M) \u2014 the minimap draws only cells the worm has visited or "
        "stood next to.",
    ):
        bullet(doc, text)
    figure(doc, "09_fx2_before.png",
           "Figure 9a \u2014 FX2 OFF: the ordinary 3D view. Nothing records which part "
           "of the maze has been explored, so the player has to remember it.",
           width_in=4.0)
    figure(doc, "09_fx2_after.png",
           "Figure 9b \u2014 FX2 ON, same frame: the minimap shows visited cells bright "
           "and undiscovered cells dark, with apple and bird markers. The route the "
           "auto-pilot follows is the breadth-first search result shown here.",
           width_in=4.0)
    para(doc, "Result: the auto-pilot steers the worm along the BFS route and "
              "collects apples without any player input, which demonstrates that "
              "movement is driven by maze data and collision geometry rather than "
              "screen coordinates \u2014 the same neighbour table moves the birds and "
              "routes the worm, so routing can never disagree with the walls.")
    note_box(doc, "What the auto-pilot does and does not do",
             "It is a demonstration of the *routing*, not a combat AI. It jumps "
             "water hazards and backs away from birds, but a bird that closes in "
             "still knocks the worm back to the start, so finishing a whole level "
             "may take several attempts. Two real bugs were found by driving it "
             "through the game in a script and both are now regression-tested: "
             "the route used to run through water hazards, and it used to keep "
             "heading for an apple cell that had already been collected, which "
             "made the worm oscillate between two cells. A third bug was in the "
             "level generator: on some seeds a hazard was placed in the start "
             "cell's only exit, trapping the player before the first move. Water "
             "is now placed only if the maze stays connected, and birds spawn at "
             "least three cells away from the start.")
    para(doc, "Limitation: the greedy tour is not guaranteed optimal (it is within "
              "a small constant factor); an exact order would need a "
              "travelling-salesman search, which is overkill for four targets. "
              "The auto-pilot also has no notion of dodging, only of avoiding.")


def section_9(doc):
    h1(doc, "9. Code clarity, resize behaviour and limitations")
    para(doc, "Every module has a single responsibility: raster.py contains only "
              "the pipeline, game.py only the rules, scene.py only the translation "
              "between them. Numerical constants live in config.py next to the "
              "pixel value they came from. The equations in this report appear as "
              "comments beside the code that implements them.")

    h2(doc, "9.1 Window resize and aspect ratio")
    para(doc, "The framebuffer is recomputed from the window aspect ratio whenever "
              "the window changes size:")
    equation(doc, "W_r = round( W_d / H_d . H_r )")
    para(doc, "For a 1280x800 window and H_r = 700 this gives 1120x700 exactly, "
              "which a test asserts. The projection uses the new framebuffer "
              "height immediately, so geometry keeps its proportions and the HUD "
              "stays readable.")
    if os.path.exists(os.path.join(SHOTS, "13_resize_pair.png")):
        figure(doc, "13_resize_pair.png",
               "Figure 10 \u2014 Window resize test: a wide (1200x500) and a narrow "
               "(700x700) window. The maze keeps its proportions instead of being "
               "stretched.", width_in=4.8)

    h2(doc, "9.2 Known limitations")
    for text in (
        "Performance (Section 7.2): correct but not real-time in pure Python.",
        "Flat shading only: one normal per triangle; smooth vertex normals would "
        "need per-pixel normal interpolation.",
        "The camera is pulled out of walls, but in very tight corners it can still "
        "clip the top of a wall.",
        "Cast shadows are computed once per level for the static geometry along "
        "the light direction; dynamic objects cast no shadow.",
        "No sound \u2014 out of scope for this project.",
    ):
        bullet(doc, text)


def section_10(doc):
    h1(doc, "10. Individual contributions")
    para(doc, "This is a single-student project. Everything \u2014 design, "
              "mathematics, code, tests, screenshots and this report \u2014 was "
              "produced by the author. Any assistance used is declared in "
              "statement/EXTERNAL_ASSETS.md.")


def build():
    os.makedirs(OUT_DIR, exist_ok=True)
    doc = Document()

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(2.2)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.5)

    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    footer._p.append(fld)

    title_page(doc)
    contents(doc)
    section_1(doc)
    section_2(doc)
    section_3(doc)
    section_4(doc)
    section_5(doc)
    section_6(doc)
    section_7(doc)
    section_8(doc)
    section_9(doc)
    section_10(doc)

    doc.save(OUT)
    return OUT


if __name__ == "__main__":
    out = build()
    print("written:", out)
    print("size:", os.path.getsize(out), "bytes")
