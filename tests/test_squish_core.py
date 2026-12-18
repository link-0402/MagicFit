"""Headless tests for the Squish tool's engine (`magic_fit.squishing`).

Run from the repository root:
    blender -b --factory-startup --python tests/test_squish_core.py
"""

import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = os.path.join(ROOT, "deps")
if os.path.isdir(DEPS):
    sys.path.insert(0, DEPS)
sys.path.insert(0, ROOT)

from magic_fit import squishing  # noqa: E402

FAILURES = []
# The skin: a gentle hill, `STEP` between its vertices. The clothing floats `GAP` over it.
SAG, STEP, GAP = 0.1, 0.005, 0.002
# How far the clothing is pressed in, and the default Bulge Width.
PRESS, WIDTH = 0.005, 0.07
DOWN = np.array([0.0, 0.0, -PRESS])


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


def grid_tris(index):
    """Triangles of a grid whose vertex at (column, row) is ``index[column, row]``, facing +Z when columns
    run along X and rows along Y."""
    a, b = index[:-1, :-1].ravel(), index[1:, :-1].ravel()
    c, d = index[1:, 1:].ravel(), index[:-1, 1:].ravel()
    return np.concatenate((np.stack((a, b, c), axis=1), np.stack((a, c, d), axis=1)))


def edges_of(tris):
    edges = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    return np.unique(np.sort(edges, axis=1), axis=0)


def sheet(x0, x1, y0, y1, step=STEP, height=0.0):
    """A sheet on the hill, ``height`` over it, from (x0, y0) to (x1, y1): positions and triangles."""
    xs = np.linspace(x0, x1, round((x1 - x0) / step) + 1)
    ys = np.linspace(y0, y1, round((y1 - y0) / step) + 1)
    co = np.array([(x, y, height - SAG * (x * x + y * y)) for x in xs for y in ys])
    return co, grid_tris(np.arange(len(co)).reshape(len(xs), len(ys)))


def skin(half=0.25, step=STEP):
    return sheet(-half, half, -half, half, step)


def square(half=0.05, step=0.006, height=GAP):
    return sheet(-half, half, -half, half, step, height)


def joined(*meshes):
    """Positions and triangles of the meshes (pairs of them) put together."""
    co, tris, first = [], [], 0
    for mesh_co, mesh_tris in meshes:
        co.append(mesh_co)
        tris.append(mesh_tris + first)
        first += len(mesh_co)
    return np.concatenate(co), np.concatenate(tris)


def squished(body, cloth=None, selected=None, movable=None, **options):
    """A `squishing.SquishMove` of ``body`` and ``cloth`` (positions and triangles each) with the clothing
    selected, or the vertices ``selected`` (of both, the body's first). Returns (the move, the body's vertex
    count, the positions)."""
    n = len(body[0])
    co, tris = joined(body, cloth) if cloth is not None else body
    if selected is None:
        selected = np.arange(len(co)) >= n
    if movable is None:
        movable = np.ones(len(co), dtype=bool)
    return squishing.SquishMove(co, edges_of(tris), tris, selected, movable, n, **options), n, co


def moved(move, n, co, translation=DOWN):
    """How far each of the body's vertices goes."""
    return move.positions(translation, np.arange(n)) - co[:n]


def normal_part(move, n, translation=DOWN):
    """How far each of the body's vertices goes when it goes with the clothing over it: the move's part along
    the skin's (smoothed) normal."""
    normals = move.normals[move.weld[:n]]
    return (normals @ translation)[:, None] * normals


def beside(co, half=0.05):
    """How far each point lies beside the square of clothing, seen from above (0 under it)."""
    return np.linalg.norm(np.maximum(np.abs(co[:, :2]) - half, 0.0), axis=1)


def turned(co, tris, went):
    """How many triangles face the other way after their vertices went ``went``."""
    def normals(points):
        a, b, c = (points[tris[:, k]] for k in range(3))
        return np.cross(b - a, c - a)
    return int((np.einsum("ij,ij->i", normals(co), normals(co + went)) <= 0.0).sum())


def test_press_and_bulge():
    body = skin()
    move, n, co = squished(body, square())
    went = moved(move, n, co)
    d = went[:, 2]
    off = beside(co[:n])
    under = np.linalg.norm(co[:n, :2], axis=1) < 0.04
    check(np.abs(went[under] - normal_part(move, n)[under]).max() < 1e-12 and np.abs(went[under] - DOWN).max() < 1e-4,
          "the skin under the clothing goes in with it, all the way along its normal")
    row = (np.abs(co[:n, 1]) < STEP / 2) & (co[:n, 0] > 0.05)
    peak = off[row][np.argmax(d[row])]
    check(0.5 * PRESS < d.max() < 1.2 * PRESS and 0.2 * WIDTH < peak < 0.7 * WIDTH,
          "the skin next to it bulges out: {:.1f} mm at {:.0f} mm from the edge".format(d.max() * 1000, peak * 1000))
    check(np.abs(went[off > 1.6 * WIDTH]).max() == 0.0 and np.abs(d[off > WIDTH]).max() < 0.1 * d.max(),
          "the bulge is gone a Bulge Width from the clothing, and the skin far off stays put")
    area = STEP * STEP
    pressed, bulged = -d[d < 0].sum() * area, d[d > 0].sum() * area
    check(0.9 < bulged / pressed < 1.1, "what is pressed in comes out again: {:.1f} cm3 in, {:.1f} cm3 out".format(
        pressed * 1e6, bulged * 1e6))
    check(turned(co[:n], body[1], went) == 0, "no triangle of the skin turns over")
    cloth = np.arange(n, len(co))
    check(np.abs(move.positions(DOWN, cloth) - co[cloth] - DOWN).max() < 1e-12, "the clothing moves as it is told")


def test_moving_back():
    move, n, co = squished(skin(), square())
    everything = np.arange(len(co))
    there = move.positions(DOWN, everything) - co
    check(np.array_equal(move.positions(np.zeros(3), everything), co), "no move: every vertex where it was")
    check(np.abs(move.positions(-DOWN, everything) - co + there).max() < 1e-12,
          "moving out does the opposite of moving in: the skin under the clothing comes out, the bulge goes in")
    check(np.abs(move.positions(2.0 * DOWN, everything) - co - 2.0 * there).max() < 1e-12, "twice as far: twice as much")
    check(set(np.flatnonzero(np.abs(there).max(axis=1) > 0.0)) <= set(move.indices.tolist()),
          "indices lists every vertex that moves")


def test_sideways_move():
    body = skin()
    move, n, co = squished(body, square())
    aside = np.array([PRESS, 0.0, 0.0])
    went = moved(move, n, co, aside)
    under = np.linalg.norm(co[:n, :2], axis=1) < 0.04
    check(np.abs(went[under] - normal_part(move, n, aside)[under]).max() < 1e-12 and np.abs(went).max() < 0.0001,
          "clothing moved along the skin slides over it: no skin goes along ({:.3f} mm at most)".format(
              np.abs(went).max() * 1000))
    far = moved(move, n, co, 3.0 * aside)
    check(turned(co[:n], body[1], far) == 0, "nor folds, 15 mm along")
    slanted = aside + DOWN
    went = moved(move, n, co, slanted)
    check(np.abs(went[under] - normal_part(move, n, slanted)[under]).max() < 1e-12 and
          np.abs(went[under] - DOWN).max() < 0.0001,
          "a slanted move presses the skin under it in by the part along its normal ({:.2f} mm sideways at most)".format(
              np.abs(went[under, :2]).max() * 1000))


def test_edge_follows_the_clothing():
    # The clothing's edge lies between two rows of the skin.
    cloth = sheet(-0.05, 0.0525, -0.05, 0.05, 0.0025, GAP)
    move, n, co = squished(skin(), cloth)
    d = moved(move, n, co)[:, 2]
    middle = np.abs(co[:n, 1]) < STEP / 2
    at = {round(x * 1000): value for x, value in zip(co[:n][middle, 0], d[middle])}
    check(abs(at[50] + PRESS) < 2e-6, "the last row under the clothing goes all the way")
    check(-PRESS < at[55] < -0.3 * PRESS, "the row just beside its edge goes part of the way ({:.1f} of {:.0f} mm)".format(
        -at[55] * 1000, PRESS * 1000))
    check(at[55] < at[60] < at[65], "and the skin rises from there")


def test_unselected_clothing_rides():
    strip = sheet(0.06, 0.10, -0.03, 0.03, 0.004, GAP)
    body = skin()
    cloth_co, cloth_tris = joined(square(), strip)
    n = len(body[0])
    selected = np.zeros(n + len(cloth_co), dtype=bool)
    selected[n:n + len(square()[0])] = True
    move, n, co = squished(body, (cloth_co, cloth_tris), selected)
    rider = np.arange(n + len(square()[0]), len(co))
    rode = (move.positions(DOWN, rider) - co[rider])[:, 2]
    d = moved(move, n, co)[:, 2]
    check(rode.max() > 0.001, "clothing that isn't moved goes out with the bulge under it ({:.1f} mm)".format(
        rode.max() * 1000))
    # As far as the skin around each of its vertices does.
    off = 0.0
    for point, went in zip(co[rider], rode):
        around = d[np.linalg.norm(co[:n, :2] - point[:2], axis=1) < 1.5 * STEP]
        off = max(off, around.min() - went, went - around.max())
    check(off < 0.0001, "as far as the skin does, so the skin doesn't run through it (off by {:.2f} mm)".format(
        max(off, 0.0) * 1000))


def test_proportional():
    # With a vertex over the middle of the skin.
    cloth = square(step=0.005)
    body = skin()
    n = len(body[0])
    selected = np.zeros(n + len(cloth[0]), dtype=bool)
    selected[n + np.argmin(np.linalg.norm(cloth[0][:, :2], axis=1))] = True
    move, n, co = squished(body, cloth, selected, proportional_size=0.04)
    d = moved(move, n, co)[:, 2]
    row = np.abs(co[:n, 1]) < STEP / 2
    at = {round(x * 1000): value for x, value in zip(co[:n][row, 0], d[row])}
    check(move.size == 0.04 and abs(at[0] + PRESS) < 1e-7, "proportional editing: the skin under the selection goes all the way")
    check(-0.9 * PRESS < at[20] < -0.1 * PRESS, "the skin under the clothing around it part of the way ({:.1f} mm)".format(
        -at[20] * 1000))
    check(at[45] > 0.0, "and the skin under the clothing it doesn't reach bulges out")
    move.set_proportional(None)
    d = moved(move, n, co)[:, 2]
    row_d = {round(x * 1000): value for x, value in zip(co[:n][row, 0], d[row])}
    check(move.size is None and row_d[0] < -0.9 * PRESS and row_d[20] > -0.1 * PRESS,
          "without it, only the skin under the selected vertex goes in ({:.1f} mm, {:.2f} mm at 2 cm from it)".format(
              -row_d[0] * 1000, -row_d[20] * 1000))


def test_hidden_skin_stays():
    body = skin()
    n = len(body[0])
    movable = np.ones(n + len(square()[0]), dtype=bool)
    hidden = np.flatnonzero((body[0][:, 0] > 0.03) & (body[0][:, 0] < 0.08))
    movable[hidden] = False
    move, n, co = squished(body, square(), movable=movable)
    went = moved(move, n, co)
    check(np.abs(went[hidden]).max() == 0.0, "hidden skin stays where it is, under the clothing too")
    rest = np.linalg.norm(co[:n, :2] + [0.02, 0.0], axis=1) < 0.02
    check(np.abs(went[rest] - normal_part(move, n)[rest]).max() < 1e-12,
          "the rest of the skin under the clothing still goes with it")
    move, n, co = squished(body, square(), movable=movable, fade_distance=0.03)
    d = moved(move, n, co)[:, 2]
    row = np.abs(co[:n, 1]) < STEP / 2
    at = {round(x * 1000): value for x, value in zip(co[:n][row, 0], d[row])}
    check(-0.6 * PRESS < at[20] < -0.05 * PRESS and abs(at[-30] + PRESS) < 1e-6,
          "Fade at Hidden: skin near the hidden part goes less far ({:.1f} mm), skin away from it all the way".format(
              -at[20] * 1000))


def test_selected_skin_stays():
    body = skin()
    selected = np.linalg.norm(body[0][:, :2], axis=1) < 0.03
    move, n, co = squished(body, selected=selected)
    check(not len(move.indices) and np.abs(moved(move, n, co)).max() == 0.0,
          "selected skin doesn't move by itself: only the clothing moves it")


def test_bulge_and_width():
    peaks = {}
    for label, options in (("none", dict(bulge=0.0)), ("kept", {}), ("twice", dict(bulge=2.0)),
                           ("narrow", dict(width=0.05)), ("wide", dict(width=0.10))):
        move, n, co = squished(skin(), square(), **options)
        d = moved(move, n, co)[:, 2]
        row = (np.abs(co[:n, 1]) < STEP / 2) & (co[:n, 0] > 0.05)
        peaks[label] = (d.max(), beside(co[:n])[row][np.argmax(d[row])])
    check(peaks["none"][0] < 0.4 * peaks["kept"][0], "Bulge 0: hardly a bulge ({:.1f} mm, {:.1f} mm at 1)".format(
        peaks["none"][0] * 1000, peaks["kept"][0] * 1000))
    check(1.6 < peaks["twice"][0] / peaks["kept"][0] < 2.4, "Bulge 2: twice the bulge ({:.1f} mm)".format(
        peaks["twice"][0] * 1000))
    check(peaks["narrow"][0] > 1.5 * peaks["wide"][0] and peaks["narrow"][1] < peaks["wide"][1],
          "a narrow Bulge Width makes a higher bulge closer to the clothing ({:.1f} mm at {:.0f} mm, wide: {:.1f} mm at "
          "{:.0f} mm)".format(peaks["narrow"][0] * 1000, peaks["narrow"][1] * 1000, peaks["wide"][0] * 1000,
                              peaks["wide"][1] * 1000))


def test_split_seam():
    whole, n, co = squished(skin(), square())
    expected = moved(whole, n, co)
    # The same skin in two pieces that meet at x = 2 cm, under the clothing.
    left, right = sheet(-0.25, 0.02, -0.25, 0.25), sheet(0.02, 0.25, -0.25, 0.25)
    for label, lift, options in (("split", 0.0, {}), ("split wider than the weld", 5e-5, dict(weld_distance=1e-4))):
        right_co = right[0] + [0.0, 0.0, lift]
        body = joined(left, (right_co, right[1]))
        move, n, co = squished(body, square(), **options)
        went = moved(move, n, co)
        seam = np.flatnonzero(np.abs(co[:n, 0] - 0.02) < 1e-9)
        pairs = seam.reshape(2, -1)
        check(len(seam) == 2 * 101 and np.abs(went[pairs[0]] - went[pairs[1]]).max() < 1e-12,
              "a {:s} seam in the skin stays closed".format(label))
        # Against the skin in one piece, vertex by vertex.
        order = np.lexsort((whole.start[:len(expected), 1], whole.start[:len(expected), 0]))
        one = np.lexsort((co[:n, 1], co[:n, 0]))
        one = one[np.concatenate(([True], np.any(np.abs(np.diff(co[one, :2], axis=0)) > 1e-9, axis=1)))]
        off = np.abs(went[one] - expected[order]).max()
        check(off < (1e-6 if not lift else 2e-5),
              "and the skin squishes as it does in one piece (off by {:.1e} m)".format(off))


def test_layers():
    inner, outer = square(height=0.001), square(height=0.003)
    body = skin()
    n = len(body[0])
    cloth = joined(inner, outer)
    selected = np.zeros(n + len(cloth[0]), dtype=bool)
    selected[n + len(inner[0]):] = True
    move, n, co = squished(body, cloth, selected)
    went = moved(move, n, co)
    under = np.linalg.norm(co[:n, :2], axis=1) < 0.04
    check(np.abs(went[under] - normal_part(move, n)[under]).max() < 1e-12,
          "a layer that isn't moved isn't in the way of one that is")
    lining = n + np.flatnonzero(np.linalg.norm(inner[0][:, :2], axis=1) < 0.04)
    rode = move.positions(DOWN, lining) - co[lining]
    nearest = np.argmin(np.linalg.norm(co[:n, None, :2] - co[None, lining, :2], axis=2), axis=0)
    off = np.abs(rode - went[nearest]).max()
    check(off < 2e-5, "and goes in with the skin, between the two (off by {:.3f} mm)".format(off * 1000))


def lined(half=0.05, step=0.006):
    """Clothing of two layers on the hill, a lining 1 mm over it and a shell 3 mm over it, sewn together along
    their rim: positions and triangles, the lining's vertices first."""
    lining, shell = square(half, step, 0.001), square(half, step, 0.003)
    count = len(lining[0])
    side = round(count ** 0.5)
    index = np.arange(count).reshape(side, side)
    rim = np.concatenate((index[0, :-1], index[:-1, -1], index[-1, :0:-1], index[:0:-1, 0]))
    a, b = rim, np.roll(rim, -1)
    sewn = np.concatenate((np.stack((a, b, b + count), axis=1), np.stack((a, b + count, a + count), axis=1)))
    co, tris = joined(lining, shell)
    return co, np.concatenate((tris, sewn))


def test_layers_sewn_together():
    # One vertex of one layer selected, 2 cm from the rim: along the mesh the other layer lies farther off (around
    # the rim), so proportional editing takes it less far than the layer over or under it.
    body, cloth = skin(), lined()
    n, count = len(body[0]), len(cloth[0]) // 2
    at = np.argmin(np.linalg.norm(cloth[0][:count, :2] - [-0.03, 0.0], axis=1))
    depth = 2.0 * PRESS
    for label, first, options, control in (
            ("the shell pressed", count, dict(press=True), np.array([depth, 0.0, 0.0])),
            ("the shell moved", count, {}, 2.0 * DOWN),
            ("the lining pressed", 0, dict(press=True), np.array([depth, 0.0, 0.0])),
    ):
        selected = np.zeros(n + 2 * count, dtype=bool)
        selected[n + first + at] = True
        move, n, co = squished(body, cloth, selected, proportional_size=0.06, **options)
        share = move.move.share[n:].reshape(2, count)
        check(np.abs(share[1] - share[0]).max() > 0.5 and share.max(axis=1).min() > 0.5,
              "{}: along the mesh, the other layer takes up to {:.2f} less of the move".format(
                  label, np.abs(share[1] - share[0]).max()))
        went = moved(move, n, co, control)[:, 2]
        lining, shell = (move.positions(control, np.arange(n, len(co))) - co[n:])[:, 2].reshape(2, count)
        apart = np.abs(shell - lining).max()
        # At the rim near the selection, the falloff still takes the lining a little less far: it lies 2 mm farther.
        check(apart < 0.001, "the lining goes with the shell over it, in or out ({:.2f} mm apart at most, with 2 mm "
              "between them and {:.0f} mm pressed)".format(apart * 1000, depth * 1000))
        # As far as the skin around each of the lining's vertices does.
        off = 0.0
        for point, layer in zip(co[n:n + count], lining):
            around = went[np.linalg.norm(co[:n, :2] - point[:2], axis=1) < 1.5 * STEP]
            off = max(off, around.min() - layer, layer - around.max())
        check(off < 0.0005, "and the skin with the lining, so nothing runs through anything (off by {:.2f} mm, with "
              "1 mm between them)".format(max(off, 0.0) * 1000))
        check(max(shell.min(), lining.min()) < -0.9 * depth and min(shell.max(), lining.max()) > 0.0005,
              "under the selection they go in all the way, beyond the falloff out with the bulge ({:.1f} mm)".format(
                  shell.max() * 1000))


def test_other_side_untouched():
    top = skin(0.15)
    bottom_co = top[0] - [0.0, 0.0, 0.02]
    body = joined(top, (bottom_co, top[1][:, ::-1]))
    move, n, co = squished(body, square())
    went = moved(move, n, co)
    half = len(top[0])
    check(np.abs(went[half:]).max() == 0.0 and np.abs(went[:half]).max() > 0.004,
          "skin on the far side of something thin is left alone")


def test_seam_with_a_hidden_side():
    # Clothing beside the pressed square, split along x = 8 cm, with the far piece hidden.
    near_piece = sheet(0.06, 0.08, -0.03, 0.03, 0.004, GAP)
    far_piece = sheet(0.08, 0.10, -0.03, 0.03, 0.004, GAP)
    body = skin()
    cloth = joined(square(), near_piece, far_piece)
    n = len(body[0])
    first = n + len(square()[0])
    selected = np.zeros(n + len(cloth[0]), dtype=bool)
    selected[n:first] = True
    movable = np.ones(len(selected), dtype=bool)
    movable[first + len(near_piece[0]):] = False
    move, n, co = squished(body, cloth, selected, movable)
    piece = np.arange(first, first + len(near_piece[0]))
    rode = move.positions(DOWN, piece) - co[piece]
    seam = np.abs(co[piece, 0] - 0.08) < 1e-9
    check(seam.sum() == 16 and np.abs(rode[seam]).max() == 0.0,
          "clothing on a seam with a hidden piece stays with it")
    check(rode[~seam, 2].max() > 0.001, "the rest of that clothing still rides on the bulge ({:.1f} mm)".format(
        rode[~seam, 2].max() * 1000))


def test_skin_selected_with_the_clothing():
    # Proportional editing with a skin vertex selected too.
    body, cloth = skin(), square()
    n = len(body[0])
    clothing = np.arange(n + len(cloth[0])) >= n
    selected = clothing.copy()
    selected[np.argmin(np.linalg.norm(body[0][:, :2] - [0.03, 0.0], axis=1))] = True
    plain, n, co = squished(body, cloth, clothing, proportional_size=0.04)
    move, n, co = squished(body, cloth, selected, proportional_size=0.04)
    everything = np.arange(len(co))
    check(np.array_equal(move.positions(DOWN, everything), plain.positions(DOWN, everything)),
          "a skin vertex selected along with the clothing changes nothing")


def test_skin_welded_to_the_clothing():
    # Clothing made of the skin's own vertices (welded to them), its middle vertex selected, and a proportional
    # falloff that reaches 3 cm past it along the skin.
    body, cloth = skin(), sheet(-0.05, 0.05, -0.05, 0.05)
    n = len(body[0])
    selected = np.zeros(n + len(cloth[0]), dtype=bool)
    selected[n + np.argmin(np.linalg.norm(cloth[0][:, :2], axis=1))] = True
    move, n, co = squished(body, cloth, selected, proportional_size=0.08)
    aside = np.array([PRESS, 0.0, 0.0])
    went = moved(move, n, co, aside)
    rode = move.positions(aside, np.arange(n, len(co))) - co[n:]
    twin = np.argmin(np.linalg.norm(co[n:, None, :2] - co[None, :n, :2], axis=2), axis=1)
    check(np.abs(went[twin] - rode).max() < 1e-9 and np.abs(rode[:, 0]).max() > 0.9 * PRESS,
          "skin welded to the clothing goes with it, along the skin too, so the seam stays closed")
    past = (beside(co[:n]) > 0.005) & (beside(co[:n]) < 0.03)
    # The seam takes the skin next to it along a little (left behind, it folds); the falloff itself doesn't run on,
    # as the skin without the sheet shows.
    check(np.abs(went[past]).max() < 0.1 * PRESS,
          "the skin past the clothing is taken along only a little by the seam ({:.3f} mm at most)".format(
              np.abs(went[past]).max() * 1000))
    missing = squishing.dependencies.missing
    squishing.dependencies.missing = lambda: ["SciPy"]
    try:
        alone, n, co = squished(body, cloth, selected, proportional_size=0.08)
    finally:
        squishing.dependencies.missing = missing
    check(not moved(alone, n, co, aside)[past].any(),
          "the proportional falloff doesn't run on along the skin past the clothing")


def ball(radius=0.1, count=64):
    theta = np.linspace(0.0, np.pi, count + 1)
    phi = np.linspace(0.0, 2.0 * np.pi, 2 * count + 1)
    co = radius * np.array([(np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)) for t in theta for p in phi])
    return co, grid_tris(np.arange(len(co)).reshape(len(theta), len(phi)))


def patch(radius=0.1, half=0.04):
    """A patch of clothing on the front (-Y) of the ball."""
    xs = np.linspace(-half, half, 21)
    out = np.array([(x, -radius, z) for x in xs for z in xs])
    out *= (radius + GAP) / np.linalg.norm(out, axis=1)[:, None]
    return out, grid_tris(np.arange(len(out)).reshape(len(xs), len(xs)))


def volume(co, tris):
    a, b, c = (co[tris[:, k]] for k in range(3))
    return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0


def test_facing_skin_untouched():
    # Two thighs: a second ball, whose skin faces the clothing on the first from 13 mm away.
    first = ball()
    second = (first[0] + [0.0, -0.215, 0.0], first[1])
    move, n, co = squished(joined(first, second), patch())
    went = moved(move, n, co, np.array([0.0, PRESS, 0.0]))
    half = len(first[0])
    check(np.abs(went[:half]).max() > 0.004 and np.abs(went[half:]).max() == 0.0,
          "skin that faces the clothing from the other side (the other thigh) is left alone (it moves {:.2f} mm)".format(
              np.abs(went[half:]).max() * 1000))


def test_clothing_around_another_part():
    # A finger in a glove, 25 mm in front of the ball: the ball's skin looks at the glove's near side from the other
    # side, and the glove's far side, which faces the ball's way, lies behind the finger.
    body, (finger, finger_tris) = ball(), ball(0.0075, 16)
    middle = np.array([0.0, -0.1325, 0.0])
    glove = (finger * (0.0075 + GAP) / 0.0075 + middle, finger_tris)
    move, n, co = squished(joined(body, (finger + middle, finger_tris)), glove)
    went = moved(move, n, co, np.array([0.0, PRESS, 0.0]))
    half = len(body[0])
    check(np.abs(went[half:]).max() > 0.004 and np.abs(went[:half]).max() == 0.0,
          "clothing all around another part (a gloved finger) moves that part's skin only ({:.2f} mm on the "
          "ball)".format(np.abs(went[:half]).max() * 1000))


def test_volume_of_a_closed_body():
    body = ball()
    cloth = patch()
    push = np.array([0.0, PRESS, 0.0])
    before = volume(*body)
    lost = {}
    for label, options in (("kept", {}), ("none", dict(bulge=0.0))):
        move, n, co = squished(body, cloth, **options)
        lost[label] = before - volume(co[:n] + moved(move, n, co, push), body[1])
    check(lost["none"] > 15e-6, "Bulge 0 on a ball: the dent takes {:.1f} cm3 out of it".format(lost["none"] * 1e6))
    check(abs(lost["kept"]) < 0.15 * lost["none"], "Bulge 1: the ball keeps its volume ({:+.1f} cm3)".format(
        -lost["kept"] * 1e6))


def one_after_another(body, cloth, moves, **options):
    """``moves`` of the clothing made one after another as the operator makes them: each worked out on where the
    meshes were before the moves that left them where they are (`squishing.Memory`). Returns the positions before
    the first move, after each move, and whether each move slid the clothing along the skin."""
    n = len(body[0])
    co, tris = joined(body, cloth)
    edges = edges_of(tris)
    selected = np.arange(len(co)) >= n
    movable = np.ones(len(co), dtype=bool)
    memory = squishing.Memory()
    now, after, slid = co, [], []
    for translation in moves:
        move = squishing.SquishMove(now, edges, tris, selected, movable, n, rest=memory.start("meshes", now),
                                    **options)
        now = move.positions(translation, np.arange(len(co)))
        slid.append(move.slides(translation))
        memory.moved(now, afresh=slid[-1])
        after.append(now)
    return co, after, slid


def test_moving_back_in_moves_of_their_own():
    body, cloth = ball(), patch()
    n = len(body[0])
    push = np.array([0.0, PRESS, 0.0])
    co, (there, back), slid = one_after_another(body, cloth, (push, -push))
    check(not any(slid) and np.abs(there[:n] - co[:n]).max() > 0.004 and np.abs(back - co).max() < 1e-12,
          "a move of its own back gives the start again ({:.1e} mm off)".format(np.abs(back - co).max() * 1000))
    co, after, slid = one_after_another(body, cloth, (push, push, -0.5 * push, -1.5 * push))
    check(not any(slid) and np.abs(after[1] - co).max() > 0.008 and np.abs(after[-1] - co).max() < 1e-12,
          "in twice and back in two other steps: the start again ({:.1e} mm off)".format(
              np.abs(after[-1] - co).max() * 1000))


def test_press_after_a_slide():
    # A smaller patch, slid up past where it was.
    body, cloth = ball(), patch(half=0.02)
    n = len(body[0])
    press, slide = np.array([0.0, PRESS, 0.0]), np.array([0.0, 0.0, 0.05])
    co, (_pressed, slid_to, again), slid = one_after_another(body, cloth, (press, slide, press))
    check(slid == [False, True, False], "a move along the skin slides the clothing, a press doesn't ({})".format(slid))
    out = co[:n] / np.linalg.norm(co[:n], axis=1)[:, None]
    depth = -np.einsum("ij,ij->i", again[:n] - slid_to[:n], out)
    middle = again[n:].mean(axis=0)
    here = np.argmin(np.linalg.norm(out - middle / np.linalg.norm(middle), axis=1))
    there = np.argmin(np.linalg.norm(out - np.array([0.0, -1.0, 0.0]), axis=1))
    check(depth[here] > 0.7 * PRESS and depth[there] < 0.2 * PRESS,
          "a press after a slide dents the skin where the clothing is ({:.2f} mm), not where it was ({:+.2f} "
          "mm)".format(depth[here] * 1000, depth[there] * 1000))


def test_zigzag_adds_up_to_a_slide():
    # On the hill, in and out by 10 mm while going 8 mm along each move: no move alone slides, but each two together
    # go 16 mm along the skin (more than the bulge dies away over) and not in at all.
    body, cloth = skin(), square(half=0.02, step=0.005)
    n = len(body[0])
    zigzag = [np.array([0.008, 0.0, -0.01 if k % 2 == 0 else 0.01]) for k in range(10)]
    co, after, slid = one_after_another(body, cloth, zigzag + [DOWN])
    check(slid == [False, True] * 5 + [False],
          "moves that go along the skin and in and back out add up to a slide ({})".format(slid))
    depth = after[-2][:n, 2] - after[-1][:n, 2]
    here = np.argmin(np.linalg.norm(co[:n, :2] - after[-1][n:, :2].mean(axis=0), axis=1))
    there = np.argmin(np.linalg.norm(co[:n, :2], axis=1))
    check(depth[here] > 0.7 * PRESS and depth[there] < 0.2 * PRESS,
          "a press after them dents the skin where the clothing is ({:.2f} mm), not where it was ({:+.2f} mm)".format(
              depth[here] * 1000, depth[there] * 1000))
    # In with a drift of 5 mm along the skin, most of the way out (now more along than in), then back to the start.
    co, after, slid = one_after_another(body, cloth, [np.array([0.005, 0.0, -0.01]), np.array([0.0, 0.0, 0.006]),
                                                      np.array([-0.005, 0.0, 0.004])])
    check(np.abs(after[-1] - co).max() < 1e-9,
          "a way back to the start that drifts a little gives the start ({:.1e} mm off, slides {})".format(
              np.abs(after[-1] - co).max() * 1000, slid))


def band(radius=0.1, half=0.02, count=64):
    """A band of clothing around the ball's middle, from -``half`` to ``half`` high."""
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    heights = np.linspace(-half, half, 9)
    around = np.sqrt((radius + GAP) ** 2 - heights ** 2)
    co = np.array([(r * np.cos(a), r * np.sin(a), z) for a in angles for z, r in zip(heights, around)])
    index = np.arange(len(co)).reshape(count, len(heights))
    return co, grid_tris(np.vstack((index, index[:1])))


def test_press_on_the_hill():
    # Where the skin is about flat, pressing in is moving down.
    body, cloth = skin(), square()
    pressed, n, co = squished(body, cloth, press=True)
    moved_down, _, _ = squished(body, cloth)
    everything = np.arange(len(co))
    a = pressed.positions(np.array([PRESS, 0.0, 0.0]), everything)
    b = moved_down.positions(DOWN, everything)
    check(np.abs(a[:n] - b[:n]).max() < 1e-5 and np.abs(a[n:] - b[n:]).max() < 1e-4,
          "on the hill a press squishes as a move down does (skin {:.4f} mm off, clothing {:.3f} mm)".format(
              np.abs(a[:n] - b[:n]).max() * 1000, np.abs(a[n:] - b[n:]).max() * 1000))


def test_press_all_around():
    # A band around the ball goes in all around, which no move one way can do.
    body, cloth = ball(), band()
    move, n, co = squished(body, cloth, press=True)
    depth = 0.003
    went = move.positions(np.array([depth, 0.0, 0.0]), np.arange(len(co))) - co
    radial = co / np.linalg.norm(co, axis=1)[:, None]
    out = np.einsum("ij,ij->i", went, radial)
    aside = np.linalg.norm(went - out[:, None] * radial, axis=1)
    under = np.abs(co[:n, 2]) < 0.01
    beyond = np.abs(co[:n, 2]) > 0.03
    check(np.abs(out[n:] + depth).max() < 2e-4 and aside[n:].max() < 5e-4,
          "the band goes in all around ({:.2f} mm off, {:.2f} mm sideways at most)".format(
              np.abs(out[n:] + depth).max() * 1000, aside[n:].max() * 1000))
    check(np.abs(out[:n][under] + depth).max() < 2e-4,
          "the skin under it goes in with it all around ({:.2f} mm off)".format(
              np.abs(out[:n][under] + depth).max() * 1000))
    check(out[:n][beyond].min() > -0.1 * depth and out[:n].max() > 0.3 * depth,
          "the ball bulges out above and below it ({:.1f} mm at most)".format(out[:n].max() * 1000))
    check(not move.slides(np.array([depth, 0.0, 0.0])), "a press doesn't slide the clothing")
    co, after, slid = one_after_another(body, cloth, [np.array([d, 0.0, 0.0]) for d in (depth, 0.002, -0.001, -0.004)],
                                        press=True)
    check(not any(slid) and np.abs(after[1] - co).max() > 0.004 and np.abs(after[-1] - co).max() < 1e-12,
          "pressed in twice and taken out in two other steps: the start again ({:.1e} mm off)".format(
              np.abs(after[-1] - co).max() * 1000))


def test_press_keeps_welded_seams_closed():
    # Clothing made of the ball's own vertices (welded to them) over a cap in front: pressed in, each pair goes
    # the same way, at the cap's edge too, where the skin's normals and the clothing's averaged ones differ.
    body = ball()
    n = len(body[0])
    cap = body[0][:, 1] < -0.07
    tris = body[1][cap[body[1]].all(axis=1)]
    used = np.unique(tris)
    index = np.full(n, -1, dtype=np.int64)
    index[used] = np.arange(len(used))
    move, n, co = squished(body, (body[0][used], index[tris]), press=True)
    after = move.positions(np.array([PRESS, 0.0, 0.0]), np.arange(len(co)))
    gap = np.linalg.norm(after[n:] - after[used], axis=1)
    went = np.linalg.norm(after[n:] - co[n:], axis=1)
    check(gap.max() < 1e-9 and went.min() > 0.9 * PRESS,
          "pressed in, skin welded to the clothing goes with it: the seam stays closed ({:.4f} mm apart at most)".format(
              gap.max() * 1000))


def test_memory():
    memory = squishing.Memory()
    a, b, c = np.zeros((4, 3)), np.ones((4, 3)), np.full((4, 3), 2.0)
    first = memory.start("meshes", a)
    memory.moved(b)
    second = memory.start("meshes", b + 1e-7)
    memory.moved(c)
    # Undone to before the last move: back to the move before, which is still remembered.
    undone = memory.start("meshes", b)
    kept = len(memory.states)
    check(np.array_equal(first, a) and np.array_equal(second, a) and np.array_equal(undone, a) and kept == 2,
          "moves are worked out on where the first started, also after an undo of the last ({} kept)".format(kept))
    check(np.array_equal(memory.start("meshes", c), c), "the move undone is forgotten: from there it starts afresh")
    memory.moved(a)
    check(np.array_equal(memory.start("meshes", b), b), "meshes edited otherwise start afresh")
    check(np.array_equal(memory.start("other meshes", b), b), "other meshes start afresh")
    memory.moved(c, afresh=True)
    check(np.array_equal(memory.start("other meshes", c), c), "after a slide, the next move starts from there")
    check(np.array_equal(memory.start("other meshes", np.zeros((5, 3))), np.zeros((5, 3))),
          "meshes with other vertices start afresh")
    for _ in range(squishing.REMEMBER_MOVES + 5):
        memory.moved(a)
    check(len(memory.states) == squishing.REMEMBER_MOVES + 1 and np.array_equal(memory.states[0], np.zeros((5, 3))),
          "at most {} moves are remembered, and where they started".format(squishing.REMEMBER_MOVES))
    # A press, then a slide: the next move starts where the slide left the meshes, but undone to before the slide,
    # from where the press started.
    memory = squishing.Memory()
    memory.start("meshes", a)
    memory.moved(b)
    memory.moved(c, afresh=True)
    after_slide = memory.start("meshes", c)
    undone = memory.start("meshes", b)
    check(np.array_equal(after_slide, c) and np.array_equal(undone, a),
          "after a slide the next move starts there; undone to before it, where the press started")
    memory.moved(c, afresh=True)
    for k in range(squishing.REMEMBER_MOVES + 8):
        memory.moved(np.full((4, 3), 3.0 + k))
    latest = memory.start("meshes", np.full((4, 3), 3.0 + squishing.REMEMBER_MOVES + 7))
    check(len(memory.states) == squishing.REMEMBER_MOVES + 1 and np.array_equal(latest, c),
          "the start the latest moves came from stays when the oldest are let go")


def test_without_scipy():
    missing = squishing.dependencies.missing
    squishing.dependencies.missing = lambda: ["SciPy"]
    try:
        move, n, co = squished(skin(), square())
    finally:
        squishing.dependencies.missing = missing
    went = moved(move, n, co)
    under = np.linalg.norm(co[:n, :2], axis=1) < 0.04
    check(np.abs(went[under] - normal_part(move, n)[under]).max() < 1e-12 and
          np.abs(went[beside(co[:n]) > 0.01]).max() == 0.0,
          "without SciPy the skin under the clothing still goes with it; nothing bulges")


def test_deep_press_keeps_facing():
    body = skin()
    move, n, co = squished(body, square())
    went = moved(move, n, co, 3.0 * DOWN)
    check(turned(co[:n], body[1], went) == 0, "15 mm in: no triangle of the skin turns over")


def test_skin_cache():
    # A second move on the same skin uses the skin worked out for the first, and moves as a move made cold does; a
    # skin changed by a micrometre is worked out again.
    body, cloth = skin(), square()
    squishing.clear_cache()
    first = squished(body, cloth)[0]
    cached = squishing._skin_cache[3]
    second = squished(body, cloth)[0]
    reused = squishing._skin_cache[3] is cached
    squishing.clear_cache()
    cold = squished(body, cloth)[0]
    went = [move.positions(DOWN) for move in (first, second, cold)]
    check(reused and np.array_equal(went[0], went[2]) and np.array_equal(went[1], went[2]),
          "skin cache: a second move on the same skin uses it again, and moves as one made cold")
    nudged = body[0].copy()
    nudged[len(nudged) // 2, 2] += 1e-6
    cached = squishing._skin_cache[3]
    warm = squished((nudged, body[1]), cloth)[0].positions(DOWN)
    rebuilt = squishing._skin_cache[3] is not cached
    squishing.clear_cache()
    check(rebuilt and np.array_equal(warm, squished((nudged, body[1]), cloth)[0].positions(DOWN)),
          "skin cache: a skin moved by a micrometre is worked out again")
    squishing.clear_cache()


def test_speed():
    began = time.perf_counter()
    move, n, co = squished(skin(), square())
    setup = time.perf_counter() - began
    began = time.perf_counter()
    for _ in range(20):
        move.positions(DOWN)
    each = (time.perf_counter() - began) / 20
    check(setup < 4.0 and each < 0.02, "{} skin vertices: set up in {:.2f} s, {:.2f} ms per move".format(
        n, setup, each * 1000))


def main():
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        try:
            test()
        except Exception:
            FAILURES.append(test.__name__ + " raised")
            traceback.print_exc()
    print("RESULT:", "FAILED" if FAILURES else "OK", len(FAILURES), "failure(s)")
    sys.exit(1 if FAILURES else 0)


main()
