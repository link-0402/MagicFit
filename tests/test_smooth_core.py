"""Headless tests for the Weight Brushes' Smooth mode.

Run from the repository root:
    blender -b --factory-startup --python tests/test_smooth_core.py
"""

import inspect
import os
import sys
import traceback

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "deps"))  # SciPy, for the direct solver

import smooth  # noqa: E402
import magic_fit  # noqa: E402
from magic_fit import operators, properties, smoothing  # noqa: E402

FAILURES = []
GAP = 0.0005
SEAM_A = 0.1           # the last column of the first part
SEAM_B = 0.1 + GAP     # the first column of the second


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


def new_stroke(obj, **kwargs):
    return smoothing.SmoothStroke(obj, smooth.rest_co(obj), **kwargs)


def difference(a, b):
    return max(float(np.abs(a[name] - b[name]).max()) for name in a)


def use_settings(**values):
    settings = bpy.context.scene.magic_fit
    for prop in ("smooth_reach", "smooth_merge_range", "smooth_use_folds", "smooth_max_groups", "use_accumulate",
                 "group_mode"):
        settings.property_unset(prop)
    settings.target = None
    settings.mode = 'SMOOTH'
    for name, value in values.items():
        setattr(settings, name, value)
    return settings


def profile(sheet, weights, row=0.05):
    """(x, weight) along the sheet's row at height ``row``, by x."""
    co = smooth.rest_co(sheet)
    rows = np.flatnonzero(np.abs(co[:, 1] - row) < 1e-6)
    order = np.argsort(co[rows, 0])
    return co[rows[order], 0], weights[rows[order]]


def at(x, samples, offset):
    """A profile's value ``offset`` from the seam (the seam is at SEAM_A and SEAM_B)."""
    seam = SEAM_A if offset <= 0 else SEAM_B
    return float(np.interp(seam + offset, *samples))


# -----------------------------------------------------------------------------
# The graph

def test_graph():
    _rig, sheet, _owner = smooth.build()
    stroke = new_stroke(sheet, merge_range=0.002)
    graph = stroke.graph
    check(graph.count == len(sheet.data.vertices) and int(graph.parts.max()) + 1 == 2, "graph: two loose parts")
    check(graph.links == 22, "graph: each node of the seam links to the other part, both ways ({:d})".format(graph.links))
    rows = np.repeat(np.arange(graph.count), np.diff(graph.pointers))
    across = graph.parts[rows] != graph.parts[graph.neighbours]
    check(bool(np.array_equal(across, graph.binding > 0.0)) and not graph.conductance[across].any(),
          "graph: only the links join different parts, and they hold without passing weights on over time")
    check(bool((np.abs(smooth.rest_co(sheet)[stroke.weld[0], 0] - stroke.rest[0, 0]) < 1e-9)), "graph: nodes are at the vertices")

    # The gap is 0.5 mm: Merge Range holds fully up to itself and lets go over a quarter of it farther.
    for merge, expected in ((0.0, 0), (0.0002, 0), (0.00039, 0), (0.00041, 22), (0.001, 22)):
        found = new_stroke(sheet, merge_range=merge).graph.links
        check(found == expected, "merge range {:.5f}: {:d} links (expected {:d})".format(merge, found, expected))
    holds = [float(new_stroke(sheet, merge_range=merge).graph.binding.max()) for merge in (0.00045, 0.0005, 0.001)]
    check(0.0 < holds[0] < 0.99 * holds[2] and abs(holds[1] - holds[2]) < 1e-6 * holds[2],
          "merge range: links hold fully within it, less a little beyond it ({:.3g}, {:.3g}, {:.3g})".format(*holds))

    wide = new_stroke(sheet, merge_range=0.05).graph
    rows = np.repeat(np.arange(wide.count), np.diff(wide.pointers))
    across = wide.parts[rows] != wide.parts[wide.neighbours]
    check(bool(np.array_equal(across, wide.binding > 0.0)) and wide.links > 22,
          "graph: a wide range links more nodes, still only between different parts")


def test_link_limit():
    # Six layers half a millimetre apart: each node sees five others within range.
    layers = [smooth.grid(0.0, 0.05, 0.05, 0.01) for _ in range(6)]
    pieces = [(co + np.array([0.0, 0.0, 0.0005 * number]), quads) for number, (co, quads) in enumerate(layers)]
    _rig, sheet, owner = smooth.build(pieces=pieces)
    graph = new_stroke(sheet, merge_range=0.005).graph
    tris = smoothing._read_triangles(sheet.data).astype(np.int64)
    nodes, corners, _bary, _distance = graph._surfaces(smooth.rest_co(sheet), tris, 0.005, True)
    per_node = np.bincount(nodes, minlength=graph.count)

    def closest_layers(layer):
        others = sorted((other for other in range(6) if other != layer), key=lambda other: abs(other - layer))
        return set(others[:smoothing.MAX_LINKS])

    nearest = all(set(owner[corners[nodes == node, 0]].tolist()) == closest_layers(owner[node])
                  for node in range(0, graph.count, 7))
    check(int(per_node.max()) == smoothing.MAX_LINKS and int(per_node.min()) == smoothing.MAX_LINKS and nearest,
          "links: a node links to its {:d} nearest layers, not to all within range".format(smoothing.MAX_LINKS))


def test_graph_cache():
    _rig, sheet, _owner = smooth.build()
    first = new_stroke(sheet, merge_range=0.002).graph
    check(new_stroke(sheet, merge_range=0.002).graph is first, "cache: the next stroke reuses the graph")
    check(new_stroke(sheet, merge_range=0.001).graph is not first, "cache: another merge range builds another")
    _rig, sheet, _owner = smooth.build()
    check(new_stroke(sheet, merge_range=0.001).graph is not first, "cache: another mesh builds another")


def test_close_pairs():
    rng = np.random.default_rng(3)
    points = rng.random((400, 3)) * 0.05
    a, b = smoothing.close_pairs(points, 0.006)
    delta = points[:, None, :] - points[None, :, :]
    near = np.linalg.norm(delta, axis=2) <= 0.006
    expected = {(i, j) for i in range(400) for j in range(i + 1, 400) if near[i, j]}
    check(set(zip(a.tolist(), b.tolist())) == expected and bool((a < b).all()),
          "close pairs: exactly the pairs within range ({:d})".format(len(expected)))
    check(len(smoothing.close_pairs(points[:1], 0.1)[0]) == 0 and len(smoothing.close_pairs(points, 0.0)[0]) == 0,
          "close pairs: none for one point or no range")


# -----------------------------------------------------------------------------
# Smoothing across gaps

def test_gap_needs_merge_range():
    _rig, sheet, owner = smooth.build()
    start = smooth.by_name(sheet)
    stroke = new_stroke(sheet, merge_range=0.0)
    smooth.apply_all(stroke, sheet)
    check(difference(smooth.by_name(sheet), start) < 1e-6 and not stroke.modified,
          "no merge range: parts are smoothed on their own, so hard steps between them stay")


def test_smooth_across_gap():
    _rig, sheet, owner = smooth.build()
    stroke = new_stroke(sheet, merge_range=0.002, reach=0.02)
    smooth.apply_all(stroke, sheet)
    after = smooth.by_name(sheet)
    a = profile(sheet, after["j_a"])
    check(bool(np.all(np.diff(a[1]) <= 1e-6)), "across the gap: j_a falls steadily from one part to the other")
    left, right = float(np.interp(SEAM_A, *a)), float(np.interp(SEAM_B, *a))
    check(0.4 < left < 0.6 and 0.4 < right < 0.6 and abs(left - right) < 0.05,
          "across the gap: parts that touch are smoothed as if merged, the seam is even ({:.2f} | {:.2f})".format(left, right))
    check(abs(left + right - 1.0) < 0.03, "across the gap: the sides mirror each other ({:.3f})".format(left + right))
    check(float(a[1][0]) > 0.99 and float(a[1][-1]) < 0.01,
          "across the gap: far from the seam the weights are as they were")
    total = after["j_a"] + after["j_b"] + after["j_c"]
    check(float(np.abs(total - 1.0).max()) < 1e-4, "across the gap: totals kept")
    check(not after["j_c"].any(), "across the gap: groups nothing has aren't invented")


def test_small_reach_still_joins():
    _rig, sheet, _owner = smooth.build()
    stroke = new_stroke(sheet, merge_range=0.002, reach=0.002)
    smooth.apply_all(stroke, sheet)
    a = profile(sheet, smooth.by_name(sheet)["j_a"])
    left, right = float(np.interp(SEAM_A, *a)), float(np.interp(SEAM_B, *a))
    check(abs(left - right) < 0.05 and 0.3 < left < 0.7,
          "small reach: parts that touch still end up alike across the gap ({:.2f} | {:.2f})".format(left, right))
    check(at(0.0, a, -0.01) > 0.95 and at(0.0, a, 0.01) < 0.05,
          "small reach: an edge away from the gap, the weights are nearly as they were ({:.3f}, {:.3f})".format(
              at(0.0, a, -0.01), at(0.0, a, 0.01)))


def folded(apart, sharp=False, steps=12):
    """The profile of a strip from x 0 to 0.1 that folds back over itself, ``apart`` above, to x 0.04:
    around a half circle, or with ``sharp`` up a wall leaning back over the strip, with sharp corners."""
    lower = [(x, 0.0) for x in np.linspace(0.0, 0.1, 11)]
    upper = [(x, apart) for x in np.linspace(0.09, 0.04, 6)]
    if sharp:
        bend = [(0.1 - 0.005 * k / 4, apart * k / 4) for k in range(1, 5)]
    else:
        angles = np.linspace(-0.5 * np.pi, 0.5 * np.pi, steps + 1)[1:]
        bend = [(0.1 + 0.5 * apart * np.cos(angle), 0.5 * apart * (1.0 + np.sin(angle))) for angle in angles]
    return lower + bend + upper


def layers_at(sheet, x, apart):
    """The vertices of the lower and the upper layer of a `folded` strip at ``x``, in the middle row."""
    co = smooth.rest_co(sheet)
    here = (np.abs(co[:, 0] - x) < 1e-6) & (np.abs(co[:, 1] - 0.05) < 1e-6)
    lower = np.flatnonzero(here & (np.abs(co[:, 2]) < 1e-6))
    upper = np.flatnonzero(here & (np.abs(co[:, 2] - apart) < 1e-6))
    return int(lower[0]), int(upper[0])


def by_layer(apart):
    """Weights for a `folded` strip: j_a below the middle of the fold, j_b above it."""
    def weights(_part, co):
        upper = co[:, 2] > 0.5 * apart
        return {"j_a": (~upper).astype(float), "j_b": upper.astype(float)}
    return weights


def test_folded_hem():
    apart = 0.001
    _rig, sheet, owner = smooth.build(pieces=[smooth.strip(folded(apart))], weights=by_layer(apart))
    check(int(owner.max()) == 0, "fold: the strip is one loose part")
    lower, upper = layers_at(sheet, 0.06, apart)
    results = {}
    for join in (True, False):
        stroke = new_stroke(sheet, merge_range=0.002, reach=0.005, join_folds=join)
        smooth.apply_all(stroke, sheet)
        results[join] = (smooth.by_name(sheet), stroke.graph.links)
        stroke.restore()
        sheet.data.update()
    after, links = results[True]
    gap = abs(after["j_a"][lower] - after["j_a"][upper])
    check(links > 0 and gap < 0.05 and 0.3 < after["j_a"][lower] < 0.7,
          "fold: a hem folded back gets the same weights on both layers, so they move together ({:.3f} | {:.3f})".format(
              after["j_a"][lower], after["j_a"][upper]))
    co = smooth.rest_co(sheet)
    far = np.flatnonzero((co[:, 0] < 0.015) & (np.abs(co[:, 2]) < 1e-6))
    check(float(after["j_a"][far].min()) > 0.95,
          "fold: away from the hem the weights stay ({:.3f})".format(float(after["j_a"][far].min())))
    alone, links = results[False]
    check(links == 0 and abs(alone["j_a"][lower] - alone["j_a"][upper]) > 0.8,
          "fold: with Join Folds off, the layers of one part are left apart ({:.3f} | {:.3f})".format(
              alone["j_a"][lower], alone["j_a"][upper]))


def test_bend_is_not_a_fold():
    # 12 mm apart and a Merge Range past that: a strip bent back gently is one sheet and stays apart (like
    # trouser legs at the crotch); folded with sharp corners, its layers are sheets of their own and hold together.
    apart = 0.012
    for sharp in (False, True):
        _rig, sheet, _owner = smooth.build(pieces=[smooth.strip(folded(apart, sharp=sharp, steps=24))],
                                           weights=by_layer(apart))
        lower, upper = layers_at(sheet, 0.06, apart)
        stroke = new_stroke(sheet, merge_range=0.015, reach=0.005)
        smooth.apply_all(stroke, sheet)
        after = smooth.by_name(sheet)
        gap = abs(after["j_a"][lower] - after["j_a"][upper])
        if sharp:
            check(stroke.graph.links > 0 and gap < 0.05,
                  "bend: folded with sharp corners, the layers end up alike ({:.3f})".format(gap))
        else:
            check(stroke.graph.links == 0 and gap > 0.8,
                  "bend: bent back gently, one smooth sheet is left apart ({:.3f})".format(gap))


def test_double_sided():
    # Double-sided parts have each triangle twice, the other way round, on the same welded vertices: every
    # edge inside them joins four triangles, and an edge of more than two joined nothing, so each triangle
    # was a sheet of its own. A part's own triangles counted as other sheets: nodes linked to the copies
    # around them and one smooth sheet to itself. Front and back are now one sheet, linked as one side is.
    # So are they with the back split along the quads' other diagonals (each copied fully reversed), whose
    # triangles aren't copies of the front's: four on an edge again, two on each side of it, which joined
    # nothing either (the seam linked 80 times, the strip bent back gently 1,804 times, and folded with
    # sharp corners its layers stayed apart, 0.991).
    for other in (False, True):
        name = "double-sided, other diagonals" if other else "double-sided"
        pieces = [smooth.double_sided(smooth.grid(x0, x1, smooth.HEIGHT, smooth.EDGE), other)
                  for x0, x1 in ((0.0, 0.1), (0.1005, 0.2005))]
        _rig, sheet, _owner = smooth.build(pieces=pieces)
        links = new_stroke(sheet, merge_range=0.002).graph.links
        check(links == 22, "{:s}: each node of the seam links to the other part once, as with one side ({:d})".format(
            name, links))
        apart = 0.012
        for sharp in (False, True):
            piece = smooth.double_sided(smooth.strip(folded(apart, sharp=sharp, steps=24)), other)
            _rig, sheet, _owner = smooth.build(pieces=[piece], weights=by_layer(apart))
            lower, upper = layers_at(sheet, 0.06, apart)
            stroke = new_stroke(sheet, merge_range=0.015, reach=0.005)
            smooth.apply_all(stroke, sheet)
            after = smooth.by_name(sheet)
            gap = abs(after["j_a"][lower] - after["j_a"][upper])
            if sharp:
                check(stroke.graph.links > 0 and gap < 0.05,
                      "{:s}: folded with sharp corners, the layers end up alike ({:.3f})".format(name, gap))
            else:
                check(stroke.graph.links == 0 and gap > 0.8,
                      "{:s}: bent back gently, one smooth sheet is left apart ({:.3f}, {:d} links)".format(
                          name, gap, stroke.graph.links))


def test_dense_over_coarse():
    # A fine layer (2.5 mm cells) half a millimetre over a coarse one (2 cm cells), its vertices nowhere
    # near the coarse one's: every one of them still holds on to the surface under it.
    coarse = smooth.grid(0.0, 0.2, 0.1, 0.02)
    fine_co, fine_quads = smooth.grid(0.05, 0.15, 0.0975, 0.0025)
    fine = (fine_co + np.array([0.0, 0.00125, 0.0005]), fine_quads)

    def weights(part, co):
        if part == 0:
            return {"j_a": 1.0 - co[:, 0] / 0.2, "j_b": co[:, 0] / 0.2}
        return {"j_c": np.ones(len(co))}

    _rig, sheet, owner = smooth.build(pieces=[coarse, fine], weights=weights)
    stroke = new_stroke(sheet, merge_range=0.002, reach=0.002)
    graph = stroke.graph
    rows = np.repeat(np.arange(graph.count), np.diff(graph.pointers))
    bound = np.zeros(graph.count, dtype=bool)
    bound[rows[graph.binding > 0.0]] = True
    check(bool(bound[stroke.weld[owner == 1]].all()), "dense over coarse: every vertex of the fine layer is linked")
    smooth.apply_all(stroke, sheet)
    after = smooth.by_name(sheet)
    co = smooth.rest_co(sheet)
    inner = np.flatnonzero((owner == 1) & (co[:, 0] > 0.07) & (co[:, 0] < 0.13) & (np.abs(co[:, 1] - 0.05) < 0.0015))
    below = np.flatnonzero((owner == 0) & (np.abs(co[:, 1] - 0.04) < 1e-6))
    below = below[np.argsort(co[below, 0])]
    error = max(float(np.abs(after[name][inner] - np.interp(co[inner, 0], co[below, 0], after[name][below])).max())
                for name in smooth.BONES)
    check(error < 0.05 and float(after["j_c"][inner].min()) < 0.8,
          "dense over coarse: the layers end up with the same weights where they lie on each other ({:.3f})".format(error))


def test_welded_split_seam():
    _rig, sheet, _owner = smooth.build(parts=((0.0, 0.1), (0.1, 0.2)))
    stroke = new_stroke(sheet, merge_range=0.0)
    check(stroke.weld_count == len(sheet.data.vertices) - 11 and stroke.graph.links == 0,
          "split seam: the copies are one node, no links needed")
    smooth.apply_all(stroke, sheet)
    after = smooth.by_name(sheet)
    co = smooth.rest_co(sheet)
    seam = np.flatnonzero(np.abs(co[:, 0] - 0.1) < 1e-6)
    check(len(seam) == 22, "split seam: two copies per row")
    keys = {}
    for vert in seam.tolist():
        keys.setdefault(round(float(co[vert, 1]), 6), []).append(vert)
    same = all(np.array_equal(after["j_a"][pair[0]], after["j_a"][pair[1]]) for pair in keys.values())
    check(same and all(0.3 < after["j_a"][pair[0]] < 0.7 for pair in keys.values()),
          "split seam: both copies get the same, blended weights")


def test_all_groups_at_once():
    parts = ((0.0, 0.1), (0.1005, 0.2005), (0.2010, 0.3010))

    def weights(part, co):
        return {smooth.BONES[part]: np.ones(len(co))}

    _rig, sheet, _owner = smooth.build(parts=parts, weights=weights)
    stroke = new_stroke(sheet)
    smooth.apply_all(stroke, sheet)
    after = smooth.by_name(sheet)
    co = smooth.rest_co(sheet)
    middle = np.abs(co[:, 1] - 0.05) < 1e-6
    b = profile(sheet, after["j_b"])
    check(float(np.interp(0.1005, *b)) < 0.6 and float(np.interp(0.2005, *b)) < 0.6 and float(np.interp(0.15, *b)) > 0.9,
          "all groups: the middle part is blended on both sides in one stroke")
    check(bool(after["j_a"][middle].max() > 0.9 and after["j_c"][middle].max() > 0.9 and after["j_c"].min() == 0.0),
          "all groups: the outer parts keep their own")
    check(float(np.abs(after["j_a"] + after["j_b"] + after["j_c"] - 1.0).max()) < 1e-4, "all groups: totals kept")
    check(after["j_a"][co[:, 0] > 0.2].max() < 0.05 and after["j_c"][co[:, 0] < 0.1].max() < 0.01,
          "all groups: j_a doesn't reach across the middle part, j_c neither")


def test_totals_kept():
    def weights(part, co):
        return {"j_a" if part == 0 else "j_b": np.full(len(co), 0.5 if part == 0 else 0.25)}

    _rig, sheet, owner = smooth.build(weights=weights)
    start = smooth.by_name(sheet)
    stroke = new_stroke(sheet)
    smooth.apply_all(stroke, sheet)
    after = smooth.by_name(sheet)
    total = after["j_a"] + after["j_b"]
    expected = start["j_a"] + start["j_b"]
    check(float(np.abs(total - expected).max()) < 1e-4 and stroke.modified,
          "totals: a vertex with 0.5 or 0.25 keeps that, blended between the two bones")


def test_unweighted_filled():
    def weights(part, co):
        if part == 1:
            return {}
        return {"j_a": np.where((co[:, 0] > 0.045) & (co[:, 0] < 0.075), 0.0, 1.0)}

    _rig, sheet, owner = smooth.build(weights=weights)
    co = smooth.rest_co(sheet)
    start = smooth.by_name(sheet)
    band = (owner == 0) & (co[:, 0] > 0.045) & (co[:, 0] < 0.075)
    check(band.any() and float(start["j_a"][band].max()) == 0.0 and float(start["j_b"].max()) == 0.0, "unweighted: the setup has holes")
    stroke = new_stroke(sheet)
    smooth.apply_all(stroke, sheet)
    after = smooth.by_name(sheet)
    check(float(np.abs(after["j_a"][band] - 1.0).max()) < 1e-4, "unweighted: vertices without weights take on those around them")
    second = owner == 1
    check(float(after["j_a"][second].max()) > 0.0,
          "unweighted: a part without weights takes on those of the part it touches")


# -----------------------------------------------------------------------------
# Groups

def test_locked_groups():
    def weights(part, co):
        return {"j_a" if part == 0 else "j_b": np.full(len(co), 0.7), "j_c": np.full(len(co), 0.3)}

    _rig, sheet, _owner = smooth.build(weights=weights)
    sheet.vertex_groups["j_c"].lock_weight = True
    start = smooth.by_name(sheet)
    stroke = new_stroke(sheet)
    smooth.apply_all(stroke, sheet)
    after = smooth.by_name(sheet)
    check(np.array_equal(after["j_c"], start["j_c"]), "locked: the locked group isn't changed")
    check(float(np.abs(after["j_a"] + after["j_b"] - 0.7).max()) < 1e-4, "locked: the others share what it leaves")
    a = profile(sheet, after["j_a"])
    check(0.15 < float(np.interp(SEAM_A, *a)) < 0.65 and stroke.modified, "locked: the rest is smoothed as usual")

    for group in sheet.vertex_groups:
        group.lock_weight = True
    stroke = new_stroke(sheet)
    smooth.apply_all(stroke, sheet)
    check(not stroke.modified, "locked: nothing changes when every group is locked")


def test_active_group():
    _rig, sheet, _owner = smooth.build()
    everything = new_stroke(sheet)
    smooth.apply_all(everything, sheet)
    reference = smooth.by_name(sheet)
    everything.restore()
    sheet.data.update()

    sheet.vertex_groups.active_index = sheet.vertex_groups["j_a"].index
    stroke = new_stroke(sheet, group_mode='ACTIVE')
    smooth.apply_all(stroke, sheet)
    after = smooth.by_name(sheet)
    check(float(np.abs(after["j_a"] - reference["j_a"]).max()) < 1e-3,
          "current group: the active group gets what it gets in All Groups mode")
    check(float(np.abs(after["j_a"] + after["j_b"] - 1.0).max()) < 1e-4 and not after["j_c"].any(),
          "current group: the other bones make room for it")

    stroke.restore()
    sheet.vertex_groups.active_index = sheet.vertex_groups["j_c"].index
    stroke = new_stroke(sheet, group_mode='ACTIVE')
    smooth.apply_all(stroke, sheet)
    check(not stroke.modified, "current group: a group nothing has stays where it is")


def test_group_limit():
    def weights(part, co):
        if part == 0:
            return {name: np.full(len(co), value) for name, value in (("j_a", 0.4), ("j_b", 0.3), ("j_c", 0.2),
                                                                     ("j_d", 0.06), ("j_e", 0.04))}
        return {"j_e": np.ones(len(co))}

    _rig, sheet, _owner = smooth.build(weights=weights, armature=False, groups=smooth.BONES + ("j_d", "j_e"))
    start_total = sum(smooth.by_name(sheet).values())
    stroke = new_stroke(sheet, max_groups=3)
    smooth.apply_all(stroke, sheet)
    after = smooth.by_name(sheet)
    counts = sum((values > 1e-4).astype(int) for values in after.values())
    check(int(counts.max()) <= 3, "group limit: at most 3 weights per vertex ({:d})".format(int(counts.max())))
    check(float(np.abs(sum(after.values()) - start_total).max()) < 1e-4, "group limit: the total is kept")
    dust = [values[(values > 1e-4) & (values < 0.0015)] for values in after.values()]
    check(all(not len(each) for each in dust), "group limit: no weight smaller than a byte's worth is left")


class PerVertexStroke(smoothing.SmoothStroke):
    """`smoothing.SmoothStroke` with the per-vertex `goals.GoalStroke._blend` and `painting.WeightEdit._write`
    in place of `_blend_all`, as Current Group still blends."""

    def _blend_all(self, verts, nodes, factors):
        removals = {}
        for vert, node, factor in zip(verts.tolist(), nodes.tolist(), factors.tolist()):
            goal = self.smoothed_weights[node]
            if goal is None:
                continue
            if not self.accumulate:
                if factor <= self.coverage.get(vert, 0.0) + smoothing.MIN_CHANGE:
                    continue
                self.coverage[vert] = factor
            self._read(vert)
            weights = self._blend(vert, node, self.current[vert] if self.accumulate else self.start[vert],
                                  goal, factor)
            if weights is not None:
                self._write(vert, weights, removals)
        self._remove(removals)


def test_blend_all_matches_per_vertex():
    # 14 groups, so "10" sorts before "2" when weights tie, with values from a small set (ties), zero-weight
    # memberships and locked groups, at several group limits, with and without Accumulate.
    names = tuple("g{:d}".format(k) for k in range(14))
    values = (0.0, 0.0, 0.0, 0.1, 0.1, 0.2, 0.25, 0.3, 1e-5)

    def run(cls, seed, lock, accumulate, max_groups):
        rng = np.random.default_rng(seed)
        _rig, sheet, _owner = smooth.build(weights=lambda part, co: {name: rng.choice(values, size=len(co))
                                                                     for name in names},
                                           armature=False, groups=names)
        sheet.vertex_groups["g3"].add(list(range(0, len(sheet.data.vertices), 7)), 0.0, 'REPLACE')
        for name in lock:
            sheet.vertex_groups[name].lock_weight = True
        smoothing.clear_cache()
        stroke = cls(sheet, smooth.rest_co(sheet), accumulate=accumulate, max_groups=max_groups)
        count = len(sheet.data.vertices)
        for _ in range(4):
            stroke.apply(rng.choice(count, size=count // 2, replace=False),
                         rng.choice((0.0, 0.3, 0.5, 1.0), size=count // 2))
        table = np.full((count, len(sheet.vertex_groups)), -1.0)  # -1: not in the group
        for vert in sheet.data.vertices:
            for elem in vert.groups:
                table[vert.index, elem.group] = elem.weight
        return table

    memberships, worst = 0, 0.0
    for seed in range(2):
        for lock in ((), ("g10",), ("g2", "g11")):
            for accumulate in (False, True):
                for max_groups in (1, 3, 8):
                    arrays = run(smoothing.SmoothStroke, seed, lock, accumulate, max_groups)
                    loop = run(PerVertexStroke, seed, lock, accumulate, max_groups)
                    memberships += int(np.count_nonzero((arrays < 0) != (loop < 0)))
                    both = (arrays >= 0) & (loop >= 0)
                    worst = max(worst, float(np.abs(arrays - loop)[both].max(initial=0.0)))
    smoothing.clear_cache()
    check(memberships == 0 and worst <= 1e-6,
          "all groups: the array blend gives the per-vertex blend's weights ({:d} memberships differ, {:.1e})".format(
              memberships, worst))


def test_read_whole_mesh():
    # Read all at once (through bmesh) or vertex by vertex, a stroke sees the same weights, zero-weight memberships
    # too, also after it wrote some of them.
    def weights(part, co):
        return {smooth.BONES[part]: np.clip(co[:, 0] * 5.0, 0.1, 1.0), "j_c": np.full(len(co), 0.2)}

    def run(fill_whole):
        _rig, sheet, _owner = smooth.build(weights=weights)
        sheet.vertex_groups["j_b"].add(list(range(0, len(sheet.data.vertices), 5)), 0.0, 'REPLACE')
        smoothing.clear_cache()
        saved, smoothing.FILL_WHOLE = smoothing.FILL_WHOLE, fill_whole
        try:
            stroke = new_stroke(sheet)
            co = smooth.rest_co(sheet)
            near = np.flatnonzero(np.abs(co[:, 0] - 0.1) < 0.02)
            stroke.apply(near, np.ones(len(near)))
            sheet.data.update()
            stroke.apply(np.flatnonzero(co[:, 0] < 0.15), np.full(int((co[:, 0] < 0.15).sum()), 0.5))
            sheet.data.update()
            stroke._read_many(list(range(len(sheet.data.vertices))))
            return stroke.current, stroke.start, stroke.modified
        finally:
            smoothing.FILL_WHOLE = saved
            smoothing.clear_cache()

    whole, by_vertex = run(0.0), run(2.0)
    check(whole[2] and whole[0] == by_vertex[0] and whole[1] == by_vertex[1] and whole[0] != whole[1],
          "whole mesh read: the same weights as read vertex by vertex, before and after the stroke wrote them")


def test_no_armature():
    _rig, sheet, _owner = smooth.build(armature=False, groups=smooth.BONES + ("Mask",))
    group = sheet.vertex_groups["Mask"]
    group.add(list(range(len(sheet.data.vertices))), 0.5, 'REPLACE')
    modifier = sheet.modifiers.new("Displace", 'DISPLACE')
    modifier.vertex_group = "Mask"
    smoothed = smoothing.smoothed_groups(sheet)
    check(smoothed == {sheet.vertex_groups[name].index for name in smooth.BONES},
          "no armature: every group counts but the ones a modifier uses")
    start = smooth.by_name(sheet)
    stroke = new_stroke(sheet)
    smooth.apply_all(stroke, sheet)
    after = smooth.by_name(sheet)
    check(np.array_equal(after["Mask"], start["Mask"]) and stroke.modified and
          float(np.abs(after["j_a"] + after["j_b"] - 1.0).max()) < 1e-4,
          "no armature: the mask is left alone, the rest is smoothed")


# -----------------------------------------------------------------------------
# The brush

def test_solvers_agree():
    if smoothing._direct_solver() is None:
        print("skip: SciPy isn't there, so there's no second solver to compare (put it in deps/)")
        return
    results = {}
    for use_scipy in (True, False):
        smoothing.USE_SCIPY = use_scipy
        try:
            for edge in (0.01, 0.0025):
                _rig, sheet, _owner = smooth.build(edge=edge)
                stroke = new_stroke(sheet, reach=0.02)
                smooth.apply_all(stroke, sheet)
                results[(use_scipy, edge)] = smooth.by_name(sheet)
        finally:
            smoothing.USE_SCIPY = True
    for edge in (0.01, 0.0025):
        error = difference(results[(True, edge)], results[(False, edge)])
        check(error < 0.005, "solvers: SciPy's and the conjugate gradients agree on {:.2f} cm edges ({:.5f})".format(edge * 100, error))


def test_reach_is_a_distance():
    profiles = []
    for edge in (0.01, 0.005, 0.0025):
        _rig, sheet, _owner = smooth.build(edge=edge)
        stroke = new_stroke(sheet, reach=0.02)
        smooth.apply_all(stroke, sheet)
        samples = profile(sheet, smooth.by_name(sheet)["j_a"])
        profiles.append([at(0.0, samples, offset) for offset in (-0.03, -0.02, -0.01, 0.01, 0.02, 0.03)])
    spread = np.ptp(np.array(profiles), axis=0).max()
    check(spread < 0.02, "reach: the same profile on meshes of 1, 0.5 and 0.25 cm edges (spread {:.3f})".format(spread))


def test_reach_widens():
    values = []
    for reach in (0.01, 0.02, 0.04):
        _rig, sheet, _owner = smooth.build()
        stroke = new_stroke(sheet, reach=reach)
        smooth.apply_all(stroke, sheet)
        values.append(at(0.0, profile(sheet, smooth.by_name(sheet)["j_a"]), 0.03))
    check(values[0] < values[1] < values[2] and values[0] < 0.05 and values[2] > 0.1,
          "reach: the larger it is, the farther the weights spread ({:s})".format(", ".join("{:.3f}".format(v) for v in values)))


def test_strength():
    _rig, sheet, _owner = smooth.build()
    start = smooth.by_name(sheet)
    stroke = new_stroke(sheet)
    smooth.apply_all(stroke, sheet, 1.0)
    full = smooth.by_name(sheet)
    stroke.restore()
    sheet.data.update()

    stroke = new_stroke(sheet)
    smooth.apply_all(stroke, sheet, 0.5)
    half = smooth.by_name(sheet)
    expected = {name: start[name] + 0.5 * (full[name] - start[name]) for name in start}
    check(difference(half, expected) < 0.02, "strength: 0.5 goes half of the way to the smoothed weights")
    smooth.apply_all(stroke, sheet, 0.5)
    check(difference(smooth.by_name(sheet), half) < 1e-6,
          "strength: passing over the same spot again doesn't go further, within a stroke")
    smooth.apply_all(stroke, sheet, 0.8)
    expected = {name: start[name] + 0.8 * (full[name] - start[name]) for name in start}
    check(difference(smooth.by_name(sheet), expected) < 0.02, "strength: a stronger dab makes up the difference")

    again = new_stroke(sheet)
    before = smooth.by_name(sheet)
    smooth.apply_all(again, sheet, 1.0)
    check(again.modified and difference(smooth.by_name(sheet), before) > 0.01,
          "strength: the next stroke smooths what the last left")


def test_accumulate():
    _rig, sheet, _owner = smooth.build()
    stroke = new_stroke(sheet, accumulate=True)
    smooth.apply_all(stroke, sheet, 0.5)
    once = smooth.by_name(sheet)
    smooth.apply_all(stroke, sheet, 0.5)
    twice = smooth.by_name(sheet)
    check(difference(twice, once) > 0.01, "accumulate: every dab smooths further")
    check(float(twice["j_a"].min()) >= 0.0 and float(np.abs(twice["j_a"] + twice["j_b"] - 1.0).max()) < 1e-4,
          "accumulate: weights stay valid")
    ranges = []
    for _ in range(12):
        smooth.apply_all(stroke, sheet, 1.0)
        a = profile(sheet, smooth.by_name(sheet)["j_a"])[1]
        ranges.append(float(a.max() - a.min()))
        if float(np.diff(a).max()) > 1e-4:
            ranges.append(float("inf"))
    check(all(later < earlier for earlier, later in zip(ranges, ranges[1:])) and ranges[-1] < 0.5 * ranges[0],
          "accumulate: keeps evening out the profile, without ever overshooting ({:.2f} -> {:.2f})".format(ranges[0], ranges[-1]))


def test_path_independence():
    _rig, sheet, _owner = smooth.build()
    co = smooth.rest_co(sheet)
    stroke = new_stroke(sheet)
    smooth.apply_all(stroke, sheet)
    whole = smooth.by_name(sheet)
    stroke.restore()
    sheet.data.update()

    stroke = new_stroke(sheet)
    for low, high in ((0.09, 0.12), (0.05, 0.09), (0.12, 0.16), (0.0, 0.06), (0.14, 0.21), (0.0, 0.21)):
        rows = np.flatnonzero((co[:, 0] >= low) & (co[:, 0] <= high)).tolist()
        stroke.apply(rows, [1.0] * len(rows))
    sheet.data.update()
    pieces = smooth.by_name(sheet)
    error = difference(pieces, whole)
    check(error < 0.04, "path: dabs in any order and size give the same weights as one ({:.4f})".format(error))


def test_split_dabs_touch_only_their_vertices():
    _rig, sheet, owner = smooth.build()
    co = smooth.rest_co(sheet)
    start = smooth.by_name(sheet)
    stroke = new_stroke(sheet)
    rows = np.flatnonzero((co[:, 0] > 0.09) & (co[:, 0] < 0.11)).tolist()
    stroke.apply(rows, [1.0] * len(rows))
    sheet.data.update()
    after = smooth.by_name(sheet)
    changed = np.flatnonzero(np.abs(after["j_a"] - start["j_a"]) > 1e-6)
    check(len(changed) > 0 and set(changed.tolist()) <= set(rows), "dab: only the vertices under it change")


def test_restore():
    _rig, sheet, _owner = smooth.build()
    start = smooth.by_name(sheet)
    stroke = new_stroke(sheet)
    smooth.apply_all(stroke, sheet)
    check(stroke.modified and difference(smooth.by_name(sheet), start) > 0.1, "restore: the stroke changed weights")
    stroke.restore()
    sheet.data.update()
    check(difference(smooth.by_name(sheet), start) < 1e-6, "restore: cancelling puts the weights back")
    smooth.apply_all(stroke, sheet)
    check(difference(smooth.by_name(sheet), start) > 0.1, "restore: and the stroke can go on")


def test_rest_pose():
    rig, sheet, _owner = smooth.build()
    settings = use_settings()
    calm = smoothing.build_stroke(bpy.context, sheet, settings)
    rest = calm.rest.copy()
    smooth.apply_all(calm, sheet)
    reference = smooth.by_name(sheet)
    calm.restore()
    sheet.data.update()

    bone = rig.pose.bones["j_a"]
    bone.rotation_mode = 'XYZ'
    bone.rotation_euler = (1.2, 0.0, 0.4)
    bpy.context.view_layer.update()
    posed = smoothing.build_stroke(bpy.context, sheet, settings)
    check(np.allclose(posed.rest, rest, atol=1e-6) and rig.data.pose_position == 'POSE',
          "rest pose: distances are measured before posing, and the pose comes back")
    smooth.apply_all(posed, sheet)
    check(difference(smooth.by_name(sheet), reference) < 1e-6, "rest pose: posing doesn't change the result")


def test_odd_meshes():
    _rig, sheet, _owner = smooth.build()
    mesh = sheet.data
    count = len(mesh.vertices)
    mesh.vertices.add(3)  # a loose vertex, and two more under a triangle without area
    mesh.vertices[count].co = (0.5, 0.5, 0.0)
    mesh.vertices[count + 1].co = (0.6, 0.5, 0.0)
    mesh.vertices[count + 2].co = (0.7, 0.5, 0.0)
    mesh.edges.add(1)
    mesh.edges[len(mesh.edges) - 1].vertices = (count + 1, count + 2)
    mesh.update()
    stroke = new_stroke(sheet, merge_range=0.002)
    total = len(mesh.vertices)
    stroke.apply(list(range(total)), [1.0] * total)
    after = smooth.by_name(sheet)
    check(stroke.modified and float(np.abs(after["j_a"][count:]).max()) == 0.0,
          "odd meshes: loose vertices and wires are fine, and have no weights to give")

    empty = bpy.data.objects.new("Empty", bpy.data.meshes.new("Empty"))
    bpy.context.scene.collection.objects.link(empty)
    empty.vertex_groups.new(name="j_a")
    check(smoothing.SmoothStroke(empty, np.zeros((0, 3))).weld_count == 0, "odd meshes: an empty mesh is fine")


# -----------------------------------------------------------------------------
# Readiness and settings

def test_readiness():
    _rig, sheet, _owner = smooth.build()
    settings = use_settings()
    check(operators.check_ready(bpy.context, settings) is None, "ready: Smooth needs no body")
    settings.group_mode = 'ACTIVE'
    sheet.vertex_groups.active_index = sheet.vertex_groups["j_a"].index
    check(operators.check_ready(bpy.context, settings) is None, "ready: with an active group")
    sheet.vertex_groups["j_a"].lock_weight = True
    check("locked" in operators.check_ready(bpy.context, settings), "ready: the active group is locked")
    sheet.vertex_groups["j_a"].lock_weight = False
    settings.group_mode = 'ALL'
    for group in sheet.vertex_groups:
        group.lock_weight = True
    check("locked" in operators.check_ready(bpy.context, settings), "ready: every group is locked")
    for group in sheet.vertex_groups:
        group.lock_weight = False
        group.name = "other " + group.name
    check("No vertex group matches a bone" in operators.check_ready(bpy.context, settings), "ready: the groups match no bone")
    settings.group_mode = 'ACTIVE'
    check(operators.check_ready(bpy.context, settings) is not None, "ready: the active group isn't a bone")
    sheet.vertex_groups.clear()
    settings.group_mode = 'ALL'
    check(operators.check_ready(bpy.context, settings) is not None, "ready: no groups at all")
    try:
        smoothing.build_stroke(bpy.context, sheet, settings)
        raised = False
    except smoothing.SmoothError as error:
        raised = "no vertex groups" in str(error)
    check(raised, "build: says why it can't smooth")


def test_registered():
    settings = bpy.context.scene.magic_fit
    modes = [item.identifier for item in settings.bl_rna.properties["mode"].enum_items]
    general = [item.identifier for item in settings.bl_rna.properties["general_mode"].enum_items]
    check(modes[-2:] == ['SMOOTH', 'EARRING'] and general == ['COPY', 'STRAIGHTEN', 'SMOOTH'],
          "modes: Smooth comes after Face, Earring after it (files store their positions)")
    settings.mode = 'COPY'
    settings.mode = 'SMOOTH'
    check(settings.weights_tab == 'GENERAL' and settings.general_mode == 'SMOOTH',
          "modes: Smooth is on the General sub-tab, which brings it back")
    settings.weights_tab = 'HEELS'
    settings.weights_tab = 'GENERAL'
    check(settings.mode == 'SMOOTH', "modes: General brings Smooth back after another sub-tab")
    check('SMOOTH' in properties.GENERAL_MODES, "modes: it counts as a General mode")
    engine = inspect.signature(smoothing.SmoothStroke.__init__).parameters
    check(abs(engine["reach"].default - settings.bl_rna.properties["smooth_reach"].default) < 1e-9 and
          abs(engine["merge_range"].default - settings.bl_rna.properties["smooth_merge_range"].default) < 1e-9 and
          engine["join_folds"].default == settings.bl_rna.properties["smooth_use_folds"].default and
          engine["max_groups"].default == settings.bl_rna.properties["smooth_max_groups"].default,
          "defaults: the engine's match the settings'")
    settings.mode = 'COPY'


def main():
    magic_fit.register()
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    # Everything runs with SciPy's direct solver, and again with the conjugate gradients that are used
    # where SciPy isn't there.
    for use_scipy in (True, False):
        smoothing.USE_SCIPY = use_scipy
        print("== " + ("solving with SciPy (when it's there)" if use_scipy else "solving with conjugate gradients"))
        for test in tests:
            try:
                test()
            except Exception:
                FAILURES.append(test.__name__ + " raised")
                traceback.print_exc()
            finally:
                if bpy.context.object is not None and bpy.context.object.mode != 'OBJECT':
                    bpy.ops.object.mode_set(mode='OBJECT')
    smoothing.USE_SCIPY = True
    print("RESULT:", "FAILED" if FAILURES else "OK", len(FAILURES), "failure(s)")
    sys.exit(1 if FAILURES else 0)


main()
