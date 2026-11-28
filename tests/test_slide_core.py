"""Headless tests for Fit Slide's engine (`magic_fit.sliding`), next to moving the mesh and shrinkwrapping it.

Run from the repository root:
    blender -b --factory-startup --python tests/test_slide_core.py
"""

import math
import os
import sys
import traceback

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = os.path.join(ROOT, "deps")
if os.path.isdir(DEPS):
    sys.path.insert(0, DEPS)
sys.path.insert(0, ROOT)

from magic_fit import fitting, moving, sliding  # noqa: E402
from magic_fit.robust_transfer import dependencies  # noqa: E402

FAILURES = []
INNER, THICK = 0.0015, 0.0015


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def body_surface(co, tris):
    co = np.ascontiguousarray(co, dtype=np.float64)
    tris = np.ascontiguousarray(tris, dtype=np.int64)
    return fitting.BodySurface(co, tris, BVHTree.FromPolygons(co.tolist(), tris.tolist(), all_triangles=True))


def grid_tris(index):
    """Triangles of a grid whose vertex at (column, row) is ``index[column, row]``, facing +Z when columns
    run along X and rows along Y."""
    a, b = index[:-1, :-1].ravel(), index[1:, :-1].ravel()
    c, d = index[1:, 1:].ravel(), index[:-1, 1:].ravel()
    return np.concatenate((np.stack((a, b, c), axis=1), np.stack((a, c, d), axis=1)))


def edges_of(tris):
    edges = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    return np.unique(np.sort(edges, axis=1), axis=0)


def flat_body(size=1.0, count=41):
    """A flat floor facing +Z."""
    xs = np.linspace(-size / 2.0, size / 2.0, count)
    co = np.array([(x, y, 0.0) for x in xs for y in xs])
    return body_surface(co, grid_tris(np.arange(count * count).reshape(count, count)))


APEX = None


def chest_body(bump=0.05, sigma=0.045, n=120):
    """A closed torso (an ellipsoid) with a breast-like bump on its front (-Y), whose top is ``APEX``."""
    global APEX
    radii = np.array([0.16, 0.11, 0.35])
    theta = np.linspace(0.0, math.pi, n)[1:-1]
    phi = np.linspace(0.0, 2.0 * math.pi, 2 * n, endpoint=False)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    base = np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)), axis=-1) * radii
    apex = unit(np.array([0.07, -0.11, 0.08]) / radii) * radii
    d = np.linalg.norm(base - apex, axis=-1)
    out = base + (bump * np.exp(-0.5 * (d / sigma) ** 2))[..., None] * unit(base / radii ** 2)
    APEX = apex + bump * unit(apex / radii ** 2)
    rows, cols = out.shape[:2]
    co = np.concatenate((out.reshape(-1, 3), [[0, 0, radii[2]], [0, 0, -radii[2]]]))
    index = np.arange(rows * cols).reshape(rows, cols)
    a, b = index[:-1], index[1:]
    a2, b2 = np.roll(a, -1, axis=1), np.roll(b, -1, axis=1)
    top, bottom = rows * cols, rows * cols + 1
    first, last = index[0], index[-1]
    tris = np.concatenate((
        np.stack((a, b, b2), -1).reshape(-1, 3), np.stack((a, b2, a2), -1).reshape(-1, 3),
        np.stack((np.full(cols, top), first, np.roll(first, -1)), -1),
        np.stack((np.full(cols, bottom), np.roll(last, -1), last), -1),
    ))
    return body_surface(co, tris)


def two_layers(co, normals, tris, inner=INNER, thick=THICK):
    """A sheet (``co``, ``tris``) as cloth with two layers, ``inner`` and ``inner + thick`` off along
    ``normals``, joined around the rim. Returns positions, triangles, and the vertices' twins on the other layer."""
    n = len(co)
    sides = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    keys = np.sort(sides, axis=1)
    keys = keys[:, 0] * n + keys[:, 1]
    once, counts = np.unique(keys, return_counts=True)
    rim = sides[np.isin(keys, once[counts == 1])]
    positions = np.concatenate((co + inner * normals, co + (inner + thick) * normals))
    all_tris = np.concatenate((
        tris[:, ::-1], tris + n,
        np.stack((rim[:, 0], rim[:, 1], rim[:, 1] + n), -1), np.stack((rim[:, 0], rim[:, 1] + n, rim[:, 0] + n), -1),
    ))
    return positions, all_tris, np.stack((np.arange(n), np.arange(n) + n), axis=1)


def flat_patch(size=0.06, count=21, **layers):
    """A two-layer square of cloth lying on the floor, and each vertex's place in it (x, y)."""
    xs = np.linspace(-size / 2.0, size / 2.0, count)
    flat = np.array([(x, y, 0.0) for x in xs for y in xs])
    tris = grid_tris(np.arange(count * count).reshape(count, count))
    co, tris, pairs = two_layers(flat, np.tile([0.0, 0.0, 1.0], (len(flat), 1)), tris, **layers)
    return co, tris, pairs, np.concatenate((flat[:, :2], flat[:, :2]))


def cup(body, radius=0.07, step=0.004):
    """A two-layer cup over the chest's bump: a disk laid onto the body around ``APEX``. Returns positions,
    triangles, the twins, and each vertex's distance from the middle of the disk."""
    normal = body.nearest(APEX[None, :]).normal[0]
    side = unit(np.cross([0.0, 0.0, 1.0], normal))
    up = np.cross(normal, side)
    count = 2 * int(round(radius / step)) + 1
    us = (np.arange(count) - count // 2) * step
    u, v = np.meshgrid(us, us, indexing="ij")
    near = body.nearest(APEX + u.reshape(-1, 1) * side + v.reshape(-1, 1) * up)
    reach = np.hypot(u, v).ravel()
    index = np.arange(count * count).reshape(count, count)
    tris = grid_tris(index)
    tris = tris[(reach[tris] <= radius).all(axis=1)]
    used = np.unique(tris)
    local = np.full(count * count, -1)
    local[used] = np.arange(len(used))
    co, tris, pairs = two_layers(near.location[used], near.normal[used], local[tris])
    return co, tris, pairs, np.concatenate((reach[used], reach[used]))


def shrinkwrapped(body, co, tris, offset):
    """Blender's Shrinkwrap modifier (nearest surface point) on the mesh at ``co``: the positions it gives."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    body_mesh = bpy.data.meshes.new("Body")
    body_mesh.from_pydata(body.co.tolist(), [], body.corners.tolist())
    body_object = bpy.data.objects.new("Body", body_mesh)
    cloth_mesh = bpy.data.meshes.new("Cloth")
    cloth_mesh.from_pydata(co.tolist(), [], tris.tolist())
    cloth = bpy.data.objects.new("Cloth", cloth_mesh)
    for obj in (body_object, cloth):
        bpy.context.scene.collection.objects.link(obj)
    modifier = cloth.modifiers.new("Shrinkwrap", 'SHRINKWRAP')
    modifier.target = body_object
    modifier.wrap_method = 'NEAREST_SURFACEPOINT'
    modifier.wrap_mode = 'ON_SURFACE'
    modifier.offset = offset
    mesh = cloth.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    out = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", out)
    for obj in (body_object, cloth):
        bpy.data.objects.remove(obj)
    return out.reshape(-1, 3).astype(np.float64)


def ratios(before, after, edges):
    return (np.linalg.norm(after[edges[:, 0]] - after[edges[:, 1]], axis=1) /
            np.linalg.norm(before[edges[:, 0]] - before[edges[:, 1]], axis=1))


def gaps(before, after, pairs):
    return (np.linalg.norm(after[pairs[:, 0]] - after[pairs[:, 1]], axis=1) /
            np.linalg.norm(before[pairs[:, 0]] - before[pairs[:, 1]], axis=1))


def facing(body, co, tris):
    """Per triangle: how much it faces away from the body (-1..1)."""
    a, b, c = (co[tris[:, k]] for k in range(3))
    return np.einsum("ij,ij->i", unit(np.cross(b - a, c - a)), body.nearest((a + b + c) / 3.0).normal)


def spread(values):
    return " ".join("{:.2f}".format(v) for v in np.percentile(values, (1, 5, 50, 95, 99)))


def slider(body, co, tris, selected, movable=None, **options):
    options.setdefault("max_distance", 0.05)
    return sliding.FitSlide(body, co, edges_of(tris), selected, np.ones(len(co), bool) if movable is None else movable,
                            tris=tris, **options)


FLAT = flat_body()
CHEST = chest_body()
CUP = cup(CHEST)
SIDE = np.array([1.0, 0.0, 0.0])  # off the bump, toward the arm


def test_flat_body_is_fit_move():
    # On a flat body there is nothing to follow: a slide along it is Fit Move's move.
    co, tris, _pairs, place = flat_patch()
    selected = np.hypot(place[:, 0], place[:, 1]) < 0.008
    move = np.array([0.03, 0.01, 0.0])
    plain = moving.FitMove(co, edges_of(tris), selected, np.ones(len(co), bool), tris=tris, proportional_size=0.02)
    slide = slider(FLAT, co, tris, selected, proportional_size=0.02)
    indices = slide.slide(move)
    check(np.array_equal(np.sort(indices), np.sort(plain.indices)) and len(indices) < len(co),
          "flat body: the vertices Fit Move moves ({} of {})".format(len(indices), len(co)))
    off = np.abs(slide.co - plain.positions(move, np.arange(len(co)))).max()
    check(off < 1e-7, "flat body: moved as Fit Move does, shares and all (off by {:.1e} m)".format(off))
    # A move that leaves the body goes along it, as far as it is long.
    slide = slider(FLAT, co, tris, np.ones(len(co), bool))
    slide.slide(np.array([0.02, 0.0, 0.01]))
    went = slide.co - co
    check(np.abs(went - [math.hypot(0.02, 0.01), 0.0, 0.0]).max() < 1e-7,
          "flat body: a move up off the body goes along it instead, just as far ({:.2f} mm)".format(went[0, 0] * 1000))


def test_view():
    # With the direction the user looks along, the move is laid onto the body along it: on screen, the
    # mesh goes where the mouse went.
    co, tris, _pairs, _place = flat_patch()
    slide = slider(FLAT, co, tris, np.ones(len(co), bool))
    slide.slide(np.array([0.02, 0.0, 0.01]), view=np.array([0.0, 0.6, -0.8]))
    went = slide.co - co
    check(np.abs(went - [0.02, 0.0075, 0.0]).max() < 1e-7,
          "looked at from an angle, the move lands where the view puts it on the body ({})".format(
              np.round(went[0] * 1000, 2)))


def test_cup_off_the_bump():
    # The request: a cup pulled sideways off the breast, 6 cm.
    co, tris, pairs, _reach = CUP
    edges = edges_of(tris)
    before = CHEST.nearest(co)
    slide = slider(CHEST, co, tris, np.ones(len(co), bool))
    slide.slide(0.06 * SIDE)
    after = slide.co
    check(np.array_equal(slide.touched, np.arange(len(co))), "the whole cup moves")
    near = CHEST.nearest(after)
    change = np.abs(near.distance - before.distance).max()
    check(change < 1e-6, "every vertex is as far from the body as before (off by {:.1e} m at most)".format(change))
    check(int((near.distance < 0.0).sum()) == 0, "nothing went into the body")
    gap = gaps(co, after, pairs)
    check(0.97 < np.median(gap) < 1.03 and np.percentile(gap, 95) < 1.25 and gap.min() > 0.75,
          "the two layers keep their gap ({})".format(spread(gap)))
    kept = ratios(co, after, edges)
    check(np.percentile(kept, 1) > 0.85 and np.percentile(kept, 99) < 1.2,
          "the cup keeps its edge lengths, though it lies on another shape now ({})".format(spread(kept)))
    was, now = facing(CHEST, co, tris), facing(CHEST, after, tris)
    flat = np.abs(was) > 0.5
    check(int((np.sign(now[flat]) != np.sign(was[flat])).sum()) == 0, "no triangle flipped over")
    went = np.linalg.norm(after.mean(axis=0) - co.mean(axis=0))
    check(0.045 < went < 0.066, "it went about as far as it was led ({:.1f} of 60 mm)".format(went * 1000))

    # Moving the cup there and shrinkwrapping it is what this replaces: it flattens the layers into one.
    theirs = shrinkwrapped(CHEST, co + 0.06 * SIDE, tris, INNER)
    their_gap = gaps(co, theirs, pairs)
    check(np.median(their_gap) < 0.5 < np.median(gap),
          "Shrinkwrap after the same move flattens the layers (gap x{:.2f}, here x{:.2f})".format(
              np.median(their_gap), np.median(gap)))
    their_edges = ratios(co, theirs, edges)
    check(np.percentile(their_edges, 1) < 0.5 < np.percentile(kept, 1),
          "and squashes the edges ({})".format(spread(their_edges)))


def test_cloth_around_follows():
    # Part of the cup grabbed, the cloth around it following by proportional editing: it gets shorter ahead
    # and longer behind, as with any proportional move (on a body this curved, somewhat more), and nothing folds.
    co, tris, pairs, reach = CUP
    edges = edges_of(tris)
    selected = reach < 0.03
    slide = slider(CHEST, co, tris, selected, proportional_size=0.06)
    slide.slide(0.025 * SIDE)
    after = slide.co
    change = np.abs(CHEST.nearest(after).distance - CHEST.nearest(co).distance).max()
    check(len(slide.indices) == len(co) and change < 1e-6,
          "every vertex follows and keeps its distance (off by {:.1e} m at most)".format(change))
    grabbed = ratios(co, after, edges[selected[edges].all(axis=1)])
    check(np.percentile(grabbed, 1) > 0.85 and np.percentile(grabbed, 99) < 1.2,
          "the grabbed part keeps its edge lengths ({})".format(spread(grabbed)))
    around = edges[~selected[edges].all(axis=1)]
    rest = ratios(co, after, around)
    plain = moving.FitMove(co, edges, selected, np.ones(len(co), bool), tris=tris, proportional_size=0.06)
    theirs = ratios(co, plain.positions(0.025 * SIDE, np.arange(len(co))), around)
    check(np.percentile(rest, 1) > 0.3 and np.percentile(rest, 99) < 1.8,
          "the cloth around it takes up the move ({}; a plain proportional move: {})".format(spread(rest), spread(theirs)))
    was, now = facing(CHEST, co, tris), facing(CHEST, after, tris)
    flat = np.abs(was) > 0.5
    check(int((np.sign(now[flat]) != np.sign(was[flat])).sum()) == 0, "no triangle flipped over")
    gap = gaps(co, after, pairs)
    check(0.97 < np.median(gap) < 1.03 and np.percentile(gap, 95) < 1.25, "the layers keep their gap ({})".format(spread(gap)))


def test_reach_and_hidden():
    co, tris, _pairs, reach = CUP
    selected = reach < 0.01
    hidden = (co @ SIDE > APEX @ SIDE + 0.012)
    slide = slider(CHEST, co, tris, selected, ~hidden, proportional_size=0.03, fade_distance=0.0)
    slide.slide(0.02 * SIDE)
    moved = np.linalg.norm(slide.co - co, axis=1) > 0.0
    check(not moved[hidden].any(), "hidden vertices stay")
    check(np.array_equal(np.flatnonzero(moved), np.sort(slide.indices)) and 0 < moved.sum() < (~hidden).sum(),
          "only what proportional editing reaches moves ({} of {} vertices)".format(int(moved.sum()), len(co)))
    went = np.linalg.norm(slide.co - co, axis=1)
    part = (slide.share > 0.3) & (slide.share < 0.7)
    check(part.any() and (went[part] < 0.9 * went[selected].mean()).all() and (went[part] > 0.0).all(),
          "vertices it reaches partly go less far than the selection")


def test_restart_and_replay():
    co, tris, _pairs, reach = CUP
    selected = reach < 0.02
    path = ((0.02 * SIDE, None), (np.array([0.004, 0.0, 0.008]), np.array([0.0, 1.0, 0.0])), (0.015 * SIDE, None))
    slide = slider(CHEST, co, tris, selected, proportional_size=0.02)
    for delta, view in path:
        slide.slide(delta, view)
    first = slide.co.copy()
    slide.restart()
    check(np.array_equal(slide.co, co), "restart puts every vertex back exactly")
    for delta, view in path:
        slide.slide(delta, view)
    check(np.abs(slide.co - first).max() < 1e-12, "the same path again ends in the same place")
    # Another proportional size while sliding: as if the slide had been made with it from the start.
    slide.set_proportional(0.035)
    slide.restart()
    for delta, view in path:
        slide.slide(delta, view)
    fresh = slider(CHEST, co, tris, selected, proportional_size=0.035)
    for delta, view in path:
        fresh.slide(delta, view)
    off = np.abs(slide.co - fresh.co).max()
    check(off < 1e-9 and len(slide.indices) == len(fresh.indices) > int((np.abs(first - co).max(axis=1) > 0).sum()),
          "a larger proportional size, slid again: the same as starting with it (off by {:.1e} m)".format(off))
    slide.set_proportional(0.02)
    slide.restart()
    for delta, view in path:
        slide.slide(delta, view)
    check(np.abs(slide.co - first).max() < 1e-9 and len(slide.touched) == len(fresh.indices),
          "back to the smaller size: what it no longer reaches is back in place, and still counts as touched")


def test_loose_parts():
    # A sheet standing on the floor, 10 cm tall: only its foot is close enough to follow the body.
    xs, zs = np.linspace(-0.02, 0.02, 9), np.linspace(0.002, 0.1, 50)
    co = np.array([(x, 0.0, z) for x in xs for z in zs])
    tris = grid_tris(np.arange(len(co)).reshape(len(xs), len(zs)))
    slide = slider(FLAT, co, tris, np.ones(len(co), bool), max_distance=0.05)
    cling = slide.cling[slide.weld]
    z = co[:, 2]
    check((cling[z < 0.025] == 1.0).all() and (cling[z > 0.05] == 0.0).all() and
          ((cling[(z > 0.026) & (z < 0.049)] > 0.0) & (cling[(z > 0.026) & (z < 0.049)] < 1.0)).all(),
          "parts beyond Max Distance don't follow the body, parts within half of it do fully")
    slide.slide(np.array([0.03, 0.0, 0.0]))
    check(np.abs(slide.co - co - [0.03, 0.0, 0.0]).max() < 1e-7, "loose parts move along with the rest")
    check((slider(FLAT, co, tris, np.ones(len(co), bool), max_distance=None).cling == 1.0).all(),
          "without a Max Distance everything follows the body")
    # Cloth hanging past an open edge of the body (below a torso on its own) has no body to follow.
    small = flat_body(size=0.04, count=9)
    co, tris, _pairs, place = flat_patch()
    slide = slider(small, co, tris, np.ones(len(co), bool))
    cling = slide.cling[slide.weld]
    out = np.abs(place).max(axis=1)
    check((cling[out > 0.0205] == 0.0).all() and (cling[out < 0.0195] == 1.0).all(),
          "nor do parts past an open edge of the body")


def test_without_scipy():
    # The shape-keeping part needs SciPy; without it the slide still moves and keeps the distances.
    co, tris, _pairs, _reach = CUP
    selected = np.ones(len(co), bool)
    eased = slider(CHEST, co, tris, selected)
    eased.slide(0.04 * SIDE)
    missing = dependencies.missing
    dependencies.missing = lambda: ["SciPy"]
    try:
        slide = slider(CHEST, co, tris, selected)
        slide.slide(0.04 * SIDE)
    finally:
        dependencies.missing = missing
    check(slide._system == () and bool(eased._system), "without SciPy the easing is left out")
    change = np.abs(CHEST.nearest(slide.co).distance - CHEST.nearest(co).distance).max()
    went = np.linalg.norm(slide.co.mean(axis=0) - co.mean(axis=0))
    check(change < 1e-6 and went > 0.03, "it still slides ({:.1f} mm) and keeps every distance".format(went * 1000))
    edges = edges_of(tris)
    plain, kept = ratios(co, slide.co, edges), ratios(co, eased.co, edges)
    check(np.percentile(kept, 99) - np.percentile(kept, 1) < np.percentile(plain, 99) - np.percentile(plain, 1),
          "with it, edges keep their lengths better ({} against {})".format(spread(kept), spread(plain)))


def test_mouse_speed():
    # Led there in many small moves or in a few long ones, the cup ends up in about the same place.
    co, tris, _pairs, reach = CUP
    selected = reach < 0.045
    view = -CHEST.nearest(APEX[None, :]).normal[0]
    slow = slider(CHEST, co, tris, selected, proportional_size=0.06)
    for _ in range(40):
        slow.slide(0.001 * SIDE, view)
    fast = slider(CHEST, co, tris, selected, proportional_size=0.06)
    for _ in range(2):
        fast.slide(0.02 * SIDE, view)
    off = np.linalg.norm(slow.co - fast.co, axis=1)
    check(off.max() < 0.003 and np.median(off) < 0.001,
          "40 moves of 1 mm against 2 of 20 mm: {:.2f} mm apart at most, {:.2f} mm in the middle".format(
              off.max() * 1000, np.median(off) * 1000))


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
