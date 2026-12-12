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


DOME_HEIGHT, DOME_SIGMA = 0.03, 0.035


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def nipple_height(x, y):
    """A breast-like dome 30 mm high with a nipple on top, the size of a real body's: an areola 1.2 mm high to 12 mm out
    and a nub 3.1 mm higher to 5 mm out, both with steep sides (up to about 70 degrees)."""
    r = np.hypot(x, y)
    return (DOME_HEIGHT * np.exp(-0.5 * (x * x + y * y) / DOME_SIGMA ** 2) +
            0.0012 * smoothstep((0.012 - r) / 0.0015) + 0.0031 * smoothstep((0.005 - r) / 0.0015))


def dome_normal(points):
    """The dome's normal under ``points``, without the nipple."""
    x, y = points[:, 0], points[:, 1]
    z = DOME_HEIGHT * np.exp(-0.5 * (x * x + y * y) / DOME_SIGMA ** 2)
    return unit(np.stack((x * z, y * z, np.full_like(x, DOME_SIGMA ** 2)), axis=1))


def nipple_body(size=0.11, step=0.0006):
    """The dome with the nipple (see `nipple_height`) as an open body facing +Z, edges as long as a real body's there."""
    count = int(round(size / step)) + 1
    xs = np.linspace(-size / 2.0, size / 2.0, count)
    x, y = np.meshgrid(xs, xs, indexing="ij")
    co = np.stack((x.ravel(), y.ravel(), nipple_height(x, y).ravel()), axis=1)
    return body_surface(co, grid_tris(np.arange(count * count).reshape(count, count)))


def nipple_patch(body, inner):
    """A two-layer patch of cloth, 50 by 30 mm with edges 2.5 mm long, on the dome with its middle 30 mm below the nipple:
    positions, triangles, the twins, and how many of the triangles are the layers' (the others join them at the rim)."""
    xs = np.arange(-0.025, 0.025 + 1e-9, 0.0025)
    ys = np.arange(-0.015, 0.015 + 1e-9, 0.0025) - 0.03
    x, y = np.meshgrid(xs, ys, indexing="ij")
    near = body.nearest(np.stack((x.ravel(), y.ravel(), nipple_height(x, y).ravel()), axis=1))
    tris = grid_tris(np.arange(x.size).reshape(x.shape))
    co, all_tris, pairs = two_layers(near.location, near.normal, tris, inner=inner)
    return co, all_tris, pairs, 2 * len(tris)


def block(x0, x1, y0, y1, bottom, top, step):
    """A closed block over x0..x1 by y0..y1, from ``bottom`` up to ``top`` (a height, or one per x and y), its top and
    bottom grids ``step`` apart: positions and triangles."""
    x, y = np.meshgrid(np.linspace(x0, x1, int(round((x1 - x0) / step)) + 1),
                       np.linspace(y0, y1, int(round((y1 - y0) / step)) + 1), indexing="ij")
    z = top(x, y) if callable(top) else np.full(x.shape, top)
    co = np.concatenate((np.stack((x.ravel(), y.ravel(), z.ravel()), axis=1),
                         np.stack((x.ravel(), y.ravel(), np.full(x.size, bottom)), axis=1)))
    upper = np.arange(x.size).reshape(x.shape)
    rim = np.concatenate((upper[:, 0], upper[-1, 1:], upper[-2::-1, -1], upper[0, -2:0:-1]))
    after = np.roll(rim, -1)
    return co, np.concatenate((grid_tris(upper), grid_tris(upper + x.size)[:, ::-1],
                               np.stack((rim, rim + x.size, after + x.size), axis=1),
                               np.stack((rim, after + x.size, after), axis=1)))


def blocks(*parts):
    """A body made of the blocks ``parts`` (see `block`)."""
    starts = np.cumsum([0] + [len(co) for co, _tris in parts])
    return body_surface(np.concatenate([co for co, _tris in parts]),
                        np.concatenate([tris + start for (_co, tris), start in zip(parts, starts)]))


def flat_cloth(middle):
    """A two-layer square of cloth 30 by 30 mm with edges 2.5 mm long, ``INNER`` over the ground (z = 0), its middle at
    x = ``middle``: positions, triangles, the twins."""
    xs = np.arange(-0.015, 0.015 + 1e-9, 0.0025)
    x, y = np.meshgrid(xs + middle, xs, indexing="ij")
    flat = np.stack((x.ravel(), y.ravel(), np.zeros(x.size)), axis=1)
    return two_layers(flat, np.tile([0.0, 0.0, 1.0], (len(flat), 1)), grid_tris(np.arange(x.size).reshape(x.shape)))


def new_folds(before, after, tris):
    """How many pairs of neighboring triangles fold over by more than 60 degrees after, and didn't before."""
    sides = np.sort(np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]])), axis=1)
    owner = np.tile(np.arange(len(tris)), 3)
    order = np.lexsort((sides[:, 1], sides[:, 0]))
    sides, owner = sides[order], owner[order]
    shared = (sides[1:] == sides[:-1]).all(axis=1)
    a, b = owner[:-1][shared], owner[1:][shared]

    def folded(co):
        normals = unit(np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]]))
        return np.einsum("ij,ij->i", normals[a], normals[b]) < 0.5

    return int((folded(after) & ~folded(before)).sum())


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
    change = near.distance - before.distance
    check(change.min() > -0.00005 and change.max() < 0.001,
          "every vertex is about as far from the body as before ({:.3f} mm closer, {:.3f} mm farther at most)".format(
              -change.min() * 1000, change.max() * 1000))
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
    change = CHEST.nearest(after).distance - CHEST.nearest(co).distance
    check(len(slide.indices) == len(co) and change.min() > -0.00005 and change.max() < 0.001,
          "every vertex follows and keeps about its distance ({:.3f} mm closer, {:.3f} mm farther at most)".format(
              -change.min() * 1000, change.max() * 1000))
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


def test_over_the_nipple():
    # Cloth slid up over a small, steep bump (a nipple) goes over it as a whole: not pushed around its sides, where
    # the body's closest spots face sideways, so it doesn't crumple, and the bump doesn't come through it. That is
    # why distances are kept from the body smoothed, and the cloth is lifted over what pokes out of it.
    body = nipple_body()
    tip = np.array([0.0, 0.0, nipple_height(0.0, 0.0)])
    for case, inner, size in (("the whole patch", INNER, None), ("one vertex, proportional 4 cm", 0.0005, 0.04)):
        co, tris, pairs, layered = nipple_patch(body, inner)
        selected = np.ones(len(co), bool)
        if size is not None:
            # The middle of the outer layer's top hem.
            outer = np.arange(len(co) // 2, len(co))
            selected[:] = False
            selected[outer[np.argmin(10.0 * np.abs(co[outer, 0]) - co[outer, 1])]] = True
        slide = slider(body, co, tris, selected, proportional_size=size)
        for _ in range(15):
            slide.slide(np.array([0.0, 0.002, 0.0]))
        after = slide.co
        went = np.linalg.norm(after[selected] - co[selected], axis=1).mean()
        check(went > 0.02, "{}: it went up over the nipple ({:.1f} of 30 mm)".format(case, went * 1000))
        folds = new_folds(co, after, tris)
        check(folds == 0, "{}: nothing folds over ({} new folds)".format(case, folds))
        middles = np.concatenate((after[tris].mean(axis=1), 0.5 * (after[pairs[:, 0]] + after[pairs[:, 1]]),
                                  0.5 * (after[edges_of(tris)[:, 0]] + after[edges_of(tris)[:, 1]])))
        inside = int((body.nearest(middles).distance < -0.0003).sum())
        check(inside == 0, "{}: the nipple doesn't come through it ({} triangle and edge middles inside)".format(case, inside))
        layers = tris[:layered]
        was = np.sign(np.einsum("ij,ij->i", np.cross(co[layers[:, 1]] - co[layers[:, 0]], co[layers[:, 2]] - co[layers[:, 0]]),
                                dome_normal(co[layers].mean(axis=1))))
        now = np.sign(np.einsum("ij,ij->i", np.cross(after[layers[:, 1]] - after[layers[:, 0]],
                                                     after[layers[:, 2]] - after[layers[:, 0]]),
                                dome_normal(after[layers].mean(axis=1))))
        flips = int((was != now).sum())
        check(flips == 0, "{}: no triangle flipped over ({})".format(case, flips))
        lifted = body.nearest(after).distance - body.nearest(co).distance
        check(lifted.min() > -0.0005 and np.percentile(lifted, 95) < 0.002 and lifted.max() < 0.003,
              "{}: it stands off the body by no more than the nipple is high ({:.2f} mm at most, {:.2f} mm for 95%; "
              "{:.2f} mm closer at most)".format(case, lifted.max() * 1000, np.percentile(lifted, 95) * 1000,
                                                 -lifted.min() * 1000))
        if size is None:
            edges = edges_of(tris)
            near = np.linalg.norm(0.5 * (after[edges[:, 0]] + after[edges[:, 1]]) - tip, axis=1) < 0.015
            kept = ratios(co, after, edges[near])
            check(near.sum() > 100 and np.percentile(kept, 1) > 0.8 and np.percentile(kept, 99) < 1.25,
                  "{}: over the nipple it keeps its edge lengths ({})".format(case, spread(kept)))
            gap = gaps(co, after, pairs)
            check(np.percentile(gap, 99) < 1.35, "{}: the two layers keep their gap ({})".format(case, spread(gap)))


def test_off_the_nipple():
    # Cloth slid off a small, steep bump (a nipple) settles back to within 1 mm (`sliding.SETTLE`) of its distance
    # from the body: it doesn't keep the bump's height, though its start distance from the smoothed body, measured
    # over the bump, includes it.
    body = nipple_body()
    tip = np.array([0.0, 0.0, nipple_height(0.0, 0.0)])
    xs = np.arange(-0.015, 0.015 + 1e-9, 0.0025)
    x, y = np.meshgrid(xs, xs, indexing="ij")
    near = body.nearest(np.stack((x.ravel(), y.ravel(), nipple_height(x, y).ravel()), axis=1))
    co, tris, pairs = two_layers(near.location, near.normal, grid_tris(np.arange(x.size).reshape(x.shape)), inner=0.0005)
    slide = slider(body, co, tris, np.ones(len(co), bool))
    for _ in range(20):
        slide.slide(np.array([0.0, -0.002, 0.0]))
    after = slide.co
    went = np.linalg.norm(after - co, axis=1).mean()
    check(went > 0.035, "it went down off the nipple ({:.1f} of 40 mm)".format(went * 1000))
    change = body.nearest(after).distance - body.nearest(co).distance
    on_tip = np.linalg.norm(co - tip, axis=1) < 0.005
    check(change.max() < 0.003 and np.percentile(change, 95) < 0.0015,
          "it settles back to within about 1 mm of its distance from the body ({:.2f} mm farther at most, {:.2f} mm "
          "for 95%, {:.2f} mm for what lay on the nipple's tip)".format(change.max() * 1000, np.percentile(change, 95) * 1000,
                                            change[on_tip].max() * 1000))
    folds = new_folds(co, after, tris)
    edges = edges_of(tris)
    middles = np.concatenate((after[tris].mean(axis=1), 0.5 * (after[pairs[:, 0]] + after[pairs[:, 1]]),
                              0.5 * (after[edges[:, 0]] + after[edges[:, 1]])))
    inside = int((body.nearest(middles).distance < -0.0003).sum())
    check(folds == 0 and inside == 0, "nothing folds over ({} new folds) or goes into the body ({} triangle and edge "
                                      "middles inside)".format(folds, inside))
    kept = ratios(co, after, edges)
    check(np.percentile(kept, 1) > 0.75, "it keeps its edge lengths ({})".format(spread(kept)))
    # The layers' gap isn't checked: on the nipple's steep side the two layers' lines meet the body at different
    # start distances, and pairs there can spread.


def test_across_a_crease():
    # Cloth slid from flat ground across a narrow crease or gap bridges it: only cloth that started on a bump settles
    # back, so this isn't pulled down into it, and nothing folds.
    crease = blocks(block(-0.06, 0.06, -0.06, 0.06, -0.05, lambda x, y: -0.006 * np.exp(-0.5 * (x / 0.003) ** 2), 0.0005))
    gap = blocks(block(-0.08, -0.003, -0.04, 0.04, -0.02, 0.0, 0.001), block(0.003, 0.08, -0.04, 0.04, -0.02, 0.0, 0.001))
    for case, body in (("a crease 6 mm deep", crease), ("a gap 6 mm wide", gap)):
        co, tris, _pairs = flat_cloth(-0.03)
        slide = slider(body, co, tris, np.ones(len(co), bool))
        for _ in range(15):
            slide.slide(np.array([0.002, 0.0, 0.0]))
        folds = new_folds(co, slide.co, tris)
        check(folds == 0, "across {}: nothing folds ({} new folds, {:.2f} mm lower at most)".format(
            case, folds, -(slide.co[:, 2] - co[:, 2]).min() * 1000))


def test_line_to_another_part():
    # Cloth hanging over the edge of a ledge, whose lines meet only the floor far below it, doesn't take the floor
    # for the body under it: pulled back onto the ledge, it isn't lifted by as much as the floor was below it (50 mm).
    # It does rise some: what hung over the edge keeps its distance from the body smoothed around the edge.
    body = blocks(block(-0.08, 0.0, -0.04, 0.04, -0.005, 0.0, 0.001), block(-0.08, 0.08, -0.04, 0.04, -0.09, -0.05, 0.004))
    co, tris, _pairs = flat_cloth(0.0)
    slide = slider(body, co, tris, np.ones(len(co), bool))
    for _ in range(5):
        slide.slide(np.array([-0.002, 0.0, 0.0]))
    rise = (slide.co[:, 2] - co[:, 2]).max()
    check(rise < 0.02, "pulled back onto a ledge, it isn't lifted by the floor below ({:.2f} mm higher at most)".format(
        rise * 1000))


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


def test_smoothed_in_blocks():
    # The body smoothed at its vertices is worked out a block at a time, as a slide reaches them: asked for a few
    # vertices first and then all, or all at once, every vertex comes out the same, to the bit.
    every = np.arange(len(CHEST.co))
    few = np.flatnonzero(np.linalg.norm(CHEST.co - APEX, axis=1) < 0.02)
    pieces = body_surface(CHEST.co, CHEST.corners)
    pieces.smoothed_vertices(sliding.SMOOTHING, few)
    done = pieces._smoothed_vertices[sliding.SMOOTHING][2]
    first = int(done.sum())
    apart = pieces.smoothed_vertices(sliding.SMOOTHING, every)
    whole = body_surface(CHEST.co, CHEST.corners).smoothed_vertices(sliding.SMOOTHING, every)
    check(0 < first < len(done) and done.all(),
          "asked for a few vertices, only the blocks under them are worked out ({} of {})".format(first, len(done)))
    check(all(np.array_equal(a, b) for a, b in zip(apart, whole)),
          "a few vertices first and then all, or all at once: the same smoothed body, to the bit")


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
    change = CHEST.nearest(slide.co).distance - CHEST.nearest(co).distance
    went = np.linalg.norm(slide.co.mean(axis=0) - co.mean(axis=0))
    check(change.min() > -0.00005 and change.max() < 0.001 and went > 0.03,
          "it still slides ({:.1f} mm) and keeps about every distance ({:.3f} mm closer, {:.3f} mm farther at most)".format(
              went * 1000, -change.min() * 1000, change.max() * 1000))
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
