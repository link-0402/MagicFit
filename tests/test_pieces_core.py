"""Headless tests of Line Up for unrigged pieces (`magic_fit.pieces`): recognizing the prims of a .dae export,
placing them on the body they were made for, finding and loading that body's file, and Line Up running them.

Run: blender --background --factory-startup --python tests/test_pieces_core.py
"""

import os
import sys
import tempfile
import time
import traceback

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "deps"))  # SciPy, for placing pieces

import lineup as fixture  # noqa: E402
import magic_fit  # noqa: E402
from magic_fit import filebodies, lineup, operators, pieces, sourcebody  # noqa: E402

FAILURES = []
SHARED = (0.3, -0.2, 0.05)


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


def cut(names=("top", "skirt", "boot_l"), shared=SHARED, body=None):
    """The pieces' body and prims cut from it: (body, rig, joints, [(prim, true centre)...])."""
    if body is None:
        fixture.clear()
        body, rig, joints = fixture.build_piece_body()
    else:
        rig = joints = None
    regions = [(name, fixture.PIECE_REGIONS[name]) for name in names]
    return body, rig, joints, fixture.prims_from(body, regions, shared)


def world_bounds(obj):
    corners = np.array([tuple(obj.matrix_world @ v.co) for v in obj.data.vertices])
    return corners.min(axis=0), corners.max(axis=0)


# -----------------------------------------------------------------------------
# Recognizing an import

def test_is_prim():
    body, _rig, _joints, made = cut(("top",))
    prim = made[0][0]
    check(pieces.is_prim(prim), "prim: an exported piece is a prim")
    check(not pieces.is_prim(body), "prim: the body is not")
    grouped = fixture.box_prim("Grouped", (0.2, 0.3, 0.4), SHARED)
    grouped.vertex_groups.new(name="mChest")
    check(not pieces.is_prim(grouped), "prim: a piece with vertex groups is not")
    big = fixture.mesh_object("Big", [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], [], [])
    check(not pieces.is_prim(big), "prim: a cube of size 2 is not")
    pieces.bake(prim)
    bpy.context.view_layer.update()  # as after Ctrl+A: Line Up's panel asks once Blender has updated
    check(not pieces.is_prim(prim), "prim: a piece with its scale applied is not")


def test_import_state():
    body, _rig, _joints, made = cut()
    prims = [prim for prim, _centre in made]
    root = fixture.root_prim()
    check(pieces.import_state(prims + [root]) == 'IMPORT', "state: prims and their root are an import")
    check(pieces.import_state(prims + [body]) == 'MIXED', "state: prims with other meshes are mixed")
    check(pieces.import_state([root]) == 'MIXED', "state: a lone root prim is not an import")
    check(pieces.import_state([body]) == 'NONE', "state: no prims")


def test_import_state_small_pieces():
    # Earrings or nails: every piece as small as a root prim. They share the export's spot, its root doesn't.
    fixture.clear()
    studs = [fixture.box_prim("Stud {:d}".format(k), (0.03, 0.02, 0.04), SHARED) for k in range(3)]
    root = fixture.root_prim()
    check(pieces.import_state(studs + [root]) == 'IMPORT', "state: small pieces and their root are an import")
    found, roots = pieces.split_import(studs + [root])
    check(set(found) == set(studs) and roots == [root], "split: small pieces and their root ({:d} pieces, roots "
          "{!s})".format(len(found), [obj.name for obj in roots]))
    check(pieces.import_state(studs) == 'IMPORT' and pieces.split_import(studs)[1] == [],
          "state: small pieces without their root are an import")


def test_split_import_modifiers():
    # An Array modifier on the large piece makes its bounds reach past the spot the pieces share: the stud there is
    # still a piece, not a root.
    fixture.clear()
    big = fixture.box_prim("Big", (0.4, 0.3, 0.5), SHARED)
    stud = fixture.box_prim("Stud", (0.03, 0.02, 0.04), SHARED)
    root = fixture.root_prim()
    big.modifiers.new("Array", 'ARRAY').count = 2
    bpy.context.view_layer.update()
    corners = np.array([tuple(corner) for corner in big.bound_box])
    reach = np.linalg.norm(np.array(big.matrix_world @ Vector(tuple((corners.min(axis=0) + corners.max(axis=0)) / 2.0)))
                           - SHARED)
    started = time.perf_counter()
    state = pieces.import_state([stud, big, root])
    took = time.perf_counter() - started
    found, roots = pieces.split_import([big, stud, root])
    check(reach > 0.1 and found == [big, stud] and roots == [root] and state == 'IMPORT',
          "split: with an Array on the large piece (its bounds' middle {:.0f} mm off the spot), the stud is a piece "
          "({!s}, roots {!s}, {:s} in {:.2f} ms)".format(1000.0 * reach, [obj.name for obj in found],
                                                       [obj.name for obj in roots], state, 1000.0 * took))


def joined(objects):
    """``objects`` joined into the first (Ctrl+J), which is returned."""
    fixture.select(objects)
    bpy.ops.object.join()
    bpy.context.view_layer.update()
    return objects[0]


def test_import_state_joined():
    # Pieces moved into place and joined fill no unit cube: they are still pieces of the import, moved as one.
    body, _rig, _joints, made = cut()
    (top, top_centre), (skirt, skirt_centre), (boot, _boot_centre) = made
    top.location, skirt.location = tuple(top_centre), tuple(skirt_centre)
    one = joined([top, skirt])
    root = fixture.root_prim()
    check(pieces.is_piece(one) and not pieces.is_prim(one), "joined: a piece, no prim")
    check(pieces.import_state([one, boot, root]) == 'IMPORT', "joined: with prims, an import")
    check(pieces.split_import([one, boot, root]) == ([one, boot], [root]), "joined: split from the root")
    check(pieces.import_state([one]) == 'NONE', "joined: alone, without a body listed for it, not an import")
    with_setting("anything")
    try:
        check(pieces.import_state([one]) == 'IMPORT', "joined: alone, with a body listed for it, an import")
        check(pieces.import_state([one, body]) == 'NONE', "joined: with a weighted mesh, not an import")
        rig = bpy.data.objects.new("Rig", bpy.data.armatures.new("Rig"))
        bpy.context.scene.collection.objects.link(rig)
        one.parent = rig
        check(not pieces.is_piece(one) and pieces.import_state([one]) == 'NONE',
              "joined: carried by an armature, not a piece")
    finally:
        with_setting(None)


def test_split_import():
    body, _rig, _joints, made = cut()
    root = fixture.root_prim()
    prims = [prim for prim, _centre in made]
    found, roots = pieces.split_import(prims + [root])
    check(set(found) == set(prims) and roots == [root], "split: three pieces and their root")
    _body, _rig, _joints, other = cut(("top", "skirt"), shared=(-0.4, 0.1, 0.0), body=body)
    second = fixture.root_prim()  # every export's root sits at the origin
    everything = prims + [root] + [prim for prim, _centre in other] + [second]
    found, roots = pieces.split_import(everything)
    check(len(found) == 5 and set(roots) == {root, second}, "split: two imports, each with its root")


def test_import_state_speed():
    # Line Up's panel asks on every redraw: a large import must not slow it down.
    fixture.clear()
    rng = np.random.default_rng(1)
    prims = []
    for k in range(15):
        cloud = rng.uniform(-1.0, 1.0, (20000, 3))
        prims.append(fixture._prim("Piece {:d}".format(k), cloud, [], SHARED)[0])

    def fastest(run):
        times = []
        for _attempt in range(5):
            started = time.perf_counter()
            run()
            times.append(time.perf_counter() - started)
        return min(times)

    def read_vertices():
        for prim in prims:
            co = np.empty(len(prim.data.vertices) * 3, dtype=np.float32)
            prim.data.vertices.foreach_get("co", co)

    # Against reading their vertices once (2026-11-23: 0.12 ms, 7.1 ms).
    took, reading = fastest(lambda: pieces.import_state(prims)), fastest(read_vertices)
    check(pieces.import_state(prims) == 'IMPORT' and took < reading / 4.0,
          "state: 15 prims of 20,000 vertices in {:.2f} ms, under a quarter of reading their vertices "
          "({:.2f} ms)".format(1000.0 * took, 1000.0 * reading))


def test_bake():
    _body, _rig, _joints, made = cut(("skirt",))
    prim = made[0][0]
    before = world_bounds(prim)
    pieces.bake(prim)
    after = world_bounds(prim)
    check(prim.matrix_world == Matrix.Identity(4), "bake: the object's matrix is the identity")
    check(np.abs(before[0] - after[0]).max() < 1e-6 and np.abs(before[1] - after[1]).max() < 1e-6,
          "bake: the piece stays where it was")


# -----------------------------------------------------------------------------
# Placing a piece on the body

def surface(body):
    points = lineup.mesh_positions(body)
    tris = lineup.mesh_tris(body)
    return points, pieces.surface_normals(points, tris)


def world_points(obj):
    return lineup.mesh_positions(obj)


def centre(points):
    return (points.min(axis=0) + points.max(axis=0)) / 2.0


def test_place_pieces():
    body, _rig, _joints, made = cut()
    body_points, body_normals = surface(body)
    for prim, truth in made:
        points = world_points(prim)
        placed = pieces.place(points, body_points, body_normals)
        off = np.linalg.norm(centre(points) + placed.offset - truth)
        check(placed.ok and off <= 0.005, "place: '{:s}' lands where it was cut ({:.1f} mm off; gap {:.1f} mm, "
              "inside {:.0f} %)".format(prim.name, 1000.0 * off, 1000.0 * placed.gap, 100.0 * placed.inside))


def test_place_loose():
    fixture.clear()
    body, _rig, _joints = fixture.build_piece_body()
    made = fixture.prims_from(body, [("cardigan", fixture.PIECE_REGIONS["top"])], SHARED, out=0.025)
    body_points, body_normals = surface(body)
    prim, truth = made[0]
    points = world_points(prim)
    placed = pieces.place(points, body_points, body_normals)
    off = np.linalg.norm(centre(points) + placed.offset - truth)
    # Every point aims for the skin, so a shell loose all round slides until one side touches (real loose tops
    # are tight at the shoulders): it's placed, within its looseness.
    check(placed.ok and off <= 0.03, "place: a top 25 mm off the skin all round is placed, within its looseness "
          "({:.1f} mm off; gap {:.1f} mm)".format(1000.0 * off, 1000.0 * placed.gap))


def test_place_mirrored():
    body, _rig, _joints, made = cut(("boot_l", "boot_r"))
    body_points, body_normals = surface(body)
    sides = []
    for prim, truth in made:
        points = world_points(prim)
        placed = pieces.place(points, body_points, body_normals)
        sides.append(float((centre(points) + placed.offset)[1]))
    check(sides[0] > 0.03 and sides[1] < -0.03, "place: each boot lands on its own side (y {:.3f}, {:.3f})".format(
        *sides))


def test_place_rejects():
    body, _rig, _joints, _made = cut(())
    body_points, body_normals = surface(body)
    board = fixture.box_prim("Board", (0.47, 1.0, 0.7), SHARED)  # like a demo's sign
    placed = pieces.place(world_points(board), body_points, body_normals)
    check(not placed.ok, "place: a demo sign doesn't fit (gap {:.1f} mm, inside {:.0f} %)".format(
        1000.0 * placed.gap, 100.0 * placed.inside))
    rings = [(0.3 * np.sin(a) * np.cos(b), 0.3 * np.sin(a) * np.sin(b), 0.3 * np.cos(a))
             for a in np.linspace(0.1, np.pi - 0.1, 12) for b in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)]
    placed = pieces.place(np.array(rings) + np.array(SHARED), body_points, body_normals)
    check(not placed.ok, "place: a big ball doesn't fit (gap {:.1f} mm, inside {:.0f} %)".format(
        1000.0 * placed.gap, 100.0 * placed.inside))


def test_place_rejects_overhang():
    # Like a 2.45 m helper of some exports: rings that hug the legs and a plate far below the feet.
    body, _rig, _joints, made = cut(("boot_l",))
    body_points, body_normals = surface(body)
    boot = world_points(made[0][0])
    plate = np.array([(x, y, -1.2) for x in np.linspace(-0.3, 0.3, 8) for y in np.linspace(-0.3, 0.3, 8)])
    placed = pieces.place(np.concatenate([boot, plate]), body_points, body_normals)
    check(not placed.ok, "place: a piece reaching 1 m past the body doesn't fit (gap {:.1f} mm, past the body "
          "{:.0f} cm)".format(1000.0 * placed.gap, 100.0 * placed.outside))


def test_place_skips_too_big():
    # A floor or backdrop longer than the body by over twice MAX_OUTSIDE fails wherever it goes; the grid search
    # over it grows with its size (a 10 m floor: about 50 million points).
    body, _rig, _joints, _made = cut(())
    body_points, body_normals = surface(body)
    extent = body_points.max(axis=0) - body_points.min(axis=0)
    floor = fixture.box_prim("Floor", (extent[0] + 2.0 * pieces.MAX_OUTSIDE + 0.05, 0.2, 0.02), SHARED)
    searched = []
    real_gaps = pieces._gaps

    def gaps(tree, points, body_points, body_normals, reach=None):
        if reach is not None:  # only the grid search asks with a reach
            searched.append(len(points))
            raise RuntimeError("searched")
        return real_gaps(tree, points, body_points, body_normals, reach)

    pieces._gaps = gaps
    try:
        placed = pieces.place(world_points(floor), body_points, body_normals)
    except RuntimeError:
        placed = None
    finally:
        pieces._gaps = real_gaps
    check(placed is not None and not searched and not placed.ok and placed.outside > pieces.MAX_OUTSIDE,
          "place: a piece too long to ever fit isn't searched for ({:s})".format(
              "past the body {:.0f} cm".format(100.0 * placed.outside) if placed is not None else
              "grid of {:d} points".format(searched[0])))


def spot(cost, offset, gap=0.003):
    return pieces.Placement(np.array(offset, dtype=float), gap, 0.0, 0.0, cost)


def with_choices(*choices):
    best = min(choices, key=lambda choice: choice.cost)
    best.choices = sorted(choices, key=lambda choice: choice.cost)
    return best


def test_choose_together():
    hips, chest = (0.0, 0.0, 1.0), (0.0, 0.0, 1.3)
    middles = [np.zeros(3)] * 3
    skirt = [with_choices(spot(1e-6, hips)), with_choices(spot(1e-6, (0.0, 0.05, 0.98)))]
    weights = [1000, 1000, 1000]
    layer = with_choices(spot(1.0e-5, chest), spot(1.5e-5, hips))
    chosen = pieces.choose_together(middles, skirt + [layer], weights)
    check(np.allclose(chosen[2].offset, hips), "together: a layer that fits hips and chest nearly alike joins the "
          "skirt on the hips")
    clear = with_choices(spot(1.0e-5, chest), spot(5e-5, hips))
    chosen = pieces.choose_together(middles, skirt + [clear], weights)
    check(np.allclose(chosen[2].offset, chest), "together: a piece whose best spot clearly wins stays there")
    misfit = with_choices(spot(1.0e-5, chest), spot(1.5e-5, hips, gap=0.05))
    chosen = pieces.choose_together(middles, skirt + [misfit], weights)
    check(np.allclose(chosen[2].offset, chest), "together: a nearer spot that fails the limits isn't taken")
    sign = with_choices(spot(1.0e-5, chest, gap=0.5), spot(1.5e-5, hips))
    chosen = pieces.choose_together(middles, skirt + [sign], weights)
    check(chosen[2] is sign, "together: a piece whose best spot fails stays failed (a demo sign isn't rescued)")
    left, right = (0.0, 0.09, 0.45), (0.0, -0.09, 0.45)
    boots = [with_choices(spot(1e-6, left)), with_choices(spot(1e-6, right)),
             with_choices(spot(1.0e-5, left), spot(1.1e-5, right))]
    chosen = pieces.choose_together(middles, boots, weights)
    check(np.allclose(chosen[2].offset, left), "together: a strap that fits either leg keeps its best side")
    # Mirrored about the body's midline (here through the origin, left along +Y). No middle piece: taken as they are,
    # the spots' median lay on one leg, and the other leg's pieces moved there.
    midline, lateral = np.zeros(3), np.array((0.0, 1.0, 0.0))
    left, right = (0.0, 0.10, 0.45), (0.0, -0.10, 0.45)
    pair = [with_choices(spot(1e-6, left)), with_choices(spot(1.0e-5, left), spot(1.1e-5, right)),
            with_choices(spot(1e-6, right)), with_choices(spot(1.0e-5, right), spot(1.1e-5, left))]
    chosen = pieces.choose_together([np.zeros(3)] * 4, pair, [1000, 100, 1001, 100], midline, lateral)
    check(all(np.allclose(found.offset, side) for found, side in zip(chosen, (left, left, right, right))),
          "together: boots with straps keep their legs (y {!s})".format([float(found.offset[1]) for found in chosen]))
    arm_l, arm_r = (0.0, 0.25, 1.2), (0.0, -0.25, 1.2)
    sleeves = [with_choices(spot(1.0e-5, arm_l), spot(1.2e-5, arm_r)),
               with_choices(spot(1.0e-5, arm_r), spot(1.2e-5, arm_l))]
    chosen = pieces.choose_together([np.zeros(3)] * 2, sleeves, [600, 400], midline, lateral)
    check(np.allclose(chosen[0].offset, arm_l) and np.allclose(chosen[1].offset, arm_r),
          "together: of a pair of sleeves of 60 and 40 % neither moves to the other arm")
    # A single boot and its strap, a glove and its cuff: worn on one side, taken as they are, so the strap or cuff that
    # fits the other leg or arm about as well joins it.
    boot = [with_choices(spot(1e-6, left)), with_choices(spot(1.0e-5, right), spot(1.1e-5, left))]
    chosen = pieces.choose_together([np.zeros(3)] * 2, boot, [1000, 100], midline, lateral)
    check(np.allclose(chosen[1].offset, left), "together: a single boot's strap joins it on its leg (y {:.2f})".format(
        chosen[1].offset[1]))
    hand_l, hand_r = (0.0, 0.35, 1.0), (0.0, -0.35, 1.0)
    glove = [with_choices(spot(1e-6, hand_l)), with_choices(spot(1.0e-5, hand_r), spot(1.2e-5, hand_l))]
    chosen = pieces.choose_together([np.zeros(3)] * 2, glove, [1000, 200], midline, lateral)
    check(np.allclose(chosen[1].offset, hand_l), "together: a glove's cuff joins it on its arm (y {:.2f})".format(
        chosen[1].offset[1]))
    # Most of a skirt at the hips, all on one side or the middle: stray layers that fit the chest or a forearm at hip
    # height join it.
    layers = [with_choices(spot(1e-6, (0.02 * k, 0.01 * k, 1.0 - 0.01 * k))) for k in range(6)]
    chest_layer = with_choices(spot(1.0e-5, chest), spot(1.5e-5, hips))
    arm_layer = with_choices(spot(1.0e-5, (0.0, 0.3, 1.0)), spot(1.5e-5, hips))
    chosen = pieces.choose_together([np.zeros(3)] * 8, layers + [chest_layer, arm_layer], [1000] * 6 + [250, 250],
                                    midline, lateral)
    check(np.allclose(chosen[6].offset, hips) and np.allclose(chosen[7].offset, hips),
          "together: a skirt's layers at the chest and on a forearm at hip height join it at the hips")
    # A top's piece whose best spot is at the back of the hips doesn't jump to an arm at the height of the top's chest
    # (all three in the middle, so taken as they are).
    top = [with_choices(spot(1e-6, (0.0, 0.0, 1.4))), with_choices(spot(1e-6, (0.0, 0.0, 1.35)))]
    piece = with_choices(spot(1.0e-5, (0.15, 0.0, 0.95)), spot(1.5e-5, (0.0, 0.5, 1.2)))
    chosen = pieces.choose_together([np.zeros(3)] * 3, top + [piece], [1000, 1000, 700], midline, lateral)
    check(np.allclose(chosen[2].offset, (0.15, 0.0, 0.95)), "together: a piece doesn't jump sideways to an arm")


def test_pick_turn():
    # Rows in TURNS order (0, 90, -90, 180), a column per piece. On a body facing -Y, ``first`` is -90 and ``second`` 0.
    facing = (0.0, -1.0, 0.0)
    hips = {"thigh_l": (0.127, -0.034, 1.026), "thigh_r": (-0.127, -0.034, 1.026),
            "upperarm_l": (0.164, 0.036, 1.521), "upperarm_r": (-0.164, 0.036, 1.521)}
    check(np.allclose(pieces.body_forward(hips), facing) and np.allclose(pieces.body_forward({}), (1.0, 0.0, 0.0)),
          "pick turn: a body with its left at +X faces -Y, one without hips or shoulders +X")
    every = [[True, True]] * 4
    check(pieces.pick_turn([[1e-4], [1e-4], [3e-5], [1e-4]], [[True]] * 4, [1], facing) == -90.0 and
          pieces.pick_turn([[1e-4], [1e-4], [1e-5], [1e-4]], [[True]] * 4, [1]) == -90.0 and
          pieces.pick_turn([[3e-5], [1e-4], [1e-5], [1e-4]], [[True]] * 4, [1]) == 0.0,
          "pick turn: the body's forward is the default, left for a turn costing under 1 / TURN_CLEAR as much")
    # A board fails at every turn at about the same cost; counted, it hides that the garment fits 5 times better at 180.
    board = [[3e-4, 9e-4], [5e-4, 9e-4], [1e-4, 9e-4], [2e-5, 9e-4]]
    failing = [[True, False]] * 4
    check(pieces.pick_turn(board, failing, [1000, 1000], facing) == 180.0,
          "pick turn: a piece that fails at every turn doesn't count")
    tie = [[1.1e-4, 1.1e-4], [7e-4, 7e-4], [6e-4, 6e-4], [1.09e-4, 1.09e-4]]
    check(pieces.pick_turn(tie, every, [1000, 1000], facing) == 0.0,
          "pick turn: of two turns past the gate within TURN_TIE, the second guess")
    tie[0] = [1.4e-4, 1.4e-4]
    check(pieces.pick_turn(tie, every, [1000, 1000], facing) == 180.0,
          "pick turn: the cheapest when the second guess is past the gate but over TURN_TIE off")
    tie[0] = [2e-4, 2e-4]
    check(pieces.pick_turn(tie, every, [1000, 1000], facing) == 180.0,
          "pick turn: the cheapest when the second guess isn't past the gate")
    # Panties placing 34 % at ``first`` and 100 % at ``second`` at nearly the same cost; jeans placing 0 % and 100 %
    # at 2.3 times the cost.
    half = [[True, True], [True, True], [True, False], [True, True]]
    costs = [[3.3e-5, 3.3e-5], [1e-3, 1e-3], [3.4e-5, 3.4e-5], [1e-3, 1e-3]]
    check(pieces.pick_turn(costs, half, [34, 66], facing) == 0.0,
          "pick turn: the second guess when the first places under half as much at about the same cost")
    costs[0] = [4.5e-5, 4.5e-5]
    check(pieces.pick_turn(costs, half, [34, 66], facing) == -90.0,
          "pick turn: the first guess when the second places more but costs over TURN_TIE times as much (1.3)")
    none = [[True, True], [True, True], [False, False], [True, True]]
    costs = [[1.93e-4, 1.93e-4], [1e-3, 1e-3], [0.83e-4, 0.83e-4], [1e-3, 1e-3]]
    check(pieces.pick_turn(costs, none, [34, 66], facing) == -90.0,
          "pick turn: the first guess when the second places more but costs over TURN_TIE times as much")


def test_place_speed():
    body, _rig, _joints, made = cut()
    body_points, body_normals = surface(body)
    started = time.perf_counter()
    for prim, _truth in made:
        pieces.place(world_points(prim), body_points, body_normals)
    took = time.perf_counter() - started
    # Ten times the limit of before (3 s): a busy machine stays under it, a search that grew does not.
    check(took < 30.0, "place: three pieces in {:.2f} s".format(took))


# -----------------------------------------------------------------------------
# Loading the body

DATA = ("objects", "meshes", "armatures", "materials", "images", "collections", "libraries")


def snapshot():
    return {name: sorted(item.name for item in getattr(bpy.data, name)) for name in DATA}


def body_blend(name="piece_body.blend", legs_in=0.0, turn=0.0):
    path = os.path.join(tempfile.gettempdir(), name)
    fixture.clear()
    fixture.write_piece_body_blend(path, legs_in, turn)
    return path


def test_body_file():
    # The first listed file whose rig has mPelvis, in the list's order. A file not read at its current version counts
    # in the panel, which can't load files, but not when Line Up runs (it reads every listed file first).
    check(pieces.body_file() == "", "body file: none while the add-on isn't enabled as such (in the tests)")
    on_pelvis = sourcebody.Found(body="Piece Body", joints={"mPelvis": np.zeros(3)})
    other = sourcebody.Found(body="Base Body", joints={"Hips": np.zeros(3)})
    broken = sourcebody.Found(error="No body in 'broken.blend'", joints={"mPelvis": np.zeros(3)})
    cases = [([("other", other), ("broken", broken), ("first", on_pelvis), ("second", on_pelvis)], False, "first"),
             ([("unread", None), ("first", on_pelvis)], False, "unread"),
             ([("unread", None), ("first", on_pelvis)], True, "first"),
             ([("unread", None), ("other", other)], True, ""),
             ([("other", other)], False, "")]
    try:
        for entries, read, wanted in cases:
            sourcebody.listed = lambda entries=entries: [sourcebody.Listed(path, "", found) for path, found in entries]
            found = pieces.body_file(read=read)
            check(found == wanted, "body file: of {!s}{:s}, {!r} ({!r})".format(
                [path for path, _found in entries], " read" if read else "", wanted, found))
    finally:
        sourcebody.listed = REAL_LISTED


def test_body_file_read():
    # The Source Bodies entry of the body file, as the preferences read it: its body and its rig with mPelvis.
    path = body_blend()
    found = sourcebody.read_file(path)
    check(not found.error and found.body == "Piece Body" and "mPelvis" in found.joints,
          "body file: read as a source body, its rig has mPelvis ({!r}, {!r})".format(found.error, found.body))


def with_list(paths):
    """Point Line Up at a list of body files, as the preferences would (the add-on isn't enabled as such in the
    tests): a stand-in for the preferences' Source Bodies, each file read as it is added. With None, the real setting
    again."""
    if paths is None:
        sourcebody.settings = REAL_SETTINGS
        return None
    if not hasattr(bpy.types.WindowManager, "mf_test_source_bodies"):
        bpy.types.WindowManager.mf_test_source_bodies = bpy.props.PointerProperty(type=magic_fit.preferences.SourceBodies)
    bodies = bpy.context.window_manager.mf_test_source_bodies
    bodies.entries.clear()
    sourcebody.settings = lambda: bpy.context.window_manager.mf_test_source_bodies
    for path in paths:
        bodies.entries.add().path = path
    return bodies


REAL_SETTINGS = sourcebody.settings


def test_body_file_at_run():
    # A listed base body without mPelvis: the panel asks for a body. Changed since it was read, it counts in the panel,
    # and Line Up, reading it first, says it has no body for the pieces and changes nothing; listed after it, the
    # pieces' body is taken.
    base = os.path.join(tempfile.gettempdir(), "piece_base_body.blend")
    fixture.write_source_body_blend(base)
    _path, _body, made, _board, _root = import_scene()
    points = [world_points(obj) for obj in made]
    message = "Add the body the pieces were made for to Source Bodies in Magic Fit's preferences"
    try:
        with_list([base])
        check(operators.check_lineup_ready(bpy.context) == message, "at run: a base without mPelvis isn't taken")
        changed = os.path.getmtime(base) + 10.0
        os.utime(base, (changed, changed))
        filebodies.forget_stamps()  # the panel takes a file's stamp as it was a moment ago
        check(operators.check_lineup_ready(bpy.context) is None and pieces.body_file() == base,
              "at run: changed since it was read, the panel counts it")
        try:
            outcome = bpy.ops.magic_fit.line_up()
        except RuntimeError as error:  # an operator's error report, in the background
            outcome = {'CANCELLED'} if message in str(error) else {str(error)}
        same = all(np.abs(world_points(obj) - p).max() < 1e-9 for obj, p in zip(made, points))
        check(outcome == {'CANCELLED'} and same,
              "at run: read again, it has no mPelvis: Line Up asks for a body, changes nothing ({!s})".format(outcome))
        path = body_blend()
        with_list([base, path])
        check(pieces.body_file(read=True) == path, "at run: the first listed file with mPelvis is taken")
    finally:
        with_list(None)


def test_loaded_body():
    path = body_blend()
    before = snapshot()
    with pieces.loaded_body(path) as loaded:
        check(loaded.body.name == "Piece Body" and [obj.name for obj in loaded.feet] == ["Piece Feet"] and
              loaded.armature.name == "Piece Rig", "load: picks the body, its feet and its rig (not the decoy)")
        check(loaded.armature.data.pose_position == 'REST', "load: the rig at its rest pose")
        check(loaded.body.name in bpy.context.view_layer.objects, "load: the body is in the view layer")
    check(snapshot() == before, "load: nothing loaded stays behind")


def test_loaded_body_error():
    path = body_blend()
    before = snapshot()
    try:
        with pieces.loaded_body(path):
            raise RuntimeError("test")
    except RuntimeError:
        pass
    check(snapshot() == before, "load: nothing stays behind after an error")


def test_missing_body():
    fixture.clear()
    try:
        with pieces.loaded_body(os.path.join(tempfile.gettempdir(), "no such body.blend")):
            pass
        check(False, "load: refuses a missing file")
    except pieces.PiecesError as error:
        check("doesn't exist" in str(error), "load: refuses a missing file ({!s})".format(error))
    wrong = os.path.join(tempfile.gettempdir(), "piece_not_a_blend.dae")
    with open(wrong, "w") as handle:
        handle.write("<COLLADA/>")
    try:
        with pieces.loaded_body(wrong):
            pass
        check(False, "load: refuses a file that isn't a .blend")
    except pieces.PiecesError as error:
        check("isn't a .blend" in str(error), "load: refuses a file that isn't a .blend ({!s})".format(error))
    path = os.path.join(tempfile.gettempdir(), "piece_prims_only.blend")
    fixture.prims_only_blend(path)
    before = snapshot()
    try:
        with pieces.loaded_body(path):
            pass
        check(False, "load: refuses a file without a body for the pieces")
    except pieces.PiecesError as error:
        check("No body for unrigged pieces" in str(error),
              "load: refuses a file without a body for the pieces ({!s})".format(error))
    check(snapshot() == before, "load: nothing stays behind from a file without a body")


def test_unsafe_body_never_loads():
    # The pieces' body, its feet or its rig with a driver reading the window manager (appending it crashes Blender):
    # refused with the reason, nothing of the file loaded. An unsafe object beside them is left out of the load.
    source = body_blend()
    path = os.path.join(tempfile.gettempdir(), "piece_body_unsafe.blend")
    calls = []
    real = filebodies._load_library
    filebodies._load_library = lambda where: calls.append(where) or real(where)
    try:
        for owner, named in (("Piece Body", "Piece Body"), ("Piece Feet", "Piece Feet"), ("Piece Rig", "Piece Body")):
            fixture.unsafe_copy(source, path, owners=(owner,))
            before = snapshot()
            try:
                with pieces.loaded_body(path):
                    pass
                check(False, "unsafe: refuses a file whose {:s} can't be appended".format(owner))
            except pieces.PiecesError as error:
                check(str(error).startswith("'{:s}' uses Blender's window manager".format(named)) and
                      str(error).endswith("List a copy of the file without those drivers") and not calls and
                      snapshot() == before,
                      "unsafe: refuses a file whose {:s} can't be appended, loading nothing ({!s})".format(owner, error))
        fixture.unsafe_copy(source, path, extra=True)
        before = snapshot()
        with pieces.loaded_body(path) as loaded:
            check(loaded.body.name == "Piece Body" and [obj.name for obj in loaded.feet] == ["Piece Feet"] and
                  loaded.armature.name == "Piece Rig" and len(calls) == 1 and "WM Reader" not in bpy.data.objects,
                  "unsafe: an unsafe object beside the body is left out, the body, feet and rig loaded")
        check(snapshot() == before, "unsafe: nothing loaded stays behind")
    finally:
        filebodies._load_library = real


def test_unsafe_body_file_told():
    # The only listed file's body can't be appended: the panel and Line Up say why, rather than asking for a body.
    source = body_blend()
    path = os.path.join(tempfile.gettempdir(), "piece_body_unsafe.blend")
    fixture.unsafe_copy(source, path, owners=("Piece Body",))
    _path, _body, made, _board, _root = import_scene()
    points = [world_points(obj) for obj in made]
    reason = ("'Piece Body' uses Blender's window manager (through its drivers or properties): appending it crashes "
              "Blender. List a copy of the file without those drivers")
    try:
        with_list([path])
        check(operators.check_lineup_ready(bpy.context) == reason,
              "unsafe listed: the panel says why ({!s})".format(operators.check_lineup_ready(bpy.context)))
        try:
            outcome = bpy.ops.magic_fit.line_up()
        except RuntimeError as error:  # an operator's error report, in the background
            outcome = {'CANCELLED'} if reason in str(error) else {str(error)}
        same = all(np.abs(world_points(obj) - p).max() < 1e-9 for obj, p in zip(made, points))
        check(outcome == {'CANCELLED'} and same, "unsafe listed: Line Up says why and changes nothing ({!s})".format(
            outcome))
        with_list([])
        check(operators.check_lineup_ready(bpy.context) == operators.NO_PIECES_BODY,
              "unsafe listed: with none listed, the panel asks for a body")
    finally:
        with_list(None)


def test_linked_rig():
    # The body's rig is linked from another file: the body brings it, as the whole file's append did.
    source = body_blend("piece_rig_source.blend")
    path = os.path.join(tempfile.gettempdir(), "piece_body_linked_rig.blend")
    before = {item.as_pointer() for item in bpy.data.all_ids}
    with bpy.data.libraries.load(source, link=False) as (found, appended):
        appended.objects = ["Piece Body", "Piece Feet"]
    with bpy.data.libraries.load(source, link=True) as (found, linked):
        linked.objects = ["Piece Rig"]
    for obj in appended.objects:
        for modifier in obj.modifiers:
            if modifier.type == 'ARMATURE':
                modifier.object = linked.objects[0]
    bpy.data.libraries.write(path, set(appended.objects), fake_user=True)
    bpy.data.batch_remove([item for item in bpy.data.all_ids if item.as_pointer() not in before])
    before = snapshot()
    with pieces.loaded_body(path) as loaded:
        check(loaded.body.name == "Piece Body" and [obj.name for obj in loaded.feet] == ["Piece Feet"] and
              loaded.armature.name == "Piece Rig" and loaded.armature.library is not None and
              loaded.armature.data.pose_position == 'REST',
              "linked rig: the body, its feet and the rig it brought, linked")
    check(snapshot() == before, "linked rig: nothing loaded stays behind")


# -----------------------------------------------------------------------------
# Line Up runs imports of unrigged pieces

def import_scene(names=("top", "skirt"), turn=0.0, body_turn=0.0):
    """A body file for the pieces (its body turned ``body_turn`` degrees about Z), the FFXIV body as Line Up's
    target, and an import at one point: pieces cut from the pieces' body facing +X (then removed, the pieces turned
    ``turn`` degrees about Z), a board and the root prim. Returns (path, body, pieces, board, root)."""
    path = body_blend(turn=body_turn)
    body, _skeleton, _joints = fixture.build_body()
    bpy.context.scene.magic_fit.target = body
    piece_body, rig, _piece_joints = fixture.build_piece_body()
    regions = [(name, fixture.PIECE_REGIONS[name]) for name in names]
    made = [prim for prim, _centre in fixture.prims_from(piece_body, regions, SHARED, turn=turn)]
    for obj in (piece_body, rig):
        data = obj.data
        bpy.data.objects.remove(obj)
        (bpy.data.armatures if isinstance(data, bpy.types.Armature) else bpy.data.meshes).remove(data)
    board = fixture.box_prim("Board", (0.47, 1.0, 0.7), SHARED)  # like a demo's sign
    root = fixture.root_prim()
    fixture.select(made + [board, root])
    settings = bpy.context.scene.body_fit_brush
    settings.lineup_stretch = True
    settings.lineup_fit_shape = True
    return path, body, made, board, root


def with_setting(path):
    """List the body file ``path`` alone in the preferences' Source Bodies, read and with mPelvis on its rig ('': list
    none); None puts the real list back (the add-on isn't enabled as such in the tests: nothing is listed)."""
    if path is None:
        sourcebody.listed = REAL_LISTED
    else:
        sourcebody.listed = lambda: [sourcebody.Listed(path, "", READ)] if path else []


# What the preferences read from a body file for the pieces.
READ = sourcebody.Found(body="Piece Body", joints={"mPelvis": np.zeros(3)})
REAL_LISTED = sourcebody.listed


def gap_to(body, obj):
    from mathutils.kdtree import KDTree
    points, _tris = lineup.body_surface(body, bpy.context.evaluated_depsgraph_get())
    tree = KDTree(len(points))
    for k, point in enumerate(points):
        tree.insert(point, k)
    tree.balance()
    return float(np.median([tree.find(point)[2] for point in world_points(obj)]))


def test_ready_messages():
    path, body, made, board, root = import_scene(("top", "skirt", "boot_l"))
    try:
        with_setting("")
        check(operators.check_lineup_ready(bpy.context) ==
              "Add the body the pieces were made for to Source Bodies in Magic Fit's preferences",
              "ready: asks for the pieces' body")
        with_setting(path)
        check(operators.check_lineup_ready(bpy.context) is None, "ready: with the pieces' body listed")
        check(operators.lineup_summary(bpy.context) == "4 unrigged pieces",
              "ready: summary counts the pieces ({!s})".format(operators.lineup_summary(bpy.context)))
        check(operators.source_body_note(bpy.context) == "The source body", "ready: the note names the source body")
        fixture.select([root])
        check(operators.check_lineup_ready(bpy.context) ==
              "Only root prims are selected: select the export's other pieces", "ready: not the root prim alone")
        other = fixture.mesh_object("Other", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)], [{"j_kosi": 1.0}])
        fixture.select(made + [other])
        check(operators.check_lineup_ready(bpy.context) ==
              "Line up the unrigged pieces on their own, without other meshes", "ready: no mix with other meshes")
    finally:
        with_setting(None)


def test_line_up_import():
    path, body, made, board, root = import_scene()
    root_matrix = root.matrix_world.copy()
    root_points = world_points(root)
    with_setting(path)
    try:
        before = snapshot()
        result = pieces.line_up(bpy.context, made + [board, root], body, True, True)
        check(sorted(result.placed) == sorted(obj.name for obj in made) and result.failed == ["Board"] and
              result.skipped == ["Piece Root"], "line up: placed {!s}, not placed {!s}, skipped {!s}".format(
                  result.placed, result.failed, result.skipped))
        check(result.turn == 0.0, "line up: pieces facing the source body aren't turned ({:.0f}°)".format(
            result.turn))
        check(result.joined == [], "line up: pieces cut apart by vertex aren't put together ({!s})".format(
            result.joined))
        for obj in made:
            gap = gap_to(body, obj)
            check(gap < 0.015, "line up: '{:s}' lies on the FFXIV body ({:.1f} mm median)".format(obj.name,
                                                                                            1000.0 * gap))
        check(all(not obj.vertex_groups for obj in made + [board]), "line up: no piece keeps vertex groups")
        check(all(obj.matrix_world == Matrix.Identity(4) for obj in made + [board]),
              "line up: every piece's scale went into its mesh")
        check(root.matrix_world == root_matrix and np.abs(world_points(root) - root_points).max() < 1e-9,
              "line up: the root prim stays as it was")
        check(snapshot() == before, "line up: nothing of the source body stays behind")
        path, body, made, board, root = import_scene()
        with_setting(path)
        check(bpy.ops.magic_fit.line_up() == {'FINISHED'}, "line up: the operator lines up an import")
    finally:
        with_setting(None)


def test_line_up_turned():
    # The export doesn't hold how a prim was turned where it was worn: pieces uploaded a quarter turn off (a skirt,
    # 2026-12-08) are turned back together to fit the source body, then lined up as usual.
    for turn in (90.0, -90.0):
        path, body, made, board, root = import_scene(("top", "skirt", "boot_l"), turn=turn)
        with_setting(path)
        try:
            result = pieces.line_up(bpy.context, made + [board, root], body, False, True)
            check(result.turn == -turn and sorted(result.placed) == sorted(obj.name for obj in made) and
                  not result.joined, "turned {:.0f}°: turned back {:.0f}°, placed {!s}, put together {!s}".format(
                      turn, result.turn, result.placed, result.joined))
            for obj in made:
                gap = gap_to(body, obj)
                check(gap < 0.015, "turned {:.0f}°: '{:s}' lies on the FFXIV body ({:.1f} mm median)".format(
                    turn, obj.name, 1000.0 * gap))
        finally:
            with_setting(None)
    path, body, made, board, root = import_scene(turn=90.0)
    with_setting(path)
    try:
        check(bpy.ops.magic_fit.line_up() == {'FINISHED'}, "turned: the operator lines up a turned import")
        path, body, made, board, root = import_scene(turn=90.0)
        run = _LineUpRun()
        operators.MAGIC_FIT_OT_line_up._line_up_pieces(run, bpy.context, body, made + [board, root],
                                                       time.perf_counter())
        check(any("(turned -90° to fit the source body)" in text for _kinds, text in run.reports),
              "turned: the operator says how the pieces were turned ({!s})".format(run.reports))
    finally:
        with_setting(None)


def test_line_up_body_turned():
    # A source body facing -Y (2026-12-13), pieces cut facing +X as most exports are: they are turned -90° to face it,
    # then lined up as usual. The body's forward comes from its rig, in world space.
    real_place_import = pieces.place_import
    for body_turn, facing in ((0.0, (1.0, 0.0, 0.0)), (-90.0, (0.0, -1.0, 0.0))):
        path, body, made, board, root = import_scene(("top", "skirt", "boot_l"), body_turn=body_turn)
        forwards = []

        def place_import(spread, body_points, body_normals, forward=(1.0, 0.0, 0.0)):
            forwards.append(np.asarray(forward, dtype=np.float64))
            return real_place_import(spread, body_points, body_normals, forward)

        with_setting(path)
        pieces.place_import = place_import
        try:
            result = pieces.line_up(bpy.context, made + [board, root], body, False, True)
        finally:
            pieces.place_import = real_place_import
            with_setting(None)
        label = "body facing {:s}".format("-Y" if body_turn else "+X")
        check(len(forwards) == 1 and np.allclose(forwards[0], facing, atol=1e-6) and result.turn == body_turn and
              result.extra_turn == 0.0 and sorted(result.placed) == sorted(obj.name for obj in made),
              "{:s}: forward {!s}, turned {:.0f}° ({:.0f}° past its way), placed {!s}".format(
                  label, np.round(forwards, 3).tolist(), result.turn, result.extra_turn, result.placed))
        for obj in made:
            gap = gap_to(body, obj)
            check(gap < 0.015, "{:s}: '{:s}' lies on the FFXIV body ({:.1f} mm median)".format(
                label, obj.name, 1000.0 * gap))
    # Turned only to face the body's way: the operator doesn't tell it.
    path, body, made, board, root = import_scene(("top", "skirt", "boot_l"), body_turn=-90.0)
    with_setting(path)
    try:
        run = _LineUpRun()
        outcome = operators.MAGIC_FIT_OT_line_up._line_up_pieces(run, bpy.context, body, made + [board, root],
                                                                 time.perf_counter())
        check(outcome == {'FINISHED'} and not any("to fit the source body" in text for _kinds, text in run.reports),
              "body facing -Y: the operator doesn't tell the turn ({!s})".format(run.reports))
    finally:
        with_setting(None)


def test_line_up_joined():
    # The top and the skirt put in place by hand and joined: Line Up places them as one piece on the source body,
    # then on the FFXIV body, next to a prim placed on its own.
    path = body_blend()
    body, _skeleton, _joints = fixture.build_body()
    bpy.context.scene.magic_fit.target = body
    piece_body, rig, _piece_joints = fixture.build_piece_body()
    regions = [(name, fixture.PIECE_REGIONS[name]) for name in ("top", "skirt", "boot_l")]
    (top, top_centre), (skirt, skirt_centre), (boot, _boot_centre) = fixture.prims_from(piece_body, regions, SHARED)
    for obj in (piece_body, rig):
        data = obj.data
        bpy.data.objects.remove(obj)
        (bpy.data.armatures if isinstance(data, bpy.types.Armature) else bpy.data.meshes).remove(data)
    top.location, skirt.location = tuple(top_centre), tuple(skirt_centre)
    one = joined([top, skirt])
    fixture.select([one, boot])
    with_setting(path)
    try:
        check(operators.lineup_summary(bpy.context) == "2 unrigged pieces",
              "joined: the panel counts it as one piece ({!s})".format(operators.lineup_summary(bpy.context)))
        result = pieces.line_up(bpy.context, [one, boot], body, True, True)
        check(sorted(result.placed) == sorted([one.name, boot.name]) and not result.failed,
              "joined: placed {!s}, not placed {!s}".format(result.placed, result.failed))
        for obj in (one, boot):
            gap = gap_to(body, obj)
            check(gap < 0.015, "joined: '{:s}' lies on the FFXIV body ({:.1f} mm median)".format(obj.name,
                                                                                             1000.0 * gap))
    finally:
        with_setting(None)


def linked_twin(obj):
    """A copy of ``obj`` sharing its mesh (Alt+D), not selected."""
    twin = obj.copy()
    bpy.context.scene.collection.objects.link(twin)
    bpy.context.view_layer.update()
    return twin


def test_line_up_shared_mesh():
    path, body, made, board, root = import_scene()
    twin = linked_twin(made[0])
    matrix, points = twin.matrix_world.copy(), world_points(twin)
    with_setting(path)
    try:
        result = pieces.line_up(bpy.context, made + [board, root], body, True, True)
        check(made[0].name in result.placed and gap_to(body, made[0]) < 0.015,
              "shared: the piece is lined up ({:.1f} mm median)".format(1000.0 * gap_to(body, made[0])))
        check(twin.matrix_world == matrix and np.abs(world_points(twin) - points).max() < 1e-6 and
              twin.data != made[0].data, "shared: the other object using its mesh stays as it was")
    finally:
        with_setting(None)


def test_line_up_without_scipy():
    # Outside Windows the wheels aren't installed: Line Up says so instead of a traceback.
    path, body, made, board, root = import_scene()
    points = [world_points(obj) for obj in made]
    with_setting(path)
    from magic_fit.robust_transfer import dependencies
    real_missing = dependencies._missing
    dependencies._missing = ["SciPy"]
    try:
        try:
            outcome = bpy.ops.magic_fit.line_up()
        except RuntimeError as error:  # an operator's error report, in the background
            outcome = {'CANCELLED'} if "Needs SciPy" in str(error) or "SciPy missing" in str(error) else {str(error)}
        check(outcome == {'CANCELLED'}, "no SciPy: the operator cancels with what's missing ({!s})".format(outcome))
        check(all(np.abs(world_points(obj) - p).max() < 1e-9 for obj, p in zip(made, points)),
              "no SciPy: the pieces stay as they were")
    finally:
        dependencies._missing = real_missing
        with_setting(None)


def test_twin_name():
    cases = {"mHipLeft": "mHipRight", "mKneeRight": "mKneeLeft", "L_UPPER_LEG": "R_UPPER_LEG",
             "R_LOWER_LEG": "L_LOWER_LEG", "LEFT_PEC": "RIGHT_PEC", "Thigh_L": "Thigh_R", "mPelvis": None,
             "BUTT": None}
    found = {name: pieces.twin_name(name) for name in cases}
    check(found == cases, "twin: the other side's bone names ({!s})".format(found))


def strip(columns=8, rows=4, step=0.01):
    """A flat strip ``columns`` x ``rows`` vertices, its left half weighted to mHipLeft, the right to mHipRight,
    the bottom row also half mPelvis. Returns (points, triangles, names, weights)."""
    points = np.array([(x * step, 0.0, z * step) for z in range(rows) for x in range(columns)])
    tris = []
    for z in range(rows - 1):
        for x in range(columns - 1):
            a = z * columns + x
            tris += [(a, a + 1, a + columns + 1), (a, a + columns + 1, a + columns)]
    names = ["mHipLeft", "mHipRight", "mPelvis"]
    weights = np.zeros((len(points), 3))
    weights[points[:, 0] < (columns - 1) * step / 2.0, 0] = 1.0
    weights[points[:, 0] >= (columns - 1) * step / 2.0, 1] = 1.0
    weights[:columns, :2] *= 0.5
    weights[:columns, 2] = 0.5
    return points, np.array(tris), names, weights


def test_even_sides():
    points, tris, names, weights = strip()
    evened = pieces.even_sides(points, tris, names, weights, width=0.03)
    check(np.allclose(evened[:, 0] + evened[:, 1], weights[:, 0] + weights[:, 1]) and
          np.allclose(evened[:, 2], weights[:, 2]), "even: each pair's sum and the other groups stay")
    row = evened[8:16, 0] / (evened[8:16, 0] + evened[8:16, 1])
    check(np.all(np.diff(row) < 0) and row[0] > 0.6 and row[-1] < 0.4 and np.abs(np.diff(row)).max() < 0.3,
          "even: the left share falls off gradually across the strip ({!s})".format(np.round(row, 2)))
    one_side = weights.copy()
    one_side[:, 0] += one_side[:, 1]
    one_side[:, 1] = 0.0
    check(np.array_equal(pieces.even_sides(points, tris, names, one_side, width=0.03), one_side),
          "even: a piece on one side only keeps its weights")
    split = points.copy()
    split[points[:, 0] >= 0.035, 0] += 0.5  # two loose halves: nothing joins them
    check(np.allclose(pieces.even_sides(split, tris[np.all(np.isin(tris, np.flatnonzero(points[:, 0] < 0.035)),
                                                                 axis=1) |
                                                          np.all(np.isin(tris, np.flatnonzero(points[:, 0] >= 0.035)),
                                                                 axis=1)], names, weights, width=0.03), weights),
          "even: two loose parts (a pair of boots) keep their own sides")
    copies = np.concatenate([points, points[[3, 11]]])  # unwelded copies of two middle vertices, as UV seams leave
    weld_tris = np.concatenate([tris, [(len(points), len(points) + 1, 4)]])
    welded = pieces.even_sides(copies, weld_tris, names, np.concatenate([weights, weights[[3, 11]]]), width=0.03)
    check(np.allclose(welded[[3, 11]], welded[len(points):]), "even: coincident vertices get the same weights")


def dress_scene(legs_in):
    """A body file for the pieces whose body's legs turn ``legs_in`` degrees in, the FFXIV body as Line Up's target,
    and a dress around both legs cut for it, as a prim. Returns (path, body, dress)."""
    path = os.path.join(tempfile.gettempdir(), "piece_body_legs_in.blend")
    fixture.clear()
    fixture.write_piece_body_blend(path, legs_in)
    body, _skeleton, _joints = fixture.build_body()
    bpy.context.scene.magic_fit.target = body
    piece_body, rig, joints = fixture.build_piece_body(legs_in)
    dress, _centre = fixture.dress_prim(joints, SHARED)
    for obj in (piece_body, rig):
        data = obj.data
        bpy.data.objects.remove(obj)
        (bpy.data.armatures if isinstance(data, bpy.types.Armature) else bpy.data.meshes).remove(data)
    return path, body, dress


def edge_lengths(obj):
    edges = np.empty(len(obj.data.edges) * 2, dtype=np.int64)
    obj.data.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    points = world_points(obj)
    return np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)


def test_line_up_dress():
    # The source body's legs turn in, the FFXIV body's hang straight: Line Up turns each thigh out. The nearest body
    # point of the dress's panels switched legs between two rows of vertices, and that row took the whole opening (a
    # real export's dress, 2026-11-22: 9.4 times as long; this dress, whose panels narrow to 4 mm edges
    # where the legs meet: 28.6 times, 99 % of edges under 5.9).
    path, body, dress = dress_scene(6.0)
    before = edge_lengths(dress)
    with_setting(path)
    try:
        result = pieces.line_up(bpy.context, [dress], body, False, False)
        ratio = edge_lengths(dress) / before
        ratio /= np.median(ratio)
        worst, most = ratio.max(), np.percentile(ratio, 99)
        check(result.placed == ["Dress"] and worst < 4.0 and most < 2.0,
              "dress: the opening spreads over the panels (worst edge {:.2f} times the dress's stretch, 99 % under "
              "{:.2f})".format(worst, most))
        check(gap_to(body, dress) < 0.02, "dress: lies on the FFXIV body ({:.1f} mm median)".format(
            1000.0 * gap_to(body, dress)))
    finally:
        with_setting(None)


def test_line_up_failure_cleans_up():
    path, body, made, board, root = import_scene()
    twin = linked_twin(made[0])  # the piece gets a mesh of its own, which must go again
    mesh = made[0].data
    matrices = [obj.matrix_world.copy() for obj in made]
    points = [world_points(obj) for obj in made]
    with_setting(path)
    real_plan = lineup.plan

    def failing(*_args, **_kwargs):
        raise lineup.LineUpError("test")

    lineup.plan = failing
    try:
        before = snapshot()
        try:
            outcome = bpy.ops.magic_fit.line_up()
        except RuntimeError as error:  # an operator's error report, in the background
            outcome = {'CANCELLED'} if "test" in str(error) else {str(error)}
        check(outcome == {'CANCELLED'}, "failure: the operator cancels with the error")
        check(all(not obj.vertex_groups for obj in made), "failure: no borrowed groups stay")
        check(all(obj.matrix_world == m for obj, m in zip(made, matrices)) and
              all(np.abs(world_points(obj) - p).max() < 1e-6 for obj, p in zip(made, points)),
              "failure: the pieces are back as they were")
        check(made[0].data == mesh and twin.data == mesh, "failure: a piece sharing its mesh has it back")
        check(snapshot() == before, "failure: nothing of the source body stays behind")
    finally:
        lineup.plan = real_plan
        with_setting(None)


def key_points(obj):
    """Each shape key's local points of mesh ``obj``, by name."""
    found = {}
    for block in obj.data.shape_keys.key_blocks:
        co = np.empty(len(obj.data.vertices) * 3)
        block.data.foreach_get("co", co)
        found[block.name] = co.reshape(-1, 3)
    return found


def test_line_up_shape_keys():
    # A top with a Basis and another key lands where it lands without keys, both keys moved alike (moving the vertices
    # alone, a top finished 171.7 mm off); after an error, its vertices and keys are as they were.
    ends = []
    for keyed in (False, True):
        path, body, made, board, root = import_scene()
        top = made[0]
        if keyed:
            top.shape_key_add(name="Basis", from_mix=False)
            top.shape_key_add(name="Other", from_mix=False)
        with_setting(path)
        try:
            pieces.line_up(bpy.context, made + [board, root], body, False, True)
        finally:
            with_setting(None)
        ends.append(world_points(top))
    keys = key_points(top)
    off = np.abs(ends[1] - ends[0]).max()
    apart = np.abs(keys["Other"] - keys["Basis"]).max()
    check(off < 1e-4 and apart < 1e-6, "shape keys: a piece with keys lands as without ({:.4f} mm off), its keys "
          "moved alike ({:.6f} mm apart)".format(1000.0 * off, 1000.0 * apart))
    path, body, made, board, root = import_scene()
    top = made[0]
    top.shape_key_add(name="Basis", from_mix=False)
    top.shape_key_add(name="Other", from_mix=False)
    before = key_points(top)
    co = np.empty(len(top.data.vertices) * 3)
    top.data.vertices.foreach_get("co", co)
    real_close = pieces.close_seams

    def failing(*_args, **_kwargs):
        raise lineup.LineUpError("test")

    pieces.close_seams = failing  # after `lineup.write_meshes`
    with_setting(path)
    try:
        pieces.line_up(bpy.context, made + [board, root], body, False, True)
        raised = False
    except lineup.LineUpError:
        raised = True
    finally:
        pieces.close_seams = real_close
        with_setting(None)
    after = key_points(top)
    now = np.empty(len(top.data.vertices) * 3)
    top.data.vertices.foreach_get("co", now)
    check(raised and np.array_equal(now, co) and all(np.array_equal(after[name], before[name]) for name in before),
          "shape keys: after an error the vertices and every key are as they were")


def test_line_up_empty_mesh():
    # A mesh without vertices in an import has nowhere to go: left as it is and told as skipped, like a root prim.
    path, body, made, board, root = import_scene()
    empty = bpy.data.objects.new("Empty Piece", bpy.data.meshes.new("Empty Piece"))
    bpy.context.scene.collection.objects.link(empty)
    empty.location = SHARED
    bpy.context.view_layer.update()
    with_setting(path)
    try:
        result = pieces.line_up(bpy.context, made + [board, root, empty], body, False, True)
        check(sorted(result.placed) == sorted(obj.name for obj in made) and
              sorted(result.skipped) == ["Empty Piece", "Piece Root"],
              "empty mesh: skipped {!s}, placed {!s}".format(result.skipped, result.placed))
        path, body, made, board, root = import_scene()
        empty = bpy.data.objects.new("Empty Piece", bpy.data.meshes.new("Empty Piece"))
        bpy.context.scene.collection.objects.link(empty)
        empty.location = SHARED
        fixture.select(made + [board, root, empty])
        with_setting(path)
        check(bpy.ops.magic_fit.line_up() == {'FINISHED'}, "empty mesh: the operator lines up the rest")
        # Nothing left to place: the root prim and a mesh without vertices alone.
        path, body, made, board, root = import_scene()
        empty = bpy.data.objects.new("Empty Piece", bpy.data.meshes.new("Empty Piece"))
        bpy.context.scene.collection.objects.link(empty)
        with_setting(path)
        try:
            pieces.line_up(bpy.context, [root, empty], body, False, True)
            check(False, "empty mesh: nothing left to place is refused")
        except pieces.PiecesError as error:
            check(str(error).startswith("No unrigged pieces to line up"),
                  "empty mesh: nothing left to place is refused ({!s})".format(error))
    finally:
        with_setting(None)


def test_hands_only():
    # Cloth past the wrist borrows from the hand only: every finger group's weight goes to its hand's main group.
    thumb_l, index_r = lineup.digit_name("thumb", 1, "l"), lineup.digit_name("index", 2, "r")
    hand_l, hand_r = lineup.part_name("hand", "l"), lineup.part_name("hand", "r")
    deform = {"mWristLeft": hand_l, "mHandThumb1Left": thumb_l, "mWristRight": hand_r, "mHandIndex2Right": index_r,
              "mChest": lineup.TORSO}
    main = {hand_l: "mWristLeft", hand_r: "mWristRight", lineup.TORSO: "mChest"}
    groups = {"mWristLeft": np.array([1.0, 0.2, 0.0]), "mHandThumb1Left": np.array([0.0, 0.8, 0.0]),
              "mHandIndex2Right": np.array([0.0, 0.0, 0.9]), "mChest": np.array([0.0, 0.0, 0.1])}
    out = pieces.hands_only(groups, ({}, deform, main, set()))
    check(sorted(out) == ["mChest", "mWristLeft", "mWristRight"], "hands: no finger groups left ({!s})".format(
        sorted(out)))
    check(np.allclose(out["mWristLeft"], [1.0, 1.0, 0.0]) and np.allclose(out["mWristRight"], [0.0, 0.0, 0.9]) and
          np.allclose(out["mChest"], groups["mChest"]), "hands: each finger's weight goes to its own hand")


def test_smaller_copies():
    fixture.clear()
    dress = fixture.box_prim("Dress", (0.4, 1.1, 0.75), SHARED)
    small = fixture.box_prim("Small Dress", (0.12, 0.33, 0.22), SHARED)  # 0.29 times as large, as in a dress's export
    near = fixture.box_prim("Layer", (0.3, 0.8, 0.6), SHARED)  # 0.75 times: a layer of the garment
    other = fixture.mesh_object("Other", [(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)] +
                                [(0.0, 0.0, 0.5)], [], [])
    other.scale = (0.05, 0.05, 0.05)
    bpy.context.view_layer.update()
    copies = pieces.smaller_copies([dress, small, near, other])
    check(copies == {small: dress}, "copies: only the piece at under half the size of another with its mesh ({!s})"
          .format({a.name: b.name for a, b in copies.items()}))
    # A copy turned or mirrored is still a copy: its sides are compared longest to longest, its shape with its axes
    # swapped and mirrored.
    for label, turn, flip in (("turned 90° about Z", 90.0, (1, 1, 1)), ("mirrored in X", 0.0, (-1, 1, 1)),
                              ("mirrored in Y", 0.0, (1, -1, 1))):
        moved = fixture.box_prim("Moved Dress", (0.12, 0.33, 0.22), SHARED)
        moved.rotation_euler = (0.0, 0.0, np.radians(turn))
        moved.scale = tuple(np.array(moved.scale) * flip)
        bpy.context.view_layer.update()
        copies = pieces.smaller_copies([dress, moved])
        check(copies == {moved: dress}, "copies: a copy {:s} is caught ({!s})".format(
            label, {a.name: b.name for a, b in copies.items()}))
        bpy.data.objects.remove(moved)
    # Every box prim has the same 24 vertices and 6 faces: a buckle and a zipper pull aren't copies of a demo's board,
    # nor of each other; nor are two meshes collapsed to a point.
    board = fixture.box_prim("Board", (0.47, 1.0, 0.7), SHARED)
    pull = fixture.box_prim("Pull", (0.013, 0.057, 0.114), SHARED)
    buckle = fixture.box_prim("Buckle", (0.03, 0.02, 0.005), SHARED)
    collapsed = [fixture.box_prim("Collapsed", (0.1, 0.1, 0.1), SHARED) for _k in range(2)]
    collapsed[1].scale = collapsed[0].scale = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    copies = pieces.smaller_copies([board, pull, buckle] + collapsed)
    check(copies == {}, "copies: boxes of other proportions or collapsed aren't copies ({!s})".format(
        {a.name: b.name for a, b in copies.items()}))


def test_push_out():
    # A flat body (the floor z = 0, facing up), cloth lying in two layers 2 mm apart, partly sunk into it.
    grid = np.array([(x, y) for x in np.linspace(-0.2, 0.2, 41) for y in np.linspace(-0.2, 0.2, 41)])
    body_points = np.column_stack([grid, np.zeros(len(grid))])
    n = 41
    body_tris = np.array([(i * n + j, (i + 1) * n + j + 1, i * n + j + 1) for i in range(n - 1) for j in range(n - 1)] +
                         [(i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1) for i in range(n - 1) for j in range(n - 1)])
    xs = np.linspace(-0.1, 0.1, 81)
    outer = np.column_stack([xs, np.zeros_like(xs), np.where(np.abs(xs) < 0.02, -0.002, 0.004)])
    inner = outer - (0.0, 0.0, 0.002)
    far = np.array([[0.0, 0.1, 0.004]])
    points = np.concatenate([outer, inner, far])
    out = pieces.push_out(points, body_points, body_tris)
    gap = out[:, 2]
    check(gap.min() >= pieces.OUT - 1e-9, "push: no cloth closer to the body than OUT ({:.2f} mm)".format(
        1000.0 * gap.min()))
    # Over the sunk cloth the layers move together; around it the fade is measured in 3D, so the outer layer, 2 mm
    # farther from the sunk points, takes a little less.
    apart = out[:81, 2] - out[81:162, 2]
    check(np.allclose(apart[np.abs(xs) < 0.02], 0.002) and np.abs(apart - 0.002).max() < 0.001,
          "push: the layers keep their distance ({:.2f} mm off at most)".format(1000.0 * np.abs(apart - 0.002).max()))
    check(np.allclose(out[:, :2], points[:, :2]), "push: along the body's normal only")
    check(np.allclose(out[-1], far[0]) and np.allclose(out[:81][np.abs(xs) > 0.065], outer[np.abs(xs) > 0.065]),
          "push: cloth farther than SPREAD from a sunk point stays")
    step = np.abs(np.diff(out[:81, 2] - outer[:, 2])).max()
    check(step < 0.002, "push: fades out over the cloth around ({:.2f} mm between neighbours at most)".format(
        1000.0 * step))
    check(np.allclose(pieces.push_out(outer + (0, 0, 0.01), body_points, body_tris), outer + (0, 0, 0.01)),
          "push: cloth out of the body stays")
    # Cloth sloping 46 mm into the body: no push is over DEEPEST, and the cloth stays in one piece (pushing only cloth
    # within reach of the search made a step where the deep cloth was left behind).
    deep = np.column_stack([xs, np.zeros_like(xs), 0.004 - 0.05 * np.clip(1.0 - np.abs(xs) / 0.05, 0.0, 1.0)])
    out = pieces.push_out(deep, body_points, body_tris)
    rise = out[:, 2] - deep[:, 2]
    stretch = (np.linalg.norm(np.diff(out, axis=0), axis=1) / np.linalg.norm(np.diff(deep, axis=0), axis=1)).max()
    check(rise.max() <= pieces.DEEPEST + 1e-9 and np.isclose(rise[40], pieces.DEEPEST) and stretch < 1.5,
          "push: deep cloth rises DEEPEST at most, in one piece ({:.1f} mm, edges {:.2f}x at most)".format(
              1000.0 * rise.max(), stretch))
    # A roof (ridge along Y, slopes of 26.6°) with cloth 4 mm under it across the ridge: the nearest skin changes sides
    # there, and the cloth must not be torn apart along it (each point moved along its own normal would part the two
    # points at the ridge by about 4.5 mm on a 2.5 mm edge).
    roof_points = np.column_stack([grid, -0.5 * np.abs(grid[:, 0])])
    cloth = np.column_stack([xs, np.zeros_like(xs), -0.5 * np.abs(xs) - 0.004])
    out = pieces.push_out(cloth, roof_points, body_tris)
    stretch = (np.linalg.norm(np.diff(out, axis=0), axis=1) / np.linalg.norm(np.diff(cloth, axis=0), axis=1)).max()
    above = (out[:, 2] + 0.5 * np.abs(out[:, 0])).min()
    check(stretch < 1.3 and above > 0.0, "push: cloth across a ridge stays in one piece and comes out ({:.2f}x at most, "
          "{:.2f} mm over the roof at least)".format(stretch, 1000.0 * above))
    # Points sharing a spot (a welded seam, layers of one mesh) are worked out once, in batches run in threads: the same
    # result as every point on its own, one batch after another (the push as committed on 2026-12-06).
    layers = np.concatenate([points, points[:100], deep, deep[::3]])
    kept = pieces.BATCH
    pieces.BATCH = 16
    try:
        out = pieces.push_out(layers, body_points, body_tris)
    finally:
        pieces.BATCH = kept
    expected = _push_one_by_one(layers, body_points, body_tris)
    check(np.abs(out - expected).max() < 1e-12, "push: points on one spot and threaded batches change nothing "
          "({:.3g} m off at most)".format(np.abs(out - expected).max()))


def _push_one_by_one(points, body_points, body_tris):
    """`pieces.push_out` as committed on 2026-12-06: every point on its own, np.add.at, one batch at a time."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from scipy.spatial import cKDTree

    out_gap, layers, spread, deepest = pieces.OUT, pieces.LAYERS, pieces.SPREAD, pieces.DEEPEST
    points = np.asarray(points, dtype=np.float64)
    tree = BVHTree.FromPolygons(body_points.tolist(), body_tris.tolist())
    gaps = np.full(len(points), np.inf)
    normals = np.zeros_like(points)
    for k, point in enumerate(points):
        location, normal, _index, _distance = tree.find_nearest(Vector(point))
        if location is not None:
            gaps[k] = (Vector(point) - location).dot(normal)
            normals[k] = normal
    short = np.flatnonzero(gaps < out_gap)
    needed = np.minimum(out_gap - gaps[short], deepest)
    everything = cKDTree(points)
    push, way, weight = np.zeros(len(points)), np.zeros_like(points), np.zeros(len(points))
    for first in range(0, len(short), 16):
        batch = slice(first, first + 16)
        pairs = cKDTree(points[short[batch]]).sparse_distance_matrix(everything, spread, output_type="coo_matrix")
        each = needed[batch][pairs.row] * np.clip((spread - pairs.data) / (spread - layers), 0.0, 1.0)
        np.maximum.at(push, pairs.col, each)
        np.add.at(way, pairs.col, normals[short[batch]][pairs.row] * each[:, None])
        np.add.at(weight, pairs.col, each)
    np.maximum.at(push, short, needed)
    np.add.at(way, short, normals[short] * needed[:, None])
    np.add.at(weight, short, needed)
    moving = weight > 0.0
    out = points.copy()
    out[moving] += way[moving] / weight[moving, None] * push[moving, None]
    return out


def test_line_up_around():
    # With Fit Shape, the pieces are carried from the source body by shape; without, or when the carry is
    # refused, they are lined up as before and the result says why.
    path, body, made, board, root = import_scene()
    with_setting(path)
    try:
        result = pieces.line_up(bpy.context, made + [board, root], body, False, True)
        check(result.around == "Piece Body" and not result.not_around,
              "around: carried from the source body ({!r}, {!r})".format(result.around, result.not_around))
        for obj in made:
            gap = gap_to(body, obj)
            check(gap < 0.015, "around: '{:s}' lies on the FFXIV body ({:.1f} mm median)".format(obj.name, 1000.0 * gap))
        check(result.plan.eased is not None and result.plan.meshes == made,
              "around: the placed pieces are eased; the board isn't planned")
        path, body, made, board, root = import_scene()
        result = pieces.line_up(bpy.context, made + [board, root], body, False, True, around=False)
        check(result.around == "" and result.not_around == "", "around: not when it isn't asked for")
        path, body, made, board, root = import_scene()
        real_carry = sourcebody.carry

        def refused(*_args, **_kwargs):
            raise sourcebody.Refused("the bodies are too different")

        sourcebody.carry = refused
        try:
            result = pieces.line_up(bpy.context, made + [board, root], body, False, True)
        finally:
            sourcebody.carry = real_carry
        check(result.around == "" and result.not_around == "the bodies are too different" and
              sorted(result.placed) == sorted(obj.name for obj in made) and all(gap_to(body, obj) < 0.015 for obj in made),
              "around: refused, lined up as without it ({!r})".format(result.not_around))
    finally:
        with_setting(None)


def test_line_up_copies():
    # A smaller copy of a piece is left as it was, and named; the board, not placed, moves with the torso.
    path, body, made, board, root = import_scene()
    small = made[0].copy()
    small.data = made[0].data.copy()
    small.name = "Small Top"
    bpy.context.scene.collection.objects.link(small)
    small.scale = tuple(0.3 * s for s in made[0].scale)
    bpy.context.view_layer.update()
    matrix, points = small.matrix_world.copy(), world_points(small)
    with_setting(path)
    try:
        result = pieces.line_up(bpy.context, made + [small, board, root], body, False, True)
        check(result.copies == [("Small Top", made[0].name)] and "Small Top" not in result.placed + result.failed,
              "copies: left out and named ({!s})".format(result.copies))
        check(small.matrix_world == matrix and np.abs(world_points(small) - points).max() < 1e-9 and
              not small.vertex_groups, "copies: the copy stays as it was")
        target = result.plan.target_joints
        middle = (np.asarray(target[lineup.TORSO]) + np.asarray(target[lineup.NECK])) / 2.0
        off = np.linalg.norm(centre(world_points(board)) - middle)
        check(result.failed == ["Board"] and off < 0.05,
              "copies: the board went to the torso and moved with it ({:.1f} mm from the FFXIV torso's middle)".format(
                  1000.0 * off))
    finally:
        with_setting(None)


# -----------------------------------------------------------------------------
# Pieces that meet at their edges

def test_seams():
    # A band around the waist cut into a left and a right half sharing the vertices along the cut, each centred on
    # one spot as the export holds them: moving one by the difference of their true centres puts them together.
    fixture.clear()
    piece_body, _rig, _joints = fixture.build_piece_body()
    (left, left_centre, _left_index), (right, right_centre, _right_index) = fixture.halves_from(
        piece_body, "Band", ("mTorso",), SHARED)
    points = [world_points(left), world_points(right)]
    tris = [lineup.mesh_tris(left), lineup.mesh_tris(right)]
    truth = left_centre - right_centre
    found = pieces.seams(points, tris)
    off = np.linalg.norm(found[0][2] - truth) if len(found) == 1 else np.inf
    check([pair[:2] for pair in found] == [(0, 1)] and off < 1e-4,
          "seams: the halves of a band meet, the move found {:.3f} mm off ({!s})".format(
              1000.0 * off, [pair[:2] for pair in found]))
    # Flipped, the move turns round.
    flipped = pieces.seams(points[::-1], tris[::-1])
    check(len(flipped) == 1 and np.linalg.norm(flipped[0][2] + truth) < 1e-4,
          "seams: listed the other way round, the move turns round")
    # The piece with the shorter border is the one moved, whichever comes first: two loose strips far off make the
    # right half's border twice as long.
    strip_points, strip_tris, _names, _weights = strip()
    extra = [points[1]] + [strip_points + offset for offset in ((1.0, 0.0, 0.0), (1.0, 0.5, 0.0))]
    longer = np.concatenate(extra)
    longer_tris = np.concatenate([tris[1], strip_tris + len(points[1]), strip_tris + len(points[1]) + len(strip_points)])
    for order in ((0, 1), (1, 0)):
        pieces_here = [points[0], longer]
        faces_here = [tris[0], longer_tris]
        found = pieces.seams([pieces_here[k] for k in order], [faces_here[k] for k in order])
        move = (truth if order == (0, 1) else -truth)
        check(len(found) == 1 and np.linalg.norm(found[0][2] - move) < 1e-4,
              "seams: a piece with a longer border met, listed {:s}".format("second" if order == (0, 1) else "first"))
    copy = pieces.seams([points[0], points[0] + (0.2, 0.05, -0.1)], [tris[0], tris[0]])
    check(copy == [], "seams: a piece and a moved copy of it aren't put together ({:d} pairs)".format(len(copy)))
    # Two pieces that are one another, stacked as hair exports hold them, and a piece both meet: searched once, both
    # put together with it.
    found, same, matched = pieces._seams([points[0], points[0].copy(), points[1]], [tris[0], tris[0], tris[1]])
    check(same == [0, 0, 2] and [pair[:2] for pair in found] == [(0, 2), (1, 2)] and
          all(np.linalg.norm(pair[2] - truth) < 1e-4 for pair in found) and
          len(matched) == 2 and matched[0] == matched[1] >= pieces.SEAM_POINTS,
          "seams: stacked copies are searched once and both meet ({!s}, {!s}, {!s} border points on each other)".format(
              same, [p[:2] for p in found], matched))
    (layer, _centre, _index), _other = fixture.halves_from(piece_body, "Layer", ("mTorso",), SHARED, out=0.006)
    layers = pieces.seams([points[0], world_points(layer)], [tris[0], lineup.mesh_tris(layer)])
    check(layers == [], "seams: two layers 3 mm apart aren't put together ({:d} pairs)".format(len(layers)))
    lone = pieces.seams([points[0], points[1][:3]], [tris[0], np.array([(0, 1, 2)])])
    check(lone == [], "seams: a piece with fewer than SEAM_POINTS border points is left alone")
    # Up over the chest and down the thighs, the halves take the arms' stubs and a thigh each along, whose open ends
    # are border too: only 56 % of each half's border lies on the other's, as of a jumpsuit's top and strap (58/59 %).
    (left, left_centre, _left_index), (right, right_centre, _right_index) = fixture.halves_from(
        piece_body, "Bodice", ("mTorso", "mChest", "mHipLeft", "mHipRight"), SHARED)
    points = [world_points(left), world_points(right)]
    found = pieces.seams(points, [lineup.mesh_tris(left), lineup.mesh_tris(right)])
    off = np.linalg.norm(found[0][2] - (left_centre - right_centre)) if len(found) == 1 else np.inf
    from scipy.spatial import cKDTree
    border = [pieces._border(where, lineup.mesh_tris(obj))[0] for where, obj in zip(points, (left, right))]
    share = (cKDTree(border[1]).query(border[0] + left_centre - right_centre)[0] < pieces.SEAM_GAP).mean()
    check([pair[:2] for pair in found] == [(0, 1)] and off < 1e-4 and share < 0.6,
          "seams: halves sharing {:.0f} % of their border meet, the move found {:.3f} mm off".format(
              100.0 * share, 1000.0 * off))


def test_seams_mirrored():
    # A left and a right boot shaft at one spot: their round ends lie on each other without a move and little else
    # does (a moved copy it isn't), but mirrored the one lies on the other: not put together.
    fixture.clear()
    left, right = fixture.shaft_prims(SHARED)
    points = [world_points(left), world_points(right)]
    tris = [lineup.mesh_tris(left), lineup.mesh_tris(right)]
    from scipy.spatial import cKDTree
    border = [pieces._border(where, faces)[0] for where, faces in zip(points, tris)]
    ends = (cKDTree(border[1]).query(border[0])[0] < pieces.SEAM_GAP).mean()
    whole = (cKDTree(points[1]).query(points[0])[0] < pieces.SEAM_GAP).mean()
    flipped = points[0] * (1.0, -1.0, 1.0)
    flipped[:, 1] += points[0][:, 1].min() + points[0][:, 1].max()
    mirrored = (cKDTree(points[1]).query(flipped)[0] < pieces.SEAM_GAP).mean()
    found = pieces.seams(points, tris)
    check(found == [] and ends == 1.0 and whole < pieces.COPY_SHARE and
          mirrored > whole + pieces.MIRROR_MARGIN,
          "seams: mirrored boot shafts aren't put together ({:d} pairs; ends {:.0f} % on each other, the rest "
          "{:.0f} %, mirrored {:.0f} %)".format(len(found), 100.0 * ends, 100.0 * whole, 100.0 * mirrored))
    # Seams are found before the import is turned: of an export a quarter turn off, left and right lie along X.
    for turn in (90.0, -90.0):
        turned = [np.array(SHARED) + (where - np.array(SHARED)) @ fixture._turn_z(turn).T for where in points]
        found = pieces.seams(turned, tris)
        check(found == [], "seams: mirrored boot shafts a quarter turn off ({:.0f}°) aren't put together ({:d} "
              "pairs)".format(turn, len(found)))
    # A band around the waist (its own mirror image in Y) whose bottom ring is its seam with the bodice under it: half
    # of it lies on the bodice, mirrored or not, as a smaller piece may (see COPY_SHARE). Put together.
    bodice, bodice_tris = fixture.ring_tube(0.05, 0.12, 0.0, 0.3, 76)
    band, band_tris = fixture.ring_tube(0.12, 0.124, 0.3, 0.304, 2)
    shift = np.array((0.03, -0.11, 0.07))  # where the export left it
    on = (cKDTree(bodice).query(band)[0] < pieces.SEAM_GAP).mean()
    found = pieces.seams([band + shift, bodice], [band_tris, bodice_tris])
    off = np.linalg.norm(found[0][2] + shift) if len(found) == 1 else np.inf
    check(on == 0.5 and [pair[:2] for pair in found] == [(0, 1)] and off < 1e-4,
          "seams: a band that is its own mirror image, {:.0f} % of it on the bodice, is put together ({!s}, the move "
          "{:.3f} mm off)".format(100.0 * on, [pair[:2] for pair in found], 1000.0 * off))


def test_seam_groups():
    up, side = np.array((0.0, 0.0, 0.1)), np.array((0.0, 0.2, 0.0))
    # Piece 0 moved up meets piece 1, piece 1 moved sideways meets piece 2; piece 3 meets nothing. Piece 1 is largest.
    pairs = [(0, 1, up), (1, 2, side), (0, 2, up + side + 0.0005)]
    groups, kept = pieces.seam_groups([10, 50, 20, 5], pairs)
    check([members for members, _moves in groups] == [[0, 1, 2], [3]], "groups: the pieces that meet, in order ({!s})"
          .format([members for members, _moves in groups]))
    moves = dict(zip(groups[0][0], groups[0][1]))
    check(np.allclose(moves[1], 0.0) and np.allclose(moves[0], up) and np.allclose(moves[2], -side) and
          np.allclose(groups[1][1][0], 0.0), "groups: the largest piece stays, the others move along the pairs")
    check(len(kept) == 3, "groups: a pair agreeing within SEAM_AGREE is kept")
    _groups, kept = pieces.seam_groups([10, 50, 20, 5], [(0, 1, up), (1, 2, side), (0, 2, up + side + 0.005)])
    check([pair[:2] for pair in kept] == [(0, 1), (1, 2)], "groups: a pair disagreeing by 5 mm is left out")
    # The wrong pair on the way from the largest piece: the moves don't follow it whichever way the search goes.
    wrong = up + side + np.array((0.05, 0.0, 0.0))
    groups, kept = pieces.seam_groups([50, 10, 20], [(0, 1, up), (0, 2, wrong), (1, 2, side)])
    moves = dict(zip(groups[0][0], groups[0][1]))
    check(np.allclose(moves[0] - moves[2], up + side) and [pair[:2] for pair in kept] == [(0, 1), (1, 2)],
          "groups: a wrong pair from the largest piece is left out (piece 2 {!s} from piece 0)".format(
              np.round(moves[0] - moves[2], 3)))
    # A wrong pair at no move (every piece comes in at one spot), its move the smallest: each way through the loop
    # agrees with two pairs, and the pair with the fewest border points on each other is the one left out.
    loop = [(0, 1, up), (1, 2, side), (0, 2, np.zeros(3))]
    for matched, wanted in (([300, 200, 40], [(0, 1), (1, 2)]), ([300, 40, 200], [(0, 1), (0, 2)])):
        groups, kept = pieces.seam_groups([50, 10, 20], loop, matched)
        moves = dict(zip(groups[0][0], groups[0][1]))
        apart = up + side if wanted[1] == (1, 2) else np.zeros(3)
        check([pair[:2] for pair in kept] == wanted and np.allclose(moves[0] - moves[2], apart),
              "groups: in one loop the pair with the fewest border points on each other ({!s}) is left out (kept "
              "{!s}, piece 2 {!s} from piece 0)".format(matched, [pair[:2] for pair in kept],
                                                        np.round(moves[0] - moves[2], 3)))


def test_spread_seam():
    # A strip 80 x 20 mm on a 2 mm grid whose first row (x = 0) moves 5 mm along -x, and a loose square 1 mm off that
    # row: the row moves whole, the strip follows smoothly (19 % along its middle, 29.5 % at its sides' first edge,
    # where the triangles' diagonals lean one way), nothing moves from the reach on, nor the square.
    step, columns, rows = 0.002, 41, 11
    grid = np.array([(x * step, y * step, 0.0) for x in range(columns) for y in range(rows)])
    faces = [(x * rows + y, (x + 1) * rows + y, (x + 1) * rows + y + 1) for x in range(columns - 1)
             for y in range(rows - 1)] + [(x * rows + y, (x + 1) * rows + y + 1, x * rows + y + 1)
                                          for x in range(columns - 1) for y in range(rows - 1)]
    square = np.array([(-0.001, 0.0, 0.0), (-0.001, 0.002, 0.0), (-0.003, 0.002, 0.0), (-0.003, 0.0, 0.0)])
    points = np.concatenate((grid, square))
    tris = np.array(faces + [(len(grid), len(grid) + 1, len(grid) + 2), (len(grid), len(grid) + 2, len(grid) + 3)])
    seam = np.arange(rows)
    moves = np.tile((-0.005, 0.0, 0.0), (rows, 1))
    reach = 0.025
    shift = pieces.spread_seam(points, tris, seam, moves, reach)
    moved = points + shift
    edges = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    ratio = (np.linalg.norm(moved[edges[:, 0]] - moved[edges[:, 1]], axis=1) /
             np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1))
    far = grid[:, 0] >= reach - 1e-9
    check(np.allclose(shift[seam], moves) and np.abs(ratio - 1.0).max() < 0.3 and
          np.abs(shift[:len(grid)][far]).max() == 0.0 and np.abs(shift[len(grid):]).max() == 0.0,
          "spread: the seam row moves 5 mm, edges change {:.0f} % at most, nothing past {:.0f} mm or loose "
          "moves".format(100.0 * np.abs(ratio - 1.0).max(), 1000.0 * reach))


def test_close_seams():
    # The halves of a band put together and their meeting vertices recorded, then one half moved 2 mm: closing puts
    # each pair back on one spot, and the edges around stretch no more than `spread_seam` allows.
    fixture.clear()
    piece_body, _rig, _joints = fixture.build_piece_body()
    (left, _left_centre, _left_index), (right, _right_centre, _right_index) = fixture.halves_from(
        piece_body, "Band", ("mTorso",), SHARED)
    halves = [left, right]
    for obj in halves:
        pieces.bake(obj)
    i, j, move = pieces.seams([world_points(obj) for obj in halves], [lineup.mesh_tris(obj) for obj in halves])[0]
    halves[i].data.transform(Matrix.Translation(Vector(move)))
    met = pieces.seam_vertices([world_points(obj) for obj in halves], [(i, j, move)])
    right.data.transform(Matrix.Translation(Vector((0.002, 0.0, 0.0))))
    before = met_apart(halves, met)
    lengths = [edge_lengths(obj) for obj in halves]
    pieces.close_seams(halves, met)
    after = met_apart(halves, met)
    stretch = max(np.abs(edge_lengths(obj) / length - 1.0).max() for obj, length in zip(halves, lengths))
    check(before > 0.0019 and after < 1e-7 and stretch < 0.3,
          "close seams: {:d} vertices 2 mm apart closed to {:.5f} mm, edges changed {:.0f} % at most".format(
              sum(len(pair[1]) for pair in met), 1000.0 * after, 100.0 * stretch))


def test_joined_names():
    from types import SimpleNamespace
    named = [SimpleNamespace(name=name) for name in ("A", "A.001", "A.002", "B", "C", "D")]
    move = np.zeros(3)
    names = pieces.joined_names(named, [(0, 3, move), (1, 3, move), (2, 3, move), (4, 5, move)],
                                    [0, 0, 0, 3, 4, 5])
    check(names == [("A (and 2 copies)", "B"), ("C", "D")], "names: stacked copies are named once ({!s})".format(names))


SKIRT = ("mPelvis", "mHipLeft", "mHipRight")


def seam_scene(turn=0.0, groups=SKIRT, axis=0, legs_in=0.0):
    """A body file for the pieces (its legs ``legs_in`` degrees in), the FFXIV body as Line Up's target, and an import:
    the front and back halves (``axis`` 1: left and right) of a skirt over the vertex groups ``groups`` (sharing the
    vertices along their cut, see `fixture.halves_from`; turned ``turn`` degrees), a left boot, a board and the root
    prim. Returns (path, body, halves, boot, board, root)."""
    path = body_blend("piece_body_legs_in.blend" if legs_in else "piece_body.blend", legs_in)
    body, _skeleton, _joints = fixture.build_body()
    bpy.context.scene.magic_fit.target = body
    piece_body, rig, _piece_joints = fixture.build_piece_body(legs_in)
    halves = fixture.halves_from(piece_body, "Skirt", groups, SHARED, axis=axis, turn=turn)
    boot = fixture.prims_from(piece_body, [("boot_l", fixture.PIECE_REGIONS["boot_l"])], SHARED, turn=turn)[0][0]
    for obj in (piece_body, rig):
        data = obj.data
        bpy.data.objects.remove(obj)
        (bpy.data.armatures if isinstance(data, bpy.types.Armature) else bpy.data.meshes).remove(data)
    board = fixture.box_prim("Board", (0.47, 1.0, 0.7), SHARED)
    root = fixture.root_prim()
    fixture.select([half for half, _centre, _index in halves] + [boot, board, root])
    return path, body, halves, boot, board, root


def seam_apart(halves):
    """How far apart (m) the vertices the two halves share end, at most, and how many they share."""
    (left, _centre, left_index), (right, _other, right_index) = halves
    _common, in_left, in_right = np.intersect1d(left_index, right_index, return_indices=True)
    return float(np.linalg.norm(world_points(left)[in_left] - world_points(right)[in_right], axis=1).max()), len(in_left)


def test_line_up_seams():
    # The halves of a skirt over both hips (so their sides are evened out, `even_sides`) are put together and placed
    # as one, and after Line Up their edges are closed again; the boot, which meets nothing, is placed on its own.
    for fit in (True, False):
        path, body, halves, boot, board, root = seam_scene()
        front, back = halves[0][0], halves[1][0]
        with_setting(path)
        try:
            result = pieces.line_up(bpy.context, [front, back, boot, board, root], body, False, fit)
            what = "seams, Fit Shape {:s}".format("on" if fit else "off")
            check(result.joined == [(front.name, back.name)] and
                  sorted(result.placed) == sorted([front.name, back.name, boot.name]) and result.failed == ["Board"],
                  "{:s}: put together {!s}, placed {!s}, not placed {!s}".format(what, result.joined, result.placed,
                                                                              result.failed))
            apart, shared = seam_apart(halves)
            check(shared >= pieces.SEAM_POINTS and apart < 0.0001,
                  "{:s}: the halves' {:d} shared vertices end together ({:.4f} mm apart at most)".format(
                      what, shared, 1000.0 * apart))
            for obj in (front, back, boot):
                gap = gap_to(body, obj)
                check(gap < 0.015, "{:s}: '{:s}' lies on the FFXIV body ({:.1f} mm median)".format(what, obj.name,
                                                                                                 1000.0 * gap))
        finally:
            with_setting(None)


def met_apart(objects, met):
    """How far apart (m) the vertices that met (``met``, from `pieces.seam_vertices`) of ``objects`` are, at most."""
    return max(float(np.linalg.norm(world_points(objects[i])[ours] - world_points(objects[j])[theirs], axis=1).max())
               for i, ours, j, theirs in met)


def test_line_up_seams_close():
    # The left and right halves of a skirt down to the knees, on a source body whose legs turn 10° in (the FFXIV
    # body's hang straight): Line Up moves each half on its own, each half's sides evened out (`even_sides`), and their
    # cut parts by 5.6 mm; `close_seams` puts it back together. With Fit Shape on, first without the source body's
    # route (``around``): carried from that body by shape, these halves' vertices on one spot stay on one spot (0.000 mm
    # apart; on real exports the ease parts them, see SEAM_SPREAD). On that route the front and back halves, the legs 6°
    # in and Stretch Limbs on, parted by 1.1 mm, or not at all with the skirt placed 0.02 mm aside (2026-12-13): there
    # the seam is only checked closed after Line Up (`test_close_seams` closes a parting made by hand).
    real_close = pieces.close_seams
    knees = SKIRT + ("mKneeLeft", "mKneeRight")
    for fit, around, stretch, axis, legs_in in ((False, False, False, 1, 10.0), (True, False, False, 1, 10.0),
                                                (True, True, True, 0, 6.0)):
        path, body, halves, boot, board, root = seam_scene(groups=knees, axis=axis, legs_in=legs_in)
        left, right = halves[0][0], halves[1][0]
        seen = []

        def close_seams(objects, met):
            seen.append((objects, met, met_apart(objects, met) if met else 0.0))
            real_close(objects, met)

        pieces.close_seams = close_seams
        with_setting(path)
        try:
            result = pieces.line_up(bpy.context, [left, right, boot, board, root], body, stretch, fit, around=around)
        finally:
            pieces.close_seams = real_close
            with_setting(None)
        what = "seams closed, Fit Shape {:s}{:s}".format("on" if fit else "off", (
            ", the source body's route, front and back" if around else "") if fit else "")
        closed, met, before = seen[0] if len(seen) == 1 else (None, [], 0.0)
        after = met_apart(closed, met) if met else np.inf
        apart, shared = seam_apart(halves)
        check(result.joined == [(left.name, right.name)] and bool(result.around) == around and
              (around or before > 0.0005) and after < 1e-7 and apart < 1e-7,
              "{:s}: put together {!s}, the {:d} vertices that met {:.3f} mm apart after Line Up, {:.5f} mm after "
              "closing ({:d} shared, {:.5f} mm)".format(what, result.joined, sum(len(pair[1]) for pair in met),
                                                        1000.0 * before, 1000.0 * after, shared, 1000.0 * apart))


def test_line_up_seams_turned():
    # Pieces uploaded a quarter turn off are put together, turned back together, and their edges closed after Line Up.
    path, body, halves, boot, board, root = seam_scene(turn=90.0)
    front, back = halves[0][0], halves[1][0]
    with_setting(path)
    try:
        result = pieces.line_up(bpy.context, [front, back, boot, board, root], body, False, True)
        apart, shared = seam_apart(halves)
        check(result.turn == -90.0 and result.joined == [(front.name, back.name)] and apart < 0.0001,
              "seams, turned: turned back {:.0f}°, put together {!s}, {:d} shared vertices {:.4f} mm apart at "
              "most".format(result.turn, result.joined, shared, 1000.0 * apart))
    finally:
        with_setting(None)


def test_line_up_seams_copy():
    # A lining stacked on the skirt's front (a copy of it, as hair exports hold their layers): all three meet where
    # front and back meet, are named once, and their edges are closed together.
    path, body, halves, boot, board, root = seam_scene()
    front, back = halves[0][0], halves[1][0]
    lining = front.copy()
    lining.data = front.data.copy()
    lining.name = "Skirt Lining"
    bpy.context.scene.collection.objects.link(lining)
    with_setting(path)
    try:
        result = pieces.line_up(bpy.context, [front, lining, back, boot, board, root], body, False, True)
        apart = max(seam_apart(((obj, None, halves[0][2]), halves[1]))[0] for obj in (front, lining))
        check(result.joined == [("Skirt Front (and 1 copy)", "Skirt Back")] and apart < 0.0001,
              "seams, a stacked copy: put together {!s}, the shared vertices {:.4f} mm apart at most".format(
                  result.joined, 1000.0 * apart))
    finally:
        with_setting(None)


def test_line_up_seams_fallback():
    # Pieces put together that can't be placed as one are placed each on its own, and not named as put together:
    # they end where they would had they never been put together.
    real_place, real_seams = pieces.place, pieces._seams
    ends = []
    for seams_found in (True, False):
        path, body, halves, boot, board, root = seam_scene()
        front, back = halves[0][0], halves[1][0]
        together = len(front.data.vertices) + len(back.data.vertices)

        def place(points, *args, **kwargs):
            if len(points) == together:
                return pieces.Placement(np.zeros(3), 1.0, 1.0, 0.0, 1.0)
            return real_place(points, *args, **kwargs)

        with_setting(path)
        pieces.place = place
        if not seams_found:
            pieces._seams = lambda points, _tris: ([], list(range(len(points))), [])
        try:
            result = pieces.line_up(bpy.context, [front, back, boot, board, root], body, False, True)
            ends.append([world_points(obj) for obj in (front, back, boot)])
        finally:
            pieces.place, pieces._seams = real_place, real_seams
            with_setting(None)
        if seams_found:
            check(result.joined == [] and sorted(result.placed) == sorted([front.name, back.name, boot.name]) and
                  result.failed == ["Board"], "fallback: the halves placed each on its own (placed {!s}, put "
                  "together {!s})".format(result.placed, result.joined))
    off = max(np.abs(a - b).max() for a, b in zip(*ends))
    check(off < 0.0001, "fallback: the pieces end as without seams ({:.4f} mm off)".format(1000.0 * off))


def test_line_up_seams_fallback_turned():
    # As above, the import a quarter turn off: the halves turned back are moved back by their move turned too, and
    # placed each on its own as without seams. Compared before Line Up's Plan: they are a float32 step apart there
    # (3e-8 m, likely from the turn about another centre) with the same weights, which Line Up with Fit Shape took to
    # 2.4 mm after it (2026-12-11; 0 without Fit Shape).
    real_place, real_seams, real_plan = pieces.place, pieces._seams, lineup.plan
    runs = []
    for seams_found in (True, False):
        path, body, halves, boot, board, root = seam_scene(turn=90.0)
        front, back = halves[0][0], halves[1][0]
        together = len(front.data.vertices) + len(back.data.vertices)
        planned = []

        def place(points, *args, **kwargs):
            # Placed as one, the halves lie too far from the skin; the rest as found, so the turn is the same.
            placement = real_place(points, *args, **kwargs)
            if len(points) == together:
                return pieces.Placement(placement.offset, 1.0, placement.inside, placement.outside, placement.cost)
            return placement

        def plan(*args, **kwargs):
            if not planned:
                planned.append([world_points(obj) for obj in (front, back, boot)])
            return real_plan(*args, **kwargs)

        with_setting(path)
        pieces.place, lineup.plan = place, plan
        if not seams_found:
            pieces._seams = lambda points, _tris: ([], list(range(len(points))), [])
        try:
            result = pieces.line_up(bpy.context, [front, back, boot, board, root], body, False, True)
            runs.append((planned[0], result.turn, result.joined, sorted(result.placed)))
        finally:
            pieces.place, pieces._seams, lineup.plan = real_place, real_seams, real_plan
            with_setting(None)
    (points, turn, joined, placed), (alone, alone_turn, _joined, alone_placed) = runs
    off = max(np.abs(a - b).max() for a, b in zip(points, alone))
    check(turn == alone_turn == -90.0 and joined == [] and placed == alone_placed == sorted([front.name, back.name,
                                                                                             boot.name]) and off < 1e-6,
          "fallback, turned: turned back {:.0f}° and {:.0f}°, put together {!s}, placed {!s}; before the Plan "
          "{:.5f} mm from the pieces without seams".format(turn, alone_turn, joined, placed, 1000.0 * off))


def test_line_up_seams_not_closed():
    # A pair kept whose move leaves the halves' shared vertices 0.8 mm apart (a pair in a loop is kept agreeing within
    # SEAM_AGREE, 1 mm; vertices meet within SEAM_GAP, 0.5 mm): none meet, so it isn't told as put together.
    real_seams, real_vertices = pieces._seams, pieces.seam_vertices
    path, body, halves, boot, board, root = seam_scene()
    front, back = halves[0][0], halves[1][0]
    met = []

    def seams(points, tris):
        pairs, same, matched = real_seams(points, tris)
        return [(i, j, move + (0.0008, 0.0, 0.0)) for i, j, move in pairs], same, matched

    def seam_vertices(points, pairs):
        found = real_vertices(points, pairs)
        met.append((len(pairs), found))
        return found

    with_setting(path)
    pieces._seams, pieces.seam_vertices = seams, seam_vertices
    try:
        result = pieces.line_up(bpy.context, [front, back, boot, board, root], body, False, True)
    finally:
        pieces._seams, pieces.seam_vertices = real_seams, real_vertices
        with_setting(None)
    check(met == [(1, [])] and result.joined == [] and
          sorted(result.placed) == sorted([front.name, back.name, boot.name]),
          "seams: a pair whose vertices don't meet isn't told as put together ({!s}, met {!s}, placed {!s})".format(
              result.joined, [(count, len(found)) for count, found in met], result.placed))


def test_line_up_boots():
    # A left and a right boot of one import: mirror images at one spot, not put together.
    path, body, made, board, root = import_scene(("boot_l", "boot_r"))
    with_setting(path)
    try:
        result = pieces.line_up(bpy.context, made + [board, root], body, False, True)
        check(result.joined == [] and sorted(result.placed) == sorted(obj.name for obj in made),
              "boots: placed {!s}, put together {!s}".format(result.placed, result.joined))
    finally:
        with_setting(None)


class _LineUpRun:
    """Stands in for the Line Up operator in `_line_up_pieces`, keeping what it reports."""
    stretch, fit_shape, use_source_body = False, True, True
    _report_lined_up = operators.MAGIC_FIT_OT_line_up._report_lined_up

    def __init__(self):
        self.reports = []

    def report(self, kinds, text):
        self.reports.append((set(kinds), text))


def test_line_up_seams_report():
    path, body, halves, boot, board, root = seam_scene()
    with_setting(path)
    try:
        run = _LineUpRun()
        outcome = operators.MAGIC_FIT_OT_line_up._line_up_pieces(
            run, bpy.context, body, [halves[0][0], halves[1][0], boot, board, root], time.perf_counter())
        line = "Put together where their edges meet: Skirt Front and Skirt Back"
        check(outcome == {'FINISHED'} and ({'INFO'}, line) in run.reports,
              "seams: the operator says which pieces it put together ({!s})".format(run.reports))
    finally:
        with_setting(None)


def test_line_up_seams_failure():
    # Line Up fails after the halves were put together: every piece is back as it was.
    path, body, halves, boot, board, root = seam_scene()
    made = [half for half, _centre, _index in halves] + [boot, board]
    matrices = [obj.matrix_world.copy() for obj in made]
    points = [world_points(obj) for obj in made]
    with_setting(path)
    real_plan = lineup.plan

    def failing(*_args, **_kwargs):
        raise lineup.LineUpError("test")

    lineup.plan = failing
    try:
        try:
            pieces.line_up(bpy.context, made + [root], body, False, True)
            raised = False
        except lineup.LineUpError:
            raised = True
        check(raised and all(obj.matrix_world == m for obj, m in zip(made, matrices)) and
              all(np.abs(world_points(obj) - p).max() < 1e-6 for obj, p in zip(made, points)),
              "seams: after a failure the pieces put together are back as they were")
    finally:
        lineup.plan = real_plan
        with_setting(None)


def apply_transforms(objects):
    """Put each object's transform into its mesh (as Ctrl+A > All Transforms does)."""
    for obj in objects:
        obj.data.transform(obj.matrix_world)
        obj.matrix_world = Matrix.Identity(4)
    bpy.context.view_layer.update()


def test_line_up_applied():
    # The import with every transform applied: the root prim, at the origin, is still told apart from the pieces,
    # whose meshes now sit at the export's spot, and Line Up gives the same result.
    ends = []
    for applied in (False, True):
        path, body, made, board, root = import_scene()
        if applied:
            apply_transforms(made + [board, root])
        with_setting(path)
        try:
            found, roots = pieces.split_import(made + [board, root])
            state = pieces.import_state(made + [board, root])
            result = pieces.line_up(bpy.context, made + [board, root], body, False, True)
            ends.append((roots, state, sorted(result.placed), [world_points(obj) for obj in made + [board]]))
        finally:
            with_setting(None)
    (roots, state, placed, points), (applied_roots, applied_state, applied_placed, applied_points) = ends
    off = max(np.abs(a - b).max() for a, b in zip(points, applied_points))
    check([obj.name for obj in applied_roots] == ["Piece Root"] and applied_state == 'IMPORT' and
          applied_placed == placed and off < 0.0001,
          "applied: roots {!s}, {:s}, placed {!s}, {:.4f} mm from the result without".format(
              [obj.name for obj in applied_roots], applied_state, applied_placed, 1000.0 * off))


def main():
    magic_fit.register()
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        try:
            test()
        except Exception:
            FAILURES.append(test.__name__ + " raised")
            traceback.print_exc()
        finally:
            if bpy.context.object is not None and bpy.context.object.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
    print("RESULT:", "FAILED" if FAILURES else "OK", len(FAILURES), "failure(s)")
    sys.exit(1 if FAILURES else 0)


main()
