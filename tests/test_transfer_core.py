"""Headless tests for Weight Transfer (magic_fit/robust_transfer).

Ported from the standalone add-on's tests/test_blender.py. They need SciPy and robust-laplacian:
tools/vendor_wheels.py unpacks them into deps/, which this script puts on sys.path (or pass another
folder after --, such as the site-packages an installed extension's wheels went to). Run from the
repository root:
    blender -b --factory-startup --python tests/test_transfer_core.py [-- deps folder]
"""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = sys.argv[sys.argv.index('--') + 1] if '--' in sys.argv else os.path.join(ROOT, 'deps')
if os.path.isdir(DEPS):
    sys.path.insert(0, DEPS)
sys.path.insert(0, ROOT)

import bpy  # noqa: E402
import numpy as np  # noqa: E402

import magic_fit  # noqa: E402

# Registering must neither touch sys.path (extensions mustn't) nor load SciPy (the brushes shouldn't
# wait for it). Checked in AddonTests.
PATH_BEFORE_REGISTER = list(sys.path)
magic_fit.register()
PATH_AFTER_REGISTER = list(sys.path)
SCIPY_AFTER_REGISTER = 'scipy' in sys.modules

from magic_fit.robust_transfer import dependencies, operators, seams, transfer, util  # noqa: E402
from magic_fit.robust_transfer import weighttransfer as wt  # noqa: E402


def split_surface():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                  [1, 0, 0], [2, 0, 0], [1, 1, 0], [2, 1, 0]], dtype=float)
    f = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6]])
    w = np.tile([0.25, 0.75], (8, 1))
    matched = np.array([True] * 4 + [False] * 4)
    return v, f, w, matched


def grid(size, length=1.0):
    """A wavy triangulated grid along x, as vertices, faces and x coordinates."""
    xs, ys = np.meshgrid(np.linspace(0, length, size), np.linspace(0, 1, size), indexing='ij')
    x, y = xs.ravel(), ys.ravel()
    v = np.column_stack([x, y, 0.05 * np.sin(3 * x) * np.cos(2 * y)])
    index = np.arange(size * size).reshape(size, size)
    f = np.vstack([
        np.column_stack([index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel()]),
        np.column_stack([index[:-1, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()])])
    return v, f, x


def torn(v, x=0.1, gap=0.015):
    """Closest points for the vertices ``v`` of a sheet bridging a crease along x == ``x``: they switch from
    one wall to the other there, ``gap`` away on either side."""
    return v + np.where(v[:, :1] < x - 1e-9, -gap, gap) * np.array([1.0, 0.0, 0.0])


def bridged(v, distance, x=0.1, spacing=0.02):
    """Distances and closest points (torn) for the vertices ``v`` of a sheet ``distance`` off the body that
    bridges a crease between x == ``x`` - ``spacing`` and ``x``, floating 1.5 cm high on the first side."""
    return np.where(np.isclose(v[:, 0], x - spacing), 0.015, distance), torn(v, x)


def flat_grid(xs, ys, z=0.0):
    """A flat triangulated grid over the coordinates xs and ys, as vertices and faces."""
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    v = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])
    index = np.arange(X.size).reshape(X.shape)
    f = np.vstack([
        np.column_stack([index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel()]),
        np.column_stack([index[:-1, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()])])
    return v, f


class NumericalTests(unittest.TestCase):
    def test_rigid_pieces_join_parts_that_touch(self):
        parts, faces = [], []

        def add(v, f):
            faces.append(np.asarray(f) + sum(len(p) for p in parts))
            parts.append(np.asarray(v, dtype=float))

        xs, ys = np.linspace(0, 0.01, 3), np.linspace(0, 0.01, 3)
        add(*flat_grid(xs, ys))                                    # 0: a plate
        add(*flat_grid(xs + 0.01, ys))                             # 1: split from it along x = 0.01
        v, f = flat_grid(np.linspace(0.002, 0.008, 3), np.linspace(-0.004, 0.004, 3))
        add(v[:, [0, 2, 1]] + [0, 0.005, 0], f)                    # 2: a pin through it
        add(*flat_grid(xs + 0.02, ys, 0.0002))                     # 3: 0.2 mm over part 1's far edge
        add(*flat_grid(xs + 0.04, ys))                             # 4: 1 cm beyond part 3
        pieces = transfer.rigid_pieces(np.vstack(parts), np.vstack(faces))
        ends = np.cumsum([0] + [len(p) for p in parts])
        labels = [np.unique(pieces[a:b]) for a, b in zip(ends[:-1], ends[1:])]
        self.assertTrue(all(len(label) == 1 for label in labels))
        self.assertEqual(len({int(label[0]) for label in labels[:4]}), 1)
        self.assertNotEqual(int(labels[4][0]), int(labels[0][0]))

    def test_partial_distance_strength(self):
        distance = np.array([0, 0.5, 0.8, 0.85, 0.9, 0.95, 1, 2])
        np.testing.assert_allclose(transfer.distance_strength(distance ** 2, 1, 20),
                                   [1, 1, 1, 0.84375, 0.5, 0.15625, 0, 0], atol=1e-12)
        np.testing.assert_array_equal(transfer.distance_strength(distance ** 2, 1, 0),
                                      [1, 1, 1, 1, 1, 1, 1, 0])
        np.testing.assert_allclose(transfer.distance_strength(np.array([0, .25, 1, 4]), 1, 100),
                                   [1, .5, 0, 0])
        for falloff in [0, 20, 100]:
            np.testing.assert_array_equal(transfer.distance_strength(distance ** 2, 0, falloff),
                                          [1, 0, 0, 0, 0, 0, 0, 0])
        for radius, falloff in [(-1, 20), (np.nan, 20), (1, 101)]:
            with self.assertRaises(ValueError):
                transfer.distance_strength(distance ** 2, radius, falloff)

    def test_partial_solve_does_not_use_rejected_constraints(self):
        v, f, w, matched = split_surface()
        matched[1:4] = False
        w[1:4] = [1, 0]
        w[4:] = [0, 1]
        domain = wt.prepare_inpainting(v, f, w, matched, False)
        with self.assertRaises(wt.InpaintingError):
            wt.solve_inpainting(domain)
        result = wt.solve_inpainting(domain, skip_rejected=True)
        np.testing.assert_allclose(result[:4], np.tile([.25, .75], (4, 1)), atol=1e-6)
        np.testing.assert_array_equal(domain.rejected, [False] * 4 + [True] * 4)
        for mode in wt.INPAINT_MODES:
            empty = wt.prepare_inpainting(v, f, w, np.zeros(8, bool), mode)
            self.assertTrue(np.all(np.isfinite(wt.solve_inpainting(empty, skip_rejected=True))))

    def test_groups_without_weights_are_not_solved(self):
        v, f, x = grid(9)
        zero = np.zeros(len(v))
        w = np.column_stack([zero, 1 - x, zero, x, zero])
        matched = (x < 0.25) | (x > 0.75)
        with patch.object(wt, '_solve_constrained', wraps=wt._solve_constrained) as solve:
            result = wt.solve_inpainting(wt.prepare_inpainting(v, f, w, matched, 'SURFACE'))
        # The two groups with weights and the all-ones column.
        self.assertEqual(solve.call_args.args[4].shape[1], 3)
        np.testing.assert_array_equal(result[:, [0, 2, 4]], 0)
        alone = wt.solve_inpainting(wt.prepare_inpainting(v, f, w[:, [1, 3]], matched, 'SURFACE'))
        np.testing.assert_allclose(result[:, [1, 3]], alone, atol=1e-7)
        np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-5)

    def test_closest_surface_interpolates_weights_and_normals(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
        f = np.array([[0, 1, 2]])
        n = np.tile([0, 0, 2.0], (3, 1))
        match = wt.match_closest_surface(v, f, n, np.array([[0.2, 0.2, 0.1], [0.2, 0.2, -0.1]]), np.eye(3))
        np.testing.assert_allclose(match.distances, 0.1)
        np.testing.assert_allclose(match.weights, np.tile([0.6, 0.2, 0.2], (2, 1)), atol=1e-6)
        np.testing.assert_allclose(match.points, [[0.2, 0.2, 0]] * 2, atol=1e-6)
        np.testing.assert_allclose(match.normals, [[0, 0, 1]] * 2, atol=1e-6)

    def test_lift_moves_straight_out_with_the_least_change(self):
        # Three bones putting the vertex at different places; it has to move 2 mm along z.
        weights = np.array([0.6, 0.3, 0.1])
        places = np.array([[0.0, 0, 0], [0.01, 0, 0.02], [-0.01, 0, 0.02]])
        step = transfer.solve_lift(weights, places, np.array([0, 0, 0.002]))
        self.assertAlmostEqual(step.sum(), 0, places=9)
        np.testing.assert_allclose(places.T @ step, [0, 0, 0.002], atol=1e-9)
        self.assertTrue(np.all(weights + step >= -1e-12))
        # The other two in equal parts, so it doesn't slide sideways.
        self.assertAlmostEqual(step[1], step[2], places=9)
        # Out of what the bones can reach: none.
        self.assertIsNone(transfer.solve_lift(weights, places, np.array([0.002, 0.002, 0])))

    def test_balance_mirrors_the_weights_where_the_mesh_is_symmetric(self):
        # A strip across the middle, 1 mm off it, with a tab on one side only; bones a_l, a_r and c.
        strip, sf = flat_grid(np.linspace(-0.019, 0.021, 21), np.linspace(0, 0.02, 5))
        tab, tf = flat_grid(np.linspace(0.06, 0.08, 5), np.linspace(0, 0.02, 5))
        vertices = np.vstack([strip, tab])
        names = ['a_l', 'c', 'a_r']
        weights = np.zeros((len(vertices), 3))
        # Leaning to the left (+x) bone everywhere.
        weights[:] = [0.3, 0.6, 0.1]
        target = dict(vertices=vertices, triangles=np.vstack([sf, tf + len(strip)]), weights=weights.copy(),
                      mirror=np.eye(4))
        self.assertGreater(transfer.balance_sides(target, names), 0)
        balanced = target['weights']
        np.testing.assert_allclose(balanced.sum(axis=1), 1, atol=1e-9)
        # Where the strip has a mirror image, both sides alike.
        inside = np.flatnonzero(np.abs(vertices[:len(strip), 0]) < 0.017)
        np.testing.assert_allclose(balanced[inside][:, [0, 2]], 0.2, atol=1e-6)
        # The tab has nothing across from it and keeps its own.
        np.testing.assert_allclose(balanced[len(strip):], weights[len(strip):])
        # Not matched in the rest pose: nothing.
        del target['mirror']
        self.assertEqual(transfer.balance_sides(target, names), 0)

    def test_cloth_on_the_butt_splits_each_pair_like_its_skin(self):
        names = ['iv_shiri_l', 'j_kosi', 'iv_shiri_r', 'j_asi_a_l', 'j_asi_a_r', 'x_l', 'x_r']
        # Butt skin leaning left (+x): butt 0.3 / 0.1, thighs 0.2 / 0.1, no x. Hip skin with 0.05 of the butt.
        butt, hip = [0.3, 0.3, 0.1, 0.2, 0.1, 0, 0], [0.05, 0.8, 0, 0.15, 0, 0, 0]
        cloth = [0.2, 0.35, 0.2, 0.05, 0.05, 0.1, 0.05]
        # On the butt 5 mm, 15 mm and 20 mm off it, on the hip, and on the butt where Partial Reweight doesn't solve;
        # last, on the butt with the solve's overshoot below nothing in a pair.
        skin = np.array([butt, butt, butt, hip, butt, butt], dtype=np.float64)
        weights = np.tile(cloth, (6, 1))
        weights[5, :3] = [-0.01, 0.75, 0.01]
        reach = wt.SKIN_REACH
        target = dict(obj=SimpleNamespace(magic_fit_transfer=SimpleNamespace(rigid=False)), skin_weights=skin,
                      weights=weights.copy(), distances=np.array([0.5, 1.5, 2.0, 0.5, 0.5, 0.5]) * reach,
                      supported=np.array([True, True, True, True, False, True]))
        self.assertEqual(transfer.split_like_skin(target, names), 3)
        split = target['weights']
        lean = transfer.CLEFT_LEAN
        # Within SKIN_REACH, each pair moves CLEFT_LEAN of the way to the skin's split (0.75 / 0.25 of the butt pair,
        # 2/3 / 1/3 of the thighs' from 1/2 / 1/2), keeping its share.
        left = 0.5 + lean * 0.25
        np.testing.assert_allclose(split[0, [0, 2]], [0.4 * left, 0.4 * (1 - left)], atol=1e-9)
        left = 0.5 + lean * (2 / 3 - 0.5)
        np.testing.assert_allclose(split[0, [3, 4]], [0.1 * left, 0.1 * (1 - left)], atol=1e-9)
        # A pair the skin doesn't have keeps its split; unpaired bones stay.
        np.testing.assert_allclose(split[:, [1, 5, 6]], weights[:, [1, 5, 6]])
        # Halfway out to twice SKIN_REACH, half as far (smoothstep); at twice it, nothing.
        left = 0.5 + lean * 0.5 * 0.25
        np.testing.assert_allclose(split[1, [0, 2]], [0.4 * left, 0.4 * (1 - left)], atol=1e-9)
        np.testing.assert_allclose(split[2], weights[2])
        # Not on the butt (under CLEFT_FLOOR of its bones), or not solved: as it was.
        np.testing.assert_allclose(split[3:5], weights[3:5])
        # The overshoot goes, and what's left (all on the right) is split.
        np.testing.assert_allclose(split[5, [0, 2]], [0.01 * lean * 0.75, 0.01 * (1 - lean * 0.75)], atol=1e-9)
        np.testing.assert_allclose(split[:5].sum(axis=1), 1, atol=1e-9)
        # Rigid meshes, or bones without the butt's: nothing.
        target.update(weights=weights.copy())
        target['obj'].magic_fit_transfer.rigid = True
        self.assertEqual(transfer.split_like_skin(target, names), 0)
        target['obj'].magic_fit_transfer.rigid = False
        self.assertEqual(transfer.split_like_skin(target, ['a_l', 'j_kosi', 'a_r', 'b_l', 'b_r', 'x_l', 'x_r']), 0)
        np.testing.assert_allclose(target['weights'], weights)

    def test_parts_on_one_side_keep_only_its_bones(self):
        names = ['a_l', 'c', 'a_r', 'b_l', 'b_r']
        # Loose parts 4 mm apart across x, in a frame 0.1 off the world's: a band on the left (+x) crossing the middle
        # with one of its 16 columns, its mirror image, a strip across the middle, a part 2 to 12 cm out with a
        # quarter of it across, and half of a mirrored garment, its seam on the middle.
        grids = [flat_grid(xs, [0, 0.004], z) for xs, z in (
            (np.linspace(-0.002, 0.058, 16), 0), (np.linspace(-0.058, 0.002, 16), 0.01),
            (np.linspace(-0.03, 0.03, 16), 0.02), (np.linspace(-0.03, 0.12, 16), 0.03),
            (np.linspace(0, 0.06, 31), 0.04))]
        shift = np.array([0.1, 0, 0])
        vertices = np.vstack([v for v, _f in grids]) + shift
        offsets = np.cumsum([0] + [len(v) for v, _f in grids])
        triangles = np.vstack([f + offset for (_v, f), offset in zip(grids, offsets)])
        frame = np.eye(4)
        frame[:3, 3] = shift
        weights = np.tile([0.3, 0.2, 0.2, 0.2, 0.1], (len(vertices), 1))
        # The body: its _l bones on +x.
        body = dict(vertices=np.array([[0.05, 0, 0], [-0.05, 0, 0]]) + shift, triangles=np.zeros((0, 3), dtype=int),
                    weights=np.array([[1.0, 0, 0, 0, 0], [0, 0, 1.0, 0, 0]]))
        supported = np.ones(len(vertices), dtype=bool)
        supported[5] = False
        settings = SimpleNamespace(virtual_merge=False, virtual_merge_distance=0.0)
        target = dict(vertices=vertices, triangles=triangles, weights=weights.copy(), mirror=frame, source=body,
                      supported=supported)
        # Each band's 4 columns across the middle or within SIDE_NEAR of it and the 2 fading out by twice it, but for
        # Partial Reweight's unsolved vertex.
        self.assertEqual(transfer.keep_sides(target, names, settings), 23)
        kept = target['weights']
        x = vertices[:, 0] - shift[0]
        share = wt._smoothstep((2 * transfer.SIDE_NEAR - np.where(np.arange(len(x)) < 32, x, -x))
                               / transfer.SIDE_NEAR)
        for row in range(64):
            # The other side's bones move onto their twins on the band's side, as far as share says; farther out,
            # and where the transfer doesn't solve, it keeps them.
            other, own = ([2, 4], [0, 3]) if row < 32 else ([0, 3], [2, 4])
            expected = weights[row].copy()
            if row != 5:
                expected[own] += share[row] * weights[row, other]
                expected[other] *= 1 - share[row]
            np.testing.assert_allclose(kept[row], expected, atol=1e-9)
        np.testing.assert_allclose(kept[0], [0.5, 0.2, 0, 0.3, 0], atol=1e-9)
        np.testing.assert_allclose(kept[31], weights[31])
        # The strip across the middle, the part too much across and the half garment: as they were.
        np.testing.assert_allclose(kept[64:], weights[64:])
        # An armature scaled 10 times: the same parts, SIDE_OFF in world units.
        target.update(weights=weights.copy(), mirror=frame @ np.diag([10.0, 10.0, 10.0, 1.0]))
        self.assertEqual(transfer.keep_sides(target, names, settings), 23)
        target['mirror'] = frame
        # The body's _l bones on -x: the left band keeps the _r ones.
        body['weights'] = body['weights'][::-1]
        target.update(weights=weights.copy())
        self.assertEqual(transfer.keep_sides(target, names, settings), 23)
        np.testing.assert_allclose(target['weights'][0], [0, 0.2, 0.5, 0, 0.3], atol=1e-9)
        # Not matched in the rest pose, or no paired bones: nothing.
        target.update(weights=weights.copy())
        self.assertEqual(transfer.keep_sides(dict(target, mirror=None), names, settings), 0)
        self.assertEqual(transfer.keep_sides(target, ['a', 'c', 'd', 'b_l', 'e'], settings), 0)
        np.testing.assert_allclose(target['weights'], weights)

    def test_lift_takes_a_buried_bridge_out_of_the_skin(self):
        # Skin at z == 0 with 0.2 of bone b, which the template moves 20 mm up (the skin 4 mm), as it does c_r but not
        # c_l. Vertices with 0.05 of b 2.5 mm over the skin, 2 cm over it and 0.1 mm over it; with 0.15 of it 2 mm
        # under it; with 0.0005 of it 1 mm over it; with 0.05 of c_l (no b) 1 mm over it.
        skin, faces = flat_grid(np.linspace(-0.02, 0.02, 5), np.linspace(-0.02, 0.02, 5))
        up = np.eye(4)
        up[2, 3] = 0.02
        vertices = np.array([[0.001, 0.001, 0.0025], [0.001, 0.001, 0.02], [0.006, 0.001, 0.0001],
                             [-0.006, 0.001, -0.002], [0.0, -0.006, 0.001], [-0.006, -0.006, 0.001]])
        weights = np.array([[0.95, 0.05, 0, 0]] * 3 + [[0.85, 0.15, 0, 0], [0.9995, 0.0005, 0, 0],
                                                       [0.95, 0, 0.05, 0]])
        target = dict(vertices=vertices, weights=weights.copy(), distances=np.abs(vertices[:, 2]),
                      spans=np.ones(len(vertices)), cplus=np.array([np.eye(4), up, np.eye(4), up]),
                      source=dict(vertices=skin, triangles=faces,
                                  weights=np.tile([0.8, 0.2, 0, 0], (len(skin), 1))))
        self.assertEqual(transfer.lift_buried(target), 3)
        lifted = target['weights']
        np.testing.assert_allclose(lifted.sum(axis=1), 1, atol=1e-9)
        # 2.5 mm + 20 mm * w_b clears the skin's 4 mm by LIFT_MARGIN, with no more of b than that needs.
        np.testing.assert_allclose(0.0025 + 0.02 * lifted[0, 1], 0.004 + transfer.LIFT_MARGIN, atol=1e-9)
        # Clear of the skin: as it was. Too deep: no more than LIFT_MAX moves.
        np.testing.assert_allclose(lifted[1], weights[1])
        np.testing.assert_allclose(lifted[2], [0.95 - transfer.LIFT_MAX, 0.05 + transfer.LIFT_MAX, 0, 0], atol=1e-9)
        # Under the skin at rest: only as far out as it was (2 mm under it, as deep as the template's skin moves).
        np.testing.assert_allclose(-0.002 + 0.02 * lifted[3, 1], 0.004 - 0.002, atol=1e-9)
        # A bone it has less than LIFT_FLOOR of doesn't lift it, however far it would move it.
        np.testing.assert_allclose(lifted[4], weights[4])
        # Nor does the other-side twin of a bone it has (c_r for c_l).
        np.testing.assert_allclose(lifted[5], weights[5])
        # Without a template (or the body it was matched against), nothing.
        del target['cplus']
        self.assertEqual(transfer.lift_buried(target), 0)

    def test_the_middle_of_a_crease_takes_both_walls(self):
        # Two walls 14 mm apart facing each other across x == 0, the one at -x weighted to the first bone.
        wall, wf = flat_grid(np.linspace(-0.05, 0.05, 11), np.linspace(-0.05, 0.05, 11))
        left = wall[:, [2, 0, 1]] + [-0.007, 0, 0]
        source = np.vstack([left, left * [-1, 1, 1]])
        faces = np.vstack([wf, wf[:, ::-1] + len(wall)])
        weights = np.repeat(np.eye(2), len(wall), axis=0)
        normals = np.repeat([[1.0, 0, 0], [-1.0, 0, 0]], len(wall), axis=0)
        bvh = wt.build_surface_bvh(source, faces)
        xs = np.array([0.0, 0.0008, -0.0025, -0.004, -0.0065, -0.0095])
        targets = np.column_stack([xs, np.zeros(len(xs)), np.zeros(len(xs))])
        match = wt.match_closest_surface(source, faces, normals, targets, weights, bvh)
        blended, share = wt.between_walls(targets, match.points, match.distances, match.normals, match.weights,
                                          source, faces, weights, bvh)
        # In the middle, and a little off it (the other wall less than WALL_EVEN times as far), both alike.
        np.testing.assert_allclose(blended[:2], 0.5, atol=1e-6)
        # Farther off, more of the closer wall; next to it (the other one over WALL_ACROSS times as far)
        # only that one, and behind it, where nothing faces it across, too.
        self.assertTrue(0.5 < blended[2, 0] < 1)
        np.testing.assert_allclose(blended[3:], match.weights[3:], atol=1e-6)
        np.testing.assert_allclose(blended[3:, 0], 1, atol=1e-6)
        np.testing.assert_allclose(share, [0.5, 0.5, share[2], 0, 0, 0], atol=1e-6)
        # Out of reach, untouched.
        far, _share = wt.between_walls(targets, match.points, match.distances, match.normals, match.weights,
                                       source, faces, weights, bvh, reach=0.001)
        np.testing.assert_allclose(far[:2], match.weights[:2])

    def test_parts_face_the_body_as_a_whole(self):
        v, f = flat_grid(np.linspace(0, 0.1, 6), np.linspace(0, 0.1, 6), 0.001)
        near = np.full(len(v), 0.001)
        np.testing.assert_array_equal(wt.part_facing(v, f, np.ones(len(v)), near), 1)
        np.testing.assert_array_equal(wt.part_facing(v, f, -np.ones(len(v)), near), -1)
        # Half one way and half the other (a closed solid strap), or out of reach: neither way.
        halves = np.where(v[:, 0] < 0.05, 1.0, -1.0)
        np.testing.assert_array_equal(wt.part_facing(v, f, halves, near), 0)
        np.testing.assert_array_equal(wt.part_facing(v, f, np.ones(len(v)), near + 1), 0)
        # Each loose part votes for itself.
        both = np.vstack([v, v + [0.2, 0, 0]])
        facing = wt.part_facing(both, np.vstack([f, f + len(v)]), np.r_[np.ones(len(v)), -np.ones(len(v))],
                                np.r_[near, near])
        np.testing.assert_array_equal(facing, np.r_[np.ones(len(v)), -np.ones(len(v))])
        # Turned the way its part faces, a vertex whose match faces the part's outside (skin pressing on it
        # from above) gets a negative cosine, also with the part built inside out. Undefined stays NaN.
        up = np.tile([0.0, 0.0, 1.0], (len(v), 1))
        pressed = up.copy()
        pressed[0] = -pressed[0]
        for sign in (1, -1):
            normals = sign * up
            normals[1] = 0
            cosines = wt.facing_cosines(v, f, normals, pressed, near)
            self.assertAlmostEqual(cosines[0], -1)
            self.assertTrue(np.isnan(cosines[1]))
            np.testing.assert_allclose(cosines[2:], 1)
        # A part facing neither way still compares either way round.
        np.testing.assert_allclose(wt.facing_cosines(v, f, up * halves[:, None], up, near), 1)

    def test_trust_follows_the_gap(self):
        v, f = flat_grid(np.linspace(0, 0.2, 11), np.linspace(0, 0.2, 11))
        index = int(np.argmin(np.linalg.norm(v - [0.1, 0.1, 0], axis=1)))
        ones = np.ones(len(v))

        def trust(gap, bridge=False, **options):
            distances, points = bridged(v, gap) if bridge else (np.full(len(v), gap), None)
            return wt.bridge_confidence(v, f, distances, ones, points, **options)[index]
        # Away from creases, the mesh is trusted like skin it touches up to SKIN_REACH, then less and less
        # down to the floor.
        touching = trust(0)
        self.assertGreater(touching, 0.99)
        self.assertLess(touching, 1)
        self.assertAlmostEqual(trust(wt.SKIN_REACH), touching)
        far = [trust(gap) for gap in (0.015, 0.02, 0.025)]
        self.assertTrue(np.all(np.diff(far) < 0) and far[0] < touching)
        self.assertAlmostEqual(trust(0.05), wt.BRIDGE_FLOOR)
        # Near where it bridges a crease, only touching counts like that (up to SKIN_TOUCH, fading out by the
        # height a tear needs): trust falls with the gap from there, twice as fast.
        bridge = [trust(gap, True) for gap in (0, 0.002, 0.004, 0.01, 0.03)]
        self.assertAlmostEqual(bridge[0], bridge[1])
        self.assertTrue(np.all(np.diff(bridge[1:]) < 0))
        self.assertGreater(bridge[0], 0.9)
        self.assertLess(bridge[0], touching)
        self.assertAlmostEqual(bridge[-1], wt.BRIDGE_FLOOR)
        # The solver pulls with area * t / (1 - t) / L^4 = area / (softness * d)^4, whatever L is.
        for length in (0.0125, 0.05):
            t = trust(0.004, True, soft_length=length)
            np.testing.assert_allclose(t / (1 - t) / length ** 4, 1 / (wt.BRIDGE_SOFTNESS * 0.004) ** 4, rtol=1e-6)
            t = trust(0.025, soft_length=length)
            np.testing.assert_allclose(t / (1 - t) / length ** 4, 1 / (wt.SKIN_SOFTNESS * 0.025) ** 4, rtol=1e-6)
        # Max Distance cuts it off.
        np.testing.assert_array_equal(wt.bridge_confidence(v, f, np.full(len(v), 0.004), ones, max_distance=0.003),
                                      wt.BRIDGE_FLOOR)
        with self.assertRaises(ValueError):
            wt.bridge_confidence(v, f, np.zeros(len(v)), ones, soft_length=0.0)

    def test_bridge_trust_ignores_skin_facing_the_outside(self):
        v, f = flat_grid(np.linspace(0, 0.2, 11), np.linspace(0, 0.2, 11))
        index = int(np.argmin(np.linalg.norm(v - [0.1, 0.1, 0], axis=1)))
        for distances, points in ((np.zeros(len(v)), None), bridged(v, 0.0)):
            cosines = np.ones(len(v))
            cosines[index] = -1
            trust = wt.bridge_confidence(v, f, distances, cosines, points)
            self.assertAlmostEqual(trust[index], wt.BRIDGE_FLOOR)
            self.assertGreater(trust[index + 1], 0.9)

    def test_trust_fades_with_the_normals_where_the_mesh_bridges(self):
        v, f = flat_grid(np.linspace(0, 0.2, 11), np.linspace(0, 0.2, 11))
        index = int(np.argmin(np.linalg.norm(v - [0.1, 0.1, 0], axis=1)))
        # Floating above the crease, beyond what touches the skin.
        distances, points = bridged(v, 2 * wt.SKIN_TOUCH)
        trust, skin = {}, {}
        for angle in (0, 5, 11, 18, 25, 40, 180):
            cosines = np.full(len(v), np.abs(np.cos(np.radians(angle))))
            trust[angle] = wt.bridge_confidence(v, f, distances, cosines, points)[index]
            skin[angle] = wt.bridge_confidence(v, f, np.zeros(len(v)), cosines)[index]
        self.assertAlmostEqual(trust[0], trust[5])
        self.assertAlmostEqual(trust[0], trust[11])
        self.assertAlmostEqual(trust[0], trust[180])
        self.assertTrue(trust[11] > trust[18] > trust[25])
        self.assertAlmostEqual(trust[25], wt.BRIDGE_FLOOR)
        self.assertAlmostEqual(trust[40], wt.BRIDGE_FLOOR)
        # Away from creases, the normals don't matter on the skin: clothing rarely follows its curves.
        self.assertTrue(np.allclose(list(skin.values()), skin[0]))
        # Undefined normals count as disagreeing.
        undefined = wt.bridge_confidence(v, f, distances, np.full(len(v), np.nan), points)
        np.testing.assert_allclose(undefined[index], wt.BRIDGE_FLOOR)

        # Touching the skin (within SKIN_TOUCH), it lies on it even where it bridges, its normals up to
        # SKIN_TOUCH_FULL_ANGLE off. Meeting the skin edge-on, like a strip wedged in a crease meets its walls,
        # it doesn't. Floating up to twice that, the trust fades out.
        def at(gap, angle):
            gaps, torn = bridged(v, gap)
            return wt.bridge_confidence(v, f, gaps, np.full(len(v), np.cos(np.radians(angle))), torn)[index]
        self.assertGreater(at(0.0, 0), 0.9)
        for angle in (25, 40, wt.SKIN_TOUCH_FULL_ANGLE):
            self.assertAlmostEqual(at(wt.SKIN_TOUCH, angle), at(0.0, 0))
        self.assertTrue(at(0.0, wt.SKIN_TOUCH_FULL_ANGLE) > at(0.0, 60) > wt.BRIDGE_FLOOR)
        for angle in (wt.SKIN_TOUCH_ZERO_ANGLE, 85):
            self.assertAlmostEqual(at(0.0, angle), wt.BRIDGE_FLOOR)
        fading = [at(gap, 40) for gap in (wt.SKIN_TOUCH, 1.5 * wt.SKIN_TOUCH, 2 * wt.SKIN_TOUCH)]
        self.assertTrue(fading[0] > fading[1] > fading[2])
        self.assertAlmostEqual(fading[2], wt.BRIDGE_FLOOR)

    def test_crease_bridges_find_where_the_mesh_spans_a_crease(self):
        # A V-shaped groove, and a sheet 1 mm above its walls that bridges it flat where they're lower than
        # 2 cm, floating 1.5 cm above them in the middle.
        gx, gy = np.meshgrid(np.linspace(-0.1, 0.1, 41), np.linspace(-0.05, 0.05, 11), indexing='ij')
        index = np.arange(gx.size).reshape(gx.shape)
        gf = np.vstack([np.column_stack([index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel()]),
                        np.column_stack([index[:-1, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()])])
        sheet, sf = flat_grid(np.linspace(-0.08, 0.08, 33), np.linspace(-0.03, 0.03, 7))
        x = sheet[:, 0]
        merge = wt.find_vertex_merge_map(sheet, wt.BRIDGE_WELD)
        ones = np.ones(len(sheet))

        def zone(sign, height, offset=0.0):
            body = np.column_stack([gx.ravel(), gy.ravel(), sign * np.abs(gx.ravel())])
            normals = np.column_stack([-sign * np.sign(gx.ravel()) * 0.7, np.zeros(gx.size), np.full(gx.size, 0.7)])
            points = sheet.copy()
            points[:, 2] = height + offset
            match = wt.match_closest_surface(body, gf, normals, points, np.ones((len(body), 1)))
            return match, wt.crease_bridges(points, sf, match.points, match.distances, ones, merge)
        match, bridging = zone(1, np.maximum(np.abs(x), 0.02) + 0.001)
        # Its closest points switch walls in the middle: it bridges the groove there, BRIDGE_ZONE around.
        self.assertTrue(np.all(bridging[np.abs(x) < wt.BRIDGE_ZONE] > 0.99))
        np.testing.assert_array_equal(bridging[np.abs(x) > 2 * wt.BRIDGE_ZONE + 0.005], 0)
        # Skin touching it from outside doesn't count.
        np.testing.assert_array_equal(wt.crease_bridges(sheet, sf, match.points, match.distances, -ones, merge), 0)
        # A sheet following the groove 3 mm off its walls lies on the skin: no bridge.
        np.testing.assert_array_equal(zone(1, np.abs(x) + 0.004)[1], 0)
        # Over a ridge its closest points move less than it does: nothing bridges.
        np.testing.assert_array_equal(zone(-1, np.maximum(np.abs(x), 0.02) + 0.001, 0.05)[1], 0)

    def test_trust_over_fingers_ignores_the_normals_even_where_the_mesh_bridges(self):
        v, f = flat_grid(np.linspace(0, 0.2, 11), np.linspace(0, 0.2, 11))
        index = int(np.argmin(np.linalg.norm(v - [0.1, 0.1, 0], axis=1)))
        distances, points = bridged(v, 0.0)
        touching = wt.bridge_confidence(v, f, distances, np.ones(len(v)), points)[index]

        gap = 0.008

        def trust(distance, angle, share):
            distances, points = bridged(v, distance)
            return wt.bridge_confidence(v, f, distances, np.full(len(v), np.cos(np.radians(angle))), points,
                                        digits=np.full(len(v), share))[index]
        # 8 mm off (beyond what touches the skin) with the normals 40 degrees apart, like a glove's plate at the
        # webbing: off the fingers it lets go...
        self.assertAlmostEqual(trust(gap, 40, 0.0), wt.BRIDGE_FLOOR)
        # ...over a finger it's trusted like skin it touches.
        self.assertAlmostEqual(trust(gap, 40, 1.0), touching)
        self.assertAlmostEqual(trust(gap, 40, 0.5), wt.BRIDGE_FLOOR)
        self.assertTrue(wt.BRIDGE_FLOOR < trust(gap, 40, 0.7) < touching)
        # Not where the finger touches it from outside, nor farther than twice SKIN_REACH.
        self.assertAlmostEqual(trust(gap, 120, 1.0), wt.BRIDGE_FLOOR)
        self.assertAlmostEqual(trust(2 * wt.SKIN_REACH, 40, 1.0), wt.BRIDGE_FLOOR)
        self.assertTrue(wt.DIGIT_BONE.match('j_hito_a_l') and wt.DIGIT_BONE.match('iv_ko_c_r')
                        and wt.DIGIT_BONE.match('iv_asi_oya_b_l'))
        self.assertFalse(wt.DIGIT_BONE.match('j_kosi') or wt.DIGIT_BONE.match('j_te_l')
                         or wt.DIGIT_BONE.match('j_asi_a_l'))
        np.testing.assert_allclose(wt.digit_share([[1, 3], [0, 0], [2, 0]], [False, True]), [0.75, 0, 0])

    def test_bridge_trust_is_shared_by_coincident_vertices(self):
        # Two loose parts meeting at a split seam where the mesh bridges, with different normals on either
        # side.
        left, lf = flat_grid(np.linspace(-0.1, 0, 6), np.linspace(0, 0.1, 6))
        right, rf = flat_grid(np.linspace(0, 0.1, 6), np.linspace(0, 0.1, 6))
        v = np.vstack([left, right])
        f = np.vstack([lf, rf + len(left)])
        cosines = np.r_[np.ones(len(left)), np.full(len(right), np.cos(np.radians(20)))]
        distances, points = bridged(v, 0.003, 0.0)
        trust = wt.bridge_confidence(v, f, distances, cosines, points)
        seam_left = np.flatnonzero(np.isclose(left[:, 0], 0))
        seam_right = len(left) + np.flatnonzero(np.isclose(right[:, 0], 0))
        self.assertFalse(np.allclose(cosines[seam_left], cosines[seam_right]))
        np.testing.assert_allclose(trust[seam_left], trust[seam_right])

    def test_free_borders_keep_more_trust_but_seams_dont_count(self):
        left, lf = flat_grid(np.linspace(-0.1, 0, 11), np.linspace(0, 0.1, 11))
        right, rf = flat_grid(np.linspace(0, 0.1, 11), np.linspace(0, 0.1, 11))
        v = np.vstack([left, right])
        f = np.vstack([lf, rf + len(left)])
        merge = wt.find_vertex_merge_map(v, wt.BRIDGE_WELD)
        border = wt.free_border_distance(v, f, merge)
        # The seam at x == 0 isn't a border: its middle lies about 5 cm from the nearest real one.
        seam = np.isclose(v[:, 0], 0) & np.isclose(v[:, 1], 0.05)
        self.assertTrue(np.all((border[seam] > 0.049) & (border[seam] < 0.052)))
        np.testing.assert_allclose(border[np.isclose(v[:, 0], -0.1)], 0)
        np.testing.assert_array_equal(wt.free_border_distance(v, np.zeros((0, 3), int), merge), np.inf)
        # 2.5 cm off the body, a vertex on a hem keeps more trust than one 5 cm inside.
        trust = wt.bridge_confidence(v, f, np.full(len(v), 0.025), np.ones(len(v)))
        hem = np.flatnonzero(np.isclose(v[:, 0], -0.1) & np.isclose(v[:, 1], 0.05))[0]
        inside = np.flatnonzero(seam)[0]
        self.assertGreater(trust[hem], 2 * trust[inside])

    def test_groups_are_limited_without_jumps(self):
        rows = np.array([[.3, .2, .15, .1, .08, .07, .05, .03, .015, .005],
                         [.3, .2, .15, .1, .08, .07, .05, .016, .024, .01],
                         [.3, .2, .15, .1, .08, .07, .05, .024, .016, .01]])
        limited = wt.limit_groups_smoothly(rows, 8)
        self.assertTrue(np.all(np.count_nonzero(limited, axis=1) <= 8))
        np.testing.assert_allclose(limited.sum(axis=1), rows.sum(axis=1))
        # Rows 1 and 2 swap their 8th and 9th groups: both fade out near the swap, so the rows stay close.
        self.assertLess(np.abs(limited[1] - limited[2]).max(), 0.015)
        # A tie between the groups around the cut keeps the largest ones instead of emptying the vertex.
        for row, limit in (([0.5, 0.5], 1), ([0.5005, 0.4995], 1), ([0.2] * 5, 4),
                           ([0.3, 0.2995, 0.2991, 0.1014], 2)):
            out = wt.limit_groups_smoothly(np.array([row]), limit)
            self.assertAlmostEqual(out.sum(), sum(row))
            self.assertLessEqual(np.count_nonzero(out), limit)
            self.assertGreater(np.count_nonzero(out), 0)
        # Weights under half an 8-bit step go, and totals are kept.
        tiny = wt.limit_groups_smoothly(np.array([[0.999, 0.001], [0.5, 0.5]]), 8)
        np.testing.assert_allclose(tiny, [[1, 0], [0.5, 0.5]])
        np.testing.assert_allclose(wt.limit_groups_smoothly(np.zeros((2, 3)), 2), 0)

    def test_folded_rims_are_free_borders_but_seams_are_not(self):
        # A panel whose back-face layer folds over at the hem (y == 0): both layers end there.
        front, ff = flat_grid(np.linspace(0, 0.1, 6), np.linspace(0, 0.1, 6))
        back = front.copy()
        back[:, 2] = -0.002 * (back[:, 1] / 0.1)
        v = np.vstack([front, back])
        f = np.vstack([ff, ff[:, ::-1] + len(front)])
        merge = wt.find_vertex_merge_map(v, wt.BRIDGE_WELD)
        rim = np.flatnonzero(np.isclose(v[:, 1], 0))
        self.assertTrue(np.isin(rim, wt.fold_aware_free_borders(v, f, merge)).all())
        # The simple rule sees the two layers' rims as a seam.
        self.assertFalse(np.isin(rim, wt.free_border_vertices(v, f, merge)).any())
        # Two panels continuing each other across a split seam (x == 0.1) don't end there.
        right, rf = flat_grid(np.linspace(0.1, 0.2, 6), np.linspace(0, 0.1, 6))
        v = np.vstack([front, right])
        f = np.vstack([ff, rf + len(front)])
        merge = wt.find_vertex_merge_map(v, wt.BRIDGE_WELD)
        seam = np.flatnonzero(np.isclose(v[:, 0], 0.1) & (v[:, 1] > 0.01) & (v[:, 1] < 0.09))
        self.assertFalse(np.isin(seam, wt.fold_aware_free_borders(v, f, merge)).any())
        self.assertFalse(np.isin(seam, wt.free_border_vertices(v, f, merge)).any())

        def rim_is_border(degrees, facing):
            # Two layers meeting at y == 0, the lower one opening the given angle downwards. Back to back,
            # the upper faces up and the lower down; facing each other, the other way round.
            lower = front.copy()
            lower[:, 2] = -np.tan(np.radians(degrees)) * lower[:, 1]
            upper_faces, lower_faces = (ff[:, ::-1], ff) if facing else (ff, ff[:, ::-1])
            v = np.vstack([front, lower])
            f = np.vstack([upper_faces, lower_faces + len(front)])
            merge = wt.find_vertex_merge_map(v, wt.BRIDGE_WELD)
            # Without the corners, which end the open sides too.
            rim = np.flatnonzero(np.isclose(v[:, 1], 0) & (v[:, 0] > 0.01) & (v[:, 0] < 0.09))
            return np.isin(rim, wt.fold_aware_free_borders(v, f, merge))

        # Layers 25° apart are a fold back to back, but facing each other they're two surfaces pinched
        # together (like thighs that touch below a crotch seam) and go on. A 50° wedge isn't a fold either.
        self.assertTrue(rim_is_border(25, facing=False).all())
        self.assertFalse(rim_is_border(25, facing=True).any())
        self.assertFalse(rim_is_border(50, facing=False).any())

    def test_forward_kinematics_turns_children_but_scales_only_the_bone(self):
        rest = np.tile(np.eye(4), (2, 1, 1))
        rest[1, :3, 3] = (0, 0, -0.4)
        quarter = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
        deform = wt.forward_kinematics(rest, [-1, 0], {0: quarter}, {0: (2, 2, 2)})
        knee = deform[1] @ [0, 0, -0.4, 1]
        np.testing.assert_allclose(knee[:3], quarter @ [0, 0, -0.4], atol=1e-12)
        np.testing.assert_allclose(deform[0][:3, :3], quarter * 2, atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(deform[1][:3, :3]), 1, atol=1e-12)

    def test_strides_need_both_thighs(self):
        names = ['j_kosi', 'j_asi_a_l', 'j_asi_a_r', 'j_asi_b_l']
        rest = np.tile(np.eye(4), (4, 1, 1))
        rest[1, :3, 3], rest[2, :3, 3], rest[3, :3, 3] = (0.1, 0, 0.9), (-0.1, 0, 0.9), (0.1, 0, 0.5)
        poses = wt.stride_poses(names, rest, [-1, 0, 0, 1], (0, -1, 0))
        self.assertEqual(len(poses), 4)
        # The first stride swings the left leg forward (towards -Y): its knee moves forward, the right one back.
        knee = poses[0][3] @ [0.1, 0, 0.5, 1]
        self.assertLess(knee[1], -0.1)
        self.assertEqual(wt.stride_poses(names[:2], rest[:2], [-1, 0], (0, -1, 0)), [])
        # Turned as a whole (a posed body), the strides turn with it.
        turn = np.eye(4)
        turn[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        turned = wt.stride_poses(names, turn @ rest, [-1, 0, 0, 1], turn[:3, :3] @ [0, -1, 0])
        for pose, turned_pose in zip(poses, turned):
            np.testing.assert_allclose(turned_pose, turn @ pose @ np.linalg.inv(turn), atol=1e-12)
        # The thighs get thicker across the leg (towards the knee), not longer.
        scaled = poses[2][1] @ [0.1, 0, 0.5, 1]
        np.testing.assert_allclose(np.linalg.norm(scaled[:3] - [0.1, 0, 0.9]), 0.4, atol=1e-9)

    def test_reweighted_domain_solves_like_a_new_one(self):
        v, f, w, matched = split_surface()
        confidence = np.where(matched, 1.0, 0.3)
        domain = wt.prepare_inpainting(v, f, w, matched, 'COMBINED', 0.0, confidence, 0.5)
        other = np.tile([0.4, 0.6], (len(v), 1))
        fresh = wt.prepare_inpainting(v, f, other, matched, 'COMBINED', 0.0, confidence * 0.5, 0.5)
        again = wt.reweight_domain(domain, v, f, other, matched, confidence * 0.5)
        np.testing.assert_allclose(wt.solve_inpainting(again), wt.solve_inpainting(fresh), atol=1e-6)

    def test_hem_follow_pulls_a_hem_that_would_let_the_leg_through(self):
        # A thigh's front as a flat patch (bone 0 of two) and a hem 5 mm in front of it whose solved
        # weights stay with the hip (bone 1): swinging the thigh forward would push it through.
        body, bf = flat_grid(np.linspace(-0.05, 0.05, 11), np.linspace(-0.1, 0.1, 21))
        hem, hf = flat_grid(np.linspace(-0.04, 0.04, 9), np.linspace(-0.06, 0.02, 9), z=0.005)
        tree = wt.build_surface_bvh(body, bf)
        points = hem.copy()
        points[:, 2] = 0
        point_normals = np.tile([0.0, 0.0, 1.0], (len(hem), 1))
        normals = point_normals.copy()
        closest = np.tile([1.0, 0.0], (len(hem), 1))
        solved = np.tile([0.0, 1.0], (len(hem), 1))
        swing = np.tile(np.eye(4), (2, 1, 1))
        swing[0, 2, 3] = 0.02  # the thigh moves 2 cm out, the hip stays
        merge = wt.find_vertex_merge_map(hem, wt.BRIDGE_WELD)
        distances = np.full(len(hem), 0.005)
        pull = wt.hem_follow(hem, hf, merge, normals, points, point_normals, distances, closest, solved,
                             np.ones(len(hem)), [swing], tree)
        near = np.isclose(hem[:, 1], -0.06) & (np.abs(hem[:, 0]) < 0.02)
        # 4 cm from every border: halfway into the hem band.
        middle = np.isclose(hem[:, 0], 0) & np.isclose(hem[:, 1], -0.02)
        self.assertTrue(np.all(pull[near] > 0.5))
        self.assertTrue(np.all(pull <= 1))
        # Hems already following the leg, off the legs, or without strides stay as they are.
        np.testing.assert_array_equal(wt.hem_follow(hem, hf, merge, normals, points, point_normals, distances,
                                                    closest, closest, np.ones(len(hem)), [swing], tree), 0)
        np.testing.assert_array_equal(wt.hem_follow(hem, hf, merge, normals, points, point_normals, distances,
                                                    closest, solved, np.zeros(len(hem)), [swing], tree), 0)
        np.testing.assert_array_equal(wt.hem_follow(hem, hf, merge, normals, points, point_normals, distances,
                                                    closest, solved, np.ones(len(hem)), [], tree), 0)
        trust = wt.hem_follow_trust(np.full(len(hem), 0.01), pull)
        self.assertTrue(np.all(trust[near] > 0.9))
        self.assertTrue(np.all(trust <= wt.HEM_TRUST))
        self.assertLess(pull[middle].max(), pull[near].min())
        self.assertGreater(pull[middle].min(), 0.2)

    def test_customize_plus_follow_pulls_where_the_skin_would_pass_through(self):
        # A thigh's skin (bone 0) touching a thong's edge 0.5 mm away from outside: the edge lies below it,
        # with solved weights on the hip (bone 1). Customize+ thickens the thigh by 4 mm towards the edge.
        edge = np.array([[x, 0.0, -0.0005] for x in np.linspace(-0.02, 0.02, 5)])
        points = edge.copy()
        points[:, 2] = 0
        point_normals = np.tile([0.0, 0.0, 1.0], (len(edge), 1))
        closest = np.tile([1.0, 0.0], (len(edge), 1))
        solved = np.tile([0.0, 1.0], (len(edge), 1))
        template = np.tile(np.eye(4), (2, 1, 1))
        template[0, 2, 3] = -0.004
        pull = wt.follow_needed(edge, points, point_normals, closest, solved, [template])
        np.testing.assert_allclose(pull, 1)
        # Already following the thigh, or with the thigh moving away, nothing needs to change.
        np.testing.assert_array_equal(wt.follow_needed(edge, points, point_normals, closest, closest, [template]), 0)
        template[0, 2, 3] = 0.004
        np.testing.assert_array_equal(wt.follow_needed(edge, points, point_normals, closest, solved, [template]), 0)
        trust = wt.hem_follow_trust(np.full(len(edge), 0.01), pull, wt.CPLUS_TRUST)
        np.testing.assert_allclose(trust, 1)

    def test_template_and_sitting_poses(self):
        names = ['j_kosi', 'j_asi_a_l', 'j_asi_a_r', 'j_asi_b_l']
        rest = np.tile(np.eye(4), (4, 1, 1))
        rest[1, :3, 3], rest[2, :3, 3], rest[3, :3, 3] = (0.1, 0, 0.9), (-0.1, 0, 0.9), (0.1, 0, 0.5)
        parents = [-1, 0, 0, 1]
        # The template: thighs thicker across the leg, not longer, standing still.
        template = wt.template_pose(names, rest, parents)
        np.testing.assert_allclose((template[1] @ [0.1, 0, 0.5, 1])[:3], [0.1, 0, 0.5], atol=1e-12)
        np.testing.assert_allclose((template[1] @ [0.2, 0, 0.9, 1])[:3], [0.1 + 0.1 * wt.HEM_THIGH_SCALE, 0, 0.9],
                                   atol=1e-12)
        np.testing.assert_allclose(template[0], np.eye(4), atol=1e-12)
        self.assertIsNone(wt.template_pose(names[:2], rest[:2], parents[:2]))
        # Sitting: the left hip, the right one and both flexed HEM_FLEX degrees forward (towards -Y).
        poses = wt.flex_poses(names, rest, parents, (0, -1, 0))
        self.assertEqual(len(poses), 3)
        knee = poses[0][3] @ [0.1, 0, 0.5, 1]
        angle = np.radians(wt.HEM_FLEX)
        np.testing.assert_allclose(knee[:3], [0.1, -0.4 * np.sin(angle), 0.9 - 0.4 * np.cos(angle)], atol=1e-12)
        np.testing.assert_allclose(poses[0][2], np.eye(4), atol=1e-12)
        self.assertFalse(np.allclose(poses[1][2], np.eye(4)))
        np.testing.assert_allclose(poses[2][1], poses[0][1], atol=1e-12)
        np.testing.assert_allclose(poses[2][2], poses[1][2], atol=1e-12)
        self.assertEqual(wt.flex_poses(names[:2], rest[:2], parents[:2], (0, -1, 0)), [])

    def test_sitting_pulls_anywhere_but_less_across_creases(self):
        # The front of a thigh (bone 0) and a panel 5 mm in front of it, solved onto the hip (bone 1), with no
        # border nearby: sitting moves the thigh 2 cm out through it.
        panel, pf = flat_grid(np.linspace(-0.04, 0.04, 9), np.linspace(-0.04, 0.04, 9), z=0.005)
        points = panel.copy()
        points[:, 2] = 0
        point_normals = np.tile([0.0, 0.0, 1.0], (len(panel), 1))
        distances, cosines = np.full(len(panel), 0.005), np.ones(len(panel))
        closest = np.tile([1.0, 0.0], (len(panel), 1))
        solved = np.tile([0.0, 1.0], (len(panel), 1))
        sit = np.tile(np.eye(4), (2, 1, 1))
        sit[0, 2, 3] = 0.02
        merge = wt.find_vertex_merge_map(panel, wt.BRIDGE_WELD)
        args = (panel, pf, merge, points, point_normals, distances, cosines, closest)
        pull = wt.flex_follow(*args, solved, [sit])
        np.testing.assert_allclose(pull, 1)
        np.testing.assert_array_equal(wt.flex_follow(*args, closest, [sit]), 0)
        np.testing.assert_array_equal(wt.flex_follow(*args, solved, []), 0)
        # Where it bridges a crease, only HEM_FLEX_BRIDGE of it.
        with patch.object(wt, 'crease_bridges', return_value=np.ones(len(panel))):
            np.testing.assert_allclose(wt.flex_follow(*args, solved, [sit]), wt.HEM_FLEX_BRIDGE)

    def test_template_pulls_hold_rings_of_neighbours(self):
        # A strip of quads along x: the pull on its first column reaches FOLLOW_RINGS columns, falling off by
        # FOLLOW_RING_SHARE per ring.
        strip, sf = flat_grid(np.linspace(0, 0.05, 6), np.linspace(0, 0.01, 2))
        pull = np.where(strip[:, 0] == 0, 0.9, 0.0)
        spread = wt.spread_pull(sf, pull)
        for column in range(6):
            expected = 0.9 * wt.FOLLOW_RING_SHARE ** column if column <= wt.FOLLOW_RINGS else 0.0
            np.testing.assert_allclose(spread[np.isclose(strip[:, 0], 0.01 * column)], expected, atol=1e-12)
        # A larger pull of its own stays.
        pull[np.isclose(strip[:, 0], 0.02)] = 1.0
        self.assertEqual(wt.spread_pull(sf, pull)[np.isclose(strip[:, 0], 0.02)].min(), 1.0)
        np.testing.assert_array_equal(wt.spread_pull(sf, pull, rings=0), pull)

    def test_pins_that_would_tear_an_edge_are_let_go(self):
        # A strip of quads along x that the solve blended evenly between two walls (bones 0 and 1). Pinned to its
        # closest-point weights, each half would follow its own wall, and the edges across x == 0 would take the
        # whole difference.
        strip, sf = flat_grid(np.linspace(-0.05, 0.05, 11), np.linspace(0, 0.01, 2))
        column = np.rint(strip[:, 0] / 0.01).astype(int)
        merge = wt.find_vertex_merge_map(strip, wt.BRIDGE_WELD)
        held = np.where(column[:, np.newaxis] < 0, [1.0, 0.0], [0.0, 1.0])
        solved = np.tile([0.5, 0.5], (len(strip), 1))
        everywhere = np.ones(len(strip), dtype=bool)
        loose = wt.torn_pins(sf, merge, held, solved, everywhere, everywhere)
        # The columns on both sides of the jump (-1 and 0) and FOLLOW_TEAR_RINGS rings around them; the rest
        # stay pinned.
        reach = wt.FOLLOW_TEAR_RINGS
        np.testing.assert_array_equal(loose, (column >= -1 - reach) & (column <= reach))
        self.assertTrue(loose.any() and not loose.all())
        # Pins holding what the solve gave anyway tear nothing, however the weights jump.
        self.assertFalse(wt.torn_pins(sf, merge, held, held, everywhere, everywhere).any())
        # A jump within FOLLOW_TEAR is let be.
        mild = np.where(column[:, np.newaxis] < 0, [0.5 + wt.FOLLOW_TEAR / 5, 0.5 - wt.FOLLOW_TEAR / 5], [0.5, 0.5])
        self.assertFalse(wt.torn_pins(sf, merge, mild, solved, everywhere, everywhere).any())
        # Only new pins are let go: the ones the first solve already had stay, and an edge to a vertex that
        # isn't pinned can't tear.
        new = column < 0
        np.testing.assert_array_equal(wt.torn_pins(sf, merge, held, solved, everywhere, new),
                                      (column >= -1 - reach) & new)
        self.assertFalse(wt.torn_pins(sf, merge, held, solved, column != 0, everywhere).any())
        self.assertFalse(wt.torn_pins(sf, merge, held, solved, everywhere, np.zeros(len(strip), dtype=bool)).any())
        # Across a split seam (coincident vertices) the rings go on.
        left, lf = flat_grid(np.linspace(-0.05, 0.01, 7), np.linspace(0, 0.01, 2))
        right, rf = flat_grid(np.linspace(0.01, 0.05, 5), np.linspace(0, 0.01, 2))
        both = np.vstack((left, right))
        faces = np.vstack((lf, rf + len(left)))
        column = np.rint(both[:, 0] / 0.01).astype(int)
        held = np.where(column[:, np.newaxis] < 0, [1.0, 0.0], [0.0, 1.0])
        solved = np.tile([0.5, 0.5], (len(both), 1))
        everywhere = np.ones(len(both), dtype=bool)
        loose = wt.torn_pins(faces, wt.find_vertex_merge_map(both, wt.BRIDGE_WELD), held, solved, everywhere,
                             everywhere)
        np.testing.assert_array_equal(loose, (column >= -1 - reach) & (column <= reach))

    def follow_strip(self, use_cplus, spans=0.0):
        """A strip between two thighs, each half touched from outside by one thigh's skin (bones 0 and 1) 0.5 mm
        above it, barely trusted and solved onto the hip (bone 2); its template thickens both thighs 4 mm into
        it. Returns its columns along x and its weights after transfer.follow_hems."""
        strip, sf = flat_grid(np.linspace(-0.05, 0.05, 11), np.linspace(0, 0.02, 3), z=-0.0005)
        column = np.rint(strip[:, 0] / 0.01).astype(int)
        points = strip.copy()
        points[:, 2] = 0
        closest = np.where(column[:, np.newaxis] < 0, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        trust = np.full(len(strip), wt.BRIDGE_FLOOR)
        matched = np.zeros(len(strip), dtype=bool)
        template = np.tile(np.eye(4), (3, 1, 1))
        template[:2, 2, 3] = -0.004
        target = dict(vertices=strip, triangles=sf, weights=np.tile([0.0, 0.0, 1.0], (len(strip), 1)),
                      closest_weights=closest, points=points,
                      point_normals=np.tile([0.0, 0.0, 1.0], (len(strip), 1)),
                      distances=np.full(len(strip), 0.0005), confidence=trust, matched=matched, cplus=template,
                      spans=np.full(len(strip), float(spans)))
        domain = wt.prepare_inpainting(strip, sf, closest, matched, 'COMBINED', wt.BRIDGE_WELD, trust,
                                       wt.BRIDGE_SOFT_LENGTH)
        settings = SimpleNamespace(virtual_merge=False, virtual_merge_distance=0.0, use_cplus=use_cplus)
        transfer.follow_hems([target], domain, settings, False)
        weights = np.asarray(target['weights'], dtype=np.float64)
        return column, sf, weights / weights.sum(axis=1, keepdims=True)

    def test_built_in_template_pins_dont_tear_the_mesh(self):
        column, faces, weights = self.follow_strip(use_cplus=False)
        # Away from the middle, each half follows its thigh, as the template needs.
        np.testing.assert_allclose(weights[column <= -4] - [1, 0, 0], 0, atol=1e-6)
        np.testing.assert_allclose(weights[column >= 4] - [0, 1, 0], 0, atol=1e-6)
        # Where the halves meet, pinning each to its own thigh would put the whole difference on one edge (a jump
        # of 2 summed over the bones): those pins are let go, and the weights cross over several edges.
        edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        self.assertLess(np.abs(weights[edges[:, 0]] - weights[edges[:, 1]]).sum(axis=1).max(), 0.8)

    def test_built_in_template_leaves_crease_bridges_to_the_solve(self):
        # All of the strip bridges the crease between the thighs: its closest-point weights are either wall's,
        # and the solve's are kept.
        _column, _faces, weights = self.follow_strip(use_cplus=False, spans=1.0)
        np.testing.assert_allclose(weights, np.tile([0.0, 0.0, 1.0], (len(weights), 1)), atol=1e-6)

    def test_customize_plus_template_pins_dont_tear_the_mesh_either(self):
        # With Customize+ the skin of that template is what the mesh has to stay clear of: it pulls crease bridges
        # too, but the pins that would put the whole difference on one edge are let go there as well.
        for spans in (0.0, 1.0):
            column, faces, weights = self.follow_strip(use_cplus=True, spans=spans)
            np.testing.assert_allclose(weights[column <= -4] - [1, 0, 0], 0, atol=1e-6)
            np.testing.assert_allclose(weights[column >= 4] - [0, 1, 0], 0, atol=1e-6)
            edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
            self.assertLess(np.abs(weights[edges[:, 0]] - weights[edges[:, 1]]).sum(axis=1).max(), 0.8, spans)

    def crotch_sheet(self):
        """A sheet hanging between two hip joints 0.2 apart at z == 0 (knees at z == -0.4), cut along x == 0.015
        into two parts with coincident vertices there: weighted to bone 0 left of x == 0 and to bone 1 right of
        it, the right part's copies of the cut half to each, with totals from 0.5 to 1.5. Returns its vertices,
        faces, merge map, weights, hips and knees."""
        zs = np.linspace(-0.575, 0.175, 16)
        left, lf = flat_grid(np.linspace(-0.095, 0.015, 12), zs)
        right, rf = flat_grid(np.linspace(0.015, 0.095, 9), zs)
        vertices = np.vstack((left, right))[:, [0, 2, 1]]
        faces = np.vstack((lf, rf + len(left)))
        x = vertices[:, 0]
        weights = np.where(x[:, np.newaxis] < 0, [1.0, 0.0], [0.0, 1.0])
        weights[len(left):][np.isclose(right[:, 0], 0.015)] = [0.5, 0.5]
        weights *= np.random.default_rng(0).uniform(0.5, 1.5, len(vertices))[:, np.newaxis]
        hips = np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])
        return (vertices, faces, wt.find_vertex_merge_map(vertices, wt.BRIDGE_WELD), weights, hips,
                hips + [0.0, 0.0, -0.4])

    def test_crotch_weights_are_averaged_with_their_neighbours(self):
        v, f, merge, w, hips, knees = self.crotch_sheet()
        down = np.array([0.0, 0.0, -1.0])
        x, z = v[:, 0], v[:, 2]
        # Below the hips, above the knees, within CROTCH_REACH of the plane between the hips.
        zone = (z < 0) & (z > -0.4) & (np.abs(x) < wt.CROTCH_REACH)
        out = wt.smooth_crotch(v, f, merge, w, hips, knees, down)
        np.testing.assert_array_equal(out[~zone], w[~zone])
        self.assertTrue(np.any(np.abs(out[zone] - w[zone]) > 1e-6))
        np.testing.assert_allclose(out.sum(axis=1), w.sum(axis=1), atol=1e-12)
        # The jump from one bone to the other across x == 0 gets smaller.
        edges = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
        across = zone[edges[:, 0]] & zone[edges[:, 1]] & (np.sign(x[edges[:, 0]]) != np.sign(x[edges[:, 1]]))
        self.assertTrue(across.any())

        def jump(weights):
            rows = wt._normalized_rows(weights)
            return np.abs(rows[edges[across, 0]] - rows[edges[across, 1]]).sum(axis=1).max()
        self.assertAlmostEqual(jump(w), 2.0)
        self.assertLess(jump(out), 1.5)
        # Coincident copies end with the same weights, whatever they had.
        copies = np.flatnonzero(np.isclose(x, 0.015) & zone)
        copies = copies.reshape(2, -1)
        np.testing.assert_allclose(wt._normalized_rows(out[copies[0]]), wt._normalized_rows(out[copies[1]]),
                                   atol=1e-12)
        self.assertGreater(np.abs(wt._normalized_rows(w[copies[0]]) - wt._normalized_rows(w[copies[1]])).max(), 0.4)
        # No pass changes nothing; without knees, the cloth below them is averaged too.
        np.testing.assert_array_equal(wt.smooth_crotch(v, f, merge, w, hips, knees, down, passes=0), w)
        free = wt.smooth_crotch(v, f, merge, w, hips, None, down)
        below = (z < -0.4) & (np.abs(x) < wt.CROTCH_REACH)
        self.assertTrue(np.any(np.abs(free[below] - w[below]) > 1e-6))
        np.testing.assert_array_equal(free[z > 0], w[z > 0])
        # Only the vertices solved change.
        solved = x > 0
        part = wt.smooth_crotch(v, f, merge, w, hips, knees, down, solved)
        np.testing.assert_array_equal(part[~solved], w[~solved])
        np.testing.assert_allclose(part[solved], out[solved], atol=1e-12)
        # A vertex without weights keeps none and doesn't count: its neighbours, all on bone 0, stay on it.
        empty = np.flatnonzero(np.isclose(x, -0.025) & np.isclose(z, -0.175))[0]
        beside = np.flatnonzero(np.isclose(x, -0.015) & np.isclose(z, -0.175))[0]
        w[empty] = 0
        out = wt.smooth_crotch(v, f, merge, w, hips, knees, down)
        np.testing.assert_array_equal(out[empty], [0.0, 0.0])
        np.testing.assert_allclose(out[beside], w[beside], atol=1e-12)

    def test_crotch_is_averaged_on_meshes_matched_in_the_rest_pose(self):
        v, f, merge, w, hips, knees = self.crotch_sheet()
        down = np.array([0.0, 0.0, -1.0])
        x, z = v[:, 0], v[:, 2]

        def run(rest=True, use_cplus=False, rigid=False, **partial):
            target = dict(obj=SimpleNamespace(magic_fit_transfer=SimpleNamespace(rigid=rigid)), vertices=v,
                          triangles=f, weights=w.astype(np.float32), strides=dict(hips=hips, knees=knees, down=down),
                          **partial)
            if rest:
                target['mirror'] = np.eye(4)
            settings = SimpleNamespace(use_cplus=use_cplus, virtual_merge=False, virtual_merge_distance=0.0)
            return transfer.smooth_crotch(target, settings), target['weights']

        changed, weights = run()
        self.assertGreater(changed, 0)
        self.assertEqual(weights.dtype, np.float32)
        np.testing.assert_allclose(weights, wt.smooth_crotch(v, f, merge, w.astype(np.float32), hips, knees, down),
                                   atol=1e-6)
        # Not matched in the rest pose of the body's armature, With Customize+ or Rigid: left as solved.
        for skipped in (dict(rest=False), dict(use_cplus=True), dict(rigid=True)):
            changed, weights = run(**skipped)
            self.assertEqual(changed, 0, skipped)
            np.testing.assert_array_equal(weights, w.astype(np.float32))
        # Partial Reweight: what it can't solve (``supported``) or doesn't reach (``strength``) stays as it is.
        kept = (x < 0) | (z < -0.2)
        changed, weights = run(supported=x > 0, strength=np.where(z < -0.2, 0.0, 0.5))
        self.assertGreater(changed, 0)
        np.testing.assert_array_equal(weights[kept], w.astype(np.float32)[kept])

    def test_soft_matches_anchor_otherwise_rejected_parts(self):
        v, f, w, matched = split_surface()
        w[4:] = [0.9, 0.1]
        confidence = np.array([1] * 4 + [0.3, 0.2, 0.3, 0.2], dtype=float)
        self.assertTrue(wt.prepare_inpainting(v, f, w, matched, False).rejected[4:].all())
        domain = wt.prepare_inpainting(v, f, w, matched, False, confidence=confidence, soft_length=0.1)
        self.assertFalse(domain.rejected.any())
        # The right part only has weak matches, all agreeing: they define it.
        np.testing.assert_allclose(wt.solve_inpainting(domain), w, atol=1e-6)
        # Weak matches need a positive smoothing length to take effect.
        self.assertTrue(wt.prepare_inpainting(v, f, w, matched, False,
                                              confidence=confidence).rejected[4:].all())

    def test_soft_matches_yield_to_direct_matches(self):
        v, f, x = grid(15, length=3)
        matched = x < 0.5
        w = np.where(matched[:, np.newaxis], [1.0, 0.0], [0.0, 1.0])
        results = []
        for trust in [0.1, 0.5, 0.9]:
            confidence = np.where(matched, 1.0, trust)
            domain = wt.prepare_inpainting(v, f, w, matched, False, confidence=confidence,
                                           soft_length=0.25)
            result = wt.solve_inpainting(domain).astype(np.float64)
            np.testing.assert_array_equal(result[matched], w[matched])
            np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-5)
            self.assertGreaterEqual(result.min(), 0)
            results.append(result[~matched, 1].mean())
        # Weak matches pull harder the more they are trusted, and never win
        # completely next to direct matches.
        self.assertLess(results[0], results[1])
        self.assertLess(results[1], results[2])
        self.assertLess(results[2], 1)

    def test_point_mode_welds_coincident_layers(self):
        # Double-sided cloth duplicates every vertex at the same position. The
        # point-cloud Laplacian degenerates on such points and the solve used to
        # return weights like -5 or 12 without any warning.
        for size in [8, 12, 20]:
            with self.subTest(size=size):
                v, f, x = grid(size)
                v2 = np.vstack([v, v])
                f2 = np.vstack([f, f[:, ::-1] + len(v)])
                x2 = np.concatenate([x, x])
                matched = (x2 < 0.2) | (x2 > 0.8)
                w = np.column_stack([x2 <= 0.5, x2 > 0.5]).astype(float)
                result = wt.solve_inpainting(wt.prepare_inpainting(v2, f2, w, matched, True))
                np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-5)
                self.assertGreaterEqual(result.min(), 0)
                self.assertLessEqual(result.max(), 1 + 1e-6)
                np.testing.assert_array_equal(result[:len(v)], result[len(v):])

    def test_unstable_solve_falls_back_to_harmonic(self):
        v, f, x = grid(10)
        matched = (x < 0.2) | (x > 0.8)
        w = np.column_stack([x <= 0.5, x > 0.5]).astype(float)
        original = wt._solve_constrained

        def broken_biharmonic(*args):
            solution = original(*args)
            return solution if args[-1] else solution * 3

        with patch.object(wt, '_solve_constrained', side_effect=broken_biharmonic):
            domain = wt.prepare_inpainting(v, f, w, matched, False)
            result = wt.solve_inpainting(domain)
        self.assertTrue(domain.harmonic_fallback)
        np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-5)
        with patch.object(wt, '_solve_constrained', side_effect=lambda *args: original(*args) * 3):
            with self.assertRaises(wt.InpaintingError):
                wt.solve_inpainting(wt.prepare_inpainting(v, f, w, matched, False))

    def test_negative_overshoot_is_clipped_keeping_row_totals(self):
        weights = np.array([[1.2, -0.2, 0.0], [0.7, 0.5, -0.2], [0.5, 0.5, 0.0]])
        clipped = wt._clip_negative_weights(weights)
        self.assertGreaterEqual(clipped.min(), 0)
        np.testing.assert_allclose(clipped.sum(axis=1), 1)
        np.testing.assert_allclose(clipped[1], [0.7 / 1.2, 0.5 / 1.2, 0])
        np.testing.assert_array_equal(clipped[2], weights[2])

    def test_disconnected_rejected_at_every_scale(self):
        v, f, w, matched = split_surface()
        for scale in [0.01, 0.1, 1, 3, 10, 100]:
            with self.subTest(scale=scale):
                domain = wt.prepare_inpainting(v * scale, f, w, matched, False)
                np.testing.assert_array_equal(domain.rejected, ~matched)
                self.assertFalse(wt.inpaint(v * scale, f, w, matched, False)[0])

    def test_virtual_merge_rescues_every_mode(self):
        v, f, w, matched = split_surface()
        for mode in wt.INPAINT_MODES:
            domain = wt.prepare_inpainting(v, f, w, matched, mode, 0.0001)
            self.assertFalse(domain.rejected.any())
            np.testing.assert_allclose(wt.solve_inpainting(domain), w, atol=1e-6)

    def test_all_and_no_matches(self):
        v, f, w, matched = split_surface()
        w[4:] = [0.9, 0.1]
        ok, out = wt.inpaint(v, f, w, np.ones(8, bool), False, 0.0001)
        self.assertTrue(ok)
        np.testing.assert_allclose(out, w)
        domain = wt.prepare_inpainting(v, f, w, np.zeros(8, bool), True, 0.0001)
        self.assertTrue(domain.rejected.all())

    def test_small_point_graph_and_diagnostic(self):
        v, f, w, matched = split_surface()
        v, f, w = v[:4], f[:2], w[:4]
        matched = np.array([True, False, False, False])
        domain = wt.prepare_inpainting(v, f, w, matched, True)
        self.assertFalse(domain.rejected.any())
        np.testing.assert_allclose(wt.solve_inpainting(domain), w, atol=1e-6)

    def test_point_graph_can_connect_surface_components(self):
        v, f, w, matched = split_surface()
        v[4:, 0] += 0.2
        surface = wt.prepare_inpainting(v, f, w, matched, False)
        self.assertTrue(surface.rejected[4:].all())
        for mode in [True, 'COMBINED']:
            domain = wt.prepare_inpainting(v, f, w, matched, mode)
            self.assertFalse(domain.rejected.any())
            np.testing.assert_allclose(wt.solve_inpainting(domain), w, atol=1e-6)

    def test_combined_mode_keeps_weights_from_crossing_gaps(self):
        # A U-shaped strip whose arms lie one cell apart, matched at their open ends to a group each.
        v, f = flat_grid(np.linspace(0, 1.1, 56), np.linspace(0, 0.22, 12))
        centers = v[f].mean(axis=1)
        f = f[~((centers[:, 0] < 1) & (centers[:, 1] > 0.1) & (centers[:, 1] < 0.12))]
        lower = v[:, 1] < 0.11
        matched = v[:, 0] < 0.2
        w = np.column_stack([lower, ~lower]).astype(float)
        solved = {mode: wt.solve_inpainting(wt.prepare_inpainting(v, f, w, matched, mode))
                  for mode in wt.INPAINT_MODES}
        # Within a loose part, Combined is Surface: weights go around the slot. Point lets them
        # leak across it.
        np.testing.assert_allclose(solved['COMBINED'], solved['SURFACE'], atol=1e-6)
        self.assertGreater(np.abs(solved['POINT'] - solved['COMBINED']).max(), 0.1)
        # Separate arms two cells apart don't touch, so they aren't linked.
        v, f = flat_grid(np.linspace(0, 1, 51), np.linspace(0, 0.1, 6))
        v, f = np.vstack([v, v + [0, 0.14, 0]]), np.vstack([f, f + len(v)])
        lower = np.arange(len(v)) < len(v) // 2
        w = np.column_stack([lower, ~lower]).astype(float)
        combined = wt.solve_inpainting(wt.prepare_inpainting(v, f, w, v[:, 0] < 0.2, 'COMBINED'))
        np.testing.assert_allclose(combined, w, atol=1e-6)

    def test_combined_mode_links_touching_and_unmatched_parts(self):
        panel = flat_grid(np.linspace(0, 1, 21), np.linspace(0, 1, 21))
        parts = [
            panel,
            # A lining 2 mm under the panel, only matched along one end.
            (panel[0] - [0, 0, 0.002], panel[1]),
            # An unmatched button 1 cm above the panel.
            flat_grid(np.linspace(0.45, 0.55, 4), np.linspace(0.45, 0.55, 4), z=0.01),
            # An unmatched part far away from everything.
            flat_grid(np.linspace(0, 1, 6), np.linspace(5, 6, 6)),
        ]
        starts = np.cumsum([0] + [len(part[0]) for part in parts])
        v = np.vstack([part[0] for part in parts])
        f = np.vstack([part[1] + start for part, start in zip(parts, starts)])
        x = v[:, 0]
        matched = np.zeros(len(v), bool)
        matched[:starts[1]] = (x[:starts[1]] < 0.25) | (x[:starts[1]] > 0.75)
        matched[starts[1]:starts[2]] = x[starts[1]:starts[2]] < 0.25
        w = np.column_stack([x < 0.5, x >= 0.5]).astype(float)
        domain = wt.prepare_inpainting(v, f, w, matched, 'COMBINED')
        np.testing.assert_array_equal(domain.rejected, np.arange(len(v)) >= starts[3])
        result = wt.solve_inpainting(domain, skip_rejected=True)
        panel_w, lining_w, button_w = (result[start:end] for start, end in zip(starts, starts[1:4]))
        # The lining moves with the panel, and the button takes the weights under it.
        self.assertLess(np.abs(lining_w - panel_w).max(), 0.02)
        under = np.argmin(np.linalg.norm(v[:starts[1], None, :2] - v[None, starts[2]:starts[3], :2], axis=2),
                          axis=0)
        self.assertLess(np.abs(button_w - panel_w[under]).max(), 0.05)
        # Split seams are welded, like in Point mode.
        v, f, w, matched = split_surface()
        self.assertFalse(wt.prepare_inpainting(v, f, w, matched, 'COMBINED').rejected.any())
        with self.assertRaises(wt.InpaintingError):
            wt.prepare_inpainting(v, f, w, matched, 'FAST')

    def test_a_wire_thinner_than_the_weld_still_solves(self):
        # A mod's wire (0.15 mm across, rings 0.24 mm apart) far from a sheet: welded, each ring becomes one vertex
        # without faces or links. Trusted weakly, it keeps its own weights instead of leaving an empty row.
        sheet, sf = flat_grid(np.linspace(0, 0.7, 8), np.linspace(0, 0.7, 8))
        ring = [[0, 7e-5 * np.cos(a), 7e-5 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        wire = np.vstack([np.array(ring) + [0.2 + r * 2.4e-4, 0.2, 0.3] for r in range(3)])
        wf = np.array([face for r in range(2) for k in range(8)
                       for face in ([r * 8 + k, r * 8 + (k + 1) % 8, r * 8 + 8 + k],
                                    [r * 8 + (k + 1) % 8, r * 8 + 8 + (k + 1) % 8, r * 8 + 8 + k])])
        v, f = np.vstack([sheet, wire]), np.vstack([sf, wf + len(sheet)])
        w = np.column_stack([v[:, 0], 1 - v[:, 0]])
        w[len(sheet):] = [0.3, 0.7]
        matched = np.arange(len(v)) < len(sheet) // 2
        confidence = np.where(np.arange(len(v)) < len(sheet), 0.6, 0.9)
        domain = wt.prepare_inpainting(v, f, w, matched, 'COMBINED', wt.BRIDGE_WELD, confidence,
                                       wt.BRIDGE_SOFT_LENGTH)
        result = wt.solve_inpainting(domain)
        self.assertFalse(domain.harmonic_fallback)
        np.testing.assert_allclose(result[len(sheet):], w[len(sheet):], atol=1e-6)
        np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-6)

    def test_combined_mode_only_links_parts_facing_the_same_way(self):
        # Two plates 1 mm apart, each matched along one end to a group of its own.
        plate, pf = flat_grid(np.linspace(0, 1, 21), np.linspace(0, 1, 21))
        v, f = np.vstack([plate, plate + [0, 0, 0.001]]), np.vstack([pf, pf + len(plate)])
        upper = np.arange(len(v)) >= len(plate)
        w = np.column_stack([~upper, upper]).astype(float)
        matched = v[:, 0] < 0.2
        up = np.tile([0.0, 0.0, 1.0], (len(v), 1))

        def turned(degrees):
            # The upper plate's outside turned away from the lower one's about y.
            angle = np.radians(degrees)
            return np.where(upper[:, None], [np.sin(angle), 0.0, np.cos(angle)], up)

        def mixed(normals):
            solved = wt.solve_inpainting(wt.prepare_inpainting(v, f, w, matched, 'COMBINED', normals=normals))
            return solved[~upper, 1].max()
        # Facing each other, like the sides of two fingers of a glove, they wrap different parts of the body and
        # keep their own weights.
        self.assertLess(mixed(turned(180)), 1e-6)
        self.assertLess(mixed(turned(90)), 1e-6)
        # Facing the same way, like a lining under a panel, or with no known facing, they move together.
        for normals in (turned(0), turned(45), None, np.zeros_like(up)):
            self.assertGreater(mixed(normals), 0.2)
        # A part that nothing else anchors still takes the weights of what it touches.
        domain = wt.prepare_inpainting(v, f, w, matched & ~upper, 'COMBINED', normals=turned(180))
        self.assertFalse(domain.rejected.any())
        np.testing.assert_allclose(wt.solve_inpainting(domain)[upper], w[~upper], atol=1e-4)
        with self.assertRaises(wt.InpaintingError):
            wt.prepare_inpainting(v, f, w, matched, 'COMBINED', normals=up[:5])

    def test_combined_mode_links_layers_of_one_part(self):
        def folded(facing):
            # One loose part: a panel 2 mm above a band, joined along its rim at x == 1 like a hem turned in.
            # The panel's normals face up, the band's down (back to back), or with ``facing`` both toward each
            # other, like the legs of loose pants.
            panel, pf = flat_grid(np.linspace(0, 1, 21), np.linspace(0, 0.5, 11), z=0.002)
            band, bf = flat_grid(np.linspace(0.7, 1, 7), np.linspace(0, 0.5, 11))
            if facing:
                pf = pf[:, ::-1]
            else:
                bf = bf[:, ::-1]
            rim_panel = 20 * 11 + np.arange(11)
            rim_band = len(panel) + 6 * 11 + np.arange(11)
            rim = np.vstack([np.column_stack([rim_panel[:-1], rim_band[:-1], rim_panel[1:]]),
                             np.column_stack([rim_panel[1:], rim_band[:-1], rim_band[1:]])])
            return np.vstack([panel, band]), np.vstack([pf, bf + len(panel), rim]), len(panel)

        def gap(facing, body=-0.001, cosine=wt.LINK_LAYER_COSINE, heights=True):
            v, f, count = folded(facing)
            # The panel copies the body; the band only trusts its own, other weights a little.
            w = np.column_stack([v[:, 0], 1 - v[:, 0]])
            w[count:] = w[count:, ::-1]
            matched = np.arange(len(v)) < count
            confidence = np.where(matched, 1.0, wt.BRIDGE_FLOOR)
            # How high each vertex lies above the body: a plane under both (z == body), or, without one, the
            # skin on either side of a fin, as far from each layer.
            height = v[:, 2] - body if body is not None else np.full(len(v), 0.002)
            with patch.object(wt, 'LINK_LAYER_COSINE', cosine):
                solved = wt.solve_inpainting(wt.prepare_inpainting(
                    v, f, w, matched, 'COMBINED', wt.BRIDGE_WELD, confidence, wt.BRIDGE_SOFT_LENGTH,
                    heights=height if heights else None))
            inner = np.flatnonzero((np.arange(len(v)) >= count) & (v[:, 0] < 0.95))
            over = np.argmin(np.linalg.norm(v[None, :count, :2] - v[inner, None, :2], axis=2), axis=1)
            return np.abs(solved[inner] - solved[over]).max()
        # The band moves with the panel over it, as a lining on a part of its own does.
        self.assertLess(gap(False), 0.05)
        # Unlinked, it doesn't: that let a turned-in hem move out through the panel.
        self.assertGreater(gap(False, cosine=2.0), 0.2)
        self.assertGreater(gap(False, heights=False), 0.2)
        # Layers facing each other move apart, and so do the two sides of a fin between the legs, each as high
        # above the skin on its side.
        self.assertGreater(gap(True), 0.2)
        self.assertGreater(gap(False, body=None), 0.2)

    def test_final_sync_repairs_seams_pulled_apart(self):
        v, f, w, matched = split_surface()
        w[:4] = [[1, 0], [0, 1], [0.8, 0.2], [0.2, 0.8]]
        ok, solved = wt.inpaint(v, f, w, matched, False, 0.0001)
        self.assertTrue(ok)
        # A later step (a group limit, a mask) leaves the two sides of the split seam different.
        changed = solved.astype(np.float64)
        changed[[1, 3]] = [[0.7, 0.3], [0.4, 0.6]]
        self.assertGreater(np.max(np.abs(changed[[1, 3]] - changed[[4, 6]])), 0.05)
        final, synced, skipped = seams.synchronize_weights(
            changed, np.ones_like(changed, bool), np.zeros(8, bool),
            [np.array([1, 4]), np.array([3, 6])], 1)
        np.testing.assert_array_equal(final[[1, 3]], final[[4, 6]])
        np.testing.assert_array_equal(final[[0, 2, 5, 7]], changed[[0, 2, 5, 7]])
        self.assertEqual((synced, skipped), (2, 0))

    def test_duplicate_and_collapsed_faces(self):
        v, f, w, matched = split_surface()
        v[4:] = v[:4]
        ok, out = wt.inpaint(v, np.vstack([f, f[:, ::-1]]), w, matched, False, 0.0001)
        self.assertTrue(ok)
        np.testing.assert_allclose(out, w, atol=1e-6)
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                      [2, 0, 0], [2.00001, 0, 0], [2, 0.00001, 0]])
        f = np.array([[0, 1, 2], [3, 4, 5]])
        w = np.tile([0.25, 0.75], (6, 1))
        matched = np.array([True, False, False, True, True, True])
        self.assertTrue(wt.inpaint(v, f, w, matched, False, 0.0001)[0])
        matched[3:] = False
        self.assertFalse(wt.inpaint(v, f, w, matched, False, 0.0001)[0])

    def test_invalid_data(self):
        v, f, w, matched = split_surface()
        for value in [np.nan, np.inf]:
            broken = v.copy(); broken[0, 0] = value
            self.assertFalse(wt.inpaint(broken, f, w, matched, False)[0])
            broken = w.copy(); broken[0, 0] = value
            self.assertFalse(wt.inpaint(v, f, broken, matched, False)[0])
        self.assertFalse(wt.inpaint(v, f + 100, w, matched, False)[0])

    def test_seam_detection_boundaries_scope_and_zero(self):
        v, f, w, matched = split_surface()
        edges = np.unique(np.sort(np.vstack([f[:, :2], f[:, 1:], f[:, [2, 0]]]), axis=1), axis=0)
        boundary, labels = seams.boundary_components(len(v), f, edges)
        clusters, excluded = seams.find_seam_clusters(v, boundary, labels, np.zeros(8), 0)
        self.assertEqual([c.tolist() for c in clusters], [[1, 4], [3, 6]])
        self.assertEqual(excluded, 0)
        clusters, excluded = seams.find_seam_clusters(v, boundary, labels, labels, 0)
        self.assertEqual(clusters, [])
        self.assertEqual(excluded, 2)
        # Closed tetrahedra have no open borders, even with duplicate geometry.
        tetra = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
        boundary, _ = seams.boundary_components(4, tetra, np.array([[0, 1], [1, 2], [2, 3]]))
        self.assertFalse(boundary.any())

    def test_seam_clusters_avoid_density_chaining(self):
        # A seam sampled far more densely on one side puts a single sparse-side
        # vertex within range of several dense-side vertices. Without a
        # reciprocal-nearest check, connected components chains the whole run
        # into one oversized cluster (the entire seam, in this example)
        # instead of many local pairs, smearing weights across positions that
        # were never actually close together.
        front_y = np.linspace(0, 1, 100)
        back_y = np.linspace(0, 1, 10)
        vertices = np.vstack([
            np.column_stack([np.zeros(100), front_y, np.zeros(100)]),
            np.column_stack([np.full(10, 0.001), back_y, np.zeros(10)]),
        ])
        boundary = np.ones(110, dtype=bool)
        components = np.array([0] * 100 + [1] * 10)
        clusters, excluded = seams.find_seam_clusters(
            vertices, boundary, components, np.zeros(110), 0.07)
        self.assertEqual(excluded, 0)
        self.assertEqual(len(clusters), 10)
        self.assertTrue(all(len(cluster) == 2 for cluster in clusters))

    def test_seam_limit_protections_and_stable_ties(self):
        w = np.eye(6)[:2]
        w[0] = [0.25, 0.25, 0.25, 0.25, 0, 0]
        w[1] = [0, 0, 0.25, 0.25, 0.25, 0.25]
        editable = np.ones_like(w, bool)
        out, synced, skipped = seams.synchronize_weights(w, editable, np.zeros(2, bool), [np.arange(2)], 4)
        np.testing.assert_array_equal(out[0], out[1])
        self.assertLessEqual(np.count_nonzero(out[0]), 4)
        self.assertAlmostEqual(out[0].sum(), 1)
        self.assertEqual((synced, skipped), (1, 0))
        editable[:, 0] = False
        out, synced, skipped = seams.synchronize_weights(w, editable, np.zeros(2, bool), [np.arange(2)], 4)
        np.testing.assert_array_equal(out, w)
        self.assertEqual(skipped, 1)
        out, _, skipped = seams.synchronize_weights(w, np.ones_like(w, bool), np.array([True, False]), [np.arange(2)])
        np.testing.assert_array_equal(out, w)
        self.assertEqual(skipped, 1)

    def test_confidence_prevents_matched_weight_dilution(self):
        # A double-sided mesh duplicates every vertex as a front- and a
        # back-facing copy. The front copy commonly gets a clean direct
        # surface match; its back-facing twin, unmatched, only reaches a
        # (weaker) weight through inpainting. Averaging the two blindly drags
        # the well-matched side down at every seam vertex around the
        # silhouette. Confidence-weighting the merge toward the matched side
        # avoids that dilution.
        w = np.array([[1.0, 0.0], [0.3, 0.7]])
        editable = np.ones_like(w, bool)
        out, synced, skipped = seams.synchronize_weights(
            w, editable, np.zeros(2, bool), [np.arange(2)], confidence=np.array([1.0, 0.0]))
        np.testing.assert_allclose(out, [[1.0, 0.0], [1.0, 0.0]])
        self.assertEqual((synced, skipped), (1, 0))
        # With no confidence signal, the merge falls back to a plain mean.
        out, synced, skipped = seams.synchronize_weights(w, editable, np.zeros(2, bool), [np.arange(2)])
        np.testing.assert_allclose(out, [[0.65, 0.35], [0.65, 0.35]])
        # All-zero confidence within a cluster also falls back to a plain mean.
        out, synced, skipped = seams.synchronize_weights(
            w, editable, np.zeros(2, bool), [np.arange(2)], confidence=np.zeros(2))
        np.testing.assert_allclose(out, [[0.65, 0.35], [0.65, 0.35]])

    def test_fixed_contributions_count_toward_limit(self):
        w = np.array([[0.2, 0.6, 0.2], [0.2, 0.1, 0.7]])
        editable = np.array([[False, True, True]] * 2)
        out, synced, skipped = seams.synchronize_weights(w, editable, np.zeros(2, bool), [np.arange(2)], 2)
        np.testing.assert_array_equal(out[0], out[1])
        np.testing.assert_array_equal(out[:, 0], w[:, 0])
        self.assertEqual(np.count_nonzero(out[0]), 2)
        self.assertEqual((synced, skipped), (1, 0))

    def test_infeasible_fixed_weights_and_limits_are_skipped(self):
        for fixed, limit in [(1.1, 4), (0.2, 1)]:
            w = np.array([[fixed, 0.5, 0.3], [fixed, 0.1, 0.7]])
            out, synced, skipped = seams.synchronize_weights(
                w, np.array([[False, True, True]] * 2), np.zeros(2, bool), [np.arange(2)], limit)
            np.testing.assert_array_equal(out, w)
            self.assertEqual((synced, skipped), (0, 1))


class AddonTests(unittest.TestCase):
    def test_register_leaves_sys_path_and_scipy_alone(self):
        self.assertEqual(PATH_AFTER_REGISTER, PATH_BEFORE_REGISTER)
        self.assertFalse(SCIPY_AFTER_REGISTER)

    def test_missing_dependencies_disable_transfer(self):
        if bpy.context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        with patch.object(dependencies, '_missing', ['SciPy']):
            self.assertIn('SciPy', operators.check_transfer_ready(bpy.context))
            self.assertFalse(bpy.ops.magic_fit.transfer_weights.poll())
        self.assertEqual(dependencies.missing(), [])

    def test_names_do_not_clash_with_standalone_addon(self):
        # The standalone Robust Weight Transfer may be enabled at the same time.
        def registered(idname):
            module, name = idname.split('.')
            try:
                getattr(getattr(bpy.ops, module), name).get_rna_type()
            except KeyError:
                return False
            return True

        self.assertFalse(hasattr(bpy.types.Scene, 'robust_weight_transfer_settings'))
        self.assertFalse(hasattr(bpy.types.Object, 'robust_weight_transfer_settings'))
        self.assertTrue(registered('magic_fit.transfer_weights'))
        for name in ('skin_weight_transfer', 'select_non_matched', 'rwt_inpaint', 'smooth_limit_weights',
                     'rbt_reset_scene_settings'):
            self.assertFalse(registered('object.' + name), name)

    def test_register_cycle(self):
        for _ in range(2):
            magic_fit.unregister()
            magic_fit.register()
        self.assertTrue(hasattr(bpy.types.Scene, 'magic_fit_transfer'))
        self.assertTrue(hasattr(bpy.types.Object, 'magic_fit_transfer'))
        self.assertTrue(hasattr(bpy.ops.magic_fit, 'transfer_weights'))
        self.assertTrue(hasattr(bpy.types, 'VIEW3D_PT_weight_transfer_sidebar'))


class TransferScene:
    """Scenes for the operator tests: a rig, meshes on it, a body."""

    @property
    def body(self):
        return bpy.context.scene.magic_fit.target

    @body.setter
    def body(self, obj):
        bpy.context.scene.magic_fit.target = obj

    def setUp(self):
        if bpy.context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        self.settings = bpy.context.scene.magic_fit_transfer
        bpy.ops.magic_fit.reset_transfer_settings()
        self.settings.use_deformed_source = False
        self.settings.use_deformed_target = False
        # Tests turn these on where they check them.
        self.settings.virtual_merge = False
        self.settings.seam_sync = False
        self.rig = self.make_rig('Rig')
        self.v, self.f, _, _ = split_surface()

    def make_rig(self, name):
        data = bpy.data.armatures.new(name)
        obj = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        for index, name in enumerate([
                'A', 'B', 'C', 'D', 'E', 'F', 'Arm.L', 'Arm.R', 'Spine']):
            bone = data.edit_bones.new(name)
            bone.head = (index * 0.1, 0, -1)
            bone.tail = (index * 0.1, 0, 1)
        bpy.ops.object.mode_set(mode='OBJECT')
        obj.select_set(False)
        return obj

    def mesh(self, name, v, f, rig=True):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(np.asarray(v).tolist(), [], np.asarray(f).tolist())
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        if rig:
            mod = obj.modifiers.new('Armature', 'ARMATURE')
            mod.object = self.rig
        return obj

    def weights(self, obj, names, values):
        for name, column in zip(names, np.asarray(values).T):
            group = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
            for index, value in enumerate(column):
                if value > 0:
                    group.add([index], float(value), 'REPLACE')

    def select(self, active, *others):
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        for obj in (active,) + others:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = active

    def source(self):
        obj = self.mesh('Source', self.v, self.f)
        # Split source has an intentional weight jump at its duplicate border.
        values = np.array([[0.9, 0.1]] * 4 + [[0.1, 0.9]] * 4)
        self.weights(obj, ['A', 'B'], values)
        self.body = obj
        return obj

    def read(self, obj, names=('A', 'B')):
        return np.column_stack([util.get_group_arr(obj, name) if obj.vertex_groups.get(name)
                                else np.zeros(len(obj.data.vertices)) for name in names])

    def snapshot(self, obj):
        return ([(tuple(v.co), tuple(v.normal)) for v in obj.data.vertices],
                [tuple(e.vertices) for e in obj.data.edges],
                [tuple(p.vertices) for p in obj.data.polygons],
                [[tuple(d.uv) for d in uv.data] for uv in obj.data.uv_layers],
                [[tuple(p.co) for p in key.data] for key in obj.data.shape_keys.key_blocks]
                if obj.data.shape_keys else [],
                [(m.name, m.type) for m in obj.modifiers])

    def partial_scene(self, heights=(0, .0375, .05, .1)):
        source = self.mesh('Source', [[-10, -10, 0], [10, -10, 0], [0, 10, 0]], [[0, 1, 2]])
        self.weights(source, ['A', 'B'], np.tile([.9, .1], (3, 1)))
        vertices = [[x, y, z] for z in heights for x, y in [(0, 0), (1, 0), (0, 1)]]
        faces = [[i, i + 1, i + 2] for i in range(0, len(vertices), 3)]
        target = self.mesh('Target', vertices, faces)
        self.weights(target, ['A', 'B'], np.tile([.2, .8], (len(vertices), 1)))
        self.body = source
        # Partial Reweight reaches 5 cm, fading out over its outer half.
        self.settings.partial_reweight = True
        self.settings.partial_reweight_falloff = 50
        self.select(target)
        return source, target

    def memberships(self, obj):
        return [tuple((obj.vertex_groups[g.group].name, g.weight) for g in v.groups)
                for v in obj.data.vertices]



class BlenderTests(TransferScene, unittest.TestCase):
    """Weight Transfer's masks, partial transfers, seams, limits and writes. CreaseSmoothingTests covers how
    the matches are trusted."""

    def test_partial_operator_falloff_preserves_outside_memberships(self):
        _, target = self.partial_scene()
        target.vertex_groups['A'].add([9], 1e-8, 'REPLACE')
        target.vertex_groups['B'].remove([10])
        target.vertex_groups['A'].remove([10])
        before = self.memberships(target)
        geometry = self.snapshot(target)
        self.settings.seam_sync = True
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(target)[:6],
                                   [[.9, .1]] * 3 + [[.55, .45]] * 3, atol=1e-6)
        self.assertEqual(self.memberships(target)[6:], before[6:])
        self.assertEqual(self.snapshot(target), geometry)

    def test_partial_masks_locks_and_missing_groups(self):
        source, target = self.partial_scene()
        target.vertex_groups.remove(target.vertex_groups['B'])
        self.weights(source, ['C'], np.ones((3, 1)))
        self.weights(target, ['C', 'TargetOnly', 'Mask'], np.tile([.3, .4, .25], (12, 1)))
        target.vertex_groups['C'].lock_weight = True
        target.magic_fit_transfer.vertex_group = 'Mask'
        target.magic_fit_transfer.vertex_group_invert = True
        before = self.memberships(target)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(target)[:6],
                                   [[.725, .075]] * 3 + [[.4625, .0375]] * 3, atol=1e-6)
        np.testing.assert_allclose(self.read(target, ['C', 'TargetOnly', 'Mask']),
                                   np.tile([.3, .4, .25], (12, 1)))
        self.assertEqual(self.memberships(target)[6:], before[6:])

    def test_partial_hard_cutoff(self):
        _, target = self.partial_scene((0, .03, .049, .1))
        self.settings.partial_reweight_falloff = 0
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(target), [[.9, .1]] * 9 + [[.2, .8]] * 3, atol=1e-6)

    def test_partial_no_matches_and_selected_noop(self):
        _, target = self.partial_scene((.1,))
        target.vertex_groups.remove(target.vertex_groups['B'])
        far = self.mesh('Far', self.v + [0, 0, 3], self.f)
        before = self.memberships(target)
        self.settings.apply_to_selected = True
        self.select(target, far)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        self.assertEqual(self.memberships(target), before)
        self.assertNotIn('B', target.vertex_groups)
        self.assertEqual(len(far.vertex_groups), 0)

    def test_partial_inpaint_mask_and_diagnostics(self):
        _, target = self.partial_scene((0, .025, .1))
        # The middle part lies wholly in the Inpaint Mask, away from the others, while the last part is out
        # of reach.
        for vertex in target.data.vertices[3:6]:
            vertex.co.x += 3
        target.data.update()
        self.weights(target, ['Inpaint'], np.array([[0.0]] * 3 + [[1.0]] * 3 + [[0.0]] * 3))
        target.magic_fit_transfer.inpaint_group = 'Inpaint'
        before = self.memberships(target)
        with patch.object(transfer, 'report_partial', wraps=transfer.report_partial) as report:
            self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        staged = report.call_args.args[1][0]
        # The first part trusts the body, the masked one doesn't, and the last is out of range.
        self.assertTrue(np.all(staged['confidence'][:3] > .99))
        np.testing.assert_array_equal(staged['confidence'][3:6], 0)
        np.testing.assert_array_equal(staged['strength'][6:], 0)
        self.assertEqual(self.memberships(target)[6:], before[6:])
        # Nothing anchors the masked part, so it takes the weights of the points around it instead of being
        # rejected.
        self.assertTrue(np.all(staged['supported'][:6]))
        np.testing.assert_allclose(self.read(target)[3:6], np.tile([.9, .1], (3, 1)), atol=1e-6)
        bpy.ops.object.mode_set(mode='EDIT')
        self.assertEqual(bpy.ops.magic_fit.select_rejected(), {'FINISHED'})
        bpy.ops.object.mode_set(mode='OBJECT')
        self.assertFalse(any(v.select for v in target.data.vertices))

    def test_partial_surface_distance_world_and_evaluated_shapes(self):
        source, target = self.partial_scene((.0125,))
        # Local 1.25 cm becomes world distance 2.5 cm, halfway through the 5 cm falloff.
        for obj in [source, target]:
            obj.location = (4, -3, 2)
            obj.scale = (2, 3, 2)
        self.settings.partial_reweight_falloff = 100
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(target), np.tile([.55, .45], (3, 1)), atol=1e-5)
        source.shape_key_add(name='Basis')
        key = source.shape_key_add(name='Raised')
        for vertex in key.data:
            vertex.co.z = .0125
        key.value = 1
        self.settings.use_deformed_source = True
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(target), np.tile([.9, .1], (3, 1)), atol=1e-6)
        target.shape_key_add(name='Basis')
        key = target.shape_key_add(name='Far')
        for vertex in key.data:
            vertex.co.z += .05
        key.value = 1
        self.settings.use_deformed_target = True
        bpy.context.view_layer.update()
        before = self.memberships(target)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        self.assertEqual(self.memberships(target), before)

    def test_partial_virtual_cross_object_recovery(self):
        source = self.mesh('Source', self.v[:4], self.f[:2])
        self.weights(source, ['A', 'B'], np.tile([.9, .1], (4, 1)))
        self.body = source
        left = self.mesh('Left', self.v[:4], self.f[:2])
        right = self.mesh('Right', self.v[4:], (self.f[2:] - 4)[:, ::-1])
        self.weights(right, ['B', 'A'], np.tile([.8, .2], (4, 1)))
        self.settings.partial_reweight = True
        self.settings.partial_reweight_falloff = 0
        self.settings.apply_to_selected = True
        self.settings.seam_sync = True
        self.settings.seam_sync_across_objects = True
        self.settings.virtual_merge = True
        # Batch mode retains the existing convention of ignoring object masks.
        self.weights(right, ['Mask'], np.zeros((4, 1)))
        right.magic_fit_transfer.vertex_group = 'Mask'
        # The right mesh is built inside out, and still faces the body as a whole. Its far edge lies 1 m
        # from the body, beyond Partial Reweight's 5 cm, and keeps its weights.
        self.select(left, right)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(right), [[.9, .1], [.2, .8]] * 2, atol=1e-6)

    def test_partial_seams_skip_falloff_and_preserved_members(self):
        self.settings.seam_sync = True
        for strength in [0, .5]:
            targets = self.staged_pair()
            for target in targets:
                target['strength'] = np.full(4, strength)
                target['supported'] = np.ones(4, bool)
                transfer.stage_weights(target, ['A', 'B'], [True, True])
            before = [dict((k, v.copy()) for k, v in t['final'].items()) for t in targets]
            self.settings.apply_to_selected = True
            self.settings.seam_sync_across_objects = True
            self.assertEqual(transfer.synchronize_targets(targets, self.settings, ['A', 'B']), (0, 2, 0))
            for target, previous in zip(targets, before):
                for name, values in previous.items():
                    np.testing.assert_array_equal(target['final'][name], values)

    def test_partial_processing_excludes_unsupported_neighbors(self):
        # Connected triangles, but support stops at vertex 2. Unsupported weights
        # must not be processed or change the others.
        obj = self.mesh('Target', [[0, 0, 0], [.1, 0, 0], [0, .1, 0], [.1, .1, 0]],
                        [[0, 1, 2], [1, 3, 2]])
        self.settings.num_limit_groups = 2
        outputs = []
        for unsupported in [[1, 0, 0, 0, 0], [.2, .2, .2, .2, .2]]:
            target = transfer.make_target(obj, bpy.context.evaluated_depsgraph_get(), self.settings)
            target.update(weights=np.array([[.7, .3, 0, 0, 0]] * 3 + [unsupported]),
                          matched=np.array([True, False, False, False]),
                          supported=np.array([True, True, True, False]))
            transfer.process_weights(target, self.settings)
            outputs.append(target['weights'][:3].copy())
        np.testing.assert_allclose(outputs[0], np.tile([.7, .3, 0, 0, 0], (3, 1)))
        np.testing.assert_array_equal(*outputs)

    def test_partial_numerical_failure_cancels_without_writes(self):
        _, target = self.partial_scene((0, .0375))
        before = self.memberships(target)
        with patch.object(wt, 'solve_inpainting', side_effect=wt.InpaintingError('test failure')):
            with self.assertRaisesRegex(RuntimeError, 'test failure'):
                bpy.ops.magic_fit.transfer_weights()
        self.assertEqual(self.memberships(target), before)

    def test_partial_defaults_reset_and_standalone_inpaint(self):
        self.assertFalse(self.settings.partial_reweight)
        self.assertEqual(self.settings.partial_reweight_falloff, 20)
        self.settings.partial_reweight = True
        self.settings.partial_reweight_falloff = 70
        bpy.ops.magic_fit.reset_transfer_settings()
        self.assertFalse(self.settings.partial_reweight)
        self.assertEqual(self.settings.partial_reweight_falloff, 20)
        self.settings.partial_reweight = True
        self.test_standalone_inpaint_inversion_and_diagnostic()

    def test_operator_final_seams_and_geometry_and_bone_scaling(self):
        self.source()
        target = self.mesh('Target', self.v, self.f)
        target.data.uv_layers.new(name='UVMap')
        target.shape_key_add(name='Basis')
        key = target.shape_key_add(name='Shape')
        key.data[0].co.z = 0.1
        self.weights(target, ['MaskData', 'C'], np.tile([0.33, 0.7], (8, 1)))
        # Source C exists but is zero everywhere: stale destination C must clear.
        self.body.vertex_groups.new(name='C')
        before = self.snapshot(target)
        self.settings.seam_sync = True
        self.settings.num_limit_groups = 1
        self.select(target)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        out = self.read(target)
        np.testing.assert_array_equal(out[[1, 3]], out[[4, 6]])
        self.assertTrue(np.all(np.count_nonzero(out[[1, 3]], axis=1) <= 1))
        np.testing.assert_allclose(out[[1, 3]].sum(axis=1), 1)
        np.testing.assert_array_equal(self.read(target, ['C']), 0)
        np.testing.assert_allclose(self.read(target, ['MaskData']), 0.33)
        self.assertEqual(before, self.snapshot(target))
        for name, scale, location, rotation in [('A', (1.7, 0.6, 1.3), (0.3, 0, 0.1), (0, 0.2, 0.3)),
                                                 ('B', (0.7, 1.6, 0.8), (0, 0.2, 0), (0.2, 0, 0))]:
            bone = self.rig.pose.bones[name]
            bone.scale = scale
            bone.location = location
            bone.rotation_mode = 'XYZ'
            bone.rotation_euler = rotation
        bpy.context.view_layer.update()
        evaluated = target.evaluated_get(bpy.context.evaluated_depsgraph_get())
        coords = np.array([v.co[:] for v in evaluated.data.vertices])
        np.testing.assert_allclose(coords[[1, 3]], coords[[4, 6]], atol=1e-6)

    def test_cross_object_defaults_names_and_shared_solve(self):
        source = self.mesh('Source', self.v[:4], self.f[:2])
        self.weights(source, ['A', 'B'], np.tile([0.25, 0.75], (4, 1)))
        self.body = source
        left = self.mesh('Left', self.v[:4], self.f[:2])
        right = self.mesh('Right', self.v[4:], self.f[2:] - 4)
        # Different group ordering must not change the result.
        self.weights(right, ['B', 'A'], np.tile([0.1, 0.9], (4, 1)))
        self.settings.apply_to_selected = True
        self.settings.seam_sync = True
        self.settings.virtual_merge = True
        # The right mesh is built inside out, beside the body: it faces it as a whole, alone or sharing a
        # solve with the left one, and nothing is rejected.
        for polygon in right.data.polygons:
            polygon.flip()
        right.data.update()
        for across in (False, True):
            self.settings.seam_sync_across_objects = across
            self.select(left, right)
            self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
            np.testing.assert_allclose(self.read(left), np.tile([0.25, 0.75], (4, 1)), atol=1e-6)
            np.testing.assert_allclose(self.read(right), self.read(left), atol=1e-6)
        self.select(right, left)
        bpy.ops.object.mode_set(mode='EDIT')
        self.assertEqual(bpy.ops.magic_fit.select_rejected(), {'FINISHED'})
        bpy.ops.object.mode_set(mode='OBJECT')
        self.assertFalse(any(vertex.select for vertex in right.data.vertices))
        # Edit Mode also edits the active mesh when it isn't selected; it still shares the solve.
        right.select_set(False)
        for vertex in right.data.vertices:
            vertex.select = True
        bpy.ops.object.mode_set(mode='EDIT')
        self.assertEqual(bpy.ops.magic_fit.select_rejected(), {'FINISHED'})
        bpy.ops.object.mode_set(mode='OBJECT')
        self.assertFalse(any(vertex.select for vertex in right.data.vertices))

    def test_protected_seams_masks_and_locked_groups(self):
        self.source()
        target = self.mesh('Target', self.v, self.f)
        self.weights(target, ['A', 'B'], np.array([[0.8, 0.2]] * 4 + [[0.3, 0.7]] * 4))
        target.vertex_groups['A'].lock_weight = True
        self.settings.seam_sync = True
        self.select(target)
        before_a = self.read(target, ['A']).copy()
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_array_equal(self.read(target, ['A']), before_a)
        self.assertNotEqual(self.read(target)[1, 0], self.read(target)[4, 0])
        target.vertex_groups['A'].lock_weight = False
        self.weights(target, ['TransferMask'], np.array([[0.0]] * 4 + [[0.5]] * 4))
        target.magic_fit_transfer.vertex_group = 'TransferMask'
        baseline = self.read(target).copy()
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_array_equal(self.read(target)[:4], baseline[:4])
        np.testing.assert_allclose(self.read(target)[5], 0.5 * baseline[5] + 0.5 * np.array([0.1, 0.9]), atol=1e-6)

    def test_standalone_inpaint_inversion_and_diagnostic(self):
        self.source()
        target = self.mesh('Target', self.v, self.f)
        self.weights(target, ['A', 'B'], np.array([[0.25, 0.75]] * 4 + [[0.9, 0.1]] * 4))
        self.weights(target, ['Inpaint'], np.array([[1.0]] * 4 + [[0.0]] * 4))
        target.magic_fit_transfer.inpaint_group = 'Inpaint'
        target.magic_fit_transfer.inpaint_group_invert = True
        self.settings.virtual_merge = True
        self.settings.seam_sync = True
        self.select(target)
        self.assertEqual(bpy.ops.magic_fit.inpaint_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(target), np.tile([0.25, 0.75], (8, 1)), atol=1e-6)
        bpy.ops.object.mode_set(mode='EDIT')
        self.assertEqual(bpy.ops.magic_fit.select_rejected(), {'FINISHED'})
        bpy.ops.object.mode_set(mode='OBJECT')
        self.assertFalse(any(v.select for v in target.data.vertices))
        # Split seams count as joined even with Virtual Merge off, so the part in the mask isn't rejected.
        self.settings.virtual_merge = False
        bpy.ops.object.mode_set(mode='EDIT')
        self.assertEqual(bpy.ops.magic_fit.select_rejected(), {'FINISHED'})
        bpy.ops.object.mode_set(mode='OBJECT')
        self.assertFalse(any(v.select for v in target.data.vertices))

    def test_inpaint_error_leaves_out_partial_reweight(self):
        # A loose part wholly in the Inpaint Mask, far from the rest, can't be inpainted. Partial Reweight changes
        # nothing for Inpaint, so the error doesn't suggest it.
        self.source()
        panel, panel_f = flat_grid(np.linspace(0, 1, 6), np.linspace(0, 1, 6))
        far, far_f = flat_grid(np.linspace(0, 1, 6), np.linspace(5, 6, 6))
        target = self.mesh('Target', np.vstack((panel, far)), np.vstack((panel_f, far_f + len(panel))))
        count = len(panel) + len(far)
        self.weights(target, ['A', 'B'], np.tile([0.25, 0.75], (count, 1)))
        self.weights(target, ['Inpaint'], (np.arange(count) >= len(panel)).astype(float)[:, None])
        target.magic_fit_transfer.inpaint_group = 'Inpaint'
        self.select(target)
        for partial in (False, True):
            self.settings.partial_reweight = partial
            with self.assertRaises(RuntimeError) as raised:
                bpy.ops.magic_fit.inpaint_weights()
            self.assertIn('No usable match for loose parts in Target', str(raised.exception))
            self.assertNotIn('Partial Reweight', str(raised.exception))

    def test_inpaint_uses_the_rest_pose_like_the_transfer(self):
        self.source()
        self.settings.use_deformed_target = True
        v, f = flat_grid(np.linspace(0, 1, 11), np.linspace(0, 0.5, 6))
        target = self.mesh('Target', v, f)
        left = (v[:, 0] < 0.5).astype(float)
        self.weights(target, ['Inpaint'], ((v[:, 0] > 0.25) & (v[:, 0] < 0.75)).astype(float)[:, None])
        target.magic_fit_transfer.inpaint_group = 'Inpaint'
        self.select(target)
        states = [(mod.name, mod.show_viewport) for mod in target.modifiers]
        results = []
        # Lifting the left half stretches the faces in the middle, but a pose mustn't change the result.
        for lift in (0, 0.3):
            for name in ('A', 'B'):
                if name in target.vertex_groups:
                    target.vertex_groups.remove(target.vertex_groups[name])
            self.weights(target, ['A', 'B'], np.column_stack([left, 1 - left]))
            self.rig.pose.bones['A'].location = (0, lift, 0)
            bpy.context.view_layer.update()
            self.assertEqual(bpy.ops.magic_fit.inpaint_weights(), {'FINISHED'})
            results.append(self.read(target))
        self.rig.pose.bones['A'].location = (0, 0, 0)
        np.testing.assert_allclose(results[1], results[0], atol=1e-6)
        self.assertEqual([(mod.name, mod.show_viewport) for mod in target.modifiers], states)

    def staged_pair(self, right_rig=True):
        left = self.mesh('Left', self.v[:4], self.f[:2])
        right = self.mesh('Right', self.v[4:], self.f[2:] - 4, rig=right_rig)
        self.weights(right, ['B', 'A'], np.tile([0.9, 0.1], (4, 1)))
        targets = []
        for obj, values in [(left, [0.8, 0.2]), (right, [0.1, 0.9])]:
            target = transfer.make_target(obj, bpy.context.evaluated_depsgraph_get(), self.settings)
            target['weights'] = np.tile(values, (4, 1))
            transfer.stage_weights(target, ['A', 'B'], [True, True])
            targets.append(target)
        return targets

    def test_cross_scope_and_unbound_palette(self):
        self.settings.seam_sync = True
        self.settings.apply_to_selected = True
        targets = self.staged_pair(right_rig=False)
        self.assertEqual(transfer.synchronize_targets(targets, self.settings, ['A', 'B'], self.rig), (0, 0, 0))
        self.settings.seam_sync_across_objects = True
        self.assertEqual(transfer.synchronize_targets(targets, self.settings, ['A', 'B'], self.rig), (2, 0, 0))
        transfer.write_targets(targets)
        np.testing.assert_array_equal(self.read(targets[0]['obj'])[[1, 3]], self.read(targets[1]['obj'])[[0, 2]])

    def test_incompatible_armatures_and_target_only_weights(self):
        self.settings.seam_sync = self.settings.seam_sync_across_objects = True
        self.settings.apply_to_selected = True
        targets = self.staged_pair()
        other = self.make_rig('OtherRig')
        targets[1]['obj'].modifiers[0].object = other
        self.assertEqual(transfer.synchronize_targets(targets, self.settings, ['A', 'B'], self.rig), (0, 0, 2))
        targets[1]['obj'].modifiers[0].object = self.rig
        self.weights(targets[1]['obj'], ['C'], np.tile([0.2], (4, 1)))
        transfer.stage_weights(targets[1], ['A', 'B'], [True, True])
        self.assertEqual(transfer.synchronize_targets(targets, self.settings, ['A', 'B'], self.rig), (0, 2, 0))
        transfer.write_targets(targets)
        np.testing.assert_allclose(self.read(targets[1]['obj'], ['C']), 0.2)

    def test_seams_use_rest_positions_and_world_transforms(self):
        self.settings.seam_sync = self.settings.seam_sync_across_objects = True
        self.settings.apply_to_selected = True
        targets = self.staged_pair()
        right = targets[1]['obj']
        # Different local coordinates and object transforms, same world seam.
        for vertex in right.data.vertices:
            vertex.co.x -= 3
        right.location.x = 3
        bpy.context.view_layer.update()
        transfer.write_targets(targets)
        self.rig.pose.bones['A'].scale = (2, 1, 1)
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        before = [util.get_obj_arrs_world(t['obj'].evaluated_get(depsgraph))[0] for t in targets]
        self.assertGreater(np.linalg.norm(before[0][1] - before[1][0]), 0.1)
        self.assertEqual(transfer.synchronize_targets(targets, self.settings, ['A', 'B'], self.rig), (2, 0, 0))
        transfer.write_targets(targets)
        bpy.context.view_layer.update()
        after = [util.get_obj_arrs_world(t['obj'].evaluated_get(bpy.context.evaluated_depsgraph_get()))[0]
                 for t in targets]
        np.testing.assert_allclose(after[0][[1, 3]], after[1][[0, 2]], atol=1e-6)

    def test_settings_defaults_and_reset(self):
        bpy.ops.magic_fit.reset_transfer_settings()
        self.assertTrue(self.settings.virtual_merge)
        self.assertTrue(self.settings.seam_sync)
        self.assertFalse(self.settings.seam_sync_across_objects)
        self.assertAlmostEqual(self.settings.seam_distance, 0.0001)
        self.assertFalse(self.settings.normalize_weights_after_transfer)
        self.assertFalse(self.settings.crotch_smoothing)
        # FFXIV models take 8 bones per vertex.
        self.assertTrue(self.settings.enforce_four_bone_limit)
        self.assertEqual(self.settings.num_limit_groups, 8)
        # The matching picks how to treat each part of the body by itself.
        for name in ('max_distance', 'inpaint_mode', 'crease_smoothing', 'crease_softness',
                     'max_normal_angle_difference', 'soft_normal_limit', 'flip_vertex_normal', 'smoothing_enable',
                     'smoothing_factor', 'smoothing_repeat'):
            self.assertNotIn(name, self.settings.bl_rna.properties, name)
        self.settings.virtual_merge = False
        self.settings.seam_sync = False
        self.settings.seam_sync_across_objects = True
        self.settings.seam_distance = 0.01
        self.settings.normalize_weights_after_transfer = True
        self.settings.crotch_smoothing = True
        self.settings.num_limit_groups = 4
        bpy.ops.magic_fit.reset_transfer_settings()
        self.assertFalse(self.settings.crotch_smoothing)
        self.assertEqual(self.settings.num_limit_groups, 8)
        self.assertTrue(self.settings.virtual_merge)
        self.assertTrue(self.settings.seam_sync)
        self.assertFalse(self.settings.seam_sync_across_objects)
        self.assertAlmostEqual(self.settings.seam_distance, 0.0001)
        self.assertFalse(self.settings.normalize_weights_after_transfer)

    def test_transfer_clears_deform_groups_the_body_lacks(self):
        self.source()
        obj = self.mesh('Target', self.v[:4], self.f[:2])
        self.weights(obj, ['A', 'C', 'D', 'Mask'], np.tile([.2, .5, .3, .5], (4, 1)))
        obj.vertex_groups['D'].lock_weight = True
        self.select(obj)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        # C is a bone the body has no weights for: a mod's skirt bone, say. Locked groups and groups
        # that aren't bones stay.
        np.testing.assert_allclose(self.read(obj, ['A', 'B']), np.tile([.9, .1], (4, 1)), atol=1e-6)
        np.testing.assert_allclose(self.read(obj, ['C', 'D', 'Mask']), np.tile([0, .3, .5], (4, 1)), atol=1e-6)
        # With a Transfer Mask, they fade out as far as the transfer reaches.
        self.weights(obj, ['C'], np.tile([.5], (4, 1)))
        obj.magic_fit_transfer.vertex_group = 'Mask'
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(obj, ['C']), .25, atol=1e-6)

    def test_transfer_keeps_the_active_group(self):
        # The groups the transfer adds don't switch the group Weight Paint shows.
        self.source()
        obj = self.mesh('Target', self.v[:4], self.f[:2])
        self.weights(obj, ['Mask', 'C'], np.tile([.5, .5], (4, 1)))
        obj.vertex_groups.active_index = obj.vertex_groups['Mask'].index
        self.select(obj)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        self.assertIn('B', obj.vertex_groups)
        self.assertEqual(obj.vertex_groups.active.name, 'Mask')

    def test_max_groups_count_the_old_and_locked_weights(self):
        self.source()
        obj = self.mesh('Target', self.v[:4], self.f[:2])
        self.weights(obj, ['C', 'D', 'E', 'Mask'], np.tile([.5, .3, .2, .5], (4, 1)))
        obj.magic_fit_transfer.vertex_group = 'Mask'
        self.settings.num_limit_groups = 3
        self.select(obj)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        # Half the body's A and B on half the old C, D and E would be five groups. The smallest fade
        # out and the others keep the total.
        bones = ['A', 'B', 'C', 'D', 'E']
        np.testing.assert_allclose(self.read(obj, bones), np.tile([.35, 0, .15, .05, 0], (4, 1)) / .55,
                                   atol=1e-6)
        np.testing.assert_allclose(self.read(obj, ['Mask']), .5, atol=1e-6)
        # Locked groups count against the limit and keep their weights.
        obj.magic_fit_transfer.vertex_group = ''
        self.weights(obj, ['D'], np.tile([.3], (4, 1)))
        obj.vertex_groups['D'].lock_weight = True
        self.settings.num_limit_groups = 2
        self.settings.normalize_weights_after_transfer = True
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(obj, bones), np.tile([.7, 0, 0, .3, 0], (4, 1)), atol=1e-6)

    def test_unrigged_target_loses_bone_groups_the_body_lacks(self):
        self.source()
        obj = self.mesh('Target', self.v[:4], self.f[:2], rig=False)
        self.weights(obj, ['A', 'C', 'Mask'], np.tile([.2, .5, .5], (4, 1)))
        self.select(obj)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        # C is a bone of the body's armature; Mask isn't a bone.
        np.testing.assert_allclose(self.read(obj, ['A', 'B', 'C', 'Mask']), np.tile([.9, .1, 0, .5], (4, 1)),
                                   atol=1e-6)

    def test_normalize_final_transfer_weights(self):
        obj = self.mesh('Target', self.v[:4], self.f[:2])
        self.weights(obj, ['Arm.L', 'Arm.R', 'Spine', 'Mask'],
                     np.tile([.2, .1, .2, .8], (4, 1)))
        target = transfer.make_target(obj, bpy.context.evaluated_depsgraph_get(), self.settings)
        target['weights'] = np.tile([.5, .1], (4, 1))
        transfer.stage_weights(target, ['Arm.L', 'Arm.R'], [True, True])
        target['write_vertices'][:2] = False
        self.settings.normalize_weights_after_transfer = True
        counts = transfer.postprocess_transfer_targets([target], self.settings, ['Arm.L', 'Arm.R'])
        self.assertEqual(counts, {'normalization_failed': 0})
        transfer.write_targets([target])
        # The touched vertices' deform weights are scaled to add up to 1. The other vertices and the
        # non-deform Mask group are left alone.
        deform = self.read(obj, ['Arm.L', 'Arm.R', 'Spine'])
        np.testing.assert_allclose(deform[2:], np.tile([.5, .1, .2], (2, 1)) / .8, atol=1e-6)
        np.testing.assert_allclose(deform[:2], np.tile([.2, .1, .2], (2, 1)), atol=1e-6)
        np.testing.assert_allclose(self.read(obj, ['Mask']), .8, atol=1e-6)

    def test_normalize_preserves_locked_values_and_reports_infeasible_vertices(self):
        obj = self.mesh('Target', self.v[:4], self.f[:2])
        self.weights(obj, ['Arm.L', 'Arm.R', 'Spine'], np.tile([.2, .2, .3], (4, 1)))
        for name in ['Arm.L', 'Arm.R', 'Spine']:
            obj.vertex_groups[name].lock_weight = True
        target = transfer.make_target(obj, bpy.context.evaluated_depsgraph_get(), self.settings)
        target['weights'] = np.tile([.9, .1], (4, 1))
        transfer.stage_weights(target, ['Arm.L', 'Arm.R'], [True, True])
        before = {name: values.copy() for name, values in target['final'].items()}
        self.settings.normalize_weights_after_transfer = True
        counts = transfer.postprocess_transfer_targets([target], self.settings, ['Arm.L', 'Arm.R'])
        self.assertEqual(counts['normalization_failed'], 4)
        for name, values in before.items():
            np.testing.assert_array_equal(target['final'][name], values)

    def test_normalize_repairs_writer_cutoff_residual(self):
        obj = self.mesh('Target', self.v[:4], self.f[:2])
        self.weights(obj, ['Arm.L', 'Arm.R', 'Spine'],
                     np.tile([.2, .2, 1e-8], (4, 1)))
        target = transfer.make_target(obj, bpy.context.evaluated_depsgraph_get(), self.settings)
        target['weights'] = np.tile([.6, .4], (4, 1))
        transfer.stage_weights(target, ['Arm.L', 'Arm.R'], [True, True])
        self.settings.normalize_weights_after_transfer = True
        counts = transfer.postprocess_transfer_targets([target], self.settings, ['Arm.L', 'Arm.R'])
        self.assertEqual(counts['normalization_failed'], 0)
        transfer.write_targets([target])
        deform = self.read(obj, ['Arm.L', 'Arm.R', 'Spine'])
        np.testing.assert_allclose(deform.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(deform[:, 2], 0)

    def test_shared_mesh_is_rejected_without_mutation(self):
        self.source()
        target = self.mesh('Target', self.v, self.f)
        linked = bpy.data.objects.new('Linked', target.data)
        bpy.context.collection.objects.link(linked)
        self.settings.seam_sync = True
        self.select(target)
        with self.assertRaises(RuntimeError):
            bpy.ops.magic_fit.transfer_weights()
        self.assertEqual(len(target.vertex_groups), 0)
        self.assertEqual(target.data, linked.data)

    RIGID_BONES = ('A', 'B', 'C', 'D', 'E', 'F')

    def rigid_scene(self, name='Target', offset=0.0):
        """A source whose weights run through bones A to F along x (bone k at x = 0.1 k), and a target
        lying on it over most of that, with finer faces on its left half."""
        v, f = flat_grid(np.linspace(0, 0.5, 26), np.linspace(0, 0.2, 5))
        if self.body is None:
            source = self.mesh('Source', v, f)
            position = v[:, 0] / 0.1
            values = np.clip(1.0 - np.abs(position[:, None] - np.arange(6)[None, :]), 0.0, 1.0)
            self.weights(source, self.RIGID_BONES, values)
            self.body = source
        xs = np.concatenate((np.linspace(0.05, 0.2, 16), np.linspace(0.23, 0.45, 5)))
        v, f = flat_grid(xs, np.linspace(0.05, 0.15, 4), 0.001 + offset)
        return self.mesh(name, v, f)

    def area_average(self, obj, values):
        vertices, triangles, _ = util.get_obj_arrs_world(obj)
        areas = transfer.vertex_areas(vertices, triangles)
        average = (areas[:, None] * values).sum(axis=0) / areas.sum()
        return average / average.sum()

    def test_rigid_gives_the_whole_mesh_one_set_of_weights(self):
        target = self.rigid_scene()
        self.select(target)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        loose = self.read(target, self.RIGID_BONES)
        self.assertGreater(np.ptp(loose, axis=0).max(), 0.5)  # an ordinary transfer varies across it
        expected = self.area_average(target, loose)

        for group in list(target.vertex_groups):
            target.vertex_groups.remove(group)
        target.magic_fit_transfer.rigid = True
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        rigid = self.read(target, self.RIGID_BONES)
        np.testing.assert_array_equal(rigid, np.tile(rigid[0], (len(rigid), 1)))  # exactly the same everywhere
        self.assertAlmostEqual(float(rigid[0].sum()), 1.0, places=5)
        np.testing.assert_allclose(rigid[0], expected, atol=1e-5)  # the area-weighted average

        # Posed, every vertex moves with the same blend of bones: one linear map for the whole mesh.
        for bone, angle in (('A', 0.4), ('C', -0.3), ('E', 0.2)):
            self.rig.pose.bones[bone].rotation_mode = 'XYZ'
            self.rig.pose.bones[bone].rotation_euler = (angle, 0.0, 0.0)
        bpy.context.view_layer.update()
        rest = np.array([v.co[:] for v in target.data.vertices])
        posed = np.array([v.co[:] for v in target.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices])
        homogeneous = np.column_stack((rest, np.ones(len(rest))))
        fit, *_ = np.linalg.lstsq(homogeneous, posed, rcond=None)
        self.assertLess(np.abs(homogeneous @ fit - posed).max(), 1e-5)

    def test_rigid_moves_each_piece_on_its_own(self):
        # Like the rings at both ends of a bra's straps: one Rigid mesh, two pieces far apart.
        self.rigid_scene()
        left, left_f = flat_grid(np.linspace(0.05, 0.15, 6), np.linspace(0.05, 0.15, 3), 0.001)
        right, right_f = flat_grid(np.linspace(0.3, 0.45, 6), np.linspace(0.05, 0.15, 3), 0.001)
        target = self.mesh('Rings', np.vstack((left, right)), np.vstack((left_f, right_f + len(left))))
        self.select(target)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        loose = self.read(target, self.RIGID_BONES)
        for group in list(target.vertex_groups):
            target.vertex_groups.remove(group)
        target.magic_fit_transfer.rigid = True
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        rigid = self.read(target, self.RIGID_BONES)
        vertices, triangles, _ = util.get_obj_arrs_world(target)
        areas = transfer.vertex_areas(vertices, triangles)
        for rows in (np.arange(len(left)), np.arange(len(left), len(left) + len(right))):
            np.testing.assert_array_equal(rigid[rows], np.tile(rigid[rows[0]], (len(rows), 1)))
            expected = (areas[rows, None] * loose[rows]).sum(axis=0) / areas[rows].sum()
            np.testing.assert_allclose(rigid[rows[0]], expected / expected.sum(), atol=1e-5)
        self.assertGreater(np.abs(rigid[0] - rigid[-1]).max(), 0.5)  # not one average for both

    def test_soft_rigid_bends_long_pieces_and_keeps_small_ones_whole(self):
        # A 40 cm strap along bones A to F and a 4 cm ring beside it, in one Rigid mesh.
        self.rigid_scene()
        strap, strap_f = flat_grid(np.linspace(0.05, 0.45, 41), np.linspace(0.05, 0.07, 2), 0.001)
        ring, ring_f = flat_grid(np.linspace(0.25, 0.29, 5), np.linspace(0.12, 0.16, 5), 0.001)
        target = self.mesh('Strap', np.vstack((strap, ring)), np.vstack((strap_f, ring_f + len(strap))))
        target.magic_fit_transfer.rigid = True
        self.select(target)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        rigid = self.read(target, self.RIGID_BONES)
        for group in list(target.vertex_groups):
            target.vertex_groups.remove(group)
        target.magic_fit_transfer.soft_rigid = True
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        soft = self.read(target, self.RIGID_BONES)
        strap_rows, ring_rows = np.arange(len(strap)), np.arange(len(strap), len(strap) + len(ring))
        # The ring is smaller than SOFT_REACH: one set of weights, as with Rigid.
        np.testing.assert_allclose(soft[ring_rows], rigid[ring_rows], atol=1e-6)
        # Rigid moves the whole strap as one; Soft follows the body along it, the ends far apart.
        self.assertLess(np.ptp(rigid[strap_rows], axis=0).max(), 1e-6)
        np.testing.assert_allclose(soft.sum(axis=1), 1.0, atol=1e-5)
        left, right = soft[strap_rows][strap[:, 0] < 0.06], soft[strap_rows][strap[:, 0] > 0.44]
        self.assertGreater(left[:, :3].sum(axis=1).min(), 0.95)
        self.assertGreater(right[:, 3:].sum(axis=1).min(), 0.95)
        # No steps along the strap: neighbours a centimeter apart differ no more than the body's own 0.1.
        order = np.argsort(strap[:, 0], kind='stable')[::2]
        self.assertLess(np.abs(np.diff(soft[strap_rows][order], axis=0)).max(), 0.1)

    def test_meshes_hold_onto_rigid_pieces(self):
        # A strap with a ring lying on its end: transferred together, the strap takes the ring's weights where it
        # touches it, keeps its own beyond the blend, and blends in between.
        strap = self.rigid_scene('Strap')
        self.settings.apply_to_selected = True
        self.select(strap)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        loose = self.read(strap, self.RIGID_BONES)
        for group in list(strap.vertex_groups):
            strap.vertex_groups.remove(group)
        v, f = flat_grid(np.linspace(0.385, 0.405, 3), np.linspace(0.07, 0.13, 3), 0.0015)
        ring = self.mesh('Ring', v, f)
        ring.magic_fit_transfer.rigid = True
        self.select(ring, strap)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        held, rigid = self.read(strap, self.RIGID_BONES), self.read(ring, self.RIGID_BONES)
        np.testing.assert_array_equal(rigid, np.tile(rigid[0], (len(rigid), 1)))

        points, _triangles, _ = util.get_obj_arrs_world(strap)
        outside = np.maximum(np.abs(points[:, :2] - [0.395, 0.1]) - [0.01, 0.03], 0.0)
        gap = np.hypot(np.linalg.norm(outside, axis=1), 0.0005)
        reach = transfer.HOLD_DISTANCE + transfer.HOLD_BLEND * min(np.hypot(0.02, 0.06), transfer.HOLD_SIZE_CAP)
        touching, far = gap <= transfer.HOLD_DISTANCE, gap > reach + 1e-3
        self.assertTrue(touching.any() and far.any())
        np.testing.assert_allclose(held[touching], np.tile(rigid[0], (touching.sum(), 1)), atol=1e-5)
        np.testing.assert_allclose(held[far], loose[far], atol=1e-6)
        between = ~touching & ~far
        self.assertGreater(np.abs(held[between] - loose[between]).max(), 0.05)
        np.testing.assert_allclose(held.sum(axis=1), 1.0, atol=1e-5)

    def test_a_large_rigid_piece_is_held_only_where_it_touches(self):
        # A 20 cm rigid band floating 5 mm over a strap, dipping onto it only at its far end: the strap holds it
        # there and nowhere else, like a dress touching an underbust band at its sides. The hold scales with the
        # piece only up to HOLD_SIZE_CAP, so neither its weights nor the strap's come from the whole strap.
        strap = self.rigid_scene('Strap')
        self.settings.apply_to_selected = True
        self.select(strap)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        loose = self.read(strap, self.RIGID_BONES)
        for group in list(strap.vertex_groups):
            strap.vertex_groups.remove(group)
        v, f = flat_grid(np.linspace(0.25, 0.45, 11), np.linspace(0.07, 0.13, 4), 0.006)
        v[v[:, 0] > 0.425, 2] = 0.0015
        band = self.mesh('Band', v, f)
        band.magic_fit_transfer.rigid = True
        self.select(band, strap)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        held, rigid = self.read(strap, self.RIGID_BONES), self.read(band, self.RIGID_BONES)
        self.assertGreater(np.hypot(0.2, 0.06), 2.0 * transfer.HOLD_SIZE_CAP)  # the cap is what limits it here
        points = util.get_obj_arrs_world(strap)[0]
        far = points[:, 0] < 0.29  # 16 cm and more from where the band touches
        self.assertTrue(far.any())
        np.testing.assert_allclose(held[far], loose[far], atol=1e-6)
        near = points[:, 0] > 0.43
        self.assertGreater(np.abs(held[near] - loose[near]).max(), 0.05)  # it still holds on there
        # The band moves as the strap around it, not the strap's far end (bone A, x < 0.1, 15 cm from the band).
        self.assertGreater(loose[points[:, 0] < 0.1, 0].max(), 0.4)
        self.assertEqual(float(rigid[0][0]), 0.0)

    def test_layers_on_a_held_mesh_stay_together(self):
        # A trim lying 1 mm over a strap, in the same mesh, near the ring the strap holds: it blends with the
        # strap, vertex for vertex, instead of keeping its own weights while the strap under it changes.
        self.rigid_scene()
        xs, ys = np.concatenate((np.linspace(0.05, 0.2, 16), np.linspace(0.23, 0.45, 5))), np.linspace(0.05, 0.15, 4)
        strap, strap_f = flat_grid(xs, ys, 0.001)
        trim, trim_f = flat_grid(xs[(xs > 0.22) & (xs < 0.35)], ys, 0.002)
        target = self.mesh('Strap', np.vstack((strap, trim)), np.vstack((strap_f, trim_f + len(strap))))
        v, f = flat_grid(np.linspace(0.385, 0.405, 3), np.linspace(0.07, 0.13, 3), 0.0015)
        ring = self.mesh('Ring', v, f)
        ring.magic_fit_transfer.rigid = True
        self.settings.apply_to_selected = True
        self.select(ring, target)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        weights = self.read(target, self.RIGID_BONES)
        from scipy.spatial import cKDTree
        under = cKDTree(strap).query(trim)[1]
        self.assertGreater(np.abs(weights[under] - self.read(self.body, self.RIGID_BONES)[:1]).max(), 0.0)
        np.testing.assert_allclose(weights[len(strap):], weights[under], atol=0.02)

    def test_the_hold_reaches_along_the_mesh(self):
        # A strap bent into a U: one arm holds the ring, the other comes back right next to it, a long way round
        # along the strap. Measured along the mesh, the hold doesn't reach the other arm, which keeps its weights.
        self.rigid_scene()
        v, f = flat_grid(np.concatenate((np.linspace(0.0, 0.2, 17), np.linspace(0.23, 0.45, 5))),
                         np.array([0.05, 0.083, 0.117, 0.15, 0.17, 0.21, 0.25]), 0.001)
        centre = v[f].mean(axis=1)
        f = f[~((centre[:, 0] > 0.0125) & (centre[:, 1] > 0.15) & (centre[:, 1] < 0.17))]
        target = self.mesh('Strap', v, f)
        self.settings.apply_to_selected = True
        self.select(target)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        loose = self.read(target, self.RIGID_BONES)
        for group in list(target.vertex_groups):
            target.vertex_groups.remove(group)
        ring_v, ring_f = flat_grid(np.linspace(0.385, 0.405, 3), np.linspace(0.07, 0.13, 3), 0.0015)
        ring = self.mesh('Ring', ring_v, ring_f)
        ring.magic_fit_transfer.rigid = True
        self.select(ring, target)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        held = self.read(target, self.RIGID_BONES)
        near_arm = v[:, 1] < 0.16
        other_arm = (v[:, 1] > 0.16) & (v[:, 0] > 0.3)  # 4 to 18 cm from the ring in a straight line
        self.assertGreater(np.abs(held[near_arm] - loose[near_arm]).max(), 0.05)
        np.testing.assert_allclose(held[other_arm], loose[other_arm], atol=1e-6)

    def test_split_seams_dont_join_other_parts_to_what_holds_a_rigid_piece(self):
        # A strap with a split seam (as UV seams make them) holds a ring, and a second strap in the same mesh lies
        # within the hold's reach without touching it: the ring moves as the first strap alone, with or without
        # the second.
        self.rigid_scene()
        ys = np.linspace(0.05, 0.15, 4)
        right, right_f = flat_grid(np.linspace(0.4, 0.45, 6), ys, 0.001)
        # The half whose seam column comes last goes second, so its copies of the seam are the strap's last
        # vertices: numbered as welded clusters, they would be the second strap's first ones.
        left, left_f = flat_grid(np.linspace(0.35, 0.4, 6), ys, 0.001)
        other, other_f = flat_grid(np.linspace(0.25, 0.32, 8), ys, 0.001)
        self.settings.apply_to_selected = True
        rigid = []
        for parts in (((right, right_f), (left, left_f)), ((right, right_f), (left, left_f), (other, other_f))):
            offsets = np.cumsum([0] + [len(v) for v, _f in parts])
            strap = self.mesh('Strap', np.vstack([v for v, _f in parts]),
                              np.vstack([f + offset for (_v, f), offset in zip(parts, offsets)]))
            v, f = flat_grid(np.linspace(0.385, 0.405, 3), np.linspace(0.07, 0.13, 3), 0.0015)
            ring = self.mesh('Ring', v, f)
            ring.magic_fit_transfer.rigid = True
            self.select(ring, strap)
            self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
            rigid.append(self.read(ring, self.RIGID_BONES)[0])
            bpy.data.objects.remove(strap)
            bpy.data.objects.remove(ring)
        np.testing.assert_allclose(rigid[1], rigid[0], atol=1e-6)

    def test_rigid_weights_average_by_area_and_drop_what_rounds_away(self):
        values = np.array([[0.6, 0.399, 0.001, 0.5], [0.8, 0.199, 0.001, 0.5]])
        movable = np.array([True, True, True, False])
        shares = transfer.rigid_weights(values, [3.0, 1.0], movable)
        # Weighted 3:1, and the 0.001 (under half a step of 8-bit weights) dropped.
        np.testing.assert_allclose(shares, np.array([0.65, 0.349, 0.0]) / 0.999, atol=1e-9)
        np.testing.assert_allclose(transfer.rigid_weights(values, [0.0, 0.0], movable),
                                   np.array([0.7, 0.299, 0.0]) / 0.999, atol=1e-9)
        np.testing.assert_allclose(transfer.rigid_weights(values, [1.0, 1.0], movable, limit=1), [1.0, 0.0, 0.0])
        self.assertIsNone(transfer.rigid_weights(np.zeros((2, 3)), [1.0, 1.0], np.ones(3, bool)))

    def test_rigid_respects_max_groups_and_locked_groups(self):
        target = self.rigid_scene()
        target.magic_fit_transfer.rigid = True
        self.settings.num_limit_groups = 2
        self.select(target)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        rigid = self.read(target, self.RIGID_BONES)
        self.assertEqual(np.count_nonzero(rigid[0]), 2)
        np.testing.assert_array_equal(rigid, np.tile(rigid[0], (len(rigid), 1)))
        self.assertAlmostEqual(float(rigid[0].sum()), 1.0, places=5)

        self.settings.num_limit_groups = 8
        count = len(target.data.vertices)
        spine = np.linspace(0.0, 0.3, count)
        for group in list(target.vertex_groups):
            target.vertex_groups.remove(group)
        self.weights(target, ['Spine'], spine[:, None])
        target.vertex_groups['Spine'].lock_weight = True
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(target, ['Spine'])[:, 0], spine, atol=1e-6)
        rest = self.read(target, self.RIGID_BONES)
        shares = rest / rest.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(shares, np.tile(shares[0], (count, 1)), atol=1e-6)
        np.testing.assert_allclose(rest.sum(axis=1) + spine, 1.0, atol=1e-5)

    def test_rigid_is_per_mesh_with_apply_to_selected(self):
        rigid = self.rigid_scene('Buckle')
        # Farther from the buckle than HOLD_DISTANCE, so the strap doesn't hold onto it.
        loose = self.rigid_scene('Strap', offset=0.005)
        rigid.magic_fit_transfer.rigid = True
        self.settings.apply_to_selected = True
        self.select(rigid, loose)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        self.assertLess(np.ptp(self.read(rigid, self.RIGID_BONES), axis=0).max(), 1e-7)
        self.assertGreater(np.ptp(self.read(loose, self.RIGID_BONES), axis=0).max(), 0.5)

    def test_non_deform_group_is_not_used_from_other_rig(self):
        # A group can be a bone on one target but an unrelated mask on another.
        self.settings.seam_sync = True
        first = self.mesh('First', self.v, self.f)
        second = self.mesh('Second', self.v + [0, 0, 3], self.f)
        other = self.make_rig('Other')
        other.data.bones['C'].use_deform = False
        second.modifiers[0].object = other
        targets = []
        for obj in [first, second]:
            self.weights(obj, ['C'], np.tile([0.4], (8, 1)))
            target = transfer.make_target(obj, bpy.context.evaluated_depsgraph_get(), self.settings)
            target['weights'] = np.tile([0.8, 0.2, 0.4], (8, 1))
            transfer.stage_weights(target, ['A', 'B', 'C'], [True] * 3)
            targets.append(target)
        transfer.synchronize_targets(targets, self.settings, ['A', 'B'], self.rig)
        transfer.write_targets(targets)
        np.testing.assert_allclose(self.read(second, ['C']), 0.4)


class CreaseSmoothingTests(TransferScene, unittest.TestCase):
    """How Weight Transfer trusts its matches: copied where the mesh lies on the body, blended where it bridges
    a crease, hems, fingers and the pose left out."""

    def crease_scene(self, gusset=False, tight=False):
        """A V-shaped groove weighted to bones L and R, and a narrow strap lying in it. With `gusset`, a
        wider piece instead that lies on both walls and bridges the bottom of the groove; with `tight` too, it
        follows the walls down into the groove instead."""
        data = bpy.data.armatures.new('CreaseRig')
        rig = bpy.data.objects.new('CreaseRig', data)
        bpy.context.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        for name, x in (('L', -0.3), ('R', 0.3)):
            bone = data.edit_bones.new(name)
            bone.head = (x, 0, 0.03)
            bone.tail = (x, 0, 0.13)
        bpy.ops.object.mode_set(mode='OBJECT')
        rig.select_set(False)

        def quads(columns, rows):
            index = np.arange(columns * rows).reshape(columns, rows)
            return [[index[i, j], index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]]
                    for i in range(columns - 1) for j in range(rows - 1)]

        def rigged(name, v, f):
            obj = self.mesh(name, v, f, rig=False)
            obj.modifiers.new('Armature', 'ARMATURE').object = rig
            return obj

        gx, gy = np.meshgrid(np.linspace(-0.1, 0.1, 21), np.linspace(-0.1, 0.1, 11), indexing='ij')
        # The walls rise at 45 degrees on both sides of x == 0.
        source = rigged('Source', np.column_stack([gx.ravel(), gy.ravel(), np.abs(gx.ravel())]), quads(21, 11))
        side = np.sign(gx.ravel())
        self.weights(source, ['L', 'R'], np.column_stack([np.where(side < 0, 1, np.where(side > 0, 0, .5)),
                                                          np.where(side > 0, 1, np.where(side < 0, 0, .5))]))
        self.body = source
        if gusset:
            # 1 mm above the walls, and flat across the groove where they're less than 2 cm high.
            sx, sy = np.meshgrid(np.linspace(-0.05, 0.05, 26), np.linspace(-0.06, 0.06, 13), indexing='ij')
            height = np.maximum(np.abs(sx.ravel()), 0.0 if tight else 0.02) + 0.001
            strap = rigged('Gusset', np.column_stack([sx.ravel(), sy.ravel(), height]), quads(26, 13))
        else:
            sx, sy = np.meshgrid(np.linspace(-0.012, 0.012, 7), np.linspace(-0.06, 0.06, 13), indexing='ij')
            strap = rigged('Strap', np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, 0.03)]),
                           quads(7, 13))
        self.select(strap)
        return rig, strap, sx.ravel()

    def posed(self, obj):
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        return np.array([vertex.co[:] for vertex in mesh.vertices])

    def copied(self, obj):
        """The weights of the body (L and R) at the closest points of ``obj``: what copying them gives."""
        targets, _groups = operators.match_objects(bpy.context, self.settings, self.body, [obj])
        return targets[0]['weights'][:, [self.body.vertex_groups[name].index for name in ('L', 'R')]]

    def test_strap_in_a_crease_does_not_twist(self):
        rig, strap, x = self.crease_scene()
        # The walls are 45 degrees off the strap. Copying them, like a strap hugging the walls of a cleft,
        # lets each edge follow its own wall.
        copied = self.copied(strap)
        normals, gaps = {}, {}
        for label in ('copied', 'transferred'):
            for pose_bone in rig.pose.bones:
                pose_bone.scale = (1, 1, 1)
            bpy.context.view_layer.update()
            if label == 'copied':
                self.weights(strap, ['L', 'R'], copied)
            else:
                self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
            weights = self.read(strap, ['L', 'R'])
            np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-5)
            gaps[label] = abs(weights[x == x.min(), 0].mean() - weights[x == x.max(), 0].mean())
            # Growing both sides of the groove pushes its walls past each other. A strap switching sides
            # across its width turns inside out.
            for pose_bone in rig.pose.bones:
                pose_bone.scale = (2, 2, 2)
            bpy.context.view_layer.update()
            posed = self.posed(strap)
            normals[label] = [np.cross(posed[p.vertices[1]] - posed[p.vertices[0]],
                                       posed[p.vertices[2]] - posed[p.vertices[0]])[2]
                              for p in strap.data.polygons]
        self.assertGreater(gaps['copied'], 0.3)
        self.assertLess(gaps['transferred'], gaps['copied'] / 2)
        self.assertTrue(any(z < 0 for z in normals['copied']))
        self.assertTrue(all(z > 0 for z in normals['transferred']))

    def test_strip_wedged_in_a_cleft_takes_both_sides(self):
        """A flat strip deep in a narrow cleft between steep walls (80 degrees, a butt cleft), 1.5 mm off its
        middle, so that one edge touches its wall. Both walls meet it nearly edge-on."""
        data = bpy.data.armatures.new('CleftRig')
        rig = bpy.data.objects.new('CleftRig', data)
        bpy.context.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode='EDIT')
        for name, x in (('L', -0.3), ('R', 0.3)):
            bone = data.edit_bones.new(name)
            bone.head, bone.tail = (x, 0, 0.03), (x, 0, 0.13)
        bpy.ops.object.mode_set(mode='OBJECT')
        gx, gy = np.meshgrid(np.linspace(-0.02, 0.02, 41), np.linspace(-0.1, 0.1, 11), indexing='ij')
        index = np.arange(gx.size).reshape(gx.shape)
        quads = np.column_stack([index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(),
                                 index[:-1, 1:].ravel()])
        steep = np.tan(np.radians(80))
        source = self.mesh('Source', np.column_stack([gx.ravel(), gy.ravel(), steep * np.abs(gx.ravel())]), quads,
                           rig=False)
        source.modifiers.new('Armature', 'ARMATURE').object = rig
        side = np.sign(gx.ravel())
        self.weights(source, ['L', 'R'], np.column_stack([np.where(side < 0, 1, np.where(side > 0, 0, .5)),
                                                          np.where(side > 0, 1, np.where(side < 0, 0, .5))]))
        self.body = source
        # The cleft is 14 mm wide where the strip lies; the strip is 11 mm wide.
        height = 0.007 * steep
        sx, sy = np.meshgrid(np.linspace(-0.004, 0.007, 12), np.linspace(-0.05, 0.05, 11), indexing='ij')
        index = np.arange(sx.size).reshape(sx.shape)
        strip = self.mesh('Strip', np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, height)]),
                          np.column_stack([index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(),
                                           index[:-1, 1:].ravel()]), rig=False)
        strip.modifiers.new('Armature', 'ARMATURE').object = rig
        self.select(strip)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        weights = self.read(strip, ['L', 'R'])
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-5)
        # It moves with both sides alike instead of drifting after the wall one edge touches.
        self.assertLess(abs(weights[:, 0].mean() - weights[:, 1].mean()), 0.1)

    def test_plain_transfer_balances_but_does_not_lift(self):
        self.crease_scene()
        with patch.object(transfer, 'lift_buried') as lift, \
                patch.object(transfer, 'balance_sides', wraps=transfer.balance_sides) as balance:
            self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        lift.assert_not_called()
        balance.assert_called()

    def test_bridge_blends_but_what_lies_on_the_body_follows_it(self):
        rig, gusset, x = self.crease_scene(gusset=True)
        bone = rig.pose.bones['L']
        bone.rotation_mode = 'XYZ'
        rest = np.array([vertex.co[:] for vertex in gusset.data.vertices])
        edges = np.array([edge.vertices[:] for edge in gusset.data.edges])
        row = np.flatnonzero(np.isclose(rest[:, 1], 0))
        row = row[np.argsort(rest[row, 0])]
        copied = self.copied(gusset)
        stretch = {}
        for label in ('copied', 'transferred'):
            bone.rotation_euler = (0, 0, 0)
            bpy.context.view_layer.update()
            if label == 'copied':
                self.weights(gusset, ['L', 'R'], copied)
            else:
                self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
            weights = self.read(gusset, ['L', 'R'])
            np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-5)
            # Away from the groove, the gusset lies on the walls and follows them.
            far = np.abs(x) > 0.04
            np.testing.assert_allclose(weights[far & (x < 0)], np.tile([1, 0], (np.count_nonzero(far & (x < 0)), 1)),
                                       atol=0.02)
            np.testing.assert_allclose(weights[far & (x > 0)], np.tile([0, 1], (np.count_nonzero(far & (x > 0)), 1)),
                                       atol=0.02)
            if label == 'transferred':
                # Across the groove, both sides blend gradually and evenly...
                profile = weights[row, 0]
                self.assertTrue(np.all(np.diff(profile) <= 1e-4))
                self.assertLess(-np.diff(profile).min(), 0.2)
                np.testing.assert_allclose(profile + profile[::-1], 1, atol=0.05)
                # ...trusting the walls where the gusset lies on them and not where it bridges the groove.
                targets, _groups = operators.match_objects(bpy.context, self.settings, self.body, [gusset])
                trust = targets[0]['confidence']
                self.assertGreater(trust[(np.abs(x) > 0.03) & (np.abs(rest[:, 1]) < 0.03)].min(), 0.9)
                self.assertLess(trust[(np.abs(x) < 0.015) & (np.abs(rest[:, 1]) < 0.02)].max(), 0.1)
            # Turning one wall drags its side along. Where the weights switch sides abruptly, the edges
            # across the switch stretch much further.
            bone.rotation_euler = (0, np.radians(20), 0)
            bpy.context.view_layer.update()
            posed = self.posed(gusset)
            stretch[label] = (np.linalg.norm(posed[edges[:, 1]] - posed[edges[:, 0]], axis=1)
                              / np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)).max()
        bone.rotation_euler = (0, 0, 0)
        self.assertLess(stretch['transferred'], stretch['copied'] / 3)

    def pose_left(self, rig, degrees=10):
        """Swing bone L of ``rig`` about its z axis, which moves the left wall of the crease off the gusset."""
        bone = rig.pose.bones['L']
        bone.rotation_mode = 'XYZ'
        bone.rotation_euler = (0, 0, np.radians(degrees))
        bpy.context.view_layer.update()

    def modifier_states(self, *objects):
        return [(obj.name, mod.name, mod.show_viewport) for obj in objects for mod in obj.modifiers]

    def test_what_counts_as_a_pose(self):
        from magic_fit.cplus import rig as cplus_rig
        rig, _gusset, _x = self.crease_scene(gusset=True)
        self.settings.use_deformed_source = True
        # Pose is off unless asked for.
        self.assertFalse(self.settings.use_pose)
        self.settings.use_pose = True
        self.assertFalse(operators._posed(self.settings, self.body))
        bone = rig.pose.bones['L']
        # A scaled bone is a pose, and so is one a constraint turns.
        bone.scale = (1.5, 1.5, 1.5)
        bpy.context.view_layer.update()
        self.assertTrue(operators._posed(self.settings, self.body))
        self.settings.use_pose = False
        self.assertFalse(operators._posed(self.settings, self.body))
        self.settings.use_pose = True
        bone.scale = (1, 1, 1)
        turn = bpy.data.objects.new('Turn', None)
        bpy.context.collection.objects.link(turn)
        turn.rotation_euler = (0, 0.3, 0)
        constraint = bone.constraints.new('COPY_ROTATION')
        constraint.target = turn
        bpy.context.view_layer.update()
        self.assertEqual(bone.matrix_basis, bone.matrix_basis.Identity(4))
        self.assertTrue(operators._posed(self.settings, self.body))
        # Not shown: the armature in its rest position, or the body's modifier off.
        rig.data.pose_position = 'REST'
        bpy.context.view_layer.update()
        self.assertFalse(operators._posed(self.settings, self.body))
        rig.data.pose_position = 'POSE'
        self.body.modifiers[0].show_viewport = False
        bpy.context.view_layer.update()
        self.assertFalse(operators._posed(self.settings, self.body))
        self.body.modifiers[0].show_viewport = True
        bpy.context.view_layer.update()
        self.assertTrue(operators._posed(self.settings, self.body))
        # The Transfer's report says so.
        self.assertEqual(operators._transferred(self.settings, self.body, 2),
                         f"Weights transferred from {self.body.name} to 2 object(s), matched in the body's pose")
        # Nor without Use Deformed Body, nor with With Customize+.
        self.settings.use_deformed_source = False
        self.assertFalse(operators._posed(self.settings, self.body))
        self.settings.use_deformed_source = True
        self.settings.use_cplus = True
        self.assertFalse(operators._posed(self.settings, self.body))
        self.settings.use_cplus = False
        self.assertFalse(operators._posed(self.settings, None))
        # The Customize+ preview shows the pose through its rig, with the same modifiers on afterwards.
        fake = bpy.data.objects.new('C+ CreaseRig', rig.data.copy())
        bpy.context.collection.objects.link(fake)
        fake.parent = rig
        fake[cplus_rig.MARK] = '{}'
        bpy.context.view_layer.update()
        self.assertEqual(cplus_rig.connect(rig, fake), 2)
        states = self.modifier_states(self.body)
        self.assertTrue(operators._posed(self.settings, self.body))
        self.assertEqual(self.modifier_states(self.body), states)
        rig.data.pose_position = 'REST'
        bpy.context.view_layer.update()
        self.assertFalse(operators._posed(self.settings, self.body))
        self.assertEqual(operators._transferred(self.settings, self.body, 2),
                         f'Weights transferred from {self.body.name} to 2 object(s)')

    def test_without_use_deformed_body_it_warns_what_the_shape_keys_and_modifiers_change(self):
        rig, _gusset, _x = self.crease_scene(gusset=True)
        self.settings.use_deformed_source = False
        # A pose isn't a change: the body's Armature modifier doesn't count.
        self.pose_left(rig, 30)
        self.assertIsNone(operators._unshaped(bpy.context, self.body))
        self.body.shape_key_add(name='Basis')
        key = self.body.shape_key_add(name='Bigger')
        key.data[0].co.z += 0.02
        key.value = 1
        bpy.context.view_layer.update()
        name = self.body.name
        self.assertEqual(operators._unshaped(bpy.context, self.body),
                         f"Use Deformed Body is off, so the weights came from '{name}' without its shape keys "
                         "and modifiers. They move it up to 20 mm")
        edit = self.body.modifiers.new('Drop L', 'VERTEX_WEIGHT_EDIT')
        edit.vertex_group = 'L'
        edit.use_remove = True
        edit.remove_threshold = 1.01
        bpy.context.view_layer.update()
        dropped = sum(1 for v in self.body.data.vertices
                      for g in v.groups if self.body.vertex_groups[g.group].name == 'L' and g.weight > 0.01)
        self.assertGreater(dropped, 0)
        self.assertTrue(operators._unshaped(bpy.context, self.body).endswith(
            f"They move it up to 20 mm and change the weights of {dropped} vertices"))
        # Nothing switched for good, and the transfer still runs.
        self.assertTrue(all(mod.show_viewport for mod in self.body.modifiers))
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})

    def test_a_pose_counts_with_the_customize_plus_preview_on(self):
        from magic_fit.cplus import rig as cplus_rig
        rig, gusset, _x = self.crease_scene(gusset=True)
        self.settings.use_deformed_source = True
        self.settings.use_deformed_target = True
        self.settings.use_pose = True
        # Without weights the gusset stays where it is in the pose, for both transfers.
        gusset.vertex_groups.clear()
        self.pose_left(rig)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        posed = self.read(gusset, ['L', 'R'])
        gusset.vertex_groups.clear()
        fake = bpy.data.objects.new('C+ CreaseRig', rig.data.copy())
        bpy.context.collection.objects.link(fake)
        fake.parent = rig
        fake[cplus_rig.MARK] = '{}'
        bpy.context.view_layer.update()
        self.assertEqual(cplus_rig.connect(rig, fake), 2)
        fake.pose.bones['L'].scale = (1.4, 1.4, 1.4)
        bpy.context.view_layer.update()
        states = self.modifier_states(self.body, gusset)
        targets, _groups = operators.match_objects(bpy.context, self.settings, self.body, [gusset])
        self.assertNotIn('mirror', targets[0])
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(gusset, ['L', 'R']), posed, atol=1e-6)
        self.assertEqual(self.modifier_states(self.body, gusset), states)

    def test_bound_meshes_match_in_the_rest_pose_without_a_pose_shown(self):
        rig, gusset, _x = self.crease_scene(gusset=True)
        self.settings.use_deformed_source = True
        self.settings.use_deformed_target = True
        self.settings.use_pose = True
        targets, _groups = operators.match_objects(bpy.context, self.settings, self.body, [gusset])
        # Matched in the rest pose: with the frame balance_sides mirrors across.
        self.assertIn('mirror', targets[0])
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        rest = self.read(gusset, ['L', 'R'])
        # A pose stored but not shown changes nothing.
        self.pose_left(rig, 35)
        rig.data.pose_position = 'REST'
        bpy.context.view_layer.update()
        states = self.modifier_states(self.body, gusset)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_array_equal(self.read(gusset, ['L', 'R']), rest)
        self.assertEqual(self.modifier_states(self.body, gusset), states)

    def test_bound_meshes_match_in_the_pose_the_body_shows(self):
        rig, gusset, _x = self.crease_scene(gusset=True)
        self.settings.use_deformed_source = True
        self.settings.use_deformed_target = True
        self.settings.use_pose = True
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        rest = self.read(gusset, ['L', 'R'])
        # Without weights the gusset stays where it is in the pose, like an unbound copy of it.
        gusset.vertex_groups.clear()
        loose = self.mesh('Loose', [v.co[:] for v in gusset.data.vertices],
                          [p.vertices[:] for p in gusset.data.polygons], rig=False)
        self.pose_left(rig)
        states = self.modifier_states(self.body, gusset)
        targets, _groups = operators.match_objects(bpy.context, self.settings, self.body, [gusset])
        self.assertNotIn('mirror', targets[0])
        results = {}
        for obj in (loose, gusset):
            self.select(obj)
            self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
            results[obj.name] = self.read(obj, ['L', 'R'])
        np.testing.assert_allclose(results[gusset.name], results[loose.name], atol=1e-6)
        self.assertGreater(np.abs(results[gusset.name] - rest).max(), 0.1)
        self.assertEqual(self.modifier_states(self.body, gusset), states)

    def test_a_pose_needs_the_pose_setting(self):
        rig, gusset, _x = self.crease_scene(gusset=True)
        self.settings.use_deformed_source = True
        self.settings.use_deformed_target = True
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        rest = self.read(gusset, ['L', 'R'])
        self.pose_left(rig)
        states = self.modifier_states(self.body, gusset)
        targets, _groups = operators.match_objects(bpy.context, self.settings, self.body, [gusset])
        self.assertIn('mirror', targets[0])
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_array_equal(self.read(gusset, ['L', 'R']), rest)
        self.assertEqual(self.modifier_states(self.body, gusset), states)

    def test_a_pose_needs_use_deformed_body(self):
        rig, gusset, _x = self.crease_scene(gusset=True)
        self.settings.use_deformed_target = True
        self.settings.use_pose = True
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        rest = self.read(gusset, ['L', 'R'])
        self.pose_left(rig)
        states = self.modifier_states(self.body, gusset)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_array_equal(self.read(gusset, ['L', 'R']), rest)
        self.assertEqual(self.modifier_states(self.body, gusset), states)

    def test_a_pose_does_not_count_with_customize_plus(self):
        from magic_fit.cplus import rig as cplus_rig
        rig, gusset, _x = self.crease_scene(gusset=True)
        self.settings.use_deformed_source = True
        self.settings.use_deformed_target = True
        self.settings.use_pose = True
        self.settings.use_cplus = True
        fake = bpy.data.objects.new('C+ CreaseRig', rig.data.copy())
        bpy.context.collection.objects.link(fake)
        fake.parent = rig
        fake[cplus_rig.MARK] = '{}'
        bpy.context.view_layer.update()
        self.assertEqual(cplus_rig.connect(rig, fake), 2)
        fake.pose.bones['L'].scale = (1.4, 1.4, 1.4)
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        rest = self.read(gusset, ['L', 'R'])
        self.pose_left(rig)
        states = self.modifier_states(self.body, gusset)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_array_equal(self.read(gusset, ['L', 'R']), rest)
        self.assertEqual(self.modifier_states(self.body, gusset), states)

    def test_inpaint_matches_in_the_pose_like_the_transfer(self):
        rig, gusset, x = self.crease_scene(gusset=True)
        self.settings.use_deformed_source = True
        self.settings.use_deformed_target = True
        self.settings.use_pose = True
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        self.weights(gusset, ['Inpaint'], (np.abs(x) < 0.02).astype(float)[:, None])
        gusset.magic_fit_transfer.inpaint_group = 'Inpaint'
        base = np.array([vertex.co[:] for vertex in gusset.data.vertices])
        self.pose_left(rig)
        shown = self.posed(gusset)
        self.assertGreater(np.abs(shown - base).max(), 0.01)
        states = self.modifier_states(self.body, gusset)
        original, made = transfer.make_target, []

        def make(*args):
            made.append(original(*args))
            return made[-1]
        # Matched as shown in the pose, and in the rest pose without Use Deformed Body.
        for deformed, expected in ((True, shown), (False, base)):
            self.settings.use_deformed_source = deformed
            with patch.object(transfer, 'make_target', side_effect=make):
                self.assertEqual(bpy.ops.magic_fit.inpaint_weights(), {'FINISHED'})
            np.testing.assert_allclose(made[-1]['vertices'], expected, atol=1e-6)
            self.assertEqual(self.modifier_states(self.body, gusset), states)

    def test_customize_plus_is_left_out(self):
        from magic_fit.cplus import rig as cplus_rig
        rig, gusset, _x = self.crease_scene(gusset=True)
        self.settings.use_deformed_source = True
        self.settings.use_deformed_target = True
        # An unbound copy of the gusset, matched against the body as displayed.
        loose = self.mesh('Loose', [v.co[:] for v in gusset.data.vertices],
                          [p.vertices[:] for p in gusset.data.polygons], rig=False)
        results = {}
        for label, cplus in (('plain', False), ('cplus', True)):
            if cplus:
                fake = bpy.data.objects.new('C+ CreaseRig', rig.data.copy())
                bpy.context.collection.objects.link(fake)
                fake.parent = rig
                fake[cplus_rig.MARK] = '{}'
                bpy.context.view_layer.update()
                self.assertEqual(cplus_rig.connect(rig, fake), 2)
                fake.pose.bones['L'].scale = (2, 2, 2)
                bpy.context.view_layer.update()
                states = [(mod.name, mod.show_viewport) for mod in self.body.modifiers]
            for obj in (gusset, loose):
                self.select(obj)
                self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
                results[label, obj.name] = self.read(obj, ['L', 'R'])
            if cplus:
                self.assertEqual([(mod.name, mod.show_viewport) for mod in self.body.modifiers], states)
        for name in (gusset.name, loose.name):
            np.testing.assert_allclose(results['cplus', name], results['plain', name], atol=1e-6)

    def test_split_seams_get_the_same_weights(self):
        _rig, gusset, x = self.crease_scene(gusset=True)
        # Cut the gusset into two loose parts along a column of vertices off the middle.
        rest = np.array([vertex.co[:] for vertex in gusset.data.vertices])
        faces = [list(p.vertices) for p in gusset.data.polygons]
        cut = np.unique(x)[8]
        right = rest[:, 0] >= cut - 1e-9
        copies = {int(i): len(rest) + k for k, i in enumerate(np.flatnonzero(np.isclose(rest[:, 0], cut)))}
        vertices = np.vstack([rest, rest[list(copies)]])
        split = [[copies.get(i, i) if all(right[j] for j in face) else i for i in face] for face in faces]
        target = self.mesh('Split', vertices, split, rig=False)
        target.modifiers.new('Armature', 'ARMATURE').object = gusset.modifiers[0].object
        self.select(target)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        weights = self.read(target, ['L', 'R'])
        pairs = np.array(list(copies.items()))
        np.testing.assert_allclose(weights[pairs[:, 0]], weights[pairs[:, 1]], atol=1e-6)

    def crotch_scene(self, inside_out=False):
        """A strip 2 mm under a plate weighted to bone A, its edges turned up between the plate and two walls
        1 mm away, weighted mostly to B and C, which touch them from outside: a leotard's crotch between the
        thighs. Returns the strip and which of its vertices lie along the walls."""
        ys = np.linspace(-0.03, 0.03, 7)

        def sheet(points, reverse=False):
            # The cross-section ``points`` (x, z) swept along y, facing y cross the way it runs.
            vertices = np.array([[x, y, z] for x, z in points for y in ys])
            index = np.arange(len(vertices)).reshape(len(points), len(ys))
            faces = np.array([[index[i, j], index[i, j + 1], index[i + 1, j + 1], index[i + 1, j]]
                              for i in range(len(points) - 1) for j in range(len(ys) - 1)])
            return vertices, faces[:, ::-1] if reverse else faces

        # The plate faces down, the walls face each other.
        pieces = [sheet([(x, 0.0) for x in np.linspace(-0.01, 0.01, 5)]),
                  sheet([(-0.0125, z) for z in np.linspace(-0.02, 0.006, 6)]),
                  sheet([(0.0125, z) for z in np.linspace(0.006, -0.02, 6)])]
        offsets = np.cumsum([0] + [len(v) for v, _f in pieces])
        body = self.mesh('Body', np.vstack([v for v, _f in pieces]),
                         np.vstack([f + offset for (_v, f), offset in zip(pieces, offsets)]))
        part = np.repeat(np.arange(3), [len(v) for v, _f in pieces])
        self.weights(body, ['A', 'B', 'C'], np.column_stack([np.where(part == 0, 1, 0.4), (part == 1) * 0.6,
                                                              (part == 2) * 0.6]))
        self.body = body
        # The strip faces away from the plate and toward the walls.
        rest, faces = sheet([(-0.0115, 0.002), (-0.0115, 0.0)] + [(x, -0.002) for x in np.linspace(-0.0115, 0.0115, 7)]
                            + [(0.0115, 0.0), (0.0115, 0.002)], reverse=inside_out)
        strip = self.mesh('Strip', rest, faces)
        self.select(strip)
        return strip, np.isclose(np.abs(rest[:, 0]), 0.0115)

    def test_skin_touching_the_mesh_from_outside_isnt_matched(self):
        for inside_out in (False, True):
            self.setUp()
            strip, edges = self.crotch_scene(inside_out)
            self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
            weights = self.read(strip, ['A', 'B', 'C'])
            # The edges take the weights of the plate the strip lies under, not of the walls pressing on
            # them, whichever way round the strip's triangles are.
            self.assertLess(weights[edges, 1:].max(), 0.15, inside_out)
            self.assertGreater(weights[edges, 0].min(), 0.85, inside_out)

    def test_glove_fingers_keep_their_own_weights(self):
        """Two fingers 1 mm apart, index and middle, in a glove whose fingers are loose parts 1.5 mm off them,
        pressed into each other between the fingers."""
        fingers = ['j_hito_a_l', 'j_naka_a_l']

        def rig():
            data = bpy.data.armatures.new('Hand')
            obj = bpy.data.objects.new('Hand', data)
            bpy.context.collection.objects.link(obj)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode='EDIT')
            for name, x in zip(fingers, (-0.0075, 0.0075)):
                bone = data.edit_bones.new(name)
                bone.head, bone.tail = (x, 0, 0), (x, 0.06, 0)
            bpy.ops.object.mode_set(mode='OBJECT')
            return obj

        def rigged(name, v, f, armature):
            obj = self.mesh(name, v, f, rig=False)
            obj.modifiers.new('Armature', 'ARMATURE').object = armature
            return obj

        def tube(cx, radius, sides=16, rings=13):
            angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)
            vertices = [[cx + radius * np.cos(a), y, radius * np.sin(a)] for y in np.linspace(0, 0.06, rings)
                        for a in angles]
            # Facing outward.
            faces = [[r * sides + s, (r + 1) * sides + s, (r + 1) * sides + (s + 1) % sides, r * sides + (s + 1) % sides]
                     for r in range(rings - 1) for s in range(sides)]
            return np.array(vertices), np.array(faces)

        def pair(radius):
            (left, lf), (right, rf) = tube(-0.0075, radius), tube(0.0075, radius)
            return np.vstack([left, right]), np.vstack([lf, rf + len(left)]), np.arange(2 * len(left)) >= len(left)
        hand = rig()
        v, f, right = pair(0.007)
        self.body = rigged('Body', v, f, hand)
        self.weights(self.body, fingers, np.column_stack([~right, right]).astype(float))
        v, f, right = pair(0.0085)
        glove = rigged('Glove', v, f, hand)
        self.select(glove)
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        weights = self.read(glove, fingers)
        # Neither finger of the glove takes the other finger's weights where they press together.
        self.assertLess(weights[~right, 1].max(), 0.05)
        self.assertLess(weights[right, 0].max(), 0.05)

    def legs_scene(self):
        """Two thighs (FFXIV bone names) under a short skirt tube whose hem lies on them."""
        data = bpy.data.armatures.new('Legs')
        rig = bpy.data.objects.new('Legs', data)
        bpy.context.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        hips = data.edit_bones.new('j_kosi')
        hips.head, hips.tail = (0, 0, 0.9), (0, 0, 1.0)
        for name, x in (('j_asi_a_l', 0.08), ('j_asi_a_r', -0.08)):
            bone = data.edit_bones.new(name)
            bone.head, bone.tail = (x, 0, 0.9), (x, 0, 0.5)
            bone.parent = hips
        bpy.ops.object.mode_set(mode='OBJECT')
        rig.select_set(False)

        def tube(name, centres, radius, bottom, top, rings=9, sides=16):
            angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)
            vertices, faces = [], []
            for cx in centres:
                start = len(vertices)
                for z in np.linspace(bottom, top, rings):
                    vertices += [[cx + radius * np.cos(a), 0.06 * np.sin(a), z] for a in angles]
                for ring in range(rings - 1):
                    for side in range(sides):
                        a = start + ring * sides + side
                        b = start + ring * sides + (side + 1) % sides
                        faces.append([a, b, b + sides, a + sides])
            obj = self.mesh(name, vertices, faces, rig=False)
            obj.modifiers.new('Armature', 'ARMATURE').object = rig
            return obj, np.array(vertices)

        body, points = tube('Body', (0.08, -0.08), 0.06, 0.55, 0.95)
        self.weights(body, ['j_asi_a_l', 'j_asi_a_r', 'j_kosi'],
                     np.column_stack([(points[:, 0] > 0) * np.clip((0.95 - points[:, 2]) / 0.2, 0, 1),
                                      (points[:, 0] < 0) * np.clip((0.95 - points[:, 2]) / 0.2, 0, 1),
                                      np.clip((points[:, 2] - 0.75) / 0.2, 0, 1)]))
        self.body = body
        skirt, _points = tube('Skirt', (0.0,), 0.15, 0.7, 0.95)
        self.select(skirt)
        return rig, skirt

    def test_hem_follow_runs_with_ffxiv_legs(self):
        self.settings.use_deformed_source = True
        self.settings.use_deformed_target = True
        _rig, skirt = self.legs_scene()
        pulls = []
        original = wt.hem_follow

        def record(*args):
            pulls.append(original(*args))
            return pulls[-1]
        with patch.object(transfer, 'follow_hems', wraps=transfer.follow_hems) as follow, \
                patch.object(wt, 'hem_follow', side_effect=record):
            self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        batch = follow.call_args.args[0]
        self.assertIn('strides', batch[0])
        self.assertEqual(len(batch[0]['strides']['poses']), 4)
        self.assertEqual(len(batch[0]['strides']['flex']), 3)
        # Without Customize+, the skirt follows the default template's skin.
        np.testing.assert_allclose(batch[0]['cplus'], batch[0]['strides']['template'])
        names = [g.name for g in self.body.vertex_groups]
        self.assertAlmostEqual(np.linalg.det(batch[0]['cplus'][names.index('j_asi_a_l')][:3, :3]),
                               wt.HEM_THIGH_SCALE ** 2, places=6)
        np.testing.assert_allclose(batch[0]['cplus'][names.index('j_kosi')], np.eye(4), atol=1e-9)
        self.assertTrue(pulls)
        weights = self.read(skirt, ['j_asi_a_l', 'j_asi_a_r', 'j_kosi'])
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-5)
        # The hem lying on the thighs follows them, so a swinging thigh can't come through it. (Trusted like
        # the skin there, it needs no pull from the strides; test_hem_follow_pulls_a_hem_that_would_let_the_
        # leg_through covers the pull.)
        rest = np.array([vertex.co[:] for vertex in skirt.data.vertices])
        hem = np.isclose(rest[:, 2], rest[:, 2].min())
        self.assertGreater(weights[hem & (rest[:, 0] > 0.1), 0].min(), 0.95)
        self.assertGreater(weights[hem & (rest[:, 0] < -0.1), 1].min(), 0.95)
        # Without the thighs' names, there are no strides to check.
        for bone in _rig.data.bones:
            if bone.name.startswith('j_asi'):
                bone.name = bone.name.replace('j_asi', 'leg')
        with patch.object(transfer, 'follow_hems', wraps=transfer.follow_hems) as follow:
            self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        self.assertNotIn('strides', follow.call_args.args[0][0])

    def test_customize_plus_on_the_meshes_own_armature_is_left_out(self):
        from magic_fit.cplus import rig as cplus_rig
        _rig, gusset, _x = self.crease_scene(gusset=True)
        self.settings.use_deformed_source = True
        self.settings.use_deformed_target = True
        # Gear on its own skeleton (with the same bone names), which gets a Customize+ rig of its own.
        gear_rig = bpy.data.objects.new('GearRig', gusset.modifiers[0].object.data.copy())
        bpy.context.collection.objects.link(gear_rig)
        gusset.modifiers[0].object = gear_rig
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        plain = self.read(gusset, ['L', 'R'])
        fake = bpy.data.objects.new('C+ GearRig', gear_rig.data.copy())
        bpy.context.collection.objects.link(fake)
        fake.parent = gear_rig
        fake[cplus_rig.MARK] = '{}'
        bpy.context.view_layer.update()
        self.assertEqual(cplus_rig.connect(gear_rig, fake), 1)
        fake.pose.bones['L'].scale = (1.4, 1.4, 1.4)
        bpy.context.view_layer.update()
        states = [(mod.name, mod.show_viewport) for mod in gusset.modifiers]
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(gusset, ['L', 'R']), plain, atol=1e-6)
        self.assertEqual([(mod.name, mod.show_viewport) for mod in gusset.modifiers], states)

    def test_customize_plus_option_follows_the_template(self):
        from magic_fit.cplus import rig as cplus_rig
        rig, gusset, _x = self.crease_scene(gusset=True)
        self.settings.use_deformed_source = True
        self.settings.use_deformed_target = True
        self.settings.use_cplus = True
        self.assertEqual(operators.check_transfer_ready(bpy.context), "Turn Customize+ on to transfer with it")
        fake = bpy.data.objects.new('C+ Rig', rig.data.copy())
        bpy.context.collection.objects.link(fake)
        fake.parent = rig
        fake[cplus_rig.MARK] = '{}'
        bpy.context.view_layer.update()
        self.assertEqual(cplus_rig.connect(rig, fake), 2)
        fake.pose.bones['L'].scale = (1.4, 1.4, 1.4)
        bpy.context.view_layer.update()
        self.assertIsNone(operators.check_transfer_ready(bpy.context))
        with patch.object(transfer, 'cplus_follow', wraps=transfer.cplus_follow) as follow, \
                patch.object(transfer, 'split_like_skin', wraps=transfer.split_like_skin) as split:
            self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        # Split like the skin With Customize+ too.
        split.assert_called()
        target = follow.call_args.args[0]
        names = [g.name for g in self.body.vertex_groups]
        # The template's matrices in the body's columns: L scaled, R as it is.
        self.assertAlmostEqual(np.linalg.det(target['cplus'][names.index('L')][:3, :3]), 1.4 ** 3, places=4)
        np.testing.assert_allclose(target['cplus'][names.index('R')], np.eye(4), atol=1e-6)
        np.testing.assert_allclose(self.read(gusset, ['L', 'R']).sum(axis=1), 1, atol=1e-5)
        # The armature's pose is back as it was.
        self.assertEqual(rig.data.pose_position, 'POSE')

    def test_stray_vertices_keep_the_bodys_weights(self):
        _rig, gusset, x = self.crease_scene(gusset=True)
        mesh = gusset.data
        mesh.vertices.add(1)
        mesh.vertices[-1].co = (-0.08, 0.0, 0.081)
        mesh.update()
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        np.testing.assert_allclose(self.read(gusset, ['L', 'R'])[-1], [1, 0], atol=1e-6)

    def test_meshes_sharing_a_solve_match_one_mesh(self):
        rig, gusset, x = self.crease_scene(gusset=True)
        rest = np.array([vertex.co[:] for vertex in gusset.data.vertices])
        faces = [list(p.vertices) for p in gusset.data.polygons]
        cut = np.unique(x)[8]
        # The gusset as one mesh with a split seam, and as two objects meeting there.
        right = [all(rest[i, 0] >= cut - 1e-9 for i in face) for face in faces]
        parts = []
        for name, keep in (('Left', [not r for r in right]), ('Right', right)):
            used = sorted({i for face, k in zip(faces, keep) if k for i in face})
            index = {v: i for i, v in enumerate(used)}
            obj = self.mesh(name, rest[used], [[index[i] for i in face] for face, k in zip(faces, keep) if k],
                            rig=False)
            obj.modifiers.new('Armature', 'ARMATURE').object = rig
            parts.append((obj, used))
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        whole = self.read(gusset, ['L', 'R'])
        self.settings.apply_to_selected = True
        self.settings.seam_sync = True
        self.settings.seam_sync_across_objects = True
        self.settings.virtual_merge = True
        self.select(parts[0][0], parts[1][0])
        self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
        for obj, used in parts:
            np.testing.assert_allclose(self.read(obj, ['L', 'R']), whole[used], atol=0.02)

    def test_cloth_between_the_legs_is_averaged_before_the_group_limit(self):
        rig, gusset, x = self.crease_scene(gusset=True)
        rest = np.array([vertex.co[:] for vertex in gusset.data.vertices])
        edges = np.array([edge.vertices[:] for edge in gusset.data.edges])
        bone = rig.pose.bones['L']
        bone.rotation_mode = 'XYZ'
        # With its bones as the thighs (their heads at z == 0.03, no knees), the pass reaches the gusset's middle
        # where it lies lower than them.
        zone = (rest[:, 2] < 0.03) & (np.abs(x) < wt.CROTCH_REACH)
        self.settings.crotch_smoothing = True
        smooth, split, process = transfer.smooth_crotch, transfer.split_like_skin, transfer.process_weights
        sides, balance = transfer.keep_sides, transfer.balance_sides
        calls, results, stretch = [], {}, {}

        def smoothed(*args):
            calls.append(('smooth_crotch', smooth(*args)))
            return calls[-1][1]

        def splitted(*args):
            calls.append(('split_like_skin', None))
            return split(*args)

        def kept(*args):
            calls.append(('keep_sides', None))
            return sides(*args)

        def balanced(*args):
            calls.append(('balance_sides', None))
            return balance(*args)

        def limited(*args):
            calls.append(('process_weights', None))
            return process(*args)
        with patch.object(wt, 'HEM_LEGS', ('L', 'R')), \
                patch.object(transfer, 'smooth_crotch', side_effect=smoothed), \
                patch.object(transfer, 'split_like_skin', side_effect=splitted), \
                patch.object(transfer, 'keep_sides', side_effect=kept), \
                patch.object(transfer, 'balance_sides', side_effect=balanced), \
                patch.object(transfer, 'process_weights', side_effect=limited):
            for label, passes in (('plain', 0), ('averaged', wt.CROTCH_PASSES)):
                calls.clear()
                bone.rotation_euler = (0, 0, 0)
                bpy.context.view_layer.update()
                with patch.object(wt, 'CROTCH_PASSES', passes):
                    self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
                results[label] = self.read(gusset, ['L', 'R'])
                bone.rotation_euler = (0, np.radians(20), 0)
                bpy.context.view_layer.update()
                posed = self.posed(gusset)
                stretch[label] = (np.linalg.norm(posed[edges[:, 1]] - posed[edges[:, 0]], axis=1)
                                  / np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)).max()
            # Split like the skin, sides kept (after balance_sides), averaged, then limited.
            self.assertEqual([name for name, _changed in calls],
                             ['split_like_skin', 'balance_sides', 'keep_sides', 'smooth_crotch', 'process_weights'])
            self.assertGreater(calls[3][1], 0)
            bone.rotation_euler = (0, 0, 0)
            bpy.context.view_layer.update()
            # With Smooth Crotch off it isn't run: the weights are what no pass gives.
            calls.clear()
            self.settings.crotch_smoothing = False
            self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
            self.assertEqual([name for name, _changed in calls],
                             ['split_like_skin', 'balance_sides', 'keep_sides', 'process_weights'])
            off = self.read(gusset, ['L', 'R'])
            self.settings.crotch_smoothing = True
            self.settings.num_limit_groups = 1
            self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
            limited_weights = self.read(gusset, ['L', 'R'])
        np.testing.assert_allclose(off, results['plain'], atol=1e-6)
        changed = np.any(np.abs(results['averaged'] - results['plain']) > 1e-5, axis=1)
        self.assertTrue(changed.any())
        np.testing.assert_allclose(results['averaged'][~zone], results['plain'][~zone], atol=1e-6)
        np.testing.assert_allclose(results['averaged'].sum(axis=1), 1, atol=1e-5)
        # Turning one thigh stretches the gusset less (5.6 times its length at most for 6.3).
        self.assertLess(stretch['averaged'], stretch['plain'])
        # The group limit still holds.
        self.assertLessEqual(np.count_nonzero(limited_weights > 0, axis=1).max(), 1)
        np.testing.assert_allclose(limited_weights.sum(axis=1), 1, atol=1e-5)

    def test_tight_cloth_between_the_legs_keeps_the_skin_weights_unless_smoothed(self):
        rig, cloth, x = self.crease_scene(gusset=True, tight=True)
        rest = np.array([vertex.co[:] for vertex in cloth.data.vertices])
        # The same region as above: below the thighs' heads, within CROTCH_REACH of the middle.
        zone = (rest[:, 2] < 0.03) & (np.abs(x) < wt.CROTCH_REACH)
        skin = self.copied(cloth)
        written = {}
        with patch.object(wt, 'HEM_LEGS', ('L', 'R')):
            for smoothing in (False, True):
                self.settings.crotch_smoothing = smoothing
                self.assertEqual(bpy.ops.magic_fit.transfer_weights(), {'FINISHED'})
                written[smoothing] = self.read(cloth, ['L', 'R'])
        # Off (the default), the cloth lying in the crease keeps the weights of the body under it.
        off = np.abs(written[False][zone] - skin[zone]).max()
        self.assertLess(off, 0.02, off)
        # On, it's averaged there, and only there.
        self.assertGreater(np.abs(written[True][zone] - written[False][zone]).max(), 0.05)
        np.testing.assert_allclose(written[True][~zone], written[False][~zone], atol=1e-6)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    magic_fit.unregister()
    failures = len(result.failures) + len(result.errors)
    print("RESULT:", "OK" if result.wasSuccessful() else "FAILED", failures, "failure(s)")
    sys.exit(0 if result.wasSuccessful() else 1)
