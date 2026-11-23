"""Headless tests for `goals.GoalStroke`'s array blend (All Groups), against its per-vertex blend.

Run from the repository root:
    blender -b --factory-startup --python tests/test_goal_core.py
"""

import os
import sys
import traceback

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import hair  # noqa: E402
import magic_fit  # noqa: E402
from magic_fit import goals, hairing, hairrig  # noqa: E402

FAILURES = []
# Weights from a small set, so that weights tie.
VALUES = (0.1, 0.1, 0.2, 0.25, 0.3, 0.5, 1e-5)


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


def use_settings(**values):
    settings = bpy.context.scene.magic_fit
    defaults = dict(hair_race='c0201', hair_skeleton_mode='AUTO', hair_skeleton=0, hair_hang_start=0.025,
                    hair_hang_length=0.07, hair_neck_weight=0.3, hair_chain_spacing=hairrig.CHAIN_SPACING,
                    hair_type='LOOSE', hair_back_chains=2, hair_ponytail_chains=2, hair_side_chains_left=2,
                    hair_side_chains_right=2, hair_bang_chains=2, hair_chain_stretch=0.5, hair_joint_blend=0.30,
                    hair_layer_range=0.01, hair_ears=True, hair_max_groups=8, hair_apply_to_selected=False,
                    group_mode='ALL', mode='HAIR')
    defaults.update(values)
    for key, value in defaults.items():
        setattr(settings, key, value)
    return settings


class CountedStroke(hairing.HairStroke):
    """`hairing.HairStroke`, counting the vertices blended in arrays and one by one."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.in_arrays = self.one_by_one = self.pieces = 0

    def _blend_arrays(self, verts, factors, params, goal):
        self.in_arrays += len(verts)
        self.pieces += 1
        super()._blend_arrays(verts, factors, params, goal)

    def _blend(self, vert, group, current, param, factor):
        self.one_by_one += 1
        return super()._blend(vert, group, current, param, factor)


class PerVertexStroke(CountedStroke):
    """`hairing.HairStroke` blending vertex by vertex, as Skirt and Heel Weights do."""

    def _goal_arrays(self, groups, params):
        return None


def hair_fixture():
    """The long hair with Hair Weights (an armature with its bones), and what a `HairStroke` on it needs."""
    hair.clear_scene()
    obj, _parts = hair.build()
    settings = use_settings()
    bpy.ops.magic_fit.hair_weights()
    stroke = hairing.build_stroke(bpy.context, obj, settings)
    count = len(obj.data.vertices)
    co = np.empty(count * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    weights = (stroke.goal_names, stroke.goal_weights[stroke.weld])
    return obj, co.reshape(-1, 3).astype(np.float64), stroke.rig, weights


def scrambled(source, seed, drop, lock):
    """A copy of ``source`` with weights from VALUES in about 40 % of each group's vertices, zero-weight
    memberships, an old skeleton's bone, a modifier's mask, the groups ``drop`` taken off (the stroke
    creates them again) and ``lock`` locked."""
    obj = source.copy()
    obj.data = source.data.copy()
    bpy.context.scene.collection.objects.link(obj)
    rng = np.random.default_rng(seed)
    count = len(obj.data.vertices)
    for name in drop:
        obj.vertex_groups.remove(obj.vertex_groups[name])
    obj.vertex_groups.new(name='j_ex_h0170_ke_a')
    obj.vertex_groups.new(name='Smooth Mask')
    obj.modifiers.new("Smooth", 'SMOOTH').vertex_group = 'Smooth Mask'
    for group in obj.vertex_groups:
        picked = rng.random(count) < 0.4
        values = rng.choice(VALUES, size=count)
        for value in np.unique(values[picked]).tolist():
            group.add(np.flatnonzero(picked & (values == value)).tolist(), value, 'REPLACE')
    obj.vertex_groups[0].add(list(range(0, count, 7)), 0.0, 'REPLACE')
    for name in lock:
        obj.vertex_groups[name].lock_weight = True
    return obj


def table(obj):
    """{group name: weight per vertex}, -1 where a vertex isn't in the group."""
    count = len(obj.data.vertices)
    names = [group.name for group in obj.vertex_groups]
    result = {name: np.full(count, -1.0) for name in names}
    for vert in obj.data.vertices:
        for elem in vert.groups:
            result[names[elem.group]][vert.index] = elem.weight
    return result


def run(cls, fixture, seed, replace, max_groups, drop, lock):
    source, co, rig, weights = fixture
    obj = scrambled(source, seed, drop, lock)
    stroke = cls(obj, co, None, rig, weights=weights, replace=replace, max_groups=max_groups)
    rng = np.random.default_rng(seed + 100)
    count = len(co)
    # The whole mesh (as the Hair Weights button does), then dabs over half of it.
    stroke.apply(np.arange(count), rng.choice((0.0, 0.3, 1.0), size=count))
    for _ in range(2):
        stroke.apply(rng.choice(count, size=count // 2, replace=False), rng.choice((0.0, 0.3, 0.5, 1.0), size=count // 2))
    result = table(obj)
    bpy.data.objects.remove(obj)
    return result, stroke


def test_arrays_match_per_vertex():
    fixture = hair_fixture()
    source, _co, _rig, (names, weights) = fixture
    existing = [name for name in names if name in source.vertex_groups]
    largest = sorted(existing, key=lambda name: -weights[:, names.index(name)].sum())
    cases = []
    for replace in (False, True):
        for max_groups in (1, 3, 8):
            for drop, lock in (((), ()), (tuple(largest[:2]), ()), ((), (largest[0],)),
                               ((largest[1],), (largest[2], 'j_ex_h0170_ke_a'))):
                cases.append((replace, max_groups, drop, lock))
    in_arrays = one_by_one = memberships = 0
    worst = 0.0
    missing_names, skipped, whole = [], [], []
    # A whole mesh is blended some vertices at a time: few here, so that every apply takes several pieces.
    rows, goals.ARRAY_ROWS = goals.ARRAY_ROWS, 97
    results = []
    try:
        for seed, (replace, max_groups, drop, lock) in enumerate(cases):
            results.append(run(CountedStroke, fixture, seed, replace, max_groups, drop, lock)
                           + run(PerVertexStroke, fixture, seed, replace, max_groups, drop, lock))
    finally:
        goals.ARRAY_ROWS = rows
    for seed, (arrays, stroke, loop, _stroke) in enumerate(results):
        in_arrays += stroke.in_arrays
        one_by_one += stroke.one_by_one
        if not stroke.in_arrays:
            skipped.append(seed)
        if stroke.pieces <= 3:
            whole.append(seed)
        if set(arrays) != set(loop):
            missing_names.append(sorted(set(arrays) ^ set(loop)))
            continue
        for name in arrays:
            a, b = arrays[name], loop[name]
            memberships += int(np.count_nonzero((a < 0) != (b < 0)))
            both = (a >= 0) & (b >= 0)
            worst = max(worst, float(np.abs(a - b)[both].max(initial=0.0)))
    check(not missing_names, "goal arrays: the same groups as vertex by vertex ({})".format(missing_names))
    check(memberships == 0 and worst <= 1e-6,
          "goal arrays: the array blend gives the per-vertex blend's weights ({:d} memberships differ, {:.1e}), "
          "over {:d} cases".format(memberships, worst, len(cases)))
    check(in_arrays > 10 * one_by_one and not skipped,
          "goal arrays: most vertices are blended in arrays ({:d}, {:d} one by one), some in every case ({})".format(
              in_arrays, one_by_one, skipped))
    check(not whole, "goal arrays: each case's applies were blended in pieces ({})".format(whole))


def test_current_group_blends_one_by_one():
    fixture = hair_fixture()
    source, co, rig, weights = fixture
    source.vertex_groups.active_index = source.vertex_groups['j_kao'].index
    stroke = CountedStroke(source, co, None, rig, weights=weights, group_mode='ACTIVE')
    stroke.apply(np.arange(len(co)), np.full(len(co), 0.5))
    check(stroke.in_arrays == 0 and stroke.one_by_one > 0, "goal arrays: Current Group blends vertex by vertex")


def main():
    magic_fit.register()
    try:
        for test in (test_arrays_match_per_vertex, test_current_group_blends_one_by_one):
            print("==", test.__name__)
            try:
                test()
            except Exception:
                traceback.print_exc()
                FAILURES.append(test.__name__ + ": exception")
    finally:
        magic_fit.unregister()
    print("RESULT:", "FAILED" if FAILURES else "OK", len(FAILURES), "failure(s)")
    sys.stdout.flush()
    os._exit(1 if FAILURES else 0)


main()
