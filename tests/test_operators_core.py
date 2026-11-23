# SPDX-License-Identifier: GPL-3.0-or-later

"""Headless tests for the operators themselves: what they report, what they leave behind when they cancel, and
the add-on reloading in place.

Run from the repository root:
    blender -b --factory-startup --python tests/test_operators_core.py
"""

import ast
import importlib
import os
import sys
import time
import traceback

import bpy
import numpy as np
from mathutils import Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import hair  # noqa: E402
import magic_fit  # noqa: E402
from magic_fit import earring, facing, hairing, hairrig, operators, secondlife  # noqa: E402
from magic_fit.robust_transfer import dependencies  # noqa: E402

FAILURES = []


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


class Run:
    """Stands in for an operator's ``self``: its properties, and what it reports."""

    def __init__(self, **props):
        self.__dict__.update(props)
        self.reports = []

    def report(self, _kinds, text):
        self.reports.append(text)


class Patched:
    """Sets attributes for a ``with`` block and puts them back after it."""

    def __init__(self, *changes):
        self.changes = changes   # (owner, name, value)
        self.saved = []

    def __enter__(self):
        for owner, name, value in self.changes:
            self.saved.append((owner, name, getattr(owner, name)))
            setattr(owner, name, value)
        return self

    def __exit__(self, *_exc):
        for owner, name, value in reversed(self.saved):
            setattr(owner, name, value)


def use_hair_settings(**values):
    settings = bpy.context.scene.magic_fit
    defaults = dict(hair_race='c0201', hair_skeleton_mode='AUTO', hair_skeleton=0, hair_layer_range=0.01,
                    hair_ears=True, hair_apply_to_selected=False, group_mode='ALL', mode='HAIR')
    defaults.update(values)
    for key, value in defaults.items():
        setattr(settings, key, value)
    return settings


def hair_armature(obj):
    modifier = next((m for m in obj.modifiers if m.type == 'ARMATURE'), None)
    return modifier.object if modifier is not None else None


# -----------------------------------------------------------------------------
# Hair Weights and Try Another EST Entry

def test_try_another_reports():
    # Try Another EST Entry weights the hair itself: Hair Weights' reports are its own.
    hair.clear_scene()
    obj, _parts = hair.build()
    use_hair_settings()
    check(bpy.ops.magic_fit.hair_weights() == {'FINISHED'}, "try another: the hair gets hair weights first")
    other = next(n for n, _s in operators.parse_matches(obj.magic_fit_hair.matches)
                 if n not in (0, obj.magic_fit_hair.skeleton))
    run = Run(skeleton=str(other), apply=True)
    try:
        result = operators.MAGIC_FIT_OT_pick_hair_skeleton.execute(run, bpy.context)
    except RuntimeError as error:
        result = {'RAISED: ' + str(error)}
    print("      reports:", run.reports)
    check(result == {'FINISHED'} and obj.magic_fit_hair.skeleton == other,
          "try another: weights the hair with the entry picked ({})".format(result))
    check(any(text.startswith("Gave 1 mesh(es) hair weights") for text in run.reports),
          "try another: reports what Hair Weights did ({})".format(run.reports))


def test_try_another_error():
    # An armature outside the view layer gets no bones: Try Another EST Entry reports it and cancels, with no
    # Python traceback.
    hair.clear_scene()
    obj, _parts = hair.build()
    settings = use_hair_settings()
    bpy.ops.magic_fit.hair_weights()
    armature = hair_armature(obj)
    first = obj.magic_fit_hair.skeleton
    others = [n for n, _s in operators.parse_matches(obj.magic_fit_hair.matches) if n not in (0, first)]
    for collection in list(armature.users_collection):
        collection.objects.unlink(armature)
    bpy.context.view_layer.update()
    check(bpy.context.view_layer.objects.get(armature.name) is None, "try another error: armature out of the view layer")
    # Hair Weights with an entry of its own changes nothing when it cancels, the settings neither.
    run = Run(skeleton=others[0], rebuild=False)
    result = operators.MAGIC_FIT_OT_hair_weights.execute(run, bpy.context)
    check(result == {'CANCELLED'} and any(text.startswith("Couldn't add the hair bones") for text in run.reports),
          "hair weights: can't add the bones, says so ({}; {})".format(result, run.reports))
    check(settings.hair_skeleton_mode == 'AUTO' and settings.hair_skeleton == 0,
          "hair weights: cancelled, the settings stay ({}, {})".format(settings.hair_skeleton_mode,
                                                                        settings.hair_skeleton))
    run = Run(skeleton=str(others[1]), apply=True)
    try:
        result = operators.MAGIC_FIT_OT_pick_hair_skeleton.execute(run, bpy.context)
    except RuntimeError as error:
        result = {'RAISED: ' + str(error)}
    print("      reports:", run.reports)
    check(result == {'CANCELLED'} and any(text.startswith("Couldn't add the hair bones") for text in run.reports),
          "try another error: reports the error and cancels ({}; {})".format(result, run.reports))
    check(obj.magic_fit_hair.skeleton == first, "try another error: the hair keeps its weights")


# -----------------------------------------------------------------------------
# Add Chain

def test_add_chain_keeps_rig_race():
    # The hair's own skeleton was built for c0201; the scene's Race is set to another one since. Add Chain adds
    # to the rig as it is, for its own race.
    hair.clear_scene()
    obj, parts = hair.build()
    settings = use_hair_settings(hair_skeleton_mode='CUSTOM')
    result = operators.MAGIC_FIT_OT_hair_weights.execute(Run(skeleton=-1, rebuild=False), bpy.context)
    armature = hair_armature(obj)
    check(result == {'FINISHED'} and armature is not None and armature.magic_fit_hair_rig.race == 'c0201',
          "add chain race: the hair has its own skeleton for c0201")
    had = len(armature.magic_fit_hair_rig.chains)
    settings.hair_race = 'c0801'
    lock = np.zeros(len(obj.data.vertices), dtype=bool)
    lock[parts['lock_l']] = True
    obj.data.vertices.foreach_set("select", lock)
    run = Run(bones=0)
    result = operators.MAGIC_FIT_OT_add_hair_chain._add(run, bpy.context, [obj])
    print("      reports:", run.reports)
    state = armature.magic_fit_hair_rig
    check(result == {'FINISHED'} and len(state.chains) == had + 1,
          "add chain race: adds a chain ({}, {:d} -> {:d})".format(result, had, len(state.chains)))
    check(state.race == 'c0201' and hairrig.has_rig(armature, 'c0201'),
          "add chain race: the rig keeps its race ({!r})".format(state.race))


# -----------------------------------------------------------------------------
# Earring Weights

def test_earring_failure_changes_nothing():
    # When working out the weights fails, Earring Weights hasn't changed the scene yet: no armature, bones or
    # modifiers left behind without an undo step.
    hair.clear_scene()
    settings = bpy.context.scene.magic_fit
    for prop in ("earring_race", "earring_bones", "group_mode"):
        settings.property_unset(prop)
    settings.mode = 'EARRING'
    mesh = bpy.data.meshes.new("Earring")
    mesh.from_pydata([(0.07, 0.0, 1.55), (0.07, 0.0, 1.50), (0.072, 0.0, 1.50)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new("Earring", mesh)
    bpy.context.scene.collection.objects.link(obj)
    for other in bpy.context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    check(operators.check_earring_weights_ready(bpy.context) is None, "earring failure: ready")

    def fails(*_args, **_kwargs):
        raise ValueError("the split failed")

    with Patched((earring, "earring_weights", fails)):
        try:
            bpy.ops.magic_fit.earring_weights()
            raised = False
        except RuntimeError:
            raised = True
    check(raised, "earring failure: the error comes through")
    check(not [o for o in bpy.data.objects if o.type == 'ARMATURE'] and not obj.modifiers,
          "earring failure: no armature made, no modifier added ({}, {})".format(
              [o.name for o in bpy.data.objects if o.type == 'ARMATURE'], [m.name for m in obj.modifiers]))


# -----------------------------------------------------------------------------
# Test Pose

class _Skeleton:
    def face_bones(self):
        return ["j_f_test"]

    def deformations(self, _pose):
        return {}


class _Reference:
    textools = ()

    def has_face(self, _race, _number):
        return True

    def face(self, _race, _number):
        return type("Face", (), {"skeleton": _Skeleton()})()


def test_face_pose_missing_animation():
    # A face skeleton without the animation: Test Pose cancels before it puts the face bones back at rest.
    hair.clear_scene()
    data = bpy.data.armatures.new("Face")
    armature = bpy.data.objects.new("Face", data)
    bpy.context.scene.collection.objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode='EDIT')
    bone = data.edit_bones.new("j_f_test")
    bone.head, bone.tail = (0.0, 0.0, 0.0), (0.0, 0.01, 0.0)
    bpy.ops.object.mode_set(mode='OBJECT')
    posed = Matrix.Translation((0.0, 0.0, 0.002))
    armature.pose.bones["j_f_test"].matrix_basis = posed
    bpy.context.scene.magic_fit.face_source = 'PICK'
    with Patched((operators, "pose_armature", lambda _context: armature),
                 (operators, "face_reference", lambda _operator, _context: _Reference()),
                 (operators, "face_meshes", lambda _context: ([], {}, False))):
        run = Run(pose=facing.POSES[0][0])
        result = operators.MAGIC_FIT_OT_face_pose.execute(run, bpy.context)
        kept = armature.pose.bones["j_f_test"].matrix_basis.copy()
        rest = operators.MAGIC_FIT_OT_face_pose.execute(Run(pose='REST'), bpy.context)
    check(result == {'CANCELLED'} and any("has no such animation" in text for text in run.reports),
          "test pose: cancels without the animation ({}; {})".format(result, run.reports))
    check(np.allclose(np.array(kept), np.array(posed)), "test pose: ...and leaves the face's pose as it was")
    check(rest == {'FINISHED'} and np.allclose(np.array(armature.pose.bones["j_f_test"].matrix_basis), np.identity(4)),
          "test pose: Rest still puts the face bones at rest")


# -----------------------------------------------------------------------------
# Line Up of a Second Life import

def test_second_life_needs_scipy():
    # Without SciPy and robust-laplacian, Line Up says so for a Second Life import instead of failing on import.
    hair.clear_scene()
    body = bpy.data.objects.new("Body", bpy.data.meshes.new("Body"))
    bpy.context.scene.collection.objects.link(body)
    body.vertex_groups.new(name="j_kosi")
    bpy.context.scene.magic_fit.target = body
    piece = bpy.data.objects.new("Piece", bpy.data.meshes.new("Piece"))
    bpy.context.scene.collection.objects.link(piece)
    message = "Needs SciPy and robust-laplacian, included for Blender 5.2 on Windows"
    with Patched((operators, "lineup_model", lambda _context: ([piece], [])),
                 (secondlife, "import_state", lambda _meshes: 'IMPORT'),
                 (secondlife, "body_setting", lambda: "body.blend")):
        with Patched((dependencies, "problem", lambda: message)):
            missing = operators.check_lineup_ready(bpy.context)
        with Patched((dependencies, "problem", lambda: None)):
            ready = operators.check_lineup_ready(bpy.context)
    with Patched((dependencies, "problem", lambda: message)):
        other = operators.check_lineup_ready(bpy.context)
    check(missing == message, "second life: Line Up says what's missing ({!r})".format(missing))
    check(ready is None, "second life: ready with them ({!r})".format(ready))
    check(other != message, "second life: other models don't need them ({!r})".format(other))
    bpy.context.scene.magic_fit.target = None


# -----------------------------------------------------------------------------
# Body Fit's posed-body note

def _posed_loop(obj):
    """`operators.posed_armature` as it was, one pose bone at a time."""
    rest = np.identity(4)
    for mod in obj.modifiers:
        arm = mod.object if mod.type == 'ARMATURE' and mod.show_viewport else None
        if arm is None or arm.type != 'ARMATURE' or arm.data.pose_position != 'POSE' or arm.pose is None:
            continue
        if any(not np.allclose(np.array(bone.matrix_basis), rest, atol=1e-6) for bone in arm.pose.bones):
            return arm.name
    return None


def test_posed_armature():
    hair.clear_scene()
    data = bpy.data.armatures.new("Skeleton")
    armature = bpy.data.objects.new("Skeleton", data)
    bpy.context.scene.collection.objects.link(armature)
    body = bpy.data.objects.new("Body", bpy.data.meshes.new("Body"))
    bpy.context.scene.collection.objects.link(body)
    hairing.add_armature_modifier(body, armature)
    cases = [("no bones", operators.posed_armature(body), _posed_loop(body), None)]
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode='EDIT')
    for k in range(200):
        bone = data.edit_bones.new("Bone{:03d}".format(k))
        bone.head, bone.tail = (0.0, 0.0, k * 0.01), (0.0, 0.0, k * 0.01 + 0.01)
    bpy.ops.object.mode_set(mode='OBJECT')
    bone = armature.pose.bones["Bone100"]
    for label, location, expected in (("at rest", (0.0, 0.0, 0.0), None),
                                      ("moved within 1e-6", (5e-7, 0.0, 0.0), None),
                                      ("moved", (5e-6, 0.0, 0.0), "Skeleton")):
        bone.location = location
        cases.append((label, operators.posed_armature(body), _posed_loop(body), expected))
    bone.rotation_mode = 'XYZ'
    bone.rotation_euler = (0.1, 0.0, 0.0)
    cases.append(("turned", operators.posed_armature(body), _posed_loop(body), "Skeleton"))
    data.pose_position = 'REST'
    cases.append(("Rest Position", operators.posed_armature(body), _posed_loop(body), None))
    data.pose_position = 'POSE'
    for label, found, loop, expected in cases:
        check(found == loop == expected, "posed armature: {:s}: {!r} (one bone at a time: {!r})".format(
            label, found, loop))
    bone.rotation_euler = (0.0, 0.0, 0.0)
    bone.location = (0.0, 0.0, 0.0)
    # Printed, not bounded: the time on a body at rest (every bone read), both ways.
    timings = []
    for posed in (operators.posed_armature, _posed_loop):
        best = float("inf")
        for _ in range(50):
            start = time.perf_counter()
            posed(body)
            best = min(best, time.perf_counter() - start)
        timings.append(best * 1000.0)
    print("      200 bones at rest: {:.3f} ms, one bone at a time {:.3f} ms".format(*timings))


# -----------------------------------------------------------------------------
# Reloading in place (F3 > Reload Scripts)

def _top_level_imports(path, level):
    """The add-on's modules ``path`` imports when it's loaded (not those imported inside functions), from
    ``level`` dots up (2 in a package's __init__)."""
    with open(path, encoding="utf-8-sig") as handle:
        tree = ast.parse(handle.read())
    names = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == level:
            if node.module:
                names.add(node.module.split(".")[0])
            else:
                names.update(alias.name for alias in node.names)
    return names


def test_reload_order():
    # Every module of the add-on is reloaded, each after the ones it imports.
    order = []
    reload = importlib.reload

    def recording(module):
        order.append(module.__name__)
        return reload(module)

    magic_fit.unregister()
    try:
        importlib.reload = recording
        try:
            reload(magic_fit)
        finally:
            importlib.reload = reload
    finally:
        magic_fit.register()
    top = [name[len("magic_fit."):] for name in order if name.count(".") == 1]
    print("      reloaded:", ", ".join(top))
    loaded = sorted(name[len("magic_fit."):] for name in sys.modules
                    if name.startswith("magic_fit.") and name.count(".") == 1 and name != "magic_fit.xivpy")
    check(not [name for name in loaded if name not in top],
          "reload: every module loaded is reloaded (left out: {})".format([name for name in loaded if name not in top]))
    package = os.path.dirname(magic_fit.__file__)
    late = []
    for index, name in enumerate(top):
        path = os.path.join(package, name + ".py")
        if os.path.isfile(path):
            deps = _top_level_imports(path, 1)
        else:
            # A package (reloading its own modules): what they import from the add-on.
            folder = os.path.join(package, name)
            deps = set().union(*(_top_level_imports(os.path.join(folder, file), 2)
                                 for file in os.listdir(folder) if file.endswith(".py")))
        late += ["{:s} before {:s}".format(name, dep) for dep in deps if dep in top and top.index(dep) > index]
    check(not late, "reload: each module after the modules it imports ({})".format(late))
    try:
        registered = bpy.ops.magic_fit.hair_weights.get_rna_type() is not None
    except KeyError:
        registered = False
    check(registered, "reload: registered again")


def main():
    magic_fit.register()
    try:
        # The reload last: the modules imported above are the old ones after it.
        for test in (test_try_another_reports, test_try_another_error, test_add_chain_keeps_rig_race,
                     test_earring_failure_changes_nothing, test_face_pose_missing_animation,
                     test_second_life_needs_scipy, test_posed_armature, test_reload_order):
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
