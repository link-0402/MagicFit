"""Core tests of Line Up's source bodies (magic_fit/sourcebody.py): matching, body files, the route."""
import contextlib
import io
import os
import sys
import tempfile
import traceback

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = os.path.join(ROOT, "deps")
if os.path.isdir(DEPS):
    sys.path.insert(0, DEPS)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import lineup as fixture  # noqa: E402
import magic_fit  # noqa: E402
from magic_fit import easing, filebodies, lineup, operators, sourcebody  # noqa: E402

FAILURES = []


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


def mm(value):
    return "{:.2f} mm".format(1000.0 * value)


def turned(points, degrees, shift=(0.0, 0.0, 0.0)):
    angle = np.radians(degrees)
    turn = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    return np.asarray(points) @ turn.T + np.asarray(shift)


# A rig's joints as matching sees them: six bones, none collinear.
RIG = {"Hips": (0.0, 0.0, 0.9), "Leg_L": (0.09, 0.0, 0.85), "Leg_R": (-0.09, 0.0, 0.85), "Knee_L": (0.09, -0.02, 0.5),
       "Arm_L": (0.15, 0.01, 1.3), "Arm_R": (-0.15, 0.01, 1.3)}


def found_rig(lift=0.0, more=("Jiggle",), without=()):
    joints = {name: np.array(point) + (0.0, 0.0, lift) for name, point in RIG.items() if name not in without}
    return sourcebody.Found(body="Body", groups=frozenset(joints) | set(more), joints=joints)


def model_rig(degrees=0.0, shift=(0.0, 0.0, 0.0), scale=1.0):
    return {name: scale * turned(np.array(point), degrees, shift) for name, point in RIG.items()}


def test_match_in_place():
    result = sourcebody.match(model_rig(), found_rig())
    check(result is not None and result.worst < 1e-9 and np.allclose(result.placement, np.eye(4), atol=1e-9),
          "match: a model on its body matches where it stands")
    check(sourcebody.Found(body="Body").text == "Body 'Body'" and sourcebody.Found(error="No body").text == "No body",
          "match: a file's text is its body, or why it can't be used")


def test_match_moved_and_turned():
    # Dragged aside and turned about the vertical axis: still the same body, which is placed beside the model.
    joints = model_rig(35.0, (0.4, -0.2, 0.0))
    result = sourcebody.match(joints, found_rig())
    check(result is not None and result.worst < 1e-9, "match: a model moved aside and turned still matches")
    placed = lineup.apply_matrix(result.placement, np.array(list(found_rig().joints.values())))
    check(np.abs(placed - np.array(list(joints.values()))).max() < 1e-9, "match: the placement puts the body beside it")
    check(abs(result.placement[2, 3]) < 1e-12 and np.allclose(result.placement[2, :3], (0.0, 0.0, 1.0)),
          "match: placing never changes the height or tips the body")


def test_match_refuses():
    check(sourcebody.match(model_rig(shift=(0.0, 0.0, 0.12)), found_rig()) is None,
          "match: a model 12 cm higher (heels against a flat base) doesn't match")
    check(sourcebody.match(model_rig(), found_rig(lift=0.012 + 1e-4)) is None and
          sourcebody.match(model_rig(), found_rig(lift=0.012 - 1e-4)) is not None,
          "match: 1.2 cm is the limit")
    check(sourcebody.match(model_rig(scale=1.05), found_rig()) is None, "match: a rescaled model doesn't match")
    tipped = {name: np.array((point[0], point[2] * 0.2 + point[1], point[2])) for name, point in model_rig().items()}
    check(sourcebody.match(tipped, found_rig()) is None, "match: a model leaning over doesn't match")
    check(sourcebody.match(model_rig(), found_rig(without=("Knee_L",))) is None,
          "match: a main bone the body lacks means another rig")
    lacking = found_rig()
    lacking.groups = lacking.groups - {"Arm_L"}
    check(sourcebody.match(model_rig(), lacking) is None, "match: a main bone that is no group of the body means another rig")
    few = {name: point for name, point in model_rig().items() if name in ("Arm_L", "Arm_R")}
    check(sourcebody.match(few, found_rig()) is None, "match: two joints are too few to tell a rig")
    check(sourcebody.match(model_rig(), sourcebody.Found(error="No body")) is None, "match: a file that can't be used never matches")
    broken = found_rig()
    broken.joints["Knee_L"] = np.array((np.nan, -0.02, 0.5))
    unknown = model_rig()
    unknown["Knee_L"] = np.array((0.09, np.nan, 0.5))
    check(sourcebody.match(model_rig(), broken) is None and sourcebody.match(unknown, found_rig()) is None,
          "match: a joint that is not a number, the body's or the model's, never matches")


def test_match_more_bones_on_either_side():
    # Outfits add jiggle and cloth bones, bases have toes the outfit lacks: neither stops a match.
    joints = {name: point for name, point in model_rig().items() if name != "Knee_L"}
    check(sourcebody.match(joints, found_rig(more=("Toe_L", "Toe_R"))) is not None,
          "match: a top matches on the joints it has")


def test_model_joints():
    scene = fixture.build()
    joints = sourcebody.model_joints(scene["vrc_armature"])
    check(joints is not None and {"Hips", "Leg_L", "Knee_R", "Arm_L", "Elbow_R", "Wrist_L", "Neck"} <= set(joints) and
          "Thigh Jiggle_L" not in joints, "model: the main bones of its parts, without jiggle bones ({})".format(
              sorted(joints) if joints else None))
    check("Head" in scene["vrc_armature"].data.bones and "Head" not in joints, "model: without the head's bone")
    head = scene["vrc_armature"].matrix_world @ scene["vrc_armature"].data.bones["Knee_L"].head_local
    check(np.abs(joints["Knee_L"] - np.array(head)).max() < 1e-6, "model: each at its bone's rest head, in world space")
    check(sourcebody.model_joints(None) is None, "model: no armature, no joints")
    check(sourcebody.model_joints(scene["anon_armature"]) is None,
          "model: bones with names that say nothing, all at one spot, give none")
    # A top's rig: the same bones without the legs.
    joints = fixture.base_joints()
    bones = [bone for bone in fixture.bone_list(joints, fixture.VRC_BONES)
             if not bone[0].startswith(("Leg_", "Knee_", "Foot_", "Toe_"))]
    top = fixture.armature_object("Top Armature", joints, fixture.VRC_BONES, bones)
    check(sourcebody.model_joints(top) is None, "model: a top's rig, without legs, gets none")
    loose = sourcebody.model_joints(top, whole=False)
    check(loose is not None and "Arm_L" in loose and "Leg_L" not in loose,
          "model: asked without the whole-rig rule, a top gives the joints it has")


DATA = ("objects", "meshes", "armatures", "materials", "images", "collections", "libraries", "shape_keys")


def snapshot():
    return {name: sorted(item.name for item in getattr(bpy.data, name)) for name in DATA}


def body_file(name="mf_source_body.blend", **options):
    """A clean scene with the FFXIV body, and a base body file. Returns (path, the base as made, its faces)."""
    path = os.path.join(tempfile.gettempdir(), name)
    fixture.clear()
    made, faces = fixture.write_source_body_blend(path, **options)
    body, _skeleton, _joints = fixture.build_body()
    bpy.context.scene.magic_fit.target = body
    return path, made, faces


def test_loaded():
    path, made, _faces = body_file()
    stamp = os.path.getmtime(path)
    before = snapshot()
    pointers, count = {item.as_pointer() for item in bpy.data.all_ids}, len(list(bpy.data.all_ids))
    with sourcebody.loaded(path) as load:
        check(load.body.type == 'MESH' and load.armature.type == 'ARMATURE' and len(load.objects) == 3,
              "loaded: the body, its armature and the rest of the file ({:d} objects)".format(len(load.objects)))
        check(len(load.body.data.vertices) == len(made) and
              np.abs(lineup.mesh_positions(load.body) - made).max() < 1e-6,
              "loaded: the mesh named like a body, not the outfit with more vertices")
        check(all(obj.hide_get() for obj in load.objects), "loaded: everything hidden")
        check(load.armature.data.pose_position == 'REST', "loaded: at rest")
        check(lineup.armature_of(load.body) == load.armature, "loaded: the body bent by the file's own armature")
        sourcebody.place(load, np.eye(4))
        bpy.context.view_layer.update()
    check(snapshot() == before, "loaded: nothing of the file is left after")
    after = len(list(bpy.data.all_ids))
    check({item.as_pointer() for item in bpy.data.all_ids} == pointers and after == count,
          "loaded: nothing it brought later is left either ({:d} datablocks before, {:d} after)".format(count, after))
    check(os.path.getmtime(path) == stamp, "loaded: the file is as it was")
    # Another add-on's handler may make a datablock while the body is loaded: only what the load brought goes.
    with sourcebody.loaded(path):
        bpy.data.texts.new("Made Meanwhile")
    made_meanwhile = bpy.data.texts.get("Made Meanwhile")
    check(made_meanwhile is not None, "loaded: a datablock made while it was loaded stays")
    if made_meanwhile is not None:
        bpy.data.texts.remove(made_meanwhile)


def test_loaded_picks():
    path, made, _faces = body_file("mf_source_figure.blend", body_name="Figure")
    with sourcebody.loaded(path) as load:
        check(len(load.body.data.vertices) > len(made), "pick: without a body's name, the mesh with the most vertices")
    with sourcebody.loaded(path, "Figure") as load:
        check(len(load.body.data.vertices) == len(made), "pick: the mesh the list names")
    before = snapshot()
    try:
        with sourcebody.loaded(path, "Missing"):
            pass
        check(False, "pick: a mesh the file lacks raises")
    except sourcebody.SourceBodyError as error:
        check(str(error) == "No mesh 'Missing' bent by an armature in 'mf_source_figure.blend'" and snapshot() == before,
              "pick: a mesh the file lacks is said so, and nothing is left ({})".format(error))


def test_loaded_beside_same_names():
    # The user's file already has an armature, a mesh and a collection named like the file's.
    path, made, _faces = body_file()
    own, own_rig, _joints, _markers, _weights = fixture.build_on_base(name="Base Body")
    own_rig.name = "Armature"
    bpy.data.collections.new("Source Body")
    before = snapshot()
    with sourcebody.loaded(path) as load:
        check(load.body is not own and load.armature is not own_rig and len(load.body.data.vertices) == len(made) and
              np.abs(lineup.mesh_positions(load.body) - made).max() < 1e-6,
              "names: the file's body, found by the file's own names ('{:s}')".format(load.body.name))
    check(snapshot() == before and own.name == "Base Body" and own_rig.name == "Armature",
          "names: only what the file brought is removed, and nothing of the user's is renamed")
    found = sourcebody.read_file(path)
    check(found.body == "Base Body", "names: the file's body is read under the file's own name ('{:s}')".format(found.body))
    with sourcebody.loaded(path, "Base Body") as load:
        check(load.body is not own and len(load.body.data.vertices) == len(made) and
              np.abs(lineup.mesh_positions(load.body) - made).max() < 1e-6,
              "names: the mesh the list names is the file's, not the user's of that name ('{:s}')".format(load.body.name))


def test_loaded_errors():
    path, _made, _faces = body_file()
    before = snapshot()
    for bad, text in ((os.path.join(tempfile.gettempdir(), "mf_no_such.blend"), "doesn't exist"), ("", "doesn't exist")):
        try:
            with sourcebody.loaded(bad):
                pass
            check(False, "errors: a missing file raises")
        except sourcebody.SourceBodyError as error:
            check(text in str(error), "errors: a missing file is said so ({})".format(error))
    other = os.path.join(tempfile.gettempdir(), "mf_not_a_blend.blend")
    with open(other, "w") as handle:
        handle.write("not a blend")
    try:
        with sourcebody.loaded(other):
            pass
        check(False, "errors: a file that is no .blend raises")
    except sourcebody.SourceBodyError as error:
        check("isn't a .blend file" in str(error), "errors: a file that is no .blend is said so ({})".format(error))
    try:
        with sourcebody.loaded(path):
            raise RuntimeError("halfway")
    except RuntimeError:
        pass
    check(snapshot() == before, "errors: nothing is left after any of them")
    fixture.clear()
    prims = os.path.join(tempfile.gettempdir(), "mf_source_no_body.blend")
    fixture.prims_only_blend(prims)
    found = sourcebody.read_file(prims)
    check(found.error == "No body in 'mf_source_no_body.blend': it needs a mesh bent by an armature whose bones tell "
                         "arms and legs", "errors: a file without a body is said so ({})".format(found.error))


def test_read_file_and_text():
    path, _made, _faces = body_file(posed=True)
    found = sourcebody.read_file(path)
    check(found.error == "" and found.body == "Base Body" and found.text == "Body 'Base Body'" and
          {"Hips", "Leg_L", "Arm_R", "Knee_L"} <= found.groups, "read: the body and its groups ({})".format(found.text))
    joints = fixture.base_joints()
    check(np.abs(found.joints["Knee_L"] - joints["knee_l"]).max() < 1e-6 and
          np.abs(found.joints["Arm_L"] - joints["shoulder_l"]).max() < 1e-6 and
          np.abs(found.joints["Elbow_L"] - joints["elbow_l"]).max() < 1e-6,
          "read: every bone's rest head, in world space")
    text = sourcebody.to_text(found, path, "")
    back = sourcebody.from_text(text, path, "")
    check(back is not None and back.body == found.body and back.groups == found.groups and
          all(np.allclose(back.joints[name], point) for name, point in found.joints.items()),
          "text: what was read comes back from its text")
    check(sourcebody.from_text(text, path, "Other") is None and sourcebody.from_text("", path, "") is None and
          sourcebody.from_text("{", path, "") is None, "text: another mesh name, no text or broken text gives nothing")
    os.utime(path, (os.path.getatime(path), os.path.getmtime(path) + 5.0))
    filebodies.forget_stamps()  # a file's stamp is taken as it was a moment ago
    check(sourcebody.from_text(text, path, "") is None, "text: a file changed since gives nothing")
    gone = os.path.join(tempfile.gettempdir(), "mf_no_such.blend")
    missing = sourcebody.read_file(gone)
    check(sourcebody.from_text(sourcebody.to_text(missing, gone, ""), gone, "").error == missing.error != "",
          "text: a missing file's error stays while it is missing")


def test_place():
    path, made, _faces = body_file()
    model, armature, joints, _markers, _weights = fixture.build_on_base(offset=(0.5, 0.3, 0.0), turn=40.0)
    found = sourcebody.read_file(path)
    result = sourcebody.match(sourcebody.model_joints(armature), found)
    check(result is not None and result.worst < 1e-5, "place: a moved and turned model matches the file ({:s} off)".format(
        mm(result.worst) if result else "none"))
    with sourcebody.loaded(path) as load:
        sourcebody.place(load, result.placement)
        placed = lineup.mesh_positions(load.body)
        check(np.abs(placed - lineup.apply_matrix(result.placement, made)).max() < 1e-5,
              "place: the body stands beside the model")
        head = np.array(load.armature.matrix_world @ load.armature.data.bones["Knee_L"].head_local)
        check(np.abs(head - joints["knee_l"]).max() < 1e-5, "place: its armature too")
    heeled = fixture.build_on_base(lift=0.12, name="Heeled")
    check(sourcebody.match(sourcebody.model_joints(heeled[1]), found) is None,
          "place: an outfit made on a base 12 cm higher doesn't match this file")
    # Outfits of one base put the head's joint in different places: 2.5 cm off, it neither stops the match nor
    # pulls the body aside. Any other joint that far off means another rig.
    for key, matches in (("head", True), ("neck", False)):
        moved = dict(fixture.base_joints())
        moved[key] = moved[key] + np.array((0.0, -0.025, 0.005))
        rig = fixture.armature_object("Moved " + key, moved, fixture.VRC_BONES,
                                      fixture.bone_list(moved, fixture.VRC_BONES))
        result = sourcebody.match(sourcebody.model_joints(rig), found)
        check((result is not None and result.worst < 1e-5) if matches else result is None,
              "place: a rig with its {:s} joint 2.5 cm off {:s} ({:s})".format(
                  key, "matches where it stands" if matches else "doesn't match",
                  mm(result.worst) + " off" if result else "none"))
    numbered = fixture.build()["anon_armature"]
    check(sourcebody.model_joints(numbered) is None, "place: a model without named bones of its own has nothing to match")


def planned(path, fit=True, reference=True, prepare=None, **outfit):
    """An outfit made on the base (passed to ``prepare`` first, if given), planned with the base file's body as
    reference (or without). Returns (model, armature, markers, weights, plan, the reference's lined-up positions or
    None)."""
    model, armature, _joints, markers, weights = fixture.build_on_base(**outfit)
    if prepare is not None:
        prepare(model)
    bpy.context.view_layer.update()
    body = bpy.context.scene.magic_fit.target
    if not reference:
        return model, armature, markers, weights, lineup.plan([model], armature, body,
                                                              bpy.context.evaluated_depsgraph_get(), fit=fit), None
    found = sourcebody.read_file(path)
    placing = sourcebody.match(sourcebody.model_joints(armature), found)
    with sourcebody.loaded(path) as load:
        sourcebody.place(load, placing.placement)
        result = lineup.plan([model], armature, body, bpy.context.evaluated_depsgraph_get(), fit=fit,
                             reference=load.body)
        lined = lineup.reference_positions(result)
        result.reference = None
    return model, armature, markers, weights, result, lined


def test_plan_with_reference():
    path, made, faces = body_file()
    model, _armature, _markers, _weights, result, lined = planned(path)
    check(result.meshes == [model] and len(result.mesh_parts) == 2 and len(result.mesh_weights) == 2 and
          len(result.mesh_rigid) == 2 and len(result.mesh_parts[1]) == len(made),
          "plan: the reference is planned after the model's meshes and is none of them")
    # Fit Shape pulls the innermost layer onto the FFXIV skin: with the base in the plan that is the base.
    body = bpy.context.scene.magic_fit.target
    positions, tris = lineup.body_surface(body, bpy.context.evaluated_depsgraph_get())
    tree = BVHTree.FromPolygons(positions.tolist(), tris.tolist(), all_triangles=True)

    def gaps(points):
        out = []
        for point in points:
            location, normal, _index, _distance = tree.find_nearest(point)
            out.append(np.dot(point - np.array(location), np.array(normal)))
        return np.array(out)

    torso = (made[:, 2] > 1.0) & (made[:, 2] < 1.3) & (np.abs(made[:, 0]) < 0.1)
    base_gap = np.median(gaps(lined[torso]))
    jacket = np.concatenate(lineup.moved_positions(result))
    jacket_torso = (jacket[:, 2] > 1.0) & (jacket[:, 2] < 1.3) & (np.abs(jacket[:, 0]) < 0.1)
    jacket_gap = np.median(gaps(jacket[jacket_torso]))
    check(abs(base_gap) < 0.003 and jacket_gap > base_gap + 0.003,
          "plan: the base lies on the body ({:s} off) and the jacket stays outside it ({:s} off)".format(
              mm(base_gap), mm(jacket_gap)))
    before = fixture.world_positions(model).copy()
    lineup.write_meshes(result)
    check(np.abs(fixture.world_positions(model) - jacket).max() < 2e-5 and
          np.abs(fixture.world_positions(model) - before).max() > 1e-3, "plan: only the model is written")


def test_plan_reference_unweighted():
    # A base with a bone below each hand that the outfit's rig lacks, the hands' ends weighted to it alone: in the
    # plan's groups those vertices have no weight. They take their nearest neighbor's, so the base lined up stays
    # whole where the field reads it. The outfit's own vertices without weight still move with the torso.
    path, made, _faces = body_file("mf_source_hand_ends.blend", hand_ends=True)
    with sourcebody.loaded(path) as load:
        extra = {group.index for group in load.body.vertex_groups if group.name in fixture.HAND_END_BONES}
        ends = np.array([vert.index for vert in load.body.data.vertices
                         if len(vert.groups) and all(element.group in extra for element in vert.groups)], dtype=np.int64)
        tris = lineup.mesh_tris(load.body)
    found = sourcebody.read_file(path)
    stripped = []

    def unweighted(model):
        # The jacket's own hands' ends lose every weight.
        points, joints = lineup.mesh_positions(model), fixture.base_joints()
        stripped.extend(int(k) for k in np.flatnonzero(fixture.at_hand_end(points, joints, "l") |
                                                         fixture.at_hand_end(points, joints, "r")))
        for group in model.vertex_groups:
            group.remove(stripped)

    model, armature, _markers, _weights, result, lined = planned(path, prepare=unweighted)
    check(len(ends) > 0 and sourcebody.match(sourcebody.model_joints(armature), found) is not None,
          "unweighted: a base with bones the outfit lacks still matches ({:d} vertices weighted to them alone)".format(
              len(ends)))
    rows = result.mesh_parts[len(result.meshes)].sum(axis=1)
    check((rows > 0.0).all(), "unweighted: every vertex of the base has weights in the plan ({:d} without)".format(
        int((rows <= 0.0).sum())))
    edges = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    edges = edges[np.isin(edges, ends).any(axis=1)]
    length = np.linalg.norm(made[edges[:, 0]] - made[edges[:, 1]], axis=1) * result.solution.scale
    ratio = float((np.linalg.norm(lined[edges[:, 0]] - lined[edges[:, 1]], axis=1) / length).max())
    check(ratio < 1.5, "unweighted: the base's hands' ends stay with their hands, no edge there over 1.5 times its "
                       "length ({:.3f})".format(ratio))
    stripped = np.array(stripped, dtype=np.int64)
    torso = result.solution.move(lineup.TORSO, lineup.mesh_positions(model)[stripped])
    off = float(np.abs(lineup.moved_positions(result)[0][stripped] - torso).max()) if len(stripped) else 0.0
    check(len(stripped) > 0 and not result.mesh_parts[0][stripped].any() and off < 1e-6,
          "unweighted: the outfit's own vertices without weight keep none and move with the torso ({:d}, {:.1e} m "
          "off)".format(len(stripped), off))


def test_plan_reference_changes_the_fit():
    # That a plan without a reference is today's plan is held by the Line Up and unrigged pieces tests, which this
    # task runs unchanged. Here: the plan has no trace of a reference without one, and differs with one.
    path, _made, _faces = body_file()
    _model, _armature, _markers, _weights, plain, _none = planned(path, reference=False)
    first = np.concatenate(lineup.moved_positions(plain))
    check(plain.reference is None and len(plain.mesh_parts) == 1 and len(plain.mesh_weights) == 1,
          "plan: without a reference the plan holds the model's meshes only")
    path, _made, _faces = body_file()
    _model, _armature, _markers, _weights, with_base, _lined = planned(path)
    torso = (first[:, 2] > 1.0) & (first[:, 2] < 1.3) & (np.abs(first[:, 0]) < 0.1)
    apart = np.linalg.norm(np.concatenate(lineup.moved_positions(with_base)) - first, axis=1)[torso]
    check(np.median(apart) > 0.003, "plan: with the base in it, the jacket ends elsewhere ({:s})".format(mm(np.median(apart))))


TORSO_BONES = {"Hips", "Spine", "Chest"}


def room(points, weights, markers, surface, faces):
    """How far the torso points of an outfit lie outside a body's surface (signed, per point)."""
    tree = BVHTree.FromPolygons([tuple(p) for p in surface], [tuple(f) for f in faces])
    picked = [k for k, weight in enumerate(weights) if set(weight) <= TORSO_BONES and k not in markers]
    out = []
    for k in picked:
        location, normal, _index, _distance = tree.find_nearest(points[k])
        out.append(np.dot(points[k] - np.array(location), np.array(normal)))
    return np.array(out)


def routed(path, fitted=True, prepare=None, **outfit):
    """An outfit made on the base, lined up around the base file's body (``fitted``) or without it, eased and
    written. Returns (model, markers, weights, as made, plan, settled, where the bones stage put it): the last
    is taken before the write, since `lineup.moved_positions` reads the mesh as it is."""
    model, armature, _joints, markers, weights = fixture.build_on_base(**outfit)
    if prepare is not None:
        prepare(model)
    bpy.context.view_layer.update()
    made = lineup.mesh_positions(model)
    body = bpy.context.scene.magic_fit.target
    if fitted:
        found = sourcebody.read_file(path)
        placing = sourcebody.match(sourcebody.model_joints(armature), found)
        with sourcebody.loaded(path) as load:
            sourcebody.place(load, placing.placement)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            result = lineup.plan([model], armature, body, depsgraph, fit=True, reference=load.body)
            moved = lineup.moved_positions(result)[0]
            settled = sourcebody.fit(result, body, depsgraph, found.body)
            result.reference = None
    else:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        result = lineup.plan([model], armature, body, depsgraph, fit=True)
        moved = lineup.moved_positions(result)[0]
        settled = lineup.ease(result, body, depsgraph)
    lineup.write_meshes(result)
    return model, markers, weights, made, result, settled, moved


def test_fit_keeps_the_room():
    # The jacket was made 10 % looser than its base. Around the base it keeps that room on the FFXIV body; fitted on
    # its own, it is pulled onto the skin.
    kept = {}
    for fitted in (True, False):
        path, base, faces = body_file()
        model, markers, weights, made, result, settled, _moved = routed(path, fitted)
        body = bpy.context.scene.magic_fit.target
        positions, tris = lineup.body_surface(body, bpy.context.evaluated_depsgraph_get())
        designed = room(made, weights, markers, base, faces) * result.solution.scale
        after = room(lineup.mesh_positions(model), weights, markers, positions, tris.tolist())
        kept[fitted] = (float(np.mean(np.abs(after - designed) <= 0.002)), float(np.median(after)), float(np.median(designed)))
    check(kept[True][0] > 0.6 and kept[True][0] > kept[False][0] + 0.3,
          "route: around its base {:.0f} % of the jacket's torso keeps its room within 2 mm, on its own {:.0f} % "
          "(room {:s} and {:s}, made with {:s})".format(100 * kept[True][0], 100 * kept[False][0], mm(kept[True][1]),
                                                        mm(kept[False][1]), mm(kept[True][2])))


def test_fit_sets_the_extra_move():
    path, _base, _faces = body_file()
    before = snapshot()
    model, _markers, _weights, made, result, settled, moved = routed(path)
    check(result.eased is settled and np.allclose(result.mesh_shift[0], settled.positions - moved) and
          np.abs(lineup.mesh_positions(model) - settled.positions).max() < 2e-5,
          "route: the plan carries the field's and the pass's move, and the mesh shows it")
    # Resize's Bridge lifts the inner sides of the fixture's two parallel leg tubes, 22 mm apart all the way down.
    # No real body has that shape, so the inner legs are left out of this measure.
    tris = lineup.mesh_tris(model)
    inner = (np.abs(made[:, 0]) < 0.04) & (made[:, 2] < 0.95)
    surface = easing.Surface(made * result.solution.scale, tris[~inner[tris].any(axis=1)])
    worst = easing.worst_edge(surface, made, settled.positions, result.solution.scale)
    check(np.isfinite(settled.positions).all() and worst < 1.6,
          "route: away from the inner legs no edge ends over 1.6 times its length ({:.2f})".format(worst))
    names = snapshot()
    check(all(names[kind] == before[kind] for kind in ("collections", "libraries", "materials", "images")) and
          set(names["objects"]) - set(before["objects"]) == {"Jacket", "Jacket Armature"},
          "route: nothing of the body file is left")


def test_fit_refused():
    # The body stands a meter beside the model: the shapes don't lie on each other, and Resize says so.
    path, _base, _faces = body_file()
    model, armature, _joints, _markers, _weights = fixture.build_on_base()
    bpy.context.view_layer.update()
    body = bpy.context.scene.magic_fit.target
    found = sourcebody.read_file(path)
    aside = sourcebody.match(sourcebody.model_joints(armature), found).placement.copy()
    aside[0, 3] += 1.0
    with sourcebody.loaded(path) as load:
        sourcebody.place(load, aside)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        result = lineup.plan([model], armature, body, depsgraph, fit=True, reference=load.body)
        try:
            sourcebody.fit(result, body, depsgraph, "Base Body")
            check(False, "refused: bodies that don't lie on each other raise")
        except sourcebody.Refused as error:
            check("'Base Body'" in str(error) and "'Body'" in str(error) and result.mesh_shift == [] and
                  result.eased is None,
                  "refused: with Resize's reason, and the plan left without an extra move ({})".format(error))


def test_fit_shape_keys_and_transform():
    def keyed(model):
        model.shape_key_add(name="Basis", from_mix=False)
        key = model.shape_key_add(name="Wave", from_mix=False)
        co = np.empty(len(key.data) * 3)
        key.data.foreach_get("co", co)
        co = co.reshape(-1, 3)
        co[co[:, 2] > 1.3, 1] -= 0.02
        key.data.foreach_set("co", co.ravel())
        key.value = 0.5

    def keyed_and_turned(model):
        from mathutils import Matrix
        keyed(model)
        matrix = Matrix.Rotation(np.radians(90.0), 4, 'Z') @ Matrix.Scale(0.5, 4)
        model.data.transform(matrix.inverted(), shape_keys=True)
        model.matrix_world = model.matrix_world @ matrix

    def keyed_and_exact(model):
        # Every number of this transform is exact in floating point: half a turn about Z and half the size.
        from mathutils import Matrix
        keyed(model)
        model.data.transform(Matrix.Diagonal((-2.0, -2.0, 2.0, 1.0)), shape_keys=True)
        model.rotation_mode = 'QUATERNION'
        model.rotation_quaternion = (0.0, 0.0, 0.0, 1.0)
        model.scale = (0.5, 0.5, 0.5)

    made, shown, written, waves = [], [], [], []
    for prepare in (keyed, keyed_and_exact, keyed_and_turned):
        path, _base, _faces = body_file()
        model, _markers, _weights, first, result, settled, _moved = routed(path, prepare=prepare)
        made.append(first.copy())
        shown.append(lineup.mesh_positions(model).copy())
        written.append(float(np.abs(shown[-1] - settled.positions).max()))
        waves.append(fixture.world_positions(model, "Wave") - fixture.world_positions(model, "Basis"))
        check([block.name for block in model.data.shape_keys.key_blocks] == ["Basis", "Wave"], "keys: the same keys after")
    apart = float(np.abs(shown[1] - shown[0]).max())
    check(apart < 1e-4, "keys: a mesh object with its own scale and half a turn ends in the same place ({:.1e} m)".format(apart))
    # A quarter turn is never exact in floating point, so on this fixture its result may differ from the plain run's.
    apart = float(np.abs(made[2] - made[0]).max())
    check(apart < 1e-6, "keys: a mesh object turned a quarter and scaled is read where it stands ({:.1e} m)".format(apart))
    # With keys in use the shown mix is the mix of the keys as the bones stage moved each: Fit Shape's capped move makes
    # that differ from the bones stage of the mix by a fraction of a millimeter. A wrong turn or scale on the write
    # would add centimeters to the turned run only.
    check(abs(written[2] - written[0]) < 2e-5, "keys: and is written where the route put it, as near as the plain one "
                                               "({:s} against {:s})".format(mm(written[2]), mm(written[0])))
    # Without the field and the pass: the bones stage alone, with the body in the plan.
    path, _base, _faces = body_file()
    model, armature, _joints, _markers, _weights = fixture.build_on_base()
    keyed(model)
    bpy.context.view_layer.update()
    found = sourcebody.read_file(path)
    with sourcebody.loaded(path) as load:
        sourcebody.place(load, sourcebody.match(sourcebody.model_joints(armature), found).placement)
        result = lineup.plan([model], armature, bpy.context.scene.magic_fit.target,
                             bpy.context.evaluated_depsgraph_get(), fit=True, reference=load.body)
        result.reference = None
    lineup.write_meshes(result)
    bones_only = fixture.world_positions(model, "Wave") - fixture.world_positions(model, "Basis")
    check(np.abs(waves[0] - bones_only).max() < 1e-6, "keys: each key's difference from the basis is the bones stage's")
    check(np.abs(shown[0] - lineup.mesh_positions(model)).max() > 1e-3, "keys: the shown shape moved with the field")


def cut_chest(model):
    """Cut the jacket's chest into loose faces: every vertex there gets copies at its spot. Copies with the same
    weights stay together through the bones stage, so Resize takes them for one part with the jacket: four small
    loose triangles are added too, each with a corner on a vertex of the chest's middle ring and 2 % of its weight
    on another torso bone. The bones stage moves them a little off the jacket, and the field then moves them
    rigidly."""
    import bmesh
    from mathutils import Vector
    mesh = bmesh.new()
    mesh.from_mesh(model.data)
    band = [edge for edge in mesh.edges if all(1.15 < vertex.co.z < 1.25 for vertex in edge.verts)]
    bmesh.ops.split_edges(mesh, edges=band)
    deform = mesh.verts.layers.deform.verify()
    torso = [model.vertex_groups[name].index for name in ("Spine", "Chest", "Hips")]
    spots = {}
    for vertex in mesh.verts:
        if 1.15 < vertex.co.z < 1.25:
            spots.setdefault(tuple(round(value, 6) for value in vertex.co), vertex)
    ring = sorted((vertex for vertex in spots.values() if abs(vertex.co.z - 1.2) < 0.005),
                  key=lambda vertex: np.arctan2(vertex.co.y, vertex.co.x))
    for corner in ring[::max(len(ring) // 4, 1)][:4]:
        weights = dict(corner[deform].items())
        other = min(torso, key=lambda group: weights.get(group, 0.0))
        bent = {group: 0.98 * weight for group, weight in weights.items()}
        bent[other] = bent.get(other, 0.0) + 0.02
        along = Vector((-corner.co.y, corner.co.x, 0.0)).normalized() * 0.008
        new = [mesh.verts.new(corner.co), mesh.verts.new(corner.co + along),
               mesh.verts.new(corner.co + Vector((0.0, 0.0, 0.005)))]
        for vertex in new:
            for group, weight in bent.items():
                vertex[deform][group] = weight
        mesh.faces.new(new)
    mesh.to_mesh(model.data)
    mesh.free()
    model.data.update()


def test_carry_closes_seams():
    # The field moves the cut chest's small loose triangles rigidly and the jacket they touch point by point: what
    # carry returns is the field's own result with every group of points that shared a spot put on its middle.
    from magic_fit import resizing
    path, _base, _faces = body_file()
    model, armature, _joints, _markers, _weights = fixture.build_on_base()
    cut_chest(model)
    bpy.context.view_layer.update()
    body = bpy.context.scene.magic_fit.target
    found = sourcebody.read_file(path)
    placing = sourcebody.match(sourcebody.model_joints(armature), found)
    raw, real = [], resizing.ShapeChange.apply

    def kept(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        raw.append(np.array(out, dtype=np.float64))
        return out

    with sourcebody.loaded(path) as load:
        sourcebody.place(load, placing.placement)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        result = lineup.plan([model], armature, body, depsgraph, fit=True, reference=load.body)
        made = np.concatenate([lineup.mesh_positions(obj) for obj in result.meshes])
        resizing.ShapeChange.apply = kept
        try:
            returned = sourcebody.carry(result, body, depsgraph, found.body)
        finally:
            resizing.ShapeChange.apply = real
        result.reference = None
    surface = easing.Surface(made * result.solution.scale, np.zeros((0, 3), dtype=np.int64))

    def apart(positions):
        return float(np.linalg.norm(positions - surface.spread(surface.gather(positions)), axis=1).max())

    field = raw[-1] if raw else np.zeros((0, 3))
    check(len(raw) == 1 and apart(field) > 1e-6,
          "seams: the field alone leaves points that shared a spot up to {:.1e} m from their middle".format(apart(field)))
    check(apart(returned) < 1e-9, "seams: carry puts every group of them on one spot ({:.1e} m)".format(apart(returned)))
    drift = float(np.abs(surface.gather(returned) - surface.gather(field)).max())
    check(drift < 1e-9, "seams: each group stays at the middle of where the field put it ({:.1e} m)".format(drift))
    alone = np.bincount(surface.merge)[surface.merge] == 1
    off = float(np.abs(returned[alone] - field[alone]).max()) if alone.any() else 0.0
    check(alone.any() and off <= 1e-12,
          "seams: points that shared no spot keep where the field put them ({:.1e} m, {:d} points)".format(
              off, int(alone.sum())))


def test_fit_keeps_seams_closed():
    # The jacket's chest cut into loose faces: every vertex there has copies at its spot. They must stay together
    # through the field and the pass.
    path, _base, _faces = body_file()
    model, _markers, _weights, made, result, settled, moved = routed(path, prepare=cut_chest)
    surface = easing.Surface(made, lineup.mesh_tris(model))
    check(surface.count < len(made) - 50, "seams: the cut left {:d} vertices at shared spots".format(len(made) - surface.count))

    def apart(positions):
        return float(np.linalg.norm(positions - surface.spread(surface.gather(positions)), axis=1).max())

    check(apart(settled.positions) < 1e-6,
          "seams: points that shared a spot end on one spot ({:s}, from {:s} after the bones stage)".format(
              mm(apart(settled.positions)), mm(apart(moved))))
    check(apart(lineup.mesh_positions(model)) < 2e-5, "seams: and the written mesh shows them closed")


def test_fit_progress():
    path, _base, _faces = body_file()
    model, armature, _joints, _markers, _weights = fixture.build_on_base()
    bpy.context.view_layer.update()
    body = bpy.context.scene.magic_fit.target
    found = sourcebody.read_file(path)
    seen = []
    with sourcebody.loaded(path) as load:
        sourcebody.place(load, sourcebody.match(sourcebody.model_joints(armature), found).placement)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        result = lineup.plan([model], armature, body, depsgraph, fit=True, reference=load.body)
        sourcebody.fit(result, body, depsgraph, found.body, seen.append)
    check(len(seen) >= 1 and all(0.0 <= value <= 1.0 for value in seen) and seen == sorted(seen),
          "route: progress is told as it goes ({:d} steps)".format(len(seen)))


REAL_SETTINGS = sourcebody.settings


def with_list(paths, meshes=()):
    """Point Line Up at a list of body files, as the preferences would (the add-on isn't enabled as such in the
    tests): a stand-in for the preferences' Source Bodies. With None, the real setting again."""
    if paths is None:
        sourcebody.settings = REAL_SETTINGS
        return None
    if not hasattr(bpy.types.WindowManager, "mf_test_source_bodies"):
        bpy.types.WindowManager.mf_test_source_bodies = bpy.props.PointerProperty(type=magic_fit.preferences.SourceBodies)
    bodies = bpy.context.window_manager.mf_test_source_bodies
    bodies.entries.clear()
    sourcebody.settings = lambda: bpy.context.window_manager.mf_test_source_bodies
    for k, path in enumerate(paths):
        entry = bodies.entries.add()
        if k < len(meshes):
            entry.mesh = meshes[k]
        entry.path = path
    return bodies


def two_files():
    """A flat and a heeled base file, in a clean scene with the FFXIV body."""
    flat = os.path.join(tempfile.gettempdir(), "mf_source_flat.blend")
    heeled = os.path.join(tempfile.gettempdir(), "mf_source_heeled.blend")
    fixture.clear()
    fixture.write_source_body_blend(flat)
    fixture.write_source_body_blend(heeled, lift=0.12)
    body, _skeleton, _joints = fixture.build_body()
    bpy.context.scene.magic_fit.target = body
    return flat, heeled


def test_registered():
    check(sourcebody.settings() is None and sourcebody.listed() == [],
          "list: none while the add-on isn't enabled as such (in the tests)")
    properties = magic_fit.preferences.MagicFitPreferences.bl_rna.properties
    check("source_bodies" in properties and properties["source_bodies"].fixed_type.identifier == "SourceBodies",
          "list: the preferences have Source Bodies")
    check(hasattr(bpy.types, "MAGIC_FIT_OT_add_source_body") and hasattr(bpy.types, "MAGIC_FIT_OT_remove_source_body") and
          hasattr(bpy.types, "MAGIC_FIT_UL_source_bodies"), "list: its list and its two operators are registered")
    settings = bpy.context.scene.body_fit_brush.bl_rna.properties
    check("lineup_use_source_body" in settings and settings["lineup_use_source_body"].default is True,
          "setting: lineup_use_source_body, on by default")


def test_listed_and_choose():
    flat, heeled = two_files()
    try:
        bodies = with_list([flat, heeled])
        found = sourcebody.listed()
        check([item.path for item in found] == [flat, heeled] and all(item.found.body == "Base Body" for item in found),
              "list: both files, read when their path was set")
        _model, armature, _joints, _markers, _weights = fixture.build_on_base(lift=0.12)
        choice = sourcebody.choose(armature)
        check(choice is not None and choice.listed.path == heeled and choice.match.worst < 1e-5,
              "choose: the outfit made on the heeled base takes the heeled file")
        bodies.entries[1].read = ""
        check(sourcebody.listed()[1].found is None and sourcebody.choose(armature) is None,
              "list: a file not read gives nothing to choose")
        sourcebody.refresh()
        check(sourcebody.choose(armature) is not None, "list: refresh reads it")
        os.utime(heeled, (os.path.getatime(heeled), os.path.getmtime(heeled) + 5.0))
        filebodies.forget_stamps()
        check(sourcebody.listed()[1].found is None, "list: a file changed on disk counts as not read")
        bpy.ops.magic_fit.remove_source_body()
        bpy.ops.magic_fit.add_source_body()
        check(len(bodies.entries) == 2 and bodies.active == 1 and bodies.entries[1].path == "" and
              [item.path for item in sourcebody.listed()] == [heeled],
              "list: Remove takes the active entry out, Add appends an empty one and makes it active")
    finally:
        with_list(None)


def test_note_names_the_file_the_run_uses():
    # A base and a copy of it under another name both match: the first in the list is taken, and the panel says so.
    flat, _heeled = two_files()
    copy = os.path.join(tempfile.gettempdir(), "mf_source_flat_copy.blend")
    with open(flat, "rb") as source, open(copy, "wb") as target:
        target.write(source.read())
    model, armature, _joints, _markers, _weights = fixture.build_on_base()
    fixture.select([model])
    bpy.context.scene.body_fit_brush.lineup_fit_shape = True
    try:
        for paths in ([flat, copy], [copy, flat]):
            with_list(paths)
            choice = sourcebody.choose(armature)
            note = operators.source_body_note(bpy.context)
            check(choice.listed.path == paths[0] and note == "'Base Body' from {:s}".format(os.path.basename(paths[0])),
                  "note: of two files that match, the first listed is named and used ({})".format(note))
        # The first file changed on disk: reading it again can change the choice, so no body is named until then.
        bodies = with_list([flat, copy])
        os.utime(flat, (os.path.getatime(flat), os.path.getmtime(flat) + 5.0))
        filebodies.forget_stamps()
        check(operators.source_body_note(bpy.context) == "Read when Line Up runs" and
              sourcebody.choose(armature).listed.path == copy,
              "note: while a listed file waits to be read, the panel names no body")
        sourcebody.refresh()
        check(operators.source_body_note(bpy.context) == "'Base Body' from {:s}".format(os.path.basename(flat)),
              "note: once it is read, the first listed is named again")
    finally:
        with_list(None)


def test_notes():
    flat, heeled = two_files()
    model, _armature, _joints, _markers, _weights = fixture.build_on_base()
    fixture.select([model])
    settings = bpy.context.scene.body_fit_brush
    settings.lineup_fit_shape = True
    try:
        with_list([])
        check(operators.source_body_note(bpy.context) == "None listed in Magic Fit's preferences", "note: nothing listed")
        bodies = with_list([heeled])
        check(operators.source_body_note(bpy.context) == "No source body for this model", "note: no listed body matches")
        bodies.entries[0].read = ""
        check(operators.source_body_note(bpy.context) == "Read when Line Up runs", "note: a file not read yet")
        with_list([flat])
        settings.lineup_fit_shape = False
        check(operators.source_body_note(bpy.context) == "Needs Fit Shape", "note: Fit Shape is off")
        settings.lineup_fit_shape = True
        fixture.select([])
        check(operators.source_body_note(bpy.context) is None, "note: none while Line Up isn't ready")
    finally:
        with_list(None)


def test_list_marks_the_preferences_changed():
    # Blender marks the preferences changed (for Auto-Save Preferences) for fields of the add-on's preferences
    # themselves, not of a property group inside them, and never for a write from Python: the list marks them itself.
    flat, _heeled = two_files()
    preferences = bpy.context.preferences
    dirty = preferences.is_dirty
    try:
        bodies = with_list([])
        for what, change in (("Add", lambda: bpy.ops.magic_fit.add_source_body()),
                             ("setting a path", lambda: setattr(bodies.entries[0], "path", flat)),
                             ("setting a mesh", lambda: setattr(bodies.entries[0], "mesh", "Base Body")),
                             ("clearing a path", lambda: setattr(bodies.entries[0], "path", "")),
                             ("Remove", lambda: bpy.ops.magic_fit.remove_source_body())):
            preferences.is_dirty = False
            change()
            check(preferences.is_dirty, "list: {:s} marks the preferences changed, so they are saved".format(what))
        # Line Up reads a file changed on disk again: what it keeps is saved too, so the next session needn't.
        with_list([flat])
        preferences.is_dirty = False
        sourcebody.refresh()
        check(not preferences.is_dirty, "list: a refresh that reads nothing leaves the preferences unchanged")
        os.utime(flat, (os.path.getatime(flat), os.path.getmtime(flat) + 5.0))
        preferences.is_dirty = False
        sourcebody.refresh()
        check(preferences.is_dirty, "list: a refresh that reads a changed file again marks the preferences changed")
    finally:
        preferences.is_dirty = dirty
        with_list(None)


@contextlib.contextmanager
def recorded():
    """What Line Up's report is made of while the block runs: yields a dict that lists, for the operator's
    `source_notes` and `fit_detail`, the arguments of each call and what it returned."""
    calls = {"source_notes": [], "fit_detail": []}
    real = {name: getattr(operators, name) for name in calls}

    def recorder(name):
        def call(*args):
            out = real[name](*args)
            calls[name].append((args, out))
            return out
        return call

    try:
        for name in calls:
            setattr(operators, name, recorder(name))
        yield calls
    finally:
        for name, function in real.items():
            setattr(operators, name, function)


def operated(paths, outfit=None, **properties):
    """Line Up through its operator on an outfit made on the base (``outfit``: what `fixture.build_on_base` takes),
    with ``paths`` listed. The scene must hold the FFXIV body already. Returns (result, world positions after,
    model, what `recorded` recorded)."""
    model, _armature, _joints, _markers, _weights = fixture.build_on_base(**(outfit or {}))
    settings = bpy.context.scene.body_fit_brush
    settings.lineup_stretch = True
    settings.lineup_fit_shape = True
    settings.lineup_use_source_body = True
    fixture.select([model])
    with_list(paths)
    try:
        with recorded() as calls:
            result = bpy.ops.magic_fit.line_up(**properties)
    finally:
        with_list(None)
    model = bpy.data.objects["Jacket"]
    return result, fixture.world_positions(model).copy(), model, calls


def plain_run(outfit=None):
    """What Line Up gives the same outfit with nothing listed: today's result."""
    path, _base, _faces = body_file()
    return operated([], outfit)[1], path


def reported(calls):
    """What `recorded` recorded: the source body each fit_detail call was given, and what each source_notes call
    returned."""
    return [args[1] for args, _out in calls["fit_detail"]], [out for _args, out in calls["source_notes"]]


OUTFIT = dict(offset=(0.5, 0.3, 0.0), turn=40.0)  # an outfit standing apart from the body, turned


def test_operator_uses_the_body():
    plain, _path = plain_run(OUTFIT)
    path, _base, _faces = body_file()
    before = snapshot()
    result, positions, model, calls = operated([path], OUTFIT)
    check(result == {'FINISHED'} and np.abs(positions - plain).max() > 0.003,
          "operator: with its base listed, the jacket ends elsewhere than without ({:s})".format(
              mm(np.abs(positions - plain).max())))
    around, notes = reported(calls)
    check(around == [("Base Body", os.path.basename(path))] and notes == [[]],
          "operator: the report says the shape was fitted around the listed body, and nothing more ({}, {})".format(
              around, notes))
    names = snapshot()
    check(all(names[kind] == before[kind] for kind in ("collections", "libraries", "materials", "images")) and
          set(names["objects"]) - set(before["objects"]) == {"Jacket", "Jacket Armature"},
          "operator: nothing of the body file is left in the scene")
    # Topology: the same outfit built again, untouched, has the same vertices, faces and groups.
    fresh, _rig, _joints, _markers, _weights = fixture.build_on_base(name="Untouched")
    check(len(model.data.vertices) == len(fresh.data.vertices) and
          [tuple(polygon.vertices) for polygon in model.data.polygons] ==
          [tuple(polygon.vertices) for polygon in fresh.data.polygons] and
          [group.name for group in model.vertex_groups] == [group.name for group in fresh.vertex_groups] and
          model.data.shape_keys is None, "operator: vertices, faces and groups are the same after")
    armature = bpy.data.objects["Jacket Armature"]
    joints = fixture.BODY_JOINTS
    head = np.array(armature.matrix_world @ armature.data.bones["Knee_L"].head_local)
    start = np.linalg.norm(fixture.base_joints(**OUTFIT)["knee_l"] - np.array(joints["knee_l"]))
    check(start > 0.1, "operator: the outfit's knee started {:s} from the body's knee".format(mm(start)))
    check(np.linalg.norm(head - np.array(joints["knee_l"])) < 0.02,
          "operator: the outfit's rest pose moved with the bones stage ({:s} from the body's knee)".format(
              mm(np.linalg.norm(head - np.array(joints["knee_l"])))))
    check(bpy.context.scene.body_fit_brush.lineup_use_source_body is True, "operator: the panel's setting stays on")


def test_operator_switched_off_or_no_match():
    plain, _path = plain_run()
    path, _base, _faces = body_file()
    result, positions, _model, _calls = operated([path], use_source_body=False)
    check(result == {'FINISHED'} and np.abs(positions - plain).max() < 1e-6 and
          bpy.context.scene.body_fit_brush.lineup_use_source_body is False,
          "operator: Use Source Body off gives today's result, and the panel's setting follows")
    path, _base, _faces = body_file()
    result, positions, _model, _calls = operated([path], fit_shape=False)
    _path2, _base2, _faces2 = body_file()
    no_fit = operated([], fit_shape=False)[1]
    check(np.abs(positions - no_fit).max() < 1e-6, "operator: without Fit Shape there is no source body")
    flat, heeled = two_files()
    result, positions, _model, _calls = operated([heeled])
    check(result == {'FINISHED'} and np.abs(positions - plain).max() < 1e-6,
          "operator: a listed body that doesn't match gives today's result")


def test_operator_without_scipy():
    from magic_fit.robust_transfer import dependencies
    path, _base, _faces = body_file()
    dependencies.missing()
    saved = dependencies._missing
    dependencies._missing = ["SciPy"]
    try:
        bare = operated([])[1]
        path, _base, _faces = body_file()
        result, positions, _model, _calls = operated([path])
    finally:
        dependencies._missing = saved
    check(result == {'FINISHED'} and np.abs(positions - bare).max() < 1e-6,
          "operator: without SciPy the body is not used and the model is lined up as it was")


def test_operator_route_fails():
    plain, _path = plain_run()
    path, _base, _faces = body_file()
    before = snapshot()
    real = sourcebody.fit

    def broken(*args, **kwargs):
        raise RuntimeError("halfway")

    sourcebody.fit = broken
    printed = io.StringIO()
    try:
        with contextlib.redirect_stderr(printed):
            result, positions, _model, calls = operated([path])
    finally:
        sourcebody.fit = real
    names = snapshot()
    check(result == {'FINISHED'} and np.abs(positions - plain).max() < 1e-6,
          "operator: when the route with the body fails, the model is lined up as without it")
    check(names["collections"] == before["collections"] and "Base Body" not in names["objects"],
          "operator: and nothing of the body file is left")
    around, notes = reported(calls)
    failures = [args[2] for args, _out in calls["source_notes"]]
    check(failures == [("Base Body", "halfway")] and notes == [[('WARNING', "Source body 'Base Body' not used: halfway")]]
          and around == [None], "operator: the report names the body and why it was not used ({}, {})".format(notes, around))
    check("RuntimeError: halfway" in printed.getvalue(),
          "operator: an error nobody expected on the route prints its traceback to the console")
    from magic_fit import resizing
    path, _base, _faces = body_file()
    real_check = resizing.check_shape_match
    resizing.check_shape_match = lambda match, name, other: "Only 12% of '{:s}' lies over '{:s}': line them up on " \
                                                            "each other first".format(name, other)
    printed = io.StringIO()
    try:
        with contextlib.redirect_stderr(printed):
            result, positions, _model, calls = operated([path])
    finally:
        resizing.check_shape_match = real_check
    check(result == {'FINISHED'} and np.abs(positions - plain).max() < 1e-6,
          "operator: a body pair Resize refuses gives today's result")
    around, notes = reported(calls)
    check(notes == [[('WARNING', "Source body 'Base Body' not used: Only 12% of 'Base Body' lies over 'Body': line them "
                                 "up on each other first")]] and around == [None],
          "operator: the report gives Resize's reason ({}, {})".format(notes, around))
    check(printed.getvalue() == "", "operator: a refused pair prints nothing to the console ({:d} characters)".format(
        len(printed.getvalue())))


def test_operator_stale_and_missing_files():
    plain, _path = plain_run()
    path, _base, _faces = body_file("mf_source_touched.blend")
    model, _armature, _joints, _markers, _weights = fixture.build_on_base()
    fixture.select([model])
    settings = bpy.context.scene.body_fit_brush
    settings.lineup_stretch, settings.lineup_fit_shape, settings.lineup_use_source_body = True, True, True
    try:
        with_list([path])
        os.utime(path, (os.path.getatime(path), os.path.getmtime(path) + 5.0))
        filebodies.forget_stamps()
        check(operators.source_body_note(bpy.context) == "Read when Line Up runs", "stale: the panel says the file is read at the run")
        result = bpy.ops.magic_fit.line_up()
        positions = fixture.world_positions(bpy.data.objects["Jacket"]).copy()
        check(result == {'FINISHED'} and np.abs(positions - plain).max() > 0.003, "stale: the run reads the file again and uses it")
    finally:
        with_list(None)
    gone = os.path.join(tempfile.gettempdir(), "mf_source_gone.blend")
    path, _base, _faces = body_file("mf_source_gone.blend")
    model, _armature, _joints, _markers, _weights = fixture.build_on_base()
    fixture.select([model])
    try:
        with_list([gone])
        os.remove(gone)
        with recorded() as calls:
            result = bpy.ops.magic_fit.line_up()
        positions = fixture.world_positions(bpy.data.objects["Jacket"]).copy()
        check(result == {'FINISHED'} and np.abs(positions - plain).max() < 1e-6,
              "missing: a listed file that is gone gives today's result")
        _around, notes = reported(calls)
        check(len(notes) == 1 and len(notes[0]) == 2 and notes[0][0] == ('INFO', "No source body for this model") and
              notes[0][1][0] == 'WARNING' and notes[0][1][1].startswith("'mf_source_gone.blend' not read: "),
              "missing: the report says no body was found, and names the file that is gone ({})".format(notes))
    finally:
        with_list(None)
    # A listed file that is no .blend, under a .blend name.
    other = os.path.join(tempfile.gettempdir(), "mf_source_text.blend")
    path, _base, _faces = body_file()
    with open(other, "w") as handle:
        handle.write("not a blend")
    model, _armature, _joints, _markers, _weights = fixture.build_on_base()
    fixture.select([model])
    try:
        with_list([other])
        with recorded() as calls:
            result = bpy.ops.magic_fit.line_up()
        positions = fixture.world_positions(bpy.data.objects["Jacket"]).copy()
        _around, notes = reported(calls)
        check(result == {'FINISHED'} and np.abs(positions - plain).max() < 1e-6 and len(notes) == 1 and
              len(notes[0]) == 2 and notes[0][1][0] == 'WARNING' and
              notes[0][1][1].startswith("'mf_source_text.blend' not read: ") and "isn't a .blend file" in notes[0][1][1],
              "not a blend: a listed file that is no .blend gives today's result, and the report names it ({})".format(
                  notes[0][1:] if notes else notes))
    finally:
        with_list(None)


def test_operator_takes_the_first_of_equals():
    # A base and a copy of it under another name both match: the run fits around the first listed, the file the
    # panel names.
    for swapped in (False, True):
        flat, _heeled = two_files()
        copy = os.path.join(tempfile.gettempdir(), "mf_source_flat_copy.blend")
        with open(flat, "rb") as source, open(copy, "wb") as target:
            target.write(source.read())
        paths = [copy, flat] if swapped else [flat, copy]
        model, _armature, _joints, _markers, _weights = fixture.build_on_base()
        settings = bpy.context.scene.body_fit_brush
        settings.lineup_stretch, settings.lineup_fit_shape, settings.lineup_use_source_body = True, True, True
        fixture.select([model])
        try:
            with_list(paths)
            note = operators.source_body_note(bpy.context)
            with recorded() as calls:
                result = bpy.ops.magic_fit.line_up()
        finally:
            with_list(None)
        around, _notes = reported(calls)
        first = os.path.basename(paths[0])
        check(result == {'FINISHED'} and around == [("Base Body", first)] and note == "'Base Body' from " + first,
              "first of equals: the run fits around the first listed, the one the panel names ({}, {!r})".format(
                  around, note))


def test_report_texts():
    empty = np.zeros((0, 3))
    settled = easing.Settled(empty, [True, False], [0, 0], [1000, 1000], 0.0)
    check(operators.ease_notes(settled, ["Top", "Bands"], fitted=True) ==
          [('INFO', "Fitted but not eased, easing would not have improved it: 'Bands'")],
          "report: a mesh the check drops after the field is fitted, not left as lined up")
    check(operators.ease_notes(settled, ["Top", "Bands"]) ==
          [('INFO', "Left as lined up, easing would not have improved it: 'Bands'")], "report: without a body, as before")

    class Shape:
        before, after = 0.0061, 0.0024

    class Plan:
        shape = Shape()

    check(operators.fit_detail(Plan(), ("BODY", "base.blend")) == "shape fitted around 'BODY' (base.blend)" and
          operators.fit_detail(Plan(), None) == "shape fitted: typically 2.4 mm off the body, from 6.1 mm",
          "report: the shape's detail names the source body and its file, or says how close the fit is")

    class Unfitted:
        shape = None

    check(operators.fit_detail(Unfitted(), None) is None, "report: without Fit Shape there is no such detail")
    read = sourcebody.Listed("C:/bases/heeled.blend", "", sourcebody.Found(body="BODY"))
    broken = sourcebody.Listed("C:/bases/gone.blend", "", sourcebody.Found(error="The source body file 'C:/bases/gone.blend' doesn't exist"))
    choice = sourcebody.Choice(read, sourcebody.Match(np.eye(4), 0.0))
    check(operators.source_notes([read, broken], choice, None) == [] and operators.source_notes([], None, None) == [],
          "report: nothing to say when a body was used, or when none is listed")
    check(operators.source_notes([read, broken], None, None) ==
          [('INFO', "No source body for this model"),
           ('WARNING', "'gone.blend' not read: The source body file 'C:/bases/gone.blend' doesn't exist")],
          "report: no match is said, and a file that couldn't be read is named with the reason")
    check(operators.source_notes([read], choice, ("BODY", "Only 12% of 'BODY' lies over 'Body': line them up on each "
                                                         "other first")) ==
          [('WARNING', "Source body 'BODY' not used: Only 12% of 'BODY' lies over 'Body': line them up on each other first")],
          "report: a body that was not used after all is named with the reason")


# -----------------------------------------------------------------------------
# Files that can't be appended (sourcebody.survey)

REASON = ("'Base Body' uses Blender's window manager (through its drivers or properties): appending it crashes "
          "Blender. List a copy of the file without those drivers")


@contextlib.contextmanager
def counted_loads():
    """Yields a list that gets the path of each file appended from (filebodies._load_library) while the block runs."""
    calls = []
    real = filebodies._load_library
    filebodies._load_library = lambda path: calls.append(path) or real(path)
    try:
        yield calls
    finally:
        filebodies._load_library = real


def test_unsafe_file_never_loads():
    # A base whose body has a driver reading the window manager, as Yet Another Devkit's bodies have: appending it
    # crashes Blender. Its survey, in a Blender of its own, finds it; nothing of the file is loaded here.
    source = os.path.join(tempfile.gettempdir(), "mf_source_body.blend")
    path = os.path.join(tempfile.gettempdir(), "mf_source_unsafe.blend")
    fixture.clear()
    fixture.write_source_body_blend(source)
    fixture.unsafe_copy(source, path, owners=("Base Body",))
    _model, armature, _joints, _markers, _weights = fixture.build_on_base()
    before = snapshot()
    try:
        with counted_loads() as calls:
            found = sourcebody.read_file(path)
            check(found.error == REASON and found.text == REASON and not calls,
                  "unsafe: read_file says why, loading nothing ({})".format(found.error))
            check(sourcebody.read_file(path, "Base Body").error == REASON, "unsafe: ...also with the mesh named")
            try:
                with sourcebody.loaded(path):
                    pass
                check(False, "unsafe: loaded refuses it")
            except sourcebody.SourceBodyError as error:
                check(str(error) == REASON and not calls and snapshot() == before,
                      "unsafe: loaded refuses it, loading nothing ({})".format(error))
            bodies = with_list([path])
            listed = sourcebody.listed()
            check(len(listed) == 1 and listed[0].found is not None and listed[0].found.error == REASON and not calls,
                  "unsafe: setting the entry's path reads it, loading nothing, and the list says why")
            check(sourcebody.choose(armature) is None, "unsafe: Line Up passes it over")
            bodies.entries[0].read = ""
            sourcebody.refresh()
            check(sourcebody.listed()[0].found.error == REASON and not calls, "unsafe: refresh reads it, loading nothing")
            # The outfit of the same file is no body Line Up picks, but can be named: it can be appended.
            named = sourcebody.read_file(path, "Loose Outfit")
            check(named.error == "" and named.body == "Loose Outfit", "unsafe: a safe mesh of the file can be named")
            with sourcebody.loaded(path, "Loose Outfit") as load:
                check(len(calls) == 1 and sorted(obj.name for obj in load.objects) == ["Armature", "Loose Outfit"],
                      "unsafe: ...and is appended with its armature, the unsafe body left out ({})".format(
                          [obj.name for obj in load.objects]))
            check(snapshot() == before, "unsafe: nothing of the file is left after")
    finally:
        with_list(None)


def test_mixed_file():
    # A safe base with an unsafe object beside it: the body is appended, the object never is.
    source = os.path.join(tempfile.gettempdir(), "mf_source_body.blend")
    path = os.path.join(tempfile.gettempdir(), "mf_source_mixed.blend")
    fixture.clear()
    made, _faces = fixture.write_source_body_blend(source)
    fixture.unsafe_copy(source, path, extra=True)
    before = snapshot()
    pointers = {item.as_pointer() for item in bpy.data.all_ids}
    with counted_loads() as calls:
        found = sourcebody.read_file(path)
        joints = fixture.base_joints()
        check(found.error == "" and found.body == "Base Body" and not calls and
              np.abs(found.joints["Knee_L"] - joints["knee_l"]).max() < 1e-6,
              "mixed: read from its survey, its joints where they stand ({})".format(found.text))
        with sourcebody.loaded(path) as load:
            names = sorted(obj.name for obj in load.objects)
            check(len(calls) == 1 and names == ["Armature", "Base Body", "Loose Outfit"] and
                  "WM Reader" not in bpy.data.objects and
                  np.abs(lineup.mesh_positions(load.body) - made).max() < 1e-6,
                  "mixed: the body and the rest appended, the unsafe object left out ({})".format(names))
    check(snapshot() == before and {item.as_pointer() for item in bpy.data.all_ids} == pointers,
          "mixed: nothing of the file is left after")


def test_changed_file_surveyed_again():
    # A file changed after its survey is never loaded as surveyed: refused while it changes, surveyed again after.
    path = os.path.join(tempfile.gettempdir(), "mf_source_changing.blend")
    fixture.clear()
    fixture.write_source_body_blend(path)
    runs = []
    real = filebodies.run_child

    def touching(where, kind, parse):
        out = real(where, kind, parse)
        runs.append(kind)
        if len(runs) == 1:  # the file changes as its first survey ends
            os.utime(where, (os.path.getatime(where), os.path.getmtime(where) + 5.0))
        return out

    filebodies.run_child = touching
    try:
        with counted_loads() as calls:
            try:
                with sourcebody.loaded(path):
                    pass
                check(False, "changed: refused while it changes")
            except sourcebody.SourceBodyError as error:
                check(str(error) == "'mf_source_changing.blend' changed while it was read: run Line Up again" and
                      runs == ["lineup"] and not calls,
                      "changed: refused when it changed during its survey, loading nothing ({})".format(error))
            with sourcebody.loaded(path):
                pass
            check(len(runs) == 2 and len(calls) == 1, "changed: surveyed again, then loaded")
            found = sourcebody.read_file(path)
            with sourcebody.loaded(path):
                pass
            check(len(runs) == 2 and len(calls) == 2 and found.error == "",
                  "changed: unchanged, its survey serves read_file and loaded alike ({:d} surveys)".format(len(runs)))
            fixture.write_source_body_blend(path, lift=0.12)
            found = sourcebody.read_file(path)
            lifted = fixture.base_joints(0.12)
            check(len(runs) == 3 and np.abs(found.joints["Knee_L"] - lifted["knee_l"]).max() < 1e-6,
                  "changed: written again, it is surveyed again ({:d} surveys)".format(len(runs)))
    finally:
        filebodies.run_child = real


def test_old_text_reads_again():
    # A file read before the size was kept (or by a Line Up that loaded files to read them) counts as not read.
    path, _made, _faces = body_file()
    found = sourcebody.read_file(path)
    text = sourcebody.to_text(found, path, "")
    import json
    data = json.loads(text)
    del data["size"]
    check(sourcebody.from_text(text, path, "") is not None and sourcebody.from_text(json.dumps(data), path, "") is None,
          "text: kept without the file's size, it counts as not read")


def test_transient_failure_read_again():
    # The other Blender took too long once: the list shows it, and the next refresh reads the file again. A file
    # that isn't a .blend is not read again until it changes.
    path, _made, _faces = body_file("mf_source_transient.blend")
    real = filebodies.run_child
    runs = []

    def failing_once(where, kind, parse):
        runs.append(where)
        if len(runs) == 1:
            mtime, size = filebodies.stamp(where, fresh=True)
            return filebodies.ChildRun(mtime, size, error="Reading 'mf_source_transient.blend' took longer than "
                                                          "120 s", transient=True)
        return real(where, kind, parse)

    filebodies.run_child = failing_once
    try:
        bodies = with_list([path])
        first = sourcebody.listed()[0].found
        check(first is not None and first.transient and first.text == "Reading 'mf_source_transient.blend' took "
                                                                         "longer than 120 s",
              "transient: the list shows the failure ({})".format(first.text if first else None))
        sourcebody.refresh()
        again = sourcebody.listed()[0].found
        check(len(runs) == 2 and again.error == "" and again.body == "Base Body" and not again.transient,
              "transient: refresh reads it again and keeps what it found ({:d} surveys, {})".format(len(runs),
                                                                                                 again.text))
        sourcebody.refresh()
        check(len(runs) == 2, "transient: once read, refresh reads it no more")
        other = os.path.join(tempfile.gettempdir(), "mf_source_text.blend")
        with open(other, "w") as handle:
            handle.write("not a blend")
        bodies = with_list([other])
        count = len(runs)
        sourcebody.refresh()
        check(len(runs) == count and "isn't a .blend file" in sourcebody.listed()[0].found.error and
              not sourcebody.listed()[0].found.transient, "transient: a file that isn't a .blend is no such failure")
    finally:
        filebodies.run_child = real
        with_list(None)


def test_tie_picks_as_appended():
    # Two meshes named as bodies with as many vertices: of equals, the first an append lists, as when every object
    # was appended to pick from.
    source = os.path.join(tempfile.gettempdir(), "mf_source_body.blend")
    path = os.path.join(tempfile.gettempdir(), "mf_source_tie.blend")
    fixture.clear()
    fixture.write_source_body_blend(source)
    before = {item.as_pointer() for item in bpy.data.all_ids}
    for _copy in range(2):
        with bpy.data.libraries.load(source, link=False) as (found, loaded):
            loaded.objects = list(found.objects)
    objects = [obj for obj in bpy.data.objects if obj.as_pointer() not in before]
    bpy.data.libraries.write(path, set(objects), fake_user=True)
    bpy.data.batch_remove([item for item in bpy.data.all_ids if item.as_pointer() not in before])
    with bpy.data.libraries.load(path, link=False) as (found, _loaded):
        order = list(found.objects)
    bpy.data.batch_remove([item for item in bpy.data.all_ids if item.as_pointer() not in before])
    first = next(name for name in order if name in ("Base Body", "Base Body.001"))
    read = sourcebody.read_file(path)
    with sourcebody.loaded(path) as load:
        name = load.body.name
    check(read.body == first and name == first,
          "tie: the first an append lists is picked ({!r}, read {!r}, loaded {!r}, of {})".format(
              first, read.body, name, order))


def rewrite(path, keep=None, extra=False):
    """Write the .blend ``path`` again with its objects named ``keep`` (all, without), and with ``extra`` an empty
    "Grown" too; then remove what that brought."""
    before = {item.as_pointer() for item in bpy.data.all_ids}
    with bpy.data.libraries.load(path, link=False) as (found, loaded):
        loaded.objects = list(found.objects)
    objects = [obj for obj in loaded.objects if obj is not None and (keep is None or obj.name in keep)]
    if extra:
        objects.append(bpy.data.objects.new("Grown", None))
    bpy.data.libraries.write(path, set(objects), fake_user=True)
    bpy.data.batch_remove([item for item in bpy.data.all_ids if item.as_pointer() not in before])


def test_file_unlike_its_survey():
    # Changed in a way its stamp doesn't tell (made so here): an object the survey didn't see refuses the load before
    # anything is appended; a body the file has no more is said so, and nothing is left.
    real = filebodies.stamp
    for name, keep, extra, wanted in (
            ("mf_source_grown.blend", None, True, "'mf_source_grown.blend' changed while it was read: run Line Up again"),
            ("mf_source_shrunk.blend", ("Armature", "Loose Outfit"), False,
             "'mf_source_shrunk.blend' has no 'Base Body' anymore: run Line Up again")):
        path, _made, _faces = body_file(name)
        surveyed = sourcebody.survey(path).stamp
        rewrite(path, keep, extra)
        before = snapshot()
        filebodies.stamp = lambda where, fresh=False, path=path, surveyed=surveyed: (
            surveyed if where == path else real(where, fresh))
        try:
            with counted_loads() as calls:
                try:
                    with sourcebody.loaded(path):
                        pass
                    check(False, "unlike: refused ({:s})".format(name))
                except sourcebody.SourceBodyError as error:
                    check(str(error) == wanted and len(calls) == 1 and snapshot() == before,
                          "unlike: {:s}, nothing left ({})".format(wanted, error))
        finally:
            filebodies.stamp = real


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
