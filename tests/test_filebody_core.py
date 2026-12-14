"""Core tests of Auto Resize's To Body from a file (magic_fit/filebodies.py): the survey in a Blender of its own,
appending the body for a run and removing it after, resizing to it, the checks keeping unsafe files from loading,
and the panel's settings.

Run from the repository root:
    blender -b --factory-startup --python tests/test_filebody_core.py
"""

import json
import os
import sys
import tempfile
import traceback

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = os.path.join(ROOT, "deps")
if os.path.isdir(DEPS):
    sys.path.insert(0, DEPS)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import filebody  # noqa: E402
import resize  # noqa: E402
import magic_fit  # noqa: E402
from magic_fit import api, filebodies, operators, resizing, sizing  # noqa: E402

FAILURES = []
PATH = os.path.join(tempfile.gettempdir(), "mf_file_body.blend")
SIZES = ({"Heels": 2.0, "Buff": 0.0}, {"Nipple Extra": 1.0})


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


def ids():
    """Every datablock, as (pointer, type, name)."""
    return {(item.as_pointer(), type(item).__name__, item.name) for item in bpy.data.all_ids}


def same_matrix(a, b):
    return np.abs(np.array(a) - np.array(b)).max() < 1e-6


def run_op(operator, **properties):
    """Run ``operator``: its result, or the error it reported (raised from a script)."""
    try:
        return operator(**properties)
    except RuntimeError as error:
        return str(error)


REAL_SETTINGS = filebodies.settings


def with_list(paths):
    """List body files as the preferences would (the add-on isn't enabled as such in the tests): a stand-in for the
    preferences' Resize Bodies. With None, the real setting again."""
    if paths is None:
        filebodies.settings = REAL_SETTINGS
        return None
    if not hasattr(bpy.types.WindowManager, "mf_test_resize_bodies"):
        bpy.types.WindowManager.mf_test_resize_bodies = bpy.props.PointerProperty(
            type=magic_fit.preferences.ResizeBodies)
    bodies = bpy.context.window_manager.mf_test_resize_bodies
    bodies.entries.clear()
    filebodies.settings = lambda: bpy.context.window_manager.mf_test_resize_bodies
    for path in paths:
        bodies.entries.add().path = path
    return bodies


def reset_settings():
    settings = bpy.context.scene.body_fit_brush
    for prop in ("resize_from_object", "resize_from_key", "resize_to_object", "resize_to_key", "resize_match",
                 "resize_radius", "resize_bridge", "resize_rigid_size", "resize_keep_close", "resize_key_name",
                 "resize_use_keys_state", "resize_use_sizes", "resize_sizes_problem", "resize_to_file",
                 "resize_to_file_body"):
        settings.property_unset(prop)
    settings.resize_sizes.clear()
    return settings


def scene(bottom=None):
    """The From body (Resize's chest, large breasts), the clothing, and the file's two parts joined by hand with a
    Driver of the scene's own (into the bottom one, standing as ``bottom`` says). Returns (body, garments, joined)."""
    body, garments = resize.build()
    for item in list(bpy.data.objects):
        if item.name.startswith("Driver"):
            bpy.data.objects.remove(item)
    joined, _driver = filebody.joined_body(bottom=bottom)
    settings = reset_settings()
    settings.resize_from_object = body
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj in garments.values())
    return body, garments, joined


def pick_file_body(key=filebodies.SHOWN):
    settings = bpy.context.scene.body_fit_brush
    settings.resize_to_file_body = key
    settings.resize_to_file = PATH
    return settings


# -----------------------------------------------------------------------------
# The survey

def test_unsafe_closure():
    # A driver reading the window manager, as Yet Another Devkit's bodies have: appending crashes Blender.
    mesh = bpy.data.meshes.new("Unsafe")
    unsafe = bpy.data.objects.new("Unsafe", mesh)
    bpy.context.scene.collection.objects.link(unsafe)
    driver = unsafe.driver_add("location", 0).driver
    var = driver.variables.new()
    var.type = 'SINGLE_PROP'
    var.targets[0].id_type = 'WINDOWMANAGER'
    var.targets[0].id = bpy.context.window_manager
    var.targets[0].data_path = "is_interface_locked"
    child = bpy.data.objects.new("Unsafe Child", None)
    bpy.context.scene.collection.objects.link(child)
    child.parent = unsafe
    plain = bpy.data.objects.new("Plain", bpy.data.meshes.new("Plain"))
    bpy.context.scene.collection.objects.link(plain)
    reader = plain.driver_add("location", 0).driver
    var = reader.variables.new()
    var.type = 'SINGLE_PROP'
    var.targets[0].id_type = 'OBJECT'
    var.targets[0].id = child
    var.targets[0].data_path = "location.x"
    try:
        reason = filebodies.unsafe_reason([unsafe])
        check(reason.startswith("'Unsafe' uses Blender's window manager"),
              "unsafe: a driver reading the window manager ({})".format(reason))
        check("window manager" in filebodies.unsafe_reason([plain]),
              "unsafe: ...also through what it reads (a driver reading an object parented to it)")
        reader.variables.remove(reader.variables[0])
        check(filebodies.unsafe_reason([plain]) == "", "unsafe: a mesh leading to none of those is safe")
        world = bpy.data.objects.new("Scene Reader", None)
        bpy.context.scene.collection.objects.link(world)
        var = world.driver_add("location", 0).driver.variables.new()
        var.type = 'SINGLE_PROP'
        var.targets[0].id_type = 'SCENE'
        var.targets[0].id = bpy.context.scene
        var.targets[0].data_path = "frame_current"
        check("scenes" in filebodies.unsafe_reason([world]), "unsafe: a driver reading a scene")
        bpy.data.objects.remove(world)
    finally:
        for obj in (plain, child, unsafe):
            data = obj.data
            bpy.data.objects.remove(obj)
            if data is not None:
                bpy.data.meshes.remove(data)


def test_survey():
    filebody.write_devkit_file(PATH)
    survey = filebodies.survey_file(PATH)
    check(survey.error == "" and [body.key for body in survey.bodies] == [filebodies.SHOWN, filebody.WHOLE],
          "survey: the shown body, then the whole-body mesh ({}{})".format(
              [body.key for body in survey.bodies], survey.error))
    if len(survey.bodies) != 2:
        return
    shown, whole = survey.bodies
    check(shown.kind == 'PARTS' and shown.parts == list(filebody.PARTS) and shown.safe and shown.uv,
          "survey: the parts it shows, by name, the hidden decoy left out ({})".format(shown.parts))
    rows = sum(len(filebody._rows(part)) for part in filebody.PARTS)
    check(shown.vertices == len(resize.XS) * rows, "survey: their vertices together ({:d})".format(shown.vertices))
    names = [setting["name"] for setting in shown.settings]
    check(sorted(names) == ["Buff", "Heels", "Nipple Extra"],
          "survey: the settings of both parts, joined ({})".format(names))
    heels = next(setting for setting in shown.settings if setting["name"] == "Heels")
    check([option["value"] for option in heels["options"]] == [0.0, 1.0, 2.0, 3.0] and heels["kind"] == 'NUMBER'
          and heels["path"] == '["Heels"]', "survey: a setting's options, as Sizes lists them ({})".format(heels))
    check(shown.now == {"Buff": 1.0, "Heels": 0.0, "Nipple Extra": 0.0},
          "survey: the values the file has ({})".format(shown.now))
    check(whole.kind == 'MESH' and whole.parts == [filebody.WHOLE] and whole.settings == [] and whole.safe,
          "survey: a hidden whole-body mesh is offered by itself")
    check(shown.name(PATH) == "mf_file_body: Shown body" and shown.key_label(PATH) == "mf_file_body"
          and whole.key_label(PATH) == filebody.WHOLE, "survey: names ({})".format(shown.name(PATH)))
    check(shown.short_name(PATH) == "Shown body · mf_file_body" and whole.short_name(PATH) == filebody.WHOLE,
          "survey: short names, the body first ({})".format(shown.short_name(PATH)))
    check(shown.text.startswith("Shown body (2 meshes, ") and
          filebodies.Body(parts=["One"], vertices=5).text == "Shown body (1 mesh, 5 vertices)",
          "survey: its line ({})".format(shown.text))
    text = filebodies.to_text(survey)
    back = filebodies.from_text(text, PATH)
    check(back is not None and back.bodies == survey.bodies and (back.mtime, back.size) == filebodies.stamp(PATH),
          "text: what was found comes back from its text")
    data = json.loads(text)
    data["format"] = filebodies.FORMAT - 1
    check(filebodies.from_text(json.dumps(data), PATH) is None, "text: kept in another format gives nothing")
    del data["format"]
    check(filebodies.from_text(json.dumps(data), PATH) is None, "text: ...or kept before formats")
    # The same time, another size.
    mtime = os.path.getmtime(PATH)
    with open(PATH, "ab") as handle:
        handle.write(b"\0")
    os.utime(PATH, (os.path.getatime(PATH), mtime))
    filebodies.forget_stamps()
    check(os.path.getmtime(PATH) == mtime and filebodies.from_text(text, PATH) is None,
          "text: a file of another size gives nothing")
    filebody.write_devkit_file(PATH)
    filebodies.forget_stamps()
    survey = filebodies.survey_file(PATH)
    filebodies.stamp(PATH, fresh=True)
    os.utime(PATH, (os.path.getatime(PATH), os.path.getmtime(PATH) + 5.0))
    check(filebodies.from_text(filebodies.to_text(survey), PATH) is not None,
          "stamp: kept a moment, so redraws don't ask the disk")
    filebodies.forget_stamps()
    check(filebodies.from_text(filebodies.to_text(survey), PATH) is None, "text: a file changed since gives nothing")
    missing = filebodies.survey_file(os.path.join(tempfile.gettempdir(), "mf_no_such_body.blend"))
    check("doesn't exist" in missing.error, "survey: a missing file is said so ({})".format(missing.error))
    other = os.path.join(tempfile.gettempdir(), "mf_not_a_body.blend")
    with open(other, "w") as handle:
        handle.write("not a blend")
    broken = filebodies.survey_file(other)
    check("isn't a .blend file" in broken.error and not broken.bodies,
          "survey: a file that is no .blend is said so ({})".format(broken.error))


def test_groups():
    # The groups of the Sizes section (sizing.GROUPS) of the parts' settings, joined: the one the parts that tell it
    # agree on, Body where they don't.
    real = sizing.body_settings
    told = {"Top": {"Buff": "TOP", "Heels": "", "Toes": "FEET"}, "Bottom": {"Buff": "BOTTOMS", "Heels": "BOTTOMS"}}

    def body_settings(obj):
        found = []
        for name, group in told[obj].items():
            setting = sizing.Setting(name, name, 'BOOL', [sizing.Option(0.0, "Off", ""), sizing.Option(1.0, "On", "")],
                                     0.0)
            setting.group = group
            found.append(setting)
        return found, []
    sizing.body_settings = body_settings
    try:
        settings, _now, _problems = filebodies._settings_of(["Top", "Bottom"])
    finally:
        sizing.body_settings = real
    groups = {setting["name"]: setting["group"] for setting in settings}
    check(groups == {"Buff": "BODY", "Heels": "BOTTOMS", "Toes": "FEET"}, "groups: joined ({})".format(groups))

    # Listed with them for a file body, as Sizes groups a scene body's.
    filebody.write_devkit_file(PATH)
    scene()
    try:
        bodies = with_list([PATH])
        data = json.loads(bodies.entries[0].read)
        check(all(setting["group"] == "" for setting in data["bodies"][0]["settings"]),
              "groups: none where the file's weights don't tell its parts")
        for setting in data["bodies"][0]["settings"]:
            setting["group"] = "BOTTOMS" if setting["name"] == "Heels" else "BODY"
        bodies.entries[0].read = json.dumps(data)
        settings = pick_file_body()
        settings.resize_use_sizes = True
        listed = {item.name: item.group for item in settings.resize_sizes}
        picks = api.picked(settings)
        check(listed == {"Buff": "BODY", "Heels": "BOTTOMS", "Nipple Extra": "BODY"} and picks is not None
              and {setting.name: setting.group for setting in picks.settings} == listed,
              "groups: a file body's sizes listed in theirs ({})".format(listed))
    finally:
        with_list(None)


# -----------------------------------------------------------------------------
# Loading

def test_loaded():
    filebody.write_devkit_file(PATH)
    _body, _garments, joined = scene()
    try:
        with_list([PATH])
        before = ids()
        stamp = os.path.getmtime(PATH)
        with filebodies.loaded(PATH, filebodies.SHOWN) as source:
            check(len(source.parts) == 2 and all(obj.hide_get() for obj in source.parts),
                  "loaded: its two parts, hidden")
            check(any(np.abs(np.array(obj.matrix_world) - np.eye(4)).max() > 0.01 for obj in source.parts),
                  "loaded: a part with a transform of its own")
            co = resize.positions(source.obj)
            check(len(co) == len(joined.data.vertices) and np.abs(co - resize.positions(joined, "Basis")).max() < 1e-6
                  and same_matrix(source.obj.matrix_world, source.parts[0].matrix_world),
                  "loaded: one mesh of both parts, in the first one's space, as joined by hand")
            check(source.obj.data.uv_layers.active is not None and
                  np.abs(resizing._corner_uvs(source.obj.data) - resizing._corner_uvs(joined.data)).max() < 1e-6,
                  "loaded: their UV maps as one")
            check([group.name for group in source.obj.vertex_groups] == ["j_kosi"] and
                  lineup_armature(source.obj) is not None, "loaded: their groups and armature")
            check(np.abs(source.shape() - resizing.rest_shape(joined)).max() < 1e-6,
                  "loaded: at the shape the file saved, as the joined mesh shows it (Buff on)")
            for values in SIZES:
                expected = resizing.rest_shape(joined, sizing.size_values(joined, values))
                check(np.abs(source.shape(values) - expected).max() < 1e-6,
                      "loaded: at {}, as the joined mesh ({:.2g} m off)".format(
                          values, np.abs(source.shape(values) - expected).max()))
            check(source.changed_keys({"Heels": 1.0}) == {"Heels"}, "loaded: the keys a size changes")
            names = {obj.name for obj in bpy.data.objects}
            check("Driver" in names and "Driver.001" in names and bpy.data.objects["Driver"].users_collection,
                  "loaded: the file's Driver came along beside the scene's")
        check(ids() == before and os.path.getmtime(PATH) == stamp,
              "loaded: nothing of it is left after, and the file is as it was")
        try:
            with filebodies.loaded(PATH, filebodies.SHOWN):
                raise resizing.ResizeError("halfway")
        except resizing.ResizeError:
            pass
        check(ids() == before, "loaded: nothing is left after an error either")
        try:
            with filebodies.loaded(PATH, "No Such Mesh"):
                pass
            check(False, "loaded: a body the file lacks raises")
        except resizing.ResizeError as error:
            check("has no whole-body mesh 'No Such Mesh'" in str(error) and ids() == before,
                  "loaded: a body the file lacks is said so ({})".format(error))
    finally:
        with_list(None)


def lineup_armature(obj):
    from magic_fit import lineup
    return lineup.armature_of(obj)


def test_unsafe_never_loads():
    filebody.write_devkit_file(PATH)
    scene()
    calls = []
    real = filebodies._load_library
    try:
        bodies = with_list([PATH])
        # The kept verdict alone keeps it from loading: marked unsafe here (test_unsafe_file surveys a real one).
        reason = "'-Top Part 0.0' uses Blender's window manager: test"
        data = json.loads(bodies.entries[0].read)
        data["bodies"][0]["reason"] = reason
        bodies.entries[0].read = json.dumps(data)
        filebodies._load_library = lambda path: calls.append(path) or real(path)
        before = ids()
        try:
            with filebodies.loaded(PATH, filebodies.SHOWN):
                pass
            check(False, "unsafe: refused")
        except resizing.ResizeError as error:
            check(str(error) == reason and not calls and ids() == before,
                  "unsafe: refused before anything of the file is loaded ({})".format(error))
        settings = pick_file_body()
        check(operators.check_resize_ready(bpy.context) == reason and not bpy.ops.magic_fit.resize.poll(),
              "unsafe: the panel says why, and Resize can't run")
        try:
            operators.refresh_file_body(settings)
            check(False, "unsafe: Resize refuses it")
        except resizing.ResizeError as error:
            check(str(error) == reason and not calls, "unsafe: Resize refuses it")
        settings.resize_to_file = ""
        check(run_op(bpy.ops.magic_fit.resize_to_file_body, path=PATH, body="") != {'FINISHED'} and
              settings.resize_to_file == "" and not calls, "unsafe: it can't be picked")
        with filebodies.loaded(PATH, filebody.WHOLE):
            pass
        check(len(calls) == 1, "unsafe: the file's other body still loads")
    finally:
        filebodies._load_library = real
        with_list(None)


def _scene_drivers():
    """The drivers reading a scene, by their owners' names: a file with one crashes Blender 5.2.1 as it's written."""
    found = []
    for data in (bpy.data.objects, bpy.data.meshes, bpy.data.shape_keys, bpy.data.materials, bpy.data.scenes,
                 bpy.data.worlds, bpy.data.armatures):
        for item in data:
            anim = getattr(item, "animation_data", None)
            if anim is None:
                continue
            found += [item.name for curve in anim.drivers for var in curve.driver.variables
                      for target in var.targets if target.id_type == 'SCENE' and target.id is not None]
    return found


def test_unsafe_file():
    # A real file with a body whose driver reads the window manager: the survey in a Blender of its own finds it,
    # and nothing of the file is loaded.
    path = os.path.join(tempfile.gettempdir(), "mf_file_body_unsafe.blend")
    scene()
    whole = filebody._whole_body(bpy.context.scene.collection)
    whole.name = "WM Body"
    var = whole.driver_add("location", 0).driver.variables.new()
    var.type = 'SINGLE_PROP'
    var.targets[0].id_type = 'WINDOWMANAGER'
    var.targets[0].id = bpy.context.window_manager
    var.targets[0].data_path = "is_interface_locked"
    calls = []
    real = filebodies._load_library
    try:
        readers = _scene_drivers()
        if readers:
            check(False, "unsafe file: not written, drivers read a scene ({})".format(readers))
            return
        bpy.ops.wm.save_as_mainfile(filepath=path, copy=True, check_existing=False)
    finally:
        mesh = whole.data
        bpy.data.objects.remove(whole)
        bpy.data.meshes.remove(mesh)
    try:
        survey = filebodies.survey_file(path)
        found = survey.body("WM Body")
        check(found is not None and not found.safe and found.reason.startswith("'WM Body' uses Blender's window "
                                                                               "manager"),
              "unsafe file: the survey finds a body using the window manager ({}{})".format(
                  found.reason if found is not None else [body.key for body in survey.bodies], survey.error))
        with_list([path])
        filebodies._load_library = lambda path: calls.append(path) or real(path)
        before = ids()
        try:
            with filebodies.loaded(path, "WM Body"):
                pass
            check(False, "unsafe file: refused")
        except resizing.ResizeError as error:
            check("window manager" in str(error) and not calls and ids() == before,
                  "unsafe file: refused before anything of it is loaded ({})".format(error))
    finally:
        filebodies._load_library = real
        with_list(None)


def test_stale_reads_again():
    filebody.write_devkit_file(PATH)
    scene()
    real = filebodies.survey_file
    surveyed = []
    try:
        bodies = with_list([PATH])
        filebodies.survey_file = lambda path: surveyed.append(path) or real(path)
        with filebodies.loaded(PATH, filebodies.SHOWN):
            pass
        check(not surveyed, "stale: a file read at its version isn't read again")
        os.utime(PATH, (os.path.getatime(PATH), os.path.getmtime(PATH) + 5.0))
        filebodies.forget_stamps()
        check(filebodies.cached(PATH) is None, "stale: a file changed since counts as not read")
        with filebodies.loaded(PATH, filebodies.SHOWN):
            pass
        check(len(surveyed) == 1 and filebodies.cached(PATH) is not None
              and filebodies.from_text(bodies.entries[0].read, PATH).mtime == os.path.getmtime(PATH),
              "stale: loading reads it again first, and keeps what it found")
        os.utime(PATH, (os.path.getatime(PATH), os.path.getmtime(PATH) + 5.0))
        filebodies.forget_stamps()
        settings = pick_file_body()
        settings.resize_use_sizes = True
        check(operators.check_resize_ready(bpy.context) is None, "stale: the panel lets Resize read it again")
        check(bpy.ops.magic_fit.resize() == {'FINISHED'} and len(surveyed) == 2 and len(settings.resize_sizes) == 3,
              "stale: Resize reads it again (once) and lists its sizes again")
    finally:
        filebodies.survey_file = real
        with_list(None)


# -----------------------------------------------------------------------------
# Resizing

def test_resize_like_joined():
    filebody.write_devkit_file(PATH)
    _body, garments, joined = scene()
    meshes = list(garments.values())
    try:
        with_list([PATH])
        settings = bpy.context.scene.body_fit_brush
        settings.resize_to_object = joined
        sizes = [None] + [api.Size("Size {:d}".format(k), values) for k, values in enumerate(SIZES)]
        runs, _notes = api.resize_meshes(meshes, sizes, api.Job(settings), ["J0", "J1", "J2"])
        check(all(run.made == len(meshes) for run in runs), "joined: resized to the joined mesh")
        settings = pick_file_body()
        check(settings.resize_to_object is None, "joined: picking the file body clears the To Body in the scene")
        with filebodies.loaded(PATH, filebodies.SHOWN) as source:
            job = api.Job(settings, to_source=source)
            check(job.to_body == source.obj and job.sized == source.obj and job.to_key == "", "job: its To body")
            runs, _notes = api.resize_meshes(meshes, sizes, job, ["F0", "F1", "F2"])
            check(all(run.made == len(meshes) for run in runs) and runs[0].how == 'UV',
                  "file: resized to the file body, matched by UV map")
            worst = max(np.abs(resize.positions(obj, "F{:d}".format(k)) - resize.positions(obj, "J{:d}".format(k)))
                        .max() for obj in meshes for k in range(3))
            check(worst < 1e-6, "file: as resized to the parts joined by hand, at the saved shape and two sizes "
                                "({:.2g} m off)".format(worst))
            moved = max(np.abs(resize.positions(obj, "F1") - resize.positions(obj, "F0")).max() for obj in meshes)
            check(moved > 0.002, "file: a size moves them ({:.1f} mm)".format(1000.0 * moved))
        before = ids()
        with filebodies.loaded(PATH, filebodies.SHOWN) as source:
            runs, _notes = api.resize_meshes(meshes, sizes, api.Job(settings, to_source=source), ["F0", "F1", "F2"])
        check(all(run.kept == len(meshes) and not run.made for run in runs),
              "file: a second run keeps the keys ({})".format([(run.made, run.kept) for run in runs]))
        check(ids() == before, "file: nothing is left after a run")
    finally:
        with_list(None)


def test_turned_parts():
    # The file's first part stands turned and lifted: the To body is the parts joined into it, as Ctrl+J joins
    # them, which UV matching takes in its own space. With the From body standing the same way, they match by UV.
    turned = filebody.turned()
    filebody.write_devkit_file(PATH, bottom=turned)
    for from_turned in (False, True):
        body, garments, joined = scene(bottom=turned)
        what = "both turned" if from_turned else "file turned"
        if from_turned:
            body.data.transform(turned.inverted(), shape_keys=True)
            body.matrix_world = turned
        meshes = list(garments.values())
        try:
            with_list([PATH])
            settings = bpy.context.scene.body_fit_brush
            settings.resize_to_object = joined
            # The top part, taken into the turned bottom's space, lies a float's rounding off the parts joined by hand
            # (2e-8 m), and Bridge Creases picks creases by thresholds: a few vertices end up 0.2 mm apart with it
            # (measured, both turned). Without it they agree.
            settings.resize_bridge = 0.0
            sizes = [None] + [api.Size("Size {:d}".format(k), values) for k, values in enumerate(SIZES)]
            by_hand, _notes = api.resize_meshes(meshes, sizes, api.Job(settings), ["J0", "J1", "J2"])
            settings = pick_file_body()
            with filebodies.loaded(PATH, filebodies.SHOWN) as source:
                check(same_matrix(source.obj.matrix_world, turned) and np.abs(
                    resize.positions(source.obj) - resize.positions(joined, "Basis")).max() < 1e-6,
                      what + ": the joined mesh stands as the first part, its vertices in its space")
                worst = max(np.abs(source.shape(values)
                                   - resizing.rest_shape(joined, sizing.size_values(joined, values))).max()
                            for values in SIZES)
                check(worst < 1e-6, what + ": its shapes at sizes in its space ({:.2g} m off)".format(worst))
                runs, _notes = api.resize_meshes(meshes, sizes, api.Job(settings, to_source=source),
                                                 ["F0", "F1", "F2"])
            hows = [run.how for run in by_hand], [run.how for run in runs]
            check(all(run.made == len(meshes) for run in by_hand + runs) and hows[0] == hows[1]
                  and (not from_turned or hows[1] == ['UV'] * 3),
                  what + ": resized as to the parts joined by hand, matched alike ({})".format(hows))
            worst = max(np.abs(resize.positions(obj, "F{:d}".format(k)) - resize.positions(obj, "J{:d}".format(k)))
                        .max() for obj in meshes for k in range(3))
            # (Matched by shape, that rounding moves a few by 0.01 mm, measured.)
            check(worst < 2e-5, what + ": as resized to the parts joined by hand ({:.2g} m off; {})".format(worst, [
                (obj.name, k, float(np.abs(resize.positions(obj, "F{:d}".format(k))
                                           - resize.positions(obj, "J{:d}".format(k))).max()))
                for obj in meshes for k in range(3)]))
        finally:
            with_list(None)


def test_operator():
    filebody.write_devkit_file(PATH)
    _body, garments, joined = scene()
    try:
        with_list([PATH])
        settings = bpy.context.scene.body_fit_brush
        settings.resize_to_object = joined
        check(bpy.ops.magic_fit.resize_to_file_body(path=PATH, body="") == {'FINISHED'} and
              settings.resize_to_object is None and settings.resize_to_file == PATH,
              "pick: the file body takes the place of the To Body in the scene")
        check(operators.resize_key_name(bpy.context) == "mf_file_body" and operators.check_resize_ready(bpy.context)
              is None, "pick: ready, named after the file ({})".format(operators.resize_key_name(bpy.context)))
        settings.resize_use_sizes = True
        check([item.name for item in settings.resize_sizes] and
              sorted(item.name for item in settings.resize_sizes) == ["Buff", "Heels", "Nipple Extra"],
              "sizes: listed as read from the file")
        bpy.ops.magic_fit.resize_pick(setting="Heels", option=2)
        picks = api.picked(settings)
        check(picks is not None and [size.values.get("Heels") for size in picks.changed] == [2.0]
              and picks.now["Buff"] == 1.0, "sizes: picked, from the values the file has")
        name = operators.resize_key_name(bpy.context)
        check(name == "Cinderella", "sizes: named after the size, like a body key it changes")
        before = ids()
        check(bpy.ops.magic_fit.resize() == {'FINISHED'}, "resize: finishes")
        suit = garments["Suit"]
        check(suit.data.shape_keys is not None and suit.data.shape_keys.key_blocks.get(name) is not None,
              "resize: the key ({})".format(name))
        added = ids() - before
        check(not before - ids() and {kind for _pointer, kind, _name in added} <= {"Key"},
              "resize: only the keys are new ({})".format(sorted(name for _pointer, _kind, name in added)))
        before = ids()
        check(bpy.ops.magic_fit.resize() == {'FINISHED'} and ids() == before,
              "resize: again, nothing new and nothing left")
        counts = len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.shape_keys)
        vertices = sum(len(obj.data.vertices) for obj in garments.values())
        result = bpy.ops.magic_fit.resize_subdivide(tolerance=0.0001)
        changed = (ids() - before) | (before - ids())
        check(sum(len(obj.data.vertices) for obj in garments.values()) > vertices, "subdivide: cuts")
        names = filebody.PARTS + ("mf_file_body: Shown body", "Skeleton", "Driver.001", "Resize Body")
        check(result == {'FINISHED'} and {kind for _pointer, kind, _name in changed} <= {"Mesh", "Key"}
              and (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.shape_keys)) == counts
              and not any(name.startswith(tuple(names)) for _pointer, _kind, name in changed),
              "subdivide: runs with the file body, and leaves nothing of it ({})".format(sorted(changed)[:4]))
        settings.resize_to_object = joined
        check(settings.resize_to_file == "" and settings.resize_to_object == joined
              and sorted(item.name for item in settings.resize_sizes) == ["Buff", "Heels", "Nipple Extra"],
              "pick: a To Body in the scene takes the place of the file body, its sizes listed")
        bpy.ops.magic_fit.resize_to_file_body(path=PATH, body=filebody.WHOLE)
        check(settings.resize_to_file_body == filebody.WHOLE and not len(settings.resize_sizes),
              "pick: another body of the file, which has no sizes")
        bpy.ops.magic_fit.resize_clear_file_body()
        check(settings.resize_to_file == "" and settings.resize_to_object is None, "clear: no To Body")
    finally:
        with_list(None)


def test_checks_and_names():
    filebody.write_devkit_file(PATH)
    body, _garments, _joined = scene()
    try:
        settings = pick_file_body()
        check(operators.check_resize_ready(bpy.context) ==
              "'mf_file_body.blend' isn't listed under Resize Bodies in Magic Fit's preferences",
              "check: a file not listed ({})".format(operators.check_resize_ready(bpy.context)))
        with_list([PATH])
        settings.resize_match = 'VERTICES'
        check("have different vertices" in (operators.check_resize_ready(bpy.context) or ""),
              "check: by vertices, told from what was read")
        settings.resize_match = 'AUTO'
        settings.resize_use_keys = True
        settings.resize_from_key = "Missing"
        settings.resize_to_key = "Small"
        check(operators.check_resize_ready(bpy.context) == "'Body' has no shape key 'Missing'",
              "check: the From body's key is checked")
        settings.resize_from_key = ""
        check(api.Job(settings).to_key == "" and operators.check_resize_ready(bpy.context) is None,
              "check: a file body has no To Shapekey")
        settings.resize_to_file_body = "Gone"
        check(operators.check_resize_ready(bpy.context) ==
              "'mf_file_body.blend' has no mesh 'Gone' anymore: pick the To Body again", "check: a body gone")
        settings.resize_to_file_body = ""
        for make in (lambda: api.Resizer([body]), lambda: api.resize_collection([body])):
            try:
                make()
                check(False, "api: refuses a file body")
            except resizing.ResizeError as error:
                check("comes from a file" in str(error), "api: refuses a file body ({})".format(error))
    finally:
        with_list(None)


def test_registered():
    properties = magic_fit.preferences.MagicFitPreferences.bl_rna.properties
    check("resize_bodies" in properties and properties["resize_bodies"].fixed_type.identifier == "ResizeBodies",
          "list: the preferences have Resize Bodies")
    check(all(hasattr(bpy.types, name) for name in (
        "MAGIC_FIT_OT_add_resize_body", "MAGIC_FIT_OT_remove_resize_body", "MAGIC_FIT_UL_resize_bodies",
        "MAGIC_FIT_OT_resize_to_file_body", "MAGIC_FIT_OT_resize_clear_file_body", "MAGIC_FIT_OT_resize_bodies_read",
        "MAGIC_FIT_MT_resize_file_bodies")), "list: its list, menu and operators are registered")
    check(filebodies.settings() is None and filebodies.listed() == [], "list: none while not enabled as such")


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
