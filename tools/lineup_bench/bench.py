"""The Line Up bench: lines a real model up with a body, with Fit Shape off and on, and prints what the easing
pass (magic_fit/easing.py) did to the result, against the limits it has to keep. A model with a source body
also takes the route with it (magic_fit/sourcebody.py). Not a test of the repository: the models are yours
(see README.md). Run by run.ps1, inside Blender:

    bench.py -- <models.json> <out folder> <model> [--checkout PATH] [--deps PATH] [--stretch]

Opens the scene of models.json again for every configuration, imports the model, plans, eases and writes it
as the operator does, and measures before and after the pass. Saves no .blend. Exits with 1 when a limit is
over or a check failed.
"""

import argparse
import json
import os
import re
import sys
import time
import traceback

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOOTWEAR = re.compile(r"heel|shoe|pump|boot|sandal", re.IGNORECASE)
WRITTEN = 2e-5        # m: the meshes must show what the pass worked out this closely
WORST_EDGE = 1.65     # the longest edge after the pass, as a factor of its length as made
GAP = 0.05            # mm: the median gap to the body stays within this of the input's
INSIDE = 0.003        # the share over 5 mm inside the body stays within this of the input's
TEAR = 0.1            # mm: welded seams end no farther apart than before the pass plus this
SECONDS = 6.0         # the pass takes at most this long
TAKE_BACK = 0.05      # the pass takes back at most this share of a limb's stretch
STRETCHED = 0.005     # m: limbs the stretch made at least this much longer count
LIMBS = (("arm", "hand", "upperarm"), ("leg", "foot", "thigh"))
ROWS = (("edges over 1.5x", "over_1.5x"), ("edges over 2x", "over_2x"), ("edges under 0.67x", "under_0.67x"),
        ("worst edge", "ratio_max"), ("uneven patches", "rings_over_0.25"), ("bends over 30 deg", "bends_over_30deg"),
        ("flipped folds", "flipped"), ("tear, mm", "tear_mm_max"), ("gap to the body, mm", "gap_mm_p50"),
        ("share over 5 mm inside", "inside_over_5mm_share"))
# The route with a source body: its rows, the two fit measures (after the pass only), and the limits that are
# a share to reach rather than a number to stay under.
SOURCE_ROWS = (("edges over 1.5x", "over_1.5x"), ("edges over 2x", "over_2x"), ("edges under 0.67x", "under_0.67x"),
               ("worst edge", "ratio_max"), ("uneven patches", "rings_over_0.25"),
               ("bends over 30 deg", "bends_over_30deg"), ("flipped folds", "flipped"), ("tear, mm", "tear_mm_max"),
               ("looseness kept within 2 mm", "kept_within_2mm"), ("chest front covered", "chest_front_covered"))
AT_LEAST = ("kept_within_2mm", "chest_front_covered")
NOTE_CALLS = 100      # calls of the panel's line timed after the first


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("models")
    parser.add_argument("out")
    parser.add_argument("model")
    parser.add_argument("--checkout", default=os.path.dirname(os.path.dirname(HERE)))
    parser.add_argument("--deps", default=None)
    parser.add_argument("--stretch", action="store_true")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


ARGS = arguments()
for folder in (HERE, ARGS.deps or os.path.join(ARGS.checkout, "deps"), ARGS.checkout):
    sys.path.insert(0, folder)

import magic_fit  # noqa: E402
import metrics  # noqa: E402
from magic_fit import easing, lineup, operators, sourcebody  # noqa: E402


def say(*parts):
    print(*parts, flush=True)


def plain(value):
    """``value`` as json can write it."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def number(value):
    if value is None:
        return "-"
    return "{:d}".format(value) if isinstance(value, (int, np.integer)) else "{:.3f}".format(value)


def load_scene(data):
    bpy.ops.wm.open_mainfile(filepath=data["scene"], load_ui=False)
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    shown = set(data.get("unhide", ()))

    def unhide(layer):
        if layer.name in shown:
            layer.hide_viewport = False
            layer.exclude = False
        for child in layer.children:
            unhide(child)

    unhide(bpy.context.view_layer.layer_collection)
    bpy.context.view_layer.update()


def import_model(model):
    """Import the model's file. Returns its meshes (sorted by name) and the armature bending them, or None."""
    before = set(bpy.data.objects)
    path = model["file"]
    if path.lower().endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    bpy.context.view_layer.update()
    new = [obj for obj in bpy.data.objects if obj not in before]
    meshes = [obj for obj in new if obj.type == 'MESH' and len(obj.data.vertices) and
              not obj.name.startswith("Icosphere")]
    if model.get("only"):
        meshes = [obj for obj in meshes if obj.name == model["only"]]
    if model.get("drop_armature"):
        # The mesh stays where it is in the world, without its parent, and the imported armatures go.
        for obj in meshes:
            matrix = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = matrix
        for obj in new:
            if obj.type == 'ARMATURE':
                bpy.data.objects.remove(obj)
        bpy.context.view_layer.update()
    meshes.sort(key=lambda obj: obj.name)
    armature = next((found for found in (lineup.armature_of(obj) for obj in meshes) if found is not None), None)
    return meshes, armature


def limb_lengths(points, weights):
    """Per arm (hand against upper arm) and leg (foot against thigh): the distance between the middles of the
    points the plan gives at least half to each part."""
    lengths = {}
    for limb, end, start in LIMBS:
        for side in lineup.SIDES:
            far = weights[:, lineup.PART_INDEX[lineup.part_name(end, side)]] >= 0.5
            near = weights[:, lineup.PART_INDEX[lineup.part_name(start, side)]] >= 0.5
            if far.any() and near.any():
                lengths["{:s}_{:s}".format(limb, side)] = float(
                    np.linalg.norm(points[far].mean(axis=0) - points[near].mean(axis=0)))
    return lengths


def clothes(meshes, sizes, tris):
    """What the rows measure: the clothes without footwear, whole meshes. Returns per mesh whether it counts,
    the stacked points that do, and the triangles among them (numbered within those points)."""
    worn = np.array([not FOOTWEAR.search(obj.name) for obj in meshes])
    if not worn.any():
        worn[:] = True
    inside = np.repeat(worn, sizes)
    index = np.flatnonzero(inside)
    remap = np.full(len(inside), -1, dtype=np.int64)
    remap[index] = np.arange(len(index))
    return worn, index, remap[tris[inside[tris].all(axis=1)]]


def mesh_table(meshes, sizes, worn, settled):
    """Print and return one row per mesh: whether it kept the eased result, and its uneven rings."""
    rows = [{"name": obj.name, "vertices": sizes[k], "footwear": not bool(worn[k]), "kept": settled.kept[k],
             "uneven": settled.uneven[k], "rings": settled.rings[k],
             "share": settled.uneven[k] / settled.rings[k] if settled.rings[k] else 0.0}
            for k, obj in enumerate(meshes)]
    say("{:<44s}{:>9s}{:>7s}{:>8s}{:>8s}{:>8s}".format("mesh", "vertices", "eased", "uneven", "rings", "share"))
    for mesh in rows:
        say("{:<44s}{:>9d}{:>7s}{:>8d}{:>8d}{:>8.4f}".format(mesh["name"][:43], mesh["vertices"],
                                                              "yes" if mesh["kept"] else "NO", mesh["uneven"],
                                                              mesh["rings"], mesh["share"]))
    return rows


def run(data, name, stretch, fit):
    """One configuration. Returns its numbers; ``entry["over"]`` lists the limits and checks it missed."""
    model = data["models"][name]
    load_scene(data)
    meshes, armature = import_model(model)
    body = bpy.data.objects[data["body"]]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    positions = [lineup.mesh_positions(obj) for obj in meshes]
    sizes = [len(points) for points in positions]
    offsets = np.cumsum([0] + sizes)
    original = np.concatenate(positions)
    tris = np.concatenate([lineup.mesh_tris(obj) + offsets[k] for k, obj in enumerate(meshes)])
    body_points, body_tris = lineup.body_surface(body, depsgraph)

    started = time.perf_counter()
    result = lineup.plan(meshes, armature, body, depsgraph, stretch=stretch, fit=fit)
    planned = time.perf_counter() - started
    scale = float(result.solution.scale)
    before = np.concatenate(lineup.moved_positions(result))

    # The pass as the operator runs it, with the solve itself timed apart from the check around it.
    solve, real = [], easing.ease

    def timed(*args, **kwargs):
        began = time.perf_counter()
        try:
            return real(*args, **kwargs)
        finally:
            solve.append(time.perf_counter() - began)

    easing.ease = timed
    started = time.perf_counter()
    try:
        settled = lineup.ease(result, body, depsgraph)
    finally:
        easing.ease = real
    total = time.perf_counter() - started
    after = settled.positions
    lineup.write_meshes(result)
    written = float(np.abs(np.concatenate([lineup.mesh_positions(obj) for obj in meshes]) - after).max())

    entry = {"stretch": stretch, "fit": fit, "how": result.how, "scale": scale, "plan_seconds": planned,
             "seconds": {"total": total, "pass": sum(solve), "check": settled.seconds - sum(solve),
                         "rest": total - settled.seconds},
             "written_off_m": written, "over": []}
    say("\n== {:s}: Fit Shape {:s}, Stretch Limbs {:s} ==".format(name, "on" if fit else "off", "on" if stretch else "off"))
    say("{:d} meshes, {:d} points, joints from {:s}, {:.1f} % of its size, planned in {:.1f} s".format(
        len(meshes), len(original), result.how, 100.0 * scale, planned))
    say("written as worked out: {:.4f} mm off".format(1000.0 * written))
    if not written < WRITTEN:
        entry["over"].append("the meshes don't show what the pass worked out")

    # Where the spike started from: today's Line Up result, kept beside models.json.
    reference = os.path.join(os.path.dirname(ARGS.models), "baseline",
                             "after_{:s}_{:d}_{:d}.npy".format(name, int(stretch), int(fit)))
    if os.path.exists(reference):
        kept = np.load(reference).astype(np.float64)
        if kept.shape == before.shape:
            entry["baseline_off_m"] = float(np.abs(kept - before).max())
            say("baseline: before the pass is {:.4f} mm from the kept result ({:s})".format(
                1000.0 * entry["baseline_off_m"], "the same start" if entry["baseline_off_m"] < WRITTEN
                else "Line Up itself changed since, the kept numbers are only a guide"))
        else:
            entry["baseline_off_m"] = None
            say("baseline: the kept result has another shape, the kept numbers are only a guide")

    worn, index, subset = clothes(meshes, sizes, tris)
    numbers = []
    for points in (before, after):
        row = metrics.structure(original[index], points[index], subset, scale)
        row.update(metrics.gap_stats(points[index], body_points, body_tris))
        numbers.append(row)
    entry["before"], entry["after"] = numbers
    spike = model.get("spike", {}).get("on" if fit else "off") if not stretch else None
    entry["spike"] = spike
    say("{:<24s}{:>10s}{:>10s}   {:s}".format("", "before", "after", "kept numbers"))
    for label, key in ROWS:
        kept = "{:s} to {:s}".format(*(number(value) for value in spike[key])) if spike and key in spike else ""
        say("{:<24s}{:>10s}{:>10s}   {:s}".format(label, number(numbers[0][key]), number(numbers[1][key]), kept))
    say("seconds: {:.2f} (the pass {:.2f}, its check {:.2f}, the rest {:.2f}){:s}".format(
        total, entry["seconds"]["pass"], entry["seconds"]["check"], entry["seconds"]["rest"],
        "   kept: {:.2f}".format(spike["seconds"]) if spike else ""))

    limits = [("tear", numbers[1]["tear_mm_max"] <= numbers[0]["tear_mm_max"] + TEAR, numbers[1]["tear_mm_max"],
               numbers[0]["tear_mm_max"] + TEAR)]
    if not stretch:
        # The limits were set with Stretch Limbs off. With it on, only the tear and what the pass takes back
        # of the stretch are held to one (see `take_back`).
        limits += [("no edge over 2x", numbers[1]["over_2x"] == 0, numbers[1]["over_2x"], 0),
                   ("worst edge", numbers[1]["ratio_max"] <= WORST_EDGE, numbers[1]["ratio_max"], WORST_EDGE),
                   ("seconds", total <= SECONDS, total, SECONDS)]
        if spike:
            most = max(1.1 * spike["rings_over_0.25"][1], spike["rings_over_0.25"][1] + 5)
            limits.append(("uneven patches", numbers[1]["rings_over_0.25"] <= most, numbers[1]["rings_over_0.25"], most))
        if numbers[0]["gap_mm_p50"] is not None and numbers[1]["gap_mm_p50"] is not None:
            gap = abs(numbers[1]["gap_mm_p50"] - numbers[0]["gap_mm_p50"])
            share = abs(numbers[1]["inside_over_5mm_share"] - numbers[0]["inside_over_5mm_share"])
            limits += [("gap to the body moved, mm", gap <= GAP, gap, GAP),
                       ("share inside the body moved", share <= INSIDE, share, INSIDE)]
    entry["limits"] = [{"limit": label, "inside": bool(ok), "value": value, "most": most} for label, ok, value, most in limits]
    for label, ok, value, most in limits:
        say("  {:<7s}{:s}: {:s} (at most {:s})".format("inside" if ok else "OVER", label, number(value), number(most)))
        if not ok:
            entry["over"].append(label)

    entry["meshes"] = mesh_table(meshes, sizes, worn, settled)
    weights = np.concatenate(result.mesh_parts)
    entry["limbs"] = {"before": limb_lengths(before, weights), "after": limb_lengths(after, weights)}
    entry["stretches"] = {part: float(factor) for part, factor in result.solution.stretches.items()}
    return entry


def read_bodies(data):
    """The body files of ``"bodies"``, each read as the preferences read it (a sourcebody.Listed)."""
    return [sourcebody.Listed(item["file"], item.get("mesh", ""), sourcebody.read_file(item["file"], item.get("mesh", "")))
            for item in data.get("bodies", ())]


def time_note(meshes, body, bodies):
    """The line under Line Up's Use Source Body (`operators.source_body_note`) for the model as imported, with
    ``bodies`` listed and read: (its text, the first call's seconds, the mean seconds of NOTE_CALLS calls after)."""
    if not hasattr(bpy.types.WindowManager, "mf_bench_source_bodies"):
        bpy.types.WindowManager.mf_bench_source_bodies = bpy.props.PointerProperty(
            type=magic_fit.preferences.SourceBodies)
    listed = bpy.context.window_manager.mf_bench_source_bodies
    listed.entries.clear()
    for item in bodies:
        entry = listed.entries.add()
        entry.path, entry.mesh = item.path, item.mesh
        entry.read = sourcebody.to_text(item.found, item.path, item.mesh)
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj in meshes)
    bpy.context.scene.magic_fit.target = body
    bpy.context.scene.body_fit_brush.lineup_fit_shape = True
    real = sourcebody.settings
    sourcebody.settings = lambda: bpy.context.window_manager.mf_bench_source_bodies
    try:
        started = time.perf_counter()
        text = operators.source_body_note(bpy.context)
        first = time.perf_counter() - started
        started = time.perf_counter()
        for _call in range(NOTE_CALLS):
            operators.source_body_note(bpy.context)
        mean = (time.perf_counter() - started) / NOTE_CALLS
    finally:
        sourcebody.settings = real
    return text, first, mean


def run_source(data, name, stretch):
    """The route with a source body, as the operator takes it, with Fit Shape on. Returns its numbers;
    ``entry["over"]`` lists the limits and checks it missed. With Stretch Limbs on, the model's limits are printed
    but not held. For a model marked ``report_only``, a model that gets no body, a body pair Resize refuses, or a
    miss of the tear or the written check, is a result, not a miss; any other failure of the route is a miss."""
    model = data["models"][name]
    source = model["source"]
    report_only = bool(source.get("report_only"))
    limits = source.get("limits", {})
    load_scene(data)
    meshes, armature = import_model(model)
    body = bpy.data.objects[data["body"]]
    entry = {"stretch": stretch, "fit": True, "source": True, "over": []}
    say("\n== {:s}: with a source body, Fit Shape on, Stretch Limbs {:s} ==".format(name, "on" if stretch else "off"))
    # A key that is no row's is a mistake in models.json, not a result: a miss also for a model that gets no body.
    known = {key for _label, key in SOURCE_ROWS} | {"seconds"}
    for key in limits:
        if key not in known:
            say("  OVER   unknown limit '{:s}'".format(key))
            entry["over"].append("unknown limit '{:s}'".format(key))

    def stop(text):
        say(text)
        entry["result"] = text
        if not report_only:
            entry["over"].append(text)
        return entry

    bodies = read_bodies(data)
    if not stretch:
        # Before anything else asks for the rig's joints, so the first call works them out.
        text, first, mean = time_note(meshes, body, bodies)
        entry["note"] = {"text": text, "first_seconds": first, "mean_seconds": mean}
        say("the panel's line: {!r}, the first call {:.2f} ms, then {:.3f} ms a call (mean of {:d})".format(
            text, 1000.0 * first, 1000.0 * mean, NOTE_CALLS))
    joints = sourcebody.model_joints(armature)
    if joints is None:
        return stop("no source body for this model ({:s})".format(
            "a top or a bottom" if sourcebody.model_joints(armature, whole=False) is not None else "no joints of its own"))
    for item in bodies:
        found = sourcebody.match(joints, item.found)
        say("body file {:s}: {:s}, {:s}".format(os.path.basename(item.path), item.found.text,
                                               "the worst joint {:.2f} mm off".format(1000.0 * found.worst)
                                               if found is not None else "no match"))
    choice = sourcebody.choose(armature, bodies)
    if choice is None:
        return stop("no listed body matches this model")
    file = os.path.basename(choice.listed.path)
    entry["matched"] = {"file": file, "worst_mm": 1000.0 * choice.match.worst}
    say("matched {:s}, the worst joint {:.2f} mm off".format(file, 1000.0 * choice.match.worst))
    if file != source.get("expect"):
        text = "matched {:s}, not {:s}".format(file, str(source.get("expect")))
        say("  OVER   " + text)
        entry["over"].append(text)
        return entry

    depsgraph = bpy.context.evaluated_depsgraph_get()
    positions = [lineup.mesh_positions(obj) for obj in meshes]
    sizes = [len(points) for points in positions]
    offsets = np.cumsum([0] + sizes)
    original = np.concatenate(positions)
    tris = np.concatenate([lineup.mesh_tris(obj) + offsets[k] for k, obj in enumerate(meshes)])
    body_points, body_tris = lineup.body_surface(body, depsgraph)

    # The field (seams closed), kept the way the run above times easing.ease: sourcebody.fit calls carry through the
    # module.
    field, real = {}, sourcebody.carry

    def carry(*args, **kwargs):
        began = time.perf_counter()
        try:
            field["points"] = real(*args, **kwargs)
            return field["points"]
        finally:
            field["seconds"] = time.perf_counter() - began

    sourcebody.carry = carry
    try:
        started = time.perf_counter()
        with sourcebody.loaded(choice.listed.path, choice.listed.mesh) as load:
            sourcebody.place(load, choice.match.placement)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            result = lineup.plan(meshes, armature, body, depsgraph, stretch=stretch, fit=True, reference=load.body)
            planned = time.perf_counter() - started
            settled = sourcebody.fit(result, body, depsgraph, choice.listed.found.body)
            # What the measures need of the body as loaded and placed, and of the bones stage: not timed.
            began = time.perf_counter()
            source_points, source_tris = lineup.mesh_positions(load.body), lineup.mesh_tris(load.body)
            lined = lineup.reference_positions(result)
            before = np.concatenate(lineup.moved_positions(result))
            result.reference = None
            aside = time.perf_counter() - began
        lineup.write_meshes(result)
        total = time.perf_counter() - started - aside
    except Exception as error:
        text = "the route failed: {:s}: {:s}".format(type(error).__name__, str(error))
        if isinstance(error, sourcebody.Refused):
            return stop(text)
        # Anything else is a defect, not a result: a miss for every model.
        traceback.print_exc()
        say(text)
        entry["result"] = text
        entry["over"].append(text)
        return entry
    finally:
        sourcebody.carry = real
    scale = float(result.solution.scale)
    carried, after = field["points"], settled.positions
    written = float(np.abs(np.concatenate([lineup.mesh_positions(obj) for obj in meshes]) - after).max())
    entry.update({"how": result.how, "scale": scale, "written_off_m": written,
                  "seconds": {"total": total, "loading_and_planning": planned, "field": field["seconds"],
                              "pass": settled.seconds, "rest": total - planned - field["seconds"] - settled.seconds}})
    say("{:d} meshes, {:d} points, joints from {:s}, {:.1f} % of its size".format(
        len(meshes), len(original), result.how, 100.0 * scale))
    say("written as worked out: {:.4f} mm off".format(1000.0 * written))

    if not stretch:
        # Information only: the kept arrays came from the spike, whose body triangles were taken after it moved.
        # They stack the meshes in the order bpy.data lists them (by name, ignoring case), not in this bench's.
        rank = {obj.name: k for k, obj in enumerate(meshes)}
        listed = np.concatenate([np.arange(offsets[rank[obj.name]], offsets[rank[obj.name] + 1])
                                 for obj in bpy.data.objects if obj.name in rank])
        for stage, points in (("bones", before), ("field", carried)):
            path = os.path.join(os.path.dirname(ARGS.models), "baseline", "source_{:s}_{:s}.npy".format(name, stage))
            if os.path.exists(path):
                kept = np.load(path).astype(np.float64)
                off = (float(np.linalg.norm(kept - points[listed], axis=1).max()) if kept.shape == points.shape
                       else None)
                entry["baseline_{:s}_off_m".format(stage)] = off
                say("baseline: the {:s} is {:s} from the kept array".format(
                    "bones stage" if stage == "bones" else "field",
                    "{:.4f} mm".format(1000.0 * off) if off is not None else "of another shape, and so far"))

    # Measured on the clothes without footwear: the bones stage with the body, the field, and the pass.
    worn, index, subset = clothes(meshes, sizes, tris)
    numbers = [metrics.structure(original[index], points[index], subset, scale) for points in (before, carried, after)]
    numbers[2].update(metrics.Looseness(original[index], scale, source_points, source_tris, body_points,
                                        body_tris).measure(after[index]))
    numbers[2].update(metrics.Coverage(source_points, source_tris, lined, original[index], subset, body_points,
                                       body_tris).measure(after[index], subset))
    entry["bones"], entry["field"], entry["after"] = numbers
    spike, emulated = source.get("spike", {}), source.get("emulated_70d6089", {})
    say("{:<28s}{:>12s}{:>10s}{:>10s}{:>10s}{:>10s}{:>10s}".format("", "bones stage", "field", "after", "limit",
                                                                    "spike", "70d6089"))
    for label, key in SOURCE_ROWS:
        say("{:<28s}{:>12s}{:>10s}{:>10s}{:>10s}{:>10s}{:>10s}".format(
            label, *(number(row.get(key)) for row in numbers), number(limits.get(key)), number(spike.get(key)),
            number(emulated.get(key))))
    say("chest front: {:d} spots; looseness over {:d} points near the source body".format(
        numbers[2]["chest_front_spots"], numbers[2]["near_vertices"]))
    seconds = entry["seconds"]
    say("seconds: {:.2f} (loading and planning {:.2f}, the field {:.2f}, the pass {:.2f}, the rest {:.2f}){:s}".format(
        total, planned, seconds["field"], seconds["pass"], seconds["rest"],
        "   spike: {:.2f}".format(spike["seconds"]) if "seconds" in spike else ""))

    held = []
    if stretch:
        # The limits were set with Stretch Limbs off. With it on, only the tear and the meshes showing what was
        # worked out are held to one.
        if limits:
            say("the limits were set with Stretch Limbs off: with it on, only the tear and the meshes showing what "
                "was worked out are held to one")
    else:
        for label, key in SOURCE_ROWS:
            if key in limits:
                value = numbers[2].get(key)
                ok = value is not None and (value >= limits[key] if key in AT_LEAST else value <= limits[key])
                held.append((label, ok, value, limits[key], "at least" if key in AT_LEAST else "at most"))
        if "seconds" in limits:
            held.append(("seconds", total <= limits["seconds"], total, limits["seconds"], "at most"))
    # Held for every row, with limits or without, Stretch Limbs on or off.
    always = [("the meshes show what was worked out, mm", written < WRITTEN, 1000.0 * written, 1000.0 * WRITTEN,
               "under"),
              ("tear over the bones stage's, mm", numbers[2]["tear_mm_max"] <= numbers[0]["tear_mm_max"] + TEAR,
               numbers[2]["tear_mm_max"] - numbers[0]["tear_mm_max"], TEAR, "at most")]
    entry["limits"] = [{"limit": label, "inside": bool(ok), "value": value, "bound": bound}
                       for label, ok, value, bound, _how in held + always]
    for checks, missed in ((held, True), (always, not report_only)):
        for label, ok, value, bound, how in checks:
            say("  {:<7s}{:s}: {:s} ({:s} {:s})".format("inside" if ok else "OVER", label, number(value), how,
                                                        number(bound)))
            if not ok and missed:
                entry["over"].append(label)
    if not limits:
        say("no limits for this model: its rows are numbers only")

    entry["meshes"] = mesh_table(meshes, sizes, worn, settled)
    dropped = [obj.name for k, obj in enumerate(meshes) if not settled.kept[k]]
    entry["dropped"] = dropped
    say("dropped by the check (they keep the field's result): {:s}".format(", ".join(dropped) if dropped else "none"))
    return entry


def take_back(unstretched, stretched):
    """How much of each limb's stretch the pass took back: of limbs the stretch made at least STRETCHED longer,
    (before the pass - after it) / (before the pass - without stretching). Returns limb -> numbers."""
    shares = {}
    for limb, short in unstretched["limbs"]["before"].items():
        before, after = stretched["limbs"]["before"].get(limb), stretched["limbs"]["after"].get(limb)
        if before is None or after is None or before - short < STRETCHED:
            continue
        shares[limb] = {"unstretched_m": short, "before_m": before, "after_m": after,
                        "taken_back": (before - after) / (before - short)}
    return shares


def main():
    with open(ARGS.models, encoding="utf-8") as handle:
        data = json.load(handle)
    os.makedirs(ARGS.out, exist_ok=True)
    try:
        magic_fit.register()
    except ValueError:
        pass
    report = {"model": ARGS.model, "blender": bpy.app.version_string, "checkout": ARGS.checkout, "configurations": {}}
    over = []

    def write():
        with open(os.path.join(ARGS.out, ARGS.model + ".json"), "w", encoding="utf-8") as handle:
            json.dump(plain(report), handle, indent=1)

    model = data["models"][ARGS.model]
    # (tag, Stretch Limbs, Fit Shape, with the source body)
    configurations = []
    if model.get("plain", True):
        configurations += [("fit_off", False, False, False), ("fit_on", False, True, False)]
        if ARGS.stretch:
            configurations.append(("stretch_on", True, True, False))
    if "source" in model:
        configurations.append(("source", False, True, True))
        if ARGS.stretch:
            configurations.append(("source_stretch", True, True, True))
    if not configurations:
        say("\n{:s}: nothing to run (\"plain\" is false and there is no \"source\" block)".format(ARGS.model))
        over.append("nothing to run")
    for tag, stretch, fit, source in configurations:
        try:
            entry = run_source(data, ARGS.model, stretch) if source else run(data, ARGS.model, stretch, fit)
        except Exception:
            entry = {"error": traceback.format_exc(), "over": ["the run failed"]}
            say(entry["error"])
        report["configurations"][tag] = entry
        over += ["{:s}: {:s}".format(tag, what) for what in entry["over"]]
        write()
    stretched, unstretched = report["configurations"].get("stretch_on"), report["configurations"].get("fit_on")
    if stretched and unstretched and "limbs" in stretched and "limbs" in unstretched:
        shares = take_back(unstretched, stretched)
        report["take_back"] = shares
        say("\nStretch Limbs: what the pass took back of each limb's stretch (limbs it made at least "
            "{:.0f} mm longer)".format(1000.0 * STRETCHED))
        say("stretches: " + ", ".join("{:s} {:+.1f} %".format(part, 100.0 * (factor - 1.0))
                                      for part, factor in sorted(stretched["stretches"].items())))
        for limb, row in sorted(shares.items()):
            ok = row["taken_back"] <= TAKE_BACK
            say("  {:<7s}{:s}: {:.2f} cm without stretching, {:.2f} cm stretched, {:.2f} cm after the pass: "
                "{:.1f} % taken back".format("inside" if ok else "OVER", limb, 100.0 * row["unstretched_m"],
                                             100.0 * row["before_m"], 100.0 * row["after_m"], 100.0 * row["taken_back"]))
            if not ok:
                over.append("stretch_on: {:s} stretch taken back".format(limb))
        if not shares:
            say("  no limb was stretched that much")
    report["over"] = over
    write()
    say("\nRESULT {:s}: {:s}".format(ARGS.model, "OVER: " + "; ".join(over) if over else "every limit inside"))
    return 1 if over else 0


try:
    CODE = main()
except Exception:
    traceback.print_exc()
    CODE = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(CODE)
