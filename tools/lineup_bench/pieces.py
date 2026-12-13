"""The Line Up bench for unrigged pieces: lines up one .dae export of unrigged pieces with the body of models.json
through the operator, on the pieces' body file of models.json, and prints how the pieces sat on that body and how they
sit on the FFXIV body after. Not a test of the repository: the exports are yours (see README.md). Run by run.ps1
-Pieces, inside Blender:

    pieces.py -- <models.json> <out folder> <export .dae> [--checkout PATH] [--deps PATH] [--fit off]
                 [--around off]

Saves no .blend. Prints numbers only: no limits.
"""

import argparse
import contextlib
import glob
import importlib.util
import json
import os
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("models")
    parser.add_argument("out")
    parser.add_argument("export")
    parser.add_argument("--checkout", default=os.path.dirname(os.path.dirname(HERE)))
    parser.add_argument("--deps", default=None)
    parser.add_argument("--fit", default="on")
    parser.add_argument("--around", default="on")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


ARGS = arguments()
for folder in (HERE, ARGS.deps or os.path.join(ARGS.checkout, "deps"), ARGS.checkout):
    sys.path.insert(0, folder)

import magic_fit  # noqa: E402
import metrics  # noqa: E402
from magic_fit import lineup, pieces  # noqa: E402

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def say(*parts):
    print(*parts, flush=True)


def register_collada(folder):
    """The Collada Support extension (Blender 5 has no importer of its own), from its folder, with its wheels."""
    for wheel in glob.glob(os.path.join(folder, "wheels", "*.whl")):
        sys.path.insert(0, wheel)
    spec = importlib.util.spec_from_file_location("collada_support", os.path.join(folder, "__init__.py"),
                                                  submodule_search_locations=[folder])
    module = importlib.util.module_from_spec(spec)
    sys.modules["collada_support"] = module
    spec.loader.exec_module(module)
    module.register()


def load_scene(data, setup):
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
    body = bpy.data.objects[data["body"]]
    keys = setup.get("keys")
    shape = body.data.shape_keys
    if keys is not None and shape is not None:
        # Set by hand, as the user's scene has them: the file's drivers (and the mutes they set) would undo it.
        if shape.animation_data is not None:
            for driver in list(shape.animation_data.drivers):
                shape.animation_data.drivers.remove(driver)
        for block in shape.key_blocks[1:]:
            block.value = 1.0 if block.name in keys else 0.0
            if block.name in keys:
                block.mute = False
    bpy.context.view_layer.update()
    return body


def import_export(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.collada(filepath=path)
    bpy.context.view_layer.update()
    return sorted((obj for obj in bpy.data.objects if obj not in before and obj.type == 'MESH'),
                  key=lambda obj: obj.name)


def world_points(obj):
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def tri_materials(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    found = np.empty(len(mesh.loop_triangles), dtype=np.int64)
    mesh.loop_triangles.foreach_get("material_index", found)
    return found


def gaps(points, tree, reach=0.25):
    from mathutils import Vector
    out = np.full(len(points), np.nan)
    for k, point in enumerate(np.asarray(points, dtype=np.float64)):
        location, normal, _index, _distance = tree.find_nearest(Vector(point), reach)
        if location is not None:
            out[k] = (Vector(point) - location).dot(normal)
    return out


def sitting(gap):
    """How points with signed ``gap`` (m, negative inside) sit: median distance and the share over 20 mm out (mm,
    shares), the shares inside and over 1 mm inside, and the deepest (mm)."""
    gap = gap[np.isfinite(gap)]
    if not len(gap):
        return None
    return {"median_mm": float(np.median(np.abs(gap))) * 1000.0, "over_20mm": float((gap > 0.020).mean()),
            "inside": float((gap < 0.0).mean()), "inside_1mm": float((gap < -0.001).mean()),
            "deepest_mm": float(max(0.0, -gap.min())) * 1000.0}


CAPTURED = {}


def capture():
    """Wrap the pieces' step to keep what it worked on: the pieces' body as loaded, its joints, and each planned
    piece's place on it and the weights it borrowed."""
    real_loaded, real_plan, real_line_up = pieces.loaded_body, lineup.plan, pieces.line_up

    @contextlib.contextmanager
    def loaded_body(path):
        with real_loaded(path) as picked:
            points, tris, first = [], [], 0
            for obj in [picked.body] + picked.feet:
                co = lineup.mesh_positions(obj)
                points.append(co)
                tris.append(lineup.mesh_tris(obj) + first)
                first += len(co)
            CAPTURED["piece_body"] = (np.concatenate(points), np.concatenate(tris))
            rig = picked.armature
            CAPTURED["joints"] = {bone.name: np.array(rig.matrix_world @ bone.head_local) for bone in rig.data.bones}
            CAPTURED["forward"] = pieces.body_forward(lineup.armature_rig(rig)[2])
            yield picked

    def plan(meshes, *args, **kwargs):
        if "made" not in CAPTURED:
            CAPTURED["made"] = {obj.name: lineup.mesh_positions(obj) for obj in meshes}
            CAPTURED["groups"] = {}
            for obj in meshes:
                names = [group.name for group in obj.vertex_groups]
                dense = np.zeros((len(obj.data.vertices), len(names)))
                for vertex in obj.data.vertices:
                    for element in vertex.groups:
                        dense[vertex.index, element.group] = element.weight
                CAPTURED["groups"][obj.name] = (names, dense)
        result = real_plan(meshes, *args, **kwargs)
        CAPTURED["plan"] = result
        return result

    def line_up(*args, **kwargs):
        result = real_line_up(*args, **kwargs)
        CAPTURED["turns"] = (result.turn, result.extra_turn)
        return result

    pieces.loaded_body = loaded_body
    lineup.plan = plan
    pieces.line_up = line_up


def measure(obj, piece_tree, body_tree, scale):
    """The piece's measures (see README.md)."""
    made = CAPTURED["made"][obj.name]
    after = world_points(obj)
    tris = lineup.mesh_tris(obj)
    before_gap, after_gap = gaps(made, piece_tree), gaps(after, body_tree)
    change = after_gap - before_gap * scale
    materials = tri_materials(obj)
    material = np.full(len(made), -1)
    material[tris.ravel()] = np.repeat(materials, 3)
    joints = CAPTURED["joints"]
    regions = {"all": np.ones(len(made), dtype=bool)}
    for k in range(len(obj.data.materials)):
        regions["material {:d}".format(k)] = material == k
    if "mHipLeft" in joints and "mNeck" in joints:
        hip, neck = joints["mHipLeft"][2], joints["mNeck"][2]
        regions["below the hips"] = made[:, 2] < hip + 0.03
        chest = joints.get("mChest", made.mean(0))
        regions["chest front"] = (made[:, 2] > (hip + neck) / 2.0) & ((made - chest) @ CAPTURED["forward"] > 0.0)
    out = {"vertices": len(made), "regions": {}}
    for name, mask in regions.items():
        if not mask.any():
            continue
        row = {"count": int(mask.sum()), "on_piece_body": sitting(before_gap[mask]),
               "on_body": sitting(after_gap[mask])}
        known = mask & np.isfinite(change)
        if known.any():
            row["kept_2mm"] = float((np.abs(change[known]) <= 0.002).mean())
            row["kept_5mm"] = float((np.abs(change[known]) <= 0.005).mean())
        out["regions"][name] = row
    out["structure"] = metrics.structure(made, after, tris, scale)
    names, dense = CAPTURED["groups"][obj.name]
    finger = np.array([any(word in name for word in FINGERS) and "Hand" in name for name in names], dtype=bool)
    out["finger_vertices"] = int((dense[:, finger].sum(axis=1) > 0).sum()) if finger.any() else 0
    out["finger_max"] = float(dense[:, finger].max()) if finger.any() else 0.0
    return out


def show(report):
    say("")
    say("{:s}: {:.1f} s, scale {:.3f}, turned {:.0f}° ({:.0f}° past facing the body's way)".format(
        os.path.basename(ARGS.export), report["seconds"], report["scale"], report["turn"], report["extra_turn"]))
    for name, piece in report["pieces"].items():
        s = piece["structure"]
        say("  {:s} ({:d} vertices): edges over 2x {:d}, worst edge {:.2f}, uneven patches {:d}; finger weights on "
            "{:d} vertices (at most {:.2f})".format(name, piece["vertices"], s["over_2x"], s["ratio_max"],
                                                   s["rings_over_0.25"], piece["finger_vertices"], piece["finger_max"]))
        say("    {:<16} {:>6} | {:>9} {:>8} {:>8} | {:>9} {:>8} {:>8} {:>8} {:>8} | {:>7} {:>7}".format(
            "region", "count", "made mm", "inside", "deepest", "body mm", ">20 mm", "inside", ">1mm in", "deepest",
            "kept 2", "kept 5"))
        for region, row in piece["regions"].items():
            made, on = row["on_piece_body"] or {}, row["on_body"] or {}

            def cell(values, key, form):
                return form.format(values[key]) if key in values else "-"
            say("    {:<16} {:>6d} | {:>9} {:>8} {:>8} | {:>9} {:>8} {:>8} {:>8} {:>8} | {:>7} {:>7}".format(
                region, row["count"], cell(made, "median_mm", "{:.1f}"), cell(made, "inside", "{:.1%}"),
                cell(made, "deepest_mm", "{:.1f}"), cell(on, "median_mm", "{:.1f}"), cell(on, "over_20mm", "{:.0%}"),
                cell(on, "inside", "{:.1%}"), cell(on, "inside_1mm", "{:.1%}"), cell(on, "deepest_mm", "{:.1f}"),
                cell(row, "kept_2mm", "{:.0%}"), cell(row, "kept_5mm", "{:.0%}")))


def main():
    with open(ARGS.models) as handle:
        data = json.load(handle)
    setup = data["pieces"]
    register_collada(setup["collada"])
    magic_fit.register()
    body = load_scene(data, setup)
    meshes = import_export(ARGS.export)
    # As the first file with mPelvis listed in Source Bodies (the add-on's preferences aren't there in the background).
    pieces.body_file = lambda read=False: setup["body"]
    capture()
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.context.scene.magic_fit.target = body
    # The operator's reports (Info:/Warning: lines) print to the log in the background.
    started = time.perf_counter()
    try:
        outcome = bpy.ops.magic_fit.line_up(stretch=False, fit_shape=ARGS.fit == "on",
                                            use_source_body=ARGS.around == "on")
    except RuntimeError as error:  # an operator's error report, in the background
        outcome = {str(error)}
    seconds = time.perf_counter() - started
    report = {"export": ARGS.export, "outcome": sorted(outcome), "seconds": seconds,
              "pieces": {}, "centres": {obj.name: world_points(obj).mean(axis=0).tolist() for obj in meshes}}
    if "plan" not in CAPTURED:
        say("Not lined up:", outcome)
        return 1
    scale = CAPTURED["plan"].solution.scale
    report["scale"] = scale
    report["turn"], report["extra_turn"] = CAPTURED["turns"]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    piece_tree = metrics._tree(*CAPTURED["piece_body"])
    body_tree = metrics._tree(*lineup.body_surface(body, depsgraph))
    for obj in meshes:
        if obj.name in CAPTURED["made"]:
            report["pieces"][obj.name] = measure(obj, piece_tree, body_tree, scale)
    show(report)
    name = os.path.splitext(os.path.basename(ARGS.export))[0]
    with open(os.path.join(ARGS.out, "".join(c if c.isalnum() else "_" for c in name) + ".json"), "w") as handle:
        json.dump(report, handle, indent=1)
    return 0


try:
    code = main()
except Exception:
    import traceback
    traceback.print_exc()
    code = 1
sys.exit(code)
