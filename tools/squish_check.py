"""Squish a body with clothing of the open file, as the Squish tool would, and report how it went.

    blender -b FILE.blend --factory-startup --python tools/squish_check.py -- BODY CLOTH[,CLOTH...] OUT_DIR
        [--box X0 Y0 Z0 X1 Y1 Z1] [--move X Y Z] [--width M] [--bulge F] [--gap M] [--proportional M] [--seam M]

BODY and CLOTH name mesh objects, read as displayed; "band:Z0:Z1" for CLOTH makes a band of the body's own skin
between those heights, 2 mm out from it, and "sheet:X0:X1:Z0:Z1" an even sheet laid on its front between those
sides and heights. The clothing's vertices inside the box (world space, all of them without
one) are selected and moved by --move. Prints how long it took, how far the skin went in and out, the
volume pressed in and bulged out, clothing vertices inside the body (more than 0.5 mm) and triangles cutting through
each other (before and after) and triangles turned over; renders before and after (front, side, and close-ups of what
moved) with Workbench into OUT_DIR. Never saves the file.
"""

import argparse
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if os.path.isdir(os.path.join(ROOT, "deps")):
    sys.path.insert(0, os.path.join(ROOT, "deps"))

from magic_fit import painting, squishing  # noqa: E402


def edges_of(tris):
    edges = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    return np.unique(np.sort(edges, axis=1), axis=0)


def normals(co, tris):
    n = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def turned_over(before, after, tris):
    big = np.linalg.norm(np.cross(before[tris[:, 1]] - before[tris[:, 0]], before[tris[:, 2]] - before[tris[:, 0]]),
                         axis=1) > 1e-12
    return int(((np.einsum("ij,ij->i", normals(before, tris), normals(after, tris)) < 0.0) & big).sum())


def inside(body_co, body_tris, cloth_co):
    distance = squishing._surface(body_co, body_tris).nearest(cloth_co).distance
    return int((distance < -0.0005).sum())


def crossings(body_co, body_tris, cloth_co, cloth_tris):
    """How many pairs of skin and clothing triangles cut through each other."""
    body = BVHTree.FromPolygons(body_co.tolist(), body_tris.tolist(), all_triangles=True)
    cloth = BVHTree.FromPolygons(cloth_co.tolist(), cloth_tris.tolist(), all_triangles=True)
    return len(body.overlap(cloth))


def band(co, tris, low, high, offset=0.002):
    """Clothing made of the body's own skin between the heights ``low`` and ``high``, ``offset`` out from it: a
    band that fits exactly, for bodies without clothing at hand."""
    area = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
    out = np.zeros_like(co)
    for k in range(3):
        np.add.at(out, tris[:, k], area)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)
    height = co[tris][:, :, 2]
    tris = tris[((height >= low) & (height <= high)).all(axis=1)]
    used = np.unique(tris)
    index = np.full(len(co), -1, dtype=np.int64)
    index[used] = np.arange(len(used))
    return co[used] + offset * out[used], index[tris]


def sheet(co, tris, x0, x1, z0, z1, offset=0.003, step=0.004, span=0.05):
    """Clothing laid on the front of the body (-Y) between ``x0`` and ``x1`` and the heights ``z0`` and ``z1``,
    ``offset`` in front of it, with straight edges and an even mesh. It spans hollows narrower than ``span`` (between
    the breasts) instead of following them down."""
    from scipy import ndimage

    tree = BVHTree.FromPolygons(co.tolist(), tris.tolist(), all_triangles=True)
    xs = np.arange(x0, x1 + step / 2.0, step)
    zs = np.arange(z0, z1 + step / 2.0, step)
    front = np.full((len(xs), len(zs)), np.nan)
    for i, x in enumerate(xs.tolist()):
        for k, z in enumerate(zs.tolist()):
            hit = tree.ray_cast((x, -1.0, z), (0.0, 1.0, 0.0))[0]
            if hit is not None:
                front[i, k] = hit[1]
    front = np.where(np.isnan(front), np.nanmax(front), front)
    window = 2 * int(round(span / 2.0 / step)) + 1
    # The farthest out within the span, then back in as far as that allows: a sheet stretched over the hollows.
    front = ndimage.maximum_filter(ndimage.minimum_filter(front, size=window, mode='nearest'), size=window,
                                   mode='nearest')
    front = ndimage.gaussian_filter(front, 1.0, mode='nearest')
    points = np.array([(x, front[i, k] - offset, z) for i, x in enumerate(xs.tolist()) for k, z in enumerate(zs.tolist())])
    index = np.arange(len(points)).reshape(len(xs), len(zs))
    a, b, c, d = index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()
    return points, np.concatenate((np.stack((a, b, c), axis=1), np.stack((a, c, d), axis=1)))


def make_object(name, co, tris, color):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(co.tolist(), [], tris.tolist())
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    obj.color = color
    bpy.context.scene.collection.objects.link(obj)
    return obj


def render(scene, path, target, direction, scale):
    camera = scene.camera
    direction = Vector(direction).normalized()
    camera.location = Vector(target) + direction * 3.0
    camera.rotation_euler = (-direction).to_track_quat('-Z', 'Z').to_euler()
    camera.data.ortho_scale = scale
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("body")
    parser.add_argument("cloth")
    parser.add_argument("out")
    parser.add_argument("--box", type=float, nargs=6)
    parser.add_argument("--move", type=float, nargs=3, default=(0.0, 0.008, 0.0))
    parser.add_argument("--width", type=float, default=0.07)
    parser.add_argument("--bulge", type=float, default=1.0)
    parser.add_argument("--gap", type=float, default=0.03)
    parser.add_argument("--proportional", type=float, default=None)
    parser.add_argument("--seam", type=float, default=0.0001)
    args = parser.parse_args(argv)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    body = painting.read_geometry(bpy.data.objects[args.body], depsgraph, source='DISPLAYED')
    body_co, body_tris = body.co, np.asarray(body.tris, dtype=np.int64)
    if args.cloth.startswith("band:"):
        cloth_co, cloth_tris = band(body_co, body_tris, *(float(value) for value in args.cloth.split(":")[1:]))
    elif args.cloth.startswith("sheet:"):
        cloth_co, cloth_tris = sheet(body_co, body_tris, *(float(value) for value in args.cloth.split(":")[1:]))
    else:
        cloth_co, cloth_tris, first = [], [], 0
        for name in args.cloth.split(","):
            part = painting.read_geometry(bpy.data.objects[name], depsgraph, source='DISPLAYED')
            cloth_co.append(part.co)
            cloth_tris.append(np.asarray(part.tris, dtype=np.int64) + first)
            first += len(part.co)
        cloth_co, cloth_tris = np.concatenate(cloth_co), np.concatenate(cloth_tris)
    n = len(body_co)
    co = np.concatenate((body_co, cloth_co))
    tris = np.concatenate((body_tris, cloth_tris + n))
    selected = np.zeros(len(co), dtype=bool)
    if args.box is None:
        selected[n:] = True
    else:
        low, high = np.array(args.box[:3]), np.array(args.box[3:])
        selected[n:] = ((cloth_co >= low) & (cloth_co <= high)).all(axis=1)
    print("body: {} vertices, clothing: {} vertices, {} selected".format(n, len(cloth_co), int(selected.sum())))
    if not selected.any():
        print("nothing selected")
        return

    began = time.perf_counter()
    move = squishing.SquishMove(
        co, edges_of(tris), tris, selected, np.ones(len(co), dtype=bool), n, width=args.width, bulge=args.bulge,
        max_gap=args.gap, proportional_size=args.proportional, weld_distance=args.seam,
    )
    setup = time.perf_counter() - began
    began = time.perf_counter()
    move.set_proportional(args.proportional)
    again = time.perf_counter() - began
    translation = np.array(args.move)
    began = time.perf_counter()
    for _ in range(20):
        after = move.positions(translation, np.arange(len(co)))
    took = (time.perf_counter() - began) / 20.0
    print("set up in {:.2f} s, worked out again in {:.2f} s, a move takes {:.2f} ms; {} vertices move".format(
        setup, again, took * 1000.0, len(move.indices)))
    body_after, cloth_after = after[:n], after[n:]

    surface = move.body
    rep = np.zeros(len(surface.co), dtype=np.int64)
    rep[move.weld] = np.arange(n)
    along = np.einsum("ij,ij->i", (body_after - body_co)[rep], move.normals)
    area = np.einsum("ij,ij->i", surface.area_normals, move.normals) / 6.0
    print("skin: deepest {:.2f} mm in, highest {:.2f} mm out; {:.2f} cm3 pressed in, {:.2f} cm3 bulged out".format(
        -1000.0 * along.min(), 1000.0 * along.max(), -1e6 * (area * along)[along < 0.0].sum(),
        1e6 * (area * along)[along > 0.0].sum()))
    print("clothing inside the skin by more than 0.5 mm: {} before, {} after".format(
        inside(body_co, body_tris, cloth_co), inside(body_after, body_tris, cloth_after)))
    print("skin and clothing triangles cutting through each other: {} before, {} after".format(
        crossings(body_co, body_tris, cloth_co, cloth_tris), crossings(body_after, body_tris, cloth_after, cloth_tris)))
    print("triangles turned over: body {}, clothing {}".format(
        turned_over(body_co, body_after, body_tris), turned_over(cloth_co, cloth_after, cloth_tris)))

    # Renders: the whole model and what moved, before and after.
    middle = body_co.mean(axis=0)
    spot = co[selected].mean(axis=0)
    os.makedirs(args.out, exist_ok=True)
    scene = bpy.data.scenes.new("Squish Check")
    bpy.context.window.scene = scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.resolution_x = scene.render.resolution_y = 900
    shading = scene.display.shading
    shading.light = 'STUDIO'
    shading.color_type = 'OBJECT'
    shading.show_cavity = True
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.type = 'ORTHO'
    camera.data.clip_end = 10.0
    scene.collection.objects.link(camera)
    scene.camera = camera
    # From the side the move comes from.
    toward = -translation / max(np.linalg.norm(translation), 1e-9)
    slanted = toward + np.cross(toward, (0.0, 0.0, 1.0)) * 0.8
    for state, (bco, cco) in (("before", (body_co, cloth_co)), ("after", (body_after, cloth_after))):
        skin = make_object("Body", bco, body_tris, (0.85, 0.66, 0.55, 1.0))
        cloth = make_object("Clothing", cco, cloth_tris, (0.25, 0.25, 0.3, 1.0))
        bare = None
        for view, target, direction, scale, show_cloth in (
                ("front", middle, (0.0, -1.0, 0.0), 1.8, True),
                ("close", spot, toward, 0.4, True),
                ("close_slanted", spot, slanted, 0.4, True),
                ("close_skin", spot, slanted, 0.4, False),
                ("close_above", spot, toward + np.array((0.0, 0.0, 1.2)), 0.4, False),
        ):
            cloth.hide_render = not show_cloth
            path = os.path.join(args.out, "{}_{}.png".format(view, state))
            render(scene, path, target, direction, scale)
            print("rendered", path)
        bpy.data.objects.remove(skin)
        bpy.data.objects.remove(cloth)


main()
sys.stdout.flush()
os._exit(0)
