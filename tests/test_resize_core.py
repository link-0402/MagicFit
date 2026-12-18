"""Headless tests for Resize (the Body Fit panel's Resize section).

Run from the repository root:
    blender -b --factory-startup --python tests/test_resize_core.py
"""

import math
import os
import sys
import traceback

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import resize  # noqa: E402
import magic_fit  # noqa: E402
from magic_fit import (api, bodyparts, fitting, lineup, operators, properties, refining, resizing, sizing,  # noqa: E402
                       sliders)

FAILURES = []


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


def signed_distance(points, co, faces):
    """Distance of points to the surface (``co``, ``faces``), negative behind it."""
    tree = BVHTree.FromPolygons(np.asarray(co).tolist(), np.asarray(faces).tolist())
    result = np.empty(len(points))
    for k, point in enumerate(points.tolist()):
        location, normal, _index, distance = tree.find_nearest(point)
        result[k] = distance if (Vector(point) - location).dot(normal) >= 0.0 else -distance
    return result


def nearest_point_transfer(points, source, target, tris):
    """Each point moved like its closest point on the body: Data Transfer or a shape key transferred by
    closest points does this (Surface Deform, bound to the closest faces, much the same)."""
    tree = BVHTree.FromPolygons(source.tolist(), tris.tolist(), all_triangles=True)
    moved = np.empty_like(points)
    for k, point in enumerate(points.tolist()):
        location, _normal, index, _distance = tree.find_nearest(point)
        a, b, c = (source[i] for i in tris[index])
        v0, v1, v2 = b - a, c - a, np.array(location) - a
        d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
        denom = d00 * d11 - d01 * d01
        v = (d11 * d20 - d01 * d21) / denom
        w = (d00 * d21 - d01 * d20) / denom
        bary = np.array((1.0 - v - w, v, w))
        moved[k] = points[k] + bary @ (target[tris[index]] - source[tris[index]])
    return moved


def change():
    large, small, quads = resize.body_shapes()
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    return resizing.ShapeChange(large, small, tris), large, small, quads


def garment_edges(objects):
    """The edges of ``objects``, numbered across them in order (as the operator numbers them)."""
    result, first = [], 0
    for obj in objects:
        result.append(resize.edges(obj) + first)
        first += len(obj.data.vertices)
    return np.concatenate(result)


def garment_tris(objects):
    """The triangles of ``objects``, numbered across them in order (as the operator numbers them)."""
    result, first = [], 0
    for obj in objects:
        result.append(resize.triangles(obj) + first)
        first += len(obj.data.vertices)
    return np.concatenate(result)


def reset_settings():
    settings = bpy.context.scene.body_fit_brush
    for prop in ("resize_from_object", "resize_from_key", "resize_to_object", "resize_to_key", "resize_match",
                 "resize_radius", "resize_bridge", "resize_rigid_size", "resize_keep_close", "resize_key_name",
                 "resize_use_keys_state", "resize_use_sizes", "resize_sizes_problem", "resize_slider_body"):
        settings.property_unset(prop)
    settings.resize_sizes.clear()
    return settings


def add_group(obj, name, members):
    """Give mesh ``obj`` a vertex group ``name`` holding the vertices ``members`` (a mask) at weight 1."""
    obj.vertex_groups.new(name=name).add(np.flatnonzero(members).tolist(), 1.0, 'REPLACE')


# -----------------------------------------------------------------------------
# Body shapes from shape keys

def test_rest_shape_mix():
    co = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
    obj = resize.mesh_object("Keys", co, [(0, 1, 2)])
    obj.shape_key_add(name="Basis", from_mix=False)
    first = obj.shape_key_add(name="First", from_mix=False)
    first.data.foreach_set("co", (co + (0.0, 0.0, 1.0)).astype(np.float32).ravel())
    second = obj.shape_key_add(name="Second", from_mix=False)
    second.data.foreach_set("co", (co + (0.0, 0.0, 1.0) + (1.0, 0.0, 0.0)).astype(np.float32).ravel())
    second.relative_key = first
    muted = obj.shape_key_add(name="Muted", from_mix=False)
    muted.data.foreach_set("co", (co + (0.0, 5.0, 0.0)).astype(np.float32).ravel())
    muted.mute = True
    muted.value = 1.0
    group = obj.vertex_groups.new(name="Half")
    group.add([0, 1, 2], 0.5, 'REPLACE')
    second.vertex_group = "Half"
    first.value = 0.5
    second.value = 1.0

    mixed = resizing.rest_shape(obj)
    expected = co + (0.0, 0.0, 0.5) + (0.5, 0.0, 0.0)
    check(np.allclose(mixed, expected), "mix: values, relative keys and a key's vertex group count like Blender's")
    obj.data.update()
    bpy.context.view_layer.update()
    shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    check(np.allclose([v.co[:] for v in shown.vertices], expected, atol=1e-6), "mix: matches what Blender shows")
    obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    check(np.allclose(resizing.rest_shape(obj, {"Muted": 1.0, "First": 0.0}), co + (0.5, 5.0, 0.0)),
          "mix: given values override, even for muted keys")
    check([block.name for block in resizing.contributing_keys(obj)] == ["First", "Second"],
          "contributing keys: not the basis, not muted ones")
    bpy.data.objects.remove(obj)


def test_rest_shape_missing_group():
    # Blender applies a key fully when its vertex group doesn't exist or the mesh has no weights at all,
    # but not at all when the mesh has weights and none in the group.
    co = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
    obj = resize.mesh_object("Unweighted", co, [(0, 1, 2)])
    obj.shape_key_add(name="Basis", from_mix=False)
    key = obj.shape_key_add(name="Key", from_mix=False)
    key.data.foreach_set("co", (co + (0.0, 0.0, 1.0)).astype(np.float32).ravel())
    key.value = 1.0

    def shown():
        obj.data.update()
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        result = np.array([v.co[:] for v in evaluated.to_mesh().vertices])
        evaluated.to_mesh_clear()
        return result

    key.vertex_group = "Renamed"
    check(np.allclose(resizing.rest_shape(obj), co + (0.0, 0.0, 1.0)) and np.allclose(shown(), co + (0.0, 0.0, 1.0)),
          "missing group: the key counts fully, like Blender's")
    obj.vertex_groups.new(name="Renamed")
    check(np.allclose(resizing.rest_shape(obj), co + (0.0, 0.0, 1.0)) and np.allclose(shown(), co + (0.0, 0.0, 1.0)),
          "a mesh without weights: the key counts fully, like Blender's")
    obj.vertex_groups.new(name="Other").add([0], 1.0, 'REPLACE')
    check(np.allclose(resizing.rest_shape(obj), co) and np.allclose(shown(), co),
          "an empty group of a weighted mesh: the key counts for nothing, like Blender's")
    bpy.data.objects.remove(obj)


def test_body_shapes():
    body, _garments = resize.build()
    large, small, quads = resize.body_shapes()
    shapes = resizing.body_shapes(body, "", None, "Small")
    check(np.allclose(shapes.source, large, atol=1e-6) and np.allclose(shapes.target, small, atol=1e-6),
          "shapes: From the basis, To the key")
    check(len(shapes.tris) == 2 * len(quads) and shapes.how == 'VERTICES', "shapes: the body's triangles")
    body.data.shape_keys.key_blocks["Small"].value = 1.0
    shapes = resizing.body_shapes(body, "", None, "Small")
    check(np.allclose(shapes.source, large, atol=1e-6), "shapes: a key picked for To is off in From, whatever it shows")
    shapes = resizing.body_shapes(body, "Small", None, "Basis")
    check(np.allclose(shapes.source, small, atol=1e-6) and np.allclose(shapes.target, large, atol=1e-6),
          "shapes: the other way round, the basis naming no key")
    body.data.shape_keys.key_blocks["Small"].value = 0.0

    body.location = (0.0, 0.0, 1.0)
    bpy.context.view_layer.update()
    shapes = resizing.body_shapes(body, "", None, "Small")
    check(np.allclose(shapes.source, large + (0.0, 0.0, 1.0), atol=1e-6), "shapes: in world space")
    copy = resize.mesh_object("Small Body", small, quads)
    copy.location = (1.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    shapes = resizing.body_shapes(body, "", copy, "")
    check(np.allclose(shapes.target, small + (0.0, 0.0, 1.0), atol=1e-6),
          "shapes: another object's shape, placed like the body wherever it stands")

    tri = resize.mesh_object("Tri", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
    messages = {
        "same": resizing.check_shapes(body, "", None, "Basis"),
        "missing": resizing.check_shapes(body, "Nope", None, "Small"),
        "keyless": resizing.check_shapes(copy, "", None, ""),
        "no uv": resizing.check_shapes(body, "", tri, "", 'UV'),
        "other vertices": resizing.check_shapes(body, "", tri, "", 'VERTICES'),
        "none": resizing.check_shapes(None, "", None, ""),
    }
    check(messages["same"] == "From and To are the same shape", "check: the same shape twice")
    check(messages["missing"] == "'Body' has no shape key 'Nope'", "check: a missing key")
    check("no shape keys" in messages["keyless"], "check: a body without keys needs a To body")
    check(messages["no uv"] == "'Tri' has no UV map to match it to 'Body' by",
          "check: matched by UV map, a different To body needs one")
    check(messages["other vertices"] == "'Body' and 'Tri' have different vertices: match them by UV map or shape",
          "check: matched by vertices, a different To body needs the same ones")
    check(resizing.check_shapes(body, "", tri, "") is None and resizing.check_shapes(body, "", tri, "", 'SHAPE') is None,
          "check: Auto and Shape take any To body")
    check(messages["none"] == "Pick the From Body", "check: no body")
    check(resizing.check_shapes(body, "", copy, "") is None and resizing.matching(body, copy) == 'VERTICES',
          "check: two objects with the same vertices work, vertex by vertex")
    check(resizing.matching(body, None, 'SHAPE') == 'VERTICES' and resizing.matching(body, body, 'UV') == 'VERTICES',
          "check: one body's own shapes are always matched vertex by vertex")


def test_matched_bodies():
    body, garments = resize.build()
    coarse = resize.coarse_body()
    coarse_large = resize.positions(coarse)
    shapes = resizing.body_shapes(coarse, "", body, "Small")
    check(resizing.check_shapes(coarse, "", body, "Small") is None and resizing.matching(coarse, body) == 'AUTO'
          and shapes.how == 'UV', "matched: a different body sharing the UV layout is matched by the UV maps")
    source, target, tris = shapes.source, shapes.target, shapes.tris
    expected = resize.shrink(coarse_large)
    error = np.linalg.norm(target - expected, axis=1)
    check(len(source) == len(coarse_large) and np.allclose(source, coarse_large) and len(tris) == 2 * 46 * 36,
          "matched: From on the From body's own vertices, all found")
    # Up to a couple of mm off in the sharp crease at the breasts' base, where the To body's flat
    # triangles cut the curve.
    check(np.median(error) < 0.0001 and error.max() < 0.003,
          "matched: To lands where the To body's key puts the same spot (median {:.3f}, at most {:.2f} mm off)".format(
              np.median(error) * 1000, error.max() * 1000))

    # Resizing with the matched bodies comes out like with the To body's own key.
    direct = resizing.body_shapes(body, "", None, "Small").change()
    matched = shapes.change()
    suit = resize.positions(garments["Suit"])
    diff = np.linalg.norm(matched.apply(suit) - direct.apply(suit), axis=1)
    check(np.median(diff) < 0.0002 and diff.max() < 0.001,
          "matched: the suit resizes the same as with one body's key (median {:.2f}, at most {:.2f} mm apart)".format(
              np.median(diff) * 1000, diff.max() * 1000))

    # UV islands sharing texture space (hands and body can): the one landing close wins.
    large, small, quads = resize.body_shapes()
    far = (1.0, 0.0, 0.0)
    twin = resize.body_object("Twin", np.concatenate([large + far, large]), np.concatenate([small + far, small]),
                              np.concatenate([quads, quads + len(large)]), np.tile(resize.body_uvs(large), (2, 1)))
    twin_target = resizing.body_shapes(coarse, "", twin, "Small", 'UV').target
    check(np.allclose(twin_target, target), "matched: overlapping UV islands, the close one is picked")

    # A part the To body lacks (hands, say) with UVs overlapping its chest's, 30 cm away from it: landing
    # on the chest, it's left out.
    c_large, c_small, c_quads = resize.body_shapes(resize.COARSE_XS, resize.COARSE_ZS)
    stray, stray_quads = resize.grid(np.linspace(-0.05, 0.05, 11), np.linspace(-0.13, -0.10, 4), resize.body_front)
    stray = stray + (0.0, -0.3, 0.0)
    extra = resize.body_object("Coarse And Stray", np.concatenate([c_large, stray]), np.concatenate([c_small, stray]),
                               np.concatenate([c_quads, stray_quads + len(c_large)]),
                               np.concatenate([resize.body_uvs(c_large), resize.body_uvs(stray)]))
    extra_shapes = resizing.body_shapes(extra, "", body, "Small")
    check(len(extra_shapes.source) == len(c_large) and np.allclose(extra_shapes.source, source)
          and np.allclose(extra_shapes.target, target) and len(extra_shapes.tris) == len(tris),
          "matched: a part the To body lacks is left out")

    quarter = resize.body_shapes(resize.XS[:35], resize.ZS[:27])
    mirrored = resize.body_object("Mirrored", large, small, quads, resize.body_uvs(large) * (-1.0, 1.0) + (1.0, 0.0))
    for label, other in (
            ("a mirrored UV map", mirrored),
            ("a quarter of the body", resize.body_object("Quarter", *quarter, resize.body_uvs(quarter[0]))),
    ):
        try:
            resizing.body_shapes(coarse, "", other, "Small", 'UV')
            check(False, "matched: refused with " + label)
        except resizing.ResizeError as error:
            check("UV" in str(error), "matched: refused with {:s} ({:s})".format(label, str(error)))
    check(resizing.body_shapes(coarse, "", mirrored, "Small").how == 'SHAPE',
          "matched: Auto matches bodies whose UV maps don't match by shape")
    # A UV map a whole square away is the same layout (Bibo+ keeps its legs a square below Neolithe's), and so is
    # one spanning two squares, where the triangles crossing between them reach over the side.
    for label, from_shift, to_shift in (("a square below", None, (0.0, -1.0)),
                                        ("across two squares", (0.5, 0.0), (-0.5, 0.0))):
        moved = resize.body_object("Moved", large, small, quads, resize.body_uvs(large) + to_shift)
        start = coarse if from_shift is None else resize.coarse_body(
            "Shifted", uv=lambda co, shift=from_shift: resize.body_uvs(co) + shift)
        moved_shapes = resizing.body_shapes(start, "", moved, "Small", 'UV')
        check(len(moved_shapes.source) == len(source) and np.abs(moved_shapes.target - target).max() < 1e-6,
              "matched: a UV map {:s} lands the same ({:.2e} m off)".format(
                  label, np.abs(moved_shapes.target - target).max() if len(moved_shapes.target) == len(target) else -1))
        bpy.data.objects.remove(moved)
        if start != coarse:
            bpy.data.objects.remove(start)

    # A triangle without area in the UV map (Neolithe's neck opening is a ring of them, two corners sharing a UV)
    # is a line in it: a spot on it lies on the side closest to the vertex, not in the triangle's middle.
    line = np.array([[0.5, 0.5], [0.5, 0.5], [0.6, 0.5]])
    corners = np.array([[0.0, 0.0, 0.0], [0.0, 0.03, 0.0], [0.1, 0.0, 0.0]])
    triangle, weights = resizing.match_by_uv(np.array([[0.55, 0.5]]), np.array([[0.05, 0.014, 0.0]]),
                                             np.array([[0, 1, 2]]), line[None], corners)
    check(triangle[0] == 0 and np.allclose(weights[0], (0.0, 0.5, 0.5)),
          "matched: a spot on a triangle without area in the UV map lies on its closest side ({!s})".format(
              np.round(weights[0], 3).tolist()))

    # An island of the UV map the To body lacks altogether (a gen3 body's extra detail in texture space no other
    # layout uses) doesn't count against the share matched, up to a third of the body.
    c_uv = resize.body_uvs(c_large) * 0.7
    for label, rows, accepted in (("a fifth", np.linspace(-0.13, -0.05, 21), True),
                                  ("half", np.linspace(-0.13, 0.12, 60), False)):
        island, island_quads = resize.grid(np.linspace(-0.05, 0.05, 21), rows, resize.body_front)
        island = island + (0.0, -0.3, 0.0)
        island_uv = 0.8 + 0.15 * resize.body_uvs(island)
        own = resize.body_object("Own Island", np.concatenate([c_large, island]), np.concatenate([c_small, island]),
                                 np.concatenate([c_quads, island_quads + len(c_large)]),
                                 np.concatenate([c_uv, island_uv]))
        lacking = resize.body_object("Lacking", large, small, quads, resize.body_uvs(large) * 0.7)
        share = len(island) / (len(island) + len(c_large))
        try:
            island_shapes = resizing.body_shapes(own, "", lacking, "Small", 'UV')
            check(accepted and len(island_shapes.source) == len(c_large) and np.allclose(island_shapes.source, source),
                  "matched: an island the To body lacks, {:s} of the body ({:.0f}%), is left out".format(label, 100 * share))
        except resizing.ResizeError as error:
            check(not accepted, "matched: an island the To body lacks, {:s} of the body ({:.0f}%), is refused ({:s})".format(
                label, 100 * share, str(error)))
        bpy.data.objects.remove(own)
        bpy.data.objects.remove(lacking)

    # The same vertices joined the same way are a copy, matched vertex by vertex whatever their UVs.
    copy = resize.coarse_body("Copy", uv=lambda co: np.zeros((len(co), 2)))
    check(resizing.matching(coarse, copy) == 'VERTICES' and resizing.body_shapes(coarse, "", copy, "Small").how == 'VERTICES',
          "matched: a copy of the From body isn't matched by UV")


def surface_distances(points, co, tris):
    """Unsigned distance of points to the surface (``co``, triangles ``tris``)."""
    find = BVHTree.FromPolygons(np.asarray(co).tolist(), np.asarray(tris).tolist(), all_triangles=True).find_nearest
    return np.array([find(point)[3] for point in np.asarray(points).tolist()])


def test_shape_matched_bodies():
    body, garments = resize.build()
    large, small, quads = resize.body_shapes()
    # Another body without a UV map (another game's), lying on the body.
    plain = resize.coarse_body("Plain Body", uv=None)
    plain_large = resize.positions(plain)
    check(resizing.check_shapes(plain, "", body, "Small") is None, "shape: Auto takes a body without a UV map")
    shapes = resizing.body_shapes(plain, "", body, "Small")
    match = shapes.match
    check(shapes.how == 'SHAPE' and len(shapes.source) == len(plain_large) and np.allclose(shapes.source, plain_large)
          and len(shapes.tris) == 2 * 46 * 36, "shape: Auto matches it by shape, on all of the From body's vertices")
    check(match.known.all() and match.matched.all() and match.matched_share > 0.999 and match.folded == 0.0,
          "shape: all of it found on the To body ({:.1f}% matched, {:.1f}% folded)".format(
              100 * match.matched_share, 100 * match.folded))
    on = surface_distances(shapes.target, small, resize.triangles(body))
    check(on.max() < 1e-5, "shape: the matched shape lies on the To shape ({:.4f} mm off at most)".format(1000 * on.max()))
    # Closest spots aren't where the key takes each spot: the matched shape slides along the body, a
    # little where the breasts shrink a lot.
    error = np.linalg.norm(shapes.target - resize.shrink(plain_large), axis=1)
    fronts = [np.argmin(np.linalg.norm(plain_large[:, [0, 2]] - (cx, cz), axis=1)) for cx, _cy, cz in resize.CENTERS]
    check(np.median(error) < 0.0005 and error[fronts].max() < 0.001,
          "shape: mostly where the To body's key puts the same spot, the breasts' fronts too (median {:.2f}, "
          "fronts {:.2f} mm off; {:.0f} mm at most)".format(
              1000 * np.median(error), 1000 * error[fronts].max(), 1000 * error.max()))
    check(abs(match.apart) < 1e-4 and 0.03 < match.spread < 0.04,
          "shape: the bodies differ only at the breasts (by {:.0f} mm, typically {:.2f})".format(
              1000 * match.spread, 1000 * match.apart))

    # The suit resized with it keeps its distance to the body, as with the key.
    suit = garments["Suit"]
    before = resize.positions(suit)
    after = shapes.change(bridge=resizing.BRIDGE_RADIUS).apply(before, edges=resize.edges(suit))
    h0 = signed_distance(before, large, quads)
    h1 = signed_distance(after, small, quads)
    dh = np.abs(h1 - h0)
    check(np.median(dh) < 0.001 and np.percentile(dh, 99) < 0.003,
          "shape: the suit stays about as far from the body (median {:.2f}, 99% within {:.2f} mm)".format(
              np.median(dh) * 1000, np.percentile(dh, 99) * 1000))
    check(resize.flipped(before, after, resize.triangles(suit)) == 0 and float(h1.min()) > 0.0,
          "shape: no face of the suit turned over, nothing sank in ({:.2f} mm closest)".format(h1.min() * 1000))


def test_shape_refused():
    body, _garments = resize.build()
    large, small, quads = resize.body_shapes()
    plain = resize.coarse_body("Plain Body", uv=None)
    # Matched by shape, the bodies must lie on each other; by UV map they can stand anywhere.
    body.location = (0.0, -0.3, 0.0)
    bpy.context.view_layer.update()
    try:
        resizing.body_shapes(plain, "", body, "Small")
        check(False, "shape: refused bodies standing apart")
    except resizing.ResizeError as error:
        check(str(error) == "'Plain Body' and 'Body' don't lie on each other (typically 30 cm apart): line them up first",
              "shape: refused bodies standing apart ({:s})".format(str(error)))
    check(resizing.body_shapes(resize.coarse_body(), "", body, "Small").how == 'UV',
          "UV map: the To body can stand anywhere")
    body.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    quarter = resize.body_shapes(resize.XS[:35], resize.ZS[:27])
    try:
        resizing.body_shapes(plain, "", resize.body_object("Quarter", *quarter, None), "Small")
        check(False, "shape: refused a To body that's a quarter of it")
    except resizing.ResizeError as error:
        check(str(error).startswith("Only 26% of 'Plain Body' lies over 'Quarter'"),
              "shape: refused a To body that's a quarter of it ({:s})".format(str(error)))


def test_shape_skipped_parts():
    body, _garments = resize.build()
    plain = resize.coarse_body("Plain Body", uv=None)
    co = resize.positions(plain)
    # A hand resting on the side of the chest, where the body doesn't change. Thighs make the groups tell
    # the limbs.
    def groups(obj, points):
        hand = points[:, 0] < -0.152
        thigh = (points[:, 2] < -0.13) & (np.abs(points[:, 0]) > 0.02) & (np.abs(points[:, 0]) < 0.1)
        add_group(obj, "Spine", ~hand)
        add_group(obj, "LeftHand", hand)
        add_group(obj, "LeftThigh", thigh & (points[:, 0] < 0.0))
        add_group(obj, "RightThigh", thigh & (points[:, 0] > 0.0))
        add_group(obj, "Yiggle", np.ones(len(points), dtype=bool))  # a devkit's mask, telling no part
        return hand
    hand = groups(plain, co)
    labels = resizing.part_labels(plain)
    check(labels is not None and np.all(labels[hand] == lineup.PART_INDEX["hand_l"])
          and np.all(labels[~hand] != lineup.PART_INDEX["hand_l"]), "skipped: parts from the groups named after them")
    match = resizing.body_shapes(plain, "", body, "Small").match
    check(np.array_equal(match.skipped, hand) and not match.known[hand].any() and not match.matched[hand].any(),
          "skipped: a hand isn't matched by shape")
    # Where the body doesn't change, it stays on it, sliding along with the parts around it.
    off = surface_distances(match.target[hand], resize.body_shapes()[1], resize.triangles(body))
    slide = np.linalg.norm(match.target[hand] - co[hand], axis=1)
    check(off.max() < 1e-5 and slide.max() < 0.001, "skipped: it follows the parts around it, on the body "
          "({:.4f} mm off it, {:.2f} mm along it)".format(1000 * off.max(), 1000 * slide.max()))
    # Without groups of its own, the To body's tell: what lies on its hand.
    bare = resize.coarse_body("Bare Body", uv=None)
    check(resizing.part_labels(bare) is None, "skipped: a body without groups tells no parts")
    groups(body, resize.positions(body))
    match = resizing.body_shapes(bare, "", body, "Small").match
    check(np.array_equal(match.skipped, hand), "skipped: without groups, what lies on the To body's hand")


# -----------------------------------------------------------------------------
# The engine

def test_tight_clothing_keeps_its_distance():
    shape_change, large, small, quads = change()
    resize.build()
    suit = bpy.data.objects["Suit"]
    before = resize.positions(suit)
    after = shape_change.apply(before)
    h0 = signed_distance(before, large, quads)
    h1 = signed_distance(after, small, quads)
    dh = np.abs(h1 - h0)
    moved = np.linalg.norm(after - before, axis=1)
    check(moved.max() > 0.03, "suit: the breasts' fronts moved back ({:.0f} mm)".format(moved.max() * 1000))
    check(np.median(dh) < 0.001 and np.percentile(dh, 99) < 0.003,
          "suit: stays about as far from the body (median {:.2f}, 99% within {:.2f} mm)".format(
              np.median(dh) * 1000, np.percentile(dh, 99) * 1000))
    check(resize.flipped(before, after, resize.triangles(suit)) == 0, "suit: no face turned over")
    check(float(h1.min()) > -0.001, "suit: nothing sinks into the body ({:.2f} mm closest)".format(h1.min() * 1000))


def test_bridge_stays_whole():
    shape_change, large, small, quads = change()
    resize.build()
    bridge = bpy.data.objects["Bridge"]
    before = resize.positions(bridge)
    after = shape_change.apply(before)
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    nearest = nearest_point_transfer(before, large, small, tris)
    edge_list = resize.edges(bridge)
    ours, theirs = resize.stretch(before, after, edge_list), resize.stretch(before, nearest, edge_list)
    check(theirs > 1.5 * ours, "bridge: stretched {:.1f}x at most, following each closest point {:.1f}x".format(ours, theirs))
    check(resize.flipped(before, after, resize.triangles(bridge)) == 0, "bridge: no face turned over")
    check(float(signed_distance(after, small, quads).min()) > 0.0, "bridge: stays in front of the body")


def test_layers_and_seams():
    shape_change, _large, _small, _quads = change()
    resize.build()
    parts = [bpy.data.objects["Strap A"], bpy.data.objects["Strap B"]]
    before = np.concatenate([resize.positions(obj) for obj in parts])
    after = shape_change.apply(before)
    count_a = len(parts[0].data.vertices)
    half_a, half_b = count_a // 2, len(parts[1].data.vertices) // 2
    inner = np.concatenate([after[:half_a], after[count_a:count_a + half_b]])
    outer = np.concatenate([after[half_a:count_a], after[count_a + half_b:]])
    thickness = np.linalg.norm(outer - inner, axis=1)
    check(abs(np.median(thickness) - 0.004) < 0.0002 and np.percentile(thickness, 90) < 0.0047
          and 0.0027 < thickness.min() and thickness.max() < 0.0065,
          "strap: its layers stay 4 mm apart (median {:.2f}; {:.2f} to {:.2f} mm at its corners over the breast's base)".format(
              np.median(thickness) * 1000, thickness.min() * 1000, thickness.max() * 1000))
    # Strap A's last column of vertices lies on Strap B's first, in both layers.
    rows = len(resize.STRAP_ZS)
    seam_a = np.concatenate([layer * half_a + (len(resize.STRAP_XS[0]) - 1) * rows + np.arange(rows) for layer in (0, 1)])
    seam_b = count_a + np.concatenate([layer * half_b + np.arange(rows) for layer in (0, 1)])
    same = np.array_equal(before[seam_a], before[seam_b])
    gap = np.abs(after[seam_a] - after[seam_b]).max()
    check(same and gap == 0.0, "strap: the seam between its two objects stays closed")


def test_rigid_parts():
    shape_change, _large, _small, _quads = change()
    resize.build()
    pendant = bpy.data.objects["Pendant"]
    before = resize.positions(pendant)
    edge_list = resize.edges(pendant)
    free = shape_change.apply(before)
    after = shape_change.apply(before, rigid=np.zeros(len(before), dtype=np.int64))
    check(resize.stretch(before, free, edge_list) > 1.1, "pendant: the space around it changes shape ({:.2f}x)".format(
        resize.stretch(before, free, edge_list)))
    check(resize.stretch(before, after, edge_list) < 1.0 + 1e-9, "pendant: rigid, it keeps its shape")
    check(np.allclose(after.mean(axis=0), free.mean(axis=0)), "pendant: and goes where the space around it goes")

    # A piece lying on the body (a ring, a chain link) grows and shrinks with it, keeping its shape.
    _large, small, quads = resize.body_shapes()
    plate, plate_quads = resize.offset_sheet(np.linspace(-0.085, -0.055, 7), np.linspace(-0.015, 0.015, 7), 0.002)
    plate_edges = np.concatenate([plate_quads[:, [0, 1]], plate_quads[:, [1, 2]], plate_quads[:, [2, 3]],
                                  plate_quads[:, [3, 0]]])
    stiff = shape_change.apply(plate, rigid=np.zeros(len(plate), dtype=np.int64))
    l0 = np.linalg.norm(plate[plate_edges[:, 0]] - plate[plate_edges[:, 1]], axis=1)
    l1 = np.linalg.norm(stiff[plate_edges[:, 0]] - stiff[plate_edges[:, 1]], axis=1)
    ratio = l1 / l0
    unscaled = shape_change.apply(plate)
    resizing.keep_rigid(plate, unscaled, np.zeros(len(plate), dtype=np.int64))
    off =np.abs(signed_distance(stiff, small, quads))
    off_unscaled = np.abs(signed_distance(unscaled, small, quads))
    check(ratio.max() - ratio.min() < 1e-6 and ratio.mean() < 0.9,
          "plate on the breast: rigid, it shrinks with it as one piece ({:.2f}x)".format(ratio.mean()))
    check(np.median(off) < 0.75 * np.median(off_unscaled),
          "plate on the breast: and stays closer to it than without shrinking ({:.1f} mm, {:.1f} mm)".format(
              np.median(off) * 1000, np.median(off_unscaled) * 1000))

    # Two small plates touching on the breast (a piercing's links): they turn and shrink alike, so they stay together.
    first = resize.offset_sheet(np.linspace(-0.09, -0.08, 3), np.linspace(-0.005, 0.005, 3), 0.002)[0]
    second = resize.offset_sheet(np.linspace(-0.0798, -0.0698, 3), np.linspace(-0.005, 0.005, 3), 0.002)[0]
    links = np.concatenate([first, second])
    labels = np.repeat([0, 1], len(first))
    moved = shape_change.apply(links, rigid=labels)

    def fit(a, b):
        ca, cb = a - a.mean(axis=0), b - b.mean(axis=0)
        u, _s, vt = np.linalg.svd(ca.T @ cb)
        return vt.T @ u.T, np.sqrt((cb ** 2).sum() / (ca ** 2).sum())
    (turn_a, scale_a), (turn_b, scale_b) = fit(first, moved[:9]), fit(second, moved[9:])
    check(np.abs(turn_a - turn_b).max() < 1e-9 and abs(scale_a - scale_b) < 1e-9 and scale_a < 0.99,
          "touching plates on the breast: they turn and shrink alike (x{:.3f}, x{:.3f})".format(scale_a, scale_b))

    co = np.concatenate([before, before + (0.1, 0.0, 0.0), before + (0.0, 0.0, 0.2)])
    edge_list = np.concatenate([edge_list, edge_list + 8, edge_list + 16])
    parts, count = resizing.loose_parts(co, edge_list)
    check(count == 3 and len(set(parts[:8])) == 1, "loose parts: one per cube")
    co[16:] = co[:8]
    parts, count = resizing.loose_parts(co, edge_list)
    check(count == 2 and parts[0] == parts[16], "loose parts: parts at the same spot are one (split seams)")
    sizes = resizing.part_sizes(co, parts, count)
    check(np.allclose(sizes, 0.02 * np.sqrt(3.0)), "loose parts: sized by their bounding box")


def test_hanging_strap():
    # A bar between the two breasts, held where its ends lie on them and 4 cm off the chest between them, its
    # vertices spread unevenly (10 mm apart on the left, 2.5 mm on the right), quads without diagonals.
    shape_change, large, small, quads = change()
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    xs = np.concatenate([np.linspace(-0.05, 0.0, 6)[:-1], np.linspace(0.0, 0.05, 21)])
    bar, bar_quads = resize.grid(xs, np.array([-0.032, -0.028]), lambda x, z: np.full(np.shape(x), -0.131))
    edge_list = np.concatenate([bar_quads[:, [0, 1]], bar_quads[:, [1, 2]], bar_quads[:, [2, 3]], bar_quads[:, [3, 0]]])
    distance = resizing._distances(bar, large, tris.tolist())
    check(distance.min() < resizing.HANG_NEAR and distance.max() > resizing.HANG_FAR,
          "hanging bar: its ends lie on the breasts ({:.1f} mm), its middle off the chest ({:.0f} mm)".format(
              distance.min() * 1000, distance.max() * 1000))

    # Its points lying on the breasts hold it (they turn with the breasts' surface): the innermost columns with any.
    on = distance.reshape(len(xs), 2).min(axis=1) <= resizing.HANG_NEAR
    left, right = np.flatnonzero(on & (xs < 0.0)).max(), np.flatnonzero(on & (xs > 0.0)).min()

    def bend(moved):
        """How far the middle of the bar's columns between its holds lies off the line between them."""
        middle = moved.reshape(len(xs), 2, 3).mean(axis=1)
        along = (middle[right] - middle[left]) / np.linalg.norm(middle[right] - middle[left])
        off = middle[left:right + 1] - middle[left]
        return np.linalg.norm(off - np.outer(off @ along, along), axis=1).max()

    alone = shape_change.apply(bar)
    hung = shape_change.apply(bar, edges=edge_list)
    check(bend(alone) > 0.01, "hanging bar: moved with the body under it, it bends ({:.1f} mm)".format(bend(alone) * 1000))
    check(bend(hung) < 0.001, "hanging bar: held at both ends, it stays straight ({:.2f} mm)".format(bend(hung) * 1000))
    check(np.abs(hung[:2] - alone[:2]).max() < 0.001 and np.abs(hung[-2:] - alone[-2:]).max() < 0.001,
          "hanging bar: its ends still go with the breasts")
    check(float(signed_distance(hung, small, quads).min()) > 0.0, "hanging bar: stays in front of the body")
    check(resize.flipped(bar, hung, np.concatenate([bar_quads[:, [0, 1, 2]], bar_quads[:, [0, 2, 3]]])) == 0,
          "hanging bar: no face turned over")

    # Held at one end only (a strap hanging down from a cup), nothing holds it straight: it moves as before.
    half = xs <= 0.0
    keep = np.repeat(half, 2)
    index = np.full(len(bar), -1)
    index[keep] = np.arange(keep.sum())
    half_edges = index[edge_list[(keep[edge_list]).all(axis=1)]]
    check(resizing._hanging(bar[keep], half_edges, distance[keep], np.zeros(keep.sum(), dtype=bool)) is None,
          "hanging bar: held at one end only, it doesn't hang between holds")
    found = resizing._hanging(bar, edge_list, distance, np.zeros(len(bar), dtype=bool))
    check(found is not None and found[1].sum() >= 2 and (~found[1]).sum() == (distance > resizing.HANG_NEAR).sum(),
          "hanging bar: the whole stretch off the body hangs, from the points on the breasts")
    # A sheet 3 cm tall standing off the cleavage, held by both breasts (a top's front), isn't a strap: it moves as before.
    sheet, sheet_quads = resize.grid(xs, np.linspace(-0.045, -0.015, 7), lambda x, z: np.full(np.shape(x), -0.131))
    sheet_edges = np.concatenate([sheet_quads[:, [0, 1]], sheet_quads[:, [1, 2]], sheet_quads[:, [2, 3]],
                                  sheet_quads[:, [3, 0]]])
    sheet_distance = resizing._distances(sheet, large, tris.tolist())
    check(resizing._hanging(sheet, sheet_edges, sheet_distance, np.zeros(len(sheet), dtype=bool)) is None,
          "hanging bar: a sheet 3 cm tall in its place doesn't hang (only straps do)")
    # Held by rigid parts at its ends instead (rings), it hangs from them.
    held = distance > 0.0
    held[np.abs(bar[:, 0]) < 0.045] = False
    found = resizing._hanging(bar, edge_list, np.full(len(bar), 0.04), held)
    check(found is not None, "hanging bar: rigid parts at its ends hold it too")
    # A stretch that comes to lie near the body at the target size is no strap in the air there: it moves as before,
    # one that still stands off it moves with its holds, and one in between partly.
    found = resizing._hanging(bar, edge_list, distance, np.zeros(len(bar), dtype=bool))
    low, far = resizing.HANG_LOW, resizing.HANG_FAR
    near, between, off = (resizing._hang(bar, alone, found, lambda points, at=at: np.full(len(points), at))
                          for at in (low - 0.001, 0.5 * (low + far), far + 0.001))
    check(np.abs(near - alone).max() < 1e-9 and bend(off) < 0.001 and bend(off) < bend(between) < bend(alone),
          "hanging bar: lying near the body at the target size it moves as before ({:.1f} mm bent), half way there "
          "partly ({:.1f} mm)".format(bend(near) * 1000, bend(between) * 1000))
    check(resizing._hanging(bar, edge_list, np.minimum(distance, low), np.zeros(len(bar), dtype=bool)) is None,
          "hanging bar: reaching no farther off the body than HANG_LOW, it doesn't hang")


def test_skin_follows_body():
    shape_change, large, small, quads = change()
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    resize.build()
    suit = bpy.data.objects["Suit"]
    before = resize.positions(suit)
    # Skin: every third vertex of the body (a mod's copy of the body's skin) and the centres of its triangles.
    skin = np.concatenate([large[::3], large[tris].mean(axis=1)])
    expected = np.concatenate([small[::3], small[tris].mean(axis=1)])
    check(resizing.is_skin(skin, large, tris) and not resizing.is_skin(before, large, tris),
          "skin: the body's own vertices are skin, a suit 3 mm off it isn't")
    points = np.concatenate([before, skin])
    bound = np.concatenate([np.zeros(len(before), dtype=bool), np.ones(len(skin), dtype=bool)])
    edge_list = resize.edges(suit)
    after = shape_change.apply(points, edges=edge_list, bound=bound)
    gap = np.abs(after[len(before):] - expected).max()
    check(gap < 1e-6, "skin: lands on the small shape ({:.2e} m off)".format(gap))
    alone = shape_change.apply(before, edges=edge_list)
    off = np.abs(signed_distance(after[:len(before)], small, quads) - 0.003)
    off_alone = np.abs(signed_distance(alone, small, quads) - 0.003)
    check(np.percentile(off, 95) <= np.percentile(off_alone, 95) + 1e-4,
          "skin: the suit over it keeps its 3 mm from the body as well as without it ({:.2f}, {:.2f} mm, 95th percentile)".format(
              np.percentile(off, 95) * 1000, np.percentile(off_alone, 95) * 1000))
    loose = shape_change.apply(skin, edges=np.zeros((0, 2), dtype=np.int64))
    check(np.abs(loose - expected).max() > 0.001, "skin: moved like clothing, it would miss the body ({:.1f} mm)".format(
        np.abs(loose - expected).max() * 1000))

    # Through the API, a skin mesh is told apart from the clothing.
    body, garments = resize.devkit_body()
    skin_obj = resize.mesh_object("Skin", resizing.rest_shape(body)[::2], [])
    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_use_sizes = True
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=1)
    sizes = api.picked_sizes()
    runs, _notes = api.resize_meshes([garments["Suit"], skin_obj], sizes, api.Job(settings), ["Medium"])
    check(runs[0].skin == [skin_obj], "api: the skin mesh listed ({!s})".format(runs[0].skin))
    medium_body = resizing.rest_shape(body, sizing.size_values(body, sizes[0].values))
    check(np.abs(resize.positions(skin_obj, "Medium") - medium_body[::2]).max() < 1e-6,
          "api: its key is the body's shape at the size")
    bpy.data.objects.remove(skin_obj)


def test_bind_keeps_offsets():
    # Points around the body, off it every which way (in the crease under the breasts too): bound to a body that
    # doesn't change, or only turns and moves, they keep their place on it exactly. Keeping only the distance along
    # the normal moved those whose offset doesn't run along it.
    large, _small, quads = resize.body_shapes()
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    low, high = large.min(axis=0), large.max(axis=0)
    inner = np.all((large[:, [0, 2]] > low[[0, 2]] + 0.2 * (high - low)[[0, 2]])
                   & (large[:, [0, 2]] < high[[0, 2]] - 0.2 * (high - low)[[0, 2]]), axis=1)
    rng = np.random.default_rng(3)
    ways = rng.normal(size=(int(inner.sum()), 3))
    points = large[inner] + 0.003 * ways / np.linalg.norm(ways, axis=1, keepdims=True) * rng.random((len(ways), 1))
    shift = np.array((1e-6, 0.0, 0.0))
    still = resizing.ShapeChange(large, large + shift, tris).bind(points)
    gap = np.abs(still - (points + shift)).max()
    check(gap < 1e-7, "bind: the body unchanged, points off it every way stay put ({:.1e} m off)".format(gap))
    angle = 0.3
    turn = np.array(((np.cos(angle), 0.0, np.sin(angle)), (0.0, 1.0, 0.0), (-np.sin(angle), 0.0, np.cos(angle))))
    moved = resizing.ShapeChange(large, large @ turn.T + (0.01, 0.02, 0.0), tris).bind(points)
    gap = np.abs(moved - (points @ turn.T + (0.01, 0.02, 0.0))).max()
    check(gap < 1e-7, "bind: the body turned, they turn with it ({:.1e} m off)".format(gap))


def test_bind_across_split_seam():
    # A seam's two copies of a vertex lie together on one shape and a hair apart on the other (the YAB Mannequin's
    # Cupcake key parts its crotch seam by 20 micrometres, and joins another pair): the body welds into other vertices
    # there. Points bound to it still keep their place, rather than going to the vertices numbered like theirs.
    large, _small, quads = resize.body_shapes()
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    middle = large.mean(axis=0)
    for source_gap, target_gap in ((4e-6, 2e-5), (2e-5, 4e-6)):
        vertex = int(np.argmin(np.linalg.norm(large - middle, axis=1)))
        source = np.concatenate([large, large[vertex:vertex + 1] + (source_gap, 0.0, 0.0)])
        target = np.concatenate([large, large[vertex:vertex + 1] + (target_gap, 0.0, 0.0)])
        # Half the triangles around the vertex use its copy, as on either side of a seam.
        around = np.flatnonzero((tris == vertex).any(axis=1))[::2]
        seam = tris.copy()
        seam[around] = np.where(seam[around] == vertex, len(large), seam[around])
        rng = np.random.default_rng(5)
        ways = rng.normal(size=(400, 3))
        points = large[rng.choice(len(large), 400)] + 0.003 * ways / np.linalg.norm(ways, axis=1, keepdims=True)
        bound = resizing.ShapeChange(source, target, seam).bind(points)
        gap = np.abs(bound - points).max()
        check(gap < 1e-4, "bind: a seam {:s} on the other shape, points stay put ({:.1e} m off)".format(
            "parting" if target_gap > source_gap else "joining", gap))


def test_sculpted_skin():
    shape_change, large, small, quads = change()
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    resize.build()
    check(all(resizing.is_skin_material(name) for name in (
        "mt_c0201b0001_bibo.mtrl", "/mt_c0201b0001_bibo.mtrl", "mt_c1401b0001_b.mtrl [faf614cb]", "mt_c0201b0001_a",
        "mt_c0201b0101_eve.mtrl.001")) and not any(resizing.is_skin_material(name) for name in (
        "mt_c0201b0001_piercings.mtrl", "mt_c0201b0001_bibopube.mtrl", "mt_c0201e0239_top_a.mtrl",
        "mt_c0201b0001_a_nails.mtrl", "Material", "")),
          "skin material: the game's skin, not piercings, pubes, nails or clothing")

    # Skin a top's author lifted 2 mm off the breast (too far off to count as a copy of the body's), drawn with the
    # skin material, and a lining 0.5 mm over it.
    xs, zs = np.linspace(-0.11, -0.03, 21), np.linspace(-0.04, 0.04, 21)
    skin, skin_quads = resize.offset_sheet(xs, zs, 0.002)
    check(not resizing.is_skin(skin, large, tris), "sculpted skin: 2 mm off the body, it isn't a copy of it")
    obj = resize.mesh_object("Lifted Skin", skin, skin_quads)
    obj.data.materials.append(bpy.data.materials.new("Cloth"))
    obj.data.materials.append(bpy.data.materials.new("mt_c0201b0001_bibo.mtrl"))
    half = np.zeros(len(obj.data.polygons), dtype=np.int64)
    half[: len(half) // 2] = 1
    obj.data.polygons.foreach_set("material_index", half)
    marked = resizing.skin_vertices(obj)
    used = np.unique(skin_quads[: len(half) // 2])
    check(marked[used].all() and marked.sum() == len(used), "skin vertices: those of the faces drawn with skin")
    for polygon in obj.data.polygons:
        polygon.material_index = 1
    check(resizing.skin_vertices(obj).all(), "skin vertices: the whole mesh drawn with skin")
    bpy.data.objects.remove(obj)

    far = resize.offset_sheet(xs, zs, 0.0045)[0][:3]
    farther = resize.offset_sheet(xs, zs, 0.007)[0][:3]
    shares = resizing.skin_shares(np.concatenate([skin[:3], far, farther]), large, tris, np.ones(9, dtype=bool))
    check(np.allclose(shares[:3], 1.0) and np.all((shares[3:6] > 0.3) & (shares[3:6] < 0.7)) and np.allclose(shares[6:], 0.0),
          "skin shares: skin follows the body fully when close, fades out from 3 to 6 mm off ({:s})".format(
              str(np.round(shares, 2).tolist())))

    # Growing breasts, which the smooth move lags behind (see Keep Close): the skin and the lining laid over the small
    # ones instead.
    grow = resizing.ShapeChange(small, large, tris)
    surface = resizing._surface(small, tris)
    normals = surface.normals[surface._weld]
    columns = np.flatnonzero((resize.XS >= -0.11) & (resize.XS <= -0.03))
    rows = np.flatnonzero((resize.ZS >= -0.04) & (resize.ZS <= 0.04))
    region = np.add.outer(columns * len(resize.ZS), rows).ravel()
    sheet_quads = resize.grid(np.arange(len(columns)), np.arange(len(rows)), lambda x, z: 0.0 * x)[1]
    skin = small[region] + 0.002 * normals[region]
    lining = small[region] + 0.0025 * normals[region]
    points = np.concatenate([skin, lining])
    bound = np.concatenate([np.ones(len(skin)), np.zeros(len(lining))])
    edge_list = np.concatenate([np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
                                for q in (sheet_quads, sheet_quads + len(skin))])
    faces = np.concatenate([sheet_quads[:, [0, 1, 2]], sheet_quads[:, [0, 2, 3]]])
    after = grow.apply(points, edges=edge_list, bound=bound, faces=faces)
    # The lining moved on its own, the skin following the body: what Resize did before it knew about the skin.
    alone = grow.apply(lining, edges=np.concatenate([sheet_quads[:, [0, 1]], sheet_quads[:, [1, 2]],
                                                     sheet_quads[:, [2, 3]], sheet_quads[:, [3, 0]]]))
    without = np.concatenate([grow.bind(skin), alone])
    skin_off = signed_distance(after[:len(skin)], large, quads)
    # About: its spot on the breast keeps its offset along the normal there, which curves less on the large breast.
    check(np.abs(skin_off - 0.002).max() < 0.00075,
          "sculpted skin: keeps its 2 mm off the grown breast ({:.2f} to {:.2f} mm)".format(
              skin_off.min() * 1000, skin_off.max() * 1000))
    # Over the skin, not past its edges.
    inner = np.add.outer(np.arange(2, len(columns) - 2) * len(rows), np.arange(2, len(rows) - 2)).ravel()
    gap = signed_distance(after[len(skin):][inner], after[:len(skin)], sheet_quads)
    gap_without = signed_distance(without[len(skin):][inner], without[:len(skin)], sheet_quads)
    check(gap.min() > 0.0005 - 0.00015,
          "lining: stays over its own skin ({:.2f} mm closest, authored 0.5 mm)".format(gap.min() * 1000))
    check(gap_without.min() < gap.min() - 0.0002,
          "lining: moved without the skin, it would sink into it ({:.2f} mm)".format(
              gap_without.min() * 1000))


def test_round_trip():
    shape_change, large, small, quads = change()
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    back = resizing.ShapeChange(small, large, tris)
    resize.build()
    before = resize.positions(bpy.data.objects["Suit"])
    again = back.apply(shape_change.apply(before))
    error = np.linalg.norm(again - before, axis=1)
    check(np.median(error) < 0.001 and error.max() < 0.004,
          "round trip: back to the large breasts within {:.2f} mm (median {:.2f})".format(error.max() * 1000, np.median(error) * 1000))


def test_bridged_shape():
    large, _small, quads = resize.body_shapes()
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    lifted = resizing.bridged(large, tris, resizing.BRIDGE_RADIUS)
    lift = lifted - large
    x, z = large[:, 0], large[:, 2]
    cleft = np.argmin(np.hypot(x, z))
    fronts = [np.argmin(np.hypot(x - cx, z - cz)) for cx, _cy, cz in resize.CENTERS]
    check(np.linalg.norm(lift[cleft]) > 0.01,
          "bridged: the cleavage is filled ({:.1f} mm)".format(1000 * np.linalg.norm(lift[cleft])))
    check(max(np.linalg.norm(lift[i]) for i in fronts) < 1e-4, "bridged: the breasts' fronts stay where they are")
    outward = np.einsum("ij,ij->i", lift, resize.front_normals(x, z))
    check(outward.min() > -1e-6, "bridged: the skin is only ever lifted outward")
    loose = np.concatenate([large, [(0.0, -0.3, 0.0)]])
    check(np.array_equal(resizing.bridged(loose, tris, resizing.BRIDGE_RADIUS)[-1], loose[-1]),
          "bridged: a vertex of no face stays where it is")


def test_bridged_alike_where_still():
    # The chest, and a finer flat sheet 30 cm behind it (facing back) that doubles in width and height: the chest
    # doesn't change, so neither does its crease-free shape, though the sheet's longer edges would have smoothed the
    # lifts in fewer passes.
    large, _small, quads = resize.body_shapes()
    sheet, sheet_quads = resize.grid(np.linspace(-0.17, 0.17, 137), np.linspace(-0.14, 0.12, 105),
                                     lambda x, z: np.full_like(x, 0.3))
    source = np.concatenate([large, sheet])
    quads = np.concatenate([quads, sheet_quads[:, ::-1] + len(large)])
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    target = source.copy()
    target[len(large):] = sheet * (2.0, 1.0, 2.0)
    check(resizing.bridge_passes(source, tris) != resizing.bridge_passes(target, tris),
          "bridged: the two shapes' own edges would smooth in different passes ({}, {})".format(
              resizing.bridge_passes(source, tris), resizing.bridge_passes(target, tris)))
    grown = resizing.ShapeChange(source, target, tris, bridge=resizing.BRIDGE_RADIUS)
    bridged_from, bridged_to, _levels = grown._bridged
    chest = slice(0, len(large))
    lifted = np.linalg.norm(bridged_from[chest] - large, axis=1).max()
    gap = np.abs((bridged_to - target)[chest] - (bridged_from - source)[chest]).max()
    # (But for which of two balls equally near a vertex of the regular grid the search tree, built anew, finds.)
    check(lifted > 0.01 and gap < 1e-4, "bridged: the still chest is lifted alike in both shapes ({:.1e} m apart)".format(
        gap))
    alone = np.abs(resizing.bridged(target, tris, resizing.BRIDGE_RADIUS)[chest] - bridged_to[chest]).max()
    check(alone > 1e-4, "bridged: in the target's own passes it would differ ({:.1f} mm)".format(alone * 1000))


def small_bridge():
    """A sheet stretched across the chest with small breasts, 8 mm in front of it (spanning the cleavage),
    the chest's triangles and shapes, and the sheet's edges; the same sheet over the large breasts."""
    large, small, quads = resize.body_shapes()
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    find = BVHTree.FromPolygons(small.tolist(), tris.tolist(), all_triangles=True).ray_cast

    def small_front(xs, zs):
        return np.array([find((x, -1.0, z), (0.0, 1.0, 0.0))[0][1] for x, z in zip(xs, zs)])

    def sheet(front):
        def fn(x, z):
            y = np.empty_like(x)
            for j in range(x.shape[1]):
                y[:, j] = resize.envelope(front(x[:, j], z[:, j])) - 0.008
            return y
        return fn
    xs = np.arange(-0.15, 0.15 + 1e-9, 0.004)
    zs = np.arange(-0.10, 0.09 + 1e-9, 0.004)
    co, quads_sheet = resize.grid(xs, zs, sheet(small_front))
    over_large, _ = resize.grid(xs, zs, sheet(resize.body_front))
    sheet_edges = np.concatenate([quads_sheet[:, [0, 1]], quads_sheet[:, [1, 2]], quads_sheet[:, [2, 3]],
                                  quads_sheet[:, [3, 0]]])
    return co, over_large, sheet_edges, np.concatenate([quads_sheet[:, [0, 1, 2]], quads_sheet[:, [0, 2, 3]]]), large, small, tris


def test_bridge_creases():
    co, over_large, sheet_edges, sheet_tris, large, small, tris = small_bridge()
    middle = (np.abs(co[:, 0]) < 0.012) & (np.abs(co[:, 2]) < 0.03)
    grown = {}
    for bridge in (0.0, resizing.BRIDGE_RADIUS):
        grown[bridge] = resizing.ShapeChange(small, large, tris, bridge=bridge).apply(co, edges=sheet_edges)
    sunk = {bridge: float(np.median(out[middle, 1] - over_large[middle, 1])) for bridge, out in grown.items()}
    check(sunk[0.0] - sunk[resizing.BRIDGE_RADIUS] > 0.01,
          "bridge creases: a sheet across a growing cleavage sinks into it {:.0f} mm less ({:.0f} mm, {:.0f} mm "
          "following the skin)".format(1000 * (sunk[0.0] - sunk[resizing.BRIDGE_RADIUS]),
                                       1000 * sunk[resizing.BRIDGE_RADIUS], 1000 * sunk[0.0]))
    check(resize.flipped(co, grown[resizing.BRIDGE_RADIUS], sheet_tris) == 0, "bridge creases: no face turned over")
    plain = resizing.ShapeChange(small, large, tris).apply(co, edges=sheet_edges)
    check(np.array_equal(plain, grown[0.0]), "bridge creases: 0 follows the skin, as without it")

    # Skin-tight clothing keeps following the skin, there and back.
    resize.build()
    suit = bpy.data.objects["Suit"]
    before = resize.positions(suit)
    suit_edges = resize.edges(suit)
    down = resizing.ShapeChange(large, small, tris, bridge=resizing.BRIDGE_RADIUS)
    up = resizing.ShapeChange(small, large, tris, bridge=resizing.BRIDGE_RADIUS)
    error = np.linalg.norm(up.apply(down.apply(before, edges=suit_edges), edges=suit_edges) - before, axis=1)
    check(np.median(error) < 0.001 and error.max() < 0.005,
          "bridge creases: a skin-tight suit comes back within {:.1f} mm (median {:.2f})".format(
              1000 * error.max(), 1000 * np.median(error)))


def test_clothing_inside_body():
    # A sheet over the left breast's inner side 1 mm out, but for a patch 2.4 cm across in its middle 5 mm into the
    # breast (or 5 mm out of it), where the crease-free shape lifts the cleavage's edge.
    large, small, quads = resize.body_shapes()
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    grown = resizing.ShapeChange(large, small, tris, bridge=resizing.BRIDGE_RADIUS)
    co, _sheet_quads = resize.grid(np.linspace(-0.075, 0.005, 21), np.linspace(-0.04, 0.04, 21), resize.body_front)
    patch = (np.abs(co[:, 0] + 0.035) < 0.012) & (np.abs(co[:, 2]) < 0.012)
    middle = (np.abs(co[:, 0] + 0.035) < 0.005) & (np.abs(co[:, 2]) < 0.005)
    under = np.argmin(np.hypot(large[:, 0] + 0.035, large[:, 2]))
    lift = float(np.linalg.norm(resizing.bridged(large, tris, resizing.BRIDGE_RADIUS)[under] - large[under]))
    check(lift > 0.002, "inside the body: the crease-free shape lifts the skin under the patch ({:.1f} mm)".format(
        lift * 1000))
    normals = resize.front_normals(co[:, 0], co[:, 2])
    free = {}
    for side in (-1.0, 1.0):
        sheet = co + np.where(patch, side * 0.005, 0.001)[:, None] * normals
        depth = signed_distance(sheet[patch], large, quads)
        check(np.allclose(depth, side * 0.005, atol=0.0005),
              "inside the body: the patch {:s} the breast ({:.1f} to {:.1f} mm)".format(
                  "in" if side < 0.0 else "out of", depth.min() * 1000, depth.max() * 1000))
        clothing = resizing._Clothing(grown, sheet)
        free[side] = clothing.free[clothing.copies]
    check(free[1.0][middle].min() > 0.0,
          "inside the body: 5 mm out, the patch moves partly with the crease-free shapes ({:.2f} at least)".format(
              free[1.0][middle].min()))
    check(free[-1.0].max() == 0.0,
          "inside the body: 5 mm in, it lies on the skin and follows it ({:.2f} at most)".format(free[-1.0].max()))

    # A bar 3 mm behind the chest's front from beside the breast to the cleavage, through the breast.
    xs = np.linspace(-0.15, 0.0, 31)
    bar, bar_quads = resize.grid(xs, np.array([-0.002, 0.002]),
                                 lambda x, z: np.full(np.shape(x), resize.TORSO_FRONT + 0.003))
    bar_edges = np.concatenate([bar_quads[:, [0, 1]], bar_quads[:, [1, 2]], bar_quads[:, [2, 3]], bar_quads[:, [3, 0]]])
    still = resizing.ShapeChange(large, small, tris)
    clothing = resizing._Clothing(still, bar)
    pairs = clothing.copies[bar_edges]
    loose = np.zeros(len(clothing.points), dtype=bool)
    deepest = float(-signed_distance(bar, large, quads).min())
    by_distance = resizing._hanging(clothing.points, pairs, clothing.near(still), loose)
    check(deepest > resizing.HANG_FAR and by_distance is not None,
          "inside the body: a bar through the breast, by its distance alone, would hang ({:.0f} mm deep)".format(
              deepest * 1000))
    check(clothing.hanging(still, pairs, loose) is None, "inside the body: ...but doesn't hang")


def test_shared():
    """Changes from one source shape to several targets, sharing what they can (resizing.Shared), move clothing as
    each does alone; with more first-step pairs than kept, too."""
    co, _over_large, sheet_edges, _sheet_tris, large, small, tris = small_bridge()
    resize.build()
    suit = bpy.data.objects["Suit"]
    clothing = ((resize.positions(suit), resize.edges(suit)), (co, sheet_edges))
    rigid = np.full(len(co), -1, dtype=np.int64)
    rigid[:40] = 0
    targets = (large, small + 0.5 * (large - small), large)
    for limit in (resizing.CACHED_PAIRS, 1000):
        saved, resizing.CACHED_PAIRS = resizing.CACHED_PAIRS, limit
        try:
            shared = resizing.Shared()
            worst, entries = 0.0, []
            for target in targets:
                for bridge in (0.0, resizing.BRIDGE_RADIUS):
                    for (points, edges), labels in zip(clothing, (None, rigid)):
                        alone = resizing.ShapeChange(small, target, tris, bridge=bridge).apply(
                            points, rigid=labels, edges=edges)
                        together = resizing.ShapeChange(small, target, tris, bridge=bridge, shared=shared).apply(
                            points, rigid=labels, edges=edges)
                        worst = max(worst, float(np.abs(together - alone).max()))
                entries.append(len(shared._entries))
        finally:
            resizing.CACHED_PAIRS = saved
        check(worst < 1e-6 and entries[0] == entries[-1] == 7,
              "shared: as each change alone ({:.2g} m off, {!s} entries{:s})".format(
                  worst, entries, ", pairs over the limit" if limit < saved else ""))


def test_threads_give_the_same():
    # Averages over several chunks of points come out the same in one thread as in THREADS.
    rng = np.random.default_rng(7)
    points = rng.random((3 * resizing.CHUNK + 100, 3)) * 0.2
    reach = 0.02 + 0.01 * rng.random(len(points))
    samples = (rng.random((2000, 3)) * 0.2, 1e-4 + rng.random(2000) * 1e-4, rng.normal(size=(2000, 3)) * 0.01)
    shares = rng.random(len(points))
    saved = resizing.THREADS
    try:
        threaded = resizing._average(points, reach, samples), resizing._blend_shares(points, shares)
        resizing.THREADS = 1
        alone = resizing._average(points, reach, samples), resizing._blend_shares(points, shares)
    finally:
        resizing.THREADS = saved
    check(saved > 1 and all(np.array_equal(a, b) for a, b in zip(threaded, alone)) and threaded[0].any()
          and 0.0 < threaded[1].mean() < 1.0,
          "threads: {:d} points averaged in {:d} threads as in one (displacements and blend shares)".format(
              len(points), saved))


def test_steps_and_limits():
    shape_change, large, small, _quads = change()
    largest = float(np.linalg.norm(small - large, axis=1).max())
    check(shape_change.steps == int(np.ceil(largest / (resizing.STEP_RADII * resizing.DEFAULT_RADIUS))),
          "steps: a couple of radii of change each ({:d} for {:.0f} mm)".format(shape_change.steps, largest * 1000))
    tris = shape_change.tris
    same = resizing.ShapeChange(large, large, tris)
    points = np.array([(0.0, -0.2, 0.0), (0.1, -0.1, 0.05)])
    check(same.steps == 1 and np.array_equal(same.apply(points), points), "no change: nothing moves")
    far = np.array([(0.0, -2.0, 0.0)])
    moved = shape_change.apply(far)
    check(np.all(np.isfinite(moved)) and np.linalg.norm(moved - far) < 0.05, "far away: moves little, and sanely")
    for args, message in (
            ((large, large[:-1], tris), "different vertex counts"),
            ((large, large, np.zeros((0, 3), dtype=np.int64)), "no faces"),
    ):
        try:
            resizing.ShapeChange(*args)
            check(False, "refused: " + message)
        except resizing.ResizeError:
            check(True, "refused: " + message)


def test_keep_close():
    # A flat body that doesn't change, and a sheet 2 mm over it split in two along x = 0 (both halves have
    # the column of vertices there). The move left a bag 6 mm out on one side and a dent 3 mm in (1 mm
    # into the body) on the other.
    xs = np.linspace(-0.1, 0.1, 41)
    body, quads = resize.grid(xs, xs, lambda X, Z: np.zeros_like(X))
    body_tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    # A flat body has no inside: heights count along the normal the body surface takes as outward.
    normal = fitting.BodySurface(body, body_tris, BVHTree.FromPolygons(body.tolist(), body_tris.tolist())).normals[0]
    halves = [resize.grid(xs[xs <= 0.0], xs, lambda X, Z: np.zeros_like(X)),
              resize.grid(xs[xs >= 0.0], xs, lambda X, Z: np.zeros_like(X))]
    start = np.concatenate([halves[0][0], halves[1][0]]) + 0.002 * normal
    count = len(halves[0][0])
    faces = np.concatenate([halves[0][1], halves[1][1] + count])
    edge_list = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 3]], faces[:, [3, 0]]])
    # Smooth bumps 3 cm across, like the bags a smooth move leaves.
    bump_bag = np.cos(np.minimum(np.linalg.norm(start[:, [0, 2]] - (-0.05, 0.0), axis=1) / 0.03, 1.0) * np.pi / 2) ** 2
    bump_dent = np.cos(np.minimum(np.linalg.norm(start[:, [0, 2]] - (0.05, 0.0), axis=1) / 0.03, 1.0) * np.pi / 2) ** 2
    bag, dent = bump_bag > 0.5, bump_dent > 0.5
    moved = start + (0.006 * bump_bag - 0.003 * bump_dent)[:, None] * normal
    kept = resizing.keep_close(start, moved, edge_list, body, body, body_tris)
    height = kept @ normal
    far = np.linalg.norm(start[:, [0, 2]] - (-0.05, 0.0), axis=1) > 0.06
    far &= np.linalg.norm(start[:, [0, 2]] - (0.05, 0.0), axis=1) > 0.06
    print("      bag {:.2f} mm high at most (was 8), dent {:.2f} mm at least (was -1)".format(
        height[bag].max() * 1000, height[dent].min() * 1000))
    check(height[bag].max() < 0.002 + resizing.PULL_SLACK + 0.0005,
          "keep close: a bag comes back to within the slack ({:.2f} mm high at most)".format(height[bag].max() * 1000))
    check(height[dent].min() > 0.002 - resizing.PUSH_SLACK - 0.0005,
          "keep close: a dent is pushed back out ({:.2f} mm at least)".format(height[dent].min() * 1000))
    check(np.abs(kept - moved)[far].max() < 0.0002, "keep close: cloth far from both is left alone ({:.3f} mm)".format(
        np.abs(kept - moved)[far].max() * 1000))
    seam_a = np.flatnonzero(np.isclose(start[:count, 0], 0.0))
    seam_b = count + np.flatnonzero(np.isclose(start[count:, 0], 0.0))
    check(np.array_equal(kept[seam_a], kept[seam_b]), "keep close: the seam between the halves stays closed")
    fine = resizing.keep_close(start, start, edge_list, body, body, body_tris)
    check(np.abs(fine - start).max() < 1e-12, "keep close: cloth already at its distance doesn't move")
    loose = start + 0.01 * normal
    check(np.array_equal(resizing.keep_close(loose, loose + 0.01 * normal, edge_list, body, body, body_tris),
                         loose + 0.01 * normal), "keep close: loose cloth (1 cm off) isn't held to the body")
    # Cloth 7 mm off, farther than Keep Close holds: sunk 9 mm (2 mm into the body) under one bump, 4 mm (still 3 mm
    # out) under the other.
    off = start + 0.005 * normal
    sunk = off - (0.009 * bump_bag + 0.004 * bump_dent)[:, None] * normal
    out = resizing.keep_close(off, sunk, edge_list, body, body, body_tris) @ normal
    print("      cloth 7 mm off: {:.2f} mm off at least where it sank into the body, {:.2f} mm moved where it didn't".format(
        out[bag].min() * 1000, np.abs(out - sunk @ normal)[dent].max() * 1000))
    check(out[bag].min() > 0.0, "keep close: cloth farther out that sank into the body comes back out of it "
          "({:.2f} mm off at least)".format(out[bag].min() * 1000))
    check(np.abs(out - sunk @ normal)[dent].max() < 0.0005, "keep close: ...not where it sank but stayed out")

    # The To body as a mesh of its own (a finer one of the same plane), as when matched by shape.
    other, other_quads = resize.grid(np.linspace(-0.1, 0.1, 61), np.linspace(-0.1, 0.1, 61), lambda X, Z: np.zeros_like(X))
    other_tris = np.concatenate([other_quads[:, [0, 1, 2]], other_quads[:, [0, 2, 3]]])
    apart = resizing.keep_close(start, moved, edge_list, body, other, body_tris, target_tris=other_tris)
    check(np.abs(apart - kept).max() < 1e-9, "keep close: against another mesh of the To body, the same")
    unknown = resizing.keep_close(start, moved, edge_list, body, other, body_tris, target_tris=other_tris,
                                  known=np.zeros(len(body), dtype=bool))
    check(np.array_equal(unknown, moved), "keep close: nothing is held over parts not known on the To body")
    partly = resizing.keep_close(start, moved, edge_list, body, other, body_tris, target_tris=other_tris,
                                 known=body[:, 0] < 0.0) @ normal
    check(partly[bag].max() < 0.002 + resizing.PULL_SLACK + 0.0005 and partly[dent].min() < -0.0005,
          "keep close: only over the parts known (the bag comes back, the dent stays {:.2f} mm deep)".format(
              -1000 * partly[dent].min()))


def test_keep_close_suit():
    shape_change, large, small, quads = change()
    resize.build()
    suit = bpy.data.objects["Suit"]
    before = resize.positions(suit)
    plain = shape_change.apply(before)
    kept = shape_change.apply(before, edges=resize.edges(suit))
    h0 = signed_distance(before, large, quads)
    off_plain = np.abs(signed_distance(plain, small, quads) - h0)
    off_kept = np.abs(signed_distance(kept, small, quads) - h0)
    check(off_kept.max() <= off_plain.max() + 1e-6 and np.percentile(off_kept, 99) <= np.percentile(off_plain, 99) + 1e-6,
          "keep close: the suit stays at least as close to its distance (at most {:.2f} mm off, {:.2f} mm without)".format(
              off_kept.max() * 1000, off_plain.max() * 1000))
    check(resize.flipped(before, kept, resize.triangles(suit)) == 0, "keep close: no face of the suit turned over")

    parts = [bpy.data.objects["Strap A"], bpy.data.objects["Strap B"]]
    strap = np.concatenate([resize.positions(obj) for obj in parts])
    count_a = len(parts[0].data.vertices)
    strap_edges = np.concatenate([resize.edges(parts[0]), resize.edges(parts[1]) + count_a])
    moved = shape_change.apply(strap, edges=strap_edges)
    rows = len(resize.STRAP_ZS)
    half_a, half_b = count_a // 2, len(parts[1].data.vertices) // 2
    seam_a = np.concatenate([layer * half_a + (len(resize.STRAP_XS[0]) - 1) * rows + np.arange(rows) for layer in (0, 1)])
    seam_b = count_a + np.concatenate([layer * half_b + np.arange(rows) for layer in (0, 1)])
    check(np.array_equal(moved[seam_a], moved[seam_b]), "keep close: the strap's seam between its objects stays closed")


def test_keep_close_exact_skin():
    # The mesh's own skin an exact copy of the body (its vertices and triangles), and a sheet over the left breast 2 mm
    # out (lying on the skin), and 7 mm out (farther than Keep Close holds).
    large, _small, quads = resize.body_shapes()
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    xs, zs = np.linspace(-0.11, -0.03, 21), np.linspace(-0.04, 0.04, 21)
    near, sheet_quads = resize.offset_sheet(xs, zs, 0.002)
    out = resize.offset_sheet(xs, zs, 0.007)[0]
    sheet_edges = np.concatenate([sheet_quads[:, [0, 1]], sheet_quads[:, [1, 2]], sheet_quads[:, [2, 3]],
                                  sheet_quads[:, [3, 0]]])
    close = resizing._KeepClose(near, sheet_edges, large, tris, skin=(large, tris))
    check(close.on_skin.all() and close.close.all(),
          "keep close, skin a copy of the body: clothing on it lies on the skin ({:.0f}% of it)".format(
              100.0 * close.on_skin.mean()))
    farther = resizing._KeepClose(out, sheet_edges, large, tris, skin=(large, tris))
    check(not farther.on_skin.any() and farther.sunk.all(),
          "keep close, skin a copy of the body: clothing 7 mm out isn't on the skin, and is kept out of the body "
          "({:.0f}% on the skin, {:.0f}% kept out)".format(100.0 * farther.on_skin.mean(), 100.0 * farther.sunk.mean()))


def test_keep_covered():
    # A flat chest (facing -y, 2 mm vertices) that grows a bump 8 mm high and 4 mm wide (a nipple) in the middle of a
    # face of a coarse sheet 2 mm in front of it, its vertices 15 mm apart.
    steps = np.linspace(-0.05, 0.05, 51)
    flat, body_quads = resize.grid(steps, steps, lambda x, z: np.zeros_like(x))
    bumped = flat.copy()
    bumped[:, 1] -= 0.008 * np.exp(-(flat[:, 0] ** 2 + flat[:, 2] ** 2) / (2.0 * 0.004 ** 2))
    body_tris = np.concatenate([body_quads[:, [0, 1, 2]], body_quads[:, [0, 2, 3]]])
    sheet_steps = np.arange(-0.0375, 0.0375 + 1e-9, 0.015)
    sheet, sheet_quads = resize.grid(sheet_steps, sheet_steps, lambda x, z: np.full_like(x, -0.002))
    sheet_tris = np.concatenate([sheet_quads[:, [0, 1, 2]], sheet_quads[:, [0, 2, 3]]])
    edge_list = np.concatenate([sheet_quads[:, [0, 1]], sheet_quads[:, [1, 2]], sheet_quads[:, [2, 3]],
                                sheet_quads[:, [3, 0]]])
    grow = resizing.ShapeChange(flat, bumped, body_tris)

    def through(points):
        """How far the bump's tip comes out in front of the sheet (positive: through it)."""
        bvh = BVHTree.FromPolygons(points.tolist(), sheet_tris.tolist(), all_triangles=True)
        hit = bvh.ray_cast(bumped[np.argmin(bumped[:, 1])].tolist(), (0.0, 1.0, 0.0), 0.05)
        return 0.0 if hit[0] is None else hit[3]

    plain = grow.apply(sheet, edges=edge_list)
    covered = grow.apply(sheet, edges=edge_list, cover=sheet_tris)
    check(through(plain) > 0.004, "covered: without it, the bump comes out through the sheet ({:.1f} mm)".format(
        through(plain) * 1000))
    check(through(covered) == 0.0, "covered: the sheet covers the bump ({:.1f} mm through)".format(
        through(covered) * 1000))
    tip = bumped[:, 1].min()
    check(covered[:, 1].min() < tip, "covered: the face over it lifts in front of it ({:.1f} mm ahead)".format(
        (tip - covered[:, 1].min()) * 1000))
    pushed = covered - plain
    check(pushed[:, 1].max() <= 1e-9, "covered: only ever pushes out")
    check(resize.flipped(sheet, covered, sheet_tris) == 0, "covered: no face of the sheet turned over")
    far = np.abs(sheet[:, [0, 2]]).max(axis=1) > 0.03
    check(np.abs(pushed[far]).max() < 1e-9, "covered: the sheet away from the bump stays where the move put it")
    same = resizing.ShapeChange(flat, flat, body_tris)
    check(np.array_equal(same.apply(sheet, edges=edge_list, cover=sheet_tris), sheet),
          "covered: no change, nothing moves")

    # A chain of 20 links 4 mm long, each end 0.2 mm from the next link's, 6 mm in front of the chest, over the bump.
    links, link_tris, rigid = [], [], []
    for i in range(20):
        x, first = -0.04 + 0.004 * i, 4 * i
        links += [(x, -0.006, -0.001), (x + 0.0038, -0.006, -0.001), (x + 0.0038, -0.006, 0.001), (x, -0.006, 0.001)]
        link_tris += [(first, first + 1, first + 2), (first, first + 2, first + 3)]
        rigid += [i] * 4
    links, link_tris, rigid = np.array(links), np.array(link_tris), np.array(rigid)
    link_edges = np.concatenate([link_tris[:, [0, 1]], link_tris[:, [1, 2]], link_tris[:, [2, 0]]])
    chain = grow.apply(links, rigid=rigid, edges=link_edges, cover=link_tris)
    moved = chain - links
    ends = np.array([(4 * i + 1, 4 * i + 4) for i in range(19)] + [(4 * i + 2, 4 * i + 7) for i in range(19)])
    apart = np.linalg.norm(moved[ends[:, 0]] - moved[ends[:, 1]], axis=1).max()
    check(apart < 0.001, "covered: a chain over the bump stays together ({:.2f} mm apart)".format(1000 * apart))
    bvh = BVHTree.FromPolygons(bumped.tolist(), body_tris.tolist(), all_triangles=True)
    inside = max(float(np.dot(np.array(near[0]) - point, near[1]))
                 for point, near in ((point, bvh.find_nearest(point.tolist())) for point in chain))
    check(inside < 0.0, "covered: ...and out over it ({:.2f} mm off)".format(-1000 * inside))


def test_keep_covered_not_deeper():
    # Two boxes 2 cm wide, one on the other 0.2 mm above it and 1.5 cm to the side: a crease that closed, where
    # points pushed out along the normal of one box's face go into the other box.
    import bmesh
    from mathutils import Matrix
    bm = bmesh.new()
    for x, z in ((0.0, 0.0), (0.015, 0.0202)):
        bmesh.ops.create_cube(bm, size=0.02, matrix=Matrix.Translation((x, 0.0, z)))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    co = np.array([v.co[:] for v in bm.verts])
    tris = np.array([[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    body = resizing._surface(co, tris)
    # Pushed 2 mm up: in the crease (0.1 mm out of both), inside the lower box under the upper one, and inside the lower
    # box away from it.
    points = np.array([(0.008, 0.0, 0.0101), (0.008, 0.0, 0.0098), (-0.005, 0.0, 0.009)])
    up = np.tile((0.0, 0.0, 0.002), (3, 1))
    kept = resizing._not_deeper(body, points, up, np.ones(3, dtype=bool))
    before, after = body.nearest(points).distance, body.nearest(points + kept).distance
    check(np.all(after >= np.minimum(before, 0.0) - resizing.COVER_DEEPER),
          "covered: a push never takes a point deeper into the body ({} mm before, {} mm after)".format(
              np.round(before * 1000, 2).tolist(), np.round(after * 1000, 2).tolist()))
    check(np.all(kept[:2, 2] < 0.001), "covered: ...pushes into the other side are held back ({} mm)".format(
        np.round(kept[:2, 2] * 1000, 2).tolist()))
    check(np.allclose(kept[2], up[2]), "covered: ...but a point inside one box still goes up out of it")


SPIKE = (0.004, -0.002)
OTHER_SPIKE = (-0.030, -0.028)


def layered_chest(bump, extra=None, lift=None, inside=0.0005, other=False, fixed=None):
    """A flat chest (facing -y, 2 mm vertices) that grows a spike ``bump`` high at one vertex (SPIKE; only it more than
    1.5 mm farther out than before), and with ``other`` a second at OTHER_SPIKE, under an inner sheet ``inside`` the
    chest (15 mm vertices) and a patch 10 mm out over the first spike (10 mm vertices) that slides 3 cm aside, plus
    ``extra`` (a function of the first spike's tip and its normal at the target giving a triangle there, which lies
    ``lift`` farther in at the source, by default as far from the flat chest). ``fixed`` are points (indices) that stay
    where they are. Returns (the clothing at the source, where it went, its triangles, the inner sheet's triangles, a
    _Cover of it, the target shape, the first tip and its normal there)."""
    steps = np.linspace(-0.05, 0.05, 51)
    flat, body_quads = resize.grid(steps, steps, lambda x, z: np.zeros_like(x))
    body_tris = np.concatenate([body_quads[:, [0, 1, 2]], body_quads[:, [0, 2, 3]]])
    grown = flat.copy()
    for x, z in (SPIKE, OTHER_SPIKE) if other else (SPIKE,):
        grown[:, 1] -= bump * np.exp(-((flat[:, 0] - x) ** 2 + (flat[:, 2] - z) ** 2) / (2.0 * 0.0012 ** 2))
    source = resizing._surface(flat, body_tris)
    body = resizing._surface(grown, body_tris, like=source)
    tip, normal = spike_tip(body, SPIKE, bump)
    sheet_steps = np.arange(-0.0375, 0.0375 + 1e-9, 0.015)
    inner, inner_quads = resize.grid(sheet_steps, sheet_steps, lambda x, z: np.full_like(x, inside))
    patch, patch_quads = resize.grid(SPIKE[0] + np.array([-0.009, 0.001, 0.011]),
                                     SPIKE[1] + np.array([-0.006, 0.004, 0.014]), lambda x, z: np.full_like(x, -0.01))
    start = np.concatenate([inner, patch])
    moved = np.concatenate([inner, patch + (0.03, 0.0, 0.0)])
    quads = np.concatenate([inner_quads, patch_quads + len(inner)])
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    inner_tris = tris[(tris < len(inner)).all(axis=1)]
    if extra is not None:
        corners = extra(tip, normal)
        tris = np.concatenate([tris, [np.arange(3) + len(start)]])
        start = np.concatenate([start, corners + (0.0, bump if lift is None else lift, 0.0)])
        moved = np.concatenate([moved, corners])
    still = None
    if fixed is not None:
        still = np.zeros(len(start), dtype=bool)
        still[fixed] = True
    return start, moved, tris, inner_tris, resizing._Cover(start, tris, source, still), body, tip, normal


def spike_tip(body, at, bump):
    """The tip of the spike ``bump`` high at ``at`` (x, z) on the ``body`` (a BodySurface), and its normal there."""
    k = int(np.argmin(np.linalg.norm(body.co - (at[0], -bump, at[1]), axis=1)))
    return body.co[k], body.normals[k]


def inner_point(start, x, z):
    """The inner sheet's point at ``x``, ``z`` among ``start`` (see `layered_chest`)."""
    return int(np.flatnonzero(np.isclose(start[:, 0], x) & np.isclose(start[:, 2], z) & (start[:, 1] > 0.0))[0])


def slanted(normal, centre, back, ahead, width):
    """A triangle through ``centre``, its slope at 0.4 (the cosine) against ``normal``: an edge ``width`` to either
    side ``back`` along its slope from the centre, its last corner ``ahead`` (out along the normal)."""
    side = np.cross(normal, (1.0, 0.0, 0.0))
    side /= np.linalg.norm(side)
    slope = 0.4 * np.cross(side, normal) + math.sqrt(1.0 - 0.4 ** 2) * normal
    edge = centre - back * slope
    return np.array([edge - width * side, edge + width * side, centre + ahead * slope])


def through(points, tris, tip, normal):
    """How far the body's ``tip`` comes out through the triangles ``tris`` of ``points`` along its ``normal`` (0: not
    through them)."""
    bvh = BVHTree.FromPolygons(points.tolist(), np.asarray(tris).tolist(), all_triangles=True)
    hit = bvh.ray_cast(tip.tolist(), (-normal).tolist(), 0.05)
    return 0.0 if hit[0] is None else hit[3]


def over(points, tris, tip, normal):
    """How far out over the body's ``tip`` the triangles ``tris`` of ``points`` lie along its ``normal`` (None: not over
    it)."""
    bvh = BVHTree.FromPolygons(points.tolist(), np.asarray(tris).tolist(), all_triangles=True)
    hit = bvh.ray_cast(tip.tolist(), normal.tolist(), 0.05)
    return None if hit[0] is None else hit[3]


def covered_without_rays(found, moved, body):
    """Keep Covered without the rounds along the lines out of the body (COVER_RAY_ROUNDS)."""
    rounds = resizing.COVER_RAY_ROUNDS
    resizing.COVER_RAY_ROUNDS = 0
    try:
        return resizing.keep_covered(found, moved, body)
    finally:
        resizing.COVER_RAY_ROUNDS = rounds


def test_keep_covered_layers():
    # The spike comes out 3 mm through the inner sheet (inside the chest at the source, so the line out from the tip
    # met the patch there), and the patch no longer lies over it.
    start, moved, tris, inner_tris, found, body, tip, normal = layered_chest(0.0025)
    check(len(found.covered) > 0,
          "covered, layers: the chest under the patch counts as covered at the source ({:d} vertices)".format(
              len(found.covered)))
    plain = covered_without_rays(found, moved, body)
    check(through(plain, inner_tris, tip, normal) > resizing.COVER_RAY_DEPTH,
          "covered, layers: by the tracked patch alone, the spike stays out through the inner sheet ({:.1f} mm)".format(
              through(plain, inner_tris, tip, normal) * 1000))
    covered = resizing.keep_covered(found, moved, body)
    out = over(covered, inner_tris, tip, normal)
    check(out is not None and 0.0001 <= out < 0.0005,
          "covered, layers: along the lines out of the chest, the inner sheet ends just over the spike (0.1 to 0.5 mm: "
          "{:.2f} mm)".format(-1.0 if out is None else out * 1000))
    pushed = covered - plain
    check(pushed[:, 1].max() <= 1e-9, "covered, layers: ...only ever pushing out")
    check(resize.flipped(start, covered, tris) == 0, "covered, layers: ...without turning a face of it over")


def test_keep_covered_slanted_layer():
    # As in test_keep_covered_layers, with a slanted triangle (its slope at 0.4 against the tip's normal, under
    # COVER_FACING) lying 0.25 mm out over the tip: it still covers it.
    _start, moved, tris, inner_tris, found, body, tip, normal = layered_chest(
        0.0025, lambda tip, normal: slanted(normal, tip + 0.00025 * normal, 0.0002, 0.004, 0.002))
    corners = moved[tris[-1]]
    facing = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    facing = abs(float(facing @ normal)) / np.linalg.norm(facing)
    check(facing < resizing.COVER_FACING and through(moved, tris[-1:], tip + 0.001 * normal, normal) > 0.0,
          "covered, slanted layer: a triangle slanted against the tip ({:.2f}) lies over it".format(facing))
    plain = covered_without_rays(found, moved, body)
    covered = resizing.keep_covered(found, moved, body)
    check(np.array_equal(covered, plain) and through(covered, inner_tris, tip, normal) > resizing.COVER_RAY_DEPTH,
          "covered, slanted layer: ...covers it, the inner sheet under it isn't pushed ({:.1f} mm through it)".format(
              through(covered, inner_tris, tip, normal) * 1000))


def test_keep_covered_shallow():
    # As in test_keep_covered_layers, but the spike comes out only 1.5 mm through the inner sheet.
    _start, moved, _tris, inner_tris, found, body, tip, normal = layered_chest(0.001)
    plain = covered_without_rays(found, moved, body)
    covered = resizing.keep_covered(found, moved, body)
    poke = through(plain, inner_tris, tip, normal)
    check(0.0 < poke < resizing.COVER_RAY_DEPTH and np.array_equal(covered, plain),
          "covered, shallow: a poke under COVER_RAY_DEPTH ({:.1f} mm) is left as the rounds left it".format(
              poke * 1000))


def test_keep_covered_edge_on():
    # As in test_keep_covered_layers, but the spike 4 mm high, with a slanted triangle (its slope at 0.4 against the
    # tip's normal) 3 mm in from the tip, inside the spike: the first clothing in from the tip, edge-on. At the source
    # it lay about 1 mm inside the chest (not buried).
    _start, moved, tris, inner_tris, found, body, tip, normal = layered_chest(
        0.004, lambda tip, normal: slanted(normal, tip - 0.003 * normal, -0.0002, -0.0005, 0.0005), lift=0.002)
    first = through(moved, tris[-1:], tip, normal)
    lay = found.height[found.weld[-3:]].min()
    check(abs(first - 0.003) < 1e-6 and first < through(moved, inner_tris, tip, normal)
          and lay > -resizing.COVER_RAY_BURIED,
          "covered, edge-on: the line in from the tip meets the slanted triangle first, {:.1f} mm in (it lay {:.1f} mm "
          "inside the chest at most)".format(first * 1000, -lay * 1000))
    plain = covered_without_rays(found, moved, body)
    covered = resizing.keep_covered(found, moved, body)
    check(np.array_equal(covered[-3:], plain[-3:]), "covered, edge-on: ...it isn't pushed")
    check(np.array_equal(covered[:-3], plain[:-3]) and through(covered, inner_tris, tip, normal) > 0.004,
          "covered, edge-on: ...nor the inner sheet past it ({:.1f} mm through it)".format(
              through(covered, inner_tris, tip, normal) * 1000))


def test_keep_covered_not_covered_there():
    # As in test_keep_covered_layers, with a second spike as high outside the patch: no clothing covered the chest
    # there at the source.
    start, moved, _tris, inner_tris, found, body, tip, normal = layered_chest(0.0025, other=True)
    other_tip, other_normal = spike_tip(body, OTHER_SPIKE, 0.0025)
    plain = covered_without_rays(found, moved, body)
    covered = resizing.keep_covered(found, moved, body)
    around = [inner_point(start, x, z) for x in (-0.0375, -0.0225) for z in (-0.0375, -0.0225)]
    poke = through(covered, inner_tris, other_tip, other_normal)
    check(through(covered, inner_tris, tip, normal) == 0.0 and np.array_equal(covered[around], plain[around])
          and poke > resizing.COVER_RAY_DEPTH,
          "covered, not covered there: the inner sheet covers the spike under the patch, and is left over the other "
          "({:.1f} mm through)".format(poke * 1000))


def test_keep_covered_fixed_corner():
    # As in test_keep_covered_layers, with a corner of the inner sheet's triangle the tip comes out through fixed
    # (skin): the corner carrying the least weight at the tip, then the one carrying the most.
    a, b, c = (-0.0075, -0.0075), (0.0075, -0.0075), (0.0075, 0.0075)
    start = layered_chest(0.0025)[0]
    corners = [inner_point(start, x, z) for x, z in (a, b, c)]
    weights = fitting._barycentric(np.array([(SPIKE[0], 0.0005, SPIKE[1])]), *(start[[k]] for k in corners))[0]
    least, most = corners[int(np.argmin(weights))], corners[int(np.argmax(weights))]
    _start, moved, _tris, inner_tris, found, body, tip, normal = layered_chest(0.0025, fixed=[least])
    covered = resizing.keep_covered(found, moved, body)
    check(np.array_equal(covered[least], moved[least]) and through(covered, inner_tris, tip, normal) == 0.0,
          "covered, fixed corner: with the corner carrying {:.2f} of the weight fixed, it stays and the others cover "
          "the spike".format(weights.min()))
    _start, moved, _tris, inner_tris, found, body, tip, normal = layered_chest(0.0025, fixed=[most])
    plain = covered_without_rays(found, moved, body)
    covered = resizing.keep_covered(found, moved, body)
    check(np.array_equal(covered, plain) and through(covered, inner_tris, tip, normal) > resizing.COVER_RAY_DEPTH,
          "covered, fixed corner: with the one carrying {:.2f} fixed, the others would go too far: no push".format(
              weights.max()))


def test_keep_covered_buried():
    # As in test_keep_covered_layers, but the inner sheet 2.5 mm inside the chest at the source (deeper than
    # COVER_RAY_BURIED): kept inside it, not come apart from it.
    _start, moved, _tris, inner_tris, found, body, tip, normal = layered_chest(0.0025, inside=0.0025)
    plain = covered_without_rays(found, moved, body)
    covered = resizing.keep_covered(found, moved, body)
    poke = through(covered, inner_tris, tip, normal)
    check(np.array_equal(covered, plain) and poke > resizing.COVER_RAY_DEPTH,
          "covered, buried: an inner sheet lying deep in the chest is left ({:.1f} mm through it)".format(poke * 1000))


def test_subdivide_for_sizes():
    # The same chest and bump as test_keep_covered, and the coarse sheet as a mesh with a shape key, a vertex group, a
    # UV map and custom normals.
    steps = np.linspace(-0.05, 0.05, 51)
    flat, body_quads = resize.grid(steps, steps, lambda x, z: np.zeros_like(x))
    bumped = flat.copy()
    bumped[:, 1] -= 0.008 * np.exp(-(flat[:, 0] ** 2 + flat[:, 2] ** 2) / (2.0 * 0.004 ** 2))
    body_tris = np.concatenate([body_quads[:, [0, 1, 2]], body_quads[:, [0, 2, 3]]])
    sheet_steps = np.arange(-0.0375, 0.0375 + 1e-9, 0.015)
    sheet, sheet_quads = resize.grid(sheet_steps, sheet_steps, lambda x, z: np.full_like(x, -0.002))
    sheet_tris = np.concatenate([sheet_quads[:, [0, 1, 2]], sheet_quads[:, [0, 2, 3]]])
    bending = refining.faces_to_cut(sheet, sheet_tris, flat, [bumped], body_tris)
    # The body's shapes read once for every mesh and cut, as each read anew.
    surface, moved_co = refining.body_moves(flat, [bumped], body_tris)
    anew = resizing._surface(bumped, np.asarray(body_tris, dtype=np.int64), like=surface)
    check(np.array_equal(moved_co[0], anew.co)
          and np.array_equal(refining.faces_to_cut(sheet, sheet_tris, flat, [bumped], body_tris,
                                                   bodies=(surface, moved_co)), bending),
          "subdivide: the body's shapes read once move it as when read anew")
    centres = sheet[sheet_tris].mean(axis=1)
    over = np.abs(centres[:, [0, 2]]).max(axis=1) < 0.0075
    check(bending[over].all() and not bending[np.abs(centres[:, [0, 2]]).max(axis=1) > 0.02].any(),
          "subdivide: the faces over the bump bend, those far from it don't ({:d} of {:d})".format(
              int(bending.sum()), len(bending)))
    check(not refining.faces_to_cut(sheet, sheet_tris, flat, [flat * 1.2], body_tris).any(),
          "subdivide: a body that just grows needs no cut")

    obj = resize.mesh_object("Coarse Sheet", sheet, sheet_tris)
    mesh = obj.data
    obj.shape_key_add(name="Basis", from_mix=False)
    key = obj.shape_key_add(name="Moved", from_mix=False)
    key.data.foreach_set("co", (sheet + (0.0, -0.01, 0.0)).astype(np.float32).ravel())
    group = obj.vertex_groups.new(name="j_mune_l")
    group.add(list(range(len(sheet))), 0.5, 'REPLACE')
    resize.add_uvs(obj, resize.body_uvs(sheet))
    # Custom normals tilted toward +x, as a game model's are, unlike the faces'.
    tilted = np.tile(np.array([0.3, -1.0, 0.0]) / np.linalg.norm([0.3, -1.0, 0.0]), (len(mesh.loops), 1))
    mesh.normals_split_custom_set(tilted.tolist())
    polygon = np.empty(len(mesh.loop_triangles), dtype=np.int64)
    mesh.calc_loop_triangles()
    mesh.loop_triangles.foreach_get("polygon_index", polygon)
    count = len(mesh.vertices)
    added = refining.subdivide(mesh, np.unique(polygon[bending]))
    check(added > 0 and len(mesh.vertices) == count + added and all(len(p.vertices) == 3 for p in mesh.polygons),
          "subdivide: {:d} vertices added, all faces triangles".format(added))
    moved = resize.positions(obj, "Moved") - resize.positions(obj)
    check(np.abs(moved - (0.0, -0.01, 0.0)).max() < 1e-6, "subdivide: the shape key moves the new vertices alike")
    weights = [v.groups[0].weight if len(v.groups) else 0.0 for v in mesh.vertices]
    check(np.allclose(weights, 0.5), "subdivide: the new vertices are weighted as their neighbours")
    normals = np.array([n.vector[:] for n in mesh.corner_normals])
    # Blender keeps custom normals to about 1e-4.
    check(mesh.has_custom_normals and np.abs(normals - tilted[0]).max() < 1e-3,
          "subdivide: custom normals kept, on the new corners too ({:.1e} off)".format(
              np.abs(normals - tilted[0]).max()))
    check(mesh.attributes.get(refining.ORIGIN) is None, "subdivide: leaves no attribute of its own behind")
    bpy.data.objects.remove(obj)


def test_subdivide_quads():
    # A sheet of 7 x 7 quads cut at its middle face: that face in four quads, the four beside it, which got a corner
    # more, in triangles, and the others as they were.
    steps = np.arange(8) * 0.01
    co, quads = resize.grid(steps, steps, lambda x, z: np.zeros_like(x))
    obj = resize.mesh_object("Quad Sheet", co, quads)
    middle = int(np.argmin(np.linalg.norm(co[quads].mean(axis=1) - (0.035, 0.0, 0.035), axis=1)))
    added = refining.subdivide(obj.data, [middle])
    corners = [len(polygon.vertices) for polygon in obj.data.polygons]
    check(added == 5 and len(corners) == 60 and corners.count(4) == 48 and corners.count(3) == 12,
          "subdivide quads: only the faces beside the cut one turn into triangles ({:d} vertices added, {:d} quads, "
          "{:d} triangles, {:d} faces)".format(added, corners.count(4), corners.count(3), len(corners)))
    bpy.data.objects.remove(obj)
    # A face of five corners can't be cut in four: it and the triangles beside it end up in triangles, as before
    # 2026-11-23 (left one face, it would only grow a corner per edge each time it is cut).
    ring = [(0.02 * math.cos(2.0 * math.pi * k / 5), 0.0, 0.02 * math.sin(2.0 * math.pi * k / 5)) for k in range(5)]
    tips = [(0.04 * math.cos(2.0 * math.pi * (k + 0.5) / 5), 0.0, 0.04 * math.sin(2.0 * math.pi * (k + 0.5) / 5))
            for k in range(5)]
    mesh = bpy.data.meshes.new("Pentagon")
    mesh.from_pydata(ring + tips, [], [tuple(range(5))] + [(k, 5 + k, (k + 1) % 5) for k in range(5)])
    mesh.update()
    obj = bpy.data.objects.new("Pentagon", mesh)
    bpy.context.scene.collection.objects.link(obj)
    added = refining.subdivide(obj.data, [0])
    corners = [len(polygon.vertices) for polygon in obj.data.polygons]
    check(added == 5 and set(corners) == {3},
          "subdivide quads: a cut face of five corners ends up in triangles ({:d} vertices added, corners {})".format(
              added, sorted(set(corners))))
    bpy.data.objects.remove(obj)


# -----------------------------------------------------------------------------
# The operator

def test_operator():
    body, garments = resize.build()
    settings = reset_settings()
    scene = bpy.context.scene
    scene.magic_fit.target = body  # Body Fit's body isn't Resize's
    check(operators.check_resize_ready(bpy.context) == "Pick the From Body",
          "button: needs a From body")
    scene.magic_fit.target = None
    settings.resize_from_object = body
    check(operators.check_resize_ready(bpy.context) == "Pick a To Body, or turn on Sizes or Use Shapekeys",
          "button: needs two shapes")
    settings.resize_use_keys = True
    check(operators.check_resize_ready(bpy.context) == "From and To are the same shape",
          "button: needs two shapes, with shapekeys too")
    settings.resize_to_key = "Small"
    check(operators.check_resize_ready(bpy.context) is None, "button: ready")
    check(operators.resize_key_name(bpy.context) == "Small", "name: after the To key")
    before = {name: resize.positions(obj) for name, obj in garments.items()}
    for obj in bpy.context.view_layer.objects:
        obj.select_set(False)
    check(operators.check_resize_ready(bpy.context) == "Select the meshes to resize", "button: needs meshes")
    for obj in garments.values():
        obj.select_set(True)
    body.select_set(True)
    check(bpy.ops.magic_fit.resize() == {'FINISHED'}, "button: finishes")

    check(abs(settings.resize_bridge - resizing.BRIDGE_RADIUS) < 1e-6, "button: bridges creases by default")
    shape_change = resizing.body_shapes(body, "", None, "Small").change(radius=settings.resize_radius,
                                                                       bridge=settings.resize_bridge)
    rigid = np.full(sum(len(co) for co in before.values()), -1)
    rigid[-8:] = 0  # the pendant is the only part smaller than Rigid Parts
    expected = shape_change.apply(np.concatenate(list(before.values())), rigid=rigid,
                                  edges=garment_edges(garments.values()),
                                  cover=garment_tris(garments.values()))
    got = np.concatenate([resize.positions(obj, "Small") for obj in garments.values()])
    check(np.abs(got - expected).max() < 1e-5, "button: every selected mesh got the resized shape, kept close ({:.2g} m off)".format(
        np.abs(got - expected).max()))
    check(body.data.shape_keys.key_blocks.get("Small") is not None and len(body.data.shape_keys.key_blocks) == 2,
          "button: the body gets no key")
    suit = garments["Suit"]
    keys = suit.data.shape_keys.key_blocks
    check([block.name for block in keys] == ["Basis", "Small"] and keys["Small"].value == 1.0
          and suit.active_shape_key.name == "Small" and keys["Small"].relative_key == keys["Basis"],
          "button: a key relative to the basis, fully on and active")
    check(np.array_equal(resize.positions(suit, "Basis"), before["Suit"]), "button: the basis stays as it was")
    check(body.data.shape_keys.key_blocks["Small"].value == 0.0, "button: the body is left as it was (undo couldn't restore it)")
    check(not resizing.shows_to_shape(body, "", None, "Small"), "hint: the body doesn't show the To shape")
    body.data.shape_keys.key_blocks["Small"].value = 1.0
    check(resizing.shows_to_shape(body, "", None, "Small"), "hint: now it does")

    settings.resize_from_key = "Small"
    settings.resize_to_key = ""
    settings.resize_key_name = "Large"
    bpy.ops.magic_fit.resize()
    keys = suit.data.shape_keys.key_blocks
    back = resize.positions(suit, "Large")
    check([block.name for block in keys] == ["Basis", "Small", "Large"] and keys["Small"].value == 0.0
          and keys["Large"].value == 1.0, "again: a new key, from the one shown, which is turned off")
    check(np.median(np.linalg.norm(back - before["Suit"], axis=1)) < 0.001, "again: back to the large breasts")
    settings.resize_key_name = ""
    check(operators.resize_key_name(bpy.context) == "Resized", "name: 'Resized' when To is the body's basis")


def test_operator_keep_close_off():
    body, garments = resize.build()
    settings = reset_settings()
    check(settings.resize_keep_close, "keep close: on by default")
    settings.resize_from_object = body
    settings.resize_to_key = "Small"
    settings.resize_keep_close = False
    before = np.concatenate([resize.positions(obj) for obj in garments.values()])
    check(bpy.ops.magic_fit.resize() == {'FINISHED'}, "keep close off: finishes")
    shape_change = resizing.body_shapes(body, "", None, "Small").change(radius=settings.resize_radius,
                                                                       bridge=settings.resize_bridge)
    rigid = np.full(len(before), -1)
    rigid[-8:] = 0
    expected = shape_change.apply(before, rigid=rigid)
    got = np.concatenate([resize.positions(obj, "Small") for obj in garments.values()])
    check(np.abs(got - expected).max() < 1e-5, "keep close off: just the smooth move")


def test_operator_matched_bodies():
    body, garments = resize.build()
    coarse = resize.coarse_body()
    settings = reset_settings()
    settings.resize_from_object = coarse
    settings.resize_to_object = body
    settings.resize_to_key = "Small"
    for obj in bpy.context.view_layer.objects:
        obj.select_set(True)
    check(operators.check_resize_ready(bpy.context) is None, "matched button: ready")
    check({obj.name for obj in operators.resize_targets(bpy.context)} == set(garments),
          "matched button: never resizes the From or To body")
    check(operators.resize_key_name(bpy.context) == "Small", "matched button: named after the To key")
    before = np.concatenate([resize.positions(obj) for obj in garments.values()])
    check(bpy.ops.magic_fit.resize() == {'FINISHED'}, "matched button: finishes")
    shape_change = resizing.body_shapes(coarse, "", body, "Small").change(radius=settings.resize_radius,
                                                                         bridge=settings.resize_bridge)
    rigid = np.full(len(before), -1)
    rigid[-8:] = 0  # the pendant
    expected = shape_change.apply(before, rigid=rigid, edges=garment_edges(garments.values()),
                                  cover=garment_tris(garments.values()))
    got = np.concatenate([resize.positions(obj, "Small") for obj in garments.values()])
    check(np.abs(got - expected).max() < 1e-5, "matched button: the meshes got the resized shape")
    check(not resizing.shows_to_shape(coarse, "", body, "Small"), "matched hint: the To body doesn't show its To key")
    body.data.shape_keys.key_blocks["Small"].value = 1.0
    check(resizing.shows_to_shape(coarse, "", body, "Small"), "matched hint: now it does")


def test_operator_shape_matched():
    body, garments = resize.build()
    plain = resize.coarse_body("Plain Body", uv=None)
    settings = reset_settings()
    check(settings.resize_match == 'AUTO', "match by: Auto by default")
    settings.resize_from_object = plain
    settings.resize_to_object = body
    settings.resize_to_key = "Small"
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj.name in garments)
    check(operators.check_resize_ready(bpy.context) is None, "shape button: ready with a body of another kind")
    settings.resize_match = 'VERTICES'
    check(operators.check_resize_ready(bpy.context) == "'Plain Body' and 'Body' have different vertices: match them "
                                                      "by UV map or shape", "shape button: not vertex by vertex")
    settings.resize_match = 'UV'
    check(operators.check_resize_ready(bpy.context) == "'Plain Body' has no UV map to match it to 'Body' by",
          "shape button: not by UV map")
    settings.resize_match = 'SHAPE'
    before = np.concatenate([resize.positions(obj) for obj in garments.values()])
    check(bpy.ops.magic_fit.resize() == {'FINISHED'}, "shape button: finishes")
    shapes = resizing.body_shapes(plain, "", body, "Small", 'SHAPE')
    change = shapes.change(radius=settings.resize_radius, bridge=settings.resize_bridge)
    check(change.to_body is not None and change.known is shapes.match.known,
          "shape button: keeps clothing close to the To body itself")
    rigid = np.full(len(before), -1)
    rigid[-8:] = 0  # the pendant
    expected = change.apply(before, rigid=rigid, edges=garment_edges(garments.values()),
                            cover=garment_tris(garments.values()))
    got = np.concatenate([resize.positions(obj, "Small") for obj in garments.values()])
    check(np.abs(got - expected).max() < 1e-5, "shape button: the meshes got the resized shape ({:.2g} m off)".format(
        np.abs(got - expected).max()))


def test_operator_edit_mode_and_drivers():
    body, garments = resize.build()
    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_to_key = "Small"
    # A key of the mesh that a driver holds on can't be turned off: it's reported, and stays.
    suit = garments["Suit"]
    suit.shape_key_add(name="Basis", from_mix=False)
    held = suit.shape_key_add(name="Held", from_mix=False)
    held.value = 1.0
    curve = held.driver_add("value")
    curve.driver.expression = "1.0"
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj == garments["Suit"])
    bpy.context.view_layer.objects.active = garments["Suit"]
    bpy.ops.object.mode_set(mode='EDIT')
    check(operators.resize_targets(bpy.context) == [garments["Suit"]], "edit mode: resizes the meshes in Edit Mode")
    check(bpy.ops.magic_fit.resize() == {'FINISHED'}, "edit mode: finishes")
    # (Resized and back in Edit Mode, undo left the key on a mesh that had keys: see test_resize_ui.)
    check(bpy.context.object.mode == 'OBJECT', "edit mode: left Edit Mode, so that undo can take the key off")
    check(suit.data.shape_keys.key_blocks.get("Small") is not None, "edit mode: the key was added")
    _block, stuck = resizing.add_resized_key(suit, "Again", resize.positions(suit, "Basis"))
    check(stuck == ["Held"] and suit.data.shape_keys.key_blocks["Held"].value == 1.0,
          "driven: a key held by a driver is reported, and stays on")

    keyless = resize.mesh_object("Keyless", *resize.cube((0, 0, 0), 1.0))
    settings.resize_from_object = keyless
    settings.resize_to_key = ""
    settings.resize_use_keys = True
    check("no shape keys" in operators.check_resize_ready(bpy.context), "button: a body without keys needs a To body")


def test_use_shapekeys():
    body, _garments = resize.build()
    settings = reset_settings()
    check(not settings.resize_use_keys, "shapekeys: off by default")
    settings.resize_from_object = body
    check(operators.check_resize_ready(bpy.context) == "Pick a To Body, or turn on Sizes or Use Shapekeys",
          "shapekeys: off, the From Body alone is one shape")
    settings.resize_use_keys = True
    settings.resize_to_key = "Small"
    check(operators.check_resize_ready(bpy.context) is None and operators.resize_keys(settings) == ("", "Small")
          and operators.resize_key_name(bpy.context) == "Small", "shapekeys: on, the To Shapekey is used")
    settings.resize_use_keys = False
    check(operators.resize_keys(settings) == ("", "") and operators.resize_key_name(bpy.context) == "Resized"
          and settings.resize_to_key == "Small", "shapekeys: off again, the key stays picked but isn't used")
    settings.property_unset("resize_use_keys_state")
    check(settings.resize_use_keys, "shapekeys: never set, as in files from before it: on where a key is picked")


# -----------------------------------------------------------------------------
# Sizes

def key_states(obj):
    return [(block.name, block.value, block.mute) for block in obj.data.shape_keys.key_blocks]


def devkit_state(group="mannequin_state"):
    state = getattr(bpy.context.scene.ya_devkit_props, group)
    return [getattr(state, name) for name in ("chest_size", "leg_size", "rue", "buff", "lavabod", "alt_hips")]


def torso_state():
    return devkit_state("torso_state")


def size_error(body, size):
    try:
        sizing.size_values(body, size)
    except resizing.ResizeError as error:
        return str(error)
    return None


def listed(body):
    settings, problems = sizing.body_settings(body)
    return {setting.name: setting for setting in settings}, problems


def select_only(objects):
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj in objects)


def test_size_values():
    body, _garments = resize.devkit_body()
    keys = body.data.shape_keys
    state = bpy.context.scene.ya_devkit_props.mannequin_state
    settings, problems = listed(body)
    check(set(settings) == {"chest_size", "leg_size", "rue", "buff", "lavabod", "alt_hips"} and not problems
          and sizing.body_settings(None) == ([], []), "sizes: the settings driving the body's keys")
    chest = settings["chest_size"]
    check(chest.kind == 'ENUM' and [option.label for option in chest.options] == ["Large", "Medium", "Small", "Masc"]
          and [option.value for option in chest.options] == [0.0, 1.0, 2.0, 3.0],
          "sizes: an enum's items, listed by a function too, by number")
    check(settings["rue"].kind == 'BOOL' and settings["rue"].label == "Rue" and settings["leg_size"].label == "Legs",
          "sizes: switches, and labels for properties without names")
    check(settings["leg_size"].option(3.0).word == "Masc Legs", "sizes: the devkit's words for leg sizes")
    state.chest_size = "2"
    state.leg_size = "1"
    names = list(settings)
    check(sizing.now_values(body, names) == {"chest_size": 2.0, "leg_size": 1.0, "rue": 0.0, "buff": 0.0,
                                             "lavabod": 0.0, "alt_hips": 0.0}, "sizes: the settings now, by number")
    state.chest_size = "0"
    state.leg_size = "0"
    before, settings_before = key_states(body), devkit_state()

    check(sizing.size_values(body, {"chest_size": 1}) == {"MEDIUM": 1.0, "- Squeeze": 0.0},
          "sizes: Medium turns MEDIUM on and mutes the Large sub-key")
    check(sizing.size_values(body, {"chest_size": 0, "rue": 0}) == {}, "sizes: the sizes it shows change nothing")
    check(sizing.size_values(body, {"rue": 1}) == {"Rue": 1.0, "Rue/Follow": 1.0},
          "sizes: Rue, and the key that follows it")
    check(sizing.size_values(body, {"rue": 1, "buff": 1}) == {"Rue": 1.0, "Buff": 1.0, "Rue/Buff": 1.0,
                                                              "Rue/Follow": 1.0},
          "sizes: Rue with Buff adds their correction")
    check(sizing.size_values(body, {"lavabod": 1, "chest_size": 1}) == {"Lavabod": 1.0, "- Squeeze": 0.0},
          "sizes: Lavabod's medium chest isn't MEDIUM")
    check(sizing.size_values(body, {"lavabod": 1, "chest_size": 3}) == sizing.size_values(
        body, {"lavabod": 1, "chest_size": 2}), "sizes: Lavabod has no Masc chest, it takes Small")
    check(sizing.size_values(body, {"lavabod": 1}) == {"Lavabod": 1.0},
          "sizes: switching Lavabod keeps the chest's shared sliders ('- Squeeze') as the body has them, unlike "
          "the devkit, which takes '- Squeeze' off the first time")
    sag = body.shape_key_add(name="- Sag", from_mix=False)
    for name in ("- Squeeze", "- Sag"):
        kept = state.lava_keys.add()
        kept.name, kept.value = name, 0.5
    check(sizing.size_values(body, {"lavabod": 1}) == {"Lavabod": 1.0, "- Sag": 0.5},
          "sizes: ...and gives the other sub-keys the values kept from last time, as the devkit does")
    body.shape_key_remove(sag)
    state.alt_hips = True
    keys.key_blocks["Hip Dips (for YAB)"].value = 1.0
    check(sizing.size_values(body, {"leg_size": 1}) == {"Skull Crushers": 1.0},
          "sizes: hip dips stay with the first leg sizes")
    check(sizing.size_values(body, {"leg_size": 3}) == {"Hip Dips (for YAB)": 0.0},
          "sizes: ...and go with the others (the devkit turns Alt Hips off)")
    check(sizing.size_values(body, {"rue": 1}).get("Hip Dips (for YAB)") == 0.0, "sizes: ...and with Rue")
    state.alt_hips = False
    keys.key_blocks["Hip Dips (for YAB)"].value = 0.0
    state.lava_keys.clear()
    check(key_states(body) == before and devkit_state() == settings_before,
          "sizes: working the sizes out changes neither the body nor the devkit")

    rest = resizing.rest_shape(body, sizing.size_values(body, {"chest_size": 1, "rue": 1}))
    expected = resizing.rest_shape(body, {"MEDIUM": 1.0, "- Squeeze": 0.0, "Rue": 1.0, "Rue/Follow": 1.0})
    check(np.abs(rest - expected).max() == 0.0, "sizes: the To shape mixes the keys at those values")

    resize.drive(keys, "Buff", 'mute', "size == 1 and nope == 1", (("size", "chest_size"), ("nope", "nope")))
    unreadable = size_error(body, {"chest_size": 1})
    check(unreadable is not None and "is the devkit's script running" in unreadable,
          "sizes: a setting that can't be read is refused ({!s})".format(unreadable))
    check(listed(body)[1] == ["'ya_devkit_props.mannequin_state.nope' can't be read: is the devkit's script running?"],
          "sizes: ...and said when listing them")
    keys.key_blocks["Buff"].driver_remove("mute")
    resize.drive(keys, "Buff", 'mute', "__import__('os').getpid() > 0 and size", (("size", "chest_size"),))
    unsafe = size_error(body, {"chest_size": 1})
    check(unsafe is not None and "can't be worked out" in unsafe, "sizes: expressions that could run code aren't run")
    keys.key_blocks["Buff"].driver_remove("mute")

    settings_list, _problems = sizing.body_settings(body)
    labels = {
        "Medium": ({"chest_size": 1}, {"chest_size": 0}),
        "Rue Buff": ({"rue": 1, "buff": 1, "chest_size": 0}, {"rue": 0, "buff": 0, "chest_size": 0}),
        "Teardrop Lavabod": ({"chest_size": 1, "lavabod": 1}, {"chest_size": 0, "lavabod": 0}),
        "Masc Legs": ({"leg_size": 3}, {"leg_size": 0}),
        "Large YAB": ({"chest_size": 0, "lavabod": 0}, {"chest_size": 0, "lavabod": 1}),
        "Rue": ({"lavabod": 0, "rue": 1}, {"lavabod": 1, "rue": 0}),
        "No Buff": ({"buff": 0}, {"buff": 1}),
        "": ({"chest_size": 2}, {"chest_size": 2}),
    }
    for label, (size, now) in labels.items():
        check(sizing.size_label(settings_list, size, now) == label, "size label: {!r}".format(label))
    now = {"chest_size": 0.0, "leg_size": 0.0, "rue": 0.0, "buff": 0.0, "lavabod": 0.0, "alt_hips": 0.0}
    sizes = sizing.combinations(settings_list, {"chest_size": {0.0, 1.0, 2.0}, "rue": {0.0, 1.0}}, now)
    named = [sizing.size_label(settings_list, size, now, {"chest_size", "rue"}) for size in sizes]
    check(sorted(named) == ["Large", "Large Rue", "Medium", "Medium Rue", "Small", "Small Rue"],
          "combinations: every one of the values picked, named by what's picked ({!s})".format(named))
    sizes = sizing.combinations(settings_list, {"chest_size": {2.0, 3.0}, "lavabod": {1.0}}, now)
    check(len(sizes) == 1 and sizes[0]["chest_size"] == 2.0, "combinations: Masc Lavabod is Small Lavabod, given once")


def test_body_parts():
    body, _garments = resize.devkit_body()
    part = resize.devkit_part(body)
    names = [setting.name for setting in sizing.body_settings(body)[0]]
    check(sizing.follows(part, names) and not sizing.follows(resize.coarse_body(), names),
          "parts: a body part follows the body's settings, from its own group")
    check(sizing.size_values(part, {"chest_size": 1, "rue": 1}) == {"MEDIUM": 1.0, "Rue": 1.0},
          "parts: its keys worked out with the same sizes")
    copy = body.copy()
    copy.data = body.data.copy()
    copy.data.shape_keys.animation_data_clear()
    bpy.context.scene.collection.objects.link(copy)
    body_values = sizing.size_values(body, {"chest_size": 1, "rue": 1})
    check(sizing.follows(copy, names, body_values)
          and sizing.size_values(copy, {"chest_size": 1, "rue": 1}, body_values) == body_values,
          "parts: a copy without drivers takes the body's keys by name")


def test_set_setting_runs_drivers():
    """A setting set from Python runs the drivers reading it again, also one without an update callback (Rue)."""
    body, _garments = resize.devkit_body()
    part = resize.devkit_part(body)
    bpy.context.view_layer.update()
    blocks = part.data.shape_keys.key_blocks
    modifier = part.modifiers["Rue Weights"]
    seen = []
    for value in (1.0, 0.0, 1.0, 0.0):
        sizing.set_setting(bpy.context.scene, "ya_devkit_props.torso_state.rue", value)
        bpy.context.view_layer.update()
        seen.append((blocks["Rue"].value, modifier.show_viewport))
    check(seen == [(1.0, True), (0.0, False), (1.0, True), (0.0, False)],
          "set_setting: the part's key and modifier follow Rue ({!s})".format(seen))


def test_shared_sliders():
    """The chest sliders every size shares: a body part takes the body's at every size, whatever it has itself."""
    body, garments = resize.devkit_body()
    part = resize.devkit_part(body, "0.1 Torso")
    body_blocks, blocks = body.data.shape_keys.key_blocks, part.data.shape_keys.key_blocks
    check(sizing.shared_keys(body) == {"- Squeeze": body_blocks["- Squeeze"].value},
          "shared: the body's chest sliders ({!s})".format(sizing.shared_keys(body)))
    check(sizing.chest_sliders(body) == {"Squeeze": {0.0: body_blocks["- Squeeze"]}}, "shared: by chest size")
    check(sizing.shared_settings({"gen": "ya_devkit_props.leg_state.gen", "squish": "", "rue": "ya_devkit_props.x.rue",
                                  }) == {"gen": "Genitalia"}, "shared: the devkit's leg settings listed apart")
    bpy.context.scene.ya_devkit_props.torso_state.chest_size = "0"
    settings = reset_settings()
    settings.resize_from_object = body
    meshes = list(garments.values()) + [part]
    for kind in ("plain", "muted by a driver"):
        if kind != "plain":
            # As the devkit's Torso: the sub-key is muted at the other chest sizes.
            resize.drive(part.data.shape_keys, "- Squeeze", 'mute', "size != 0", (("size", "chest_size"),),
                         group="torso_state")
        blocks["- Squeeze"].value = 0.1
        bpy.context.view_layer.update()
        resizer = api.Resizer(meshes, [{"chest_size": 0}, {"chest_size": 1}])
        large, medium = (resizer.resize(size) for size in resizer.sizes)
        with large.shown():
            check(abs(blocks["- Squeeze"].value - body_blocks["- Squeeze"].value) < 1e-6
                  and not blocks["- Squeeze"].mute,
                  "shared ({:s}): at the size the body shows, the part takes the body's slider".format(kind))
        check(abs(blocks["- Squeeze"].value - 0.1) < 1e-6, "shared ({:s}): ...and gets its own back".format(kind))
        with medium.shown():
            off = blocks["- Squeeze"].mute if kind != "plain" else blocks["- Squeeze"].value == 0.0
            check(blocks["MEDIUM"].value == 1.0 and off, "shared ({:s}): at Medium it's off, as on the body".format(
                kind))


def part_groups(obj, ends=True):
    """Give the chest of mesh ``obj`` (see resize) vertex groups naming body parts: thighs below z = -0.095, 2 to
    10 cm off the middle, with ``ends`` a left hand past x = -0.152 and a right foot below z = -0.12 in the middle,
    and the spine (the torso) the rest. Returns {group name: mask}."""
    co = resize.positions(obj)
    x, z = co[:, 0], co[:, 2]
    legs = (z < -0.095) & (np.abs(x) > 0.02) & (np.abs(x) < 0.1)
    masks = {"LeftThigh": legs & (x < 0.0), "RightThigh": legs & (x > 0.0)}
    if ends:
        masks.update({"LeftHand": x < -0.152, "RightFoot": (z < -0.12) & (np.abs(x) <= 0.02)})
    masks["Spine"] = ~np.any(list(masks.values()), axis=0)
    for name, mask in masks.items():
        add_group(obj, name, mask)
    return masks


def test_size_groups():
    """Settings are grouped by the part of the body they reshape, where its weights tell its parts."""
    body, _garments = resize.devkit_body()
    settings, _problems = listed(body)
    check(all(setting.group == "" for setting in settings.values()), "groups: none without parts")

    # Keys nothing drives, each moving a part: the waist is a quarter of the way from the legs' top (-0.1) to the
    # torso's (0.12), at -0.045.
    body, _garments = resize.build()
    masks = part_groups(body)
    co = resize.positions(body)
    z = co[:, 2]
    front = np.array((0.0, -1.0, 0.0))
    moves = {"Hand": masks["LeftHand"][:, None] * (0.01, 0.0, 0.0),
             "Foot": masks["RightFoot"][:, None] * (0.0, 0.0, -0.01),
             "Hips": 0.005 * (masks["Spine"] & (z < -0.06) & (z > -0.09))[:, None] * front,
             "Chest": 0.005 * (z > 0.03)[:, None] * front,
             "Whole": 0.002 * np.ones((len(z), 1)) * front}
    for name, move in moves.items():
        block = body.shape_key_add(name=name, from_mix=False)
        block.data.foreach_set("co", (co + move).astype(np.float32).ravel())
        block.value = 0.0
    groups = {setting.name: setting.group for setting in sizing.body_settings(body)[0]}
    expected = {"key:Hand": "HANDS", "key:Foot": "FEET", "key:Hips": "BOTTOMS", "key:Chest": "TOP",
                "key:Small": "TOP", "key:Whole": "BODY"}
    check(groups == expected, "groups: by the part a key moves, the torso below the waist the bottoms, several parts "
                              "the body ({!s})".format(groups))

    # The devkit's settings, and one that moves nothing.
    body, _garments = resize.devkit_body()
    part_groups(body, ends=False)
    driver = bpy.data.objects.new("Driver", None)
    bpy.context.scene.collection.objects.link(driver)
    driver["Still"] = False
    still = body.shape_key_add(name="Still", from_mix=False)
    resize.drive_by_object(body.data.shape_keys, "Still", driver, '["Still"]')
    settings, _problems = listed(body)
    groups = {name: setting.group for name, setting in settings.items()}
    check(groups["chest_size"] == groups["lavabod"] == "TOP" and groups["buff"] == "BODY" and groups["Still"] == ""
          and all(group in sizing.GROUPS for name, group in groups.items() if name != "Still"),
          "groups: the devkit's settings, none for one that moves nothing ({!s})".format(groups))
    brush = reset_settings()
    brush.resize_from_object = body
    brush.resize_use_sizes = True
    picks = api.picked(brush)
    check({item.name: item.group for item in brush.resize_sizes} == groups
          and {setting.name: setting.group for setting in picks.settings} == groups,
          "groups: kept in the panel's list, and in what it picks")
    order = [setting.name for setting in sizing.body_settings(body)[0]]
    body.vertex_groups.clear()
    check([setting.name for setting in sizing.body_settings(body)[0]] == order,
          "groups: the settings' order doesn't change with them")
    body.shape_key_remove(still)
    bpy.data.objects.remove(driver)
    reset_settings()


def test_follows_through_part():
    body, _garments = resize.devkit_body()
    part = resize.devkit_part(body, "0.1 Torso")
    piercing = resize.devkit_piercing(part)
    names = [setting.name for setting in sizing.body_settings(body)[0]]
    check(sizing.follows(piercing, names), "through parts: Piercing B follows the settings through the Torso")
    check(sizing.size_values(piercing, {"chest_size": 1, "rue": 1}) == {},
          "through parts: ...its key follows the Torso's modifier by itself")
    sources = sizing.state_sources(part)
    check(set(sources) == {"chest_size", "lavabod", "rue", "buff"}
          and all(path.startswith("ya_devkit_props.torso_state.") for _owner, path in sources.values()),
          "through parts: the Torso's settings ({!s})".format(sources))
    check(sizing.state_sources(piercing) == sources, "through parts: Piercing B's are the Torso's, not the "
                                                     "modifier's visibility ({!s})".format(
                                                         sizing.state_sources(piercing)))
    check([keys.name for keys in sizing.chain_keys(piercing)] == [piercing.data.shape_keys.name,
                                                                  part.data.shape_keys.name],
          "through parts: the keys along the chain")
    plain = resize.coarse_body("Plain")
    plain.modifiers.new("Rue Weights", 'DATA_TRANSFER')
    other = resize.devkit_piercing(plain, "1.1 Other")
    check(not sizing.follows(other, names) and not sizing.state_sources(other),
          "through parts: not through a mesh that follows nothing")
    # Two meshes reading each other's modifiers.
    loop_a, loop_b = resize.coarse_body("Loop A"), resize.coarse_body("Loop B")
    for obj, read in ((loop_a, loop_b), (loop_b, loop_a)):
        obj.modifiers.new("Rue Weights", 'DATA_TRANSFER')
        resize.drive_by_object(obj.data.shape_keys, "Small", read, 'modifiers["Rue Weights"].show_viewport')
    check(not sizing.follows(loop_a, names) and not sizing.state_sources(loop_a), "through parts: loops end")


def test_find_substitutes():
    body, garments = resize.devkit_body()
    part = resize.devkit_part(body, "0.1 Torso")
    piercing = resize.devkit_piercing(part)
    _collection, skin, stud = resize.export_copies(part, piercing)
    settings = reset_settings()
    settings.resize_from_object = body
    job = api.Job(settings)
    names = {setting.name for setting in sizing.body_settings(body)[0]}
    meshes = list(garments.values()) + [skin, stud]

    def found(more=()):
        return bodyparts.find_substitutes(meshes + list(more), job, names, set())

    matches, notes = found()
    check(matches == {skin: part, stud: piercing}, "substitutes: the skin's copy is the Torso, the piercing's Piercing B "
                                                   "({!s})".format(matches))
    check(notes == ["'0.1 c0201b0001_bibo' is exported as the devkit's '0.1 Torso'",
                    "'1.0 c0201b0001_piercings' is exported as the devkit's '1.0 Piercing B'"],
          "substitutes: a note per match ({!s})".format(notes))
    check(bodyparts.material_key(part) == "mt_c0201b0001_bibo.mtrl"
          and bodyparts.material_key(stud) == "mt_c0201b0001_piercings.mtrl",
          "substitutes: the material by its xiv_material, else its first material's name")
    check(bodyparts.slot("0.1 c0201b0001_bibo LOD0.001") == (0, 1) and bodyparts.slot("Aura Part 0.2") == (0, 2)
          and bodyparts.slot("1.0 Piercing B.001") == (1, 0) and bodyparts.slot("Suit") is None,
          "substitutes: slots read as Instant Edit reads them")

    skin["xiv_material"] = "/mt_c0201b0001_top_a.mtrl"
    check(skin not in found()[0], "substitutes: not with another material")
    skin["xiv_material"] = "mt_c0201b0001_bibo.mtrl [4f128fd5]"
    check(found()[0].get(skin) == part, "substitutes: ...but with the same one as Instant Edit names it")
    skin["atr_nek"] = True
    check(skin not in found()[0], "substitutes: not with other attributes")
    del skin["atr_nek"]
    skin.name = "0.2 c0201b0001_bibo"
    check(skin not in found()[0], "substitutes: not in another slot")
    skin.name = "0.1 c0201b0001_bibo"
    part.location.y -= 0.1
    bpy.context.view_layer.update()
    matches, notes = found()
    check(skin not in matches and "No devkit part stands in for '0.1 c0201b0001_bibo': resized as clothing" in notes,
          "substitutes: not 10 cm away; skin without a part is said ({!s})".format(notes))
    part.location.y += 0.1
    bpy.context.view_layer.update()

    twin = part.copy()
    bpy.context.scene.collection.objects.link(twin)
    twin.name = "0.1 Torso Twin"
    check(found()[0].get(skin) == part, "substitutes: of two alike, the first by name")
    part.hide_set(True)
    check(found()[0].get(skin) == twin, "substitutes: ...but one shown before one hidden")
    part.hide_set(False)
    bpy.data.objects.remove(twin)

    second = skin.copy()
    second.data = skin.data.copy()
    skin.users_collection[0].objects.link(second)
    second.name = "0.1 c0201b0001_bibo.001"
    matches, notes = found([second])
    check(matches.get(skin) == part and second not in matches
          and "'0.1 c0201b0001_bibo.001' matches the devkit's '0.1 Torso' too, which stands in for "
              "'0.1 c0201b0001_bibo': resized as clothing" in notes, "substitutes: a part stands in for one mesh")
    check(bodyparts.find_substitutes(meshes, job, set(), set()) == ({}, []), "substitutes: none without sizes")


def test_custom_property_settings():
    body, _garments, driver = resize.driver_body()
    settings, problems = listed(body)
    check(set(settings) == {"Buff", "Heels", "Nipple Extra"} and not problems,
          "custom properties: an object's properties driving the keys are settings")
    heels = settings["Heels"]
    check(heels.kind == 'NUMBER' and [option.value for option in heels.options] == [0.0, 1.0, 2.0, 3.0]
          and [option.label for option in heels.options] == ["None", "Heels", "Cinderella", "3"],
          "custom properties: numbers in their range, named after the keys they turn on ({!s})".format(
              [option.label for option in heels.options]))
    check([option.label for option in settings["Nipple Extra"].options] == ["Default Type", "Inverted", "Flatter"],
          "custom properties: ...or as their description names them")
    check(settings["Buff"].kind == 'BOOL', "custom properties: a switch")
    check(sizing.size_values(body, {"Heels": 2, "Buff": 1}) == {"Cinderella": 1.0, "Buff": 1.0},
          "custom properties: worked out without switching them")
    check(driver["Heels"] == 0 and not driver["Buff"], "custom properties: left as they were")
    driver["Heels"] = 2
    check(sizing.now_values(body, ["Heels"]) == {"Heels": 2.0}, "custom properties: read as they are now")
    driver["Heels"] = 0


class _ResizeRun:
    """Stands in for the Resize operator to keep what it reports."""
    _resize = operators.MAGIC_FIT_OT_resize._resize

    def __init__(self):
        self.reports = []

    def report(self, _kinds, text):
        self.reports.append(text)


def test_size_named_like_body_key():
    # The size Heels 2 is named after the body key it turns on, Cinderella: the key Resize made by that name on the
    # clothing isn't one that follows the sizes, so the second run resizes the clothing again.
    body, garments, _driver = resize.driver_body()
    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_use_sizes = True
    bpy.ops.magic_fit.resize_pick(setting="Heels", option=2)
    select_only(garments.values())
    check(operators.resize_key_name(bpy.context) == "Cinderella", "named like a key: the size's name")
    check(bpy.ops.magic_fit.resize() == {'FINISHED'}, "named like a key: resized")
    suit = garments["Suit"]
    made = {name: resize.positions(obj, "Cinderella") for name, obj in garments.items()}
    records = {name: resizing.resized_keys(obj) for name, obj in garments.items()}
    check(all("Cinderella" in record for record in records.values()), "named like a key: every mesh got the key")
    picks = operators.resize_sizes(settings)
    part = api.body_part_test(body, {setting.name for setting in picks.settings}, {"Cinderella"})
    check(not any(part(obj) for obj in garments.values()), "named like a key: the clothing isn't a body part after")
    check(operators.check_resize_ready(bpy.context) is None, "named like a key: ready again")
    run = _ResizeRun()
    result = operators.MAGIC_FIT_OT_resize.execute(run, bpy.context)
    check(result == {'FINISHED'} and not any(text.startswith("Left out") for text in run.reports),
          "named like a key: the second run resizes the clothing again ({}, {})".format(result, run.reports))
    check(all(np.array_equal(resize.positions(obj, "Cinderella"), made[name]) for name, obj in garments.items())
          and [block.name for block in suit.data.shape_keys.key_blocks] == ["Basis", "Cinderella"]
          and {name: resizing.resized_keys(obj) for name, obj in garments.items()} == records,
          "named like a key: the keys are kept")


def test_plain_key_sizes():
    body, garments = resize.build()
    settings, _problems = listed(body)
    check(list(settings) == ["key:Small"] and settings["key:Small"].kind == 'KEY'
          and settings["key:Small"].label == "Small", "plain keys: a body whose keys nothing drives has them as sizes")
    check(sizing.size_values(body, {"key:Small": 1.0}) == {"Small": 1.0}, "plain keys: turned on")
    brush = reset_settings()
    brush.resize_from_object = body
    brush.resize_use_sizes = True
    check([item.name for item in brush.resize_sizes] == ["key:Small"], "plain keys: listed in the panel")
    bpy.ops.magic_fit.resize_pick(setting="key:Small", option=1)
    select_only(garments.values())
    check(operators.check_resize_ready(bpy.context) is None and operators.resize_key_name(bpy.context) == "Small",
          "plain keys: ready, named after the key")
    before = np.concatenate([resize.positions(obj) for obj in garments.values()])
    check(bpy.ops.magic_fit.resize() == {'FINISHED'}, "plain keys: resized")
    change = resizing.body_shapes(body, "", None, "Small").change(radius=brush.resize_radius, bridge=brush.resize_bridge)
    rigid = np.full(len(before), -1)
    rigid[-8:] = 0
    expected = change.apply(before, rigid=rigid, edges=garment_edges(garments.values()),
                            cover=garment_tris(garments.values()))
    got = np.concatenate([resize.positions(obj, "Small") for obj in garments.values()])
    check(np.abs(got - expected).max() < 1e-5, "plain keys: as resizing to the key ({:.2g} m off)".format(
        np.abs(got - expected).max()))


def test_sizes_operator():
    body, garments = resize.devkit_body()
    settings = reset_settings()
    settings.resize_from_object = body
    check(operators.check_resize_ready(bpy.context) == "Pick a To Body, or turn on Sizes or Use Shapekeys",
          "sizes: offered for a body with sizes")
    state = bpy.context.scene.ya_devkit_props.mannequin_state
    skull = body.data.shape_keys.key_blocks["Skull Crushers"]
    state.leg_size = "1"
    skull.value = 1.0  # as its driver sets it
    settings.resize_use_sizes = True
    check(properties.picked_of(settings.resize_sizes["leg_size"]) == {1.0}
          and properties.picked_of(settings.resize_sizes["chest_size"]) == {0.0},
          "sizes: turned on, they start from the body's")
    check(operators.check_resize_ready(bpy.context) == "The body shows these sizes now: pick others",
          "sizes: the same as now is nothing to do")
    state.leg_size = "0"
    skull.value = 0.0
    bpy.ops.magic_fit.resize_pick(setting="leg_size", option=0)
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=1)
    check(operators.check_resize_ready(bpy.context) is None and operators.resize_key_name(bpy.context) == "Medium",
          "sizes: ready, named after what changes")
    bpy.ops.magic_fit.resize_pick(setting="rue", option=1)
    check(operators.resize_key_name(bpy.context) == "Medium Rue", "sizes: named after every size that changes")

    before = {name: resize.positions(obj) for name, obj in garments.items()}
    keys_before, settings_before = key_states(body), devkit_state()
    check(bpy.ops.magic_fit.resize() == {'FINISHED'}, "sizes: resized")
    check(key_states(body) == keys_before and devkit_state() == settings_before,
          "sizes: neither the body nor the devkit was switched")

    # As before: a copy of the body without its drivers, its keys set by hand.
    copy = body.copy()
    copy.data = body.data.copy()
    copy.data.shape_keys.animation_data_clear()
    bpy.context.scene.collection.objects.link(copy)
    blocks = copy.data.shape_keys.key_blocks
    blocks["MEDIUM"].value = blocks["Rue"].value = blocks["Rue/Follow"].value = 1.0
    blocks["- Squeeze"].mute = True
    shape_change = resizing.body_shapes(body, "", copy, "").change(radius=settings.resize_radius,
                                                                   bridge=settings.resize_bridge)
    rigid = np.full(sum(len(co) for co in before.values()), -1)
    rigid[-8:] = 0
    expected = shape_change.apply(np.concatenate(list(before.values())), rigid=rigid,
                                  edges=garment_edges(garments.values()),
                                  cover=garment_tris(garments.values()))
    got = np.concatenate([resize.positions(obj, "Medium Rue") for obj in garments.values()])
    check(np.abs(got - expected).max() < 1e-5, "sizes: as resizing to a hand-set copy ({:.2g} m off)".format(
        np.abs(got - expected).max()))
    suit = garments["Suit"]
    check(suit.data.shape_keys.key_blocks["Medium Rue"].value == 1.0, "sizes: one size is shown")

    # Several at once: Shift-click picks more. The suit shows Medium Rue now, but each starts from its own shape.
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=2, extend=True)
    picks = operators.resize_sizes(settings)
    check([size.name for size in picks.changed] == ["Medium Rue", "Small Rue"]
          and operators.check_resize_ready(bpy.context) is None, "several: every combination of the values picked")
    check(bpy.ops.magic_fit.resize() == {'FINISHED'}, "several: resized")
    blocks = suit.data.shape_keys.key_blocks
    check([block.name for block in blocks] == ["Basis", "Medium Rue", "Small Rue"],
          "several: a key per size, the one made before kept")
    small = resizing.body_shapes(body, "", None, "", 'AUTO', sizing.size_values(body, picks.changed[1].values))
    expected = small.change(radius=settings.resize_radius, bridge=settings.resize_bridge).apply(
        np.concatenate(list(before.values())), rigid=rigid, edges=garment_edges(garments.values()),
        cover=garment_tris(garments.values()))
    got = np.concatenate([resize.positions(obj, "Small Rue") for obj in garments.values()])
    check(np.abs(got - expected).max() < 1e-5, "several: from the clothing's own shape, not the size it shows "
                                               "({:.2g} m off)".format(np.abs(got - expected).max()))

    part = resize.devkit_part(body)
    piercing = resize.devkit_piercing(part)
    select_only(list(garments.values()) + [part, piercing])
    check(bpy.ops.magic_fit.resize() == {'FINISHED'} and part.data.shape_keys.key_blocks.get("Medium Rue") is None
          and [block.name for block in piercing.data.shape_keys.key_blocks] == ["Basis", "Rue"],
          "several: a body part selected along isn't resized, nor a piercing following it")

    settings.resize_to_object = copy
    picks = operators.resize_sizes(settings)
    check(picks is not None and all(setting.kind == 'KEY' for setting in picks.settings),
          "sizes: a To body nothing drives has its keys as sizes")
    settings.resize_to_object = None
    settings.resize_use_sizes = False
    check(operators.resize_sizes(settings) is None, "sizes: off")


def test_reused_keys():
    body, garments = resize.devkit_body()
    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_use_sizes = True
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=1)
    select_only(garments.values())
    suit = garments["Suit"]
    bpy.ops.magic_fit.resize()
    block = suit.data.shape_keys.key_blocks["Medium"]
    made = resize.positions(suit, "Medium")
    bridge_made = resize.positions(garments["Bridge"], "Medium")
    record = resizing.resized_keys(suit)["Medium"]
    check(record["label"] == "Medium" and record["count"] == len(suit.data.vertices) and record["mix"] == {},
          "records: what the key was made from")
    check(resizing.key_state(suit, "Medium", record["inputs"]) == (block, 'FRESH'), "records: fresh")
    bpy.ops.magic_fit.resize()
    check(np.array_equal(resize.positions(suit, "Medium"), made) and len(suit.data.shape_keys.key_blocks) == 2,
          "again: the key made from the same shapes is kept, not made twice")

    settings.resize_radius = 0.012
    bpy.ops.magic_fit.resize()
    remade = resize.positions(suit, "Medium")
    check(not np.array_equal(remade, made) and len(suit.data.shape_keys.key_blocks) == 2,
          "changed: made again in place when the options change")
    # Fixed by hand, then the options change: the fix stays.
    fixed = remade.copy()
    fixed[:, 1] -= 0.001
    suit.data.shape_keys.key_blocks["Medium"].data.foreach_set("co", fixed.astype(np.float32).ravel())
    settings.resize_radius = 0.01
    bpy.ops.magic_fit.resize()
    check(np.allclose(resize.positions(suit, "Medium"), fixed, atol=1e-6), "edited: a key fixed by hand is kept")
    check(np.array_equal(resize.positions(garments["Bridge"], "Medium"), bridge_made),
          "edited: the other meshes' keys were made again, as at first")


def test_fresh_keys_follow_neighbours():
    # Bridge Creases blends each point's crease-free share over the points around it, of every mesh: a key made
    # alone is made again with the meshes lying close to it. Without it, Keep Close and skin, the others don't count.
    body, garments = resize.build()
    suit, bridge = garments["Suit"], garments["Bridge"]
    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_use_keys = True
    settings.resize_to_key = "Small"
    settings.resize_keep_close = False
    for amount in (resizing.BRIDGE_RADIUS, 0.0):
        settings.resize_bridge = amount
        for obj in (suit, bridge):
            resizing.remove_resized_keys(obj)
        api.resize_meshes([suit], [None], api.Job(settings), ["Sized"])
        runs, _notes = api.resize_meshes([suit, bridge], [None], api.Job(settings), ["Sized"])
        together = resize.positions(suit, "Sized")
        for obj in (suit, bridge):
            resizing.remove_resized_keys(obj)
        api.resize_meshes([suit, bridge], [None], api.Job(settings), ["Sized"])
        check((runs[0].made, runs[0].kept) == ((2, 0) if amount else (1, 1))
              and np.abs(together - resize.positions(suit, "Sized")).max() < 1e-6,
              "fresh with others: the suit's key made alone is {:s} with the bridge sheet, Bridge Creases {:g} "
              "({:d} made, {:d} kept), as made with it from the start".format(
                  "made again" if amount else "kept", amount, runs[0].made, runs[0].kept))
    # Only meshes within Bridge Creases' reach count: one far off, resized along, leaves the suit's key as it is.
    settings.resize_bridge = resizing.BRIDGE_RADIUS
    for obj in (suit, bridge):
        resizing.remove_resized_keys(obj)
    far = bridge.copy()
    far.data = bridge.data.copy()
    far.name = "Far"
    far.location.x += 5.0
    bpy.context.scene.collection.objects.link(far)
    bpy.context.view_layer.update()
    api.resize_meshes([suit], [None], api.Job(settings), ["Sized"])
    runs, _notes = api.resize_meshes([suit, far], [None], api.Job(settings), ["Sized"])
    check((runs[0].made, runs[0].kept) == (1, 1),
          "fresh with others: a mesh 5 m off leaves the suit's key as it is ({:d} made, {:d} kept)".format(
              runs[0].made, runs[0].kept))
    bpy.data.objects.remove(far)


def test_kept_shared():
    # The last resize's Shared (api._kept) is used again when only what its key leaves out changes (a mesh made
    # Rigid, faces drawn with the skin material): the keys come out as a fresh run makes them.
    body, garments = resize.build()
    suit, bridge = garments["Suit"], garments["Bridge"]
    meshes = [suit, bridge]
    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_use_keys = True
    settings.resize_to_key = "Small"

    def run():
        # Every key made anew, so what's compared is what the Shared gives, not which keys are kept.
        for obj in meshes:
            resizing.remove_resized_keys(obj)
        api.resize_meshes(meshes, [None], api.Job(settings), ["Sized"])
        return [resize.positions(obj, "Sized") for obj in meshes]

    def make_rigid():
        bridge.magic_fit_transfer.rigid = True

    def draw_skin():
        suit.data.materials.append(bpy.data.materials.new(resize.SKIN_MATERIAL))

    api.clear_cache()
    before = run()
    for how, change in (("the bridge made Rigid", make_rigid), ("the suit drawn with skin", draw_skin)):
        kept = api._kept[1]
        change()
        again = run()
        reused = api._kept[1] is kept
        api.clear_cache()
        fresh = run()
        check(reused and not all(np.array_equal(a, b) for a, b in zip(before, again))
              and all(np.array_equal(a, b) for a, b in zip(again, fresh)),
              "kept Shared, {:s}: used again ({!s}), the keys changed, as a fresh run makes them ({:.1e} m off)".format(
                  how, reused, max(float(np.abs(a - b).max()) for a, b in zip(again, fresh))))
        before = fresh
    api.clear_cache()


def test_fresh_keys_follow_other_rigid():
    # With Keep Close, a mesh's key depends on the other meshes' rigid parts (Keep Covered pushes it out over where
    # they end up): another mesh made Rigid makes it again, as a fresh run makes it.
    body, garments = resize.build()
    suit, bridge = garments["Suit"], garments["Bridge"]
    meshes = [suit, bridge]
    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_use_keys = True
    settings.resize_to_key = "Small"
    job = api.Job(settings)
    check(job.keep_close, "other rigid: Keep Close is on by default")

    def made():
        return api.resize_meshes(meshes, [None], api.Job(settings), ["Sized"])[0][0].made

    first, again = made(), made()
    bridge.magic_fit_transfer.rigid = True
    remade = made()
    kept = resize.positions(suit, "Sized")
    for obj in meshes:
        resizing.remove_resized_keys(obj)
    made()
    fresh = resize.positions(suit, "Sized")
    check((first, again, remade) == (2, 0, 2) and np.array_equal(kept, fresh),
          "other rigid: made {}, kept {}, made again {} once the bridge is Rigid, as a fresh run ({:.1e} m off)".format(
              first, again, remade, float(np.abs(kept - fresh).max())))
    bridge.magic_fit_transfer.rigid = False
    for obj in meshes:
        resizing.remove_resized_keys(obj)
    api.clear_cache()


def test_fresh_keys_follow_matching():
    # For two bodies, what matches them besides their shapes counts too: their triangles, the UV maps matching them
    # and the parts their groups tell for a match by shape. One body's sizes and keys go by its positions alone, so
    # keys made before this counted stay as they are.
    body, garments = resize.build()
    suit = garments["Suit"]
    settings = reset_settings()
    settings.resize_use_keys = True
    settings.resize_to_key = "Small"

    def made():
        return api.resize_meshes([suit], [None], api.Job(settings), ["Sized"])[0][0].made

    def remade(how, change):
        first, again = made(), made()
        change()
        check((first, again, made()) == (1, 0, 1), "fresh, {:s}: made, kept, made again once changed".format(how))
        resizing.remove_resized_keys(suit)

    coarse = resize.coarse_body()
    settings.resize_from_object = coarse
    settings.resize_to_object = body

    def shift_uvs():
        layer = body.data.uv_layers.active
        uv = np.empty(len(layer.data) * 2, dtype=np.float32)
        layer.data.foreach_get("uv", uv)
        layer.data.foreach_set("uv", uv + np.float32(0.0001))
    remade("by UV map, the To body's UV map moved", shift_uvs)

    def turn_triangles(obj=coarse):
        import bmesh
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method='ALTERNATE')
            bm.to_mesh(obj.data)
        finally:
            bm.free()
        obj.data.update()
    remade("by UV map, the From body's quads split the other way", turn_triangles)

    plain = resize.coarse_body("Plain Body", uv=None)
    co = resize.positions(plain)
    hand = co[:, 0] < -0.152
    thigh = (co[:, 2] < -0.13) & (np.abs(co[:, 0]) > 0.02) & (np.abs(co[:, 0]) < 0.1)
    add_group(plain, "Spine", ~hand)
    add_group(plain, "LeftHand", hand)
    add_group(plain, "LeftThigh", thigh & (co[:, 0] < 0.0))
    add_group(plain, "RightThigh", thigh & (co[:, 0] > 0.0))
    settings.resize_from_object = plain
    settings.resize_match = 'SHAPE'

    def rename_hand():
        plain.vertex_groups["LeftHand"].name = "Rest"
    remade("by shape, the From body's hand group renamed", rename_hand)
    # Auto goes by shape for a body without a UV map.
    settings.property_unset("resize_match")

    def name_hand():
        plain.vertex_groups["Rest"].name = "LeftHand"
    remade("by shape on Auto, the From body's hand group named again", name_hand)

    settings.resize_from_object = body
    settings.resize_to_object = None

    first, again = made(), made()
    turn_triangles(body)
    check((first, again, made()) == (1, 0, 0),
          "fresh, vertex by vertex: the body's quads split the other way leave the key as it is")
    resizing.remove_resized_keys(suit)


def test_resize_collection():
    body, garments = resize.devkit_body()
    part = resize.devkit_part(body)
    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_use_sizes = True
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=0)
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=1, extend=True)
    bpy.ops.magic_fit.resize_pick(setting="rue", option=1)
    collection = bpy.data.collections.new("Outfit")
    bpy.context.scene.collection.children.link(collection)
    for obj in list(garments.values()) + [part, body]:
        collection.objects.link(obj)
    # The model's copy of the devkit's Torso.
    devkit = resize.devkit_part(body, "0.1 Torso")
    _export, skin, _stud = resize.export_copies(devkit, resize.devkit_piercing(devkit), collection)
    sizes = api.picked_sizes()
    check([(size.name, size.now) for size in sizes] == [("Large Rue", False), ("Medium Rue", False)],
          "api: the sizes picked ({!s})".format(sizes))
    substituted = api.resize_collection(collection, substitute=True)
    check(api.VERSION >= 3 and [sized.substitutes for sized in substituted] == [{skin: devkit}] * 2
          and all(skin not in sized.keys for sized in substituted) and skin.data.shape_keys is None
          and devkit in substituted[1].parts, "api: with substitute, the skin's copy is exported as the devkit's "
                                              "Torso instead, not resized")
    check(substituted[1].notes.count("'0.1 c0201b0001_bibo' is exported as the devkit's '0.1 Torso'") == 1,
          "api: ...said once ({!s})".format(substituted[1].notes))
    results = api.resize_collection(collection)
    check([result.name for result in results] == ["Large Rue", "Medium Rue"], "api: a result per size")
    medium = results[1]
    check(set(medium.keys) == set(garments.values()) | {skin} and part in medium.parts and body not in medium.parts
          and not medium.substitutes, "api: clothing resized, the skin's copy too, the body part set, the body left "
                                      "out")
    # Its keys the torso's settings drive are worked out; the others take the body's values by name.
    check(medium.parts.get(part) == {"MEDIUM": 1.0, "Rue": 1.0, "- Squeeze": 0.0, "Rue/Follow": 1.0},
          "api: the part's keys at the size")
    suit = garments["Suit"]
    blocks = suit.data.shape_keys.key_blocks
    check([block.value for block in blocks][1:] == [0.0, 0.0], "api: the clothing shows its own shape still")
    part_keys = part.data.shape_keys
    torso = bpy.context.scene.ya_devkit_props.torso_state
    drivers_before = [curve.mute for curve in part_keys.animation_data.drivers]
    states_before = key_states(part), key_states(suit), torso_state()
    body_before = devkit_state()
    with medium.shown():
        check(blocks[medium.keys[suit]].value == 1.0 and blocks[results[0].keys[suit]].value == 0.0,
              "shown: the clothing's key for the size on")
        check(torso.chest_size == "1" and torso.rue and devkit_state() == body_before,
              "shown: the settings the part follows switched to the size, the body's not")
        check(part_keys.key_blocks["MEDIUM"].value == 1.0 and part_keys.key_blocks["Rue"].value == 1.0
              and not any(curve.mute for curve in part_keys.animation_data.drivers),
              "shown: the part's driven keys follow their drivers")
        check(part_keys.key_blocks["Rue/Follow"].value == 1.0 and part_keys.key_blocks["- Squeeze"].value == 0.0,
              "shown: its keys nothing drives set as the body's")
        evaluated = suit.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        co = np.empty(len(evaluated.vertices) * 3)
        evaluated.vertices.foreach_get("co", co)
        check(np.allclose(co.reshape(-1, 3), resize.positions(suit, medium.keys[suit]), atol=1e-6),
              "shown: what an export reads is the size")
    check((key_states(part), key_states(suit), torso_state()) == states_before
          and [curve.mute for curve in part_keys.animation_data.drivers] == drivers_before,
          "shown: everything put back afterwards")
    try:
        with medium.shown():
            raise RuntimeError("export failed")
    except RuntimeError:
        pass
    check((key_states(part), key_states(suit), torso_state()) == states_before, "shown: put back after an error too")

    again = api.resize_collection(list(garments.values()) + [part], [{"chest_size": 2}, {"chest_size": 0}])
    check([(result.name, result.size.now) for result in again] == [("Small", False), ("Large", True)]
          and all(name is None for name in again[1].keys.values())
          and again[1].parts == {part: {"- Squeeze": part_keys.key_blocks["- Squeeze"].value}},
          "api: sizes given, the one the body shows kept as it is, but for the part's shared sliders, synced "
          "({!s}, {!s})".format(again, again[1].parts))
    check(sum(1 for block in blocks if block.name == "Small") == 1, "api: the key for the size given")


def evaluated_weight(obj, group):
    """The weight of the first vertex of ``obj`` in its vertex group ``group``, after its modifiers."""
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    index = obj.vertex_groups[group].index
    return next((element.weight for element in mesh.vertices[0].groups if element.group == index), 0.0)


def evaluated_positions(obj):
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def driver_mutes(obj):
    return [curve.mute for curve in obj.data.shape_keys.animation_data.drivers]


def test_shown_switches_state():
    """Exporting the devkit's parts in place of a model's copies: showing a size switches the settings they follow."""
    body, garments = resize.devkit_body()
    part = resize.devkit_part(body, "0.1 Torso")
    piercing = resize.devkit_piercing(part)
    # As the devkit's collections: Chest and Hands in a collection of the devkit's.
    devkit, chest, hands = (bpy.data.collections.new(name) for name in ("Devkit", "Chest", "Hands"))
    bpy.context.scene.collection.children.link(devkit)
    devkit.children.link(chest)
    devkit.children.link(hands)
    for obj in (part, piercing):
        bpy.context.scene.collection.objects.unlink(obj)
        chest.objects.link(obj)
    _export, skin, stud = resize.export_copies(part, piercing)
    # Body parts of the model's own: following settings that can't be set (their add-on isn't running), and
    # following the From body's settings.
    gone = resize.devkit_part(body, "0.4 Gone", group="gone_state")
    copied = resize.devkit_part(body, "0.5 Copied", group="mannequin_state")
    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_use_sizes = True
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=1)
    bpy.ops.magic_fit.resize_pick(setting="rue", option=1)
    meshes = list(garments.values()) + [skin, stud, gone, copied]
    check(not api.Resizer(meshes).substitutes, "state: no substitutes without asking")
    resizer = api.Resizer(meshes, substitute=True)
    check(resizer.substitutes == {skin: part, stud: piercing} and set(resizer.parts) == {gone, copied}
          and set(resizer.clothing) == set(garments.values()),
          "state: the copies stand for the devkit's parts, neither resized nor body parts")
    sized = resizer.resize(resizer.sizes[0])
    check(sized.name == "Medium Rue" and skin not in sized.keys and stud not in sized.keys
          and sized.substitutes == resizer.substitutes and part in sized.parts, "state: resized")
    gone_note = ("'0.4 Gone' can't be switched to the sizes: 'ya_devkit_props.gone_state.chest_size' can't be set "
                 "(is the devkit's script running?). Only the shape keys Magic Fit works out are set, its modifiers "
                 "stay as they are")
    check(sized.notes == ["'0.1 c0201b0001_bibo' is exported as the devkit's '0.1 Torso'",
                          "'1.0 c0201b0001_piercings' is exported as the devkit's '1.0 Piercing B'", gone_note],
          "state: the matches and a part that can't be switched said ({!s})".format(sized.notes))
    check(resizer.resize(resizer.sizes[0]).notes == [], "state: ...once")

    torso = bpy.context.scene.ya_devkit_props.torso_state
    view_layer = bpy.context.view_layer
    outer = view_layer.layer_collection.children[devkit.name]
    layer, hands_layer = outer.children[chest.name], outer.children[hands.name]
    modifier = part.modifiers["Rue Weights"]
    blocks, stud_blocks = part.data.shape_keys.key_blocks, piercing.data.shape_keys.key_blocks
    piercing_at = evaluated_positions(piercing)

    def state():
        return (torso_state(), devkit_state(), key_states(part), key_states(piercing), key_states(gone),
                key_states(copied), driver_mutes(part), driver_mutes(gone), driver_mutes(copied),
                modifier.show_viewport, [(each.exclude, each.hide_viewport) for each in (outer, layer, hands_layer)],
                part.hide_viewport, piercing.hide_viewport,
                piercing.hide_get() if piercing.name in view_layer.objects else None)

    for hidden in ("shown", "excluded", "hidden", "excluded around"):
        if hidden == "excluded":
            layer.exclude = True
        elif hidden == "hidden":
            layer.hide_viewport = True
            part.hide_viewport = True
            piercing.hide_set(True)
        else:
            hands_layer.exclude = True
            outer.exclude = True
        before = state()
        with sized.shown():
            check(torso.chest_size == "1" and torso.rue and devkit_state() == before[1],
                  "state ({:s}): the Torso's settings switched, the body's not".format(hidden))
            check(blocks["MEDIUM"].value == 1.0 and blocks["Rue"].value == 1.0 and not any(driver_mutes(part)),
                  "state ({:s}): its keys follow their drivers".format(hidden))
            weight = evaluated_weight(part, resize.WEIGHT_GROUP)
            check(modifier.show_viewport and abs(weight - resize.RUE_WEIGHT) < 1e-6,
                  "state ({:s}): ...and its weights, Rue's ({:.3f})".format(hidden, weight))
            moved = evaluated_positions(piercing) - piercing_at
            check(stud_blocks["Rue"].value == 1.0 and np.allclose(moved, (0.0, -resize.PIERCING_RUE, 0.0), atol=1e-6),
                  "state ({:s}): Piercing B follows the Torso".format(hidden))
            check(not layer.exclude and not layer.hide_viewport and part.visible_get() and piercing.visible_get(),
                  "state ({:s}): the substitutes shown".format(hidden))
            hand = [(obj.data.shape_keys.key_blocks["MEDIUM"].value, obj.data.shape_keys.key_blocks["Rue"].value,
                     all(curve.mute for curve in obj.data.shape_keys.animation_data.drivers
                         if curve.data_path.split('"')[1] in ("MEDIUM", "Rue"))) for obj in (gone, copied)]
            check(hand == [(1.0, 1.0, True)] * 2, "state ({:s}): parts that can't be switched set by hand ({!s})".format(
                hidden, hand))
        check(state() == before, "state ({:s}): everything put back".format(hidden))
        try:
            with sized.shown():
                raise RuntimeError("export failed")
        except RuntimeError:
            pass
        check(state() == before, "state ({:s}): ...after an error too".format(hidden))
        outer.exclude = hands_layer.exclude = layer.exclude = False
        layer.hide_viewport = part.hide_viewport = False
        piercing.hide_set(False)

    # The devkit's callbacks: a Masc chest turns Lavabod off (a setting the size doesn't name), and it comes back.
    torso.lavabod = True
    torso.chest_size = "2"
    # (Without the parts whose settings can't be read: a size that doesn't name them all can't be worked out.)
    meshes = list(garments.values()) + [skin, stud]
    masc = api.Resizer(meshes, [{"chest_size": 3, "rue": 1}], substitute=True).resize({"chest_size": 3, "rue": 1})
    before = state()
    with masc.shown():
        check(torso.chest_size == "3" and not torso.lavabod and torso.rue, "state: a Masc chest without Lavabod")
    check(state() == before and torso.lavabod and torso.chest_size == "2",
          "state: Lavabod and its chest back afterwards")
    torso.lavabod = False
    torso.chest_size = "0"

    # A size of settings the Resizer's sizes don't name switches them too.
    chests = api.Resizer(meshes, [{"chest_size": 1}], substitute=True)
    with chests.resize({"rue": 1, "buff": 1}).shown():
        check(torso.rue and torso.buff and blocks["Rue"].value == 1.0 and blocks["Buff"].value == 1.0,
              "state: a size given afterwards switched too")
    check(not torso.rue and not torso.buff, "state: ...and back")

    # From the Torso, whose settings are never switched: Piercing B can't follow it, so its copy is resized.
    settings.resize_from_object = part
    stuck = api.Resizer(meshes + [piercing], [{"chest_size": 1, "rue": 1}], substitute=True)
    check(stud in stuck.clothing and piercing in stuck.clothing and not stuck.substitutes,
          "state: a part following only a From body's settings is resized as before ({!s})".format(stuck.substitutes))
    settings.resize_from_object = body


def test_resize_collection_as_is():
    """The size the body shows exports the clothing as it fits the body, also while it shows another size."""
    body, garments = resize.devkit_body()
    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_use_sizes = True
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=0)
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=1, extend=True)
    suit = garments["Suit"]

    def evaluated():
        bpy.context.view_layer.update()
        mesh = suit.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        co = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        return co.reshape(-1, 3)

    own = evaluated()
    large, medium = api.resize_collection(list(garments.values()))
    check(large.size.now and large.keys[suit] is None and medium.keys[suit] is not None,
          "as is: the size the body shows keeps the clothing as it is")
    blocks = suit.data.shape_keys.key_blocks
    # Looking at a size, as the Resize button leaves one size on.
    blocks[medium.keys[suit]].value = 1.0
    large, medium = api.resize_collection(list(garments.values()))
    before = key_states(suit)
    with large.shown():
        check(np.allclose(evaluated(), own, atol=1e-6) and blocks[medium.keys[suit]].value == 0.0,
              "as is: shown as it fits the body, not the size it shows")
    check(key_states(suit) == before, "as is: the size it shows put back afterwards")
    with medium.shown():
        check(np.allclose(evaluated(), resize.positions(suit, medium.keys[suit]), atol=1e-6),
              "as is: the other size still shows its key")


def test_resizer():
    """A size at a time (api.Resizer) makes the keys resize_collection makes."""
    body, garments = resize.devkit_body()
    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_use_sizes = True
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=1)
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=2, extend=True)
    bpy.ops.magic_fit.resize_pick(setting="rue", option=1)
    part = resize.devkit_part(body)
    meshes = list(garments.values()) + [part]
    resizer = api.Resizer(meshes)
    names = [size.name for size in resizer.sizes]
    check(names == [size.name for size in api.picked_sizes()] == ["Medium Rue", "Small Rue"]
          and resizer.parts == [part] and set(resizer.clothing) == set(garments.values()),
          "resizer: the sizes picked, the body part left out")
    progress = []
    one = [resizer.resize(size, progress=progress.append) for size in resizer.sizes]
    check(progress and progress[-1] == 1.0 and all(0.0 <= done <= 1.0 for done in progress), "resizer: progress")

    def made(results):
        return {(sized.name, obj.name): resize.positions(obj, name)
                for sized in results for obj, name in sized.keys.items() if name is not None}
    first = made(one)
    for obj in garments.values():
        for name in resizing.resized_keys(obj):
            obj.shape_key_remove(obj.data.shape_keys.key_blocks[name])
        del obj.data.shape_keys[resizing.RECORD]
    together = api.resize_collection(meshes)
    again = made(together)
    check(set(first) == set(again) and len(first) == 2 * len(garments)
          and max(float(np.abs(first[key] - again[key]).max()) for key in first) < 1e-6
          and [sized.parts == other.parts for sized, other in zip(one, together)] == [True, True],
          "resizer: the keys and body part values resize_collection gives")
    small = resizer.resize({"chest_size": 2, "rue": 1})
    check(small.name == "Small Rue" and small.keys == together[1].keys, "resizer: a size given as values, kept")
    check(api.VERSION >= 2, "resizer: VERSION 2 has it")


def slider_body():
    """The devkit body (see resize.devkit_body) with sliders: '- Squeeze' (at 0.3, muted past the Large chest),
    '- Push-Up', 'Far' (moving only the chest's right edge, at 0.4) and '- Nip Nops' (a band of the chest, at 1),
    keys nothing drives; and a game key
    'shpx_test'. Returns the body."""
    body, _garments = resize.devkit_body()
    large, _small, _quads = resize.body_shapes()
    x, z = large[:, :1], large[:, 2:]
    front = np.array((0.0, -1.0, 0.0))
    shapes = {
        "- Push-Up": large + 0.006 * (x / 0.17) ** 2 * front + 0.003 * np.clip(z / 0.1, 0.0, 1.0) * (0.0, 0.0, 1.0),
        "Far": large + 0.01 * np.clip((x - 0.12) / 0.05, 0.0, 1.0) * front,
        "shpx_test": large + 0.005 * front,
        "- Nip Nops": large + 0.003 * ((x > 0.04) & (x < 0.07)) * front,
    }
    for name, co in shapes.items():
        block = body.shape_key_add(name=name, from_mix=False)
        block.data.foreach_set("co", np.asarray(co).astype(np.float32).ravel())
        block.value = 0.0
    keys = body.data.shape_keys
    keys.key_blocks["Far"].value = 0.4
    keys.key_blocks["- Nip Nops"].value = 1.0
    # (The plain body's own key, muted: muted keys aren't sliders.)
    keys.key_blocks["Small"].mute = True
    resize.drive(keys, "- Push-Up", 'mute', "size != 0", (("size", "chest_size"),))
    bpy.context.view_layer.update()
    return body


def mod_body(body, values, keep=None, offset=(0.0, 0.0, 0.0), name="Mod Body"):
    """A mesh of ``body``'s shape with its keys at ``values`` (like a body mod exported from the devkit), without
    keys, with only the vertices ``keep`` says (a function of their positions) and their faces."""
    co = resizing._transform(resizing.rest_shape(body, values), body.matrix_world) + np.asarray(offset)
    faces = [tuple(polygon.vertices) for polygon in body.data.polygons]
    kept = np.ones(len(co), dtype=bool) if keep is None else keep(co)
    faces = [face for face in faces if kept[list(face)].all()]
    used = np.unique(np.concatenate([np.asarray(face) for face in faces]))
    number = np.full(len(co), -1)
    number[used] = np.arange(len(used))
    return resize.mesh_object(name, co[used], [tuple(number[list(face)]) for face in faces])


def test_match_sliders():
    body = slider_body()
    keys = body.data.shape_keys
    check(sliders.sliders(body) == ["- Squeeze", "- Push-Up", "Far", "- Nip Nops"],
          "sliders: the keys nothing drives, not the game's ({!s})".format(sliders.sliders(body)))
    # (Its nipples aren't the body's: they aren't matched.)
    other = mod_body(body, {"- Squeeze": 0.7, "- Push-Up": 0.4, "- Nip Nops": 0.0}, keep=lambda co: co[:, 0] < 0.1)
    before = key_states(body)
    match = sliders.match_sliders(body, other)
    check(match.values == {"- Squeeze": 0.7, "- Push-Up": 0.4},
          "match: the mod's slider values found ({!s})".format(match.values))
    check("Far" not in match.sliders and set(match.sliders) == {"- Squeeze", "- Push-Up"},
          "match: a key moving nothing under the mod's body, or the nipples, stays as it is")
    odd = sliders.match_sliders(body, mod_body(body, {"- Squeeze": 0.66, "- Push-Up": 0.4}, name="Odd Body"))
    check(odd.values == {"- Squeeze": 0.66, "- Push-Up": 0.4},
          "match: odd values where round ones don't fit as well ({!s})".format(odd.values))
    check(match.gap < 1e-5 and match.gap_before > 1e-4,
          "match: the gap closed ({:.2g} m, was {:.2g} m)".format(match.gap, match.gap_before))
    check(key_states(body) == before, "match: nothing changed until applied")

    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_slider_body = other
    check(operators.check_match_sliders_ready(bpy.context) is None, "operator: ready")
    check(bpy.ops.magic_fit.match_sliders() == {'FINISHED'}, "operator: ran")
    check(abs(keys.key_blocks["- Squeeze"].value - 0.7) < 1e-6 and abs(keys.key_blocks["- Push-Up"].value - 0.4) < 1e-6
          and abs(keys.key_blocks["Far"].value - 0.4) < 1e-6, "operator: the body's sliders set")
    again = sliders.match_sliders(body, other)
    check(not again.values, "match: nothing to change once matched ({!s})".format(again.values))

    keys.key_blocks["- Squeeze"].value = 0.3
    keys.key_blocks["- Push-Up"].value = 0.0
    off = mod_body(body, {"- Squeeze": 0.7, "- Push-Up": 0.4}, offset=(0.0, -0.004, 0.0), name="Off Body")
    check(sliders.match_sliders(body, off).gap > operators.MAGIC_FIT_OT_match_sliders.FAR,
          "match: a body the sliders can't reach leaves a gap to warn of")
    away = mod_body(body, {}, offset=(1.0, 0.0, 0.0), name="Away Body")
    try:
        sliders.match_sliders(body, away)
        refused = None
    except resizing.ResizeError as error:
        refused = str(error)
    check(refused is not None and "doesn't lie on" in refused, "match: a body elsewhere is refused ({!s})".format(
        refused))
    settings.resize_slider_body = body
    check(operators.check_match_sliders_ready(bpy.context) is not None, "operator: not with the From body itself")

    bpy.context.scene.ya_devkit_props.mannequin_state.chest_size = "1"
    bpy.context.view_layer.update()
    check(sliders.sliders(body) == ["Far", "- Nip Nops"], "sliders: those of other sizes, muted, aren't ({!s})".format(
        sliders.sliders(body)))
    bpy.context.scene.ya_devkit_props.mannequin_state.chest_size = "0"
    bpy.context.view_layer.update()


def skin_copy(body, values, offset=(0.0, 0.0, 0.0), name="Mod Skin"):
    """A mod's skin: a copy of ``body``'s at the key values ``values`` (see mod_body), drawn with the game's skin
    material."""
    skin = mod_body(body, values, offset=offset, name=name)
    material = bpy.data.materials.get(resize.SKIN_MATERIAL) or bpy.data.materials.new(resize.SKIN_MATERIAL)
    skin.data.materials.append(material)
    return skin


def test_from_reading():
    sizes = [api.Size("A", {"s": 0.0}, now=True), api.Size("B", {"s": 1.0}), api.Size("C", {"s": 2.0})]

    def reading(fits, reached=(1.0, 1.0, 1.0), points=1000):
        return api.FromReading(sizes, fits, reached, points, [])
    alike = reading([0.001, 0.00105, 0.004])
    check(alike.verdict == 'CHOSEN' and alike.tied == [0, 1] and alike.size is sizes[0] and not alike.disagrees,
          "from reading: the size the body shows stays when another fits as well ({!r})".format(alike))
    other = reading([0.003, 0.001, 0.0011])
    check(other.verdict == 'CHOSEN' and other.size is sizes[1] and other.disagrees,
          "from reading: a size fitting clearly better, and the one shown disagrees ({!r})".format(other))
    unclear = reading([0.0025, 0.0018, 0.0021])
    check(unclear.verdict == 'UNCLEAR' and unclear.size is None and unclear.disagrees,
          "from reading: two sizes fitting about alike tell nothing, but the one shown fits worse than both "
          "({!r})".format(unclear))
    note = operators.from_size_note(unclear, bpy.data.objects.new("Some Body", None))
    check(note is not None and "at B or C better than as it is, A" in note,
          "from reading: the warning names both ({!s})".format(note))
    loose = reading([0.006, 0.004, 0.009])
    check(loose.verdict == 'LOOSE' and loose.size is sizes[1], "from reading: a loose fit still ranks the sizes")
    check(reading([0.02, 0.012, 0.02]).verdict == 'NO_READING'
          and reading([0.003, 0.001, 0.003], reached=(1.0, 0.3, 1.0)).verdict == 'NO_READING',
          "from reading: nothing read from skin far from every size, or mostly out of reach")
    few = reading([0.003, 0.001, 0.003], points=10)
    check(few.verdict == 'NO_SKIN' and few.size is None and not few.disagrees, "from reading: too little skin")


def test_read_from_size():
    body, garments = resize.devkit_body()
    state = bpy.context.scene.ya_devkit_props.mannequin_state
    settings = reset_settings()
    settings.resize_from_object = body
    # Made on Medium Rue; the body shows Large.
    skin = skin_copy(body, sizing.size_values(body, {"chest_size": 1, "rue": 1}))
    meshes = list(garments.values()) + [skin]
    before, settings_before = key_states(body), devkit_state()
    reading = api.read_from_size(meshes)
    check(key_states(body) == before and devkit_state() == settings_before, "read: nothing changed")
    size = reading.size
    check(reading.verdict == 'CHOSEN' and size is not None and size.values["chest_size"] == 1.0
          and size.values["rue"] == 1.0 and size.values["leg_size"] == 0.0 and not size.values["lavabod"],
          "read: the size the skin was made on ({!r}, {!s})".format(reading, size))
    check(reading.fits[reading.sizes.index(size)] < 1e-4 and reading.disagrees,
          "read: it fits, and the size the body shows disagrees")
    note = operators.from_size_note(reading, body)
    check(note is not None and "Medium" in note and "Rue" in note, "read: the warning names it ({!s})".format(note))

    select_only(meshes)
    check(operators.check_detect_from_ready(bpy.context) is None, "detect: ready")
    check(bpy.ops.magic_fit.resize_detect_from() == {'FINISHED'}, "detect: ran")
    check(state.chest_size == "1" and state.rue and state.leg_size == "0" and not state.lavabod,
          "detect: the From body switched to Medium Rue ({!s})".format(devkit_state()))
    bpy.context.view_layer.update()
    again = api.read_from_size(meshes)
    check(again.size is not None and again.size.now and not again.disagrees
          and operators.from_size_note(again, body) is None, "detect: then it agrees ({!r})".format(again))
    check(bpy.ops.magic_fit.resize_detect_from() == {'FINISHED'}
          and state.chest_size == "1" and state.rue, "detect: again, it stays")

    select_only(list(garments.values()))
    check(api.read_from_size(list(garments.values())).verdict == 'NO_SKIN'
          and bpy.ops.magic_fit.resize_detect_from() == {'CANCELLED'}, "detect: clothing without skin tells nothing")
    away = skin_copy(body, {}, offset=(0.0, -0.05, 0.0), name="Away Skin")
    check(api.read_from_size([away]).verdict == 'NO_READING', "detect: skin off the body tells nothing")
    settings.resize_from_object = None
    check(operators.check_detect_from_ready(bpy.context) == "Pick the From Body", "detect: needs the From body")
    for prop in ("chest_size", "leg_size", "rue", "buff", "lavabod", "alt_hips"):
        state.property_unset(prop)
    bpy.context.view_layer.update()

    # Resized from Large, which the skin disagrees with: warned of, resized all the same.
    settings.resize_from_object = body
    settings.resize_use_sizes = True
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=2)
    select_only(meshes)
    check(bpy.ops.magic_fit.resize() == {'FINISHED'} and skin.data.shape_keys.key_blocks.get("Small") is not None,
          "resize: from a size the skin disagrees with, still resized")


def test_set_from_size_then_resize():
    # Resized from Large to Small, which the clothing shows, then switched to the size its skin was made on: the next
    # resize starts from the clothing's own shape, as after Remove Resized Keys, not from the Small it showed.
    body, garments = resize.devkit_body()
    state = bpy.context.scene.ya_devkit_props.mannequin_state
    settings = reset_settings()
    settings.resize_from_object = body
    skin = skin_copy(body, sizing.size_values(body, {"chest_size": 1, "rue": 1}))
    meshes = list(garments.values()) + [skin]
    suit = garments["Suit"]
    own = resizing.rest_shape(suit)
    settings.resize_use_sizes = True
    bpy.ops.magic_fit.resize_pick(setting="chest_size", option=2)
    select_only(meshes)
    bpy.ops.magic_fit.resize()
    shown = resizing.rest_shape(suit)
    reading = api.read_from_size(meshes)
    failed = api.set_from_size(body, reading.size, reading.settings, meshes=meshes)
    check(not failed and state.chest_size == "1" and state.rue and np.abs(shown - own).max() > 0.001
          and np.abs(resizing.rest_shape(suit) - own).max() < 1e-6,
          "from size: switched to Medium Rue, the clothing shows its own shape again")
    # Rue/Follow, following the Rue key, sometimes read it before its driver set it: evaluated again, as by the next
    # redraw.
    body.data.shape_keys.update_tag()
    bpy.context.view_layer.update()
    select_only(meshes)
    bpy.ops.magic_fit.resize()
    chained = resizing.rest_shape(suit)
    bpy.ops.magic_fit.remove_resized_keys()
    bpy.ops.magic_fit.resize()
    fresh = resizing.rest_shape(suit)
    check(np.abs(chained - fresh).max() < 1e-6, "from size: then resized as after Remove Resized Keys ({:.3f} mm "
          "off)".format(1000 * np.abs(chained - fresh).max()))
    for prop in ("chest_size", "leg_size", "rue", "buff", "lavabod", "alt_hips"):
        state.property_unset(prop)
    bpy.context.view_layer.update()


def test_remove_resized_keys():
    body, garments = resize.build()
    suit, strap = garments["Suit"], garments["Strap A"]
    # A key of the suit's own, on at 0.5: Resize turns it off to show its keys, and it comes back.
    suit.shape_key_add(name="Basis", from_mix=False)
    mine = suit.shape_key_add(name="Mine", from_mix=False)
    co = resize.positions(suit) + (0.0, 0.0, 0.002)
    mine.data.foreach_set("co", co.astype(np.float32).ravel())
    mine.value = 0.5
    shown_before = resizing.rest_shape(suit)
    settings = reset_settings()
    settings.resize_from_object = body
    settings.resize_use_keys = True
    settings.resize_to_key = "Small"
    select_only([suit, strap])
    for name in ("Size A", "Size B"):
        settings.resize_key_name = name
        check(bpy.ops.magic_fit.resize() == {'FINISHED'}, "remove: resized to " + name)
    blocks = suit.data.shape_keys.key_blocks
    check([block.name for block in blocks] == ["Basis", "Mine", "Size A", "Size B"] and blocks["Mine"].value == 0.0
          and blocks["Size B"].value == 1.0, "remove: two keys made, the last shown")
    # Size A changed by hand.
    hand = resize.positions(suit, "Size A")
    hand[0] += (0.0, 0.0, 0.001)
    blocks["Size A"].data.foreach_set("co", hand.astype(np.float32).ravel())

    select_only([suit, strap, body])
    check(bpy.ops.magic_fit.remove_resized_keys() == {'FINISHED'}, "remove: ran")
    check([block.name for block in suit.data.shape_keys.key_blocks] == ["Basis", "Mine"]
          and [block.name for block in strap.data.shape_keys.key_blocks] == ["Basis"],
          "remove: only the keys Resize made are gone, those changed by hand too")
    check(resizing.resized_keys(suit) == {} and resizing.RECORD not in suit.data.shape_keys
          and resizing.RECORD not in strap.data.shape_keys, "remove: their records too")
    check(abs(suit.data.shape_keys.key_blocks["Mine"].value - 0.5) < 1e-6
          and np.abs(resizing.rest_shape(suit) - shown_before).max() < 1e-6,
          "remove: the mesh shows the shape it was resized from again")
    check([block.name for block in body.data.shape_keys.key_blocks] == ["Basis", "Small"],
          "remove: the body's keys stay")
    check(bpy.ops.magic_fit.remove_resized_keys() == {'FINISHED'}, "remove: nothing left to remove is fine")

    select_only([suit, strap])
    settings.resize_key_name = "Size A"
    check(bpy.ops.magic_fit.resize() == {'FINISHED'} and "Size A" in suit.data.shape_keys.key_blocks
          and len(resizing.resized_keys(suit)) == 1, "remove: resizing again makes the key again")
    # A key removed by hand leaves its record behind: Remove Keys clears it, so a key of that name made later
    # isn't taken for Resize's.
    suit.shape_key_remove(suit.data.shape_keys.key_blocks["Size A"])
    check(resizing.RECORD in suit.data.shape_keys and not resizing.resized_keys(suit),
          "remove: a key removed by hand leaves a record")
    select_only([suit])
    check(bpy.ops.magic_fit.remove_resized_keys() == {'FINISHED'} and resizing.RECORD not in suit.data.shape_keys,
          "remove: with no key left, the record goes")
    select_only([suit, strap])
    check(bpy.ops.magic_fit.resize() == {'FINISHED'} and len(resizing.resized_keys(suit)) == 1,
          "remove: resizing once more makes the key again")
    select_only([])
    check(not operators.MAGIC_FIT_OT_remove_resized_keys.poll(bpy.context), "remove: needs selected meshes")


def test_registered():
    check(hasattr(bpy.ops.magic_fit, "resize"), "the Resize operator is registered")
    settings = bpy.context.scene.body_fit_brush
    for prop in ("resize_from_object", "resize_from_key", "resize_to_object", "resize_to_key", "resize_match",
                 "resize_radius", "resize_bridge", "resize_rigid_size", "resize_keep_close", "resize_key_name",
                 "resize_use_keys", "resize_use_sizes", "resize_sizes"):
        check(prop in settings.bl_rna.properties, "setting: " + prop)
    check(hasattr(bpy.ops.magic_fit, "resize_pick") and hasattr(bpy.ops.magic_fit, "resize_sizes_read"),
          "the Sizes buttons are registered")
    check(api.VERSION >= 1 and callable(api.resize_collection) and callable(api.picked_sizes),
          "the API for other add-ons is there")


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
