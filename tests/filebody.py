"""A devkit file for Resize's To Body from a file (magic_fit/filebodies.py), like the RueXB devkit.

`write_devkit_file` saves a .blend whose body is Resize's test chest (resize.body_shapes), split at z = 0 into two
parts as the RueXB devkit's body is into TOP and BOTTOM parts: "-Bottom Part 0.0" and "-Top Part 0.0", both bent by
the armature "Skeleton", drawn with the game's skin material and UV mapped like the chest (resize.body_uvs), weighted
to j_kosi. Their shape keys are driven by custom properties of an object named Driver, as the devkit's are: Buff (on
both parts), Heels (the bottom's keys Heels at 1 and Cinderella at 2) and Nipple Extra (the top's Inverted at 1). The
file is saved with Buff on, its keys at 1 as their drivers would set them. The top part's object stands TOP_LIFT up,
its vertices as much lower, so it lies where it would. A third part like them, hidden ("-Decoy Part 0.0"), and a
hidden whole-body mesh ("Full Body", weighted to both thighs and both upper arms by the game's bone names) are in the
file too.

`joined_body` builds in the open scene what a user would make of it by hand: the two parts copied in and joined
("Joined", bottom first as their names sort), with the same keys driven by a Driver of its own.
"""

import math

import bpy
import numpy as np
from mathutils import Matrix

import resize

PARTS = ("-Bottom Part 0.0", "-Top Part 0.0")
DECOY = "-Decoy Part 0.0"
WHOLE = "Full Body"
# Where the parts split the chest's rows (both have that row).
SPLIT_ROW = len(resize.ZS) // 2
TOP_LIFT = 0.05
FRONT = np.array((0.0, -1.0, 0.0))


def turned():
    """A way to stand for the bottom part other than at the origin: lifted, moved and turned (about Z, then X), its
    vertices turned back, as a mesh imported with another up axis or moved in Object Mode."""
    return (Matrix.Translation((0.02, -0.01, 0.03)) @ Matrix.Rotation(math.radians(25.0), 4, 'Z')
            @ Matrix.Rotation(math.radians(10.0), 4, 'X'))


def _rows(name):
    return resize.ZS[:SPLIT_ROW + 1] if name == PARTS[0] else resize.ZS[SPLIT_ROW:]


def part_shapes(name):
    """World positions of a part's basis and of its keys ({key: positions}), and its quads."""
    co, quads = resize.grid(resize.XS, _rows(name), resize.body_front)
    x, z = co[:, :1], co[:, 2:]
    keys = {"Buff": co + 0.02 * x * (1.0, 0.0, 0.0)}
    if name == PARTS[0]:
        keys["Heels"] = co + 0.004 * np.clip(-z / 0.1, 0.0, 1.0) * FRONT
        keys["Cinderella"] = co + 0.006 * np.clip(-z / 0.1, 0.0, 1.0) * FRONT
    else:
        keys["Inverted"] = co - 0.001 * np.clip(z / 0.1, 0.0, 1.0) * FRONT
    return co, keys, quads


def driver_object(name="Driver", collection=None, buff=True):
    """The object whose custom properties drive the keys, as the RueXB devkit's Driver."""
    driver = bpy.data.objects.new(name, None)
    (collection or bpy.context.scene.collection).objects.link(driver)
    driver["Buff"] = buff
    driver["Heels"] = 0
    driver.id_properties_ui("Heels").update(min=0, max=3)
    driver["Nipple Extra"] = 0
    driver.id_properties_ui("Nipple Extra").update(min=0, max=2, description="0-Default Type 1-Inverted 2-Flatter")
    return driver


def drive_keys(keys, driver):
    """Drive the keys of ``keys`` (a Key) that are named so by ``driver``'s properties, as resize.driver_body does."""
    def read(curve, var_name, prop):
        var = curve.driver.variables.new()
        var.name = var_name
        var.type = 'SINGLE_PROP'
        var.targets[0].id_type = 'OBJECT'
        var.targets[0].id = driver
        var.targets[0].data_path = '["{:s}"]'.format(prop)
    blocks = keys.key_blocks
    if blocks.get("Buff") is not None:
        curve = blocks["Buff"].driver_add("value")
        curve.driver.type = 'AVERAGE'
        read(curve, "Buff", "Buff")
    for key, value in (("Heels", 1), ("Cinderella", 2)):
        if blocks.get(key) is not None:
            curve = blocks[key].driver_add("value")
            curve.driver.expression = "1 if Heels == {:d} else 0".format(value)
            read(curve, "Heels", "Heels")
    if blocks.get("Inverted") is not None:
        curve = blocks["Inverted"].driver_add("value")
        curve.driver.expression = "1 if Nipple_Extra == 1 else 0"
        read(curve, "Nipple_Extra", "Nipple Extra")


def skin_material():
    return bpy.data.materials.get(resize.SKIN_MATERIAL) or bpy.data.materials.new(resize.SKIN_MATERIAL)


def keyed_mesh(name, co, keys, quads, collection, offset=(0.0, 0.0, 0.0), matrix=None):
    """A mesh object ``name`` at ``offset`` (or standing as ``matrix`` says) whose vertices and keys (world positions
    ``co``, ``keys``) lie where they are given, with the chest's UV map, the skin material and every vertex in
    j_kosi; Buff on (1)."""
    matrix = Matrix.Translation(offset) if matrix is None else Matrix(matrix)
    inverse = np.array(matrix.inverted())

    def local(positions):
        return positions @ inverse[:3, :3].T + inverse[:3, 3]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(local(co).tolist(), [], np.asarray(quads).tolist())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.matrix_world = matrix
    resize.add_uvs(obj, resize.body_uvs(co))
    mesh.materials.append(skin_material())
    obj.vertex_groups.new(name="j_kosi").add(list(range(len(co))), 1.0, 'REPLACE')
    obj.shape_key_add(name="Basis", from_mix=False)
    for key, positions in keys.items():
        block = obj.shape_key_add(name=key, from_mix=False)
        block.data.foreach_set("co", local(positions).astype(np.float32).ravel())
        block.value = 1.0 if key == "Buff" else 0.0
    return obj


def _skeleton(collection):
    """An armature "Skeleton" with the bones j_kosi and j_sebo_a, in ``collection``."""
    data = bpy.data.armatures.new("Skeleton")
    obj = bpy.data.objects.new("Skeleton", data)
    scene = bpy.context.scene
    scene.collection.objects.link(obj)
    view_layer = bpy.context.view_layer
    active = view_layer.objects.active
    view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    for name, head, tail in (("j_kosi", (0.0, 0.0, -0.1), (0.0, 0.0, 0.0)),
                             ("j_sebo_a", (0.0, 0.0, 0.0), (0.0, 0.0, 0.1))):
        bone = data.edit_bones.new(name)
        bone.head, bone.tail = head, tail
    data.edit_bones["j_sebo_a"].parent = data.edit_bones["j_kosi"]
    bpy.ops.object.mode_set(mode='OBJECT')
    view_layer.objects.active = active
    scene.collection.objects.unlink(obj)
    collection.objects.link(obj)
    return obj


def _whole_body(collection):
    """A small mesh whose quadrants are weighted to both thighs and both upper arms, by the game's names."""
    co, quads = resize.grid(np.linspace(-0.2, 0.2, 9), np.linspace(-0.6, 0.6, 13), lambda x, z: 0.0 * x)
    mesh = bpy.data.meshes.new(WHOLE)
    mesh.from_pydata(co.tolist(), [], quads.tolist())
    obj = bpy.data.objects.new(WHOLE, mesh)
    collection.objects.link(obj)
    for name, (side, height) in (("j_ude_a_l", (1, 1)), ("j_ude_a_r", (-1, 1)), ("j_asi_a_l", (1, -1)),
                                 ("j_asi_a_r", (-1, -1))):
        members = np.flatnonzero((np.sign(co[:, 0]) == side) & (np.sign(co[:, 2]) == height))
        obj.vertex_groups.new(name=name).add(members.tolist(), 1.0, 'REPLACE')
    obj.hide_viewport = True
    return obj


def write_devkit_file(path, bottom=None):
    """Save the devkit file (see the module's text) to ``path``, made in a scene of its own that is removed again
    with all it held. ``bottom``: a matrix the bottom part's object stands as (its vertices where they'd be)."""
    before = {item.as_pointer() for item in bpy.data.all_ids}
    scene = bpy.data.scenes.new("Devkit")
    collection = scene.collection
    skeleton = _skeleton(collection)
    driver = driver_object(collection=collection)
    for name in PARTS + (DECOY,):
        co, keys, quads = part_shapes(PARTS[1] if name == DECOY else name)
        if name == DECOY:
            co, keys = co + (0.3, 0.0, 0.0), {key: positions + (0.3, 0.0, 0.0) for key, positions in keys.items()}
        obj = keyed_mesh(name, co, keys, quads, collection, (0.0, 0.0, TOP_LIFT) if name == PARTS[1] else (0, 0, 0),
                         bottom if name == PARTS[0] else None)
        obj.modifiers.new("Armature", 'ARMATURE').object = skeleton
        drive_keys(obj.data.shape_keys, driver)
        if name == DECOY:
            obj.hide_viewport = True
    _whole_body(collection)
    bpy.data.libraries.write(path, {scene}, fake_user=True)
    made = [item for item in bpy.data.all_ids if item.as_pointer() not in before]
    bpy.data.batch_remove(made)


def joined_body(name="Joined", driver=None, bottom=None):
    """The file's two parts as one mesh in the open scene, as a user would copy them in and join them (Ctrl+J into
    the bottom one, standing as ``bottom`` says when given, else at the origin), bottom first, with their UV maps,
    j_kosi, and their keys (Buff on), driven by ``driver`` (a new Driver when None). Returns (the mesh object, the
    driver)."""
    driver = driver or driver_object()
    cos, keys, quads, first = [], {}, [], 0
    shapes = [part_shapes(part) for part in sorted(PARTS)]
    names = []
    for _co, part_keys, _quads in shapes:
        names += [key for key in part_keys if key not in names]
    for co, part_keys, part_quads in shapes:
        cos.append(co)
        quads.append(np.asarray(part_quads) + first)
        for key in names:
            keys.setdefault(key, []).append(part_keys.get(key, co))
        first += len(co)
    obj = keyed_mesh(name, np.concatenate(cos), {key: np.concatenate(found) for key, found in keys.items()},
                     np.concatenate(quads), bpy.context.scene.collection, matrix=bottom)
    drive_keys(obj.data.shape_keys, driver)
    return obj, driver
