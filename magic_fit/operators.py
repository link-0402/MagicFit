# SPDX-License-Identifier: GPL-3.0-or-later

import math
import os
import time
import traceback

import bmesh
import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import intersect_line_line, intersect_line_plane

from . import (api, connecting, earring, easing, facedata, facing, filebodies, fitting, goals, hairing, hairlineup,
               hairrig, heeling, lineup, mending, moving, painting, pieces, refining, relaxing, resizing, restoring,
               sizing, skirting, sliders, sliding, smoothing, sourcebody, squishing, straighten, tabs)
from .cplus import rig as cplus_rig
from .properties import COMING_MODES, SQUISH_MODES, sync_sizes
from .robust_transfer import dependencies

# Cap on dabs per mouse event, so a fast flick can't stall the viewport.
MAX_DABS_PER_EVENT = 64
UNPOSED_MESSAGE = (
    "The mesh shows its rest pose: Straighten fixes what sags in the pose you see. Apply a Customize+ "
    "template (or scale the bones) first"
)


def check_ready(context, settings):
    """Return why the brush can't paint right now, or None when it can."""
    obj = context.object
    if obj is None or obj.type != 'MESH':
        return "The painted object must be a mesh"
    if settings.mode in COMING_MODES:
        return "{:s} weights come in a later version".format(COMING_MODES[settings.mode])
    if settings.mode == 'STRAIGHTEN':
        return _check_straighten_ready(obj, settings)
    if settings.mode == 'SKIRT':
        return check_skirt_ready(obj, settings)
    if settings.mode == 'HEELS':
        return check_heels_ready(obj, settings)
    if settings.mode == 'HAIR':
        return check_hair_ready(obj, settings)
    if settings.mode == 'FACE':
        return check_face_ready(obj, settings)
    if settings.mode == 'SMOOTH':
        return check_smooth_ready(obj, settings)
    if settings.mode == 'EARRING':
        return check_earring_ready(obj, settings)
    target = settings.target
    if target is None:
        return "Pick a target mesh to copy weights from"
    if target.type != 'MESH':
        return "The target must be a mesh"
    if target == obj:
        return "The target must be a different object"
    if not target.vertex_groups:
        return "Target '{:s}' has no vertex groups".format(target.name)
    if settings.group_mode == 'ACTIVE':
        group = obj.vertex_groups.active
        if group is None:
            return "No active vertex group"
        if group.lock_weight:
            return "Vertex group '{:s}' is locked".format(group.name)
        if target.vertex_groups.get(group.name) is None:
            return "Target has no vertex group '{:s}'".format(group.name)
    return None


def _check_straighten_ready(obj, settings):
    modifier = straighten.deforming_armature(obj)
    if modifier is None:
        return "Straighten needs an Armature modifier"
    armature = modifier.object
    bones = painting.deform_bone_names(obj)
    if not any(group.name in bones for group in obj.vertex_groups):
        return "No vertex group matches a bone of '{:s}'".format(armature.name)
    body = settings.target
    if body is None:
        return "Pick the body the mesh rests on"
    if body.type != 'MESH':
        return "The body must be a mesh"
    if body == obj:
        return "The body must be a different object"
    if settings.group_mode == 'ACTIVE':
        group = obj.vertex_groups.active
        if group is None:
            return "No active vertex group"
        if group.lock_weight:
            return "Vertex group '{:s}' is locked".format(group.name)
        if group.name not in bones:
            return "'{:s}' is not a deforming bone of '{:s}'".format(group.name, armature.name)
    return None


def check_skirt_ready(obj, settings):
    """Why ``obj`` can't get skirt weights with the brush settings, or None when it can."""
    modifier = straighten.deforming_armature(obj)
    if modifier is None:
        return "Skirt needs an Armature modifier"
    armature = modifier.object
    if not skirting.has_skirt_bones(armature):
        return "Armature '{:s}' has no skirt bones (j_sk_...)".format(armature.name)
    body = settings.target
    if settings.skirt_auto or settings.skirt_skin_weight > 0.0:
        if body is None:
            if settings.skirt_auto:
                return "Pick the body the skirt hangs around"
            return "Pick the body the skirt hangs around, or set Skin Weight to 0"
        if body.type != 'MESH':
            return "The body must be a mesh"
        if body == obj:
            return "The body must be a different object"
    if settings.group_mode == 'ACTIVE':
        group = obj.vertex_groups.active
        if group is None:
            return "No active vertex group"
        if group.lock_weight:
            return "Vertex group '{:s}' is locked".format(group.name)
        if group.name not in painting.deform_bone_names(obj):
            return "'{:s}' is not a deforming bone of '{:s}'".format(group.name, armature.name)
    return None


def check_heels_ready(obj, settings):
    """Why ``obj`` can't get heel weights with the brush settings, or None when it can."""
    modifier = straighten.deforming_armature(obj)
    if modifier is None:
        return "Heels needs an Armature modifier"
    armature = modifier.object
    if not heeling.has_foot_bones(armature):
        return "Armature '{:s}' has no foot bones (j_asi_c, j_asi_d)".format(armature.name)
    if settings.group_mode == 'ACTIVE':
        group = obj.vertex_groups.active
        if group is None:
            return "No active vertex group"
        if group.lock_weight:
            return "Vertex group '{:s}' is locked".format(group.name)
        if group.name not in painting.deform_bone_names(obj):
            return "'{:s}' is not a deforming bone of '{:s}'".format(group.name, armature.name)
    return None


def check_smooth_ready(obj, settings):
    """Why ``obj`` can't be smoothed with the brush settings, or None when it can."""
    smoothed = smoothing.smoothed_groups(obj)
    if not smoothed:
        modifier = straighten.deforming_armature(obj)
        if modifier is not None:
            return "No vertex group matches a bone of '{:s}'".format(modifier.object.name)
        return "The mesh has no vertex groups to smooth"
    if settings.group_mode == 'ACTIVE':
        group = obj.vertex_groups.active
        if group is None:
            return "No active vertex group"
        if group.lock_weight:
            return "Vertex group '{:s}' is locked".format(group.name)
        if group.index not in smoothed:
            return "'{:s}' is not a bone weight of '{:s}'".format(group.name, obj.name)
    elif all(obj.vertex_groups[index].lock_weight for index in smoothed):
        return "Every bone weight group of the mesh is locked"
    return None


def _hair_reference():
    """The hair reference data, or None when it can't be read."""
    try:
        return hairing.Reference.get()
    except (OSError, KeyError, ValueError):
        return None


def check_hair_ready(obj, settings):
    """Why the Hair brush can't paint ``obj``, or None when it can."""
    modifier = straighten.deforming_armature(obj)
    if modifier is None:
        return "Give the hair Hair Weights first: the brush needs its armature with the hair bones"
    race, number = hairing.object_skeleton(obj, settings)
    if number is None:
        return "Give the hair Hair Weights first, or pick its skeleton"
    reference = _hair_reference()
    if reference is None:
        return "The hair reference data (hair_reference.npz) is missing: reinstall the add-on"
    armature = modifier.object
    if hairing.uses_custom_rig(obj, settings):
        # The hair's own chains for the race, on the armature (not on a Customize+ rig of it).
        if not hairrig.has_rig(hairing.weighted_armature(obj), race):
            return "Give the hair Hair Weights first"
    else:
        if number and not reference.has_skeleton(race, number):
            return "{:s} has no hair skeleton {:s}".format(hairing.RACE_NAMES[race], hairing.skeleton_label(number))
        bones = armature.data.bones
        if any(bones.get(bone.name) is None for bone in reference.rig(race, number).hair_bones()):
            return "Armature '{:s}' lacks the hair bones of {:s}: give the hair Hair Weights".format(
                armature.name, hairing.skeleton_label(number))
    if settings.group_mode == 'ACTIVE':
        group = obj.vertex_groups.active
        if group is None:
            return "No active vertex group"
        if group.lock_weight:
            return "Vertex group '{:s}' is locked".format(group.name)
        if group.name not in painting.deform_bone_names(obj):
            return "'{:s}' is not a deforming bone of '{:s}'".format(group.name, armature.name)
    return None


def check_earring_ready(obj, settings):
    """Why the Earring brush can't paint ``obj``, or None when it can."""
    modifier = straighten.deforming_armature(obj)
    if modifier is None:
        return "Give the earrings Earring Weights first: the brush needs their armature with the earring bones"
    if _hair_reference() is None:
        return "The hair reference data (hair_reference.npz) is missing: reinstall the add-on"
    armature = modifier.object
    if earring.missing_bones(armature, settings.earring_bones, settings.earring_brush_bone):
        return "Armature '{:s}' lacks the earring bones: give the earrings Earring Weights".format(armature.name)
    if settings.group_mode == 'ACTIVE':
        group = obj.vertex_groups.active
        if group is None:
            return "No active vertex group"
        if group.lock_weight:
            return "Vertex group '{:s}' is locked".format(group.name)
        if group.name not in painting.deform_bone_names(obj):
            return "'{:s}' is not a deforming bone of '{:s}'".format(group.name, armature.name)
    return None


def earring_targets(context):
    """The meshes the Earring Weights button works on: the active one and the selected ones; each mesh data
    once."""
    return face_targets(context)


def check_earring_weights_ready(context):
    """Why the Earring Weights button can't be used right now, or None when it can."""
    if context.mode not in {'OBJECT', 'PAINT_WEIGHT'}:
        return "Give earring weights in Object or Weight Paint mode"
    targets = earring_targets(context)
    if not targets:
        return "Select the earring meshes"
    for target in targets:
        if target.library is not None or target.data.library is not None:
            return "'{:s}' is linked from another file".format(target.name)
    if _hair_reference() is None:
        return "The hair reference data (hair_reference.npz) is missing: reinstall the add-on"
    armatures = {armature for armature in map(hairing.weighted_armature, targets) if armature is not None}
    if len(armatures) > 1:
        return "The earring meshes are deformed by different armatures"
    for armature in armatures:
        if armature.library is not None or armature.data.library is not None:
            return "Armature '{:s}' is linked from another file".format(armature.name)
    if context.scene.magic_fit.group_mode == 'ACTIVE':
        return "Earring Weights gives all bone weights: set Groups to All Groups (Current Group is for the brush)"
    return None


def face_reference(operator, context):
    """The game's faces for ``operator``: the saved ones, or read from the game first (a few seconds, with the
    progress on the mouse cursor). None, reported, when they can't be had."""
    reference = facing.Reference.loaded()
    if reference is not None:
        return reference
    wm = context.window_manager
    wm.progress_begin(0, 100)
    try:
        started = time.perf_counter()
        reference = facing.Reference.get(lambda share: wm.progress_update(int(share * 100)))
    except facedata.FaceDataError as error:
        operator.report({'ERROR'}, str(error))
        return None
    finally:
        wm.progress_end()
    if facedata.read_failed is not None:
        operator.report({'WARNING'}, "Couldn't read the game's faces again ({:s}): using the ones saved for game "
                                     "version {:s}".format(*facedata.read_failed))
    else:
        operator.report({'INFO'}, "Read the game's faces from the game ({:.1f} s), once per game update".format(
            time.perf_counter() - started))
        report_unread_faces(operator, reference)
    return reference


def report_unread_faces(operator, reference):
    """Warn through ``operator`` about the faces ``reference`` lacks because their files couldn't be read."""
    if not reference.unread:
        return
    names = sorted(path.rsplit("/", 1)[-1] for path in reference.unread)
    operator.report({'WARNING'}, "{:d} of the game's faces couldn't be read and are left out: {:s}{:s} ({:s})".format(
        len(names), ", ".join(names[:3]), "..." if len(names) > 3 else "", next(iter(reference.unread.values()))))


SHAPE_MATCH = ("No name like c0801f0002 among the meshes, so the face was matched by its shape: {:s}. The race is "
               "usually right, the face number often not: pick the face the mod replaces (Game Face: Pick), since "
               "the game moves it with that face's skeleton")


def check_face_ready(obj, settings):
    """Why the Face brush can't paint ``obj``, or None when it can."""
    problem = facing.face_data_problem()
    if problem is not None:
        return problem
    if straighten.deforming_armature(obj) is None:
        return "Give the face Face Weights first: the brush needs its armature with the face bones"
    missing = missing_face_mesh(bpy.context)
    if missing is not None:
        return "'{:s}' (under Meshes) isn't in this scene: set another mesh there or clear it".format(missing.name)
    reference = facing.Reference.loaded()
    if (reference is not None and settings.face_source == 'PICK'
            and not reference.has_face(settings.face_race, settings.face_number)):
        return "The game has no face {:s}".format(facing.face_title(settings.face_race, settings.face_number))
    if settings.group_mode == 'ACTIVE':
        group = obj.vertex_groups.active
        if group is None:
            return "No active vertex group"
        if group.lock_weight:
            return "Vertex group '{:s}' is locked".format(group.name)
        if group.name not in painting.deform_bone_names(obj):
            return "'{:s}' is not a deforming bone of '{:s}'".format(
                group.name, straighten.deforming_armature(obj).object.name)
    return None


def face_targets(context):
    """The meshes the face tools work on: the active one and the selected ones, the active first; each
    mesh data once."""
    active = context.object
    objects = [active] if active is not None else []
    objects += [obj for obj in context.selected_objects if obj is not active]
    result = []
    seen = set()
    for obj in objects:
        if obj.type != 'MESH' or obj.data.as_pointer() in seen:
            continue
        seen.add(obj.data.as_pointer())
        result.append(obj)
    return result


def face_meshes(context):
    """(objects, roles, picked): the meshes the face tools work on, and what each was set as on the Face panel
    ({index: set of facing.ROLE_*}): the Meshes set there when its Face is (``picked``; the Face first), else the
    active and selected meshes (with no roles: each is told apart by where it sits and its shape)."""
    picked = facing.picked_meshes(context.scene.magic_fit)
    if picked is not None:
        return picked[0], picked[1], True
    return face_targets(context), {}, False


def missing_face_mesh(context):
    """A mesh set on the Face panel (Meshes) that isn't in this scene (deleted, or in another), or None."""
    picked = facing.picked_meshes(context.scene.magic_fit)
    if picked is None:
        return None
    return next((obj for obj in picked[0] if context.view_layer.objects.get(obj.name) is not obj), None)


def check_face_tools_ready(context):
    """Why Face Weights and the face repairs can't be used right now, or None when they can."""
    problem = facing.face_data_problem()
    if problem is not None:
        return problem
    if context.mode not in {'OBJECT', 'PAINT_WEIGHT'}:
        return "Use the face tools in Object or Weight Paint mode"
    targets, _roles, picked = face_meshes(context)
    if not targets:
        return "Set the Face under Meshes, or select the face and its parts (eyes, lashes, teeth, piercings)"
    for target in targets:
        if picked and context.view_layer.objects.get(target.name) is not target:
            return "'{:s}' (under Meshes) isn't in this scene: set another mesh there or clear it".format(target.name)
        if target.library is not None or target.data.library is not None:
            return "'{:s}' is linked from another file".format(target.name)
    reference = facing.Reference.loaded()
    settings = context.scene.magic_fit
    if (reference is not None and settings.face_source == 'PICK'
            and not reference.has_face(settings.face_race, settings.face_number)):
        return "The game has no face {:s}".format(facing.face_title(settings.face_race, settings.face_number))
    armatures = {armature for armature in map(hairing.weighted_armature, targets) if armature is not None}
    if len(armatures) > 1:
        return "The face and its parts are deformed by different armatures"
    for armature in armatures:
        if armature.library is not None or armature.data.library is not None:
            return "Armature '{:s}' is linked from another file".format(armature.name)
    if settings.group_mode == 'ACTIVE':
        return "The face tools give all bone weights: set Groups to All Groups (Current Group is for the brush)"
    return None


def pose_armature(context):
    """The armature Test Pose moves: the active object if it's one, else the one deforming the active mesh
    (while Customize+ is on, the armature its hidden rig follows), else the one deforming the Face set on the Face
    panel."""
    obj = context.object
    if obj is not None and obj.type == 'ARMATURE':
        return obj
    armature = hairing.weighted_armature(obj) if obj is not None and obj.type == 'MESH' else None
    face = context.scene.magic_fit.face_skin
    if armature is None and face is not None and context.view_layer.objects.get(face.name) is face:
        armature = hairing.weighted_armature(face)
    return armature


def check_face_pose_ready(context):
    """Why Test Pose can't be used right now, or None when it can."""
    problem = facing.face_data_problem()
    if problem is not None:
        return problem
    if context.mode not in {'OBJECT', 'PAINT_WEIGHT', 'POSE'}:
        return "Pose the face in Object, Weight Paint or Pose mode"
    missing = missing_face_mesh(context)
    if missing is not None:
        return "'{:s}' (under Meshes) isn't in this scene: set another mesh there or clear it".format(missing.name)
    armature = pose_armature(context)
    if armature is None:
        if (context.object is not None and context.object.type == 'MESH') or context.scene.magic_fit.face_skin:
            return "Give the face Face Weights first: the poses move the face bones of its armature"
        return "Make the face (or its armature) active, or set it under Meshes"
    if not any(bone.name.startswith(facing.UPPER_LID) for bone in armature.data.bones):
        return "Armature '{:s}' has no face bones: give the face Face Weights first".format(armature.name)
    return None


def hair_targets(context, settings):
    """The meshes the Hair Weights button works on: the active one, or every selected one with Apply to
    All Selected; each mesh data once."""
    objects = list(context.selected_objects) if settings.hair_apply_to_selected else [context.object]
    result = []
    seen = set()
    for obj in objects:
        if obj is None or obj.type != 'MESH' or obj.data.as_pointer() in seen:
            continue
        seen.add(obj.data.as_pointer())
        result.append(obj)
    return result


def check_hair_weights_ready(context):
    """Why the Hair Weights button can't be used right now, or None when it can."""
    if context.mode not in {'OBJECT', 'PAINT_WEIGHT'}:
        return "Give hair weights in Object or Weight Paint mode"
    settings = context.scene.magic_fit
    obj = context.object
    if not settings.hair_apply_to_selected and (obj is None or obj.type != 'MESH'):
        return "Make the hair mesh active"
    targets = hair_targets(context, settings)
    if not targets:
        return "Select the hair meshes"
    for target in targets:
        if target.library is not None or target.data.library is not None:
            return "'{:s}' is linked from another file".format(target.name)
    reference = _hair_reference()
    if reference is None:
        return "The hair reference data (hair_reference.npz) is missing: reinstall the add-on"
    race = settings.hair_race
    number = settings.hair_skeleton
    if settings.hair_skeleton_mode == 'PICK' and number and not reference.has_skeleton(race, number):
        return "{:s} has no hair skeleton {:s}".format(hairing.RACE_NAMES[race], hairing.skeleton_label(number))
    armatures = {armature for armature in map(hairing.weighted_armature, targets) if armature is not None}
    if len(armatures) > 1:
        return "The hair meshes are deformed by different armatures"
    for armature in armatures:
        if armature.library is not None or armature.data.library is not None:
            return "Armature '{:s}' is linked from another file".format(armature.name)
        # Own Skeleton reads the user's bone edits back in Edit Mode every time, which needs the armature
        # in the view layer.
        if settings.hair_skeleton_mode == 'CUSTOM' and context.view_layer.objects.get(armature.name) is None:
            return "Armature '{:s}' is not in the view layer: Own Skeleton edits its bones".format(armature.name)
    if settings.group_mode == 'ACTIVE':
        return "Hair Weights gives all bone weights: set Groups to All Groups (Current Group is for the brush)"
    return None


def _own_skeleton_armature_problem(context, armatures):
    """Why the hair's own skeleton on ``armatures`` (those deforming the hair) can't be edited, or None."""
    if len(armatures) > 1:
        return "The hair meshes are deformed by different armatures"
    for armature in armatures:
        if armature.library is not None or armature.data.library is not None:
            return "Armature '{:s}' is linked from another file".format(armature.name)
        if context.view_layer.objects.get(armature.name) is None:
            return "Armature '{:s}' is not in the view layer: Own Skeleton edits its bones".format(armature.name)
    return None


def check_add_chain_ready(context):
    """Why the Add Chain button can't be used right now, or None when it can."""
    if context.mode != 'EDIT_MESH':
        return "Select the hair's vertices in Edit Mode"
    if context.scene.magic_fit.hair_skeleton_mode != 'CUSTOM':
        return "Add Chain is for Own Skeleton: set Skeleton to Own Skeleton"
    if _hair_reference() is None:
        return "The hair reference data (hair_reference.npz) is missing: reinstall the add-on"
    meshes = [obj for obj in context.objects_in_mode if obj.type == 'MESH']
    return _own_skeleton_armature_problem(
        context, {armature for armature in map(hairing.weighted_armature, meshes) if armature is not None})


def check_delete_chain_ready(context):
    """Why the Delete Chain button can't be used right now, or None when it can."""
    obj = context.object
    if obj is None or obj.type != 'MESH':
        return "Make the hair mesh active"
    armature = hairing.weighted_armature(obj)
    if armature is None or not len(armature.magic_fit_hair_rig.chains):
        return "The hair has no chains"
    return _own_skeleton_armature_problem(context, {armature})


def check_even_chains_ready(context):
    """Why the Even Bones button can't be used right now, or None when it can: in the hair armature's Edit Mode for
    the chains with a selected bone, else for the chain picked in the list, as Delete Chain."""
    if context.mode != 'EDIT_ARMATURE':
        return check_delete_chain_ready(context)
    armature = context.object
    if armature is None or armature.type != 'ARMATURE' or not len(armature.magic_fit_hair_rig.chains):
        return "The armature has no hair chains"
    if not any(hairrig.is_selected(edit) for edit in hairrig._hair_bones(armature.data.edit_bones)):
        return "Select a bone of the chains to even out"
    return _own_skeleton_armature_problem(context, {armature})


# Per whole-mesh button: (its Apply to All Selected setting, readiness check, what it gives, the engine
# module and its error, whether the body is left out).
WHOLE_MESH = {
    'SKIRT': ("skirt_apply_to_selected", check_skirt_ready, "skirt weights", skirting, skirting.SkirtError, True),
    'HEELS': ("heels_apply_to_selected", check_heels_ready, "heel weights", heeling, heeling.HeelsError, False),
}


def whole_mesh_targets(context, settings, kind):
    """The meshes the Skirt Weights or Heel Weights button (``kind`` 'SKIRT' or 'HEELS') works on: the
    active one, or every selected one with Apply to All Selected; each mesh data once, and for Skirt
    never the body."""
    prop, _check, _what, _engine, _error, no_body = WHOLE_MESH[kind]
    if getattr(settings, prop):
        objects = list(context.selected_objects)
    else:
        objects = [context.object]
    body = settings.target if no_body else None
    result = []
    seen = set()
    for obj in objects:
        if obj is None or obj.type != 'MESH' or obj == body or obj.data.as_pointer() in seen:
            continue
        seen.add(obj.data.as_pointer())
        result.append(obj)
    return result


def check_whole_mesh_ready(context, kind):
    """Why the Skirt Weights or Heel Weights button can't be used right now, or None when it can."""
    prop, check, what, _engine, _error, no_body = WHOLE_MESH[kind]
    if context.mode not in {'OBJECT', 'PAINT_WEIGHT'}:
        return "Give {:s} in Object or Weight Paint mode".format(what)
    settings = context.scene.magic_fit
    obj = context.object
    if not getattr(settings, prop):
        if obj is None or obj.type != 'MESH':
            return "Make the mesh to give {:s} active".format(what)
        if no_body and obj == settings.target:
            return "Make a mesh other than the body active"
    targets = whole_mesh_targets(context, settings, kind)
    if not targets:
        return "Select the meshes to give {:s}".format(what)
    for target in targets:
        problem = check(target, settings)
        if problem is not None:
            return problem if len(targets) == 1 else "'{:s}': {:s}".format(target.name, problem)
    return None


def edited_meshes(context, body=None):
    """The meshes in Edit Mode, one object per mesh data, leaving out ``body``."""
    objects = getattr(context, "objects_in_mode_unique_data", None)
    if objects is None:
        objects = [obj for obj in context.view_layer.objects if obj.mode == 'EDIT']
    result = []
    seen = set()
    for obj in objects:
        if obj.type == 'MESH' and obj != body and obj.data.as_pointer() not in seen:
            seen.add(obj.data.as_pointer())
            result.append(obj)
    return result


def check_fit_ready(context):
    """Return why the Body Fit brush can't sculpt right now, or None when it can."""
    obj = context.object
    if obj is None or obj.type != 'MESH' or obj.mode != 'EDIT':
        return "Edit a mesh to fit it around the body"
    body = context.scene.magic_fit.target
    if body is None:
        return "Pick the body mesh to fit around"
    if body.type != 'MESH':
        return "The body must be a mesh"
    if not edited_meshes(context, body):
        return "The body must be a different object"
    return None


def check_slide_ready(context):
    """Return why Fit Slide can't slide right now, or None when it can."""
    obj = context.object
    if obj is None or obj.type != 'MESH' or obj.mode != 'EDIT':
        return "Edit a mesh to slide it along the body"
    body = context.scene.magic_fit.target
    if body is None:
        return "Pick the body mesh to slide along"
    if body.type != 'MESH':
        return "The body must be a mesh"
    if not edited_meshes(context, body):
        return "The body must be a different object"
    return None


def leave_edit_mode(context):
    """Leave Edit Mode for good, as an undo step of its own; returns whether it was on. For an operator that changes
    what an undo step made in Edit Mode doesn't hold (which shape keys there are and their values, other objects,
    settings): back in Edit Mode at its end, Ctrl+Z would leave those changed. As it is, one undo takes back just
    what the operator did, and a second goes back into Edit Mode. (Coming back into Edit Mode inside the operator
    was tried: the undo then left Edit Mode and kept the changes.)"""
    if context.mode != 'EDIT_MESH':
        return False
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.ed.undo_push(message="Leave Edit Mode")
    return True


def resize_targets(context):
    """The meshes Resize works on: those in Edit Mode, else the selected ones; each mesh data once, and
    never the From or To body."""
    settings = context.scene.body_fit_brush
    skip = {settings.resize_from_object, settings.resize_to_object}
    objects = edited_meshes(context) if context.mode == 'EDIT_MESH' else context.selected_objects
    result = []
    seen = set()
    for obj in objects:
        if obj.type != 'MESH' or obj in skip or obj.data.as_pointer() in seen:
            continue
        seen.add(obj.data.as_pointer())
        result.append(obj)
    return result


def resize_keys(settings):
    """The From and To shape keys Resize uses: those picked, with Use Shapekeys, else none."""
    if settings.resize_use_keys:
        return settings.resize_from_key, settings.resize_to_key
    return "", ""


def resize_sizes(settings):
    """The sizes picked in the Auto Resize panel (api.Picks), or None with Sizes off or none listed for the body."""
    return api.picked(settings)


# A `picks` argument not given: the sizes are read again (reading them walks every driver of the body).
UNREAD = object()


def check_resize_ready(context, picks=UNREAD):
    """Return why Resize can't be used right now, or None when it can. ``picks``: resize_sizes, read already."""
    if context.mode not in {'OBJECT', 'EDIT_MESH'}:
        return "Resize in Object or Edit Mode"
    settings = context.scene.body_fit_brush
    body = settings.resize_from_object
    if picks is UNREAD:
        picks = resize_sizes(settings)
    if picks is not None and picks.too_many:
        return api.too_many_sizes()
    choice = filebodies.picked(settings)
    if choice is not None:
        problem = choice.problem() or _file_body_problem(settings, choice)
        if problem is not None:
            return problem
    else:
        alone = body is not None and settings.resize_to_object in (None, body) and not settings.resize_use_keys
        if alone and not settings.resize_use_sizes:
            sized = body.type == 'MESH' and sizing.offers_sizes(body)
            return "Pick a To Body, or turn on {:s}Use Shapekeys".format("Sizes or " if sized else "")
        if settings.resize_use_sizes and picks is None and alone:
            if settings.resize_sizes_problem:
                return settings.resize_sizes_problem
            if sizing.offers_sizes(settings.resize_to_object or body):
                return "List the body's sizes"
            return "'{:s}' has no sizes: pick a To Body".format(body.name)
        from_key, to_key = resize_keys(settings)
        # Which sizes change takes only the settings' values: the drivers are worked out when Resize runs (they can
        # be hundreds, and this runs on every redraw).
        sizes_change = picks is not None and bool(picks.changed)
        if (picks is not None and not sizes_change and settings.resize_to_object in (None, body)
                and not (from_key or to_key)):
            return "The body shows these sizes now: pick others"
        problem = resizing.check_shapes(body, from_key, settings.resize_to_object, to_key, settings.resize_match,
                                        sizes_change)
        if problem is not None:
            return problem
    targets = resize_targets(context)
    if not targets:
        return "Select the meshes to resize"
    for obj in targets:
        keys = obj.data.shape_keys
        if keys is not None and not keys.use_relative:
            return "'{:s}' uses absolute shape keys, which Resize can't mix".format(obj.name)
    return None


def _file_body_problem(settings, choice):
    """Why Resize can't go from the From Body to the To Body from a file (``choice``, a filebodies.Picked), as far as
    what was read of the file tells, or None: the rest is checked once it's appended, as Resize runs."""
    body = settings.resize_from_object
    if body is None:
        return "Pick the From Body"
    if body.type != 'MESH':
        return "The From Body must be a mesh"
    from_key = resize_keys(settings)[0]
    keys = body.data.shape_keys
    if from_key and (keys is None or keys.key_blocks.get(from_key) is None):
        return "'{:s}' has no shape key '{:s}'".format(body.name, from_key)
    if keys is not None and not keys.use_relative:
        return "'{:s}' uses absolute shape keys, which Resize can't mix".format(body.name)
    found = choice.body
    if found is None:
        return None
    if settings.resize_match == 'VERTICES' and found.vertices != len(body.data.vertices):
        return "'{:s}' and '{:s}' have different vertices: match them by UV map or shape".format(body.name,
                                                                                                 choice.name)
    if settings.resize_match == 'UV':
        if body.data.uv_layers.active is None:
            return "'{:s}' has no UV map to match it to '{:s}' by".format(body.name, choice.name)
        if not found.uv:
            return "'{:s}' has no UV map to match it to '{:s}' by".format(choice.name, body.name)
    return None


def refresh_file_body(settings):
    """Read the file of the Auto Resize panel's To Body from a file again when it changed since it was read (its
    sizes listed again, the picks kept). Returns its filebodies.Picked, or None for a To Body in the scene. Raises
    ResizeError when it can't be resized to."""
    if settings.resize_to_file:
        # A change of the last moment counts too (redraws take the file's stamp as it was for a moment).
        filebodies.stamp(bpy.path.abspath(settings.resize_to_file), fresh=True)
    choice = filebodies.picked(settings)
    if choice is None:
        return None
    if choice.survey is None and choice.listed and os.path.isfile(choice.path):
        filebodies.read(choice.path)
        if settings.resize_use_sizes:
            sync_sizes(settings)
        choice = filebodies.picked(settings)
    problem = choice.problem()
    if problem is not None:
        raise resizing.ResizeError(problem)
    return choice


def resize_key_names(settings, picks=None):
    """Names of the shape keys Resize adds, one per size it makes: the To shape's name (or the Key Name setting), or
    with Sizes, each size's (after the Key Name, with several)."""
    body = settings.resize_from_object
    choice = filebodies.picked(settings)
    if choice is not None:
        # Named after the file (its shown body) or the mesh: a file body has no To Shapekey.
        to_key, label = "", choice.key_label
    else:
        other = settings.resize_to_object or body
        to_key = resize_keys(settings)[1]
        label = resizing.shape_label(other, to_key, body) if other is not None else ""
    changed = picks.changed if picks is not None else []
    if not changed:
        return [settings.resize_key_name or label or "Resized"]
    # Named after the sizes, after the To Shapekey when there's one too.
    names = [" ".join(word for word in (label if label == to_key else "", size.name) if word) for size in changed]
    if settings.resize_key_name:
        names = [settings.resize_key_name] if len(names) == 1 else [
            "{:s} {:s}".format(settings.resize_key_name, name) for name in names]
    return names


def resize_key_name(context, picks=UNREAD):
    """Name of the shape key Resize adds: the Key Name setting, else the To shape's name or the size's; empty when
    it adds one per size. ``picks``: resize_sizes, read already."""
    settings = context.scene.body_fit_brush
    names = resize_key_names(settings, resize_sizes(settings) if picks is UNREAD else picks)
    return names[0] if len(names) == 1 else ""


def lineup_model(context):
    """The model Line Up moves: the selected meshes and armatures other than the body, the armature that
    bends them, and every mesh that armature bends or carries (not those parented to a bone: they follow
    it). Meshes whose armature was deleted come along with the others of their collection that lost the
    same one. Each mesh data once. Returns (meshes, armatures)."""
    body = context.scene.magic_fit.target
    body_armature = lineup.armature_of(body) if body is not None and body.type == 'MESH' else None
    skip = {body, body_armature}
    armatures = []
    candidates = []
    for obj in context.selected_objects:
        if obj in skip:
            continue
        if obj.type == 'ARMATURE':
            if obj not in armatures:
                armatures.append(obj)
        elif obj.type == 'MESH':
            armature = lineup.armature_of(obj)
            if armature is not None and armature == body_armature:
                continue  # a part of the body
            candidates.append(obj)
            if armature is not None and armature not in armatures:
                armatures.append(armature)
    lost = {(lineup.lost_armature(obj), collection) for obj in candidates for collection in obj.users_collection}
    lost = {(name, collection) for name, collection in lost if name is not None}
    for obj in context.view_layer.objects:
        if obj.type == 'MESH' and obj not in skip and obj not in candidates:
            armature = lineup.armature_of(obj)
            carried = obj.parent in armatures and armature in (None, obj.parent)
            orphan = lineup.lost_armature(obj)
            together = orphan is not None and any((orphan, c) in lost for c in obj.users_collection)
            if armature in armatures or carried or together:
                candidates.append(obj)
    meshes = []
    seen = set()
    for obj in candidates:
        if (obj.parent is not None and obj.parent_type == 'BONE') or obj.data.as_pointer() in seen:
            continue
        seen.add(obj.data.as_pointer())
        meshes.append(obj)
    return meshes, armatures


# Unrigged pieces without a listed body to place them on (see `pieces.body_file`): in the panel, and when Line Up runs.
NO_PIECES_BODY = "Add the body the pieces were made for to Source Bodies in Magic Fit's preferences"


def check_lineup_ready(context):
    """Return why Line Up can't be used right now, or None when it can."""
    if context.mode != 'OBJECT':
        return "Line up in Object Mode"
    body = context.scene.magic_fit.target
    if body is None:
        return "Pick the body to line up with"
    if body.type != 'MESH':
        return "The body must be a mesh"
    if lineup.armature_of(body) is None and not body.vertex_groups:
        return "Body '{:s}' needs an armature".format(body.name)
    meshes, armatures = lineup_model(context)
    # Copies of one rig (an importer's per mesh, as Cyberpunk 2077's) are one model.
    other = next((armature for armature in armatures[1:] if not lineup.same_rig(armatures[0], armature)), None)
    if other is not None:
        return "Line up one model at a time ('{:s}' and '{:s}')".format(armatures[0].name, other.name)
    if not meshes:
        return "Select the model to line up, its meshes or armature"
    state = pieces.import_state(meshes)
    if state == 'MIXED':
        if all(pieces.is_piece(mesh) for mesh in meshes):
            return "Only root prims are selected: select the export's other pieces"
        return "Line up the unrigged pieces on their own, without other meshes"
    if state == 'IMPORT' and not pieces.body_file():
        # A listed file whose body can't be appended is told why, rather than asked for.
        return pieces.unsafe_listed() or NO_PIECES_BODY
    # Placing the pieces on their source body needs SciPy and robust-laplacian, as Weight Transfer does.
    missing = dependencies.problem() if state == 'IMPORT' else None
    if missing is not None:
        return missing
    posed = next((armature for armature in armatures if lineup.is_posed(armature)), None)
    if posed is not None:
        return "'{:s}' is posed: clear its pose first".format(posed.name)
    return None


def lineup_summary(context):
    """What Line Up would move, in a few words, or None."""
    meshes, armatures = lineup_model(context)
    if not meshes:
        return None
    if pieces.import_state(meshes) == 'IMPORT':
        return "{:d} unrigged pieces".format(len(pieces.split_import(meshes)[0]))
    count = "{:d} meshes".format(len(meshes)) if len(meshes) > 1 else "'{:s}'".format(meshes[0].name)
    if len(armatures) > 2:
        return "{:s} of '{:s}' and {:d} copies".format(count, armatures[0].name, len(armatures) - 1)
    if len(armatures) == 2:
        return "{:s} of '{:s}' and '{:s}'".format(count, armatures[0].name, armatures[1].name)
    if armatures:
        return "{:s} of '{:s}'".format(count, armatures[0].name)
    return count


def source_body_note(context, problem=UNREAD):
    """The line under Line Up's Use Source Body: the listed body Line Up would fit the model around (for unrigged
    pieces, the source body they are placed on), or why none; None when Line Up isn't ready. ``problem`` is what
    `check_lineup_ready` gave, when the caller has it already."""
    if problem is UNREAD:
        problem = check_lineup_ready(context)
    if problem is not None:
        return None
    meshes, armatures = lineup_model(context)
    if not context.scene.body_fit_brush.lineup_fit_shape:
        return "Needs Fit Shape"
    if pieces.import_state(meshes) == 'IMPORT':
        return "The source body"
    missing = easing.unavailable()
    if missing is not None:
        return missing
    bodies = sourcebody.listed()
    if not bodies:
        return "None listed in Magic Fit's preferences"
    # Reading a file can change which body is taken, so none is named before.
    if any(item.found is None for item in bodies):
        return "Read when Line Up runs"
    choice = sourcebody.choose(armatures[0] if armatures else None, bodies)
    if choice is not None:
        return "'{:s}' from {:s}".format(choice.listed.found.body, os.path.basename(choice.listed.path))
    return "No source body for this model"


def hair_lineup_model(context):
    """The hair Line Up's Hair mode moves: the selected meshes but the head and the body, and those a selected
    armature bends, each mesh data once. Returns (meshes, armatures): the armatures bending them, whose rest pose
    moves along when they bend nothing else."""
    head = context.scene.body_fit_brush.lineup_head
    skip = {head, context.scene.magic_fit.target}
    selected_armatures = [obj for obj in context.selected_objects if obj.type == 'ARMATURE']
    candidates = [obj for obj in context.selected_objects if obj.type == 'MESH' and obj not in skip]
    if selected_armatures:
        candidates += [obj for obj in context.view_layer.objects if obj.type == 'MESH' and obj not in skip and
                       obj not in candidates and lineup.armature_of(obj) in selected_armatures]
    meshes = []
    seen = set()
    for obj in candidates:
        if obj.data.as_pointer() not in seen:
            seen.add(obj.data.as_pointer())
            meshes.append(obj)
    armatures = []
    for obj in meshes:
        armature = lineup.armature_of(obj)
        if armature is not None and armature not in armatures:
            armatures.append(armature)
    return meshes, armatures


def hair_lineup_armatures(context, meshes, armatures):
    """Those of ``armatures`` that bend nothing but ``meshes`` (and copies of them): their rest pose can move along."""
    chosen = {obj.data.as_pointer() for obj in meshes}
    return [armature for armature in armatures if all(
        obj.data.as_pointer() in chosen for obj in context.view_layer.objects
        if obj.type == 'MESH' and lineup.armature_of(obj) == armature)]


def check_hair_lineup_ready(context):
    """Return why hair can't be lined up right now, or None when it can."""
    if context.mode != 'OBJECT':
        return "Line up in Object Mode"
    head = context.scene.body_fit_brush.lineup_head
    if head is None:
        return "Pick the head: the face model's 0.0 mesh"
    if head.type != 'MESH':
        return "The head must be a mesh"
    if not head.data.polygons:
        return "Head '{:s}' has no faces".format(head.name)
    meshes, armatures = hair_lineup_model(context)
    if not meshes:
        return "Select the hair to line up"
    for armature in armatures:
        if lineup.is_posed(armature):
            return "'{:s}' is posed: clear its pose first".format(armature.name)
    return None


def hair_lineup_summary(context):
    """What Line Up would move in Hair mode, in a few words, or None."""
    meshes, _armatures = hair_lineup_model(context)
    if not meshes:
        return None
    return "{:d} meshes".format(len(meshes)) if len(meshes) > 1 else "'{:s}'".format(meshes[0].name)


def check_relax_ready(context):
    """Return why the Texture Relax brush can't be used right now, or None when it can."""
    obj = context.object
    if obj is None or obj.type != 'MESH' or obj.mode != 'EDIT':
        return "Edit a mesh to relax its texture"
    meshes = edited_meshes(context)
    if not any(mesh.data.uv_layers.active is not None for mesh in meshes):
        if len(meshes) == 1:
            return "'{:s}' has no UV map".format(meshes[0].name)
        return "None of the edited meshes has a UV map"
    return None


def check_squish_ready(context):
    """Return why Squish can't move right now, or None when it can."""
    obj = context.object
    if obj is None or obj.type != 'MESH' or obj.mode != 'EDIT':
        return "Edit the clothing and the body to squish"
    body = context.scene.squish.body
    if body is None:
        return "Pick the body to squish"
    if body.type != 'MESH':
        return "The body must be a mesh"
    if body.mode != 'EDIT':
        return "Edit the body together with the clothing"
    # In Edit Mode, the BMesh holds the faces as they are now.
    if not bmesh.from_edit_mesh(body.data).faces:
        return "The body mesh has no faces"
    return None


def _bones_posed(pose_bones):
    """Whether any of ``pose_bones`` is moved off its rest pose."""
    rest = np.identity(4)
    try:
        # All at once (about 100 times faster on a body's 176 bones than one at a time, read on every redraw).
        bases = np.empty(len(pose_bones) * 16, dtype=np.float32)
        pose_bones.foreach_get("matrix_basis", bases)
    except (TypeError, RuntimeError):
        return any(not np.allclose(np.array(bone.matrix_basis), rest, atol=1e-6) for bone in pose_bones)
    return not np.allclose(bases.reshape(-1, 16), rest.reshape(16), atol=1e-6)


def posed_armature(obj):
    """Name of an armature that bends ``obj`` out of its rest pose, or None."""
    for mod in obj.modifiers:
        arm = mod.object if mod.type == 'ARMATURE' and mod.show_viewport else None
        if arm is None or arm.type != 'ARMATURE' or arm.data.pose_position != 'POSE' or arm.pose is None:
            continue
        if cplus_rig.is_rig(arm):
            return arm.name  # Customize+ bends it through constraints
        if _bones_posed(arm.pose.bones):
            return arm.name
    return None


def _shown_posed(obj, armature_name):
    """Whether ``obj`` is shown deformed by the armature in Edit Mode."""
    return any(
        mod.type == 'ARMATURE' and mod.show_viewport and mod.show_in_editmode and
        mod.object is not None and mod.object.name == armature_name
        for mod in obj.modifiers
    )


def _hidden_shape_key(obj):
    """Name of a shape key that shapes ``obj`` in Object Mode but isn't shown in Edit Mode, or None."""
    keys = obj.data.shape_keys
    if keys is None or not keys.use_relative or obj.use_shape_key_edit_mode or obj.show_only_shape_key:
        return None
    active = obj.active_shape_key
    for block in keys.key_blocks[1:]:
        if block != active and block.value != 0.0 and not block.mute:
            return block.name
    return None


def fit_notes(context):
    """Reasons the meshes in Edit Mode may not look (to the brush) like they do in Object Mode, each as
    (lines, icon). The brush fits them as displayed in Edit Mode."""
    body = context.scene.magic_fit.target
    if body is None:
        return []
    notes = []
    edited = edited_meshes(context, body)
    posed = posed_armature(body)
    if posed is not None:
        unposed = [obj.name for obj in edited if not _shown_posed(obj, posed)]
        if unposed:
            if cplus_rig.is_rig(bpy.data.objects.get(posed)):
                notes.append((("Customize+ is on, '{:s}' isn't shown with it".format(unposed[0]),
                               "Turn it off, or show its C+ Armature in Edit Mode"), 'ERROR'))
            else:
                notes.append((("Body is posed, '{:s}' isn't shown posed".format(unposed[0]),
                               "Use Rest Position, or its Armature's Edit Mode"), 'ERROR'))
    for obj in edited:
        key = _hidden_shape_key(obj)
        if key is not None:
            notes.append((("Shape key '{:s}' of '{:s}' isn't shown".format(key, obj.name),
                           "Turn on Shape Key Edit Mode to fit with it"), 'INFO'))
    return notes


def _mirror_flips(mesh):
    """Scale vectors for every symmetric copy of a dab, from the mesh's X/Y/Z mirror options."""
    axes = [axis for axis, enabled in enumerate((mesh.use_mirror_x, mesh.use_mirror_y, mesh.use_mirror_z))
            if enabled]
    flips = []
    for combination in range(1, 1 << len(axes)):
        flip = Vector((1.0, 1.0, 1.0))
        for bit, axis in enumerate(axes):
            if combination & (1 << bit):
                flip[axis] = -1.0
        flips.append(flip)
    return flips


def _selection_mask(mesh):
    """Vertices the brush may change when face or vertex selection masking is on, else None."""
    if mesh.use_paint_mask_vertex:
        mask = np.zeros(len(mesh.vertices), dtype=bool)
        mesh.vertices.foreach_get("select", mask)
        return mask
    if mesh.use_paint_mask:
        face_select = np.zeros(len(mesh.polygons), dtype=bool)
        mesh.polygons.foreach_get("select", face_select)
        loop_totals = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", loop_totals)
        loop_verts = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loop_verts)
        mask = np.zeros(len(mesh.vertices), dtype=bool)
        mask[loop_verts[np.repeat(face_select, loop_totals)]] = True
        return mask
    return None


class _BrushStroke:
    """Dab placement along the mouse path and 3D view helpers, shared by the brush operators.

    Operators set ``region``, ``rv3d``, ``bvh`` (the surface under the brush, in world space),
    ``matrix``, ``matrix_inv``, ``flips``, ``radius``, ``spacing``, ``last_xy`` and ``last_pressure``,
    and implement ``_dab(xy, pressure)``.
    """

    def _stroke_to(self, xy, pressure):
        """Place dabs along the path from the last dab to ``xy``, spaced by a fraction of the radius."""
        x0, y0 = self.last_xy
        dx = xy[0] - x0
        dy = xy[1] - y0
        length = math.hypot(dx, dy)
        step = max(1.0, self.radius * self.spacing)
        if length < step:
            return
        count = int(length / step)
        if count > MAX_DABS_PER_EVENT:
            count = MAX_DABS_PER_EVENT
            step = length / count
        pressure0 = self.last_pressure
        for i in range(1, count + 1):
            t = i * step / length
            self._dab((x0 + dx * t, y0 + dy * t), pressure0 + (pressure - pressure0) * t)
        t = count * step / length
        self.last_xy = (x0 + dx * t, y0 + dy * t)
        self.last_pressure = pressure0 + (pressure - pressure0) * t

    def _raycast(self, xy):
        origin = view3d_utils.region_2d_to_origin_3d(self.region, self.rv3d, xy)
        direction = view3d_utils.region_2d_to_vector_3d(self.region, self.rv3d, xy)
        location, _normal, _index, _distance = self.bvh.ray_cast(origin, direction)
        return location

    def _world_radius(self, center, radius_px):
        """Brush radius in world units at the depth of ``center``."""
        center_2d = view3d_utils.location_3d_to_region_2d(self.region, self.rv3d, center)
        if center_2d is None:
            return None
        edge = view3d_utils.region_2d_to_location_3d(
            self.region, self.rv3d, (center_2d.x + radius_px, center_2d.y), center,
        )
        return (edge - center).length

    def _mirrored(self, point):
        local = self.matrix_inv @ point
        return [self.matrix @ (local * flip) for flip in self.flips]


class MAGIC_FIT_OT_paint(_BrushStroke, bpy.types.Operator):
    """Paint weights: copy them from the target mesh, straighten creases in the pose, smooth them, or make
    skirt, heel, hair and face weights"""
    bl_idname = "magic_fit.paint"
    bl_label = "Weight Brush Stroke"
    bl_options = {'UNDO', 'BLOCKING'}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (
            context.mode == 'PAINT_WEIGHT' and
            obj is not None and obj.type == 'MESH' and
            context.area is not None and context.area.type == 'VIEW_3D' and
            context.region is not None and context.region.type == 'WINDOW'
        )

    def invoke(self, context, event):
        settings = context.scene.magic_fit
        problem = check_ready(context, settings)
        if problem is not None:
            self.report({'WARNING'}, problem)
            return {'CANCELLED'}

        obj = context.object
        self.mesh = obj.data
        self.region = context.region
        self.rv3d = context.region_data
        self.button = event.type

        self.radius = settings.radius
        self.strength = settings.strength
        self.use_pressure_radius = settings.use_pressure_radius
        self.use_pressure_strength = settings.use_pressure_strength
        self.falloff = settings.falloff
        self.falloff_shape = settings.falloff_shape
        self.spacing = settings.spacing / 100.0

        depsgraph = context.evaluated_depsgraph_get()
        geometry = painting.read_geometry(
            obj, depsgraph, normals=settings.use_front_faces_only, surface=True,
        )
        if not geometry.evaluated:
            # The brush then goes by the original mesh: no pose, no shape keys.
            if settings.mode == 'STRAIGHTEN':
                self.report({'WARNING'}, "'{:s}': modifiers change its geometry (Mirror, Solidify...), so Straighten "
                                         "can't see its pose: turn them off in the viewport first".format(obj.name))
                return {'CANCELLED'}
            self.report({'WARNING'}, "'{:s}': modifiers change its geometry (Mirror, Solidify...), so its shape "
                                     "without modifiers and shape keys is used".format(obj.name))
        self.co = geometry.co
        self.bvh = painting.surface_bvh(obj.as_pointer(), geometry.surface_co, geometry.surface_tris)
        self.matrix = geometry.matrix
        self.matrix_inv = geometry.matrix.inverted_safe()
        self.flips = _mirror_flips(self.mesh)

        # Vertices the brush may never touch during this stroke.
        mask = selection = _selection_mask(self.mesh)
        if settings.use_front_faces_only:
            front = self._front_facing(geometry.normals)
            mask = front if mask is None else (mask & front)
        self.mask = mask
        self.screen_co = self._project_all() if self.falloff_shape == 'PROJECTED' else None

        if settings.mode == 'STRAIGHTEN':
            # What sags is what lies deeper as displayed than in the rest pose.
            body = fitting.BodySurface.from_object(settings.target, depsgraph)
            if body is None:
                self.report({'WARNING'}, "The body mesh has no faces")
                return {'CANCELLED'}
            rest, = straighten.rest_geometry(context, (obj,), ('INDEXED',))
            # A strap's back faces sag along with its front: only selection masking limits the span.
            self.stroke = straighten.StraightenStroke(
                obj, rest.co, geometry.co, body,
                group_mode=settings.group_mode,
                allowed=selection,
            )
            if self.stroke.unposed:
                self.report({'WARNING'}, UNPOSED_MESSAGE)
                return {'CANCELLED'}
        elif settings.mode == 'SKIRT':
            # Heights, angles and distances to the body are measured in the rest pose too.
            try:
                self.stroke = skirting.build_stroke(context, obj, settings)
            except skirting.SkirtError as error:
                self.report({'WARNING'}, str(error))
                return {'CANCELLED'}
        elif settings.mode == 'HEELS':
            try:
                self.stroke = heeling.build_stroke(context, obj, settings)
            except heeling.HeelsError as error:
                self.report({'WARNING'}, str(error))
                return {'CANCELLED'}
        elif settings.mode == 'HAIR':
            try:
                self.stroke = hairing.build_stroke(context, obj, settings)
            except hairing.HairError as error:
                self.report({'WARNING'}, str(error))
                return {'CANCELLED'}
        elif settings.mode == 'FACE':
            if face_reference(self, context) is None:
                return {'CANCELLED'}
            try:
                self.stroke = facing.build_stroke(context, obj, settings)
            except facing.FaceError as error:
                self.report({'WARNING'}, str(error))
                return {'CANCELLED'}
        elif settings.mode == 'SMOOTH':
            # Distances are measured in the rest pose too.
            try:
                self.stroke = smoothing.build_stroke(context, obj, settings)
            except smoothing.SmoothError as error:
                self.report({'WARNING'}, str(error))
                return {'CANCELLED'}
        elif settings.mode == 'EARRING':
            try:
                self.stroke = earring.build_stroke(context, obj, settings)
            except earring.EarringError as error:
                self.report({'WARNING'}, str(error))
                return {'CANCELLED'}
        else:
            sampler = painting.TargetSampler(
                settings.target, depsgraph,
                mode=settings.sample_mode,
                max_distance=settings.max_distance if settings.use_max_distance else None,
            )
            tool_settings = context.tool_settings
            self.stroke = painting.CopyStroke(
                obj, settings.target, sampler, self.co,
                group_mode=settings.group_mode,
                fade_unmatched=settings.use_fade_unmatched,
                accumulate=settings.use_accumulate,
                auto_normalize=tool_settings.use_auto_normalize,
                restrict=tool_settings.weight_paint.use_group_restrict,
                bones_only=settings.use_bones_only,
                smooth=settings.auto_smooth if settings.use_auto_smooth else 0.0,
            )

        self.last_xy = (event.mouse_region_x, event.mouse_region_y)
        self.last_pressure = event.pressure
        self._dab(self.last_xy, event.pressure)
        self._update(context)

        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            self._stroke_to((event.mouse_region_x, event.mouse_region_y), event.pressure)
            self._update(context)
        elif event.type == self.button and event.value == 'RELEASE':
            return self._finish(context)
        elif event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.stroke.restore()
            self._update(context)
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}

    def _finish(self, context):
        stroke = self.stroke
        if isinstance(stroke, straighten.StraightenStroke):
            stroke.finish()
        self._update(context)
        if isinstance(stroke, straighten.StraightenStroke):
            if stroke.unsupported:
                self.report({'WARNING'}, "Nothing around the sagging part has bone weights to blend from")
            elif stroke.found_nothing:
                self.report({'INFO'}, "Nothing around the brush sags more than in the rest pose")
        elif isinstance(stroke, skirting.SkirtStroke):
            if stroke.unweighted:
                self.report({'WARNING'}, _unweighted_message(stroke, self.mesh))
            elif not stroke.painted_skirt and stroke.painted_above:
                where = "the hips" if stroke.auto else "Blend Start"
                self.report({'INFO'}, "Everything painted is above {:s}: Skirt only changes what hangs below "
                                      "it".format(where))
        elif isinstance(stroke, heeling.HeelsStroke):
            if not stroke.painted_foot and stroke.painted_leg:
                self.report({'INFO'}, "Everything painted is above the ankle: Heels only changes the foot and the ankle")
        if not stroke.modified:
            return {'CANCELLED'}
        created = self.stroke.created_group_names()
        if created:
            self.report({'INFO'}, "Added vertex groups: " + ", ".join(created))
        return {'FINISHED'}

    def _update(self, context):
        if self.stroke.changed:
            self.stroke.changed = False
            self.mesh.update_tag()
            context.area.tag_redraw()

    def _dab(self, xy, pressure):
        radius_px = self.radius * (pressure if self.use_pressure_radius else 1.0)
        strength = self.strength * (pressure if self.use_pressure_strength else 1.0)
        if radius_px < 0.5 or strength <= 0.0:
            return

        hit = self._raycast(xy)
        mirrored = [] if hit is None else self._mirrored(hit)
        radius = None if hit is None else self._world_radius(hit, radius_px)
        if self.falloff_shape == 'SPHERE':
            if not radius:
                return
            distances = [
                np.linalg.norm(self.co - np.array(center), axis=1) / radius
                for center in (hit, *mirrored)
            ]
        else:
            centers = [xy]
            for point in mirrored:
                center = view3d_utils.location_3d_to_region_2d(self.region, self.rv3d, point)
                if center is not None:
                    centers.append(center)
            distances = [
                np.linalg.norm(self.screen_co - np.array(center), axis=1) / radius_px
                for center in centers
            ]

        # Symmetric dabs can overlap: each vertex takes the strongest of them.
        falloff = None
        for t in distances:
            inside = t < 1.0
            if not inside.any():
                continue
            f = np.zeros(len(t))
            f[inside] = painting.falloff_weights(self.falloff, t[inside])
            falloff = f if falloff is None else np.maximum(falloff, f)
        if falloff is None:
            return
        if self.mask is not None:
            falloff[~self.mask] = 0.0
        verts = np.flatnonzero(falloff > 0.0)
        if isinstance(self.stroke, straighten.StraightenStroke):
            # Straighten looks around the dab by its size.
            self.stroke.apply(verts.tolist(), (falloff[verts] * strength).tolist(), radius=radius)
        else:
            self.stroke.apply(verts.tolist(), (falloff[verts] * strength).tolist())

    def _front_facing(self, normals):
        rv3d = self.rv3d
        view_inv = rv3d.view_matrix.inverted()
        if rv3d.is_perspective:
            view_dirs = self.co - np.array(view_inv.translation)
        else:
            view_dirs = np.array(view_inv.to_3x3() @ Vector((0.0, 0.0, -1.0)))
        return np.einsum("ij,ij->i", normals, np.broadcast_to(view_dirs, normals.shape)) < 0.0

    def _project_all(self):
        """Region pixel coordinates of every vertex (far away for vertices behind the view)."""
        persp = np.array(self.rv3d.perspective_matrix, dtype=np.float64)
        clip = self.co @ persp[:3, :3].T + persp[:3, 3]
        w = self.co @ persp[3, :3] + persp[3, 3]
        visible = w > 1e-6
        w = np.where(visible, w, 1.0)
        screen = np.empty((len(self.co), 2))
        screen[:, 0] = (clip[:, 0] / w + 1.0) * 0.5 * self.region.width
        screen[:, 1] = (clip[:, 1] / w + 1.0) * 0.5 * self.region.height
        screen[~visible] = np.inf
        return screen


# To see how a mesh's displayed shape follows its edit positions, these are nudged by this fraction of
# the mesh's size.
PROBE_STEP = 1e-3
# Vertices whose displayed position follows their edit position less than this (relative to the
# object's scale) are left alone: moving them visibly would take huge edits.
MIN_FOLLOW = 0.01


class _EditedPart:
    """One mesh object of a Body Fit stroke: its vertices are ``first`` to ``first + count - 1`` of
    the stroke's combined arrays.

    ``start`` holds the edit positions (object space, the active shape key) when the stroke began and
    ``origin`` the displayed ones (world space). ``inverse`` turns a move of a displayed position into
    the move of the edit position that makes it: one 3x3 matrix, or one per vertex when the mesh is
    displayed deformed in Edit Mode. ``frozen`` marks vertices that can't be moved (or None). ``bm`` is
    the edit mesh's BMesh once written to (see `edit_bm`).
    """

    __slots__ = ("obj", "mesh", "first", "count", "start", "origin", "inverse", "frozen", "bm")

    def __init__(self, obj, first, start):
        self.obj = obj
        self.mesh = obj.data
        self.first = first
        self.count = len(start)
        self.start = start
        matrix = np.array(obj.matrix_world, dtype=np.float64)
        self.origin = painting.transform_points(start.astype(np.float64), matrix)
        self.inverse = np.linalg.inv(matrix[:3, :3])
        self.frozen = None
        self.bm = None

    def edit_bm(self):
        """The BMesh of the part's edit mesh, kept until `release_edited`: each time Python lets go of one,
        Blender takes time in proportion to the whole mesh, which a stroke writing on every mouse move paid
        every time (a write of 500 vertices of 150k with vertex groups: 26 ms, 0.7 ms with the BMesh kept)."""
        if self.bm is None or not self.bm.is_valid:
            self.bm = bmesh.from_edit_mesh(self.mesh)
        return self.bm

    def to_edit(self, indices, co):
        """Edit positions (object space) that display the part's vertices ``indices`` at ``co``."""
        delta = co - self.origin[indices]
        if self.inverse.ndim == 2:
            return self.start[indices] + delta @ self.inverse.T
        return self.start[indices] + np.einsum("nij,nj->ni", self.inverse[indices], delta)

    def basis_displayed(self):
        """Where the part's Basis shape key (its edit positions without keys) is displayed (world space): moved
        from ``origin`` as the edit positions are, from ``start`` to the Basis."""
        keys = self.mesh.shape_keys
        if keys is None:
            return self.origin.copy()
        basis = np.empty(self.count * 3, dtype=np.float32)
        keys.reference_key.points.foreach_get("co", basis)
        delta = basis.reshape(-1, 3).astype(np.float64) - self.start
        if self.inverse.ndim == 2:
            return self.origin + delta @ np.linalg.inv(self.inverse).T
        # Vertices that can't be moved (frozen, their inverse all zero) stay where they are shown.
        follow = np.zeros_like(self.inverse)
        free = np.abs(np.linalg.det(self.inverse)) > 1e-12
        follow[free] = np.linalg.inv(self.inverse[free])
        return self.origin + np.einsum("nij,nj->ni", follow, delta)


def _deformed_in_edit_mode(obj):
    """Whether ``obj`` may be displayed in Edit Mode away from its edit positions: with other shape keys
    shown on top of the active one (Shape Key Edit Mode), or modifiers shown in Edit Mode (a posed Armature)."""
    if obj.data.shape_keys is not None and obj.use_shape_key_edit_mode:
        return True
    return any(mod.show_viewport and mod.show_in_editmode for mod in obj.modifiers)


def _displayed_positions(obj, depsgraph, count):
    """World space positions of ``obj``'s vertices as displayed, or None when the displayed mesh doesn't
    line up with the edit mesh (modifiers adding or removing geometry)."""
    obj_eval = obj.evaluated_get(depsgraph)
    try:
        mesh = obj_eval.to_mesh()
    except RuntimeError:
        return None
    try:
        if len(mesh.vertices) != count:
            return None
        co = np.empty(count * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        return painting.transform_points(co.reshape(-1, 3).astype(np.float64), obj_eval.matrix_world)
    finally:
        obj_eval.to_mesh_clear()


def _translate(part, offset):
    bm = part.edit_bm()
    bmesh.ops.translate(bm, vec=offset, verts=list(bm.verts))
    bmesh.update_edit_mesh(part.mesh, loop_triangles=False, destructive=False)


def _set_positions(part, co):
    for vert, position in zip(part.edit_bm().verts, co.tolist()):
        vert.co = position
    bmesh.update_edit_mesh(part.mesh, loop_triangles=True, destructive=False)


# Per object, how its displayed vertices followed its edit positions at the last probe: (edit
# positions, displayed positions, matrices, inverses, frozen). Reused while the displayed shape is
# exactly what they predict, i.e. nothing but the brush changed it.
_follow_cache = {}


def clear_follow_cache():
    _follow_cache.clear()


def _cached_follow(part, shown, size):
    entry = _follow_cache.get(part.obj.as_pointer())
    if entry is None or len(entry[0]) != part.count:
        return None
    start, previous, matrices, inverse, frozen = entry
    predicted = previous + np.einsum("nij,nj->ni", matrices, part.start.astype(np.float64) - start)
    if np.abs(predicted - shown).max() > 1e-5 * size:
        return None
    return inverse, frozen


def follow_displayed(context, parts):
    """Make Body Fit work on the parts as displayed, when that differs from their edit positions.

    A part's displayed shape can differ in Edit Mode: other shape keys shown on top of the active one,
    or modifiers such as a posed Armature. Then the edit positions are nudged along each axis to see
    how every displayed vertex follows (a 3x3 matrix per vertex, exact for shape keys and armatures),
    and put back exactly as they were. Returns the parts whose displayed mesh doesn't line up with the
    edit mesh (modifiers adding geometry): those are fitted by their edit positions.
    """
    depsgraph = context.evaluated_depsgraph_get()
    probes = {}
    unmatched = []
    for part in parts:
        if not part.count or not _deformed_in_edit_mode(part.obj):
            continue
        shown = _displayed_positions(part.obj, depsgraph, part.count)
        if shown is None:
            unmatched.append(part)
            continue
        size = max(float(np.ptp(part.origin, axis=0).max()), 1e-6)
        if np.abs(shown - part.origin).max() <= 1e-6 * size:
            continue  # displayed right where it is edited (e.g. an armature in its rest pose)
        cached = _cached_follow(part, shown, size)
        if cached is not None:
            part.origin = shown
            part.inverse, part.frozen = cached
            continue
        probes[part] = (shown, PROBE_STEP * max(float(np.ptp(part.start, axis=0).max()), 1e-3))
    if not probes:
        return unmatched

    follow = {part: np.empty((part.count, 3, 3)) for part in probes}
    try:
        for axis in range(3):
            for part, (_shown, step) in probes.items():
                offset = [0.0, 0.0, 0.0]
                offset[axis] = step
                _translate(part, offset)
            depsgraph = context.evaluated_depsgraph_get()
            for part, (shown, step) in probes.items():
                follow[part][:, :, axis] = (_displayed_positions(part.obj, depsgraph, part.count) - shown) / step
                offset = [0.0, 0.0, 0.0]
                offset[axis] = -step
                _translate(part, offset)
    finally:
        for part in probes:
            _set_positions(part, part.start)

    for part, (shown, _step) in probes.items():
        matrices = follow[part]
        scale = np.linalg.norm(np.linalg.inv(part.inverse), ord=2)
        movable = np.linalg.svd(matrices, compute_uv=False)[:, -1] > MIN_FOLLOW * scale
        inverse = np.zeros_like(matrices)
        inverse[movable] = np.linalg.inv(matrices[movable])
        part.origin = shown
        part.inverse = inverse
        part.frozen = ~movable
        _follow_cache[part.obj.as_pointer()] = (part.start.astype(np.float64), shown, matrices, inverse, part.frozen)
    while len(_follow_cache) > 8:
        del _follow_cache[next(iter(_follow_cache))]
    return unmatched


class _EditedMeshes:
    """The meshes in Edit Mode as read for a stroke, see `read_edited_meshes`.

    ``co`` holds their displayed vertex positions (world space) put together in one array, ``start``
    their edit positions (object space) likewise, and ``movable`` which vertices a brush may move.
    ``tris`` are all triangles (edges likewise), ``visible_tris`` those of unhidden faces, and
    ``tri_uvs`` the corner UVs of ``tris``, NaN where a mesh has no UV map.
    """

    __slots__ = ("parts", "unmatched", "co", "start", "movable", "tris", "visible_tris", "edges", "tri_uvs")


def _read_uvs(obj, tri_loops):
    """UV coordinates of the corners of the loop triangles ``tri_loops`` of ``obj``'s mesh, just updated
    from Edit Mode, or None without a UV map. (In Edit Mode, the mesh's own UV data can't be read, but
    a copy's and the BMesh's can.)"""
    bm = bmesh.from_edit_mesh(obj.data)
    layer = bm.loops.layers.uv.active
    if layer is None:
        return None
    loop_count = len(obj.data.loops)
    copy = obj.to_mesh()
    try:
        uv = None
        if len(copy.loops) == loop_count and copy.uv_layers.active is not None:
            uv = np.empty(loop_count * 2, dtype=np.float32)
            copy.uv_layers.active.uv.foreach_get("vector", uv)
    finally:
        obj.to_mesh_clear()
    if uv is None:
        # Reading the BMesh loop by loop is much slower, but always works.
        uv = np.fromiter(
            (value for face in bm.faces for loop in face.loops for value in loop[layer].uv),
            dtype=np.float64, count=loop_count * 2,
        )
    return uv.astype(np.float64).reshape(-1, 2)[tri_loops]


def read_edited_meshes(context, body, *, selected_only=False, uvs=False, include_body=False):
    """Read every mesh in Edit Mode (but ``body``) for a stroke over all of them at once: their
    vertices are put together in one set of arrays, and so are their faces for the brush to follow.
    With ``include_body``, the body is read too, first (``parts[0]``).

    The meshes are read as displayed, which in Edit Mode can differ from the edit positions (shape
    keys shown with Shape Key Edit Mode, a posed Armature shown in Edit Mode), see `follow_displayed`.
    """
    result = _EditedMeshes()
    result.parts = []
    movables, all_edges, all_tris, visible, all_uvs = [], [], [], [], []
    first = 0
    objects = edited_meshes(context, body)
    if include_body:
        objects.insert(0, body)
    for obj in objects:
        # Edit mode keeps its changes in a BMesh: copy them to the mesh to read flags and faces in bulk.
        obj.update_from_editmode()
        mesh = obj.data
        count = len(mesh.vertices)
        # Positions are those of the active shape key, like the BMesh's: the mesh holds the basis.
        key = obj.active_shape_key
        start = np.empty(count * 3, dtype=np.float32)
        (mesh.vertices if key is None else key.data).foreach_get("co", start)
        start = start.reshape(-1, 3)
        hidden = np.empty(count, dtype=bool)
        mesh.vertices.foreach_get("hide", hidden)
        movable = ~hidden
        if selected_only:
            selected = np.empty(count, dtype=bool)
            mesh.vertices.foreach_get("select", selected)
            movable &= selected
        mesh.calc_loop_triangles()
        tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(-1, 3)
        tri_faces = np.empty(len(mesh.loop_triangles), dtype=np.int32)
        mesh.loop_triangles.foreach_get("polygon_index", tri_faces)
        face_hidden = np.empty(len(mesh.polygons), dtype=bool)
        mesh.polygons.foreach_get("hide", face_hidden)
        edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", edges)
        if uvs:
            tri_loops = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get("loops", tri_loops)
            tri_uvs = _read_uvs(obj, tri_loops.reshape(-1, 3))
            all_uvs.append(np.full((len(tris), 3, 2), np.nan) if tri_uvs is None else tri_uvs)

        movables.append(movable)
        all_tris.append(tris + first)
        # The brush follows the visible faces.
        visible.append(tris[~face_hidden[tri_faces]] + first)
        all_edges.append(edges.reshape(-1, 2) + first)
        result.parts.append(_EditedPart(obj, first, start))
        first += count

    result.unmatched = follow_displayed(context, result.parts)
    for part, movable in zip(result.parts, movables):
        if part.frozen is not None:
            movable &= ~part.frozen
    result.start = np.concatenate([part.start for part in result.parts])
    result.co = np.concatenate([part.origin for part in result.parts])
    result.movable = np.concatenate(movables)
    result.tris = np.concatenate(all_tris)
    result.visible_tris = np.concatenate(visible)
    result.edges = np.concatenate(all_edges)
    result.tri_uvs = np.concatenate(all_uvs) if uvs else None
    return result


class _EditMeshStroke(_BrushStroke):
    """A brush stroke over the meshes in Edit Mode, shared by Body Fit and Texture Relax.

    ``invoke`` builds ``self.stroke`` (with ``dab(center, radius, strength, falloff)`` returning the
    indices of moved vertices, ``co`` holding their positions and ``moved`` flagging them) and calls
    `_begin`. Moves are written back into the edit meshes (into the active shape key), and one Ctrl Z
    undoes the stroke on all of them. Esc puts every moved vertex back exactly.
    """

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (
            context.mode == 'EDIT_MESH' and
            obj is not None and obj.type == 'MESH' and
            context.area is not None and context.area.type == 'VIEW_3D' and
            context.region is not None and context.region.type == 'WINDOW'
        )

    def _begin(self, context, event, edited, settings, bvh=None):
        """Set the brush up over ``edited`` (an `_EditedMeshes`), place the first dab, and go modal. The brush
        follows ``bvh``, or a search tree over the visible faces as displayed."""
        for part in edited.unmatched:
            self.report({'WARNING'}, "'{:s}': modifiers shown in Edit Mode change its geometry, so its "
                                     "shape without them is used".format(part.obj.name))
        self.parts = edited.parts
        self.start = edited.start
        if bvh is None:
            bvh = BVHTree.FromPolygons(edited.co.tolist(), edited.visible_tris.tolist(), all_triangles=True)
        self.bvh = bvh
        # Mirroring follows the active mesh's options and axes.
        active = next((part.obj for part in self.parts if part.obj == context.object), self.parts[0].obj)
        self.matrix = active.matrix_world.copy()
        self.matrix_inv = self.matrix.inverted_safe()
        self.flips = _mirror_flips(active.data)

        self.region = context.region
        self.rv3d = context.region_data
        self.button = event.type
        self.radius = settings.radius
        self.strength = settings.strength
        self.use_pressure_radius = settings.use_pressure_radius
        self.use_pressure_strength = settings.use_pressure_strength
        self.falloff = settings.falloff
        self.spacing = settings.spacing / 100.0
        # Vertices moved since the edit mesh was last updated.
        self.pending = set()

        self.last_xy = (event.mouse_region_x, event.mouse_region_y)
        self.last_pressure = event.pressure
        self._dab(self.last_xy, event.pressure)
        self._update(context)

        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            self._stroke_to((event.mouse_region_x, event.mouse_region_y), event.pressure)
            # More moves queued after this one: the dabs wait in ``pending`` to be written with the last.
            if event.type == 'MOUSEMOVE':
                self._update(context)
        elif event.type == self.button and event.value == 'RELEASE':
            self._update(context)
            release_edited(self.parts)
            return {'FINISHED'} if self.stroke.moved.any() else {'CANCELLED'}
        elif event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            moved = np.flatnonzero(self.stroke.moved)
            if len(moved):
                self._write(moved, self.start[moved])
                context.area.tag_redraw()
            release_edited(self.parts)
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}

    def _dab(self, xy, pressure):
        radius_px = self.radius * (pressure if self.use_pressure_radius else 1.0)
        strength = self.strength * (pressure if self.use_pressure_strength else 1.0)
        if radius_px < 0.5 or strength <= 0.0:
            return
        hit = self._raycast(xy)
        if hit is None:
            return
        radius = self._world_radius(hit, radius_px)
        if not radius:
            return
        for center in (hit, *self._mirrored(hit)):
            self.pending.update(self.stroke.dab(np.array(center), radius, strength, self.falloff).tolist())

    def _update(self, context):
        if self.pending:
            moved = np.fromiter(self.pending, dtype=np.int64, count=len(self.pending))
            self.pending.clear()
            self._write(moved)
            context.area.tag_redraw()

    def _write(self, indices, local_co=None):
        """Store the positions of vertices ``indices`` (of the combined arrays) in their meshes: the
        stroke's current ones, or ``local_co`` (object space)."""
        write_edited(self.parts, indices, self.stroke.co[indices] if local_co is None else None, local_co)


def write_edited(parts, indices, co=None, local_co=None):
    """Store vertices ``indices`` (of the combined arrays of `read_edited_meshes`) in their edit meshes,
    displayed at ``co`` (world space), or at the edit positions ``local_co`` (object space); one row
    per index."""
    for part in parts:
        inside = (indices >= part.first) & (indices < part.first + part.count)
        if not inside.any():
            continue
        part_indices = indices[inside]
        if local_co is None:
            positions = part.to_edit(part_indices - part.first, co[inside])
        else:
            positions = local_co[inside]
        verts = part.edit_bm().verts
        verts.ensure_lookup_table()
        for index, position in zip((part_indices - part.first).tolist(), positions.tolist()):
            verts[index].co = position
        bmesh.update_edit_mesh(part.mesh, loop_triangles=True, destructive=False)


def release_edited(parts):
    """Let go of the BMeshes the parts kept for writing (see `_EditedPart.edit_bm`), when the stroke ends."""
    for part in parts:
        part.bm = None


class MAGIC_FIT_OT_body_fit(_EditMeshStroke, bpy.types.Operator):
    """Sculpt the meshes around the body. All their layers move together"""
    bl_idname = "magic_fit.body_fit"
    bl_label = "Body Fit Stroke"
    bl_options = {'UNDO', 'BLOCKING'}

    invert: BoolProperty(
        name="Invert",
        description="Swap Push Out and Tighten for this stroke",
        options={'SKIP_SAVE'},
    )

    def invoke(self, context, event):
        problem = check_fit_ready(context)
        if problem is not None:
            self.report({'WARNING'}, problem)
            return {'CANCELLED'}
        settings = context.scene.body_fit_brush
        body_object = context.scene.magic_fit.target
        body = fitting.BodySurface.from_object(body_object, context.evaluated_depsgraph_get())
        if body is None:
            self.report({'WARNING'}, "The body mesh has no faces")
            return {'CANCELLED'}
        edited = read_edited_meshes(context, body_object, selected_only=settings.use_selected_only)

        mode = settings.mode
        if self.invert:
            mode = {'PUSH': 'TIGHTEN', 'TIGHTEN': 'PUSH'}.get(mode, mode)
        self.stroke = fitting.FitStroke(
            body, edited.co, edited.movable,
            mode=mode,
            offset=settings.offset,
            layer_radius=settings.layer_radius,
            max_distance=settings.max_distance if settings.use_max_distance else None,
            edges=edited.edges,
            # The triangles tell which way the clothing faces and where its layers lie (see FitStroke).
            tris=edited.tris,
            smooth=settings.auto_smooth if settings.use_auto_smooth else 0.0,
            weld_distance=settings.seam_distance,
            fade_distance=settings.fade_distance if settings.use_fade else 0.0,
        )
        # With no face hidden, the stroke's search tree over the meshes as it found them is the one the brush
        # follows: the same positions and triangles, in the same order.
        bvh = None
        if self.stroke.layered and len(edited.visible_tris) == len(edited.tris):
            bvh = self.stroke._tree()
        return self._begin(context, event, edited, settings, bvh)


class MAGIC_FIT_OT_texture_relax(_EditMeshStroke, bpy.types.Operator):
    """Slide the vertices under the brush until the texture on them is even again. The shape doesn't change"""
    bl_idname = "magic_fit.texture_relax"
    bl_label = "Texture Relax Stroke"
    bl_options = {'UNDO', 'BLOCKING'}

    def invoke(self, context, event):
        problem = check_relax_ready(context)
        if problem is not None:
            self.report({'WARNING'}, problem)
            return {'CANCELLED'}
        settings = context.scene.texture_relax_brush
        edited = read_edited_meshes(context, None, selected_only=settings.use_selected_only, uvs=True)
        for part in edited.parts:
            if part.obj.data.uv_layers.active is None:
                self.report({'WARNING'}, "'{:s}' has no UV map, so it is left alone".format(part.obj.name))
        self.stroke = relaxing.RelaxStroke(
            edited.co, edited.tris, edited.tri_uvs, edited.movable,
            boundary=settings.boundary,
            weld_distance=settings.seam_distance,
        )
        return self._begin(context, event, edited, settings)


# Fit Move: the proportional size changes by this factor per wheel step or Page Up/Down, like Blender's,
# and mouse moves count this much while Shift is held.
PROPORTIONAL_STEP = 1.1
PRECISION = 0.1
AXES = (Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0)))
AXIS_COLORS = ((1.0, 0.21, 0.33, 1.0), (0.55, 0.86, 0.0, 1.0), (0.16, 0.56, 1.0, 1.0))
FIT_MOVE_HINTS = (
    "Confirm: Click, Enter   Cancel: Right-click, Esc   X, Y, Z: along an axis (Shift: not along it)   "
    "C: free   Wheel, Page Up/Down: proportional size   Shift: precise"
)
SQUISH_PRESS_HINTS = (
    "Confirm: Click, Enter   Cancel: Right-click, Esc   Down: press in   Up: take out   "
    "Wheel, Page Up/Down: proportional size   Shift: precise"
)


def _length_text(context, value):
    unit = context.scene.unit_settings
    if unit.system == 'NONE':
        return "{:.4f}".format(value)
    return bpy.utils.units.to_string(unit.system, 'LENGTH', value * unit.scale_length, precision=4)


def _draw_polyline(coords, color, width):
    shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", width)
    shader.uniform_float("color", color)
    batch_for_shader(shader, 'LINE_STRIP', {"pos": coords}).draw(shader)


class FitMoveOperator:
    """Fit Move, and what Fit Slide shares with it: the move the mouse leads, its keys and what it draws.
    Not an operator itself: Blender unhooks a registered operator when a subclass of it is registered."""

    value: FloatVectorProperty(
        name="Move",
        description="How far the selection moves",
        subtype='TRANSLATION',
        size=3,
    )
    release_confirm: BoolProperty(
        name="Confirm on Release",
        description="Finish when the mouse button that started the move is released",
        options={'HIDDEN', 'SKIP_SAVE'},
    )

    @classmethod
    def poll(cls, context):
        obj = context.object
        return context.mode == 'EDIT_MESH' and obj is not None and obj.type == 'MESH'

    def _body(self, context):
        """The object the move goes along, which is never moved itself: none."""
        return None

    def _engine(self, context, *args, **options):
        """What works out how far each vertex goes."""
        return moving.FitMove(*args, **options)

    def _read(self, context):
        """The meshes the move works on."""
        return read_edited_meshes(context, self._body(context))

    def _setup(self, context):
        """Read the edited meshes and work out how far each vertex goes. Returns why nothing can move, or
        None."""
        edited = self._read(context)
        if not edited.parts:
            return "Edit a mesh to move its vertices"
        selected = []
        for part in edited.parts:
            mask = np.empty(part.count, dtype=bool)
            part.mesh.vertices.foreach_get("select", mask)
            selected.append(mask)
        selected = np.concatenate(selected)
        if not (selected & edited.movable).any():
            return "Select the vertices to move"
        for part in edited.unmatched:
            self.report({'WARNING'}, "'{:s}': modifiers shown in Edit Mode change its geometry, so its "
                                     "shape without them is used".format(part.obj.name))
        tool = context.tool_settings
        settings = context.scene.fit_move
        self.move = self._engine(
            context, edited.co, edited.edges, selected, edited.movable,
            tris=edited.tris,
            proportional_size=tool.proportional_size if tool.use_proportional_edit else None,
            falloff=tool.proportional_edit_falloff,
            weld_distance=settings.seam_distance,
            fade_distance=settings.fade_distance if settings.use_fade else 0.0,
        )
        if not len(self.move.indices):
            return "Hidden vertices next to the selection keep it in place (Fade at Hidden)"
        self.parts = edited.parts
        self.local_start = edited.start
        self.center = Vector(edited.co[selected].mean(axis=0))
        # Every vertex moved so far, to put back when the proportional size shrinks or the move is cancelled.
        self.touched = self.move.indices
        return None

    def _apply(self, translation):
        write_edited(self.parts, self.touched, self.move.positions(translation, self.touched))

    def _between(self):
        """The mouse moved, with more moves queued after this one: the move catches up at the last of them
        (each vertex goes by the latest move alone)."""
        self.behind = True

    def _done(self, translation):
        """The move is confirmed, by ``translation``."""

    def _control(self):
        """The move the operator's properties ask for, as the engine takes it."""
        return np.array(self.value)

    def _store(self):
        """Keep the move the mouse made in the operator's properties, for the redo panel."""
        self.value = self.translation

    def _offset(self):
        """How far the selection's middle has gone, for what is drawn around it."""
        return self.translation

    def execute(self, context):
        problem = self._setup(context)
        if problem is not None:
            self.report({'WARNING'}, problem)
            return {'CANCELLED'}
        control = self._control()
        self._apply(control)
        release_edited(self.parts)
        self._done(control)
        return {'FINISHED'}

    def invoke(self, context, event):
        region = context.region
        if context.area is None or context.area.type != 'VIEW_3D' or region is None or region.type != 'WINDOW':
            self.report({'WARNING'}, "Move the mouse over the 3D Viewport")
            return {'CANCELLED'}
        problem = self._setup(context)
        if problem is not None:
            self.report({'WARNING'}, problem)
            return {'CANCELLED'}
        self.region = context.region
        self.rv3d = context.region_data
        # Where the mouse started, where it is, and where it counts as being (Shift slows it down).
        self.start_xy = Vector((event.mouse_region_x, event.mouse_region_y))
        self.last_xy = self.start_xy.copy()
        self.xy = self.start_xy.copy()
        self.axis = None
        self.plane = False
        self.translation = Vector((0.0, 0.0, 0.0))
        # Whether the mouse has moved since the meshes were last written (see `_between`).
        self.behind = False
        # What the move shows its text in, to clear again wherever the mouse is by then.
        self.area = context.area
        self.workspace = context.workspace
        self._handle = bpy.types.SpaceView3D.draw_handler_add(self._draw, (self,), 'WINDOW', 'POST_PIXEL')
        try:
            context.window_manager.modal_handler_add(self)
            self._show(context)
        except Exception:
            self._finish(context)
            raise
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        try:
            return self._step(context, event)
        except Exception:
            self._abort(context)
            raise

    def cancel(self, context):
        # Blender takes the operator down while it runs (a file is loaded, the area closes...).
        self._abort(context)

    def _step(self, context, event):
        kind, value = event.type, event.value
        if kind in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            xy = Vector((event.mouse_region_x, event.mouse_region_y))
            self.xy += (xy - self.last_xy) * (PRECISION if event.shift else 1.0)
            self.last_xy = xy
            if kind == 'MOUSEMOVE':
                self._update(context)
            else:
                self._between()
        elif kind in {'X', 'Y', 'Z'} and value == 'PRESS':
            axis, plane = 'XYZ'.index(kind), event.shift
            if (self.axis, self.plane) == (axis, plane):
                self.axis = None
            else:
                self.axis, self.plane = axis, plane
            self._update(context)
        elif kind == 'C' and value == 'PRESS':
            self.axis = None
            self._update(context)
        elif kind in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'PAGE_UP', 'PAGE_DOWN'} and value == 'PRESS':
            if self.move.size is not None:
                tool = context.tool_settings
                step = PROPORTIONAL_STEP if kind in {'WHEELDOWNMOUSE', 'PAGE_UP'} else 1.0 / PROPORTIONAL_STEP
                tool.proportional_size = self.move.size * step
                self.move.set_proportional(tool.proportional_size, tool.proportional_edit_falloff)
                self.touched = np.union1d(self.touched, self.move.indices)
                self._update(context)
        elif ((kind in {'RET', 'NUMPAD_ENTER', 'SPACE'} and value == 'PRESS') or
              (kind == 'LEFTMOUSE' and value == ('RELEASE' if self.release_confirm else 'PRESS'))):
            if self.behind:
                self._update(context)
            self._store()
            self._finish(context)
            self._done(np.array(self.translation))
            return {'FINISHED'}
        elif kind in {'RIGHTMOUSE', 'ESC'} and value == 'PRESS':
            self._abort(context)
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}

    def _translation(self):
        """The move for the mouse: in the view's plane, or along (or across) the chosen axis."""
        region, rv3d, center = self.region, self.rv3d, self.center
        if self.axis is None:
            a = view3d_utils.region_2d_to_location_3d(region, rv3d, self.start_xy, center)
            b = view3d_utils.region_2d_to_location_3d(region, rv3d, self.xy, center)
            return b - a
        axis = AXES[self.axis]
        hits = []
        for xy in (self.start_xy, self.xy):
            origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, xy)
            ray = origin + view3d_utils.region_2d_to_vector_3d(region, rv3d, xy)
            if self.plane:
                hit = intersect_line_plane(origin, ray, center, axis)
            else:
                closest = intersect_line_line(origin, ray, center, center + axis)
                hit = None if closest is None else closest[1]
            if hit is None:
                return Vector((0.0, 0.0, 0.0))
            hits.append(hit)
        move = hits[1] - hits[0]
        return move - axis * move.dot(axis) if self.plane else axis * move.dot(axis)

    def _update(self, context):
        self.behind = False
        self.translation = self._translation()
        self._apply(np.array(self.translation))
        self._show(context)

    def _show(self, context):
        move = self.translation
        text = "D: {:s}  ({:s})".format(
            "  ".join(_length_text(context, v) for v in move), _length_text(context, move.length),
        )
        if self.axis is not None:
            text += "   {:s} {:s}".format("locking" if self.plane else "along", "XYZ"[self.axis])
        if self.move.size is not None:
            text += "   Proportional size: " + _length_text(context, self.move.size)
        self.area.header_text_set(text)
        self.workspace.status_text_set(FIT_MOVE_HINTS)
        self.area.tag_redraw()

    def _finish(self, context):
        """Take the drawing and the texts down. Safe to call again, and after the area is gone."""
        release_edited(self.parts)
        handle, self._handle = self._handle, None
        if handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
        try:
            self.area.header_text_set(None)
            self.area.tag_redraw()
        except ReferenceError:
            pass
        try:
            self.workspace.status_text_set(None)
        except ReferenceError:
            pass

    def _abort(self, context):
        """Put the vertices back where they were and finish: for a move that ends without being confirmed."""
        try:
            write_edited(self.parts, self.touched, local_co=self.local_start[self.touched])
        except (ReferenceError, ValueError, RuntimeError):
            # The mesh is gone, or no longer in Edit Mode: nothing to put back.
            pass
        finally:
            self._finish(context)

    @staticmethod
    def _draw(self):
        """The proportional size around the selection, and the axis the move keeps to."""
        if bpy.context.region != self.region:
            return
        region, rv3d = self.region, self.rv3d
        offset = self._offset()
        center = view3d_utils.location_3d_to_region_2d(region, rv3d, self.center + offset)
        if center is None:
            return
        ui_scale = bpy.context.preferences.system.ui_scale
        gpu.state.blend_set('ALPHA')
        if self.axis is not None:
            start = view3d_utils.location_3d_to_region_2d(region, rv3d, self.center)
            reach = float(region.width + region.height)
            for axis in ([self.axis] if not self.plane else [k for k in range(3) if k != self.axis]):
                tip = view3d_utils.location_3d_to_region_2d(
                    region, rv3d, self.center + AXES[axis] * rv3d.view_distance * 0.1,
                )
                if start is None or tip is None or (tip - start).length < 1e-3:
                    continue
                along = (tip - start).normalized() * reach
                _draw_polyline([start - along, start + along], AXIS_COLORS[axis], 1.5 * ui_scale)
        if self.move.size is not None:
            side = rv3d.view_rotation @ Vector((1.0, 0.0, 0.0))
            edge = view3d_utils.location_3d_to_region_2d(
                region, rv3d, self.center + offset + side * self.move.size,
            )
            if edge is not None:
                radius = (edge - center).length
                segments = max(32, min(128, int(radius / 2)))
                circle = [(center.x + radius * math.cos(2.0 * math.pi * i / segments),
                           center.y + radius * math.sin(2.0 * math.pi * i / segments)) for i in range(segments + 1)]
                _draw_polyline(circle, (0.0, 0.0, 0.0, 0.45), 3.0 * ui_scale)
                _draw_polyline(circle, (1.0, 1.0, 1.0, 0.85), 1.5 * ui_scale)
        gpu.state.blend_set('NONE')


class MAGIC_FIT_OT_fit_move(FitMoveOperator, bpy.types.Operator):
    """Move the selected vertices. Proportional editing reaches along the mesh, not across gaps, keeps split seams closed and fades out toward hidden vertices"""
    bl_idname = "magic_fit.fit_move"
    bl_label = "Fit Move"
    bl_options = {'REGISTER', 'UNDO', 'BLOCKING'}


class MAGIC_FIT_OT_fit_slide(FitMoveOperator, bpy.types.Operator):
    """Slide the selected vertices along the body. They keep their distance from it and the mesh keeps its shape, so layers, thickness and details stay as they are"""
    bl_idname = "magic_fit.fit_slide"
    bl_label = "Fit Slide"
    # No redo panel: a slide follows the path the mouse led it along, which the one move the panel could
    # offer doesn't say.
    bl_options = {'UNDO', 'BLOCKING'}

    def _body(self, context):
        return context.scene.magic_fit.target

    def _engine(self, context, *args, **options):
        settings = context.scene.fit_move
        return sliding.FitSlide(
            self.body, *args,
            max_distance=settings.max_distance if settings.use_max_distance else None,
            **options,
        )

    def _setup(self, context):
        problem = check_slide_ready(context)
        if problem is not None:
            return problem
        self.body = fitting.BodySurface.from_object(self._body(context), context.evaluated_depsgraph_get())
        if self.body is None:
            return "The body mesh has no faces"
        problem = super()._setup(context)
        if problem is not None:
            return problem
        # How far the slide has come, the moves that took it there (each with the direction it was looked
        # at along, see `_view`), and the proportional size and the axis they were made with.
        self.slid = np.zeros(3)
        self.path = []
        self.size = self.move.size
        self.along = (None, False)
        if "SciPy" in dependencies.missing():
            self.report({'WARNING'}, "The mesh keeps less of its shape: {:s}".format(dependencies.problem()))
        return None

    def _view(self):
        """The direction the user looks along at the mouse. None for a move along an axis, which goes that
        way on the body rather than where the mouse is, and for a slide without a mouse."""
        if getattr(self, "rv3d", None) is None or self.axis is not None:
            return None
        return np.array(view3d_utils.region_2d_to_vector_3d(self.region, self.rv3d, self.xy))

    def _apply(self, translation):
        self._slide(translation)
        write_edited(self.parts, self.touched, self.move.co[self.touched])

    def _between(self):
        # A slide follows the path the mouse leads it along: it goes every step of the way, only writing the
        # meshes waits for the last move queued.
        super()._between()
        self.translation = self._translation()
        self._slide(np.array(self.translation))

    def _slide(self, translation):
        """Slide on to where ``translation`` takes the selection."""
        slide = self.move
        along = (getattr(self, "axis", None), getattr(self, "plane", False))
        if along != self.along:
            # Another axis: the slide starts over, as one move that way (a slide doesn't undo itself on the
            # way back, so what was slid before would stay in the result).
            self.along = along
            slide.restart()
            self.path = []
            self.slid = np.zeros(3)
        if slide.size != self.size:
            # Another proportional size: the same slide again, for what it reaches now.
            self.size = slide.size
            slide.restart()
            for delta, view in self.path:
                slide.slide(delta, view)
        delta = translation - self.slid
        if float(delta @ delta) > 0.0:
            view = self._view()
            slide.slide(delta, view)
            self.slid = translation
            # Short moves are kept as one, so sliding again takes as long as the path is, not as the mouse
            # was slow.
            last = self.path[-1] if self.path else None
            if (last is not None and (last[1] is None) == (view is None) and
                    float(last[0] @ last[0]) < sliding.MAX_STEP ** 2):
                self.path[-1] = (last[0] + delta, view)
            else:
                self.path.append((delta, view))
        self.touched = slide.touched


# Where the meshes were before the Squish moves that left them where they are (see `squishing.Memory`).
_squish_memory = squishing.Memory()


class MAGIC_FIT_OT_squish(FitMoveOperator, bpy.types.Operator):
    """Press the selected clothing into the body or move it, and squish the body with it: the skin under it goes in or out with it, and the skin around it bulges out by the volume that is pressed in"""
    bl_idname = "magic_fit.squish"
    bl_label = "Squish"
    bl_options = {'REGISTER', 'UNDO', 'BLOCKING'}

    # Taken from the Squish settings when a run doesn't say (see `invoke` and `execute`).
    mode: EnumProperty(name="Mode", items=SQUISH_MODES, options={'SKIP_SAVE'})
    depth: FloatProperty(
        name="Depth",
        description=(
            "How far the clothing goes into the skin, each part along the skin under it. Less than 0 takes it out"
        ),
        subtype='DISTANCE',
        options={'SKIP_SAVE'},
    )

    def invoke(self, context, event):
        if not self.properties.is_property_set("mode"):
            self.mode = context.scene.squish.mode
        return super().invoke(context, event)

    def execute(self, context):
        # A run from a script that gives a depth presses, one that gives a move moves.
        props = self.properties
        if not props.is_property_set("mode"):
            self.mode = ('PRESS' if props.is_property_set("depth") else
                         'MOVE' if props.is_property_set("value") else context.scene.squish.mode)
        return super().execute(context)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "mode")
        layout.prop(self, "depth" if self.mode == 'PRESS' else "value")

    def _control(self):
        return np.array((self.depth, 0.0, 0.0)) if self.mode == 'PRESS' else super()._control()

    def _store(self):
        if self.mode == 'PRESS':
            self.depth = self.translation[0]
        else:
            super()._store()

    def _offset(self):
        # A press takes the clothing in all around: its middle stays.
        return Vector((0.0, 0.0, 0.0)) if self.mode == 'PRESS' else self.translation

    def _step(self, context, event):
        # A press goes along the skin under the clothing, not along an axis.
        if self.mode == 'PRESS' and event.type in {'X', 'Y', 'Z', 'C'}:
            return {'RUNNING_MODAL'}
        return super()._step(context, event)

    def _translation(self):
        if self.mode != 'PRESS':
            return super()._translation()
        # How far the mouse went down the view, at the clothing: down presses in, up takes out.
        a = view3d_utils.region_2d_to_location_3d(self.region, self.rv3d, self.start_xy, self.center)
        b = view3d_utils.region_2d_to_location_3d(self.region, self.rv3d, self.start_xy + Vector((0.0, 1.0)),
                                                  self.center)
        return Vector(((self.start_xy.y - self.xy.y) * (b - a).length, 0.0, 0.0))

    def _show(self, context):
        if self.mode != 'PRESS':
            return super()._show(context)
        depth = self.translation[0]
        text = "Depth: {:s} {:s}".format(_length_text(context, abs(depth)), "out" if depth < 0.0 else "in")
        if self.move.size is not None:
            text += "   Proportional size: " + _length_text(context, self.move.size)
        self.area.header_text_set(text)
        self.workspace.status_text_set(SQUISH_PRESS_HINTS)
        self.area.tag_redraw()

    def _read(self, context):
        # The body is edited along with the clothing, and comes first.
        edited = read_edited_meshes(context, context.scene.squish.body, include_body=True)
        self.body_count = edited.parts[0].count
        self.meshes = tuple((part.obj.name, part.count) for part in edited.parts)
        return edited

    def _engine(self, context, co, edges, selected, movable, *, tris, **options):
        settings = context.scene.squish
        # Selected skin doesn't count (see `squishing.SquishMove`).
        self.clothing = np.array(selected, dtype=bool)
        self.clothing[:self.body_count] = False
        self.clothing_selected = bool((self.clothing & movable).any())
        return squishing.SquishMove(
            co, edges, tris, selected, movable, self.body_count,
            width=settings.bulge_width,
            bulge=settings.bulge,
            max_gap=settings.max_gap,
            rest=_squish_memory.start(self.meshes, co),
            press=self.mode == 'PRESS',
            **options,
        )

    def _done(self, translation):
        # Where the move left the meshes, for the next move to be worked out on where they were before it.
        after = self.move.start.copy()
        after[self.touched] = self.move.positions(translation, self.touched)
        _squish_memory.moved(after, afresh=self.move.slides(translation))

    def _setup(self, context):
        problem = check_squish_ready(context)
        if problem is not None:
            return problem
        self.clothing_selected = True
        problem = super()._setup(context)
        if problem is not None:
            # Only skin selected: the skin moves only with the clothing.
            return problem if self.clothing_selected else "Select the clothing to move: the body moves only with it"
        # The move is worked out at the selected clothing, not at skin selected with it.
        self.center = Vector(self.move.start[self.clothing].mean(axis=0))
        if dependencies.missing():
            self.report({'WARNING'}, "The skin around doesn't bulge: {:s}".format(dependencies.problem()))
        return None


def _rip_places(rips):
    """How many separate places the rips found are at: their sides, joined by what they're matched to."""
    nodes = rips.nodes()
    if not len(nodes):
        return 0
    links = [rips.pairs,
             np.stack((rips.point_node, rips.tail[rips.point_edge]), axis=1),
             np.stack((rips.tail, rips.head), axis=1)]
    on_rip = np.zeros(len(rips.node_co), dtype=bool)
    on_rip[nodes] = True
    links = np.concatenate(links)
    links = links[on_rip[links].all(axis=1)]
    labels, _count = fitting._connected(len(rips.node_co), links)
    return len(np.unique(labels[nodes]))


def _selected_vertices(parts):
    selected = []
    for part in parts:
        mask = np.empty(part.count, dtype=bool)
        part.mesh.vertices.foreach_get("select", mask)
        selected.append(mask)
    return np.concatenate(selected)


class MAGIC_FIT_OT_find_rips(bpy.types.Operator):
    """Select the rips in the meshes being edited: open edges facing each other across a small gap, where the
    mesh was pulled apart. Cracks the model came with can show up too: deselect what should stay open, then
    Close Rips"""
    bl_idname = "magic_fit.find_rips"
    bl_label = "Find Rips"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.object
        if context.mode != 'EDIT_MESH' or obj is None or obj.type != 'MESH':
            cls.poll_message_set("Edit a mesh to find its rips")
            return False
        return True

    def execute(self, context):
        settings = context.scene.close_rips
        edited = read_edited_meshes(context, None)
        for part in edited.unmatched:
            self.report({'WARNING'}, "'{:s}': modifiers shown in Edit Mode change its geometry, so its "
                                     "shape without them is used".format(part.obj.name))
        rips = mending.find(edited.co, edited.tris, edited.movable, settings.max_gap)
        found = np.zeros(len(edited.co), dtype=bool)
        found[rips.vertices()] = True
        found &= edited.movable
        if not found.any():
            self.report({'INFO'}, "No rips found: no open edges face each other within Max Gap")
            return {'CANCELLED'}
        # Rips are open edges, which only vertex selection shows (edges and faces aren't selected from vertices).
        tool_settings = context.tool_settings
        to_vertices = not tool_settings.mesh_select_mode[0]
        if to_vertices:
            tool_settings.mesh_select_mode = (True, False, False)
        for part in edited.parts:
            bm = bmesh.from_edit_mesh(part.mesh)
            if to_vertices:
                bm.select_mode = {'VERT'}
            bm.verts.ensure_lookup_table()
            for face in bm.faces:
                face.select_set(False)
            for vert, select in zip(bm.verts, found[part.first:part.first + part.count].tolist()):
                vert.select_set(select)
            bm.select_flush_mode()
            bmesh.update_edit_mesh(part.mesh, loop_triangles=False, destructive=False)
        self.report({'INFO'}, "Selected {:d} rip(s). Deselect what should stay open, then Close Rips".format(
            _rip_places(rips)))
        return {'FINISHED'}


class MAGIC_FIT_OT_close_rips(bpy.types.Operator):
    """Pull the rips in the selection back together: open edges facing each other across a small gap meet
    halfway, and the mesh around them follows smoothly. With Weld, they're joined into one piece"""
    bl_idname = "magic_fit.close_rips"
    bl_label = "Close Rips"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.object
        if context.mode != 'EDIT_MESH' or obj is None or obj.type != 'MESH':
            cls.poll_message_set("Edit a mesh to close its rips")
            return False
        return True

    def execute(self, context):
        settings = context.scene.close_rips
        edited = read_edited_meshes(context, None)
        allowed = _selected_vertices(edited.parts) & edited.movable
        if not allowed.any():
            self.report({'WARNING'}, "Select the rips to close (Find Rips selects them)")
            return {'CANCELLED'}
        for part in edited.unmatched:
            self.report({'WARNING'}, "'{:s}': modifiers shown in Edit Mode change its geometry, so its "
                                     "shape without them is used".format(part.obj.name))
        rips = mending.find(edited.co, edited.tris, allowed, settings.max_gap)
        if not rips.count:
            self.report({'INFO'}, "No rips in the selection: select both sides of a rip, within Max Gap")
            return {'CANCELLED'}
        co = mending.close(rips, edited.movable, settings.spread)
        moved = np.flatnonzero(np.any(co != edited.co, axis=1))
        write_edited(edited.parts, moved, co[moved])
        merged = apart = 0
        if settings.use_weld:
            plan = np.array(mending.weld_plan(rips, co), dtype=np.float64).reshape(-1, 4)
            ids = plan[:, :3].astype(np.int64)
            # Only vertices of one mesh can be merged: rips between meshes close, but stay apart.
            apart = len(plan)
            for part in edited.parts:
                inside = ((ids >= part.first) & (ids < part.first + part.count)).all(axis=1)
                if not inside.any():
                    continue
                apart -= int(inside.sum())
                local = [(int(v), int(a), int(b), float(t)) for (v, a, b), t in
                         zip((ids[inside] - part.first).tolist(), plan[inside, 3].tolist())]
                bm = bmesh.from_edit_mesh(part.mesh)
                merged += mending.weld(bm, local)
                bmesh.update_edit_mesh(part.mesh, loop_triangles=True, destructive=True)
        places = _rip_places(rips)
        if apart:
            self.report({'WARNING'}, "Closed {:d} rip(s) and merged {:d} vertices. {:d} vertices meet another "
                                     "mesh, so they aren't merged: join the meshes to weld them".format(
                                         places, merged, apart))
        elif settings.use_weld:
            self.report({'INFO'}, "Closed {:d} rip(s) and merged {:d} vertices".format(places, merged))
        else:
            self.report({'INFO'}, "Closed {:d} rip(s)".format(places))
        return {'FINISHED'}


def restore_meshes(context):
    """The meshes Take Snapshot and Restore Structure work on: those being edited, else the selected ones (or
    the active one when none is selected)."""
    if context.mode == 'EDIT_MESH':
        return [obj for obj in context.objects_in_mode_unique_data if obj.type == 'MESH']
    meshes = [obj for obj in context.selected_objects if obj.type == 'MESH']
    if not meshes and context.object is not None and context.object.type == 'MESH':
        meshes = [context.object]
    return meshes


def _poll_restore(cls, context, need_snapshot):
    if context.mode not in {'OBJECT', 'EDIT_MESH'}:
        cls.poll_message_set("Works in Object Mode and Edit Mode")
        return False
    meshes = restore_meshes(context)
    if not meshes:
        cls.poll_message_set("Select a mesh first")
        return False
    if need_snapshot and not any(restoring.snapshot_of(obj) is not None for obj in meshes):
        cls.poll_message_set("Take a snapshot before editing the mesh")
        return False
    return True


class MAGIC_FIT_OT_take_snapshot(bpy.types.Operator):
    """Keep the selected meshes as they are now, before refitting, sculpting or merging their vertices. Restore
    Structure puts their vertex structure, layers and normals back from it afterwards"""
    bl_idname = "magic_fit.take_snapshot"
    bl_label = "Take Snapshot"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _poll_restore(cls, context, False)

    def execute(self, context):
        meshes = restore_meshes(context)
        edit = context.mode == 'EDIT_MESH'
        if edit:
            bpy.ops.object.mode_set(mode='OBJECT')
        try:
            for obj in meshes:
                restoring.take(obj)
        finally:
            if edit:
                bpy.ops.object.mode_set(mode='EDIT')
        self.report({'INFO'}, "Took a snapshot of {:s}".format(
            "'{:s}'".format(meshes[0].name) if len(meshes) == 1 else "{:d} meshes".format(len(meshes))))
        return {'FINISHED'}


class MAGIC_FIT_OT_discard_snapshot(bpy.types.Operator):
    """Forget the snapshots of the selected meshes"""
    bl_idname = "magic_fit.discard_snapshot"
    bl_label = "Discard Snapshot"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _poll_restore(cls, context, True)

    def execute(self, context):
        edit = context.mode == 'EDIT_MESH'
        meshes = restore_meshes(context)
        if edit:
            bpy.ops.object.mode_set(mode='OBJECT')
        try:
            for obj in meshes:
                restoring.discard(obj)
        finally:
            if edit:
                bpy.ops.object.mode_set(mode='EDIT')
        return {'FINISHED'}


class MAGIC_FIT_OT_restore_structure(bpy.types.Operator):
    """Put the snapshot's structure back into the meshes as they are now: merged vertices are split again, rows,
    seams and layers go back to how they were laid out, and the normals come back, all in the shape the edits
    gave the mesh. In Edit Mode, only the selected vertices"""
    bl_idname = "magic_fit.restore_structure"
    bl_label = "Restore Structure"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _poll_restore(cls, context, True)

    def execute(self, context):
        settings = context.scene.magic_fit_restore
        if not settings.use_shape and not settings.use_normals:
            self.report({'WARNING'}, "Turn on Shape or Normals: there's nothing to restore otherwise")
            return {'CANCELLED'}
        problem = easing.unavailable() if settings.use_shape else None
        if problem is not None:
            self.report({'ERROR'}, problem)
            return {'CANCELLED'}
        edit = context.mode == 'EDIT_MESH'
        meshes = [obj for obj in restore_meshes(context) if restoring.snapshot_of(obj) is not None]
        results = []
        if edit:
            bpy.ops.object.mode_set(mode='OBJECT')
        try:
            for obj in meshes:
                # The settings are lengths in the scene, the mesh's own are those of the object.
                scale = sum(abs(axis) for axis in obj.matrix_world.to_scale()) / 3.0 or 1.0
                try:
                    done = restoring.restore_object(obj, settings.reach / scale, settings.layer_range / scale,
                                                    settings.use_shape, settings.use_normals, selected=edit)
                except restoring.RestoreError as error:
                    self.report({'WARNING'}, str(error))
                    continue
                if done is not None:
                    results.append((obj, done, scale))
        finally:
            if edit:
                bpy.ops.object.mode_set(mode='EDIT')
        if not results:
            if edit:
                self.report({'WARNING'}, "Select the vertices to restore, or leave Edit Mode for the whole mesh")
            return {'CANCELLED'}
        for obj, done, scale in results:
            parts = []
            if done.split:
                parts.append("{:d} merged vertices split again".format(done.split))
            if done.faces:
                parts.append("{:d} face(s) the merge took made again".format(done.faces))
            if done.moved:
                parts.append("{:d} vertices moved, up to {:.1f} mm".format(done.moved, done.farthest * scale * 1000.0))
            if done.normals:
                parts.append("normals put back")
            if done.deleted:
                parts.append("{:d} deleted face(s) stay deleted".format(done.deleted))
            self.report({'INFO'}, "'{:s}': {:s}".format(obj.name, ", ".join(parts) if parts else
                                                        "nothing to restore, it has its snapshot's structure"))
            if done.other:
                self.report({'WARNING'}, "'{:s}': {:d} face(s) aren't the snapshot's (cut or added since) and stay as "
                                         "they are".format(obj.name, done.other))
        return {'FINISHED'}


def _unweighted_message(stroke, mesh):
    return (
        "{:d} vertices of '{:s}' had no body weights and there was no body to take them from, so they "
        "hang from the skirt bones only".format(len(stroke.unweighted), mesh.name)
    )


def _report_auto(operator, stroke, obj):
    """What Skirt's Auto kept on the body of ``obj``, and what it couldn't clear."""
    operator.report({'INFO'}, "'{:s}': {:.0%} of the weight below the hips kept on the body to clear "
                              "Customize+ scaling".format(obj.name, stroke.kept_on_body()))
    clipping = stroke.clipping()
    if clipping:
        operator.report({'WARNING'}, "{:d} vertices of '{:s}' clip more than 2 mm into the scaled body even with "
                                     "all their body weight".format(clipping, obj.name))
    if stroke.untested:
        operator.report({'WARNING'}, "The body has no {:s} weights, so Auto didn't test them".format(
            " or ".join(stroke.untested)))


def _unhidden_vertices(mesh, masked):
    """Vertices Skirt Weights and Heel Weights may change: not hidden, and selected when ``masked``
    selection masking is on."""
    hidden = np.zeros(len(mesh.vertices), dtype=bool)
    mesh.vertices.foreach_get("hide", hidden)
    allowed = ~hidden
    mask = _selection_mask(mesh) if masked else None
    if mask is not None:
        allowed &= mask
    return np.flatnonzero(allowed)


class _WholeMeshWeights:
    """Skirt Weights and Heel Weights: the brush's goal for every vertex of the mesh at once."""
    bl_options = {'REGISTER', 'UNDO'}
    kind = ''
    nothing_changed = ""

    @classmethod
    def poll(cls, context):
        problem = check_whole_mesh_ready(context, cls.kind)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        _prop, _check, what, engine, error_type, _no_body = WHOLE_MESH[self.kind]
        settings = context.scene.magic_fit
        targets = whole_mesh_targets(context, settings, self.kind)
        # Everything is set up before any weights change, so a problem leaves every mesh as it was.
        try:
            strokes = [engine.build_stroke(context, obj, settings) for obj in targets]
        except error_type as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        changed = 0
        for obj, stroke in zip(targets, strokes):
            masked = context.mode == 'PAINT_WEIGHT' and obj == context.object
            verts = _unhidden_vertices(obj.data, masked)
            stroke.apply(verts, np.ones(len(verts)))
            if getattr(stroke, "unweighted", None):
                self.report({'WARNING'}, _unweighted_message(stroke, obj.data))
            if getattr(stroke, "auto", False):
                _report_auto(self, stroke, obj)
            created = stroke.created_group_names()
            if created:
                self.report({'INFO'}, "Added vertex groups to '{:s}': {:s}".format(obj.name, ", ".join(created)))
            if stroke.modified:
                changed += 1
                obj.data.update()
        if not changed:
            self.report({'INFO'}, self.nothing_changed)
            return {'CANCELLED'}
        self.report({'INFO'}, "Gave {:s} to {:d} mesh(es)".format(what, changed))
        return {'FINISHED'}


class MAGIC_FIT_OT_skirt_weights(_WholeMeshWeights, bpy.types.Operator):
    """Give the whole mesh skirt bone weights below the hips, blended with its body weights. Uses the same
    Skirt settings as the brush"""
    bl_idname = "magic_fit.skirt_weights"
    bl_label = "Skirt Weights"
    kind = 'SKIRT'
    nothing_changed = "Nothing changed: no part of the mesh hangs below Blend Start, or it has its skirt weights already"


class MAGIC_FIT_OT_heel_weights(_WholeMeshWeights, bpy.types.Operator):
    """Make the whole mesh rigid below the ankle, so the foot only follows the ankle bone. Give it to the
    foot's skin too, or the toes poke through. Uses the same Heels settings as the brush"""
    bl_idname = "magic_fit.heel_weights"
    bl_label = "Heel Weights"
    kind = 'HEELS'
    nothing_changed = "Nothing changed: no part of the mesh is below the ankle, or it has its heel weights already"


def connect_targets(context):
    """The meshes Connect Parts works on: the selected ones and the active one, each mesh data once,
    never the body."""
    body = context.scene.magic_fit.target
    result = []
    seen = set()
    for obj in [context.object, *context.selected_objects]:
        if obj is None or obj.type != 'MESH' or obj == body or obj.data.as_pointer() in seen:
            continue
        seen.add(obj.data.as_pointer())
        result.append(obj)
    return result


def check_connect_ready(context):
    """Why the Connect Parts button can't be used right now, or None when it can."""
    if context.mode not in {'OBJECT', 'PAINT_WEIGHT'}:
        return "Connect parts in Object or Weight Paint mode"
    targets = connect_targets(context)
    if not targets:
        obj = context.object
        if obj is not None and obj == context.scene.magic_fit.target:
            return "Select meshes other than the body"
        return "Select the meshes to connect"
    if not any(smoothing.smoothed_groups(obj) for obj in targets):
        return "No weights to connect"
    return None


class MAGIC_FIT_OT_connect_parts(bpy.types.Operator):
    """Give loose parts that lie on bigger ones (belts, loops, flaps, buckles) the weights of what they lie on,
    so they move together when bones bend or scale. Works on every selected mesh"""
    bl_idname = "magic_fit.connect_parts"
    bl_label = "Connect Parts"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        problem = check_connect_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        settings = context.scene.magic_fit
        targets = connect_targets(context)
        try:
            strokes, tris, edges = connecting.build(context, targets, settings)
        except connecting.ConnectError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        allowed = []
        for obj in targets:
            masked = context.mode == 'PAINT_WEIGHT' and obj == context.object
            mask = np.zeros(len(obj.data.vertices), dtype=bool)
            mask[_unhidden_vertices(obj.data, masked)] = True
            allowed.append(mask)
        connected = connecting.connect(strokes, tris, edges, allowed=allowed, **connecting.stroke_params(settings))
        changed = 0
        for obj, stroke in zip(targets, strokes):
            created = stroke.created_group_names()
            if created:
                self.report({'INFO'}, "Added vertex groups to '{:s}': {:s}".format(obj.name, ", ".join(created)))
            if stroke.modified:
                changed += 1
                obj.data.update()
        if not changed:
            self.report({'INFO'}, "Nothing changed: no part lies within Distance of a bigger one, or they are "
                                  "connected already")
            return {'CANCELLED'}
        self.report({'INFO'}, "Connected {:d} part(s) in {:d} mesh(es)".format(sum(connected), changed))
        return {'FINISHED'}


def _match_text(matches, count=6):
    return ",".join("{:d}:{:.3f}".format(number, score) for number, score in matches[:count])


def parse_matches(text):
    """(number, score) pairs from `HairWeightsState.matches`."""
    result = []
    for item in text.split(","):
        number, _sep, score = item.partition(":")
        try:
            result.append((int(number), float(score)))
        except ValueError:
            continue
    return result


def hair_skeleton_text(reference, race, number):
    """How the report and the panel name a hair skeleton."""
    if not number:
        return "no hair skeleton (EST entry 0: the body's hair bones only)"
    hairs = reference.vanilla_hairs(race, number)
    used = ""
    if hairs:
        shown = ", ".join(str(h) for h in hairs[:4]) + (", ..." if len(hairs) > 4 else "")
        used = "; the game's hair{:s} {:s} use{:s} it".format("s" if len(hairs) > 1 else "", shown,
                                                                 "" if len(hairs) > 1 else "s")
    return "hair skeleton {:s} (EST entry {:d}{:s})".format(hairing.skeleton_label(number), number, used)


REBUILD_DESCRIPTION = "Build the hair's bone chains again from its shape. Your bone edits are lost"
# The chain count settings' names in reports, by area (`hairrig.AREAS`).
AREA_LABELS = {"back": "Back", "ponytail": "Ponytail", "left": "Left Side", "right": "Right Side", "bangs": "Bang",
               "bun": "Bun"}
# The chain count setting of each area.
AREA_SETTINGS = {"back": "hair_back_chains", "ponytail": "hair_ponytail_chains", "left": "hair_side_chains_left",
                 "right": "hair_side_chains_right", "bangs": "hair_bang_chains", "bun": "hair_bun_chains"}
# What the build reports when Bun Chains asked for a chain and the hair has no bun for one.
NO_BUN_NOTE = "No bun or topknot standing on the head found for Bun Chains: none built"


def hair_chain_counts(settings):
    """The chain counts in the Hair settings (`hairrig.ChainCounts`)."""
    return hairrig.ChainCounts(**{area: getattr(settings, name) for area, name in AREA_SETTINGS.items()})


def hair_count_areas(settings, short):
    """The areas whose chain counts the chains are built with: on short hair the bangs only; else the back or,
    with Hair Type Ponytail, the tail, then the sides and the bangs."""
    if short:
        return ["bangs"]
    return ["ponytail" if settings.hair_type == 'PONYTAIL' else "back", "left", "right", "bangs"]


def chain_count_notes(settings, made, short):
    """What the build reports of the chain counts: short hair's chains around the head, each area with fewer
    chains than its count asks (``made``, `hairrig.plan_layout`) but some, and on hair that isn't short each area
    asked for that got none; Bun Chains on any hair. Short hair with Bang Chains 0 says nothing of its bangs. Bangs
    with no fringe but strands framing the face that got chains of their own (``made["strands"]``) say how many."""
    notes = []
    if short and settings.hair_bang_chains:
        notes.append("Short hair: {:s} all around the head (Bang Chains)".format(hairrig.counted(made["bangs"], "chain")))
    for area in hair_count_areas(settings, short) + ["bun"]:
        asked = getattr(settings, AREA_SETTINGS[area])
        if 0 < made[area] < asked:
            notes.append("Built {:d} of {:d} {:s} chains: too little hair there for more".format(
                made[area], asked, AREA_LABELS[area]))
        elif asked and not made[area] and area == "bun":
            notes.append(NO_BUN_NOTE)
        elif asked and not made[area] and area == "bangs" and made.get("strands") and not short:
            notes.append("No fringe found for Bang Chains: built {:s} on the strands framing the face".format(
                hairrig.counted(made["strands"], "chain")))
        elif asked and not made[area] and not short:
            notes.append("No hair found for {:s} Chains: none built".format(AREA_LABELS[area]))
    return notes


def idle_buns(chains, names, weights):
    """The numbers ("02") of the bun chains among ``chains`` (the rig state's) whose bones have no weight in
    ``weights`` (`hairing.hair_weights`, columns ``names``) above `hairing.LAYER_CUTOFF`: no hair stands off the head
    around them (a kind set by hand on a chain lying on the cap, or bones moved away)."""
    column = {name: k for k, name in enumerate(names)}
    idle = []
    for index, chain in enumerate(chains):
        bones = [name for name in chain.bones.split(",") if name]
        if chain.kind != "bun" or not bones:
            continue
        held = [column[name] for name in bones if name in column]
        if not held or float(weights[:, held].max(initial=0.0)) < hairing.LAYER_CUTOFF:
            match = hairrig.BONE_PATTERN.fullmatch(bones[0])
            idle.append("{:02d}".format(int(match.group(1)) if match is not None else index + 1))
    return idle


def joined_rests(rests):
    """The rest geometries ``rests`` (`straighten.rest_geometry`) as one hair: (points, triangles)."""
    points = np.concatenate([rest.co for rest in rests])
    starts = np.cumsum([0] + [len(rest.co) for rest in rests[:-1]])
    tris = np.concatenate([np.asarray(rest.tris, dtype=np.int64).reshape(-1, 3) + start
                           for rest, start in zip(rests, starts)])
    return points, tris


class MAGIC_FIT_OT_hair_weights(bpy.types.Operator):
    """Replace the hair's weights with FFXIV hair bone weights. Uses the best-fitting hair skeleton, the
    picked one or the hair's own, and adds its bones to the hair's armature, or to a new one"""
    bl_idname = "magic_fit.hair_weights"
    bl_label = "Hair Weights"
    bl_options = {'REGISTER', 'UNDO'}

    skeleton: IntProperty(
        name="Hair Skeleton",
        description="Hair skeleton to use instead of the one in the settings (-1: use the settings)",
        default=-1,
        min=-1,
        options={'HIDDEN', 'SKIP_SAVE'},
    )
    rebuild: BoolProperty(
        name="Rebuild Chains",
        description=REBUILD_DESCRIPTION,
        default=False,
        options={'HIDDEN', 'SKIP_SAVE'},
    )

    @classmethod
    def description(cls, _context, properties):
        if properties.rebuild:
            return REBUILD_DESCRIPTION
        if properties.skeleton >= 0:
            return "Weight the hair with this hair skeleton instead, and keep it picked"
        return cls.__doc__

    @classmethod
    def poll(cls, context):
        problem = check_hair_weights_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        return MAGIC_FIT_OT_hair_weights.give(self, context, self.skeleton, self.rebuild)

    def give(self, context, skeleton, rebuild):
        """Hair Weights with hair skeleton ``skeleton`` (-1: the one in the settings) and Rebuild Chains
        ``rebuild``. ``self`` is the operator that reports and cancels: this button, or Try Another EST Entry
        (`MAGIC_FIT_OT_pick_hair_skeleton`), which calls it as ``MAGIC_FIT_OT_hair_weights.give(self, ...)``."""
        settings = context.scene.magic_fit
        targets = hair_targets(context, settings)
        reference = hairing.Reference.get()
        race = settings.hair_race
        # Own Skeleton: chains built from the hair's shape on its armature, kept as the user edits them.
        # Rebuild Chains picks it (once it worked), whatever the mode was.
        custom = skeleton < 0 and (rebuild or settings.hair_skeleton_mode == 'CUSTOM')
        armature = next((found for found in map(hairing.weighted_armature, targets) if found is not None), None)
        # One hair has one EST entry: parts of it weighted before (on its armature, or in its collection
        # while this part has none yet) are matched along, and lend it their armature.
        parts = hairing.hair_parts(context, targets, armature, race)
        if armature is None and parts:
            armature = hairing.weighted_armature(parts[0])
        # The poll checks this in Own Skeleton mode only; Rebuild Chains may come from another mode.
        if custom and armature is not None and context.view_layer.objects.get(armature.name) is None:
            self.report({'ERROR'}, "Armature '{:s}' is not in the view layer: Own Skeleton edits its bones".format(
                armature.name))
            return {'CANCELLED'}
        offset = hairing.armature_offset(armature, reference.rig(race, 0))
        matches = None
        best = not custom and skeleton < 0 and settings.hair_skeleton_mode != 'PICK'
        # A picked skeleton still gets the best matches, for the panel to suggest, unless the hair has them.
        matching = not custom and (best or any(target.magic_fit_hair.race != race or not target.magic_fit_hair.matches
                                               for target in targets))
        # The other parts are read only to be matched along (or have chains built over them) or held to,
        # together with the targets: each read puts posed armatures in their rest position and back, evaluating
        # the scene twice.
        read = parts if custom or matching or settings.hair_layer_range > 0.0 else []
        rests = straighten.rest_geometry(context, targets + read, ('INDEXED',) * (len(targets) + len(read)))
        rests, part_rests = rests[:len(targets)], rests[len(targets):]
        whole = rests + part_rests
        if matching:
            points = np.concatenate([rest.co for rest in whole])
            starts = np.cumsum([0] + [len(rest.co) for rest in whole[:-1]])
            tris = np.concatenate([rest.tris + start for rest, start in zip(whole, starts)])
            try:
                matches = hairing.rank_skeletons(points, tris, race, offset=offset, reference=reference,
                                                 hang_start=settings.hair_hang_start,
                                                 hang_length=settings.hair_hang_length)
            except hairing.HairError as error:
                if best:
                    self.report({'ERROR'}, str(error))
                    return {'CANCELLED'}
        if custom:
            number = 0
        elif skeleton >= 0:
            number = skeleton
            if number and not reference.has_skeleton(race, number):
                self.report({'ERROR'}, "{:s} has no hair skeleton {:s}".format(
                    hairing.RACE_NAMES[race], hairing.skeleton_label(number)))
                return {'CANCELLED'}
        elif not best:
            number = settings.hair_skeleton
        else:
            number = matches[0][0]
            if parts:
                self.report({'INFO'}, "Matched together with the hair's other part{:s}: {:s}".format(
                    "s" if len(parts) > 1 else "", ", ".join("'{:s}'".format(part.name) for part in parts)))
        rig = reference.rig(race, number).moved(offset)
        wanted = [hairing.HEAD, hairing.NECK, hairing.UPPER_BACK]
        if not custom:
            wanted += [bone.name for bone in rig.hair_bones()]
        if race in hairing.EAR_RACES and settings.hair_ears:
            wanted += list(hairing.EARS)
        new = armature is None
        if new:
            collection = targets[0].users_collection[0] if targets[0].users_collection else context.scene.collection
            armature = hairing.new_armature(context, "Hair Skeleton", collection)
        built = None   # the hair's own bones, when its chains are built (again)
        renamed = []
        # Meshes weighted with the rig for the first time: their hair may hang where no chain is.
        joining = [obj for obj in targets if custom and (not obj.magic_fit_hair.custom
                                                         or obj.magic_fit_hair.race != race)]
        unreached = []   # those of them left out of chains the user edited
        before = armature.magic_fit_hair_rig.bones_hash
        old_bones = {bone.name for bone in armature.data.bones if bone.name.startswith(hairrig.BONE_PREFIX)}
        try:
            added = hairing.ensure_bones(context, armature, rig, wanted)
            # A rig without hair bones (nothing hung when it was built, or the user deleted them all) has no
            # edits to keep: it counts as none, so hair added since gets its chains.
            empty = not any(bone.name.startswith(hairrig.BONE_PREFIX) for bone in armature.data.bones)
            have = not empty and hairrig.has_rig(armature, race)
            # A mesh joining chains built without it gets them built again over the whole hair, unless the
            # user edited the bones: those are kept, and the mesh hangs from them as they are.
            again = bool(joining) and have and not hairrig.rig_edited(armature)
            if custom and joining and have and not again:
                # How far the hair's cap lies off the head, as kept when its chains were built; for a rig built
                # before it was kept, measured from the joining part.
                stored = armature.magic_fit_hair_rig.cap_depth
                unreached = [obj for obj, rest in zip(targets, rests) if obj in joining and hairrig.hangs(
                    rest.co, rig, cap=stored if stored >= 0.0 else hairing.cap_depth(rest.co, rest.tris, rig))]
            if custom and (rebuild or again or not have):
                # Built over the whole hair, its other parts too, as the matching sees it.
                points, tris = joined_rests(whole)
                # How far the hair's cap lies off the head, measured over the whole hair; the rig state keeps it.
                cap = hairing.cap_depth(points, tris, rig)
                counts = hair_chain_counts(settings)
                plans, made, short = hairrig.plan_layout(points, tris, rig, cap=cap, spacing=settings.hair_chain_spacing,
                                                         ponytail=settings.hair_type == 'PONYTAIL', counts=counts)
                if again and not rebuild:
                    # Built again only because a part joined: the chains the user picked kinds for keep them.
                    plans = hairrig.keep_kinds(armature, plans)
                built = hairrig.build_armature_rig(context, armature, plans, race, cap_depth=cap)
            elif custom:
                # The chains as the user left them: moved, deleted or added bones; new ones get names.
                edited = hairrig.rig_edited(armature)
                renamed = hairrig.sync_rig(context, armature, race)
                if edited:
                    # They stay the user's edits: a part joining later keeps them, not only until this run.
                    armature.magic_fit_hair_rig.bones_hash = before
        except (RuntimeError, hairing.HairError) as error:
            if isinstance(error, hairing.HairError):
                self.report({'ERROR'}, str(error))
            else:
                self.report({'ERROR'}, "Couldn't add the hair bones to '{:s}': {:s}".format(armature.name, str(error)))
            if new:
                # Cancelling leaves no undo step to take it away.
                data = armature.data
                bpy.data.objects.remove(armature)
                bpy.data.armatures.remove(data)
            return {'CANCELLED'}
        if not custom and skeleton >= 0:
            # Kept picked, now that nothing cancels any more (a cancelled run leaves no undo step).
            settings.hair_skeleton_mode = 'PICK'
            settings.hair_skeleton = number
        if custom:
            # The hair's own skeleton as it is now on the armature (`sync_rig` read the user's edits back).
            rig = hairrig.custom_rig(armature, race, reference)
        # The chains changed under the weights of the hair's other parts with its own skeleton: rebuilt on
        # request, or built anew and not the same as before (a part joining the hair may add none).
        rebuilt = custom and built is not None and (rebuild or armature.magic_fit_hair_rig.bones_hash != before)
        for obj in targets:
            if straighten.deforming_armature(obj) is None:
                hairing.add_armature_modifier(obj, armature)
        params = hairing.stroke_params(settings)
        # The meshes are weighted as one hair, their layers held together, and held to the layers of its
        # parts weighted before with the same skeleton, which keep their weights.
        starts = np.cumsum([0] + [len(rest.co) for rest in rests])
        points = np.concatenate([rest.co for rest in rests])
        tris = np.concatenate([np.asarray(rest.tris, dtype=np.int64).reshape(-1, 3) + start
                               for rest, start in zip(rests, starts)])
        fixed = None
        if settings.hair_layer_range > 0.0:
            same = [k for k, part in enumerate(parts) if hairing.same_skeleton(part, number, custom) and not rebuilt]
            fixed = hairing.fixed_parts([part_rests[k] for k in same], [parts[k] for k in same],
                                        [bone.name for bone in rig.bones])
        names, weights = hairing.hair_weights(points, tris, rig, fixed=fixed, **hairing.weight_params(settings))
        changed = 0
        removed = []
        for obj, rest, start in zip(targets, rests, starts.tolist()):
            # The hair weights replace the old ones: other bones' weights (such as an earlier skeleton's)
            # are taken off, and so are the groups left empty.
            stroke = hairing.HairStroke(obj, rest.co, rest.tris, rig, replace=True,
                                        weights=(names, weights[start:start + len(rest.co)]), **params)
            masked = context.mode == 'PAINT_WEIGHT' and obj == context.object
            verts = _unhidden_vertices(obj.data, masked)
            stroke.apply(verts, np.ones(len(verts)))
            emptied = goals.remove_empty_groups(obj)
            removed += [name for name in emptied if name not in removed]
            if stroke.modified or emptied:
                changed += 1
                obj.data.update()
            state = obj.magic_fit_hair
            state.race = race
            state.skeleton = number
            state.custom = custom
            if custom:
                state.matches = ""
            elif matches is not None:
                state.matches = _match_text(matches)
            # The hair's own skeleton takes the place of a game hair skeleton's EST entry: no tag.
            hairing.tag_est(obj, race, number)
        if new:
            self.report({'INFO'}, "Made armature '{:s}' with the game's bones for the hair".format(armature.name))
        elif added:
            self.report({'INFO'}, "Added {:d} bone(s) to '{:s}': {:s}".format(
                len(added), armature.name, ", ".join(added)))
        if custom:
            chains = armature.magic_fit_hair_rig.chains
            bone_count = sum(len([name for name in chain.bones.split(",") if name]) for chain in chains)
            if built is not None and not len(chains):
                others = any(getattr(settings, AREA_SETTINGS[area]) for area in hair_count_areas(settings, short))
                if not others and not settings.hair_bun_chains:
                    self.report({'INFO'}, "Short hair uses only Bang Chains and Bun Chains, both 0: no chains built"
                                if short else "Every chain count is 0: no chains built")
                if others:
                    self.report({'INFO'}, "The hair is too short or lies too flat for chains: no chains built")
                if settings.hair_bun_chains:
                    self.report({'INFO'}, NO_BUN_NOTE)
            elif built is not None:
                self.report({'INFO'}, "Built {:s} with {:s} for the hair".format(
                    hairrig.counted(len(chains), "chain"), hairrig.counted(bone_count, "bone")))
                for text in chain_count_notes(settings, made, short):
                    self.report({'INFO'}, text)
            else:
                self.report({'INFO'}, "Used the hair's own skeleton on '{:s}': {:s}, {:s}".format(
                    armature.name, hairrig.counted(len(chains), "chain"), hairrig.counted(bone_count, "bone")))
            if renamed:
                self.report({'INFO'}, "Renamed {:s}".format(", ".join(renamed)))
            if built is None and len(chains) and armature.magic_fit_hair_rig.cap_depth < 0.0:
                # Chains built before the hair's shape set where they start: kept until the user rebuilds them.
                self.report({'WARNING'}, "Chains from an older version: Rebuild Chains to place them by the "
                                         "hair's shape")
            for obj in unreached:
                self.report({'WARNING'}, "'{:s}' hangs where no chain may reach: Rebuild Chains to include it "
                                         "(your bone edits are lost)".format(obj.name))
            for number in idle_buns(chains, names, weights):
                self.report({'WARNING'}, "Bun chain {:s} moves no hair: no hair stands off the head around its "
                                         "upper half".format(number))
        if removed:
            self.report({'INFO'}, "Took off the old weights of {:s}".format(
                ", ".join(removed[:8]) + (" and {:d} more".format(len(removed) - 8) if len(removed) > 8 else "")))
        what = "the hair's own skeleton" if custom else hair_skeleton_text(reference, race, number)
        self.report({'INFO'}, "Gave {:d} mesh(es) hair weights with {:s}".format(changed, what) if changed else
                    "Nothing changed: the hair has these hair weights already ({:s})".format(what))
        if number:
            self.report({'INFO'}, "Tagged the hair with its EST entry {:d} (custom property {:s}) for export".format(
                number, hairing.EST_PROPERTY))
        other = [part for part in parts if not hairing.same_skeleton(part, number, custom)]
        # Parts with the hair's own skeleton whose chains were built again under their weights.
        stale = [part for part in parts if hairing.same_skeleton(part, number, custom) and rebuilt]
        if stale:
            self.report({'WARNING'}, "The chains were rebuilt: give {:s} Hair Weights again".format(
                ", ".join("'{:s}'".format(part.name) for part in stale)))
        if built is not None:
            # Building the chains for this race takes away the bones of parts weighted for another one.
            lost = [part for part in hairing.other_race_parts(context, targets, armature, race)
                    if any(group.name in old_bones for group in part.vertex_groups)]
            if lost:
                self.report({'WARNING'}, "{:s} used this armature's own skeleton for another race: give {:s} Hair "
                            "Weights again".format(", ".join("'{:s}'".format(part.name) for part in lost),
                                                   "them" if len(lost) > 1 else "it"))
        if other:
            self.report({'WARNING'}, "The hair's other part{:s} {:s} still use{:s} another hair skeleton: give {:s} "
                        "Hair Weights with {:s} too (or select all parts and use the arrow)".format(
                            "s" if len(other) > 1 else "", ", ".join("'{:s}'".format(part.name) for part in other),
                            "" if len(other) > 1 else "s", "them" if len(other) > 1 else "it",
                            "Own Skeleton" if custom else hairing.skeleton_label(number)))
        if race in hairing.EAR_RACES and settings.hair_ears:
            ears = any(hairing.ear_shares(rig.model(rest.co), rest.tris, rig) for rest in rests)
            self.report({'INFO'}, "The hair's cat ears follow the ear bones" if ears else
                        "No cat ears found: the hair near the ear bones stays with the head")
        if best and not number:
            points = np.concatenate([rest.co for rest in rests])
            starts = np.cumsum([0] + [len(rest.co) for rest in rests[:-1]])
            tris = np.concatenate([rest.tris + start for rest, start in zip(rests, starts)])
            fraction = hairing.hanging_fraction(points, tris, race, offset=offset, reference=reference,
                                                hang_start=settings.hair_hang_start,
                                                hang_length=settings.hair_hang_length)
            if fraction < hairing.MIN_HANGING:
                self.report({'INFO'}, "Nothing hangs far enough from the head to swing: lower Hang Start to let "
                                      "hair close to it (bangs) move too")
        if custom:
            settings.hair_skeleton_mode = 'CUSTOM'
        return {'FINISHED'}


class MAGIC_FIT_OT_detect_hair_chains(bpy.types.Operator):
    """Set the chain counts to the ones Magic Fit finds on the hair (a chain per Chain Spacing of each area's width,
    within each count's range), without the hair Bun Chains gives its buns. Areas without hair keep their counts, and
    so does Bun Chains"""
    bl_idname = "magic_fit.detect_hair_chains"
    bl_label = "Detect"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode not in {'OBJECT', 'PAINT_WEIGHT'}:
            cls.poll_message_set("Detect the chains in Object or Weight Paint mode")
            return False
        if not hair_targets(context, context.scene.magic_fit):
            cls.poll_message_set("Select the hair meshes")
            return False
        if _hair_reference() is None:
            cls.poll_message_set("The hair reference data (hair_reference.npz) is missing: reinstall the add-on")
            return False
        return True

    def execute(self, context):
        settings = context.scene.magic_fit
        targets = hair_targets(context, settings)
        reference = hairing.Reference.get()
        race = settings.hair_race
        # The hair as the chains are built over it: its other parts too, on the head where its armature has it.
        armature = next((found for found in map(hairing.weighted_armature, targets) if found is not None), None)
        parts = hairing.hair_parts(context, targets, armature, race)
        if armature is None and parts:
            armature = hairing.weighted_armature(parts[0])
        rig = reference.rig(race, 0).moved(hairing.armature_offset(armature, reference.rig(race, 0)))
        whole = straighten.rest_geometry(context, targets + parts, ('INDEXED',) * (len(targets) + len(parts)))
        points, tris = joined_rests(whole)
        try:
            found, short = hairrig.detect_counts(points, tris, rig, cap=hairing.cap_depth(points, tris, rig),
                                                 spacing=settings.hair_chain_spacing,
                                                 ponytail=settings.hair_type == 'PONYTAIL',
                                                 bun=settings.hair_bun_chains)
        except hairing.HairError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if not found:
            self.report({'INFO'}, "The hair is too short or lies too flat for chains: the chain counts stay as they "
                                  "are")
            return {'FINISHED'}
        for area, count in found.items():
            setattr(settings, AREA_SETTINGS[area], count)
        if short:
            self.report({'INFO'}, "Short hair: {:d} Bang Chains all around the head".format(found["bangs"]))
            return {'FINISHED'}
        areas = hair_count_areas(settings, False)
        self.report({'INFO'}, "Detected " + ", ".join("{:d} {:s}".format(found[area], AREA_LABELS[area])
                                                      for area in areas if area in found) + " chains")
        missing = [AREA_LABELS[area] for area in areas if area not in found]
        if missing:
            self.report({'INFO'}, "No hair found for {:s} Chains: kept as they are".format(", ".join(missing)))
        return {'FINISHED'}


class MAGIC_FIT_OT_add_hair_chain(bpy.types.Operator):
    """Add a chain of hair bones along the selected hair to the hair's own skeleton, hanging from the head
    (on a new armature when the hair has none). Hair Weights keeps it"""
    bl_idname = "magic_fit.add_hair_chain"
    bl_label = "Add Chain"
    bl_options = {'REGISTER', 'UNDO'}

    bones: IntProperty(
        name="Bones",
        description="Bones in the chain. 0: by its length, like the chains Own Skeleton builds",
        default=0,
        min=0,
        max=10,
    )

    @classmethod
    def poll(cls, context):
        problem = check_add_chain_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        active = context.view_layer.objects.active
        meshes = [obj for obj in context.objects_in_mode if obj.type == 'MESH']
        # Object Mode writes the edit meshes' selection back to the meshes.
        bpy.ops.object.mode_set(mode='OBJECT')
        try:
            return self._add(context, meshes)
        finally:
            for obj in meshes:
                obj.select_set(True)
            context.view_layer.objects.active = active
            bpy.ops.object.mode_set(mode='EDIT')

    def _add(self, context, meshes):
        settings = context.scene.magic_fit
        race = settings.hair_race
        selected = []
        for obj in meshes:
            flags = np.zeros(len(obj.data.vertices), dtype=bool)
            obj.data.vertices.foreach_get("select", flags)
            selected.append(flags)
        if not any(flags.any() for flags in selected):
            self.report({'ERROR'}, "Select the hair vertices the chain should run along")
            return {'CANCELLED'}
        reference = hairing.Reference.get()
        armature = next((found for found in map(hairing.weighted_armature, meshes) if found is not None), None)
        if armature is None:
            # The hair's other parts lend theirs, as for Hair Weights.
            parts = hairing.hair_parts(context, meshes, None, race)
            armature = hairing.weighted_armature(parts[0]) if parts else None
        if armature is not None:
            # A rig keeps the race it was built for, as Delete Chain does, whatever the Race setting is now.
            race = armature.magic_fit_hair_rig.race or race
        rig = reference.rig(race, 0).moved(hairing.armature_offset(armature, reference.rig(race, 0)))
        points, tris = joined_rests(straighten.rest_geometry(context, meshes, ('INDEXED',) * len(meshes)))
        stored = armature.magic_fit_hair_rig.cap_depth if armature is not None else -1.0
        cap = stored if stored >= 0.0 else hairing.cap_depth(points, tris, rig)
        plan = hairrig.plan_selection(points, tris, rig, np.flatnonzero(np.concatenate(selected)), cap=cap,
                                      bones=self.bones)
        if plan is None:
            self.report({'ERROR'}, "The selected hair is shorter than 3 cm: select more of it")
            return {'CANCELLED'}
        new = armature is None
        if new:
            collection = meshes[0].users_collection[0] if meshes[0].users_collection else context.scene.collection
            armature = hairing.new_armature(context, "Hair Skeleton", collection)
        wanted = [hairing.HEAD, hairing.NECK, hairing.UPPER_BACK]
        if race in hairing.EAR_RACES and settings.hair_ears:
            wanted += list(hairing.EARS)
        try:
            hairing.ensure_bones(context, armature, rig, wanted)
            names = hairrig.add_chain(context, armature, plan, race, cap_depth=cap)
        except (RuntimeError, hairing.HairError) as error:
            if isinstance(error, hairing.HairError):
                self.report({'ERROR'}, str(error))
            else:
                self.report({'ERROR'}, "Couldn't add the chain to '{:s}': {:s}".format(armature.name, str(error)))
            if new:
                # Cancelling leaves no undo step to take it away.
                data = armature.data
                bpy.data.objects.remove(armature)
                bpy.data.armatures.remove(data)
            return {'CANCELLED'}
        for obj in meshes:
            if straighten.deforming_armature(obj) is None:
                hairing.add_armature_modifier(obj, armature)
        if new:
            self.report({'INFO'}, "Made armature '{:s}' with the game's bones for the hair".format(armature.name))
        state = armature.magic_fit_hair_rig
        self.report({'INFO'}, "Added chain {:s} ({:s}, {:s}): give the hair Hair Weights to use it".format(
            names[0][len(hairrig.BONE_PREFIX):len(hairrig.BONE_PREFIX) + 2], state.chains[state.active].kind,
            hairrig.counted(len(names), "bone")))
        total = sum(len([name for name in chain.bones.split(",") if name]) for chain in state.chains)
        if total > hairrig.MAX_HAIR_BONES:
            self.report({'WARNING'}, "The hair's own skeleton now has {:d} bones, more than {:d}".format(
                total, hairrig.MAX_HAIR_BONES))
        return {'FINISHED'}


class MAGIC_FIT_OT_delete_hair_chain(bpy.types.Operator):
    """Delete the chain picked in the list from the hair's own skeleton; a chain hanging from it hangs from
    its parent instead. Hair Weights keeps it deleted"""
    bl_idname = "magic_fit.delete_hair_chain"
    bl_label = "Delete Chain"
    bl_options = {'REGISTER', 'UNDO'}

    # Run by the Delete key (preferences.HOTKEYS): only over the Hair sub-tab of the sidebar.
    key: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        problem = check_delete_chain_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def invoke(self, context, _event):
        region = context.region
        if self.key and (region is None or region.type != 'UI' or region.active_panel_category != tabs.CATEGORY
                         or tabs.current(context) != 'WEIGHTS' or tabs.current_subtab(context, 'WEIGHTS') != 'HAIR'):
            return {'PASS_THROUGH'}
        return self.execute(context)

    def execute(self, context):
        armature = hairing.weighted_armature(context.object)
        state = armature.magic_fit_hair_rig
        try:
            number = hairrig.delete_chain(context, armature, state.active,
                                          state.race or context.scene.magic_fit.hair_race)
        except (RuntimeError, hairing.HairError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self.report({'INFO'}, "Deleted chain {:s}: give the hair Hair Weights again".format(number))
        return {'FINISHED'}


class MAGIC_FIT_OT_even_hair_chains(bpy.types.Operator):
    """Spread the joints of the selected chains (in the armature's Edit Mode; else the one picked in the list) evenly
    along a smooth curve through them, a bone per 10 cm. Hair Weights keeps them"""
    bl_idname = "magic_fit.even_hair_chains"
    bl_label = "Even Bones"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        problem = check_even_chains_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        editing = context.mode == 'EDIT_ARMATURE'
        armature = context.object if editing else hairing.weighted_armature(context.object)
        state = armature.magic_fit_hair_rig
        race = state.race or context.scene.magic_fit.hair_race
        try:
            chains = hairrig.even_chains(context, armature, race, None if editing else state.active)
        except (RuntimeError, hairing.HairError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        finally:
            if editing:
                # The bones are edited in Object Mode: the armature goes back into Edit Mode, as the user had it.
                context.view_layer.objects.active = armature
                bpy.ops.object.mode_set(mode='EDIT')
        self.report({'INFO'}, "Evened out {:s} ({:s}): give the hair Hair Weights again".format(
            hairrig.counted(len(chains), "chain"), hairrig.counted(sum(map(len, chains)), "bone")))
        state = armature.magic_fit_hair_rig
        total = sum(len([name for name in chain.bones.split(",") if name]) for chain in state.chains)
        if total > hairrig.MAX_HAIR_BONES:
            self.report({'WARNING'}, "The hair's own skeleton now has {:d} bones, more than {:d}".format(
                total, hairrig.MAX_HAIR_BONES))
        return {'FINISHED'}


def _hair_skeleton_items(_self, context):
    reference = _hair_reference()
    race = context.scene.magic_fit.hair_race if context is not None else 'c0201'
    key = (race, reference is not None)
    items = _hair_skeleton_items.cache.get(key)
    if items is None:
        items = [("0", "None (EST 0)", "No hair skeleton: only the body's own hair bones (EST entry 0)")]
        if reference is not None:
            # Searchable by EST entry and by the game's hairstyles that use it.
            for number in reference.skeletons(race):
                hairs = reference.vanilla_hairs(race, number)
                label = "EST {:d}".format(number) + ("  (hair {:s})".format(", ".join(str(h) for h in hairs[:5]))
                                                     if hairs else "")
                bones = [bone.name for bone in reference.rig(race, number).skeleton_bones()]
                description = "Hair skeleton {:s}: {:s}".format(hairing.skeleton_label(number),
                                                                 ", ".join(bones) or "no bones")
                items.append((str(number), label, description))
        _hair_skeleton_items.cache[key] = items
    return items


_hair_skeleton_items.cache = {}


class MAGIC_FIT_OT_pick_hair_skeleton(bpy.types.Operator):
    """Pick the hair skeleton (EST entry) for Hair Weights and the Hair brush"""
    bl_idname = "magic_fit.pick_hair_skeleton"
    bl_label = "Pick Hair Skeleton"
    bl_property = "skeleton"
    bl_options = {'UNDO'}

    skeleton: EnumProperty(name="Hair Skeleton", items=_hair_skeleton_items)
    apply: BoolProperty(
        name="Apply",
        description="Weight the hair with the picked hair skeleton right away",
        default=False,
        options={'HIDDEN', 'SKIP_SAVE'},
    )

    @classmethod
    def description(cls, _context, properties):
        if properties.apply:
            return ("Pick any hair skeleton of the race and weight the hair with it. Search by EST number or by "
                    "a game hairstyle that uses it")
        return cls.__doc__

    def invoke(self, context, _event):
        context.window_manager.invoke_search_popup(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        settings = context.scene.magic_fit
        number = int(self.skeleton)
        settings.hair_skeleton = number
        settings.hair_skeleton_mode = 'PICK'
        if not self.apply:
            return {'FINISHED'}
        problem = check_hair_weights_ready(context)
        if problem is not None:
            self.report({'ERROR'}, problem)
            return {'CANCELLED'}
        # Run here, not as a nested operator: its reports and errors are this one's.
        return MAGIC_FIT_OT_hair_weights.give(self, context, number, False)


_PART_WORDS = (
    (facing.PART_EYEBALL, "eyeball", "eyeballs"),
    (facing.PART_LASH, "lash part", "lash parts"),
    (facing.PART_FILM, "film over an eye", "films over the eyes"),
    (facing.PART_SHELL, "part on the skin", "parts on the skin"),
    (facing.PART_TEETH, "part of the teeth", "parts of the teeth"),
    (facing.PART_TONGUE, "tongue", "tongue parts"),
    (facing.PART_MOUTH, "inside of the mouth", "parts lining the mouth"),
    (facing.PART_PIERCING, "part of a tongue piercing", "parts of tongue piercings"),
    (facing.PART_EXTRA, "part where the game's face has one", "parts where the game's face has some"),
    (facing.PART_RIGID, "part moving as one piece with what it's on", "parts moving as one piece with what they're on"),
)


class MAGIC_FIT_OT_earring_weights(bpy.types.Operator):
    """Replace the earrings' weights so they swing from the earlobes. Adds the earring bones to their armature"""
    bl_idname = "magic_fit.earring_weights"
    bl_label = "Earring Weights"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        problem = check_earring_weights_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        settings = context.scene.magic_fit
        targets = earring_targets(context)
        key = settings.earring_race
        count = settings.earring_bones
        label = earring.race_label(key)
        rig = earring.EarringRig.for_race(key)
        armature = next((found for found in map(hairing.weighted_armature, targets) if found is not None), None)
        rig = rig.moved(hairing.armature_offset(armature, rig))
        rests = straighten.rest_geometry(context, targets, ('INDEXED',) * len(targets))
        # Worked out before anything changes: the split needs no bones, only the rig, which the armature's offset
        # placed. The meshes are one pair of earrings: their length, and the joints between their pieces, are
        # found across all of them.
        split = earring.earring_weights(np.concatenate([rig.local(rest.co) for rest in rests]), rig.lobes, count,
                                        earring.object_parts(rests), settings.earring_use_joints,
                                        np.concatenate([np.full(len(rest.co), earring.is_rigid(obj))
                                                        for obj, rest in zip(targets, rests)]))
        new = armature is None
        if new:
            collection = targets[0].users_collection[0] if targets[0].users_collection else context.scene.collection
            armature = hairing.new_armature(context, "Earring Skeleton", collection)
        try:
            # All of them, even when fewer are used: a later run with more lines up with these.
            added = hairing.ensure_bones(context, armature, rig, [bone.name for bone in rig.bones])
        except RuntimeError as error:
            self.report({'ERROR'}, "Couldn't add the earring bones to '{:s}': {:s}".format(armature.name, str(error)))
            if new:
                # Cancelling leaves no undo step to take it away.
                data = armature.data
                bpy.data.objects.remove(armature)
                bpy.data.armatures.remove(data)
            return {'CANCELLED'}
        for obj in targets:
            if straighten.deforming_armature(obj) is None:
                hairing.add_armature_modifier(obj, armature)
        params = earring.stroke_params(settings)
        starts = np.cumsum([0] + [len(rest.co) for rest in rests]).tolist()
        changed = 0
        removed = []
        left = right = far = pinned = 0
        for obj, rest, start in zip(targets, rests, starts):
            rows = slice(start, start + len(rest.co))
            # The earring weights replace the old ones; locked groups keep theirs, and the groups left empty
            # are taken off.
            stroke = hairing.HairStroke(obj, rest.co, rest.tris, rig, replace=True,
                                        weights=(split.names, split.weights[rows]), **params)
            masked = context.mode == 'PAINT_WEIGHT' and obj == context.object
            verts = _unhidden_vertices(obj.data, masked)
            stroke.apply(verts, np.ones(len(verts)))
            emptied = goals.remove_empty_groups(obj)
            removed += [name for name in emptied if name not in removed]
            if stroke.modified or emptied:
                changed += 1
                obj.data.update()
            side = split.left[rows][verts]
            left += int(side.sum())
            right += int((~side).sum())
            far += int(split.far[rows][verts].sum())
            pinned += int(split.pinned[rows][verts].sum())
        if new:
            self.report({'INFO'}, "Made armature '{:s}' with the head and earring bones".format(armature.name))
        elif added:
            self.report({'INFO'}, "Added {:d} bone(s) to '{:s}': {:s}".format(len(added), armature.name, ", ".join(added)))
        if removed:
            self.report({'INFO'}, "Took off the old weights of {:s}".format(
                ", ".join(removed[:8]) + (" and {:d} more".format(len(removed) - 8) if len(removed) > 8 else "")))
        what = "{:s}, {:d} bone{:s} per side: {:d} vertices left, {:d} right".format(
            label, count, "" if count == 1 else "s", left, right)
        if count > 1:
            for name, length, joints, vertices in zip(("Left", "Right"), split.lengths, split.joints, (left, right)):
                if vertices:
                    self.report({'INFO'}, "{:s} earring: {:.1f} cm long, {:s}".format(
                        name, length * 100.0, "bends at {:d} joint(s) between its pieces".format(joints) if joints
                        else "its bones share the length evenly"))
        if pinned:
            self.report({'INFO'}, "{:d} vertices at the top of things worn higher up the ear (studs, where chains "
                                  "hang from) follow {:s}".format(pinned, earring.HEAD))
        self.report({'INFO'}, "Gave {:d} mesh(es) earring weights for {:s}".format(changed, what) if changed else
                    "Nothing changed: the earrings have these weights already ({:s})".format(what))
        if far:
            self.report({'WARNING'}, "{:d} vertices hang more than {:.0f} cm to the side of both earlobes: line the "
                                     "earrings up on a {:s} head".format(far, earring.FAR * 100.0, label))
        return {'FINISHED'}


def remember_face(settings, race, number):
    """Keep the game face Detect found in the settings, which the Face panel shows and Pick starts from."""
    settings.face_race = race
    settings.face_number = number
    settings.face_found = "{:s} {:d}".format(race, number)


def found_face(settings):
    """(race, number) of the game face Detect found last, or None."""
    race, _sep, number = settings.face_found.partition(" ")
    return (race, int(number)) if number.isdigit() and race in facing.RACE_NAMES else None


def face_parts_text(plan):
    """What the plan found the parts of the face to be, for the report."""
    totals = {}
    for counts in plan.kinds.values():
        for kind, count in counts.items():
            totals[kind] = totals.get(kind, 0) + count
    return ", ".join("{:d} {:s}".format(totals[kind], plural if totals[kind] > 1 else single)
                     for kind, single, plural in _PART_WORDS if totals.get(kind))


def face_mouth_text(report):
    """What the mouth's parts became, for the report, or None."""
    mouth = report.get("mouth")
    if not mouth:
        return None
    done = []
    rows = [(mouth["upper"], "on the upper gum bone"), (mouth["lower"], "on the lower one")]
    if mouth["upper"] or mouth["lower"] or mouth["both"]:
        teeth = ", ".join("{:d} {:s}".format(count, words) for count, words in rows if count)
        if mouth["both"]:
            teeth += "{:s}{:d} split between them (gums of both rows in one piece)".format(", " if teeth else "",
                                                                                      mouth["both"])
        done.append("teeth and gums: " + teeth)
    if mouth["tongue"]:
        done.append("the tongue has the game's tongue weights")
    if mouth["inside"]:
        done.append("the inside of the mouth follows the teeth and lips around it")
    if mouth["piercings"]:
        done.append("the tongue piercing moves with the tongue")
    return "Mouth: " + "; ".join(done) if done else None


def face_eyes_text(report):
    """How the eyes fare in the game's Shut Eyes expression, for the report: one line per eye."""
    lines = []
    for side, eye in sorted(report.items()):
        name = "Left eye" if side == 'l' else "Right eye"
        if eye["after"] <= 0.0:
            line = "{:s} is shut in the game's Shut Eyes expression".format(name)
            if eye["before"] > 0.05:
                line += "; it left {:.1f} mm² of the eyeball showing there before".format(eye["before"])
            if eye["early"] is not None:
                line += "; its lids would have met {:.0%} of the way into it and slid on past each other, so " \
                        "their weights were lowered to {:.0%}".format(eye["early"], eye["lowered"])
                if eye["meets"] < 1.0 - facing.CLOSE_SLACK:
                    line += ", as far as the game's blink still closes it (they meet {:.0%} of the way " \
                            "in)".format(eye["meets"])
        else:
            line = "{:s}: {:.1f} mm² of the eyeball still shows in the game's Shut Eyes expression; the lids stop " \
                   "{:.1f} mm apart where their weights can't go higher".format(name, eye["after"], eye["stuck"])
        if eye["blink"] > 0.05:
            line += "; {:.1f} mm² shows at the peak of the game's blink".format(eye["blink"])
        lines.append(line)
    return lines


def textools_warning(reference, race, number):
    """The warning that the game's face ``number`` of ``race`` was read from mods TexTools installed into the
    game's files, or None."""
    files = reference.textools_files(race, number)
    if not files:
        return None
    return ("The game's {:s} was read from TexTools mods in the game's files ({:s}), not from the game's own: turn "
            "them off in TexTools, then Read the Game's Faces Again (in Magic Fit's preferences)".format(
                facing.face_title(race, number), ", ".join(path.rsplit("/", 1)[-1] for path in files)))


class _FaceTool:
    """Face Weights and the face repairs: what `facing.plan_face` plans for the face's meshes, done. A repair
    (``selected_only``) with the Meshes set changes only the selected ones among them (all, when none is selected); the
    rest are still looked at (a piercing attaches to the tongue)."""
    bl_options = {'REGISTER', 'UNDO'}
    selected_only = False

    @classmethod
    def poll(cls, context):
        problem = check_face_tools_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def run(self, context, title, **plan_args):
        settings = context.scene.magic_fit
        targets, roles, picked = face_meshes(context)
        reference = face_reference(self, context)
        if reference is None:
            return {'CANCELLED'}
        # Everything is worked out before anything changes, so a problem leaves every mesh as it was.
        try:
            job = facing.setup(targets, settings, roles=roles, skin=0 if picked else None)
            changed = job.parts
            if picked and self.selected_only:
                chosen = [i for i in job.parts if job.objects[i].select_get()]
                changed = chosen or job.parts
            plan = facing.plan_face(job.meshes, job.skin, job.face, targets=changed, part_meshes=job.parts,
                                    roles=job.roles, max_groups=settings.face_max_groups, **plan_args)
        except facing.FaceError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        face = job.face
        if job.how != 'PICK':
            remember_face(settings, face.race, face.number)
        face_title = facing.face_title(face.race, face.number)
        rig = face.skeleton.rig(job.offset)
        armature = job.armature
        new = armature is None
        if new:
            skin = job.objects[job.skin]
            collection = skin.users_collection[0] if skin.users_collection else context.scene.collection
            armature = hairing.new_armature(context, "Face Skeleton", collection)
        try:
            added = hairing.ensure_bones(context, armature, rig, list(rig.by_name))
        except RuntimeError as error:
            self.report({'ERROR'}, "Couldn't add the face bones to '{:s}': {:s}".format(armature.name, str(error)))
            if new:
                # Cancelling leaves no undo step to take it away.
                data = armature.data
                bpy.data.objects.remove(armature)
                bpy.data.armatures.remove(data)
            return {'CANCELLED'}
        for i in plan.goals:
            if straighten.deforming_armature(job.objects[i]) is None:
                hairing.add_armature_modifier(job.objects[i], armature)
        moved = 0.0
        for i, (verts, offsets) in plan.lashes.items():
            facing.move_vertices(job.objects[i], verts, offsets)
            moved = max(moved, float(np.linalg.norm(offsets, axis=1).max()))
        neck = plan.neck
        if neck is not None:
            skin = job.objects[job.skin]
            current = facing.rest_points(skin)
            facing.move_vertices(skin, neck.verts, neck.positions + job.offset - current[neck.verts])
            facing.set_vertex_normals(skin, neck.verts, neck.normals)
        changed = 0
        for i, goal in plan.goals.items():
            obj = job.objects[i]
            stroke = facing.FaceStroke(obj, facing.rest_points(obj), plan.names, goal,
                                       max_groups=settings.face_max_groups)
            masked = context.mode == 'PAINT_WEIGHT' and obj == context.object
            verts = _unhidden_vertices(obj.data, masked)
            verts = verts[plan.masks[i][verts]]
            stroke.apply(verts, np.ones(len(verts)))
            if stroke.modified:
                changed += 1
                obj.data.update()
        if new:
            self.report({'INFO'}, "Made armature '{:s}' with the bones of {:s}".format(armature.name, face_title))
        elif added:
            self.report({'INFO'}, "Added {:d} bone(s) of {:s} to '{:s}'".format(len(added), face_title, armature.name))
        how = {'NAME': " (named in the meshes)", 'SHAPE': " (closest in shape)", 'PICK': ""}[job.how]
        done = []
        if changed:
            done.append("new weights for {:d} mesh(es)".format(changed))
        if plan.lashes:
            done.append("the lashes' roots moved onto the lids by up to {:.2f} mm".format(moved * 1000.0))
        if neck is not None and neck.moved.max() > 1e-6:
            done.append("the neck opening moved onto the game's by up to {:.2f} mm".format(neck.moved.max() * 1000.0))
        self.report({'INFO'}, "{:s} from the game's {:s}{:s}: {:s}".format(
            title, face_title, how, ", ".join(done) if done else "the meshes are like that already"))
        parts = face_parts_text(plan)
        if parts:
            self.report({'INFO'}, "Parts: " + parts)
        mouth = face_mouth_text(plan.report)
        if mouth:
            self.report({'INFO'}, mouth)
        if neck is not None:
            self.report({'INFO'}, "Neck: the {:d} vertices of the opening have the game's positions, normals and "
                                  "weights".format(len(neck.verts)))
            if neck.unmatched.any():
                self.report({'WARNING'}, "{:d} vertices of the neck opening were more than 2 mm from the game's and "
                                         "went onto it anyway: check the neck".format(int(neck.unmatched.sum())))
        for line in face_eyes_text(plan.report["eyes"]):
            self.report({'INFO'}, line)
        features = plan.report.get("features", {})
        eyes = plan.report.get("reference", {}).get("eyes", [])
        skin_mode, parts_mode = plan_args.get("skin"), plan_args.get("parts")
        # What a missing eye opening or lip line means depends on what the tool does.
        if len(features.get("eyes", [])) < len(eyes) and (skin_mode in ('ALL', 'EYES') or
                                                         parts_mode in ('ALL', 'LASHES')):
            if skin_mode == 'ALL':
                what = "its lids got the game's weights without fitting them"
            elif skin_mode == 'EYES':
                what = "its lids were left as they are"
            else:
                what = "lashes along its lids weren't recognized"
            self.report({'WARNING'}, "Couldn't find {:s} on the face: {:s}".format(
                "the eye openings" if not features.get("eyes") else "one eye opening", what))
        if skin_mode == 'ALL' and plan.report.get("reference", {}).get("lip") and not features.get("lip"):
            self.report({'WARNING'}, "Couldn't find the line between the lips: the mouth got the game's weights "
                                     "without fitting them")
        for warning in plan.report["warnings"]:
            self.report({'WARNING'}, warning[:1].upper() + warning[1:])
        if job.left_out:
            self.report({'WARNING'}, "Left out {:s}: weighted to bones the face doesn't use (hair, the body)".format(
                ", ".join("'{:s}'".format(job.objects[i].name) for i in job.left_out)))
        if picked:
            outside = [obj for obj in face_targets(context) if not any(
                obj == other or obj.data == other.data for other in targets)]
            if outside:
                one = len(outside) == 1
                self.report({'WARNING'}, "{:s} {:s} selected but not under Meshes, so not weighted: add {:s} there, or "
                                         "clear the Meshes to use the selection".format(
                                             ", ".join("'{:s}'".format(obj.name) for obj in outside[:4]),
                                             "is" if one else "are", "it" if one else "them"))
        if job.how == 'SHAPE':
            self.report({'WARNING'}, SHAPE_MATCH.format(face_title))
        warning = textools_warning(reference, face.race, face.number)
        if warning is not None:
            self.report({'WARNING'}, warning)
        return {'FINISHED'}


class MAGIC_FIT_OT_face_weights(_FaceTool, bpy.types.Operator):
    """Weight the face and its parts (eyes, lashes, teeth, tongue, piercings; set under Meshes, or else the selected
    meshes) like the game face it replaces, fitted to its shape. The lids meet when the eyes are shut and the neck
    matches the game's"""
    bl_idname = "magic_fit.face_weights"
    bl_label = "Face Weights"

    def execute(self, context):
        settings = context.scene.magic_fit
        return self.run(context, self.bl_label, skin='ALL', parts='ALL', close=settings.face_close_eyes,
                        neck=settings.face_match_neck)


# (repair, label, description, icon, `facing.plan_face` arguments).
FACE_REPAIRS = (
    ('EYES', "Fix Eyelids",
     "Weight the eyelids like the game's face, so they meet when the eyes are shut. Lashes and anything around "
     "the eyes follow them",
     'HIDE_ON', dict(skin='EYES', parts='EYES', close=True)),
    ('LASHES', "Snap Lashes",
     "Sit the lashes on the lids where they float off or sink in (out by Lash Lift), keeping their shape and "
     "where they are along the lid, and make each lash follow its lid. With Meshes set, only the selected ones "
     "among them (all, when none is); without, select the face and eyeballs too",
     'SNAP_ON', dict(skin='NONE', parts='LASHES', snap_lashes=True)),
    ('MOUTH', "Fix Mouth",
     "Weight the lips and mouth like the game's face. Teeth, tongue and piercings in or around the mouth "
     "follow them",
     'MONKEY', dict(skin='MOUTH', parts='MOUTH')),
    ('PARTS', "Attach Parts",
     "Make the parts (eyeballs, lashes, teeth, piercings, horns...) follow the face. With Meshes set, only the "
     "selected ones among them (all, when none is). The face keeps its own weights",
     'LINKED', dict(skin='NONE', parts='ALL')),
    ('NECK', "Match Neck",
     "Give the neck the game's weights and move its edge onto the game's, so no seam shows where the face "
     "meets the body",
     'MOD_SKIN', dict(skin='NECK', parts='NONE', neck=True)),
)
_FACE_REPAIR = {repair[0]: repair for repair in FACE_REPAIRS}


class MAGIC_FIT_OT_face_repair(_FaceTool, bpy.types.Operator):
    """Repair one thing on the face, using the game face it replaces"""
    bl_idname = "magic_fit.face_repair"
    bl_label = "Repair Face"
    selected_only = True

    repair: EnumProperty(
        name="Repair",
        items=[(repair, label, description) for repair, label, description, _icon, _args in FACE_REPAIRS],
    )

    @classmethod
    def description(cls, _context, properties):
        return _FACE_REPAIR[properties.repair][2]

    def execute(self, context):
        settings = context.scene.magic_fit
        _repair, label, _description, _icon, args = _FACE_REPAIR[self.repair]
        args = dict(args)
        if args.get("snap_lashes"):
            args["lash_lift"] = settings.face_lash_lift
        return self.run(context, label, **args)


# What a mesh's parts must all be for it to go under Lashes or Mouth (Fill from Selection): a mesh holding anything
# else goes under Other Parts, where its parts are each told apart.
_LASH_KINDS = {facing.PART_LASH, facing.PART_FILM}
# ...and what the parts under Mouth were found to be, in the report.
_MOUTH_WORDS = ((facing.PART_TEETH, "teeth"), (facing.PART_TONGUE, "tongue"),
                (facing.PART_MOUTH, "inside of the mouth"), (facing.PART_PIERCING, "tongue piercing"))
_MOUTH_KINDS = {kind for kind, _word in _MOUTH_WORDS}


def clear_face_meshes(settings):
    """Empty the Face panel's Meshes."""
    settings.face_skin = None
    for prop, _role in facing.PICKERS:
        setattr(settings, prop, None)
    for prop, _role in facing.LISTS:
        getattr(settings, prop).clear()


def fill_face_meshes(settings, job, kinds):
    """Set the Face panel's Meshes from ``job`` (FaceSetup) and what its meshes' parts are (``kinds``, see
    facing.find_parts). Returns how each mesh was set, for the report."""
    clear_face_meshes(settings)
    settings.face_skin = job.objects[job.skin]
    done = ["'{:s}' as the Face".format(job.objects[job.skin].name)]
    for i in job.parts:
        obj = job.objects[i]
        mine = set(kinds.get(i, {}))
        if mine == {facing.PART_EYEBALL} and settings.face_eyeballs is None:
            settings.face_eyeballs = obj
            placed = "Eyeballs"
        elif mine and mine <= _LASH_KINDS:
            settings.face_lashes.add().object = obj
            placed = "Lashes"
        elif mine and mine <= _MOUTH_KINDS:
            settings.face_mouth_parts.add().object = obj
            placed = "Mouth ({:s})".format(", ".join(word for kind, word in _MOUTH_WORDS if kind in mine))
        else:
            settings.face_others.add().object = obj
            placed = "Other Parts"
        done.append("'{:s}' as {:s}".format(obj.name, placed))
    return done


class MAGIC_FIT_OT_face_meshes_from_selection(bpy.types.Operator):
    """Set the Meshes from the selected meshes: which one is the face, and what each other one is (eyeballs,
    lashes, teeth, tongue, ...), told apart by where they sit and their shape. Check them, and change any that's
    wrong"""
    bl_idname = "magic_fit.face_meshes_from_selection"
    bl_label = "Fill from Selection"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        problem = facing.face_data_problem()
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        if context.mode not in {'OBJECT', 'PAINT_WEIGHT'}:
            cls.poll_message_set("Fill the Meshes in Object or Weight Paint mode")
            return False
        if not face_targets(context):
            cls.poll_message_set("Select the face and its parts")
            return False
        return True

    def execute(self, context):
        settings = context.scene.magic_fit
        if face_reference(self, context) is None:
            return {'CANCELLED'}
        try:
            job = facing.setup(face_targets(context), settings)
            kinds = facing.find_parts(job)
        except facing.FaceError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if job.how != 'PICK':
            remember_face(settings, job.face.race, job.face.number)
        done = fill_face_meshes(settings, job, kinds)
        self.report({'INFO'}, "Meshes: " + ", ".join(done))
        if kinds.get(job.skin, {}).get(facing.PART_MOUTH):
            self.report({'INFO'}, "The Face has the inside of the mouth as a loose part of its own: it's weighted as "
                                  "that")
        if job.left_out:
            self.report({'WARNING'}, "Left out {:s}: weighted to bones the face doesn't use (hair, the body)".format(
                ", ".join("'{:s}'".format(job.objects[i].name) for i in job.left_out)))
        return {'FINISHED'}


class MAGIC_FIT_OT_face_meshes_clear(bpy.types.Operator):
    """Empty the Meshes: the face tools then work on the selected meshes"""
    bl_idname = "magic_fit.face_meshes_clear"
    bl_label = "Clear Meshes"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        clear_face_meshes(context.scene.magic_fit)
        return {'FINISHED'}


class MAGIC_FIT_OT_detect_face(bpy.types.Operator):
    """Find which game face the selected face replaces. Uses names like c0801f0002 if there are any, else
    the closest shape"""
    bl_idname = "magic_fit.detect_face"
    bl_label = "Detect Face"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode not in {'OBJECT', 'PAINT_WEIGHT', 'POSE'}:
            cls.poll_message_set("Detect the face in Object or Weight Paint mode")
            return False
        if not face_meshes(context)[0]:
            cls.poll_message_set("Select the face, or set it under Meshes")
            return False
        missing = missing_face_mesh(context)
        if missing is not None:
            cls.poll_message_set("'{:s}' (under Meshes) isn't in this scene: set another mesh there or clear it".format(
                missing.name))
            return False
        problem = facing.face_data_problem()
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        settings = context.scene.magic_fit
        if face_reference(self, context) is None:
            return {'CANCELLED'}
        found = facing.detect(face_meshes(context)[0])
        if found is None:
            self.report({'ERROR'}, facing.NOT_DETECTED)
            return {'CANCELLED'}
        race, number, how = found
        remember_face(settings, race, number)
        if how == 'SHAPE':
            self.report({'WARNING'}, SHAPE_MATCH.format(facing.face_title(race, number)))
        else:
            self.report({'INFO'}, "The game's {:s} (named in the meshes)".format(facing.face_title(race, number)))
        return {'FINISHED'}


def _face_items(_self, context):
    reference = facing.Reference.loaded()
    race = context.scene.magic_fit.face_race if context is not None else 'c0201'
    # By the faces read too, so reading them again or another game folder lists theirs. Older lists stay: Blender
    # needs the strings it was given to live on.
    key = (race, reference is not None, facing.Reference.generation)
    items = _face_items.cache.get(key)
    if items is None:
        items = []
        if reference is not None:
            for number in reference.faces(race):
                items.append((str(number), facing.face_label(number), "Face {:d} of {:s}s (face skeleton {:d})".format(
                    number, facing.RACE_NAMES[race], reference.skeleton_number(race, number))))
        _face_items.cache[key] = items
    return items


_face_items.cache = {}


class MAGIC_FIT_OT_pick_face(bpy.types.Operator):
    """Pick the game's face the custom face replaces"""
    bl_idname = "magic_fit.pick_face"
    bl_label = "Pick Face"
    bl_property = "face"
    bl_options = {'UNDO'}

    face: EnumProperty(name="Face", items=_face_items)

    def invoke(self, context, _event):
        if face_reference(self, context) is None:
            return {'CANCELLED'}
        context.window_manager.invoke_search_popup(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        settings = context.scene.magic_fit
        settings.face_number = int(self.face)
        settings.face_source = 'PICK'
        return {'FINISHED'}


class MAGIC_FIT_OT_read_game_faces(bpy.types.Operator):
    """Read the faces from your game files again. Face does this by itself the first time and after game
    updates"""
    bl_idname = "magic_fit.read_game_faces"
    bl_label = "Read the Game's Faces Again"

    @classmethod
    def poll(cls, _context):
        root, setting = facedata.game_folder()
        if root is None:
            cls.poll_message_set(facedata.GAME_NOT_AT.format(setting) if setting else facedata.GAME_NOT_FOUND)
            return False
        return True

    def execute(self, context):
        wm = context.window_manager
        started = time.perf_counter()
        wm.progress_begin(0, 100)
        try:
            reference = facing.Reference.read_again(lambda share: wm.progress_update(int(share * 100)))
        except facedata.FaceDataError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        finally:
            wm.progress_end()
        count = sum(len(reference.faces(race)) for race in reference.races)
        if facedata.read_failed is not None:
            self.report({'WARNING'}, "Couldn't read the game's faces again ({:s}): using the ones saved for game "
                                     "version {:s}".format(*facedata.read_failed))
        else:
            self.report({'INFO'}, "Read {:d} of the game's faces from the game in {:.1f} s".format(
                count, time.perf_counter() - started))
            report_unread_faces(self, reference)
        if reference.textools:
            self.report({'WARNING'}, "{:d} of the files the faces were read from are TexTools mods in the game's "
                                     "files, so the faces read from them are the mods' (the face tools say which): "
                                     "turn the mods off in TexTools and read again".format(len(reference.textools)))
        return {'FINISHED'}


class MAGIC_FIT_OT_face_pose(bpy.types.Operator):
    """Pose the face like one of the game's face animations, to check how it moves"""
    bl_idname = "magic_fit.face_pose"
    bl_label = "Test Pose"
    bl_options = {'REGISTER', 'UNDO'}

    pose: EnumProperty(
        name="Pose",
        items=[(pose, label, description) for pose, label, description in facing.POSES] + [
            ('REST', "Rest", "Put the face bones back in their rest pose")],
    )

    @classmethod
    def description(cls, _context, properties):
        if properties.pose == 'REST':
            return "Put the face bones back in their rest pose"
        label = next(description for pose, _label, description in facing.POSES if pose == properties.pose)
        return "Pose the face like the game's animation: {:s}".format(label[:1].lower() + label[1:])

    @classmethod
    def poll(cls, context):
        problem = check_face_pose_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        settings = context.scene.magic_fit
        armature = pose_armature(context)
        reference = face_reference(self, context)
        if reference is None:
            return {'CANCELLED'}
        race, number = settings.face_race, settings.face_number
        meshes = face_meshes(context)[0]
        if settings.face_source == 'DETECT' and meshes:
            found = facing.detect(meshes, reference)
            if found is not None:
                race, number, _how = found
                remember_face(settings, race, number)
        if not reference.has_face(race, number):
            self.report({'ERROR'}, "The game has no face {:s}".format(facing.face_title(race, number)))
            return {'CANCELLED'}
        face = reference.face(race, number)
        skeleton = face.skeleton
        pose_bones = armature.pose.bones
        # Looked up before the bones change: a cancelled pose leaves no undo step to bring theirs back.
        deformations = skeleton.deformations(self.pose) if self.pose != 'REST' else None
        if self.pose != 'REST' and not deformations:
            self.report({'WARNING'}, "{:s} has no such animation".format(facing.face_title(race, number)))
            return {'CANCELLED'}
        # Every pose starts from the rest pose of the face bones, so they don't add up.
        for name in skeleton.face_bones():
            bone = pose_bones.get(name)
            if bone is not None:
                bone.matrix_basis = Matrix.Identity(4)
        if self.pose == 'REST':
            return {'FINISHED'}
        context.view_layer.update()
        bases = facing.pose_bases(armature, deformations, facing.armature_offset(armature, skeleton))
        for name, basis in bases.items():
            pose_bones[name].matrix_basis = Matrix(basis.tolist())
        if armature.data.pose_position == 'REST':
            self.report({'WARNING'}, "Armature '{:s}' shows its rest position: set it to Pose Position to see the "
                                     "pose".format(armature.name))
        warning = textools_warning(reference, race, number)
        if warning is not None:
            self.report({'WARNING'}, warning)
        return {'FINISHED'}


class MAGIC_FIT_OT_resize_pick(bpy.types.Operator):
    """Resize to this. Shift-click to pick several: each combination is a size"""
    bl_idname = "magic_fit.resize_pick"
    bl_label = "Pick Size"
    bl_options = {'REGISTER', 'UNDO', 'INTERNAL'}

    setting: StringProperty(options={'HIDDEN'})
    option: IntProperty(options={'HIDDEN'})
    extend: BoolProperty(name="Extend", description="Pick this as well, or not anymore", options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        item = context.scene.body_fit_brush.resize_sizes.get(properties.setting)
        if item is None or properties.option >= len(item.options):
            return cls.__doc__
        option = item.options[properties.option]
        text = "Resize to {:s}".format(option.label if item.kind not in ('BOOL', 'KEY') else "{:s} {:s}".format(
            item.label, option.label.lower()))
        return text + ". Shift-click to pick several: each combination is a size"

    def invoke(self, context, event):
        self.extend = event.shift
        return self.execute(context)

    def execute(self, context):
        item = context.scene.body_fit_brush.resize_sizes.get(self.setting)
        if item is None or not 0 <= self.option < len(item.options):
            return {'CANCELLED'}
        bit = 1 << self.option
        # As Blender's own buttons for several choices: a click picks this alone, Shift adds or takes it away.
        item.picked = item.picked ^ bit if self.extend else bit
        return {'FINISHED'}


class MAGIC_FIT_OT_resize_sizes_read(bpy.types.Operator):
    """List the settings the body's shape keys follow again, and start from the sizes it shows now"""
    bl_idname = "magic_fit.resize_sizes_read"
    bl_label = "List the Sizes"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        settings = context.scene.body_fit_brush
        if settings.resize_to_file:
            return True
        body = settings.resize_to_object or settings.resize_from_object
        return body is not None and body.type == 'MESH'

    def execute(self, context):
        settings = context.scene.body_fit_brush
        choice = filebodies.picked(settings)
        if choice is not None:
            # The file is read again: it may have changed in ways its time doesn't tell (copied over).
            filebodies.read(choice.path, again=True)
            choice = filebodies.picked(settings)
            problem = choice.problem()
            if problem is not None:
                settings.resize_sizes.clear()
                self.report({'WARNING'}, problem)
                return {'FINISHED'}
        sync_sizes(settings, keep=False)
        if not len(settings.resize_sizes):
            body = settings.resize_to_object or settings.resize_from_object
            name = choice.name if choice is not None else body.name
            self.report({'WARNING'}, settings.resize_sizes_problem or "'{:s}' has no sizes to pick".format(name))
        return {'FINISHED'}


class MAGIC_FIT_OT_resize_to_file_body(bpy.types.Operator):
    """Resize to this body of the file: its meshes are appended only while Resize runs, and removed after"""
    bl_idname = "magic_fit.resize_to_file_body"
    bl_label = "To Body From a File"
    bl_options = {'REGISTER', 'UNDO', 'INTERNAL'}

    path: StringProperty(options={'HIDDEN'})
    body: StringProperty(options={'HIDDEN'})

    @classmethod
    def description(cls, _context, properties):
        survey = filebodies.cached(properties.path)
        found = survey.body(properties.body) if survey is not None else None
        if found is not None and not found.safe:
            return "Can't be used: " + found.reason
        return cls.__doc__

    def execute(self, context):
        survey = filebodies.read(self.path)
        found = survey.body(self.body)
        if survey.error or found is None or not found.safe:
            self.report({'ERROR'}, survey.error or (found.reason if found is not None else
                                                    "'{:s}' has that body no more".format(os.path.basename(self.path))))
            return {'CANCELLED'}
        settings = context.scene.body_fit_brush
        # The body first: the path's update lists its sizes (and clears the To Body in the scene).
        settings.resize_to_file_body = self.body
        settings.resize_to_file = self.path
        if settings.resize_use_sizes:
            # (Another body of the same file: the path's update may not run.)
            sync_sizes(settings)
        return {'FINISHED'}


class MAGIC_FIT_OT_resize_clear_file_body(bpy.types.Operator):
    """Resize to a body in the scene instead (or to the From body's sizes or shape keys)"""
    bl_idname = "magic_fit.resize_clear_file_body"
    bl_label = "Clear To Body"
    bl_options = {'REGISTER', 'UNDO', 'INTERNAL'}

    def execute(self, context):
        settings = context.scene.body_fit_brush
        settings.resize_to_file = ""
        settings.resize_to_file_body = ""
        return {'FINISHED'}


class MAGIC_FIT_OT_resize_bodies_read(bpy.types.Operator):
    """Read the file again: the bodies it offers and their sizes"""
    bl_idname = "magic_fit.resize_bodies_read"
    bl_label = "Read Again"
    bl_options = {'REGISTER', 'UNDO', 'INTERNAL'}

    path: StringProperty(options={'HIDDEN'})

    def execute(self, context):
        survey = filebodies.read(self.path, again=True)
        settings = context.scene.body_fit_brush
        choice = filebodies.picked(settings)
        if choice is not None and settings.resize_use_sizes and filebodies._same(choice.path, self.path):
            sync_sizes(settings)
        self.report({'WARNING'} if survey.error or not survey.bodies else {'INFO'},
                    "{:s}: {:s}".format(os.path.basename(self.path), survey.text))
        return {'FINISHED'}


def check_match_sliders_ready(context):
    """Why Match Sliders can't run right now, or None."""
    settings = context.scene.body_fit_brush
    body, other = settings.resize_from_object, settings.resize_slider_body
    if body is None or body.type != 'MESH':
        return "Pick the From Body"
    if other is None or other.type != 'MESH':
        return "Pick the mod's body"
    if other == body:
        return "Pick another body than the From Body"
    if not sliders.sliders(body):
        return "'{:s}' has no sliders: shape keys nothing drives".format(body.name)
    return None


def _slider_label(name):
    # The devkit's chest keys start with dashes, one more per chest size.
    return name.lstrip("- ") or name


class MAGIC_FIT_OT_match_sliders(bpy.types.Operator):
    """Set the From body's sliders (its shape keys nothing drives, like the chest's Squeeze, Squish and Push-Up) so
    it takes the shape of the mod's body lying on it. Its sizes (chest size, Rue...) must be the mod's already"""
    bl_idname = "magic_fit.match_sliders"
    bl_label = "Match Sliders"
    bl_options = {'REGISTER', 'UNDO'}

    # The gap left (mean, meters) past which the mod's body is said to differ from what the sliders can reach.
    FAR = 0.0005

    @classmethod
    def poll(cls, context):
        problem = check_match_sliders_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        settings = context.scene.body_fit_brush
        body = settings.resize_from_object
        try:
            match = sliders.match_sliders(body, settings.resize_slider_body)
        except resizing.ResizeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        sliders.apply(body, match)
        gaps = "{:.2f} mm apart on average, was {:.2f} mm".format(match.gap * 1000.0, match.gap_before * 1000.0)
        if match.values:
            text = "Set {:s} on '{:s}': {:s}".format(", ".join(
                "{:s} {:.2f}".format(_slider_label(name), value) for name, value in match.values.items()),
                body.name, gaps)
        else:
            text = "'{:s}' matches already: {:.2f} mm apart on average".format(body.name, match.gap * 1000.0)
        if match.gap > self.FAR:
            self.report({'WARNING'}, text + ". Still far: are the sizes (chest, Rue, Lavabod...) the mod's, and the "
                                            "bodies lined up?")
        else:
            self.report({'INFO'}, text)
        return {'FINISHED'}


def _mm(distance):
    """A distance api.read_from_size read, to show: those it gave up at, as more."""
    if distance >= api.FROM_REACH:
        return "over {:.0f} mm".format(1000.0 * api.FROM_REACH)
    return "{:.1f} mm".format(1000.0 * distance)


def from_size_note(reading, body):
    """What to tell the user when the size ``body`` (the From body) shows fits the clothing's skin clearly worse than
    another (an api.FromReading that disagrees), or None."""
    if not reading.disagrees:
        return None
    now = reading.sizes[reading.shows]
    if reading.size is not None:
        sizes = reading.size.name
    else:
        # Unclear which: the two fitting best.
        order = sorted(range(len(reading.sizes)), key=lambda index: reading.fits[index])
        sizes = " or ".join(reading.sizes[index].name for index in order[:2])
    return ("The clothing's skin fits '{:s}' at {:s} better than as it is, {:s} ({:s} off, was {:s}): Detect From "
            "Size, or check its settings").format(body.name, sizes, now.name, _mm(reading.fits[reading.best]),
                                                  _mm(reading.fits[reading.shows]))


def check_detect_from_ready(context):
    """Why Detect From Size can't run right now, or None."""
    if context.mode not in {'OBJECT', 'EDIT_MESH'}:
        return "Detect in Object or Edit Mode"
    body = context.scene.body_fit_brush.resize_from_object
    if body is None or body.type != 'MESH':
        return "Pick the From Body"
    if not sizing.offers_sizes(body):
        return "'{:s}' has no sizes to pick from".format(body.name)
    if not resize_targets(context):
        return "Select the clothing, with its skin"
    return None


class MAGIC_FIT_OT_resize_detect_from(bpy.types.Operator):
    """Switch the From body to the size the selected clothing was made on (its chest size, Rue, Lavabod...), read
    from the skin among it: the faces drawn with the game's skin material, or a copy of the body's skin"""
    bl_idname = "magic_fit.resize_detect_from"
    bl_label = "Detect From Size"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        problem = check_detect_from_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        settings = context.scene.body_fit_brush
        body = settings.resize_from_object
        edit = context.mode == 'EDIT_MESH'
        if edit:
            bpy.ops.object.mode_set(mode='OBJECT')
        try:
            reading = api.read_from_size(resize_targets(context), api.Job(settings))
        except resizing.ResizeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        finally:
            if edit:
                bpy.ops.object.mode_set(mode='EDIT')
        if reading.verdict == 'NO_SKIN':
            self.report({'WARNING'}, "No skin among the selected meshes to tell the size by (faces drawn with the "
                                     "game's skin material, or a copy of the body's skin)")
            return {'CANCELLED'}
        best = reading.sizes[reading.best]
        if reading.verdict == 'NO_READING':
            self.report({'WARNING'}, "The skin lies on no size of '{:s}' ({:s} off at best, as {:s}): is the clothing "
                                     "made for this body, and lined up with it?".format(
                                         body.name, _mm(reading.fits[reading.best]), best.name))
            return {'CANCELLED'}
        if reading.verdict == 'UNCLEAR':
            others = sorted((index for index in range(len(reading.sizes)) if index not in reading.tied),
                            key=lambda index: reading.fits[index])
            self.report({'WARNING'}, "The skin fits '{:s}' about as well at {:s} ({:s} off) as at {:s} ({:s}): left as "
                                     "it is".format(body.name, best.name, _mm(reading.fits[reading.best]),
                                                    reading.sizes[others[0]].name, _mm(reading.fits[others[0]])))
            return {'CANCELLED'}
        size = reading.size
        fit = _mm(reading.fits[reading.sizes.index(size)])
        loose = (": still, other settings (sliders, nipples) may differ from the clothing's"
                 if reading.verdict == 'LOOSE' else "")
        if size.now:
            self.report({'INFO'}, "'{:s}' is the size the skin fits best already, {:s} ({:s} off){:s}".format(
                body.name, size.name, fit, loose))
            return {'FINISHED'}
        was = _mm(reading.fits[reading.shows]) if reading.shows is not None else None
        # The size keys Resize shows on the clothing fit the body as it was: off first, or the next Resize would
        # take them for the clothing's own shape. Edit Mode is left for good (see leave_edit_mode): Ctrl+Z would
        # leave the body and the keys switched.
        leave_edit_mode(context)
        failed = api.set_from_size(body, size, reading.settings, meshes=resize_targets(context),
                                   job=api.Job(settings))
        if failed:
            self.report({'ERROR'}, "Couldn't switch '{:s}' to {:s}: {:s} can't be set (is the devkit's script "
                                   "running?)".format(body.name, size.name, ", ".join(failed)))
            return {'CANCELLED'}
        self.report({'INFO'}, "Switched '{:s}' to {:s}: the skin lies {:s} off it{:s}{:s}{:s}".format(
            body.name, size.name, fit, ", was {:s}".format(was) if was is not None else "", loose,
            ". Left Edit Mode, so that Ctrl+Z puts it back" if edit else ""))
        return {'FINISHED'}


class MAGIC_FIT_OT_resize(bpy.types.Operator):
    """Add a shape key to the selected meshes (or those in Edit Mode) that reshapes them from the From body
    to the To body"""
    bl_idname = "magic_fit.resize"
    bl_label = "Auto Resize"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        problem = check_resize_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        settings = context.scene.body_fit_brush
        try:
            choice = refresh_file_body(settings)
        except resizing.ResizeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if choice is None:
            return self._resize(context)
        # A To Body from a file: its meshes are appended for the run, once out of Edit Mode (see below), and removed
        # after. (The meshes are looked up before: which they are depends on the mode.)
        targets = resize_targets(context)
        edit = leave_edit_mode(context)
        try:
            with filebodies.loaded(choice.path, choice.key) as to_source:
                return self._resize(context, to_source, edit, targets)
        except resizing.ResizeError as error:
            self.report({'ERROR'}, str(error) + (". Left Edit Mode: Ctrl+Z goes back into it" if edit else ""))
            return {'CANCELLED'}

    def _resize(self, context, to_source=None, was_editing=None, targets=None):
        """Resize, to ``to_source`` (a filebodies.FileBody) when given, Edit Mode left already (``was_editing``:
        whether it was on) and the meshes looked up before (``targets``)."""
        settings = context.scene.body_fit_brush
        job = api.Job(settings, to_source=to_source)
        body, to_body = job.body, job.to_body
        picks = resize_sizes(settings)
        sizes = picks.changed if picks is not None and picks.changed else [None]
        names = resize_key_names(settings, picks)
        targets = resize_targets(context) if targets is None else targets
        if picks is not None:
            # Meshes whose keys follow the sizes themselves (a devkit's body parts) aren't resized.
            try:
                if to_source is not None:
                    changed = {name for size in sizes if size is not None
                               for name in to_source.changed_keys(size.values)}
                else:
                    changed = {name for size in sizes if size is not None
                               for name in sizing.size_values(job.sized, size.values)}
            except resizing.ResizeError as error:
                # (With a body from a file, Edit Mode was left already.)
                self.report({'ERROR'}, str(error) + (". Left Edit Mode: Ctrl+Z goes back into it" if was_editing
                                                     else ""))
                return {'CANCELLED'}
            part = api.body_part_test(body, {setting.name for setting in picks.settings}, changed)
            following = [obj for obj in targets if part(obj)]
            targets = [obj for obj in targets if obj not in following]
            if following:
                self.report({'WARNING'}, "Left out {:s}: {:s} shape keys follow the sizes".format(
                    ", ".join("'{:s}'".format(obj.name) for obj in following[:3]) + (
                        " and {:d} more".format(len(following) - 3) if len(following) > 3 else ""),
                    "its" if len(following) == 1 else "their"))
            if not targets:
                return {'CANCELLED'}
        started = time.perf_counter()
        # Shape keys can only be added outside Edit Mode, and a body in Edit Mode too (edited along with
        # the meshes) only shows its latest shape and UV map outside it. Edit Mode is left for good (see
        # leave_edit_mode): Ctrl+Z would leave the new keys on a mesh that had keys already, shown.
        edit = leave_edit_mode(context) if was_editing is None else was_editing
        left =". Left Edit Mode, so that Ctrl+Z takes it back" if edit else ""
        # (A run that fails has left it too: the step is there.)
        back = ". Left Edit Mode: Ctrl+Z goes back into it" if edit else ""
        window_manager = context.window_manager
        window_manager.progress_begin(0, 100)
        from_note = None
        try:
            runs, notes = api.resize_meshes(
                targets, sizes, job, names, show=len(sizes) == 1,
                progress=lambda done: window_manager.progress_update(int(100 * done)))
            # Resized from another size than the clothing was made on, it comes out too big or too small. (Skin lying
            # off the From body doesn't follow it: its material tells it.)
            if any(run.made for run in runs) and (any(run.skin for run in runs) or any(
                    resizing.skin_vertices(obj).any() for obj in targets)):
                try:
                    from_note = from_size_note(api.read_from_size(targets, job, quick=True), body)
                except Exception:  # noqa: BLE001 - only a hint: the keys are made already
                    pass
        except resizing.ResizeError as error:
            self.report({'ERROR'}, str(error) + back)
            return {'CANCELLED'}
        finally:
            window_manager.progress_end()
        if all(not run.made and not run.kept for run in runs):
            self.report({'ERROR'}, "The From and To shapes are the same" + back)
            return {'CANCELLED'}
        if from_note is not None:
            self.report({'WARNING'}, from_note)
        for run in runs:
            for obj, stuck in run.stuck.items():
                self.report({'WARNING'}, "'{:s}': driven shape keys still shape it on top of '{:s}': {:s}".format(
                    obj.name, run.keys[obj], ", ".join(stuck)))
        for note in notes:
            self.report({'WARNING'}, note)
        made = [run for run in runs if run.made]
        elapsed = time.perf_counter() - started
        kept = sum(run.kept for run in runs)
        kept_note = ", {:d} kept: made from these shapes already".format(kept) if kept else ""
        rigid = ", {:d} rigid part(s)".format(runs[0].rigid) if runs[0].rigid else ""
        if runs[0].skin:
            rigid += ", {:d} skin mesh(es) following the body".format(len(runs[0].skin))
        if len(runs) > 1:
            if not made:
                self.report({'INFO'}, "All {:d} sizes were made from these shapes already: kept ({:s}){:s}".format(
                    len(runs), ", ".join(names), left))
            else:
                self.report({'INFO'}, "Made {:d} of {:d} sizes on {:d} mesh(es){:s}{:s} in {:.1f} s: {:s}{:s}".format(
                    len(made), len(runs), len(targets), rigid, kept_note, elapsed, ", ".join(names), left))
            return {'FINISHED'}

        run = runs[0]
        # Body Fit fits against its Body: that should be the To body, showing the To shape. (A body from a file is
        # gone again: no hint.)
        shown = to_body if to_body is not None else body
        shown_name = to_source.name if to_source is not None else shown.name
        needed = []
        if to_source is None:
            if context.scene.magic_fit.target != shown:
                needed.append("pick '{:s}' as the Body".format(shown.name))
            if sizes[0] is not None:
                needed.append("set it to {:s}".format(sizes[0].name) if needed else
                              "set '{:s}' to {:s}".format(shown.name, sizes[0].name))
            elif not resizing.shows_to_shape(body, job.from_key, to_body, job.to_key):
                needed.append("switch {:s} to the To shape".format("it" if needed else "'{:s}'".format(shown.name)))
        hint = "; to fit against it, " + " and ".join(needed) if needed else ""
        key_name = next(iter(run.keys.values()), names[0])
        if not run.made:
            self.report({'INFO'}, "Shape key '{:s}' was made from these shapes already: shown{:s}{:s}".format(
                key_name, hint, left))
            return {'FINISHED'}
        match = run.match
        how = ""
        if run.how == 'UV':
            how = ", bodies matched by UV map"
        elif match is not None:
            how = ", bodies matched by shape: {:.0f}% matched, {:.1f}% folded".format(
                100.0 * match.matched_share, 100.0 * match.folded)
        self.report({'INFO'}, "Added shape key '{:s}' to {:d} mesh(es){:s}{:s} in {:.1f} s ({:d} steps{:s}){:s}{:s}"
                    .format(key_name, run.made, rigid, kept_note, elapsed, run.steps, how, hint, left))
        if match is not None and match.spread > resizing.SHAPE_DIFFERENT:
            self.report({'WARNING'}, "'{:s}' and '{:s}' differ by {:.0f} cm in places: check there (often the chest) "
                                     "for creases, and move details tied to the skin, like piercings, by hand".format(
                                         body.name, shown_name, 100.0 * match.spread))
        return {'FINISHED'}


class MAGIC_FIT_OT_resize_subdivide(bpy.types.Operator):
    """Cut the faces of the selected meshes where the body changes shape within them between the From body and the
    sizes picked (or the To body), so Auto Resize can follow it there: a nipple or the underside of a breast under a
    low-poly top. Keeps vertex groups, UV maps, shape keys and custom normals"""
    bl_idname = "magic_fit.resize_subdivide"
    bl_label = "Subdivide for Sizes"
    bl_options = {'REGISTER', 'UNDO'}

    levels: IntProperty(name="Levels", description="How many times over to cut, looking again after each cut",
                        default=1, min=1, max=refining.MAX_LEVELS)
    tolerance: FloatProperty(name="Tolerance", description="Cut a face where its middle would move this much "
                             "differently from its corners", default=refining.CUT_TOLERANCE, min=0.0001, max=0.01,
                             subtype='DISTANCE', unit='LENGTH', precision=4)

    @classmethod
    def poll(cls, context):
        problem = check_resize_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        settings = context.scene.body_fit_brush
        try:
            choice = refresh_file_body(settings)
        except resizing.ResizeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if choice is None:
            return self._subdivide(context)
        # A To Body from a file: appended out of Edit Mode for the run, and removed before going back into it.
        targets = resize_targets(context)
        edit = context.mode == 'EDIT_MESH'
        if edit:
            bpy.ops.object.mode_set(mode='OBJECT')
        try:
            with filebodies.loaded(choice.path, choice.key) as to_source:
                return self._subdivide(context, to_source, targets)
        except resizing.ResizeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        finally:
            if edit:
                bpy.ops.object.mode_set(mode='EDIT')

    def _subdivide(self, context, to_source=None, targets=None):
        """Cut, for ``to_source`` (a filebodies.FileBody) as the To body when given, the meshes looked up before
        (``targets``)."""
        settings = context.scene.body_fit_brush
        job = api.Job(settings, to_source=to_source)
        body = job.body
        picks = resize_sizes(settings)
        sizes = picks.changed if picks is not None and picks.changed else [None]
        targets = resize_targets(context) if targets is None else targets
        edit = context.mode == 'EDIT_MESH'
        if edit:
            bpy.ops.object.mode_set(mode='OBJECT')
        try:
            shapes = []
            for size in sizes:
                if to_source is not None:
                    # The file's meshes at the size, joined as the To body's vertices are.
                    to_shape = to_source.shape(size.values if size is not None else None)
                    shapes.append(resizing.body_shapes(
                        body, job.from_key, job.to_body, job.to_key, job.match,
                        shapes=(resizing.rest_shape(body, job.source_values()), to_shape)))
                    continue
                to_values = sizing.size_values(job.sized, size.values) if size is not None else None
                shapes.append(resizing.body_shapes(body, job.from_key, job.to_body, job.to_key, job.match, to_values))
            source, body_tris = shapes[0].source, shapes[0].tris
            from_print = resizing.fingerprint(resizing._transform(
                resizing.rest_shape(body, job.source_values()), body.matrix_world))
            if picks is not None:
                # Meshes whose keys follow the sizes themselves (a devkit's body parts) aren't resized, nor cut.
                if to_source is not None:
                    changed = {name for size in sizes if size is not None
                               for name in to_source.changed_keys(size.values)}
                else:
                    changed = {name for size in sizes if size is not None
                               for name in sizing.size_values(job.sized, size.values)}
                part = api.body_part_test(body, {setting.name for setting in picks.settings}, changed)
                targets = [obj for obj in targets if not part(obj)]
            cut = added = meshes = 0
            skin = []
            moves = refining.body_moves(source, [bodies.target for bodies in shapes], body_tris)
            for obj in targets:
                shape = resizing.from_shape(obj, from_print)[0]
                # Skin follows the body's surface exactly, whatever its faces.
                if resizing.skin_vertices(obj).mean() > 0.5 or resizing.is_skin(shape, source, body_tris):
                    skin.append(obj)
                    continue
                faces, vertices = refining.refine(
                    obj, lambda mesh_obj: resizing.from_shape(mesh_obj, from_print)[0], source,
                    [bodies.target for bodies in shapes], body_tris, self.levels, self.tolerance, bodies=moves)
                if faces:
                    meshes += 1
                    cut += faces
                    added += vertices
        except resizing.ResizeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        finally:
            if edit:
                bpy.ops.object.mode_set(mode='EDIT')
        skipped = ", {:d} skin mesh(es) left as they are".format(len(skin)) if skin else ""
        if not cut:
            self.report({'INFO'}, "No face needs cutting for {:s}{:s}".format(
                "these sizes" if len(sizes) > 1 else "this shape", skipped))
            return {'FINISHED'}
        self.report({'INFO'}, "Cut {:d} face(s) on {:d} mesh(es), {:d} vertices added{:s}: resize again to remake their "
                              "keys".format(cut, meshes, added, skipped))
        return {'FINISHED'}


class MAGIC_FIT_OT_remove_resized_keys(bpy.types.Operator):
    """Remove the shape keys Auto Resize made on the selected meshes (or those in Edit Mode), from this panel or an
    export, those changed by hand too; a mesh showing one goes back to the shape it was resized from"""
    bl_idname = "magic_fit.remove_resized_keys"
    bl_label = "Remove Resized Keys"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        if not resize_targets(context):
            cls.poll_message_set("Select the meshes to remove the resized keys from")
            return False
        return True

    def execute(self, context):
        targets = resize_targets(context)
        # (Looked up before Edit Mode is left: with nothing to remove, it stays. Written back first: after an undo
        # in Edit Mode a mesh lists the keys of before it until then.)
        if context.mode == 'EDIT_MESH':
            for obj in targets:
                obj.update_from_editmode()
        if not any(resizing.resized_keys(obj) for obj in targets):
            # A record of keys since removed by hand goes all the same: a key of that name made later isn't
            # Resize's.
            for obj in targets:
                resizing.remove_resized_keys(obj)
            self.report({'INFO'}, "The selected meshes have no keys Auto Resize made")
            return {'FINISHED'}
        edit = leave_edit_mode(context)
        removed = edited = meshes = 0
        for obj in targets:
            count, changed = resizing.remove_resized_keys(obj)
            if count:
                removed += count
                edited += changed
                meshes += 1
        self.report({'INFO'}, "Removed {:d} key(s) from {:d} mesh(es){:s}{:s}".format(
            removed, meshes, ", {:d} of them changed by hand".format(edited) if edited else "",
            ". Left Edit Mode, so that Ctrl+Z brings them back" if edit else ""))
        return {'FINISHED'}


def _joints_note(result):
    """Where Line Up found the model's joints, for its report."""
    if result.how == "bones":
        return "from its bones"
    if result.how == "unnamed":
        text = "estimated from its vertex groups, sorted by where they lie"
    else:
        text = "estimated from its vertex groups"
    if result.refined:
        text += ", {:d} corrected against the body's shape".format(result.refined)
    return text


def _missing_note(missing):
    """The parts only one of model and body has, which move with the part above them."""
    kinds = []
    for part in missing:
        kind = part.split("_")[0]
        label = {"upperarm": "upper arms", "forearm": "forearms", "shin": "shins", "thigh": "thighs",
                 "clavicle": "clavicles", "hand": "hands", "foot": "feet", "neck": "neck", "head": "head"}.get(kind, kind)
        if label not in kinds:
            kinds.append(label)
    return ", ".join(kinds)


def edit_rest_pose(operator, context, armature, move):
    """Call ``move`` (no arguments) with ``armature`` in Edit Mode, to move its rest pose, then put the mode,
    selection, active object and hiding back. Returns whether it could (``operator`` reports why not)."""
    view_layer = context.view_layer
    active = view_layer.objects.active
    selected = list(context.selected_objects)
    hidden = armature.hide_get(), armature.hide_viewport
    armature.hide_set(False)
    armature.hide_viewport = False
    try:
        if not armature.visible_get() or armature.library is not None or armature.data.library is not None:
            operator.report({'WARNING'}, "Couldn't edit '{:s}' (hidden in a hidden collection, or linked): its "
                                         "rest pose wasn't moved along".format(armature.name))
            return False
        for obj in selected:
            obj.select_set(False)
        view_layer.objects.active = armature
        armature.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            move()
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        return True
    finally:
        armature.select_set(False)
        for obj in selected:
            obj.select_set(True)
        view_layer.objects.active = active
        armature.hide_set(hidden[0])
        armature.hide_viewport = hidden[1]


def ease_notes(settled, names, fitted=False):
    """What Line Up reports about its easing pass (``settled``, an easing.Settled, for the meshes ``names`` in
    the plan's order), as (level, text) pairs: the meshes left as lined up (with ``fitted``: as fitted around a
    source body), then those with uneven patches left."""
    notes = []
    left = ["'{:s}'".format(name) for name, kept in zip(names, settled.kept) if not kept]
    if left:
        notes.append(('INFO', "{:s}, easing would not have improved it: {:s}".format(
            "Fitted but not eased" if fitted else "Left as lined up", ", ".join(left))))
    uneven = ["'{:s}'".format(name) for name, count, rings in zip(names, settled.uneven, settled.rings)
              if rings > 0 and count > easing.UNEVEN_WARN * rings]
    if uneven:
        notes.append(('WARNING', "Uneven patches left on {:s}".format(", ".join(uneven))))
    return notes


def fit_detail(result, around):
    """What Line Up's report says about the shape of the Plan ``result``: the source body it was fitted around
    (``around``: its name and its file's base name), or how close the fit came; None without Fit Shape."""
    if around is not None:
        return "shape fitted around '{:s}' ({:s})".format(*around)
    if result.shape is not None:
        return "shape fitted: typically {:.1f} mm off the body, from {:.1f} mm".format(
            1000.0 * result.shape.after, 1000.0 * result.shape.before)
    return None


def source_notes(bodies, choice, failure):
    """What Line Up reports about source bodies, as (level, text) pairs: for the listed ``bodies`` (Listed), the
    ``choice`` made (a Choice, or None) and the ``failure`` of the route with it ((name, reason), or None)."""
    if failure is not None:
        return [('WARNING', "Source body '{:s}' not used: {:s}".format(*failure))]
    if choice is not None or not bodies:
        return []
    notes = [('INFO', "No source body for this model")]
    for item in bodies:
        if item.found is not None and item.found.error:
            notes.append(('WARNING', "'{:s}' not read: {:s}".format(os.path.basename(item.path), item.found.error)))
    return notes


class MAGIC_FIT_OT_line_up(bpy.types.Operator):
    """Scale, turn and pose the selected model and its armature so its hips, shoulders and joints line up
    with the body"""
    bl_idname = "magic_fit.line_up"
    bl_label = "Line Up"
    bl_options = {'REGISTER', 'UNDO'}

    stretch: BoolProperty(
        name="Stretch Limbs",
        description=(
            "Stretch arms and legs so the model's joints land on the body's. "
            "Off: keep the limb lengths and only turn them"
        ),
        default=False,
        options={'SKIP_SAVE'},
    )
    fit_shape: BoolProperty(
        name="Fit Shape",
        description=(
            "Then scale, turn and move each bone of the model a little, so its surface lies on the body's "
            "where the two are close. Off: keep the model's own shape"
        ),
        default=True,
        options={'SKIP_SAVE'},
    )
    use_source_body: BoolProperty(
        name="Use Source Body",
        description=(
            "Fit the clothes around the body they were made for, when it is listed in the preferences. "
            "Off: fit the model's own surface"
        ),
        default=True,
        options={'SKIP_SAVE'},
    )

    @classmethod
    def poll(cls, context):
        problem = check_lineup_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        settings = context.scene.body_fit_brush
        # From the panel the settings decide; from Adjust Last Operation this operator's own.
        if not self.properties.is_property_set("stretch"):
            self.stretch = settings.lineup_stretch
        if not self.properties.is_property_set("fit_shape"):
            self.fit_shape = settings.lineup_fit_shape
        if not self.properties.is_property_set("use_source_body"):
            self.use_source_body = settings.lineup_use_source_body
        settings.lineup_stretch = self.stretch
        settings.lineup_fit_shape = self.fit_shape
        settings.lineup_use_source_body = self.use_source_body
        body = context.scene.magic_fit.target
        meshes, armatures = lineup_model(context)
        armature = armatures[0] if armatures else None
        started = time.perf_counter()
        if pieces.import_state(meshes) == 'IMPORT':
            return self._line_up_pieces(context, body, meshes, started)
        not_eased = easing.unavailable()
        ease_failed = False
        # Fitted around the body the clothes were made for, when one is listed. Whatever goes wrong on that route,
        # the model is lined up as without it, and the report says why.
        result = around = choice = failure = None
        bodies = []
        if self.fit_shape and self.use_source_body and not_eased is None:
            name = "the listed file"
            window_manager = context.window_manager
            try:
                sourcebody.refresh()
                bodies = sourcebody.listed()
                choice = sourcebody.choose(armature, bodies)
                if choice is not None:
                    name = choice.listed.found.body
                    file = os.path.basename(choice.listed.path)
                    window_manager.progress_begin(0, 100)
                    try:
                        with sourcebody.loaded(choice.listed.path, choice.listed.mesh) as load:
                            sourcebody.place(load, choice.match.placement)
                            depsgraph = context.evaluated_depsgraph_get()
                            planned = lineup.plan(meshes, armature, body, depsgraph, stretch=self.stretch, fit=True,
                                                  reference=load.body)
                            sourcebody.fit(planned, body, depsgraph, name,
                                           lambda fraction: window_manager.progress_update(int(100 * fraction)))
                            planned.reference = None
                    finally:
                        window_manager.progress_end()
                    result, around = planned, (name, file)
            except Exception as error:
                if not isinstance(error, sourcebody.SourceBodyError):
                    traceback.print_exc()  # not one of the route's own reasons: for whoever traces the report
                failure = (name, str(error) or type(error).__name__)
        if result is None:
            # The load and its removal changed the scene: a fresh depsgraph.
            depsgraph = context.evaluated_depsgraph_get()
            try:
                result = lineup.plan(meshes, armature, body, depsgraph, stretch=self.stretch, fit=self.fit_shape)
            except lineup.LineUpError as error:
                self.report({'ERROR'}, str(error))
                return {'CANCELLED'}
            # Then rows of the mesh that came out stretched or squashed are eased back toward their shape. Without
            # SciPy, or when that fails for whatever reason, the model is left as lined up.
            if not_eased is None:
                try:
                    lineup.ease(result, body, depsgraph)
                except Exception as error:
                    result.mesh_shift = []
                    not_eased = "the easing pass failed ({:s})".format(str(error) or type(error).__name__)
                    ease_failed = True
        lineup.write_meshes(result)
        moved = []
        if result.move_armature or result.bone_places:
            # Copies of one rig move alike, each armature data once.
            for copy in armatures:
                if all(copy.data != other.data for other in moved):
                    result.armature = copy
                    if self._move_rest_pose(context, result):
                        moved.append(copy)
            result.armature = armature

        what = "{:d} mesh{:s}".format(len(meshes), "es" if len(meshes) != 1 else "")
        if len(moved) == 1:
            what += " and '{:s}'".format(moved[0].name)
        elif moved:
            what += " and {:d} armatures".format(len(moved))
        self._report_lined_up(result, what, body, started, around)
        for level, text in source_notes(bodies, choice, failure):
            self.report({level}, text)
        if not_eased is not None:
            self.report({'WARNING' if ease_failed else 'INFO'}, "Not eased, left as lined up: " + not_eased)
        else:
            for level, text in ease_notes(result.eased, [obj.name for obj in result.meshes], fitted=around is not None):
                self.report({level}, text)
        if moved and result.bone_places:
            self.report({'WARNING'}, "The bones of '{:s}' all sat at one spot: they were put where their vertex "
                                     "groups are".format(armature.name))
        elif armature is not None and not result.move_armature and not result.bone_places:
            self.report({'WARNING'}, "'{:s}' has no usable joints (its bones sit at one spot or have unknown "
                                     "names), so its rest pose was left as it was".format(armature.name))
        return {'FINISHED'}

    def _line_up_pieces(self, context, body, meshes, started):
        """Line up an import of unrigged pieces (see `pieces.line_up`) on the first listed source body whose rig has
        mPelvis, every listed file read first."""
        sourcebody.refresh()
        path = pieces.body_file(read=True)
        if not path:
            self.report({'ERROR'}, pieces.unsafe_listed() or NO_PIECES_BODY)
            return {'CANCELLED'}
        try:
            done = pieces.line_up(context, meshes, body, self.stretch, self.fit_shape, around=self.use_source_body,
                                  path=path)
        except (pieces.PiecesError, lineup.LineUpError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        count = len(done.placed) + len(done.failed)
        around = (done.around, "the source body") if done.around else None
        what = "{:d} unrigged pieces".format(count)
        if done.extra_turn:
            what += " (turned {:.0f}° to fit the source body)".format(done.extra_turn)
        self._report_lined_up(done.plan, what, body, started, around)
        if done.joined:
            self.report({'INFO'}, "Put together where their edges meet: {:s}".format(
                ", ".join("{:s} and {:s}".format(*pair) for pair in done.joined)))
        if done.not_around:
            self.report({'WARNING'}, "Not fitted around the source body: {:s}".format(done.not_around))
        if done.failed:
            self.report({'WARNING'}, "Not placed, put at the torso: {:s}".format(", ".join(done.failed)))
        if done.copies:
            self.report({'WARNING'}, "Left as they were, smaller copies of another piece and not part of the garment: "
                                     "{:s} (select one alone to line it up)".format(
                                         ", ".join("{:s} (of {:s})".format(*pair) for pair in done.copies)))
        if done.skipped:
            self.report({'INFO'}, "Skipped: {:s}".format(", ".join(done.skipped)))
        return {'FINISHED'}

    def _report_lined_up(self, result, what, body, started, around=None):
        """Report how Line Up moved ``what``, and the parts the model lacks. ``around``: the source body the shape
        was fitted around, see `fit_detail`."""
        solution = result.solution
        details = ["{:.0f} % of its size".format(100.0 * solution.scale)]
        if solution.half == "upper":
            details.append("only an upper body (no hips), sized by its arms")
        elif solution.half == "lower":
            details.append("only a lower body (no shoulders), sized by its legs")
        if abs(solution.turn) >= 2.0:
            details.append("turned {:.0f}°".format(solution.turn))
        limbs = [factor for part, factor in solution.stretches.items()
                 if part.split("_")[0] in ("upperarm", "forearm", "thigh", "shin")]
        if limbs:
            low, high = (int(round(100.0 * (factor - 1.0))) for factor in (min(limbs), max(limbs)))
            details.append("limbs stretched {:+d} to {:+d} %".format(low, high))
        if result.feet:
            off = max(float(np.linalg.norm(shift)) for shift, _covered in result.feet.values())
            details.append("{:s} laid on the body's (ankle joints {:.1f} cm off the body's)".format(
                "feet" if len(result.feet) > 1 else "a foot", 100.0 * off))
        if solution.fingers:
            details.append("{:d} finger{:s} turned like the body's".format(
                solution.fingers, "s" if solution.fingers != 1 else ""))
        detail = fit_detail(result, around)
        if detail is not None:
            details.append(detail)
        self.report({'INFO'}, "Lined up {:s} with '{:s}' in {:.1f} s: {:s}; joints {:s}".format(
            what, body.name, time.perf_counter() - started, ", ".join(details), _joints_note(result)))
        # A top has no legs to warn about, a bottom no arms or head.
        other_half = lineup.HALF_PARTS["lower" if solution.half == "upper" else "upper"] if solution.half else set()
        missing = [part for part in solution.missing if part in result.target_joints and
                   part not in lineup.DIGIT_PARTS and part not in other_half]
        if missing:
            self.report({'WARNING'}, "The model has no {:s}: moved with the part above".format(
                _missing_note(missing)))

    def _move_rest_pose(self, context, result):
        """Move the armature's rest pose along, or put its bones where their vertex groups are, in its Edit
        Mode. Returns whether it could."""
        move = lineup.move_rest_pose if result.move_armature else lineup.place_bones
        return edit_rest_pose(self, context, result.armature, lambda: move(result))


class MAGIC_FIT_OT_line_up_hair(bpy.types.Operator):
    """Scale and move the selected hair so it rests on the head, then push it out where it's inside the head"""
    bl_idname = "magic_fit.line_up_hair"
    bl_label = "Line Up Hair"
    bl_options = {'REGISTER', 'UNDO'}

    push_out: BoolProperty(
        name="Push Out",
        description=(
            "Then push the hair out where it's inside the head, the hair over it rising along, so it clears the "
            "scalp and its layers keep their distance. Off: only scale and move it"
        ),
        default=True,
        options={'SKIP_SAVE'},
    )
    distance: FloatProperty(
        name="Distance",
        description="How far the hair's innermost layer stays off the scalp",
        subtype='DISTANCE',
        default=0.002,
        min=0.0,
        soft_max=0.01,
        precision=4,
        options={'SKIP_SAVE'},
    )

    @classmethod
    def poll(cls, context):
        problem = check_hair_lineup_ready(context)
        if problem is not None:
            cls.poll_message_set(problem)
            return False
        return True

    def execute(self, context):
        settings = context.scene.body_fit_brush
        # From the panel the settings decide; from Adjust Last Operation this operator's own.
        if not self.properties.is_property_set("push_out"):
            self.push_out = settings.lineup_push_out
        if not self.properties.is_property_set("distance"):
            self.distance = settings.lineup_distance
        settings.lineup_push_out = self.push_out
        settings.lineup_distance = self.distance
        head = settings.lineup_head
        meshes, armatures = hair_lineup_model(context)
        movable = hair_lineup_armatures(context, meshes, armatures)
        # Lined up on this head already and not moved since: it stays, and is only pushed out if it wasn't like
        # this (see `hairlineup.LINED_UP`).
        before = hairlineup.lined_up(meshes, head)
        keep = before is not None
        if keep and (before[0] or not self.push_out) and (not self.push_out or abs(before[1] - self.distance) < 1e-6):
            self.report({'INFO'}, "Already lined up on '{:s}'".format(head.name))
            return {'FINISHED'}
        started = time.perf_counter()
        try:
            result = hairlineup.plan(meshes, [] if keep else movable, head, context.evaluated_depsgraph_get(),
                                     self.distance, push=self.push_out, keep=keep)
        except hairlineup.HairLineUpError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        hairlineup.write_meshes(result)
        moved = [armature.name for armature in result.armatures if edit_rest_pose(
            self, context, armature, lambda armature=armature: hairlineup.move_rest_pose(result, armature))]
        hairlineup.remember(meshes, head, self.push_out or (keep and before[0]), self.distance)

        what = "{:d} mesh{:s}".format(len(meshes), "es" if len(meshes) != 1 else "")
        if moved:
            what += " and '{:s}'".format("', '".join(moved))
        details = ["already on it, so left in place" if keep else
                   "{:.0f} % of its size".format(100.0 * result.placement.scale)]
        if abs(result.placement.turn) >= 0.5:
            details.append("turned {:.0f}° to face the front (an export of pieces facing +X)".format(
                result.placement.turn))
        push = result.push
        if push is not None:
            if push.count:
                details.append("{:d} vertices pushed out of the head, up to {:.1f} mm".format(
                    push.count, 1000.0 * push.most))
            else:
                details.append("nothing inside the head")
        self.report({'INFO'}, "Lined up {:s} on '{:s}' in {:.1f} s: {:s}".format(
            what, head.name, time.perf_counter() - started, ", ".join(details)))
        return {'FINISHED'}

class MAGIC_FIT_OT_use_tool(bpy.types.Operator):
    """Switch the active mesh to this brush's mode and pick the brush"""
    bl_idname = "magic_fit.use_tool"
    bl_label = "Use Brush"
    bl_options = {'UNDO'}

    tool: EnumProperty(
        name="Brush",
        items=(
            ('WEIGHT', "Weight Brushes", "Weight Paint mode brushes that copy, straighten or make weights"),
            ('FIT', "Body Fit", "Edit Mode brush that fits the mesh around the body"),
            ('RELAX', "Texture Relax", "Edit Mode brush that slides vertices until the texture is even again"),
            ('MOVE', "Fit Move", "Edit Mode tool that moves the selection without reaching across gaps"),
            ('SLIDE', "Fit Slide", "Edit Mode tool that slides the selection along the body"),
            ('SQUISH', "Squish", "Edit Mode tool that moves the selection and squishes the body with it"),
        ),
    )

    # (object mode, tool id, sidebar tab, its sub-tab) per brush. The Weights sub-tab follows the brush's mode.
    targets = {
        'WEIGHT': ('WEIGHT_PAINT', "magic_fit.tool", 'WEIGHTS', None),
        'FIT': ('EDIT', "magic_fit.body_fit_tool", 'FIT', 'FIT'),
        'RELAX': ('EDIT', "magic_fit.texture_relax_tool", 'REPAIR', 'RELAX'),
        'MOVE': ('EDIT', "magic_fit.fit_move_tool", 'FIT', 'MOVE'),
        'SLIDE': ('EDIT', "magic_fit.fit_slide_tool", 'FIT', 'SLIDE'),
        'SQUISH': ('EDIT', "magic_fit.squish_tool", 'FIT', 'SQUISH'),
    }

    @classmethod
    def description(cls, _context, properties):
        if properties.tool == 'FIT':
            return "Switch to Edit Mode and pick the Body Fit brush"
        if properties.tool == 'RELAX':
            return "Switch to Edit Mode and pick the Texture Relax brush"
        if properties.tool == 'MOVE':
            return "Switch to Edit Mode and pick the Fit Move tool"
        if properties.tool == 'SLIDE':
            return "Switch to Edit Mode and pick the Fit Slide tool"
        if properties.tool == 'SQUISH':
            return "Edit the selected meshes together with the body and pick the Squish tool"
        return "Switch to Weight Paint mode and pick the Weight Brushes"

    @classmethod
    def poll(cls, context):
        obj = context.object
        if obj is None or obj.type != 'MESH':
            cls.poll_message_set("Select a mesh first")
            return False
        return context.space_data is not None and context.space_data.type == 'VIEW_3D'

    @staticmethod
    def _select_body(context):
        """Squish edits the body along with the clothing: select it too, so Edit Mode takes it in."""
        body = context.scene.squish.body
        if (body is None or body.type != 'MESH' or body.mode == 'EDIT' or
                not body.visible_get(view_layer=context.view_layer)):
            return
        if context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        body.select_set(True)

    def execute(self, context):
        mode, idname, tab, subtab = self.targets[self.tool]
        try:
            if self.tool == 'SQUISH':
                self._select_body(context)
            if context.object.mode != mode:
                bpy.ops.object.mode_set(mode=mode)
            bpy.ops.wm.tool_set_by_id(name=idname)
        except RuntimeError as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}
        # The sidebar shows the brush's settings on its tab.
        tabs.show(context, tab, subtab)
        return {'FINISHED'}


classes = (
    MAGIC_FIT_OT_paint,
    MAGIC_FIT_OT_body_fit,
    MAGIC_FIT_OT_texture_relax,
    MAGIC_FIT_OT_fit_move,
    MAGIC_FIT_OT_fit_slide,
    MAGIC_FIT_OT_squish,
    MAGIC_FIT_OT_find_rips,
    MAGIC_FIT_OT_close_rips,
    MAGIC_FIT_OT_take_snapshot,
    MAGIC_FIT_OT_discard_snapshot,
    MAGIC_FIT_OT_restore_structure,
    MAGIC_FIT_OT_skirt_weights,
    MAGIC_FIT_OT_heel_weights,
    MAGIC_FIT_OT_connect_parts,
    MAGIC_FIT_OT_hair_weights,
    MAGIC_FIT_OT_detect_hair_chains,
    MAGIC_FIT_OT_add_hair_chain,
    MAGIC_FIT_OT_delete_hair_chain,
    MAGIC_FIT_OT_even_hair_chains,
    MAGIC_FIT_OT_pick_hair_skeleton,
    MAGIC_FIT_OT_earring_weights,
    MAGIC_FIT_OT_face_weights,
    MAGIC_FIT_OT_face_repair,
    MAGIC_FIT_OT_face_meshes_from_selection,
    MAGIC_FIT_OT_face_meshes_clear,
    MAGIC_FIT_OT_detect_face,
    MAGIC_FIT_OT_pick_face,
    MAGIC_FIT_OT_face_pose,
    MAGIC_FIT_OT_read_game_faces,
    MAGIC_FIT_OT_match_sliders,
    MAGIC_FIT_OT_remove_resized_keys,
    MAGIC_FIT_OT_resize_detect_from,
    MAGIC_FIT_OT_resize_pick,
    MAGIC_FIT_OT_resize_sizes_read,
    MAGIC_FIT_OT_resize_to_file_body,
    MAGIC_FIT_OT_resize_clear_file_body,
    MAGIC_FIT_OT_resize_bodies_read,
    MAGIC_FIT_OT_resize,
    MAGIC_FIT_OT_resize_subdivide,
    MAGIC_FIT_OT_line_up,
    MAGIC_FIT_OT_line_up_hair,
    MAGIC_FIT_OT_use_tool,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
