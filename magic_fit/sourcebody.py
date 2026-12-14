# SPDX-License-Identifier: GPL-3.0-or-later

"""Line Up with a source body: the body an outfit was made for, from a file listed in the preferences.

An outfit made for a base body (VRChat's) shares that body's rig: the same bones, at the same places at rest. A
listed body file matches a model when every main bone of the model is a bone and a vertex group of the file's
body, and the joints fall on the model's once the body is turned about the vertical axis and moved sideways
(`match`), with no scaling and no change in height. The head's bone is left out of both: outfits of one base
put that joint in different places. Line Up then lines the outfit up together with that body,
carries the clothes from it to the FFXIV body with Resize's by-shape field and eases them (`fit`). A listed file is
surveyed in a Blender of its own before anything of it is loaded (`survey`): appending some objects crashes Blender.
"""

import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field

import bpy
import numpy as np
from mathutils import Matrix

from . import api, easing, filebodies, lineup, resizing

TOLERANCE = 0.012  # m: every shared joint must lie this close for a body to match
LEAST_JOINTS = 3  # shared joints a match needs
BODY_WORDS = ("body", "skin")  # a mesh named with one of these words is the body, before any other
RADIUS = 0.01  # m: how wide the field averages the body's change at the skin (Resize's Smoothing)
BRIDGE = 0.08  # m: Resize's Bridge
RIGID_SIZE = 0.04  # m: loose parts of the clothes up to this size move rigidly in the field (Resize's Rigid Parts)
# What an unsafe object's reason tells the user to do instead (filebodies.unsafe_reason).
ADVICE = "List a copy of the file without those drivers"
SURVEYS_KEPT = 8  # files whose survey is kept in memory (`survey`)


class SourceBodyError(Exception):
    """Why a source body file can't be used (shown in the preferences and in Line Up's report)."""


class Refused(SourceBodyError):
    """The source body and the body can't be matched by shape. The message is Resize's reason."""


class Unsafe(SourceBodyError):
    """The file's body (or its armature) can't be appended: appending it crashes Blender. The message is the reason
    (filebodies.unsafe_reason)."""


@dataclass
class Found:
    """What a body file holds, as matching needs it."""
    body: str = ""  # the body mesh's object name in the file
    groups: frozenset = frozenset()  # its vertex group names
    joints: dict = field(default_factory=dict)  # bone name -> rest head in world space (np.ndarray of 3)
    error: str = ""  # why the file can't be used, else ""
    # The file's (time modified, size) as surveyed, None when not surveyed (`to_text` takes it then).
    stamp: tuple | None = field(default=None, compare=False, repr=False)
    unsafe: bool = False  # the error is why the body can't be appended (Unsafe)
    transient: bool = False  # the error is the survey's that may pass (filebodies.ChildRun.transient): read again

    @property
    def text(self):
        """What the preferences show for the file: its body, or why it can't be used."""
        return self.error or "Body '{:s}'".format(self.body)


@dataclass
class Match:
    placement: np.ndarray  # 4 x 4: a turn about Z and a shift in X and Y, from the file's place to the model's
    worst: float  # m: the farthest shared joint after placing


_RIGS = {}  # (what `_rig_key` gives, whole) -> what model_joints gave: the panel asks on every redraw
_RIGS_KEPT = 8


def _rig_key(armature):
    """Everything `lineup.rig_parts` and `lineup.armature_rig` read of ``armature`` at rest."""
    bones = armature.data.bones
    heads = np.empty(len(bones) * 3, dtype=np.float32)
    bones.foreach_get("head_local", heads)
    return (armature.data.name,
            tuple((bone.name, bone.parent.name if bone.parent is not None else None, bone.use_deform)
                  for bone in bones),
            heads.tobytes(), np.array(armature.matrix_world, dtype=np.float64).tobytes())


def model_joints(armature, whole=True):
    """Bone name -> world rest head of the main bones of the parts of ``armature``, fingers and the head aside
    (an outfit's head joint says nothing about the body it was made for); None without joints to compare: no
    armature, bones at one spot, or (with ``whole``) a rig without both thighs and both upper arms, a top's or a
    bottom's (without it, a rig too short of either to line up by)."""
    if armature is None:
        return None
    key = (_rig_key(armature), whole)
    if key not in _RIGS:
        if len(_RIGS) >= _RIGS_KEPT:
            del _RIGS[next(iter(_RIGS))]
        _RIGS[key] = _model_joints(armature, whole)
    joints = _RIGS[key]
    return dict(joints) if joints is not None else None


def _model_joints(armature, whole):
    rig = lineup.rig_parts(armature)
    main = rig[2]
    if whole:
        if any(part not in main for part in lineup.KEY_PARTS):
            return None
    elif not lineup.has_half(rig[1]):
        return None
    parts = lineup.armature_rig(armature, rig=rig)[2]
    if not lineup.spread_out(parts):
        return None
    return {main[part]: parts[part] for part in main if part not in lineup.DIGIT_PARTS and part != lineup.HEAD}


def match(joints, found):
    """Where the body of ``found`` stands beside a model with ``joints`` (bone name -> world point), or None
    when it is another rig: a main bone that is no bone or vertex group of the body, fewer than LEAST_JOINTS
    joints, or one of them farther than TOLERANCE (or not a number) once the body is turned about Z and moved in X
    and Y to fit them best."""
    if found.error or len(joints) < LEAST_JOINTS:
        return None
    if any(name not in found.groups or name not in found.joints for name in joints):
        return None
    names = list(joints)
    p = np.array([found.joints[name] for name in names], dtype=np.float64)
    q = np.array([joints[name] for name in names], dtype=np.float64)
    # The turn about Z that best puts the file's joints on the model's (least squares in X and Y).
    p_mean, q_mean = p[:, :2].mean(axis=0), q[:, :2].mean(axis=0)
    px, py = (p[:, :2] - p_mean).T
    qx, qy = (q[:, :2] - q_mean).T
    angle = np.arctan2(np.sum(px * qy - py * qx), np.sum(px * qx + py * qy))
    c, s = np.cos(angle), np.sin(angle)
    placement = np.eye(4)
    placement[:2, :2] = ((c, -s), (s, c))
    placement[:2, 3] = q_mean - placement[:2, :2] @ p_mean
    worst = float(np.linalg.norm(lineup.apply_matrix(placement, p) - q, axis=1).max())
    if not np.isfinite(worst) or worst > TOLERANCE:
        return None
    return Match(placement, worst)


# -----------------------------------------------------------------------------
# Body files

@dataclass
class Loaded:
    body: object  # the body's mesh object
    armature: object  # the armature bending it
    objects: list  # every object the file brought


_BODY_NAME = re.compile(r"(?<![a-z])(" + "|".join(BODY_WORDS) + r")(?![a-z])")


def body_candidates(objects, names):
    """The meshes among ``objects`` (``names[k]`` the file's name of ``objects[k]``) bent by an armature among
    ``objects`` whose deform bones tell limbs: (name, vertex count, (mesh, armature)) each, in their order."""
    limbs = {}
    candidates = []
    for obj, name in zip(objects, names):
        if obj.type != 'MESH' or not len(obj.data.vertices):
            continue
        armature = lineup.armature_of(obj)
        if armature is None or armature not in objects:
            continue
        if armature not in limbs:
            limbs[armature] = lineup.has_half(lineup.rig_parts(armature)[1])
        if limbs[armature]:
            candidates.append((name, len(obj.data.vertices), (obj, armature)))
    return candidates


def _picked(candidates, mesh="", file="the file"):
    """The one of ``candidates`` ((name, vertex count, anything), as `body_candidates` lists them) that is the body:
    the one named ``mesh``; without ``mesh``, the one with the most vertices of those named with a word of
    BODY_WORDS, else of them all. Raises SourceBodyError without one (``file``: what to call the file)."""
    if mesh:
        picked = next((candidate for candidate in candidates if candidate[0] == mesh), None)
        if picked is None:
            raise SourceBodyError("No mesh '{:s}' bent by an armature in '{:s}'".format(mesh, file))
        return picked
    if not candidates:
        raise SourceBodyError("No body in '{:s}': it needs a mesh bent by an armature whose bones tell arms "
                              "and legs".format(file))
    named = [candidate for candidate in candidates if _BODY_NAME.search(candidate[0].lower())]
    return max(named or candidates, key=lambda candidate: candidate[1])


def pick_body(objects, names, mesh="", file="the file"):
    """The body among ``objects`` (``names[k]`` the file's name of ``objects[k]``) and its armature: of the meshes
    bent by an armature among ``objects`` whose deform bones tell limbs, the one the file calls ``mesh``; without
    ``mesh``, the one with the most vertices of those named with a word of BODY_WORDS, else of them all. Raises
    SourceBodyError without one."""
    return _picked(body_candidates(objects, names), mesh, file)[2]


# -----------------------------------------------------------------------------
# The survey of a body file, in a Blender that only opened it
#
# Appending (or linking) an object whose drivers lead to Blender's window manager, a screen, a workspace or a scene
# crashes Blender, uncatchably (every body of Yet Another Devkit has such a driver, see filebodies). So a listed file
# is surveyed first in a Blender of its own (filebodies.run_child runs `survey_here` there): which of its objects can
# be appended, its bodies and their joints, and the bodies Line Up and unrigged pieces would pick. Nothing of a file is
# loaded here but the objects its survey, at the file's version now, found safe.

@dataclass
class FileSurvey:
    """What a body file holds, as surveyed (`survey`) at the file's ``mtime`` and ``size``, or why it couldn't be read
    (``error``; ``transient`` when reading again may do: filebodies.ChildRun.transient). ``reasons``: each object's
    name in the file -> why appending it crashes Blender ("" when it doesn't), in the order an append lists them
    (`_load_order`). ``candidates``: the meshes `body_candidates` lists, as dicts (name, armature, vertices, groups);
    ``joints``: each of their armatures' bone name -> rest head in world space (a list of 3). ``pick``: the body
    picked without a mesh named, or why none (``pick_error``); ``pieces``: the body for unrigged pieces
    (pieces.pick_body: a dict of body, feet and rig names), or why none (``pieces_error``)."""
    mtime: float = 0.0
    size: int = 0
    error: str = ""
    transient: bool = False
    reasons: dict = field(default_factory=dict)
    candidates: list = field(default_factory=list)
    joints: dict = field(default_factory=dict)
    pick: str = ""
    pick_error: str = ""
    pieces: dict = field(default_factory=dict)
    pieces_error: str = ""

    @property
    def stamp(self):
        return self.mtime, self.size


def _load_order():
    """The open file's own objects in the order an append from it lists them (`source.objects`), which the picks
    follow among equals, as they did when every object was appended: the reverse of bpy.data's (measured in Blender
    5.2.1; the open file can't list its own names that way, "Cannot load from the current blend file")."""
    return [obj for obj in bpy.data.objects if obj.library is None][::-1]


def survey_here():
    """What the open file holds for Line Up (FileSurvey's fields but the stamp and errors), as a dict: run by
    filebodies_child.py in a Blender that only opened the file. Every object is first put in a collection of the scene
    and hidden, as `_appended` puts them, so that they stand where they would there."""
    from . import pieces  # (pieces imports this module)
    file = os.path.basename(bpy.data.filepath)
    objects = _load_order()
    graph = filebodies.uses_graph()
    reasons = {obj.name: filebodies.unsafe_reason([obj], graph, ADVICE) for obj in objects}
    scene = bpy.context.scene or (bpy.data.scenes[0] if len(bpy.data.scenes) else bpy.data.scenes.new("Scene"))
    view_layer = bpy.context.view_layer or scene.view_layers[0]
    collection = bpy.data.collections.new("Source Body")
    scene.collection.children.link(collection)
    for obj in objects:
        collection.objects.link(obj)
    for obj in objects:
        obj.hide_set(True, view_layer=view_layer)
    view_layer.update()  # their matrices, under their parents
    found = body_candidates(objects, [obj.name for obj in objects])
    joints = {}
    for _name, _count, (_obj, armature) in found:
        if armature.name not in joints:
            world = armature.matrix_world
            joints[armature.name] = {bone.name: [float(x) for x in world @ bone.head_local]
                                     for bone in armature.data.bones}
    try:
        pick, pick_error = _picked(found, "", file)[0], ""
    except SourceBodyError as error:
        pick, pick_error = "", str(error)
    try:
        picked = pieces.pick_body(objects, file)
        for_pieces = {"body": picked.body.name, "feet": [obj.name for obj in picked.feet],
                      "rig": picked.armature.name}
        pieces_error = ""
    except pieces.PiecesError as error:
        for_pieces, pieces_error = {}, str(error)
    except Exception as error:  # noqa: BLE001 - only for the pieces: the file's body may still serve
        for_pieces, pieces_error = {}, "Couldn't read '{:s}': {:s}".format(file, str(error) or type(error).__name__)
    return {"reasons": [[obj.name, reasons[obj.name]] for obj in objects],
            "candidates": [{"name": name, "armature": armature.name, "vertices": count,
                            "groups": sorted(group.name for group in obj.vertex_groups)}
                           for name, count, (obj, armature) in found],
            "joints": joints, "pick": pick, "pick_error": pick_error, "pieces": for_pieces,
            "pieces_error": pieces_error}


def _parsed(data):
    return FileSurvey(reasons={str(name): str(reason) for name, reason in data["reasons"]},
                      candidates=[{"name": str(item["name"]), "armature": str(item["armature"]),
                                   "vertices": int(item["vertices"]), "groups": [str(name) for name in item["groups"]]}
                                  for item in data["candidates"]],
                      joints={str(armature): {str(name): [float(x) for x in point] for name, point in bones.items()}
                              for armature, bones in data["joints"].items()},
                      pick=str(data["pick"]), pick_error=str(data["pick_error"]), pieces=dict(data["pieces"]),
                      pieces_error=str(data["pieces_error"]))


_SURVEYS = {}  # (normcase path, mtime, size) -> FileSurvey: a Line Up run reads a file, then loads it


def survey(path):
    """What the .blend ``path`` holds for Line Up (a FileSurvey), surveyed in a Blender of its own that only opens it
    (filebodies.run_child), once per version of the file; never raises: a file that can't be read comes back with its
    error, in Line Up's words for a file that doesn't exist or isn't a .blend file."""
    where = os.path.normcase(os.path.normpath(path))
    kept = _SURVEYS.get((where,) + tuple(filebodies.stamp(path, fresh=True)))
    if kept is not None:
        return kept
    run = filebodies.run_child(path, "lineup", _parsed)
    found = run.found if run.found is not None else FileSurvey()
    found.mtime, found.size, found.transient = run.mtime, run.size, run.transient
    if run.problem == filebodies.NO_FILE:
        found.error = "The source body file '{:s}' doesn't exist".format(path)
    elif run.problem == filebodies.NOT_BLEND:
        found.error = "The source body file '{:s}' isn't a .blend file".format(path)
    else:
        found.error = run.error
    if not found.error:
        if len(_SURVEYS) >= SURVEYS_KEPT:
            del _SURVEYS[next(iter(_SURVEYS))]
        # Under the file's version as it was before the survey: changed meanwhile, it is surveyed again.
        _SURVEYS[(where, run.mtime, run.size)] = found
    return found


def forget_surveys():
    """Survey every file again next time (in the tests)."""
    _SURVEYS.clear()


def _body_of(found, mesh, file):
    """The candidate (a dict of FileSurvey.candidates) that is the body of the survey ``found`` of the file ``file``
    (its name): the mesh the file calls ``mesh``, else the one picked. Raises SourceBodyError when the file couldn't
    be read, has no such body, or the body or its armature can't be appended."""
    if found.error:
        raise SourceBodyError(found.error)
    if mesh:
        picked = _picked([(item["name"], item["vertices"], item) for item in found.candidates], mesh, file)[2]
    elif found.pick_error:
        raise SourceBodyError(found.pick_error)
    else:
        picked = next(item for item in found.candidates if item["name"] == found.pick)
    reason = found.reasons.get(picked["name"]) or found.reasons.get(picked["armature"])
    if reason:
        raise Unsafe(reason)
    return picked


def append_safe(path, found, error):
    """Append the objects of the .blend ``path`` that its survey ``found`` marks safe, in the file's order. Returns
    (the appended objects, their names in the file: an appended object is renamed beside one of the user's with the
    same name). Raises ``error`` (an exception class), loading nothing unsafe, when the file changed since its survey,
    holds an object the survey didn't see, or isn't a .blend file."""
    file = os.path.basename(path)
    if filebodies.stamp(path, fresh=True) != found.stamp:
        raise error("'{:s}' changed while it was read: run Line Up again".format(file))
    unseen = []
    try:
        with filebodies._load_library(path) as (source, target):
            unseen = [name for name in source.objects if name not in found.reasons]
            names = [name for name in source.objects if found.reasons.get(name) == ""] if not unseen else []
            target.objects = list(names)
    except OSError:
        raise error("The source body file '{:s}' isn't a .blend file".format(path)) from None
    if unseen:
        raise error("'{:s}' changed while it was read: run Line Up again".format(file))
    pairs = [(obj, name) for obj, name in zip(target.objects, names) if obj is not None]
    return [obj for obj, _name in pairs], [name for _obj, name in pairs]


@contextmanager
def _appended(path, mesh=""):
    """The body of the .blend ``path`` (``mesh``: its name in the file, else the one picked), its armature and the
    other objects of the file that can be appended (see `survey`), appended for the time of the ``with`` block,
    hidden, the body's armature at its rest pose; yields (a Loaded, the body's name in the file). Everything the load
    brought is removed after, and only that. Raises SourceBodyError, loading nothing, when the file can't be read,
    lacks the body or the body can't be appended."""
    if not path or not os.path.isfile(path):
        raise SourceBodyError("The source body file '{:s}' doesn't exist".format(path))
    found = survey(path)
    picked = _body_of(found, mesh, os.path.basename(path))
    before = {item.as_pointer() for item in bpy.data.all_ids}
    brought = None  # pointers of what the load brought, the collection and the file's Library entry included
    try:
        collection = bpy.data.collections.new("Source Body")
        bpy.context.scene.collection.children.link(collection)
        try:
            objects, names = append_safe(path, found, SourceBodyError)
        finally:
            # Taken as the load ends: a datablock made later, while the caller's block runs, is someone else's.
            brought = {item.as_pointer() for item in bpy.data.all_ids} - before
        by_name = dict(zip(names, objects))
        for name in (picked["name"], picked["armature"]):
            if name not in by_name:
                raise SourceBodyError("'{:s}' has no '{:s}' anymore: run Line Up again".format(
                    os.path.basename(path), name))
        for obj in objects:
            collection.objects.link(obj)
        for obj in objects:
            obj.hide_set(True)
        bpy.context.view_layer.update()  # their matrices, under their parents
        armature = by_name[picked["armature"]]
        armature.data.pose_position = 'REST'
        bpy.context.view_layer.update()
        yield Loaded(by_name[picked["name"]], armature, objects), picked["name"]
    finally:
        if brought is None:
            brought = {item.as_pointer() for item in bpy.data.all_ids} - before
        # Looked up again: a Python reference kept across the block may point at a datablock removed since.
        added = [item for item in bpy.data.all_ids if item.as_pointer() in brought]
        if added:
            bpy.data.batch_remove(added)


@contextmanager
def loaded(path, mesh=""):
    """The source body of the .blend ``path`` (a Loaded; ``mesh``: the file's name of the body mesh, else it is
    picked), appended for the time of the ``with`` block at its rest pose, hidden, and removed again after, with
    everything else the file brought."""
    with _appended(path, mesh) as (load, _name):
        yield load


def place(load, placement):
    """Move what ``load`` brought by ``placement`` (4 x 4, see `match`): beside the model."""
    matrix = Matrix(placement)
    for obj in load.objects:
        if obj.parent is None:
            obj.matrix_world = matrix @ obj.matrix_world
    bpy.context.view_layer.update()


def read_file(path, mesh=""):
    """What the .blend ``path`` holds (a Found), from its survey (`survey`: nothing of it is loaded here); never
    raises: a file that can't be used comes back with its error, a body that can't be appended with the reason."""
    found = None
    try:
        if not path or not os.path.isfile(path):
            raise SourceBodyError("The source body file '{:s}' doesn't exist".format(path))
        found = survey(path)
        picked = _body_of(found, mesh, os.path.basename(path))
        joints = {name: np.array(point, dtype=np.float64) for name, point in found.joints[picked["armature"]].items()}
        return Found(body=picked["name"], groups=frozenset(picked["groups"]), joints=joints, stamp=found.stamp)
    except SourceBodyError as error:
        return Found(error=str(error), stamp=found.stamp if found is not None else None,
                     unsafe=isinstance(error, Unsafe), transient=found is not None and found.transient)
    except Exception as error:
        return Found(error="Couldn't read '{:s}': {:s}".format(os.path.basename(path),
                                                              str(error) or type(error).__name__))


def to_text(found, path, mesh):
    """``found`` as text to keep in the preferences, with the file's version (as surveyed) and the mesh asked for."""
    mtime, size = found.stamp if found.stamp is not None else filebodies.stamp(path, fresh=True)
    return json.dumps({"mtime": mtime, "size": size, "mesh": mesh, "body": found.body,
                       "groups": sorted(found.groups),
                       "joints": {name: [float(x) for x in point] for name, point in found.joints.items()},
                       "error": found.error, "unsafe": found.unsafe, "transient": found.transient})


def from_text(text, path, mesh, fresh=False):
    """The Found that `to_text` kept, or None when there's none for ``mesh`` and the file as it is now (its
    filebodies.stamp, ``fresh`` or as taken a moment ago: the panel asks on every redraw)."""
    if not text:
        return None
    try:
        data = json.loads(text)
        if data["mesh"] != mesh or (data["mtime"], data["size"]) != tuple(filebodies.stamp(path, fresh)):
            return None
        return Found(body=data["body"], groups=frozenset(data["groups"]),
                     joints={name: np.array(point, dtype=np.float64) for name, point in data["joints"].items()},
                     error=data["error"], unsafe=bool(data.get("unsafe")), transient=bool(data.get("transient")))
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


# -----------------------------------------------------------------------------
# The list in the preferences

@dataclass
class Listed:
    path: str  # absolute
    mesh: str
    found: Found | None  # None: not read at this version of the file


@dataclass
class Choice:
    listed: Listed
    match: Match


def settings():
    """The Source Bodies of the add-on's preferences, or None when the add-on isn't enabled as such (in the
    tests)."""
    addon = bpy.context.preferences.addons.get(__package__)
    return getattr(getattr(addon, "preferences", None), "source_bodies", None) if addon is not None else None


def listed():
    """The listed body files (Listed) in the list's order, entries without a path left out. Never reads a file:
    the panel asks on every redraw."""
    bodies = settings()
    if bodies is None:
        return []
    out = []
    for entry in bodies.entries:
        if entry.path:
            path = bpy.path.abspath(entry.path)
            out.append(Listed(path, entry.mesh, from_text(entry.read, path, entry.mesh)))
    return out


def mark_changed():
    """Mark the preferences changed, so Auto-Save Preferences keeps the list: Blender marks them only for fields of
    the add-on's preferences themselves, not for a property group inside them, and never for a write from Python."""
    bpy.context.preferences.is_dirty = True


def refresh():
    """Read every listed file that isn't read at its current version, or whose survey failed in a way that may pass
    (Found.transient), and keep what was found."""
    bodies = settings()
    if bodies is None:
        return
    changed = False
    for entry in bodies.entries:
        if entry.path:
            path = bpy.path.abspath(entry.path)
            kept = from_text(entry.read, path, entry.mesh, fresh=True)
            if kept is None or kept.transient:
                entry.read = to_text(read_file(path, entry.mesh), path, entry.mesh)
                changed = True
    if changed:
        mark_changed()


def choose(armature, bodies=None):
    """The listed body (of ``bodies``, a list of Listed, by default `listed()`) whose joints lie closest to those
    of ``armature``, the first in the list of equals; None when none matches, or the rig has no joints to
    compare. Files not read at their current version are passed over."""
    joints = model_joints(armature)
    if joints is None:
        return None
    best = None
    for item in listed() if bodies is None else bodies:
        if item.found is None:
            continue
        found = match(joints, item.found)
        if found is not None and (best is None or found.worst < best.match.worst):
            best = Choice(item, found)
    return best


# -----------------------------------------------------------------------------
# The route

def carry(result, body, depsgraph, name, progress=None):
    """Where the meshes of the Plan ``result`` go (stacked in its order, world space) when Resize's by-shape field
    carries them from its ``reference`` as lined up to ``body``: the reference matched onto the body by shape, loose
    parts up to RIGID_SIZE moved rigidly, Keep Close and Keep Covered off. Points that shared a spot as made (welded
    as the easing pass welds them) end on one spot, the mean of where the field put them: the pass gives a welded
    vertex one move, so it keeps a seam as open as it gets it. ``name`` is what messages call the source body;
    ``progress(fraction)`` is called after every step. Raises Refused when Resize would refuse the pair."""
    made = np.concatenate([lineup.mesh_positions(obj) for obj in result.meshes])
    moved = lineup.moved_positions(result)
    points = np.concatenate(moved)
    source = lineup.reference_positions(result)
    tris = lineup.mesh_tris(result.reference)
    labels = resizing.part_labels(result.reference)
    to_labels = resizing.part_labels(body) if labels is None else None
    to_co, to_tris = lineup.body_surface(body, depsgraph)
    found = resizing.match_by_shape(source, tris, to_co, to_tris, labels, to_labels)
    problem = resizing.check_shape_match(found, name, body.name)
    if problem is not None:
        raise Refused(problem)
    change = resizing.ShapeChange(source, found.target, tris, radius=RADIUS, bridge=BRIDGE, to_body=(to_co, to_tris),
                                  known=found.known)
    rigid, first = [], 0
    for obj, positions in zip(result.meshes, moved):
        parts, count = api.rigid_parts(obj, positions, RIGID_SIZE)
        rigid.append(np.where(parts >= 0, parts + first, -1))
        first += count
    carried = change.apply(points, rigid=np.concatenate(rigid), progress=progress)
    # A loose part moved rigidly comes apart from the mesh it touches: the points they share go back on one spot.
    surface = easing.Surface(made * result.solution.scale, np.zeros((0, 3), dtype=np.int64))
    return np.asarray(surface.spread(surface.gather(carried)), dtype=np.float64)


def fit(result, body, depsgraph, name, progress=None):
    """Work out the Plan's extra move on the route with a source body: its meshes carried by the field (`carry`),
    then eased back toward the shape they had as made (`easing.settle`), their vertices sliding along the skin of
    ``body``; a mesh the easing would make worse keeps the field's result. Sets ``mesh_shift`` and ``eased``, as
    `lineup.ease` does, and returns the easing.Settled. Raises Refused (see `carry`), leaving the Plan as it was.
    Needs SciPy (`easing.unavailable`)."""
    carried = carry(result, body, depsgraph, name, progress)
    return lineup.ease(result, body, depsgraph, fitted=carried)
