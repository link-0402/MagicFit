# SPDX-License-Identifier: GPL-3.0-or-later

"""Auto Resize to a body in another .blend, such as an FFXIV devkit, without copying it into the scene.

The files are listed in the add-on's preferences (Resize Bodies). Each is surveyed once per version of the file, in a
Blender of its own that only opens it (`survey_file` runs filebodies_child.py there, which runs `survey_here`): the
bodies it offers, the settings their shape keys follow and whether they can be appended. Appending (or linking) an
object whose drivers lead to Blender's window manager crashes Blender, uncatchably (every body of Yet Another Devkit
has such a driver): a file is checked there before anything of it is loaded here (`unsafe_reason`). Line Up's
source bodies are surveyed the same way (`run_child`, sourcebody.survey).

A file offers its shown body, the meshes it shows that an armature bends and that are drawn with the game's skin
material (the RueXB devkit's TOP and BOTTOM parts, as a user would copy them in and join them), and each mesh whose
weights tell both arms and both legs (a whole-body mesh), shown or not. Resize appends just that body's meshes for
the time of the run (`loaded`), joins them into one temporary mesh as the To body (`FileBody`, as Ctrl+J joins them
into the first), works their shapes out at each size by their own drivers (sizing.size_values) and removes everything
the file brought again after.
"""

import json
import os
import shutil
import stat as stat_module
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

from . import lineup, resizing, sizing
from .resizing import ResizeError

# The key of a file's shown body; a whole-body mesh's is its name in the file.
SHOWN = ""
SHOWN_LABEL = "Shown body"
# How long the survey of a file may take (seconds).
TIMEOUT = 120.0
# How a .blend file starts: as saved, or compressed (gzip, Zstandard).
BLEND_STARTS = (b"BLENDER", b"\x1f\x8b", b"\x28\xb5\x2f\xfd")
# The script the survey runs in the other Blender.
CHILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "filebodies_child.py")
# What appending must never reach (see unsafe_reason), by what to call it.
_UNSAFE = ((bpy.types.WindowManager, "window manager"), (bpy.types.Screen, "screens"),
           (bpy.types.WorkSpace, "workspaces"), (bpy.types.Scene, "scenes"))
# What an unsafe body's reason tells Auto Resize's user to do instead (unsafe_reason).
RESIZE_ADVICE = "Open the file to resize there"
# Why `run_child` couldn't read a file, when it's one a caller words its own way (ChildRun.problem).
NO_FILE = 'NO_FILE'
NOT_BLEND = 'NOT_BLEND'
# The version of what `to_text` keeps: a survey kept by another is read again.
FORMAT = 3
# How long a file's stamp is taken as it was (seconds): the panel asks on every redraw, and the file may be on a share.
STAMP_KEPT = 1.0
# The stamp of a file that doesn't exist.
MISSING = (0.0, 0)


@dataclass
class Body:
    """A body a file offers: ``key`` (SHOWN, or the mesh's name in the file), ``kind`` ('PARTS' for the shown body,
    'MESH' for a whole-body mesh), ``label`` to show, its meshes' names in the file (``parts``, in the order they're
    joined), their ``vertices`` together, whether each has a UV map (``uv``), why it can't be appended (``reason``,
    "" when it can), the settings their shape keys follow (``settings``: dicts as properties.sync_sizes lists them),
    the values those have in the file (``now``) and why some can't be listed (``problems``)."""
    key: str = SHOWN
    kind: str = 'PARTS'
    label: str = SHOWN_LABEL
    parts: list = field(default_factory=list)
    vertices: int = 0
    uv: bool = False
    reason: str = ""
    settings: list = field(default_factory=list)
    now: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)

    @property
    def safe(self):
        return not self.reason

    def name(self, path):
        """What to call the body of the file ``path``: 'RUEXBDevkitV4.2: Shown body'."""
        return "{:s}: {:s}".format(_stem(path), self.label)

    def key_label(self, path):
        """What to name its shape keys after: the file for its shown body, else its mesh."""
        return _stem(path) if self.kind == 'PARTS' else self.label

    def short_name(self, path):
        """What to call it where there's little room, the body first: 'Shown body · RUEXBDevkitV4.2', or a whole-body
        mesh's name."""
        return "{:s} · {:s}".format(self.label, _stem(path)) if self.kind == 'PARTS' else self.label

    @property
    def text(self):
        """A line about it: its label, what it's made of, and whether it can be used."""
        made = ("{:d} mesh{:s}, ".format(len(self.parts), "" if len(self.parts) == 1 else "es")
                if self.kind == 'PARTS' else "")
        return "{:s} ({:s}{:,d} vertices){:s}".format(self.label, made, self.vertices,
                                                     "" if self.safe else ": can't be used")


@dataclass
class Survey:
    """What a file offers: ``bodies`` (Body), or why it couldn't be read (``error``), at the file's ``mtime`` and
    ``size``."""
    mtime: float = 0.0
    bodies: list = field(default_factory=list)
    error: str = ""
    size: int = 0

    def body(self, key):
        """The body of ``key``, or None."""
        return next((body for body in self.bodies if body.key == key), None)

    @property
    def usable(self):
        """Whether any of its bodies can be resized to."""
        return not self.error and any(body.safe for body in self.bodies)

    @property
    def text(self):
        """What the preferences show for the file: its bodies, or why it can't be used."""
        if self.error:
            return self.error
        if not self.bodies:
            return "No body in it: none shown that is rigged and drawn with the game's skin, nor a whole-body mesh"
        return "Bodies: " + ", ".join(body.label + ("" if body.safe else " (can't be used)") for body in self.bodies)


def _stem(path):
    return os.path.splitext(os.path.basename(path))[0]


_STAMPS = {}  # path -> (when taken, stamp)


def stamp(path, fresh=False):
    """The file ``path`` as (time modified, size), MISSING when it doesn't exist: as taken within STAMP_KEPT unless
    ``fresh``, so redraws don't ask the disk each time."""
    now = time.monotonic()
    kept = _STAMPS.get(path)
    if not fresh and kept is not None and now - kept[0] < STAMP_KEPT:
        return kept[1]
    try:
        found = os.stat(path) if path else None
    except OSError:
        found = None
    result = (found.st_mtime, found.st_size) if found is not None and stat_module.S_ISREG(found.st_mode) else MISSING
    if len(_STAMPS) > 64:
        _STAMPS.clear()
    _STAMPS[path] = (now, result)
    return result


def forget_stamps():
    """Take every file's stamp again next time (after changing a file, in the tests)."""
    _STAMPS.clear()


def _same(path, other):
    return os.path.normcase(os.path.normpath(path)) == os.path.normcase(os.path.normpath(other))


# -----------------------------------------------------------------------------
# The survey, in a Blender that only opened the file

def uses_graph():
    """What each datablock uses, by pointer ({pointer: pointers}), and the datablocks ({pointer: datablock}), from
    bpy.data.user_map()."""
    uses, by_pointer = {}, {}
    for used, users in bpy.data.user_map().items():
        by_pointer[used.as_pointer()] = used
        for user in users:
            by_pointer[user.as_pointer()] = user
            uses.setdefault(user.as_pointer(), set()).add(used.as_pointer())
    return uses, by_pointer


def unsafe_reason(objects, graph=None, advice=RESIZE_ADVICE):
    """Why appending ``objects`` would crash Blender, or "" when it won't: what they use, what that uses and so on
    (a driver's target too) reaches Blender's window manager, a screen, a workspace or a scene. ``graph`` is what
    `uses_graph` gives, when read already; ``advice`` ends the reason (what to do instead)."""
    uses, by_pointer = graph if graph is not None else uses_graph()
    for obj in objects:
        seen = {obj.as_pointer()}
        todo = [obj.as_pointer()]
        while todo:
            for pointer in uses.get(todo.pop(), ()):
                if pointer in seen:
                    continue
                seen.add(pointer)
                item = by_pointer.get(pointer)
                what = next((what for kind, what in _UNSAFE if isinstance(item, kind)), None)
                if what is not None:
                    return ("'{:s}' uses Blender's {:s} (through its drivers or properties): appending it crashes "
                            "Blender. {:s}".format(obj.name, what, advice))
                todo.append(pointer)
    return ""


def _is_skin(obj):
    return any(slot.material is not None and resizing.is_skin_material(slot.material.name)
               for slot in obj.material_slots)


def shown_parts(view_layer):
    """The meshes ``view_layer`` shows that have vertices, an armature bending them and the game's skin material,
    by name."""
    return sorted((obj for obj in bpy.data.objects
                   if obj.type == 'MESH' and len(obj.data.vertices) and obj.visible_get(view_layer=view_layer)
                   and lineup.armature_of(obj) is not None and _is_skin(obj)), key=lambda obj: obj.name)


def is_whole(obj, rigs=None):
    """Whether mesh ``obj``'s weights tell both arms and both legs (resizing.part_labels). ``rigs`` keeps the
    armatures' deform bones read (a dict)."""
    if obj.type != 'MESH' or not len(obj.data.vertices) or not len(obj.vertex_groups):
        return False
    rigs = {} if rigs is None else rigs
    names = [group.name for group in obj.vertex_groups]
    # The parts the groups could tell at most, before reading every vertex's weights.
    told = set()
    armature = lineup.armature_of(obj)
    if armature is not None:
        if armature.as_pointer() not in rigs:
            rigs[armature.as_pointer()] = lineup.armature_rig(armature)[1]
        deform = rigs[armature.as_pointer()]
        told |= {deform[name] for name in names if name in deform}
    named, _count = lineup.group_parts_by_name([name for name in names if lineup.classify(name) != (None, None)])
    told |= set(named.values())
    if not set(lineup.KEY_PARTS) <= told:
        return False
    labels = resizing.part_labels(obj)
    if labels is None:
        return False
    found = {lineup.PARTS[index] for index in np.unique(labels[labels >= 0])}
    return set(lineup.KEY_PARTS) <= found


def _settings_of(parts):
    """The settings the shape keys of ``parts`` follow, joined by name, their options by value: (settings as dicts,
    {name: value now, from the first part reading it}, problems). A setting's group (sizing.GROUPS) is the one the
    parts whose weights tell it agree on, BODY where they don't, "" where none tells it."""
    merged, now, problems = {}, {}, []
    for obj in parts:
        settings, found = sizing.body_settings(obj)
        problems += [problem for problem in found if problem not in problems]
        for setting in settings:
            entry = merged.get(setting.name)
            if entry is None:
                entry = merged[setting.name] = {
                    "name": setting.name, "label": setting.label, "kind": setting.kind, "more": bool(setting.more),
                    "group": setting.group,
                    "path": setting.source[1] if setting.source is not None and setting.kind != 'KEY' else "",
                    "reach": float(setting.reach), "height": float(setting.height), "options": []}
            else:
                # Listed among the main ones where any part reshapes much with it.
                entry["more"] = entry["more"] and bool(setting.more)
                if setting.reach > entry["reach"]:
                    entry["reach"], entry["height"] = float(setting.reach), float(setting.height)
                if setting.group and setting.group != entry["group"]:
                    entry["group"] = "BODY" if entry["group"] else setting.group
            if now.get(setting.name) is None and setting.current is not None:
                now[setting.name] = float(setting.current)
            values = {option["value"] for option in entry["options"]}
            entry["options"] += [{"value": float(option.value), "label": option.label, "word": option.word}
                                 for option in setting.options if float(option.value) not in values]
            entry["options"].sort(key=lambda option: option["value"])
    settings = sorted(merged.values(), key=lambda entry: (entry["more"], -entry["height"]))
    return settings, now, problems


def _body_data(key, kind, label, parts, graph):
    settings, now, problems = _settings_of(parts)
    return {"key": key, "kind": kind, "label": label, "parts": [obj.name for obj in parts],
            "vertices": sum(len(obj.data.vertices) for obj in parts),
            "uv": all(obj.data.uv_layers.active is not None for obj in parts),
            "reason": unsafe_reason(parts, graph), "settings": settings, "now": now, "problems": problems}


def survey_here():
    """The bodies the open file offers (see the module's text), as dicts of Body's fields: its shown body first
    (when it shows any), then its whole-body meshes by name."""
    scene = bpy.context.scene or (bpy.data.scenes[0] if len(bpy.data.scenes) else None)
    view_layer = bpy.context.view_layer or (scene.view_layers[0] if scene is not None else None)
    graph = uses_graph()
    shown = shown_parts(view_layer) if view_layer is not None else []
    bodies = []
    if shown:
        bodies.append(_body_data(SHOWN, 'PARTS', SHOWN_LABEL, shown, graph))
    rigs = {}
    for obj in sorted(bpy.data.objects, key=lambda obj: obj.name):
        # A shown body of that mesh alone is offered once.
        if shown != [obj] and is_whole(obj, rigs):
            bodies.append(_body_data(obj.name, 'MESH', obj.name, [obj], graph))
    return bodies


# -----------------------------------------------------------------------------
# The survey, from here

def _child_env(folder):
    """The environment of the other Blender: its own user folders and temp folder in ``folder``, so it reads and
    writes nothing of the user's."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("BLENDER_USER_")}
    resources = os.path.join(folder, "user")
    env["BLENDER_USER_RESOURCES"] = resources
    for kind in ("CONFIG", "SCRIPTS", "EXTENSIONS", "DATAFILES"):
        env["BLENDER_USER_" + kind] = os.path.join(resources, kind.lower())
    for path in [resources] + [env["BLENDER_USER_" + kind] for kind in ("CONFIG", "SCRIPTS", "EXTENSIONS",
                                                                         "DATAFILES")]:
        os.makedirs(path, exist_ok=True)
    temp = os.path.join(folder, "temp")
    os.makedirs(temp, exist_ok=True)
    env["TEMP"] = env["TMP"] = env["TMPDIR"] = temp
    return env


def _bodies(items):
    return [Body(key=item["key"], kind=item["kind"], label=item["label"], parts=list(item["parts"]),
                 vertices=int(item["vertices"]), uv=bool(item["uv"]), reason=item["reason"],
                 settings=list(item["settings"]), now=dict(item["now"]), problems=list(item["problems"]))
            for item in items]


@dataclass
class ChildRun:
    """What `run_child` gave: the file's ``mtime`` and ``size`` as taken before it was read, what the survey found
    (``found``, as the caller's ``parse`` made it), or why it couldn't be read (``error``, and ``problem``: NO_FILE,
    NOT_BLEND or "", for callers that word those their own way). ``transient``: the other Blender took too long,
    couldn't start or stopped without an answer, which reading again may not."""
    mtime: float = 0.0
    size: int = 0
    found: object = None
    error: str = ""
    problem: str = ""
    transient: bool = False


def run_child(path, kind, parse):
    """Survey the .blend ``path`` in a Blender of its own that only opens it (filebodies_child.py, with its own user
    folders and temp folder): ``kind`` 'resize' runs `survey_here`, 'lineup' sourcebody.survey_here. ``parse`` makes
    what it found (as JSON) into what the caller keeps. Returns a ChildRun; never raises."""
    name = os.path.basename(path)
    mtime, size = found = stamp(path, fresh=True)
    if not path or found == MISSING:
        return ChildRun(error="The file '{:s}' doesn't exist".format(path), problem=NO_FILE)

    def failed(error, problem="", transient=False):
        return ChildRun(mtime, size, error=error, problem=problem, transient=transient)
    try:
        with open(path, "rb") as handle:
            start = handle.read(7)
    except OSError as error:
        return failed("Couldn't read '{:s}': {:s}".format(name, str(error)))
    if not start.startswith(BLEND_STARTS):
        # (Blender would stop at once, as it does when it crashes.)
        return failed("'{:s}' isn't a .blend file".format(name), NOT_BLEND)
    folder = tempfile.mkdtemp(prefix="magic_fit_survey_")
    try:
        out = os.path.join(folder, "survey.json")
        command = [bpy.app.binary_path, "--background", "--factory-startup", path, "--python", CHILD, "--", out,
                   path, kind]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            done = subprocess.run(command, env=_child_env(folder), stdin=subprocess.DEVNULL, capture_output=True,
                                  timeout=TIMEOUT, creationflags=flags)
        except subprocess.TimeoutExpired:
            return failed("Reading '{:s}' took longer than {:.0f} s".format(name, TIMEOUT), transient=True)
        except OSError as error:
            return failed("Couldn't start Blender to read '{:s}': {:s}".format(name, str(error)), transient=True)
        if not os.path.isfile(out):
            return failed("Blender stopped while reading '{:s}' (exit code {:d})".format(name, done.returncode),
                          transient=True)
        with open(out, encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("error"):
            return failed("Couldn't read '{:s}': {:s}".format(name, data["error"]),
                          NOT_BLEND if data.get("unopened") else "")
        return ChildRun(mtime, size, parse(data["found"]))
    except (OSError, ValueError, KeyError, TypeError) as error:
        return failed("Couldn't read '{:s}': {:s}".format(name, str(error) or type(error).__name__))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def survey_file(path):
    """What the .blend ``path`` offers (a Survey), read in a Blender of its own that only opens it (see the module's
    text); never raises: a file that can't be read comes back with its error."""
    run = run_child(path, "resize", _bodies)
    if run.error:
        return Survey(run.mtime, error=run.error, size=run.size)
    return Survey(run.mtime, run.found, size=run.size)


def to_text(survey):
    """``survey`` as text to keep in the preferences."""
    return json.dumps({"format": FORMAT, "mtime": survey.mtime, "size": survey.size, "error": survey.error,
                       "bodies": [body.__dict__ for body in survey.bodies]})


_PARSED = {}  # text -> Survey: the panel asks on every redraw
_PARSED_KEPT = 16


def from_text(text, path, fresh=False):
    """The Survey that `to_text` kept, or None when there's none for the file ``path`` as it is now (its `stamp`,
    ``fresh`` or not), or it was kept in another FORMAT."""
    if not text:
        return None
    if text not in _PARSED:
        try:
            data = json.loads(text)
            survey = (Survey(float(data["mtime"]), _bodies(data["bodies"]), data["error"], int(data["size"]))
                      if data.get("format") == FORMAT else None)
        except (ValueError, TypeError, KeyError, AttributeError):
            survey = None
        if len(_PARSED) >= _PARSED_KEPT:
            del _PARSED[next(iter(_PARSED))]
        _PARSED[text] = survey
    survey = _PARSED[text]
    if survey is None or (survey.mtime, survey.size) != stamp(path, fresh):
        return None
    return survey


# -----------------------------------------------------------------------------
# The list in the preferences

def settings():
    """The Resize Bodies of the add-on's preferences, or None when the add-on isn't enabled as such (in the tests)."""
    addon = bpy.context.preferences.addons.get(__package__)
    return getattr(getattr(addon, "preferences", None), "resize_bodies", None) if addon is not None else None


def mark_changed():
    """Mark the preferences changed, so Auto-Save Preferences keeps the list (see sourcebody.mark_changed)."""
    bpy.context.preferences.is_dirty = True


def _entry(path):
    """The listed entry of the file ``path``, or None."""
    bodies = settings()
    if bodies is None or not path:
        return None
    return next((entry for entry in bodies.entries if entry.path and _same(bpy.path.abspath(entry.path), path)), None)


def listed():
    """The listed files in the list's order, entries without a path left out: [(absolute path, Survey or None when
    not read at the file's current version)]."""
    bodies = settings()
    if bodies is None:
        return []
    out = []
    for entry in bodies.entries:
        if entry.path:
            path = bpy.path.abspath(entry.path)
            out.append((path, from_text(entry.read, path)))
    return out


def cached(path):
    """What the listed file ``path`` offers as kept (a Survey), or None when it isn't listed or not read at its
    current version. Never reads the file."""
    entry = _entry(path)
    return from_text(entry.read, path) if entry is not None else None


def read(path, again=False):
    """What the file ``path`` offers (a Survey): as kept for a listed file at its current version, else surveyed
    now (`survey_file`) and kept, or with ``again``, surveyed now in any case."""
    entry = _entry(path)
    survey = from_text(entry.read, path, fresh=True) if entry is not None and not again else None
    if survey is None:
        survey = survey_file(path)
        if entry is not None:
            entry.read = to_text(survey)
            mark_changed()
    return survey


# -----------------------------------------------------------------------------
# The To Body picked

@dataclass
class Picked:
    """The file body picked as the Auto Resize panel's To Body: the file's ``path`` (absolute), the body's ``key``,
    whether the file is ``listed`` in the preferences, what it offers (``survey``, None when not read at its current
    version) and the ``body`` (None when not read, or the file has it no more)."""
    path: str
    key: str
    listed: bool
    survey: Survey | None
    body: Body | None

    @property
    def name(self):
        """What to call the body."""
        if self.body is not None:
            return self.body.name(self.path)
        return "{:s}: {:s}".format(_stem(self.path), self.key or SHOWN_LABEL)

    @property
    def short_name(self):
        """What to call the body where there's little room (Body.short_name)."""
        if self.body is not None:
            return self.body.short_name(self.path)
        return self.key or "{:s} · {:s}".format(SHOWN_LABEL, _stem(self.path))

    @property
    def key_label(self):
        """What to name the shape keys of a resize to it after."""
        if self.body is not None:
            return self.body.key_label(self.path)
        return self.key or _stem(self.path)

    def problem(self):
        """Why it can't be resized to, or None (also while not read: Resize reads it again)."""
        file = os.path.basename(self.path)
        if not self.listed:
            return "'{:s}' isn't listed under Resize Bodies in Magic Fit's preferences".format(file)
        if stamp(self.path) == MISSING:
            return "The To Body's file '{:s}' doesn't exist".format(self.path)
        if self.survey is None:
            return None
        if self.survey.error:
            return self.survey.error
        if self.body is None:
            return "'{:s}' has no {:s} anymore: pick the To Body again".format(
                file, "shown body" if self.key == SHOWN else "mesh '{:s}'".format(self.key))
        if not self.body.safe:
            return self.body.reason
        return None


def picked(brush):
    """The file body picked as the To Body of ``brush`` (Scene.body_fit_brush), a Picked, or None when the To Body
    isn't one from a file."""
    if not brush.resize_to_file:
        return None
    path = bpy.path.abspath(brush.resize_to_file)
    survey = cached(path)
    body = survey.body(brush.resize_to_file_body) if survey is not None else None
    return Picked(path, brush.resize_to_file_body, _entry(path) is not None, survey, body)


# -----------------------------------------------------------------------------
# Loading

class FileBody:
    """A file's body appended for a resize (see `loaded`). ``obj`` is a temporary mesh of its meshes joined as Ctrl+J
    joins them into the first (standing where the first does, the others' vertices in its space), at the shape the
    file saved, without shape keys, with their UV maps (where each has one), vertex groups and armature: the To body.
    ``parts`` are the appended meshes, in the order they're joined; ``name`` what to call the body and ``key_label``
    what to name shape keys after. `shape` gives its shape at a size."""

    def __init__(self, path, body, parts, made):
        self.path, self.body, self.parts = path, body, parts
        self.name, self.key_label = body.name(path), body.key_label(path)
        self._groups = {}
        self._matrices = _into_first(parts)
        self.obj = _joined(self.name, parts, self._matrices, made)

    def shape(self, values=None):
        """Positions of the vertices of ``obj`` (in its object space, as resizing.rest_shape gives them) at the size
        ``values`` ({setting name: value}, see sizing.Setting), or with None, in the shape the file saved: each mesh
        worked out by its own drivers. Raises ResizeError when a driver can't be worked out."""
        shapes = []
        for part, matrix in zip(self.parts, self._matrices):
            keys = sizing.size_values(part, values) if values else {}
            co = resizing.rest_shape(part, keys, self._groups.setdefault(part.as_pointer(), {}))
            shapes.append(resizing._transform(co, matrix))
        return np.concatenate(shapes) if shapes else np.zeros((0, 3))

    def changed_keys(self, values):
        """The names of the shape keys of the meshes that change at the size ``values``."""
        return {name for part in self.parts for name in sizing.size_values(part, values)}


def _basis(obj):
    """Vertex positions of mesh ``obj`` (object space) in its basis."""
    mesh = obj.data
    keys = mesh.shape_keys
    source = keys.reference_key.data if keys is not None else mesh.vertices
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    source.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def _into_first(parts):
    """The matrices taking each of ``parts`` from its object space into the first's, as Ctrl+J does (the first's
    vertices left exactly as they are)."""
    if not parts:
        return []
    into = parts[0].matrix_world.inverted_safe()
    return [Matrix.Identity(4)] + [into @ part.matrix_world for part in parts[1:]]


def _joined(name, parts, matrices, made):
    """A new mesh object ``name`` (in no collection) joining the meshes ``parts`` in their basis as Ctrl+J joins them
    into the first: standing where the first does, each one's vertices taken into its space by ``matrices`` (see
    _into_first); their faces, their active UV maps as one (when each has one), their vertex groups by name, and an
    Armature modifier to the first armature bending them. Adds the pointers of the datablocks made to ``made``."""
    cos, vertex_index, totals, uvs, group_names = [], [], [], [], []
    first = 0
    with_uv = all(part.data.uv_layers.active is not None for part in parts)
    for part, matrix in zip(parts, matrices):
        mesh = part.data
        cos.append(resizing._transform(_basis(part), matrix))
        starts = np.empty(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_start", starts)
        sizes = np.empty(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", sizes)
        # The loops polygon after polygon, each polygon's in its order.
        order = (np.arange(int(sizes.sum()), dtype=np.int64) - np.repeat(np.cumsum(sizes) - sizes, sizes)
                 + np.repeat(starts, sizes))
        loops = np.empty(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("vertex_index", loops)
        vertex_index.append(loops[order] + first)
        totals.append(sizes)
        if with_uv:
            uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
            mesh.uv_layers.active.data.foreach_get("uv", uv)
            uvs.append(uv.reshape(-1, 2)[order])
        group_names += [group.name for group in part.vertex_groups if group.name not in group_names]
        first += len(mesh.vertices)
    co = np.concatenate(cos) if cos else np.zeros((0, 3))
    vertex_index = np.concatenate(vertex_index) if vertex_index else np.zeros(0, dtype=np.int64)
    totals = np.concatenate(totals) if totals else np.zeros(0, dtype=np.int64)
    mesh = bpy.data.meshes.new(name)
    made.append(mesh.as_pointer())
    mesh.vertices.add(len(co))
    mesh.vertices.foreach_set("co", co.astype(np.float32).ravel())
    mesh.loops.add(len(vertex_index))
    mesh.loops.foreach_set("vertex_index", vertex_index.astype(np.int32))
    mesh.polygons.add(len(totals))
    mesh.polygons.foreach_set("loop_start", (np.cumsum(totals) - totals).astype(np.int32))
    mesh.update(calc_edges=True)
    if with_uv and len(vertex_index):
        mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", np.concatenate(uvs).astype(np.float32).ravel())
    obj = bpy.data.objects.new(name, mesh)
    made.append(obj.as_pointer())
    if parts:
        obj.matrix_world = parts[0].matrix_world
    for group_name in group_names:
        obj.vertex_groups.new(name=group_name)
    if group_names:
        index = {group_name: k for k, group_name in enumerate(group_names)}
        joined = bmesh.new()
        try:
            joined.from_mesh(mesh)
            joined.verts.ensure_lookup_table()
            layer = joined.verts.layers.deform.verify()
            first = 0
            for part in parts:
                local = [index[group.name] for group in part.vertex_groups]
                for vertex in part.data.vertices:
                    target = joined.verts[first + vertex.index][layer]
                    for element in vertex.groups:
                        if element.group < len(local):
                            target[local[element.group]] = element.weight
                first += len(part.data.vertices)
            joined.to_mesh(mesh)
        finally:
            joined.free()
    armature = next((found for found in map(lineup.armature_of, parts) if found is not None), None)
    if armature is not None:
        obj.modifiers.new("Armature", 'ARMATURE').object = armature
    return obj


def _load_library(path):
    """bpy.data.libraries.load for appending (apart, so the tests can tell it isn't called)."""
    return bpy.data.libraries.load(path, link=False)


@contextmanager
def loaded(path, key):
    """The body ``key`` of the .blend ``path`` (a FileBody), appended for the time of the ``with`` block, hidden,
    and removed again after with everything else the file brought, also when the block raises. The file is read
    again first when it changed since (`read`). Raises ResizeError, without loading anything of the file, when it
    can't be read, lacks the body or the body can't be appended (see unsafe_reason)."""
    survey = read(path)
    if survey.error:
        raise ResizeError(survey.error)
    body = survey.body(key)
    file = os.path.basename(path)
    if body is None:
        raise ResizeError("'{:s}' has no {:s}".format(
            file, "shown body" if key == SHOWN else "whole-body mesh '{:s}'".format(key)))
    if not body.safe:
        raise ResizeError(body.reason)
    if stamp(path, fresh=True) != (survey.mtime, survey.size):
        raise ResizeError("'{:s}' changed while it was read: resize again".format(file))
    before = {item.as_pointer() for item in bpy.data.all_ids}
    brought = None  # pointers of what the load brought, the collection and the file's Library entry included
    made = []  # pointers of the joined mesh and its object
    try:
        collection = bpy.data.collections.new("Resize Body")
        bpy.context.scene.collection.children.link(collection)
        try:
            with _load_library(path) as (_source, target):
                target.objects = list(body.parts)
        except OSError:
            raise ResizeError("'{:s}' isn't a .blend file".format(file)) from None
        finally:
            # Taken as the load ends: a datablock made later, while the caller's block runs, is someone else's.
            brought = {item.as_pointer() for item in bpy.data.all_ids} - before
        parts = list(target.objects)
        missing = [name for name, obj in zip(body.parts, parts) if obj is None]
        if missing:
            raise ResizeError("'{:s}' has no '{:s}' anymore: pick the To Body again".format(file, missing[0]))
        for obj in parts:
            collection.objects.link(obj)
        for obj in parts:
            obj.hide_set(True)
        bpy.context.view_layer.update()  # their matrices, under their parents
        yield FileBody(path, body, parts, made)
    finally:
        if brought is None:
            brought = {item.as_pointer() for item in bpy.data.all_ids} - before
        gone = brought | set(made)
        # Looked up again: a Python reference kept across the block may point at a datablock removed since.
        added = [item for item in bpy.data.all_ids if item.as_pointer() in gone]
        if added:
            bpy.data.batch_remove(added)
