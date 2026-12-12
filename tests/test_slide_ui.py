"""Interactive test for the Fit Slide tool (Edit Mode), driven by simulated mouse and keyboard events.

Opens a Blender window for a few seconds. Run from the repository root:
    blender --factory-startup --enable-event-simulate --python tests/test_slide_ui.py

Screenshots are written to the directory in the MF_SCREENSHOTS environment variable (if set).
"""

import os
import sys
import traceback

import bmesh
import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = os.path.join(ROOT, "deps")
if os.path.isdir(DEPS):
    sys.path.insert(0, DEPS)
sys.path.insert(0, ROOT)

import magic_fit  # noqa: E402
from magic_fit import fitting, operators  # noqa: E402

SHOTS = os.environ.get("MF_SCREENSHOTS")
FAILURES = []
RADIUS = 0.1
INNER, THICK = 0.002, 0.002


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


class Env:
    def __init__(self):
        self.window = bpy.context.window_manager.windows[0]
        self.area = next(a for a in self.window.screen.areas if a.type == 'VIEW_3D')
        self.region = next(r for r in self.area.regions if r.type == 'WINDOW')
        self.rv3d = self.area.spaces.active.region_3d

    def override(self):
        return bpy.context.temp_override(window=self.window, area=self.area, region=self.region)

    def to_window(self, point):
        co = view3d_utils.location_3d_to_region_2d(self.region, self.rv3d, Vector(point))
        return int(round(co.x + self.region.x)), int(round(co.y + self.region.y))

    def event(self, type, value, xy, **kwargs):
        self.window.event_simulate(type=type, value=value, x=xy[0], y=xy[1], **kwargs)

    def screenshot(self, name):
        if SHOTS:
            with bpy.context.temp_override(window=self.window, area=self.area):
                bpy.ops.screen.screenshot_area(filepath=os.path.join(SHOTS, name))


def patch():
    """A two-layer square of cloth on the front (-Y) of the body, a ball: positions, faces, each vertex's twin
    on the other layer, and its place in the square (x, z)."""
    xs = np.linspace(-0.04, 0.04, 17)
    place = np.array([(x, z) for x in xs for z in xs])
    out = np.stack((place[:, 0], np.full(len(place), -RADIUS), place[:, 1]), axis=1)
    out /= np.linalg.norm(out, axis=1)[:, None]
    count = len(place)
    index = np.arange(count).reshape(len(xs), len(xs))
    quads = np.stack((index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]), axis=-1).reshape(-1, 4)
    rim = np.concatenate((index[0], index[1:, -1], index[-1, -2::-1], index[-2:0:-1, 0]))
    sides = np.stack((rim, np.roll(rim, -1), np.roll(rim, -1) + count, rim + count), axis=1)
    co = np.concatenate((out * (RADIUS + INNER), out * (RADIUS + INNER + THICK)))
    # The outer layer faces the other way, its quads split along the same diagonal as the inner one's: like
    # the two layers of a triangle mesh, their vertices are equally far from the selection along the mesh.
    faces = np.concatenate((quads, quads[:, [0, 3, 2, 1]] + count, sides))
    return co, faces.tolist(), np.arange(count), np.concatenate((place, place))


def positions(obj):
    obj.update_from_editmode()
    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def select_only(obj, indices):
    bm = bmesh.from_edit_mesh(obj.data)
    for vert in bm.verts:
        vert.select = False
    for edge in bm.edges:
        edge.select = False
    for face in bm.faces:
        face.select = False
    bm.verts.ensure_lookup_table()
    for i in indices:
        bm.verts[i].select = True
    bm.select_flush_mode()
    bmesh.update_edit_mesh(obj.data)


def drag(env, start, end, steps=12):
    env.event('MOUSEMOVE', 'NOTHING', start)
    yield 0.05
    env.event('LEFTMOUSE', 'PRESS', start)
    yield 0.05
    for i in range(1, steps + 1):
        env.event('MOUSEMOVE', 'NOTHING', (start[0] + (end[0] - start[0]) * i // steps,
                                           start[1] + (end[1] - start[1]) * i // steps))
        yield 0.05
    env.event('LEFTMOUSE', 'RELEASE', end)
    yield 0.3


def key(env, type, xy, **kwargs):
    env.event(type, 'PRESS', xy, **kwargs)
    env.event(type, 'RELEASE', xy, **kwargs)


def steps():
    env = Env()
    bpy.context.preferences.view.smooth_view = 0
    middle = (env.region.x + env.region.width // 2, env.region.y + env.region.height // 2)
    env.event('MOUSEMOVE', 'NOTHING', middle)
    env.event('ESC', 'PRESS', middle)  # close the splash screen
    env.event('ESC', 'RELEASE', middle)
    yield 0.3

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    ball = bmesh.new()
    bmesh.ops.create_uvsphere(ball, u_segments=96, v_segments=48, radius=RADIUS)
    body_mesh = bpy.data.meshes.new("Body")
    ball.to_mesh(body_mesh)
    ball.free()
    body = bpy.data.objects.new("Body", body_mesh)
    co, faces, inner, place = patch()
    mesh = bpy.data.meshes.new("Cloth")
    mesh.from_pydata(co.tolist(), [], faces)
    obj = bpy.data.objects.new("Cloth", mesh)
    for each in (body, obj):
        bpy.context.scene.collection.objects.link(each)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    scene = bpy.context.scene
    scene.magic_fit.target = body
    tool_settings = scene.tool_settings
    tool_settings.use_proportional_edit = True
    tool_settings.proportional_edit_falloff = 'SMOOTH'
    tool_settings.proportional_size = 0.025
    with env.override():
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_mode(type='VERT')
        bpy.ops.view3d.view_axis(type='FRONT')
        bpy.ops.wm.tool_set_by_id(name="magic_fit.fit_slide_tool")
    env.rv3d.view_location = (0.0, 0.0, 0.0)
    env.rv3d.view_distance = 0.4
    # The middle of the cloth, both layers: what is grabbed.
    grabbed = np.flatnonzero(np.abs(place).max(axis=1) < 0.011)
    far = np.flatnonzero(np.abs(place).max(axis=1) > 0.039)
    select_only(obj, grabbed)
    with env.override():
        bpy.ops.ed.undo_push(message="Test setup")
    yield 0.5

    tool = bpy.context.workspace.tools.from_space_view3d_mode('EDIT_MESH', create=False)
    check(tool is not None and tool.idname == "magic_fit.fit_slide_tool", "Fit Slide tool active in Edit Mode")
    start = positions(obj)
    surface = fitting.BodySurface.from_object(body, bpy.context.evaluated_depsgraph_get())
    depth = surface.nearest(start).distance
    gap = np.linalg.norm(start[inner] - start[inner + len(inner)], axis=1)
    body_start = np.array([v.co[:] for v in body.data.vertices])

    def kept(after):
        """How much closer to the body and farther from it the vertices went at most (a closer one is negative),
        and how far the layers are off their gap."""
        change = surface.nearest(after).distance - depth
        return (change.min(), change.max(),
                np.abs(np.linalg.norm(after[inner] - after[inner + len(inner)], axis=1) / gap - 1.0).max())

    # --- A drag slides the selection along the body, the cloth around it following: 1 cm on screen.
    middle = start[grabbed].mean(axis=0)
    a = env.to_window(middle)
    b = env.to_window(middle + np.array([0.01, 0.0, 0.0]))
    yield from drag(env, a, b)
    env.screenshot("slide_01_drag.png")
    after = positions(obj)
    went = after[grabbed].mean(axis=0) - middle
    check(abs(went[0] - 0.01) < 0.002 and abs(went[2]) < 0.001,
          "the drag took the selection where the mouse went on screen ({:.1f} of 10 mm sideways)".format(went[0] * 1000))
    closer, farther, layers = kept(after)
    check(closer > -0.00005 and farther < 0.0001,
          "every vertex kept about its distance from the body ({:.3f} mm closer, {:.3f} mm farther at most)".format(
              -closer * 1000, farther * 1000))
    check(layers < 0.15, "the two layers kept their gap (within {:.0f}%)".format(layers * 100))
    moved = np.linalg.norm(after - start, axis=1) > 0.0
    check(not moved[far].any() and moved.sum() > len(grabbed),
          "proportional editing took the cloth around it along ({} vertices), the rim beyond its size stayed put".format(
              int(moved.sum())))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.3
    obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
    scene = bpy.context.scene
    tool_settings = scene.tool_settings
    check(np.array_equal(positions(obj), start), "undo restored every vertex")

    # --- G, a larger proportional size (wheel) before and during the slide, confirmed with a click.
    key(env, 'G', a)
    yield 0.1
    env.event('WHEELDOWNMOUSE', 'PRESS', a)
    yield 0.05
    end = (b[0], a[1] + (b[0] - a[0]) // 2)
    for i in range(1, 7):
        env.event('MOUSEMOVE', 'NOTHING', (a[0] + (end[0] - a[0]) * i // 6, a[1] + (end[1] - a[1]) * i // 6))
        yield 0.05
    env.event('WHEELDOWNMOUSE', 'PRESS', end)
    yield 0.2
    env.screenshot("slide_02_grab.png")
    key(env, 'LEFTMOUSE', end)
    yield 0.3
    after = positions(obj)
    went = after[grabbed].mean(axis=0) - middle
    check(went[0] > 0.007 and went[2] > 0.003, "G slid it with the mouse ({:.1f} mm sideways, {:.1f} mm up)".format(
        went[0] * 1000, went[2] * 1000))
    check(abs(tool_settings.proportional_size - 0.025 * 1.1 * 1.1) < 1e-6,
          "the wheel grew the proportional size, also mid slide ({:.4f} m)".format(tool_settings.proportional_size))
    closer, farther, layers = kept(after)
    check(closer > -0.00005 and farther < 0.0001 and layers < 0.15,
          "distances and layers kept again ({:.3f} mm closer, {:.3f} mm farther at most, within {:.0f}%)".format(
              -closer * 1000, farther * 1000, layers * 100))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.3
    obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
    scene = bpy.context.scene
    scene.tool_settings.proportional_size = 0.025

    # --- The whole piece, 4 cm: it goes around the body and stays what it is.
    select_only(obj, range(len(start)))
    with env.override():
        bpy.ops.ed.undo_push(message="Select all")
    yield 0.3
    b = env.to_window(middle + np.array([0.04, 0.0, 0.0]))
    yield from drag(env, a, b)
    env.screenshot("slide_03_whole.png")
    after = positions(obj)
    went = after.mean(axis=0) - start.mean(axis=0)
    check(abs(went[0] - 0.04) < 0.006 and abs(went[2]) < 0.002,
          "the whole piece went where the mouse did ({:.1f} of 40 mm sideways)".format(went[0] * 1000))
    check(went[1] > 0.004, "around the body, not straight through it ({:.1f} mm back)".format(went[1] * 1000))
    closer, farther, layers = kept(after)
    check(closer > -0.00005 and farther < 0.0001 and layers < 0.1,
          "with its distances and its layers ({:.3f} mm closer, {:.3f} mm farther at most, within {:.0f}%)".format(
              -closer * 1000, farther * 1000, layers * 100))
    edges = np.array([e.vertices[:] for e in obj.data.edges])
    ratio = (np.linalg.norm(after[edges[:, 0]] - after[edges[:, 1]], axis=1) /
             np.linalg.norm(start[edges[:, 0]] - start[edges[:, 1]], axis=1))
    check(ratio.min() > 0.9 and ratio.max() < 1.1, "and its edge lengths ({:.2f} to {:.2f})".format(ratio.min(), ratio.max()))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.3
    obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
    scene = bpy.context.scene
    check(np.array_equal(positions(obj), start), "undo restored every vertex again")

    # --- An axis picked after dragging off it: the slide starts over along the axis, nothing of the drag stays.
    key(env, 'G', a)
    yield 0.1
    for i in range(1, 5):
        env.event('MOUSEMOVE', 'NOTHING', (a[0] + 20 * i, a[1] + 40 * i))
        yield 0.05
    slanted = positions(obj).mean(axis=0) - start.mean(axis=0)
    key(env, 'X', (a[0] + 80, a[1] + 160))
    yield 0.2
    went = positions(obj).mean(axis=0) - start.mean(axis=0)
    check(slanted[2] > 0.005 and went[0] > 0.003 and abs(went[2]) < 0.0003,
          "X after a slanted drag ({:.1f} mm up): along X only ({:.1f} mm, {:.2f} mm up)".format(
              slanted[2] * 1000, went[0] * 1000, went[2] * 1000))
    key(env, 'ESC', (a[0] + 80, a[1] + 160))
    yield 0.3
    check(np.array_equal(positions(obj), start), "Esc put every vertex back after it")

    # --- Esc puts everything back.
    key(env, 'G', a)
    yield 0.1
    env.event('MOUSEMOVE', 'NOTHING', (a[0] + 60, a[1]))
    yield 0.1
    env.event('MOUSEMOVE', 'NOTHING', (a[0] + 120, a[1] + 20))
    yield 0.1
    check(not np.array_equal(positions(obj), start), "a slide in progress shows")
    key(env, 'ESC', (a[0] + 120, a[1] + 20))
    yield 0.3
    check(np.array_equal(positions(obj), start), "Esc put every vertex back")

    # --- Without a body there is nothing to slide along.
    scene.magic_fit.target = None
    with env.override():
        problem = operators.check_slide_ready(bpy.context)
    check(problem == "Pick the body mesh to slide along", "no body: the tool says what it needs ({!r})".format(problem))
    yield from drag(env, a, b)
    check(np.array_equal(positions(obj), start), "no body: a drag moves nothing")
    scene.magic_fit.target = body
    check(np.array_equal(np.array([v.co[:] for v in body.data.vertices]), body_start), "the body never moved")


def run():
    magic_fit.register()
    gen = steps()

    def tick():
        try:
            return next(gen)
        except StopIteration:
            pass
        except Exception:
            traceback.print_exc()
            FAILURES.append("exception")
        print("RESULT:", "FAILED" if FAILURES else "OK", len(FAILURES), "failure(s)")
        sys.stdout.flush()
        os._exit(1 if FAILURES else 0)

    bpy.app.timers.register(tick, first_interval=1.5, persistent=True)


run()
