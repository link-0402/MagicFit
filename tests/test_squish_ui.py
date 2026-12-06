"""Interactive test for the Squish tool (Edit Mode), driven by simulated mouse and keyboard events.

Opens a Blender window for a few seconds. Run from the repository root:
    blender --factory-startup --enable-event-simulate --python tests/test_squish_ui.py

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
from magic_fit import operators  # noqa: E402

SHOTS = os.environ.get("MF_SCREENSHOTS")
FAILURES = []
RADIUS, GAP = 0.1, 0.002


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
    """A square of cloth on the front (-Y) of the body, a ball: positions and faces."""
    xs = np.linspace(-0.04, 0.04, 17)
    co = np.array([(x, -RADIUS, z) for x in xs for z in xs])
    co *= (RADIUS + GAP) / np.linalg.norm(co, axis=1)[:, None]
    index = np.arange(len(co)).reshape(len(xs), len(xs))
    quads = np.stack((index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]), axis=-1).reshape(-1, 4)
    return co, quads.tolist()


def positions(obj, key=None):
    """The positions the mesh holds (its Basis, with shape keys), or those of its shape key ``key``."""
    obj.update_from_editmode()
    data = obj.data.vertices if key is None else obj.data.shape_keys.key_blocks[key].data
    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    data.foreach_get("co", co)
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
    yield 0.5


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
    co, faces = patch()
    mesh = bpy.data.meshes.new("Cloth")
    mesh.from_pydata(co.tolist(), [], faces)
    obj = bpy.data.objects.new("Cloth", mesh)
    for each in (body, obj):
        bpy.context.scene.collection.objects.link(each)
        each.select_set(True)
    bpy.context.view_layer.objects.active = obj
    scene = bpy.context.scene
    scene.squish.body = body
    scene.tool_settings.use_proportional_edit = False
    with env.override():
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_mode(type='VERT')
        bpy.ops.wm.tool_set_by_id(name="magic_fit.squish_tool")
    # Seen from the front and the right, so a move along Y (into the body) shows.
    env.rv3d.view_perspective = 'ORTHO'
    env.rv3d.view_rotation = Vector((1.0, -1.0, 0.4)).to_track_quat('Z', 'Y')
    env.rv3d.view_location = (0.0, 0.0, 0.0)
    env.rv3d.view_distance = 0.45
    select_only(body, [])
    select_only(obj, range(len(co)))
    with env.override():
        bpy.ops.ed.undo_push(message="Test setup")
    yield 0.5

    tool = bpy.context.workspace.tools.from_space_view3d_mode('EDIT_MESH', create=False)
    check(tool is not None and tool.idname == "magic_fit.squish_tool", "Squish tool active in Edit Mode")
    with env.override():
        check(operators.check_squish_ready(bpy.context) is None, "the body and the clothing are edited together: ready")
    start, skin = positions(obj), positions(body)
    out = skin / np.linalg.norm(skin, axis=1)[:, None]
    front = skin[:, 1] < 0.0
    under = front & (np.abs(skin[:, [0, 2]]).max(axis=1) < 0.03)
    around = front & (np.abs(skin[:, [0, 2]]).max(axis=1) > 0.05) & (np.abs(skin[:, [0, 2]]).max(axis=1) < 0.08)
    back = skin[:, 1] > 0.05
    grabbed = start[len(start) // 2]

    def pressed_in(label, moved, where, went):
        # The skin under the clothing goes in with it along its normal (the ball's, about), not sideways.
        depth = np.einsum("ij,ij->i", moved[where], out[where])
        aside = np.linalg.norm(moved[where] - depth[:, None] * out[where], axis=1)
        check(np.abs(depth - out[where] @ went).max() < 1e-4 and aside.max() < 5e-4,
              "{:s}: the skin under it went in with it ({:.2f} mm off, {:.2f} mm sideways at most)".format(
                  label, np.abs(depth - out[where] @ went).max() * 1000, aside.max() * 1000))

    def squish_checks(label, cloth, body_co, along=None):
        went = (cloth - start).mean(axis=0)
        check(np.abs(cloth - start - went).max() < 1e-6 and went[1] > 0.003,
              "{:s}: the clothing moved as one, {:.1f} mm into the body".format(label, went[1] * 1000))
        if along is not None:
            check(abs(went[0]) < 1e-6 and abs(went[2]) < 1e-6 and abs(went[1] - along) < 0.002,
                  "{:s}: along Y only ({:.1f} of {:.0f} mm)".format(label, went[1] * 1000, along * 1000))
        moved = body_co - skin
        pressed_in(label, moved, under, went)
        bulge = np.einsum("ij,ij->i", moved, out)
        check(bulge[around].max() > 0.3 * went[1] * 0.5, "{:s}: the skin around it bulged out ({:.1f} mm)".format(
            label, bulge[around].max() * 1000))
        check(not moved[back].any(), "{:s}: the back of the body stayed put".format(label))

    # --- Press, the default: a drag down presses each part of the clothing in along the skin under it.
    check(scene.squish.mode == 'PRESS', "Press is the default mode ({})".format(scene.squish.mode))
    cloth_out = start / np.linalg.norm(start, axis=1)[:, None]
    middle = len(start) // 2
    a = env.to_window(grabbed)
    up = env.rv3d.view_rotation @ Vector((0.0, 1.0, 0.0))
    pixels = env.to_window(grabbed + 0.006 * np.array(up))[1] - a[1]
    yield from drag(env, a, (a[0], a[1] - pixels))
    env.screenshot("squish_00_press.png")
    went = positions(obj) - start
    inward = -np.einsum("ij,ij->i", went, cloth_out)
    aside = np.linalg.norm(went + inward[:, None] * cloth_out, axis=1)
    depth = inward[middle]
    check(depth > 0.002 and aside.max() < 0.3 * depth and inward.min() > 0.5 * depth,
          "Press, a drag down: every part of the clothing went in along the skin under it ({:.1f} mm in the middle, "
          "{:.1f} to {:.1f} mm, {:.2f} mm sideways at most)".format(depth * 1000, inward.min() * 1000,
                                                                   inward.max() * 1000, aside.max() * 1000))
    pressed = -np.einsum("ij,ij->i", positions(body) - skin, out)
    check(np.abs(pressed[under] - depth).max() < 2e-4,
          "Press: the skin under it went in as deep ({:.2f} mm off)".format(np.abs(pressed[under] - depth).max() * 1000))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.3
    obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
    scene = bpy.context.scene
    check(np.array_equal(positions(obj), start) and np.array_equal(positions(body), skin),
          "undo took the press back")
    # G, the mouse down, a click: a press too (X, Y and Z do nothing).
    key(env, 'G', a)
    yield 0.3
    key(env, 'Y', a)
    yield 0.1
    for i in range(1, 7):
        env.event('MOUSEMOVE', 'NOTHING', (a[0], a[1] - pixels * i // 6))
        yield 0.05
    key(env, 'LEFTMOUSE', (a[0], a[1] - pixels))
    yield 0.5
    went = positions(obj) - start
    inward = -np.einsum("ij,ij->i", went, cloth_out)
    aside = np.linalg.norm(went + inward[:, None] * cloth_out, axis=1)
    check(inward[middle] > 0.004 and inward.min() > 0.5 * inward[middle] and aside.max() < 0.3 * inward[middle],
          "Press with G: the clothing went in along the skin under it ({:.1f} mm in the middle)".format(
              inward[middle] * 1000))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.3
    obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
    scene = bpy.context.scene
    check(np.array_equal(positions(obj), start) and np.array_equal(positions(body), skin),
          "undo took the press with G back")
    # A run from a script that gives a move moves, whatever the mode.
    with env.override():
        bpy.ops.magic_fit.squish(value=(0.0, 0.006, 0.0))
    went = positions(obj) - start
    check(np.abs(went - np.array([0.0, 0.006, 0.0])).max() < 1e-6,
          "in Press mode, a run given a move moves the clothing one way")
    with env.override():
        bpy.ops.magic_fit.squish(value=(0.0, -0.006, 0.0))
        bpy.ops.ed.undo_push(message="Moved there and back")
        bpy.ops.ed.undo()
    yield 0.3
    obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
    scene = bpy.context.scene
    # By a depth (as the redo panel does), then out again by as much in a run of its own.
    with env.override():
        bpy.ops.magic_fit.squish(depth=0.004)
    inward = -np.einsum("ij,ij->i", positions(obj) - start, cloth_out)
    check(abs(inward[middle] - 0.004) < 1e-4, "Press by a depth of 4 mm ({:.2f} mm in the middle)".format(
        inward[middle] * 1000))
    with env.override():
        bpy.ops.magic_fit.squish(depth=-0.004)
    off = max(np.abs(positions(obj) - start).max(), np.abs(positions(body) - skin).max())
    check(off < 1e-6, "pressed in, then out by as much: the start again ({:.4f} mm off)".format(off * 1000))
    # Runs from a script leave no undo step of their own.
    with env.override():
        bpy.ops.ed.undo_push(message="Pressed there and back")
        bpy.ops.ed.undo()
    yield 0.3
    obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
    scene = bpy.context.scene
    check(np.array_equal(positions(obj), start) and np.array_equal(positions(body), skin),
          "undo took both runs back")
    # The rest moves the clothing one way.
    scene.squish.mode = 'MOVE'
    with env.override():
        bpy.ops.ed.undo_push(message="Move mode")

    # --- A drag moves the clothing with the mouse, and the body squishes.
    a = env.to_window(grabbed)
    b = env.to_window(grabbed + np.array([0.0, 0.012, 0.0]))
    yield from drag(env, a, b)
    env.screenshot("squish_01_drag.png")
    squish_checks("drag", positions(obj), positions(body))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.3
    obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
    scene = bpy.context.scene
    check(np.array_equal(positions(obj), start) and np.array_equal(positions(body), skin) and
          scene.squish.mode == 'MOVE', "undo restored the clothing and the body, and Move mode stays")

    # --- G, along Y, confirmed with a click.
    key(env, 'G', a)
    yield 0.3
    key(env, 'Y', a)
    yield 0.1
    for i in range(1, 7):
        env.event('MOUSEMOVE', 'NOTHING', (a[0] + (b[0] - a[0]) * i // 6, a[1] + (b[1] - a[1]) * i // 6))
        yield 0.05
    env.screenshot("squish_02_grab.png")
    key(env, 'LEFTMOUSE', b)
    yield 0.5
    squish_checks("G, Y", positions(obj), positions(body), along=0.012)
    # Moved back by as much in a move of its own (worked out on where the confirmed move started).
    went = (positions(obj) - start).mean(axis=0)
    with env.override():
        bpy.ops.magic_fit.squish(value=tuple(-went))
    off = max(np.abs(positions(obj) - start).max(), np.abs(positions(body) - skin).max())
    check(off < 1e-6, "G, Y, then moved back by as much: the start again ({:.4f} mm off)".format(off * 1000))
    # Undone to before G (the move back may be an undo step of its own).
    for _ in range(2):
        with env.override():
            bpy.ops.ed.undo()
        yield 0.3
        obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
        if np.array_equal(positions(obj), start) and np.array_equal(positions(body), skin):
            break
    scene = bpy.context.scene

    # --- Esc puts everything back.
    key(env, 'G', a)
    yield 0.3
    env.event('MOUSEMOVE', 'NOTHING', (a[0] + 40, a[1] + 10))
    yield 0.1
    env.event('MOUSEMOVE', 'NOTHING', b)
    yield 0.1
    check(not np.array_equal(positions(body), skin), "a squish in progress shows on the body")
    key(env, 'ESC', b)
    yield 0.3
    check(np.array_equal(positions(obj), start) and np.array_equal(positions(body), skin),
          "Esc put the clothing and the body back")

    # --- Run with a value (as the redo panel does), then moved back by as much: the squish is gone.
    with env.override():
        bpy.ops.magic_fit.squish(value=(0.0, 0.006, 0.0))
    squish_checks("by value", positions(obj), positions(body), along=0.006)
    bulge = np.einsum("ij,ij->i", positions(body) - skin, out)[around].max()
    squished = (np.linalg.norm(positions(body) - skin, axis=1) > 0.0005).sum()
    with env.override():
        bpy.ops.magic_fit.squish(value=(0.0, -0.006, 0.0))
    # A move of its own is worked out on where the meshes were before the move that left them there, so it is the
    # exact opposite, as moving back within one move is.
    left = np.linalg.norm(positions(body) - skin, axis=1)
    check(np.abs(positions(obj) - start).max() < 1e-6 and left.max() < 1e-6,
          "moving the clothing back in a move of its own gives the start again ({:.4f} mm off at most; {} vertices "
          "were squished, the bulge {:.1f} mm)".format(left.max() * 1000, squished, bulge * 1000))
    with env.override():
        bpy.ops.ed.undo_push(message="There and back")
        bpy.ops.ed.undo()
    yield 0.3
    obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
    scene = bpy.context.scene
    check(np.array_equal(positions(body), skin), "undo restored the body exactly")
    # A run from a script that gives a depth presses, whatever the mode.
    with env.override():
        bpy.ops.magic_fit.squish(depth=0.004)
    inward = -np.einsum("ij,ij->i", positions(obj) - start, cloth_out)
    check(scene.squish.mode == 'MOVE' and abs(inward[middle] - 0.004) < 1e-4,
          "in Move mode, a run given a depth presses ({:.2f} mm in the middle)".format(inward[middle] * 1000))
    with env.override():
        bpy.ops.magic_fit.squish(depth=-0.004)
        bpy.ops.ed.undo_push(message="Pressed there and back")
        bpy.ops.ed.undo()
    yield 0.3
    obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
    scene = bpy.context.scene
    check(np.array_equal(positions(obj), start) and np.array_equal(positions(body), skin),
          "undo restored the clothing and the body exactly")

    # --- Only skin selected: nothing moves, the skin moves only with the clothing.
    select_only(obj, [])
    select_only(body, np.flatnonzero(under))
    with env.override():
        result = bpy.ops.magic_fit.squish(value=(0.0, 0.006, 0.0))
    check(result == {'CANCELLED'} and np.array_equal(positions(body), skin) and np.array_equal(positions(obj), start),
          "only skin selected: nothing moves ({})".format(result))
    select_only(body, [])
    select_only(obj, range(len(co)))

    # --- Skin selected along with the clothing changes nothing: the drag is worked out where the clothing is (in a
    # perspective view, how far a drag goes depends on how deep that is).
    env.rv3d.view_perspective = 'PERSP'
    yield 0.1
    a, b = env.to_window(grabbed), env.to_window(grabbed + np.array([0.0, 0.012, 0.0]))
    dragged = []
    for skin_selected in ([], np.flatnonzero(back)):
        select_only(body, skin_selected)
        yield from drag(env, a, b)
        dragged.append((positions(obj), positions(body)))
        with env.override():
            bpy.ops.ed.undo()
        yield 0.3
        obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
        scene = bpy.context.scene
        select_only(body, [])
        select_only(obj, range(len(co)))
    off = max(np.abs(dragged[1][k] - dragged[0][k]).max() for k in range(2))
    check(np.abs(dragged[0][0] - start).max() > 0.003 and off < 1e-6,
          "skin selected along with the clothing: the drag goes as far as with the clothing alone ({:.4f} mm off)".format(
              off * 1000))
    env.rv3d.view_perspective = 'ORTHO'
    yield 0.1
    check(np.array_equal(positions(obj), start) and np.array_equal(positions(body), skin),
          "undo restored the clothing and the body")

    # --- Skin that is hidden stays where it is.
    bm = bmesh.from_edit_mesh(body.data)
    for vert in bm.verts:
        vert.hide = vert.co.x > 0.01 and vert.co.y < 0.0
    bmesh.update_edit_mesh(body.data)
    hidden = (skin[:, 0] > 0.01) & (skin[:, 1] < 0.0)
    with env.override():
        bpy.ops.magic_fit.squish(value=(0.0, 0.006, 0.0))
    moved = positions(body) - skin
    check(not moved[hidden].any(), "hidden skin stays where it is ({:.2f} mm)".format(
        np.abs(moved[hidden]).max() * 1000))
    pressed_in("hidden skin beside it", moved, under & (skin[:, 0] < -0.02), np.array([0.0, 0.006, 0.0]))
    with env.override():
        bpy.ops.mesh.reveal(select=False)
        bpy.ops.magic_fit.squish(value=(0.0, -0.006, 0.0))

    # --- The squish goes into the shape key that is edited, not into Basis.
    with env.override():
        bpy.ops.object.mode_set(mode='OBJECT')
    obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
    body.data.vertices.foreach_set("co", skin.astype(np.float32).ravel())
    obj.data.vertices.foreach_set("co", start.astype(np.float32).ravel())
    body.shape_key_add(name="Basis", from_mix=False)
    body.shape_key_add(name="Tight", from_mix=False).value = 1.0
    body.active_shape_key_index = 1
    with env.override():
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.magic_fit.squish(value=(0.0, 0.006, 0.0))
    basis, tight = positions(body, "Basis"), positions(body, "Tight")
    check(np.array_equal(basis, skin.astype(np.float32).astype(np.float64)),
          "with a shape key active on the body, Basis stays as it is")
    pressed_in("the active shape key", tight - basis, under, np.array([0.0, 0.006, 0.0]))
    with env.override():
        bpy.ops.magic_fit.squish(value=(0.0, -0.006, 0.0))
    basis, tight = positions(body, "Basis"), positions(body, "Tight")
    check(np.abs(tight - basis).max() < 1e-6,
          "the active shape key, moved back in a move of its own: the start again ({:.4f} mm off)".format(
              np.abs(tight - basis).max() * 1000))

    # --- What the tool needs.
    scene = bpy.context.scene
    scene.squish.body = None
    with env.override():
        problem = operators.check_squish_ready(bpy.context)
    check(problem == "Pick the body to squish", "no body: the tool says what it needs ({!r})".format(problem))
    before = positions(obj)
    yield from drag(env, env.to_window(before[len(before) // 2]),
                    env.to_window(before[len(before) // 2] + np.array([0.0, 0.01, 0.0])))
    check(np.array_equal(positions(obj), before), "no body: a drag moves nothing")
    obj, body = bpy.data.objects["Cloth"], bpy.data.objects["Body"]
    scene.squish.body = body
    with env.override():
        bpy.ops.object.mode_set(mode='OBJECT')
    body.select_set(False)
    with env.override():
        bpy.ops.object.mode_set(mode='EDIT')
        problem = operators.check_squish_ready(bpy.context)
    check(problem == "Edit the body together with the clothing",
          "the body isn't edited: the tool says so ({!r})".format(problem))
    with env.override():
        bpy.ops.wm.tool_set_by_id(name="builtin.select_box")
        bpy.ops.magic_fit.use_tool(tool='SQUISH')
        problem = operators.check_squish_ready(bpy.context)
    tool = bpy.context.workspace.tools.from_space_view3d_mode('EDIT_MESH', create=False)
    check(body.mode == 'EDIT' and obj.mode == 'EDIT' and problem is None and tool.idname == "magic_fit.squish_tool",
          "the panel's Squish button edits the body along with the clothing and picks the tool")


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
