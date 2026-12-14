"""Interactive test for Resize (the Resize section of the Body Fit panel), driven from the sidebar.

Opens a Blender window for a few seconds. Run from the repository root:
    blender --factory-startup --enable-event-simulate --python tests/test_resize_ui.py

Screenshots are written to the directory in the MF_SCREENSHOTS environment variable (if set).
"""

import json
import os
import sys
import tempfile
import traceback

import bmesh
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import filebody  # noqa: E402
import resize  # noqa: E402
import magic_fit  # noqa: E402
from magic_fit import filebodies, operators, resizing, sizing, tool  # noqa: E402

SHOTS = os.environ.get("MF_SCREENSHOTS")
FAILURES = []


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


class Recorder:
    """Stands in for a UILayout: keeps what is drawn on it, as (call, text, args). ``panel`` returns a header and a
    body, as UILayout.panel does."""

    def __init__(self, drawn):
        object.__setattr__(self, "drawn", drawn)

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.drawn.append((name, kwargs.get("text"), args))
            return (Recorder(self.drawn), Recorder(self.drawn)) if name == "panel" else Recorder(self.drawn)
        return call


class Env:
    def __init__(self):
        self.window = bpy.context.window_manager.windows[0]
        self.area = next(a for a in self.window.screen.areas if a.type == 'VIEW_3D')
        self.region = next(r for r in self.area.regions if r.type == 'WINDOW')

    def override(self, region=None):
        return bpy.context.temp_override(window=self.window, area=self.area, region=region or self.region)

    def screenshot(self, name):
        if not SHOTS:
            return
        with bpy.context.temp_override(window=self.window, area=self.area):
            bpy.ops.screen.screenshot(filepath=os.path.join(SHOTS, name))


def keys_of(obj):
    keys = obj.data.shape_keys
    return [] if keys is None else [block.name for block in keys.key_blocks]


def steps():
    env = Env()
    bpy.context.preferences.view.smooth_view = 0
    middle = (env.region.x + env.region.width // 2, env.region.y + env.region.height // 2)
    env.window.event_simulate(type='MOUSEMOVE', value='NOTHING', x=middle[0], y=middle[1])
    env.window.event_simulate(type='ESC', value='PRESS', x=middle[0], y=middle[1])  # close the splash screen
    env.window.event_simulate(type='ESC', value='RELEASE', x=middle[0], y=middle[1])
    yield 0.3

    body, garments = resize.build()
    settings = bpy.context.scene.body_fit_brush
    settings.resize_from_object = body
    settings.resize_use_keys = True
    settings.resize_to_key = "Small"
    with env.override():
        bpy.ops.view3d.view_axis(type='FRONT')
        bpy.ops.view3d.view_selected()
        bpy.ops.ed.undo_push(message="Start")
    space = env.area.spaces.active
    space.show_region_ui = True
    yield 0.3
    sidebar = next(r for r in env.area.regions if r.type == 'UI')
    try:
        sidebar.active_panel_category = "Magic Fit"
    except AttributeError:
        pass
    bpy.context.workspace.magic_fit_tab = 'RESIZE'
    for area in env.window.screen.areas:
        area.tag_redraw()
    yield 0.5
    panel = getattr(bpy.types, "VIEW3D_PT_resize_sidebar", None)
    with bpy.context.temp_override(window=env.window, area=env.area, region=sidebar):
        shown = panel is not None and panel.poll(bpy.context)
    check(shown, "panel: Auto Resize is on its own tab")
    check(operators.check_resize_ready(bpy.context) is None, "panel: ready with a From body, a To key and meshes selected")
    env.screenshot("resize_01_panel.png")

    # --- Object Mode: the button in the sidebar.
    before = resize.positions(garments["Suit"])
    with env.override(sidebar):
        check(bpy.ops.magic_fit.resize.poll(), "button: ready in Object Mode")
        result = bpy.ops.magic_fit.resize('EXEC_DEFAULT', True)
    yield 0.5
    suit = bpy.data.objects["Suit"]
    check(result == {'FINISHED'} and keys_of(suit) == ["Basis", "Small"], "button: added the key")
    moved = np.linalg.norm(resize.positions(suit, "Small") - before, axis=1)
    check(moved.max() > 0.03, "button: the suit shrank with the breasts ({:.0f} mm)".format(moved.max() * 1000))
    env.screenshot("resize_02_resized.png")

    with env.override():
        bpy.ops.ed.undo()
    yield 0.4
    check(keys_of(bpy.data.objects["Suit"]) == [] and keys_of(bpy.data.objects["Bridge"]) == [],
          "undo: the keys are gone")
    with env.override():
        bpy.ops.ed.redo()
    yield 0.4
    check(keys_of(bpy.data.objects["Suit"]) == ["Basis", "Small"], "redo: the key is back")

    # --- Edit Mode: resize the mesh being edited. It leaves Edit Mode, so that undo can take the key off again.
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj.name == "Bridge")
    bpy.context.view_layer.objects.active = bpy.data.objects["Bridge"]
    with env.override():
        bpy.ops.object.mode_set('EXEC_DEFAULT', True, mode='EDIT')
    yield 0.3
    # Undo reloads the scene: look its settings up again.
    bpy.context.scene.body_fit_brush.resize_key_name = "Rue"
    with env.override(sidebar):
        result = bpy.ops.magic_fit.resize('EXEC_DEFAULT', True)
    yield 0.5
    bridge = bpy.data.objects["Bridge"]
    check(result == {'FINISHED'} and bpy.context.mode == 'OBJECT', "edit mode: resized, and left Edit Mode ({})".format(
        bpy.context.mode))
    blocks = bridge.data.shape_keys.key_blocks
    check(keys_of(bridge) == ["Basis", "Small", "Rue"] and bridge.active_shape_key.name == "Rue"
          and blocks["Small"].value == 0.0, "edit mode: the new key is active, so Body Fit works on it")
    env.screenshot("resize_03_edit_mode.png")

    def bridge_keys():
        blocks = bpy.data.objects["Bridge"].data.shape_keys.key_blocks
        return [(block.name, round(block.value, 4)) for block in blocks]

    # Undo takes the key off again and shows the one before. (An undo step made in Edit Mode holds the edited
    # meshes alone, not which keys there are nor their values: resized and back in Edit Mode, the key stayed.)
    with env.override():
        bpy.ops.ed.undo()
    yield 0.5
    check(bridge_keys() == [("Basis", 1.0), ("Small", 1.0)] and bpy.context.mode == 'OBJECT',
          "edit mode: one undo takes the new key off and shows the one before ({}, {})".format(
              bridge_keys(), bpy.context.mode))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.5
    check(bridge_keys() == [("Basis", 1.0), ("Small", 1.0)] and bpy.context.mode == 'EDIT_MESH',
          "edit mode: another goes back into Edit Mode ({}, {})".format(bridge_keys(), bpy.context.mode))
    for _ in range(2):
        with env.override():
            bpy.ops.ed.redo()
        yield 0.5
    check(bridge_keys() == [("Basis", 1.0), ("Small", 0.0), ("Rue", 1.0)]
          and bpy.data.objects["Bridge"].active_shape_key.name == "Rue" and bpy.context.mode == 'OBJECT',
          "edit mode: redo brings the key back ({}, {})".format(bridge_keys(), bpy.context.mode))

    # Remove Keys from Edit Mode leaves it too: one undo brings the keys back as they were, shown and Resize's.
    def bridge_state():
        bridge = bpy.data.objects["Bridge"]
        if bridge.mode == 'EDIT':
            bridge.update_from_editmode()
        return bridge_keys(), sorted(resizing.resized_keys(bridge))

    with env.override():
        bpy.ops.object.mode_set('EXEC_DEFAULT', True, mode='EDIT')
    yield 0.3
    had = bridge_state()
    with env.override(sidebar):
        result = bpy.ops.magic_fit.remove_resized_keys('EXEC_DEFAULT', True)
    yield 0.5
    check(result == {'FINISHED'} and bridge_state() == ([("Basis", 1.0)], []) and bpy.context.mode == 'OBJECT',
          "remove keys: gone, and left Edit Mode ({}, {})".format(bridge_state(), bpy.context.mode))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.5
    check(bridge_state() == had and had[1] == ["Rue", "Small"] and bpy.context.mode == 'OBJECT',
          "remove keys: one undo brings them back as they were ({} vs {}, {})".format(
              bridge_state(), had, bpy.context.mode))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.5
    check(bridge_state() == had and bpy.context.mode == 'EDIT_MESH',
          "remove keys: another goes back into Edit Mode ({}, {})".format(bridge_state(), bpy.context.mode))
    with env.override():
        bpy.ops.object.mode_set(mode='OBJECT')
    yield 0.2

    # --- Another body without a UV map (another game's), matched by shape.
    settings = bpy.context.scene.body_fit_brush
    settings.resize_from_object = resize.coarse_body("Plain Body", uv=None)
    settings.resize_to_object = bpy.data.objects["Body"]
    settings.resize_match = 'SHAPE'
    settings.resize_key_name = "Shape"
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj.name == "Suit")
    bpy.context.view_layer.objects.active = bpy.data.objects["Suit"]
    for area in env.window.screen.areas:
        area.tag_redraw()
    yield 0.3
    check(operators.check_resize_ready(bpy.context) is None, "shape: ready with a body matched by shape")
    env.screenshot("resize_04_shape.png")
    with env.override(sidebar):
        result = bpy.ops.magic_fit.resize('EXEC_DEFAULT', True)
    yield 0.5
    check(result == {'FINISHED'} and keys_of(bpy.data.objects["Suit"])[-1] == "Shape",
          "shape: added the key, the bodies matched by shape")

    # --- A devkit body: other sizes, without switching the devkit.
    body, _garments = resize.devkit_body()
    settings = bpy.context.scene.body_fit_brush
    for prop in ("resize_to_object", "resize_match", "resize_key_name"):
        settings.property_unset(prop)
    settings.resize_use_keys = False
    settings.resize_from_object = body
    settings.resize_use_sizes = True
    with env.override(sidebar):
        bpy.ops.magic_fit.resize_pick(setting="chest_size", option=1)
        bpy.ops.magic_fit.resize_pick(setting="rue", option=1)
    for area in env.window.screen.areas:
        area.tag_redraw()
    yield 0.3
    check(operators.check_resize_ready(bpy.context) is None, "sizes: ready with Sizes")
    env.screenshot("resize_05_sizes.png")
    keys_before = [(block.value, block.mute) for block in body.data.shape_keys.key_blocks]
    with env.override(sidebar):
        result = bpy.ops.magic_fit.resize('EXEC_DEFAULT', True)
    yield 0.5
    check(result == {'FINISHED'} and keys_of(bpy.data.objects["Suit"])[-1] == "Medium Rue",
          "sizes: added the key, named after the sizes")
    body = bpy.data.objects["Body"]
    check([(block.value, block.mute) for block in body.data.shape_keys.key_blocks] == keys_before,
          "sizes: the devkit body wasn't switched")

    # --- Several sizes: Shift-click adds a value; each combination is a size.
    with env.override(sidebar):
        bpy.ops.magic_fit.resize_pick(setting="chest_size", option=2, extend=True)
        bpy.ops.magic_fit.resize_pick(setting="rue", option=0, extend=True)
    for area in env.window.screen.areas:
        area.tag_redraw()
    yield 0.3
    env.screenshot("resize_06_several_sizes.png")
    with env.override(sidebar):
        result = bpy.ops.magic_fit.resize('EXEC_DEFAULT', True)
    yield 0.5
    suit = bpy.data.objects["Suit"]
    check(result == {'FINISHED'} and {"Medium", "Small", "Medium Rue", "Small Rue"} <= set(keys_of(suit))
          and keys_of(suit).count("Medium Rue") == 1, "several: a key per size ({!s})".format(keys_of(suit)))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.4
    check("Small Rue" not in keys_of(bpy.data.objects["Suit"]) and "Medium Rue" in keys_of(bpy.data.objects["Suit"]),
          "several: undone in one step")

    # --- Detect From Size from Edit Mode: one undo puts the body's size and the clothing's key back. (An undo
    # step made in Edit Mode holds the edited meshes alone.)
    body, garments = resize.devkit_body()
    settings = bpy.context.scene.body_fit_brush
    settings.resize_from_object = body
    settings.resize_use_sizes = True
    # The clothing's skin was made on Medium Rue; the body shows Large.
    made_on = resizing.rest_shape(body, sizing.size_values(body, {"chest_size": 1, "rue": 1}))
    skin = resize.mesh_object("Mod Skin", resizing._transform(made_on, body.matrix_world),
                              [tuple(polygon.vertices) for polygon in body.data.polygons])
    skin.data.materials.append(bpy.data.materials.get(resize.SKIN_MATERIAL)
                               or bpy.data.materials.new(resize.SKIN_MATERIAL))
    names = sorted(garments) + [skin.name]
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj.name in names)
    bpy.context.view_layer.objects.active = bpy.data.objects["Suit"]
    with env.override(sidebar):
        bpy.ops.magic_fit.resize_pick(setting="chest_size", option=2)
        bpy.ops.magic_fit.resize_pick(setting="rue", option=0)
        result = bpy.ops.magic_fit.resize('EXEC_DEFAULT', True)
    yield 0.5

    def shown():
        state = bpy.context.scene.ya_devkit_props.mannequin_state
        keys = bpy.data.objects["Suit"].data.shape_keys
        return ([state.chest_size, state.rue],
                [(block.name, round(block.value, 4)) for block in keys.key_blocks] if keys else [])

    before = shown()
    check(result == {'FINISHED'} and ("Small", 1.0) in before[1] and before[0] == ["0", False],
          "detect: the suit shows its Small key, the body Large ({})".format(before))
    with env.override():
        bpy.ops.ed.undo_push(message="Before Edit Mode")
        bpy.ops.object.mode_set('EXEC_DEFAULT', True, mode='EDIT')
    yield 0.4

    def corner():
        """Where the suit's first vertex is, in the key being edited."""
        suit = bpy.data.objects["Suit"]
        if suit.mode == 'EDIT':
            mesh = bmesh.from_edit_mesh(suit.data)
            mesh.verts.ensure_lookup_table()
            return tuple(round(value, 5) for value in mesh.verts[0].co)
        return tuple(round(value, 5) for value in suit.active_shape_key.data[0].co)

    # An edit made before it stays, through Detect From Size and its undo.
    start = corner()
    with env.override():
        bpy.ops.mesh.select_all('EXEC_DEFAULT', True, action='DESELECT')
        mesh = bmesh.from_edit_mesh(bpy.data.objects["Suit"].data)
        mesh.verts.ensure_lookup_table()
        mesh.verts[0].select = True
        bmesh.update_edit_mesh(bpy.data.objects["Suit"].data)
        bpy.ops.transform.translate('EXEC_DEFAULT', True, value=(0.0, 0.0, 0.003))
    yield 0.3
    edited = corner()
    check(abs(edited[2] - start[2] - 0.003) < 1e-4, "detect: a vertex moved in Edit Mode first ({} -> {})".format(
        start, edited))
    # A setting changed while in Edit Mode stays too: leaving Edit Mode is an undo step of its own.
    bpy.context.scene.body_fit_brush.resize_key_name = "Kept"
    with env.override(sidebar):
        check(bpy.ops.magic_fit.resize_detect_from.poll(), "detect: ready in Edit Mode")
        result = bpy.ops.magic_fit.resize_detect_from('EXEC_DEFAULT', True)
    yield 0.5
    after = shown()
    check(result == {'FINISHED'} and after[0] == ["1", True] and ("Small", 0.0) in after[1],
          "detect: the body switched to Medium Rue and the suit's Small key went off ({})".format(after))
    check(bpy.context.mode == 'OBJECT' and corner() == edited,
          "detect: left Edit Mode, so that undo can put it back, the edit kept ({}, {})".format(
              bpy.context.mode, corner()))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.5
    name = bpy.context.scene.body_fit_brush.resize_key_name
    check(shown() == before and bpy.context.mode == 'OBJECT' and corner() == edited and name == "Kept",
          "detect: one undo puts the body and the key back and nothing else ({}, {}, {}, {!r})".format(
              shown(), bpy.context.mode, corner(), name))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.5
    check(shown() == before and bpy.context.mode == 'EDIT_MESH' and corner() == edited,
          "detect: another undo goes back into Edit Mode, with the edit ({}, {}, {})".format(
              shown(), bpy.context.mode, corner()))
    with env.override():
        bpy.ops.ed.undo()
    yield 0.5
    check(bpy.context.mode == 'EDIT_MESH' and corner() == start and shown() == before,
          "detect: a third takes the edit back ({}, {})".format(bpy.context.mode, corner()))
    for _ in range(3):
        with env.override():
            bpy.ops.ed.redo()
        yield 0.5
    check(shown() == after and bpy.context.mode == 'OBJECT' and corner() == edited,
          "detect: redo switches them again ({}, {})".format(shown(), bpy.context.mode))

    # --- The Sizes section: in one list for a body whose weights tell no parts, grouped by them for one whose do.
    def sizes_drawn():
        drawn = []
        settings = bpy.context.scene.body_fit_brush
        with bpy.context.temp_override(window=env.window, area=env.area, region=sidebar):
            tool._draw_resize_sizes(bpy.context, Recorder(drawn), settings, operators.resize_sizes(settings),
                                    filebodies.picked(settings))
        return ([args[0] for call, _text, args in drawn if call == 'panel'],
                [text for call, text, _args in drawn if call == 'label' and text])

    body, _garments = resize.devkit_body()
    settings = bpy.context.scene.body_fit_brush
    settings.resize_from_object = body
    settings.resize_use_sizes = True
    panels, labels = sizes_drawn()
    check("magic_fit_resize_sizes_shared" in panels and "Shared by All Sizes" in labels
          and not any(panel.startswith("magic_fit_resize_sizes_top") for panel in panels),
          "sizes: without parts, one list and Shared by All Sizes ({!s})".format(panels))
    co = resize.positions(body)
    legs = (co[:, 2] < -0.095) & (np.abs(co[:, 0]) > 0.02) & (np.abs(co[:, 0]) < 0.1)
    for name, members in (("LeftThigh", legs & (co[:, 0] < 0.0)), ("RightThigh", legs & (co[:, 0] > 0.0)),
                          ("Spine", ~legs)):
        body.vertex_groups.new(name=name).add(np.flatnonzero(members).tolist(), 1.0, 'REPLACE')
    with env.override(sidebar):
        bpy.ops.magic_fit.resize_sizes_read()
    for area in env.window.screen.areas:
        area.tag_redraw()
    yield 0.3
    env.screenshot("resize_07_size_groups.png")
    panels, labels = sizes_drawn()
    groups = {item.name: item.group for item in bpy.context.scene.body_fit_brush.resize_sizes}
    check("magic_fit_resize_sizes_top" in panels and "Top" in labels and "Every size takes these" in labels
          and "Shared by All Sizes" not in labels and not any(text.startswith("More (") for text in labels)
          and "The sliders are Body's own keys" in " ".join(labels),
          "sizes: grouped, the chest sliders under Top, marked, the note kept ({!s}, {!s}, {!s})".format(
              panels, labels, groups))
    # A setting every size shares (as the devkit's Genitalia) comes after its group's picks, marked.
    shared_settings = sizing.shared_settings
    sizing.shared_settings = lambda paths: {"alt_hips": "Alt Hips"}
    try:
        _panels, labels = sizes_drawn()
    finally:
        sizing.shared_settings = shared_settings
    bottoms = labels[labels.index("Bottoms"):] if "Bottoms" in labels else []
    check(labels.count("Alt Hips") == 1 and "Alt Hips" in bottoms and "Every size takes these" in bottoms
          and bottoms.index("Every size takes these") < bottoms.index("Alt Hips"),
          "sizes: a shared setting under its group's marker ({!s})".format(labels))

    # --- A To Body from a file listed in the preferences (a stand-in for them: the add-on isn't enabled as such).
    path = os.path.join(tempfile.gettempdir(), "mf_file_body_ui.blend")
    with env.override():
        filebody.write_devkit_file(path)
    body, garments = resize.build()
    if not hasattr(bpy.types.WindowManager, "mf_test_resize_bodies"):
        bpy.types.WindowManager.mf_test_resize_bodies = bpy.props.PointerProperty(
            type=magic_fit.preferences.ResizeBodies)
    bodies = bpy.context.window_manager.mf_test_resize_bodies
    bodies.entries.clear()
    filebodies.settings = lambda: bpy.context.window_manager.mf_test_resize_bodies
    bodies.entries.add().path = path
    settings = bpy.context.scene.body_fit_brush
    settings.resize_use_keys = False
    settings.resize_use_sizes = False
    settings.property_unset("resize_key_name")
    settings.resize_from_object = body
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj.name in garments)
    # Draw errors are only printed: the panel's and the menu's are caught here.
    drawn, errors = [], []

    def caught(cls):
        real = cls.draw

        def draw(self, context):
            drawn.append(cls.__name__)
            try:
                real(self, context)
            except Exception:
                errors.append(traceback.format_exc())
                raise
        cls.draw = draw
        return real
    panel, menu = bpy.types.VIEW3D_PT_resize_sidebar, bpy.types.MAGIC_FIT_MT_resize_file_bodies
    real_draws = caught(panel), caught(menu)
    try:
        with env.override(sidebar):
            bpy.ops.wm.call_menu(name="MAGIC_FIT_MT_resize_file_bodies")
        yield 0.4
        env.screenshot("resize_08_file_bodies_menu.png")
        env.window.event_simulate(type='ESC', value='PRESS', x=middle[0], y=middle[1])
        env.window.event_simulate(type='ESC', value='RELEASE', x=middle[0], y=middle[1])
        yield 0.3
        with env.override(sidebar):
            result = bpy.ops.magic_fit.resize_to_file_body('EXEC_DEFAULT', True, path=path, body="")
        for area in env.window.screen.areas:
            area.tag_redraw()
        yield 0.4
        settings = bpy.context.scene.body_fit_brush
        check(result == {'FINISHED'} and settings.resize_to_file == path and operators.check_resize_ready(
            bpy.context) is None, "file body: picked, ready")
        env.screenshot("resize_09_file_body.png")
        check(menu.__name__ in drawn and panel.__name__ in drawn and not errors,
              "file body: the menu and the panel draw ({}){}".format(sorted(set(drawn)),
                                                                     "".join("\n" + error for error in errors)))
        objects = len(bpy.data.objects)
        with env.override(sidebar):
            result = bpy.ops.magic_fit.resize('EXEC_DEFAULT', True)
        yield 0.5
        suit = bpy.data.objects["Suit"]
        check(result == {'FINISHED'} and keys_of(suit)[-1] == "mf_file_body_ui" and len(bpy.data.objects) == objects,
              "file body: resized to it, nothing of the file left ({})".format(keys_of(suit)))
        with env.override():
            bpy.ops.ed.undo()
        yield 0.5
        check(keys_of(bpy.data.objects["Suit"]) == [] and len(bpy.data.objects) == objects,
              "file body: undone in one step")

        # From Edit Mode: Resize leaves it (the file's meshes are appended outside it), Subdivide goes back into it.
        def counts():
            return len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.shape_keys), len(bpy.data.libraries)
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj.name == "Suit")
        bpy.context.view_layer.objects.active = bpy.data.objects["Suit"]
        with env.override():
            bpy.ops.ed.undo_push(message="Before Edit Mode")
            bpy.ops.object.mode_set('EXEC_DEFAULT', True, mode='EDIT')
        yield 0.4
        had = counts()
        with env.override(sidebar):
            check(bpy.ops.magic_fit.resize.poll(), "file body, edit mode: ready")
            result = bpy.ops.magic_fit.resize('EXEC_DEFAULT', True)
        yield 0.5
        check(result == {'FINISHED'} and bpy.context.mode == 'OBJECT'
              and keys_of(bpy.data.objects["Suit"])[-1:] == ["mf_file_body_ui"] and counts()[0] == had[0]
              and counts()[1] == had[1] and counts()[3] == had[3],
              "file body, edit mode: resized, Edit Mode left, nothing of the file left ({}, {}, {} -> {})".format(
                  result, bpy.context.mode, had, counts()))
        with env.override():
            bpy.ops.ed.undo()
        yield 0.5
        check(keys_of(bpy.data.objects["Suit"]) == [] and counts() == had,
              "file body, edit mode: one undo takes the keys off ({}, {})".format(bpy.context.mode, counts()))
        if bpy.context.mode != 'EDIT_MESH':
            with env.override():
                bpy.ops.object.mode_set('EXEC_DEFAULT', True, mode='EDIT')
            yield 0.4
        # Its sizes grouped as the file's weights tell (marked so here: the file's parts are all in j_kosi).
        entry = bpy.context.window_manager.mf_test_resize_bodies.entries[0]
        data = json.loads(entry.read)
        for setting in data["bodies"][0]["settings"]:
            setting["group"] = "BOTTOMS" if setting["name"] == "Heels" else "BODY"
        entry.read = json.dumps(data)
        settings = bpy.context.scene.body_fit_brush
        settings.resize_use_sizes = True
        with env.override(sidebar):
            bpy.ops.magic_fit.resize_pick('EXEC_DEFAULT', True, setting="Heels", option=2)
        panels, labels = sizes_drawn()
        check("magic_fit_resize_sizes_bottoms" in panels and "Bottoms" in labels and "Heels" in labels
              and "magic_fit_resize_sizes_top" not in panels,
              "file body: its sizes drawn in their groups ({!s}, {!s})".format(panels, labels))
        vertices = len(bpy.data.objects["Suit"].data.vertices)
        had = counts()
        with env.override(sidebar):
            check(bpy.ops.magic_fit.resize_subdivide.poll(), "file body, edit mode: Subdivide ready")
            result = bpy.ops.magic_fit.resize_subdivide('EXEC_DEFAULT', True, tolerance=0.0001)
        yield 0.5
        suit = bpy.data.objects["Suit"]
        if suit.mode == 'EDIT':
            suit.update_from_editmode()
        cut = len(suit.data.vertices)
        check(result == {'FINISHED'} and bpy.context.mode == 'EDIT_MESH' and cut > vertices and counts() == had,
              "file body, edit mode: Subdivide cut, back in Edit Mode, nothing of the file left ({}, {}, {} -> {}, "
              "{} -> {})".format(result, bpy.context.mode, vertices, cut, had, counts()))
        with env.override():
            bpy.ops.ed.undo()
        yield 0.5
        suit = bpy.data.objects["Suit"]
        if suit.mode == 'EDIT':
            suit.update_from_editmode()
        check(len(suit.data.vertices) == vertices and counts() == had,
              "file body, edit mode: one undo takes the cut back ({}, {} vertices)".format(bpy.context.mode,
                                                                                            len(suit.data.vertices)))
        if bpy.context.mode != 'OBJECT':
            with env.override():
                bpy.ops.object.mode_set('EXEC_DEFAULT', True, mode='OBJECT')
            yield 0.3
    finally:
        panel.draw, menu.draw = real_draws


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
