# SPDX-License-Identifier: GPL-3.0-or-later

"""The add-on's preferences: its hotkeys, which can be changed there, the game folder Face reads the
game's faces from, the source bodies Line Up fits clothes from other games around, and the files Auto Resize
can take its To Body from."""

import bpy
from bpy.props import CollectionProperty, IntProperty, PointerProperty, StringProperty

from . import facedata, facing, filebodies, gamefiles, sourcebody

# Keys in the 3D Viewport, in every mode: (operator, label, default key, optionally the operator properties the
# key sets). Alt Shift C isn't used by Blender's default keymap anywhere. Delete Hair Chain passes the key on
# unless the mouse is over the sidebar's Hair sub-tab, so Delete still deletes everywhere else.
KEYMAP = "3D View Generic"
HOTKEYS = (
    ("magic_fit.cplus_toggle", "Toggle Customize+", {"type": 'C', "value": 'PRESS', "alt": True, "shift": True}),
    ("magic_fit.delete_hair_chain", "Delete Hair Chain", {"type": 'DEL', "value": 'PRESS'}, {"key": True}),
)

_registered = []  # (keymap, item) added to the add-on keyconfig


def _draw_hotkey(layout, keymap, item, label):
    """A keymap item like Blender's keymap editor draws it, but for keyboard keys only: no Map Type."""
    layout.context_pointer_set("keymap", keymap)  # for Restore
    split = layout.split()
    row = split.row(align=True)
    row.prop(item, "active", text="", emboss=False)
    row.label(text=label)
    row = split.row(align=True)
    row.alert = item.map_type != 'KEYBOARD'
    row.prop(item, "type", text="", full_event=True)
    if item.is_user_modified:
        row.operator("preferences.keyitem_restore", text="", icon='BACK').item_id = item.id
    if item.map_type != 'KEYBOARD':
        layout.label(text="Click the key and press one on the keyboard", icon='ERROR')


def _game_folder_changed(_self, _context):
    facing.Reference.forget()


def _draw_game(layout, prefs):
    """The game folder, and where the game was found."""
    col = layout.column()
    col.label(text="Face reads the game's faces from your FFXIV install (once, and again after game updates):")
    col.prop(prefs, "game_folder")
    root, setting = facedata.game_folder()
    if root is None:
        col.label(text="No game {:s}: set the folder the game is installed in (with game and boot in it)".format(
            "there" if setting else "found"), icon='ERROR')
        return
    col.label(text="{:s} {:s} (game version {:s})".format(
        "The game is in" if setting else "Found the game in", root, gamefiles.game_version(root) or "unknown"),
        icon='CHECKMARK')
    row = col.row()
    row.alignment = 'LEFT'
    row.operator("magic_fit.read_game_faces", icon='FILE_REFRESH')


def _source_body_changed(self, _context):
    """Read the entry's file at once (in a Blender of its own, see sourcebody.survey), and keep what was found."""
    sourcebody.mark_changed()
    if not self.path:
        self.read = ""
        return
    path = bpy.path.abspath(self.path)
    self.read = sourcebody.to_text(sourcebody.read_file(path, self.mesh), path, self.mesh)


class SourceBodyEntry(bpy.types.PropertyGroup):
    path: StringProperty(
        name="File",
        description="A .blend with the body that clothes were made for, such as a VRChat avatar base. Line Up also "
                    "places unrigged pieces on the first of these whose rig has mPelvis",
        subtype='FILE_PATH',
        update=_source_body_changed,
    )
    mesh: StringProperty(
        name="Mesh",
        description="The body's mesh in that file. Leave empty to let Line Up pick it",
        update=_source_body_changed,
    )
    read: StringProperty(options={'HIDDEN'})  # what Line Up read from the file (sourcebody.to_text)


class SourceBodies(bpy.types.PropertyGroup):
    entries: CollectionProperty(type=SourceBodyEntry)
    active: IntProperty(min=0)


class MAGIC_FIT_UL_source_bodies(bpy.types.UIList):
    """Line Up's source body files, with what was found in each"""

    def draw_item(self, _context, layout, _data, item, _icon, _active_data, _active_property, index=0, flt_flag=0):
        row = layout.row()
        row.prop(item, "path", text="", emboss=True)
        if not item.path:
            return
        found = sourcebody.from_text(item.read, bpy.path.abspath(item.path), item.mesh)
        if found is None:
            row.label(text="Changed since it was read: Line Up reads it again when it runs", icon='INFO')
        else:
            row.label(text=found.text, icon='ERROR' if found.error else 'CHECKMARK')


class MAGIC_FIT_OT_add_source_body(bpy.types.Operator):
    """Add a body file to Line Up's source bodies"""
    bl_idname = "magic_fit.add_source_body"
    bl_label = "Add Source Body"
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, _context):
        return sourcebody.settings() is not None

    def execute(self, _context):
        bodies = sourcebody.settings()
        bodies.entries.add()
        bodies.active = len(bodies.entries) - 1
        sourcebody.mark_changed()
        return {'FINISHED'}


class MAGIC_FIT_OT_remove_source_body(bpy.types.Operator):
    """Remove the selected body file from Line Up's source bodies"""
    bl_idname = "magic_fit.remove_source_body"
    bl_label = "Remove Source Body"
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, _context):
        bodies = sourcebody.settings()
        return bodies is not None and bodies.active < len(bodies.entries)

    def execute(self, _context):
        bodies = sourcebody.settings()
        bodies.entries.remove(bodies.active)
        bodies.active = min(bodies.active, max(len(bodies.entries) - 1, 0))
        sourcebody.mark_changed()
        return {'FINISHED'}


def _draw_source_bodies(layout, bodies):
    """The source body files (``bodies``, a SourceBodies), what was found in each, and the selected one's mesh."""
    col = layout.column()
    col.label(text="Line Up fits clothes from other games around the body they were made for:")
    row = col.row()
    row.template_list("MAGIC_FIT_UL_source_bodies", "", bodies, "entries", bodies, "active", rows=3)
    buttons = row.column(align=True)
    buttons.operator(MAGIC_FIT_OT_add_source_body.bl_idname, text="", icon='ADD')
    buttons.operator(MAGIC_FIT_OT_remove_source_body.bl_idname, text="", icon='REMOVE')
    if bodies.active < len(bodies.entries):
        col.prop(bodies.entries[bodies.active], "mesh")


def _resize_body_changed(self, _context):
    """Read the entry's file at once (in a Blender of its own, see filebodies), and keep what was found."""
    filebodies.mark_changed()
    if not self.path:
        self.read = ""
        return
    self.read = filebodies.to_text(filebodies.survey_file(bpy.path.abspath(self.path)))


class ResizeBodyEntry(bpy.types.PropertyGroup):
    path: StringProperty(
        name="File",
        description="A .blend with a body to resize to, such as an FFXIV devkit: Auto Resize's To Body can be its "
                    "shown body or one of its whole-body meshes, without copying it into your file",
        subtype='FILE_PATH',
        update=_resize_body_changed,
    )
    read: StringProperty(options={'HIDDEN'})  # what Auto Resize found in the file (filebodies.to_text)


class ResizeBodies(bpy.types.PropertyGroup):
    entries: CollectionProperty(type=ResizeBodyEntry)
    active: IntProperty(min=0)


class MAGIC_FIT_UL_resize_bodies(bpy.types.UIList):
    """Auto Resize's body files, with what was found in each"""

    def draw_item(self, _context, layout, _data, item, _icon, _active_data, _active_property, index=0, flt_flag=0):
        row = layout.row()
        row.prop(item, "path", text="", emboss=True)
        if not item.path:
            return
        found = filebodies.from_text(item.read, bpy.path.abspath(item.path))
        if found is None:
            row.label(text="Changed since it was read: read it again, or Resize does when it runs", icon='INFO')
        else:
            row.label(text=found.text, icon='CHECKMARK' if found.usable else 'ERROR')


class MAGIC_FIT_OT_add_resize_body(bpy.types.Operator):
    """Add a body file to Auto Resize's Resize Bodies"""
    bl_idname = "magic_fit.add_resize_body"
    bl_label = "Add Resize Body"
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, _context):
        return filebodies.settings() is not None

    def execute(self, _context):
        bodies = filebodies.settings()
        bodies.entries.add()
        bodies.active = len(bodies.entries) - 1
        filebodies.mark_changed()
        return {'FINISHED'}


class MAGIC_FIT_OT_remove_resize_body(bpy.types.Operator):
    """Remove the selected body file from Auto Resize's Resize Bodies"""
    bl_idname = "magic_fit.remove_resize_body"
    bl_label = "Remove Resize Body"
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, _context):
        bodies = filebodies.settings()
        return bodies is not None and bodies.active < len(bodies.entries)

    def execute(self, _context):
        bodies = filebodies.settings()
        bodies.entries.remove(bodies.active)
        bodies.active = min(bodies.active, max(len(bodies.entries) - 1, 0))
        filebodies.mark_changed()
        return {'FINISHED'}


def _draw_resize_bodies(layout, bodies):
    """The Resize Bodies files (``bodies``, a ResizeBodies) and what was found in each."""
    col = layout.column()
    col.label(text="Auto Resize can resize to a body in one of these files, without copying it into yours:")
    row = col.row()
    row.template_list("MAGIC_FIT_UL_resize_bodies", "", bodies, "entries", bodies, "active", rows=3)
    buttons = row.column(align=True)
    buttons.operator(MAGIC_FIT_OT_add_resize_body.bl_idname, text="", icon='ADD')
    buttons.operator(MAGIC_FIT_OT_remove_resize_body.bl_idname, text="", icon='REMOVE')
    if bodies.active < len(bodies.entries) and bodies.entries[bodies.active].path:
        entry = bodies.entries[bodies.active]
        row = col.row()
        row.alignment = 'LEFT'
        row.operator("magic_fit.resize_bodies_read", icon='FILE_REFRESH').path = bpy.path.abspath(entry.path)


_LIST_CLASSES = (SourceBodyEntry, SourceBodies, MAGIC_FIT_UL_source_bodies, MAGIC_FIT_OT_add_source_body,
                 MAGIC_FIT_OT_remove_source_body, ResizeBodyEntry, ResizeBodies, MAGIC_FIT_UL_resize_bodies,
                 MAGIC_FIT_OT_add_resize_body, MAGIC_FIT_OT_remove_resize_body)


class MagicFitPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    game_folder: StringProperty(
        name="Game Folder",
        description="The folder FFXIV is installed in (with game and boot in it). Leave empty to find it "
                    "through XIVLauncher, the game's installer or Steam",
        subtype='DIR_PATH',
        update=_game_folder_changed,
    )
    source_bodies: PointerProperty(type=SourceBodies)
    resize_bodies: PointerProperty(type=ResizeBodies)

    def draw(self, context):
        layout = self.layout
        _draw_game(layout, self)
        layout.separator()
        _draw_source_bodies(layout, self.source_bodies)
        layout.separator()
        _draw_resize_bodies(layout, self.resize_bodies)
        layout.separator()
        col = layout.column()
        col.label(text="Hotkeys (3D Viewport, in every mode):")
        keyconfig = context.window_manager.keyconfigs.user
        keymap = keyconfig.keymaps.get(KEYMAP) if keyconfig is not None else None
        for idname, label, *_key in HOTKEYS:
            item = None
            if keymap is not None:
                item = next((item for item in keymap.keymap_items if item.idname == idname), None)
            if item is None:
                col.label(text="{:s}: removed (restore it under Keymap, 3D View > 3D View Generic)".format(label))
                continue
            _draw_hotkey(col, keymap, item, label)


def register():
    for cls in _LIST_CLASSES:
        bpy.utils.register_class(cls)
    bpy.utils.register_class(MagicFitPreferences)
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig is None:  # background mode
        return
    keymap = keyconfig.keymaps.new(name=KEYMAP, space_type='VIEW_3D')
    for idname, _label, key, *properties in HOTKEYS:
        item = keymap.keymap_items.new(idname, **key)
        for name, value in (properties[0] if properties else {}).items():
            setattr(item.properties, name, value)
        _registered.append((keymap, item))


def unregister():
    for keymap, item in _registered:
        try:
            keymap.keymap_items.remove(item)
        except (ReferenceError, RuntimeError):
            pass
    _registered.clear()
    bpy.utils.unregister_class(MagicFitPreferences)
    for cls in reversed(_LIST_CLASSES):
        bpy.utils.unregister_class(cls)
