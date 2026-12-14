# SPDX-License-Identifier: GPL-3.0-or-later

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import earring, hairrig, hairview


def _poll_mesh(_self, obj):
    # The active mesh is offered too: the body is often the one last clicked, and hiding it made the
    # picker look broken. The tools refuse to use the mesh being edited as its own body.
    return obj.type == 'MESH'


class FacePart(bpy.types.PropertyGroup):
    """A mesh in one of the Face panel's lists (Lashes, Mouth, Other Parts). Cleared (its picker's X), it stays in the
    list, empty, until the next mesh is added: removing it while its own update runs would free what Blender is still
    updating. The panel doesn't show it, and the face tools skip it."""
    object: PointerProperty(name="Mesh", type=bpy.types.Object, poll=_poll_mesh)


def _adder(collection, prop):
    """An update for picker ``prop`` that adds the mesh picked to list ``collection`` (dropping the entries cleared
    since) and empties itself again, so the list ends in an empty picker for the next mesh."""
    def update(self, _context):
        obj = getattr(self, prop)
        if obj is None:
            return
        items = getattr(self, collection)
        for index in reversed(range(len(items))):
            if items[index].object is None:
                items.remove(index)
        if all(item.object != obj for item in items):
            items.add().object = obj
        setattr(self, prop, None)
    return update


# Same curves as Blender's brush falloff presets, see `falloff_weights`.
FALLOFF_ITEMS = (
    ('SMOOTH', "Smooth", "Smooth falloff", 'SMOOTHCURVE', 0),
    ('SPHERE', "Sphere", "Spherical falloff", 'SPHERECURVE', 1),
    ('ROOT', "Root", "Root falloff", 'ROOTCURVE', 2),
    ('SHARP', "Sharp", "Sharp falloff", 'SHARPCURVE', 3),
    ('LINEAR', "Linear", "Linear falloff", 'LINCURVE', 4),
    ('CONSTANT', "Constant", "No falloff", 'NOCURVE', 5),
)

# The sidebar's Weights tab has a sub-tab per mode of the Weight Brushes; General has Copy, Straighten
# and Smooth, and brings back the last of them.
GENERAL_MODES = {'COPY', 'STRAIGHTEN', 'SMOOTH'}
WEIGHTS_TABS = (
    ('GENERAL', "General",
     "Give meshes the body's weights, then touch them up with the Copy, Straighten or Smooth brush", 0),
    ('SKIRT', "Skirt", "Make skirts and long dresses swing with the skirt bones", 1),
    ('HEELS', "Heels", "Keep high heels and boots stiff below the ankle", 2),
    ('HAIR', "Hair", "Make hair move with FFXIV's hair bones, using the hair skeleton that fits it best", 3),
    ('FACE', "Face",
     "Give a custom face the weights of the game face it replaces: lids that blink, a mouth that moves, "
     "and lashes and piercings that follow", 4),
    ('EARRING', "Earrings", "Make dangly earrings swing from the earlobes, with the Earring Bones mod's bones", 5),
)
_WEIGHTS_TAB_OF_MODE = {'SKIRT': 1, 'HEELS': 2, 'HAIR': 3, 'FACE': 4, 'EARRING': 5}
# Modes that are sub-tabs already but not brushes yet.
COMING_MODES = {}
# The races hair can be for (Hair: their hair skeletons and head shapes, see hairing.py).
HAIR_RACES = (
    ('c0101', "Hyur Midlander Male", "Hair for Hyur Midlander males (c0101)"),
    ('c0201', "Hyur Midlander Female", "Hair for Hyur Midlander females (c0201)"),
    ('c0301', "Hyur Highlander Male", "Hair for Hyur Highlander males (c0301)"),
    ('c0401', "Hyur Highlander Female", "Hair for Hyur Highlander females (c0401)"),
    ('c0501', "Elezen Male", "Hair for Elezen males (c0501)"),
    ('c0601', "Elezen Female", "Hair for Elezen females (c0601)"),
    ('c0701', "Miqo'te Male", "Hair for Miqo'te males (c0701)"),
    ('c0801', "Miqo'te Female", "Hair for Miqo'te females (c0801)"),
    ('c0901', "Roegadyn Male", "Hair for Roegadyn males (c0901)"),
    ('c1001', "Roegadyn Female", "Hair for Roegadyn females (c1001)"),
    ('c1101', "Lalafell Male", "Hair for Lalafell males (c1101)"),
    ('c1201', "Lalafell Female", "Hair for Lalafell females (c1201)"),
    ('c1301', "Au Ra Male", "Hair for Au Ra males (c1301)"),
    ('c1401', "Au Ra Female", "Hair for Au Ra females (c1401)"),
    ('c1501', "Hrothgar Male", "Hair for Hrothgar males (c1501)"),
    ('c1601', "Hrothgar Female", "Hair for Hrothgar females (c1601)"),
    ('c1701', "Viera Male", "Hair for Viera males (c1701)"),
    ('c1801', "Viera Female", "Hair for Viera females (c1801)"),
)
# The races faces can be for (Face: the game's faces, face skeletons and face animations, see facing.py).
FACE_RACES = tuple((code, name, "Faces of {:s}s ({:s})".format(name, code)) for code, name, _description in HAIR_RACES)
# The races with earring bones (Earrings: where their earlobes are, see earring.py).
EARRING_RACES = tuple(earring.race_items())


def _mode_changed(self, _context):
    if self.mode in GENERAL_MODES and self.general_mode != self.mode:
        self.general_mode = self.mode


def _get_use_keys(self):
    if self.resize_use_keys_state < 0:
        return bool(self.resize_from_key or self.resize_to_key)
    return bool(self.resize_use_keys_state)


def _set_use_keys(self, value):
    self.resize_use_keys_state = int(value)


# Sizes: the settings the To body's (else the From body's) shape keys follow, as sizing lists them, each with the
# values picked for it; every combination of those is a size to resize to. A setting's options are kept with it,
# and the picks as bits of `picked`: at most this many options.
MAX_OPTIONS = 31


class SizeOption(bpy.types.PropertyGroup):
    """A value a size setting can take (see sizing.Option)."""
    value: FloatProperty()
    label: StringProperty()
    word: StringProperty()


def picked_of(item):
    """The values picked for size setting ``item`` (SizeSetting)."""
    return {option.value for index, option in enumerate(item.options) if item.picked >> index & 1}


class SizeSetting(bpy.types.PropertyGroup):
    """A setting the body's shape keys follow (named as sizing.Setting is), and the values picked for it: the bits
    of ``picked``, one per option (the Auto Resize panel's buttons set them)."""
    label: StringProperty()
    kind: StringProperty()
    # Where the drivers read it (empty for a key nothing drives).
    path: StringProperty()
    # Barely reshapes the body: listed under More.
    more: BoolProperty()
    # The part of the body it reshapes (sizing.GROUPS), listed under: empty where that isn't known.
    group: StringProperty()
    options: CollectionProperty(type=SizeOption)
    picked: IntProperty(min=0)


def sync_sizes(brush, keep=True):
    """List in ``brush.resize_sizes`` the settings the To Body's (else the From Body's) shape keys follow, each with
    the value it has now picked, or with ``keep``, the values picked before where it was listed. A To Body from a
    file has them as read from the file (see filebodies)."""
    from . import filebodies, sizing
    before = {item.name: picked_of(item) for item in brush.resize_sizes} if keep else {}
    brush.resize_sizes.clear()
    brush.resize_sizes_problem = ""
    choice = filebodies.picked(brush)
    if choice is not None:
        if choice.body is None:
            return
        problems = choice.body.problems
        # (name, label, kind, more, group, path, options as (value, label, word), value now)
        listed = [(setting["name"], setting["label"], setting["kind"], setting["more"], setting["group"],
                   setting["path"],
                   [(option["value"], option["label"], option["word"]) for option in setting["options"]],
                   choice.body.now.get(setting["name"])) for setting in choice.body.settings]
    else:
        body = brush.resize_to_object or brush.resize_from_object
        if body is None or body.type != 'MESH':
            return
        settings, problems = sizing.body_settings(body)
        listed = [(setting.name, setting.label, setting.kind, setting.more, setting.group,
                   setting.source[1] if setting.source is not None and setting.kind != 'KEY' else "",
                   [(option.value, option.label, option.word) for option in setting.options], setting.current)
                  for setting in settings]
    brush.resize_sizes_problem = problems[0] if problems else ""
    for name, label, kind, more, group, path, options, current in listed:
        item = brush.resize_sizes.add()
        item.name, item.label, item.kind, item.more, item.group, item.path = name, label, kind, more, group, path
        for value, option_label, word in options[:MAX_OPTIONS]:
            entry = item.options.add()
            entry.value, entry.label, entry.word = value, option_label, word
        wanted = before.get(name) or {current}
        item.picked = sum(1 << index for index, option in enumerate(item.options) if option.value in wanted)


def _use_sizes_changed(self, _context):
    # Start from the sizes the body shows now.
    if self.resize_use_sizes:
        sync_sizes(self, keep=False)


def _resize_body_changed(self, _context):
    # Another body has other settings; those of the same names keep their picks.
    if self.resize_use_sizes:
        sync_sizes(self)


def _resize_to_changed(self, context):
    # A To Body in the scene takes the place of one from a file.
    if self.resize_to_object is not None and self.resize_to_file:
        self.resize_to_file = ""  # (its update lists the sizes)
        return
    _resize_body_changed(self, context)


def _resize_to_file_changed(self, context):
    # A To Body from a file takes the place of one in the scene.
    if self.resize_to_file and self.resize_to_object is not None:
        self.resize_to_object = None  # (its update lists the sizes)
        return
    _resize_body_changed(self, context)


def _get_weights_tab(self):
    return _WEIGHTS_TAB_OF_MODE.get(self.mode, 0)


def _set_weights_tab(self, value):
    if value == 0:
        if self.mode not in GENERAL_MODES:
            self.mode = self.general_mode
        return
    mode = next(mode for mode, tab in _WEIGHTS_TAB_OF_MODE.items() if tab == value)
    if self.mode != mode:
        self.mode = mode


class MagicFitSettings(bpy.types.PropertyGroup):
    mode: EnumProperty(
        name="Mode",
        description="What the brush does to the weights",
        items=(
            ('COPY', "Copy", "Copy weights from the nearest spot on the target mesh"),
            ('STRAIGHTEN', "Straighten",
             "Click where clothing sags into a crease, like across the cleavage, under the breasts or between "
             "the buttocks. The sagging part then stays stretched across the gap in every pose"),
            # Items are stored by position: new ones go last.
            ('SKIRT', "Skirt",
             "Paint skirt weights: the cloth swings with the skirt bones, but still follows the body where "
             "it lies on it"),
            ('HEELS', "Heels",
             "Paint heel weights: the foot stays stiff and follows the ankle instead of bending at the toes"),
            ('HAIR', "Hair",
             "Paint hair weights: hair on the scalp follows the head, hair that hangs follows the nearest "
             "hair bones"),
            ('FACE', "Face",
             "Paint toward the weights of the game face it replaces, as Face Weights works them out"),
            ('SMOOTH', "Smooth",
             "Smooth all bone weights at once, even across gaps between parts that touch. Doesn't need a body"),
            ('EARRING', "Earring",
             "Paint earring weights: the earring hangs from the earlobe and bends down the earring bones"),
        ),
        default='COPY',
        update=_mode_changed,
    )
    general_mode: EnumProperty(
        name="General Mode",
        description="The brush mode last used on the General tab",
        items=(
            ('COPY', "Copy", ""),
            ('STRAIGHTEN', "Straighten", ""),
            ('SMOOTH', "Smooth", ""),
        ),
        default='COPY',
    )
    weights_tab: EnumProperty(
        name="Weights",
        description="Which kind of weights to work on. The Weight Brushes paint these too",
        items=WEIGHTS_TABS,
        get=_get_weights_tab,
        set=_set_weights_tab,
    )
    target: PointerProperty(
        name="Target",
        description=(
            "The body mesh all tools work with: weights are copied from it, clothing is fitted to it and "
            "clipping is checked against it"
        ),
        type=bpy.types.Object,
        poll=_poll_mesh,
    )
    group_mode: EnumProperty(
        name="Groups",
        description="Which vertex groups the brush changes",
        items=(
            ('ALL', "All Groups",
             "Change all bone weights. Copy also adds groups the painted mesh is missing"),
            ('ACTIVE', "Current Group",
             "Only change the current vertex group; the other bones make room for it. Copy takes it from the "
             "target group with the same name"),
        ),
        default='ALL',
    )

    radius: IntProperty(
        name="Radius",
        description="Radius of the brush in pixels (F)",
        subtype='PIXEL',
        default=50,
        min=1,
        max=5000,
        soft_max=500,
    )
    strength: FloatProperty(
        name="Strength",
        description=(
            "How strongly the brush changes the weights (Shift F). At 1, the change is applied fully under "
            "the brush center"
        ),
        subtype='FACTOR',
        default=0.5,
        min=0.0,
        max=1.0,
    )
    use_pressure_radius: BoolProperty(
        name="Radius Pressure",
        description="Scale the radius with tablet pressure",
        default=False,
    )
    use_pressure_strength: BoolProperty(
        name="Strength Pressure",
        description="Scale the strength with tablet pressure",
        default=True,
    )

    falloff: EnumProperty(
        name="Falloff",
        description="How the strength fades from the brush center to its edge",
        items=FALLOFF_ITEMS,
        default='SMOOTH',
    )
    falloff_shape: EnumProperty(
        name="Falloff Shape",
        description="Region of the mesh the brush affects",
        items=(
            ('SPHERE', "Sphere", "Affect vertices inside a ball around the point under the cursor"),
            ('PROJECTED', "Projected", "Affect all vertices inside the brush circle on screen, front and back"),
        ),
        default='SPHERE',
    )
    use_front_faces_only: BoolProperty(
        name="Front Faces Only",
        description="Only affect vertices that face the camera",
        default=False,
    )
    spacing: IntProperty(
        name="Spacing",
        description="Distance between brush dabs, as a percentage of the radius",
        subtype='PERCENTAGE',
        default=20,
        min=1,
        max=100,
    )
    use_accumulate: BoolProperty(
        name="Accumulate",
        description=(
            "Keep building up the effect while the brush passes over the same spot. Off: one stroke never "
            "goes further than Strength"
        ),
        default=False,
    )
    use_auto_smooth: BoolProperty(
        name="Auto Smooth",
        description=(
            "Copy: even out the copied weights, so they change gradually instead of jumping at creases or "
            "hard edges"
        ),
        default=False,
    )
    auto_smooth: FloatProperty(
        name="Auto Smooth Intensity",
        description=(
            "How much the copied weights are evened out. 0.5 spreads a hard edge over about 3 edges, 1 over "
            "about 6"
        ),
        subtype='FACTOR',
        default=0.5,
        min=0.0,
        max=1.0,
    )

    sample_mode: EnumProperty(
        name="Sample",
        description="How weights are read from the target mesh",
        items=(
            ('SURFACE', "Nearest Surface",
             "Blend the weights at the nearest spot on the target's surface"),
            ('VERTEX', "Nearest Vertex",
             "Use the weights of the nearest target vertex"),
        ),
        default='SURFACE',
    )
    use_max_distance: BoolProperty(
        name="Limit Distance",
        description="Skip vertices that are farther from the target than Max Distance",
        default=False,
    )
    max_distance: FloatProperty(
        name="Max Distance",
        description="Vertices farther from the target than this are left alone",
        subtype='DISTANCE',
        default=0.05,
        min=0.0,
        soft_max=1.0,
    )
    skirt_auto: BoolProperty(
        name="Auto",
        description=(
            "Keep body weight only where the cloth would go into the body when Customize+ scales the butt and "
            "thighs, and hang the rest from the skirt bones. Off: set how much hangs from them by height"
        ),
        default=True,
    )
    skirt_blend_start: FloatProperty(
        name="Blend Start",
        description=(
            "Height above the hips where the skirt bones start to take over. Nothing above it gets skirt weights"
        ),
        subtype='DISTANCE',
        default=0.0,
        min=-0.5,
        soft_min=-0.2,
        soft_max=0.5,
        precision=3,
    )
    skirt_blend_length: FloatProperty(
        name="Blend Length",
        description="How far below Blend Start the skirt bones take over fully",
        subtype='DISTANCE',
        default=0.40,
        min=0.001,
        soft_max=1.0,
        precision=3,
    )
    skirt_skin_weight: FloatProperty(
        name="Skin Weight",
        description=(
            "How much body weight to keep where the cloth touches the body, so it still follows the thighs and "
            "butt when they're scaled (Customize+). 0 keeps none there, but the top of the skirt still blends from "
            "the body over Blend Length; set Blend Length to its lowest to hang it all from the skirt bones"
        ),
        subtype='FACTOR',
        default=1.0,
        min=0.0,
        max=1.0,
    )
    skirt_skin_distance: FloatProperty(
        name="Skin Distance",
        description="Skin Weight fades out to nothing at this distance from the body",
        subtype='DISTANCE',
        default=0.07,
        min=0.0,
        soft_max=0.3,
        precision=3,
    )
    skirt_body_weight: FloatProperty(
        name="Body Weight",
        description=(
            "Body weight kept all over the skirt, so it also follows the legs a little instead of only swinging"
        ),
        subtype='FACTOR',
        default=0.0,
        min=0.0,
        max=1.0,
    )
    skirt_spread: FloatProperty(
        name="Spread",
        description=(
            "How far each chain of skirt bones reaches sideways. 1: each spot follows only the two chains "
            "beside it. Higher blends in more neighbors"
        ),
        default=1.5,
        min=1.0,
        max=2.0,
    )
    skirt_joint_blend: FloatProperty(
        name="Joint Blend",
        description="How smoothly the skirt bones blend into each other at their joints. Higher: softer bends",
        subtype='DISTANCE',
        default=0.10,
        min=0.0,
        soft_max=0.3,
        precision=3,
    )
    skirt_max_groups: IntProperty(
        name="Max Groups",
        description="Most bones a vertex can follow; the smallest weights are dropped. FFXIV allows 8",
        default=8,
        min=1,
        max=32,
        soft_max=8,
    )
    skirt_apply_to_selected: BoolProperty(
        name="Apply to All Selected",
        description="Give skirt weights to every selected mesh, not only the active one",
        default=False,
    )
    heels_ankle_height: FloatProperty(
        name="Ankle Height",
        description=(
            "Height above the ankle joint where the calf and the ankle share the weight half and half. Below "
            "the blend, the foot follows the ankle only"
        ),
        subtype='DISTANCE',
        default=0.02,
        min=-0.2,
        soft_min=-0.05,
        soft_max=0.15,
        precision=3,
    )
    heels_ankle_blend: FloatProperty(
        name="Ankle Blend",
        description="Height over which the calf hands over to the ankle. Higher: a softer change",
        subtype='DISTANCE',
        default=0.12,
        min=0.001,
        soft_max=0.4,
        precision=3,
    )
    heels_toe_bend: FloatProperty(
        name="Toe Bend",
        description=(
            "How much the toes bend at the ball of the foot, for flat shoes and boots. 0: the whole foot stays "
            "stiff, as high heels need"
        ),
        subtype='FACTOR',
        default=0.0,
        min=0.0,
        max=1.0,
    )
    heels_apply_to_selected: BoolProperty(
        name="Apply to All Selected",
        description="Give heel weights to every selected mesh, not only the active one",
        default=False,
    )
    hair_race: EnumProperty(
        name="Race",
        description="The race and gender the hair is for. This decides its hair skeletons and head shape",
        items=HAIR_RACES,
        default='c0201',
    )
    hair_skeleton_mode: EnumProperty(
        name="Skeleton",
        description="Which hair skeleton the hair uses. In the game, the hair's EST entry picks it",
        items=(
            ('AUTO', "Best Match",
             "Use the race's hair skeleton that fits the hair best"),
            ('PICK', "Pick", "Use the EST entry picked below. Type its number, or search by number or by the "
                             "game's hairstyles that use it"),
            ('CUSTOM', "Own Skeleton", "Build bone chains from the hair's shape, as its own hair skeleton. Instant "
                                       "Edit's export writes the skeleton and its physics"),
        ),
        default='AUTO',
    )
    hair_skeleton: IntProperty(
        name="Hair Skeleton",
        description="The hair skeleton to use, which is also the hair's EST entry. 0: only the body's own hair bones",
        default=0,
        min=0,
        max=9999,
    )
    hair_hang_start: FloatProperty(
        name="Hang Start",
        description=(
            "Hair closer to the scalp than this moves with the head only. Farther out, more and more of it "
            "hangs from the hair bones"
        ),
        subtype='DISTANCE',
        default=0.025,
        min=0.0,
        soft_max=0.1,
        precision=3,
    )
    hair_hang_length: FloatProperty(
        name="Hang Length",
        description="How far past Hang Start most of the hair hangs from the hair bones. Higher: a softer change",
        subtype='DISTANCE',
        default=0.07,
        min=0.005,
        soft_max=0.3,
        precision=3,
    )
    hair_neck_weight: FloatProperty(
        name="Neck Weight",
        description=(
            "How much hair below the head follows the neck and upper back, so it turns less with the head and "
            "stays out of the neck"
        ),
        subtype='FACTOR',
        default=0.3,
        min=0.0,
        max=1.0,
    )
    hair_type: EnumProperty(
        name="Hair Type",
        description="How the hair behind the head is built into chains. Used when the chains are built",
        items=(
            ('LOOSE', "Loose", "Hair down the back gets Back Chains chains side by side"),
            ('PONYTAIL', "Ponytail",
             "All hair behind the head is tied into one tail with Ponytail Chains chains side by side, which the "
             "game swings as one and doesn't hold to the back. Side hair and bangs as with Loose"),
        ),
        default='LOOSE',
    )
    hair_back_chains: IntProperty(
        name="Back Chains",
        description="How many chains the hair down the back gets, side by side across it. Used when the chains are built",
        default=2,
        min=hairrig.COUNT_RANGES["back"][0],
        max=hairrig.COUNT_RANGES["back"][1],
    )
    hair_ponytail_chains: IntProperty(
        name="Ponytail Chains",
        description="How many chains the tied tail gets, side by side across it. Used when the chains are built",
        default=2,
        min=hairrig.COUNT_RANGES["ponytail"][0],
        max=hairrig.COUNT_RANGES["ponytail"][1],
    )
    hair_side_chains_left: IntProperty(
        name="Left Side Chains",
        description=(
            "How many chains the side hair on the character's left gets, from the front back. Used when the chains "
            "are built"
        ),
        default=2,
        min=hairrig.COUNT_RANGES["left"][0],
        max=hairrig.COUNT_RANGES["left"][1],
    )
    hair_side_chains_right: IntProperty(
        name="Right Side Chains",
        description=(
            "How many chains the side hair on the character's right gets, from the front back. Used when the chains "
            "are built"
        ),
        default=2,
        min=hairrig.COUNT_RANGES["right"][0],
        max=hairrig.COUNT_RANGES["right"][1],
    )
    hair_bang_chains: IntProperty(
        name="Bang Chains",
        description=(
            "How many chains the bangs get, side by side across the front. On short hair (hardly any of it hangs "
            "below the chin), the chains all around the head. Used when the chains are built"
        ),
        default=2,
        min=hairrig.COUNT_RANGES["bangs"][0],
        max=hairrig.COUNT_RANGES["bangs"][1],
    )
    hair_bun_chains: IntProperty(
        name="Bun Chains",
        description=(
            "How many chains a bun or topknot standing on the head gets, one per bun, largest first. Its whole mass "
            "follows its chain, so it can wobble. Used when the chains are built"
        ),
        default=0,
        min=hairrig.COUNT_RANGES["bun"][0],
        max=hairrig.COUNT_RANGES["bun"][1],
    )
    hair_chain_spacing: FloatProperty(
        name="Chain Spacing",
        description=(
            "How wide a chain's share of the hair is when Detect counts the chains an area gets"
        ),
        subtype='DISTANCE',
        default=hairrig.CHAIN_SPACING,
        min=0.02,
        soft_max=0.15,
        precision=3,
    )
    hair_chain_stretch: FloatProperty(
        name="Chain Stretch",
        description=(
            "For hair longer than its chain of bones. 0: bend only at the bones' own joints. Toward 1: bend "
            "evenly along the whole length instead of swinging from the last bone"
        ),
        subtype='FACTOR',
        default=0.5,
        min=0.0,
        max=1.0,
    )
    hair_joint_blend: FloatProperty(
        name="Joint Blend",
        description=(
            "How smoothly the hair bones blend into each other at their joints. Higher: softer bends. With the "
            "hair's own skeleton, at most the length of the shorter bone at each joint"
        ),
        subtype='DISTANCE',
        default=0.30,
        min=0.0,
        soft_max=0.5,
        precision=3,
    )
    hair_layer_range: FloatProperty(
        name="Layer Range",
        description=(
            "Layers of hair lying this close on each other (and on the hair's parts weighted before) get the "
            "same weights, so they move together and don't pass through each other. 0: each layer weighted "
            "on its own"
        ),
        subtype='DISTANCE',
        default=0.01,
        min=0.0,
        soft_max=0.03,
        precision=3,
    )
    hair_ears: BoolProperty(
        name="Ears",
        description=(
            "Miqo'te only: cat ears in the hair move with the ear bones, like the game's Miqo'te hair. "
            "Hair without ears isn't affected"
        ),
        default=True,
    )
    hair_max_groups: IntProperty(
        name="Max Groups",
        description="Most bones a vertex can follow; the smallest weights are dropped. FFXIV allows 8",
        default=8,
        min=1,
        max=32,
        soft_max=8,
    )
    hair_apply_to_selected: BoolProperty(
        name="Apply to All Selected",
        description="Treat all selected meshes as one hair: find one skeleton for all of them and weight each",
        default=False,
    )
    face_source: EnumProperty(
        name="Game Face",
        description="Which game face the custom face replaces. It gets that face's weights and bones",
        items=(
            ('DETECT', "Detect",
             "Find the game face on its own, from names like c0801f0002 or else from the face's shape. The "
             "result is shown below"),
            ('PICK', "Pick", "Use the race and face picked below"),
        ),
        default='DETECT',
    )
    face_race: EnumProperty(
        name="Race",
        description="The race and gender of the game face being replaced",
        items=FACE_RACES,
        default='c0201',
    )
    face_number: IntProperty(
        name="Face",
        description="The number of the game face being replaced (f0001 is 1)",
        default=1,
        min=1,
        max=9999,
    )
    # The game face Detect found last (race code and number, "c0801 2"), shown on the Face panel.
    face_found: StringProperty(default="", options={'HIDDEN'})
    face_close_eyes: BoolProperty(
        name="Close Eyes",
        description=(
            "Make the lids just meet in the game's Shut Eyes expression, neither stopping short nor sliding past "
            "each other, even when the eyes are bigger or smaller than the game's"
        ),
        default=True,
    )
    face_match_neck: BoolProperty(
        name="Match Neck",
        description="Copy the game's neck edge onto the face, so no seam shows where the face meets the body",
        default=True,
    )
    face_lash_lift: FloatProperty(
        name="Lash Lift",
        description=(
            "How far out from the lid Snap Lashes puts the lash roots. Raise it if the lid pokes through the "
            "lashes"
        ),
        subtype='DISTANCE',
        default=0.0,
        soft_min=-0.001,
        soft_max=0.002,
        precision=4,
    )
    face_max_groups: IntProperty(
        name="Max Groups",
        description="Most bones a vertex can follow; the smallest weights are dropped. FFXIV allows 8",
        default=8,
        min=1,
        max=32,
        soft_max=8,
    )
    # The meshes Face Weights, the repairs, the brush and the Test Poses work on (Face Weights' Meshes). Each picker and
    # list is what its meshes are; the lists take any number of meshes.
    face_skin: PointerProperty(
        name="Face",
        description=(
            "The face: the mesh with the skin, lips and neck opening. Its loose parts inside the mouth (a mouth "
            "socket, teeth) are found by themselves"
        ),
        type=bpy.types.Object,
        poll=_poll_mesh,
    )
    face_eyeballs: PointerProperty(
        name="Eyeballs",
        description="The eyeballs, which follow the eyeball bones. The eye openings and lids are measured against them",
        type=bpy.types.Object,
        poll=_poll_mesh,
    )
    face_lashes: CollectionProperty(type=FacePart)
    face_add_lash: PointerProperty(
        name="Lashes",
        description="Add a mesh with lashes (or tear lines over the eyes): it follows the lids",
        type=bpy.types.Object,
        poll=_poll_mesh,
        update=_adder("face_lashes", "face_add_lash"),
    )
    face_mouth_parts: CollectionProperty(type=FacePart)
    face_add_mouth: PointerProperty(
        name="Mouth",
        description=(
            "Add a mesh with what's inside the mouth: teeth and gums, the tongue, the mouth's socket, a tongue "
            "piercing. Each of its parts is told apart by its shape and weighted as that. Loose parts of the Face "
            "inside the mouth are found by themselves"
        ),
        type=bpy.types.Object,
        poll=_poll_mesh,
        update=_adder("face_mouth_parts", "face_add_mouth"),
    )
    face_others: CollectionProperty(type=FacePart)
    face_add_other: PointerProperty(
        name="Other Parts",
        description=(
            "Add another part of the face: brows, makeup, piercings, horns, ears, beards. Each is weighted by what it "
            "is and where it sits"
        ),
        type=bpy.types.Object,
        poll=_poll_mesh,
        update=_adder("face_others", "face_add_other"),
    )
    earring_race: EnumProperty(
        name="Race",
        description="The race the earrings are for. This decides where the earlobes are",
        items=EARRING_RACES,
    )
    earring_bones: IntProperty(
        name="Bones per Side",
        description=(
            "How many earring bones each earring hangs from. 1: it swings as one stiff piece. More: it also bends, "
            "the bones sharing its length"
        ),
        default=5,
        min=1,
        max=5,
    )
    earring_use_joints: BoolProperty(
        name="Split at Joints",
        description=(
            "For earrings made of separate pieces (hook, rings, beads, pendant): each piece moves whole, and the "
            "earring bends only where they meet. Off, or for earrings in one piece: the bones share the length evenly"
        ),
        default=True,
    )
    earring_brush_bone: EnumProperty(
        name="Bone",
        description="Which earring bone the brush paints",
        items=(
            ('AUTO', "Auto", "Paint toward the weights Earring Weights gives"),
            ('A', "A", "Paint the top bone, at the earlobe (of the side painted)"),
            ('B', "B", "Paint the second bone (of the side painted)"),
            ('C', "C", "Paint the third bone (of the side painted)"),
            ('D', "D", "Paint the fourth bone (of the side painted)"),
            ('E', "E", "Paint the lowest bone (of the side painted)"),
        ),
        default='AUTO',
    )
    smooth_reach: FloatProperty(
        name="Reach",
        description=(
            "How far around each vertex the weights are averaged. Small: gentle, like Blender's Smooth brush. "
            "Large: evens out a wide area"
        ),
        subtype='DISTANCE',
        default=0.02,
        min=0.0005,
        soft_max=0.2,
        max=1.0,
        precision=3,
    )
    smooth_merge_range: FloatProperty(
        name="Merge Range",
        description=(
            "Surfaces closer than this are held together across the gap, as if merged, so they move together "
            "(sleeves, layers, belt loops). 0: only vertices at the exact same spot"
        ),
        subtype='DISTANCE',
        default=0.002,
        min=0.0,
        soft_max=0.02,
        precision=4,
    )
    smooth_use_folds: BoolProperty(
        name="Join Folds",
        description=(
            "Also hold together the layers of one part that lie on each other: a hem or cuff folded back, a "
            "lining. Off: only separate parts are held together, so lips and eyelids that touch can open"
        ),
        default=True,
    )
    smooth_max_groups: IntProperty(
        name="Max Groups",
        description="Most bones a vertex can follow; the smallest weights are dropped. FFXIV allows 8",
        default=8,
        min=1,
        max=32,
        soft_max=8,
    )
    connect_distance: FloatProperty(
        name="Distance",
        description=(
            "Vertices this close to a bigger part take its weights. A part that comes no closer to a bigger one "
            "isn't connected"
        ),
        subtype='DISTANCE',
        default=0.005,
        min=0.0,
        soft_max=0.05,
        precision=4,
    )
    connect_blend: FloatProperty(
        name="Blend",
        description=(
            "Farther than Distance, vertices blend back to their own weights over this much more. Larger: more "
            "of a part that stands off (a flap, a buckle) moves with what it lies on"
        ),
        subtype='DISTANCE',
        default=0.02,
        min=0.0,
        soft_max=0.1,
        precision=3,
    )
    connect_max_groups: IntProperty(
        name="Max Groups",
        description="Most bones a vertex can follow; the smallest weights are dropped. FFXIV allows 8",
        default=8,
        min=1,
        max=32,
        soft_max=8,
    )
    use_fade_unmatched: BoolProperty(
        name="Fade Unmatched Groups",
        description=(
            "All Groups: also fade out groups the target doesn't have, so painted vertices get exactly the "
            "target's weights. Locked groups are never changed"
        ),
        default=True,
    )
    use_bones_only: BoolProperty(
        name="Deform Bones Only",
        description=(
            "All Groups: only copy the vertex groups of bones. Other groups, like masks for shape keys or "
            "physics, are left alone"
        ),
        default=True,
    )


class HairWeightsState(bpy.types.PropertyGroup):
    """What Hair Weights gave a hair (Object.magic_fit_hair): the brush paints with the same skeleton."""
    race: StringProperty(
        name="Race",
        description="The race the hair got its weights for",
        default="",
    )
    skeleton: IntProperty(
        name="Hair Skeleton",
        description="The hair skeleton (EST entry) the hair got its weights with. -1: none yet",
        default=-1,
        min=-1,
    )
    matches: StringProperty(
        name="Best Matches",
        description="The hair skeletons that fit the hair best, best first (number:score)",
        default="",
    )
    custom: BoolProperty(
        name="Own Skeleton",
        description="The hair uses its own skeleton, built by Hair Weights",
        default=False,
    )


_HAIR_RIG_KIND_DESCRIPTIONS = {
    "bangs": "Short hair over the forehead",
    "side": "Hair at the sides of the face",
    "back": "Hair down the back",
    "ponytail": "A long lock tied together, such as a ponytail or braid",
    "bun": "A bun or topknot standing on the head, which follows the chain whole",
}
HAIR_RIG_KINDS = tuple((kind, kind.capitalize(), _HAIR_RIG_KIND_DESCRIPTIONS[kind]) for kind in hairrig.KINDS)


def _hair_rig_kind_changed(self, _context):
    # A chain without bones is being filled in (hairrig._fill_state sets the kind first): that writes it all once.
    if not self.bones:
        return
    hairrig.write_rig_property(self.id_data)
    hairview.color_bones(self.id_data)
    hairview.redraw_views()


def _hair_rig_active_changed(_self, _context):
    # Show Chains tints the picked chain stronger; picking one sends no depsgraph update.
    hairview.redraw_views()


class HairRigChain(bpy.types.PropertyGroup):
    """A chain of the hair's own skeleton (Object.magic_fit_hair_rig): its kind and bones, root to tip,
    whether it is light (`hairrig.Lock`; not shown and not in xiv_hair_rig, it only changes the weights), and a
    planned chain's sheet and order (`hairrig.ChainPlan`; not shown, written to xiv_hair_rig)."""
    kind: EnumProperty(
        name="Kind",
        description="How the game swings this chain",
        items=HAIR_RIG_KINDS,
        default='back',
        update=_hair_rig_kind_changed,
    )
    bones: StringProperty(
        name="Bones",
        description="The chain's bones, root to tip, separated by commas",
        default="",
    )
    light: BoolProperty(
        name="Light",
        description="The chain's lock stands off the cap rather than leaving the scalp at the hairline",
        default=False,
    )
    sheet: IntProperty(
        name="Sheet",
        description=(
            "The area of hair the chain was planned in (from 0; -1: a chain the user added). Not shown; written "
            "to xiv_hair_rig"
        ),
        default=-1,
    )
    order: IntProperty(
        name="Order",
        description=(
            "The chain's place among its sheet's chains (from 0; -1: a chain the user added). Not shown; written to "
            "xiv_hair_rig"
        ),
        default=-1,
    )


class HairRigState(bpy.types.PropertyGroup):
    """The hair's own skeleton on an armature (Object.magic_fit_hair_rig), written to its xiv_hair_rig
    property after every change."""
    race: StringProperty(
        name="Race",
        description="The race the skeleton was made for",
        default="",
    )
    chains: CollectionProperty(type=HairRigChain)
    active: IntProperty(
        name="Active Chain",
        description="The chain selected in the list",
        default=0,
        min=0,
        update=_hair_rig_active_changed,
    )
    bones_hash: StringProperty(
        name="Bones Hash",
        description="A hash of the hair's bones as Hair Weights left them, to tell whether they were edited since",
        default="",
    )
    cap_depth: FloatProperty(
        name="Cap Depth",
        description="How far the hair's cap lies off the head, measured when the chains were built (-1: unknown)",
        subtype='DISTANCE',
        default=-1.0,
    )


class BodyFitBrushSettings(bpy.types.PropertyGroup):
    # The body itself is the shared one (`Scene.magic_fit.target`).
    mode: EnumProperty(
        name="Mode",
        description="Which way the brush moves the mesh",
        items=(
            ('PUSH', "Push Out",
             "Push the mesh out where it's inside the body or closer than Offset (Ctrl: Tighten)"),
            ('TIGHTEN', "Tighten",
             "Pull the mesh in where it floats farther out than Offset (Ctrl: Push Out)"),
            ('FIT', "Fit", "Move the mesh to Offset from either side"),
        ),
        default='FIT',
    )
    offset: FloatProperty(
        name="Offset",
        description="Gap to keep between the body and the mesh's innermost layer",
        subtype='DISTANCE',
        default=0.001,
        min=0.0,
        soft_max=0.05,
        precision=4,
    )

    radius: IntProperty(
        name="Radius",
        description="Radius of the brush in pixels (F)",
        subtype='PIXEL',
        default=60,
        min=1,
        max=5000,
        soft_max=500,
    )
    strength: FloatProperty(
        name="Strength",
        description="How far each dab moves the mesh toward its goal (Shift F)",
        subtype='FACTOR',
        default=0.5,
        min=0.0,
        max=1.0,
    )
    use_pressure_radius: BoolProperty(
        name="Radius Pressure",
        description="Scale the radius with tablet pressure",
        default=False,
    )
    use_pressure_strength: BoolProperty(
        name="Strength Pressure",
        description="Scale the strength with tablet pressure",
        default=True,
    )
    falloff: EnumProperty(
        name="Falloff",
        description="How the strength fades from the brush center to its edge",
        items=FALLOFF_ITEMS,
        default='SMOOTH',
    )
    spacing: IntProperty(
        name="Spacing",
        description="Distance between brush dabs, as a percentage of the radius",
        subtype='PERCENTAGE',
        default=15,
        min=1,
        max=100,
    )
    use_auto_smooth: BoolProperty(
        name="Auto Smooth",
        description=(
            "Smooth the mesh under the brush as you go, so it doesn't get bumpy. Layers keep their thickness. "
            "High values also soften small details"
        ),
        default=True,
    )
    auto_smooth: FloatProperty(
        name="Auto Smooth Intensity",
        description="How strongly each dab smooths the mesh under the brush",
        subtype='FACTOR',
        default=0.5,
        min=0.0,
        max=1.0,
    )

    layer_radius: FloatProperty(
        name="Keep Together",
        description=(
            "Layers, folds and details closer together than this move as one piece and keep their shape. "
            "Larger keeps bigger folds intact, but makes the brush less precise. In tight spots like between "
            "the thighs, a few millimetres fits every vertex on its own"
        ),
        subtype='DISTANCE',
        default=0.02,
        min=0.0001,
        soft_max=0.1,
    )
    seam_distance: FloatProperty(
        name="Seam Distance",
        description=(
            "Vertices closer together than this always move together, even across parts and objects, so "
            "seams stay closed. The mesh isn't merged"
        ),
        subtype='DISTANCE',
        default=0.0001,
        min=0.0,
        soft_max=0.001,
        precision=5,
    )
    use_max_distance: BoolProperty(
        name="Limit Distance",
        description="Tighten and Fit leave parts alone that are farther from the body than Max Distance",
        default=True,
    )
    max_distance: FloatProperty(
        name="Max Distance",
        description="Parts farther from the body than this count as loose (skirts, capes...) and aren't pulled in",
        subtype='DISTANCE',
        default=0.05,
        min=0.0,
        soft_max=0.5,
    )
    use_selected_only: BoolProperty(
        name="Selected Only",
        description="Only move selected vertices (hidden vertices are never moved)",
        default=False,
    )
    use_fade: BoolProperty(
        name="Fade at Hidden",
        description=(
            "Fade the brush out toward hidden vertices (and unselected ones with Selected Only), so the part "
            "you fit stays joined to them instead of pulling away at their edge"
        ),
        default=True,
    )
    fade_distance: FloatProperty(
        name="Fade Distance",
        description="How far from hidden vertices, along the mesh, the brush reaches full strength again",
        subtype='DISTANCE',
        default=0.02,
        min=0.0001,
        soft_max=0.1,
    )

    # Resize: the From shape is the From body, the To shape the To body (or the From body again); with
    # Use Shapekeys, each with one of its shape keys.
    resize_from_object: PointerProperty(
        name="From Body",
        description="The body the meshes fit now",
        type=bpy.types.Object,
        poll=_poll_mesh,
        update=_resize_body_changed,
    )
    resize_use_keys: BoolProperty(
        name="Use Shapekeys",
        description=(
            "Resize from or to shape keys of the bodies (picked below), like the Mannequin's Rue key. Off: use "
            "the bodies as they look now"
        ),
        get=_get_use_keys,
        set=_set_use_keys,
    )
    # Use Shapekeys as set: 0 or 1, or -1 where it never was (then it's on where a key is picked, as in
    # files from before it).
    resize_use_keys_state: IntProperty(default=-1, min=-1, max=1, options={'HIDDEN'})
    resize_from_key: StringProperty(
        name="From Shapekey",
        description="The From body's shape key the meshes fit now. Empty or Basis: the body as it looks now",
    )
    resize_to_object: PointerProperty(
        name="To Body",
        description=(
            "The body to fit the meshes to: a copy of the From body in another shape, or another body, matched "
            "to it as Match By says. Empty: the From body"
        ),
        type=bpy.types.Object,
        poll=_poll_mesh,
        update=_resize_to_changed,
    )
    # Or the To Body comes from a file listed in the preferences' Resize Bodies (see filebodies): the file's absolute
    # path, and which of its bodies (filebodies.SHOWN, else a whole-body mesh's name in the file). Set the body
    # first: the path's update lists its sizes.
    resize_to_file: StringProperty(
        name="To Body File",
        description="The file the To Body comes from, appended only while Resize runs",
        subtype='FILE_PATH',
        update=_resize_to_file_changed,
    )
    resize_to_file_body: StringProperty(name="To Body in the File")
    resize_match: EnumProperty(
        name="Match By",
        description="How to tell which spot of the To body each spot of the From body is, when they're different meshes",
        items=(
            ('AUTO', "Auto",
             "By vertices when the To body is a copy of the From body, else by UV map when the bodies share a "
             "layout, else by shape"),
            ('VERTICES', "Vertices",
             "Vertex by vertex: the To body is a copy of the From body in another shape"),
            ('UV', "UV Map",
             "By the UV maps, for bodies made for the same skin textures, like RueXB and Rue"),
            ('SHAPE', "Shape",
             "By shape, for bodies of any kind lying on each other, like an outfit's own body from another game "
             "lined up on the Mannequin: each spot goes to the closest spot of the To body. Hands, feet and "
             "heads follow the rest"),
        ),
        default='AUTO',
    )
    resize_to_key: StringProperty(
        name="To Shapekey",
        description="The shape key to fit the meshes to. Empty or Basis: the body as it looks now",
    )
    # Match Sliders sets the From body's sliders to this body's shape.
    resize_slider_body: PointerProperty(
        name="Mod Body",
        description=(
            "A body imported from a mod, lying on the From body: Match Sliders sets the From body's sliders "
            "(like Squeeze, Squish or Push-Up) to its shape. The From body's sizes must be the mod's already"
        ),
        type=bpy.types.Object,
        poll=_poll_mesh,
    )
    # Sizes: the To shape is the To body (or the From body) at the sizes picked, its drivers worked out without
    # switching anything (see sizing).
    resize_use_sizes: BoolProperty(
        name="Sizes",
        description=(
            "Resize to other sizes of the body, picked below: the settings its shape keys follow, like a devkit's "
            "chest size or Rue, without switching the devkit, or its keys where nothing drives them. Turned on, it "
            "starts from the sizes the body shows now"
        ),
        default=False,
        update=_use_sizes_changed,
    )
    resize_sizes: CollectionProperty(type=SizeSetting)
    # Why some of the body's settings can't be listed (its script isn't running).
    resize_sizes_problem: StringProperty(options={'HIDDEN'})
    resize_radius: FloatProperty(
        name="Smoothing",
        description=(
            "How much the body's change is smoothed out. Smaller keeps small details like the navel, but "
            "clothing over deep creases (under large breasts) can fold"
        ),
        subtype='DISTANCE',
        default=0.01,
        min=0.001,
        soft_max=0.05,
        precision=3,
    )
    resize_bridge: FloatProperty(
        name="Bridge Creases",
        description=(
            "Let clothing span creases of the body, like the cleavage and under the breasts, instead of sinking "
            "into them. Larger spans wider creases. 0: follow the skin everywhere"
        ),
        subtype='DISTANCE',
        default=0.08,
        min=0.0,
        soft_max=0.2,
        precision=3,
    )
    resize_rigid_size: FloatProperty(
        name="Rigid Parts",
        description=(
            "Separate parts smaller than this, like rings, studs, buttons and buckles, move as one piece "
            "without changing shape; those lying on the body grow or shrink with it. 0: none"
        ),
        subtype='DISTANCE',
        default=0.04,
        min=0.0,
        soft_max=0.2,
        precision=3,
    )
    resize_keep_close: BoolProperty(
        name="Keep Close",
        description=(
            "Afterwards, move clothing that ended up floating off the new body or sinking into it back to its "
            "old distance from the skin, and keep clothing hanging off the body between two places it's held at "
            "(a bar between the cups) stretched between them"
        ),
        default=True,
    )
    resize_key_name: StringProperty(
        name="Key Name",
        description="Name of the shape key added to each mesh. Empty: named after the To shape",
    )

    # Line Up lines the selected model up with the shared body, or hair up on a head of its own.
    lineup_mode: EnumProperty(
        name="Line Up",
        description="What to line up",
        items=(
            ('OUTFIT', "Outfit", "Line a model or outfit up with the body, such as the devkit's Mannequin"),
            ('HAIR', "Hair", "Line hair up on a head: the skin of the face model, its 0.0 mesh"),
        ),
        default='OUTFIT',
    )
    lineup_head: PointerProperty(
        name="Head",
        description=(
            "The head hair is lined up on: the skin of the face model, its 0.0 mesh (like "
            "'c0201f0001_fac Part 0.0')"
        ),
        type=bpy.types.Object,
        poll=_poll_mesh,
    )
    lineup_push_out: BoolProperty(
        name="Push Out",
        description=(
            "Then push the hair out where it's inside the head, the hair over it rising along, so it clears the "
            "scalp and its layers keep their distance. Off: only scale and move it"
        ),
        default=True,
    )
    lineup_distance: FloatProperty(
        name="Distance",
        description="How far the hair's innermost layer stays off the scalp",
        subtype='DISTANCE',
        default=0.002,
        min=0.0,
        soft_max=0.01,
        precision=4,
    )
    lineup_stretch: BoolProperty(
        name="Stretch Limbs",
        description=(
            "Stretch the arms and legs lengthwise so the model's joints land on the body's. Off: keep the "
            "model's own limb lengths and only turn the limbs"
        ),
        default=False,
    )
    lineup_fit_shape: BoolProperty(
        name="Fit Shape",
        description=(
            "Then scale, turn and move each bone of the model a little, so its surface lies on the body's where "
            "the two are close. Off: keep the model's own shape"
        ),
        default=True,
    )
    lineup_use_source_body: BoolProperty(
        name="Use Source Body",
        description=(
            "Fit the clothes around the body they were made for, when that body is listed in Magic Fit's "
            "preferences: they keep the room they had on it. Off: fit the model's own surface to the body"
        ),
        default=True,
    )


class TextureRelaxBrushSettings(bpy.types.PropertyGroup):
    boundary: EnumProperty(
        name="Open Edges",
        description="What vertices on an open edge of the mesh do (a border, not a UV seam)",
        items=(
            ('SLIDE', "Slide", "Slide along the edge, keeping its shape"),
            ('FREE', "Free", "Move freely, so the outline can shrink or grow"),
            ('FIXED', "Keep", "Stay where they are"),
        ),
        default='SLIDE',
    )

    radius: IntProperty(
        name="Radius",
        description="Radius of the brush in pixels (F)",
        subtype='PIXEL',
        default=60,
        min=1,
        max=5000,
        soft_max=500,
    )
    strength: FloatProperty(
        name="Strength",
        description="How far each dab evens out the texture (Shift F)",
        subtype='FACTOR',
        default=0.5,
        min=0.0,
        max=1.0,
    )
    use_pressure_radius: BoolProperty(
        name="Radius Pressure",
        description="Scale the radius with tablet pressure",
        default=False,
    )
    use_pressure_strength: BoolProperty(
        name="Strength Pressure",
        description="Scale the strength with tablet pressure",
        default=True,
    )
    falloff: EnumProperty(
        name="Falloff",
        description="How the strength fades from the brush center to its edge",
        items=FALLOFF_ITEMS,
        default='SMOOTH',
    )
    spacing: IntProperty(
        name="Spacing",
        description="Distance between brush dabs, as a percentage of the radius",
        subtype='PERCENTAGE',
        default=15,
        min=1,
        max=100,
    )
    seam_distance: FloatProperty(
        name="Seam Distance",
        description=(
            "Vertices closer together than this always move together, even across parts and objects, so "
            "seams stay closed"
        ),
        subtype='DISTANCE',
        default=0.0001,
        min=0.0,
        soft_max=0.001,
        precision=5,
    )
    use_selected_only: BoolProperty(
        name="Selected Only",
        description="Only move selected vertices (hidden vertices are never moved)",
        default=False,
    )


def _clipping_style_changed(self, context):
    from . import clipping
    clipping.style_changed(self, context)


class FitMoveSettings(bpy.types.PropertyGroup):
    # Fit Move's and Fit Slide's. Proportional editing is Blender's own (`ToolSettings`): its toggle, size
    # and falloff.
    use_max_distance: BoolProperty(
        name="Limit Distance",
        description="Fit Slide only moves parts along that are farther from the body than Max Distance",
        default=True,
    )
    max_distance: FloatProperty(
        name="Max Distance",
        description=(
            "Parts farther from the body than this count as loose (skirts, capes...): they move along with "
            "the rest, without keeping their distance from the body"
        ),
        subtype='DISTANCE',
        default=0.05,
        min=0.0,
        soft_max=0.5,
    )
    use_fade: BoolProperty(
        name="Fade at Hidden",
        description=(
            "Keep vertices next to hidden ones in place and ease the move in from there, so what you move stays "
            "joined to the hidden parts"
        ),
        default=True,
    )
    fade_distance: FloatProperty(
        name="Fade Distance",
        description="How far from hidden vertices, along the mesh, the move reaches its full amount again",
        subtype='DISTANCE',
        default=0.02,
        min=0.0001,
        soft_max=0.1,
    )
    seam_distance: FloatProperty(
        name="Seam Distance",
        description=(
            "Vertices closer together than this always move together, even across parts and objects, so split "
            "seams stay closed, and proportional editing reaches across them. The mesh isn't merged"
        ),
        subtype='DISTANCE',
        default=0.0001,
        min=0.0,
        soft_max=0.001,
        precision=5,
    )


SQUISH_MODES = (
    ('PRESS', "Press",
     "Drag down to press the clothing in, up to take it out: each part goes along the skin under it, so curved "
     "clothing goes in all around"),
    ('MOVE', "Move", "Move the clothing one way, as Fit Move does"),
)


class SquishSettings(bpy.types.PropertyGroup):
    # Squish's own. The rest are Fit Move's (`FitMoveSettings`) and Blender's proportional editing.
    mode: EnumProperty(
        name="Mode",
        description="How a drag or G moves the clothing",
        items=SQUISH_MODES,
        default='PRESS',
    )
    body: PointerProperty(
        name="Body",
        description=(
            "The skin the clothing squishes: the body, or the skin parts of the model. Edit it together with "
            "the clothing"
        ),
        type=bpy.types.Object,
        poll=_poll_mesh,
    )
    bulge: FloatProperty(
        name="Bulge",
        description=(
            "How much of the volume that is pressed in comes out again around it: 1 keeps the body's volume, "
            "less flattens the bulge, more exaggerates it"
        ),
        default=1.0,
        min=0.0,
        soft_max=2.0,
        max=5.0,
    )
    bulge_width: FloatProperty(
        name="Bulge Width",
        description=(
            "How far around the pressed skin the bulge reaches. A narrow bulge is higher, a wide one lower: "
            "the volume is the same"
        ),
        subtype='DISTANCE',
        default=0.07,
        min=0.005,
        soft_max=0.15,
    )
    max_gap: FloatProperty(
        name="Max Gap",
        description=(
            "How far clothing may float over the skin and still take it along all the way. Clothing farther "
            "out takes it along less and less, and not at all at twice this"
        ),
        subtype='DISTANCE',
        default=0.03,
        min=0.001,
        soft_max=0.1,
    )


class CloseRipsSettings(bpy.types.PropertyGroup):
    max_gap: FloatProperty(
        name="Max Gap",
        description=(
            "How far apart the two sides of a rip may be. Open edges further apart than this aren't taken for a "
            "rip"
        ),
        subtype='DISTANCE',
        default=0.01,
        min=0.0001,
        soft_max=0.05,
    )
    spread: FloatProperty(
        name="Spread",
        description=(
            "How far along the mesh around a rip the vertices move along with its sides, less and less, so the "
            "surface stays smooth"
        ),
        subtype='DISTANCE',
        default=0.03,
        min=0.001,
        soft_max=0.2,
    )
    use_weld: BoolProperty(
        name="Weld",
        description=(
            "Also join the two sides into one piece, so they can't tear apart again: matched vertices are merged, "
            "and the coarser side's edges are split where the other side's vertices meet them"
        ),
        default=False,
    )


class RestoreSettings(bpy.types.PropertyGroup):
    use_shape: BoolProperty(
        name="Shape",
        description=(
            "Even out what the edits did to the mesh's rows, seams and layers: the shape they gave it stays, its "
            "vertices go back to how the snapshot has them laid out in it"
        ),
        default=True,
    )
    reach: FloatProperty(
        name="Reach",
        description=(
            "What counts as damage: bunched, shoved or zigzag rows up to about this wide go back to the "
            "snapshot's layout, a wider change stays as it is. The surface itself is kept more closely, down "
            "to about a third of this. Raise it for meshes with large faces"
        ),
        subtype='DISTANCE',
        default=0.02,
        min=0.001,
        soft_max=0.1,
    )
    layer_range: FloatProperty(
        name="Layer Distance",
        description=(
            "Layers this close to each other in the snapshot keep their distance from each other, so one that "
            "was pushed through another comes back out. 0 leaves layers to themselves"
        ),
        subtype='DISTANCE',
        default=0.005,
        min=0.0,
        soft_max=0.02,
    )
    use_normals: BoolProperty(
        name="Normals",
        description=(
            "Give the mesh the snapshot's custom normals back, turned with the surface: hand-made normals and "
            "hard edges that moving or merging vertices lost"
        ),
        default=True,
    )


class ClippingSettings(bpy.types.PropertyGroup):
    # Checked against the shared body (`Scene.magic_fit.target`).
    show: BoolProperty(
        name="Show Clipping",
        description=(
            "Mark where the meshes clip into the body, in their current pose. Checks the meshes being edited "
            "or painted, or the selected ones in Object and Pose Mode"
        ),
        default=False,
        update=_clipping_style_changed,
    )
    margin: FloatProperty(
        name="Margin",
        description="Also mark, more faintly, where the mesh is outside the body but closer than this",
        subtype='DISTANCE',
        default=0.0,
        min=0.0,
        soft_max=0.01,
        precision=4,
        update=_clipping_style_changed,
    )
    color: FloatVectorProperty(
        name="Color",
        description="Color and opacity of the clipping marks",
        subtype='COLOR_GAMMA',
        size=4,
        default=(1.0, 0.1, 0.85, 0.7),
        min=0.0,
        max=1.0,
        update=_clipping_style_changed,
    )
    show_in_front: BoolProperty(
        name="In Front",
        description=(
            "Show the marks through everything, like clipping of inner layers under outer ones or on the far "
            "side of the body"
        ),
        default=False,
        update=_clipping_style_changed,
    )


classes = (
    FacePart,
    SizeOption,
    SizeSetting,
    MagicFitSettings,
    HairWeightsState,
    HairRigChain,
    HairRigState,
    BodyFitBrushSettings,
    TextureRelaxBrushSettings,
    FitMoveSettings,
    SquishSettings,
    CloseRipsSettings,
    RestoreSettings,
    ClippingSettings,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.magic_fit = PointerProperty(type=MagicFitSettings)
    bpy.types.Scene.body_fit_brush = PointerProperty(type=BodyFitBrushSettings)
    bpy.types.Scene.texture_relax_brush = PointerProperty(type=TextureRelaxBrushSettings)
    bpy.types.Scene.fit_move = PointerProperty(type=FitMoveSettings)
    bpy.types.Scene.squish = PointerProperty(type=SquishSettings)
    bpy.types.Scene.close_rips = PointerProperty(type=CloseRipsSettings)
    bpy.types.Scene.magic_fit_restore = PointerProperty(type=RestoreSettings)
    # The mesh as it was when Take Snapshot was last used on the object (`restoring`).
    bpy.types.Object.magic_fit_snapshot = PointerProperty(
        name="Snapshot",
        description="The mesh as it was when its snapshot was taken, for Restore Structure",
        type=bpy.types.Mesh,
    )
    bpy.types.Scene.magic_fit_clipping = PointerProperty(type=ClippingSettings)
    bpy.types.Object.magic_fit_hair = PointerProperty(type=HairWeightsState)
    bpy.types.Object.magic_fit_hair_rig = PointerProperty(type=HairRigState)
    # Runtime only: off when a file opens (hairview).
    bpy.types.WindowManager.magic_fit_show_chains = BoolProperty(
        name="Show Chains",
        description="Draw the hair's chains in front and tint the hair by the chain that moves it",
        default=False,
        update=hairview.show_chains_changed,
    )


def unregister():
    del bpy.types.WindowManager.magic_fit_show_chains
    del bpy.types.Object.magic_fit_hair_rig
    del bpy.types.Object.magic_fit_hair
    del bpy.types.Scene.magic_fit_clipping
    del bpy.types.Object.magic_fit_snapshot
    del bpy.types.Scene.magic_fit_restore
    del bpy.types.Scene.close_rips
    del bpy.types.Scene.squish
    del bpy.types.Scene.fit_move
    del bpy.types.Scene.texture_relax_brush
    del bpy.types.Scene.body_fit_brush
    del bpy.types.Scene.magic_fit
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
