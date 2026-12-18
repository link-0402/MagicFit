# SPDX-License-Identifier: GPL-3.0-or-later

"""Face weights: giving custom faces, and what sits on them, the weights of FFXIV's face bones.

FFXIV moves faces with a face skeleton on top of the head bone (j_kao): three bones per eyelid
(j_f_mabup_* above, j_f_mabdn_* below) that turn about the eyeball's center when the eyes close, the
eyeballs (j_f_eyepuru_*), brows, cheeks, nose, the lips (j_f_ulip/umlip/uslip above, j_f_dlip/dmlip/
dslip below), the jaw (j_f_dago), gums and tongue. Every face of the game has its own face skeleton
(faceskeletontemplate.est picks it), and its own weights. Custom faces are nearly always new meshes
(denser, resculpted), so the weights can't be copied vertex by vertex.

Face Weights takes them from the game's face the custom face replaces (read from the user's game install,
see facedata):

- Eye openings, the lip line and the neck opening are found on both faces. An eye opening is where the
  eyeball shows through the lids seen from the front; its top and bottom edges are the lid margins. The
  lip line is the crease between the lips (the deepest line seen from the front). The neck ring is the
  bottom opening of the head.
- The custom face is warped onto the game's (a thin plate spline through the margins, the lip line, the
  neck ring and points away from them), so its lid margins and lip line land on the game's.
- Each vertex takes the weights of the closest point of the game's face, never from the other side of
  an eye or of the mouth (upper lid vs lower lid, upper lip vs lower lip; the game's sides are known
  from its weights, the custom face's from where it lies around the margins and the lip line, spread a
  few millimetres inward along the surface), and preferably from a surface facing the same way: lips
  touch and the gums sit right behind them, so this keeps them apart.
- Around the eyes, where the custom face's mesh is finer than the game's, the lids' weights are smoothed: taken from
  the game's coarse triangles they bend at its edges, which would crease a finer lid as it closes.
- The eyes must be shut in the game's Shut Eyes expression (a face animation it holds for as long as the
  expression lasts, its lids turned about as far as at the blink's peak), with the lids just meeting there.
  The lids of a bigger eye may stop short: where the eyeball still shows, the lid weights are raised (fading
  out away from the margin) until it's covered, or until they can't go higher, which is reported. Lids that
  meet well before it (a smaller eye with the game's lid weights, and many of the game's own faces) slide on
  past each other and fold: they're lowered, a stretch of the lid at a time, so that the whole length of the
  eye meets as the expression is held without the lids pressing into each other (measured on both lids, as
  thick as they are), as far as the blink's peak still closes the eyes.
- The neck ring (where the face meets the body) must be exactly the game's, or a seam shows: its
  positions, normals and weights are copied from the game's face.

Other parts are weighted by what they are: eyeballs follow their eye bone; lashes (parts along a lid
margin, standing off the skin) take the weights of the skin where their roots sit on the lid, spread
smoothly along each strand, so they stay on the lid as it closes; parts lying on the skin (brows, makeup)
follow the skin under them; parts inside the mouth (teeth, tongue) take the game's mouth weights; other
parts (piercings, studs, horns) move as one piece with the skin they're attached to.

Like `painting`, nothing here depends on the 3D view.
"""

import math
import re

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import facedata, fitting, goals, hairing, painting, straighten
from .goals import DEFAULT_MAX_GROUPS, smoothstep

RACE_NAMES = hairing.RACE_NAMES
HEAD = "j_kao"
NECK = "j_kubi"
UPPER_BACK = "j_sebo_c"
SIDES = ("l", "r")
EYE_BONE = "j_f_eye_{:s}"
EYEBALL_BONE = "j_f_eyepuru_{:s}"
UPPER_LID = "j_f_mabup_"
LOWER_LID = "j_f_mabdn_"
LIP_BONES = ("j_f_ulip_01_l", "j_f_ulip_01_r", "j_f_dlip_01_l", "j_f_dlip_01_r")
UPPER_MOUTH = ("j_f_ulip", "j_f_umlip", "j_f_uslip", "j_f_hagukiup")
LOWER_MOUTH = ("j_f_dlip", "j_f_dmlip", "j_f_dslip", "j_f_dago", "j_f_hagukidn", "j_f_bero")
FACE_NAME = re.compile(r"c(\d{4})f(\d{4})", re.IGNORECASE)
# Poses of the game's face animations, kept at their peak (see facedata.POSES).
POSES = (
    ('BLINK', "Blink", "The game's blink, at its peak"),
    ('SHUT_EYES', "Shut Eyes", "The Shut Eyes expression (the Bow emote's face too): the eyes held shut, "
                               "the lids just meeting"),
    ('TALK', "Talk", "Mouth open, as when talking"),
    ('SHOUT', "Shout", "Mouth open, as when shouting"),
    ('ANGRY', "Angry", "The angry expression"),
    ('CLENCH', "Clench", "Teeth clenched"),
    ('OUCH', "Ouch", "The pained expression, mouth open"),
    ('DIE', "Die", "The expression when knocked out"),
    ('SALUTE', "Salute", "The salute expression"),
)
# The pose the eyes must be shut in, and the one that must close them at its peak too (see close_eyes).
SHUT_POSE = 'SHUT_EYES'
BLINK_POSE = 'BLINK'

# Side labels: which side of a feature a vertex is on, so it never takes weights from the other.
NEUTRAL, LEFT_UPPER, LEFT_LOWER, RIGHT_UPPER, RIGHT_LOWER, MOUTH_UPPER, MOUTH_LOWER = range(7)
OPPOSITE = {LEFT_UPPER: LEFT_LOWER, LEFT_LOWER: LEFT_UPPER, RIGHT_UPPER: RIGHT_LOWER,
            RIGHT_LOWER: RIGHT_UPPER, MOUTH_UPPER: MOUTH_LOWER, MOUTH_LOWER: MOUTH_UPPER}
EYE_LABELS = {"l": (LEFT_UPPER, LEFT_LOWER), "r": (RIGHT_UPPER, RIGHT_LOWER)}

# Frontal scans: rays along +Y (from the front) this far apart.
SCAN_STEP = 0.00025
# The eye scan reaches this much beyond the eyeball's radius around the eye bone, at least EYE_WINDOW.
EYE_WINDOW = (0.026, 0.02)
# Closure checks (the eyes in the Shut Eyes expression) cast rays only this far around the opening at rest (its lid
# margins), since closing lids only cover more of it; an opening found reaching that box's edge is scanned in full
# after all.
OPENING_MARGIN = 0.003
# The lip scan: half width and half height around the lip bones.
MOUTH_WINDOW = (0.032, 0.016)
# The lip line is where the surface lies deepest compared with its surroundings (a box this wide), within
# LIP_SEARCH above or below the lip bones; it ends where that dip is shallower than LIP_DEPTH, over gaps
# up to LIP_GAP.
LIP_BLUR = 0.005
LIP_SEARCH = 0.007
LIP_DEPTH = 0.0004
LIP_GAP = 0.0015
# A skin surface this far behind the eyeball's front doesn't cover it.
EYEBALL_TOLERANCE = 0.0002
# Lash lines are the lids' front edges, where the game's lashes grow: where a lid's rim, which faces the opening
# (down on the upper lid, up on the lower one), turns to face the front. Every LASH_EDGE_STEP along the margin,
# on the lid's section across it, the edge is the skin point lying farthest out in a direction LASH_EDGE_TILT
# (radians; upper lid, lower lid) from the front toward the opening: the rims of the game's faces face 45-65
# degrees from the front, the lids' fronts 15 degrees or less, so the edge is found between them, on thin lids
# and thick ones alike (these tilts put the game's lash roots closest to the edges: 0.2 mm median, all its faces).
# The section is followed from the margin over the rim until it turns back by LASH_EDGE_DROP (up the lid's front:
# not on to a brow or fold beyond), within LASH_EDGE_REACH of the margin (the game's edges lie up to 4 mm from
# their margins), and the edge is never past the margin into the opening (LASH_EDGE_BELOW). The edges found are
# smoothed along the lid over LASH_EDGE_MEDIAN samples.
LASH_EDGE_TILT = (math.radians(30.0), math.radians(20.0))
LASH_EDGE_STEP = 0.0005
LASH_EDGE_DROP = 0.0003
LASH_EDGE_REACH = 0.0045
LASH_EDGE_BELOW = 0.00025
LASH_EDGE_MEDIAN = 5
# Samples of each lid margin and of the lip line for the warp.
MARGIN_SAMPLES = 24
LIP_SAMPLES = 32
# Warp anchors: points of the game's face this far from every feature, about this far apart.
ANCHOR_CLEARANCE = 0.015
ANCHOR_SPACING = 0.012
ANCHOR_MAX_GAP = 0.01
WARP_REGULARIZATION = 1e-7
# Side labels: within this band above an upper margin (below a lower one, around the lip line) on the
# visible surface, spread this far along the surface into the sockets, and into the lips' inside.
SIDE_BAND = 0.006
SOCKET_REACH = 0.006
LIP_REACH = 0.004
# Mouth corners: this close to the ends of the lip line, upper and lower lips mix and nothing is labelled.
CORNER_GAP = 0.002
# A reference vertex is on a side when that side's bones have this much more weight than the other's.
SIDE_THRESHOLD = 0.05
# A reference surface facing away from a vertex costs this much extra distance per unit of (1 - cos);
# candidates are looked for this much farther than the nearest point, when the nearest faces away.
NORMAL_PENALTY = 0.002
NORMAL_SEARCH = 0.003
NORMAL_GOOD = 0.95
# Eyelid closing. Lids should meet in the Shut Eyes expression (SHUT_POSE), which the game holds with the lids
# turned about as far as at its blink's peak (91 to 102 % of it, 100 % on the median face skeleton); where the eye
# still shows there, lids are raised to overlap this much, a raise fading out over LID_FALLOFF from the margin,
# spread over LID_SMOOTH scan columns. Lids meeting more than CLOSE_SLACK of the pose's turn earlier slide on past
# each other and fold while it's held (smaller eyes given the game's big-eyed lid weights, and the game's own faces,
# which close their eyes a bit before it): they're lowered, a column at a time (see LidFit), then all of the eye's
# lid weights alike if the eye still closes that early. The blink's peak (BLINK_POSE) must close the eyes too, and
# closes them up to 7 % less than Shut Eyes on the game's faces: lids are raised for it, and lowered only as far as
# it allows. Since the game shows it for an instant, it may leave a slit up to BLINK_SLIT tall (a row of the scan),
# which the lashes hide: holding lids up for that made some lids meet a quarter of the turn early in Shut Eyes. At
# most LID_ROUNDS rounds; shares are found to CLOSE_PRECISION.
LID_OVERLAP = 0.0004
BLINK_SLIT = 0.0003
LID_FALLOFF = 0.012
LID_SMOOTH = 9
LID_ROUNDS = 5
CLOSE_SLACK = 0.05
CLOSE_PRECISION = 0.01
# Lids are fitted a column at a time across the eye (see LidFit), LID_COLUMN_STEP apart: each column's lid weights
# scaled so that its lids meet LID_MEET into Shut Eyes, or later, by its end, where that would press them into each
# other there (the rays see lids LID_CLEARANCE apart as touching: they're that far apart at most between rays, and
# the lids' triangles slant), and at the blink's peak leave a slit of at most LID_SLIT (a row of the closure scans);
# smoothed along the lid (a Gaussian LID_ALONG wide), in LID_FIT_ROUNDS rounds. Where the lids meet is measured with
# vertical rays at LID_DEPTHS depths from LID_FRONT in front of the margins to LID_BACK behind the eyeball's sphere
# (eyeballs aren't quite spheres: the lids on them can lie behind it).
LID_COLUMN_STEP = 0.0005
LID_MEET = 1.0 - CLOSE_SLACK / 2.0
LID_CLEARANCE = 0.0001
LID_SLIT = SCAN_STEP
LID_ALONG = 0.0015
LID_FIT_ROUNDS = 4
LID_DEPTHS = 48
LID_FRONT = 0.003
LID_BACK = 0.002
# A column's gap is taken to change as measured between rounds once its factor moved more than LID_STEP; columns
# open less than LID_CORNER of the eye's most at rest (by the corners) count for less where they must close.
LID_STEP = 0.005
LID_CORNER = 0.4
# Lids that meet within CLOSE_SLACK of the end of Shut Eyes and press into each other no more than this there (as
# the rays see them, away from the corners) are left as they are, like some of the game's own faces.
LID_TOLERANCE = 0.0004
# Lid weight smoothing (see smooth_lid_weights): around each eye (within LID_SMOOTH_REACH of its center, as far as
# the lid weights reach), a lid's weight is smoothed as far as LID_SMOOTH_SCALE of how much wider the game's triangles
# are than the face's there: about half a triangle smooths out the bends at the game's edges without moving where the
# weight falls off (more lets it creep up the socket). Less than LID_SMOOTH_MIN is none. Lid weight below
# LID_SMOOTH_FLOOR (a tenth of a whole lid's) is kept: smoothing that faint tail raised it, and the socket moved about
# a fifth more. Within LID_SMOOTH_KEEP of a lid's margin (its rim) that lid's weight is kept. The smoothing is solved
# to SMOOTH_TOLERANCE (of the first residual) in at most SMOOTH_ITERATIONS steps; cotangent weights below
# LAPLACIAN_FLOOR (obtuse triangles) are raised to it, so it never overshoots.
LID_SMOOTH_REACH = 0.03
LID_SMOOTH_SCALE = 0.5
LID_SMOOTH_MIN = 0.0001
LID_SMOOTH_FLOOR = 0.1
LID_SMOOTH_KEEP = 0.001
SMOOTH_TOLERANCE = 1e-5
SMOOTH_ITERATIONS = 500
LAPLACIAN_FLOOR = 0.05
# Neck ring: custom ring vertices at most this far from the game's ring are snapped onto it.
RING_TOLERANCE = 0.002
# A mesh without the game's neck opening is the face when it covers this share of the game's face; a mesh set as the
# face on the Face panel must cover PICKED_COVER of it (a custom face may be resculpted a lot, but lashes or a tongue
# set there by mistake cover next to none).
SKIN_COVER = 0.5
PICKED_COVER = 0.1
# Parts: lying on the skin when 90 % of the part is closer to it than this; a lash when it comes this
# close to a lid margin; the attach point of a rigid part is where it comes within ATTACH_RANGE of the
# closest point it has to the skin.
SHELL_DISTANCE = 0.002
LASH_DISTANCE = 0.0035
ATTACH_RANGE = 0.001
# A part by a lid margin standing out this far from the skin somewhere is lashes, however close to the skin
# most of it is (lashes sunk into the lid); makeup and liner on the lids lie on the skin all over.
LASH_STANDS_OUT = 0.0012
# Parts inside the mouth smaller than this (across) move as one piece: studs, single teeth.
RIGID_SIZE = 0.012
# A part is inside the mouth when its middle lies within MOUTH_BOX of the lip bones' (across, up or down, in front of
# them), in front of the neck bone, behind the face's skin seen from the front (by MOUTH_COVER at least), and not on
# the skin. On 180 mod faces this finds 3788 of the 3920 parts their authors weighted to the gum or tongue bones (the
# lip line alone: 3092; most of the rest lie on the lips), and takes 84 other parts, mostly piercings through the lips,
# which move as one piece anyway (see TEETH_SET).
MOUTH_BOX = (0.035, 0.02, 0.01)
MOUTH_COVER = 0.0005
# A small part inside the mouth is a tooth when its mesh has at least TEETH_SET of them or it sits in a bigger part of
# the teeth (within ROWS_TOUCH, as a tooth in its gum); a lone one (a lip piercing, a grill's stud) moves as one piece
# with what it's on.
TEETH_SET = 4
# The mouth's parts (see `sort_mouth`). Teeth and gums follow the upper gum bone or the lower one, all of a vertex's
# weight, as the game's do (`teeth_rows` tells the rows apart). The tongue is the part inside the mouth, at least
# MOUTH_SIZE across, with the most surface along the tongue bones (within TONGUE_REACH of them) for its size, that's
# tongue-like (`tongue_like`): at least TONGUE_VOTE times the share of the game's tongue (which reaches down the throat,
# past them). The inside of the mouth (a bag or box lining it) is the part around the others: rays from their middle
# hit it up and down and in at least MOUTH_HITS of five directions (up, down, both sides, back; not the front, where
# it's open) within MOUTH_REACH, and it holds no teeth (gums do).
UPPER_GUM = "j_f_hagukiup"
LOWER_GUM = "j_f_hagukidn"
JAW = "j_f_dago"
TONGUE_BONES = "j_f_bero"
TONGUE_VOTE = 0.5
TONGUE_REACH = 0.012
MOUTH_SIZE = 0.01
MOUTH_HITS = 3
MOUTH_REACH = 0.06
# The inside of the mouth goes with the upper teeth where it's ROW_BLEND closer to them than to the lower ones, and
# with the lower teeth the other way, blending between (the sides of a bag stretch as the jaw opens).
ROW_BLEND = 0.002
# Telling the rows of teeth apart (see `teeth_rows`): a big connected piece is cut into two rows when its halves lie
# ROWS_APART apart, leaning at most ROWS_LEAN degrees from upright; the cut is fitted with a plane pitched up to
# ROWS_PITCH degrees either way, and eases from one row to the other over ROWS_HANDOVER along the mesh. Its Fiedler
# vector is found with a dense eigensolver up to ROWS_DENSE welded vertices, else by at most ROWS_LANCZOS Lanczos
# steps. A piece within ROWS_TOUCH of one ROWS_RATIO times its size sits in it (a tooth in its gum). Groups left are
# two rows when they stack (seen from above in ROWS_CELL cells) or lie ROWS_GAP apart in height; one row ROWS_SURE
# off the lip line's height is on that side of it, closer by the way its teeth point. On 176 mod faces, against the
# mods' own weights: no single tooth on the wrong side, 0.24 % of the vertices (where gums of both rows join), the same
# with the teeth moved 2 mm, scaled by 15 % or tilted by 8 degrees.
ROWS_APART = 0.004
ROWS_LEAN = 55.0
ROWS_PITCH = 30
ROWS_HANDOVER = 0.001
ROWS_DENSE = 600
ROWS_LANCZOS = 160
ROWS_TOUCH = 0.0008
ROWS_RATIO = 2.5
ROWS_CELL = 0.003
ROWS_GAP = 0.004
ROWS_SURE = 0.003
# A tongue lies under the tongue bones' line: at least TONGUE_UNDER of TONGUE_SAMPLES points along it (those over the
# part) have it within TONGUE_DEPTH below; landing on the game's teeth at most TONGUE_MARGIN more than on its tongue,
# unless it has TONGUE_SURE times the game tongue's share along the bones. A part lying on the game face's teeth (half
# of it within GAME_TEETH_GAP, once warped) is teeth, not the mouth's lining.
TONGUE_UNDER = 0.5
TONGUE_MARGIN = 0.3
TONGUE_SURE = 1.1
TONGUE_SAMPLES = 16
TONGUE_DEPTH = 0.03
GAME_TEETH_GAP = 0.002
# Loose parts this close to each other move as one piece: a barbell's balls and bar.
PIECE_GAP = 0.0003
# A piece smaller than PIERCING_SIZE found inside the mouth is a piercing on the tongue when it passes into the tongue
# or PIERCING_SHARE of it lies on it (within ATTACH_RANGE), and it's closer to the tongue than to any teeth.
PIERCING_SIZE = 0.03
PIERCING_SHARE = 0.25
# A part by the margins with more than this share over the eye opening is a film over the eyeball: it
# stretches between the lids instead of growing from them.
FILM_SHARE = 0.4
# The roots of a lash part: every LASH_ROOT_SPACING along a lid, its points there scoring within
# LASH_ROOT_BAND of the best, by their distance to the lid's lash line plus how much farther from the eyeball's
# center they are than the innermost there; none where the closest point there is LASH_ROOT_FAR farther from the
# line than the part's closest points elsewhere (the tips of lashes fanning out past the ends of the strip's root
# edge). Every other point hangs from the root closest along the part's surface. A part has lashes on a lid when
# LASH_BEYOND of it reaches past that lid's margin, along LASH_COVER of the lid at least.
LASH_ROOT_BAND = 0.00075
LASH_ROOT_SPACING = 0.001
LASH_ROOT_FAR = 0.001
LASH_BEYOND = 0.05
LASH_COVER = 0.05
# As in the game's lashes, the lid weight of a lash fades along it: from LASH_TIP_START from its roots to
# LASH_TIP_START + LASH_TIP_LENGTH, up to LASH_TIP_SHARE of it goes to the head, so long lashes' tips lag a little
# as the lid closes. Fitted to the lashes of all the game's faces (107 with lashes; their strands keep 97 % of their
# root's lid weight up to 8 mm out, 88 % at 10-12 mm, 85 % beyond), upper and lower alike.
LASH_TIP_START = 0.005
LASH_TIP_LENGTH = 0.008
LASH_TIP_SHARE = 0.15
# A lash root sits on its lid, and takes the weights of the skin there, when it's at most LASH_ATTACH farther from
# the skin than the lid's closer roots (the nearest quarter). Roots farther off hold on to the skin's weights less
# and less, not at all LASH_FLOAT farther still: those are mostly points of strands passing by the lash line in front
# of the lid (a thick lid's lash line lies up on its fold), which would take the weights of skin they don't grow
# from, and follow the rest of the lash instead; the end of a strip floating a little over a lid's corner goes
# partly with the skin under it rather than all with the strip's middle.
LASH_ATTACH = 0.0005
LASH_FLOAT = 0.0015
# Lashes around the whole eye turn from one lid's weights into the other's where a blend of the two (1 at the upper
# roots, 0 at the lower ones) is within half this of the middle: about the corners, not along the strands.
LASH_LID_BLEND = 0.5
# ...and whatever the blend, points of them farther above the upper margin (below the lower one) than this go with that
# lid alone.
LASH_SIDE_BAND = 0.002
# Roots' weights spread along the strands growing from them: an edge running across a strand (along the lid)
# couples its ends this much as one running along it (see `harmonic_fill`), so each strand follows its own root,
# as the game's do (a strand at a corner keeps the corner's weights instead of taking some of the middle's), and
# neighbouring strands still blend without steps.
LASH_ACROSS = 0.05
# Weights spread from a lash's roots over the rest of it (see `harmonic_fill`) are solved to this relative
# precision, in at most SPREAD_ITERATIONS steps; edges shorter than SPREAD_EDGE count as that long, so a
# degenerate edge doesn't tie its ends.
SPREAD_TOLERANCE = 1e-7
SPREAD_ITERATIONS = 4000
SPREAD_EDGE = 1e-5
# Where the game's lashes grow, per lid (upper, lower): on the skin (their roots share its surface), this far
# along the lid (up the upper one, down the lower one) from its lash line, in the middle (median) of all its faces.
# Snap Lashes sits roots LASH_ROOT_OUT out from the skin (on it, with a little room so the skin's facets and the
# lids bending don't hide them), plus the Lash Lift.
LASH_ROOT_OUT = 0.00005
LASH_ROOT_ALONG = (0.00007, 0.00007)
# Snap Lashes corrects how deep a lash sits: a root floating off the lid or sunk into it moves along the lid's
# normal at its front edge until it sits on the skin; roots less than LASH_SNAP_TOLERANCE off (twice that: fully)
# stay where they are. Along the lid, roots stay where the lashes' author put them (between the margin and the
# front edge, as custom lashes often are, or on the edge as the game's are), unless they're more than
# LASH_OFF_LID past the front edge (the game's lie up to 1.1 mm past it, all but the Hrothgar's fur): those go to
# where the game's grow, fully when LASH_OFF_LID_BLEND farther.
LASH_SNAP_TOLERANCE = 0.0001
LASH_OFF_LID = 0.0015
LASH_OFF_LID_BLEND = 0.0005
# The skin is looked for this far along the lid's normal from a root, and no more than LASH_SNAP_DETOUR times as
# far as its closest point.
LASH_SNAP_REACH = 0.004
LASH_SNAP_DETOUR = 1.5
# Snapping moves lashes by a smooth average along the lid of what each root needs, this wide, so each strip
# moves nearly as one piece and never creases, in up to LASH_SNAP_ROUNDS rounds; lashes spanning less than
# LASH_RIGID_SPAN along the lid move as one piece.
LASH_SNAP_SMOOTH = 0.0025
LASH_SNAP_ROUNDS = 4
# A root counts as (1 - (d / spread)^2)^2, d being how far what it needs is from what the other roots within
# LASH_SNAP_AROUND of it along the lid need (their median), and the spread LASH_SNAP_SPREAD plus LASH_SNAP_SHARE of
# that: not at all from there on, since by a strip's end only one root may be near, and even a little of it would
# move the end; a strip sunk into the lid all along needs a lot everywhere, more in some places than others.
LASH_SNAP_SPREAD = 0.001
LASH_SNAP_SHARE = 0.5
LASH_SNAP_AROUND = 0.005
LASH_RIGID_SPAN = 0.003
# A snapped lash point may end up at most LASH_INSIDE deep in the skin, at rest and in the poses that close the
# eyes, unless it was inside already: then no deeper at rest, and in a pose up to LASH_COVERED deep (lower lashes
# the closed upper lid covers anyway), or no deeper if it was deeper. A snap that, at rest and in each pose, brings
# at least as many points out of the skin as it pushes in (a sunk strip pulled out may graze the lid with a tip),
# none deeper than LASH_COVERED (or than it was), is kept as it is. Otherwise the move fades smoothly around each
# point pushed in, down to as much of it as that point can take, in up to LASH_INSIDE_ROUNDS rounds, and then
# there's none: stopping whole stretches instead left sunk strips in the skin. The limits don't depend on where the
# lashes are now, so snapping again doesn't push them deeper.
LASH_INSIDE = 0.00005
LASH_COVERED = 0.001
LASH_INSIDE_ROUNDS = 4
LASH_INSIDE_SAFETY = 0.8
# A part along both margins (RIM_SPAN of it along each) with more than RIM_SHARE over the opening is the rim
# of the opening (the game's tear lines) rather than lashes: a film, not snapped.
RIM_SHARE = 0.15
RIM_SPAN = 0.2
# Eyeballs, found by shape: a sphere cap (points within EYEBALL_RMS of its radius from it) spanning at
# least EYEBALL_SPAN degrees across and up and down, as the game's eyes do (lashes, lid makeup and tear
# lines around an eye are narrow bands).
EYEBALL_RMS = 0.05
EYEBALL_SPAN = 90.0
# Eyeballs looking aside: the game turns them about their eye bones while the lids stay put, so an eyeball centred on
# its eye bone (as every game face's is) spins in place, but one whose middle lies off the bone (often in front of it:
# a smaller eyeball moved forward to fill the socket) swings out of the socket and comes through the skin around the
# opening. Each eyeball is turned EYE_TURN (radians) aside both ways about the upright (how far the game turns them is
# a guess, not read from its files); more than TURN_SHOWS (mm²) showing outside its opening at rest is reported, with
# how far back the eyeball has to go to stay covered, no more than TURN_COVERED (one cell of the scans, which are
# TURN_SCAN_STEP apart) showing, found to TURN_BACK_STEP, up to TURN_BACK_MAX.
EYE_TURN = math.radians(30.0)
TURN_SHOWS = 1.0
TURN_COVERED = 0.25
TURN_SCAN_STEP = 0.0005
TURN_BACK_STEP = 0.00025
TURN_BACK_MAX = 0.008
# Parts where the game's face has one of its own (ears, horns, scales, beards, lashes; half of the part
# within this of it, once warped) take its weights.
EXTRA_DISTANCE = 0.003
# Regions of the skin the repairs change: around the eyes (the margins, and the sockets) and the mouth,
# fully within the first distance, fading out by the second.
EYE_REGION = (0.006, 0.012)
MOUTH_REGION = (0.008, 0.015)
# Weights below this (half a byte of the game's) are dropped.
MIN_WEIGHT = 0.5 / 255.0


class FaceError(Exception):
    """Why face weights can't be worked out; the message is meant for the user."""


# -----------------------------------------------------------------------------
# Reference data

def _quat_matrix(q):
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n if n else 0.0
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def _quat_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array((aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz))


def _quat_power(q, share):
    """The turn of quaternion ``q`` (xyzw) taken ``share`` of the way, about the same axis."""
    q = np.asarray(q, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    if q[3] < 0.0:
        q = -q
    half = math.acos(min(1.0, q[3]))
    if half < 1e-12:
        return np.array((0.0, 0.0, 0.0, 1.0))
    axis = q[:3] / math.sin(half)
    return np.concatenate([axis * math.sin(half * share), [math.cos(half * share)]])


# Game model space (Y up, facing +Z) to Blender (Z up, facing -Y).
TO_BLENDER = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


class Skeleton:
    """A race's face skeleton with the body bones above it: ``names``, ``parents`` (indices, -1 for the
    root), ``local`` rest transforms in game space (rows of translation, quaternion xyzw, scale) and ``rest``
    matrices in Blender model space (rotation and position of each bone, like TexTools' FBX exports)."""

    def __init__(self, race, number, names, parents, local, rest, poses):
        self.race = race
        self.number = number
        self.names = names
        self.parents = parents
        self.local = local
        self.rest = rest
        self.index = {name: i for i, name in enumerate(names)}
        self._poses = poses

    def head(self, name):
        return self.rest[self.index[name]][:3, 3].copy()

    def has(self, name):
        return name in self.index

    def face_bones(self):
        """The face skeleton's own bones: those below the head."""
        head = self.index.get(HEAD)
        result = []
        for i, name in enumerate(self.names):
            parent = self.parents[i]
            while parent >= 0 and parent != head:
                parent = self.parents[parent]
            if head is not None and parent == head:
                result.append(name)
        return result

    def rig(self, offset=None):
        """The bones as `hairing.ensure_bones` adds them to an armature (moved by ``offset``)."""
        return FaceRig(self, offset)

    def pose_names(self):
        return [pose for pose, _label, _description in POSES if pose in self._poses]

    def _model(self, local):
        out = np.zeros((len(self.names), 4, 4))
        for i, row in enumerate(local):
            m = np.eye(4)
            m[:3, :3] = _quat_matrix(row[3:7]) * row[7:10][None, :]
            m[:3, 3] = row[0:3]
            parent = self.parents[i]
            out[i] = m if parent < 0 else out[parent] @ m
        return out

    def deformations(self, pose, share=1.0):
        """{bone: 4x4} that take points (Blender model space) from the rest pose to ``pose``: how the game
        moves what a bone fully weights. With ``share`` below 1, the pose's changes are taken that share of the
        way (turns about the same axes), as its animation passes on its way to the peak. Empty for poses this
        skeleton has none of."""
        entry = self._poses.get(pose)
        if entry is None:
            return {}
        bones, deltas = entry
        local = self.local.copy()
        for bone, delta in zip(bones, deltas):
            ref = local[bone].copy()
            local[bone, 0:3] = ref[0:3] + share * delta[0:3]
            local[bone, 3:7] = _quat_multiply(ref[3:7], delta[3:7] if share == 1.0 else _quat_power(delta[3:7], share))
            local[bone, 7:10] = ref[7:10] * delta[7:10] ** share
        rest = self._model(self.local)
        posed = self._model(local)
        to_blender = np.eye(4)
        to_blender[:3, :3] = TO_BLENDER
        result = {}
        for i, name in enumerate(self.names):
            change = to_blender @ posed[i] @ np.linalg.inv(rest[i]) @ to_blender.T
            if not np.allclose(change, np.eye(4), atol=1e-9):
                result[name] = change
        return result


class FaceRig:
    """A face skeleton's bones (`hairing.Bone`) by name, moved by ``offset``: what `hairing.ensure_bones`
    takes. Bones it adds are short, to keep them from hiding the face."""

    bone_length = 0.005

    def __init__(self, skeleton, offset=None):
        self.bones = [hairing.Bone(name, skeleton.names[parent] if parent >= 0 else None, rest)
                      for name, parent, rest in zip(skeleton.names, skeleton.parents, skeleton.rest)]
        self.by_name = {bone.name: bone for bone in self.bones}
        self.offset = np.zeros(3) if offset is None else np.asarray(offset, dtype=np.float64)


class Part:
    """A mesh part of one of the game's faces: ``points``, ``normals``, ``tris``, ``weights`` (over its face's
    names), ``kind`` (0 the skin, 1 another part in the skin's kind of material: ears, horns, scales, beards,
    2 another: lashes, brows, tear films, face paint) and the ``attributes`` that show or hide it."""

    def __init__(self, kind, attributes, points, normals, tris, weights):
        self.kind = kind
        self.attributes = attributes
        self.points = points
        self.normals = normals
        self.tris = tris
        self.weights = weights


def _joined(parts):
    """(points, tris, weights) of ``parts`` as one mesh."""
    if not parts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), None
    starts = np.cumsum([0] + [len(part.points) for part in parts[:-1]])
    return (np.vstack([part.points for part in parts]),
            np.vstack([part.tris + start for part, start in zip(parts, starts)]),
            np.vstack([part.weights for part in parts]))


class FaceModel:
    """One of the game's faces: its skin (``points``, ``normals``, ``tris``), its ``weights`` over ``names``,
    its eyeball ``radius`` and its other parts (``extras``, Part); features and lookup structures are worked
    out when first needed."""

    def __init__(self, race, number, skeleton, skin, extras, names, radius):
        self.race = race
        self.number = number
        self.skeleton = skeleton
        self.points = skin.points
        self.normals = skin.normals
        self.tris = skin.tris
        self.weights = skin.weights
        self.extras = extras
        self.names = names
        self.radius = radius
        self._features = None
        self._transfer = None
        self._extras_transfer = None
        self._ring = None
        self._bvh = None
        self._mouth = None

    def bvh(self):
        """BVHTree of the skin."""
        if self._bvh is None:
            self._bvh = bvh_of(self.points, self.tris)
        return self._bvh

    def eyes(self):
        """{side: Eye}: the game's eyeballs, spheres about the eye bones."""
        if self.radius <= 0.0:
            return {}
        return {side: Eye(self.skeleton.head(EYE_BONE.format(side)), self.radius)
                for side in SIDES if self.skeleton.has(EYE_BONE.format(side))}

    def features(self):
        if self._features is None:
            self._features = Features(self.points, self.tris, self.skeleton, self.eyes())
        return self._features

    def transfer(self):
        """SidedTransfer of the skin, with the parts that belong to it (ears, horns, scales, beards)."""
        if self._transfer is None:
            points, tris, weights = _joined([Part(0, "", self.points, self.normals, self.tris, self.weights)] +
                                            [part for part in self.extras if part.kind == 1])
            self._transfer = SidedTransfer(points, tris, weights, weight_labels(self.names, weights))
        return self._transfer

    def extras_transfer(self):
        """(SidedTransfer, BVHTree) of the other parts, or None when the face has none."""
        if self._extras_transfer is None:
            points, tris, weights = _joined(self.extras)
            self._extras_transfer = (SidedTransfer(points, tris, weights, np.zeros(len(points), dtype=np.int64)),
                                     bvh_of(points, tris)) if len(tris) else False
        return self._extras_transfer or None

    def mouth(self):
        """The skin's mouth: (region of each vertex: 0 elsewhere, 1 teeth and gums (mostly on the gum bones), 2 the
        tongue (mostly on the tongue bones); its teeth's points and whether each is upper (on the upper gum bone);
        its tongue (points, triangles, weights, BVHTree), or None)."""
        if self._mouth is None:
            def share(test):
                columns = [j for j, name in enumerate(self.names) if test(name)]
                return self.weights[:, columns].sum(1) if columns else np.zeros(len(self.points))

            upper = share(lambda name: name == UPPER_GUM)
            lower = share(lambda name: name == LOWER_GUM)
            on_tongue = share(lambda name: name.startswith(TONGUE_BONES))
            region = np.zeros(len(self.points), dtype=np.int64)
            region[upper + lower > 0.5] = 1
            region[on_tongue > 0.5] = 2
            teeth = region == 1
            # The tongue: the skin's loose parts mostly on the tongue bones (the game's is a loose part of its own).
            parts, count = loose_parts(self.points, self.tris)
            tongue = np.zeros(len(self.points), dtype=bool)
            for part in range(count):
                verts = parts == part
                if on_tongue[verts].mean() > 0.5:
                    tongue |= verts
            found = None
            if tongue.any():
                verts = np.flatnonzero(tongue)
                lookup = np.full(len(self.points), -1, dtype=np.int64)
                lookup[verts] = np.arange(len(verts))
                tris = lookup[self.tris]
                tris = tris[np.all(tris >= 0, axis=1)]
                if len(tris):
                    found = (self.points[verts], tris, self.weights[verts], bvh_of(self.points[verts], tris))
            self._mouth = (region, self.points[teeth], (upper > lower)[teeth], found)
        return self._mouth

    def ring(self):
        """(positions, normals, weights) of the neck ring's vertices (every split copy), or None."""
        if self._ring is None:
            found = neck_ring(self.points, self.tris)
            if found is None:
                self._ring = False
            else:
                verts = found[2]
                self._ring = (self.points[verts], self.normals[verts], self.weights[verts])
        return self._ring or None


class Reference:
    """FFXIV's faces, face skeletons and face poses, read from the user's game install (see facedata)."""

    _instance = None
    _unsaved = False  # loaded() found nothing saved to use: only get() reads the faces, from the game
    # Counts the times the faces were read again or forgotten, so what's kept from them can tell it's old.
    generation = 0

    @classmethod
    def get(cls, progress=None):
        """The game's faces: the ones saved in the add-on's user folder, or when there are none for the game
        installed, read from the game first (a few seconds; ``progress`` is called with the share done).
        Raises facedata.FaceDataError when that can't be done."""
        if cls._instance is None:
            cls._instance = cls(facedata.load(progress))
        return cls._instance

    @classmethod
    def loaded(cls):
        """The game's faces when they're read already or saved (quick to load), else None: for polls and
        drawing, which mustn't take seconds."""
        if cls._instance is None and not cls._unsaved:
            data = facedata.saved_data()
            if data is None:
                cls._unsaved = True
            else:
                cls._instance = cls(data)
        return cls._instance

    @classmethod
    def read_again(cls, progress=None):
        """Reads the game's faces from the game again (see get), and forgets what was worked out with the old
        ones."""
        data = facedata.load(progress, again=True)
        cls._instance = cls(data)
        cls._unsaved = False
        cls.generation += 1
        _goal_cache.clear()
        return cls._instance

    @classmethod
    def forget(cls):
        """Forget the faces read, whether they were saved, and what was worked out with them: the game folder
        setting changed."""
        cls._instance = None
        cls._unsaved = False
        cls.generation += 1
        _goal_cache.clear()
        facedata.clear_cache()

    @classmethod
    def from_file(cls, path):
        """The faces in a file saved by facedata (or like it), for tools and tests."""
        with np.load(path, allow_pickle=False) as data:
            return cls({key: data[key] for key in data.files})

    def __init__(self, d):
        self.races = tuple(str(r) for r in d["races"])
        self._bones = [str(n) for n in d["bone_names"]]
        pose_names = [str(p) for p in d["pose_names"]]
        pose_rows = {}
        for s, kind, start, count in zip(d["pose_skel"], d["pose_kind"], d["pose_start"], d["pose_count"]):
            pose_rows.setdefault(int(s), {})[pose_names[kind]] = (
                d["pt_bone"][start:start + count].astype(np.int64),
                d["pt_delta"][start:start + count].astype(np.float64))
        self._skeleton_data = {}
        for s, (race, number, start, count) in enumerate(zip(d["skel_race"], d["skel_id"], d["skel_start"],
                                                              d["skel_count"])):
            rows = slice(int(start), int(start + count))
            self._skeleton_data[(self.races[race], int(number))] = (
                [self._bones[b] for b in d["sb_bone"][rows]], d["sb_parent"][rows].astype(np.int64).tolist(),
                d["sb_local"][rows].astype(np.float64), d["sb_rest"][rows].astype(np.float64), pose_rows.get(s, {}))
        self._skeletons = {}
        self._faces = {}
        part_rows = {}
        v = t = 0
        for face, kind, attributes, vcount, tcount in zip(d["part_face"], d["part_kind"], d["part_attributes"],
                                                          d["part_vcount"], d["part_tcount"]):
            part_rows.setdefault(int(face), []).append((int(kind), str(attributes), v, int(vcount), t, int(tcount)))
            v += int(vcount)
            t += int(tcount)
        self._face_rows = {}
        for i, (race, number, skel) in enumerate(zip(d["face_race"], d["face_id"], d["face_skel"])):
            self._face_rows[(self.races[race], int(number))] = (int(skel), float(d["face_eye_radius"][i]),
                                                                part_rows.get(i, []))
        self._arrays = {key: d[key] for key in ("co", "normal", "tris", "w_bone", "w_value")}
        # The game files read from mods TexTools installed into the game's files (none in data saved without).
        self.textools = {str(path) for path in d["textools_files"]} if "textools_files" in d else set()
        # {model path: why} of the faces left out because their files couldn't be read (none in data saved without).
        self.unread = ({str(path): str(why) for path, why in zip(d["unread_faces"], d["unread_errors"])}
                       if "unread_faces" in d else {})

    def faces(self, race):
        """The game's face numbers of ``race``, ascending."""
        return sorted(number for r, number in self._face_rows if r == race)

    def resolve(self, race, number):
        """The game face that face ``number`` of ``race`` uses: itself, or for a face the game has no model
        of (Au Ra and Viera faces 101-104), the face 100 below it, which it shares its model and face skeleton
        with. None when there's neither."""
        if (race, number) in self._face_rows:
            return number
        if number > 100 and (race, number - 100) in self._face_rows:
            return number - 100
        return None

    def has_face(self, race, number):
        return self.resolve(race, number) is not None

    def skeleton_number(self, race, number):
        return self._face_rows[(race, self.resolve(race, number))][0]

    def textools_files(self, race, number):
        """The files the game's face ``number`` of ``race`` (see `resolve`) was read from that are mods TexTools
        installed into the game's files: its model, skeletons, animations or the table of face skeletons."""
        number = self.resolve(race, number)
        skeleton = self.skeleton_number(race, number)
        paths = (facedata.MODEL_PATH.format(race, number), facedata.FACE_SKELETON_PATH.format(race, skeleton),
                 facedata.FACE_ANIMATIONS_PATH.format(race, skeleton), facedata.BASE_SKELETON_PATH.format(race),
                 facedata.EST_PATH)
        return [path for path in paths if path in self.textools]

    def skeleton(self, race, number):
        """The Skeleton of face skeleton ``number`` of ``race``."""
        key = (race, number)
        if key not in self._skeletons:
            names, parents, local, rest, poses = self._skeleton_data[key]
            self._skeletons[key] = Skeleton(race, number, names, parents, local, rest, poses)
        return self._skeletons[key]

    def face(self, race, number):
        """The FaceModel of the game's face ``number`` of ``race`` (see `resolve`)."""
        key = (race, self.resolve(race, number))
        if key not in self._faces:
            skel, radius, rows = self._face_rows[key]
            a = self._arrays
            used = set()
            for _kind, _attributes, v, vcount, _t, _tcount in rows:
                bones = a["w_bone"][v:v + vcount]
                used.update(bones[a["w_value"][v:v + vcount] > 0].tolist())
            used = sorted(used)
            column = {b: i for i, b in enumerate(used)}
            parts = []
            for kind, attributes, v, vcount, t, tcount in rows:
                points = a["co"][v:v + vcount].astype(np.float64)
                normals = a["normal"][v:v + vcount].astype(np.float64)
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
                bones = a["w_bone"][v:v + vcount].astype(np.int64)
                values = a["w_value"][v:v + vcount].astype(np.float64) / 255.0
                weights = np.zeros((vcount, len(used)))
                for k in range(bones.shape[1]):
                    has = values[:, k] > 0
                    np.add.at(weights, (np.flatnonzero(has), [column[b] for b in bones[has, k]]), values[has, k])
                parts.append(Part(kind, attributes, points, normals, a["tris"][t:t + tcount].astype(np.int64), weights))
            skin = next(part for part in parts if part.kind == 0)
            self._faces[key] = FaceModel(key[0], key[1], self.skeleton(key[0], skel), skin,
                                         [part for part in parts if part is not skin],
                                         [self._bones[b] for b in used], radius)
        return self._faces[key]


def face_data_problem():
    """Why Face can't have the game's faces, as a message (the game folder isn't found), or None."""
    if Reference._instance is not None:
        return None
    return facedata.problem()


def face_label(number):
    return "f{:04d}".format(number)


def face_from_names(texts):
    """(race, face) from names like c0801f0002 among ``texts``, or None."""
    for text in texts:
        m = FACE_NAME.search(text or "")
        if m is not None:
            return "c" + m.group(1), int(m.group(2))
    return None


def object_face_names(obj):
    """Texts that may name the game face ``obj`` replaces: its name, its mesh's, its materials'."""
    texts = [obj.name, obj.data.name if obj.data is not None else ""]
    texts += [slot.material.name for slot in obj.material_slots if slot.material is not None]
    for key in ("xiv_material", "original_material"):
        value = obj.get(key)
        if isinstance(value, str):
            texts.append(value)
    return texts


# -----------------------------------------------------------------------------
# Geometry

def bvh_of(points, tris):
    return BVHTree.FromPolygons(np.asarray(points).tolist(), np.asarray(tris).tolist(), all_triangles=True)


class Welded:
    """``points`` welded where they coincide (split seams): vertex -> ``node``, ``count`` nodes at
    ``points``, triangles over nodes (degenerate ones dropped) and the unique ``edges``."""

    def __init__(self, points, tris):
        self.node, self.count = fitting.weld_groups(np.asarray(points, dtype=np.float64), fitting.WELD_DISTANCE)
        self.points = np.zeros((self.count, 3))
        self.points[self.node] = points
        wt = self.node[np.asarray(tris, dtype=np.int64).reshape(-1, 3)]
        keep = (wt[:, 0] != wt[:, 1]) & (wt[:, 1] != wt[:, 2]) & (wt[:, 2] != wt[:, 0])
        self.tris = wt[keep]
        edges = np.vstack([self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]])
        self.edges = np.unique(np.sort(edges, axis=1), axis=0) if len(edges) else np.zeros((0, 2), dtype=np.int64)

    def normals(self):
        n = np.zeros((self.count, 3))
        if len(self.tris):
            p = self.points
            fn = np.cross(p[self.tris[:, 1]] - p[self.tris[:, 0]], p[self.tris[:, 2]] - p[self.tris[:, 0]])
            for k in range(3):
                np.add.at(n, self.tris[:, k], fn)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def vertex_normals(points, tris):
    """Normals of ``points`` over the mesh welded at split seams, so split copies agree."""
    welded = Welded(points, tris)
    return welded.normals()[welded.node]


def boundary_loops(welded):
    """Open boundary loops of a welded mesh, as lists of nodes."""
    t = welded.tris
    if not len(t):
        return []
    directed = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    _unique, inverse, counts = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
    border = directed[counts[inverse.reshape(-1)] == 1]
    following = {}
    for a, b in border.tolist():
        following.setdefault(a, []).append(b)
    loops = []
    seen = set()
    for start in list(following):
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        node = start
        while True:
            options = [b for b in following.get(node, ()) if b not in seen]
            if not options:
                break
            node = options[0]
            seen.add(node)
            loop.append(node)
        loops.append(loop)
    return loops


def neck_ring(points, tris, *, minimum=6):
    """The neck ring, the lowest open boundary loop of the skin: (welded mesh, its nodes, every vertex on
    it), or None."""
    welded = Welded(points, tris)
    loops = [loop for loop in boundary_loops(welded) if len(loop) >= minimum]
    if not loops:
        return None
    loop = min(loops, key=lambda nodes: welded.points[nodes, 2].mean())
    verts = np.flatnonzero(np.isin(welded.node, loop))
    return welded, np.array(loop), verts


def loose_parts(points, tris):
    """Loose part of each vertex (numbered from 0) with split seams welded, and the count."""
    welded = Welded(points, tris)
    label = hairing.components(welded.count, welded.edges)
    part = label[welded.node]
    return part, int(part.max()) + 1 if len(part) else 0


def barycentric(points, tris, tri_index, locations):
    """Barycentric coordinates (n, 3) of ``locations`` on triangles ``tri_index`` of ``points``/``tris``."""
    t = tris[tri_index]
    a, b, c = points[t[:, 0]], points[t[:, 1]], points[t[:, 2]]
    v0, v1, v2 = b - a, c - a, locations - a
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1)
    d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) > 1e-30, den, 1e-30)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    bc = np.clip(np.stack([1.0 - v - w, v, w], axis=1), 0.0, 1.0)
    return bc / np.maximum(bc.sum(1, keepdims=True), 1e-12)


def interpolate(values, tris, tri_index, bary):
    """Per-vertex ``values`` interpolated at points given by triangles and barycentric coordinates."""
    t = tris[tri_index]
    return values[t[:, 0]] * bary[:, 0:1] + values[t[:, 1]] * bary[:, 1:2] + values[t[:, 2]] * bary[:, 2:3]


def nearest_on(bvh, points):
    """(triangle index, location, distance) of the closest surface point to each of ``points``."""
    tri = np.zeros(len(points), dtype=np.int64)
    loc = np.zeros((len(points), 3))
    dist = np.zeros(len(points))
    for i, p in enumerate(points):
        location, _normal, index, distance = bvh.find_nearest(Vector(p))
        tri[i] = index if index is not None else 0
        loc[i] = location if location is not None else p
        dist[i] = distance if distance is not None else np.inf
    return tri, loc, dist


def smooth_polyline(poly, passes=2):
    p = np.asarray(poly, dtype=np.float64).copy()
    for _ in range(passes):
        if len(p) < 3:
            break
        q = p.copy()
        q[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
        p = q
    return p


def resample(poly, count):
    """``count`` points spread evenly along a polyline."""
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) < 2:
        return np.repeat(poly[:1], count, axis=0)
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, cum[-1], count)
    return np.stack([np.interp(t, cum, poly[:, k]) for k in range(3)], axis=1)


def polyline_parameter(poly, points):
    """For each of ``points``: (position along the polyline, 0..1 by length; distance to it; closest point)."""
    poly = np.asarray(poly, dtype=np.float64)
    a, b = poly[:-1], poly[1:]
    ab = b - a
    lengths = np.linalg.norm(ab, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lengths)])
    total = max(cum[-1], 1e-12)
    points = np.asarray(points, dtype=np.float64)
    s = np.zeros(len(points))
    d = np.full(len(points), np.inf)
    q = np.zeros((len(points), 3))
    for start in range(0, len(points), 4096):
        p = points[start:start + 4096]
        t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(2) / np.maximum((ab * ab).sum(1), 1e-18)[None], 0, 1)
        c = a[None] + t[:, :, None] * ab[None]
        dist = np.linalg.norm(c - p[:, None, :], axis=2)
        k = dist.argmin(1)
        rows = np.arange(len(p))
        s[start:start + len(p)] = (cum[k] + t[rows, k] * lengths[k]) / total
        d[start:start + len(p)] = dist[rows, k]
        q[start:start + len(p)] = c[rows, k]
    return s, d, q


def polyline_z(poly, x):
    order = np.argsort(poly[:, 0])
    return np.interp(x, poly[order, 0], poly[order, 2])


# -----------------------------------------------------------------------------
# Features

class Eye:
    """What an eye's opening is measured against: the eyeball, as a mesh (``points``/``tris``) or a sphere
    of ``radius`` about ``center`` (the eye bone), and whether it's the face's own (``found``)."""

    def __init__(self, center, radius, points=None, tris=None, found=False):
        self.center = np.asarray(center, dtype=np.float64)
        self.radius = float(radius)
        self.points = None if points is None else np.asarray(points, dtype=np.float64)
        self.tris = None if tris is None else np.asarray(tris, dtype=np.int64)
        self.bvh = bvh_of(self.points, self.tris) if self.points is not None and len(self.tris) else None
        self.found = found

    def moved(self, matrix):
        """This eyeball moved by ``matrix`` (4x4)."""
        center = matrix[:3, :3] @ self.center + matrix[:3, 3]
        if self.bvh is None:
            return Eye(center, self.radius, found=self.found)
        return Eye(center, self.radius, self.points @ matrix[:3, :3].T + matrix[:3, 3], self.tris, self.found)


def eyeball_front(eye, origin, direction):
    """Distance along a ray from ``origin`` in unit ``direction`` to the eyeball, or None when it misses."""
    if eye.bvh is not None:
        hit = eye.bvh.ray_cast(Vector(origin), Vector(direction), 1.0)
        return None if hit[0] is None else hit[3]
    offset = origin - eye.center
    b = float(offset @ direction)
    disc = b * b - (float(offset @ offset) - eye.radius * eye.radius)
    return None if disc <= 0.0 else -b - math.sqrt(disc)


def eye_opening(skin_bvh, eye, step=SCAN_STEP, box=None, anywhere=False):
    """Where the eyeball shows through the skin, seen from the front: (xs, zs, hits (nz, nx, 3) on the skin or
    nan, open mask), xs and zs across and up about the eye's center, the mask the connected region around it (with
    ``anywhere``, everywhere it shows). With ``box`` (x0, x1, z0, z1, as xs and zs), rays are cast only within it and
    the rest of the window counts as covered (hits nan), unless the opening found reaches the box's edge: then the
    whole window is scanned."""
    c = eye.center
    half_w = max(EYE_WINDOW[0], 1.3 * eye.radius)
    half_h = max(EYE_WINDOW[1], 1.0 * eye.radius)
    view = np.array((0.0, 1.0, 0.0))
    xs = np.arange(c[0] - half_w, c[0] + half_w, step)
    zs = np.arange(c[2] - half_h, c[2] + half_h, step)
    hits = np.full((len(zs), len(xs), 3), np.nan)
    shows = np.zeros((len(zs), len(xs)), dtype=bool)
    # The rows and columns scanned: the whole window's grid, or its part within the box.
    i0, i1, j0, j1 = 0, len(zs), 0, len(xs)
    if box is not None:
        j0, j1 = int(np.searchsorted(xs, box[0])), int(np.searchsorted(xs, box[1], side="right"))
        i0, i1 = int(np.searchsorted(zs, box[2])), int(np.searchsorted(zs, box[3], side="right"))
    # Per ray: the skin's distance (inf where it misses) and the eyeball's front (nan where it misses), the same
    # numbers as `eyeball_front` gives, the sphere's for the whole grid at once.
    direction = Vector(view)
    y = float(c[1] - 0.3)
    xl, zl = xs[j0:j1].tolist(), zs[i0:i1].tolist()
    skin, found, where = [], [], []
    ball = eye.bvh
    front = []
    for z in zl:
        for x in xl:
            origin = (x, y, z)
            hit = skin_bvh.ray_cast(origin, direction, 0.6)
            if hit[0] is None:
                skin.append(math.inf)
            else:
                where.append(len(skin))
                skin.append(hit[3])
                found.append(hit[0])
            if ball is not None:
                hit = ball.ray_cast(origin, direction, 1.0)
                front.append(math.nan if hit[0] is None else hit[3])
    size = (len(zl), len(xl))
    if ball is not None:
        front = np.array(front, dtype=np.float64).reshape(size)
    else:
        ox, oy, oz = xs[None, j0:j1] - c[0], y - c[1], zs[i0:i1, None] - c[2]
        disc = oy * oy - ((ox * ox + oy * oy) + oz * oz - eye.radius * eye.radius)
        with np.errstate(invalid="ignore"):
            front = np.where(disc > 0.0, -oy - np.sqrt(disc), np.nan)
    if found:
        block = np.full((size[0] * size[1], 3), np.nan)
        block[where] = np.array(found, dtype=np.float64)
        hits[i0:i1, j0:j1] = block.reshape(size + (3,))
    shows[i0:i1, j0:j1] = np.array(skin, dtype=np.float64).reshape(size) > front + EYEBALL_TOLERANCE
    if anywhere:
        return xs, zs, hits, shows
    mask = np.zeros_like(shows)
    rows, cols = np.nonzero(shows)
    if len(rows):
        ci = np.argmin(np.abs(zs - c[2]))
        cj = np.argmin(np.abs(xs - c[0]))
        k = np.argmin((rows - ci) ** 2 + (cols - cj) ** 2)
        stack = [(rows[k], cols[k])]
        mask[rows[k], cols[k]] = True
        while stack:
            a, b = stack.pop()
            for na, nb in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if 0 <= na < shows.shape[0] and 0 <= nb < shows.shape[1] and shows[na, nb] and not mask[na, nb]:
                    mask[na, nb] = True
                    stack.append((na, nb))
    if box is not None:
        # An opening reaching the box's edge (inside the window) may go on beyond it.
        rows, cols = np.nonzero(mask)
        if len(rows) and ((i0 > 0 and rows.min() == i0) or (i1 < len(zs) and rows.max() == i1 - 1) or
                          (j0 > 0 and cols.min() == j0) or (j1 < len(xs) and cols.max() == j1 - 1)):
            return eye_opening(skin_bvh, eye, step)
    return xs, zs, hits, mask


def lid_margins(xs, zs, hits, mask, side):
    """The upper and lower lid margins around an opening: skin points just above and below it in each
    column, ordered from the inner corner (by the nose) to the outer one. None when there's no opening."""
    upper, lower = [], []
    for j in np.flatnonzero(mask.any(0)):
        rows = np.flatnonzero(mask[:, j])
        top = hits[min(rows.max() + 1, len(zs) - 1), j]
        bottom = hits[max(rows.min() - 1, 0), j]
        if np.isnan(top).any() or np.isnan(bottom).any():
            continue
        upper.append(top)
        lower.append(bottom)
    if len(upper) < 3:
        return None
    upper, lower = np.array(upper), np.array(lower)
    if side == "r":  # columns run along +X; the right eye's inner corner is its largest X
        upper, lower = upper[::-1], lower[::-1]
    return smooth_polyline(upper), smooth_polyline(lower)


def running_median(values, window):
    """``values`` (n, ...) with each replaced by the median of the ``window`` around it (fewer at the ends)."""
    values = np.asarray(values, dtype=np.float64)
    half = window // 2
    return np.array([np.median(values[max(0, i - half):i + half + 1], axis=0) for i in range(len(values))])


class SectionMesh:
    """A skin welded at split seams, for cutting it with planes: ``points``, ``tris``, the unique ``edges``, each
    triangle's edges (``tri_edges``) and each edge's (up to two) triangles (``edge_tris``, -1 for none)."""

    def __init__(self, points, tris):
        welded = Welded(points, tris)
        self.points = welded.points
        self.tris = welded.tris
        pairs = np.sort(np.stack([self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]], axis=1), axis=2)
        self.edges, inverse = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
        self.tri_edges = inverse.reshape(-1, 3)
        self.edge_tris = np.full((len(self.edges), 2), -1, dtype=np.int64)
        order = np.argsort(self.tri_edges.ravel(), kind="stable")
        edge_of = self.tri_edges.ravel()[order]
        tri_of = order // 3
        first = np.r_[True, edge_of[1:] != edge_of[:-1]]
        self.edge_tris[edge_of[first], 0] = tri_of[first]
        second = ~first
        self.edge_tris[edge_of[second], 1] = tri_of[second]

    def region(self, tris):
        """(the edges of triangles ``tris``, which triangles are among them) for `path`."""
        allowed = np.zeros(len(self.tris), dtype=bool)
        allowed[tris] = True
        return np.unique(self.tri_edges[tris]), allowed

    def path(self, origin, normal, region, max_distance):
        """The section of the skin by the plane through ``origin`` with unit ``normal``, as seen from the point of
        it closest to ``origin``: the two ways along it from there, each an array of section points, within
        ``max_distance`` of ``origin``, only over the triangles of ``region`` (see `region`); None when the plane
        misses them."""
        edges, allowed = region
        a, b = self.points[self.edges[edges, 0]], self.points[self.edges[edges, 1]]
        da = (a - origin) @ normal
        db = (b - origin) @ normal
        cut = (da > 0.0) != (db > 0.0)
        if not cut.any():
            return None
        edges = edges[cut]
        cross = a[cut] + (da[cut] / (da[cut] - db[cut]))[:, None] * (b[cut] - a[cut])
        at = {int(e): i for i, e in enumerate(edges)}

        def neighbours(i):
            found = []
            for t in self.edge_tris[edges[i]]:
                if t >= 0 and allowed[t]:
                    found += [at[int(e)] for e in self.tri_edges[t] if int(e) in at and int(e) != int(edges[i])]
            return found

        start = int(np.argmin(np.linalg.norm(cross - origin, axis=1)))
        ways = []
        for first in neighbours(start)[:2]:
            way, previous, current, seen = [start], start, first, {start}
            while current not in seen and np.linalg.norm(cross[current] - origin) < max_distance:
                way.append(current)
                seen.add(current)
                following = [n for n in neighbours(current) if n != previous]
                if not following:
                    break
                previous, current = current, following[0]
            ways.append(cross[way])
        return ways


def lid_front_edge(sections, margin, eye, opening_center, tilt):
    """The front edge of the lid along ``margin`` (a lid margin of eye ``eye``, whose opening is around
    ``opening_center``) on the skin (a SectionMesh): along the margin, every LASH_EDGE_STEP, following the skin's
    section across the margin from the margin over the lid's rim, the point lying farthest out in a direction
    tilted ``tilt`` (radians) from the front toward the opening, before the section turns back by more than
    LASH_EDGE_DROP (up the lid's front, not on to a brow or a fold beyond), within LASH_EDGE_REACH of the margin
    and not past it into the opening (see LASH_EDGE_TILT). A polyline ordered like the margin, smoothed; the
    margin where there's no skin to follow."""
    margin = np.asarray(margin, dtype=np.float64)
    length = float(np.linalg.norm(np.diff(margin, axis=0), axis=1).sum())
    samples = resample(margin, max(4, int(math.ceil(length / LASH_EDGE_STEP)) + 1))
    tangent = np.gradient(samples, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    # The skin's triangles that can reach a section within reach of the margin.
    reach = LASH_EDGE_REACH + 0.003
    low, high = samples.min(0) - reach, samples.max(0) + reach
    corners = sections.points[sections.tris]
    tris = np.flatnonzero(np.all((corners > low) & (corners < high), axis=(1, 2)))
    region = sections.region(tris)
    line = samples.copy()
    cos_tilt, sin_tilt = math.cos(tilt), math.sin(tilt)
    for k, (m, t) in enumerate(zip(samples, tangent)):
        # The section's frame: out of the face (away from the eyeball's center, level) and across the margin
        # away from the opening.
        forward = m - eye.center
        forward[2] = 0.0
        forward -= (forward @ t) * t
        norm = np.linalg.norm(forward)
        if norm < 1e-9 or not len(tris):
            continue
        forward /= norm
        away = np.cross(t, forward)
        if away @ (m - opening_center) < 0.0:
            away = -away
        direction = cos_tilt * forward - sin_tilt * away
        ways = sections.path(m, t, region, LASH_EDGE_REACH)
        if not ways:
            continue
        # The way over the rim is the one reaching farther out (the other goes round behind the lid).
        way = max(ways, key=lambda w: float(((w - m) @ direction).max()))
        score = (way - m) @ direction
        best = None
        for i, value in enumerate(score):
            if best is not None and value < score[best] - LASH_EDGE_DROP:
                break
            if (way[i] - m) @ away > -LASH_EDGE_BELOW and (best is None or value > score[best]):
                best = i
        if best is not None:
            line[k] = way[best]
    return smooth_polyline(samples + running_median(line - samples, LASH_EDGE_MEDIAN), passes=3)


def _box_blur(a, k):
    pad = k // 2
    b = np.pad(a, pad, mode="edge")
    c = np.cumsum(np.cumsum(b, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def lip_line(skin_bvh, center, step=SCAN_STEP):
    """The lip line seen from the front: skin points along the deepest crease between the lips, ordered
    from -X to +X, or None when there's no crease around ``center`` (between the lip bones)."""
    xs = np.arange(center[0] - MOUTH_WINDOW[0], center[0] + MOUTH_WINDOW[0], step)
    zs = np.arange(center[2] - MOUTH_WINDOW[1], center[2] + MOUTH_WINDOW[1], step)
    hits = np.full((len(zs), len(xs), 3), np.nan)
    y0 = center[1] - 0.3
    direction = Vector((0.0, 1.0, 0.0))
    for i, z in enumerate(zs):
        for j, x in enumerate(xs):
            hit = skin_bvh.ray_cast(Vector((x, y0, z)), direction, 0.6)
            if hit[0] is not None:
                hits[i, j] = hit[0]
    depth = hits[:, :, 1]
    if not np.isfinite(depth).any():
        return None
    d = np.where(np.isnan(depth), np.nanmax(depth) + 0.02, depth)
    k = max(3, int(round(LIP_BLUR / step)) | 1)
    local = d - _box_blur(d, k)
    band = np.flatnonzero(np.abs(zs - center[2]) < LIP_SEARCH)
    if not len(band):
        return None
    rows = band[np.argmax(local[band], axis=0)]
    power = local[rows, np.arange(len(xs))]
    c = int(np.argmin(np.abs(xs - center[0])))
    if power[c] <= LIP_DEPTH:
        return None
    max_gap = int(round(LIP_GAP / step))

    def walk(direction_):
        end = c
        gap = 0
        j = c
        while 0 <= j + direction_ < len(xs):
            j += direction_
            if power[j] > LIP_DEPTH:
                end, gap = j, 0
            else:
                gap += 1
                if gap > max_gap:
                    break
        return end

    cols = np.arange(walk(-1), walk(1) + 1)
    z = zs[rows[cols]]
    z = np.array([np.median(z[max(0, i - 2):i + 3]) for i in range(len(z))])
    points = []
    for j, zz in zip(cols, z):
        p = hits[int(np.argmin(np.abs(zs - zz))), j]
        if not np.isnan(p).any():
            points.append(p)
    return smooth_polyline(np.array(points)) if len(points) >= 5 else None


class Features:
    """A face skin's lid margins (``eyes``: side -> (upper, lower, Eye)), lip line (``lip``), mouth center and
    neck ring (``ring``: its welded positions), found on ``points``/``tris`` in the reference's model space.
    ``eyes_in`` gives the eyeballs to measure the openings against (side -> Eye)."""

    def __init__(self, points, tris, skeleton, eyes_in):
        self.points = np.asarray(points, dtype=np.float64)
        self.tris = np.asarray(tris, dtype=np.int64)
        self.bvh = bvh_of(self.points, self.tris)
        self.skeleton = skeleton
        self.eyes = {}
        for side, eye in eyes_in.items():
            xs, zs, hits, mask = eye_opening(self.bvh, eye)
            margins = lid_margins(xs, zs, hits, mask, side)
            if margins is not None:
                self.eyes[side] = (margins[0], margins[1], eye)
        self.lip = None
        self.mouth_center = None
        if all(skeleton.has(name) for name in LIP_BONES):
            self.mouth_center = np.mean([skeleton.head(name) for name in LIP_BONES], axis=0)
            self.lip = lip_line(self.bvh, self.mouth_center)
        ring = neck_ring(self.points, self.tris)
        self.ring = ring[0].points[ring[1]] if ring is not None else None
        self._lash_lines = {}
        self._sections = None
        self._normals = None

    def sections(self):
        """The skin as a SectionMesh."""
        if self._sections is None:
            self._sections = SectionMesh(self.points, self.tris)
        return self._sections

    def normals(self):
        """The skin's vertex normals (split copies agreeing)."""
        if self._normals is None:
            self._normals = vertex_normals(self.points, self.tris)
        return self._normals

    def lash_line(self, side, which):
        """The lash line of eye ``side``'s upper (``which`` 0) or lower (1) lid: the lid's front edge, where
        lashes grow (see `lid_front_edge`). Ordered like the margins."""
        key = (side, which)
        if key not in self._lash_lines:
            upper, lower, eye = self.eyes[side]
            center = np.vstack([upper, lower]).mean(0)
            self._lash_lines[key] = lid_front_edge(self.sections(), (upper, lower)[which], eye, center,
                                                   LASH_EDGE_TILT[which])
        return self._lash_lines[key]

    def opening_box(self, side):
        """The box (x0, x1, z0, z1) around eye ``side``'s opening, OPENING_MARGIN beyond its lid margins: all
        that closure checks scan (see `eye_opening`)."""
        upper, lower, _eye = self.eyes[side]
        margins = np.vstack([upper, lower])
        low = margins.min(0) - OPENING_MARGIN
        high = margins.max(0) + OPENING_MARGIN
        return low[0], high[0], low[2], high[2]

    def summary(self):
        return {"eyes": sorted(self.eyes), "lip": self.lip is not None, "ring": self.ring is not None}


# -----------------------------------------------------------------------------
# Warp

def landmark_pairs(src, dst):
    """Matching feature samples of two faces' Features: (src points, dst points)."""
    a, b = [], []
    for side in SIDES:
        if side in src.eyes and side in dst.eyes:
            for k in (0, 1):
                a.append(resample(src.eyes[side][k], MARGIN_SAMPLES))
                b.append(resample(dst.eyes[side][k], MARGIN_SAMPLES))
    if src.lip is not None and dst.lip is not None:
        a.append(resample(src.lip, LIP_SAMPLES))
        b.append(resample(dst.lip, LIP_SAMPLES))
    if src.ring is not None and dst.ring is not None:
        d = np.linalg.norm(src.ring[:, None] - dst.ring[None], axis=2)
        close = d.min(1) < 0.01
        a.append(src.ring[close])
        b.append(dst.ring[d.argmin(1)[close]])
    if not a:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.vstack(a), np.vstack(b)


def anchor_pairs(src, dst_points, feature_points):
    """Pairs pinning what's away from the features: points of the destination face far from them, and
    the closest points of the source face."""
    pts = np.asarray(dst_points, dtype=np.float64)
    if len(feature_points):
        far = np.ones(len(pts), dtype=bool)
        for start in range(0, len(pts), 2048):
            p = pts[start:start + 2048]
            far[start:start + 2048] = np.min(np.linalg.norm(p[:, None] - feature_points[None], axis=2),
                                             axis=1) > ANCHOR_CLEARANCE
        pts = pts[far]
    if not len(pts):
        return np.zeros((0, 3)), np.zeros((0, 3))
    key = np.floor(pts / ANCHOR_SPACING).astype(np.int64)
    _unique, first = np.unique(key, axis=0, return_index=True)
    pts = pts[np.sort(first)]
    _tri, loc, dist = nearest_on(src.bvh, pts)
    keep = dist < ANCHOR_MAX_GAP
    return loc[keep], pts[keep]


class Warp:
    """A thin plate spline (3D, kernel r) taking ``src`` points (nearly) exactly to ``dst``."""

    def __init__(self, src, dst):
        self.src = np.asarray(src, dtype=np.float64)
        n = len(self.src)
        if n < 4:
            self.src = np.zeros((0, 3))
            self.w = np.zeros((0, 3))
            self.a = np.vstack([np.zeros(3), np.eye(3)])
            return
        r = np.linalg.norm(self.src[:, None] - self.src[None], axis=2)
        P = np.hstack([np.ones((n, 1)), self.src])
        A = np.zeros((n + 4, n + 4))
        A[:n, :n] = r + WARP_REGULARIZATION * np.eye(n)
        A[:n, n:] = P
        A[n:, :n] = P.T
        rhs = np.zeros((n + 4, 3))
        rhs[:n] = dst
        solution = np.linalg.lstsq(A, rhs, rcond=None)[0]
        self.w = solution[:n]
        self.a = solution[n:]

    def __call__(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.empty((len(points), 3))
        for start in range(0, len(points), 2048):
            p = points[start:start + 2048]
            moved = np.hstack([np.ones((len(p), 1)), p]) @ self.a
            if len(self.src):
                moved += np.linalg.norm(p[:, None] - self.src[None], axis=2) @ self.w
            out[start:start + 2048] = moved
        return out


def face_warp(src, dst, dst_points):
    """The Warp taking face ``src`` (Features) onto face ``dst`` (Features of ``dst_points``), and how many
    feature landmarks it has."""
    a, b = landmark_pairs(src, dst)
    ea, eb = anchor_pairs(src, dst_points, b)
    return Warp(np.vstack([a, ea]), np.vstack([b, eb])), len(a)


# -----------------------------------------------------------------------------
# Sides

def weight_labels(names, weights):
    """Side labels of the game face's vertices, from which side's bones weigh more."""
    lab = np.zeros(len(weights), dtype=np.int64)

    def family(test):
        cols = [i for i, name in enumerate(names) if test(name)]
        return weights[:, cols].sum(1) if cols else np.zeros(len(weights))

    for side in SIDES:
        up_label, down_label = EYE_LABELS[side]
        up = family(lambda n: n.startswith(UPPER_LID) and n.endswith("_" + side))
        down = family(lambda n: n.startswith(LOWER_LID) and n.endswith("_" + side))
        lab[(up > down) & (up > SIDE_THRESHOLD)] = up_label
        lab[(down > up) & (down > SIDE_THRESHOLD)] = down_label
    up = family(lambda n: n.startswith(UPPER_MOUTH))
    down = family(lambda n: n.startswith(LOWER_MOUTH))
    free = lab == NEUTRAL
    lab[free & (up > down) & (up > SIDE_THRESHOLD)] = MOUTH_UPPER
    lab[free & (down > up) & (down > SIDE_THRESHOLD)] = MOUTH_LOWER
    return lab


def visible_from_front(bvh, points, tolerance=0.0004):
    visible = np.zeros(len(points), dtype=bool)
    direction = Vector((0.0, 1.0, 0.0))
    for i, p in enumerate(points):
        hit = bvh.ray_cast(Vector((p[0], p[1] - 0.3, p[2])), direction, 0.6)
        visible[i] = hit[0] is not None and abs(hit[0][1] - p[1]) < tolerance
    return visible


def spread_labels(points, edges, labels, region, reach):
    """Unlabelled nodes in ``region`` take the label of the closest labelled node along ``edges``, when
    it's at most ``reach`` away."""
    labels = labels.copy()
    if not region.any() or not len(edges):
        return labels
    touching = region[edges[:, 0]] | region[edges[:, 1]]
    a, b = edges[touching, 0], edges[touching, 1]
    length = np.linalg.norm(points[a] - points[b], axis=1)
    fixed = labels > NEUTRAL
    dist = np.where(fixed, 0.0, np.inf)
    for _ in range(1000):
        changed = False
        for x, y in ((a, b), (b, a)):
            candidate = dist[x] + length
            better = (candidate < dist[y]) & (candidate <= reach) & region[y] & ~fixed[y]
            if better.any():
                order = np.argsort(-candidate[better])
                targets = y[better][order]
                dist[targets] = candidate[better][order]
                labels[targets] = labels[x[better][order]]
                changed = True
        if not changed:
            break
    return labels


def geometric_labels(points, tris, features):
    """Side labels of a custom face's vertices from where they lie around its features: on the visible
    surface within SIDE_BAND of a margin or the lip line, and spread from there into the eye sockets and
    the lips' inside."""
    welded = Welded(points, tris)
    wpts = welded.points
    count = welded.count
    labels = np.zeros(count, dtype=np.int64)
    if not count:
        return labels[welded.node]
    edges = welded.edges
    neighbour_z = np.zeros(count)
    neighbours = np.zeros(count)
    for a, b in ((0, 1), (1, 0)):
        np.add.at(neighbour_z, edges[:, a], wpts[edges[:, b], 2])
        np.add.at(neighbours, edges[:, a], 1.0)
    neighbour_z /= np.maximum(neighbours, 1.0)
    near_any = np.zeros(count, dtype=bool)
    for _upper, _lower, eye in features.eyes.values():
        near_any |= np.linalg.norm(wpts - eye.center, axis=1) < 0.03
    if features.lip is not None:
        near_any |= np.linalg.norm(wpts - features.mouth_center, axis=1) < 0.05
    visible = np.zeros(count, dtype=bool)
    candidates = np.flatnonzero(near_any)
    visible[candidates] = visible_from_front(features.bvh, wpts[candidates])
    for side, (upper, lower, eye) in features.eyes.items():
        up_label, down_label = EYE_LABELS[side]
        near = np.flatnonzero(np.linalg.norm(wpts - eye.center, axis=1) < 0.03)
        x = wpts[near, 0]
        z = wpts[near, 2]
        x0 = min(upper[:, 0].min(), lower[:, 0].min())
        x1 = max(upper[:, 0].max(), lower[:, 0].max())
        inside = (x >= x0) & (x <= x1)
        zu = polyline_z(upper, x)
        zl = polyline_z(lower, x)
        vis = visible[near]
        labels[near[vis & inside & (z >= zu - 0.0002) & (z < zu + SIDE_BAND)]] = up_label
        labels[near[vis & inside & (z <= zl + 0.0002) & (z > zl - SIDE_BAND)]] = down_label
        region = np.zeros(count, dtype=bool)
        region[near[~vis]] = True
        labels = spread_labels(wpts, edges, labels, region, SOCKET_REACH)
    if features.lip is not None:
        lip = features.lip
        order = np.argsort(lip[:, 0])
        x = wpts[:, 0]
        x0, x1 = lip[:, 0].min(), lip[:, 0].max()
        zc = np.interp(x, lip[order, 0], lip[order, 2])
        yc = np.interp(x, lip[order, 0], lip[order, 1])
        mouth = ((x > x0 - 0.002) & (x < x1 + 0.002) & (np.abs(wpts[:, 2] - zc) < 0.02) &
                 (wpts[:, 1] > yc - 0.02) & (wpts[:, 1] < yc + 0.04) & (labels == NEUTRAL))
        idx = np.flatnonzero(mouth)
        s = wpts[idx, 2] - zc[idx]
        close = np.abs(s) < 0.0004
        s[close] = neighbour_z[idx][close] - zc[idx][close]
        outside = (visible[idx] & (wpts[idx, 1] < yc[idx] + 0.002) & (np.abs(s) < SIDE_BAND) &
                   (x[idx] > x0 + CORNER_GAP) & (x[idx] < x1 - CORNER_GAP))
        labels[idx[outside & (s > 0)]] = MOUTH_UPPER
        labels[idx[outside & (s <= 0)]] = MOUTH_LOWER
        region = np.zeros(count, dtype=bool)
        region[idx[~outside]] = True
        region &= ~visible | (wpts[:, 1] >= yc + 0.002)
        labels = spread_labels(wpts, edges, labels, region, LIP_REACH)
    return labels[welded.node]


def point_labels(points, features):
    """Side labels of loose points (not a mesh) around the features: above or below margins and the lip line."""
    labels = np.zeros(len(points), dtype=np.int64)
    for side, (upper, lower, eye) in features.eyes.items():
        up_label, down_label = EYE_LABELS[side]
        x = points[:, 0]
        x0 = min(upper[:, 0].min(), lower[:, 0].min())
        x1 = max(upper[:, 0].max(), lower[:, 0].max())
        inside = (np.linalg.norm(points - eye.center, axis=1) < 0.03) & (x >= x0) & (x <= x1)
        zu = polyline_z(upper, x)
        zl = polyline_z(lower, x)
        labels[inside & (points[:, 2] >= zu - 0.0002) & (points[:, 2] < zu + SIDE_BAND)] = up_label
        labels[inside & (points[:, 2] <= zl + 0.0002) & (points[:, 2] > zl - SIDE_BAND)] = down_label
    if features.lip is not None:
        lip = features.lip
        x = points[:, 0]
        inside = (x > lip[:, 0].min() + CORNER_GAP) & (x < lip[:, 0].max() - CORNER_GAP) & (labels == NEUTRAL)
        zc = polyline_z(lip, x)
        near = inside & (np.abs(points[:, 2] - zc) < SIDE_BAND)
        labels[near & (points[:, 2] > zc)] = MOUTH_UPPER
        labels[near & (points[:, 2] <= zc)] = MOUTH_LOWER
    return labels


class SidedTransfer:
    """Weights of the closest point of a face's surface, never from the other side of a feature (see the
    side labels) and preferably from a surface facing the same way."""

    def __init__(self, points, tris, weights, labels):
        self.points = np.asarray(points, dtype=np.float64)
        self.tris = np.asarray(tris, dtype=np.int64)
        self.weights = weights
        fn = np.cross(self.points[self.tris[:, 1]] - self.points[self.tris[:, 0]],
                      self.points[self.tris[:, 2]] - self.points[self.tris[:, 0]])
        self.tri_normals = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        tri_labels = labels[self.tris]
        self.trees = {NEUTRAL: (bvh_of(self.points, self.tris), np.arange(len(self.tris)))}
        for label, opposite in OPPOSITE.items():
            banned = np.any(tri_labels == opposite, axis=1) & ~np.any(tri_labels == label, axis=1)
            idx = np.flatnonzero(~banned)
            if len(idx):
                self.trees[label] = (bvh_of(self.points, self.tris[idx]), idx)

    def lookup(self, points, labels=None, normals=None):
        """(triangle, barycentric coordinates) of the chosen surface point for each of ``points``."""
        count = len(points)
        tri = np.zeros(count, dtype=np.int64)
        loc = np.zeros((count, 3))
        for i in range(count):
            label = int(labels[i]) if labels is not None else NEUTRAL
            tree, idx = self.trees.get(label, self.trees[NEUTRAL])
            v = Vector(points[i])
            location, _normal, t, distance = tree.find_nearest(v)
            if location is None:
                tree, idx = self.trees[NEUTRAL]
                location, _normal, t, distance = tree.find_nearest(v)
            if normals is not None:
                n = normals[i]
                facing = float(np.dot(self.tri_normals[idx[t]], n))
                if facing < NORMAL_GOOD:
                    best = distance + NORMAL_PENALTY * (1.0 - facing)
                    for location2, _normal2, t2, distance2 in tree.find_nearest_range(v, distance + NORMAL_SEARCH):
                        cost = distance2 + NORMAL_PENALTY * (1.0 - float(np.dot(self.tri_normals[idx[t2]], n)))
                        if cost < best:
                            best, location, t = cost, location2, t2
            tri[i] = idx[t]
            loc[i] = location
        return tri, barycentric(self.points, self.tris, tri, loc)

    def weights_at(self, points, labels=None, normals=None):
        tri, bary = self.lookup(np.asarray(points, dtype=np.float64).reshape(-1, 3), labels, normals)
        return interpolate(self.weights, self.tris, tri, bary)


# -----------------------------------------------------------------------------
# Skin weights

def lid_columns(names, side):
    up = [i for i, n in enumerate(names) if n.startswith(UPPER_LID) and n.endswith("_" + side)]
    down = [i for i, n in enumerate(names) if n.startswith(LOWER_LID) and n.endswith("_" + side)]
    return up, down


def skin_points(points, names, weights, deformations):
    """``points`` moved by bone ``weights`` (columns ``names``) with bone ``deformations`` ({name: 4x4})."""
    out = np.zeros_like(points)
    total = np.zeros(len(points))
    for column, name in enumerate(names):
        w = weights[:, column]
        m = deformations.get(name)
        if m is None or not w.any():
            continue
        out += w[:, None] * (points @ m[:3, :3].T + m[:3, 3])
        total += w
    out += np.clip(1.0 - total, 0.0, None)[:, None] * points
    return out


def _scale_lid(weights, verts, columns, factor, head=None):
    """Scale the lid bones' share of ``verts`` by ``factor`` (per vertex), up to all of it. With a ``head`` column,
    it takes what's freed and gives what's needed first, so the vertex's other bones (brows, cheeks) move it as much
    as before: a lid moving less doesn't follow the brow or the cheek more. Otherwise (and for what the head can't
    give) the other bones make room, or take what's freed, alike."""
    if not len(verts) or not columns:
        return
    w = weights[verts]
    total = w.sum(1)
    lid = w[:, columns].sum(1)
    new_lid = np.minimum(total, lid * factor)
    grow = np.where(lid > 1e-9, new_lid / np.maximum(lid, 1e-9), 0.0)
    change = new_lid - lid
    out = w.copy()
    out[:, columns] = w[:, columns] * grow[:, None]
    if head is not None:
        given = np.minimum(change, w[:, head])
        out[:, head] -= given
        change = change - given
    other = total - lid - (w[:, head] if head is not None else 0.0)
    rest = np.ones(w.shape[1], dtype=bool)
    rest[columns] = False
    if head is not None:
        rest[head] = False
    keep = np.where(other > 1e-9, (other - change) / np.maximum(other, 1e-9), 0.0)
    out[:, rest] *= keep[:, None]
    weights[verts] = out


def margin_samples(points, tris, weights, features, side, step=LID_COLUMN_STEP):
    """Eye ``side``'s lid margins sampled across the eye, ``step`` apart in X where both lids are: (xs, [(upper
    points, their weights), (lower points, their weights)]), the points on the skin (``points``/``tris``, per-vertex
    ``weights``)."""
    upper, lower, _eye = features.eyes[side]
    x0, x1 = sorted((max(upper[:, 0].min(), lower[:, 0].min()), min(upper[:, 0].max(), lower[:, 0].max())))
    xs = np.linspace(x0, x1, max(3, int(round((x1 - x0) / step)) + 1))
    samples = []
    for margin in (upper, lower):
        order = np.argsort(margin[:, 0])
        near = np.stack([np.interp(xs, margin[order, 0], margin[order, k]) for k in range(3)], 1)
        tri, loc, _d = nearest_on(features.bvh, near)
        samples.append((loc, interpolate(weights, tris, tri, barycentric(points, tris, tri, loc))))
    return xs, samples


def margin_gaps(samples, names, columns, head, deform):
    """How far apart (Z) the lid margins ``samples`` (see `margin_samples`) end up with bone ``deform``ations
    ({name: 4x4}), when all of their lid bones' weight (``columns``) is scaled by a factor f (as `_scale_lid` does):
    (gap at f = 0, change per unit of f), per sample; LBS is linear in the weights, so the gap is too."""
    heights = []
    for loc, w in samples:
        bare = w.copy()
        _scale_lid(bare, np.arange(len(bare)), columns, 0.0, head)
        heights.append([skin_points(loc, names, ww, deform)[:, 2] for ww in (bare, w)])
    (upper0, upper1), (lower0, lower1) = heights
    return upper0 - lower0, (upper1 - lower1) - (upper0 - lower0)


def _spread_most(values, xs, reach=LID_ALONG):
    """``values`` (per column at ``xs``, evenly spaced) spread along the lid, never below what they were: the most
    within ``reach`` either way, averaged over as far."""
    k = min(len(xs), max(1, int(round(reach / max(abs(xs[1] - xs[0]), 1e-9))))) if len(xs) > 1 else 0
    if not k:
        return values
    padded = np.pad(values, k, mode="edge")
    most = np.array([padded[i:i + 2 * k + 1].max() for i in range(len(values))])
    return np.convolve(np.pad(most, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")


class LidFit:
    """Fits eye ``side``'s lid weights (``columns`` of both lids, on the vertices ``lids``) a column at a time across
    the eye: a factor per column (``xs``, LID_COLUMN_STEP apart in X where both lids are), each vertex's lid weights
    scaled by the factor at its place across the eye. How the lids close is measured two ways:

    - At the margins (`margin_gaps`): LBS is linear in the weights, so how far apart the margins end up is linear in
      the factor, which gives each column's closing per unit of factor (its rate).
    - With vertical rays (`gaps`): upward onto the upper lid's skin alone, which meet its underside, and downward onto
      the lower lid's, which meet its top, at depths from in front of the margins to the eyeball (LID_FRONT, LID_BACK).
      The upper lid's lowest point against the lower lid's highest tells whether they cover the eye seen from the
      front; the least height between them at one depth, whether one passes into the other. A thick lid can cover
      the eye with its margin still above the other lid's, and pass into the other with its margin still apart."""

    def __init__(self, points, tris, names, weights, features, side, skeleton, up_verts, down_verts, lids, columns,
                 head):
        self.points = points
        self.names = names
        self.weights = weights
        self.side = side
        self.skeleton = skeleton
        self.lids = lids
        self.columns = columns
        self.head = head
        self.eye = features.eyes[side][2]
        self.xs, self.samples = margin_samples(points, tris, weights, features, side)
        upper, lower = self.samples[0][0], self.samples[1][0]
        # How far apart the margins are at rest: columns count for as much when smoothing (by the corners, where
        # the lids nearly touch, the margins found and what they give are unsteady).
        self.height = np.maximum(upper[:, 2] - lower[:, 2], 1e-5)
        # Each triangle is on the side most of its corners are (the lids join at the corners of the eye).
        flags = np.zeros((2, len(points)), dtype=bool)
        flags[0, up_verts] = True
        flags[1, down_verts] = True
        votes = [flags[k][tris].sum(1) for k in range(2)]
        self.lid_tris = [tris[(votes[k] >= 2) & (votes[k] >= votes[1 - k])] for k in range(2)]
        # Only their vertices are posed for the rays.
        self.lid_verts = np.unique(np.concatenate([t.ravel() for t in self.lid_tris]))
        self._local = [np.searchsorted(self.lid_verts, t) for t in self.lid_tris]
        c, r = self.eye.center, self.eye.radius
        middle = (upper[:, 2] + lower[:, 2]) / 2.0
        front = np.minimum(upper[:, 1], lower[:, 1]) - LID_FRONT
        across = np.maximum(r * r - (self.xs - c[0]) ** 2 - (middle - c[2]) ** 2, 0.0)
        back = np.maximum(c[1] - np.sqrt(across) + LID_BACK, front + LID_FRONT)
        self.depths = front[:, None] + (back - front)[:, None] * np.linspace(0.0, 1.0, LID_DEPTHS)[None, :]
        # The rays start this far below and above the eye (farther than the lids go, the eyeball too).
        self.reach = 2.0 * max(r, EYE_WINDOW[1])
        self.origins = [[[Vector((x, y, c[2] + sign * self.reach)) for y in row]
                         for x, row in zip(self.xs, self.depths)] for sign in (-1.0, 1.0)]
        self._rates = {}
        self._deformations = {}

    def deformations(self, pose, share=1.0):
        """`Skeleton.deformations`, kept."""
        key = (pose, share)
        if key not in self._deformations:
            self._deformations[key] = self.skeleton.deformations(pose, share)
        return self._deformations[key]

    def field(self, factors):
        """Per vertex of ``lids``, the factor at its place across the eye."""
        return np.interp(self.points[self.lids, 0], self.xs, factors)

    def weighted(self, factors):
        """The weights with the lid weights scaled by the column ``factors``."""
        out = self.weights.copy()
        _scale_lid(out, self.lids, self.columns, self.field(factors), self.head)
        return out

    def rate(self, pose, share):
        """How much closer (Z) the margins end up at ``share`` of ``pose`` per unit of factor, per column."""
        key = (pose, share)
        if key not in self._rates:
            deform = self.deformations(pose, share)
            self._rates[key] = -margin_gaps(self.samples, self.names, self.columns, self.head, deform)[1]
        return self._rates[key]

    def gaps(self, weights, pose, share):
        """(frontal gap, contact gap) per column at ``share`` of ``pose`` with ``weights``: the upper lid's lowest
        point above the lower lid's highest (outside the eyeball, which doesn't hide it; negative when they cover
        the eye), and the least height of the upper lid's underside above the lower lid's top at one depth (negative
        when one passes into the other); nan and inf where rays find no lid."""
        deform = self.deformations(pose, share)
        posed = skin_points(self.points[self.lid_verts], self.names, weights[self.lid_verts], deform)
        eye = self.eye.moved(deform.get(EYEBALL_BONE.format(self.side), np.eye(4)))
        count, depths = len(self.xs), self.depths.shape[1]
        heights = np.full((2, count, depths), np.nan)
        for k, direction in enumerate((Vector((0.0, 0.0, 1.0)), Vector((0.0, 0.0, -1.0)))):
            if not len(self._local[k]):
                continue
            bvh = bvh_of(posed, self._local[k])
            for i, row in enumerate(self.origins[k]):
                for j, origin in enumerate(row):
                    hit = bvh.ray_cast(origin, direction, 2.0 * self.reach)
                    if hit[0] is not None:
                        heights[k, i, j] = hit[0][2]
        view = np.array((0.0, 1.0, 0.0))

        def hides(i, j, z):
            """Whether the lid at depth j of column i, height z, is in front of the eyeball (as `eye_opening` sees)."""
            origin = np.array((self.xs[i], self.depths[i, j] - 0.3, z))
            front = eyeball_front(eye, origin, view)
            return front is None or self.depths[i, j] - 0.3 + front + EYEBALL_TOLERANCE >= self.depths[i, j]

        frontal = np.full(count, np.inf)
        for i in range(count):
            extremes = []
            for k, sign in ((0, 1.0), (1, -1.0)):
                found = np.flatnonzero(~np.isnan(heights[k, i]))
                extremes.append(next((heights[k, i, j] for j in found[np.argsort(sign * heights[k, i, found])]
                                      if hides(i, j, heights[k, i, j])), np.nan))
            if not np.isnan(extremes).any():
                frontal[i] = extremes[0] - extremes[1]
        apart = heights[0] - heights[1]
        contact = np.min(np.where(np.isnan(apart), np.inf, apart), axis=1)
        return frontal, contact

    def meets(self, weights):
        """About the share of Shut Eyes by which the lids, with ``weights``, cover the eye seen from the front: where
        each column's frontal gap reaches 0 between a few shares (the last to, away from the corners), at most 1."""
        shares = (1.0 - 2.0 * CLOSE_SLACK, 1.0 - CLOSE_SLACK, 1.0)
        trusted = self.height >= LID_CORNER * self.height.max()
        gaps = np.array([self.gaps(weights, SHUT_POSE, share)[0][trusted] for share in shares])
        if not np.isfinite(gaps).all() or (gaps[-1] > 0.0).any():
            return 1.0
        meet = np.full(gaps.shape[1], shares[0])
        for (s0, g0), (s1, g1) in zip(zip(shares, gaps), zip(shares[1:], gaps[1:])):
            crossing = (g0 > 0.0) & (g1 <= 0.0)
            meet[crossing] = (s0 + (s1 - s0) * g0 / np.maximum(g0 - g1, 1e-12))[crossing]
        return float(meet.max())

    def smooth(self, factors):
        """``factors`` smoothed along the lid (a Gaussian LID_ALONG wide), each column counting as much as the eye
        is open there."""
        kernel = np.exp(-0.5 * ((self.xs[:, None] - self.xs[None, :]) / LID_ALONG) ** 2) * self.height[None, :]
        return (kernel @ factors) / kernel.sum(1)

    def start(self):
        """Factors from the margins alone, where `fit` starts: each column's margins meet LID_MEET into Shut Eyes and
        come within LID_SLIT of each other at the blink's peak, at most 1, smoothed."""
        need = np.zeros(len(self.xs))
        for pose, share, gap in ((SHUT_POSE, LID_MEET, 0.0), (BLINK_POSE, 1.0, LID_SLIT)):
            deform = self.deformations(pose, share)
            if UPPER_LID + "01_" + self.side not in deform:
                continue
            g0, g1 = margin_gaps(self.samples, self.names, self.columns, self.head, deform)
            closing = g1 < -1e-6
            need = np.maximum(need, np.where(closing, (g0 - gap) / np.where(closing, -g1, 1.0), 1.0))
        return self.smooth(np.clip(need, 0.0, 1.0))

    def fit(self, factors, blink=True):
        """Column factors, from ``factors``, that make the lids meet as Shut Eyes is held, a few rounds of Newton's
        method on the ray gaps: by its end they cover the eye, and at the blink's peak but for LID_SLIT (with
        ``blink``); they meet LID_MEET into it, unless that presses them into each other by its end (closer than
        LID_CLEARANCE); then as early as that allows. At most 1 (raising is left to the scans of `close_eyes`)."""
        checks = [(SHUT_POSE, 1.0, 0.0), (SHUT_POSE, LID_MEET, 0.0)]
        if blink and UPPER_LID + "01_" + self.side in self.deformations(BLINK_POSE):
            checks.append((BLINK_POSE, 1.0, LID_SLIT))
        previous = {}
        for _round in range(LID_FIT_ROUNDS):
            weights = self.weighted(factors)
            need = {}
            for pose, share, allowed in checks:
                rate = self.rate(pose, share)
                gaps = self.gaps(weights, pose, share)
                moving = rate > 1e-6
                safe = np.where(moving, rate, 1.0)
                need[pose, share] = []
                for k, (g, target) in enumerate(zip(gaps, (allowed, LID_CLEARANCE))):
                    # Past the first round, how much a column's gap changed with its factor: the lid's lowest point
                    # isn't always its margin (by the corners, and on folded lids), nor moves at the margin's rate.
                    slope = safe
                    if (pose, share, k) in previous:
                        f0, g0 = previous[pose, share, k]
                        step = factors - f0
                        with np.errstate(invalid="ignore", divide="ignore"):
                            measured = (g0 - g) / np.where(np.abs(step) > LID_STEP, step, np.nan)
                        slope = np.where(np.isfinite(measured), np.clip(measured, safe / 4.0, safe * 4.0), safe)
                        # A gap that went the wrong way (a folded lid's lowest point sinking as it's lowered) takes
                        # no step: following it lowered the inner corner of a game face to a tenth, notching it.
                        slope = np.where(np.isfinite(measured) & (measured <= 0.0), np.inf, slope)
                    previous[pose, share, k] = (factors, g)
                    need[pose, share].append(np.where(moving & np.isfinite(g), factors + (g - target) / slope, np.nan))
            # What each column must have (covered in the whole expression, and at the blink's peak), and what it
            # should (meeting LID_MEET into it as far as that doesn't press the lids into each other).
            least = need[SHUT_POSE, 1.0][0]
            if (BLINK_POSE, 1.0) in need:
                least = np.fmax(least, need[BLINK_POSE, 1.0][0])
            touch = np.where(np.isnan(need[SHUT_POSE, 1.0][1]), np.inf, need[SHUT_POSE, 1.0][1])
            target = np.fmax(least, np.fmin(need[SHUT_POSE, LID_MEET][0], touch))
            target = np.clip(np.where(np.isfinite(target), target, factors), 0.0, 1.0)
            factors = self.smooth(target)
            # Smoothing mustn't leave a column less than it must have: how much farther its lids must go is added,
            # spread along the lid (the most within LID_ALONG either way, averaged as far), so that no column is left
            # short. Spread as a distance as well as a factor, taking the less: by the corners, where the lids move
            # little, a small gap takes a big factor, which would close the columns next to them far past each
            # other, and the other way round. There, where the eye is open less than LID_CORNER of its most at rest,
            # it counts for less (the rays of `close_eyes` still see to it that the eye is shut).
            rate = np.maximum(self.rate(SHUT_POSE, 1.0), 1e-6)
            short = np.clip(np.where(np.isfinite(least), np.minimum(least, 1.0), 0.0) - factors, 0.0, None)
            short *= np.minimum(self.height / (LID_CORNER * self.height.max()), 1.0)
            lift = np.minimum(_spread_most(short * rate, self.xs) / rate, _spread_most(short, self.xs))
            factors = np.clip(factors + lift, 0.0, 1.0)
        return factors


def open_area(skin_bvh, eye):
    """How much of the eyeball shows through the skin seen from the front, in mm²."""
    xs, zs, _hits, mask = eye_opening(skin_bvh, eye)
    return float(mask.sum() * (xs[1] - xs[0]) * (zs[1] - zs[0]) * 1e6)


def turned_shows(skin_bvh, eye, side, back=0.0):
    """mm² of eyeball ``eye`` (of side ``side``; moved ``back`` metres back, its eye bone staying put) showing
    through the skin outside its opening at rest when turned EYE_TURN aside: (looking outward, looking inward)."""
    if back:
        eye = Eye(eye.center, eye.radius, eye.points + np.array((0.0, back, 0.0)), eye.tris, eye.found)
    xs, zs, hits, rest = eye_opening(skin_bvh, eye, TURN_SCAN_STEP, anywhere=True)
    cell = (xs[1] - xs[0]) * (zs[1] - zs[0]) * 1e6
    # Only where it comes in front of the skin: turning into a gap at the opening's corners, which neither the eyeball
    # nor the skin covered, isn't coming through.
    covered = ~rest & ~np.isnan(hits[:, :, 0])
    shows = []
    for outward in (True, False):
        # Turning about +Z takes the front (-Y) toward +X: outward for the left eye.
        angle = EYE_TURN if outward == (side == 'l') else -EYE_TURN
        c, s = math.cos(angle), math.sin(angle)
        turn = np.identity(4)
        turn[:2, :2] = ((c, -s), (s, c))
        turn[:3, 3] = eye.center - turn[:3, :3] @ eye.center
        mask = eye_opening(skin_bvh, eye.moved(turn), TURN_SCAN_STEP, anywhere=True)[3]
        shows.append(float((mask & covered).sum() * cell))
    return tuple(shows)


def eyeball_turns(skin_bvh, eyes):
    """{side: report} for the face's own eyeballs among ``eyes`` that come through the skin (``skin_bvh``) as they
    turn to look aside (see EYE_TURN): ``shows`` (`turned_shows`), ``offset`` (where the middle of the sphere closest
    to the eyeball lies from its eye bone, (across, forward, up) in mm, across positive toward the nose; None when it
    isn't shaped like a sphere) and ``back`` (how far back it has to go to stay covered, in mm; None if TURN_BACK_MAX
    doesn't do)."""
    report = {}
    for side, eye in sorted(eyes.items()):
        if not eye.found or eye.bvh is None:
            continue
        shows = turned_shows(skin_bvh, eye, side)
        if max(shows) <= TURN_SHOWS:
            continue
        center, radius, rms = fit_sphere(eye.points)
        offset = None
        if rms <= EYEBALL_RMS * radius:
            d = (center - eye.center) * 1000.0
            offset = (float(-d[0] if side == 'l' else d[0]), float(-d[1]), float(d[2]))
        # The least move back that keeps it covered, in steps twice TURN_BACK_STEP, then the one before tried too: moved
        # too far back (behind its eye bone), it comes through on the other side, so no halving.
        back = None
        for k in range(2, int(round(TURN_BACK_MAX / TURN_BACK_STEP)) + 1, 2):
            if max(turned_shows(skin_bvh, eye, side, k * TURN_BACK_STEP)) <= TURN_COVERED:
                k -= max(turned_shows(skin_bvh, eye, side, (k - 1) * TURN_BACK_STEP)) <= TURN_COVERED
                back = k * TURN_BACK_STEP * 1000.0
                break
        report[side] = {"shows": shows, "offset": offset, "back": back}
    return report


def turn_warning(side, turn):
    """The report's warning about eyeball ``side`` coming through the skin as it turns (an `eyeball_turns` report)."""
    name = "left" if side == 'l' else "right"
    out, inward = turn["shows"]
    looking = " and ".join("{:.1f} mm² looking {:s}".format(area, way)
                           for area, way in ((out, "outward"), (inward, "inward")) if area > TURN_SHOWS)
    text = "the {:s} eyeball comes through the skin around the eye when it looks aside ({:s}, turned {:.0f}°)".format(
        name, looking, math.degrees(EYE_TURN))
    offset = turn["offset"]
    if offset is not None and math.hypot(*offset) >= 0.5:
        parts = ["{:.1f} mm {:s}".format(abs(value), positive if value > 0 else negative)
                 for value, positive, negative in zip(offset, ("toward the nose", "in front", "above"),
                                                      ("away from the nose", "behind", "below"))
                 if abs(value) >= 0.5]
        text += ": the game turns it about its eye bone, and its middle is {:s} of that bone".format(", ".join(parts))
    if turn["back"] is not None:
        text += "; moving it {:.2f} mm back keeps it covered".format(turn["back"])
    else:
        text += "; moving it back by up to {:.0f} mm doesn't keep it covered".format(TURN_BACK_MAX * 1000.0)
    return text


def posed_opening(points, tris, names, weights, eye, side, skeleton, pose, share=1.0, step=SCAN_STEP, box=None):
    """`eye_opening` of eyeball ``eye`` (side ``side``) through the skin (``points``/``tris``, ``weights`` over
    ``names``) at ``share`` of the game's face animation ``pose`` (see Skeleton.deformations), with rays ``step``
    apart, within ``box`` when given."""
    deform = skeleton.deformations(pose, share)
    posed = skin_points(points, names, weights, deform)
    return eye_opening(bvh_of(posed, tris), eye.moved(deform.get(EYEBALL_BONE.format(side), np.eye(4))), step,
                       box=box)


def closing_share(points, tris, names, weights, eyes, skeleton, boxes=None, pose=SHUT_POSE):
    """The share of ``pose`` (see Skeleton.deformations) by which the skin (``points``/``tris``, ``weights`` over
    ``names``) covers all of the eyeballs ``eyes`` ({side: Eye}) seen from the front, to CLOSE_PRECISION; None
    when it doesn't even in the whole pose. ``boxes`` ({side: box}, see `Features.opening_box`) limit the scans
    to the openings at rest."""
    boxes = boxes or {}

    def closed(share):
        return not any(posed_opening(points, tris, names, weights, eye, side, skeleton, pose, share,
                                     box=boxes.get(side))[3].any()
                       for side, eye in eyes.items())

    if not eyes or not skeleton.deformations(pose) or not closed(1.0):
        return None
    low, high = 0.0, 1.0
    while high - low > CLOSE_PRECISION:
        middle = (low + high) / 2.0
        if closed(middle):
            high = middle
        else:
            low = middle
    return high


def close_eyes(points, tris, names, weights, features, labels, skeleton):
    """Make each eye of the skin (``points``/``tris``, weights over ``names``) shut in the game's Shut Eyes
    expression (SHUT_POSE), the lids just meeting all along, and closed at the peak of its blink (BLINK_POSE) too.
    Lids that meet more than CLOSE_SLACK of the Shut Eyes turn earlier, or press into each other there, are lowered a
    column at a time across the eye (`LidFit`), so that each column meets about when the expression is held, however
    the eye's shape differs from the game's along it: one factor for the whole eye left all but its last column to
    close pressing into each other. Then where the eyeball still shows in either pose, the lid weights are raised,
    fading out LID_FALLOFF from the margin, and fitted again from there; and when the eye still closes more than
    CLOSE_SLACK early, all of its lid weights are lowered alike, as far as the blink's peak still closes it. Returns
    (weights, {side: report}), a report having how much of the eyeball showed in Shut Eyes ``before`` and ``after``
    (mm²) and at the blink's peak after (``blink``, mm²), how far apart the lids stop in Shut Eyes where their weights
    can't go higher (``stuck``, mm), and for lids that met too early about the share of Shut Eyes they met at
    (``early``, else None), what their weights were scaled by on average across the eye (``lowered``) and about the
    share they meet at now (``meets``)."""
    weights = weights.copy()
    report = {}
    poses = [(pose, skeleton.deformations(pose)) for pose in (SHUT_POSE, BLINK_POSE)]
    head = names.index(HEAD) if HEAD in names else None
    for side, (upper, lower, eye) in features.eyes.items():
        up_cols, down_cols = lid_columns(names, side)
        # The poses that turn this eye's upper lid; none without Shut Eyes.
        turned = [(pose, deform) for pose, deform in poses if UPPER_LID + "01_" + side in deform]
        if not turned or turned[0][0] != SHUT_POSE or not up_cols:
            continue
        up_label, down_label = EYE_LABELS[side]
        inner = (upper[0] + lower[0]) / 2.0
        outer = (upper[-1] + lower[-1]) / 2.0
        near = np.linalg.norm(points - eye.center, axis=1) < 0.03
        span = outer[0] - inner[0]
        t = (points[:, 0] - inner[0]) / span if abs(span) > 1e-9 else np.zeros(len(points))
        above = points[:, 2] > inner[2] + t * (outer[2] - inner[2])
        up_verts = np.flatnonzero(near & ((above & (labels != down_label)) | (labels == up_label)))
        down_verts = np.flatnonzero(near & ((~above & (labels != up_label)) | (labels == down_label)))

        def falloff(verts, margin):
            d = np.abs(points[verts, 2] - polyline_z(margin, points[verts, 0]))
            return smoothstep(1.0 - d / LID_FALLOFF)

        up_fall = falloff(up_verts, upper)
        down_fall = falloff(down_verts, lower)
        order_u = np.argsort(upper[:, 0])
        order_l = np.argsort(lower[:, 0])
        box = features.opening_box(side)

        def opening(pose, at=1.0, lid_weights=None, step=SCAN_STEP):
            return posed_opening(points, tris, names, weights if lid_weights is None else lid_weights, eye, side,
                                 skeleton, pose, at, step, box)

        def area_of(pose, xs, zs, mask):
            """How much of the eyeball an opening in ``pose`` shows (mm²); 0 for a slit the blink's peak may leave."""
            if not mask.any() or pose == BLINK_POSE and mask.sum(0).max() * (zs[1] - zs[0]) <= BLINK_SLIT:
                return 0.0
            return float(mask.sum() * (xs[1] - xs[0]) * (zs[1] - zs[0]) * 1e6)

        def shows_in(pose, lid_weights=None, at=1.0, step=SCAN_STEP):
            """Whether the eyeball shows in ``pose`` (see `area_of`)."""
            xs, zs, _hits, mask = opening(pose, at, lid_weights, step)
            return area_of(pose, xs, zs, mask) > 0.0

        # How much showed in Shut Eyes with the weights as they came.
        xs, zs, _hits, mask = opening(SHUT_POSE)
        first = {SHUT_POSE: area_of(SHUT_POSE, xs, zs, mask)}
        # Each column across the eye lowered to meet about when Shut Eyes is held (and by the blink's peak): the
        # whole of the eye's lid weights (within 3 cm, both lids), by each vertex's place across the eye.
        lids = np.flatnonzero(near)
        lid_cols = up_cols + down_cols
        fit = LidFit(points, tris, names, weights, features, side, skeleton, up_verts, down_verts, lids, lid_cols, head)
        guess = fit.start()
        height = fit.height
        # Lids that meet within CLOSE_SLACK of the end and, away from the corners (where the lids join), press into
        # each other no more than LID_TOLERANCE there are left as they are, as on some of the game's own faces.
        _frontal, contact = fit.gaps(weights, SHUT_POSE, 1.0)
        trusted = height >= LID_CORNER * height.max()
        fitted = np.ones(len(fit.xs))
        fit_columns = not shows_in(SHUT_POSE, at=1.0 - CLOSE_SLACK) or contact[trusted].min() < -LID_TOLERANCE
        if fit_columns:
            fitted = fit.fit(guess)
        if fitted.min() < 1.0:
            weights = fit.weighted(fitted)
            # The rays may miss what the scans see (a lid's corner, an odd fold), and raising may not reach it: an
            # eye shut with the weights as they came isn't left open, the columns going back toward those weights
            # as little as shuts it (by bisection).
            if first[SHUT_POSE] <= 0.0 and shows_in(SHUT_POSE, weights):
                short, enough = 0.0, 1.0
                while enough - short > CLOSE_PRECISION:
                    middle = (short + enough) / 2.0
                    if shows_in(SHUT_POSE, fit.weighted(fitted + middle * (1.0 - fitted))):
                        short = middle
                    else:
                        enough = middle
                fitted = fitted + enough * (1.0 - fitted)
                weights = fit.weighted(fitted)
        # Raised for the whole Shut Eyes expression, then for the blink's peak: {pose: (before, after, stuck)}.
        shown = {}
        raised = False
        for pose, deform in turned:
            m_up = deform[UPPER_LID + "01_" + side]
            m_down = deform.get(LOWER_LID + "01_" + side)
            before = first.get(pose)
            after = None
            stuck = 0.0
            for round_ in range(LID_ROUNDS + 1):
                xs, zs, _hits, mask = opening(pose)
                area = area_of(pose, xs, zs, mask)
                before = area if before is None else before
                after = area
                if area <= 0.0 or round_ == LID_ROUNDS:
                    break
                need_up = np.ones(len(xs))
                need_down = np.ones(len(xs))
                stuck = 0.0
                cols = np.flatnonzero(mask.any(0))
                xq = xs[cols]
                pu = np.stack([np.interp(xq, upper[order_u, 0], upper[order_u, k]) for k in range(3)], 1)
                pl = np.stack([np.interp(xq, lower[order_l, 0], lower[order_l, k]) for k in range(3)], 1)
                tri_u, loc_u, _d = nearest_on(features.bvh, pu)
                tri_l, loc_l, _d = nearest_on(features.bvh, pl)
                wu = interpolate(weights, tris, tri_u, barycentric(points, tris, tri_u, loc_u))
                wl = interpolate(weights, tris, tri_l, barycentric(points, tris, tri_l, loc_l))
                for k, j in enumerate(cols):
                    rows = np.flatnonzero(mask[:, j])
                    gap = (zs[rows.max()] - zs[rows.min()]) + (zs[1] - zs[0]) + LID_OVERLAP
                    u = wu[k, up_cols].sum()
                    d = wl[k, down_cols].sum() if down_cols else 0.0
                    du = (m_up[:3, :3] @ pu[k] + m_up[:3, 3] - pu[k])[2]
                    if du < -1e-9 and u < 1.0:
                        target = min(1.0, u + gap / -du)
                        need_up[j] = target / max(u, 0.05)
                        gap -= (target - u) * -du
                    if gap > 0 and m_down is not None and down_cols and d < 1.0:
                        dd = (m_down[:3, :3] @ pl[k] + m_down[:3, 3] - pl[k])[2]
                        if dd > 1e-9:
                            target = min(1.0, d + gap / dd)
                            need_down[j] = target / max(d, 0.05)
                            gap -= (target - d) * dd
                    stuck = max(stuck, gap)
                changed = False
                for need, verts, columns, fall in ((need_up, up_verts, up_cols, up_fall),
                                                   (need_down, down_verts, down_cols, down_fall)):
                    if np.all(need <= 1.0) or not len(verts):
                        continue
                    pad = LID_SMOOTH // 2
                    padded = np.pad(need, pad, mode="edge")
                    widest = np.array([padded[i:i + LID_SMOOTH].max() for i in range(len(need))])
                    smoothed = np.convolve(np.pad(widest, pad, mode="edge"), np.ones(LID_SMOOTH) / LID_SMOOTH,
                                           mode="valid")
                    factor = np.interp(points[verts, 0], xs, np.maximum(smoothed, 1.0))
                    previous = weights[verts][:, columns].sum(1)
                    # The head gives what's needed first, as it takes what lowering frees: raised, then fitted
                    # down again, the brows and cheeks move the lids as much as before.
                    _scale_lid(weights, verts, columns, 1.0 + (factor - 1.0) * fall, head)
                    changed |= bool(np.abs(weights[verts][:, columns].sum(1) - previous).max() > 1e-4)
                raised |= changed
                if not changed:
                    break
            shown[pose] = (before, after, stuck)
        before, after, stuck = shown[SHUT_POSE]
        # The blink's peak is only kept closed when raising closed it.
        blink = shown.get(BLINK_POSE, (0.0, 0.0, 0.0))[1]
        # Raising goes past (LID_OVERLAP, over whole stretches of the lid): once the eye is shut, the columns are
        # fitted again from there, and kept if the scans still find it shut in both poses.
        if raised and after <= 0.0:
            trim = LidFit(points, tris, names, weights, features, side, skeleton, up_verts, down_verts, lids, lid_cols,
                          head)
            factors = trim.fit(np.ones(len(trim.xs)), blink=blink <= 0.0)
            if factors.min() < 1.0:
                trimmed = trim.weighted(factors)
                if not any(shows_in(pose, trimmed) for pose, _deform in turned if pose == SHUT_POSE or blink <= 0.0):
                    weights = trimmed
                    fitted = fitted * factors
        # Lids that still meet much earlier slide on past each other while the eyes stay shut: all of the eye's lid
        # weights are scaled by the least that still closes it CLOSE_SLACK / 2 before the whole Shut Eyes expression
        # (by bisection with rays twice as far apart) and at the blink's peak (with all of them, for its slit), then
        # checked with all of them. A lid's travel goes with its weight, so they met at about that share times the
        # scale. The columns were fitted to meet about there, so this is only for lids that cover the eye before
        # their margins meet.
        high = 1.0
        shut_factor = 1.0
        if after <= 0.0 and not opening(SHUT_POSE, 1.0 - CLOSE_SLACK)[3].any():

            def scaled(factor):
                out = weights.copy()
                _scale_lid(out, lids, lid_cols, factor, head)
                return out

            def shows(pose, at, factor, step=SCAN_STEP):
                xs, zs, _hits, mask = opening(pose, at, scaled(factor), step)
                return area_of(pose, xs, zs, mask) > 0.0

            def least(pose, at, low, step):
                high = 1.0
                while high - low > CLOSE_PRECISION:
                    middle = (low + high) / 2.0
                    if shows(pose, at, middle, step):
                        low = middle
                    else:
                        high = middle
                return high

            shut_factor = least(SHUT_POSE, 1.0 - CLOSE_SLACK / 2.0, 0.0, 2.0 * SCAN_STEP)
            high = shut_factor
            keep_blink = BLINK_POSE in shown and blink <= 0.0
            if keep_blink and shows(BLINK_POSE, 1.0, high):
                high = least(BLINK_POSE, 1.0, high, SCAN_STEP)
            while high < 1.0 and (shows(SHUT_POSE, 1.0, high) or keep_blink and shows(BLINK_POSE, 1.0, high)):
                high = min(1.0, high * 1.05)
            if high < 1.0:
                weights = scaled(high)
            else:
                shut_factor = 1.0
        # About the share of Shut Eyes the eye closed at as it came (its last column's margins met LID_MEET into it
        # with its factor; that times the share the lowering found, if the margins were off), reported when that's
        # more than CLOSE_SLACK early, with the factor on average across the opening and about the share they meet
        # at now (by the lowering, else by the rays).
        early = meets = None
        lowered = float(np.average(fitted, weights=height)) * high
        closed_at = LID_MEET * (float(guess.max()) if fit_columns else 1.0) * shut_factor
        if closed_at < 1.0 - CLOSE_SLACK:
            early = closed_at
            meets = min(1.0, (1.0 - CLOSE_SLACK / 2.0) * shut_factor / high) if high < 1.0 else fit.meets(weights)
        if blink > 0.0 and high < 1.0:
            xs, zs, _hits, mask = opening(BLINK_POSE)
            blink = area_of(BLINK_POSE, xs, zs, mask)
        report[side] = {"before": before, "after": after, "stuck": stuck * 1000.0 if after > 0.0 else 0.0,
                        "blink": blink, "early": early, "lowered": lowered, "meets": meets}
    return weights, report


def _cotan_laplacian(points, tris):
    """(edges (m, 2), weights (m,), lumped vertex areas) of the cotangent Laplacian of a mesh (``tris`` over
    ``points``). Edge weights below LAPLACIAN_FLOOR (edges facing obtuse corners) are raised to it, so smoothing with
    it never overshoots."""
    count = len(points)
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    edges, cots = [], []
    for (i, j), (p, q, r) in (((0, 1), (a, b, c)), ((1, 2), (b, c, a)), ((2, 0), (c, a, b))):
        u, v = p - r, q - r
        cross = np.linalg.norm(np.cross(u, v), axis=1)
        edges.append(np.sort(tris[:, [i, j]], axis=1))
        cots.append(0.5 * (u * v).sum(1) / np.maximum(cross, 1e-15))
    edges = np.vstack(edges)
    key = edges[:, 0] * count + edges[:, 1]
    unique, inverse = np.unique(key, return_inverse=True)
    weights = np.maximum(np.bincount(inverse.reshape(-1), np.concatenate(cots), minlength=len(unique)),
                         LAPLACIAN_FLOOR)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    mass = np.zeros(count)
    for k in range(3):
        np.add.at(mass, tris[:, k], area / 3.0)
    return np.stack([unique // count, unique % count], 1), weights, mass


def _screened_smooth(edges, weights, mass, values, free, length):
    """``values`` smoothed over ``free`` nodes, the others held: the minimum of the integral of |grad x|^2 +
    |x - values|^2 / length^2 (a screened Poisson equation, (L + M / length^2) x = M values / length^2), solved by
    conjugate gradients with a Jacobi preconditioner. ``length`` (per node) is how far the smoothing reaches."""
    count = len(values)
    free = free & (mass > 0.0)
    lam = mass / np.maximum(length, 1e-9) ** 2
    a, b = edges[:, 0], edges[:, 1]

    def apply(x):
        flow = weights * (x[a] - x[b])
        return np.bincount(a, flow, minlength=count) - np.bincount(b, flow, minlength=count) + lam * x

    diag = np.maximum(np.bincount(a, weights, minlength=count) + np.bincount(b, weights, minlength=count) + lam,
                      1e-30)
    x = values.astype(np.float64).copy()
    r = np.where(free, lam * values - apply(x), 0.0)
    z = r / diag
    p = z.copy()
    rz = float(r @ z)
    stop = SMOOTH_TOLERANCE * SMOOTH_TOLERANCE * rz
    for _ in range(SMOOTH_ITERATIONS):
        if rz <= stop:
            break
        q = np.where(free, apply(p), 0.0)
        step = rz / max(float(p @ q), 1e-300)
        x += step * p
        r -= step * q
        z = r / diag
        rz, previous = float(r @ z), rz
        p = z + (rz / max(previous, 1e-300)) * p
    return x


def _node_spacing(points, edges, count):
    """Mean length of the edges at each node."""
    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    total = np.bincount(edges[:, 0], length, minlength=count) + np.bincount(edges[:, 1], length, minlength=count)
    number = np.bincount(edges[:, 0], minlength=count) + np.bincount(edges[:, 1], minlength=count)
    return total / np.maximum(number, 1)


def smooth_lid_weights(points, tris, names, weights, features, reference, warped):
    """The lid weights of a custom face skin (``points``/``tris``, ``weights`` over ``names``, as taken from the
    game's face ``reference`` at the ``warped`` points), smoothed where the face's mesh is finer than the game's.

    Taken from the game's triangles, a lid's weight is linear across each of them and bends at their edges. And
    where a lid stands out from the game's (a thick, puffy lid fold), its vertices' closest points on the game's
    face fall on an edge of it (the game's lid crease), so rows of them take the same weight: the weight stops
    falling across the fold, then drops sharply above it. On the game's coarse mesh those bends are its own edges
    and don't show; on a finer custom lid they crumple it as the eye closes, with creases across it. So around each
    eye (within LID_SMOOTH_REACH of its center), the total weight of each lid's bones is smoothed over the skin, as
    far as LID_SMOOTH_SCALE of how much wider the game's triangles are than the face's there: not at all on the
    game's own mesh, whose weights stay the game's. The faint tail of a lid's weight up the socket and down the cheek
    (below LID_SMOOTH_FLOOR) keeps the game's, so the lids pull hardly more of the socket than before, and within
    LID_SMOOTH_KEEP of a lid's margin the skin keeps that lid's weight, which `close_eyes` fits the closing to. Each
    vertex keeps its split among the lid's bones; the head makes room, or takes what's freed (see `_scale_lid`)."""
    welded = Welded(points, tris)
    count = welded.count
    if not features.eyes or not count:
        return weights
    node_points = welded.points
    near = np.zeros(count, dtype=bool)
    for _upper, _lower, eye in features.eyes.values():
        near |= np.linalg.norm(node_points - eye.center, axis=1) < LID_SMOOTH_REACH
    work = np.flatnonzero(near)
    local = np.full(count, -1, dtype=np.int64)
    local[work] = np.arange(len(work))
    sub_tris = local[welded.tris]
    sub_tris = sub_tris[np.all(sub_tris >= 0, axis=1)]
    if not len(sub_tris):
        return weights
    edges, edge_weights, mass = _cotan_laplacian(node_points[work], sub_tris)
    # How far to smooth: by how much the game's triangles are wider than the face's where each node takes its
    # weights from, both measured in the game's space, where the face was warped to.
    node_warped = np.zeros((count, 3))
    node_warped[welded.node] = warped
    spacing = _node_spacing(node_warped[work], edges, len(work))
    game = Welded(reference.points, reference.tris)
    game_spacing = _node_spacing(game.points, game.edges, game.count)[game.node]
    tri, loc, _dist = nearest_on(reference.bvh(), node_warped[work])
    game_spacing = interpolate(game_spacing[:, None], reference.tris, tri,
                               barycentric(reference.points, reference.tris, tri, loc))[:, 0]
    length = LID_SMOOTH_SCALE * np.maximum(game_spacing - spacing, 0.0)
    copies = np.maximum(np.bincount(welded.node, minlength=count), 1).astype(np.float64)
    rows = local[welded.node]
    head = names.index(HEAD) if HEAD in names else None
    weights = weights.copy()
    for side, (upper, lower, eye) in features.eyes.items():
        at = node_points[work]
        movable = (np.linalg.norm(at - eye.center, axis=1) < LID_SMOOTH_REACH) & (length > LID_SMOOTH_MIN)
        for columns, margin in zip(lid_columns(names, side), (upper, lower)):
            if not columns:
                continue
            before = (np.bincount(welded.node, weights[:, columns].sum(1), minlength=count) / copies)[work]
            free = movable & (before > LID_SMOOTH_FLOOR) & (polyline_parameter(margin, at)[1] > LID_SMOOTH_KEEP)
            if not free.any():
                continue
            after = np.clip(_screened_smooth(edges, edge_weights, mass, before, free, length), 0.0, 1.0)
            factor = np.where(free, after / np.maximum(before, 1e-12), 1.0)
            verts = np.flatnonzero((rows >= 0) & (np.abs(factor[np.maximum(rows, 0)] - 1.0) > 1e-9))
            _scale_lid(weights, verts, columns, factor[rows[verts]], head)
    return weights


def limit_weights(weights, max_groups):
    """At most ``max_groups`` weights per vertex, none below MIN_WEIGHT, adding up to what they did."""
    total = weights.sum(1, keepdims=True)
    weights = np.where(weights >= MIN_WEIGHT, weights, 0.0)
    if weights.shape[1] > max_groups:
        order = np.argsort(-weights, axis=1)
        drop = order[:, max_groups:]
        rows = np.repeat(np.arange(len(weights)), drop.shape[1])
        weights[rows, drop.ravel()] = 0.0
    kept = weights.sum(1, keepdims=True)
    return np.where(kept > 1e-9, weights * (total / np.maximum(kept, 1e-9)), weights)


class FaceFit:
    """A custom face skin (``points``/``tris`` in the reference's model space, eyeballs ``eyes``) fitted to
    the game's face ``reference``: its ``features``, side ``labels`` and the ``warp`` onto the game's face."""

    def __init__(self, points, tris, reference, eyes):
        self.points = np.asarray(points, dtype=np.float64)
        self.tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
        self.reference = reference
        self.features = Features(self.points, self.tris, reference.skeleton, eyes)
        self.warp, self.landmarks = face_warp(self.features, reference.features(), reference.points)
        self.labels = geometric_labels(self.points, self.tris, self.features)
        self.warped = self.warp(self.points)

    def reference_weights(self, points=None, labels=None):
        """The game face's weights at ``points`` (default: the skin's vertices), warped onto it."""
        if points is None:
            return self.reference.transfer().weights_at(self.warped, self.labels,
                                                        vertex_normals(self.warped, self.tris))
        return self.reference.transfer().weights_at(self.warp(points), labels, None)


def _ring_weights(points, tris, weights, ring):
    """The neck ring's vertices get the game's ring weights (those of the closest game ring vertex)."""
    found = neck_ring(points, tris)
    if found is None:
        return weights
    ring_points, _normals, ring_weights = ring
    verts = found[2]
    d = np.linalg.norm(points[verts][:, None] - ring_points[None], axis=2)
    close = d.min(1) < RING_TOLERANCE
    weights = weights.copy()
    weights[verts[close]] = ring_weights[d.argmin(1)[close]]
    return weights


def skin_weights(fit, *, close=True, max_groups=DEFAULT_MAX_GROUPS):
    """Weights for a face skin from the game's face (see FaceFit): (names, weights, {side: eye report})."""
    reference = fit.reference
    weights = fit.reference_weights()
    names = list(reference.names)
    eyes = {}
    ring = reference.ring()
    if ring is not None and fit.features.ring is not None:
        weights = _ring_weights(fit.points, fit.tris, weights, ring)
    weights = smooth_lid_weights(fit.points, fit.tris, names, weights, fit.features, reference, fit.warped)
    if close and reference.skeleton.deformations(SHUT_POSE):
        weights, eyes = close_eyes(fit.points, fit.tris, names, weights, fit.features, fit.labels, reference.skeleton)
    return names, limit_weights(weights, max_groups), eyes


# -----------------------------------------------------------------------------
# Neck

class NeckMatch:
    """How to make a skin's neck ring the game's: for each ring vertex (``verts``), its new ``positions``,
    ``normals`` and ``weights`` (over ``names``), which were too far off to be the game's ring
    (``unmatched``) and how far each moves (``moved``)."""

    def __init__(self, verts, positions, normals, weights, names, unmatched, moved):
        self.verts = verts
        self.positions = positions
        self.normals = normals
        self.weights = weights
        self.names = names
        self.unmatched = unmatched
        self.moved = moved


def ring_polygon(ring_points):
    """The game's neck ring (``ring_points``, split copies included) as a closed polygon around its center."""
    node, count = fitting.weld_groups(np.asarray(ring_points, dtype=np.float64), fitting.WELD_DISTANCE)
    nodes = np.zeros((count, 3))
    nodes[node] = ring_points
    center = nodes.mean(0)
    order = np.argsort(np.arctan2(nodes[:, 1] - center[1], nodes[:, 0] - center[0]))
    return nodes[np.concatenate([order, order[:1]])]


def match_neck(points, tris, reference):
    """NeckMatch of the skin ``points``/``tris`` against the game's face, or None when the skin has no
    neck ring close to the game's. Ring vertices go onto the game's ring: onto its vertices where they are
    close to one, else onto its edges (with normals and weights in between)."""
    ring = reference.ring()
    found = neck_ring(points, tris)
    if ring is None or found is None:
        return None
    ring_points, ring_normals, ring_weights = ring
    _welded, _loop, verts = found
    node, count = fitting.weld_groups(ring_points, fitting.WELD_DISTANCE)
    nodes = np.zeros((count, 3))
    nodes[node] = ring_points
    center = nodes.mean(0)
    p = points[verts]
    if np.linalg.norm(p.mean(0) - center) > 0.01:
        return None
    node_normals = np.zeros((count, 3))
    np.add.at(node_normals, node, ring_normals)
    node_normals /= np.maximum(np.linalg.norm(node_normals, axis=1, keepdims=True), 1e-12)
    node_weights = np.zeros((count, ring_weights.shape[1]))
    np.add.at(node_weights, node, ring_weights)
    node_weights /= np.maximum(np.bincount(node, minlength=count).astype(np.float64), 1.0)[:, None]
    order = np.argsort(np.arctan2(nodes[:, 1] - center[1], nodes[:, 0] - center[0]))
    order = np.concatenate([order, order[:1]])
    polygon = nodes[order]
    s, d, _q = polyline_parameter(polygon, p)
    lengths = np.linalg.norm(np.diff(polygon, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lengths)]) / max(lengths.sum(), 1e-12)
    positions = np.zeros((len(verts), 3))
    normals = np.zeros((len(verts), 3))
    weights = np.zeros((len(verts), ring_weights.shape[1]))
    for i in range(len(verts)):
        k = int(np.clip(np.searchsorted(cum, s[i], side="right") - 1, 0, len(polygon) - 2))
        t = (s[i] - cum[k]) / max(cum[k + 1] - cum[k], 1e-12)
        if np.linalg.norm(p[i] - polygon[k]) < RING_TOLERANCE and t < 0.5:
            t = 0.0
        elif np.linalg.norm(p[i] - polygon[k + 1]) < RING_TOLERANCE and t >= 0.5:
            t = 1.0
        a, b = order[k], order[k + 1]
        positions[i] = nodes[a] * (1.0 - t) + nodes[b] * t
        n = node_normals[a] * (1.0 - t) + node_normals[b] * t
        normals[i] = n / max(np.linalg.norm(n), 1e-12)
        weights[i] = node_weights[a] * (1.0 - t) + node_weights[b] * t
    return NeckMatch(verts, positions, normals, weights, list(reference.names), d > RING_TOLERANCE,
                     np.linalg.norm(positions - p, axis=1))


def neck_weights(points, tris, reference):
    """The game's weights for the skin's neck: (vertices, weights over the reference's names) of the
    vertices whose closest game point has neck or upper back weight."""
    names = reference.names
    cols = [i for i, name in enumerate(names) if name in (NECK, UPPER_BACK)]
    if not cols:
        return np.zeros(0, dtype=np.int64), np.zeros((0, len(names)))
    top = reference.points[reference.weights[:, cols].sum(1) > 0, 2].max() + 0.005
    low = np.flatnonzero(points[:, 2] < top)
    normals = vertex_normals(points, tris)
    w = reference.transfer().weights_at(points[low], None, normals[low])
    has = w[:, cols].sum(1) > MIN_WEIGHT
    return low[has], w[has]


# -----------------------------------------------------------------------------
# Parts

PART_EYEBALL, PART_LASH, PART_FILM, PART_SHELL, PART_INSIDE, PART_EXTRA, PART_RIGID = (
    "EYEBALL", "LASH", "FILM", "SHELL", "INSIDE", "EXTRA", "RIGID")
# What parts inside the mouth (PART_INSIDE) turn out to be (see `sort_mouth`): teeth and gums, the tongue, the inside
# of the mouth (a bag or box lining it); and piercings on the tongue.
PART_TEETH, PART_TONGUE, PART_MOUTH, PART_PIERCING = "TEETH", "TONGUE", "MOUTH", "PIERCING"
MOUTH_KINDS = (PART_TEETH, PART_TONGUE, PART_MOUTH)


def opening_share(points, features, side):
    """The share of ``points`` that lie within eye ``side``'s opening seen from the front (between its
    margins): a tear film or eye shadow over the eyeball rather than lashes on a lid."""
    upper, lower, _eye = features.eyes[side]
    x = points[:, 0]
    inside = (x >= min(upper[:, 0].min(), lower[:, 0].min())) & (x <= max(upper[:, 0].max(), lower[:, 0].max()))
    between = inside & (points[:, 2] < polyline_z(upper, x)) & (points[:, 2] > polyline_z(lower, x))
    return float(between.mean()) if len(points) else 0.0


def fit_sphere(points):
    """(center, radius, rms distance from the sphere) of the sphere closest to ``points``."""
    a = np.hstack([2.0 * points, np.ones((len(points), 1))])
    b = (points * points).sum(1)
    solution = np.linalg.lstsq(a, b, rcond=None)[0]
    center = solution[:3]
    radius = math.sqrt(max(solution[3] + center @ center, 0.0))
    return center, radius, float(np.sqrt(np.mean((np.linalg.norm(points - center, axis=1) - radius) ** 2)))


def eyeball_side(points, skeleton, names=None, weights=None, label=""):
    """The eye (side) whose eyeball ``points`` are, or None: weighted to an eyeball bone, named like the
    game's eye material (_iri_), or a cap of a sphere near an eye bone that spans EYEBALL_SPAN both ways."""
    if not len(points):
        return None
    if names is not None and weights is not None:
        for side in SIDES:
            name = EYEBALL_BONE.format(side)
            if name in names and weights[:, names.index(name)].mean() > 0.5:
                return side
    for side in SIDES:
        bone = EYE_BONE.format(side)
        if not skeleton.has(bone):
            continue
        bone_head = skeleton.head(bone)
        if np.sign(points[:, 0].mean()) != np.sign(bone_head[0]) or np.linalg.norm(points.mean(0) - bone_head) > 0.03:
            continue
        if "_iri_" in label.lower():
            return side
        if len(points) < 12:
            continue
        center, radius, rms = fit_sphere(points)
        if not (0.006 < radius < 0.03) or rms > EYEBALL_RMS * radius or np.linalg.norm(center - bone_head) > 0.5 * radius:
            continue
        directions = (points - center) / radius
        across = np.degrees(np.arcsin(np.clip(directions[:, 0], -1.0, 1.0)))
        up = np.degrees(np.arcsin(np.clip(directions[:, 2], -1.0, 1.0)))
        if np.ptp(across) >= EYEBALL_SPAN and np.ptp(up) >= EYEBALL_SPAN:
            return side
    return None


def eyeball_bone(skeleton, side):
    """The bone eyeball ``side`` follows: its eyeball bone, or where the face skeleton has none (the game's
    faces 91 and 92), its eye bone, else the head."""
    for name in (EYEBALL_BONE.format(side), EYE_BONE.format(side)):
        if skeleton.has(name):
            return name
    return HEAD


def along_both_margins(points, features, side):
    """Whether ``points`` run along both lid margins of eye ``side``: RIM_SPAN of them closer to each margin,
    and near it."""
    upper, lower, _eye = features.eyes[side]
    du = polyline_parameter(upper, points)[1]
    dl = polyline_parameter(lower, points)[1]
    return min(float(((du < dl) & (du < LASH_DISTANCE)).mean()),
               float(((dl < du) & (dl < LASH_DISTANCE)).mean())) >= RIM_SPAN


def nearest_margin(features, points):
    """(eye side, the least distance of ``points`` to one of its lid margins) for the eye whose margins
    ``points`` come closest to, or None."""
    best = None
    for side, (upper, lower, _eye) in features.eyes.items():
        d = min(polyline_parameter(margin, points)[1].min() for margin in (upper, lower))
        if best is None or d < best[1]:
            best = (side, float(d))
    return best


def inside_mouth(center, skin_bvh, features, skeleton):
    """Whether a part with its middle at ``center`` is inside the mouth: within MOUTH_BOX of the lip bones (across,
    up and down, in front of them) and in front of the neck bone (not the back of the head), with the face's skin
    (``skin_bvh``) in front of it seen from the front. Without lip bones: behind the lip line, near it."""
    neck = skeleton.head(NECK)[1]
    middle = features.mouth_center
    if middle is None:
        lip = features.lip
        if lip is None or not lip[:, 0].min() - 0.002 < center[0] < lip[:, 0].max() + 0.002:
            return False
        order = np.argsort(lip[:, 0])
        yc = np.interp(center[0], lip[order, 0], lip[order, 1])
        zc = np.interp(center[0], lip[order, 0], lip[order, 2])
        return yc + 0.002 < center[1] < neck and abs(center[2] - zc) < 0.015
    across, height, front = MOUTH_BOX
    if (abs(center[0] - middle[0]) > across or abs(center[2] - middle[2]) > height or
            not middle[1] - front < center[1] < neck):
        return False
    hit = skin_bvh.ray_cast(Vector((center[0], middle[1] - 0.1, center[2])), Vector((0.0, 1.0, 0.0)), 0.2)
    return hit[0] is not None and hit[0][1] < center[1] - MOUTH_COVER


def classify_part(points, skin_bvh, features, skeleton, names=None, weights=None, label=""):
    """What a loose part (``points`` in the reference's model space) is: (kind, detail), detail being the
    eye side for eyeballs, lashes and films."""
    side = eyeball_side(points, skeleton, names, weights, label)
    if side is not None:
        return PART_EYEBALL, side
    _tri, _loc, dist = nearest_on(skin_bvh, points)
    on_skin = np.percentile(dist, 90) < SHELL_DISTANCE
    margin = nearest_margin(features, points)
    if on_skin and margin is not None and margin[1] < LASH_DISTANCE and dist.max() > LASH_STANDS_OUT:
        on_skin = False  # lashes sunk into the lid, not makeup on it: they still stand out somewhere
    if not on_skin and inside_mouth(points.mean(0), skin_bvh, features, skeleton):
        return PART_INSIDE, None
    if on_skin:
        return PART_SHELL, None
    if margin is not None and margin[1] < LASH_DISTANCE:
        share = opening_share(points, features, margin[0])
        if share > FILM_SHARE or (share > RIM_SHARE and along_both_margins(points, features, margin[0])):
            return PART_FILM, margin[0]
        return PART_LASH, margin[0]
    return PART_RIGID, None


def line_weights(features, line, skin_points_, skin_tris, skin_weights_, samples=96):
    """(``samples`` points spread evenly along ``line``, a polyline on the skin, and the skin's weights at
    them)."""
    line = resample(line, samples)
    tri, loc, _dist = nearest_on(features.bvh, line)
    return line, interpolate(skin_weights_, skin_tris, tri, barycentric(skin_points_, skin_tris, tri, loc))


def weights_along(line, weights, s):
    """``weights`` of evenly spread ``line`` samples interpolated at positions ``s`` (0..1 by length)."""
    position = np.asarray(s, dtype=np.float64) * (len(line) - 1)
    k = np.clip(np.floor(position).astype(np.int64), 0, len(line) - 2)
    t = np.clip(position - k, 0.0, 1.0)[:, None]
    return weights[k] * (1.0 - t) + weights[k + 1] * t


def film_weights(points, features, side, skin_points_, skin_tris, skin_weights_):
    """Weights for a film over an eye opening: each point between the upper margin's weights and the lower
    one's by its height between them, so it stretches with the lids."""
    upper_line, upper_w = line_weights(features, features.eyes[side][0], skin_points_, skin_tris, skin_weights_)
    lower_line, lower_w = line_weights(features, features.eyes[side][1], skin_points_, skin_tris, skin_weights_)
    x = points[:, 0]
    zu = polyline_z(features.eyes[side][0], x)
    zl = polyline_z(features.eyes[side][1], x)
    t = np.clip((points[:, 2] - zl) / np.maximum(zu - zl, 1e-6), 0.0, 1.0)[:, None]
    return (weights_along(upper_line, upper_w, polyline_parameter(upper_line, points)[0]) * t +
            weights_along(lower_line, lower_w, polyline_parameter(lower_line, points)[0]) * (1.0 - t))


def graph_nearest(points, tris, sources):
    """For each of ``points``: the one of ``sources`` (indices) closest along the edges of the mesh
    (``tris``, welded at split seams), or -1 when none is connected to it; and how far along the edges it is."""
    import heapq
    welded = Welded(points, tris)
    count = welded.count
    neighbours = [[] for _ in range(count)]
    lengths = np.linalg.norm(welded.points[welded.edges[:, 0]] - welded.points[welded.edges[:, 1]], axis=1)
    for (a, b), length in zip(welded.edges.tolist(), lengths.tolist()):
        neighbours[a].append((b, length))
        neighbours[b].append((a, length))
    dist = np.full(count, np.inf)
    owner = np.full(count, -1, dtype=np.int64)
    heap = []
    for source in np.asarray(sources, dtype=np.int64).tolist():
        node = int(welded.node[source])
        if dist[node] > 0.0:
            dist[node] = 0.0
            owner[node] = source
            heap.append((0.0, node))
    heapq.heapify(heap)
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist[node]:
            continue
        for other, length in neighbours[node]:
            if d + length < dist[other]:
                dist[other] = d + length
                owner[other] = owner[node]
                heapq.heappush(heap, (d + length, other))
    return owner[welded.node], dist[welded.node]


def across_line(line, points, s, d, q):
    """How far ``points`` lie from polyline ``line`` across it, given their position along it ``s`` (0..1), their
    distance ``d`` to it and closest points ``q`` (see `polyline_parameter`): past its ends, without how far past."""
    along = np.zeros(len(points))
    for end, tangent in ((s <= 0.0, line[0] - line[1]), (s >= 1.0, line[-1] - line[-2])):
        tangent = tangent / max(np.linalg.norm(tangent), 1e-12)
        along[end] = np.maximum((points[end] - q[end]) @ tangent, 0.0)
    return np.sqrt(np.maximum(d * d - along * along, 0.0))


class LashRoots:
    """Where each point of a lash part around eye ``side`` grows from: its root (``root``, the index of the
    point it hangs from, the closest along the part's surface among the points by a lash line), the lid
    (``lid``: 0 upper, 1 lower) and where the root is along that lid's lash line (``s``, 0..1 by length; ``d``,
    how far from it). ``both``: the part grows from both lids (lashes around the whole eye, a tear line along
    the opening's rim)."""

    def __init__(self, points, tris, features, side):
        self.side = side
        found = [polyline_parameter(features.lash_line(side, lid), points) for lid in (0, 1)]
        (su, du, qu), (sl, dl, ql) = found
        # A lid has lashes of the part when LASH_BEYOND of the part (at least 4 points) lies beyond its margin
        # (above the upper one, below the lower one), along LASH_COVER of it at least: lashes around the whole
        # eye grow from both lids, a strip reaching past one margin at a corner only from one.
        upper_margin, lower_margin, _eye = features.eyes[side]
        x = points[:, 0]
        across = (x >= min(upper_margin[:, 0].min(), lower_margin[:, 0].min())) & (
            x <= max(upper_margin[:, 0].max(), lower_margin[:, 0].max()))
        beyond = (across & (points[:, 2] > polyline_z(upper_margin, x)) & (du < LASH_DISTANCE),
                  across & (points[:, 2] < polyline_z(lower_margin, x)) & (dl < LASH_DISTANCE))
        lengths = [np.linalg.norm(np.diff(features.lash_line(side, lid), axis=0), axis=1).sum() for lid in (0, 1)]
        cover = []
        for lid, s in ((0, su), (1, sl)):
            columns = np.unique(np.floor(s[beyond[lid]] * lengths[lid] / LASH_ROOT_SPACING))
            cover.append(len(columns) * LASH_ROOT_SPACING / max(lengths[lid], 1e-9))
        enough = max(4, LASH_BEYOND * len(points))
        grows = [np.count_nonzero(beyond[lid]) >= enough and cover[lid] >= LASH_COVER for lid in (0, 1)]
        if not any(grows):
            # Mostly by one lid: the one it reaches past more, else the one it's closer to.
            if max(cover) > 0.0:
                grows[int(np.argmax(cover))] = True
            else:
                grows[0 if np.median(du) <= np.median(dl) else 1] = True
        self.both = all(grows)
        if self.both:
            upper = du <= dl
        else:
            upper = np.full(len(points), grows[0])
        # Roots every millimetre along each lid: the points there closest to its lash line, counting how much
        # farther from the eyeball's center than the innermost point there they are too, so lashes sunk into
        # the lid still grow from their ends by the eyeball, and strips over the eye from their edges on the lid.
        # Where lashes fan out past the ends of the strip's root edge, a millimetre of the lid may hold only their
        # tips: a millimetre whose closest point lies more than LASH_ROOT_FAR farther from the lash line (across
        # it, not counting how far past its ends) than the part's closest points do elsewhere (median) has none.
        roots = np.zeros(len(points), dtype=bool)
        radius = np.linalg.norm(points - features.eyes[side][2].center, axis=1)
        for lid, mine, s, d, q in ((0, upper, su, du, qu), (1, ~upper, sl, dl, ql)):
            if not mine.any():
                continue
            across = across_line(features.lash_line(side, lid), points, s, d, q)
            column = np.floor(s * lengths[lid] / LASH_ROOT_SPACING).astype(np.int64)
            found = []
            for c in np.unique(column[mine]):
                here = mine & (column == c)
                if d[here].min() < LASH_DISTANCE:
                    found.append((here, across[here].min()))
            limit = np.median([best for _here, best in found]) + LASH_ROOT_FAR if found else 0.0
            for here, best in found:
                if best <= limit:
                    score = d + radius - radius[here].min()
                    roots |= here & (score <= score[here].min() + LASH_ROOT_BAND)
        if not roots.any():
            roots[int(np.argmin(np.minimum(du, dl)))] = True
        owner, _length = graph_nearest(points, tris, np.flatnonzero(roots))
        self.root = np.where(owner >= 0, owner, np.arange(len(points)))
        self.lid = np.where(upper[self.root], 0, 1)
        self.s = np.where(self.lid == 0, su[self.root], sl[self.root])
        self.d = np.where(self.lid == 0, du[self.root], dl[self.root])


def harmonic_fill(points, tris, fixed, values, hold=None, along=None, across=1.0):
    """Values (columns of ``values``) at every one of ``points`` of a mesh (``tris``, welded at split seams):
    those given for the ``fixed`` points (indices; rows of ``values``) kept there, and between them the
    smoothest blend along the surface, each point the average of its neighbours weighted by closeness (a
    harmonic field). It varies continuously, stays within what the fixed points have (weights blend into
    weights: none negative, their sums kept) and follows the mesh rather than straight lines. ``hold`` (per
    fixed point, 1 by default) below 1 keeps a point's value only that much: it takes that share of it and the
    rest from its neighbours (none at 0). With ``along`` (every point's distance from the fixed points, along the
    mesh), an edge counts less the more it runs across that distance's rise, down to ``across`` as much for one
    running square to it: values then spread out along strands growing from the fixed points, and only a little
    from strand to strand. Points of a piece without fixed points take the closest fixed point's."""
    values = np.asarray(values, dtype=np.float64).reshape(len(fixed), -1)
    welded = Welded(points, tris)
    count = welded.count
    nodes = welded.node[np.asarray(fixed, dtype=np.int64)]
    field = np.zeros((count, values.shape[1]))
    held = np.zeros(count)
    if hold is None:
        hold = np.ones(len(nodes))
    hold = np.clip(np.asarray(hold, dtype=np.float64), 0.0, 1.0)
    use = hold > 0.0
    nodes, values, hold = nodes[use], values[use], hold[use]
    if not len(nodes):
        return field[welded.node]
    np.add.at(field, nodes, values)
    np.maximum.at(held, nodes, hold)
    given = held > 0.0
    field[given] /= np.bincount(nodes, minlength=count)[given][:, None]
    edges = welded.edges
    known = (held >= 1.0) | given & (np.bincount(edges.ravel(), minlength=count) == 0)
    # Pieces no fixed point reaches take the closest fixed point's values.
    label = hairing.components(count, edges)
    reached = np.zeros(label.max() + 1, dtype=bool)
    reached[label[given]] = True
    lost = np.flatnonzero(~reached[label])
    if len(lost):
        sources = np.flatnonzero(given)
        for start in range(0, len(lost), 2048):
            chunk = lost[start:start + 2048]
            d = np.linalg.norm(welded.points[chunk][:, None] - welded.points[sources][None], axis=2)
            field[chunk] = field[sources[d.argmin(1)]]
        known[lost] = True
    free = np.flatnonzero(~known)
    if len(free) and len(edges):
        # Each free point: (sum of w (x - neighbour)) + k (x - its value) = 0, w = 1 / edge length and k = 0, or
        # hold / (1 - hold) of the sum of its w when it's held a little; the fixed neighbours move to the right-hand
        # side. Solved by conjugate gradients (Jacobi preconditioned), all columns at once.
        length = np.maximum(np.linalg.norm(welded.points[edges[:, 0]] - welded.points[edges[:, 1]], axis=1),
                            SPREAD_EDGE)
        weight = 1.0 / length
        if along is not None:
            rise = np.zeros(count)
            rise[welded.node] = np.asarray(along, dtype=np.float64)
            steep = np.minimum(np.abs(rise[edges[:, 0]] - rise[edges[:, 1]]) / length, 1.0)
            weight *= across + (1.0 - across) * steep * steep
        a = np.concatenate([edges[:, 0], edges[:, 1]])
        b = np.concatenate([edges[:, 1], edges[:, 0]])
        weight = np.concatenate([weight, weight])
        degree = np.bincount(a, weight, minlength=count)
        index = np.full(count, -1, dtype=np.int64)
        index[free] = np.arange(len(free))
        inner = (index[a] >= 0) & (index[b] >= 0)
        rows, cols, w_inner = index[a[inner]], index[b[inner]], weight[inner]
        order = np.argsort(rows, kind="stable")
        rows, cols, w_inner = rows[order], cols[order], w_inner[order]
        border = (index[a] >= 0) & (index[b] < 0)
        rhs = np.zeros((len(free), field.shape[1]))
        np.add.at(rhs, index[a[border]], weight[border][:, None] * field[b[border]])
        pull = degree[free] * held[free] / np.maximum(1.0 - held[free], 1e-9)
        rhs += pull[:, None] * field[free]
        diagonal = np.maximum(degree[free] + pull, 1e-30)
        starts = np.flatnonzero(np.diff(np.concatenate([[-1], rows])))
        has = rows[starts] if len(rows) else np.zeros(0, dtype=np.int64)

        def apply(x):
            y = diagonal[:, None] * x
            if len(rows):
                y[has] -= np.add.reduceat(w_inner[:, None] * x[cols], starts, axis=0)
            return y

        x = rhs / diagonal[:, None]
        r = rhs - apply(x)
        z = r / diagonal[:, None]
        p = z.copy()
        rz = (r * z).sum(0)
        scale = np.maximum(np.linalg.norm(rhs, axis=0), 1e-30)
        for _ in range(SPREAD_ITERATIONS):
            if (np.linalg.norm(r, axis=0) / scale).max() < SPREAD_TOLERANCE:
                break
            ap = apply(p)
            alpha = rz / np.where(np.abs((p * ap).sum(0)) > 1e-300, (p * ap).sum(0), 1e-300)
            x += alpha * p
            r -= alpha * ap
            z = r / diagonal[:, None]
            rz_next = (r * z).sum(0)
            p = z + (rz_next / np.where(rz > 1e-300, rz, 1e-300)) * p
            rz = rz_next
        field[free] = np.maximum(x, 0.0)
    return field[welded.node]


def lash_weights(points, tris, roots, features, surface, names):
    """Weights for a lash part (``points``, where it will be, and ``tris``; see LashRoots) around an eye of the
    skin's ``features``: each root that sits on its lid (LASH_ATTACH) takes the weights of the skin there (its
    closest point, never on the other lid; ``surface``, a SidedTransfer of the skin with its new weights over
    ``names``), so it stays on the lid as it moves, and roots standing off the skin less of them the farther off
    they are (LASH_FLOAT). The rest of the part blends their weights smoothly along the strands growing from them
    (`harmonic_fill`, LASH_ACROSS): every strand moves with where it grows along the lid, without steps between
    strands, and lashes around the whole eye turn from one lid's weights into the other's about the corners
    (LASH_LID_BLEND, LASH_SIDE_BAND). Toward the tips some of the lid weight goes to the head (LASH_TIP_SHARE, by
    the distance from the roots on the lid along the part), so long lashes lag a little as the lid closes."""
    count = len(points)
    candidates = np.flatnonzero(roots.root == np.arange(count))
    lids = roots.lid[candidates]
    tri, bary = surface.lookup(points[candidates], np.array(EYE_LABELS[roots.side], dtype=np.int64)[lids])
    anchor = interpolate(surface.weights, surface.tris, tri, bary)
    gap = np.linalg.norm(interpolate(surface.points, surface.tris, tri, bary) - points[candidates], axis=1)
    # Per lid: its roots and how much each holds on to the skin's weights; how far every point is from the roots on
    # the lid along the part (the way its strand grows).
    hold = np.zeros(len(candidates))
    fixed = []
    for lid in (0, 1):
        mine = np.flatnonzero(lids == lid)
        if len(mine):
            hold[mine] = 1.0 - smoothstep((gap[mine] - np.percentile(gap[mine], 25) - LASH_ATTACH) / LASH_FLOAT)
            fixed.append(mine[hold[mine] > 0.0])
    length = graph_nearest(points, tris, candidates[hold >= 1.0])[1]
    length = np.where(np.isfinite(length), length, 0.0)
    fields = [harmonic_fill(points, tris, candidates[mine], anchor[mine], hold[mine], length, LASH_ACROSS)
              for mine in fixed]
    if len(fields) == 2:
        # Lashes around the whole eye: each lid's field where its strands are (1 at the upper roots, 0 at the lower
        # ones, spread likewise), turning into the other's over LASH_LID_BLEND of that about the corners, so no
        # strand takes weight from the other lid's roots.
        both = np.concatenate(fixed)
        upper = harmonic_fill(points, tris, candidates[both], (lids[both] == 0).astype(np.float64), hold[both],
                              length, LASH_ACROSS)[:, 0]
        share = smoothstep((upper - 0.5) / LASH_LID_BLEND + 0.5)
        # Whatever strand it's on, a point well above the upper margin goes with the upper lid, one well below the
        # lower margin with the lower lid (strands curling round a corner would be pushed into the other lid).
        upper_margin, lower_margin, _eye = features.eyes[roots.side]
        x, z = points[:, 0], points[:, 2]
        share = np.clip(share, smoothstep((z - polyline_z(upper_margin, x)) / LASH_SIDE_BAND),
                        1.0 - smoothstep((polyline_z(lower_margin, x) - z) / LASH_SIDE_BAND))[:, None]
        out = share * fields[0] + (1.0 - share) * fields[1]
    else:
        out = fields[0]
    head = names.index(HEAD) if HEAD in names else None
    up, down = lid_columns(names, roots.side)
    columns = up + down
    if head is not None and columns:
        fade = LASH_TIP_SHARE * smoothstep((length - LASH_TIP_START) / LASH_TIP_LENGTH)
        given = out[:, columns] * fade[:, None]
        out[:, columns] -= given
        out[:, head] += given.sum(1)
    return out


class LashFrame:
    """A lid's lash line with its frame, sampled evenly: ``points``, their position along it (``s``, 0..1 by
    length), the skin's outward ``normals`` there (smoothed along the lid), ``away`` (across the line, on the
    skin, away from the opening) and the line's ``length``."""

    def __init__(self, features, side, lid, count=100):
        line = features.lash_line(side, lid)
        self.length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        self.points = resample(line, count)
        self.s = np.linspace(0.0, 1.0, count)
        tangent = np.gradient(self.points, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        tri, loc, _dist = nearest_on(features.bvh, self.points)
        normals = interpolate(features.normals(), features.tris, tri,
                              barycentric(features.points, features.tris, tri, loc))
        normals = smooth_polyline(normals, passes=4)
        normals -= (normals * tangent).sum(1, keepdims=True) * tangent
        self.normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        away = np.cross(tangent, self.normals)
        # Turned away from the opening's center where that's clear, in the middle of the lid (by the corners it
        # isn't), and so all along: the line's tangent and normals turn smoothly, so their cross product does too.
        upper, lower, _eye = features.eyes[side]
        center = np.vstack([upper, lower]).mean(0)
        middle = len(away) // 2
        self.away = away if (self.points[middle] - center) @ away[middle] >= 0.0 else -away

    def at(self, s):
        """(points, normals, away) of the frame at positions ``s`` along the line."""
        position = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0) * (len(self.s) - 1)
        k = np.clip(np.floor(position).astype(np.int64), 0, len(self.s) - 2)
        t = (position - k)[:, None]
        out = []
        for values in (self.points, self.normals, self.away):
            v = values[k] * (1.0 - t) + values[k + 1] * t
            out.append(v if values is self.points else v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))
        return out


def smooth_along(s_from, values, s_to, width, weights=None):
    """``values`` at positions ``s_from`` along a line averaged at positions ``s_to`` with a Gaussian ``width``
    wide (in the same units), each counting by its ``weights`` when given."""
    d = (np.asarray(s_to)[:, None] - np.asarray(s_from)[None]) / width
    d = d * d
    kernel = np.exp(-0.5 * (d - d.min(1, keepdims=True)))
    if weights is not None:
        kernel = kernel * np.asarray(weights)[None]
    return kernel @ values / np.maximum(kernel.sum(1, keepdims=True), 1e-300)


def skin_depth(bvh, points, directions):
    """How far ``points`` lie out from the skin (``bvh``), preferably along unit ``directions`` (negative: inside
    it), as (depth, the skin's point there, the way out of the skin there): a point outside looks back along its
    direction for skin facing it, one inside looks forward for where it comes out; the closest point of the skin
    is taken instead when that way finds none within LASH_SNAP_REACH or finds it much farther than the closest
    (LASH_SNAP_DETOUR: past a lid's edge), or when the skin is closer than LASH_SNAP_TOLERANCE anyway (a ray from
    the surface may miss it)."""
    depth = np.zeros(len(points))
    surface = np.array(points, dtype=np.float64)
    out = np.array(directions, dtype=np.float64)
    for i, (p, n) in enumerate(zip(points, directions)):
        location, normal, _index, distance = bvh.find_nearest(Vector(p))
        if location is None:
            continue
        inside = (Vector(p) - location).dot(normal) < 0.0
        if distance >= LASH_SNAP_TOLERANCE:
            hit = bvh.ray_cast(Vector(p), Vector(n) if inside else -Vector(n), LASH_SNAP_REACH)
            if hit[0] is not None and (inside or hit[1].dot(Vector(n)) > 0.0) and (
                    hit[3] <= LASH_SNAP_DETOUR * distance + LASH_SNAP_TOLERANCE):
                depth[i] = -hit[3] if inside else hit[3]
                surface[i] = hit[0]
                continue
        depth[i] = -distance if inside else distance
        surface[i] = location
        out[i] = normal
    return depth, surface, out


def signed_skin_distance(bvh, points):
    """Signed distances of ``points`` to the skin (negative inside it) and the skin's normal at the closest
    points."""
    out = np.zeros(len(points))
    normals = np.zeros((len(points), 3))
    for i, p in enumerate(points):
        location, normal, _index, distance = bvh.find_nearest(Vector(p))
        if location is None:
            out[i] = np.inf
            continue
        out[i] = distance if (Vector(p) - location).dot(normal) >= 0.0 else -distance
        normals[i] = normal
    return out, normals


def posed_skins(points, tris, names, weights, skeleton):
    """[(BVHTree, deformations)] of the skin (``points``, ``tris``, ``weights`` over ``names``) in the poses that
    close the eyes, Shut Eyes and the blink's peak, for those ``skeleton`` has."""
    found = []
    for pose in (SHUT_POSE, BLINK_POSE):
        deform = skeleton.deformations(pose)
        if deform:
            found.append((bvh_of(skin_points(points, names, weights, deform), tris), deform))
    return found


def lash_offsets(points, roots, features, lift=0.0, poses=()):
    """How far to move each point of a lash part (``points``; see LashRoots) so it sits on the lids:
    roots floating off the lid or sunk into it move along the lid's normal (at its front edge, the lash line)
    until they sit LASH_ROOT_OUT and ``lift`` out from the skin; along the lid, they stay where they are unless
    they're well past the front edge (LASH_OFF_LID), and those go to where the game's lashes grow (LASH_ROOT_ALONG
    from the edge). What the roots need is averaged smoothly along each lid (LASH_SNAP_SMOOTH), and every point
    of the part moves by that average where it is along the lid, so the part keeps its shape; lashes spanning
    less than LASH_RIGID_SPAN move as one piece. Points aren't pushed into the skin (see LASH_INSIDE), at rest or
    in any of ``poses`` (the skin's BVHTree in the pose, its deformations, and the bone names and weights the part
    will move by), unless the move brings as many out of it."""
    side = roots.side
    bvh = features.bvh
    target = LASH_ROOT_OUT + lift
    frames = [(lid, LashFrame(features, side, lid)) for lid in (0, 1) if (roots.lid == lid).any()]
    if not frames:
        return np.zeros((len(points), 3))

    def needs(moved):
        """Per lid, with the part's points at ``moved``: (its roots' positions along the lid, what each needs, whether
        the part moves as one piece there)."""
        out = []
        for lid, frame in frames:
            own = np.unique(roots.root[roots.lid == lid])
            edge, normal, away = frame.at(roots.s[own])
            depth, surface, outward = skin_depth(bvh, moved[own], normal)
            # Where the part meets the lid: the roots deepest in the skin (or least off it) within a millimetre
            # along the lid. A strip sunk into the lid comes out by those, not by points beside them that stay out.
            at = roots.s[own] * frame.length
            beside = np.abs(at[:, None] - at[None]) < LASH_ROOT_SPACING
            keep = depth <= np.where(beside, depth[None], np.inf).min(1) + 1e-9
            own, edge, normal, away = own[keep], edge[keep], normal[keep], away[keep]
            depth, surface, outward = depth[keep], surface[keep], outward[keep]
            s = roots.s[own]
            root = moved[own]
            # Small errors are left alone: correct lashes (the game's own) don't move.
            amount = smoothstep((np.abs(depth - target) - LASH_SNAP_TOLERANCE) / LASH_SNAP_TOLERANCE)
            need = (surface + outward * target - root) * amount[:, None]
            # Roots well past the front edge (up the lid's front, down the cheek) go back to where the game's grow.
            past = ((root + need - edge) * away).sum(1) - LASH_ROOT_ALONG[lid] - LASH_OFF_LID
            off = smoothstep(past / LASH_OFF_LID_BLEND)[:, None]
            grow = edge + away * LASH_ROOT_ALONG[lid] + normal * target
            need = need * (1.0 - off) + (grow - root) * off
            # Roots needing much more than those around them along the lid (a strip's end crossing the hollow of the
            # eye's corner, off the skin where the rest lies on it) count for less: the part moves as most of its
            # roots need, and one floating off or sunk all along still moves all along.
            at = s * frame.length
            around = (np.abs(at[:, None] - at[None]) < LASH_SNAP_AROUND) & ~np.eye(len(at), dtype=bool)
            typical = np.array([np.median(need[row], axis=0) if row.any() else own_need
                                for row, own_need in zip(around, need)])
            spread = LASH_SNAP_SPREAD + LASH_SNAP_SHARE * np.linalg.norm(typical, axis=1)
            trust = np.clip(1.0 - (np.linalg.norm(need - typical, axis=1) / spread) ** 2, 0.0, 1.0) ** 2
            rigid = np.ptp(s) * frame.length < LASH_RIGID_SPAN
            if rigid:
                need = np.repeat((need * trust[:, None]).sum(0)[None] / max(trust.sum(), 1e-12), len(need), axis=0)
            out.append((at, need, rigid, trust))
        return out

    # Where each point is along each lid, and how much each lid's roots count there: all for a part growing from
    # one lid; by how close the point is to each lid's lash line for one growing from both.
    along = []
    for _lid, frame in frames:
        s_p, d_p, _q = polyline_parameter(frame.points, points)
        weight = 1.0 / np.maximum(d_p, 1e-5) ** 2 if len(frames) > 1 else np.ones(len(points))
        along.append((s_p * frame.length, weight))
    total_weight = sum(w for _s, w in along)
    # The offsets of all points: each lid's roots' needs averaged smoothly along it at each point, and again from
    # where that puts them, for up to LASH_SNAP_ROUNDS rounds (one average leaves some of what uneven roots need), so
    # that snapping again finds little left to do.
    offsets = np.zeros((len(points), 3))
    rigid = False
    for _round in range(LASH_SNAP_ROUNDS):
        step = np.zeros((len(points), 3))
        for (s, need, part_rigid, trust), (s_p, w) in zip(needs(points + offsets), along):
            step += w[:, None] * smooth_along(s, need, s_p, LASH_SNAP_SMOOTH, trust)
            rigid |= part_rigid
        offsets += step / total_weight[:, None]
        if np.linalg.norm(step / total_weight[:, None], axis=1).max() < LASH_SNAP_TOLERANCE:
            break
    # Nothing is pushed into the skin, at rest or in the poses (see LASH_INSIDE): the move is kept when it brings at
    # least as many points out of the skin as it pushes in, at rest and in each pose, and none far deeper; else it's
    # damped around the points it pushes in.
    checks = [(bvh, None)] + [(pose_bvh, (deform, names, weights)) for pose_bvh, deform, names, weights in poses]

    def depths(p):
        return [signed_skin_distance(skin, p if move is None else skin_points(p, move[1], move[2], move[0]))[0]
                for skin, move in checks]

    before = depths(points)
    # (A negative lift asks for the roots in the skin: that deep is allowed.)
    allowed = [np.where(d < 0.0, np.minimum(d, -LASH_COVERED) if k else d, 0.0) + min(target, 0.0) - LASH_INSIDE
               for k, d in enumerate(before)]
    floor = [np.minimum(d, -LASH_COVERED) + min(target, 0.0) - LASH_INSIDE for d in before]
    damp = np.ones(len(points))
    for round_ in range(LASH_INSIDE_ROUNDS + 1):
        moved = offsets * damp[:, None]
        after = depths(points + moved)
        pushed = [d < limit for d, limit in zip(after, allowed)]
        brought = [(was < -LASH_INSIDE) & (d >= -LASH_INSIDE) for was, d in zip(before, after)]
        if all(np.count_nonzero(p) <= np.count_nonzero(b) and (d >= low).all()
               for p, b, d, low in zip(pushed, brought, after, floor)):
            return moved
        if round_ == LASH_INSIDE_ROUNDS:
            break
        # How much of its move each point pushed in can take: its depth changes about linearly along the move
        # (LASH_INSIDE_SAFETY of that, as it doesn't quite).
        bad = np.flatnonzero(np.any(pushed, axis=0))
        share = damp[bad].copy()
        for d, was, limit, hit in zip(after, before, allowed, pushed):
            fraction = np.clip((was[bad] - limit[bad]) / np.maximum(was[bad] - d[bad], 1e-12), 0.0, 1.0)
            share = np.where(hit[bad], np.minimum(share, damp[bad] * fraction * LASH_INSIDE_SAFETY), share)
        if rigid:
            damp[:] = share.min()
            continue
        # Around each, the move fades smoothly down to that share (a Gaussian LASH_SNAP_SMOOTH wide), so the part
        # keeps its shape.
        lengths = (points * points).sum(1)
        for start in range(0, len(bad), 64):
            chunk = bad[start:start + 64]
            square = np.maximum(lengths[:, None] + lengths[chunk][None] - 2.0 * points @ points[chunk].T, 0.0)
            bump = np.exp(-0.5 * square / (LASH_SNAP_SMOOTH * LASH_SNAP_SMOOTH))
            candidate = share[start:start + 64][None] * bump + damp[:, None] * (1.0 - bump)
            damp = np.minimum(damp, candidate.min(1))
    return np.zeros((len(points), 3))


def extra_weights(points, fit):
    """The weights of the game face's other parts at ``points`` (a loose part of the custom face), when the
    part lies where they are once warped onto the game's face (EXTRA_DISTANCE), else None."""
    found = fit.reference.extras_transfer()
    if found is None:
        return None
    transfer, bvh = found
    warped = fit.warp(points)
    _tri, _loc, dist = nearest_on(bvh, warped)
    if np.median(dist) > EXTRA_DISTANCE:
        return None
    return transfer.weights_at(warped)


def one_piece(weights, points):
    """``weights`` averaged over the part when it's small enough (RIGID_SIZE) to move as one piece."""
    if np.linalg.norm(points.max(0) - points.min(0)) < RIGID_SIZE:
        return np.repeat(weights.mean(0)[None], len(points), axis=0)
    return weights


def rigid_weights(points, skin_bvh, skin_points_, skin_tris, skin_weights_):
    """One set of weights for a whole part: the skin's where the part touches it (within ATTACH_RANGE of its
    closest point to it), averaged."""
    tri, loc, dist = nearest_on(skin_bvh, points)
    touching = dist <= dist.min() + ATTACH_RANGE
    w = interpolate(skin_weights_, skin_tris, tri[touching],
                    barycentric(skin_points_, skin_tris, tri[touching], loc[touching]))
    closeness = np.exp(-((dist[touching] - dist.min()) / ATTACH_RANGE) ** 2)
    result = (w * closeness[:, None]).sum(0) / max(closeness.sum(), 1e-12)
    return np.repeat(result[None], len(points), axis=0)


# -----------------------------------------------------------------------------
# Mouth

def touching(a, b, gap=PIECE_GAP):
    """Whether parts ``a`` and ``b`` (FoundParts) touch: their triangles cross, or a point of one lies within ``gap``
    of the other's surface."""
    if np.any(a.points.min(0) > b.points.max(0) + gap) or np.any(b.points.min(0) > a.points.max(0) + gap):
        return False
    if len(a.tris) and len(b.tris):
        return bool(a.bvh().overlap(b.bvh()) or nearest_on(a.bvh(), b.points)[2].min() < gap or
                    nearest_on(b.bvh(), a.points)[2].min() < gap)
    return bool(np.linalg.norm(a.points[:, None] - b.points[None], axis=2).min() < gap)


def pieces(parts):
    """The loose parts (``parts``, FoundParts) grouped into pieces that move as one: parts touching each other (see
    `touching`), like a barbell's balls and bar. Lists of indices into ``parts``."""
    count = len(parts)
    parent = list(range(count))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a in range(count):
        for b in range(a + 1, count):
            if root(a) != root(b) and touching(parts[a], parts[b]):
                parent[root(b)] = root(a)
    groups = {}
    for k in range(count):
        groups.setdefault(root(k), []).append(k)
    return list(groups.values())


def tongue_weights(points, fit):
    """Weights for a tongue (``points``) over the game face's bones: the game's tongue's at the matching point, the
    tongue laid onto the game's from the tip (the 1st percentile of each's points front to back) and scaled by how
    much wider or narrower the game's is (between the 1st and 99th percentile across), up and down by the ratio of
    their heights: tip, middle and root move like the game's, and a tongue modelled only to its visible front isn't
    stretched down the game's throat. Without a game tongue, the game face's weights where it lands once warped."""
    found = fit.reference.mouth()[3]
    if found is None:
        return fit.reference_weights(points)
    tongue_points, tongue_tris, weights, bvh = found
    low, high = np.percentile(points, (1, 99), axis=0)
    game_low, game_high = np.percentile(tongue_points, (1, 99), axis=0)
    scale = (game_high - game_low) / np.maximum(high - low, 1e-6)
    mapped = np.empty_like(points)
    mapped[:, 0] = 0.5 * (game_low[0] + game_high[0]) + (points[:, 0] - 0.5 * (low[0] + high[0])) * scale[0]
    mapped[:, 1] = game_low[1] + (points[:, 1] - low[1]) * scale[0]
    mapped[:, 2] = game_low[2] + (points[:, 2] - low[2]) * scale[2]
    tri, loc, _dist = nearest_on(bvh, mapped)
    return interpolate(weights, tongue_tris, tri, barycentric(tongue_points, tongue_tris, tri, loc))


def tongue_line(skeleton):
    """The tongue bones' heads from the root to the tip, and one bone farther on toward the tip; None without two."""
    heads = [skeleton.head(name) for name in sorted(name for name in skeleton.names if name.startswith(TONGUE_BONES))]
    if len(heads) < 2:
        return None
    return np.array(heads + [2.0 * heads[-1] - heads[-2]])


def tongue_area(points, tris, fit):
    """(how much of a part's surface lies along the tongue bones (within TONGUE_REACH of `tongue_line`), its whole
    area): a tongue lies along them, teeth and the mouth's lining around them, a piercing on them is small. Without
    tongue bones, the share that lands on the game's tongue once warped onto its face stands in."""
    area = np.zeros(len(points))
    if len(tris):
        sides = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
        np.add.at(area, tris.ravel(), np.repeat(0.5 * np.linalg.norm(sides, axis=1) / 3.0, 3))
    line = tongue_line(fit.reference.skeleton)
    if line is not None:
        near = polyline_parameter(line, points)[1] < TONGUE_REACH
    else:
        reference = fit.reference
        tri, loc, _dist = nearest_on(reference.bvh(), fit.warp(points))
        nearest = reference.tris[tri, np.argmax(barycentric(reference.points, reference.tris, tri, loc), axis=1)]
        near = reference.mouth()[0][nearest] == 2
    return float(area[near].sum()), float(area.sum())


def under_tongue_line(part, fit):
    """The share of the tongue bones' line (TONGUE_SAMPLES points from the root to past the tip, those over the part
    front to back) under which the part lies, within TONGUE_DEPTH: all of it for a tongue (or the line runs inside
    it), next to none for a row of teeth around it. 1 without tongue bones."""
    line = tongue_line(fit.reference.skeleton)
    if line is None or not len(part.tris):
        return 1.0
    samples = resample(line, TONGUE_SAMPLES)
    low, high = part.points[:, 1].min(), part.points[:, 1].max()
    samples = samples[(samples[:, 1] >= low) & (samples[:, 1] <= high)]
    if not len(samples):
        return 0.0
    down = Vector((0.0, 0.0, -1.0))
    return float(np.mean([part.bvh().ray_cast(Vector(p), down, TONGUE_DEPTH)[0] is not None for p in samples]))


def game_landing(part, fit):
    """Where a part lands once warped onto the game's face: (the share of its points closest to the game's tongue,
    the share closest to its teeth and gums, the share within GAME_TEETH_GAP of those)."""
    reference = fit.reference
    tri, loc, dist = nearest_on(reference.bvh(), fit.warp(part.points))
    nearest = reference.tris[tri, np.argmax(barycentric(reference.points, reference.tris, tri, loc), axis=1)]
    region = reference.mouth()[0][nearest]
    teeth = region == 1
    return float((region == 2).mean()), float(teeth.mean()), float((teeth & (dist < GAME_TEETH_GAP)).mean())


def on_game_teeth(part, fit):
    """Whether a part lies on the game face's teeth and gums once warped onto it (half of it within GAME_TEETH_GAP of
    them): the game's own teeth, which a mod kept."""
    return game_landing(part, fit)[2] >= 0.5


def tongue_like(part, share, fit):
    """Whether a part inside the mouth, ``share`` times as much of its surface along the tongue bones as the game's
    tongue has, is a tongue rather than a row of teeth (on 176 mod faces: 3 of 160 tongues missed, 2 of 428 rows of
    teeth and gums taken): it has TONGUE_VOTE of that at least, and lands more on the game's tongue than on its teeth
    once warped (no row of teeth does), or lies under the tongue bones (`under_tongue_line`) and lands on the game's
    teeth no more than TONGUE_MARGIN more than on its tongue or has TONGUE_SURE of the share."""
    if share < TONGUE_VOTE:
        return False
    on_tongue, on_teeth, _close = game_landing(part, fit)
    if on_tongue > on_teeth:
        return True
    if under_tongue_line(part, fit) < TONGUE_UNDER:
        return False
    return on_teeth - on_tongue <= TONGUE_MARGIN or share >= TONGUE_SURE


def encloses(part, center):
    """Whether a part lies around ``center`` like a bag or box lining the mouth: rays from it up and down hit the part
    within MOUTH_REACH, and MOUTH_HITS of five do (up, down, both sides and back; the front is open)."""
    if not len(part.tris):
        return False
    origin = Vector(center)
    hits = [part.bvh().ray_cast(origin, Vector(direction), MOUTH_REACH)[0] is not None
            for direction in ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0))]
    return hits[0] and hits[1] and sum(hits) >= MOUTH_HITS


def sort_mouth(candidates, fit, skin_index):
    """What each part inside the mouth (``candidates``, FoundParts) is: a kind each, or None for one of the skin's own
    loose parts that's none of them (it keeps the skin's weights).

    The tongue is the part at least MOUTH_SIZE across with the most surface along the tongue bones for its size
    (`tongue_area`: along² / area) that lies under them (`under_tongue_line`, TONGUE_UNDER) and has at least TONGUE_VOTE
    as much of its surface along them as the game's tongue has. The mouth's inside is the biggest part around the
    tongue (or the other parts; `encloses`) that holds no teeth and isn't the game's own teeth (`on_game_teeth`). The
    rest are teeth, but for the skin's own loose parts found by themselves, which are teeth only when they lie on the
    game's."""
    kinds = [None] * len(candidates)
    game = fit.reference.mouth()[3]
    game_share = 0.0
    if game is not None:
        along, area = tongue_area(game[0], game[1], fit)
        game_share = along / max(area, 1e-12)
    best = None
    for k, f in enumerate(candidates):
        if np.ptp(f.points, axis=0).max() < MOUTH_SIZE:
            continue
        along, area = tongue_area(f.points, f.tris, fit)
        if along <= 0.0:
            continue
        share = along / max(area, 1e-12) / game_share if game_share > 0.0 else 1.0
        if not tongue_like(f, share, fit):
            continue
        score = along * along / max(area, 1e-12)
        if best is None or score > best[0]:
            best = (score, k)
    if best is not None:
        kinds[best[1]] = PART_TONGUE
    tongue = [candidates[k].points for k in range(len(candidates)) if kinds[k] == PART_TONGUE]
    small = [k for k, f in enumerate(candidates)
             if kinds[k] != PART_TONGUE and np.ptp(f.points, axis=0).max() < RIGID_SIZE]
    best = None
    for k, f in enumerate(candidates):
        if kinds[k] is not None or k in small:
            continue
        others = tongue or [g.points for j, g in enumerate(candidates) if j != k]
        if not others or not encloses(f, np.vstack(others).mean(0)):
            continue
        # Single teeth are set in their gums (their triangles cross them or touch them): a part holding a third
        # of them is gums, however much of the mouth it surrounds.
        held = sum(touching(candidates[j], f) for j in small)
        if (small and held >= max(1.0, len(small) / 3.0)) or on_game_teeth(f, fit):
            continue
        size = float(np.prod(np.ptp(f.points, axis=0)))
        if best is None or size > best[0]:
            best = (size, k)
    if best is not None:
        kinds[best[1]] = PART_MOUTH
    for k, f in enumerate(candidates):
        if kinds[k] is None:
            if f.mesh == skin_index and f.auto:
                kinds[k] = PART_TEETH if on_game_teeth(f, fit) else None
            else:
                kinds[k] = PART_TEETH
    return kinds


def row_share(points, teeth_points, teeth_up, lip=None):
    """How much each of ``points`` goes with the upper row of teeth (``teeth_points``, ``teeth_up`` their upper share):
    1 where it's ROW_BLEND closer to the upper teeth than to the lower ones, 0 the other way round, blending between.
    Without both rows, by the side of the lip line ``lip`` (above it: upper), or all upper."""
    upper = teeth_up > 0.5
    if upper.any() and not upper.all():
        distances = []
        for row in (upper, ~upper):
            tree = KDTree(int(row.sum()))
            for k, p in enumerate(teeth_points[row]):
                tree.insert(p, k)
            tree.balance()
            distances.append(np.array([tree.find(p)[2] for p in points]))
        return smoothstep((distances[1] - distances[0]) / ROW_BLEND * 0.5 + 0.5)
    if len(teeth_up):
        return np.full(len(points), float(upper.all()))
    if lip is None or len(lip) < 2:
        return np.ones(len(points))
    return smoothstep((points[:, 2] - polyline_z(lip, points[:, 0])) / ROW_BLEND * 0.5 + 0.5)


def row_bones(names, skeleton):
    """(the upper row's bone, the lower row's) among ``names``: the gum bones, or where the face skeleton has none,
    the head and the jaw (or the head)."""
    upper = UPPER_GUM if UPPER_GUM in names and skeleton.has(UPPER_GUM) else HEAD
    lower = LOWER_GUM if LOWER_GUM in names and skeleton.has(LOWER_GUM) else (
        JAW if JAW in names and skeleton.has(JAW) else HEAD)
    return names.index(upper), names.index(lower)


def fiedler_vector(count, edges, start):
    """The Fiedler vector of a connected graph (``count`` nodes, ``edges``): per node, the eigenvector of the second
    largest eigenvalue of D^-1/2 A D^-1/2, scaled by D^-1/2; its sign cuts the graph where it's thinnest (spectral
    bisection). Up to ROWS_DENSE nodes by a dense eigensolver, more by Lanczos (fully reorthogonalized, at most
    ROWS_LANCZOS steps) started from ``start`` (heights: the cut looked for shows up first)."""
    a, b = edges[:, 0], edges[:, 1]
    degree = np.bincount(a, minlength=count) + np.bincount(b, minlength=count)
    degree = np.sqrt(np.maximum(degree, 1).astype(np.float64))
    if count <= ROWS_DENSE:
        matrix = np.zeros((count, count))
        matrix[a, b] = matrix[b, a] = 1.0 / (degree[a] * degree[b])
        return np.linalg.eigh(matrix)[1][:, -2] / degree
    trivial = degree / np.linalg.norm(degree)
    steps = min(ROWS_LANCZOS, count - 1)
    q = np.asarray(start, dtype=np.float64) - np.mean(start)
    q -= trivial * (trivial @ q)
    if np.linalg.norm(q) < 1e-12:
        q = np.cos(np.arange(count) * 0.7)
        q -= trivial * (trivial @ q)
    q /= np.linalg.norm(q)
    basis = np.zeros((steps, count))
    alpha = np.zeros(steps)
    beta = np.zeros(steps)
    used = steps
    for j in range(steps):
        basis[j] = q
        y = q / degree
        z = (np.bincount(a, y[b], count) + np.bincount(b, y[a], count)) / degree
        alpha[j] = q @ z
        for _ in range(2):
            z -= basis[:j + 1].T @ (basis[:j + 1] @ z)
            z -= trivial * (trivial @ z)
        beta[j] = np.linalg.norm(z)
        if beta[j] < 1e-10:
            used = j + 1
            break
        q = z / beta[j]
    tridiagonal = np.diag(alpha[:used]) + np.diag(beta[:used - 1], 1) + np.diag(beta[:used - 1], -1)
    return (basis[:used].T @ np.linalg.eigh(tridiagonal)[1][:, -1]) / degree


def _spread_distance(count, edges, length, distance, limit):
    """Shortest distances along ``edges`` (of ``length``) from the nodes where ``distance`` is 0, followed no farther
    than ``limit`` (beyond: infinite). Bellman-Ford, every edge at once."""
    a = np.concatenate([edges[:, 0], edges[:, 1]])
    b = np.concatenate([edges[:, 1], edges[:, 0]])
    length = np.concatenate([length, length])
    for _ in range(count):
        candidate = distance[a] + length
        better = (candidate < distance[b] - 1e-12) & (candidate <= limit)
        if not better.any():
            break
        distance = distance.copy()
        np.minimum.at(distance, b[better], candidate[better])
    return distance


def _best_threshold(heights, above):
    """(threshold, mistakes): the cut of ``heights`` that best gives ``above`` (bool) as heights > threshold."""
    order = np.argsort(heights, kind="stable")
    wanted = above[order]
    mistakes = np.concatenate([[0], np.cumsum(wanted)]) + (~wanted).sum() - np.concatenate([[0], np.cumsum(~wanted)])
    k = int(np.argmin(mistakes))
    sorted_heights = heights[order]
    if k == 0:
        return sorted_heights[0] - 1.0, int(mistakes[k])
    if k == len(sorted_heights):
        return sorted_heights[-1] + 1.0, int(mistakes[k])
    return 0.5 * (sorted_heights[k - 1] + sorted_heights[k]), int(mistakes[k])


def _split_rows(points, edges):
    """Each node's share of the upper row for a big connected piece of teeth (``points`` of its welded nodes,
    ``edges``), or None when it's one row. It's cut where it's thinnest (`fiedler_vector`): two rows when the halves
    lie ROWS_APART apart, mostly above each other (within ROWS_LEAN of upright); halves side by side are the arms of
    one U-shaped gum. The cut is fitted with a plane (the best of every pitch within ROWS_PITCH): where they differ,
    stretches touching the cut go by the plane (the cut wanders over broad walls, like a throat), the others by the
    cut (crowns meeting at the bite, which a plane can't follow, don't join the other row). Within ROWS_HANDOVER of
    the cut, along the mesh, the share eases to a half."""
    count = len(points)
    above = fiedler_vector(count, edges, points[:, 2]) > 0.0
    if above.all() or not above.any():
        return None
    offset = points[above].mean(0) - points[~above].mean(0)
    if offset[2] < 0.0:
        above, offset = ~above, -offset
    if np.linalg.norm(offset) < ROWS_APART or offset[2] < math.cos(math.radians(ROWS_LEAN)) * np.linalg.norm(offset):
        return None
    best = None
    for degrees in range(-ROWS_PITCH, ROWS_PITCH + 1):
        turn = math.radians(degrees)
        heights = points @ np.array((0.0, -math.sin(turn), math.cos(turn)))
        threshold, mistakes = _best_threshold(heights, above)
        if best is None or mistakes < best[0]:
            best = (mistakes, heights > threshold)
    plane = best[1]
    disputed = above != plane
    if disputed.any():
        on_cut = np.zeros(count, dtype=bool)
        on_cut[edges[above[edges[:, 0]] != above[edges[:, 1]]].ravel()] = True
        stretch = hairing.components(count, edges[disputed[edges[:, 0]] & disputed[edges[:, 1]]])
        touches = np.zeros(stretch.max() + 1, dtype=bool)
        touches[stretch[disputed & on_cut]] = True
        above = np.where(disputed & touches[stretch], plane, above)
    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    share = above.astype(np.float64)
    for row in (True, False):
        distance = _spread_distance(count, edges, length, np.where(above != row, 0.0, np.inf), ROWS_HANDOVER)
        near = (above == row) & np.isfinite(distance)
        t = np.clip(distance[near] / ROWS_HANDOVER, 0.0, 1.0)
        share[near] = 0.5 + (0.5 * t if row else -0.5 * t)
    return share


def _points_down(points):
    """Whether teeth (``points``) point down, wider on top than below seen from above (an upper row), up (False), or
    None when that's unclear."""
    if len(points) < 6:
        return None
    z = points[:, 2]
    middle = 0.5 * (z.min() + z.max())
    top, bottom = points[z > middle], points[z <= middle]
    if len(top) < 3 or len(bottom) < 3:
        return None
    spread_top = math.sqrt(np.prod(np.ptp(top[:, :2], axis=0) + 1e-6))
    spread_bottom = math.sqrt(np.prod(np.ptp(bottom[:, :2], axis=0) + 1e-6))
    if max(spread_top, spread_bottom) < 1.2 * min(spread_top, spread_bottom):
        return None
    return spread_top > spread_bottom


def _rows_of_groups(points, group, count, bite):
    """Whether each of ``count`` groups of teeth that move as one (``group``: each of ``points``'s; a gum with its
    teeth, half a mouth, a loose fang) is in the upper row. They're cut into two rows where their middle heights are
    best told apart (two-means, by the square root of their sizes); two rows when something stacks across the cut
    (seen from above, ROWS_CELL cells holding both, the upper higher) or the rows lie ROWS_GAP apart. Else they're
    one row: the side of the height ``bite`` they're on, or, within ROWS_SURE of it, the way their teeth point."""
    sizes = np.bincount(group, minlength=count).astype(np.float64)
    heights = np.bincount(group, points[:, 2], count) / sizes
    middle = float(np.average(heights, weights=sizes))
    down = None if abs(middle - bite) >= ROWS_SURE else _points_down(points)
    one_row = np.full(count, middle > bite if down is None else down)
    if count == 1:
        return one_row
    weights = np.sqrt(sizes)
    order = np.argsort(heights, kind="stable")
    z, w = heights[order], weights[order]
    best = None
    for k in range(1, count):
        low, high = slice(0, k), slice(k, count)
        spread = ((w[low] * (z[low] - np.average(z[low], weights=w[low])) ** 2).sum() +
                  (w[high] * (z[high] - np.average(z[high], weights=w[high])) ** 2).sum())
        if best is None or spread < best[0]:
            best = (spread, k)
    k = best[1]
    upper = np.zeros(count, dtype=bool)
    upper[order[k:]] = True
    cells = np.floor(points[:, :2] / ROWS_CELL).astype(np.int64)
    cells -= cells.min(0)
    cell = cells[:, 0] * (cells[:, 1].max() + 1) + cells[:, 1]
    row = upper[group]
    middles = np.full((2, cell.max() + 1), np.nan)
    for r in (0, 1):
        mine = row == r
        low = np.full(middles.shape[1], np.inf)
        high = np.full(middles.shape[1], -np.inf)
        np.minimum.at(low, cell[mine], points[mine, 2])
        np.maximum.at(high, cell[mine], points[mine, 2])
        there = np.isfinite(low)
        middles[r, there] = 0.5 * (low[there] + high[there])
    both = ~np.isnan(middles).any(0)
    if int((middles[1, both] > middles[0, both]).sum()) < 2 and z[k] - z[k - 1] < ROWS_GAP:
        return one_row
    return upper


def teeth_rows(points, tris, part, fit):
    """Each teeth vertex's share of the upper row (1 upper, 0 lower), from the teeth's own shape: ``points``/``tris``
    all the teeth (every mesh's together), ``part`` each vertex's loose part. Nothing depends on where the game's
    teeth are, so teeth sitting lower, farther back, smaller or tilted are told apart the same.

    Welded and connected, the teeth fall into blocks; a loose part under RIGID_SIZE across is one block whatever its
    seams (a tooth never tears). A big block holding both rows (gums joined at the back, both rows in one mesh) is cut
    into them (`_split_rows`). A block touching (within ROWS_TOUCH) one at least ROWS_RATIO times its size sits in it
    (a tooth in its gum, never in the tooth it bites on): in a two-row block it takes the side of what it touches,
    else it moves with it. What's left, groups moving as one, are sorted into rows (`_rows_of_groups`), the custom
    face's lip line (else the mouth's middle) standing in for the bite's height when there's only one row."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    count = len(points)
    if not count:
        return np.zeros(0)
    welded = Welded(points, tris)
    node, nodes = welded.node, welded.count
    node_points, node_edges = welded.points, welded.edges
    connected = hairing.components(nodes, node_edges)[node]
    part_ids, part_index = np.unique(np.asarray(part).ravel(), return_inverse=True)
    part_index = part_index.ravel()
    low = np.full((len(part_ids), 3), np.inf)
    high = np.full((len(part_ids), 3), -np.inf)
    np.minimum.at(low, part_index, points)
    np.maximum.at(high, part_index, points)
    small = (high - low).max(1) < RIGID_SIZE
    block = np.unique(np.where(small[part_index], -1 - part_index, connected), return_inverse=True)[1].ravel()
    blocks = int(block.max()) + 1
    low = np.full((blocks, 3), np.inf)
    high = np.full((blocks, 3), -np.inf)
    np.minimum.at(low, block, points)
    np.maximum.at(high, block, points)
    size = (high - low).max(1)
    node_block = np.zeros(nodes, dtype=np.int64)
    node_block[node] = block
    by_block = np.argsort(node_block, kind="stable")
    starts = np.searchsorted(node_block[by_block], np.arange(blocks + 1))
    up = np.full(count, np.nan)
    node_up = np.zeros(nodes)
    two_rows = np.zeros(blocks, dtype=bool)
    # Big blocks holding both rows.
    for b in np.flatnonzero(size >= RIGID_SIZE):
        mine = by_block[starts[b]:starts[b + 1]]
        if len(mine) < 8:
            continue
        local = np.full(nodes, -1, dtype=np.int64)
        local[mine] = np.arange(len(mine))
        edges = local[node_edges]
        edges = edges[np.all(edges >= 0, axis=1)]
        if not len(edges) or hairing.components(len(mine), edges).max() > 0:
            continue
        share = _split_rows(node_points[mine], edges)
        if share is None:
            continue
        two_rows[b] = True
        node_up[mine] = share
        verts = block == b
        up[verts] = share[local[node[verts]]]
    # Blocks sitting in much bigger ones, smallest first (a stud joins its tooth before the tooth is placed).
    group = np.arange(blocks)

    def root(k):
        while group[k] != k:
            group[k] = group[group[k]]
            k = group[k]
        return k

    placed = two_rows.copy()
    for b in np.argsort(size, kind="stable"):
        if two_rows[b]:
            continue
        mine = by_block[starts[b]:starts[b + 1]]
        near = np.flatnonzero(np.all((node_points >= low[b] - ROWS_TOUCH) & (node_points <= high[b] + ROWS_TOUCH),
                                     axis=1))
        near = near[size[node_block[near]] >= ROWS_RATIO * size[b]]
        if not len(mine) or not len(near):
            continue
        tree = KDTree(len(mine))
        for k, p in enumerate(node_points[mine]):
            tree.insert(p, k)
        tree.balance()
        hit = near[np.array([tree.find(p)[2] for p in node_points[near]]) < ROWS_TOUCH]
        if not len(hit):
            continue
        targets, hits = np.unique(node_block[hit], return_counts=True)
        target = targets[np.argmax(hits)]
        if two_rows[target]:
            up[block == b] = float(node_up[hit[node_block[hit] == target]].mean() > 0.5)
            placed[b] = True
        else:
            group[root(b)] = root(target)
    roots = np.array([root(b) for b in range(blocks)])
    # A group with a member placed by a two-row block follows it (a stud on a tooth in a gum holding both rows).
    for r in np.unique(roots[placed & ~two_rows]):
        members = np.flatnonzero(roots == r)
        if placed[members].all():
            continue
        known = np.isin(block, members[placed[members]])
        up[np.isin(block, members[~placed[members]])] = float(up[known].mean() > 0.5)
        placed[members] = True
    # The groups left: two rows, or one.
    open_ = np.isnan(up)
    if open_.any():
        lip = fit.features.lip
        if lip is not None and len(lip):
            bite = float(np.median(lip[:, 2]))
        elif fit.features.mouth_center is not None:
            bite = float(fit.features.mouth_center[2])
        else:
            bite = float(np.median(points[:, 2]))
        ids, index = np.unique(roots[block[open_]], return_inverse=True)
        rows = _rows_of_groups(points[open_], index.ravel(), len(ids), bite)
        up[open_] = rows[index.ravel()].astype(np.float64)
    return np.clip(up, 0.0, 1.0)


# -----------------------------------------------------------------------------
# Planning

class Mesh:
    """A mesh the face tools work on: ``points`` (the reference's model space), ``tris``, its current
    weights (``names``, ``weights`` (n, len(names))) and loose ``parts``; ``label`` holds its names (the
    object's, its materials'), which may tell what it is."""

    def __init__(self, name, points, tris, names, weights, label=""):
        self.name = name
        self.label = label or name
        self.points = np.asarray(points, dtype=np.float64)
        self.tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
        self.names = list(names)
        self.weights = np.asarray(weights, dtype=np.float64).reshape(len(self.points), len(self.names))
        self.parts, self.part_count = loose_parts(self.points, self.tris)


def face_cover(mesh, reference):
    """The share of the game's face ``reference`` (a sample of its skin) that ``mesh`` lies on (within 4 mm)."""
    game = reference.points[::max(1, len(reference.points) // 400)]
    if not len(mesh.tris):
        return 0.0
    _tri, _loc, dist = nearest_on(bvh_of(mesh.points, mesh.tris), game)
    return float((dist < 0.004).mean())


def find_skin(meshes, reference):
    """Index of the face skin among ``meshes``: the one with the game's neck ring (if several, the biggest of
    those covering SKIN_COVER of the game's face, else the one covering the most of it: a body in one piece has
    the neck opening too), else the one covering the most of the game's face (at least SKIN_COVER). None when
    none is it."""
    def cover(mesh):
        return face_cover(mesh, reference)

    ring = reference.ring()
    with_ring = []
    if ring is not None:
        center = ring[0].mean(0)
        for i, mesh in enumerate(meshes):
            if not len(mesh.tris):
                continue
            found = neck_ring(mesh.points, mesh.tris)
            if found is not None and np.linalg.norm(found[0].points[found[1]].mean(0) - center) < 0.01:
                with_ring.append(i)
    if len(with_ring) == 1:
        return with_ring[0]
    if with_ring:
        covers = {i: cover(meshes[i]) for i in with_ring}
        return max(with_ring, key=lambda i: (min(covers[i], SKIN_COVER), len(meshes[i].points)))
    # Without the neck opening (cut off, say): the mesh covering the most of the game's face, and at least
    # SKIN_COVER of it (lashes or a mask lie on the face too, but cover little of it).
    best = None
    for i, mesh in enumerate(meshes):
        if not len(mesh.tris):
            continue
        share = cover(mesh)
        if share >= SKIN_COVER and (best is None or share > best[0]):
            best = (share, i)
    return None if best is None else best[1]


def find_eyes(meshes, skeleton, radius, skip=None):
    """{side: Eye} of the eyeballs among ``meshes`` (parts weighted to an eyeball bone, or shaped like an
    eyeball about an eye bone); a sphere of the game's ``radius`` for an eye without one."""
    found = {}
    for i, mesh in enumerate(meshes):
        if i == skip:
            continue
        for part in range(mesh.part_count):
            verts = np.flatnonzero(mesh.parts == part)
            if len(verts) < 8:
                continue
            side = eyeball_side(mesh.points[verts], skeleton, mesh.names, mesh.weights[verts], mesh.label)
            if side is None:
                continue
            lookup = np.full(len(mesh.points), -1, dtype=np.int64)
            lookup[verts] = np.arange(len(verts))
            tris = lookup[mesh.tris]
            tris = tris[np.all(tris >= 0, axis=1)]
            points, all_tris = found.get(side, (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)))
            found[side] = (np.vstack([points, mesh.points[verts]]), np.vstack([all_tris, tris + len(points)]))
    eyes = {}
    for side in SIDES:
        bone = EYE_BONE.format(side)
        if not skeleton.has(bone):
            continue
        center = skeleton.head(bone)
        if side in found and len(found[side][1]):
            points, tris = found[side]
            eyes[side] = Eye(center, float(np.median(np.linalg.norm(points - center, axis=1))), points, tris, True)
        elif radius > 0.0:
            eyes[side] = Eye(center, radius)
    return eyes


def over(names, weights, to_names):
    """``weights`` over bone ``names`` re-indexed to ``to_names`` (names missing there are dropped)."""
    column = {name: i for i, name in enumerate(to_names)}
    out = np.zeros((len(weights), len(to_names)))
    for j, name in enumerate(names):
        if name in column:
            out[:, column[name]] = weights[:, j]
    return out


def region_mask(points, lines, inner, outer):
    """1 within ``inner`` of any of the polylines ``lines``, fading to 0 at ``outer``."""
    d = np.full(len(points), np.inf)
    for line in lines:
        if line is not None and len(line) >= 2:
            d = np.minimum(d, polyline_parameter(line, points)[1])
    return 1.0 - smoothstep((d - inner) / max(outer - inner, 1e-9))


class Plan:
    """What the face tools will do to a set of meshes: ``goals`` (mesh index -> weights over ``names`` for
    every vertex) for the vertices in ``masks`` (mesh index -> which vertices change), ``kinds`` (mesh index
    -> {kind: loose parts}), ``neck`` (NeckMatch of the skin), ``lashes`` (mesh index -> (vertices, offsets)
    that snap lashes onto the lash lines) and a ``report``."""

    def __init__(self):
        self.names = []
        self.goals = {}
        self.masks = {}
        self.kinds = {}
        self.neck = None
        self.lashes = {}
        self.report = {"eyes": {}, "eyeballs": [], "warnings": []}


# Which kinds of parts each choice of ``parts`` of `plan_face` weights: always, and when near its region.
PART_CHOICES = {
    'ALL': ({PART_EYEBALL, PART_LASH, PART_FILM, PART_SHELL, PART_TEETH, PART_TONGUE, PART_MOUTH, PART_PIERCING,
             PART_EXTRA, PART_RIGID}, set()),
    'EYES': ({PART_LASH, PART_FILM}, {PART_SHELL, PART_EXTRA, PART_RIGID}),
    'MOUTH': ({PART_TEETH, PART_TONGUE, PART_MOUTH, PART_PIERCING}, {PART_SHELL, PART_EXTRA, PART_RIGID}),
    'LASHES': ({PART_LASH}, set()),
    'NONE': (set(), set()),
}
# What a mesh can be set as on the Face panel (Face Weights' Meshes; see `part_kinds`), besides the face itself.
ROLE_EYEBALLS, ROLE_LASHES, ROLE_MOUTH, ROLE_OTHER = "EYEBALLS", "LASHES", "MOUTH", "OTHER"


class FoundPart:
    """A loose part (``verts`` of mesh ``mesh``, at ``points``, with its triangles ``tris`` over them) and what it is:
    ``kind`` with its ``detail`` (the eye side of eyeballs, lashes and films; for a part inside the mouth not sorted
    yet, the kinds it may be); ``auto`` when that was told by its place and shape rather than its mesh's role;
    ``inside`` when it was found inside the mouth (a stud there attaches to the teeth and tongue too); ``pierce`` when
    it may turn out a piercing on the tongue; ``extra``, the weights of the game's part where it is (PART_EXTRA);
    ``used``, whether it gets weights."""

    def __init__(self, mesh, verts, points, tris, kind, detail=None, auto=True, extra=None):
        self.mesh = mesh
        self.verts = verts
        self.points = points
        self.tris = tris
        self.kind = kind
        self.detail = detail
        self.auto = auto
        self.extra = extra
        self.inside = kind == PART_INSIDE
        self.pierce = auto
        self.used = True
        self._bvh = None

    def bvh(self):
        if self._bvh is None:
            self._bvh = bvh_of(self.points, self.tris)
        return self._bvh


def _stacked(parts):
    """(points, triangles over them, the first row of each part) of ``parts`` (FoundParts) stacked."""
    if not parts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
    starts = np.cumsum([0] + [len(f.points) for f in parts[:-1]])
    return (np.vstack([f.points for f in parts]), np.vstack([f.tris + start for f, start in zip(parts, starts)]),
            starts)


def nearest_eye(points, skeleton):
    """The eye (side) whose eye bone is closest to the middle of ``points``."""
    center = points.mean(0)
    sides = [side for side in SIDES if skeleton.has(EYE_BONE.format(side))]
    if not sides:
        return 'l' if center[0] >= 0.0 else 'r'
    return min(sides, key=lambda side: np.linalg.norm(skeleton.head(EYE_BONE.format(side)) - center))


def part_kinds(meshes, skin_index, part_meshes, fit, roles, wanted, skin_mouth=False, focus=None):
    """Every loose part of the meshes ``part_meshes`` (and with ``skin_mouth`` the skin's own loose parts inside the
    mouth, besides its main part) as FoundParts. A mesh's ``roles`` (a set of ROLE_*) decide what its parts are:
    EYEBALLS: eyeballs (with other roles: the parts shaped like one); LASHES: lashes or films over the eye (or brows and
    makeup when they lie on the skin); MOUTH: inside the mouth, wherever they are. Other meshes' parts are told apart by
    their place and shape (`classify_part`). Parts inside the mouth are then sorted into teeth, tongue and the mouth's
    inside (`sort_mouth`); small ones on the tongue, away from the teeth, are piercings, and small ones that aren't one
    of a set of teeth (TEETH_SET) studs moving as one piece. Kinds not ``wanted`` aren't sorted out. With ``focus``
    (mesh indices), only those meshes are looked at in full; of the others only the parts by the mouth, which parts
    inside it may attach to."""
    skeleton = fit.reference.skeleton
    features = fit.features
    middle = features.mouth_center
    found = []

    def by_mouth(points):
        if middle is None:
            return True
        center = 0.5 * (points.min(0) + points.max(0))
        return bool(np.all(np.abs(center - middle) <= 2.0 * np.array((MOUTH_BOX[0], MOUTH_BOX[2] + 0.04,
                                                                      MOUTH_BOX[1]))))

    def make(i, verts, bvh, mine):
        mesh = meshes[i]
        pts = mesh.points[verts]
        auto, extra, pierce = False, None, False
        side = None
        if ROLE_EYEBALLS in mine:
            side = eyeball_side(pts, skeleton, mesh.names, mesh.weights[verts], mesh.label)
            if side is None and mine == {ROLE_EYEBALLS}:
                side = nearest_eye(pts, skeleton)
        if side is not None:
            kind, detail = PART_EYEBALL, side
        elif ROLE_MOUTH in mine:
            # Sorted like the parts found inside the mouth by their place: what each is goes by its shape.
            kind, detail, auto, pierce = PART_INSIDE, set(MOUTH_KINDS), True, True
        else:
            kind, detail = classify_part(pts, bvh, features, skeleton, mesh.names, mesh.weights[verts], mesh.label)
            if ROLE_LASHES in mine:
                if kind not in (PART_LASH, PART_FILM, PART_SHELL):
                    margin = nearest_margin(features, pts)
                    kind, detail = (PART_LASH, margin[0]) if margin is not None else (PART_SHELL, None)
            else:
                auto = pierce = True
                if kind in (PART_INSIDE, PART_RIGID) and PART_EXTRA in wanted:
                    # Where the game's face has a part of its own (ears, horns, beards), its weights.
                    extra = extra_weights(pts, fit)
                    if extra is not None:
                        kind = PART_EXTRA
                if kind == PART_INSIDE:
                    detail = set(MOUTH_KINDS)
        part = FoundPart(i, verts, pts, part_tris(mesh, verts), kind, detail, auto, extra)
        part.pierce = pierce
        return part

    for i in part_meshes:
        mesh = meshes[i]
        for k in range(mesh.part_count):
            verts = np.flatnonzero(mesh.parts == k)
            if focus is None or i in focus or by_mouth(mesh.points[verts]):
                found.append(make(i, verts, features.bvh, roles.get(i, set())))
    if skin_mouth:
        # The skin's loose parts besides its main one (the face) that lie inside the mouth, measured from the face.
        mesh = meshes[skin_index]
        sizes = np.bincount(mesh.parts, minlength=mesh.part_count)
        main = int(np.argmax(sizes)) if len(sizes) else 0
        face_bvh = bvh_of(mesh.points, mesh.tris[np.all(mesh.parts[mesh.tris] == main, axis=1)])
        # The Face set under Mouth too has teeth among its parts inside the mouth, wherever the game's are; its other
        # loose parts stay skin.
        mine = ROLE_MOUTH in roles.get(skin_index, set())
        for k in range(mesh.part_count):
            if k != main:
                part = make(skin_index, np.flatnonzero(mesh.parts == k), face_bvh, set())
                if part.kind == PART_INSIDE:
                    part.auto = part.auto and not mine
                    found.append(part)
    if not set(MOUTH_KINDS) & wanted:
        return [f for f in found if f.kind != PART_INSIDE]
    inside = [f for f in found if f.kind == PART_INSIDE]
    for f, kind in zip(inside, sort_mouth(inside, fit, skin_index)):
        f.kind = kind
    found = [f for f in found if f.kind is not None]
    # Parts lying on the skin but closer to the teeth or tongue than to it (front teeth right behind the lips, gems on
    # them) are parts of the teeth, not of the lips: as teeth they take the row they sit in (or move as one piece with
    # what they're on, see TEETH_SET).
    mouth = [f for f in found if f.kind in (PART_TEETH, PART_TONGUE)]
    shells = [f for f in found if f.kind == PART_SHELL and f.auto and middle is not None and
              np.all(np.abs(f.points.mean(0) - middle)[[0, 2]] <= MOUTH_BOX[:2])]
    if mouth and shells:
        mouth_bvh = bvh_of(*_stacked(mouth)[:2])
        for f in shells:
            if np.median(nearest_on(mouth_bvh, f.points)[2]) < np.median(nearest_on(features.bvh, f.points)[2]):
                f.kind, f.inside, f.pierce = PART_TEETH, True, True
        # ...and so are those of a mesh of teeth (at least half of its parts teeth, the rest such parts).
        for i in sorted({f.mesh for f in shells if f.kind == PART_SHELL}):
            mine = [f for f in found if f.mesh == i]
            rest = [f for f in mine if f.kind == PART_SHELL]
            if all(f.kind == PART_TEETH or any(f is s for s in shells) for f in mine) and len(rest) <= len(mine) / 2:
                for f in rest:
                    f.kind, f.inside, f.pierce = PART_TEETH, True, True
    # Small parts found inside the mouth that pass into the tongue or touch it, closer to it than to any teeth, are
    # piercings on the tongue (a barbell's balls and bar together), not teeth.
    tongue = [f for f in found if f.kind == PART_TONGUE]
    small = [f for f in found if f.kind == PART_TEETH and f.pierce and np.ptp(f.points, axis=0).max() < PIERCING_SIZE]
    if tongue and small:
        tongue_bvh = bvh_of(*_stacked(tongue)[:2])
        teeth = [f for f in found if f.kind == PART_TEETH]
        for i in sorted({f.mesh for f in small}):
            mine = [f for f in small if f.mesh == i]
            for piece in pieces(mine):
                members = [mine[k] for k in piece]
                pts, tris, _starts = _stacked(members)
                if np.ptp(pts, axis=0).max() >= PIERCING_SIZE:
                    continue
                distance = nearest_on(tongue_bvh, pts)[2]
                through = bool(bvh_of(pts, tris).overlap(tongue_bvh)) if len(tris) else False
                if not through and (distance <= ATTACH_RANGE).mean() < PIERCING_SHARE:
                    continue
                rest = [f for f in teeth if not any(f is m for m in members)]
                to_teeth = float(nearest_on(bvh_of(*_stacked(rest)[:2]), pts)[2].min()) if rest else np.inf
                if distance.min() < to_teeth:
                    for f in members:
                        f.kind = PART_PIERCING
    # Small parts found inside the mouth that aren't one of a set of teeth (TEETH_SET of them in their mesh, or set in
    # a bigger part of the teeth) are piercings or studs: they move as one piece with what they're on.
    teeth = [f for f in found if f.kind == PART_TEETH]
    small = [f for f in teeth if f.auto and np.ptp(f.points, axis=0).max() < RIGID_SIZE]
    if small:
        counts = {}
        for f in small:
            counts[f.mesh] = counts.get(f.mesh, 0) + 1
        big = [f for f in teeth if np.ptp(f.points, axis=0).max() >= RIGID_SIZE]
        big_bvh = bvh_of(*_stacked(big)[:2]) if big else None
        for f in small:
            if counts[f.mesh] < TEETH_SET and (big_bvh is None or nearest_on(big_bvh, f.points)[2].min() >= ROWS_TOUCH):
                f.kind = PART_RIGID
    return found


def mouth_weights(found, fit, names, skin_w, face_tris, report):
    """{id(FoundPart): weights over ``names``} of the parts inside the mouth: teeth and gums all on the upper or the
    lower gum bone (`teeth_rows` tells them apart, every mesh's teeth together), the tongue the game's tongue's
    (`tongue_weights`, every tongue part together) and the inside of the mouth the weights of what's around it on its
    side (`row_share`): the face (its new weights ``skin_w``, over ``face_tris``) and the teeth, never the tongue, so
    neither the teeth nor the face pass through it. Counts go into ``report['mouth']``."""
    out = {}
    teeth = [f for f in found if f.kind == PART_TEETH]
    tongue = [f for f in found if f.kind == PART_TONGUE]
    linings = [f for f in found if f.kind == PART_MOUTH]
    if not (teeth or tongue or linings):
        return out
    tongue_points, _tongue_tris, tongue_starts = _stacked(tongue)
    teeth_points, teeth_tris, starts = _stacked(teeth)
    teeth_up = np.zeros(0)
    teeth_w = np.zeros((0, len(names)))
    if teeth:
        part = np.concatenate([np.full(len(f.verts), k) for k, f in enumerate(teeth)])
        teeth_up = teeth_rows(teeth_points, teeth_tris, part, fit)
        upper, lower = row_bones(names, fit.reference.skeleton)
        teeth_w = np.zeros((len(teeth_points), len(names)))
        teeth_w[:, upper] += teeth_up
        teeth_w[:, lower] += 1.0 - teeth_up
        for f, start in zip(teeth, starts):
            out[id(f)] = teeth_w[start:start + len(f.verts)]
    if tongue:
        weights = over(fit.reference.names, tongue_weights(tongue_points, fit), names)
        for f, start in zip(tongue, tongue_starts):
            out[id(f)] = weights[start:start + len(f.verts)]
    if linings:
        # The face and the teeth, each side labelled: the inside of the mouth takes the upper side's weights where it
        # goes with the upper teeth, the lower side's where it goes with the lower teeth.
        labels = np.concatenate([fit.labels, np.where(teeth_up > 0.5, MOUTH_UPPER, MOUTH_LOWER)])
        transfer = SidedTransfer(np.vstack([fit.points, teeth_points]),
                                 np.vstack([face_tris, teeth_tris + len(fit.points)]),
                                 np.vstack([skin_w, teeth_w]), labels)
        for f in linings:
            share = row_share(f.points, teeth_points, teeth_up, fit.features.lip)[:, None]
            up = transfer.weights_at(f.points, np.full(len(f.points), MOUTH_UPPER))
            down = transfer.weights_at(f.points, np.full(len(f.points), MOUTH_LOWER))
            out[id(f)] = share * up + (1.0 - share) * down
    rows = [teeth_up[start:start + len(f.verts)] for f, start in zip(teeth, starts)]
    report["mouth"] = {
        "upper": sum(1 for r in rows if r.min() >= 0.5), "lower": sum(1 for r in rows if r.max() < 0.5),
        "both": sum(1 for r in rows if r.min() < 0.5 <= r.max()), "tongue": len(tongue), "inside": len(linings),
        "piercings": sum(1 for f in found if f.kind == PART_PIERCING)}
    return out


def attach_surfaces(found, mouth, fit, skin_w, face_tris):
    """What rigid parts attach to, as (BVHTree, points, triangles, weights) for `rigid_weights`: the face (its new
    weights ``skin_w``, over ``face_tris``); the face with its parts inside the mouth (``mouth``: their new weights, by
    id), for studs found inside it; and the tongue alone, for piercings on it (or None, without a tongue)."""
    face = (bvh_of(fit.points, face_tris), fit.points, face_tris, skin_w)
    inside = [f for f in found if f.kind in MOUTH_KINDS and id(f) in mouth]
    if not inside:
        return face, face, None
    points, tris, _starts = _stacked(inside)
    all_points = np.vstack([fit.points, points])
    all_tris = np.vstack([face_tris, tris + len(fit.points)])
    with_mouth = (bvh_of(all_points, all_tris), all_points, all_tris,
                  np.vstack([skin_w] + [mouth[id(f)] for f in inside]))
    tongue = [f for f in inside if f.kind == PART_TONGUE]
    on_tongue = None
    if tongue:
        tongue_points, tongue_tris, _starts = _stacked(tongue)
        on_tongue = (bvh_of(tongue_points, tongue_tris), tongue_points, tongue_tris,
                     np.vstack([mouth[id(f)] for f in tongue]))
    return face, with_mouth, on_tongue


def piece_weights(members, surface, whole=False):
    """Weights for a piece of touching rigid parts (``members``, FoundParts) on ``surface`` ((BVHTree, points,
    triangles, weights)), {id: weights}: each part touching the surface (within ATTACH_RANGE) its own (`rigid_weights`),
    the others the average of those (a barbell's balls take its bar's), so a chain lying along the skin follows it link
    by link; when none touches it (a chain hanging off the skin), each part its own. With ``whole`` (a piercing), the
    whole piece as one."""
    bvh = surface[0]
    if not whole:
        near = [f for f in members if nearest_on(bvh, f.points)[2].min() <= ATTACH_RANGE] or members
        out = {id(f): rigid_weights(f.points, *surface) for f in near}
        shared = np.mean([out[id(f)][0] for f in near], axis=0)
        for f in members:
            if id(f) not in out:
                out[id(f)] = np.repeat(shared[None], len(f.points), axis=0)
        return out
    points = np.vstack([f.points for f in members])
    weights = rigid_weights(points, *surface)[0]
    return {id(f): np.repeat(weights[None], len(f.points), axis=0) for f in members}


def near_region(points, features, region):
    """Whether ``points`` come within the outer reach of the eyes' region (the margins, EYE_REGION) or the
    mouth's (the lip line, MOUTH_REGION)."""
    if region == 'EYES':
        lines = [margin for upper, lower, _eye in features.eyes.values() for margin in (upper, lower)]
        reach = EYE_REGION[1]
    else:
        lines = [features.lip] if features.lip is not None else []
        reach = MOUTH_REGION[1]
    return any(polyline_parameter(line, points)[1].min() < reach for line in lines if len(line) >= 2)


def part_tris(mesh, verts):
    """The triangles of the loose part ``verts`` of ``mesh``, over positions in ``verts``."""
    lookup = np.full(len(mesh.points), -1, dtype=np.int64)
    lookup[verts] = np.arange(len(verts))
    tris = lookup[mesh.tris]
    return tris[np.all(tris >= 0, axis=1)]


def plan_face(meshes, skin_index, reference, *, skin='ALL', parts='ALL', targets=None, close=True, neck=False,
              snap_lashes=False, lash_lift=0.0, max_groups=DEFAULT_MAX_GROUPS, roles=None, part_meshes=None):
    """Plan the face tools on ``meshes`` (Mesh), the skin being ``meshes[skin_index]``, from the game's face
    ``reference``.

    ``skin``: how the skin's weights change: 'ALL' (all of them from the game's face), 'EYES' or 'MOUTH'
    (only around the eyes or the mouth, blended into its own), 'NECK' (only the neck), 'NONE'.
    ``parts``: which loose parts of the other meshes (``targets``, indices; None for all of ``part_meshes``) get
    weights, by what they are (see PART_CHOICES): 'ALL', 'EYES' (lashes, films, and what's around the eyes), 'MOUTH'
    (what's inside the mouth or around it), 'LASHES' or 'NONE'.
    ``close``: fit the lid weights so the eyes are shut in the Shut Eyes expression (with 'ALL' and 'EYES').
    ``neck``: plan making the neck ring the game's (positions, normals, weights).
    ``snap_lashes``: plan sitting the lashes on the lids where they float off them or sink in (see `lash_offsets`),
    ``lash_lift`` farther out.
    ``roles``: what meshes were set as on the Face panel ({mesh index: set of ROLE_*}; see `part_kinds`): their loose
    parts are taken for that instead of being told apart by their place and shape.
    ``part_meshes``: the meshes that are parts of the face (indices; None for all but the skin): what the parts
    getting weights are sorted among and may attach to (a piercing to the tongue).
    Raises FaceError when 'EYES' or 'MOUTH' can't find what they fit to: the eye openings, the lip line.
    """
    plan = Plan()
    skeleton = reference.skeleton
    skin_mesh = meshes[skin_index]
    eyes = find_eyes(meshes, skeleton, reference.radius, skip=skin_index)
    plan.report["eyeballs"] = sorted(side for side, eye in eyes.items() if eye.found)
    fit = FaceFit(skin_mesh.points, skin_mesh.tris, reference, eyes)
    plan.report["features"] = fit.features.summary()
    plan.report["reference"] = reference.features().summary()
    if eyes and not plan.report["eyeballs"] and (skin in ('ALL', 'EYES') or parts in ('ALL', 'EYES', 'LASHES')):
        # Without them the openings are found against spheres of the game's eyeballs, which fit custom eyes
        # loosely: lids and lash lines are found less well (a lash part may pass for a film over the eye).
        plan.report["warnings"].append("no eyeballs were among the meshes, so the eyes were measured against spheres "
                                       "of the game's eyeballs: add them (under Meshes, or with no Face set there, to "
                                       "the selection) for a closer fit")
    if skin in ('ALL', 'EYES'):
        # No weights keep these behind the lids: the eyeballs' place does.
        plan.report["turns"] = eyeball_turns(fit.features.bvh, eyes)
        plan.report["warnings"] += [turn_warning(side, turn) for side, turn in plan.report["turns"].items()]
    # Every goal is over the game face's bones, the eyeballs' and the skin's own.
    names = list(reference.names)
    names += [bone for bone in dict.fromkeys(eyeball_bone(skeleton, side) for side in SIDES) if bone not in names]
    names += [name for name in skin_mesh.names if name not in names]
    current = over(skin_mesh.names, skin_mesh.weights, names)
    if skin == 'ALL':
        new_names, new_weights, plan.report["eyes"] = skin_weights(fit, close=close, max_groups=max_groups)
        skin_w = over(new_names, new_weights, names)
    elif skin in ('EYES', 'MOUTH', 'NECK'):
        if skin == 'EYES' and not fit.features.eyes:
            raise FaceError("Couldn't find the eye openings on the face, which Fix Eyelids fits the lids to{:s}".format(
                "" if plan.report["eyeballs"] else " (they're found against the eyeballs: select those too)"))
        if skin == 'MOUTH' and fit.features.lip is None:
            raise FaceError("Couldn't find the line between the lips on the face (where they meet), which Fix Mouth "
                            "fits the mouth to")
        new = over(reference.names, fit.reference_weights(), names)
        points = fit.points
        if skin == 'EYES':
            lines = [margin for upper, lower, _eye in fit.features.eyes.values() for margin in (upper, lower)]
            mask = region_mask(points, lines, *EYE_REGION)
            for _upper, _lower, eye in fit.features.eyes.values():
                mask[np.linalg.norm(points - eye.center, axis=1) < 0.9 * eye.radius] = 1.0
        elif skin == 'MOUTH':
            lip = fit.features.lip
            mask = region_mask(points, [lip], *MOUTH_REGION)
            order = np.argsort(lip[:, 0])
            yc = np.interp(points[:, 0], lip[order, 0], lip[order, 1])
            zc = np.interp(points[:, 0], lip[order, 0], lip[order, 2])
            # Inside the mouth: behind the lips, but in front of the neck bone (the spine), so not the back of
            # the head and neck behind it.
            inside = ((points[:, 0] > lip[:, 0].min() - 0.004) & (points[:, 0] < lip[:, 0].max() + 0.004) &
                      (points[:, 1] > yc + 0.002) & (points[:, 1] < skeleton.head(NECK)[1]) &
                      (np.abs(points[:, 2] - zc) < 0.025))
            mask[inside] = 1.0
        else:
            verts, neck_w = neck_weights(points, fit.tris, reference)
            mask = np.zeros(len(points))
            mask[verts] = 1.0
            new[verts] = over(reference.names, neck_w, names)
            ring = reference.ring()
            found = neck_ring(points, fit.tris)
            if ring is not None and found is not None:
                new = _ring_weights(points, fit.tris, new, (ring[0], ring[1], over(reference.names, ring[2], names)))
                mask[found[2]] = 1.0
        skin_w = mask[:, None] * new + (1.0 - mask[:, None]) * current
        if skin == 'EYES':
            # Smoothed within the region only: outside it the face keeps its own weights.
            smoothed = smooth_lid_weights(points, fit.tris, names, skin_w, fit.features, reference, fit.warped)
            skin_w = mask[:, None] * smoothed + (1.0 - mask[:, None]) * skin_w
        if skin == 'EYES' and close and skeleton.deformations(SHUT_POSE):
            skin_w, plan.report["eyes"] = close_eyes(points, fit.tris, names, skin_w, fit.features, fit.labels,
                                                     skeleton)
        skin_w = limit_weights(skin_w, max_groups)
    else:
        skin_w = current
    if skin != 'NONE':
        plan.goals[skin_index] = skin_w
        plan.masks[skin_index] = np.ones(len(skin_mesh.points), dtype=bool)
    # The other meshes, by what their loose parts are; and the skin's own loose parts inside the mouth (a bag lining
    # it, teeth or a tongue in the face's mesh) when its weights change there.
    always, nearby = PART_CHOICES[parts]
    wanted = always | nearby
    part_meshes = [i for i in (range(len(meshes)) if part_meshes is None else part_meshes) if i != skin_index]
    targets = set(part_meshes if targets is None else targets) - {skin_index}
    roles = roles or {}
    # The brush weights one mesh: the others are looked at only where its parts may attach to them.
    focus = None if targets >= set(part_meshes) else targets
    found = part_kinds(meshes, skin_index, part_meshes if wanted else [], fit, roles, wanted,
                       skin_mouth=skin in ('ALL', 'MOUTH') and PART_TEETH in wanted, focus=focus)
    for f in found:
        f.used = (f.mesh in targets or f.mesh == skin_index) and (
            f.kind in always or (f.kind in nearby and near_region(f.points, fit.features, parts)))
    # The face without its parts inside the mouth, with its new weights, for the parts to follow.
    face_tris = fit.tris
    in_mouth = [f.verts for f in found if f.mesh == skin_index]
    if in_mouth:
        keep = np.ones(len(fit.points), dtype=bool)
        keep[np.concatenate(in_mouth)] = False
        face_tris = fit.tris[np.all(keep[fit.tris], axis=1)]
    surface = SidedTransfer(fit.points, face_tris, skin_w, fit.labels) if found else None
    mouth = mouth_weights(found, fit, names, skin_w, face_tris, plan.report)
    surfaces = attach_surfaces(found, mouth, fit, skin_w, face_tris) if any(
        f.kind in (PART_RIGID, PART_PIERCING) and f.used for f in found) else None
    snap_skins = None
    goals, masks, counts, offsets = {}, {}, {}, {}
    for f in found:
        if not f.used:
            continue
        mesh = meshes[f.mesh]
        if f.mesh not in goals:
            goals[f.mesh] = np.zeros((len(mesh.points), len(names)))
            masks[f.mesh] = np.zeros(len(mesh.points), dtype=bool)
            counts[f.mesh] = {}
            offsets[f.mesh] = np.zeros((len(mesh.points), 3))
        goal, verts, pts, kind, detail = goals[f.mesh], f.verts, f.points, f.kind, f.detail
        masks[f.mesh][verts] = True
        counts[f.mesh][kind] = counts[f.mesh].get(kind, 0) + 1
        if kind == PART_EYEBALL:
            goal[verts, names.index(eyeball_bone(skeleton, detail))] = 1.0
        elif kind == PART_LASH:
            tris = part_tris(mesh, verts)
            roots = LashRoots(pts, tris, fit.features, detail)
            # Their roots take the skin's weights where they sit.
            goal[verts] = lash_weights(pts, tris, roots, fit.features, surface, names)
            if snap_lashes:
                # Snapped lashes are kept out of the skin in the poses that close the eyes too, moved by the
                # weights they get; then weighted where they are.
                if snap_skins is None:
                    snap_skins = posed_skins(fit.points, fit.tris, names, skin_w, skeleton)
                weights = limit_weights(goal[verts], max_groups)
                offsets[f.mesh][verts] = lash_offsets(pts, roots, fit.features, lash_lift,
                                                      [(bvh, deform, names, weights) for bvh, deform in snap_skins])
                goal[verts] = lash_weights(pts + offsets[f.mesh][verts], tris, roots, fit.features, surface, names)
        elif kind == PART_FILM:
            goal[verts] = film_weights(pts, fit.features, detail, fit.points, fit.tris, skin_w)
        elif kind == PART_SHELL:
            goal[verts] = surface.weights_at(pts, point_labels(pts, fit.features), None)
        elif kind in MOUTH_KINDS:
            goal[verts] = mouth[id(f)]
        elif kind == PART_EXTRA:
            goal[verts] = one_piece(over(reference.names, f.extra, names), pts)
    # Piercings and other parts that move as one piece with what they're on (see `piece_weights`): the parts of a mesh
    # touching each other together (a barbell's balls and bar), on the face, or for studs found inside the mouth the
    # face, teeth and tongue; a piercing on the tongue, as one, on the tongue.
    face, with_mouth, on_tongue = surfaces if surfaces is not None else (None, None, None)
    for kind in (PART_RIGID, PART_PIERCING):
        for i in sorted({f.mesh for f in found if f.kind == kind and f.used}):
            mine = [f for f in found if f.mesh == i and f.kind == kind and f.used]
            for piece in pieces(mine):
                members = [mine[k] for k in piece]
                if kind == PART_PIERCING:
                    onto = on_tongue or with_mouth
                else:
                    onto = with_mouth if any(f.inside for f in members) else face
                weights = piece_weights(members, onto, whole=kind == PART_PIERCING)
                for f in members:
                    goals[i][f.verts] = weights[id(f)]
    for i, goal in goals.items():
        if i == skin_index:
            if skin_index in plan.goals:
                inside = masks[i]
                plan.goals[skin_index][inside] = limit_weights(goal[inside], max_groups)
                plan.kinds[skin_index] = counts[i]
            continue
        if i not in targets:
            continue
        plan.goals[i] = limit_weights(goal, max_groups)
        plan.masks[i] = masks[i]
        plan.kinds[i] = counts[i]
        if snap_lashes and np.abs(offsets[i]).max() > 0.0:
            moved = np.flatnonzero(np.abs(offsets[i]).max(1) > 0.0)
            plan.lashes[i] = (moved, offsets[i][moved])
    plan.names = names
    if neck:
        plan.neck = match_neck(fit.points, fit.tris, reference)
        if plan.neck is None:
            plan.report["warnings"].append("the face has no neck opening like the game's, so the neck was left as it is")
        elif skin_index in plan.goals:
            # The ring's vertices go where the game's are: they take the weights the game's have there.
            plan.goals[skin_index][plan.neck.verts] = over(plan.neck.names, plan.neck.weights, names)
    return plan


# -----------------------------------------------------------------------------
# Which game face

# A mesh whose closest game face is farther than this (median) isn't that face. A neck opening this close to a
# race's (on average) tells the race, up to others within half of it more.
DETECT_DISTANCE = 0.004
RING_MATCH = 0.001
# A selected mesh with more than this share of its bone weight on bones the game's face doesn't use (hair
# bones, Viera ears, the body) isn't part of the face.
FOREIGN_SHARE = 0.5


def detect_face(meshes, reference, offsets=None):
    """(race, face number, how) of the game face ``meshes`` (Mesh or Shape, world space) replace, ``how`` being 'NAME'
    when a name gives it (c0801f0002 in an object's, mesh's or material's name) or 'SHAPE' for the game face
    closest in shape to one of them. ``offsets``: race -> offset of its model space in the world. None when
    no game face is close."""
    for mesh in meshes:
        found = face_from_names([mesh.name, mesh.label])
        if found is not None and reference.has_face(*found):
            return found[0], reference.resolve(*found), 'NAME'
    big = [mesh for mesh in meshes if len(mesh.tris) and len(mesh.points) >= 200]
    samples = [mesh.points[::max(1, len(mesh.points) // 500)] for mesh in big]
    # The neck opening tells the race apart (mods keep it the game's), up to races that share it.
    rings = [found[0].points[found[1]] for found in (neck_ring(mesh.points, mesh.tris) for mesh in big)
             if found is not None]
    races = list(reference.races)
    if rings:
        misses = {}
        for race in races:
            faces = reference.faces(race)
            game = reference.face(race, faces[0]).ring() if faces else None
            if game is None:
                continue
            offset = np.zeros(3) if offsets is None else np.asarray(offsets.get(race, np.zeros(3)))
            polygon = ring_polygon(game[0]) + offset
            misses[race] = min(float(polyline_parameter(polygon, ring)[1].mean()) for ring in rings)
        if misses and min(misses.values()) < RING_MATCH:
            best_miss = min(misses.values())
            races = [race for race, miss in misses.items() if miss < best_miss + RING_MATCH / 2]
    best = None
    for race in races:
        offset = np.zeros(3) if offsets is None else np.asarray(offsets.get(race, np.zeros(3)))
        for number in reference.faces(race):
            bvh = reference.face(race, number).bvh()
            for sample in samples:
                score = float(np.median(nearest_on(bvh, sample - offset)[2]))
                if best is None or score < best[0]:
                    best = (score, race, number)
    if best is None or best[0] > DETECT_DISTANCE:
        return None
    return best[1], best[2], 'SHAPE'


def foreign_share(mesh, known, bones=None):
    """The share of ``mesh``'s weight on bones not in ``known`` (only groups in ``bones`` count, when
    given)."""
    columns = [j for j, name in enumerate(mesh.names) if bones is None or name in bones]
    total = mesh.weights[:, columns].sum() if columns else 0.0
    if total <= 1e-9:
        return 0.0
    other = [j for j in columns if mesh.names[j] not in known]
    return float(mesh.weights[:, other].sum() / total) if other else 0.0


def known_bones(reference):
    """The bones a face and its parts may use: the game face's, the head's and the face skeleton's face bones
    (j_f_*; Viera ears have bones of the face skeleton too, but aren't part of the face)."""
    skeleton = reference.skeleton
    return set(reference.names) | {HEAD, NECK, UPPER_BACK} | {
        name for name in skeleton.face_bones() if name.startswith("j_f_")} | {
        eyeball_bone(skeleton, side) for side in SIDES}


def object_mesh(obj, offset=None):
    """The Mesh of ``obj`` in its basis shape, moved by -``offset`` into the reference's model space."""
    names, weights = object_weights(obj)
    return Mesh(obj.name, rest_points(obj, offset), mesh_tris(obj.data), names, weights,
                " ".join(object_face_names(obj)))


class Shape:
    """What `detect_face` needs of ``obj``, quicker to read than its Mesh (no weights, no loose parts): its
    ``name``, ``label`` (see Mesh), ``points`` (world space, basis shape) and ``tris``."""

    def __init__(self, obj):
        self.name = obj.name
        self.label = " ".join(object_face_names(obj))
        self.points = rest_points(obj)
        self.tris = mesh_tris(obj.data)


# -----------------------------------------------------------------------------
# Poses

def pose_bases(armature_object, deformations, offset=None):
    """{bone: 4x4 pose basis} that make the armature's bones deform like ``deformations`` ({bone: 4x4},
    Blender model space; moved by ``offset`` to the armature's head), on top of the head's current pose.
    Only bones the armature has; parents before children."""
    offset = np.zeros(3) if offset is None else np.asarray(offset, dtype=np.float64)
    shift = np.eye(4)
    shift[:3, 3] = offset
    world = np.array(armature_object.matrix_world, dtype=np.float64)
    to_armature = np.linalg.inv(world) @ shift
    from_armature = np.linalg.inv(shift) @ world
    bones = armature_object.data.bones
    pose = armature_object.pose.bones
    head = pose.get(HEAD)
    rest_head = np.array(bones[HEAD].matrix_local, dtype=np.float64) if bones.get(HEAD) is not None else np.eye(4)
    head_change = np.array(head.matrix, dtype=np.float64) @ np.linalg.inv(rest_head) if head is not None else np.eye(4)
    targets = {}
    for name, change in deformations.items():
        bone = bones.get(name)
        if bone is None or name == HEAD:
            continue
        rest = np.array(bone.matrix_local, dtype=np.float64)
        targets[name] = head_change @ to_armature @ change @ from_armature @ rest

    def depth(bone):
        count = 0
        while bone.parent is not None:
            bone = bone.parent
            count += 1
        return count

    result = {}
    for name in sorted(targets, key=lambda n: depth(bones[n])):
        bone = bones[name]
        rest = np.array(bone.matrix_local, dtype=np.float64)
        if bone.parent is not None:
            parent_rest = np.array(bone.parent.matrix_local, dtype=np.float64)
            parent_pose = targets.get(bone.parent.name)
            if parent_pose is None:
                parent_pose = np.array(pose[bone.parent.name].matrix, dtype=np.float64)
            result[name] = np.linalg.inv(np.linalg.inv(parent_rest) @ rest) @ np.linalg.inv(parent_pose) @ targets[name]
        else:
            result[name] = np.linalg.inv(rest) @ targets[name]
    return result


# -----------------------------------------------------------------------------
# Blender objects

def rest_points(obj, offset=None):
    """World space positions of ``obj``'s vertices in its basis shape (shape keys off, no modifiers),
    moved by -``offset`` into the reference's model space."""
    mesh = obj.data
    keys = mesh.shape_keys
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    if keys is not None and keys.reference_key is not None:
        keys.reference_key.points.foreach_get("co", co)
    else:
        mesh.vertices.foreach_get("co", co)
    points = painting.transform_points(co.reshape(-1, 3).astype(np.float64), obj.matrix_world)
    if offset is not None:
        points = points - np.asarray(offset, dtype=np.float64)
    return points


def mesh_tris(mesh):
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return tris.reshape(-1, 3)


def object_weights(obj):
    """(group names, weights (n, groups)) of ``obj``'s vertex groups."""
    names = [group.name for group in obj.vertex_groups]
    weights = np.zeros((len(obj.data.vertices), len(names)))
    for vert in obj.data.vertices:
        for elem in vert.groups:
            if elem.group < len(names):
                weights[vert.index, elem.group] = elem.weight
    return names, weights


def move_vertices(obj, verts, world_offsets):
    """Move vertices ``verts`` of ``obj`` by ``world_offsets`` in every shape key (keeping what each key
    does to them)."""
    mesh = obj.data
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    local = np.asarray(world_offsets, dtype=np.float64) @ np.linalg.inv(matrix[:3, :3]).T
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)

    def moved(flat):
        points = flat.reshape(-1, 3).astype(np.float64)
        points[verts] += local
        return points.astype(np.float32).ravel()

    keys = mesh.shape_keys
    if keys is None:
        mesh.vertices.foreach_get("co", co)
        mesh.vertices.foreach_set("co", moved(co))
    else:
        for block in keys.key_blocks:
            block.points.foreach_get("co", co)
            result = moved(co)
            block.points.foreach_set("co", result)
            if block == keys.reference_key:
                mesh.vertices.foreach_set("co", result)
    mesh.update()


def set_vertex_normals(obj, verts, world_normals):
    """Give the corners of ``verts`` custom normals ``world_normals``; other corners keep theirs (the custom
    ones where the mesh has them, the automatic ones where it has none)."""
    mesh = obj.data
    loop_count = len(mesh.loops)
    loop_verts = np.empty(loop_count, dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_verts)
    if mesh.has_custom_normals:
        normals = np.empty(loop_count * 3)
        mesh.corner_normals.foreach_get("vector", normals)
        normals = normals.reshape(-1, 3)
    else:
        normals = np.zeros((loop_count, 3))  # zero keeps a corner's automatic normal
    matrix = np.array(obj.matrix_world, dtype=np.float64)[:3, :3]
    local = np.asarray(world_normals, dtype=np.float64) @ matrix  # normals go by the inverse transpose
    local /= np.maximum(np.linalg.norm(local, axis=1, keepdims=True), 1e-12)
    lookup = np.full(len(mesh.vertices), -1, dtype=np.int64)
    lookup[verts] = np.arange(len(verts))
    rows = lookup[loop_verts]
    has = rows >= 0
    normals[has] = local[rows[has]]
    mesh.normals_split_custom_set(normals.tolist())
    mesh.update()


# -----------------------------------------------------------------------------
# Stroke

class FaceStroke(goals.GoalStroke):
    """Blends a mesh's weights toward precomputed face weights (``names``, ``weights`` per vertex), dab by
    dab. See `goals.GoalStroke` for how the weights change."""

    def __init__(self, obj, rest_co, names, weights, *, max_groups=DEFAULT_MAX_GROUPS, group_mode='ALL'):
        super().__init__(obj, rest_co, max_groups=max_groups, group_mode=group_mode)
        self.goal_names = list(names)
        self.goal_weights = np.asarray(weights, dtype=np.float64)
        self.column_group = [self.name_to_group.get(name, -1) for name in self.goal_names]

    def _goal(self, vert, group, param, shares):
        row = self.goal_weights[vert]
        result = {}
        for column in np.flatnonzero(row > MIN_WEIGHT).tolist():
            key = self.column_group[column]
            if key < 0:
                key = self._key(self.goal_names[column])
                if key is None:
                    continue
            elif key in self.locked or key not in self.bone_groups:
                continue
            result[key] = result.get(key, 0.0) + float(row[column])
        total = sum(result.values())
        if total <= 1e-12:
            return None
        return [(1.0, {key: share / total for key, share in result.items()})]

    def _group_created(self, group, name):
        if name in self.goal_names:
            self.column_group[self.goal_names.index(name)] = group

    def _group_forgotten(self, group, name):
        self.column_group = [-1 if index == group else index for index in self.column_group]


# -----------------------------------------------------------------------------
# Setting up

def armature_offset(armature_object, skeleton):
    """How far the armature's head bone is from the face skeleton's (world space), or zeros."""
    if armature_object is None:
        return np.zeros(3)
    bone = armature_object.data.bones.get(HEAD)
    if bone is None or not skeleton.has(HEAD):
        return np.zeros(3)
    return np.array(armature_object.matrix_world @ bone.head_local, dtype=np.float64) - skeleton.head(HEAD)


def face_armature(objects):
    """The armature deforming the first of ``objects`` that has one (see `hairing.weighted_armature`), or
    None."""
    for obj in objects:
        armature = hairing.weighted_armature(obj)
        if armature is not None:
            return armature
    return None


class FaceSetup:
    """What the face tools work on: ``objects`` and their ``meshes`` (Mesh, in the reference's model space),
    the game's ``face`` (FaceModel) found ``how`` ('NAME', 'SHAPE' or 'PICK'), which mesh is the ``skin``,
    the ``armature`` object and its ``offset``, the meshes ``left_out`` (indices) because their weights
    are on bones the face doesn't use (hair, Viera ears, the body), and what meshes were set as on the Face panel
    (``roles``: {index: set of ROLE_*})."""

    def __init__(self, objects, meshes, face, how, skin, armature, offset, left_out, roles=None):
        self.objects = objects
        self.meshes = meshes
        self.face = face
        self.how = how
        self.skin = skin
        self.armature = armature
        self.offset = offset
        self.left_out = left_out
        self.roles = roles or {}

    @property
    def parts(self):
        """Indices of the meshes that are parts of the face: all but the skin and those left out."""
        return [i for i in range(len(self.meshes)) if i != self.skin and i not in self.left_out]


def face_title(race, number):
    return "{:s} {:s}".format(RACE_NAMES.get(race, race), face_label(number))


NOT_DETECTED = ("Couldn't tell which of the game's faces this is: no name like c0801f0002, and no game face has "
                "its shape here. Pick the face (Game Face: Pick)")


def detect(objects, reference=None, world=None):
    """(race, face number, how) of the game face the meshes ``objects`` replace (see `detect_face`; ``world``:
    their Mesh when read already), or None."""
    reference = Reference.get() if reference is None else reference
    armature = face_armature(objects)
    world = [Shape(obj) for obj in objects] if world is None else world
    offsets = {}
    for race in reference.races:
        faces = reference.faces(race)
        if faces:
            offsets[race] = armature_offset(armature, reference.face(race, faces[0]).skeleton)
    return detect_face(world, reference, offsets)


def setup(objects, settings, reference=None, roles=None, skin=None):
    """FaceSetup of ``objects`` with the settings' Game Face (Scene.magic_fit): the face is ``objects[skin]`` when
    given (set on the Face panel), else the one where the game's face is (`find_skin`); ``roles``, what the others
    were set as ({index: set of ROLE_*}). Raises FaceError."""
    reference = Reference.get() if reference is None else reference
    armature = face_armature(objects)
    world = [object_mesh(obj) for obj in objects]
    if settings.face_source == 'PICK':
        race, number = settings.face_race, settings.face_number
        if not reference.has_face(race, number):
            raise FaceError("The game has no face {:s}".format(face_title(race, number)))
        number = reference.resolve(race, number)
        how = 'PICK'
    else:
        found = detect(objects, reference, world)
        if found is None:
            raise FaceError(NOT_DETECTED)
        race, number, how = found
    face = reference.face(race, number)
    offset = armature_offset(armature, face.skeleton)
    meshes = [Mesh(mesh.name, mesh.points - offset, mesh.tris, mesh.names, mesh.weights, mesh.label) for mesh in world]
    roles = roles or {}
    if skin is None:
        skin = find_skin(meshes, face)
        if skin is None:
            raise FaceError("None of the selected meshes is where the face of {:s} is: select the face (and its "
                            "parts){:s}".format(face_title(race, number),
                                                "" if how == 'PICK' else ", or pick the game's face"))
    elif face_cover(meshes[skin], face) < PICKED_COVER:
        raise FaceError("'{:s}' isn't where the face of {:s} is: set the face's mesh as the Face{:s}".format(
            objects[skin].name, face_title(race, number), "" if how == 'PICK' else ", or pick the game's face"))
    known = known_bones(face)
    left_out = []
    for i, (obj, mesh) in enumerate(zip(objects, meshes)):
        # Meshes set as a part on the Face panel are that part, whatever their weights now.
        if i != skin and not roles.get(i, set()) - {ROLE_OTHER}:
            bones = painting.deform_bone_names(obj) or None
            if foreign_share(mesh, known, bones) > FOREIGN_SHARE:
                left_out.append(i)
    # The skin's own weights, which the repairs blend into, are those of the bones deforming it once the face
    # bones are added: its masks (modifiers', shape keys') and groups of other bones aren't weights.
    bones = set(face.skeleton.names) | painting.deform_bone_names(objects[skin])
    if armature is not None:
        bones |= {bone.name for bone in armature.data.bones if bone.use_deform}
    skin_mesh = meshes[skin]
    columns = [j for j, name in enumerate(skin_mesh.names) if name in bones]
    skin_mesh.names = [skin_mesh.names[j] for j in columns]
    skin_mesh.weights = skin_mesh.weights[:, columns]
    return FaceSetup(objects, meshes, face, how, skin, armature, offset, left_out, roles)


def find_parts(job):
    """What each part of ``job`` (FaceSetup) is, without weighting anything: {mesh index: {kind: loose parts}} (see
    `part_kinds`), the skin's own loose parts inside the mouth under the skin's index."""
    skeleton = job.face.skeleton
    skin_mesh = job.meshes[job.skin]
    eyes = find_eyes(job.meshes, skeleton, job.face.radius, skip=job.skin)
    fit = FaceFit(skin_mesh.points, skin_mesh.tris, job.face, eyes)
    found = part_kinds(job.meshes, job.skin, job.parts, fit, job.roles, PART_CHOICES['ALL'][0], skin_mouth=True)
    kinds = {}
    for f in found:
        mine = kinds.setdefault(f.mesh, {})
        mine[f.kind] = mine.get(f.kind, 0) + 1
    return kinds


# The Face panel's pickers (Face Weights' Meshes): (setting, what its mesh is); and its lists.
PICKERS = (("face_eyeballs", ROLE_EYEBALLS),)
LISTS = (("face_lashes", ROLE_LASHES), ("face_mouth_parts", ROLE_MOUTH), ("face_others", ROLE_OTHER))


def picked_meshes(settings):
    """(objects, roles) of the meshes set on the Face panel (Scene.magic_fit): the Face first, then its parts, each mesh
    once ({index: set of ROLE_*}, a mesh set as several parts having several); None when no Face is set."""
    face = settings.face_skin
    if face is None:
        return None
    objects, roles = [], {}

    def add(obj, role):
        if obj is None or obj.type != 'MESH':
            return
        for k, other in enumerate(objects):
            if other == obj or other.data == obj.data:
                if role is not None:
                    roles.setdefault(k, set()).add(role)
                return
        objects.append(obj)
        if role is not None:
            roles[len(objects) - 1] = {role}

    add(face, None)
    for prop, role in PICKERS:
        add(getattr(settings, prop), role)
    for prop, role in LISTS:
        for item in getattr(settings, prop):
            add(item.object, role)
    return objects, roles


def _fingerprint(objects):
    """What the brush's cached goals depend on: the meshes and where their vertices are."""
    return tuple((obj.name, obj.data.as_pointer(), hash(rest_points(obj).tobytes())) for obj in objects)


_goal_cache = {}


def clear_cache():
    _goal_cache.clear()


def brush_meshes(context, obj, settings):
    """(objects, roles, skin) the brush on ``obj`` works with: ``obj`` first, then the meshes set on the Face panel
    (``skin``: the Face's index) or, without a Face set there, the selected meshes (``skin`` None: found)."""
    picked = picked_meshes(settings)
    if picked is None:
        return [obj] + [other for other in context.selected_objects
                        if other is not obj and other.type == 'MESH' and other.data is not obj.data], {}, None
    picked_objects, picked_roles = picked
    for other in picked_objects:
        if context.view_layer.objects.get(other.name) is not other:
            raise FaceError("'{:s}' (under Meshes) isn't in this scene: set another mesh there or clear it".format(
                other.name))
    if not any(other == obj or other.data == obj.data for other in picked_objects):
        raise FaceError("'{:s}' isn't under Meshes on the Face panel: set it there, or clear the Meshes to paint with "
                        "the selected meshes".format(obj.name))
    objects, roles = [obj], {}
    skin = None
    for k, other in enumerate(picked_objects):
        index = 0 if (other == obj or other.data == obj.data) else len(objects)
        if index:
            objects.append(other)
        if k in picked_roles:
            roles.setdefault(index, set()).update(picked_roles[k])
        if k == 0:
            skin = index
    return objects, roles, skin


def build_stroke(context, obj, settings):
    """A FaceStroke for the brush on ``obj``: toward the weights Face Weights gives it (the face's, or those
    of the part of the face it is, with the meshes set on the Face panel or else selected). Raises FaceError."""
    modifier = straighten.deforming_armature(obj)
    if modifier is None:
        raise FaceError("The face needs an Armature modifier: give it Face Weights first")
    objects, roles, skin = brush_meshes(context, obj, settings)
    key = (_fingerprint(objects), tuple(sorted((k, tuple(sorted(v))) for k, v in roles.items())), skin,
           settings.face_source, settings.face_race, settings.face_number, settings.face_close_eyes,
           settings.face_max_groups)
    cached = _goal_cache.get(key)
    if cached is None:
        job = setup(objects, settings, roles=roles, skin=skin)
        if 0 in job.left_out:
            raise FaceError("'{:s}' is weighted to bones the face doesn't use (hair, the body): the brush "
                            "paints faces and their parts".format(obj.name))
        plan = plan_face(job.meshes, job.skin, job.face, skin='ALL', parts='ALL', targets=[0], part_meshes=job.parts,
                         roles=job.roles, close=settings.face_close_eyes, max_groups=settings.face_max_groups)
        if 0 not in plan.goals:
            raise FaceError("Select the face too (or set it on the Face panel): the brush weights parts of a face from "
                            "it")
        cached = (plan.names, plan.goals[0], job.meshes[0].points + job.offset)
        _goal_cache.clear()
        _goal_cache[key] = cached
    names, weights, rest_co = cached
    missing = [name for name in names if weights[:, names.index(name)].any() and
               modifier.object.data.bones.get(name) is None]
    if missing:
        raise FaceError("Armature '{:s}' lacks face bones ({:s}{:s}): give the face Face Weights first".format(
            modifier.object.name, ", ".join(missing[:3]), ", ..." if len(missing) > 3 else ""))
    return FaceStroke(obj, rest_co, names, weights, max_groups=settings.face_max_groups,
                      group_mode=settings.group_mode)
