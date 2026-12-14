"""Every hand1 dimension and joint limit, in one place.

Units: millimetres and degrees. Frame (docs/decisions.md M1): right hand, origin on
the wrist gimbal centre, +Z distal, +X radial (thumb side), +Y dorsal. Fingers flex
towards -Y.

The first block repeats spec section 4.4 exactly. Everything after it is derived or
chosen; the choices are recorded in docs/decisions.md.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- Spec section 4.4 (verbatim names and values) ---------------------------------
PALM_LENGTH, PALM_WIDTH, PALM_THICKNESS = 98.0, 84.0, 28.0  # Palm dimensions (mm)
WRIST_GIMBAL_OD, WRIST_TUNNEL_DIAMETER = 48.0, 16.0  # Wrist gimbal & aperture (mm)
FOREARM_LENGTH, FOREARM_DIAMETER = 175.0, 76.0  # Forearm envelope (mm)

INDEX_LENGTHS = [42.0, 24.0, 18.0]  # Phalanx lengths: Proximal, Intermediate, Distal
MIDDLE_LENGTHS = [46.0, 28.0, 20.0]
RING_LENGTHS = [41.0, 24.0, 18.0]
PINKY_LENGTHS = [32.0, 18.0, 15.0]
THUMB_LENGTHS = [36.0, 30.0, 22.0]  # Metacarpal, Proximal, Distal

TENDON_WIRE_DIAMETER = 0.5  # 7x7 stainless steel wire rope (mm)
PTFE_TUBE_OD, PTFE_TUBE_ID = 2.0, 1.0  # PTFE liner OD / ID (mm)
NEUTRAL_AXIS_GAP, PIVOT_PIN_DIAMETER = 4.2, 2.0  # Split-pin gap and pin dia (mm)
PIVOT_BEARING_OD, PIVOT_BEARING_ID, PIVOT_BEARING_W = 6.0, 3.0, 2.5  # MF63ZZ (mm)
SERVO_SPOOL_PCD, SERVO_SPOOL_GROOVE_W = 14.0, 1.2  # Spool PCD and groove (mm)
THUMB_GEAR_MODULE, THUMB_PINION_TEETH, THUMB_DRIVEN_TEETH = 0.8, 16, 24  # 1:1.5 gear

# --- Printer and fits (decisions M8) -----------------------------------------------
PRINT_BED = (220.0, 220.0, 250.0)  # X, Y, Z build volume
NOZZLE = 0.4
CLEARANCE = 0.3  # sliding fit, per side
KNUCKLE_GAP = 1.0  # axial gap between mating knuckle faces
PIN_BORE = PIVOT_PIN_DIAMETER + 0.15  # 2 mm dowel running fit
BEARING_POCKET_D = PIVOT_BEARING_OD + 0.1  # MF63ZZ press fit in PETG
BEARING_FLANGE_OD, BEARING_FLANGE_W = 7.2, 0.6  # MF63ZZ flange
BEARING_AXLE_D = PIVOT_BEARING_ID  # 3 mm dowel through the bearings
PTFE_BORE = PTFE_TUBE_OD + 0.2  # printed channel for the liner
TENDON_BORE = 1.2  # bare-wire hole where no liner is used
M2_CLEAR, M3_CLEAR = 2.4, 3.4
M2_INSERT_D, M2_INSERT_DEPTH = 3.2, 4.0  # brass heat-set insert holes
M3_INSERT_D, M3_INSERT_DEPTH = 4.2, 5.0
M2_INSERT_LEN, M3_INSERT_LEN = 3.0, 4.0  # the inserts bom/bom.csv buys (tests/test_bom.py holds these to its lines)
# Screw lengths (cad/fasteners.py): a screw into an insert stops this far short of the hole's bottom and
# engages at least this many thread diameters; a screw through a nut fills the nut.
SCREW_BOTTOM_CLEAR, SCREW_MIN_ENGAGE_D = 0.5, 1.0
# Tightening torque for an M3 screw in a heat-set insert in PETG (decisions M18). CNC Kitchen measured a Ruthex
# M3 insert in PETG, four perimeters and 100 % infill, turning in the plastic at 3 N*m ("Helicoils vs Threaded
# Inserts vs Embedded Nuts", cnckitchen.com, read 2026-11-21). The fraction of it to tighten to is an estimate.
INSERT_TORQUE_OUT_NM, INSERT_TORQUE_FRACTION = 3.0, 0.2
MIN_WALL = 1.6  # four perimeters at 0.4 mm
STL_TOLERANCE, STL_ANGULAR_TOLERANCE = 0.02, 0.1  # export chord deviation (mm) and angle (rad)

# --- Fingers -----------------------------------------------------------------------
FINGER_NAMES = ("index", "middle", "ring", "pinky")
FINGER_LENGTHS = {
    "index": INDEX_LENGTHS,
    "middle": MIDDLE_LENGTHS,
    "ring": RING_LENGTHS,
    "pinky": PINKY_LENGTHS,
    "thumb": THUMB_LENGTHS,
}
FINGER_WIDTH = {"index": 17.0, "middle": 17.5, "ring": 17.0, "pinky": 15.0, "thumb": 19.0}
FINGER_THICKNESS = {"index": 15.0, "middle": 15.5, "ring": 15.0, "pinky": 13.5, "thumb": 17.0}
FINGER_TAPER = 0.82  # distal-tip width and thickness as a fraction of the knuckle size
FINGER_PAD_THICKNESS = 1.6  # TPU fingertip pad: the depth of its recess in the distal phalanx's palmar face
PAD_FIT = 0.1  # the pad is this much smaller than its recess on every side, for glue
PAD_MATERIAL = "TPU 95A"  # shore hardness from the filament seller's page (bom/bom.csv)
FINGER_PALMAR_ROUND = 0.6  # palmar corner radius of a phalanx, as a fraction of its half width (decisions M15)

# Knuckle (MCP flex axis) positions on the palm, (x, z) in the hand frame. Middle is
# the most distal; the others step back like a human hand (decisions M6).
WRIST_TO_PALM = 26.0  # gimbal centre to the palm's proximal face
MCP_INSET = 2.0  # MCP axis this far inside the palm's distal edge; knuckle heads stand proud (decisions M9)
# The knuckle block turns about Y on a fixed abduction pivot. The resting fan turns the
# finger about that pivot, so changing the fan never moves one knuckle base towards its
# neighbour (decisions M6). (x, z step) in the hand frame. The z step is relative to the
# middle finger's pivot. The middle finger has no fan, so its MCP stays on the 190 mm line (M9).
ABD_PIVOT_X = {"index": 29.0, "middle": 10.5, "ring": -8.0, "pinky": -25.1}
ABD_PIVOT_Z_STEP = {"index": -2.8, "middle": 0.0, "ring": -3.8, "pinky": -10.6}
MCP_Y = 0.0  # knuckles on the palm mid-plane
# Resting fan: abduction zero rotates each finger about +Y by this much (decisions M6).
# Tuned by the clash sweep: >= 0.5 mm between neighbours over every abduction range.
FINGER_FAN_DEG = {"index": 13.0, "middle": 0.0, "ring": -13.0, "pinky": -30.0}

# Knuckle block: carries the abduction pivot (about Y) and the MCP flex axle (about X).
KNUCKLE_ABD_TO_FLEX = 13.0  # abduction axis this far proximal of the flex axis (decisions M11)
PIP_DIP_RATIO = 0.7  # 4-bar coupling: DIP = 0.7 x PIP (decisions M5)
# Coupler link (decisions M5), per chain: pivot A on the phalanx before the intermediate as (radius from
# the first joint's axis, degrees from +Z towards +Y), pivot B on the distal phalanx as (y, z) from the
# second joint's axis. Found by tools/coupler.py, which minimises the largest tracking error inside the
# walls; typed here like the joint ratios, and tests/test_coupler.py holds them to the error below.
COUPLER = {
    "index": (3.81, 7.6, -3.53, 5.20),
    "middle": (4.27, 9.8, -4.16, 5.20),
    "ring": (3.81, 7.6, -3.53, 5.20),
    "pinky": (3.55, 2.0, -3.31, 5.20),
    "thumb": (5.07, 13.3, -3.90, 5.20),
}
COUPLER_MAX_ERROR_DEG = 3.0  # the coupled joint stays this close to ratio x driving joint over the range
COUPLER_PLATE_T, COUPLER_GAP = 0.8, 0.2  # ear and link thickness; the gap between them
COUPLER_EYE_WALL, COUPLER_BAR_W = 0.5, 2.0  # printed wall round a coupler pivot; the link's width between its eyes
COUPLER_SKIN = 0.7  # least phalanx wall left outside the coupler's slot (the pinky's dorsal skin is the thinnest, 0.73 mm)
COUPLER_BORE_WALL = 0.1  # between the slot and the PIP tendon bore beside it: they must not merge

# Finger joints (decisions M10). KNUCKLE_GAP is per side and holds the bearing flange.
CHEEK_WALL = 2.5  # fork cheek thickness along X
FINGER_CORNER_R = 3.0  # corner radius of the phalanx cross-section
FINGERTIP_FILLET = 2.5
TONGUE_R_BEARING = BEARING_POCKET_D / 2 + 1.25  # tongue radius at MCP and PIP (MF63ZZ)
TONGUE_R_PIN = PIN_BORE / 2 + 2.0  # tongue radius at the DIP (2 mm dowel)
AXLE_CLEAR_BORE = BEARING_AXLE_D + 2 * CLEARANCE  # 3 mm axle clears the tongue web
TENDON_PAIR_X = 1.6  # tendon channels sit at x = +/- this in each phalanx
FERRULE_POCKET_D, FERRULE_POCKET_DEPTH = 2.0, 3.0  # crimp ferrule seat at a tendon anchor
FERRULE_TAIL_MAX_MM = 0.5  # max trimmed wire tail past #1 crimp in 3.0 mm pockets (recessed so proximal palmar stubs clear intermediate phalanges at PIP 100 deg; NEON-R11-1)
PHALANX_REAM_MIN_EXPOSURE = 22.0  # minimum exposed 0.80 mm DIN 338 (~30 mm) straight-shank bit past pin-vise nose so Ø5-8 mm chucks clear all 10 phalanx cheeks (deepest thumb_metacarpal 20.78 mm; NEON-R11-2, CARBON-R11-1)

# Knuckle blocks and abduction pivots (decisions M11)
ABD_PIN_PRESS = BEARING_AXLE_D  # 3 mm dowel stub pressed into the palm plates
ABD_PIN_BORE = BEARING_AXLE_D + 0.15  # running fit for the stub in the knuckle block
ABD_STUB_WALL = 1.2  # block material between the tendon window and a pin stub
KNUCKLE_PASSAGE_HALF_W = 2.5  # tendon window through the block, half width in X
ABD_SWEEP_MARGIN_DEG, ABD_SWEEP_STEPS = 2.0, 7  # palm slot covers the range plus margin
SLOT_REACH = 30.0  # slot runs this far distal of the flex axis (out of the palm)
PALM_PASSAGE_LEN = 25.0  # tendon passage from the palm cavity into each slot

# --- Palm (decisions M11) ------------------------------------------------------------
PALM_CORNER_R, PALM_EDGE_DROP = 5.0, 4.0  # outline corner radius; side edge below index/pinky MCP
PALM_PROX_WALL = 8.0  # proximal wall carrying the wrist bolts and tunnel
PALM_CAVITY_HALF_W, PALM_CAVITY_FLOOR, PALM_CAVITY_END_Z = 34.0, 3.0, 95.0
PALM_COVER_T, PALM_RECESS_HALF_W, PALM_RECESS_Z = 2.0, 40.0, (30.0, 96.0)
PALM_COVER_SCREWS = ((37.0, 40.0), (-37.0, 40.0), (37.0, 90.0), (-37.0, 90.0))  # (x, z), M2
THENAR_X0, THENAR_Y1, THENAR_Z1 = 26.0, 2.0, 70.0  # thumb-base pocket: x > X0, y < Y1, z < Z1
# Counterbored on thumb_base's palmar face (Ø6.2 x 3.5 mm), shifted 0.8 mm inward to x = 37.2 mm
# (with a 1.0 mm radial cavity wall boss in cad/palm.py), and shifted distally at the proximal seat
# from z = 38.0 -> 46.0 mm so: (1) both M3 x 16 ISO 4762 heads sit recessed 0.5 mm inside y = -14.0 mm,
# clearing thumb_rotor by >= 1.10 mm across J13 = 0..90 deg (NEON-R16-1), (2) the proximal Ø4.2 x 5.0 mm
# M3 insert blind hole clears the opposing PALM_COVER_SCREWS[0] Ø3.2 x 4.0 mm M2 blind hole by 2.51 mm
# (>= MIN_WALL = 1.60 mm) in 3D with full solid floors behind both blind bottoms (CARBON-R17-1), and
# (3) a Ø11.0 mm 1/4"-hex torque-driver chuck / C6.3 bit gets 6.50 mm (>= 6.00 mm) radial clearance
# above thumb_base's z = 34.0 mm gear plate (CARBON-R17-2).
THUMB_MOUNT_X, THUMB_MOUNT_Z = 37.2, (46.0, 62.0)  # M3 inserts in the pocket roof
THUMB_MOUNT_CBORE_D, THUMB_MOUNT_CBORE_DEPTH = 6.2, 3.5  # palmar counterbore in thumb_base (M3_HEAD_D + 0.2)
PALM_THENAR_WALL_BOSS = 1.0  # inward thickening of palm radial cavity wall around the two thumb M3 inserts
PALM_COVER_WALL_BOSS = 1.0  # self-supporting 45 deg-ramped inward dorsal cavity wall boss around the other 3 M2 cover inserts (OPUS-R17-1)
WRIST_BOLTS = ((20.0, 7.0), (20.0, -7.0), (-20.0, 7.0), (-20.0, -7.0))  # (x, y), M3, proximal face
# Palm arch (decisions M15): a shallow spherical hollow in the palmar face, midway between the ulnar edge
# and the thenar pocket and over the middle of the cavity. Depth at the centre, radius of its outline.
PALM_ARCH_DEPTH, PALM_ARCH_RADIUS = 1.2, 30.0
# Liners (decisions M16). A liner seat is a PTFE_BORE hole this deep that ends on a shoulder; the bare-wire
# bore runs on through the floor and flares to LINER_FLARE_D where the rope leaves it.
LINER_SEAT_DEPTH, LINER_SEAT_FLOOR, LINER_FLARE_D = 3.0, 1.4, 2.4
LINER_SEAT_PITCH = 3.2  # between seat centres: 1.0 mm of wall between two PTFE_BORE holes
# The palm's liner comb stands this far distal of the wrist tunnel's mouth: the two J13 liners leave their seats
# in the planes of the drum's grooves, up to 5.67 mm from the mouth, and cross in front of the comb (decisions M20).
PALM_COMB_GAP = 8.0
THENAR_PORT_D, THENAR_PORT_XZ = 8.0, (21.0, 58.0)  # hole in the palm floor for the thumb's J14 and J15 liners, (x, z)
# Rope bends (decisions M20). Carl Stahl Sava Industries, "Pulley Design Expertise for Wire Rope & Cable",
# savacable.com/sava-expertise/pulleys-design-information, read 2026-11-22: "Recommended Minimum Pulley Diameters
# to Maximize Life", root diameter, "7X7 / 40 times rope uncoated dia", and "pulley diameters less than sixteen
# rope diameters fall into a range in which cable life is relatively low". Every bend this route work adds meets
# the first figure. The spec's 14 mm spools and the thumb's drum (13.5 mm at the groove's root, 27 times the
# rope) only meet the second.
ROPE_7X7_SHEAVE_RATIO, ROPE_7X7_SHEAVE_RATIO_FLOOR = 40.0, 16.0
# Least centreline radius of a bend in a 1 x 2 mm liner: the rope rides the inside of the liner's bore, which
# then stands in for a pulley's root. The rope sets it. No page read on 2026-11-22 gave a bend radius for
# 1 x 2 mm PTFE tube (Zeus's representative table gives 8.4 mm for a 0.79 mm bore with a 0.76 mm wall), so
# that the liner itself takes this bend without kinking is an estimate.
LINER_BEND_RADIUS = ROPE_7X7_SHEAVE_RATIO * TENDON_WIRE_DIAMETER / 2 + PTFE_TUBE_ID / 2  # 10.5
ROUTE_CLEARANCE = 1.0  # a rope's or a liner's surface to any part it does not run in: one rope travel error cannot close it
LINER_SLACK = 10.0  # a liner is cut this much longer than its seat-to-seat path with the wrist straight (assembly section 9)
LINER_TRIM = 20.0  # and this much longer again, to trim at the hand end once the wrist is on (chosen)
WRIST_TUNNEL_FILL = 0.65  # estimate: where a liner sits in the wrist tunnel, as a fraction of its seat's offset in the palm's comb
THUMB_FLEX_LINER_PALM_RUN = 120.0  # estimate: a J14 or J15 liner from the wrist tunnel's exit past the comb, down the thenar port and once round the turret to its seat in the rotor; that run is not modelled
# Thumb rotation (J13) liner seats in the palm (decisions M20): x at which each rope's axis crosses the top of
# the cavity floor, and the side of the drum it leaves (+1: pulling it turns the drum counter-clockwise seen
# from +Z), for the drum's proximal and distal groove. Each rope runs straight from the drum, in its groove's
# plane, into a seat cut through the palm's floor; a boss on the floor closes the seat all round.
THUMB_ROT_SEAT_X, THUMB_ROT_SENSE = (8.0, 15.0), (-1, 1)
THUMB_ROT_LINER_LEAD = (1.0, 7.0)  # straight liner between a seat's opening and its bend towards the wrist tunnel

# --- Thumb (decisions M12) -----------------------------------------------------------
THUMB_AXIS_XY = (34.0, -25.0)  # opposition (turret) axis, parallel to +Z, under the thenar pocket
THUMB_PLATE_Z, THUMB_PLATE_T = 28.0, 6.0  # gear plate bottom z and thickness (two MF63ZZ per axle)
THUMB_PLATE_WALL = 2.5  # plate material around each bearing pocket
THUMB_STACK_GAP = 1.0  # axial gap between plate, drum layer and gear layer
THUMB_DRUM_H = 7.0  # tendon drum on the pinion: two grooves at SERVO_SPOOL_PCD
# Thumb pinion (J13) open-bottom #1 crimp anchors (audit 2026-12-07, CARBON-R3-1, NEON-R7-4, CARBON-R9-1, OPUS-R10-1):
# smooth 49 deg chordal 0.80 mm (SERVO_SPOOL_ANCHOR_BORE, matching the #1 crimp tube's 0.80 mm ID -> <= 43.9 MPa PETG
# bearing stress at 27.4 N stall) through-bores at symmetric shallow -2.14 deg pitch (>= 0.13 mm drill-to-flange margin
# above and below on both grooves) into open-bottom z = 0 pockets (length x width), keeping all 3D B-Rep walls >= 1.23 mm,
# all three drum flanges intact 360 deg, and 0.000 mm^3 rigid 0.80 mm drill + Ø5-8 mm pin-vise clearance at >= PINION_REAM_MIN_EXPOSURE.
THUMB_PINION_POCKET = (2.20, 2.00)  # (length along chord, radial width) of open-bottom #1 crimp pocket
THUMB_PINION_POCKET_Y = (-4.40, 4.40)  # chord y-offset for groove 0 (wrist) and groove 1 (gear)
THUMB_PINION_POCKET_X0 = -1.10  # x of vertical bearing wall (pocket spans [X0, X0 + len])
THUMB_PINION_POCKET_Z = (3.12, 5.45)  # axial roof of open-bottom pocket (z = 0..top) for grooves 0 and 1
THUMB_PINION_ANCHOR_Z = ((2.27, 2.12), (4.60, 4.45))  # (entry z at r_groove, exit z at bearing wall) per groove
PINION_REAM_MIN_EXPOSURE = 10.0  # minimum exposed 0.80 mm DIN 338 straight-shank bit past pin-vise nose so Ø5-8 mm chucks clear Ø18 pinion drum (also clears all 4 knuckle blocks from -Z)
THUMB_GEAR_FACE_W = 5.0
THUMB_GEAR_PRESSURE_DEG, THUMB_GEAR_BACKLASH = 20.0, 0.15  # backlash in mm at the pitch circle
THUMB_GEAR_RATIO = THUMB_DRIVEN_TEETH / THUMB_PINION_TEETH  # 1.5
THUMB_GEAR_CENTRES = THUMB_GEAR_MODULE * (THUMB_PINION_TEETH + THUMB_DRIVEN_TEETH) / 2
THUMB_HUB_R, THUMB_HUB_LEN = 6.0, 10.0  # rotor hub radius; hub length above the gear
THUMB_YOKE_DEG = 80.0  # CMC yoke arm tilt from +Z towards +X at J13 = 0
THUMB_YOKE_ARM = 6.0  # yoke body length before the CMC cheeks
# Each gear turns on a stock 3 mm dowel, uncut (the BOM's 3 x 18 mm pin). Its bore in the gear is blind and ends where
# the dowel, pushed home, sits flush with the plate's lower face, so it runs through both plate bearings; in the rotor
# that also keeps it clear of the two yoke tendon bores that cross the axle's line at gear z 16.6 (review 2026-12-02, C20).
THUMB_AXLE_LEN = 18.0
THUMB_SPLAY_MIN_DEG = 15.0  # metacarpal splay from +Z at J14 = 0; J14 = 60 gives 75

# --- Wrist and forearm -------------------------------------------------------------
WRIST_RING_WIDTH = 10.0  # axial width of the gimbal ring
WRIST_RING_WALL = 4.0
# Gimbal (decisions M13): forearm base -> pitch J16 (about X) -> ring -> yaw J17 (about Y) -> hand mount
WRIST_CHEEK_T, WRIST_CHEEK_R = 4.0, 6.0  # pivot cheek thickness and boss radius
WRIST_YAW_CHEEK_CHAMFER = 2.5  # on the outer rim of each yaw cheek's boss, which passes the base's bore at full pitch (decisions M13)
WRIST_BOSS_INNER_R = 17.0  # ring pivot bosses run inwards to this radius (3x14 mm dowels)
WRIST_SPOT_FACE = 0.4  # flat seat for the bearing flange on the ring's outer face
WRIST_MOUNT_T, WRIST_MOUNT_HALF_X = 4.0, 24.0  # hand-mount plate under the palm's proximal face
WRIST_BASE_T, WRIST_BASE_BORE = 4.0, 40.0  # forearm-base flange at FOREARM_START_Z, central bore
WRIST_BASE_BOLT_R, WRIST_BASE_BOLT_N = 33.0, 4  # M3 bolts into the forearm at 45 deg + k * 90 deg
WRIST_TENDON_R, WRIST_PITCH_ANCHOR_X = 22.0, 7.0  # pitch tendons meet the ring at (7, +/-20.9)
# Wrist tendons (decisions L4; audit 2026-12-07 OPUS-R3-1, NEON-R4-1..6, OPUS-R4-1/5, OPUS-R5-3): 0.8 mm rope,
# because a wrist MG996R pulls 86 N (pitch) and 98 N (yaw) at stall, which 0.5 mm rope does not carry
# with a safety factor of 3. Every wrist #2 crimp (1.3 mm hole, 2.0 mm OD, ~1.9-2.0 mm long, squeezed
# flat to ~2.3 x 1.5 mm; WRIST_FERRULE_SEAT = (3.0, 2.2) is the conservative flattened insertion
# envelope) bears on PETG through a stacked pair (WRIST_WASHER_STACK = 2) of standard off-the-shelf
# ASME No. 0 Type 316 stainless flat washers (McMaster-Carr 90107A001: 0.062 in = 1.57 mm ID,
# 0.156 in = 3.96 mm OD, 0.018 in = 0.46 mm min / ~0.50 mm nom thick -> 1.00 mm nominal stack,
# 0.92-1.15 mm accepted range). Unbonded 2-washer punching shear at conservative bore diameter
# d = 1.50 mm is 68.5 MPa (< 120 MPa shear yield) at 295.2 N (3x yaw stall); unbonded plate bending
# is <= 69-134 MPa (< 205 MPa 316 SS yield) at 98.4 N stall and ~182-231 MPa (< 515 MPa UTS,
# verified flat in the 60 s 295 N bench pull test) under a >= 2.3 mm flattened #2 crimp at 295.2 N,
# spreading load over >= 10.38 mm^2 of PETG (<= 28.4 MPa vs PETG_COMPRESSIVE_MPA = 45 MPa).
# Hand-mount ears deepen downward by WRIST_YAW_EAR_DROP (2.0 mm -> 6.0 mm ear thickness) for
# Ø4.2 x 3.9 mm counterbores (2.90 mm clear headroom above a nominal 1.00 mm washer pair and 2.75 mm
# above a worst-case 1.15 mm pair so a 2.20 mm #2 crimp + 0.50 mm wire stub stays +0.05..0.20 mm below
# locked palm/thumb_base, 2.10 mm ear floor >= MIN_WALL, 0.50 mm 45 deg underside exit chamfer leaving
# 1.60 mm throat wall == MIN_WALL, 1.70 mm outer X wall >= MIN_WALL, 28.7 MPa ear bending at 295 N);
# wrist_ring pitch lugs (WRIST_SECTOR_LUG = 1.8 mm) present a flat tangent-normal bearing face with
# >= 0.50 mm margin all around the 4.0 mm OD washer; both wrist spools carry perpendicular-to-bore
# 4.2 mm washer pockets (0.000 mm^3 wire-to-washer clash, 0 N lateral PETG edge shear).
WRIST_TENDON_WIRE_DIAMETER = 0.8
WRIST_TENDON_BORE = TENDON_BORE + WRIST_TENDON_WIRE_DIAMETER - TENDON_WIRE_DIAMETER  # 1.5
WRIST_SINGLE_GROOVE_W = SERVO_SPOOL_GROOVE_W + WRIST_TENDON_WIRE_DIAMETER - TENDON_WIRE_DIAMETER  # 1.5 (single-pass ring sector & idler sheaves)
WRIST_SPOOL_GROOVE_W = 1.85  # holds two side-by-side 0.80 mm turns (1.60 mm + 0.25 mm flatten/FDM clearance; audit 2026-12-07, NEON-R2-1)
WRIST_SPOOL_EXTRA_TURNS = 1  # one full extra turn past bore entry -> 1.18..1.89 turns across stroke + trim (<= 2 side-by-side passes)
WRIST_PTFE_TUBE_OD, WRIST_PTFE_TUBE_ID = 3.0, 2.0
WRIST_PTFE_BORE = WRIST_PTFE_TUBE_OD + 0.2  # printed hole for the wrist liner
WRIST_FERRULE_SEAT, WRIST_FERRULE_SEAT_DEPTH = (3.0, 2.2), 3.9
PETG_COMPRESSIVE_MPA = 45.0  # conservative FDM PETG ASTM D695 compressive strength floor (bulk PETG 50-60 MPa, printed 44-55 MPa; OPUS-R3-1)
WRIST_WASHER_STACK = 2  # two standard ASME #0 316 SS flat washers (McMaster 90107A001) stacked per wrist anchor seat (NEON-R4-4, OPUS-R4-5)
WRIST_WASHER_EACH_T, WRIST_WASHER_MIN_EACH_T = 0.5, 0.46  # nominal (~0.020 in) and catalog minimum (0.018 in) per McMaster 90107A001
WRIST_WASHER_ID, WRIST_WASHER_OD, WRIST_WASHER_T, WRIST_WASHER_CLEAR = 1.6, 4.0, WRIST_WASHER_STACK * WRIST_WASHER_EACH_T, 0.2  # 0.062 in (1.57 mm) ID x 0.156 in (3.96 mm) OD x 1.0 mm stacked pair
# Pitch sectors (decisions L2): arcs about the pitch axis on the ring, so each pitch tendon wraps at a
# constant 20.9 mm arm. Angles run from +/-Y towards +Z: arc start, anchor bore start, arc end.
WRIST_SECTOR_W, WRIST_SECTOR_T, WRIST_SECTOR_RIM = 5.0, 3.5, 0.8  # width in X, depth under the tendon, groove wall
WRIST_SECTOR_DEG = (-48.0, 46.0, 56.0)
WRIST_SECTOR_LUG = 1.8  # anchor lug stands this far above the groove wall (>= 0.50 mm radial margin past 4.0 mm washer; NEON-R4-6)
WRIST_PITCH_STUB_MAX_MM = 1.0  # max trimmed 0.8 mm wire stub past #2 crimp on pitch sector lug: keeps >= 1.01 mm clearance at nominal 1.00 mm washer pair for aligned conservative 3.0 x 2.2 flattened envelope [1.0186 mm, 1.0292 mm for 2.98 x 2.18; >= 0.90 mm / 0.9027 mm worst-rotation box over 0..180 deg; >= 1.17 mm / 1.1782 mm for any <= 3.0 mm flattened crimp / 3.0 x 0.8 stadium; 1.37 mm nominal / 1.3675 mm min] and >= 0.92 mm aligned [0.9234 mm; >= 0.80 mm / 0.8061 mm worst-rotation box over 0..180 deg; >= 1.08 mm / 1.0814 mm flattened <= 3.0 mm; 1.27 mm nominal / 1.2699 mm min] at Stage-0 upper-tolerance 1.15 mm washer pair to wrist_hand_mount across ±45/±25 deg (NEON-R11-1, OPUS-R12-2, OPUS-R13-3, NEON-R14-1, CARBON-R14-2, OPUS-R15-1)
# Yaw crank (decisions L2): each yaw tendon leaves an eyelet lug on the base's pitch cheek, on the pitch
# axis, and anchors under an ear of the hand mount. The anchor sits inboard of the eyelet so the
# pair never tightens over the yaw range.
WRIST_YAW_EYELET_X, WRIST_YAW_ANCHOR_X = 34.0, 31.0
WRIST_YAW_LUG_R, WRIST_YAW_LUG_REACH = 4.0, 3.5  # lug radius about the pitch axis; reach past the tendon
WRIST_YAW_EYELET_FLARE = 2.75  # the eyelet opens to this radius at the lug top, so the tendon pivots on the axis
WRIST_YAW_EAR_HALF_Y, WRIST_YAW_EAR_REACH = 6.0, 3.8  # ear on the hand mount; reach past anchor (1.70 mm outer X wall >= MIN_WALL; NEON-R4-2)
WRIST_YAW_EAR_DROP = 2.0  # ear deepens downward below MOUNT_Z0 (6.0 mm ear thickness -> 3.9 mm counterbore + 2.1 mm floor; NEON-R4-2, OPUS-R4-1, OPUS-R5-3)
WRIST_YAW_EAR_CHAMFER = 0.5  # 45 deg underside exit chamfer on the ear bore (clears leaning rope across +/-25 deg yaw, keeps 1.60 mm throat wall == MIN_WALL; OPUS-R5-3)
WRIST_YAW_NOTCH_W, WRIST_YAW_NOTCH_DEPTH = 4.0, 12.0  # spine notch that lets the yaw liner reach its base hole
WRIST_LINER_TAIL = 15.0  # each wrist liner is a guide glued in its base hole; it ends this far below the base's flange, past the notch
# Joints whose tendons are not on the hand. Their servos stay unplugged, and no step of the docs or the build
# guide poses, trims or range-checks them (tests/test_docs.py). The wrist's two were here until its ropes had a
# route (decisions M22); now every joint has its tendons.
UNROUTED_JOINTS: tuple[str, ...] = ()
# An idler sheave for the 0.8 mm wrist rope (decisions M22; cad/wrist_bay.py). Its root is the least Sava's page
# allows (ROPE_7X7_SHEAVE_RATIO_FLOOR, 16 times the rope): the smallest sheave is the one a full bay has most room
# for. Chosen, not bought: the flange above the rope's centreline, the wall each side of the groove, and the hub
# round its MF63ZZ.
WRIST_SHEAVE_ROOT_D = ROPE_7X7_SHEAVE_RATIO_FLOOR * WRIST_TENDON_WIRE_DIAMETER  # 12.8
WRIST_SHEAVE_FLANGE, WRIST_SHEAVE_RIM_WALL, WRIST_SHEAVE_HUB_D = 1.0, 0.8, 10.0
WRIST_GATE_STANDOFF = 0.5  # the yaw servo's tabs start this far, and WRIST_YAW_SERVO_DROP, below the pitch servo's body (chosen)
# MF63ZZ basic load ratings, N: NSK, "MF63ZZ", nsk.com/engineering/mf63zzmc5-apn.html, read 2026-11-22: basic
# dynamic load rating Cr 230 N, basic static load rating C0r 74 N, 8 balls of 0.8 mm. The page came back cut
# short and was read through a summary, so the figures are as reported, not quoted. The BOM buys a bearing sold
# as full-complement whose seller gives no rating, so NSK's figure stands in for it.
MF63ZZ_DYNAMIC_N, MF63ZZ_STATIC_N = 230.0, 74.0
# Rope friction at a sheave, as a fraction of the rope's load: NSW Government, "Dogging and rigging guide", part 1,
# "Mechanical advantage" (nsw.gov.au/employment/dogging-and-rigging/guide/part-1-general-rigging-principles/
# lifting-equipment/winches-sheaves-and-purchases-flexible-steel-wire-rope/mechanical-advantage), read 2026-11-22:
# "Friction is between around 3% and 5% per sheave." The page is about crane sheaves and does not tell bushed
# sheaves from ones on ball bearings; no maker's figure for a small sheave on ball bearings was read.
SHEAVE_FRICTION = (0.03, 0.05)
# Most a rope may lean out of a groove's plane, degrees: the same guide, "Fleet angles", read 2026-11-22: "The
# maximum fleet angle is 5° for a grooved drum is and 3° for an ungrooved drum." Ingersoll Rand's page, said to
# give 1.5 and 2 degrees, refused the read (HTTP 429), so those two are not used.
FLEET_ANGLE_MAX_DEG = {"grooved": 5.0, "ungrooved": 3.0}
# A rope-free wrist drive: what a crank-and-pushrod linkage must meet, for tools/wrist_gate.py (decisions M22).
# Smallest transmission angle: METU OpenCourseWare, "7.1. Four-Bar Mechanism", section "Transmission Angle"
# (ocw.metu.edu.tr/pluginfile.php/6466/mod_resource/content/6/ch7/7-1.htm), read 2026-11-22: "if the maximum
# deviation of the transmission angle from 90° exceeds 40° or 50° (depending on the type of application), the
# mechanism will lock", and "whenever in doubt, try to keep this deviation to less that 40° or 50°". The page's
# text was read through quotes with its degree signs dropped ("900", "400", "500"). The laxer of its two figures,
# a deviation of 50°, leaves 40°. The floor is what the owner's brief allows where no source says otherwise.
TRANSMISSION_ANGLE_MIN_DEG, TRANSMISSION_ANGLE_FLOOR_DEG = 40.0, 30.0
# The rod end such a linkage would use, not bought: igus igubal KBRM-03, M3 female thread, 3 mm bore. igus's
# catalogue pages 636 and 637 (German), in the copy at static.rapidonline.com/pdf/12-1426_v1.pdf (dated
# 2012-11-12), read 2026-11-22: "max. Kippwinkel" 30° (the page does not say whether that is to each side or in
# all), "max. stat. Zugbelastung" 800 N short-term and 400 N long-term, head 13 mm across (d2), ball 6 mm wide (B).
ROD_END_PART = "igus KBRM-03"
ROD_END_TILT_DEG, ROD_END_TENSILE_N = 30.0, (800.0, 400.0)
ROD_END_HEAD_D, ROD_END_BALL_W = 13.0, 6.0
PUSHROD_D = 3.0  # the rod between two rod ends: M3 studding, counted at its full diameter, which flatters it
STEEL_E_MPA = 200.0e3  # estimate: Young's modulus of steel, for the rod's Euler load; no page was read for it
# The wrist bay with sheaves (decisions M22), built by cad/wrist_bay.py and measured by tools/wrist_gate.py.
# The pitch servo stays as L2 put it. The yaw servo lies along the forearm, put in shaft first from the dorsal
# face: its body centre across the forearm, and how far its tabs start below the pitch servo's body.
WRIST_YAW_SERVO_X, WRIST_YAW_SERVO_DROP = -3.7, 5.5
WRIST_YAW_DRUM_RISE = 1.40  # the yaw spool's drum stands this much higher than the pitch spool's, so its two 1.85 mm grooves straddle WRIST_YAW_TURN[1] (-18.30 mm; decisions M22, audit 2026-12-07)
# Where each yaw rope turns on its sheave: it leans straight from its eyelet to this point, (x on its own side, y, z).
WRIST_YAW_TURN = (28.05, -18.30, -224.0)
# The palmar pitch rope crosses to the dorsal face on two sheaves: it leans from its sector under the pitch servo
# to its first turn at (x, y), crosses through a slot in the spine, and turns up to the pitch spool. z of the two turns.
WRIST_CROSS_START, WRIST_CROSS_Z = (3.0, -28.8), (-226.25, -229.65)
# A sheave runs on MF63ZZ on a 3 mm dowel pressed through two cheeks, as a finger joint does (decisions M10).
WRIST_FORK_BOSS = 3.5  # half the width of a cheek round its dowel
WRIST_FORK_WEB, WRIST_FORK_RIM_GAP = 1.6, 0.5  # the wall that joins a yaw bracket's outer cheek to its pedestal, and its gap to the sheave's rim
WRIST_SHEAVE_OUT_PLAY = 0.35  # single-bearing yaw sheave outward axial clearance to the outer cheek's spacer boss (audit 2026-12-07)
WRIST_FORK_PAD_T = 2.8  # a crossover fork's foot on the spine: two feet, the spine and a nut fill an M3 x 12
WRIST_FORK_BOLT_X, WRIST_FORK_BOLT_DROP = (-2.3, 4.7), 13.0  # the two bolts: offsets from where the rope crosses the spine (7.0 mm pitch clears M3 nuts across corners + CLEARANCE), below the lower fork's dowel
WRIST_YAW_FOOT = 5.8  # a yaw bracket's pedestal runs this far below its dowel (with its screws straddling the dowel, the lower bay stays clear for the crossover fork bolts)
WRIST_YAW_PEDESTAL = 4.7  # half the pedestal's width: an insert, MIN_WALL round it, and the millimetre the pedestal leans over the insert's depth
WRIST_YAW_SCREW_OFFSETS = (-1.5, 5.5)  # the two M3 insert screws along the yaw bracket's pedestal, from the dowel (7.0 mm apart)
WRIST_ROPE_SLOT_R = 1.5  # a slot for a wrist rope through a part it does not run in: the rope and ROUTE_CLEARANCE, and 0.1 mm
# What that bay asks of the shells (decisions M22). They are 247 mm long (FOREARM_WRIST_BAY), longer than the bed,
# so each is printed in two lengths: where each face's shell is divided (dorsal, palmar: each in the 4.8 mm bridge
# between two spool windows), how far the two lengths overlap in a half lap, and the gap left in that lap.
FOREARM_SHELL_SPLIT_Z, FOREARM_SHELL_LAP, FOREARM_SHELL_LAP_FIT = (-149.65, -133.75), 3.0, 0.2
FOREARM_WALL = 2.4
FOREARM_SPLIT = 2  # shell printed as two half-shells (dorsal, palmar)
FOREARM_START_Z = -WRIST_TO_PALM  # distal end of the forearm envelope
SPINE_THICKNESS = 4.0  # central servo spine plate, in the XZ plane
SERVO_TIERS, SERVO_LAYERS_PER_SIDE = 4, 2  # 4 x 2 x 2 = 16 MG90S slots (decisions M3)
# MG90S row spacing (audit 2026-12-07 NEON-R17-1, NEON-R18-1): tier-0 dorsal (J01/J02) stays at z = -62.5 mm,
# tier-0 palmar (J03/J04) sits at z = -83.95 mm (21.45 mm below J01/J02), tier-1 dorsal (J05/J06) sits at
# z = -101.95 mm (18.00 mm below J03/J04 so J05/J06's entire 3.0 mm outer liner sleeves clear J03/J04's
# opposite-face body clearance box with zero cutback), and the remaining 5 rows step uniformly at
# SERVO_TIER_PITCH / 2 = 15.90 mm to J15 = -181.45 mm (with WRIST_SERVO_GAP = 20.05 mm keeping J16 at
# -201.5 mm, pitch_body-to-spool_J15 = 1.20 mm, >= 4.20 mm shell window bridges, and FOREARM_SHELL_LENGTH
# = 247.0 mm). Combined with recessing J03/J04 +1.22 mm into the -Y spine face (backed by a +1.22 mm +Y
# boss behind its tabs for full 4.0 mm screw engagement), raising J05/J06 +0.87 mm on a +Y tab riser pad,
# and raising J07-J15 outward 0.40 mm on their respective spine faces (+0.40 mm +Y on J09/J10/J13/J14,
# -0.40 mm -Y on J07/J08/J11/J12/J15/spare) so every lower outer liner sleeve clears its opposite servo
# body in Y by >= ROW_COMB_GAP with zero cutbacks, ALL 32/32 liner seats keep full 3.0 mm x 0.80 mm
# 360-deg closed PETG collars, bare Y+/Y- wrist yaw ropes clear all 30 conservative Ø4.5 x 2.0 mm MG90S
# tab screw heads AND Ø2.2 x 8.0 mm shanks by >= ROUTE_CLEARANCE (1.00 mm), P+ clears all dorsal spools
# and seated #1 crimps+tails by >= 1.04 mm, and all 30 liners clear every servo body, screw, and comb by
# >= CLEARANCE (0.30 mm).
SERVO_TIER_PITCH = 31.8
SERVO_ROW0_DORSAL_Z, SERVO_ROW0_PALMAR_Z, SERVO_ROW1_DORSAL_Z = -62.5, -83.95, -101.95
SERVO_ROW_Y_OFFSET = {
    (0, -1): 1.22,
    (1, 1): 0.87,
    (1, -1): -0.40,
    (2, 1): 0.40,
    (2, -1): -0.40,
    (3, 1): 0.40,
    (3, -1): -0.40,
}  # +Y shift (mm) for (tier, side): J03/J04 recess, J05/J06 riser, J07-J15 outward 0.40 mm risers
# Forearm's distal end to the first tier. The liners fan out in this attic, from the throat at the wrist to the
# row combs and their lanes (decisions M21). It was 2.5 mm; cad.routes.attic_need() gives the least that works.
SERVO_TOP_MARGIN = 28.0
FOREARM_ATTIC = SERVO_TOP_MARGIN - 2.5  # what the attic adds to the shell's length
# Wrist servo bay (decisions L2, M22). The pitch MG996R hangs through the spine from its +Y face, below the MG90S
# tiers, lying across the forearm. Since M22 the yaw MG996R lies along the forearm below it, with the four
# sheaves round them (cad/wrist_bay.py), and the bay ends 1.65 mm below its tabs, which is what the nuts of its
# hub-end screws need to clear the roll hub. L2's bay, both servos across, was 15 mm.
FOREARM_WRIST_BAY = 46.5  # the shell runs this far past the spec's 175 mm envelope to hold them
FOREARM_SHELL_LENGTH = FOREARM_LENGTH + FOREARM_WRIST_BAY + FOREARM_ATTIC
WRIST_SERVO_JOINTS = ("wrist_pitch", "wrist_yaw")  # in bay order from the wrist end
WRIST_SERVO_GAP = 20.05  # last MG90S row centre (-181.45) to the first wrist servo centre (-201.5), along Z
WRIST_SERVO_PITCH = 23.0  # L2's layout, both servos across the forearm: between their centres along Z. Kept for the record tools/wrist_gate.py holds of option (A)
WRIST_SERVO_X = 2.25  # body centre offset from the forearm axis, away from the shaft
MG996R_HOLE_PITCH_W = 10.0  # the two holes in each MG996R tab, across the body width (nominal, measure yours)
WRIST_SPOOL_PCD = {"wrist_pitch": 23.5, "wrist_yaw": 20.6}  # tendon pitch circle of each wrist spool
WRIST_SPOOL_FLANGE, WRIST_SPOOL_WEB = 1.5, 1.2  # flange above the pitch radius; pocket roof, rib and top flange
WRIST_SPOOL_CAP_H = 3.55  # height of tapered stepped open-top crimp anchor cap above the intact top flange (audit 2026-12-07, NEON-R2-1/2/3, NEON-R3-1)
# Per-spool tapered cap profile (r_bot, r_top, cyl_h): cylindrical base r_bot from z_fl_top to z_fl_top + cyl_h
# (keeping all 3D B-Rep walls including cap_ext_void and blind horn pilots >= WRIST_SPOOL_WEB = 1.20 mm and 0
# top-flange breaches), tapering cleanly to r_top at z = h (keeping pitch >= 1.04 mm clear of windowed
# dorsal shell — 1.05 mm rounded — and >= 0.38 mm inside R_IN, yaw >= 5.5 mm clear of palmar shell).
WRIST_SPOOL_CAP_PROFILE = {"wrist_pitch": (11.75, 8.70, 1.15), "wrist_yaw": (11.20, 10.60, 1.80)}
WRIST_SPOOL_FLANGE_BEVEL = 0.60  # 45 deg top outer flange bevel
WRIST_PITCH_ROOF_MIN = 1.50  # minimum 3D B-Rep roof PETG above every wrist spool chordal bore exit (actual >= 1.59 mm)
WRIST_SERVO_END_MARGIN_DEG = 10.0  # servo travel each wrist servo keeps unused at both ends
FOREARM_BASE_LENGTH = 70.0  # MG996R roll housing below the forearm envelope: 60 mm, plus ROLL_HUB_SPIGOT for the clock spring (decisions E10)
FOREARM_BASE_DIAMETER = 86.0
RIBBON_SPRING_TURNS = 1.25  # flat ribbon clock spring through the roll joint (decisions E7, E10)
# Forearm layout (decisions M14)
FOREARM_END_Z = FOREARM_START_Z - FOREARM_SHELL_LENGTH  # proximal end of the shell, z = -273
SERVO_COLUMN_X = 16.5  # MG90S body centres at x = +/- this on each spine face
SERVO_SCREW_PILOT = 1.6  # M2 self-tapping screws from the servo bag (<= MG90S_TAB_SCREW_MAX_L under head; measure yours)
# Conservative MG90S mounting-tab screw envelope covering BOTH servo-bag washer/pan heads
# (Ø4.5 x 1.7 mm) and BOM kit ISO 4762 M2 socket-head cap screws (Ø3.8 x 2.0 mm), plus an ST2.2
# Ø2.2 mm shank length-bounded to MG90S_TAB_SCREW_MAX_L = 8.0 mm under the head (measure yours;
# NEON-R17-1, NEON-R17-2, OPUS-R18-1).
MG90S_TAB_SCREW_HEAD_D, MG90S_TAB_SCREW_HEAD_H = 4.5, 2.0
MG90S_TAB_SCREW_SHANK_D, MG90S_TAB_SCREW_MAX_L = 2.2, 8.0  # nominal ST2.2 OD and max under-head length (mm; measure yours)
HORN_GAP = 0.5  # horn-driven part (spool, roll hub) sits this far above the servo gear tower
HORN_CLEAR = 0.2  # horn pocket clearance
MG90S_HORN_HUB_D, MG90S_HORN_HUB_H = 7.0, 4.0  # stock single-arm horn (nominal, measure yours)
MG90S_HORN_ARM_W, MG90S_HORN_ARM_T, MG90S_HORN_ARM_LEN = 5.5, 2.0, 4.5  # arm trimmed to 4.5 mm from the centre
HORN_SCREW_CLEAR, HORN_SCREW_HEAD_D, HORN_SCREW_HEAD_H = 2.4, 4.4, 1.0
MG90S_SPOOL_SCREW_HEAD_H = 2.0  # ISO 4762 M2 socket head cap screw from BOM kit (k = 2.0 mm -> z = 5.40..7.40 mm inside 7.60 mm cap; OPUS-R7-2)
SPOOL_SEAT_DEPTH = 2.0  # radial ferrule seat depth in wrist ring sector lug
# MG90S YZ-mirrored forward-tangent servo_spool_cw / servo_spool_ccw positive-retention bore-normal
# open-side crimper-bay #1 crimp anchors (audit 2026-12-07, NEON-R3-2, CARBON-R3-2, NEON-R4-3,
# OPUS-R4-2, CARBON-R4-1, NEON-R5-1, OPUS-R5-1, OPUS-R5-2, NEON-R6-1, OPUS-R6-1, OPUS-R6-2,
# NEON-R7-2, OPUS-R7-2, OPUS-R7-3, OPUS-R7-4):
# - YZ-mirrored pair (x -> -x: servo_spool_cw for the 7 side*col > 0 slots with bays at -X;
#   servo_spool_ccw for the 8 side*col < 0 slots with bays at +X, with dorsal -X slots J02/06/10/14
#   clocked 180 deg about local +Z so their bays face outward -X away from liner_thumb_cmc_rot a) so
#   ALL 30 MG90S tendons enter their 0.80 mm chordal bores in the forward winding direction (zero
#   backward hairpins) AND every open-side crimper bay clears all 4 wrist ropes (P+/P-/Y+/Y-), all 30
#   overhead PTFE liners, all 30 bare finger ropes, and all 8 widened 43 × 27 mm bolted forearm shell windows (serving the 15 spools) by
#   >= CLEARANCE (0.30 mm) across the full +/-9 deg MG90S spline indexing step;
# - Full 1.203 mm (>= 1.20 mm, 3 perimeters) intact 360 deg top flange above Groove 1 (z = 5.267..6.47 mm)
#   and full 1.200 mm intact 360 deg M2 screw head floor (z = 4.20..5.40 mm; the BOM kit's ISO 4762 M2
#   socket head k = 2.0 mm sits at z = 5.40..7.40 mm inside the 7.60 mm cap and >= 0.35 mm clear of
#   tapered crimper jaws), plus a chunky C-shaped 0.60 mm stepped central anchor cap (r = 5.50 mm,
#   z = 7.00..7.60 mm, inside the liner-free r <= 5.50 mm core) standing strictly behind both bore-normal
#   bearing walls (zero < 1.20 mm slivers anywhere around the M2 head);
# - Both 0.80 mm chordal bores (SERVO_SPOOL_ANCHOR_BORE = 0.80 mm, matching the #1 crimp tube's own 0.80 mm ID
#   for 0.50 mm bare wire) exit strictly normally (90.0 deg incidence, zero grazing open slot, zero blind
#   exit step) through upward-facing self-supporting bore-normal bearing walls. Under a physically conservative
#   perimeter- and solid-area-conserving Beadalon #1 crimp stadium (OD 1.30 x ID 0.80 mm, C = pi*1.30 = 4.084 mm,
#   solid tube+wire cross-section <= 1.021 mm^2): 0.754 mm^2 outer / 0.693 mm^2 solid-metal bearing area at
#   t = 1.00 mm (1.47x1.00 mm -> 36.3 / 39.6 MPa at 27.4 N stall), 0.699 mm^2 outer / 0.628 mm^2 solid-metal at
#   t = 0.90 mm (1.53x0.90 mm -> 39.2 / 43.6 MPa), and 0.825 mm^2 for uncrimped Ø1.30 mm ring (33.2 MPa) — all
#   <= 45 MPa PETG limit at 1x stall (100% unbroken >= 1.20 mm PETG behind the entire bore perimeter; >= 1.05 mm
#   BRepClass3d-verified vertical PETG roof above Groove 1 and >= 2.35 mm above Groove 0 across the full
#   0.05..0.95 behind-plane span) into wide outward-relieved open-side crimper bays (deck z = 6.47 mm, annular
#   blade bay z = 6.07 mm across r = 2.20..6.75 mm leaving >= 0.803 mm to Groove 1 and >= 1.204 mm to M2 shaft,
#   local crimp relief floor z = 5.25 mm inside r = 3.85..5.55 mm) that clear BOTH widened straight blades
#   (up to 1.45 mm/jaw at 0 open or 1.25 mm/jaw with +0.20 mm opening per side, directly tested) AND full 3D
#   pivot-joint tapered jaws of the named purchasable slim-tip smooth-jaw pliers (Knipex 34 22 130 primary
#   and Knipex 35 22 115 alternate, each with +0.25 mm/side opening + printed-fit allowance) with 0.0000 mm^3
#   overlap against spool and installed ISO 4762 Ø4.4 x 2.0 mm M2 head and >= CLEARANCE (0.30 mm) against all
#   8 widened 43 × 27 mm bolted forearm shell windows (serving the 15 spools), all 4 wrist ropes, all 30 overhead PTFE liners, and all 30 bare finger
#   ropes across +/-9 deg spline indexing, while seating uncrimped/horizontal/vertical #1 crimps + 0.30 mm
#   tails with 0.0000 mm^3 interference and clearing all 30 overhead liners (>= +1.14 mm cap, >= +1.36 mm
#   exact 3D crimp+tail) and wrist ropes (>= +1.11 mm cap at J01, >= +1.04 mm crimp+tail) across 360 deg rotation.
#
# Slim-tip smooth-jaw precision pliers for #1 and #2 tendon crimp tubes (OPUS-R6-2).
# Primary: Knipex 34 22 130 Precision Electronics Gripping Pliers (half-round smooth flat-inside jaws,
# bolted joint, knipex.com read 2026-12-08): tips width E = 1.6 mm across both closed jaws (0.80 mm/jaw),
# tips thickness / flat face width F = 1.6 mm, jaw length B = 22.7 mm, head width A = 11.2 mm, joint D = 6.5 mm.
# Alternate (MG90S bays): Knipex 35 22 115 Electronics Pliers (half-round smooth flat-inside jaws, box joint,
# knipex.com read 2026-12-08): E = 2.0 mm closed (1.00 mm/jaw), F = 1.5 mm, B = 22.5 mm, A = 11.0 mm, D = 6.5 mm.
CRIMPER_TOOL = "Knipex 34 22 130"
CRIMPER_TIP_T, CRIMPER_TIP_W, CRIMPER_OPEN = 0.80, 1.60, 0.25  # single-jaw tip thickness, flat width, opening + printed-fit allowance per side (>= HORN_CLEAR)
CRIMPER_JAW_LEN, CRIMPER_HEAD_W, CRIMPER_JOINT_T = 22.7, 11.2, 6.5
CRIMPER_ALT_TOOL = "Knipex 35 22 115"
CRIMPER_ALT_TIP_T, CRIMPER_ALT_TIP_W = 1.00, 1.50
CRIMPER_ALT_JAW_LEN, CRIMPER_ALT_HEAD_W, CRIMPER_ALT_JOINT_T = 22.5, 11.0, 6.5
SERVO_SPOOL_CAP_R = 5.50  # stepped central anchor cap radius above z = SPOOL_HEIGHT = 7.00 mm
SERVO_SPOOL_CAP_Z = 7.60  # stepped central anchor cap top z (0.60 mm above SPOOL_HEIGHT)
SERVO_SPOOL_M2_FLOOR_Z = 5.40  # M2 screw-head counterbore floor z (1.20 mm intact 360 deg floor above z = 4.20 mm horn hub; ISO 4762 M2 head z = 5.40..7.40 mm sits inside z = 7.60 mm cap and clear of tapered jaws; OPUS-R6-2, OPUS-R7-2)
SERVO_SPOOL_BAY_DECK_Z = 6.47  # outer open-side bay deck z (leaves 1.203 mm intact 360 deg top flange above G1; NEON-R5-1)
SERVO_SPOOL_BAY_Z = 6.07  # open-side crimper-blade bay floor z (0.803 mm >= 2*NOZZLE above G1 across r = 2.20..6.75 mm; OPUS-R6-2)
SERVO_SPOOL_BAY_R = (2.20, 6.75)  # radial span of open-side crimper-blade bay (flush with M2 counterbore, zero slivers, >= 1.204 mm to M2 shaft, >= 0.803 mm to G1; OPUS-R6-2)
SERVO_SPOOL_POCKET_Z = 5.25  # local vertical-#1-crimp relief floor z (1.05 mm above z = 4.20 mm horn hub; OPUS-R5-1)
SERVO_SPOOL_POCKET_FLAT_Z = 5.50  # local horizontal-#1-crimp relief floor z (1.30 mm above horn hub)
SERVO_SPOOL_POCKET_R = (3.85, 5.55)  # radial span of local crimp relief (>= 1.20 mm wall to G1 at r = 6.75 mm)
SERVO_SPOOL_POCKET = (1.30, 2.10, 1.50)  # (vertical-crimp relief width, horizontal-crimp relief width, #1 crimp length)
SERVO_SPOOL_ANCHOR_BORE = 0.80  # passes 0.50 mm bare wire (0.15 mm radial clearance = #1 tube ID; ream with 0.8 mm hand drill); blocks Ø1.30 uncrimped & perimeter-conserving 1.47x1.00..1.53x0.90 flat #1 stadiums <= 45 MPa at 27.4 N stall on every MG90S spool, thumb_pinion, phalanx, and knuckle seat (NEON-R6-1, NEON-R7-4)
SERVO_SPOOL_ANCHOR_R = 4.50  # bore exit radius on the bore-normal bearing wall (balanced between r = 2.20 M2 head, r = 6.75 Groove 1 root, and J01 P+ clearance across +/-9 deg; OPUS-R6-2, NEON-R7-2)
SERVO_SPOOL_ANCHOR_ANG = ((270.0, 225.0), (90.0, 135.0))  # (groove entry deg, bore-normal seat deg) for parity="cw" (G0=CW, G1=CCW, bays at -X, exact 1:30/4:30 clock); parity="ccw" mirrors across YZ (x -> -x, bays at +X; dorsal -X slots clock 180 deg) to clear P+, P-, and all liners by >= CLEARANCE across +/-9 deg spline step (OPUS-R6-1, NEON-R7-2, OPUS-R7-4)
SERVO_SPOOL_ANCHOR_Z_IN = (1.85, 4.78)  # groove root entry z for grooves 0 and 1
SERVO_SPOOL_ANCHOR_Z_OUT = (5.98, 6.28)  # bore exit center z on the bore-normal bearing walls for grooves 0 and 1 (NEON-R5-1, OPUS-R5-1, OPUS-R6-2)
SPOOL_REAM_MIN_EXPOSURE = 15.0  # minimum exposed 0.80 mm DIN 338 straight-shank bit past pin-vise nose so Ø5-8 mm chucks clear servo_spool_cw/ccw cap and rim on both G0 and G1 (NEON-R11-2, CARBON-R11-1, OPUS-R11-1)
SHELL_EAR_Z = (-32.0, -115.0, -180.0, -262.0)  # clamshell ears: M3 bolt through shell, spine, shell. Two rows on each printed length of a shell, none on a joint
SHELL_EAR_REACH, SHELL_EAR_T, SHELL_EAR_LEN, SHELL_EAR_BOLT_X = 8.0, 4.0, 10.0, 42.0
M3_NUT_AF, M3_NUT_T = 5.5, 2.4
M4_NUT_T = 3.2  # ISO 4032
BENCH_BOARD_T = 12.0  # the roll base is bolted through a board this thick (chosen; change it for your bench)
# Self-adhesive rubber bumper feet stuck under the 12 mm bench board's corners so the 5.0 mm underside
# M4 x 20 nut + screw tip protrusion (20 - 3 - 12 = 5.0 mm) clears the workbench by 5.0 mm (OPUS-R17-2).
BENCH_FOOT_H = 10.0
M3_HEAD_D, M3_HEAD_H = 6.0, 3.0  # counterbores for M3 socket heads
SHELL_BOSS_R, SHELL_BOSS_LEN = 4.0, 6.0  # end bosses for the wrist-base and roll-hub M3 inserts
# Liner throat and row combs (decisions M21). The liners cross the gimbal as one bundle and pass the throat, a
# frame on the spine's wrist end that stands in the wrist base's bore, on the ulnar side of the pitch sectors.
# Each liner then ends in a seat in the row comb above its spool: a wall on the spine's web between two rows of
# servo cutouts, with four seats in the two planes of that row's spool grooves. A rope runs bare only from its
# seat to its spool, in its groove's plane and tangent to it.
THROAT_WALL = 3 * NOZZLE  # the throat's frame round its windows
THROAT_FIT = 0.15  # each side of a liner in its row of the throat
# Rows of the throat on each face, nearest the spine first: (x of the row's first liner, how many it holds).
# The liners in a row are LINER_LANE_PITCH apart and each row sits in the hollows of the one before. The rows
# shorten away from the spine because the ring's edge comes down over them at full wrist pitch, and none
# reaches further towards +X because the pitch sectors sweep there (tests/test_routes.py measures every place).
THROAT_ROWS = ((2.1, 8), (1.05, 7), (-4.2, 2))
ATTIC_STEP = PTFE_TUBE_OD + 0.2  # a liner that turns under another runs straight on this far below the throat first
# Where each liner passes the throat, per face (+1: +Y), found by tools/attic.py and typed here like the coupler's
# pivots: liner -> (its place, counted along THROAT_ROWS from the first row's +X end; how far it runs straight on
# below the throat before it turns). A liner's name is its row on its face from the wrist, its spool's column
# (r: +X, u: -X) and its seat (i: inner, o: outer). tests/test_routes.py holds the table to the tool.
THROAT_PLAN = {
    1: {'0ri': (10, 0.0), '0ro': (1, 2.2), '0ui': (12, 1.1), '0uo': (6, 2.2), '1ri': (15, 0.0), '1ro': (0, 0.0), '1ui': (11, 1.1), '1uo': (7, 1.1), '2ri': (16, 0.0), '2ro': (8, 0.0), '2ui': (4, 2.2), '2uo': (14, 0.0), '3ri': (5, 2.2), '3ro': (9, 1.1), '3ui': (2, 2.2), '3uo': (13, 1.1)},
    -1: {'0ri': (15, 0.0), '0ro': (1, 2.2), '0ui': (5, 2.2), '0uo': (6, 2.2), '1ri': (16, 0.0), '1ro': (0, 1.1), '1ui': (10, 1.1), '1uo': (7, 0.0), '2ri': (11, 2.2), '2ro': (8, 0.0), '2ui': (2, 2.2), '2uo': (13, 0.0), '3ri': (12, 1.1), '3ro': (9, 1.1)},
}  # fmt: skip
ROW_COMB_GAP = 0.5  # between a row comb and the servo cutout on each side of it
ROW_COMB_WALL = 2 * NOZZLE  # round a seat in a row comb
ROW_COMB_INNER_X, ROW_COMB_OUTER_X = 2.8, 19.5  # where a row's inner and outer ropes leave its comb, from the forearm's axis
ROW_COMB_SPOOL_GAP = 0.6  # the comb's wall stops this far under the spools' horn face
ROW_COMB_GATE_BY_SIDE = {1: (6.5, 13.5), -1: (5.1, 11.9)}  # per-face gate through the wall on the forearm's axis (dorsal raised +1.4 mm so thumb_cmc_abd extensor clears J01/J02 inner MG90S tab screw heads by >= CLEARANCE; palmar only carries 2 inner-low liners since t3pu is spare, keeping J03/J04 inner sleeves intact; NEON-R17-2)
ROW_COMB_GATE = ROW_COMB_GATE_BY_SIDE[1]
ROW_COMB_GATE_FIT = 0.25  # each side of a liner in a gate (chosen: one perimeter's worth of sag and stringing, more than THROAT_FIT)
LINER_LANE_PITCH = PTFE_TUBE_OD + 0.1  # between two liners that run side by side
# Lanes: where a liner runs past the rows before its own. y is from the spine's mid-plane, on the liner's face.
# A row's inner liners pass each comb on the forearm's axis: the one for the -X spool through the comb's gate
# (LANE_INNER_LOW_Y_BY_SIDE), the one for the +X spool over the comb and the spools (LANE_INNER_HIGH_XY, a row
# towards -X, where the throat is). Each steps to the next slot of its list one row on, so the first slot is the
# one nearest its seat. A row's outer liner keeps one lane all the way, outside the spools and over the servo
# bodies of the other face: LANE_OUTER_XY for a face's second, third and fourth row, x counted from the axis.
# The outer lanes are set across the liners' line of travel over the attic, so that they arrive side by side.
LANE_INNER_LOW_Y_BY_SIDE = {1: (12.2, 10.0, 7.8), -1: (10.6, 8.5, 6.4)}
LANE_INNER_LOW_Y = LANE_INNER_LOW_Y_BY_SIDE[1]
LANE_INNER_SPLIT = 1.3  # a row's two inner liners pass between the spools of the row before one over the other, this far either side of their groove's plane
LANE_INNER_HIGH_XY = ((0.0, 22.30), (-2.1, 22.30), (-4.2, 22.30))
LANE_OUTER_XY = ((26.9, 18.80), (24.8, 23.4), (22.0, 25.0))
PALMAR_ROW0_OUTER_EXIT_Y = -20.4  # palmar tier-0 outer liners (J03/J04) run past J01/J02 palmar bottom (-16.0 mm) at this y before C1 two-arc entry into recessed J03/J04 seats (>= 0.301 mm exact to J01/J02 bodies; NEON-R17-1, NEON-R18-2, OPUS-R18-4)
# Roll base (decisions M14): the MG996R turns the hub, which carries the forearm
ROLL_HUB_T, ROLL_CLEAR = 8.0, 0.3  # hub thickness; radial running clearance in the base bore
ROLL_BASE_WALL, ROLL_BASE_FLOOR = 2.4, 3.0
ROLL_BASE_RIM_DROP = 2.0  # lowers roll_base top rim to FOREARM_END_Z - 2.0 so rotating radial M3 x 6 roll_hub heads clear by >= 2.00 mm at M3_HEAD_D=6.0 and >= 1.70 mm at -0.30 mm MG996R tolerance (NEON-R16-2)
MG996R_HORN_D, MG996R_HORN_T = 22.0, 2.5  # stock round horn (nominal, measure yours)
MG996R_HORN_SCREW_PCD, MG996R_HORN_SCREW_PILOT = 14.0, 1.8
MG996R_POST_W = 7.0  # posts under the MG996R mounting tabs
# Roll joint (decisions M17): the hub goes on the servo first, with the horn's centre screw fitted from
# above. Four posts on the hub then stand inside the shells' proximal end, and one M3 screw through
# each shell wall goes radially into an insert in a post.
HUB_POST_DEPTH, HUB_POST_HALF_W, HUB_POST_FIT = 7.0, 5.0, 0.1  # post, radial and tangential; gap to the shell wall. Height: SHELL_BOSS_LEN
# Spool windows (decisions M17): one opening per servo row in each shell, over the row's spools: this far
# past the tendon pitch circle across the forearm, this far past the spool's rim along it, and stopping
# this far from the shell's ends.
SHELL_WINDOW_SIDE, SHELL_WINDOW_REACH, SHELL_WINDOW_RIM = 1.0, 5.0, 3.0
MG90S_WINDOW_SIDE = 3.5  # wider lateral window margin past MG90S spool PCD (half = 21.5 mm -> 43 x 27 mm windows) so Knipex 34 22 130 / 35 22 115 jaws clear bolted shells by >= CLEARANCE (0.30 mm) across +/-9 deg spline step (NEON-R7-2, OPUS-R7-4)
MG90S_WINDOW_REACH = 4.5  # axial margin past MG90S spool flange (43 x 27 mm windows), keeping >= 4.20 mm bridges at SERVO_TIER_PITCH = 31.8 mm while wrist windows keep SHELL_WINDOW_REACH = 5.0 mm (NEON-R18-1)
# Clock spring (decisions E7, E10). Only the 17 servo signals cross the roll joint on the ribbon: two layers of
# 1.27 mm ribbon stacked face to face, RIBBON_LAYER_CONDUCTORS wide, wound in the roll base between the hub's
# skirt (which turns) and the base's wall, on a floor ring (roll_coil_floor) that rests on three ledges of the
# wall. The 5.5 V servo supply crosses beside it on two 16 AWG silicone wires in a free loop inside the skirt.
# Ribbon thickness per layer is nominal (measure yours).
RIBBON_PITCH, RIBBON_LAYER_T, RIBBON_LAYERS, RIBBON_LAYER_CONDUCTORS = 1.27, 0.9, 2, 9
ROLL_HUB_SPIGOT = 10.0  # the hub reaches this far down round the horn, so the roll servo and its tab screws sit lower
ROLL_HUB_POCKET_R, ROLL_HUB_SPIGOT_WALL = 10.0, 2.8  # the horn's screws go in from the bottom of this pocket
ROLL_SKIRT_GAP, ROLL_SKIRT_T = 0.5, 1.2  # skirt: clear of the roll servo's farthest body corner; wall
ROLL_COIL_CLEAR = 1.8  # band edge to the hub's underside and to the floor ring, each
ROLL_COIL_FLOOR_T, ROLL_COIL_FLOOR_GAP = 1.6, 3.0  # floor ring; and its height over the tab screws' heads
ROLL_COIL_LEDGE_ANGLES, ROLL_COIL_LEDGE_W = (0.0, 120.0, 240.0), 1.8  # ledges under the ring: never at -X, where the servo's tab reaches r = 38.6
ROLL_BAND_ANGLE, ROLL_BAND_SLOT_R = 20.0, 31.2  # the band leaves the coil through the skirt here and goes up through the hub inside it
ROLL_BAND_SLOT_FIT = 0.4  # each side of the band in its slots
ROLL_POWER_HOLE_D, ROLL_POWER_HOLES = 4.0, ((22.0, 30.0), (22.0, 41.0))  # the two supply wires: (radius, angle) in the hub
SUPPLY_WIRE_OD = 3.2  # 16 AWG silicone wire over its insulation, nominal (measure yours)
BASE_BAND_SLOT_ANGLE = -90.0  # the band's lower lead leaves the base through the wall here, at the coil's height
BASE_CABLE_HOLE_D, BASE_CABLE_HOLE_Z = 10.0, FOREARM_END_Z - 44.0  # supply wires and J18's lead leave through the -Y wall
# The junction in the forearm (decisions E10, E12): two stripboards on the spine's +Y face, strips along the forearm,
# 3 strips across: signal (outboard, cut between every hole), servo +V, servo ground. A 3-pin header in each row from
# the wrist end, and an empty row at the hub end where the supply wires' bared ends start along the +V and ground
# strips. The ulnar board (-X of the yaw servo) carries J01-J13: it stops below the nuts of the ulnar yaw bracket's
# screws. The radial board (+X of it, under the dorsal fork) carries J14-J17. JUNCTION_BOARDS: name, the +V strip's
# x, holes along. JUNCTION_Z0: each board's hub end above the shell's hub end. JUNCTION_STACK off the spine: foam
# tape, a bared 16 AWG supply wire and solder on the copper side, the board, a header's plastic base and a servo
# plug's housing; SERVO_PLUG_W is the plug across its three contacts. Those are typical sizes, not read from a maker:
# measure a header with a plug on a scrap of board (docs/wiring.md section 3.4).
STRIPBOARD_PITCH = 2.54
JUNCTION_STRIPS = 3
JUNCTION_BOARDS = (("ulnar", -18.3, 14), ("radial", 12.5, 5))
JUNCTION_STACK = (1.0, 2.0, 1.6, 2.5, 14.0)
JUNCTION_Z0 = 7.0
SERVO_PLUG_W = 8.0
# The supply pair runs to the ulnar board; near the radial board each wire has a T-splice (a short 16 AWG branch
# soldered onto a window stripped in it, under heat-shrink) up to the radial board (cad/leads.py).
SPLICE_D, SPLICE_LEN = 6.0, 14.0  # the heat-shrunk splice as a cylinder along its wire
# Servo leads (decisions E12, cad/leads.py): flat three-wire leads, nominal section (measure yours). A lead leaves
# its servo's case at the end nearest the output shaft, low on the case: LEAD_EXIT_H above the case's bottom face,
# the route starting LEAD_EXIT_OFF out from the end face. MG90S lead length: sellers give 250 mm (most) and 175 mm
# (AZ-Delivery's data sheet); a lead whose route plus LEAD_SLACK is longer than yours gets a spliced extension.
LEAD_W, LEAD_T = 3.8, 1.3
LEAD_EXIT_OFF = 1.0
MG90S_LEAD_EXIT_H, MG996R_LEAD_EXIT_H = 3.0, 4.0
MG90S_LEAD_LENGTHS = (175.0, 250.0)
MG996R_LEAD_LENGTH = 300.0  # sellers' figure, nominal (measure yours)
LEAD_SLACK = 15.0
LEAD_SPARE_MAX = 40.0  # a lead longer than it needs by more than this is shortened by a splice, not folded away
LEAD_MOVING_GAP = 0.3  # a lead turned on edge still clears every spool, sheave and moving rope by this
LEAD_FILL_MAX = 0.35  # leads, supply wires and band at most this share of any free cross-section they run in
LEAD_EXTENSION_LEN = 300.0  # servo extension lead bought for splicing (bom/bom.csv)
BAND_PACKING = 0.6  # the band's conductors, peeled apart above the hub, fill this much of a round bundle
FASTENER_ENVELOPE_D, FASTENER_ENVELOPE_Y = 6.6, 8.0  # an M3 head or nut on either face of a spine hole, as a cylinder
BASE_MOUNT_R, BASE_MOUNT_D, BASE_MOUNT_ANGLES = 36.0, 4.4, (45.0, 135.0, 225.0, 315.0)  # M4 square pattern to the bench, clear of the 0/120/240 deg floor-ring ledges (NEON-R16-3)
# Bench supply (decisions E6): Mean Well LRS-200-5, L x W x H from LRS-200-SPEC (2025-09-12, case 207,
# tolerance +/-1 mm), read 2026-11-21. It lies flat on the bench on the cable-hole (-Y) side of the
# roll base, long side across X, this far from the base wall so the leads can leave the hole and bend.
PSU_SIZE = (215.0, 115.0, 30.0)
PSU_BENCH_GAP = 30.0

# --- Servos (decisions M2; nominal, measure yours) ----------------------------------


@dataclass(frozen=True)
class ServoSize:
    length: float  # body, along the tab axis
    width: float
    height: float  # bottom to top of gear tower, horn excluded
    tab_span: float  # tip to tip across the mounting tabs
    tab_thickness: float
    tab_height: float  # bottom of body to underside of tabs
    hole_spacing: float  # mounting-hole centres along the tab axis
    hole_d: float
    shaft_offset: float  # shaft centre from the near body end


MG90S = ServoSize(22.8, 12.2, 28.5, 32.5, 2.5, 18.0, 27.8, 2.2, 5.9)
MG996R = ServoSize(40.7, 19.7, 42.9, 54.0, 2.5, 28.0, 49.5, 4.5, 10.0)
SPOOL_HEIGHT = 7.0  # two grooves (flexor, extensor) plus flanges
SPOOL_FLANGE_D = SERVO_SPOOL_PCD + 4.0

# --- Electronics mounts -------------------------------------------------------------
PICO_SIZE, PICO_HOLES = (51.0, 21.0), (47.0, 11.4)
PCA9685_SIZE, PCA9685_HOLES = (62.5, 25.4), (56.0, 19.0)

# --- Backlash spring (decisions M4, M19) ----------------------------------------------
# Century Spring 5406 music-wire extension spring with full loop ends, mwcomponents.com/shop/5406cs,
# read 2026-11-21: outside diameter, free length, rate (N/mm), initial tension (N), suggested maximum
# deflection, suggested maximum load (N). The page does not say whether the length is over the loops.
SPRING_PART = "Century Spring 5406"
SPRING_OD, SPRING_FREE_LENGTH, SPRING_RATE, SPRING_INITIAL_N = 3.18, 12.7, 0.63, 1.07
SPRING_MAX_DEFLECTION, SPRING_MAX_LOAD_N = 10.67, 8.0
SPRING_LOOP = 6.0  # rope loop and its #2 crimp tube at each end of the spring (chosen)

# --- Sensor pockets (spec 3, item 5) -------------------------------------------------
MAGNET_POCKET_D, MAGNET_POCKET_DEPTH = 4.0 + 0.1, 2.0 + 0.1  # 4x2 mm diametric magnet

# --- Joints (spec section 4.2) -----------------------------------------------------


@dataclass(frozen=True)
class Joint:
    code: str  # J01..J18
    name: str
    servo: str  # "MG90S" or "MG996R"
    lo: float  # joint-space limits, degrees
    hi: float
    home: float
    board: int  # PCA9685 index: 0 -> 0x40, 1 -> 0x41 (decisions E1)
    channel: int
    ratio: float = 1.0  # servo degrees per joint degree: tendon moment arm / spool radius (decisions L3)
    turn: int = 0  # which way its servo's horn turns as the angle rises, seen from the horn: +1 counter-clockwise, -1 clockwise (decisions E9)
    cross: float = 0.0  # servo degrees per degree of cross_from, signed: CROSS_RATIOS (decisions L5)
    cross_from: str = ""  # the flex joint this joint's tendon pair crosses before its own, "" for none

    @property
    def sign(self) -> int:
        """+1 if a rising joint angle needs a longer pulse, -1 if a shorter one: the turn its horn has to make, against
        the turn its servo model makes for a longer pulse (decisions E9). The firmware and app/sim.py apply it."""
        return self.turn * SERVO_PULSE_TURN[self.servo]


# Joint scale (decisions L3): each ratio is the load model's tendon moment arm over the spool
# radius, tools/loads.py joint_ratio(). The model reads the CAD, so these are typed here and
# tests/test_loads.py fails if one drifts from it. (MCP abduction, MCP flex, PIP flex) per finger.
FINGER_RATIOS = {
    "index": (0.9000, 0.6803, 0.6230),
    "middle": (0.9357, 0.7138, 0.6524),
    "ring": (0.9000, 0.6817, 0.6237),
    "pinky": (0.7571, 0.5859, 0.5352),
}

# Cross term (decisions L5; review 2026-12-01, H1M-1): a chain's second flex pair (each PIP's, the thumb's J15) runs
# through the first phalanx in channels at the first pair's offset, so the first flex joint (the MCP, the thumb's J14)
# winds it on or off by that arm. The firmware adds cross x (that joint's angle - its mid-range) to the second joint's
# servo, so the second joint holds its angle while the first moves. Servo degrees per degree of the first joint, signed:
# tools/loads.py cross_ratio(), typed here like the ratios, and tests/test_loads.py fails if one drifts from the model.
# Negative at the thumb: J14 rises on its extensor (decisions E9), which pays out J15's flexor.
CROSS_RATIOS = {"index": 0.6803, "middle": 0.7138, "ring": 0.6817, "pinky": 0.5859, "thumb": -0.8340}


# Horn turn (decisions E9): which way each joint's servo turns its horn as the joint's angle rises, seen from the
# horn with the shaft pointing at you: +1 counter-clockwise, -1 clockwise. tools/turns.py works each one out from
# the CAD: the tendon the rise takes in, the way its seat in the row comb winds it on, the thumb's gear, the wrist
# ropes, the roll hub. Like the ratios these are typed here, and tests/test_turns.py fails if one differs from the
# model. (MCP abduction, MCP flex, PIP flex) per finger.
FINGER_TURNS = {
    "index": (-1, -1, -1),
    "middle": (-1, 1, -1),
    "ring": (1, 1, 1),
    "pinky": (1, -1, 1),
}


def _finger(code0: int, name: str, abd: float) -> list[Joint]:
    ch = code0 - 1
    r_abd, r_mcp, r_pip = FINGER_RATIOS[name]
    t_abd, t_mcp, t_pip = FINGER_TURNS[name]
    return [
        Joint(f"J{code0:02d}", f"{name}_mcp_abd", "MG90S", -abd, abd, 0.0, 0, ch, r_abd, t_abd),
        Joint(f"J{code0 + 1:02d}", f"{name}_mcp_flex", "MG90S", 0.0, 90.0, 0.0, 0, ch + 1, r_mcp, t_mcp),
        Joint(f"J{code0 + 2:02d}", f"{name}_pip_flex", "MG90S", 0.0, 100.0, 0.0, 0, ch + 2, r_pip, t_pip, CROSS_RATIOS[name], f"{name}_mcp_flex"),
    ]


JOINTS: list[Joint] = [
    *_finger(1, "index", 15.0),
    *_finger(4, "middle", 10.0),
    *_finger(7, "ring", 15.0),
    *_finger(10, "pinky", 20.0),
    Joint("J13", "thumb_cmc_rot", "MG90S", 0.0, 90.0, 0.0, 0, 12, THUMB_GEAR_RATIO, 1),
    Joint("J14", "thumb_cmc_abd", "MG90S", 0.0, 60.0, 0.0, 0, 13, 0.8340, 1),
    Joint("J15", "thumb_mcp_flex", "MG90S", 0.0, 80.0, 0.0, 0, 14, 0.7569, -1, CROSS_RATIOS["thumb"], "thumb_cmc_abd"),
    Joint("J16", "wrist_pitch", "MG996R", -45.0, 45.0, 0.0, 0, 15, 1.7750, -1),  # decisions L2
    Joint("J17", "wrist_yaw", "MG996R", -25.0, 25.0, 0.0, 1, 0, 3.1969, -1),
    Joint("J18", "forearm_roll", "MG996R", -90.0, 90.0, 0.0, 1, 1, 1.0, 1),  # direct drive
]
JOINT_BY_NAME = {j.name: j for j in JOINTS}
THUMB_IP_RATIO = 70.0 / 80.0  # thumb IP coupled to MCP: 80 deg MCP gives 70 deg IP

# Servo pulse mapping (both models): 500..2500 us over 180 deg, centre 1500 us.
SERVO_PULSE_MIN_US, SERVO_PULSE_MAX_US, SERVO_RANGE_DEG = 500, 2500, 180.0
# Which way a servo model's horn turns as its pulse gets longer, seen from the horn with the shaft pointing at
# you: +1 counter-clockwise, -1 clockwise (decisions E9). Not read, and not yet measured. No maker's or seller's
# page read on 2026-11-22 states it: TowerPro's MG90S and MG996R pages and Waveshare's two give no direction,
# Amazon refused the read of the three listings the BOM buys from (HTTP 503) and TinyTronics of its two sheets
# (HTTP 403). So the bench test measures it, once per model, before any spool is fitted (docs/assembly.md
# section 1, guide step 4), and every joint's sign is defined against that measurement. Counter-clockwise is the
# reference the signs are generated with until then. If a model measures clockwise, set its entry to -1 and
# regenerate firmware/config.h: every joint on that model follows, and nothing else changes.
SERVO_PULSE_TURN = {"MG90S": 1, "MG996R": 1}
PWM_FREQUENCY_HZ = 50

# --- Electronics and firmware (decisions E1-E5) ---------------------------------------
FIRMWARE_NAME, FIRMWARE_VERSION = "hand1", "0.1.0"
PCA9685_ADDRESSES = (0x40, 0x41)  # board index 0, 1 (E1)
I2C_SDA_PIN, I2C_SCL_PIN, I2C_HZ = 4, 5, 400_000  # Pico I2C0 on GP4 / GP5 (E1)
PCA_OE_PIN = 6  # PCA9685 OE, active low, 1 kOhm pull-up to 3V3 so outputs are off at boot (E1)
# Servo rail sense (decisions E11): the bus after the switch, through a 10 kOhm over 10 kOhm divider, on GP26 (ADC0,
# Pico pin 31). Below RAIL_MIN_V the rail counts as off: E is refused, and an enabled hand stops with reason "rail".
RAIL_SENSE_PIN, RAIL_DIVIDER, RAIL_MIN_V = 26, 2.0, 4.5
RAIL_LOW_PERIODS = 3  # control periods in a row below RAIL_MIN_V before the stop: a shorter dip is ridden out
SERIAL_BAUD = 115200  # USB CDC (E2)
COMMAND_TIMEOUT_MS = 300  # no valid command or heartbeat for this long: every output off (E3)
WATCHDOG_MS = 1000  # RP2040 hardware watchdog (E3)
SLEW_DEG_PER_S = 360.0  # per-joint rate limit in joint space (E5)
# A trim set while the outputs are on slews in at this many servo degrees per second, and only on a joint whose pose
# has arrived: at 360 it beat E5 on every joint geared below 1:1 and added to a pose move (Neon re-check 2026-12-02,
# hand1-code-4 F1). 60 servo deg/s is at most 112 joint deg/s at the smallest ratio (0.535).
TRIM_SLEW_DEG_PER_S = 60.0
CONTROL_PERIOD_MS = 10  # slew and PWM update period
CAL_TRIM_LIMIT_DEG = 20.0  # largest calibration trim per servo
LINE_MAX_LEN, REPLY_MAX_LEN = 256, 1536  # serial command and reply buffers (bytes)

# --- Load model inputs (tools/loads.py, decisions L1) ---------------------------------
SERVO_BUS_V = 5.5  # LRS-200-5 trimmed to 5.5 V (decisions E6)
# Stall torque (volts, kg*cm), TowerPro datasheets, towerpro.com.tw, read 2026-11-18.
MG90S_STALL_KGCM = ((4.8, 1.8), (6.6, 2.2))
MG996R_STALL_KGCM = ((4.8, 9.4), (6.0, 11.0))
# No-load speed (volts, seconds per 60 degrees), TowerPro product pages, read 2026-11-21:
# towerpro.com.tw/product/mg90s-3/ and towerpro.com.tw/product/mg996r/.
SERVO_S_PER_60DEG = {"MG90S": ((4.8, 0.10), (6.0, 0.08)), "MG996R": ((4.8, 0.19), (6.0, 0.15))}


def _speed_at_bus(table) -> float:
    """No-load speed at the servo bus, degrees per second: a DC motor's speed is linear in
    its voltage, so the speed, not the time, is interpolated between the two page figures."""
    (v0, t0), (v1, t1) = table
    w0, w1 = 60.0 / t0, 60.0 / t1
    return round(w0 + (SERVO_BUS_V - v0) / (v1 - v0) * (w1 - w0), 1)


# Used by the open-loop position estimate, per servo model (decisions E8): 687.5 and 364.9 at 5.5 V.
SERVO_SPEED_DEG_PER_S = {model: _speed_at_bus(table) for model, table in SERVO_S_PER_60DEG.items()}
MG90S_STALL_A = 1.0  # assumed, to be measured on the bench: no sheet for the bought clones was read; clone sheets give 0.70-0.90 A at 6 V (review 2026-12-01, H1E-16)
MG996R_STALL_A = 2.3  # TowerPro MG996R data sheet: "Stall Current 2.5 A (6V)", scaled to the 5.5 V bus. The page's 1400 mA gives no voltage (review 2026-12-01, H1E-08)
SPEC_PEAK_STALL_A = 15.5  # peak dynamic stall with 17 MG90S and one MG996R (spec section 4.3)
# Mean Well LRS-200-5 (decisions E6), LRS-200-SPEC 2025-09-12, read 2026-11-21: rated current and power,
# output adjustment range (volts), mass, and the band of rated power where overload protection trips.
PSU_MODEL = "LRS-200-5"
PSU_RATED_A, PSU_RATED_W = 40.0, 200.0
PSU_ADJUST_V, PSU_MASS_G, PSU_OVERLOAD = (4.5, 5.5), 660.0, (1.10, 1.40)
SUPPLY_MARGIN_MIN = 0.10  # the supply covers every servo stalled at once with at least this much to spare
SUPPLY_FUSE_A = 25.0  # blade fuse in the +V lead: the supply's own overload trip is above what 16 AWG should carry
SPEC_CONTINUOUS_BUS_A = 8.5  # continuous five-finger grasp, low end of spec section 4.3 (8.5-10 A)
# Tendon rope (decisions L4). Minimum breaking strength of 7x7 302/304 stainless miniature cable,
# (diameter in inches, pounds): Loos & Co, "Miniature Stainless Steel Cable Properties",
# loosco.com/cable-properties-2, read 2026-11-21. A rope is rated at the largest row not thicker than it.
ROPE_7X7_BREAK_LB = ((0.018, 35.0), (0.024, 60.0), (0.027, 90.0), (0.031, 130.0), (0.042, 200.0))
TENDON_MIN_SAFETY_FACTOR = 3.0  # rated breaking strength over the tendon's tension at servo stall
PETG_DENSITY, TPU_DENSITY, STEEL_DENSITY, BRASS_DENSITY = 1.27, 1.21, 7.85, 8.5  # g/cm^3; printed parts counted as solid
WRIST_PAYLOAD_G = 200.0  # object held at the fingertips for the wrist check
GRIP_FRICTION = 0.5  # PETG or TPU on a dry object, assumed, not measured

assert len(JOINTS) == 18
assert all(j.turn in (1, -1) and j.ratio > 0 for j in JOINTS) and set(SERVO_PULSE_TURN) == {j.servo for j in JOINTS} and set(SERVO_PULSE_TURN.values()) <= {1, -1}
assert len({(j.board, j.channel) for j in JOINTS}) == 18
