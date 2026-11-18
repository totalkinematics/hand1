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
MIN_WALL = 1.6  # four perimeters at 0.4 mm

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
FINGER_PAD_THICKNESS = 1.6  # TPU fingertip pad

# Knuckle (MCP flex axis) positions on the palm, (x, z) in the hand frame. Middle is
# the most distal; the others step back like a human hand (decisions M6).
WRIST_TO_PALM = 26.0  # gimbal centre to the palm's proximal face
MCP_INSET = 2.0  # MCP axis this far inside the palm's distal edge; knuckle heads stand proud (decisions M9)
MCP_X = {"index": 31.5, "middle": 10.5, "ring": -10.5, "pinky": -31.0}
MCP_Z_STEP = {"index": -3.0, "middle": 0.0, "ring": -4.0, "pinky": -12.0}
MCP_Y = 0.0  # knuckles on the palm mid-plane
# Resting fan: abduction zero rotates each finger about +Y by this much (decisions M6).
FINGER_FAN_DEG = {"index": 11.0, "middle": 0.0, "ring": -11.0, "pinky": -27.0}

# Knuckle block: carries the abduction pivot (about Y) and the MCP flex axle (about X).
KNUCKLE_ABD_TO_FLEX = 13.0  # abduction axis this far proximal of the flex axis (decisions M11)
PIP_DIP_RATIO = 0.7  # 4-bar coupling: DIP = 0.7 x PIP (decisions M5)

# Finger joints (decisions M10). KNUCKLE_GAP is per side and holds the bearing flange.
CHEEK_WALL = 2.5  # fork cheek thickness along X
FINGER_CORNER_R = 3.0  # corner radius of the phalanx cross-section
FINGERTIP_FILLET = 2.5
TONGUE_R_BEARING = BEARING_POCKET_D / 2 + 1.25  # tongue radius at MCP and PIP (MF63ZZ)
TONGUE_R_PIN = PIN_BORE / 2 + 2.0  # tongue radius at the DIP (2 mm dowel)
AXLE_CLEAR_BORE = BEARING_AXLE_D + 2 * CLEARANCE  # 3 mm axle clears the tongue web
TENDON_PAIR_X = 1.6  # tendon channels sit at x = +/- this in each phalanx
FERRULE_POCKET_D, FERRULE_POCKET_DEPTH = 2.0, 3.0  # crimp ferrule seat at a tendon anchor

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
THUMB_MOUNT_X, THUMB_MOUNT_Z = 38.0, (38.0, 62.0)  # M3 inserts in the pocket roof
WRIST_BOLTS = ((20.0, 7.0), (20.0, -7.0), (-20.0, 7.0), (-20.0, -7.0))  # (x, y), M3, proximal face

# --- Thumb (decisions M12) -----------------------------------------------------------
THUMB_AXIS_XY = (34.0, -25.0)  # opposition (turret) axis, parallel to +Z, under the thenar pocket
THUMB_PLATE_Z, THUMB_PLATE_T = 28.0, 6.0  # gear plate bottom z and thickness (two MF63ZZ per axle)
THUMB_PLATE_WALL = 2.5  # plate material around each bearing pocket
THUMB_STACK_GAP = 1.0  # axial gap between plate, drum layer and gear layer
THUMB_DRUM_H = 7.0  # tendon drum on the pinion: two grooves at SERVO_SPOOL_PCD
THUMB_GEAR_FACE_W = 5.0
THUMB_GEAR_PRESSURE_DEG, THUMB_GEAR_BACKLASH = 20.0, 0.15  # backlash in mm at the pitch circle
THUMB_GEAR_RATIO = THUMB_DRIVEN_TEETH / THUMB_PINION_TEETH  # 1.5
THUMB_GEAR_CENTRES = THUMB_GEAR_MODULE * (THUMB_PINION_TEETH + THUMB_DRIVEN_TEETH) / 2
THUMB_HUB_R, THUMB_HUB_LEN = 6.0, 10.0  # rotor hub radius; hub length above the gear
THUMB_YOKE_DEG = 80.0  # CMC yoke arm tilt from +Z towards +X at J13 = 0
THUMB_YOKE_ARM = 6.0  # yoke body length before the CMC cheeks
THUMB_SPLAY_MIN_DEG = 15.0  # metacarpal splay from +Z at J14 = 0; J14 = 60 gives 75

# --- Wrist and forearm -------------------------------------------------------------
WRIST_RING_WIDTH = 10.0  # axial width of the gimbal ring
WRIST_RING_WALL = 4.0
# Gimbal (decisions M13): forearm base -> pitch J16 (about X) -> ring -> yaw J17 (about Y) -> hand mount
WRIST_CHEEK_T, WRIST_CHEEK_R = 4.0, 6.0  # pivot cheek thickness and boss radius
WRIST_BOSS_INNER_R = 17.0  # ring pivot bosses run inwards to this radius (3x14 mm dowels)
WRIST_SPOT_FACE = 0.4  # flat seat for the bearing flange on the ring's outer face
WRIST_MOUNT_T, WRIST_MOUNT_HALF_X = 4.0, 24.0  # hand-mount plate under the palm's proximal face
WRIST_BASE_T, WRIST_BASE_BORE = 4.0, 40.0  # forearm-base flange at FOREARM_START_Z, central bore
WRIST_BASE_BOLT_R, WRIST_BASE_BOLT_N = 33.0, 4  # M3 bolts into the forearm at 45 deg + k * 90 deg
WRIST_TENDON_R, WRIST_PITCH_ANCHOR_X = 22.0, 7.0  # pitch tendons anchor on the ring at (7, +/-20.9)
WRIST_YAW_ANCHOR_X = 12.0  # yaw tendons anchor on the hand mount at (+/-12, 0), on the pitch axis line
FOREARM_WALL = 2.4
FOREARM_SPLIT = 2  # shell printed as two half-shells (dorsal, palmar)
FOREARM_START_Z = -WRIST_TO_PALM  # distal end of the forearm envelope
SPINE_THICKNESS = 4.0  # central servo spine plate, in the XZ plane
SERVO_TIERS, SERVO_LAYERS_PER_SIDE = 5, 2  # 5 x 2 x 2 = 20 slots (decisions M3)
SERVO_TIER_PITCH = 34.0
FOREARM_BASE_LENGTH = 60.0  # MG996R roll housing below the forearm envelope
FOREARM_BASE_DIAMETER = 86.0
RIBBON_SPRING_TURNS = 1.5  # flat ribbon clock spring through the roll joint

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
    ratio: float = 1.0  # servo degrees per joint degree (thumb gear: 1.5)


def _finger(code0: int, name: str, abd: float) -> list[Joint]:
    ch = code0 - 1
    return [
        Joint(f"J{code0:02d}", f"{name}_mcp_abd", "MG90S", -abd, abd, 0.0, 0, ch),
        Joint(f"J{code0 + 1:02d}", f"{name}_mcp_flex", "MG90S", 0.0, 90.0, 0.0, 0, ch + 1),
        Joint(f"J{code0 + 2:02d}", f"{name}_pip_flex", "MG90S", 0.0, 100.0, 0.0, 0, ch + 2),
    ]


JOINTS: list[Joint] = [
    *_finger(1, "index", 15.0),
    *_finger(4, "middle", 10.0),
    *_finger(7, "ring", 15.0),
    *_finger(10, "pinky", 20.0),
    Joint("J13", "thumb_cmc_rot", "MG90S", 0.0, 90.0, 0.0, 0, 12, THUMB_GEAR_RATIO),
    Joint("J14", "thumb_cmc_abd", "MG90S", 0.0, 60.0, 0.0, 0, 13),
    Joint("J15", "thumb_mcp_flex", "MG90S", 0.0, 80.0, 0.0, 0, 14),
    Joint("J16", "wrist_pitch", "MG90S", -45.0, 45.0, 0.0, 0, 15),
    Joint("J17", "wrist_yaw", "MG90S", -25.0, 25.0, 0.0, 1, 0),
    Joint("J18", "forearm_roll", "MG996R", -90.0, 90.0, 0.0, 1, 1),
]
JOINT_BY_NAME = {j.name: j for j in JOINTS}
THUMB_IP_RATIO = 70.0 / 80.0  # thumb IP coupled to MCP: 80 deg MCP gives 70 deg IP

# Servo pulse mapping (both models): 500..2500 us over 180 deg, centre 1500 us.
SERVO_PULSE_MIN_US, SERVO_PULSE_MAX_US, SERVO_RANGE_DEG = 500, 2500, 180.0
PWM_FREQUENCY_HZ = 50

assert len(JOINTS) == 18
assert len({(j.board, j.channel) for j in JOINTS}) == 18
