"""Where everything sits: printed parts from cad/kinematics.py at the home pose, and bought
hardware at the positions cad/parameters.py and the CAD modules give. All in the hand frame."""

from __future__ import annotations

import manifold3d
import numpy as np
import trimesh

from cad import forearm as F
from cad import kinematics as K
from cad import parameters as P
from cad import coupler
from cad import routes
from cad import wrist as W
from cad import wrist_bay as WB
from cad.fingers import FINGER_JOINTS, PHALANX_NAMES, tongue_width
from cad.palm import abd_anchor_x, abd_point, knuckle_dims
from cad.thumb import drum_grooves, pinion_origin, rotor_origin, yoke_dims
from tools import loads as L
from tools.guide import data as D
from tools.guide import solids as S
from tools.guide.render import Item, stl

T0 = K.instance_transforms()
LINK0 = K.link_transforms()
INST = {i.name: i for i in K.INSTANCES}
I4 = np.eye(4)
HT = P.PALM_THICKNESS / 2
T2 = F.T2
CHAIN = dict(L.CHAIN_LINKS)  # chain -> its three links, proximal first
STUB_LEN = float(D.doc_num("assembly.md", r"3 mm dowel, cut to (\d+) mm \|"))
WRIST_DOWEL_LEN = float(D.doc_num("assembly.md", r"3 mm dowel cut to (\d+) mm"))
AXLE_LEN = D.bom_number(r"3 x (\d+) mm", r"dowel pin 3 x")  # the gear axles are stock pins, uncut
MG90S_SLOTS = list(zip(K.MG90S_JOINTS, F.slots()))  # (joint, (tier, side, column, z)); the last slot stays empty

FINGER_PARTS = {f: [f"knuckle_{f}", *(f"{f}_{n}" for n in PHALANX_NAMES), f"{f}_coupler", f"{f}_pad"] for f in P.FINGER_NAMES}
THUMB_CHAIN = [f"thumb_{n}" for n in K.THUMB_NAMES] + ["thumb_coupler", "thumb_pad"]
PALM_SIDE = ["palm", "thumb_base", "thumb_pinion", "thumb_rotor", *THUMB_CHAIN] + [p for f in P.FINGER_NAMES for p in FINGER_PARTS[f]]
SHELLS = list(F.shell_pieces_names())  # each shell in two lengths (decisions M22)
SHELL_OF = {side: [n for n in SHELLS if word in n] for side, word in ((1, "dorsal"), (-1, "palmar"))}
BRACKETS = ["wrist_fork_palmar", "wrist_fork_dorsal", "wrist_yaw_bracket_radial", "wrist_yaw_bracket_ulnar"]
SHEAVES = [f"wrist_sheave_{WB.SHEAVE_PLACE[s.name]}" for s in WB.sheaves()]
SPOOLS = [f"spool_{j.code}" for j in P.JOINTS if j.name != "forearm_roll"]


def to(v) -> np.ndarray:
    """Rotation taking local +Z to the direction v."""
    return trimesh.geometry.align_vectors([0.0, 0.0, 1.0], np.asarray(v, dtype=float))


def at(p, v) -> np.ndarray:
    return K.trans(*p) @ to(v)


def part(name: str, cls: str = "old", shift=None, pre=None) -> Item:
    """A printed part at its home pose, optionally moved by `pre` and then shifted."""
    T = T0[name] if pre is None else pre @ T0[name]
    return Item(stl(INST[name].stl), T if shift is None else K.trans(*shift) @ T, cls)


def parts(names, cls: str = "old", shift=None, pre=None) -> list[Item]:
    return [part(n, cls, shift, pre) for n in names]


def hw(placed: list[tuple], cls: str = "metal", shift=None, pre=None) -> list[Item]:
    out = []
    for mesh, T in placed:
        T = T if pre is None else pre @ T
        out.append(Item(mesh, T if shift is None else K.trans(*shift) @ T, cls))
    return out


# --- Hardware positions ------------------------------------------------------------
def joint_bearings(chain: str, i: int) -> list[tuple]:
    """The two MF63ZZ in the tongue of the chain's link i, flanges outwards."""
    half = tongue_width(D.joint_width(chain, i)) / 2
    return [(S.bearing(), LINK0[CHAIN[chain][i]] @ at((s * (half - D.BEARING_SEAT), 0, 0), (s, 0, 0))) for s in (1, -1)]


def joint_dowel(chain: str, i: int) -> list[tuple]:
    """The dowel through the cheeks at joint i, cut to the joint's width."""
    return [(S.dowel(FINGER_JOINTS[i].cheek_bore, D.dowel_len(chain, i)), LINK0[CHAIN[chain][i]] @ to((1, 0, 0)))]


def coupler_dowel(chain: str) -> list[tuple]:
    """The dowel across the distal phalanx that the coupler link ends on."""
    yb, zb = coupler.linkage(chain).b0
    return [(S.dowel(P.PIVOT_PIN_DIAMETER, float(coupler.pin_length(chain))), LINK0[CHAIN[chain][2]] @ K.trans(0, yb, zb) @ to((1, 0, 0)))]


def chain_hardware(chain: str, joints=(0, 1, 2)) -> list[tuple]:
    out = []
    for i in joints:
        out += joint_dowel(chain, i)
        if FINGER_JOINTS[i].pocket_d:
            out += joint_bearings(chain, i)
    return out + (coupler_dowel(chain) if 2 in joints else [])


def stubs(finger: str, sides=(1, -1)) -> list[tuple]:
    x, _, z = abd_point(finger)
    return [(S.dowel(P.ABD_PIN_PRESS, STUB_LEN), at((x, s * (D.STUB_FROM_CENTRE + STUB_LEN / 2), z), (0, 1, 0))) for s in sides]


def palm_inserts_m2() -> list[tuple]:
    return [(S.insert("m2"), at((x, HT - P.PALM_COVER_T, z), (0, 1, 0))) for x, z in P.PALM_COVER_SCREWS]


def palm_inserts_wrist() -> list[tuple]:
    return [(S.insert("m3"), at((x, y, P.WRIST_TO_PALM), (0, 0, -1))) for x, y in P.WRIST_BOLTS]


def palm_inserts_thenar() -> list[tuple]:
    return [(S.insert("m3"), at((P.THUMB_MOUNT_X, P.THENAR_Y1, z), (0, -1, 0))) for z in P.THUMB_MOUNT_Z]


def _screw(key: str) -> trimesh.Trimesh:
    s = D.SCREWS[key]
    return S.screw(s.thread, float(s.length))


def cover_screws() -> list[tuple]:
    return [(_screw("cover"), at((x, HT, z), (0, 1, 0))) for x, z in P.PALM_COVER_SCREWS]


def mount_screws() -> list[tuple]:
    return [(_screw("mount"), at((x, y, W.MOUNT_Z0), (0, 0, -1))) for x, y in P.WRIST_BOLTS]


def thumb_screws() -> list[tuple]:
    return [(_screw("thumb"), at((P.THUMB_MOUNT_X, -HT + P.THUMB_MOUNT_CBORE_DEPTH, z), (0, -1, 0))) for z in P.THUMB_MOUNT_Z]


def gear_axes() -> list[tuple[float, float]]:
    return [rotor_origin()[:2], pinion_origin()[:2]]


def plate_bearings() -> list[tuple]:
    z0, z1 = P.THUMB_PLATE_Z, P.THUMB_PLATE_Z + P.THUMB_PLATE_T
    out = []
    for x, y in gear_axes():
        out.append((S.bearing(), at((x, y, z0 + D.BEARING_SEAT), (0, 0, -1))))
        out.append((S.bearing(), at((x, y, z1 - D.BEARING_SEAT), (0, 0, 1))))
    return out


def gear_axles() -> list[tuple]:
    return [(S.dowel(P.BEARING_AXLE_D, AXLE_LEN), K.trans(x, y, P.THUMB_PLATE_Z + AXLE_LEN / 2)) for x, y in gear_axes()]


RING_AXES = {"pitch": ((1, 0, 0), (-1, 0, 0)), "yaw": ((0, 1, 0), (0, -1, 0))}


def ring_bearings() -> list[tuple]:
    r = W.R_OUT - P.WRIST_SPOT_FACE - D.BEARING_SEAT
    return [(S.bearing(), at(np.array(v) * r, v)) for axis in RING_AXES.values() for v in axis]


def wrist_dowels(axis: str) -> list[tuple]:
    """A pivot dowel per cheek, its outer end flush with the cheek's outer face."""
    r = W.CHEEK_OUT - WRIST_DOWEL_LEN / 2
    return [(S.dowel(P.BEARING_AXLE_D, WRIST_DOWEL_LEN), at(np.array(v) * r, v)) for v in RING_AXES[axis]]


def mg90s() -> list[tuple]:
    return [(S.mg90s(side, col, z), I4) for _, (_, side, col, z) in MG90S_SLOTS]


def wrist_servos() -> list[tuple]:
    """The pitch MG996R across the forearm, then the yaw MG996R along it (decisions M22)."""
    return [(S.wrist_servo(flip, z), I4) for _, flip, z in F.wrist_servos()] + [(S.yaw_servo(), I4)]


def wrist_servo_holes() -> list[tuple[float, float]]:
    s = P.MG996R
    return [
        (-flip * P.WRIST_SERVO_X + d * s.hole_spacing / 2, z + e * P.MG996R_HOLE_PITCH_W / 2)
        for _, flip, z in F.wrist_servos() for d in (1, -1) for e in (1, -1)
    ] + WB.yaw_servo().holes  # fmt: skip


# --- The wrist ropes' sheaves (decisions M22) ----------------------------------------
def sheave_bearings() -> list[tuple]:
    """The MF63ZZ in each sheave: one seated from the side its axle points to, a second from the other side of a double sheave."""
    out = []
    for s in WB.sheaves():
        c, a, seat = s.turn.centre, s.turn.axis, WB.sheave_width(s.bearings) / 2 - D.BEARING_SEAT
        out.append((S.bearing(), at(c + a * seat, a)))
        if s.bearings > 1:
            out.append((S.bearing(), at(c - a * seat, -a)))
    return out


def sheave_dowels() -> list[tuple]:
    return [(S.dowel(P.BEARING_AXLE_D, s.dowel_length), at(s.turn.centre, s.turn.axis)) for s in WB.sheaves()]


def fork_bolts() -> list[tuple]:
    return [(_screw("fork"), at((x, T2 + P.WRIST_FORK_PAD_T, z), (0, 1, 0))) for x, z in WB.cross_bolts()]


def fork_nuts() -> list[tuple]:
    return [(S.nut(), at((x, -(T2 + P.WRIST_FORK_PAD_T), z), (0, -1, 0))) for x, z in WB.cross_bolts()]


def _bracket_points() -> list[np.ndarray]:
    return [q for sx in (1, -1) for q in WB.yaw_bracket_screws(sx)]


def bracket_inserts() -> list[tuple]:
    return [(S.insert("m3"), at((q[0], -T2, q[2]), (0, 1, 0))) for q in _bracket_points()]


def bracket_screws() -> list[tuple]:
    return [(_screw("yaw_bracket"), at((q[0], T2, q[2]), (0, 1, 0))) for q in _bracket_points()]


def wrist_ropes() -> dict[str, np.ndarray]:
    """Each wrist rope's centreline in the forearm, from under the wrist base to its spool."""
    out = {}
    for name, r in WB.ropes().items():
        pts = r.points()
        d = (pts[1] - pts[0]) / np.linalg.norm(pts[1] - pts[0])
        out[name] = np.array([pts[0] + d * ((W.BASE_Z0 - pts[0][2]) / d[2]), *pts[1:]])
    return out


def wrist_servo_screws() -> list[tuple]:
    return [(_screw("wrist_servo"), at((x, T2 + P.MG996R.tab_thickness, z), (0, 1, 0))) for x, z in wrist_servo_holes()]


def wrist_servo_nuts() -> list[tuple]:
    return [(S.nut(), at((x, -T2, z), (0, -1, 0))) for x, z in wrist_servo_holes()]


def ear_points() -> list[tuple[float, float]]:
    return [(sx * P.SHELL_EAR_BOLT_X, ez) for ez in P.SHELL_EAR_Z for sx in (1, -1)]


def ear_screws() -> list[tuple]:
    return [(_screw("ear"), at((x, T2 + P.SHELL_EAR_T, z), (0, 1, 0))) for x, z in ear_points()]


def ear_nuts() -> list[tuple]:
    return [(S.nut(), at((x, -(T2 + P.SHELL_EAR_T), z), (0, 1, 0))) for x, z in ear_points()]


def shell_inserts(side: int) -> list[tuple]:
    """The inserts at the wrist end of a shell. The other end is held by the hub's posts."""
    return [(S.insert("m3"), at((x, y, F.Z_TOP), (0, 0, 1))) for x, y in F.end_boss_xy() if y * side > 0]


def _radial(angle: float, r: float) -> tuple[np.ndarray, np.ndarray]:
    v = np.array((np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0.0))
    return v * r + (0, 0, F.HUB_SCREW_Z), v


def hub_inserts() -> list[tuple]:
    return [(S.insert("m3"), at(*_radial(a, F.R_IN - P.HUB_POST_FIT))) for a in F.boss_angles()]


def base_screws() -> list[tuple]:
    return [(_screw("base"), at((x, y, W.BASE_Z1), (0, 0, 1))) for x, y in F.end_boss_xy()]


def hub_screws() -> list[tuple]:
    """One screw through each shell wall, radially, into a post of the hub."""
    return [(_screw("hub"), at(*_radial(a, F.R_OUT))) for a in F.boss_angles()]


def post_inserts() -> list[tuple]:
    return [(S.insert("m3"), at((x, y, F.MG996R_TAB_Z), (0, 0, 1))) for x, y in F.roll_servo_holes()]


def roll_servo_screws() -> list[tuple]:
    return [(_screw("roll_servo"), at((x, y, F.MG996R_TAB_Z + P.MG996R.tab_thickness), (0, 0, 1))) for x, y in F.roll_servo_holes()]


def bench_screws() -> list[tuple]:
    """Four M4 x 20 bench bolts seated on the roll base floor at BASE_MOUNT_ANGLES (NEON-R16-3)."""
    return [
        (_screw("bench"), at((P.BASE_MOUNT_R * np.cos(np.radians(a)), P.BASE_MOUNT_R * np.sin(np.radians(a)), F.FLOOR_Z), (0, 0, 1)))
        for a in P.BASE_MOUNT_ANGLES
    ]


# --- Tendon paths (model points along the channels the CAD cuts) -------------------
def _in(link: str, pts) -> np.ndarray:
    return trimesh.transform_points(np.asarray(pts, dtype=float), LINK0[link])


def finger_tendons(f: str) -> dict[str, list[np.ndarray]]:
    """Per joint, the two tendons of its pair as points in the hand frame, anchor first.
    Flex pairs: [extensor (dorsal, +Y), flexor (palmar, -Y)]. Chain 'thumb' works too."""
    links = CHAIN[f]
    x = P.TENDON_PAIR_X
    y0, y1 = L.channel_offset_mm(f, 0), L.channel_offset_mm(f, 1)
    e0, e1 = D.body_end(f, 0), D.body_end(f, 1)
    s0, s1 = D.channel_start(0), D.channel_start(1)
    seat = P.FERRULE_POCKET_DEPTH
    first = [_in(links[0], [(x, s * y0, e0 - seat), (x, s * y0, s0)]) for s in (1, -1)]
    second = [
        np.vstack([_in(links[1], [(-x, s * y1, e1 - seat), (-x, s * y1, s1)]), _in(links[0], [(-x, s * y0, e0), (-x, s * y0, s0)])])
        for s in (1, -1)
    ]
    return {"first": first, "second": second}


def knuckle_tendons(f: str) -> dict[str, list[np.ndarray]]:
    """Abduction pair in the knuckle block, and where the four flex tendons cross the
    abduction axis through the block's window."""
    w, _, z_end = knuckle_dims(f)
    a = P.KNUCKLE_ABD_TO_FLEX
    back = -a - w / 2 - 1.0
    ax = abd_anchor_x(f)
    link = f"{f}_knuckle"
    abd = [_in(link, [(s * ax, 0, z_end - P.FERRULE_POCKET_DEPTH), (s * ax, 0, back)]) for s in (1, -1)]
    gap = P.NEUTRAL_AXIS_GAP / 4
    y0, s0 = L.channel_offset_mm(f, 0), D.channel_start(0)
    window = [
        _in(link, [(sx * P.TENDON_PAIR_X, sy * y0, s0), (sx * P.TENDON_PAIR_X, sy * gap, -a), (sx * P.TENDON_PAIR_X, sy * gap, back)])
        for sx in (1, -1) for sy in (1, -1)
    ]  # fmt: skip
    return {"abd": abd, "window": window}


def yoke_bores() -> list[np.ndarray]:
    """The four tendon bores through the thumb rotor's yoke, in the hand frame."""
    _, t, z_end, _ = yoke_dims()
    y = t / 2 - P.MIN_WALL - P.TENDON_BORE / 2
    M = LINK0["thumb_rotor"] @ K.PLACE_YOKE
    return [
        trimesh.transform_points(np.array([(sx * P.TENDON_PAIR_X, sy * y, z_end), (sx * P.TENDON_PAIR_X, sy * y, -6.0)]), M)
        for sx in (1, -1) for sy in (1, -1)
    ]  # fmt: skip


def sliced(name: str, origin, normal, cls: str = "ghost") -> Item:
    """A printed part at home with everything on the far side of a plane cut away, so a picture
    can show one corner of it. The plane is in the hand frame; `normal` points at what is kept."""
    T = T0[name]
    inv = np.linalg.inv(T)
    o = trimesh.transform_points([origin], inv)[0]
    n = inv[:3, :3] @ np.asarray(normal, dtype=float)
    mesh = stl(INST[name].stl)
    solid = manifold3d.Manifold(manifold3d.Mesh(vert_properties=np.asarray(mesh.vertices, dtype=np.float32), tri_verts=np.asarray(mesh.faces, dtype=np.uint32)))
    kept = solid.trim_by_plane(tuple(float(v) for v in n), float(n @ o)).to_mesh()
    return Item(trimesh.Trimesh(np.asarray(kept.vert_properties)[:, :3], np.asarray(kept.tri_verts)), T, cls)


def thumb_rot_routes() -> list[routes.Route]:
    """The J13 pair at home, from cad/routes.py: the turns on the drum, the bare run into the
    palm's floor, and the liner as far as the wrist tunnel's exit."""
    return routes.thumb_rot_routes()


_ROUTES: list[routes.Route] = []


def all_routes() -> list[routes.Route]:
    """Every finger and thumb rope at home, from cad/routes.py."""
    if not _ROUTES:
        _ROUTES.extend(routes.routes())
    return _ROUTES


def is_inner(r: routes.Route) -> bool:
    """Whether the rope takes its spool's inner seat: a joint's first tendon does."""
    return r.name.split(" ", 1)[1] == routes.tendon_names(r.joint)[0]


def route_side(r: routes.Route) -> int:
    """The spine face a rope's spool is on: +1 is +Y."""
    return 1 if r.liner[-1][1] > 0 else -1


def forearm_run(r: routes.Route) -> np.ndarray:
    """A rope's liner from the top of the throat to its seat."""
    return r.liner[r.forearm_from :]


def gimbal_span(r: routes.Route) -> np.ndarray:
    """A rope's liner from the wrist tunnel's exit to the top of the throat."""
    return r.liner[r.gimbal_from : r.forearm_from + 1]


def palm_run(r: routes.Route) -> np.ndarray:
    """A J13 liner from its seat in the palm to the wrist tunnel's exit."""
    return r.liner[: r.gimbal_from + 1]


def pitch_tendons() -> list[np.ndarray]:
    """J16 pair on the ring at home: crimp seat in the lug, along the sector's groove, then
    straight down to the liner hole in the wrist base."""
    _, a_anchor, a1 = P.WRIST_SECTOR_DEG
    xc, r = P.WRIST_PITCH_ANCHOR_X, W.SECTOR_R
    t = np.radians(a_anchor)
    end = r * np.tan(np.radians(a1 - a_anchor))
    out = []
    for s in (1, -1):
        seat = (xc, s * r * np.cos(t) - s * np.sin(t) * end, r * np.sin(t) + np.cos(t) * end)
        arc = [(xc, s * r * np.cos(a), r * np.sin(a)) for a in np.radians(np.linspace(a_anchor, 0.0, 12))]
        d = _lean("P+" if s > 0 else "P-")
        out.append(np.array([seat, *arc, np.array((xc, s * r, 0.0)) + d * ((W.BASE_Z0 - 14.0) / d[2])]))
    return out


def _lean(rope: str) -> np.ndarray:
    """The way a wrist rope runs from the wrist down the forearm: its liner's hole in the wrist base leans with it (decisions M22)."""
    a, b = WB.ropes()[rope].runs()[0]
    return (b - a) / np.linalg.norm(b - a)


def yaw_tendons() -> list[np.ndarray]:
    """J17 pair at home: crimp pocket on top of the hand-mount ear, down through the ear, to
    the eyelet lug on the pitch axis, then down the liner through the wrist base."""
    top = P.WRIST_TO_PALM - P.WRIST_FERRULE_SEAT_DEPTH
    return [
        np.array([(ax, 0, top), (ax, 0, W.EAR_Z0), (ex, 0, P.WRIST_YAW_LUG_R), (ex, 0, 0), np.array((ex, 0, 0.0)) + _lean(rope) * ((W.BASE_Z0 - 14.0) / _lean(rope)[2])])
        for (ax, _), (ex, _), rope in zip(W.yaw_anchor_xy(), W.yaw_eyelet_xy(), ("Y+", "Y-"))
    ]


# --- Rope lengths (decisions M21, M22) ------------------------------------------------
def _run(*runs) -> float:
    """Length of one line through every point of `runs`, in order."""
    return routes.length(np.vstack([np.atleast_2d(np.asarray(r, dtype=float)) for r in runs]))


def tendon_length(joint: str, i: int, turns: float) -> float:
    """Tendon i of an MG90S joint from its anchor to its spool with the hand at home, mm: its channel in the hand,
    its liner as fitted (the liner's cut length less what is trimmed off at the hand), the bare run from the row
    comb to the spool and `turns` round the spool."""
    r = next(r for r in all_routes() if r.name == f"{joint} {routes.tendon_names(joint)[i]}")
    chain, short = joint.split("_", 1)
    if joint == "thumb_cmc_rot":  # the route has it all: the drum, the bare run into the palm's floor, the liner
        hand = _run(r.wraps[0]) + _run(r.bares[0])
    elif chain == "thumb":  # down its phalanx and the nearest bore of the rotor's yoke, where its liner starts
        pts = finger_tendons("thumb")["first" if short == "cmc_abd" else "second"][i]
        bore = min(yoke_bores(), key=lambda b: float(np.linalg.norm(b[0] - pts[-1])))
        hand = _run(pts, bore)
    else:
        if short == "mcp_abd":
            pts = knuckle_tendons(chain)["abd"][i]
        else:
            first = short == "mcp_flex"
            pts = np.vstack([finger_tendons(chain)["first" if first else "second"][i], knuckle_tendons(chain)["window"][(0 if first else 2) + i]])
        seat, block = L.palm_rope(chain, short, routes.tendon_names(joint)[i])
        hand = _run(pts, block, seat)
    spool = _run(r.bares[-1]) + turns * np.pi * P.SERVO_SPOOL_PCD
    return float(hand + routes.liner_cut(r) - P.LINER_TRIM + spool)


def wrist_rope_length(name: str, turns: float) -> float:
    """A wrist rope ('P+', 'P-', 'Y+', 'Y-') from its crimp at the hand to its spool with the wrist straight, mm:
    over its sector or through its ear and eyelet, round its sheaves (cad/wrist_bay.py) and `turns` round its spool."""
    rope = WB.ropes()[name]
    k = 0 if name.endswith("+") else 1
    at_hand = (pitch_tendons() if rope.joint == "wrist_pitch" else yaw_tendons())[k][:-1]  # its last point is below the base: the rope's own run has that
    return float(_run(at_hand) + _run(rope.points()) + turns * np.pi * P.WRIST_SPOOL_PCD[rope.joint])


def wrist_liner_length(name: str) -> float:
    """A wrist rope's liner, mm: a guide glued in its leaning hole, from the top of the wrist base's flange (a pitch
    rope) or from the pitch axis inside the eyelet lug (a yaw rope) to WRIST_LINER_TAIL below the flange."""
    a, b = WB.ropes()[name].runs()[0]
    lean = abs(float((b - a)[2])) / float(np.linalg.norm(b - a))
    top = W.BASE_Z1 if WB.JOINT_OF[name] == "wrist_pitch" else 0.0
    return (top - W.BASE_Z0 + P.WRIST_LINER_TAIL) / lean


def spool_grooves(joint: str) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """(horn-face frame, groove circles, crimp seat points) of a joint's spool in the hand frame."""
    name = f"spool_{P.JOINT_BY_NAME[joint].code}"
    M = T0[name]
    if joint in P.WRIST_SPOOL_PCD:
        r, zs = P.WRIST_SPOOL_PCD[joint] / 2, F.wrist_spool_groove_z(joint)
    else:
        r, zs = P.SERVO_SPOOL_PCD / 2, (P.SPOOL_HEIGHT / 3, 2 * P.SPOOL_HEIGHT / 3)
    ang = np.radians(np.linspace(0, 360, 49))
    circles = [trimesh.transform_points(np.stack([r * np.cos(ang), r * np.sin(ang), np.full_like(ang, z)], axis=1), M) for z in zs]
    if joint in P.WRIST_SPOOL_PCD:
        anchors = F.wrist_spool_anchors(joint)
        seats = [trimesh.transform_points(np.array([anc["seat"]]), M)[0] for anc in anchors]
    else:
        _, side, col, _ = next(slot for j, slot in MG90S_SLOTS if j.name == joint)
        anchors = F.servo_spool_anchors(F.servo_spool_parity(side, col))
        seats = [trimesh.transform_points(np.array([anc["seat"]]), M)[0] for anc in anchors]
    return M, circles, seats


# --- Rays against the STLs ---------------------------------------------------------
def ray_hits(part: str, a, b, beyond: float = 0.0) -> np.ndarray:
    """Distances from a, along a to b and `beyond` mm past b, at which the line meets the
    part's STL at the home pose (Moeller-Trumbore on every triangle)."""
    mesh = stl(INST[part].stl)
    tri = trimesh.transform_points(mesh.vertices, T0[part])[mesh.faces]
    o = np.asarray(a, dtype=float)
    d = np.asarray(b, dtype=float) - o
    length = float(np.linalg.norm(d))
    d = d / length
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(d, e2)
    det = (e1 * h).sum(axis=1)
    ok = np.abs(det) > 1e-12
    f = 1.0 / np.where(ok, det, 1.0)
    s = o - tri[:, 0]
    u = f * (s * h).sum(axis=1)
    q = np.cross(s, e1)
    v = f * (q @ d)
    t = f * (q * e2).sum(axis=1)
    return np.unique(np.round(t[ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < length + beyond)], 3))


def yoke_bore_walls() -> list[float]:
    """For each tendon bore through the thumb rotor's yoke: the printed material, in mm, that
    closes its lower end in the STL. Zero means the bore is open."""
    out = []
    for top, end in yoke_bores():
        hits = ray_hits("thumb_rotor", top + (top - end) / np.linalg.norm(top - end) * 3.0, end, beyond=30.0)
        out.append(float(hits[1] - hits[0]) if len(hits) >= 2 else 0.0)
    return out
