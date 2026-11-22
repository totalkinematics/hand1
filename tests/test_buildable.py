"""Checks that the CAD can be built as the docs describe (decisions M15 to M19).

Each test probes the CAD solids themselves, built fresh here, so removing a feature from the
CAD fails its test without waiting for stl/ to be regenerated. A probe is a solid the size
of the thing that has to fit: a magnet, a liner, a rope, an insert, a tool.
"""

from __future__ import annotations

import csv
import itertools
import math
from pathlib import Path

import cadquery as cq
import numpy as np
import pytest

from cad import coupler, fingers, forearm, palm, thumb
from cad import parameters as P
from cad import wrist as W
from cad.fingers import section
from tools import loads as L

ROOT = Path(__file__).resolve().parents[1]
CHAINS = coupler.CHAINS
HT = P.PALM_THICKNESS / 2
LINER, ROPE = P.PTFE_TUBE_OD / 2, P.TENDON_WIRE_DIAMETER / 2
zcyl = thumb._zcyl
overlap = W._overlap


def names(chain: str) -> tuple[str, str, str]:
    return ("metacarpal", "proximal", "distal") if chain == "thumb" else fingers.PHALANX_NAMES


def inside(wp: cq.Workplane, point: tuple[float, float, float]) -> bool:
    return wp.solids().val().isInside(cq.Vector(*point))


def together(solids: list[cq.Workplane]) -> cq.Workplane:
    """Several probes as one solid, so one boolean checks them all. They must not overlap each other."""
    out = solids[0]
    for s in solids[1:]:
        out = out.union(s)
    return out


def volume(wp: cq.Workplane) -> float:
    return sum(s.Volume() for s in wp.solids().vals())


def ycyl(r: float, x: float, z: float, y0: float, y1: float) -> cq.Workplane:
    """Cylinder along Y at (x, z), from y0 to y1."""
    lo, hi = min(y0, y1), max(y0, y1)
    return cq.Workplane("XZ", origin=(x, lo, z)).circle(r).extrude(-(hi - lo))


@pytest.fixture(scope="module")
def finger_cad() -> dict[str, dict[str, cq.Workplane]]:
    return {c: fingers.finger_parts(c) for c in CHAINS}


@pytest.fixture(scope="module")
def palm_cad() -> dict[str, cq.Workplane]:
    return palm.all_parts()


@pytest.fixture(scope="module")
def thumb_cad() -> dict[str, cq.Workplane]:
    return {"thumb_rotor": thumb.thumb_rotor(), "thumb_base": thumb.thumb_base()}


@pytest.fixture(scope="module")
def forearm_cad() -> dict[str, cq.Workplane]:
    return forearm.all_parts()


@pytest.fixture(scope="module")
def wrist_cad() -> dict[str, cq.Workplane]:
    return W.all_parts()


# --- Fingertip pads (decisions M15) ----------------------------------------------------
@pytest.mark.parametrize("chain", CHAINS)
def test_distal_phalanx_has_a_pad_recess_and_a_pad_that_fills_it(chain: str, finger_cad):
    parts = finger_cad[chain]
    distal, pad = parts[f"{chain}_distal"], parts[f"{chain}_pad"]
    hw, z0, z1 = fingers.pad_span(chain)
    zm = (z0 + z1) / 2
    _, t = section(chain, sum(P.FINGER_LENGTHS[chain][:2]) + zm)
    face, depth = -t / 2, P.FINGER_PAD_THICKNESS
    assert not inside(distal, (0.0, face + depth - 0.1, zm)), "the recess is FINGER_PAD_THICKNESS deep"
    assert inside(distal, (0.0, face + depth + 0.1, zm)), "and no deeper"
    assert not inside(distal, (hw - 0.3, face + depth - 0.3, zm)) and inside(distal, (0.0, face + 0.3, z0 - 0.5))
    assert inside(pad, (0.0, face + depth / 2, zm))
    assert overlap(distal, pad) == pytest.approx(0.0, abs=1e-6)
    recess = fingers._pad(chain, 0.0).val().Volume()
    assert 0.85 * recess < pad.val().Volume() < recess  # the pad fills the recess, less PAD_FIT all round
    assert z0 >= P.COUPLER[chain][3] + P.PIVOT_PIN_DIAMETER / 2 + P.MIN_WALL - 1e-9  # it starts past the coupler's dowel


def test_pads_are_listed_as_tpu_and_everything_else_as_petg():
    with open(ROOT / "stl" / "manifest.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    pads = [r for r in rows if r["part"].endswith("_pad")]
    assert sorted(r["part"] for r in pads) == sorted(f"{c}_pad" for c in CHAINS)
    assert {r["material"] for r in pads} == {P.PAD_MATERIAL} and P.PAD_MATERIAL == "TPU 95A"
    assert {r["material"] for r in rows if r not in pads} == {"PETG"}


# --- Magnet pockets (decisions M15) ----------------------------------------------------
@pytest.mark.parametrize("chain", CHAINS)
def test_first_two_phalanges_carry_a_magnet_pocket(chain: str, finger_cad):
    """A 4 x 2 mm magnet drops into the radial face of each phalanx that a servo drives
    directly, just past its joint: the pocket is exactly MAGNET_POCKET_D x MAGNET_POCKET_DEPTH."""
    assert (P.MAGNET_POCKET_D, P.MAGNET_POCKET_DEPTH) == (4.1, 2.1)
    for i in (0, 1):
        part = finger_cad[chain][f"{chain}_{names(chain)[i]}"]
        x, y, z = fingers.magnet_pocket(chain, i)

        def disc(d: float, x0: float, length: float) -> cq.Workplane:
            return cq.Workplane("YZ", origin=(x0, 0, 0)).center(y, z).circle(d / 2).extrude(length)

        assert overlap(part, disc(4.0, x + 0.05, 2.0)) == pytest.approx(0.0, abs=1e-6), "a 4 x 2 mm magnet fits"
        assert overlap(part, disc(4.0, x - 0.3, 0.2)) > 0.0, "the pocket has a floor at MAGNET_POCKET_DEPTH"
        assert overlap(part, disc(P.MAGNET_POCKET_D + 0.4, x + 0.05, 1.0)) > 0.0, "and is no wider than MAGNET_POCKET_D"
        assert z - P.MAGNET_POCKET_D / 2 >= fingers.FINGER_JOINTS[i].tongue_r + P.CLEARANCE + P.NOZZLE  # clear of the tongue


# --- Rounded palmar faces (decisions M15) ----------------------------------------------
@pytest.mark.parametrize("chain", CHAINS)
def test_palmar_corners_are_rounded_and_the_tendon_band_stays_flat(chain: str, finger_cad):
    lengths = P.FINGER_LENGTHS[chain]
    for i, name in enumerate(names(chain)):
        part = finger_cad[chain][f"{chain}_{name}"]
        z = fingers.FINGER_JOINTS[i].tongue_r + P.CLEARANCE + 1.0  # in the body, before a pad or a magnet pocket
        w, t = section(chain, sum(lengths[:i]) + z)
        d = 0.9  # just inside a FINGER_CORNER_R corner (2.97 mm from its centre), outside the palmar radius
        assert fingers.palmar_radius(w, t) == pytest.approx(P.FINGER_PALMAR_ROUND * w / 2) and fingers.palmar_radius(w, t) > P.FINGER_CORNER_R + 0.5
        assert not inside(part, (-(w / 2 - d), -t / 2 + d, z)), f"{chain}_{name}: the palmar corner is not rounded"
        assert inside(part, (-(w / 2 - 1.2), t / 2 - 1.2, z)), f"{chain}_{name}: the dorsal corner changed"
        band = (1.0 - P.FINGER_PALMAR_ROUND) * w / 2
        assert band >= P.TENDON_PAIR_X + P.TENDON_BORE / 2, "the flat band covers the tendon channels"
        assert inside(part, (-(band - 0.1), -t / 2 + 0.1, z)), "the palmar face is flat over the tendon band"


# --- Palm arch, liner comb and thenar port (decisions M15, M16) --------------------------
def test_palm_has_its_arch_and_keeps_its_floor(palm_cad):
    body = palm_cad["palm"]
    (xc, zc), d, r = palm.arch_centre(), P.PALM_ARCH_DEPTH, P.PALM_ARCH_RADIUS
    assert not inside(body, (xc, -HT + d - 0.1, zc)) and inside(body, (xc, -HT + d + 0.1, zc))
    assert inside(body, (xc + r + 1.0, -HT + 0.1, zc)), "the arch stops at its outline"
    assert P.PALM_CAVITY_FLOOR - d >= P.MIN_WALL  # the cavity floor under the arch
    assert xc + r <= P.THENAR_X0 and xc - r >= -P.PALM_WIDTH / 2  # between the thenar pocket and the ulnar edge
    for f in P.FINGER_NAMES:  # no abduction stub is shortened by it, so the stubs keep one length
        x, _, z = palm.abd_point(f)
        assert math.hypot(x - xc, z - zc) >= r + P.ABD_PIN_PRESS / 2


def test_palm_comb_seats_every_finger_liner(palm_cad):
    body = palm_cad["palm"]
    seats = palm.liner_seats()
    assert len(seats) == 24 == 6 * len(P.FINGER_NAMES) and len(set(seats.values())) == 24
    assert {f for f, _, _ in seats} == set(P.FINGER_NAMES)
    z0, z1 = palm.comb_z()
    assert z1 - z0 == pytest.approx(P.LINER_SEAT_DEPTH + P.LINER_SEAT_FLOOR)
    for a, b in itertools.combinations(seats.values(), 2):
        assert math.dist(a, b) >= P.PTFE_BORE + 2 * P.NOZZLE  # two perimeters between seats
    for key, (x, y) in seats.items():
        assert math.hypot(x, y) <= P.WRIST_TUNNEL_DIAMETER / 2 + P.LINER_SEAT_PITCH, key  # in line with the wrist tunnel
    xy = list(seats.values())
    d = P.LINER_SEAT_DEPTH
    liners = together([zcyl(LINER, z0 - 3.0, z0 + d - 0.05, x, y) for x, y in xy])
    assert overlap(body, liners) == pytest.approx(0.0, abs=1e-6), "a liner does not enter its seat"
    ring = [zcyl(LINER, z0 + d + 0.1, z0 + d + 0.6, x, y).cut(zcyl(P.TENDON_BORE / 2 + 0.25, z0 + d, z0 + d + 1.0, x, y)) for x, y in xy]
    shoulders = together(ring)  # the ring of comb a liner's end bears on, round the flared bore
    assert overlap(body, shoulders) == pytest.approx(volume(shoulders), rel=0.02), "a seat has no shoulder"
    ropes = together([zcyl(ROPE, z0 - 3.0, z1 + 3.0, x, y) for x, y in xy])
    assert overlap(body, ropes) == pytest.approx(0.0, abs=1e-6), "a rope does not pass its seat"
    px, pz = P.THENAR_PORT_XZ
    port = ycyl(P.THENAR_PORT_D / 2 - 0.1, px, pz, -HT - 1.0, -HT + P.PALM_CAVITY_FLOOR + 1.0)
    assert overlap(body, port) == pytest.approx(0.0, abs=1e-6), "thenar port for the thumb's liners"
    assert 4 * math.pi * LINER**2 <= 0.6 * math.pi * (P.THENAR_PORT_D / 2) ** 2  # the four J14 and J15 liners pass it loosely; J13's do not use it (decisions M20)


def test_spine_comb_seats_every_liner_on_its_spools_face(forearm_cad):
    spine = forearm_cad["forearm_spine"]
    seats = forearm.liner_seats()
    joints = [j.name for j in P.JOINTS if j.servo == "MG90S"]
    assert list(seats) == joints + ["spare"]
    for name, (_, side, col, _) in zip(seats, forearm.slots()):
        for x, y in seats[name]:
            assert y * side > forearm.T2 and x * col > 0.0, f"{name}: seat on the wrong side of the spine"
    flat = [xy for pair in seats.values() for xy in pair]
    assert len(set(flat)) == 32
    top, d = forearm.Z_TOP, P.LINER_SEAT_DEPTH
    liners = together([zcyl(LINER, top - d + 0.05, top + 3.0, x, y) for x, y in flat])
    assert overlap(spine, liners) == pytest.approx(0.0, abs=1e-6), "a liner does not enter its seat"
    ring = [zcyl(LINER, top - d - 0.6, top - d - 0.1, x, y).cut(zcyl(P.TENDON_BORE / 2 + 0.25, top - d - 1.0, top - d, x, y)) for x, y in flat]
    shoulders = together(ring)
    assert overlap(spine, shoulders) == pytest.approx(volume(shoulders), rel=0.02), "a seat has no shoulder"
    ropes = together([zcyl(ROPE, top - 12.0, top + 3.0, x, y) for x, y in flat])
    assert overlap(spine, ropes) == pytest.approx(0.0, abs=1e-6), "a rope does not pass its seat"
    hx, hy, length = forearm.comb_block()
    first_servo_top = max(z for _, s, _, z in forearm.slots() if s > 0) + P.MG90S.width / 2
    assert top - length >= first_servo_top + P.CLEARANCE  # the comb ends above the first servo's tabs
    assert math.hypot(hx, hy) <= P.WRIST_BASE_BORE / 2 + 1.0  # and sits under the wrist base's bore


# --- Thumb rotor (decisions M16) ---------------------------------------------------------
def test_every_yoke_tendon_bore_is_open_end_to_end(thumb_cad):
    from tools.guide import scene

    rotor = thumb_cad["thumb_rotor"]
    z_end = thumb.yoke_dims()[2]
    assert len(thumb.yoke_bore_xy()) == 4
    for x, y in thumb.yoke_bore_xy():
        rod = cq.Workplane("XY", origin=(x, y, -40.0)).circle(P.TENDON_BORE / 2 - 0.05).extrude(40.0 + z_end + 3.0)
        assert overlap(rotor, thumb.place_yoke(rod)) == pytest.approx(0.0, abs=1e-6), f"bore at ({x}, {y:.1f}) is blocked"
    assert scene.yoke_bore_walls() == [0.0] * 4, "a ray down a bore meets a closed end in the committed thumb_rotor.stl"


def test_yoke_bores_end_in_liner_seats(thumb_cad):
    rotor = thumb_cad["thumb_rotor"].solids().val()

    def first_inside(x: float, y: float, radius: float, angle: float) -> float:
        """Where a line beside the bore's axis first meets the rotor: 1 mm steps, then bisection."""
        px, py = x + radius * math.cos(angle), y + radius * math.sin(angle)
        hi = thumb.YOKE_BORE_START
        while not rotor.isInside(thumb.yoke_point(px, py, hi)):
            hi += 1.0
        lo = hi - 1.0
        for _ in range(6):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if rotor.isInside(thumb.yoke_point(px, py, mid)) else (mid, hi)
        return hi

    angles = [k * math.pi / 2 for k in range(4)]
    for x, y in thumb.yoke_bore_xy():
        shoulder = max(first_inside(x, y, (P.PTFE_BORE + P.TENDON_BORE) / 4, a) for a in angles)  # between the two radii
        surface = [first_inside(x, y, P.PTFE_BORE / 2 + 0.2, a) for a in angles]  # the rotor's skin round the seat
        liner = cq.Workplane("XY", origin=(x, y, -40.0)).circle(LINER).extrude(40.0 + shoulder - 0.1)
        assert overlap(thumb_cad["thumb_rotor"], thumb.place_yoke(liner)) == pytest.approx(0.0, abs=1e-6)
        assert shoulder - min(surface) >= P.LINER_SEAT_DEPTH - 0.1  # LINER_SEAT_DEPTH from where the bore leaves the rotor
        assert shoulder - max(surface) >= 1.0  # and the rotor grips the liner all round for at least 1 mm


# --- Roll base, roll hub and shells (decisions M17) ---------------------------------------
def test_roll_base_posts_match_the_servo_tab_holes(forearm_cad):
    base, s = forearm_cad["roll_base"], P.MG996R
    holes = forearm.roll_servo_holes()
    want = [(forearm.MG996R_X + d * s.hole_spacing / 2, e * P.MG996R_HOLE_PITCH_W / 2) for d in (1, -1) for e in (1, -1)]
    assert sorted(holes) == sorted(want) and len(holes) == 4 and P.MG996R_HOLE_PITCH_W == 10.0
    tab, depth = forearm.MG996R_TAB_Z, P.M3_INSERT_DEPTH
    for x, y in holes:
        assert overlap(base, zcyl(P.M3_INSERT_D / 2 - 0.05, tab - depth + 0.05, tab + 1.0, x, y)) == pytest.approx(0.0, abs=1e-6), f"no insert hole at ({x}, {y})"
        assert overlap(base, zcyl(1.0, tab - depth - 0.6, tab - depth - 0.1, x, y)) > 0.0  # the hole is blind
        assert P.MG996R_POST_W / 2 - P.M3_INSERT_D / 2 >= 2 * P.NOZZLE  # wall each side of an insert, across the post
    assert P.MG996R_HOLE_PITCH_W / 2 + P.M3_INSERT_D / 2 + 2 * P.NOZZLE <= s.width / 2  # and along it
    for x in {x for x, _ in holes}:
        assert overlap(base, zcyl(0.4, tab - 3.0, tab - 0.1, x, 0.0)) == pytest.approx(math.pi * 0.4**2 * 2.9, rel=0.02), "a hole is left on the tab's centre line"


def test_roll_joint_can_be_assembled_from_above_and_from_outside(forearm_cad):
    """Decisions M17. With the forearm off, the horn's screws and its centre screw go in from
    the hub's top face. Nothing is fastened from the hub's underside, which the roll base
    covers. With the forearm on, each shell screw is driven radially from outside."""
    hub, base, spine = forearm_cad["roll_hub"], forearm_cad["roll_base"], forearm_cad["forearm_spine"]
    shells = [forearm_cad["forearm_shell_dorsal"], forearm_cad["forearm_shell_palmar"]]
    z_end, hub_z0 = forearm.Z_END, forearm.HUB_Z0
    driver = zcyl(P.M3_HEAD_D / 2 - 0.05, z_end - P.M3_HEAD_H + 0.01, z_end + 150.0)
    assert overlap(hub, driver) == pytest.approx(0.0, abs=1e-6) and overlap(base, driver) == pytest.approx(0.0, abs=1e-6)
    assert overlap(spine, driver) > 0.0  # which is why the centre screw goes in before the forearm
    for k in range(4):
        a = math.radians(45.0 + 90.0 * k)
        x, y = P.MG996R_HORN_SCREW_PCD / 2 * math.cos(a), P.MG996R_HORN_SCREW_PCD / 2 * math.sin(a)
        assert overlap(hub, zcyl(P.MG996R_HORN_SCREW_PILOT / 2 - 0.05, hub_z0 - 1.0, z_end + 50.0, x, y)) == pytest.approx(0.0, abs=1e-6)
        assert abs(y) >= forearm.T2 + P.HORN_SCREW_HEAD_D / 2  # the screw heads clear the spine's edge
    for x, y in forearm.end_boss_xy():  # no hole and no counterbore opens downward any more
        assert overlap(hub, zcyl(1.0, hub_z0 - 0.5, hub_z0 + 2.0, x, y)) == pytest.approx(math.pi * 2.0, rel=0.02)
    z, r_post = forearm.HUB_SCREW_Z, forearm.R_IN - P.HUB_POST_FIT
    assert z - P.M3_HEAD_D / 2 >= z_end  # the screw heads stand above the roll base's rim
    others = {**forearm.forearm_items(forearm_cad), **forearm.fixed_items(forearm_cad)}
    for angle in forearm.boss_angles():
        shaft = forearm._radial(angle, P.M3_CLEAR / 2 - 0.05, forearm.R_IN - 0.05, forearm.R_OUT + 0.5, z)
        assert all(overlap(s, shaft) == pytest.approx(0.0, abs=1e-6) for s in shells), f"no screw hole through the shell at {angle}"
        seat = forearm._radial(angle, P.M3_INSERT_D / 2 - 0.05, r_post - P.M3_INSERT_DEPTH + 0.05, r_post - 0.01, z)
        assert overlap(hub, seat) == pytest.approx(0.0, abs=1e-6), f"no insert hole in the hub's post at {angle}"
        behind = forearm._radial(angle, 1.0, r_post - P.M3_INSERT_DEPTH - 0.6, r_post - P.M3_INSERT_DEPTH - 0.1, z)
        assert overlap(hub, behind) > 0.0, "the post is solid behind its insert"
        tool = forearm._radial(angle, P.M3_HEAD_D / 2, forearm.R_OUT + 0.1, forearm.R_OUT + 80.0, z)
        for name, wp in others.items():
            if forearm._bbox_hit(tool, wp):
                assert overlap(wp, tool) == pytest.approx(0.0, abs=1e-6), f"{name} is in the driver's way at {angle}"
    for shell in shells:  # the shells keep no insert at this end
        for x, y in forearm.end_boss_xy():
            assert overlap(shell, zcyl(1.0, z_end + 0.1, z_end + 1.0, x, y)) == pytest.approx(0.0, abs=1e-6)


def test_every_spool_shows_through_a_shell_window(forearm_cad):
    """Decisions M17: with the shells closed, the whole tendon pitch circle of every spool is
    open to the outside along the spool's axis, so a tendon can be wound and its crimp closed."""
    shell = {1: forearm_cad["forearm_shell_dorsal"], -1: forearm_cad["forearm_shell_palmar"]}
    out = forearm.R_OUT + 5.0
    spools = [(side, forearm.spool_axis(side, col, z), P.SERVO_SPOOL_PCD / 2, P.SPOOL_HEIGHT) for _, side, col, z in forearm.slots()]
    spools += [(1, forearm.wrist_spool_axis(flip, z), P.WRIST_SPOOL_PCD[name] / 2, 0.0) for name, flip, z in forearm.wrist_servos()]
    assert len(spools) == 18
    for side in (1, -1):
        probes = together([ycyl(r, x, z, y + s * height, s * out) for s, (x, y, z), r, height in spools if s == side])
        assert overlap(shell[side], probes) == pytest.approx(0.0, abs=1e-6), f"a spool on side {side} is covered by its shell"
    for side in (1, -1):
        wins = forearm.shell_windows(side)
        assert max(z1 for _, _, z1 in wins) <= forearm.Z_TOP - P.SHELL_WINDOW_RIM
        assert min(z0 for _, z0, _ in wins) >= forearm.Z_END + P.SHELL_BOSS_LEN
        for (_, lo, _), (_, _, hi) in zip(wins, wins[1:]):
            assert lo - hi >= 4.0, "a bridge of shell is left between two windows"


# --- Wrist (decisions M13) -----------------------------------------------------------------
def test_wrist_base_clears_the_hand_mount_by_half_a_millimetre(wrist_cad):
    base, ring, mount = wrist_cad["wrist_base"].val(), wrist_cad["wrist_ring"], wrist_cad["wrist_hand_mount"]
    j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
    assert (j16.lo, j16.hi, j17.lo, j17.hi) == (-45.0, 45.0, -25.0, 25.0)  # the ranges are unchanged
    gaps, lugs = [], []
    for pitch, yaw in itertools.product((j16.lo, 0.0, j16.hi), (j17.lo, 0.0, j17.hi)):
        posed = W.pose_hand(mount, pitch, yaw).val()
        gaps.append(base.distance(posed))
        lugs.append(W.pose_ring(ring, pitch).val().distance(posed))
    assert min(gaps) >= 0.5, f"wrist base to hand mount: {min(gaps):.2f} mm"
    assert min(gaps) == pytest.approx(0.52, abs=0.01)  # the figure the docs quote
    assert min(lugs) == pytest.approx(0.74, abs=0.01) and min(lugs) >= P.NOZZLE  # the ring's lug, unchanged since L4
    wall = P.WRIST_TENDON_R - P.WRIST_PTFE_BORE / 2 - P.WRIST_BASE_BORE / 2
    assert wall == pytest.approx(0.40) and wall >= P.NOZZLE - 1e-9  # the liner-hole wall, one nozzle width
    assert P.WRIST_YAW_CHEEK_CHAMFER < P.WRIST_CHEEK_T and P.WRIST_CHEEK_R - P.WRIST_YAW_CHEEK_CHAMFER > P.BEARING_AXLE_D / 2 + P.MIN_WALL


# --- Abduction stubs (decisions M11) ---------------------------------------------------------
def test_abduction_stub_has_one_length_everywhere():
    flush = HT - P.NEUTRAL_AXIS_GAP / 2 - P.ABD_STUB_WALL
    n = palm.stub_length()
    assert n == 10 and 0.0 <= flush - n < 1.0  # whole millimetres, just below flush with the palm's face
    T = L.K.link_transforms()
    stubs = [g for link, g, p in L.hardware(T) if link == "hand" and any(np.allclose(p, L.K.point(T["hand"], *palm.abd_point(f))) for f in P.FINGER_NAMES)]
    assert stubs == pytest.approx([2 * L._cyl_g(P.ABD_PIN_PRESS, n, P.STEEL_DENSITY)] * 4)
    assert f"| 3 mm dowel, cut to {n} mm |" in (ROOT / "docs" / "assembly.md").read_text()


# --- Backlash spring (decisions M19) ---------------------------------------------------------
@pytest.mark.parametrize("finger", P.FINGER_NAMES)
def test_backlash_spring_fits_its_run_in_the_palm(finger: str, palm_cad, thumb_cad):
    fit = L.spring_fit(finger)
    assert (P.SPRING_OD, P.SPRING_FREE_LENGTH, P.SPRING_RATE, P.SPRING_MAX_DEFLECTION) == (3.18, 12.7, 0.63, 10.67)  # the seller's page
    assert fit.need_mm == pytest.approx(P.SPRING_FREE_LENGTH + P.SPRING_MAX_DEFLECTION + 2 * P.SPRING_LOOP + fit.travel_mm)
    assert fit.span_mm >= fit.need_mm, f"{finger}: {fit.span_mm:.1f} mm run, {fit.need_mm:.1f} mm needed"
    assert fit.travel_mm <= P.SPRING_MAX_DEFLECTION and fit.force_at_travel_n <= P.SPRING_MAX_LOAD_N
    u = (fit.end - fit.start) / fit.span_mm
    a = fit.start + u * P.SPRING_LOOP
    body = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.SPRING_OD / 2, fit.need_mm - 2 * P.SPRING_LOOP, cq.Vector(*a), cq.Vector(*u)))
    for name, part in (("palm", palm_cad["palm"]), ("palm_cover", palm_cad["palm_cover"]), ("thumb_base", thumb_cad["thumb_base"])):
        assert overlap(part, body) == pytest.approx(0.0, abs=1e-6), f"{finger}: the spring meets the {name}"
    ts = np.linspace(P.SPRING_LOOP, fit.need_mm - P.SPRING_LOOP, 40)
    for joint, tendon in palm.COMB_ROWS:
        if (joint, tendon) == ("mcp_flex", "extensor"):
            continue
        p, q = L.palm_rope(finger, joint, tendon)
        other = p + np.outer(np.linspace(0.0, 1.0, 200), q - p)
        gap = min(float(np.min(np.linalg.norm(other - (fit.start + u * t), axis=1))) for t in ts)
        assert gap >= P.SPRING_OD / 2 + ROPE, f"{finger}: the spring is {gap:.2f} mm from the {joint} {tendon} tendon"
