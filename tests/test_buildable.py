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
    return {"thumb_rotor": thumb.thumb_rotor(), "thumb_base": thumb.thumb_base(), "thumb_pinion": thumb.thumb_pinion()}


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


# The forearm ends of the liners are in the row combs and the throat (decisions M21): tests/test_routes.py.


# --- Thumb gear axles (review 2026-12-02, C20) ----------------------------------------------
def test_thumb_gear_axles_reach_both_plate_bearings_and_miss_the_yoke_bores(thumb_cad):
    """Each gear's 3 mm axle is a stock dowel, uncut. Its bore in the gear is blind and ends where that dowel, pushed
    home, sits flush with the plate's lower face, so it runs through both plate bearings; and in the rotor it stops
    short of the two yoke tendon bores that cross the axle's line, with at least 0.3 mm of wall."""
    plate_bottom = -(P.THUMB_PLATE_T + P.THUMB_STACK_GAP)
    top = plate_bottom + P.THUMB_AXLE_LEN
    dowel = next(ln for ln in (ROOT / "bom" / "bom.csv").read_text().splitlines() if ln.startswith("Stainless dowel pin 3 x"))
    assert f"3 x {P.THUMB_AXLE_LEN:g} mm" in dowel
    assert 0.0 < top < thumb.GEAR_TOP  # it ends inside the gear, past the stack gap

    def rod(r: float, z0: float, z1: float) -> cq.Workplane:
        return cq.Workplane("XY", origin=(0, 0, z0)).circle(r).extrude(z1 - z0)

    for name in ("thumb_pinion", "thumb_rotor"):
        part = thumb_cad[name]
        assert overlap(part, rod(P.BEARING_AXLE_D / 2 - 0.05, -1.0, top - 0.05)) == pytest.approx(0.0, abs=1e-6), f"{name}: the dowel does not go home"
        assert overlap(part, rod(P.BEARING_AXLE_D / 2 - 0.05, top + 0.05, top + 0.5)) > 0.1, f"{name}: nothing stops the dowel at its depth"
    pin = rod(P.BEARING_AXLE_D / 2 + 0.3, plate_bottom, top)
    _, _, z_end, _ = thumb.yoke_dims()
    for x, y in thumb.yoke_bore_xy():
        bore = cq.Workplane("XY", origin=(x, y, thumb.YOKE_BORE_START)).circle(P.TENDON_BORE / 2).extrude(z_end - thumb.YOKE_BORE_START)
        assert overlap(pin, thumb.place_yoke(bore)) == pytest.approx(0.0, abs=1e-6), f"the axle comes within 0.3 mm of the yoke bore at ({x}, {y:.1f})"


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
    """Decisions M17 (audit 2026-12-07, NEON-2). Before the hub goes on the servo spline, the round horn's
    four small screws drive up from the horn's underside into the four 1.8 mm PETG pilots (underside head
    clearance in HORN_GAP is dry-fitted on arrival). Once the hub sits on the servo, its centre M3 screw
    goes in from the pocket in the hub's top face (decisions E10) and nothing is fastened from the hub's
    underside, which the roll base covers. With the forearm on, each shell screw is driven radially from outside."""
    hub, base, spine = forearm_cad["roll_hub"], forearm_cad["roll_base"], forearm_cad["forearm_spine"]
    shells = [forearm_cad["forearm_shell_dorsal_hub"], forearm_cad["forearm_shell_palmar_hub"]]  # the lengths at the hub end
    z_end, hub_z0 = forearm.Z_END, forearm.HUB_Z0
    horn_z0 = hub_z0 - P.ROLL_HUB_SPIGOT
    floor = horn_z0 + P.ROLL_HUB_T  # the pocket's floor: over the horn, as much hub as there was before the spigot
    pocket_roof = horn_z0 + P.MG996R_HORN_T + P.HORN_CLEAR
    assert floor - pocket_roof == pytest.approx(P.ROLL_HUB_T - P.MG996R_HORN_T - P.HORN_CLEAR)
    assert P.M3_HEAD_D / 2 < P.ROLL_HUB_POCKET_R, "the centre M3 screw head and driver clear the hub's top pocket"
    driver = zcyl(P.M3_HEAD_D / 2 - 0.05, floor + 0.01, z_end + 150.0)
    assert overlap(hub, driver) == pytest.approx(0.0, abs=1e-6) and overlap(base, driver) == pytest.approx(0.0, abs=1e-6)
    assert overlap(spine, driver) > 0.0  # which is why the centre screw goes in before the forearm
    # Underside 1.8 mm PETG pilots sit inside the round horn, clear the M3 centre bore by >= MIN_WALL,
    # and engage >= 3.0 mm of solid PETG above the horn pocket roof on roll_hub and both wrist spools
    r_pcd = P.MG996R_HORN_SCREW_PCD / 2
    assert r_pcd + P.MG996R_HORN_SCREW_PILOT / 2 < P.MG996R_HORN_D / 2
    assert r_pcd - P.MG996R_HORN_SCREW_PILOT / 2 - P.M3_HEAD_D / 2 >= P.MIN_WALL
    for k in range(4):
        a = math.radians(45.0 + 90.0 * k)
        x, y = r_pcd * math.cos(a), r_pcd * math.sin(a)
        assert overlap(hub, zcyl(P.MG996R_HORN_SCREW_PILOT / 2 - 0.05, horn_z0 - 1.0, z_end + 50.0, x, y)) == pytest.approx(0.0, abs=1e-6)
        # Solid PETG wall surrounding the underside pilot above the horn pocket roof for thread engagement
        collar = zcyl(P.MG996R_HORN_SCREW_PILOT / 2 + 0.8, pocket_roof + 0.2, pocket_roof + 3.2, x, y).cut(
            zcyl(P.MG996R_HORN_SCREW_PILOT / 2 + 0.05, pocket_roof, pocket_roof + 3.5, x, y)
        )
        assert overlap(hub, collar) == pytest.approx(collar.val().Volume(), rel=0.02), f"hub pilot {k} lacks solid engagement wall"
    for name in ("wrist_pitch_spool", "wrist_yaw_spool"):
        joint = name.removesuffix("_spool")
        spool = forearm_cad[name]
        sp_roof = P.MG996R_HORN_T + P.HORN_CLEAR
        pil_top = forearm._wrist_horn_pilot_top(joint)
        assert pil_top - sp_roof >= 4.0, f"{name} blind pilot engagement too shallow ({pil_top - sp_roof:.2f} mm)"
        for k in range(4):
            a = math.radians(45.0 + 90.0 * k)
            x, y = r_pcd * math.cos(a), r_pcd * math.sin(a)
            assert overlap(spool, zcyl(P.MG996R_HORN_SCREW_PILOT / 2 - 0.05, -1.0, pil_top - 0.05, x, y)) == pytest.approx(0.0, abs=1e-6)
            collar = zcyl(P.MG996R_HORN_SCREW_PILOT / 2 + 0.8, sp_roof + 0.2, sp_roof + 3.2, x, y).cut(
                zcyl(P.MG996R_HORN_SCREW_PILOT / 2 + 0.05, sp_roof, sp_roof + 3.5, x, y)
            )
            assert overlap(spool, collar) == pytest.approx(collar.val().Volume(), rel=0.02), f"{name} pilot {k} lacks solid engagement wall"
    # Nominal HORN_GAP (0.5 mm) is smaller than a 1.0 mm pan head, so assembly section 1 step 10 mandates a dry-fit clearance check
    assert P.HORN_GAP < P.HORN_SCREW_HEAD_H
    assert "HORN_GAP" in (ROOT / "docs" / "assembly.md").read_text()
    for x, y in forearm.end_boss_xy():  # no hole and no counterbore opens downward any more
        assert overlap(hub, zcyl(1.0, hub_z0, hub_z0 + 2.0, x, y)) == pytest.approx(math.pi * 2.0, rel=0.02)
    z, r_post = forearm.HUB_SCREW_Z, forearm.R_IN - P.HUB_POST_FIT
    assert z - P.M3_HEAD_D / 2 >= forearm.BASE_Z1 + 1.0  # the screw heads stand well clear above the lowered roll base rim (NEON-R16-2)
    others = {k: v for k, v in {**forearm.forearm_items(forearm_cad), **forearm.fixed_items(forearm_cad)}.items() if k != "hub_screw_heads"}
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


def test_clock_spring_has_its_own_room_and_passes_its_slots(forearm_cad):
    """Decisions E10 (review 2026-12-01, H1E-01): the 68-conductor band of E7 was 43 mm high and passed neither the hub's
    12 x 2 mm slot nor the room over the boards. Now only the 17 signals cross on the band, two 9-wide layers: the
    coil has its own height between the floor ring and the hub, over the tab screws' heads; the band passes the
    skirt's opening, the hub's slot and the wall's slot; the ring goes in past the servo; the two supply wires pass
    the hub inside the skirt, clear of the coil."""
    hub, base, ring = forearm_cad["roll_hub"], forearm_cad["roll_base"], forearm_cad["roll_coil_floor"]
    assert P.RIBBON_LAYERS * P.RIBBON_LAYER_CONDUCTORS >= sum(1 for j in P.JOINTS if j.name != "forearm_roll")
    assert forearm.HUB_Z0 - forearm.COIL_FLOOR_Z1 >= forearm.BAND_H + 2 * P.ROLL_COIL_CLEAR
    assert forearm.COIL_FLOOR_Z0 - forearm.HEADS_TOP >= P.SUPPLY_WIRE_OD - 0.2, "a supply wire can pass between the ring and a tab screw"
    fixed = forearm.fixed_items(forearm_cad)
    for name in ("roll_base", "mg996r", "roll_servo_heads", "roll_coil_floor"):
        assert overlap(fixed["clock_spring"], fixed[name]) == pytest.approx(0.0, abs=1e-6), f"the coil's room overlaps {name}"
    for name in ("roll_base", "mg996r", "roll_servo_heads"):
        assert overlap(ring, fixed[name]) == pytest.approx(0.0, abs=1e-6), name
    assert ring.val().distance(base.val()) == pytest.approx(0.0, abs=1e-3), "the ring rests on the ledges"
    assert hub.val().distance(base.val()) == pytest.approx(P.ROLL_CLEAR, abs=1e-6), "the hub runs in the bore with its clearance"
    assert hub.val().distance(ring.val()) >= P.ROLL_CLEAR, "the skirt clears the ring"
    assert forearm.SKIRT_R0 > forearm.SERVO_CORNER_R  # the ring's hole and the skirt clear the servo's body
    tab_r = math.hypot(abs(forearm.MG996R_X) + P.MG996R.tab_span / 2, P.MG996R.width / 2)
    for a in P.ROLL_COIL_LEDGE_ANGLES:  # the servo goes in past every ledge: the ledges are far from the tab's far end
        assert abs(a % 360.0 - 180.0) > math.degrees(math.atan2(P.MG996R.width / 2, tab_r)) + 10.0
    half_h, half_t = forearm.BAND_H / 2, forearm.BAND_T / 2
    band_ring = forearm.HUB_Z0 - P.ROLL_COIL_CLEAR - forearm.BAND_H  # the band's lower edge in the coil
    a = P.ROLL_BAND_ANGLE
    skirt_pass = forearm._at_angle(forearm._box(forearm.SKIRT_R0 - 0.5, forearm.SKIRT_R1 + 0.5, -half_t, half_t, band_ring, band_ring + forearm.BAND_H), a)
    assert overlap(hub, skirt_pass) == pytest.approx(0.0, abs=1e-6), "the band passes the skirt's opening"
    rs = P.ROLL_BAND_SLOT_R
    rising = forearm._at_angle(forearm._box(rs - half_t, rs + half_t, -half_h, half_h, forearm.HUB_Z0 - 1.0, forearm.Z_END + 6.0), a)
    assert overlap(hub, rising) == pytest.approx(0.0, abs=1e-6), "the band passes the hub's slot"
    for name, wp in forearm.forearm_items(forearm_cad).items():
        if name != "roll_hub" and forearm._bbox_hit(rising, wp):
            assert overlap(wp, rising) == pytest.approx(0.0, abs=1e-6), f"the band's upper lead runs into {name}"
    assert rs + half_t < forearm.SKIRT_R0, "the band rises inside the skirt"
    wall = forearm._at_angle(forearm._box(forearm.BASE_R_IN - 1.0, forearm.BASE_R + 1.0, -half_t, half_t, band_ring, band_ring + forearm.BAND_H), P.BASE_BAND_SLOT_ANGLE)
    assert overlap(base, wall) == pytest.approx(0.0, abs=1e-6), "the band's lower lead passes the wall"
    assert P.ROLL_POWER_HOLE_D >= P.SUPPLY_WIRE_OD + 0.5
    for r, ang in P.ROLL_POWER_HOLES:
        x, y = r * math.cos(math.radians(ang)), r * math.sin(math.radians(ang))
        assert overlap(hub, zcyl(P.SUPPLY_WIRE_OD / 2, forearm.HUB_Z0 - 1.0, forearm.Z_END + 1.0, x, y)) == pytest.approx(0.0, abs=1e-6)
        assert r + P.ROLL_POWER_HOLE_D / 2 < forearm.SKIRT_R0 and abs(y) > forearm.T2 + P.ROLL_POWER_HOLE_D / 2
        for roll in (-90.0, 0.0, 90.0):  # hanging from the hub, the wire never stands over the roll servo's footprint
            t = math.radians(ang + roll)
            px, py = r * math.cos(t), r * math.sin(t)
            over = forearm.MG996R_X - P.MG996R.tab_span / 2 - 0.5 <= px <= forearm.MG996R_X + P.MG996R.tab_span / 2 + 0.5 and abs(py) <= P.MG996R.width / 2 + P.SUPPLY_WIRE_OD
            assert not over, f"supply wire over the roll servo at roll {roll:+.0f}"


def test_every_spool_shows_through_a_shell_window(forearm_cad):
    """Decisions M17: with the shells closed, the whole tendon pitch circle of every spool is
    open to the outside along the spool's axis, so a tendon can be wound and its crimp closed."""
    from cad import wrist_bay

    shell = {side: forearm_cad[f"forearm_shell_{word}_wrist"].union(forearm_cad[f"forearm_shell_{word}_hub"]) for side, word in ((1, "dorsal"), (-1, "palmar"))}
    out = forearm.R_OUT + 5.0
    spools = [(side, forearm.spool_axis(side, col, z), P.SERVO_SPOOL_PCD / 2, P.SPOOL_HEIGHT) for _, side, col, z in forearm.slots()]
    spools += [(1, forearm.wrist_spool_axis(flip, z), P.WRIST_SPOOL_PCD[name] / 2, 0.0) for name, flip, z in forearm.wrist_servos()]
    spools.append((-1, tuple(float(v) for v in wrist_bay.yaw_spool()[0]), P.WRIST_SPOOL_PCD["wrist_yaw"] / 2, 0.0))  # the yaw spool stands palmar (decisions M22)
    assert len(spools) == 18 and sum(1 for s, *_ in spools if s < 0) == 9
    for side in (1, -1):
        probes = together([ycyl(r, x, z, y + s * height, s * out) for s, (x, y, z), r, height in spools if s == side])
        assert overlap(shell[side], probes) == pytest.approx(0.0, abs=1e-6), f"a spool on side {side} is covered by its shell"
    for side in (1, -1):
        wins = forearm.shell_windows(side)
        assert max(z1 for _, _, z1 in wins) <= forearm.Z_TOP - P.SHELL_WINDOW_RIM
        assert min(z0 for _, z0, _ in wins) >= forearm.Z_END + P.SHELL_BOSS_LEN
        for (_, lo, _), (_, _, hi) in zip(wins, wins[1:]):
            assert lo - hi >= 4.0, "a bridge of shell is left between two windows"


def test_each_shell_is_two_lengths_that_meet_in_a_half_lap_between_two_windows(forearm_cad):
    """Decisions M22: a shell is longer than the bed, so it is printed in two lengths. Together they are the
    whole shell less the lap's gap, they do not overlap, each keeps half the wall over the joint, the joint lies
    in the wall between two spool windows, and each length has two rows of ears and its own end's fixings."""
    half_ear = P.SHELL_EAR_LEN / 2
    for k, (side, word) in enumerate(((1, "dorsal"), (-1, "palmar"))):
        wrist, hub, whole = forearm_cad[f"forearm_shell_{word}_wrist"], forearm_cad[f"forearm_shell_{word}_hub"], forearm.forearm_shell(side)
        split, lap, fit = P.FOREARM_SHELL_SPLIT_Z[k], P.FOREARM_SHELL_LAP / 2, P.FOREARM_SHELL_LAP_FIT
        assert overlap(wrist, hub) == pytest.approx(0.0, abs=1e-6)
        assert wrist.val().distance(hub.val()) == pytest.approx(fit, abs=0.02), "the lap's gap"
        assert fit >= 2 * P.HUB_POST_FIT, "two printed lengths need at least the gap the hub's posts have, each side, to go together"
        lost = whole.val().Volume() - wrist.val().Volume() - hub.val().Volume()
        ring = math.pi * (forearm.R_OUT**2 - forearm.R_IN**2) / 2  # half a tube's wall, per mm
        assert 0.0 < lost < ring * (3 * fit + 0.3), "the two lengths are the shell less the lap's gap"
        bw, bh = wrist.val().BoundingBox(), hub.val().BoundingBox()
        assert (bw.zmin, bw.zmax, bh.zmin, bh.zmax) == pytest.approx((split - lap + fit, forearm.Z_TOP, forearm.Z_END, split + lap - fit), abs=0.02)
        r_mid, y = (forearm.R_IN + forearm.R_OUT) / 2, side * 20.0
        for z in (split - lap / 2, split + lap / 2):  # over the lap the wrist length is the outer half of the wall, the hub length the inner half
            x_out, x_in = math.sqrt((r_mid + 0.6) ** 2 - y**2), math.sqrt((r_mid - 0.6) ** 2 - y**2)
            assert overlap(wrist, zcyl(0.2, z - 0.1, z + 0.1, x_out, y)) > 0 and overlap(wrist, zcyl(0.2, z - 0.1, z + 0.1, x_in, y)) == pytest.approx(0.0, abs=1e-9)
            assert overlap(hub, zcyl(0.2, z - 0.1, z + 0.1, x_in, y)) > 0 and overlap(hub, zcyl(0.2, z - 0.1, z + 0.1, x_out, y)) == pytest.approx(0.0, abs=1e-9)
        rows = sorted(forearm.shell_windows(side)[: P.SERVO_TIERS], key=lambda w: -w[1])
        assert any(below[2] + P.NOZZLE <= split - lap and split + lap <= above[1] - P.NOZZLE for above, below in zip(rows, rows[1:])), "the joint is cut through a window"
        ears = {"wrist": [z for z in P.SHELL_EAR_Z if z - half_ear >= split + lap], "hub": [z for z in P.SHELL_EAR_Z if z + half_ear <= split - lap]}
        assert len(ears["wrist"]) == len(ears["hub"]) == 2 and sorted(ears["wrist"] + ears["hub"]) == sorted(P.SHELL_EAR_Z), "an ear on the joint, or a length with one row"
        for end, part in (("wrist", wrist), ("hub", hub)):
            for z in ears[end]:
                for sx in (1, -1):
                    ear = forearm._box(*sorted((sx * (forearm.R_OUT + 1.0), sx * (forearm.R_OUT + P.SHELL_EAR_REACH - 1.0))), *sorted((side * (forearm.T2 + 0.5), side * (forearm.T2 + P.SHELL_EAR_T - 0.5))), z + half_ear - 1.0, z + half_ear - 0.5)  # its end, clear of the bolt and the nut's trap
                    bolt = cq.Workplane("XZ", origin=(sx * P.SHELL_EAR_BOLT_X, 0, z)).circle(P.M3_CLEAR / 2 - 0.05).extrude(forearm.T2 + P.SHELL_EAR_T + 1.0, both=True)
                    assert overlap(part, ear) == pytest.approx(ear.val().Volume(), rel=1e-3) and overlap(part, bolt) == pytest.approx(0.0, abs=1e-6)
        assert bw.zmax == pytest.approx(forearm.Z_TOP) and bh.zmin == pytest.approx(forearm.Z_END)  # the insert bosses and the hub's screws stay with their ends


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
    assert min(lugs) == pytest.approx(1.00, abs=0.01) and min(lugs) >= P.NOZZLE  # OPUS-R3-1 flat backing-washer lug face opened gap from 0.74 to 1.00 mm
    # The wall between each pitch liner hole and the base's bore. The holes lean along the ropes since M22, so the
    # wall is measured where it is thinnest and probed on the solid: a ball that fills it is all plastic, a larger one is not.
    from cad import wrist_bay

    square = P.WRIST_TENDON_R - P.WRIST_PTFE_BORE / 2 - P.WRIST_BASE_BORE / 2
    assert square == pytest.approx(0.40)  # what it was with the holes square to the flange
    for rope, figure in (("P+", 1.34), ("P-", 1.02)):
        wall = wrist_bay.pitch_hole_wall(rope)
        assert wall == pytest.approx(figure, abs=0.005) and wall > square and wall >= P.NOZZLE
        a, b = wrist_bay.ropes()[rope].runs()[0]
        d = (b - a) / np.linalg.norm(b - a)
        at = min((a + d * ((z - a[2]) / d[2]) for z in (W.BASE_Z0 + 0.6, W.BASE_Z1 - 0.6)), key=lambda q: math.hypot(q[0], q[1]))  # just inside the nearer face
        out = np.array([at[0], at[1], 0.0]) / math.hypot(at[0], at[1])
        mid = np.array([*(out[:2] * (P.WRIST_BASE_BORE / 2 + wall / 2)), at[2]])
        ball = lambda r: cq.Workplane("XY").sphere(r).translate(tuple(float(v) for v in mid))  # noqa: E731
        inside = wrist_cad["wrist_base"]
        assert overlap(inside, ball(wall / 2 - 0.1)) == pytest.approx(ball(wall / 2 - 0.1).val().Volume(), rel=1e-3), f"{rope}: the wall is thinner than {wall:.2f} mm"
        assert overlap(inside, ball(wall / 2 + 0.15)) < ball(wall / 2 + 0.15).val().Volume() * 0.999, f"{rope}: the wall is thicker than {wall:.2f} mm"
    assert P.WRIST_YAW_CHEEK_CHAMFER < P.WRIST_CHEEK_T and P.WRIST_CHEEK_R - P.WRIST_YAW_CHEEK_CHAMFER > P.BEARING_AXLE_D / 2 + P.MIN_WALL


def test_wrist_ring_pitch_sectors_clear_forearm_spine_throat(wrist_cad, forearm_cad):
    """OPUS-R14-2: the wrist_ring pitch sectors over forearm_spine's throat are the tightest moving
    gap at the wrist (0.347 mm near full pitch, >= CLEARANCE = 0.30 mm). Pin the exact B-Rep and
    shipped-STL minimum clearances across the full J16 pitch x J17 yaw sweep."""
    import trimesh
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import kinematics as K

    ring = wrist_cad["wrist_ring"]
    spine_shape = forearm_cad["forearm_spine"].val().wrapped
    j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]

    # Dense OCCT B-Rep pitch sweep (0.5 deg near limits plus 5 deg across the interior; yaw does not move ring or spine)
    pitches = sorted({
        *(j16.lo + 0.5 * i for i in range(21)),  # -45.0 .. -35.0
        *(j16.hi - 0.5 * i for i in range(21)),  # +35.0 .. +45.0
        *(-30.0 + 5.0 * i for i in range(13)),   # -30.0 .. +30.0
    })
    brep_min = min(
        BRepExtrema_DistShapeShape(W.pose_ring(ring, p).val().wrapped, spine_shape).Value()
        for p in pitches
    )
    assert brep_min >= P.CLEARANCE, f"OPUS-R14-2: B-Rep ring-to-spine throat gap {brep_min:.4f} mm < CLEARANCE"
    assert brep_min == pytest.approx(0.347, abs=0.005), f"OPUS-R14-2: unexpected B-Rep ring-to-spine gap {brep_min:.4f} mm"

    # Shipped STL / FCL verification across full 0.5 deg pitch sweep and yaw corners
    ring_stl = trimesh.load(ROOT / "stl" / "wrist" / "wrist_ring.stl", force="mesh")
    spine_stl = trimesh.load(ROOT / "stl" / "forearm" / "forearm_spine.stl", force="mesh")
    T0 = K.instance_transforms()
    spine_mgr = trimesh.collision.CollisionManager()
    spine_mgr.add_object("s", spine_stl, T0["forearm_spine"])
    stl_min = min(
        spine_mgr.min_distance_single(ring_stl, K.instance_transforms({"wrist_pitch": j16.lo + 0.5 * i})["wrist_ring"])
        for i in range(int(round((j16.hi - j16.lo) / 0.5)) + 1)
    )
    assert stl_min >= P.CLEARANCE, f"OPUS-R14-2: STL ring-to-spine throat gap {stl_min:.4f} mm < CLEARANCE"
    assert stl_min == pytest.approx(0.347, abs=0.005), f"OPUS-R14-2: unexpected STL ring-to-spine gap {stl_min:.4f} mm"
    # Confirm yaw invariance across J17 limits at full pitch
    for yaw in (j17.lo, 0.0, j17.hi):
        Ty = K.instance_transforms({"wrist_pitch": j16.lo, "wrist_yaw": yaw})
        mgr_y = trimesh.collision.CollisionManager()
        mgr_y.add_object("s", spine_stl, Ty["forearm_spine"])
        assert mgr_y.min_distance_single(ring_stl, Ty["wrist_ring"]) == pytest.approx(
            spine_mgr.min_distance_single(ring_stl, K.instance_transforms({"wrist_pitch": j16.lo})["wrist_ring"]),
            abs=1e-6,
        )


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
