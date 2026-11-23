"""Which way each servo's horn turns as its joint's angle rises (docs/decisions.md E9).

tools/turns.py works it out from the CAD for all 18 joints and cad/parameters.py holds the result as
Joint.turn. These tests hold the two together, check the model against the ropes' own geometry by a second
route, and change the geometry under the model to show that it follows: a typed table would not.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cad import forearm as F
from cad import kinematics as K
from cad import palm, thumb
from cad import parameters as P
from cad import routes as RT
from tools import loads as L
from tools import turns as T
from tools.guide import data as D

CODE = {j.code: j.name for j in P.JOINTS}
ANCHORED = [j.name for j in P.JOINTS if j.servo == "MG90S" and j.name != "thumb_cmc_rot"]  # a pair anchored in a link
STRAIGHT_DEG = 8.0  # a joint's two links count as in line within this


# --- The table is the model's ------------------------------------------------------------
@pytest.mark.parametrize("joint", P.JOINTS, ids=lambda j: j.code)
def test_joint_turn_is_the_models(joint):
    """Every Joint.turn the firmware's sign is made from is what the CAD gives: +1 counter-clockwise, -1
    clockwise, seen from the horn."""
    assert joint.turn == T.horn_turn(joint.name), f"{joint.code}: cad/parameters.py has {joint.turn}, the CAD gives {T.horn_turn(joint.name)}"


def test_the_model_covers_all_eighteen_joints_and_its_program_agrees(capsys):
    turns = T.horn_turns()
    assert list(turns) == [j.name for j in P.JOINTS] and len(turns) == 18 and set(turns.values()) == {1, -1}
    assert T.main() == 0
    out = capsys.readouterr().out
    assert all(f"{j.code} " in out for j in P.JOINTS) and "differs" not in out


def test_the_eleven_turns_measured_before_are_what_the_model_finds():
    """496ebe4 measured the flexion joints and the wrist by another route, cad.forearm.RowSeat.winds of each
    flexor and cad.wrist_bay.spool_turn: clockwise at J02, J03, J06, J11, J15, J16 and J17, counter-clockwise at
    J05, J08, J09 and J12."""
    found = {code: T.horn_turn(name) for code, name in CODE.items()}
    assert [c for c in ("J02", "J03", "J06", "J11", "J15", "J16", "J17") if found[c] != -1] == []
    assert [c for c in ("J05", "J08", "J09", "J12") if found[c] != 1] == []
    for name in ANCHORED:
        if name.endswith("_flex"):
            assert RT.tendon_names(name)[T.raises(name)] == "flexor" and T.horn_turn(name) == F.joint_seats(name)[1].winds, name


# --- The tendon a rise takes in ----------------------------------------------------------
def _across(joint: str, i: int, at: float) -> float:
    """Length of tendon i's path across its joint at an angle, mm: from the last point that guides it on the
    link before the joint to the mouth of its channel in the link the joint turns. A second route to
    tools.turns.taken_in, which looks at the anchor."""
    chain, kind = joint.split("_", 1)
    s = T.side(RT.tendon_names(joint)[i])
    pose = K.link_transforms({joint: at})
    x = P.TENDON_PAIR_X
    if kind == "mcp_abd":
        seat = palm.liner_seats()[(chain, kind, RT.tendon_names(joint)[i])]
        w = palm.knuckle_dims(chain)[0]
        mouth = K.point(pose[f"{chain}_knuckle"], s * palm.abd_anchor_x(chain), 0.0, -P.KNUCKLE_ABD_TO_FLEX - w / 2 - 1.0)
        return float(np.linalg.norm(mouth - K.point(pose["hand"], seat[0], seat[1], palm.comb_z()[1])))
    chain, k = T.chain_joint(joint)
    links = K.THUMB_NAMES if chain == "thumb" else ("proximal", "intermediate")
    sx = 1.0 if k == 0 else -1.0  # the first pair runs at +x, the second at -x (cad.fingers._channels)
    mouth = K.point(pose[f"{chain}_{links[k]}"], sx * x, s * L.channel_offset_mm(chain, k), D.channel_start(k))
    if k == 1:  # out of the end of the first phalanx's channel
        guide = K.point(pose[f"{chain}_{links[0]}"], sx * x, s * L.channel_offset_mm(chain, 0), D.body_end(chain, 0))
    elif chain == "thumb":  # out of the yoke's bore
        _, t, z_end, _ = thumb.yoke_dims()
        guide = K.point(pose["thumb_rotor"] @ K.PLACE_YOKE, sx * x, s * (t / 2 - P.MIN_WALL - P.TENDON_BORE / 2), z_end)
    else:  # through the knuckle block's window, on the abduction axis
        guide = K.point(pose[f"{chain}_knuckle"], sx * x, s * P.NEUTRAL_AXIS_GAP / 4, -P.KNUCKLE_ABD_TO_FLEX)
    return float(np.linalg.norm(mouth - guide))


@pytest.mark.parametrize("joint", ANCHORED)
def test_the_tendon_wound_on_is_the_one_whose_path_across_the_joint_gets_shorter(joint):
    """As the angle rises, the tendon the model has the spool wind on gets shorter across the joint and its
    partner longer. The straight line across the joint is the rope's path only while the two links are nearly
    in line (past that the rope bears on a channel's edge), so that is where it is measured: within
    STRAIGHT_DEG of straight. The anchor's travel is checked over the whole range, and it is the moment arm
    the joint's ratio is made from (decisions L3)."""
    j = P.JOINT_BY_NAME[joint]
    wound = T.raises(joint)
    bend = (lambda a: P.THUMB_YOKE_DEG - P.THUMB_SPLAY_MIN_DEG - a) if joint == "thumb_cmc_abd" else (lambda a: 0.0) if joint.endswith("_abd") else (lambda a: a)
    places = [float(a) for a in np.linspace(j.lo, j.hi - T.STEP_DEG, 25)]
    straight = [a for a in np.arange(j.lo, j.hi - T.STEP_DEG + 1e-9, 1.0) if abs(bend(a)) <= STRAIGHT_DEG and abs(bend(a + T.STEP_DEG)) <= STRAIGHT_DEG]
    assert len(straight) >= 3, joint
    for at in map(float, straight):
        change = [_across(joint, i, at + T.STEP_DEG) - _across(joint, i, at) for i in (0, 1)]
        assert change[wound] < -1e-3 < 1e-3 < change[1 - wound], (joint, at, change)
    arm = j.ratio * L.spool_r_mm(joint)
    for at in places:
        travel = [T.taken_in(joint, p, at) for p in T.pulls(joint)]
        assert travel[wound] > 0 > travel[1 - wound], (joint, at, travel)
        assert travel[wound] == pytest.approx(arm * math.sin(math.radians(T.STEP_DEG)), rel=1e-3) and travel[1 - wound] == pytest.approx(-travel[wound]), (joint, at)


def test_tendon_names_say_which_side_a_tendon_is_anchored_on():
    """The model reads a tendon's side from its name. The load model and the palm's comb use the names the same
    way: '+' enters the knuckle block on its +X side, and an extensor runs dorsal of its flexor."""
    inv = {f: np.linalg.inv(K.link_transforms()[f"{f}_knuckle"]) for f in P.FINGER_NAMES}
    for f in P.FINGER_NAMES:
        for tendon in ("+", "-"):
            _, end = L.palm_rope(f, "mcp_abd", tendon)
            assert math.copysign(1.0, (inv[f] @ [*end, 1.0])[0]) == T.side(tendon), (f, tendon)
        for joint in ("mcp_flex", "pip_flex"):
            for tendon in ("extensor", "flexor"):
                _, end = L.palm_rope(f, joint, tendon)
                assert math.copysign(1.0, (inv[f] @ [*end, 1.0])[1]) == T.side(tendon), (f, joint, tendon)
            seats = palm.liner_seats()
            assert seats[(f, joint, "extensor")][1] > seats[(f, joint, "flexor")][1]
    for joint in ANCHORED:
        pair = T.pulls(joint)
        assert [p.tendon for p in pair] == list(RT.tendon_names(joint)) and pair[0].anchor != pair[1].anchor
        assert all(p.link in K.LINK_PARENT for p in pair)


def test_thumb_abduction_rises_on_its_extensor_unlike_every_flexion_joint():
    """The kinematics opens the thumb's CMC joint as J14 rises (its angle there is YOKE - SPLAY_MIN - J14), so
    J14's spool winds on the tendon in the metacarpal's dorsal channel, the pair's first, from its inner seat.
    A rule that always wound on the second tendon would turn J14 backwards. Every abduction joint also rises on
    its first tendon, the '+' one."""
    assert T.raises("thumb_cmc_abd") == 0 and RT.tendon_names("thumb_cmc_abd")[0] == "extensor"
    home = K.link_transforms()["thumb_rotor"]
    cmc = lambda a: K.link_transforms({"thumb_cmc_abd": a})["thumb_metacarpal"]  # noqa: E731
    bend = lambda a: math.degrees(math.acos(float((np.linalg.inv(home @ K.PLACE_YOKE) @ cmc(a))[2, 2])))  # noqa: E731  metacarpal from the yoke's arm
    assert bend(0.0) == pytest.approx(P.THUMB_YOKE_DEG - P.THUMB_SPLAY_MIN_DEG) and bend(60.0) == pytest.approx(bend(0.0) - 60.0)
    assert all(T.raises(j.name) == 1 for j in P.JOINTS if j.name.endswith("_flex"))
    assert all(T.raises(j.name) == 0 for j in P.JOINTS if j.name.endswith("_mcp_abd"))
    assert T.horn_turn("thumb_cmc_abd") == F.joint_seats("thumb_cmc_abd")[0].winds == -F.joint_seats("thumb_cmc_abd")[1].winds


# --- Thumb rotation, through the gear ------------------------------------------------------
def test_thumb_rotation_goes_through_the_gear_to_the_rope_that_turns_the_drum():
    """As J13 rises the kinematics turns the rotor clockwise seen from +Z. The gears mesh on their outsides, so
    the drum turns counter-clockwise, 1.5 times as far, and the rope that turns it that way is the one in the
    drum's distal groove, 'b', which takes the spool's outer seat."""
    rotor = T.spin("thumb_rotor", "thumb_cmc_rot", 30.0)
    pinion = T.spin("thumb_pinion", "thumb_cmc_rot", 30.0)
    assert rotor[2] == pytest.approx(-T.STEP_DEG) and abs(rotor[0]) + abs(rotor[1]) < 1e-9
    assert T.gears_reverse() and P.THUMB_GEAR_CENTRES == pytest.approx(P.THUMB_GEAR_MODULE * (P.THUMB_PINION_TEETH + P.THUMB_DRIVEN_TEETH) / 2)
    assert pinion[2] == pytest.approx(-rotor[2] * P.THUMB_DRIVEN_TEETH / P.THUMB_PINION_TEETH), "the kinematics' pinion is not on the other side of the mesh"
    assert T.drum_turn() == 1 == int(math.copysign(1, pinion[2]))
    k = T.raises("thumb_cmc_rot")
    assert k == 1 and RT.tendon_names("thumb_cmc_rot")[k] == "b" and [s.sense for s in palm.rot_seats()] == [-1, 1]
    # a second route: the drum's rim, where each rope leaves it, moves towards the seat of the rope being wound on at the forearm
    before, after = K.link_transforms({"thumb_cmc_rot": 30.0}), K.link_transforms({"thumb_cmc_rot": 30.0 + T.STEP_DEG})
    for i, seat in enumerate(palm.rot_seats()):
        on_drum = np.linalg.inv(before["thumb_pinion"]) @ [*seat.at(seat.tangent), 1.0]
        moved = (after["thumb_pinion"] @ on_drum - before["thumb_pinion"] @ on_drum)[:3]
        assert (float(moved @ np.array(seat.d3)) > 0) == (i == k), i
    assert T.horn_turn("thumb_cmc_rot") == F.joint_seats("thumb_cmc_rot")[k].winds


# --- Forearm roll, direct --------------------------------------------------------------------
def test_roll_horn_turns_as_the_forearm_does_seen_from_the_hub():
    """The roll servo stands in the base under the hub, shaft up the forearm's axis, so seen from its horn a
    rising J18, which the kinematics turns about +Z, is counter-clockwise."""
    assert F.MG996R_TOP < F.HUB_Z0 < P.FOREARM_END_Z and F.MG996R_TOP - P.MG996R.height > F.BASE_Z0
    assert T.roll_horn().tolist() == [0.0, 0.0, 1.0]
    assert T.spin("forearm", "forearm_roll", 0.0) == pytest.approx([0.0, 0.0, T.STEP_DEG])
    moved = K.point(K.link_transforms({"forearm_roll": 1.0})["forearm"], 10.0, 0.0, 0.0)
    assert moved[1] > 0 and T.roll_turn() == 1 == T.horn_turn("forearm_roll")


# --- The model follows the geometry -----------------------------------------------------------
def test_a_joint_moved_to_the_rows_other_spool_turns_the_other_way(monkeypatch):
    """The two spools of a row mirror each other. Swap the slots of J01 and J02, which share a row, and both
    turns flip; nothing else moves."""
    before = T.horn_turns()
    order = F.slot_joints()
    a, b = order.index("index_mcp_abd"), order.index("index_mcp_flex")
    assert F.slots()[a][:2] == F.slots()[b][:2] and F.slots()[a][2] == -F.slots()[b][2], "not the two spools of one row"
    order[a], order[b] = order[b], order[a]
    monkeypatch.setattr(F, "slot_joints", lambda: order)
    after = T.horn_turns()
    assert {n for n in before if before[n] != after[n]} == {"index_mcp_abd", "index_mcp_flex"}


def test_a_pair_wound_the_other_way_round_turns_the_other_way(monkeypatch):
    """Give the flex pairs' flexor the inner seat and every flexion joint, and J14, turns the other way."""
    before = T.horn_turns()
    names = RT.tendon_names
    monkeypatch.setattr(RT, "tendon_names", lambda joint: names(joint)[::-1] if names(joint) == ("extensor", "flexor") else names(joint))
    after = T.horn_turns()
    flex = {n for n in ANCHORED if not n.endswith("_mcp_abd")}
    assert len(flex) == 10 and all(names(n) == ("extensor", "flexor") for n in flex) and {n for n in before if before[n] != after[n]} == flex


@pytest.mark.parametrize("joint", ["index_mcp_abd", "ring_pip_flex", "thumb_cmc_rot", "thumb_cmc_abd", "thumb_mcp_flex", "forearm_roll"])
def test_a_joint_the_kinematics_turns_the_other_way_turns_its_horn_the_other_way(monkeypatch, joint):
    """Mirror one joint's angle about its mid-range in the kinematics: its horn's turn flips and no other does."""
    before = T.horn_turns()
    real, j = K.link_transforms, P.JOINT_BY_NAME[joint]

    def mirrored(q=None, *, strict=True):
        q = dict(q or {})
        q[joint] = j.lo + j.hi - q.get(joint, j.home)
        return real(q, strict=strict)

    monkeypatch.setattr(K, "link_transforms", mirrored)
    after = T.horn_turns()
    assert {n for n in before if before[n] != after[n]} == {joint}


def test_thumb_rotation_follows_the_drum_ropes_and_the_kind_of_mesh(monkeypatch):
    """Swap the sides the two J13 ropes leave the drum by, or make the mesh a ring gear's, and J13's horn turns
    the other way. Both at once put it back."""
    before = T.horn_turn("thumb_cmc_rot")
    monkeypatch.setattr(P, "THUMB_ROT_SENSE", tuple(-s for s in P.THUMB_ROT_SENSE))
    assert T.horn_turn("thumb_cmc_rot") == -before
    ring = P.THUMB_GEAR_MODULE * (P.THUMB_DRIVEN_TEETH - P.THUMB_PINION_TEETH) / 2
    monkeypatch.setattr(P, "THUMB_GEAR_CENTRES", ring)
    assert not T.gears_reverse() and T.horn_turn("thumb_cmc_rot") == before
    monkeypatch.setattr(P, "THUMB_ROT_SENSE", tuple(-s for s in P.THUMB_ROT_SENSE))
    assert T.horn_turn("thumb_cmc_rot") == -before
    monkeypatch.setattr(P, "THUMB_GEAR_CENTRES", ring + 1.0)
    with pytest.raises(ValueError, match="do not mesh"):
        T.gears_reverse()


def test_roll_follows_the_side_of_the_servo_its_hub_is_on(monkeypatch):
    """Stand the roll servo on its head, hub below it, and J18's horn turns the other way seen from the horn."""
    assert T.roll_turn() == 1
    monkeypatch.setattr(F, "HUB_Z0", F.MG996R_TOP - P.MG996R.height - 1.0)
    assert T.roll_horn().tolist() == [0.0, 0.0, -1.0] and T.horn_turn("forearm_roll") == -1


def test_wrist_turns_follow_the_rope_each_spool_winds_on(monkeypatch):
    """The wrist's two come from cad.wrist_bay: have each spool wind on its other rope and both turns flip."""
    from cad import wrist_bay

    assert (T.horn_turn("wrist_pitch"), T.horn_turn("wrist_yaw")) == (-1, -1)
    real = wrist_bay.pulls
    other = {"P-": "P+", "P+": "P-", "Y+": "Y-", "Y-": "Y+"}
    monkeypatch.setattr(wrist_bay, "pulls", lambda joint: other[real(joint)])
    assert (T.horn_turn("wrist_pitch"), T.horn_turn("wrist_yaw")) == (1, 1)


def test_a_pair_that_does_not_pull_against_itself_is_refused(monkeypatch):
    """Anchor both tendons of a pair on one side and the model stops, not guesses."""
    monkeypatch.setattr(T, "side", lambda tendon: 1)
    with pytest.raises(ValueError, match="do not pull against each other"):
        T.raises("index_mcp_flex")


# --- The record -----------------------------------------------------------------------------------
def test_decisions_e9_lists_the_turn_of_every_joint():
    from pathlib import Path

    row = next(ln for ln in (Path(__file__).resolve().parents[1] / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| E9 |"))
    say = lambda codes: ", ".join(codes[:-1]) + " and " + codes[-1]  # noqa: E731
    cw, ccw = ([j.code for j in P.JOINTS if j.turn == way] for way in (-1, 1))
    assert f"clockwise at {say(cw)}, counter-clockwise at {say(ccw)}" in row and len(cw) + len(ccw) == 18
    assert "`tools/turns.py`" in row and "`Joint.turn`" in row and "seen from the horn with the shaft pointing at the viewer" in row
    rp, rd = (P.THUMB_GEAR_MODULE * n / 2 for n in (P.THUMB_PINION_TEETH, P.THUMB_DRIVEN_TEETH))
    assert f"their centres are {P.THUMB_GEAR_CENTRES:g} mm apart, the sum of their pitch radii, {rp:g} and {rd:g} mm" in row
    assert f"{P.THUMB_YOKE_DEG:g}° − {P.THUMB_SPLAY_MIN_DEG:g}° − J14" in row and f"within {STRAIGHT_DEG:g}° of straight" in row


# --- What the builder is told to look for -------------------------------------------------------
@pytest.mark.parametrize("joint", P.JOINTS, ids=lambda j: j.code)
def test_what_a_rising_angle_looks_like_is_what_the_kinematics_does(joint):
    """docs/calibration.md section 5 and the build guide tell the builder what each joint does as its angle
    rises, in tools.turns.rising's words. Each phrase is held to the kinematics, 10 degrees up from mid-range.
    Frame (decisions M1): +X towards the thumb, -Y palmar, +Z towards the fingertips."""
    name, said = joint.name, T.rising(joint.name)
    mid = (joint.lo + joint.hi) / 2
    a, b = K.link_transforms({name: mid}), K.link_transforms({name: mid + 10.0})
    tips = lambda q: K.fingertips({name: q})  # noqa: E731
    chain = name.split("_", 1)[0]
    if name.endswith("_mcp_abd"):
        assert said == "the finger swings towards the thumb"
        assert tips(mid + 10)[chain][0] > tips(mid)[chain][0] + 5 and K.fingertips()["thumb"][0] > max(K.fingertips()[f][0] for f in P.FINGER_NAMES)
    elif name.endswith("_flex"):
        assert said == f"the joint curls, closing the {'thumb' if chain == 'thumb' else 'finger'}"
        link = T.pulls(name)[0].link  # the link the joint turns; its own -Y is its palmar side
        moved = np.linalg.inv(a[link]) @ b[link] @ [0.0, 0.0, 10.0, 1.0]
        assert moved[1] < -1.0 and RT.tendon_names(name)[T.raises(name)] == "flexor"
    elif name == "thumb_cmc_rot":
        assert said == "the thumb swings round in front of the palm"
        assert tips(joint.hi)["thumb"][1] < tips(joint.lo)["thumb"][1] - 20 and tips(mid + 10)["thumb"][1] < tips(mid)["thumb"][1]
        assert tips(joint.lo)["thumb"][0] > P.PALM_WIDTH / 2 > tips(joint.hi)["thumb"][0], "beside the palm at 0, in front of it at 90"
    elif name == "thumb_cmc_abd":
        assert said == "the thumb swings out, away from the fingers"
        lean = lambda q: math.degrees(math.acos(float(K.link_transforms({name: q})["thumb_metacarpal"][2, 2])))  # noqa: E731  from the fingers' direction, +Z
        assert lean(joint.lo) == pytest.approx(P.THUMB_SPLAY_MIN_DEG) and lean(mid + 10) == pytest.approx(lean(mid) + 10)
        gap = lambda q: float(np.linalg.norm(tips(q)["thumb"] - tips(q)["index"]))  # noqa: E731
        assert gap(mid + 10) > gap(mid) + 5
    else:
        palm_before, palm_after = K.skeleton({name: mid})["arm"][-1], K.skeleton({name: mid + 10.0})["arm"][-1]
        if name == "wrist_pitch":
            assert said == "the hand bends towards its palm" and palm_after[1] < palm_before[1] - 5
        elif name == "wrist_yaw":
            assert said == "the hand tilts towards its thumb side" and palm_after[0] > palm_before[0] + 5
        else:
            assert said == "the forearm turns counter-clockwise, seen from the fingertips"
            assert T.spin("forearm", name, mid)[2] > 0  # about +Z, which points from the base at the fingertips
            assert K.point(b["forearm"], 10.0, 0.0, 0.0)[1] > K.point(a["forearm"], 10.0, 0.0, 0.0)[1]


def test_wound_on_names_the_tendon_and_seat_the_model_uses():
    said = {j.code: T.wound_on(j.name) for j in P.JOINTS}
    assert said["J01"] == "+, inner seat" and said["J02"] == "flexor, outer seat" and said["J13"] == "b, outer seat"
    assert said["J14"] == "extensor, inner seat" and said["J16"] == "palmar rope" and said["J17"] == "+X rope" and said["J18"] == "direct"
    for j in P.JOINTS:
        if j.servo == "MG90S":
            k = T.raises(j.name)
            assert said[j.code] == f"{RT.tendon_names(j.name)[k]}, {'inner' if k == 0 else 'outer'} seat"
    # the names the build docs give the builder: 'a' is the rope in the drum's groove nearer the wrist
    grooves = thumb.drum_grooves()
    assert grooves[0][2] < grooves[1][2] and RT.tendon_names("thumb_cmc_rot") == ("a", "b") and palm.rot_seats()[0].z == grooves[0][2]
