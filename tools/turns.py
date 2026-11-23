"""hand1 servo directions: which way each servo's horn turns as its joint's angle rises.

Usage: uv run python tools/turns.py

A servo turns its horn one way for a longer pulse. A joint's angle rises when its spool turns one
particular way, and that way is not the same for every joint: the two spools of a row mirror each
other, and not every pair has its raising tendon in the same groove. horn_turn() works the way out
for all 18 joints from the CAD, seen from the horn with the shaft pointing at the viewer: +1
counter-clockwise, -1 clockwise. Nothing here is a typed-in result (docs/decisions.md E9).

- A finger or thumb tendon joint (J01 to J12, J14, J15). cad/kinematics.py turns the joint by one
  degree. Of its two tendons, the one whose anchor moves the way that tendon pulls it is the one
  the turn takes in, so it is the one the spool winds on (raises()). Its seat in the row comb gives
  the way the spool turns to wind it on (cad.forearm.RowSeat.winds).
- Thumb rotation (J13), through its gear. The kinematics gives the rotor's turn. The two gears mesh
  on their outsides, so the pinion and its drum turn the other way (drum_turn()). The rope that
  turns the drum that way (cad.palm.RotSeat.sense) is the one the forearm spool winds on.
- Wrist pitch and yaw (J16, J17): cad.wrist_bay.spool_turn(), from the four wrist ropes.
- Forearm roll (J18), direct: the roll servo stands in the base and its horn carries the forearm, so
  the horn turns as the kinematics turns the forearm, seen from the hub's side of the servo.

cad/parameters.py cannot import the CAD, so each result is typed there as Joint.turn, as the ratios
are (decisions L3), and tests/test_turns.py fails if one differs from this model. Joint.sign, which the
firmware and the app apply, is that turn against the turn the servo model makes for a longer pulse
(SERVO_PULSE_TURN), which the bench test measures.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from cad import fingers, palm, wrist_bay  # noqa: E402
from cad import forearm as F  # noqa: E402
from cad import kinematics as K  # noqa: E402
from cad import parameters as P  # noqa: E402
from cad import routes as RT  # noqa: E402
from tools import loads as L  # noqa: E402

STEP_DEG = 1.0  # the rise in a joint's angle the model looks at
WORDS = {1: "counter-clockwise", -1: "clockwise"}


@dataclass(frozen=True)
class Pull:
    """One tendon of a pair at its hand end: the link it is anchored in, its anchor in that link's
    frame, and the unit direction it pulls the anchor in, back down its channel towards the joint."""

    tendon: str
    link: str
    anchor: tuple[float, float, float]
    along: tuple[float, float, float]


def side(tendon: str) -> int:
    """The side of its link a tendon is anchored on, from its name: the '+' tendon of an abduction pair on the
    knuckle block's +X side, the extensor of a flex pair in the dorsal (+Y) channel (cad.palm.COMB_ROWS,
    tools.loads.palm_rope and the build guide's pictures use the names the same way)."""
    return 1 if tendon in ("+", "extensor") else -1


def chain_joint(joint: str) -> tuple[str, int]:
    """(chain, phalanx index) of the link a flex pair is anchored in: 0 for the chain's first flex joint."""
    chain, kind = joint.split("_", 1)
    first = "cmc_abd" if chain == "thumb" else "mcp_flex"
    return chain, 0 if kind == first else 1


def pulls(joint: str) -> tuple[Pull, Pull]:
    """A finger or thumb tendon joint's two tendons where they are anchored, in cad.routes.tendon_names order:
    the first takes its spool's inner seat. The anchors are where cad/palm.py and cad/fingers.py cut them."""
    chain, kind = joint.split("_", 1)
    names = RT.tendon_names(joint)
    back = (0.0, 0.0, -1.0)
    if kind == "mcp_abd":
        z = palm.knuckle_dims(chain)[2] - P.FERRULE_POCKET_DEPTH
        return tuple(Pull(t, f"{chain}_knuckle", (side(t) * palm.abd_anchor_x(chain), 0.0, z), back) for t in names)
    chain, i = chain_joint(joint)
    links = K.THUMB_NAMES if chain == "thumb" else fingers.PHALANX_NAMES
    (x,) = [x for x, anchor in fingers._channels(i) if anchor]
    y, z = L.channel_offset_mm(chain, i), L.body_end_mm(chain, i) - P.FERRULE_POCKET_DEPTH
    return tuple(Pull(t, f"{chain}_{links[i]}", (x, side(t) * y, z), back) for t in names)


def _poses(joint: str, at: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Every link's pose with the joint at `at` and at STEP_DEG more, every other joint at home."""
    return K.link_transforms({joint: at}), K.link_transforms({joint: at + STEP_DEG})


def _places(joint: str) -> tuple[float, float, float]:
    """Where in a joint's range the model looks: its low end, the middle, and STEP_DEG short of its high end."""
    j = P.JOINT_BY_NAME[joint]
    return j.lo, (j.lo + j.hi) / 2 - STEP_DEG / 2, j.hi - STEP_DEG


def taken_in(joint: str, pull: Pull, at: float) -> float:
    """How far a rise of STEP_DEG from `at` moves a tendon's anchor the way the tendon pulls it, mm. Positive:
    the turn takes that tendon in. Negative: it pays it out. The pull's direction is taken half way through
    the step, which makes the travel the tendon's moment arm times the step's sine, wherever along its channel
    the anchor is."""
    before, after = _poses(joint, at)
    moved = K.point(after[pull.link], *pull.anchor) - K.point(before[pull.link], *pull.anchor)
    half_way = (before[pull.link][:3, :3] + after[pull.link][:3, :3]) / 2
    return float(moved @ (half_way @ np.array(pull.along)))


def raises(joint: str) -> int:
    """Which of a joint's two tendons its spool winds on as the angle rises: 0 the first (inner seat), 1 the
    second (outer seat). Raises if the pair is not antagonistic everywhere in the range."""
    if joint == "thumb_cmc_rot":
        (k,) = [k for k, seat in enumerate(palm.rot_seats()) if seat.sense == drum_turn()]
        return k
    found = set()
    for at in _places(joint):
        travel = [taken_in(joint, p, at) for p in pulls(joint)]
        if not travel[0] * travel[1] < 0:
            raise ValueError(f"{joint} at {at}: its two tendons do not pull against each other ({travel})")
        found.add(0 if travel[0] > 0 else 1)
    (k,) = found
    return k


def spin(link: str, joint: str, at: float) -> np.ndarray:
    """The rotation vector, degrees, by which a rise of STEP_DEG in the joint turns a link, in the base frame
    (the hand's frame while the wrist and roll are at home)."""
    before, after = _poses(joint, at)
    r = after[link][:3, :3] @ before[link][:3, :3].T
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2
    n = float(np.linalg.norm(v))
    return v if n < 1e-12 else v / n * math.degrees(math.asin(min(n, 1.0)))


def gears_reverse() -> bool:
    """Whether the thumb's two gears turn opposite ways: they do when they mesh on their outsides, their centres
    the sum of their pitch radii apart. A ring gear's would be the difference apart and would turn the same way."""
    rp, rd = (P.THUMB_GEAR_MODULE * n / 2 for n in (P.THUMB_PINION_TEETH, P.THUMB_DRIVEN_TEETH))
    if math.isclose(P.THUMB_GEAR_CENTRES, rp + rd):
        return True
    if math.isclose(P.THUMB_GEAR_CENTRES, abs(rd - rp)):
        return False
    raise ValueError("the thumb's gears do not mesh at THUMB_GEAR_CENTRES")


def drum_turn() -> int:
    """Which way the thumb's drum turns as J13 rises, seen from +Z: +1 counter-clockwise. The rotor's turn is the
    kinematics', and the drum is on the pinion, on the other side of the mesh."""
    turns = {math.copysign(1.0, spin("thumb_rotor", "thumb_cmc_rot", at)[2]) for at in _places("thumb_cmc_rot")}
    (rotor,) = turns
    return int(-rotor if gears_reverse() else rotor)


def roll_horn() -> np.ndarray:
    """Unit vector from the roll servo's body out through its horn, in the base frame: towards the hub it carries."""
    body = F.MG996R_TOP - P.MG996R.height / 2
    return np.array([0.0, 0.0, math.copysign(1.0, F.HUB_Z0 - body)])


def roll_turn() -> int:
    """Which way the roll servo's horn turns as J18 rises, seen from the horn. The servo's body is fixed in the
    base and its horn carries the forearm, so the horn turns as the forearm does."""
    turns = {math.copysign(1.0, float(spin("forearm", "forearm_roll", at) @ roll_horn())) for at in _places("forearm_roll")}
    (turn,) = turns
    return int(turn)


def horn_turn(joint: str) -> int:
    """Which way a joint's servo has to turn its horn as the joint's angle rises, seen from the horn with the
    shaft pointing at the viewer: +1 counter-clockwise, -1 clockwise."""
    if joint == "forearm_roll":
        return roll_turn()
    if joint in P.WRIST_SERVO_JOINTS:
        return wrist_bay.spool_turn(joint)
    return F.joint_seats(joint)[raises(joint)].winds


def horn_turns() -> dict[str, int]:
    return {j.name: horn_turn(j.name) for j in P.JOINTS}


def wound_on(joint: str) -> str:
    """What a joint's spool winds on as the angle rises, in a few words for the docs' table: the tendon by its
    name and its seat in the row comb, the wrist rope by the side of the hand it leaves, or 'direct'."""
    if joint == "forearm_roll":
        return "direct"
    if joint in P.WRIST_SERVO_JOINTS:
        start = wrist_bay.ropes()[wrist_bay.pulls(joint)].start
        if joint == "wrist_pitch":
            return "palmar rope" if start[1] < 0 else "dorsal rope"
        return "+X rope" if start[0] > 0 else "-X rope"
    k = raises(joint)
    return f"{RT.tendon_names(joint)[k]}, {F.joint_seats(joint)[k].kind} seat"


def rising(joint: str) -> str:
    """What a rising angle looks like on the built hand, for the check that each joint moves the way it is
    commanded (docs/calibration.md section 5). tests/test_turns.py holds each phrase to the kinematics."""
    if joint.endswith("_mcp_abd"):
        return "the finger swings towards the thumb"
    if joint == "thumb_cmc_rot":
        return "the thumb swings round in front of the palm"
    if joint == "thumb_cmc_abd":
        return "the thumb swings out, away from the fingers"
    if joint.endswith("_flex"):
        return "the joint curls, closing the thumb" if joint.startswith("thumb") else "the joint curls, closing the finger"
    return {
        "wrist_pitch": "the hand bends towards its palm",
        "wrist_yaw": "the hand tilts towards its thumb side",
        "forearm_roll": "the forearm turns counter-clockwise, seen from the fingertips",
    }[joint]


def how(joint: str) -> str:
    """One line on where a joint's turn comes from."""
    if joint == "forearm_roll":
        return "direct: the horn carries the forearm"
    if joint in P.WRIST_SERVO_JOINTS:
        return f"rope {wrist_bay.pulls(joint)} wound on"
    k = raises(joint)
    seat = F.joint_seats(joint)[k]
    where = f"{'+Y' if seat.side > 0 else '-Y'} face, {'+X' if seat.col > 0 else '-X'} spool, {seat.kind} seat"
    gear = ", through the gear" if joint == "thumb_cmc_rot" else ""
    return f"tendon '{RT.tendon_names(joint)[k]}' wound on{gear}: {where}"


def render() -> str:
    lines = [f"{'joint':5s} {'name':16s} {'servo':7s} {'horn turn':17s} {'sign':>4s}  from"]
    for j in P.JOINTS:
        turn = horn_turn(j.name)
        lines.append(f"{j.code:5s} {j.name:16s} {j.servo:7s} {WORDS[turn]:17s} {turn * P.SERVO_PULSE_TURN[j.servo]:+4d}  {how(j.name)}")
    lines.append("Sign: +1 if a rising angle needs a longer pulse. A longer pulse is taken to turn the horn "
                 + ", ".join(f"{WORDS[t]} on an {m}" for m, t in P.SERVO_PULSE_TURN.items()) + " (the bench test measures it).")
    return "\n".join(lines)


def main() -> int:
    print(render())
    wrong = [j.code for j in P.JOINTS if j.turn != horn_turn(j.name)]
    if wrong:
        print(f"Joint.turn in cad/parameters.py differs from the CAD at {', '.join(wrong)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
