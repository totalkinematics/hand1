"""PIP-to-DIP coupler checks (cad/coupler.py; docs/decisions.md M5).

The link is a closed 4-bar, so the coupled joint is not exactly ratio x driving joint. These
tests hold it to COUPLER_MAX_ERROR_DEG over the whole range, check that the kinematics pose
the link on both its pivots, and check on the meshes that the link, the ear and the slots
never touch over the range. The meshes are the committed STLs, which tests/test_cad.py holds
to the CAD.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from cad import coupler
from cad import kinematics as K
from cad import parameters as P
from cad.fingers import section

ROOT = Path(__file__).resolve().parents[1]
CHAINS = coupler.CHAINS
FIRST = {c: f"{c}_{'metacarpal' if c == 'thumb' else 'proximal'}" for c in CHAINS}
MIDDLE = {c: f"{c}_{'proximal' if c == 'thumb' else 'intermediate'}" for c in CHAINS}


def test_every_finger_and_the_thumb_has_a_coupler():
    assert set(P.COUPLER) == set(CHAINS) == {*P.FINGER_NAMES, "thumb"}
    assert P.PIP_DIP_RATIO == 0.7  # the name and value that glove1 and the firmware read
    assert "#define PIP_DIP_RATIO 0.7f" in (ROOT / "firmware" / "config.h").read_text()
    for c in CHAINS:
        k = coupler.linkage(c)
        assert k.ratio == (P.THUMB_IP_RATIO if c == "thumb" else P.PIP_DIP_RATIO)
        assert k.hi == P.JOINT_BY_NAME[k.joint].hi and k.ground == P.FINGER_LENGTHS[c][1]


@pytest.mark.parametrize("chain", CHAINS)
def test_coupled_joint_tracks_its_ratio_over_the_whole_range(chain: str):
    k = coupler.linkage(chain)
    assert k.dip(0.0) == pytest.approx(0.0, abs=1e-9)  # straight finger, straight tip
    angles = np.linspace(0.0, k.hi, 201)
    dips = np.array([k.dip(float(t)) for t in angles])
    assert np.all(np.diff(dips) > 0.0), "the coupled joint must only ever follow the driving joint"
    worst = float(np.max(np.abs(dips - k.ratio * angles)))
    assert worst <= P.COUPLER_MAX_ERROR_DEG, f"{chain}: {worst:.2f} degrees off {k.ratio} x {k.joint}"
    assert k.worst_error()[0] == pytest.approx(worst, abs=1e-9)
    assert dips[-1] == pytest.approx(k.ratio * k.hi, abs=P.COUPLER_MAX_ERROR_DEG)


@pytest.mark.parametrize("chain", CHAINS)
def test_link_keeps_its_length_and_stays_off_its_dead_points(chain: str):
    k = coupler.linkage(chain)
    for t in np.linspace(0.0, k.hi, 101):
        a, b = k.pivots(float(t))
        assert np.hypot(a[0] - b[0], a[1] - b[1]) == pytest.approx(k.length, abs=1e-9)
        u = np.array([b[0] - a[0], b[1] - a[1]]) / k.length
        arm_first = a[0] * u[1] - a[1] * u[0]  # the link's moment arm about each joint axis
        arm_second = (b[0] * u[1] - (b[1] - k.ground) * u[0])
        # dorsal of the first joint, palmar of the second, at every angle: the smallest arm is the pinky's 0.73 mm when straight
        assert arm_first > 0.5 and arm_second < -1.0, f"{chain} at {t:.0f}: arms {arm_first:.2f}, {arm_second:.2f} mm"


@pytest.mark.parametrize("chain", CHAINS)
def test_kinematics_pose_the_link_on_both_pivots(chain: str):
    k = coupler.linkage(chain)
    for t in np.linspace(0.0, k.hi, 21):
        T = K.link_transforms({k.joint: float(t)})
        eye_a, eye_b = K.point(T[f"{chain}_coupler"]), K.point(T[f"{chain}_coupler"], z=k.length)
        z0 = P.FINGER_LENGTHS[chain][0]
        assert eye_a == pytest.approx(K.point(T[FIRST[chain]], 0.0, k.a0[0], z0 + k.a0[1]), abs=1e-9)
        assert eye_b == pytest.approx(K.point(T[f"{chain}_distal"], 0.0, *k.b0), abs=1e-6)
        rel = np.linalg.inv(T[MIDDLE[chain]]) @ T[f"{chain}_distal"]
        assert np.degrees(np.arctan2(rel[2, 1], rel[1, 1])) == pytest.approx(k.dip(float(t)), abs=1e-6)


@pytest.fixture(scope="module")
def meshes() -> dict[str, trimesh.Trimesh]:
    return {i.name: trimesh.load(ROOT / "stl" / i.stl, force="mesh") for i in K.INSTANCES if i.name.split("_")[0] in CHAINS}


@pytest.mark.parametrize("chain", CHAINS)
def test_coupler_runs_clear_over_the_range(chain: str, meshes):
    """The link against the two phalanges it crosses, and the ear against the intermediate,
    at 41 angles: never touching, and never nearer than a third of the sliding clearance
    (the slots are cut from 21 poses of a link grown by the whole clearance)."""
    k = coupler.linkage(chain)
    link, ear_part, mid, tip = f"{chain}_coupler", FIRST[chain], MIDDLE[chain], f"{chain}_distal"
    floor = P.CLEARANCE / 3
    for t in np.linspace(0.0, k.hi, 41):
        T = K.instance_transforms({k.joint: float(t)})
        mgr = trimesh.collision.CollisionManager()
        mgr.add_object("link", meshes[link], T[link])
        for other in (mid, tip):
            gap = mgr.min_distance_single(meshes[other], T[other])
            assert gap >= floor, f"{link} to {other} at {t:.0f} degrees: {gap:.3f} mm"
        own = trimesh.collision.CollisionManager()
        own.add_object("first", meshes[ear_part], T[ear_part])
        gap = own.min_distance_single(meshes[mid], T[mid])
        assert gap >= P.CLEARANCE - 0.05, f"{ear_part} to {mid} at {t:.0f} degrees: {gap:.3f} mm"


@pytest.mark.parametrize("chain", CHAINS)
def test_slot_leaves_the_phalanx_its_skin_and_its_tendon_bore(chain: str):
    k = coupler.linkage(chain)
    lengths = P.FINGER_LENGTHS[chain]
    _, t_first = section(chain, lengths[0])
    radius = float(np.hypot(*k.a0))
    assert radius + coupler.R_EYE + P.CLEARANCE + P.COUPLER_SKIN <= t_first / 2 + 1e-9, "dorsal skin over pivot A's sweep"
    assert radius - coupler.R_PIN - P.AXLE_CLEAR_BORE / 2 >= P.COUPLER_EYE_WALL  # ear between the axle and the journal
    assert coupler.X0 > -P.TENDON_PAIR_X + P.TENDON_BORE / 2  # the slot does not open into the PIP tendon bore
    assert coupler.EAR_X[0] - coupler.X0 == pytest.approx(P.CLEARANCE)
    assert coupler.LINK_X[0] - coupler.EAR_X[1] == pytest.approx(P.COUPLER_GAP)
    yb, zb = k.b0
    _, t_tip = section(chain, lengths[0] + lengths[1] + zb)
    assert yb - coupler.R_PIN + t_tip / 2 >= P.MIN_WALL - P.NOZZLE  # PETG under the dowel: three perimeters
    assert np.hypot(yb, zb) - coupler.R_PIN - P.PIN_BORE / 2 >= P.MIN_WALL  # and between it and the DIP pin
    assert 8 <= coupler.pin_length(chain) <= 22  # cut from the BOM's 2 x 22 mm dowels


def test_coupler_tool_separates_error_from_penalty_and_fails_closed(monkeypatch, capsys):
    """OPUS-R24-5: tools/coupler.py separates tracking error (deg) from clearance penalty (mm),
    validates chain names, and exits non-zero when a candidate cannot close, incurs clearance
    penalty > 0, or exceeds COUPLER_MAX_ERROR_DEG."""
    import math

    from tools import coupler as coupler_tool

    with pytest.raises(ValueError, match="unknown coupler chain"):
        coupler_tool.evaluate("not_a_chain", (4.0, 10.0, -3.0, 5.0))
    with pytest.raises(ValueError, match="unknown coupler chain"):
        coupler_tool.search("not_a_chain")
    assert coupler_tool.main(["not_a_chain"]) == 2
    assert "unknown coupler chain" in capsys.readouterr().err

    # Every committed P.COUPLER entry closes cleanly within COUPLER_MAX_ERROR_DEG
    for chain in CHAINS:
        err, pen, closes = coupler_tool.evaluate(chain, P.COUPLER[chain])
        assert closes and err <= P.COUPLER_MAX_ERROR_DEG and pen < 1e-3, (chain, err, pen, closes)

    # Deliberately impossible parameters that cannot close return (inf, inf, False)
    err_nc, pen_nc, closes_nc = coupler_tool.evaluate("index", (4.0, -60.0, -0.5, 0.5))
    assert not closes_nc and math.isinf(err_nc) and math.isinf(pen_nc)

    # Deliberately close-to-axle parameters incur clearance penalty > 0 separate from tracking error
    err_pen, pen_pen, closes_pen = coupler_tool.evaluate("index", (0.2, 0.0, -0.2, 5.0))
    assert closes_pen and pen_pen > 0.0 and math.isfinite(err_pen)

    # CLI fails closed (rc=1, INFEASIBLE on stderr) on clearance penalty > 0, non-closing, or excess error
    monkeypatch.setattr(coupler_tool, "search", lambda ch: (P.COUPLER[ch], 1.5, 0.25))
    assert coupler_tool.main(["index"]) == 1
    captured = capsys.readouterr()
    assert "INFEASIBLE" in captured.err and "clearance penalty 0.2500 mm" in captured.err and captured.out == ""

    monkeypatch.setattr(coupler_tool, "search", lambda ch: (P.COUPLER[ch], math.inf, math.inf))
    assert coupler_tool.main(["index"]) == 1
    captured = capsys.readouterr()
    assert "INFEASIBLE" in captured.err and "cannot close" in captured.err and captured.out == ""

    monkeypatch.setattr(coupler_tool, "search", lambda ch: (P.COUPLER[ch], P.COUPLER_MAX_ERROR_DEG + 0.5, 0.0))
    assert coupler_tool.main(["index"]) == 1
    captured = capsys.readouterr()
    assert "INFEASIBLE" in captured.err and captured.out == ""

    # Feasible candidate reports tracking error and penalty separately and exits 0
    monkeypatch.setattr(coupler_tool, "search", lambda ch: (P.COUPLER[ch], 1.89, 0.0))
    assert coupler_tool.main(["index"]) == 0
    ok_out = capsys.readouterr().out
    assert "worst error 1.89 deg, penalty 0.0000 mm" in ok_out
