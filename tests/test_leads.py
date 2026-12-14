"""The servo leads, the junction board and what feeds it (decisions E12): cad/leads.py and cad/leads.json."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from cad import forearm as F
from cad import kinematics as K
from cad import leads as LD
from cad import parameters as P

ROOT = Path(__file__).resolve().parents[1]
NAMES = sorted(LD.cables())


def test_every_forearm_servo_the_supply_and_the_band_have_a_route() -> None:
    assert LD.forearm_codes() == (*(j.code for j in K.MG90S_JOINTS), "J16", "J17")
    assert {j.code for j in P.JOINTS} - set(LD.forearm_codes()) == {"J18"}  # J18's servo is in the roll base
    assert set(LD.cables()) == {*LD.forearm_codes(), *LD.SUPPLY, *LD.BRANCH, *LD.SPLICE, *LD.BANDS}
    assert sum(LD.band_conductors(n) for n in LD.BANDS) == len(LD.forearm_codes())


def test_each_route_runs_from_its_exit_to_where_it_ends_and_a_supply_wire_through_its_splice() -> None:
    for name, (a, b) in LD.ends().items():
        pts = LD.cables()[name].points
        assert np.allclose(pts[0], a, atol=0.01) and np.allclose(pts[-1], b, atol=0.01), name
    for name, pol in zip(LD.SUPPLY, ("+V", "ground")):
        assert np.linalg.norm(LD.cables()[name].points - LD.splices()[pol], axis=1).min() < 0.01, name


def test_a_lead_comes_straight_down_onto_its_plug_and_a_wire_rises_straight_out_of_the_hub() -> None:
    for code in LD.forearm_codes():
        above, end = LD.cables()[code].points[-2:]
        assert above[1] - end[1] >= 3.0 - 0.01 and np.allclose((above - end)[[0, 2]], 0.0, atol=0.01), code
    for name in (*LD.SUPPLY, *LD.BANDS):
        start, up = LD.cables()[name].points[:2]
        assert up[2] - start[2] >= 3.0 - 0.01 and np.allclose((up - start)[:2], 0.0, atol=0.01), name
    for name in (*LD.SUPPLY, *LD.BRANCH):  # its bared end slides in under the board's hub end
        before, end = LD.cables()[name].points[-2:]
        assert end[2] - before[2] >= 3.0 - 0.01 and np.allclose((end - before)[:2], 0.0, atol=0.01), name


def test_each_board_holds_a_row_per_servo_in_joint_order_and_an_empty_row_for_the_supply() -> None:
    rows = LD.rows()
    assert [c for codes in LD.board_codes().values() for c in codes] == list(LD.forearm_codes())
    for board, codes in LD.board_codes().items():
        x, holes = LD.boards()[board]
        z0, z1 = LD.board_z(board)
        zs = [rows[c][2] for c in codes]
        assert all(a > b for a, b in zip(zs, zs[1:]))  # its first joint nearest the wrist
        assert holes == len(codes) + 1
        assert z1 - max(zs) == pytest.approx(P.STRIPBOARD_PITCH / 2) and min(zs) - z0 == pytest.approx(1.5 * P.STRIPBOARD_PITCH)
        env = F.junction_envelope(board).val().BoundingBox()
        assert (env.zmin, env.zmax) == pytest.approx((z0, z1))
        assert env.ymax - env.ymin == pytest.approx(sum(P.JUNCTION_STACK))
        assert (env.xmin + env.xmax) / 2 == pytest.approx(x)
        assert env.xmax - env.xmin == pytest.approx(max(P.JUNCTION_STRIPS * P.STRIPBOARD_PITCH, P.SERVO_PLUG_W))
        assert LD.outboard(board) * (LD.strip_x(board, "signal") - x) > 0  # signal strip away from the yaw servo
    for end in (*LD._wire_ends("ulnar").values(), *LD._wire_ends("radial").values()):  # insulation stops short of the board
        assert end[2] <= LD.board_z("ulnar")[0] - P.SUPPLY_WIRE_OD / 2 + 1e-9


def test_boards_clear_the_heads_and_nuts_on_the_spine() -> None:
    """The ulnar yaw bracket's screws come through the spine beside the ulnar board: the clash check does not model
    heads and nuts, so this does."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    fasteners = LD.fastener_envelopes()
    assert len(fasteners) >= 10
    for board in LD.boards():
        env = F.junction_envelope(board).val()
        gap = min(BRepExtrema_DistShapeShape(env.wrapped, f.wrapped).Value() for f in fasteners.values())
        assert gap >= 0.3, (board, gap)


@pytest.mark.parametrize("name", NAMES)
def test_cable_clears_fixed_parts_by_its_radius_and_moving_parts_on_edge(name: str) -> None:
    margins = LD.margins(LD.cables()[name])
    worst = min(margins)
    assert worst[0] >= 0.0, worst


def test_the_spare_slot_is_empty_and_the_only_place_a_cable_crosses_the_spine() -> None:
    tag = LD.slot_tag(*LD.spare_slot()[:3])
    fixed, moving = LD.obstacles()
    assert f"mg90s_{tag}" not in fixed and f"spool_{tag}" not in moving
    x0, x1, z0, z1 = LD.window()
    crossed = set()
    for cable in LD.cables().values():
        for p in LD.crossings(cable, 1, 0.0):
            assert x0 < p[0] < x1 and z0 < p[2] < z1, (cable.name, p)
            crossed.add(cable.name)
    exits = LD.exits()
    assert crossed == {c for c in LD.forearm_codes() if exits[c][1] < 0}  # every lead that leaves its case on the -Y side


def test_cables_fill_at_most_lead_fill_max_of_any_free_cross_section() -> None:
    occ, lo = LD.occupancy()
    worst = (0.0, 0.0, (), 0, 0.0)
    for axis in range(3):
        top = lo[axis] + occ.shape[axis] * LD.VOXEL
        for value in np.arange(lo[axis] + 1.0, top - 1.0, 1.0):
            for fill, area, names in LD.fills(axis, float(value)):
                if fill > worst[0]:
                    worst = (fill, area, names, axis, float(value))
    assert 0.0 < worst[0] <= P.LEAD_FILL_MAX, worst


def _bom_row(prefix: str) -> dict[str, str]:
    with open(ROOT / "bom" / "bom.csv", newline="") as f:
        (row,) = [r for r in csv.DictReader(f) if r["Part"].startswith(prefix)]
    return row


def test_short_leads_get_a_spliced_extension_the_bom_buys() -> None:
    short = LD.extensions_needed()
    assert short == tuple(j.code for j in K.MG90S_JOINTS if LD.needed_length(j.code) > P.MG90S_LEAD_LENGTHS[0])
    for code in short:  # one extension covers the shortest lead's gap with room for the splice
        assert LD.needed_length(code) - P.MG90S_LEAD_LENGTHS[0] + 30.0 <= P.LEAD_EXTENSION_LEN, code
    row = _bom_row("Servo extension lead")
    assert int(row["Qty"]) * 10 >= len(short)
    for code in ("J16", "J17"):
        assert LD.needed_length(code) <= P.MG996R_LEAD_LENGTH, code
    assert set(LD.extensions_needed(max(P.MG90S_LEAD_LENGTHS))) <= set(short)


def test_every_lead_turns_gently_enough_to_lay_by_hand() -> None:
    """No waypoint folds a cable back on itself: each turn is under 135 degrees. A supply wire's or branch's last
    turn, up under its board, is in its bared core (docs/wiring.md section 3.4), which bends tighter."""
    for cable in LD.cables().values():
        if len(cable.points) < 3:
            continue
        d = np.diff(cable.points, axis=0)
        d = d / np.linalg.norm(d, axis=1)[:, None]
        cos = np.einsum("ij,ij->i", d[:-1], d[1:])
        if cable.name in LD.SUPPLY + LD.BRANCH:
            cos = cos[:-1]
        if not len(cos):
            continue
        assert cos.min() > np.cos(np.radians(135.0)), (cable.name, np.degrees(np.arccos(cos.min())))


def test_the_shell_leaves_each_lead_room_to_bend_over_its_plug() -> None:
    """Neon re-check 2026-12-02, F2, and decisions E12: a lead bends over its plug under the dorsal shell, which curves
    down towards a board's outboard edge. From the top of each plug's outboard wire the shell keeps the room the docs
    give, and docs/wiring.md says how much."""
    import cadquery as cq

    from cad import forearm as F

    shell = F.forearm_items()["forearm_shell_dorsal_hub"].val()
    text = (ROOT / "docs" / "wiring.md").read_text()
    for board, least in (("ulnar", 4.4), ("radial", 7.9)):
        x, (z0, z1) = LD.strip_x(board, "signal"), LD.board_z(board)
        d = min(cq.Vertex.makeVertex(x, LD.plug_top(), z).distance(shell) for z in np.linspace(z0, z1, 5))
        assert d >= least, (board, d)
        assert f"{d:.1f} mm at the nearest" in text, (board, d)


def test_each_cable_solid_in_the_step_keeps_its_whole_length() -> None:
    """The STEP's tube for each cable holds at least its route's volume: a lossy boolean once left J07 at 0.67 mm3."""
    for cable in LD.cables().values():
        shape = LD.solid(cable)
        assert all(s.isValid() for s in shape.Solids()), cable.name
        assert shape.Volume() >= 0.95 * np.pi * cable.radius**2 * cable.length(), cable.name


def test_wiring_cut_lengths_cover_the_routes() -> None:
    """The band's upper lead, the supply wire's cut and the splice's place that docs/wiring.md gives cover the routes:
    a ribbon cut short cannot be lengthened."""
    import re

    from cad import forearm as F

    text = (ROOT / "docs" / "wiring.md").read_text()
    num = lambda pat: float(re.search(pat, text).group(1))  # noqa: E731
    cs = LD.cables()
    coil = F.clock_spring_envelope().val().BoundingBox()
    start = LD.band_ends()["band"][0]
    climb = (start[2] - coil.zmin) + (coil.xmax - P.ROLL_BAND_SLOT_R)  # coil's bottom edge and outer wrap to the slot's top
    upper = num(r"about (\d+) mm of upper lead")
    assert upper >= climb + cs["band"].length() + 25.0, (upper, climb)  # round the board's edge, solder and slack
    assert num(r"climbs about (\d+) mm") >= climb - 1.0 and num(r"then runs about (\d+) mm") >= cs["band"].length()
    lower = num(r"about (\d+) mm of lower lead")
    assert num(r"Cut a (\d+) cm length off") * 10 >= lower + upper + 290.0
    board = dict((b, n) for b, _, n in P.JUNCTION_BOARDS)["ulnar"] * P.STRIPBOARD_PITCH
    cut = num(r"Cut each supply wire (\d+) mm along it")
    for name in LD.SUPPLY:
        assert cut >= cs[name].length() + board + 5.0, name
        pts = cs[name].points
        along = np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
        pol = "+V" if name.endswith("+V") else "ground"
        k = int(np.argmin(np.linalg.norm(pts - LD.splices()[pol], axis=1)))
        assert abs(along[k - 1] - num(r"about (\d+) mm along it from the hub's top, where")) <= 3.0, name
