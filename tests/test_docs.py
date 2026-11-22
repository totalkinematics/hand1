"""Docs and naming checks (build task; decisions D8, E1, E2, E3).

The four guides and the README exist and cover what the build task asks for. The wiring
guide's pin map and channel table match cad/parameters.py, which the firmware and the
app also read. The project is called hand1 everywhere. The old name may appear only in
the local folder path and in decisions D8, the row that records the rename.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from cad import parameters as P

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
GUIDES = ("assembly.md", "wiring.md", "calibration.md", "safety.md")
OLD = "tk" + "hand"  # built from parts so this file does not contain the old name
FOLDER = "/users/tarushvkosgi/.t3/projects/" + OLD


@pytest.mark.parametrize("name", GUIDES)
def test_guide_exists_and_is_titled_hand1(name: str):
    text = (DOCS / name).read_text()
    assert text.startswith("# hand1 "), name
    assert len(text) > 2000, f"{name} looks unfinished"


def test_readme_covers_the_build():
    text = (ROOT / "README.md").read_text()
    assert text.startswith("# hand1")
    for needle in ("uv sync", "cad/build_all.py", "bom/total.py", "arduino-cli", "app/main.py", "--test-mode", "uv run pytest"):
        assert needle in text, needle
    for guide in GUIDES:
        assert f"docs/{guide}" in text, guide


def test_wiring_pins_and_addresses_match_parameters():
    text = (DOCS / "wiring.md").read_text()
    pins = {}
    for line in text.splitlines():
        m = re.match(r"^\| GP(\d+) \(pin \d+\) \| ([^|]+)\|", line)
        if m:
            pins[m.group(2).strip()] = int(m.group(1))
    assert pins.get("I2C0 SDA") == P.I2C_SDA_PIN
    assert pins.get("I2C0 SCL") == P.I2C_SCL_PIN
    assert pins.get("OE, active low") == P.PCA_OE_PIN
    for addr in P.PCA9685_ADDRESSES:
        assert f"0x{addr:02X}" in text
    assert "1 kΩ pull-up" in text  # decisions E1


def test_wiring_channel_table_matches_joint_map():
    text = (DOCS / "wiring.md").read_text()
    rows = re.findall(r"^\| J(\d\d)(?:–J(\d\d))? \| [^|]+ \| ([AB]) \| (\d+)(?:–(\d+))? \|$", text, re.M)
    got = {}
    for first, last, board, ch0, ch1 in rows:
        codes = range(int(first), int(last or first) + 1)
        chans = range(int(ch0), int(ch1 or ch0) + 1)
        assert len(codes) == len(chans)
        for code, ch in zip(codes, chans):
            got[f"J{code:02d}"] = ("AB".index(board), ch)
    assert got == {j.code: (j.board, j.channel) for j in P.JOINTS}


def test_wiring_documents_every_command_and_the_timeout():
    wiring = (DOCS / "wiring.md").read_text()
    for cmd in ("E", "X", "H", "S <joint> <deg>", "P <18 values>", "Q", "L", "C <joint> <trim>", "V"):
        assert f"| `{cmd}` |" in wiring, cmd
    for name in ("wiring.md", "safety.md"):
        assert f"{P.COMMAND_TIMEOUT_MS} ms" in (DOCS / name).read_text(), name


def test_hand1_name_in_package_firmware_and_app():
    assert 'name = "hand1"' in (ROOT / "pyproject.toml").read_text()
    assert '#define HAND1_NAME "hand1"' in (ROOT / "firmware" / "config.h").read_text()
    from app.main import TITLE

    assert TITLE == "hand1"


def _tracked_text_files():
    names = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True, timeout=60
    ).stdout.split()
    for rel in names:
        if rel.endswith(".stl"):
            continue
        try:
            yield rel, (ROOT / rel).read_text()
        except (UnicodeDecodeError, FileNotFoundError):
            continue


def test_old_name_only_in_folder_path_and_rename_record():
    bad = []
    for rel, text in _tracked_text_files():
        for n, line in enumerate(text.splitlines(), start=1):
            low = line.lower()
            if OLD not in low:
                continue
            if rel == "docs/decisions.md" and line.startswith("| D8 |"):
                continue
            if OLD in low.replace(FOLDER, ""):
                bad.append(f"{rel}:{n}: {line.strip()[:100]}")
    assert not bad, bad


def test_wiring_supply_current_matches_the_load_model():
    """Decisions L2, E6: the wiring guide quotes the currents tools/loads.py computes."""
    from tools import loads as L

    text = (DOCS / "wiring.md").read_text()
    assert f"| MG996R (3, J16–J18) | {P.MG996R_STALL_A} A |" in text
    assert f"| MG90S (15, J01–J15) | about {P.MG90S_STALL_A} A |" in text
    assert f"| Every servo stalled at once | {L.all_stalled_a():.1f} A:" in text
    assert f"| Peak stall, under 500 ms | {L.peak_stall_a():.1f} A:" in text
    assert f"| Continuous grasp, low end | {L.continuous_bus_a():.1f} A:" in text
    assert text.count(f"| {L.supply_limit_a():.1f} A supply limit |") == 3
    assert f"| Mean Well {P.PSU_MODEL} |" in text and f"| {P.PSU_MODEL} +V |" in text
    assert f"{P.SUPPLY_FUSE_A:.0f} A blade fuse" in text
    assert f"{L.supply_margin():.0%} more" in text
    assert "| LRS-100-5" not in text and "| Mean Well LRS-100-5" not in text  # no row still wires the old supply


def test_safety_guide_names_the_supply_its_fuse_and_its_input_switch():
    from tools import loads as L

    text = (DOCS / "safety.md").read_text()
    assert f"Mean Well {P.PSU_MODEL}" in text and "LRS-100-5" not in text
    assert "115/230 V" in text  # the LRS-200 has a mains selector switch; the LRS-100 did not
    assert f"{P.SUPPLY_FUSE_A:.0f} A" in text and f"{L.all_stalled_a():.1f} A" in text
    low, high = (k * P.PSU_RATED_W / P.SERVO_BUS_V for k in P.PSU_OVERLOAD)
    assert f"{low:.0f}–{high:.0f} A" in text  # where the supply's own overload protection acts


def test_decisions_e6_records_the_supply_with_the_model_numbers():
    from tools import loads as L

    row = next(ln for ln in (DOCS / "decisions.md").read_text().splitlines() if ln.startswith("| E6 |"))
    assert f"Mean Well {P.PSU_MODEL}" in row
    assert f"{P.PSU_RATED_A:.0f} A" in row and f"{P.PSU_RATED_W:.0f} W" in row
    assert f"{L.supply_limit_a():.1f} A" in row and f"{L.all_stalled_a():.1f} A" in row
    assert f"{L.supply_margin():.0%}" in row and f"{P.SUPPLY_FUSE_A:.0f} A" in row
    assert "x".join(f"{d:.0f}" for d in P.PSU_SIZE) + " mm" in row and f"{P.PSU_MASS_G / 1000:.2f} kg" in row


def test_decisions_l2_is_applied_with_the_model_numbers():
    from tools import loads as L

    row = next(ln for ln in (DOCS / "decisions.md").read_text().splitlines() if ln.startswith("| L2 |"))
    assert "**applied 2026-11-21**" in row and "not applied" not in row
    for joint in L.WRIST_JOINTS:
        w, j = L.wrist_load(joint), P.JOINT_BY_NAME[joint]
        assert f"{w.sf_stall:.2f} stall / {w.sf_cont:.2f} continuous" in row, joint
        assert f"uses {w.travel_deg:.1f}°" in row and f"leaves {w.margin_deg:.1f}° at each end" in row, joint
        assert f"{j.ratio:.3f} servo degrees per joint degree" in row, joint
    assert f"peak stall {L.peak_stall_a():.1f} A" in row and f"every servo stalled {L.all_stalled_a():.1f} A" in row
    assert f"supply limit {L.supply_limit_a():.1f} A" in row


def test_readme_and_decisions_give_the_shell_length_the_cad_has():
    """The shell grew with the attic (M21): the README's gap list and decisions M3 and L2 must give the CAD's length, not the old 190 mm."""
    length, over = P.FOREARM_SHELL_LENGTH, P.FOREARM_SHELL_LENGTH - P.FOREARM_LENGTH
    readme = (ROOT / "README.md").read_text()
    assert f"The forearm shell is {length:g} mm, {over:g} mm longer than the spec's {P.FOREARM_LENGTH:g} mm" in readme
    rows = {ln.split("|")[1].strip(): ln for ln in (DOCS / "decisions.md").read_text().splitlines() if ln.startswith("| ")}
    assert f"the shell is {length:g} mm long, {over:g} mm more than the spec's envelope" in rows["M3"]
    assert f"{length:g} mm since M21" in rows["L2"]
    for text in (readme, rows["L2"]):
        assert "shell is 190 mm" not in text and "longer (190 mm) and" not in text


def test_decisions_l4_records_the_tendon_safety_factors():
    from tools import loads as L

    row = next(ln for ln in (DOCS / "decisions.md").read_text().splitlines() if ln.startswith("| L4 |"))
    loads = {t.joint: t for t in L.tendon_loads()}
    finger = min((t for t in loads.values() if t.joint not in L.WRIST_JOINTS), key=lambda t: t.sf)
    assert f"no less than {P.TENDON_MIN_SAFETY_FACTOR:.0f} times" in row
    assert f"{finger.tension_n:.1f} N at stall on {finger.rope_mm} mm rope, safety factor {finger.sf:.2f}" in row
    for joint, label in (("wrist_pitch", "pitch"), ("wrist_yaw", "yaw")):
        t = loads[joint]
        thin = L.rope_break_n(P.TENDON_WIRE_DIAMETER) / t.tension_n  # what the finger rope would give
        assert f"{thin:.2f} ({label}, {t.tension_n:.1f} N)" in row and f"{t.sf:.2f} ({label})" in row, joint
    assert f"move to {P.WRIST_TENDON_WIRE_DIAMETER} mm rope" in row
    for d_in, lb in P.ROPE_7X7_BREAK_LB[:4]:
        assert f"{d_in} in {lb:.0f} lb ({lb * L.LB_TO_N:.0f} N)" in row
    need = P.TENDON_MIN_SAFETY_FACTOR * loads["wrist_yaw"].tension_n
    assert f"{need:.0f} N" in row
    wide, thick = P.WRIST_FERRULE_SEAT
    assert f"crimp slots of {wide} x {thick} mm" in row and f"{P.WRIST_PTFE_BORE} mm holes" in row
    assert f"bores of {P.WRIST_TENDON_BORE} mm" in row and "**Unchecked:**" in row


def test_assembly_guide_fits_the_wrist_rope_crimp_and_liner():
    """Decisions L4: the builder is told the wrist's own rope, slot, liner hole and pull test."""
    from tools import loads as L

    text = (DOCS / "assembly.md").read_text()
    wide, thick = P.WRIST_FERRULE_SEAT
    assert f"| {wide} × {thick} mm | Seat | Beadalon #2 crimp tube" in text
    assert f"| {P.WRIST_PTFE_BORE} mm | Seat | {P.WRIST_PTFE_TUBE_ID:.0f} × {P.WRIST_PTFE_TUBE_OD:.0f} mm PTFE liner |" in text
    assert f"{P.WRIST_TENDON_WIRE_DIAMETER} mm rope" in text
    yaw = next(t for t in L.tendon_loads() if t.joint == "wrist_yaw")
    assert f"({P.TENDON_MIN_SAFETY_FACTOR * yaw.tension_n:.0f} N," in text  # the pull test load


def test_spec_names_each_joints_servo_and_limits_as_parameters_do():
    """Spec section 4.2 lists every joint with its servo model and range, and section 3
    counts the servos. Both must agree with the joint map in cad/parameters.py, which the
    firmware, the app and the BOM read (decisions L2 moved the wrist to MG996R)."""
    spec = (DOCS / "spec.md").read_text()
    section = spec[spec.index("### 4.2 Joint and Actuator Map") : spec.index("### 4.3 Power Budget")]
    got = []
    for first, last, body in re.findall(r"^- \*\*J(\d\d)(?:–J(\d\d))? \([^)]+\)\*\*: (.+)$", section, re.M):
        entries = re.findall(r"\((MG\w+),(?: [^()]*?,)? (-?\d+)°\.\.\+?(-?\d+)°", body)
        codes = range(int(first), int(last or first) + 1)
        assert len(entries) == len(codes), f"J{first}: {body}"
        got += [(f"J{c:02d}", servo, float(lo), float(hi)) for c, (servo, lo, hi) in zip(codes, entries)]
    assert got == [(j.code, j.servo, j.lo, j.hi) for j in P.JOINTS]
    for name in P.WRIST_SERVO_JOINTS:
        j = P.JOINT_BY_NAME[name]
        assert f"({j.servo}, {j.ratio:.3f} servo° per joint°, " in section, name
    count = {m: sum(1 for j in P.JOINTS if j.servo == m) for m in ("MG90S", "MG996R")}
    assert f"**{count['MG90S']}x MG90S micro + {count['MG996R']}x MG996R standard servo**" in spec
    assert f"{count['MG90S']}x TowerPro MG90S" in spec and f"{count['MG996R']}x MG996R metal-gear" in spec
    assert "17x" not in spec and "1x MG996R" not in spec  # the count before decisions L2


def test_calibration_lists_every_joint_ratio():
    """Decisions L3: calibration section 5 shows the ratios the firmware is given."""
    text = (DOCS / "calibration.md").read_text()
    section = text[text.index("## 5. Check the range and the scale") : text.index("## 6. Finish")]
    rows = re.findall(r"^\| (J\d\d) \| (\w+) \| ([\d.]+) \| ([\d.]+)° \|$", section, re.M)
    assert [(c, n) for c, n, _, _ in rows] == [(j.code, j.name) for j in P.JOINTS]
    for (_, _, ratio, travel), j in zip(rows, P.JOINTS):
        assert float(ratio) == j.ratio, j.code
        assert float(travel) == pytest.approx(j.ratio * (j.hi - j.lo), abs=0.051), j.code
    assert "1.0 for every other joint" not in text and "one joint degree per servo degree" not in text


def test_decisions_l3_is_applied_with_every_ratio():
    row = next(ln for ln in (DOCS / "decisions.md").read_text().splitlines() if ln.startswith("| L3 |"))
    assert "**applied 2026-11-21**" in row and "not applied" not in row
    for j in P.JOINTS:
        assert f"{j.code} {j.ratio:.4f}" in row, j.code


# --- Assembly guide after the buildability pass (decisions M15 to M19) -------------------------
def test_print_table_gives_an_orientation_for_every_part():
    from tools.guide import data, pages

    text = (DOCS / "assembly.md").read_text()
    table = {r[0]: r[1] for r in data.md_table("assembly.md", "## 2. Printing", 1)[1:]}
    assert set(table) == set(pages.ORIENT), "the orientation table and the guide's part groups differ"
    for part in data.PRINTED.values():
        words, axis = pages.orientation(part)
        assert words and axis is not None, f"{part.part} has no print orientation in docs/assembly.md section 2"
    assert "Thumb base" in table and "Coupler links" in table and "Fingertip pads (TPU)" in table
    files, prints = len(data.PRINTED), sum(p.qty for p in data.PRINTED.values())
    assert f"{files} files, {prints} prints" in text and "direct-drive extruder" in text and f"{P.PAD_MATERIAL}" in text


def test_assembly_gives_the_insert_torque_with_its_source_and_basis():
    from cad import fasteners as Fz

    text = (DOCS / "assembly.md").read_text()
    assert Fz.INSERT_TORQUE_NM == pytest.approx(0.6) and P.INSERT_TORQUE_OUT_NM == 3.0
    assert f"to {Fz.INSERT_TORQUE_NM:g} N·m, the two thumb-base screws included" in text
    assert f"at {P.INSERT_TORQUE_OUT_NM:g} N·m" in text and "cnckitchen.com, read 2026-11-21" in text and "which is an estimate" in text
    assert f"tightened to {Fz.INSERT_TORQUE_NM:g} N·m" in text[text.index("## 6. Thumb") : text.index("## 7. Wrist gimbal")]
    row = next(ln for ln in (DOCS / "decisions.md").read_text().splitlines() if ln.startswith("| M18 |"))
    assert f"{Fz.INSERT_TORQUE_NM:g} N·m" in row and "read 2026-11-21" in row and "estimate" in row


def test_assembly_section_11_lists_only_what_is_open():
    text = (DOCS / "assembly.md").read_text()
    section = text[text.index("## 11. What is still open") :]
    for closed in ("coupler link is not modelled", "Not modelled yet", "no part has the pockets", "the DIP turns freely"):
        assert closed not in section
    for closed in ("Thumb rotation tendons (J13)", "Rope paths inside the forearm", "has to be found on the built hand"):  # decisions M20, M21
        assert closed not in section, closed
    for still_open in ("four wrist ropes have no route", "0.77 mm", "Do not wind or power the wrist", "bend radius", "liner as a strut",
                       "Liners inside the palm", "Joint sensors", "pull test", "8.0 N"):
        assert still_open in section, still_open
    for where in ("palm's liner comb", "row comb above its spool", "the throat", "thumb rotor", "thenar port", "15 mm below the base's flange"):
        assert where in text, f"the guide does not say where a liner ends: {where}"
    assert P.WRIST_LINER_TAIL == 15.0 > P.WRIST_YAW_NOTCH_DEPTH


def test_guide_check_boxes_are_only_what_hardware_must_settle():
    """The build guide's 'check before you continue' boxes. The ones the CAD pass made
    unnecessary are gone, and the hardware-only checks are still there."""
    from tools.guide import book

    steps = book.steps()
    boxes = [c.text for s in steps for c in s.checks]
    for gone in ("not in the CAD", "Order changed from the docs", "no tightening torque", "cannot be fitted", "No printed part has",
                 "Each post has one insert", "not in the CAD. Check it clears", "stop", "Check you can reach every spool",
                 "Find its route on the built hand", "From the wrist tunnel on"):
        if gone == "stop":
            continue
        assert not any(gone in b for b in boxes), gone
    assert not any(c.added for s in steps for c in s.checks if "Order changed" in c.added)
    joined = " ".join(boxes) + " ".join(s.table for s in steps)
    for kept in ("295 N", "No seller rates what a crimp tube holds", "MG996R's fit in the cutout", "MG996R's tab holes", "horn's fit in the spool pocket",
                 "round horn in the spool pocket", "round horn in the hub's pocket", "wrong switch setting", "Never fit a fuse larger", "7 strands",
                 "is no more than 2.2 mm across", "Bend an offcut round a 21 mm former"):
        assert kept in joined, f"a hardware check is missing: {kept}"
    # The wrist ropes' missing route is a design gap, not a check on hardware: the step says so in its text, and no box hands it to the builder.
    assert not any("wrist ropes" in b for b in boxes)
    spools = next(s for s in steps if s.title == "Onto the spools")
    assert "The four wrist ropes and their #2 crimp tubes wait" in spools.text and "do not power the wrist" in spools.text


def test_liners_go_in_before_the_shells_close():
    """Both ends of a liner's run in the forearm are inside the shells (decisions M21), so the docs
    and the build guide fit the liners before the shells are closed."""
    from tools.guide import book

    text = (DOCS / "assembly.md").read_text()
    forearm = text[text.index("## 8. Forearm") : text.index("## 9. Tendons")]
    assert forearm.index("Fit the 30 liners") < forearm.index("Close the two shells")
    titles = [s.title for s in book.steps()]
    assert titles.index("Liners into the row combs") < titles.index("Up through the attic and the throat") < titles.index("Close the shells")
    by_title = {s.title: s for s in book.steps()}
    assert f"(step {by_title['Liners into the row combs'].n})" in by_title["Liners into the hand"].text  # where the liners were seated, not where they were cut


def test_print_plan_says_once_how_the_long_prints_lie():
    """Three prints are longer than the bed less its margins (decisions M21). The plan names each one once."""
    from tools.guide import pages

    note = pages._long_prints_note()
    assert note.count("forearm_spine") == note.count("forearm_shell_dorsal") == note.count("forearm_shell_palmar") == 1
    assert note.count("without a skirt or a brim") == 1 and "diagonal" in note
    assert f"{(P.PRINT_BED[0] - P.FOREARM_SHELL_LENGTH) / 2:.2f} mm of bed left at each end" in note


class _RecordingHand:
    """Stands in for app.client.HandClient: keeps every joint a doc's code names in a command."""

    def __init__(self, *_):
        self.poses: list[dict[str, float]] = []
        self.named: list[str] = []

    def set_pose(self, pose):
        self.poses.append(dict(pose))
        return 0

    def set_joint(self, name, deg):
        self.named.append(name)
        return "OK"

    def set_trim(self, name, deg):
        self.named.append(name)

    def trims(self):
        return {}

    def __getattr__(self, _name):  # enable, stop, heartbeat, save_trims, reset_trims
        return lambda *a, **k: None


def _run_doc_python(monkeypatch) -> _RecordingHand:
    """Run every Python block of the calibration guide, in order, and the assembly guide's arrival test, against
    a recording hand, with the clock and the prompts stubbed so nothing waits."""
    import builtins
    import time

    from app import client

    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(builtins, "input", lambda *_: "")
    monkeypatch.setattr(client, "HandClient", _RecordingHand)
    monkeypatch.setattr(client, "SerialLink", lambda *_: None)
    blocks = re.findall(r"```python\n(.*?)```", (DOCS / "calibration.md").read_text(), re.S)
    blocks += re.findall(r"```python\n(.*?)```", (DOCS / "assembly.md").read_text(), re.S)
    assert len(blocks) >= 6
    scope: dict = {}
    for block in blocks:
        exec(block, scope)  # noqa: S102  the docs' own code
    return scope["hc"]


def test_no_step_commands_a_joint_whose_tendons_are_not_fitted(monkeypatch):
    """Decisions M22: the wrist has no ropes, so nothing in the calibration guide, the assembly guide or the
    build guide's calibration steps may pose, trim or range-check J16 or J17. Every other joint is still taken
    to both of its limits."""
    from tools.guide import book

    waiting = set(P.UNROUTED_JOINTS)
    assert waiting, "the wrist is routed: put J16 and J17 back into calibration and drop this skip"
    hand = _run_doc_python(monkeypatch)
    posed = {name for pose in hand.poses for name in pose}
    assert posed and not posed & waiting, f"a pose names {sorted(posed & waiting)}"
    assert not set(hand.named) & waiting, f"a command names {sorted(set(hand.named) & waiting)}"
    fitted = [j for j in P.JOINTS if j.name not in waiting]
    assert posed == {j.name for j in fitted}
    for j in fitted:  # the range check still reaches every fitted joint's two limits
        seen = {pose[j.name] for pose in hand.poses}
        assert {j.lo, j.hi} <= seen, j.name
    text = (DOCS / "calibration.md").read_text()
    codes = [P.JOINT_BY_NAME[n].code for n in P.UNROUTED_JOINTS]
    assert "unplug the J16 and J17 leads" in text and "FITTED = [j for j in P.JOINTS if j.name not in P.UNROUTED_JOINTS]" in text
    assert "for j in P.JOINTS:" not in text and "for j in P.JOINTS}" not in text and "for j in FITTED:" in text
    cal = [s for s in book.steps() if s.stage == 8]
    by_title = {s.title: s for s in cal}
    for title in ("Centre the servos", "Set each tendon pair", "Trim each joint"):
        assert all(code in by_title[title].text for code in codes), f"step '{title}' does not say the wrist waits"
    assert "each fitted joint" in by_title["Check the range and the scale"].text
    for step in cal:  # the guide prints the docs' code: the same skip, not a copy that could drift
        for line in (step.code or "").splitlines():
            assert "P.JOINTS" not in line or "UNROUTED_JOINTS" in line, f"step {step.n}: {line}"
    # The app's own gestures are not the docs' code: one preset poses the wrist. The unplugged leads are the guard
    # there, and the docs and the guide's last step name the preset to skip.
    posing = book.wrist_presets()
    assert posing == ["wrist_wave"]
    finish = text[text.index("## 6. Finish") :]
    last = by_title["Cover on, trims written down"].text
    for name in posing:
        assert f"except `{name}`" in finish and "with their leads unplugged it does nothing" in finish and f"but {name}" in last
    spools = next(s for s in book.steps() if s.title == "Onto the spools")
    assert all(code in spools.text for code in codes) and "unplug" in spools.text and "do not power the wrist" in spools.text
    from tools.guide import pages

    table = pages.calibration_tables()
    assert table.count("no ropes yet") == len(codes) and "are not set, trimmed or checked until their ropes have a route" in table
