"""Docs and naming checks (build task; decisions D8, E1, E2, E3).

The four guides and the README exist and cover what the build task asks for. The wiring
guide's pin map and channel table match cad/parameters.py, which the firmware and the
app also read. The project is called hand1 everywhere. The old name may appear only in
decisions D8, the row that records the rename.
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


def test_wiring_documents_reply_tx_queue_and_stall_behavior():
    """OPUS-R4-5: docs/wiring.md section 5 must match ReplyTx in firmware/src/serial_tx.hpp
    (bounded reply queue overflow drop, STALL_TIMEOUT_MS stall drop, blank CR/LF framing line)
    instead of promising unconditionally 'One reply line per command.'."""
    tx_hdr = (ROOT / "firmware" / "src" / "serial_tx.hpp").read_text()
    stall_ms = int(re.search(r"STALL_TIMEOUT_MS\s*=\s*(\d+)", tx_hdr).group(1))
    capacity = int(re.search(r"CAPACITY\s*=\s*(\d+)", tx_hdr).group(1))
    wiring = (DOCS / "wiring.md").read_text()
    section = wiring[wiring.index("## 5. Serial protocol") :]
    assert "One reply line per command." not in section
    assert f"{stall_ms} ms" in section
    assert f"{capacity}-byte" in section
    assert "oldest" in section and "empty line" in section
    assert "CR/LF" in section and "app/client.py" in section


def test_hand1_name_in_package_firmware_and_app(monkeypatch):
    assert 'name = "hand1"' in (ROOT / "pyproject.toml").read_text()
    assert '#define HAND1_NAME "hand1"' in (ROOT / "firmware" / "config.h").read_text()
    assert P.FIRMWARE_NAME == "hand1"
    import app.main as main_mod

    titles: list[str] = []
    monkeypatch.setattr(main_mod, "run_gui", lambda _hc, _link, title, _cam=None: (titles.append(title), 0)[1])
    assert main_mod.main(["--sim"]) == 0
    assert titles == ["hand1 - simulated hand"]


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


def test_meter_checks_read_resistance_only_with_everything_off():
    """Review 2026-12-02, C19: an ohmmeter across a live bus reads nonsense and can be damaged, and the old check 7
    expected no connection between 3V3 and the bus, where the rail sense divider and GP26's protection diode always
    join them. The check is now a resistance reading with everything off and a voltage reading with power on."""
    from tools.guide import data

    rows = data.md_table("wiring.md", "## 4. Meter checks before the first power-up")[1:]
    for n, setup, measure, *_ in rows:
        if measure.lower().startswith("resistance"):
            assert "PSU on" not in setup and "off" in setup.lower(), f"check {n} reads resistance with the power on"
    assert not any("No connection" in r[3] for r in rows)
    assert any("3V3" in r[2] and r[2].lower().startswith("resistance") for r in rows)
    assert any("3V3" in r[2] and "PSU on" in r[1] and not r[2].lower().startswith("resistance") for r in rows)
    # Neon re-check 2026-12-02, hand1-hardware-1 F1: both 3V3 checks come before the first Enable, which needs servo
    # power, and the powered one puts the USB in before the bus.
    first_e = next(i for i, r in enumerate(rows) if r[1].startswith("After `E`"))
    ohms = next(i for i, r in enumerate(rows) if "3V3" in r[2] and r[2].lower().startswith("resistance"))
    volts = next(i for i, r in enumerate(rows) if "3V3" in r[2] and "PSU on" in r[1])
    assert ohms < volts < first_e and rows[volts][1].startswith("Pico on USB first"), rows
    # Neon re-check 2026-12-02, hand1-hardware-4 R4-1: check 5 leaves the XT60 and the mains cord out, so check 6 puts
    # them back with the switch off; and no check pulls the USB while the servo bus may be live
    six = rows[volts][1]
    assert six.index("Pico on USB first") < six.index("switch off") < six.index("XT60 and mains cord back in") < six.index("PSU on")
    for n, *cells in rows:
        text = " | ".join(cells)
        for at in [m.start() for m in re.finditer("USB out", text)]:
            on, off = text.rfind("PSU on", 0, at), text.rfind("PSU off", 0, at)
            if on >= 0 or n == "10":  # hand1-hardware-6 R6-2: the nearest power step before each USB out cuts the bus
                assert off > on, f"check {n} pulls the USB before the servo bus is off"
    assert [int(r[0]) for r in rows] == list(range(1, len(rows) + 1))


def test_junction_room_holds_the_board_and_its_power_runs_are_16_awg():
    """Review 2026-12-02, C22, and decisions E12: each junction board's box in the CAD is the board with its tape, cores,
    headers and plugs, so the clash check sees the real board; the supply runs as bared 16 AWG along the power strips,
    and no board has a link that would have to pass a stripboard hole."""
    from cad import forearm as F

    for name, _, holes in P.JUNCTION_BOARDS:
        b = F.junction_envelope(name).val().BoundingBox()
        assert b.xlen >= max(P.JUNCTION_STRIPS * P.STRIPBOARD_PITCH, P.SERVO_PLUG_W) - 1e-9
        assert b.zlen >= holes * P.STRIPBOARD_PITCH - 1e-9 and b.ylen >= sum(P.JUNCTION_STACK) - 1e-9
    text = (DOCS / "wiring.md").read_text()
    section = text[text.index("### 3.4 ") : text.index("## 4. ")]
    for name, _, holes in P.JUNCTION_BOARDS:
        assert f"The {name} board is {P.JUNCTION_STRIPS} strips wide and {holes} holes long" in section
    assert "with solder" not in section and "insulated link" not in section and "on hold" not in section.lower()
    assert "lay the bared core flat along the ulnar board's power strip" in section
    hookup = next(ln for ln in (ROOT / "bom" / "bom.csv").read_text().splitlines() if ln.startswith("Hook-up wire"))
    assert "junction" not in hookup


def test_wiring_lead_table_matches_the_routes():
    """Decisions E12: the per-joint lead table in docs/wiring.md section 3.4 is what cad/leads.py computes."""
    import math

    from cad import leads as LD

    rows = D_table_rows((DOCS / "wiring.md").read_text(), "| Joint | Needs (mm) |")
    assert [r[0] for r in rows] == list(LD.forearm_codes())
    for code, needs, at175, at250 in rows:
        assert int(needs) == 5 * math.ceil(LD.needed_length(code) / 5), code
        assert at175.split(" (")[0] == LD.lead_fit(code, 175.0), code
        assert at250.split(" (")[0] == LD.lead_fit(code, 250.0), code


def D_table_rows(text: str, header: str) -> list[list[str]]:
    """The body rows of the markdown table under this header row."""
    rows = []
    for ln in text[text.index(header) :].splitlines()[2:]:
        if not ln.startswith("|"):
            break
        rows.append([c.strip() for c in ln.strip("|").split("|")])
    return rows

def test_rail_sense_tap_starts_behind_its_resistor_and_the_pico_has_its_own_ground():
    """Review 2026-12-02, C19: the long wire to GP26 starts behind the top resistor at the +V lever connector, the bottom
    resistor sits across GP26 and AGND, the Pico has its own wire to the star point, and with USB out and the bus on
    the divider drives GP26 past the RP2040's rating, so servo power goes off before USB comes out."""
    text = (DOCS / "wiring.md").read_text()
    sense = text[text.index("### Servo rail sense") : text.index("### Servo channels")]
    assert "+V lever connector" in sense and "30 mm" in sense and "AGND (pin 33)" in sense
    assert "Switch servo power off before you unplug" in sense
    assert "Pico GND (pin 28)" in text and "through the logic header and board B, the Pico ground" not in text
    assert "Switch servo power off before you unplug" in (DOCS / "safety.md").read_text()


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
    # NEON-R6-2 / CARBON-R6-1: pin README.md wrist safety factors to live tools/loads.py
    readme = (ROOT / "README.md").read_text()
    wp, wy = L.wrist_load("wrist_pitch"), L.wrist_load("wrist_yaw")
    assert (
        f"{wp.sf_stall:.2f} / {wp.sf_cont:.2f} (pitch, stall / continuous) and "
        f"{wy.sf_stall:.2f} / {wy.sf_cont:.2f} (yaw)"
    ) in readme, "README.md wrist safety factors drifted from tools/loads.py"


def test_readme_and_decisions_give_the_shell_length_the_cad_has():
    """The shell grew with the attic (M21) and with the wrist bay (M22): the README's gap list and decisions M3 and L2 must give the CAD's length, not an older one."""
    length, over = P.FOREARM_SHELL_LENGTH, P.FOREARM_SHELL_LENGTH - P.FOREARM_LENGTH
    readme = (ROOT / "README.md").read_text()
    assert f"The forearm shell is {length:g} mm, {over:g} mm longer than the spec's {P.FOREARM_LENGTH:g} mm" in readme
    rows = {ln.split("|")[1].strip(): ln for ln in (DOCS / "decisions.md").read_text().splitlines() if ln.startswith("| ")}
    assert f"the shell is {length:g} mm long, {over:g} mm more than the spec's envelope" in rows["M3"]
    assert f"{length:g} mm since M22" in rows["L2"] and length == 247.0 and over == 72.0
    for text in (readme, rows["L2"], rows["M3"], rows["M14"]):
        assert "shell is 190 mm" not in text and "longer (190 mm) and" not in text and "shell is 215.5 mm" not in text and "215.5 mm long, see" not in text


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
    w_cb = P.WRIST_WASHER_OD + P.WRIST_WASHER_CLEAR
    assert f"{P.WRIST_WASHER_ID} mm ID x {P.WRIST_WASHER_OD} mm OD x {P.WRIST_WASHER_T} mm" in row and f"{P.WRIST_PTFE_BORE} mm holes" in row
    assert f"Ø{w_cb:.1f} × {P.WRIST_FERRULE_SEAT_DEPTH:.1f} mm" in row
    assert f"bores of {P.WRIST_TENDON_BORE} mm" in row and "**Unchecked:**" in row


def test_assembly_guide_fits_the_wrist_rope_crimp_and_liner():
    """Decisions L4 / OPUS-R3-1: the builder is told the wrist's own rope, backing-washer seats, liner hole and pull test."""
    from tools import loads as L

    text = (DOCS / "assembly.md").read_text()
    w_cb = P.WRIST_WASHER_OD + P.WRIST_WASHER_CLEAR
    assert f"| {w_cb:.1f} × {P.WRIST_FERRULE_SEAT_DEPTH:.1f} mm counterbore, {P.WRIST_TENDON_BORE} mm bore" in text
    assert f"McMaster 90107A001, {P.WRIST_WASHER_ID} × {P.WRIST_WASHER_OD} × {P.WRIST_WASHER_EACH_T} mm each / {P.WRIST_WASHER_T} mm pair) under Beadalon #2 crimp tube" in text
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
    rows = re.findall(r"^\| (J\d\d) \| (\w+) \| ([\d.]+) \| ([\d.]+)° \| [^|]+ \| [^|]+ \| [+-]1 \|$", section, re.M)
    assert [(c, n) for c, n, _, _ in rows] == [(j.code, j.name) for j in P.JOINTS]
    for (_, _, ratio, travel), j in zip(rows, P.JOINTS):
        assert float(ratio) == j.ratio > 0, j.code
        assert float(travel) == pytest.approx(j.ratio * (j.hi - j.lo), abs=0.051), j.code
    assert "1.0 for every other joint" not in text and "one joint degree per servo degree" not in text


def test_calibration_gives_every_joints_sign_and_a_check_that_it_moves_the_commanded_way():
    """Decisions E9: calibration section 5 gives, per joint, what its spool winds on as the angle rises, the turn
    its horn makes and its sign, all as cad/parameters.py and tools/turns.py have them, and makes the first move
    of the range check a direction check, with what a rising angle looks like for every joint."""
    from tools import turns as T
    from tools.guide import data

    text = (DOCS / "calibration.md").read_text()
    section = text[text.index("## 5. Check the range and the scale") : text.index("## 6. Finish")]
    rows = re.findall(r"^\| (J\d\d) \| \w+ \| [\d.]+ \| [\d.]+° \| ([^|]+) \| ([^|]+) \| ([+-]1) \|$", section, re.M)
    assert [r[0] for r in rows] == [j.code for j in P.JOINTS]
    for (_, wound, turn, sign), j in zip(rows, P.JOINTS):
        assert wound == T.wound_on(j.name), j.code
        assert turn == T.WORDS[j.turn] == T.WORDS[T.horn_turn(j.name)], j.code
        assert int(sign) == j.sign and sign == f"{j.sign:+d}", j.code
    assert "| Joint | Name | Ratio | Servo travel for the full range | Wound on as the angle rises | Horn turn as the angle rises | Sign |" in section
    assert f"The signs are for servos that turn {data.reference_turn().removesuffix(' on both models')} for a longer pulse." in section
    assert "seen from the horn, with the shaft pointing at you" in section and "A sign of +1 means a rising angle lengthens the pulse" in section
    # what a rising angle looks like: every joint is in exactly one row, in the model's words
    looks = re.findall(r"^\| ([^|]*\(J[^|]*\)[^|]*) \| ([^|]+) \|$", section, re.M)
    seen = {}
    for label, said in looks:
        for code in re.findall(r"J\d\d", label):
            assert code not in seen, code
            seen[code] = said
    assert list(seen) and sorted(seen) == [j.code for j in P.JOINTS]
    for j in P.JOINTS:
        want = T.rising(j.name)
        assert seen[j.code] == want[0].upper() + want[1:], j.code
    # the direction check is the first move of the range check
    rise = int(re.search(r"Command each joint (\d+)° above its mid-range", section).group(1))
    assert f"for a in dict.fromkeys((MID[j.name] + {rise}, j.lo, j.hi)):" in section and all((j.lo + j.hi) / 2 + rise <= j.hi for j in P.JOINTS)
    assert f"**Direction first.** On each joint's first move, from mid-range to {rise}° above it, the joint must move the way its angle rises" in section
    for said in ("no trim or ratio corrects a direction", "every joint on one servo model runs backwards", "`SERVO_PULSE_TURN`",
                 "one joint alone runs backwards", "Do not change the joint's sign", "`tools/turns.py`", "`Joint.turn`", "(decisions E9)"):
        assert said in section, said
    assert "has no sign for a joint" not in text
    trim = text[text.index("## 4. Trim each joint") : text.index("## 5. Check the range and the scale")]
    assert "A positive trim raises the joint's angle and a negative one lowers it, on every joint, whichever way its servo turns" in trim
    assert "set its trim to `-e` × ratio" in trim
    assert "A positive trim raises the joint's angle" in (DOCS / "wiring.md").read_text()


def test_bench_sweep_always_goes_shortest_centre_longest_and_measures_each_servo_model(monkeypatch):
    """Decisions E9: no page states which way an MG90S or an MG996R turns for a longer pulse, so assembly
    section 1 measures it on the bench. The sweep runs on J18's output, and its code takes J18's sign from
    cad/parameters.py, so the pulses are 1000, 1500, 2000 and 1500 µs whichever way the MG996R turns: a quarter range short
    of each end, which is found stepwise once per model (review 2026-12-01, H1E-07)."""
    from app import sim
    from tools.guide import data

    text = (DOCS / "assembly.md").read_text()
    arrival = text[text.index("### Check the parts on arrival") : text.index("## 2. Printing")]
    code = re.search(r"```python\n(.*?)```", arrival, re.S).group(1)
    assert 'up = 45 * P.JOINT_BY_NAME["forearm_roll"].sign' in code and "for a in (-up, 0, up, 0):" in code
    roll = P.JOINT_BY_NAME["forearm_roll"]
    assert (roll.lo, roll.hi, roll.ratio) == (-90.0, 90.0, 1.0), "the sweep's 45 is half J18's limit, and J18 is direct"
    ends = re.findall(r"```python\n(.*?)```", arrival, re.S)[1]
    assert "for a in range(54, 99, 9):" in ends and 90 in range(54, 99, 9)  # out to J18's limit, 9° a step

    class Hand:
        def __init__(self):
            self.sim, self.t, self.seen = sim.SimulatedHand(), 0, []
            self.sim.begin(0)

        def enable(self):
            ok, reply = self.sim.handle("E", self.t)
            assert ok, reply  # review 2026-12-02, C17: after a stop, E is refused until a new pose has been sent

        def stop(self):
            self.sim.handle("X", self.t)

        def set_joint(self, name, a):
            assert self.sim.handle(f"S {name} {a}", self.t)[0]

        def set_pose(self, pose):
            assert self.sim.handle("P " + " ".join(f"{pose.get(j.name, j.home):.2f}" for j in P.JOINTS), self.t)[0]

    def hold(seconds):
        for _ in range(int(seconds * 1000 / P.CONTROL_PERIOD_MS)):
            hand.t += P.CONTROL_PERIOD_MS
            hand.sim.handle("H", hand.t)
            hand.sim.tick(hand.t)
        hand.seen.append(hand.sim.pulses[(roll.board, roll.channel)])

    for way in (1, -1):  # as generated, and with an MG996R that turns the other way
        monkeypatch.setitem(P.SERVO_PULSE_TURN, "MG996R", way)
        hand = Hand()
        for _servo in range(2):  # one servo after another: the second sweep starts after the first one's stop
            exec(code, {"P": P, "hc": hand, "hold": hold, "MID": {j.name: (j.lo + j.hi) / 2 for j in P.JOINTS}})  # noqa: S102  the doc's own code
        quarter = (P.SERVO_PULSE_MAX_US - P.SERVO_PULSE_MIN_US) // 4  # the sweep stays a quarter range short of each end (review 2026-12-01, H1E-07)
        assert hand.seen == [P.SERVO_PULSE_MIN_US + quarter, 1500, P.SERVO_PULSE_MAX_US - quarter, 1500] * 2, way
        assert data.bench_pulses() == (P.SERVO_PULSE_MIN_US + quarter, 1500, P.SERVO_PULSE_MAX_US - quarter)
    monkeypatch.undo()
    lo, mid, hi = data.bench_pulses()
    assert f"The pulse goes {lo}, {mid}, {hi} and back to {mid} µs" in arrival and f"lengthen the pulse, {lo} to {mid} to {hi} µs" in arrival
    step = next(ln for ln in arrival.splitlines() if ln.startswith("5. **Which way each servo model turns.**"))
    for said in ("once for an MG90S and once for an MG996R, before any spool is fitted", "with the shaft pointing at you",
                 "counter-clockwise or clockwise", "No maker's or seller's page read for this build says which (decisions E9)",
                 f"`firmware/config.h` is generated for a horn that turns {data.reference_turn()}", "`SERVO_PULSE_TURN` in `cad/parameters.py`",
                 "Measure both models first", "set its entry there to -1", "`uv run python firmware/gen_config.py` and reflash",
                 "Every servo of a model must turn the same way"):
        assert said in step, said
    assert set(P.SERVO_PULSE_TURN.values()) == {1}, "the docs' words are for the reference: counter-clockwise on both models"
    row = next(ln for ln in (DOCS / "decisions.md").read_text().splitlines() if ln.startswith("| E9 |"))
    assert f"while the quarter-range sweep goes {lo}, {mid}, {hi} and back to {mid} µs" in row
    assert "500, 1500, 2500 µs" not in row
    for said in ("a bench check, not a page", "read on 2026-11-22", "towerpro.com.tw/product/mg90s-3/", "waveshare.com/mg90s-servo.htm", "HTTP 503",
                 "HTTP 403", "it is an assumption", "`Joint.sign` = `Joint.turn` × `SERVO_PULSE_TURN[servo]`", "servo = 90° + sign × (ratio × (joint − mid) + trim)",
                 "a positive trim raises the joint's angle on every joint", "Assembly section 11's item is closed"):
        assert said in row, said
    minus = [j.code for j in P.JOINTS if j.sign < 0]
    assert f"-1 at {', '.join(minus[:-1])} and {minus[-1]} and +1 at the other {['', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'][18 - len(minus)]}" in row
    assert f"({P.JOINT_BY_NAME['wrist_yaw'].ratio * P.CAL_TRIM_LIMIT_DEG:.0f} servo degrees at J17)" in row


def test_end_finder_never_waits_with_a_servo_stalled_and_never_jumps():
    """Review 2026-12-02, M17: the end finder held each step live until Ctrl-C, so a servo on its own stop stalled at up
    to 2.3 A while the builder looked, and its first step jumped 54 degrees unslewed. Now the outputs are off at every
    question, and no pulse changes by more than one 9 degree step at once, an Enable included."""
    from app import sim

    text = (DOCS / "assembly.md").read_text()
    arrival = text[text.index("### Check the parts on arrival") : text.index("## 2. Printing")]
    code = re.findall(r"```python\n(.*?)```", arrival, re.S)[1]
    assert "KeyboardInterrupt" not in code and "hold_until_enter" not in code and "finally:" in code
    assert "press Ctrl-C at the first step" not in arrival
    roll = P.JOINT_BY_NAME["forearm_roll"]
    us_per_deg = (P.SERVO_PULSE_MAX_US - P.SERVO_PULSE_MIN_US) / P.SERVO_RANGE_DEG
    # a servo whose ends are 72 degrees out, one that reaches J18's limits, and one stopped at the sweep's own end (Neon
    # re-check 2026-12-02, hand1-hardware-3 R3-3: the first step went 0 to 54 degrees, and an n there jumped back unslewed)
    def _check_arrival_sweep(stop_at: int) -> None:
        hand = sim.SimulatedHand()
        hand.begin(0)
        state = {"t": 0, "last": 1500, "worst": 0.0}  # the sweep left the horn at its centre
        seen, asked = set(), []

        def look():
            p = hand.pulses.get((roll.board, roll.channel))
            if p is not None:
                state["worst"] = max(state["worst"], abs(p - state["last"]))
                state["last"] = p
                seen.add(p)

        def send(line):
            ok, reply = hand.handle(line, state["t"])
            look()
            assert ok, (line, reply)

        class HC:
            def enable(self):
                send("E")

            def stop(self):
                send("X")

            def heartbeat(self):
                send("H")

            def set_pose(self, pose):
                send("P " + " ".join(f"{pose.get(j.name, j.home):.2f}" for j in P.JOINTS))

        def hold(seconds):
            for _ in range(int(seconds * 1000 / P.CONTROL_PERIOD_MS)):
                state["t"] += P.CONTROL_PERIOD_MS
                send("H")
                hand.tick(state["t"])
                look()

        def answer(prompt):
            asked.append(hand.enabled)
            a = int(re.search(r"([+-]\d+) degrees", prompt).group(1))
            return "" if abs(a) <= stop_at else "n"

        mid = {j.name: (j.lo + j.hi) / 2 for j in P.JOINTS}
        exec(code, {"P": P, "hc": HC(), "hold": hold, "MID": mid, "input": answer, "print": lambda *a, **k: None})  # noqa: S102  the doc's own code
        assert asked and not any(asked), "a question was asked with the outputs on"
        assert state["worst"] <= 9 * us_per_deg + 1, f"a pulse jumped {state['worst']} us"
        assert not hand.enabled and len(asked) == 2 * {45: 1, 72: 4, 99: 5}[stop_at]  # up to the first step that did not move
        if stop_at == 99:
            assert {P.SERVO_PULSE_MIN_US, P.SERVO_PULSE_MAX_US} <= seen

    for stop_at in (45, 72, 99):
        _check_arrival_sweep(stop_at)


def test_tendons_are_crimped_with_the_outputs_on_throughout():
    """Review 2026-12-02, M17: the crimping loop stopped the outputs after each joint and sent E again for the next, and
    an E from off sends every servo to the pose at full servo speed, so every joint that had sagged snapped back to
    mid-range while the builder's hands were in the hand. The outputs now come on once and stay on until the last joint
    is crimped: an E while on changes no target."""
    from app import sim

    text = (DOCS / "calibration.md").read_text()
    code = re.search(r"```python\n(.*?)```", text[text.index("## 3. Set the tendons") :], re.S).group(1)
    hand = sim.SimulatedHand()
    hand.begin(0)
    hand.handle("X", 0)  # section 2 ends on a stop
    t, came_on, held = [0], [], []

    def send(line):
        ok, reply = hand.handle(line, t[0])
        assert ok, (line, reply)

    class HC:
        def enable(self):
            was = hand.enabled
            send("E")
            came_on.append(not was)

        def stop(self):
            send("X")

        def set_pose(self, pose):
            send("P " + " ".join(f"{pose.get(j.name, j.home):.2f}" for j in P.JOINTS))

    def hold_until_enter(hc, prompt):
        hc.enable()
        held.append(hand.enabled)
        for _ in range(10):  # the builder crimps: heartbeats while input() waits
            t[0] += P.CONTROL_PERIOD_MS
            send("H")
            hand.tick(t[0])

    fitted = [j for j in P.JOINTS if j.name not in P.UNROUTED_JOINTS]
    mid = {j.name: (j.lo + j.hi) / 2 for j in fitted}
    exec(code, {"P": P, "hc": HC(), "hold_until_enter": hold_until_enter, "FITTED": fitted, "MID": mid})  # noqa: S102  the doc's own code
    tendon_joints = [j for j in fitted if j.name != "forearm_roll"]
    assert len(held) == len(tendon_joints) and all(held), "a joint was crimped with the outputs off"
    assert sum(came_on) == 1, f"the outputs came on from off {sum(came_on)} times: each one snaps every sagged joint"
    assert not hand.enabled, "the outputs are left on after the last joint"
    assert [j.code for j in tendon_joints][-2:] == ["J16", "J17"]  # the wrist pairs are crimped last


def test_forearm_pair_slack_is_measured_over_the_whole_roll_range():
    """Review 2026-12-02, M17: the slack was justified by the arc a point 22 mm out sweeps in 90 degrees, but J18 turns
    +/-90. What matters is how far the plan distance from the base's cable hole to each hub power hole changes over the
    whole range: the slack must cover the most it grows from roll 0, and the doc says how much loop lies loose at worst."""
    import math

    from cad import forearm as F

    j18 = P.JOINT_BY_NAME["forearm_roll"]
    hole = (0.0, -(F.BASE_R_IN - 1.0))  # the cable hole's inner mouth, on the -Y wall
    # Neon re-check 2026-12-02, hand1-hardware-2 R2-2: the pair cannot run straight across the hub; the roll servo's
    # body blocks the -X side, so it goes round the +X side of the spigot and of the servo's +X tab post, here a
    # circle through the post's outer face, each grown by the wire's radius (16 AWG silicone, about 3.2 mm across)
    wire_r = 1.6
    post_x = max(F.MG996R_X + d * P.MG996R.hole_spacing / 2 for d in (1, -1)) + P.MG996R_POST_W / 2
    R = max(P.MG996R_HORN_D / 2 + P.HORN_CLEAR + P.ROLL_HUB_SPIGOT_WALL, post_x) + wire_r

    def path(q):
        rp, rq = math.hypot(*hole), math.hypot(*q)
        sweep = (math.atan2(q[1], q[0]) - math.atan2(hole[1], hole[0])) % (2 * math.pi)  # anticlockwise: by +X
        arc = sweep - math.acos(min(1.0, R / rp)) - math.acos(min(1.0, R / rq))
        if arc <= 0:
            return math.hypot(q[0] - hole[0], q[1] - hole[1])
        return math.sqrt(rp * rp - R * R) + math.sqrt(max(0.0, rq * rq - R * R)) + R * arc

    grow = shrink = 0.0
    for r, a0 in P.ROLL_POWER_HOLES:
        d = {}
        for roll in range(int(j18.lo), int(j18.hi) + 1):
            a = math.radians(a0 + roll)
            d[roll] = path((r * math.cos(a), r * math.sin(a)))
        grow, shrink = max(grow, max(d.values()) - d[0]), max(shrink, d[0] - min(d.values()))
        assert max(d, key=d.get) == int(j18.hi)  # the pull is worst at full roll, not part way
    text = (DOCS / "wiring.md").read_text()
    slack = int(re.search(r"leave at least (\d+) mm of slack", text).group(1))
    assert slack >= grow + 10.0, "the slack does not cover the pair's pull over the roll range and its bend"
    assert f"grows by up to {grow:.0f} mm" in text and f"shrinks by up to {shrink:.0f} mm" in text
    assert f"about {slack + shrink:.0f} mm of loop lies loose" in text
    assert "sweeps in 90°" not in text


def test_range_check_reaches_each_limit_from_halfway_and_a_stall_is_cut_at_once():
    """Review 2026-12-02, M17 and the calibration.md:189 minor: the range check sent each joint from 10 degrees above
    mid-range straight to a limit before its ratio was checked, told the builder to answer a humming servo with Enter
    (the next pose drove it further), and quoted the MG996R's stall as 1.4 A; a replaced servo kept the old one's trim."""
    text = (DOCS / "calibration.md").read_text()
    section = text[text.index("## 5. Check the range and the scale") : text.index("## 6. Finish")]
    code = re.search(r"```python\n(.*?)```", section, re.S).group(1)
    assert "finally:" in code
    hand = _RecordingHand()
    fitted = [j for j in P.JOINTS if j.name not in P.UNROUTED_JOINTS]
    mid = {j.name: (j.lo + j.hi) / 2 for j in fitted}
    exec(code, {"hc": hand, "hold_until_enter": lambda hc, prompt: None, "FITTED": fitted, "MID": mid})  # noqa: S102  the doc's own code
    for j in fitted:
        seq = [p[j.name] for p in hand.poses if p[j.name] != mid[j.name] and all(p[k] == mid[k] for k in mid if k != j.name)]
        for limit in (j.lo, j.hi):
            assert seq.count(limit) == 1, f"{j.code} is taken to {limit:g} {seq.count(limit)} times"  # hand1-hardware-3 R3-5
            i = seq.index(limit)
            assert i > 0 and seq[i - 1] == pytest.approx((mid[j.name] + limit) / 2), f"{j.code} goes to {limit:g} from {seq[i - 1] if i else 'nowhere'}"
    assert "Press Ctrl-C at once" in section and "Press Enter at once" not in section
    assert f"a stalled wrist MG996R {P.MG996R_STALL_A} A" in section and "1.4 A" not in text
    finish = text[text.index("## 6. Finish") :]
    assert "`docs/assembly.md` section 12" in finish and "redo sections 2–4 for that joint only" not in finish
    service = (DOCS / "assembly.md").read_text().split("## 12. Service")[1]
    assert "`hc.set_trim(" in service and ", 0.0)`" in service


def test_every_hand_snippet_pastes_into_python_i_as_one_statement():
    """Neon re-check 2026-12-02, hand1-hardware-3 R3-1. The docs say to paste their code into `uv run python -i`, which
    runs each top-level statement as it arrives and waits for an empty line to end a compound one. Section 3 turned
    the outputs on before its `try:`, so a pause before that empty line let the 300 ms heartbeat timeout stop the hand,
    and the loop's first E was then refused (`ERR send P first`). A prompt in a top-level line also takes the next pasted
    line as its answer, and a line after an indented block without an empty line is a syntax error. Every block that
    drives the hand is now one statement, so nothing runs until it has all arrived."""
    import codeop

    def statements(code):
        out, buf = [], []
        for line in code.splitlines() + [""]:
            buf.append(line)
            src = "\n".join(buf)
            if not src.strip():
                buf = []
                continue
            compiled = codeop.compile_command(src, "<paste>", "single")  # raises SyntaxError as the console would
            if compiled is not None:
                out.append(src)
                buf = []
        return out

    checked = 0
    for name in ("calibration.md", "assembly.md"):
        for code in re.findall(r"```python\n(.*?)```", (DOCS / name).read_text(), re.S):
            if not re.search(r"hc\.enable\(|hold_until_enter\(|input\(", code):
                continue
            parts = statements(code)
            early = [p.splitlines()[0] for p in parts[:-1] if re.search(r"hc\.|input\(", p)]
            assert not early, f"{name}: these run before the rest of the block has arrived: {early}"
            checked += 1
    assert checked >= 8

def test_the_build_guide_carries_the_latest_bench_steps():
    """Neon re-check 2026-12-02, hand1-hardware-3 R3-4: the horn screw count on arrival, the halfway stop in the range
    check and the PIP-against-abduction check were in the docs but not in the printed guide."""
    guide = (DOCS / "guide" / "hand1-build-guide.html").read_text()
    assembly, calibration = (DOCS / "assembly.md").read_text(), (DOCS / "calibration.md").read_text()
    assert "Count the small screws in each MG996R bag" in assembly and "Small screws in each MG996R bag" in guide
    assert "more than a quarter of the way off" in calibration and "more than a quarter of the way off" in guide
    assert "**Abduction and the PIP.**" in calibration and "Abduction and the PIP." in guide

def test_the_guide_has_no_unfilled_field_and_its_code_pastes_into_python_i():
    """Neon re-check 2026-12-02, hand1-hardware-5 R5-1 and R5-2: a string that lost its f prefix printed {short} in the
    range check's step, and the trim step joined two blocks with no empty line between them, which python -i reads as
    a syntax error after the first block's finally:."""
    import codeop
    import html as H

    from tools.guide import book

    for s in book.steps():
        assert not re.search(r"\{[a-z_]+\}", s.text), (s.title, s.text)
        if not s.code or not re.search(r"\bhc\.|hold_until_enter\(", s.code) or re.search(r"^uv ", s.code, re.M):
            continue  # shell commands, or a step that mixes them in: not pasted into python -i whole
        buf, waits = [], []
        for line in s.code.splitlines() + [""]:
            buf.append(line)
            src = "\n".join(buf)
            if not src.strip():
                buf = []
                continue
            if codeop.compile_command(src, "<paste>", "single") is not None:
                waits.append(bool(re.search(r"hold_until_enter\(|input\(", src)))
                buf = []
        # hand1-hardware-7 R7-1: a prompt reads the next pasted line as its answer, so nothing may follow one
        assert not any(waits[:-1]), (s.title, waits)
    guide = H.unescape((DOCS / "guide" / "hand1-build-guide.html").read_text())
    assert "{short}" not in guide

def test_the_shopping_list_carries_the_holds_and_the_switch_rating():
    """Neon re-check 2026-12-02, hand1-hardware-6 R6-1: the switch's 30 A DC rule was only in the BOM's Note column,
    which the guide's shopping list does not print. The junction boards' hold is lifted (decisions E12), so neither
    the headers, the stripboard nor the guide may still carry it."""
    import html as H

    guide = H.unescape((DOCS / "guide" / "hand1-build-guide.html").read_text())
    rows = re.findall(r"<tr class=bom>.*?</tr>", guide, re.S)
    assert "30 A DC" in next(r for r in rows if "Inline XT60 power switch" in r)
    for part in ("Break-away 0.1 in male header", "Stripboard 2.54 mm"):
        assert "On hold" not in next(r for r in rows if part in r), part
    assert "junction board is on hold" not in guide.lower()

def test_fuse_and_switch_claims_match_what_the_supply_does():
    """Review 2026-12-02, M17: the docs said the 25 A fuse blows well before the supply cuts out. Above 40 A the supply's
    own protection acts first and recovers by itself, so the fuse acts only on a sustained overload below that, and
    slowly; and the inline switch must be rated for DC, which a 30 A figure on a listing may not be."""
    wiring, safety = (DOCS / "wiring.md").read_text(), (DOCS / "safety.md").read_text()
    assert "blows well before the supply would cut out" not in wiring and "blows on a short" not in safety
    # Neon re-check 2026-12-02, hand1-hardware-1 F5: a 25 A blade fuse carries 27.5 A for 100 h and may take 10 min
    # at 34 A, so the docs no longer say it blows on anything over 25 A; a short before the switch needs the mains off
    for text in (wiring, safety):
        assert "between 25 and 40 A" not in text and "may hold for minutes or not open at all" in text  # hand1-hardware-4 R4-3
    assert "27.5 A" in wiring and "unplug the mains cord" in safety
    switch = next(ln for ln in (ROOT / "bom" / "bom.csv").read_text().splitlines() if ln.startswith("Inline XT60 power switch"))
    assert "DC" in switch and "rated 30 A DC" in wiring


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
    for closed in ("four wrist ropes have no route", "0.77 mm", "Do not wind or power the wrist", "leave the J16 and J17 leads unplugged"):  # decisions M22
        assert closed not in section, closed
    for closed in ("Which way the servos turn", "has no sign for a joint", "run backwards until", "were not worked out", "was not read"):  # decisions E9
        assert closed not in section, closed
    assert "which way each servo model turns for a longer pulse" in section, "what is left of it is a hardware check"
    for still_open in ("wrist bay's small gaps", "wrist sheaves", "Threading the wrist ropes", "bend radius", "liner as a strut",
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
                 "Each post has one insert", "not in the CAD. Check it clears", "Check you can reach every spool",
                 "Find its route on the built hand", "From the wrist tunnel on", "no route"):
        assert not any(gone in b for b in boxes), gone
    assert not any(c.added for s in steps for c in s.checks if "Order changed" in c.added)
    joined = " ".join(boxes) + " ".join(s.table for s in steps)
    for kept in ("295 N", "No seller rates what a crimp tube holds", "MG996R's fit in the cutout", "MG996R's tab holes", "horn's fit in the spool pocket",
                 "round horn in the spool pocket", "round horn in the hub's pocket", "wrong switch setting", "Never fit a fuse larger", "7 strands",
                 "is no more than 2.2 mm across", "Bend an offcut round a 21 mm former",
                 "Each sheave must spin freely", "a printed sheave under a wrist rope's pull", "the gaps in this bay", "leading these ropes with the hand hanging on them"):
        assert kept in joined, f"a hardware check is missing: {kept}"
    # The wrist ropes have a route (decisions M22): no step tells the builder to leave them off, and the spools step winds them.
    spools = next(s for s in steps if s.title == "Onto the spools")
    assert "wait" not in spools.text and "do not power the wrist" not in spools.text and "unplug" not in spools.text
    assert "wind each pitch rope round its groove through the dorsal shell's last window" in spools.text


def test_liners_go_in_before_the_shells_close():
    """Both ends of a liner's run in the forearm are inside the shells (decisions M21), so the docs
    and the build guide fit the liners before the shells are closed."""
    from tools.guide import book

    text = (DOCS / "assembly.md").read_text()
    forearm = text[text.index("## 8. Forearm") : text.index("## 9. Tendons")]
    assert forearm.index("Fit the 30 liners") < forearm.index("Lead the four wrist ropes down the forearm") < forearm.index("Close the four lengths")
    titles = [s.title for s in book.steps()]
    assert titles.index("Liners into the row combs") < titles.index("Up through the attic and the throat") < titles.index("Close the shells")
    # The wrist ropes go in while the forearm is open too (decisions M22): anchored at the hand, then round the sheaves, then the shells.
    order = ["Forks and brackets onto the spine", "Wrist pitch tendons (J16)", "Wrist yaw tendons (J17)", "Wrist ropes round the sheaves", "Close the shells", "Wrist onto the forearm", "Onto the spools"]
    assert [titles.index(t) for t in order] == sorted(titles.index(t) for t in order)
    stages = {s.title: s.stage for s in book.steps()}
    assert all(stages[t] == book.STAGES.index("Forearm") for t in order[:6]) and titles.index("Pull-test one wrist crimp") < titles.index("Wrist pitch tendons (J16)")
    by_title = {s.title: s for s in book.steps()}
    assert f"(step {by_title['Liners into the row combs'].n})" in by_title["Liners into the hand"].text  # where the liners were seated, not where they were cut


def test_print_plan_says_once_how_the_long_prints_lie():
    """One print is longer than the bed less its margins: the spine, which lies on the diagonal. The shells were
    two more until each was divided in two lengths (decisions M22). The plan names the spine once and no shell."""
    from tools.guide import data, pages

    note = pages._long_prints_note()
    assert note.count("forearm_spine") == 1 and "diagonal" in note and "forearm_shell" not in note and "without a skirt or a brim" not in note
    long = [p.part for p in data.PRINTED.values() if pages.footprint(p)[0] > P.PRINT_BED[0] - 2 * pages.PLATE_GAP]
    assert long == ["forearm_spine"] and pages.is_diagonal(data.PRINTED["forearm_spine"])


class _RecordingLink:
    def __init__(self, port=None) -> None:
        self.port = port
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _RecordingHand:
    """Stands in for app.client.HandClient: keeps every joint a doc's code names in a command."""

    def __init__(self, link=None, *_, poses=None, named=None):
        self.link = link if link is not None else _RecordingLink(None)
        self.poses: list[dict[str, float]] = poses if poses is not None else []
        self.named: list[str] = named if named is not None else []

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

    def enable(self):
        pass

    def stop(self):
        pass

    def heartbeat(self):
        pass

    def save_trims(self):
        pass

    def reset_trims(self):
        pass

    def query(self):
        from app.client import Status

        return Status(True, "none", 0, {}, {})


def _run_doc_python(monkeypatch) -> _RecordingHand:
    """Run every Python block of the calibration guide, in order, and the assembly guide's arrival test, against
    a recording hand, with the clock and the prompts stubbed so nothing waits."""
    import builtins
    import time

    from app import client

    clock = [0.0]
    hands: list[_RecordingHand] = []
    shared_poses: list[dict[str, float]] = []
    shared_named: list[str] = []

    def _make_hand(*args):
        h = _RecordingHand(*args, poses=shared_poses, named=shared_named)
        hands.append(h)
        return h

    links: list[_RecordingLink] = []

    def _make_link(port=None, *_args, **_kwargs):
        for prev in links:
            if prev.port == port:
                assert prev.closed, f"previous SerialLink({port!r}) was not closed before reopening"
        link = _RecordingLink(port)
        links.append(link)
        return link

    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(builtins, "input", lambda *_: "")
    monkeypatch.setattr(client, "HandClient", _make_hand)
    monkeypatch.setattr(client, "SerialLink", _make_link)
    blocks = re.findall(r"```python\n(.*?)```", (DOCS / "calibration.md").read_text(), re.S)
    blocks += re.findall(r"```python\n(.*?)```", (DOCS / "assembly.md").read_text(), re.S)
    assert len(blocks) >= 6
    scope: dict = {}
    for block in blocks:
        exec(block, scope)  # noqa: S102  the docs' own code
    assert len(hands) >= 2, f"expected USB-replug snippet to reopen HandClient, saw {len(hands)}"
    merged = _RecordingHand()
    for h in hands:
        merged.poses.extend(h.poses)
        merged.named.extend(h.named)
    return merged


@pytest.mark.parametrize("waiting", [(), ("wrist_pitch", "wrist_yaw"), ("thumb_cmc_rot",)])
def test_no_step_commands_a_joint_whose_tendons_are_not_fitted(monkeypatch, waiting):
    """The calibration guide, the assembly guide and the build guide's calibration steps pose, trim and
    range-check exactly the joints whose tendons are on. That is every joint, now that the wrist is routed
    (decisions M22): UNROUTED_JOINTS is empty, and J16 and J17 are taken to both their limits like the rest.
    The guard itself is kept and exercised: name a joint in UNROUTED_JOINTS, as the wrist's two were, and no
    step commands it, while every other joint is still taken to both of its limits."""
    from tools.guide import book, pages

    assert P.UNROUTED_JOINTS == (), "a joint is named as having no tendons: the docs and the guide then skip it. Is that meant?"
    monkeypatch.setattr(P, "UNROUTED_JOINTS", waiting)
    hand = _run_doc_python(monkeypatch)
    posed = {name for pose in hand.poses for name in pose}
    assert posed and not posed & set(waiting), f"a pose names {sorted(posed & set(waiting))}"
    assert not set(hand.named) & set(waiting), f"a command names {sorted(set(hand.named) & set(waiting))}"
    fitted = [j for j in P.JOINTS if j.name not in waiting]
    assert posed == {j.name for j in fitted} and len(fitted) == len(P.JOINTS) - len(waiting)
    for j in fitted:  # the range check reaches every fitted joint's two limits: the wrist's too, when it is fitted
        seen = {pose[j.name] for pose in hand.poses}
        assert {j.lo, j.hi} <= seen, j.name
    text = (DOCS / "calibration.md").read_text()
    assert "FITTED = [j for j in P.JOINTS if j.name not in P.UNROUTED_JOINTS]" in text and "`UNROUTED_JOINTS` in `cad/parameters.py` is empty" in text
    assert "for j in P.JOINTS:" not in text and "for j in P.JOINTS}" not in text and "for j in FITTED:" in text
    assert "unplug the J16 and J17 leads" not in text and "Not set: no rope route yet" not in text and "except `wrist_wave`" not in text
    assert "Wrist pitch (J16), wrist yaw (J17), forearm roll (J18) | 0°" in text and "keep a wrist trim within ±10°" in text
    codes = [P.JOINT_BY_NAME[n].code for n in waiting]
    cal = [s for s in book.steps() if s.stage == 8]
    by_title = {s.title: s for s in cal}
    for title in ("Centre the servos", "Set each tendon pair", "Trim each joint"):
        assert all(code in by_title[title].text for code in codes), f"step '{title}' does not say which joints wait"
        if not waiting:
            assert "unplug" not in by_title[title].text and " but " not in by_title[title].text and "until their ropes" not in by_title[title].text, title
    assert "each fitted joint" in by_title["Check the range and the scale"].text
    for step in cal:  # the guide prints the docs' code: the same guard, not a copy that could drift
        for line in (step.code or "").splitlines():
            assert "P.JOINTS" not in line or "UNROUTED_JOINTS" in line, f"step {step.n}: {line}"
    # The app's own gestures are not the docs' code: a preset may pose a joint that waits, and the guide's last step then names it.
    posing = book.wrist_presets()
    if set(waiting) <= {"wrist_pitch", "wrist_yaw"}:
        assert posing == (["wrist_wave"] if waiting else [])  # the one preset that moves the wrist
    else:
        assert posing and "wrist_wave" not in posing  # the gestures that turn the thumb
    last = by_title["Cover on, trims written down"].text
    assert ("but " + " and ".join(posing) in last) if posing else ("Run each gesture in the app and look for rubbing" in last)
    table = pages.calibration_tables()
    assert table.count("no ropes yet") == len(waiting) and ("until their ropes have a route" in table) == bool(waiting)


def test_wiring_power_leads_match_fork_gauges_splice_and_xt60_heat_shrink():
    """NEON-R12-1, NEON-R12-2, OPUS-R12-1, OPUS-R12-5, NEON-R12-4, OPUS-R12-2, OPUS-R13-2, OPUS-R13-3:
    docs/wiring.md §3 specifies gauge-matched #6 forks for 18/16/12 AWG PSU leads, an explicit
    heat-shrunk inline soldered lap splice from the 12 AWG fuse-holder lead to 16 AWG red, and
    heat-shrink sleeving over both +V/-V XT60 solder cups; docs/assembly.md carries the 22-10 AWG
    fork crimper note, J17/J13 <= 0.5 mm flush-trim bounds, and the honest conservative/nominal
    J16 clearance bounds; docs/safety.md §7 covers the heat gun / hot-air station."""
    wiring = (DOCS / "wiring.md").read_text()
    s3 = wiring[wiring.index("## 3. Power wiring") : wiring.index("### 3.1 ")]
    for needle in (
        "red 22–16 AWG",
        "18 AWG AC mains",
        "blue 16–14 AWG",
        "16 AWG -V",
        "yellow 12–10 AWG",
        "12 AWG +V",
        "do not tin",
        "inline soldered lap splice",
        "sleeved in heat-shrink",
        "Slide heat-shrink tubing onto every lead before soldering",
        "both +V and -V cups",
    ):
        assert needle in s3, f"docs/wiring.md §3 missing {needle!r}"
    assert "solder cups are soldered as usual" not in s3

    asm = (DOCS / "assembly.md").read_text()
    assert "PSU's 16–14 AWG fork" not in asm and "PSU's 22–10 AWG" in asm
    sec3 = asm[asm.index("## 3. Fits and hardware") : asm.index("## 4. Fingers")]
    yaw_row = next(ln for ln in sec3.splitlines() if "Wrist hand-mount ears (J17 yaw)" in ln)
    assert "trim ≤ 0.5 mm" in yaw_row, yaw_row
    j13_step = asm[asm.index("4. Anchor and wind the J13 pair") : asm.index("5. Push the wire down its liner")]
    assert "trim flush ≤ 0.5 mm" in j13_step, j13_step
    j16_bullet = asm[asm.index("- **Pitch (J16):**") : asm.index("- **Yaw (J17):**")]
    assert "≥ 1.43 mm" not in j16_bullet and "≥ 1.36 mm" not in j16_bullet, j16_bullet
    for needle in (
        "≥ 1.01 mm",
        "3.0 × 2.2 mm",
        "≥ 0.90 mm",
        "0.9027 mm",
        "≥ 1.17 mm",
        "1.37 mm` nominal",
        "1.15 mm",
        "≥ 0.92 mm",
        "≥ 0.80 mm",
        "0.8061 mm",
        "≥ 1.08 mm",
        "1.27 mm` nominal",
    ):
        assert needle in j16_bullet, f"OPUS-R13-3/CARBON-R14-2/OPUS-R15-1: docs/assembly.md J16 missing {needle!r}: {j16_bullet}"
    assert "≥ 0.81 mm" not in j16_bullet, f"OPUS-R15-1: stale >= 0.81 mm worst-rotation claim in docs/assembly.md J16: {j16_bullet}"

    safety = (DOCS / "safety.md").read_text()
    sec7 = safety[safety.index("## 7. Building safely") :]
    assert "heat gun" in sec7.lower() and "hot-air station" in sec7.lower(), f"OPUS-R13-2: docs/safety.md §7 missing heat gun: {sec7}"


_STALE_WINDOW_NUM_WORDS = {15: "fifteen"}


def _norm_prose(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[ \t]*#[ \t]*", " ", text))


_HTML_SKIP_BLOCKS_RE = re.compile(r"<(style|script|svg)\b[^>]*>.*?</\1>|<!--.*?-->", re.I | re.S)
_HTML_BLOCK_TAG_RE = re.compile(
    r"</?(?:p|div|li|ul|ol|tr|td|th|br|table|thead|tbody|tfoot|h[1-6]|section|article|header|footer|pre|blockquote|hr|dt|dd)\b[^>]*>",
    re.I,
)
_HTML_INLINE_TAG_RE = re.compile(
    r"</?(?:span|b|strong|i|em|code|a|u|s|sub|sup|small|mark|abbr|wbr)\b[^>]*>",
    re.I,
)
_HTML_ANY_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html_text(html_src: str) -> str:
    """Strip non-prose blocks (<style>, <script>, <svg>, comments) and HTML markup, unwrapping
    inline spans (e.g. pages.tidy() nowrap spans) and unescaping HTML entities."""
    import html as html_lib

    s = _HTML_SKIP_BLOCKS_RE.sub(" ", html_src)
    s = _HTML_BLOCK_TAG_RE.sub("; ", s)
    s = _HTML_INLINE_TAG_RE.sub("", s)
    s = _HTML_ANY_TAG_RE.sub(" ", s)
    return html_lib.unescape(s)


def _find_stale_window_counts(text: str, *, n_spools: int = 15, is_html: bool = False) -> list[str]:
    """NEON-R22-2 / CARBON-R22-2 / OPUS-R22-F2 / NEON-R23-2 / CARBON-R23-2: Flag any phrase
    attributing `n_spools` (integer, decimal, or spelled-out word) to forearm/shell/servo/spool
    windows, without blinding on CSV comma prefixes, HTML spans/semicolons, compound hyphenated
    prepositions, adjectival 'clear', distributive singular claims, abbreviations, or trailing,
    singular, or possessive 'spool(s)' while still allowing genuine '15 spools' / '15 MG90S' /
    '15 servos' counts."""
    if is_html:
        text = _strip_html_text(text)
    norm = _norm_prose(text)
    alts = [rf"{n_spools}(?:\.0+)?"]
    if n_spools in _STALE_WINDOW_NUM_WORDS:
        alts.append(_STALE_WINDOW_NUM_WORDS[n_spools])
    num_pat = re.compile(
        rf"(?<![\w.±+/:–-])(?:{'|'.join(alts)})(?![\d./:–])(?!-\d)"
        rf"(?!\s*(?:mm|cm|m|deg|degrees|rad|ms|µs|us|kg|g|awg|hz|khz|mhz)\b|\s*[°%])",
        re.I,
    )
    tail_pat = re.compile(
        r"(?P<between>(?:(?!(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bfig)(?<!\bapprox)\.(?:\s|$)|[;!?]).){0,90}?)\bwindows?\b",
        re.I,
    )
    plural_counted = re.compile(
        r"\b(?:spools|servos|joints|tendons|ropes|liners|slots|channels|actuators|motors|rows|tiers|prints|files|parts|pairs)\b(?!['’])",
        re.I,
    )
    bare_win_mods = re.compile(
        r"^(?:[\s`\"'()-]|widened|bolted|forearm|dorsal|palmar|shell|access|servo|mg90s|spool|open|cutout|wrist|row|all|the|pass-through|clear|\d+(?:\.\d+)?\s*[×x]\s*\d+(?:\.\d+)?\s*mm)*$",
        re.I,
    )
    distributive_win = re.compile(
        r"^(?:\s+each)?\s+(?:has|have|gets?)\s+(?:its\s+own\s+|their\s+own\s+|a\s+dedicated\s+|a\s+separate\s+|an?\s+|one\s+|1\s+)"
        r"(?:[\s`\"'()-]|widened|bolted|forearm|dorsal|palmar|shell|access|servo|mg90s|spool|open|cutout|wrist|row|pass-through|clear|\d+(?:\.\d+)?\s*[×x]\s*\d+(?:\.\d+)?\s*mm)*$",
        re.I,
    )
    mg90s_clause = re.compile(
        r"\bMG90S\b(?!['’]).*(?<!-)\b(?:sit|sits|are|is|were|clears|must|can|may|need|use|run|lie|stand|hang|live|behind|under|inside|through|via|share|clear\s+(?:all|the|every|both|each|\d+))\b(?!-)",
        re.I,
    )
    hits: list[str] = []
    for m_num in num_pat.finditer(norm):
        m_tail = tail_pat.match(norm, m_num.end())
        if not m_tail:
            continue
        between = m_tail.group("between")
        m_pl = plural_counted.search(between)
        if m_pl:
            after_pl = between[m_pl.end() :]
            if not (bare_win_mods.fullmatch(after_pl) or distributive_win.fullmatch(after_pl)):
                continue
        if mg90s_clause.search(between):
            continue
        hits.append(norm[m_num.start() : m_tail.end()])
    return hits


def test_stale_window_count_guard_true_positives_and_negatives():
    """NEON-R22-2 / CARBON-R22-2 / OPUS-R22-F2: Direct unit tests pinning stale 15-window
    true positives (trailing spools, singular spool, possessive spools', servo/MG90S windows,
    spelled-out 'fifteen', decimal '15.0' and '43.0 × 27.0 mm', wrapped comments) and genuine
    15-spool / 15-servo / 15-MG90S true negatives."""
    n_mg_spools = sum(1 for j in P.JOINTS if j.servo == "MG90S")
    assert n_mg_spools == 15

    true_positives = (
        "Check all 15 bolted forearm shell windows before closing.",
        "all 15 widened 43 × 27 mm windows",
        "all 15 widened 43.0 × 27.0 mm windows",
        "all 15.0 shell windows",
        "15.0 widened 43.0 x 27.0 mm windows",
        "all 15 shell windows for the spools",
        "15 forearm shell windows (for spools)",
        "all 15 shell windows (serving the spools)",
        "15 MG90S spool shell windows",
        "Check all 15 spool shell windows before closing.",
        "15 servo-spool 43 × 27 mm windows",
        "the 15 spools' shell windows are bolted",
        "the 15 spools\u2019 shell windows are bolted",
        "Check the 15 forearm servo windows before closing.",
        "the 15 MG90S windows",
        "the 15 MG90S forearm shell windows",
        "15 MG90S (43 × 27 mm) windows",
        "all fifteen shell windows",
        "fifteen forearm servo windows",
        "fifteen 43 × 27 mm windows",
        "15-window forearm shell",
        "all 15 spools shell windows",
        "15 spools (through 15 shell windows)",
        "# Note: passes 15\n# MG90S spool shell windows.",
        # NEON-R23-2 / CARBON-R23-2: CSV comma-preceded cells, pass-through, clear, distributive, abbreviations
        ",53.96,15 forearm shell windows; J01-J15 plus 5 spares",
        ",53.96,fifteen shell windows; J01-J15 plus 5 spares",
        "Check all 15 MG90S pass-through shell windows.",
        "Check all 15 MG90S clear shell windows.",
        "Each of the 15 MG90S servos has a shell window.",
        "The 15 spools each have a forearm shell window.",
        "All 15 MG90S spools each get their own shell window.",
        "Check all 15 (e.g. dorsal/palmar) shell windows.",
        "Check all 15 (approx. 43 × 27 mm) shell windows.",
    )
    for phrase in true_positives:
        assert _find_stale_window_counts(phrase, n_spools=n_mg_spools), (
            f"stale-window guard missed true positive: {phrase!r}"
        )

    html_true_positives = (
        "<p>Check all 15 widened <span style='white-space:nowrap'>43 &times; 27 mm</span> "
        "(<span style='white-space:nowrap'>0&ndash;9&deg;</span>) shell windows</p>",
        "<p>Check all 15 <span style='white-space:nowrap;color:#000'>bolted</span> shell windows</p>",
        # NEON-R24-1: raw HTML &lt; prose spans must not be eaten by <[^>]+>, and <wbr> unwraps inline
        "<p>hold &lt; 45 MPa; check all 15 bolted forearm shell windows</p><p>done</p>",
        "<p>play (&lt; 2&deg; across all 15 widened 43 &times; 27 mm forearm shell windows)</p><br>",
        "<pre>while time.monotonic() &lt; end:</pre><p>through all 15 shell windows.</p><div class=meta><b>Tools</b></div>",
        "<p>Check all 15 bolted shell win<wbr>dows</p>",
        "<p>Check all 15 forearm_<wbr>shell windows</p>",
    )
    for html_phrase in html_true_positives:
        assert _find_stale_window_counts(html_phrase, n_spools=n_mg_spools, is_html=True), (
            f"stale-window HTML guard missed true positive: {html_phrase!r}"
        )

    # NEON-R24-1: Verify raw guide HTML preserves Step 68 ("through the shell windows.") past earlier &lt;
    # entities and catches injected 15-window mutations in Step 68 and after &lt; prose spans.
    guide_raw = (DOCS / "guide" / "hand1-build-guide.html").read_text()
    stripped_guide = _strip_html_text(guide_raw)
    assert "through the shell windows." in stripped_guide, "NEON-R24-1: Step 68 shell-windows prose was stripped"
    for needle, replacement in (
        ("through the shell windows.", "through all 15 shell windows."),
        ("&lt; 45 MPa", "&lt; 45 MPa; check all 15 bolted forearm shell windows"),
        ("&lt; 2°", "&lt; 2° across all 15 widened 43 × 27 mm forearm shell windows"),
    ):
        assert needle in guide_raw, f"guide HTML missing anchor {needle!r}"
        mutated = guide_raw.replace(needle, replacement, 1)
        assert _find_stale_window_counts(mutated, n_spools=n_mg_spools, is_html=True), (
            f"NEON-R24-1: stale-window HTML guard missed mutation on {needle!r}"
        )

    true_negatives = (
        "all 8 widened 43 × 27 mm bolted forearm shell windows (serving the 15 spools)",
        "all 8 shell windows (serving the 15 spools)",
        "all 8 widened 43 × 27 mm shell windows (serving the 15 spools), plus 1 dorsal wrist window",
        "15 MG90S spools (J01-J15) must clear all bolted forearm shell windows",
        "the 15 spools clear all 8 shell windows",
        "fifteen spools clear all 8 shell windows",
        "15 MG90S clear all 8 shell windows",
        "15 MG90S clear the shell windows",
        "15 MG90S servos sit behind the 8 shell windows",
        "15 servos are accessed through the shell windows",
        "15 servos have access through the 8 shell windows",
        "15 MG90S sit behind the 8 shell windows",
        "15 MG90S (J01-J15) behind the 8 shell windows",
        "all 15 MG90S joints share a single-layer pass window",
        "There are 15 spools. The shell windows are bolted.",
        "15 spools and 15 MG90S servos",
        "15 mm from the shell window",
        "±15° trim window",
        "15 deg pass window",
        "J15 shell window",
    )
    for phrase in true_negatives:
        hits = _find_stale_window_counts(phrase, n_spools=n_mg_spools)
        assert not hits, f"stale-window guard false-positived on {phrase!r}: {hits}"

    html_true_negatives = (
        "<p>There are 15 servos.</p><p>The 8 shell windows are bolted.</p>",
        "<p>Check all 8 widened <span style='white-space:nowrap'>43 &times; 27 mm</span> "
        "shell windows (serving the 15 spools).</p>",
        "<style>.p15 { width: 15px; } /* 15 shell windows */</style><p>8 shell windows</p>",
        # NEON-R24-1: td, th, and br act as clause boundaries so adjacent cells never merge into false positives
        "<table><tr><td>15 servos</td><td>43 &times; 27 mm shell windows</td></tr></table>",
        "<table><tr><th>15 servos</th><th>shell windows</th></tr></table>",
        "<p>15 servos<br>shell windows</p>",
        "<p>15 servos<br/>43 &times; 27 mm shell windows</p>",
    )
    for html_phrase in html_true_negatives:
        hits = _find_stale_window_counts(html_phrase, n_spools=n_mg_spools, is_html=True)
        assert not hits, f"stale-window HTML guard false-positived on {html_phrase!r}: {hits}"


def test_forearm_docs_comments_and_guide_match_live_cad():
    """NEON-R18-3/4/5, CARBON-R18-1/2, OPUS-R18-1/2/4, NEON-R19-1/2, CARBON-R19-1, OPUS-R19-1a/1b:
    Programmatically pin docs/assembly.md, docs/calibration.md, docs/decisions.md (M14, M17, M21,
    M22, L4), cad/parameters.py, cad/forearm.py, tools/guide/book.py, and the built guide HTML to
    live forearm CAD (spine_bed, shell lengths, window dimensions & bridges, attic THROAT_PLAN
    minima, spool headroom to unwindowed R_IN, ROW_COMB_T, gate heights, liner/cap margins, and
    <= 8 mm tab screws) so docs and guide never drift."""
    import csv
    import html as html_lib
    import math
    import zlib

    import cadquery as cq
    import numpy as np
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import forearm as F
    from cad import wrist_bay as WB
    from tools import attic
    from tools import loads as L
    from tools import wrist_gate as WG
    from tools.guide import book, data

    # 1. Dead SERVO_SIDE_OFFSET deleted; stale +1.06/+0.72 comments gone from cad/forearm.py
    assert not hasattr(P, "SERVO_SIDE_OFFSET"), "CARBON-R18-2: dead SERVO_SIDE_OFFSET still in cad/parameters.py"
    forearm_src = (ROOT / "cad" / "forearm.py").read_text()
    params_src = (ROOT / "cad" / "parameters.py").read_text()
    assert "+1.06" not in forearm_src and "+0.72" not in forearm_src, "NEON-R18-4/OPUS-R18-2: stale draft offsets in cad/forearm.py"

    # 2. docs/assembly.md §2 spine bed square, shell lengths & spool headroom match live CAD
    table = {r[0]: r[1] for r in data.md_table("assembly.md", "## 2. Printing", 1)[1:]}
    _, _, square, _ = WG.spine_bed()
    assert f"square of {square:.1f} mm" in table["Spine"], f"NEON-R18-3/CARBON-R18-1: Spine row stale: {table['Spine']}"
    pieces = [round(z1 - z0, 1) for z0, z1 in WG.shell_pieces().values()]
    with (ROOT / "stl" / "manifest.csv").open(newline="") as fh:
        manifest_rows = list(csv.DictReader(fh))
    stl_lens = [float(r["bbox_z"]) for r in manifest_rows if r["part"].startswith("forearm_shell_")]
    assert f"{min(stl_lens):.1f} to {max(stl_lens):.1f} mm" in table["Forearm shells"], table["Forearm shells"]
    assert f"{min(pieces):.1f} to {max(pieces):.1f} mm" in table["Forearm shells"], table["Forearm shells"]

    # OPUS-R19-1b: Pin wrist_pitch_spool and MG90S spool unwindowed R_IN headroom in assembly.md AND built guide
    r_in_tube = cq.Solid.makeCylinder(
        F.R_IN + 5.0, F.Z_TOP - F.Z_END + 20.0, cq.Vector(0, 0, F.Z_END - 10.0), cq.Vector(0, 0, 1)
    ).cut(
        cq.Solid.makeCylinder(F.R_IN, F.Z_TOP - F.Z_END + 22.0, cq.Vector(0, 0, F.Z_END - 11.0), cq.Vector(0, 0, 1))
    )
    spools_by_par = {par: F.servo_spool(par) for par in F.SERVO_SPOOL_PARITIES}
    min_mg_headroom = min(
        float(
            BRepExtrema_DistShapeShape(
                F.place_spool(spools_by_par[F.servo_spool_parity(sd, col)], sd, col, z).val().wrapped,
                r_in_tube.wrapped,
            ).Value()
        )
        for jn, (_, sd, col, z) in zip(F.slot_joints(), F.slots())
        if jn != "spare"
    )
    _, pitch_flip, pitch_z = next(w for w in F.wrist_servos() if w[0] == "wrist_pitch")
    pitch_spool_placed = F.place_wrist_spool(F.wrist_spool("wrist_pitch"), pitch_flip, pitch_z)
    pitch_headroom = float(
        BRepExtrema_DistShapeShape(
            pitch_spool_placed.val().wrapped,
            r_in_tube.wrapped,
        ).Value()
    )
    # NEON-R21-3: Pin wrist_pitch_spool clearance to live windowed dorsal shell in cad/parameters.py & decisions.md L2
    shell_parts = F.shell_pieces()
    pitch_dorsal_shell_gap = min(
        float(BRepExtrema_DistShapeShape(pitch_spool_placed.val().wrapped, shell_parts[nm].val().wrapped).Value())
        for nm in ("forearm_shell_dorsal_hub", "forearm_shell_dorsal_wrist")
    )
    pitch_dorsal_floor = math.floor(pitch_dorsal_shell_gap * 100.0) / 100.0
    pitch_dorsal_round = round(pitch_dorsal_shell_gap, 2)
    params_prose = re.sub(r"\s+", " ", re.sub(r"[ \t]*#[ \t]*", " ", params_src))
    assert "1.12 mm clear of" not in params_prose, "NEON-R21-3: stale 1.12 mm dorsal-shell clearance in cad/parameters.py"
    assert f"keeping pitch >= {pitch_dorsal_floor:.2f} mm clear of windowed dorsal shell" in params_prose, (
        f"NEON-R21-3: cad/parameters.py missing live floored pitch-to-dorsal-shell clearance {pitch_dorsal_floor:.2f} mm (live {pitch_dorsal_shell_gap:.4f} mm)"
    )
    mg_hr_floor = math.floor(min_mg_headroom * 100.0) / 100.0
    pitch_hr_floor = math.floor(pitch_headroom * 100.0) / 100.0
    m_hr = re.search(
        r"`wrist_pitch_spool` has (\d+\.\d+) mm of headroom to the unwindowed inner wall; MG90S spools >= (\d+\.\d+) mm",
        table["Forearm shells"],
    )
    assert m_hr, f"OPUS-R19-1b: docs/assembly.md Forearm shells row missing spool headroom claim: {table['Forearm shells']}"
    assert float(m_hr.group(1)) == pytest.approx(pitch_hr_floor, abs=1e-9) and float(m_hr.group(1)) <= pitch_headroom, (
        m_hr.group(1),
        pitch_hr_floor,
    )
    assert float(m_hr.group(2)) == pytest.approx(mg_hr_floor, abs=1e-9) and float(m_hr.group(2)) <= min_mg_headroom, (
        f"OPUS-R19-1b: docs/assembly.md MG90S headroom {m_hr.group(2)} != floored live {mg_hr_floor:.2f} (live {min_mg_headroom:.4f})"
    )

    guide_raw = (DOCS / "guide" / "hand1-build-guide.html").read_text()
    guide_text = html_lib.unescape(guide_raw)
    guide_hr_matches = re.findall(
        r"<code>wrist_pitch_spool</code> has (\d+\.\d+) mm of headroom to the unwindowed inner wall; MG90S spools >= (\d+\.\d+) mm",
        guide_text,
    )
    assert len(guide_hr_matches) == 4, (
        f"OPUS-R19-1b/NEON-R20-2: expected 4 forearm-shell headroom entries with <code>wrist_pitch_spool</code> in guide HTML, got {len(guide_hr_matches)}"
    )
    for p_str, mg_str in guide_hr_matches:
        assert float(p_str) == pytest.approx(pitch_hr_floor, abs=1e-9) and float(p_str) <= pitch_headroom, (p_str, pitch_hr_floor)
        assert float(mg_str) == pytest.approx(mg_hr_floor, abs=1e-9) and float(mg_str) <= min_mg_headroom, (
            f"OPUS-R19-1b: guide HTML MG90S headroom {mg_str} != floored live {mg_hr_floor:.2f} (live {min_mg_headroom:.4f})"
        )
    # NEON-R20-2: Zero literal Markdown backticks may leak into the rendered guide HTML or PDF text
    guide_visible = html_lib.unescape(
        re.sub(r"<[^>]+>", "", re.sub(r"<(style|svg)\b[^>]*>.*?</\1>", "", guide_raw, flags=re.S | re.I))
    )
    assert "`" not in guide_visible, f"NEON-R20-2: literal backtick(s) leaked into rendered guide HTML ({guide_visible.count('`')})"
    pdf_bytes = (DOCS / "guide" / "hand1-build-guide.pdf").read_bytes()
    pdf_cmaps: dict[int, dict[str, str]] = {}
    pdf_font_cmaps: dict[int, int] = {}
    pdf_streams_by_id: dict[int, bytes] = {}
    for obj_m in re.finditer(rb"(\d+)\s+0\s+obj\b(.*?)endobj", pdf_bytes, re.S):
        oid = int(obj_m.group(1))
        body = obj_m.group(2)
        tm = re.search(rb"/ToUnicode\s+(\d+)\s+0\s+R", body)
        if tm:
            pdf_font_cmaps[oid] = int(tm.group(1))
        sm = re.search(rb"stream\r?\n(.*?)endstream", body, re.S)
        if sm:
            try:
                dec = zlib.decompress(sm.group(1))
            except zlib.error:
                continue
            pdf_streams_by_id[oid] = dec
            if b"beginbfchar" in dec or b"beginbfrange" in dec:
                mp: dict[str, str] = {}
                for blk in re.findall(rb"beginbfchar(.*?)endbfchar", dec, re.S):
                    for a_hex, b_hex in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", blk):
                        mp[a_hex.decode().upper()] = bytes.fromhex(b_hex.decode()).decode("utf-16-be", "replace")
                for blk in re.findall(rb"beginbfrange(.*?)endbfrange", dec, re.S):
                    for a_hex, b_hex, c_hex in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", blk):
                        width = len(a_hex)
                        s0, s1, d0 = int(a_hex, 16), int(b_hex, 16), int(c_hex, 16)
                        for k_idx in range(s1 - s0 + 1):
                            mp[f"{s0 + k_idx:0{width}X}"] = chr(d0 + k_idx)
                pdf_cmaps[oid] = mp
    pdf_decoded_chunks: list[str] = []
    for obj_m in re.finditer(rb"(\d+)\s+0\s+obj\b(.*?)endobj", pdf_bytes, re.S):
        body = obj_m.group(2)
        if re.search(rb"/Type\s*/Page\b", body) and not re.search(rb"/Type\s*/Pages\b", body):
            cm = re.search(rb"/Contents\s+(\d+)\s+0\s+R", body)
            if not cm or int(cm.group(1)) not in pdf_streams_by_id:
                continue
            res = body
            rm = re.search(rb"/Resources\s+(\d+)\s+0\s+R", body)
            if rm:
                rm_obj = re.search(rf"\b{int(rm.group(1))}\s+0\s+obj\b(.*?)endobj".encode(), pdf_bytes, re.S)
                if rm_obj:
                    res = rm_obj.group(1)
            fmap = {
                fn: pdf_cmaps[pdf_font_cmaps[int(foid)]]
                for fn, foid in re.findall(rb"/(F\d+)\s+(\d+)\s+0\s+R", res)
                if int(foid) in pdf_font_cmaps and pdf_font_cmaps[int(foid)] in pdf_cmaps
            }
            cur_map: dict[str, str] | None = None
            for tok in re.finditer(rb"/(F\d+)\s+[\d.]+\s+Tf|<([0-9A-Fa-f]+)>", pdf_streams_by_id[int(cm.group(1))]):
                if tok.group(1):
                    cur_map = fmap.get(tok.group(1))
                elif tok.group(2) and cur_map:
                    hx = tok.group(2).decode().upper()
                    step = len(next(iter(cur_map)))
                    for i_hx in range(0, len(hx), step):
                        pdf_decoded_chunks.append(cur_map.get(hx[i_hx : i_hx + step], ""))
    pdf_decoded_text = "".join(pdf_decoded_chunks)
    assert "wrist_pitch_spool" in pdf_decoded_text, "PDF ToUnicode decode failed to read Print Plan text"
    assert "`" not in pdf_decoded_text, f"NEON-R20-2: literal backtick(s) leaked into rendered PDF text ({pdf_decoded_text.count('`')})"
    pdf_ligatures = [ch for ch in pdf_decoded_text if 0xFB00 <= ord(ch) <= 0xFB06]
    assert not pdf_ligatures, f"OPUS-R24-8: PDF text layer contains {len(pdf_ligatures)} ligature glyph(s): {sorted(set(pdf_ligatures))}"

    # 3. docs/decisions.md M14, M17, M21, L2, L4 and docs/calibration.md pinned to live CAD
    rows = {ln.split("|")[1].strip(): ln for ln in (DOCS / "decisions.md").read_text().splitlines() if ln.startswith("| ")}
    assert f"keeps {pitch_dorsal_round:.2f} mm from the windowed dorsal shell" in rows["L2"], (
        f"NEON-R21-3: docs/decisions.md L2 pitch dorsal-shell clearance != live {pitch_dorsal_round:.2f} mm: {rows['L2']}"
    )
    assert f"{P.SERVO_TIER_PITCH:g} mm tier pitch" in rows["M14"] and "8.5 mm and 25.5 mm into each 34 mm tier" not in rows["M14"]

    d_wins, p_wins = F.shell_windows(1), F.shell_windows(-1)
    d_bridges = [round(d_wins[i][1] - d_wins[i + 1][2], 2) for i in range(len(d_wins) - 1)]
    p_bridges = [round(p_wins[i][1] - p_wins[i + 1][2], 2) for i in range(len(p_wins) - 1)]
    mg_w = round(2 * d_wins[0][0])
    mg_h = round(d_wins[0][2] - d_wins[0][1])
    for wins in (d_wins, p_wins):
        assert all(round(2 * w[0]) == mg_w and round(w[2] - w[1]) == mg_h for w in wins[:4]), wins
    assert f"{mg_w} × {mg_h} mm" in rows["M17"], rows["M17"]
    assert f"{d_bridges[1]:g} mm bridge between regular row windows" in rows["M17"], rows["M17"]
    assert f"{d_bridges[0]:.2f} mm dorsal / {p_bridges[0]:g} mm palmar" in rows["M17"], rows["M17"]
    assert f"{d_bridges[-1]:.2f} mm below the last row's window" in rows["M17"], rows["M17"]
    assert "6 mm bridge between windows" not in rows["M17"] and "4.75 mm below" not in rows["M17"]

    # NEON-R19-1 / CARBON-R19-1 / OPUS-R19-1a: Pin MG90S shell window in calibration.md, assembly.md, and across all docs & guide
    cal_text = (DOCS / "calibration.md").read_text()
    asm_text = (DOCS / "assembly.md").read_text()
    assert re.search(rf"widened\s+`{mg_w}\s*×\s*{mg_h}\s*mm`\s+shell window", cal_text), (
        f"NEON-R19-1/CARBON-R19-1/OPUS-R19-1a: docs/calibration.md missing live {mg_w} × {mg_h} mm shell window"
    )
    assert f"{mg_w} × {mg_h} mm" in asm_text, f"docs/assembly.md missing live {mg_w} × {mg_h} mm shell window"
    for md_path in (*sorted(DOCS.glob("*.md")), ROOT / "README.md"):
        bad_wins = [
            m.group(0)
            for m in re.finditer(rf"{mg_w}(?:\.0+)?\s*[×x]\s*(\d+(?:\.\d+)?)\s*mm", md_path.read_text())
            if float(m.group(1)) != mg_h
        ]
        assert not bad_wins, f"NEON-R19-1: stale MG90S shell window in {md_path.name}: {bad_wins}"
    bad_guide_wins = [
        m.group(0)
        for m in re.finditer(rf"{mg_w}(?:\.0+)?\s*[×x]\s*(\d+(?:\.\d+)?)\s*mm", guide_text)
        if float(m.group(1)) != mg_h
    ]
    assert not bad_guide_wins, f"NEON-R19-1: stale MG90S shell window in guide HTML: {bad_guide_wins}"

    # OPUS-R20-3 / NEON-R21-1 / CARBON-R21-1 / OPUS-R21-2 / NEON-R22-2 / CARBON-R22-2 / OPUS-R22-F2:
    # Pin exact count of MG90S 43 x 27 mm shell windows (8, serving 15 spools) from F.shell_windows()
    # across docs/*.md, README.md, bom/bom.csv, docs/guide/hand1-build-guide.html, cad/*.py,
    # tools/**/*.py, and every tests/*.py outside test_docs.py (which houses the guard's own unit-test
    # true-positive corpus), plus L4 live sheaved yaw SF (4.21/2.11).
    n_mg_wins = sum(1 for w in (*d_wins, *p_wins) if round(2 * w[0]) == mg_w and round(w[2] - w[1]) == mg_h)
    n_mg_spools = sum(1 for j in P.JOINTS if j.servo == "MG90S")
    assert n_mg_wins == 8 and n_mg_spools == 15, (n_mg_wins, n_mg_spools)
    assert f"all {n_mg_wins} widened `{mg_w} × {mg_h} mm` bolted forearm shell windows (serving the {n_mg_spools} spools)" in rows["L4"], rows["L4"]
    assert f"all {n_mg_wins} widened `{mg_w} × {mg_h} mm` shell windows (serving the {n_mg_spools} spools)" in asm_text
    assert f"all {n_mg_wins} shell windows (serving the {n_mg_spools} spools)" in cal_text
    cad_win_phrase = f"all {n_mg_wins} widened {mg_w} × {mg_h} mm bolted forearm shell windows (serving the {n_mg_spools} spools)"
    assert _norm_prose(params_src).count(cad_win_phrase) >= 2, "NEON-R21-1: cad/parameters.py missing live 8-window wording"
    assert _norm_prose(forearm_src).count(cad_win_phrase) >= 2, "NEON-R21-1: cad/forearm.py missing live 8-window wording"
    self_path = Path(__file__).resolve()
    other_tests = tuple(p for p in sorted((ROOT / "tests").glob("*.py")) if p.resolve() != self_path)
    assert ROOT / "tests" / "test_audit_20261207_cad.py" in other_tests and len(other_tests) >= 12
    scan_paths = (
        *sorted(DOCS.glob("*.md")),
        ROOT / "README.md",
        ROOT / "bom" / "bom.csv",
        *sorted((ROOT / "cad").glob("*.py")),
        *sorted((ROOT / "tools").rglob("*.py")),
        *other_tests,
    )
    for check_path in scan_paths:
        stale_hits = _find_stale_window_counts(check_path.read_text(), n_spools=n_mg_spools)
        assert not stale_hits, (
            f"OPUS-R20-3/OPUS-R21-2/NEON-R22-2/CARBON-R22-2/OPUS-R22-F2: stale {n_mg_spools}-window count in {check_path.relative_to(ROOT)}: {stale_hits}"
        )
    guide_stale_hits = _find_stale_window_counts(guide_raw, n_spools=n_mg_spools, is_html=True)
    assert not guide_stale_hits, (
        f"OPUS-R20-3/OPUS-R21-2/NEON-R22-2/CARBON-R22-2/OPUS-R22-F2/NEON-R24-1: stale {n_mg_spools}-window count in guide HTML: {guide_stale_hits}"
    )

    wy = L.wrist_load("wrist_yaw", sheaves=1)
    yaw_sf_compact = f"{wy.sf_stall:.2f}/{wy.sf_cont:.2f}"
    assert f"yaw SF to {yaw_sf_compact}" in rows["L4"], f"OPUS-R20-3: L4 yaw SF does not match live {yaw_sf_compact}: {rows['L4']}"
    decisions_full = (DOCS / "decisions.md").read_text()
    for stale_sf in ("4.23/2.12", "4.23 / 2.12", "4.22/2.11", "4.22 / 2.11"):
        assert stale_sf not in decisions_full, f"OPUS-R20-3: stale yaw SF {stale_sf!r} in docs/decisions.md"
        assert stale_sf not in guide_text, f"OPUS-R20-3: stale yaw SF {stale_sf!r} in guide HTML"

    d_gate_h = P.ROW_COMB_GATE_BY_SIDE[1][1] - P.ROW_COMB_GATE_BY_SIDE[1][0]
    p_gate_h = P.ROW_COMB_GATE_BY_SIDE[-1][1] - P.ROW_COMB_GATE_BY_SIDE[-1][0]
    assert f"{F.ROW_COMB_T:.2f} mm wall" in rows["M21"], rows["M21"]
    assert f"2.6 × {d_gate_h:.1f} mm dorsal" in rows["M21"] and f"2.6 × {p_gate_h:.1f} mm palmar" in rows["M21"], rows["M21"]
    assert f"PALMAR_ROW0_OUTER_EXIT_Y = {P.PALMAR_ROW0_OUTER_EXIT_Y:.1f} mm" in rows["M21"], rows["M21"]
    assert "0.67 mm over a servo of the other face" not in rows["M21"] and "closed all round for 2.4 mm" not in rows["M21"]

    # NEON-R19-2 / OPUS-R20-2 / NEON-R21-2 / CARBON-R21-2: Pin M21 +Y and -Y attic minimum liner
    # centre-to-centre spacing directly to live THROAT_PLAN via shared exact Ericson §5.1.9 helper.
    attic_floors = {side: attic.floor_mm(attic.plan_score(side)) for side in (1, -1)}
    m_attic = re.search(
        r"no two liners come nearer than (\d+\.\d+) mm, centre to centre, on the \+Y face and (\d+\.\d+) mm on the -Y face",
        rows["M21"],
    )
    assert m_attic, f"NEON-R19-2: docs/decisions.md M21 missing attic centre-to-centre spacing claim: {rows['M21']}"
    assert float(m_attic.group(1)) == pytest.approx(attic_floors[1], abs=1e-9), (
        f"NEON-R19-2/OPUS-R20-2: M21 +Y attic spacing {m_attic.group(1)} != live exact seg-seg floor {attic_floors[1]:.2f}"
    )
    assert float(m_attic.group(2)) == pytest.approx(attic_floors[-1], abs=1e-9), (
        f"NEON-R19-2/OPUS-R20-2: M21 -Y attic spacing {m_attic.group(2)} != live exact seg-seg floor {attic_floors[-1]:.2f}"
    )

    # OPUS-R24-6: Pin M21's attic_need() figure directly to live routes.attic_need()
    from cad import routes as R

    m_attic_need = re.search(r"`attic_need\(\)` gives (\d+\.\d+)\)", rows["M21"])
    assert m_attic_need, f"OPUS-R24-6: docs/decisions.md M21 missing attic_need() figure: {rows['M21']}"
    assert m_attic_need.group(1) == f"{R.attic_need():.2f}", (
        f"OPUS-R24-6: M21 attic_need() {m_attic_need.group(1)} != live {R.attic_need():.4f}"
    )

    # OPUS-R22-F1 + note (a): Pin M21 liner bend-angle range and PTFE cut/bought totals to live routes & BOM
    from bom import total as BOM

    live_routes = R.routes()

    def _turn_deg(pts: np.ndarray) -> float:
        d = np.diff(pts, axis=0)
        d = d[np.linalg.norm(d, axis=1) > 1e-12]
        u = d / np.linalg.norm(d, axis=1, keepdims=True)
        return float(np.degrees(np.arccos(np.clip(np.sum(u[:-1] * u[1:], axis=1), -1.0, 1.0))).sum())

    turns = sorted((_turn_deg(r.liner), r) for r in live_routes)
    lo_turn, hi_turn = turns[0][0], turns[-1][0]
    hi_code = P.JOINT_BY_NAME[turns[-1][1].joint].code
    m_turn = re.search(
        r"A liner turns through (\d+(?:\.\d+)?)° to (\d+(?:\.\d+)?)° in all between its two ends \((J\d+)'s first rope the most\)",
        rows["M21"],
    )
    assert m_turn, f"OPUS-R22-F1: docs/decisions.md M21 missing liner turning range: {rows['M21']}"
    assert m_turn.group(1) == f"{lo_turn:.1f}" and m_turn.group(2) == f"{hi_turn:.1f}" and m_turn.group(3) == hi_code, (
        f"OPUS-R22-F1: M21 turning ({m_turn.groups()}) != live ({lo_turn:.1f}, {hi_turn:.1f}, {hi_code})"
    )
    cut_exact_m = sum(R.liner_cut(r) for r in live_routes) / 1000.0
    cut_guide_m = sum(int(-(-R.liner_cut(r) // 5) * 5) for r in live_routes) / 1000.0
    ptfe_line = next(ln for ln in BOM.load() if "PTFE tube 1 mm ID x 2 mm OD" in ln.part)
    bought_m = ptfe_line.qty * float(re.search(r"(\d+(?:\.\d+)?)\s*m$", ptfe_line.part).group(1))
    m_ptfe = re.search(
        r"The (\d+) liners add up to (\d+\.\d+) m exact \((\d+\.\d+) m rounded up to 5 mm in the build guide\) of the (\d+(?:\.\d+)?) m bought\.",
        rows["M21"],
    )
    assert m_ptfe, f"OPUS-R22 note (a): docs/decisions.md M21 missing PTFE cut/bought totals: {rows['M21']}"
    assert (
        int(m_ptfe.group(1)) == len(live_routes)
        and m_ptfe.group(2) == f"{cut_exact_m:.2f}"
        and m_ptfe.group(3) == f"{cut_guide_m:.2f}"
        and float(m_ptfe.group(4)) == pytest.approx(bought_m, abs=1e-9)
    ), (m_ptfe.groups(), len(live_routes), f"{cut_exact_m:.2f}", f"{cut_guide_m:.2f}", bought_m)
    assert "5.3 m of the 6 m bought" not in decisions_full and "108° to 421°" not in decisions_full

    # Programmatically derive live MG90S cap & crimp+tail clearance to wrist ropes (P+/P-/Y+/Y-) and all 30 overhead liners
    liner_pts = np.vstack([
        p + (q - p) * np.linspace(0, 1, max(int(np.linalg.norm(q - p) / 0.25), 2))[:, None]
        for rt in live_routes
        for p, q in zip(rt.liner[rt.forearm_from : -1], rt.liner[rt.forearm_from + 1 :])
    ])
    p_pts = np.vstack([
        np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * np.linspace(0, 1, max(int(np.linalg.norm(np.asarray(b, float) - np.asarray(a, float)) / 0.25), 2))[:, None]
        for wr in WB.ropes().values()
        for a, b in wr.runs()
    ])
    min_cap_l = math.inf
    min_ct_l = math.inf
    min_cap_w = math.inf
    min_ct_w = math.inf
    for jn, (_, side, col, z) in zip(F.slot_joints(), F.slots()):
        if jn == "spare":
            continue
        ax, ay, az = F.spool_axis(side, col, z)
        y0, y1 = sorted((ay + side * P.SPOOL_HEIGHT, ay + side * P.SERVO_SPOOL_CAP_Z))
        dr_l = np.maximum(np.hypot(liner_pts[:, 0] - ax, liner_pts[:, 2] - az) - P.SERVO_SPOOL_CAP_R, 0.0)
        dy_l = np.maximum(np.maximum(y0 - liner_pts[:, 1], liner_pts[:, 1] - y1), 0.0)
        min_cap_l = min(min_cap_l, float(np.hypot(dr_l, dy_l).min()) - R.LINER_R)
        dr = np.maximum(np.hypot(p_pts[:, 0] - ax, p_pts[:, 2] - az) - P.SERVO_SPOOL_CAP_R, 0.0)
        dy = np.maximum(np.maximum(y0 - p_pts[:, 1], p_pts[:, 1] - y1), 0.0)
        min_cap_w = min(min_cap_w, float(np.hypot(dr, dy).min()) - P.WRIST_TENDON_WIRE_DIAMETER / 2)
        for anc in F.servo_spool_anchors(F.servo_spool_parity(side, col)):
            b_np, d_np = np.array(anc["seat"], float), np.array(anc["d3"], float)
            ux, uy = anc["u_xy"]
            e1 = np.array([-uy, ux, 0.0])
            e2 = np.cross(d_np, e1)
            verts = [
                b_np + s_ax * d_np + u * e1 + v * e2
                for s_ax in (0.0, 1.50)
                for u, v in ((0.95, 0.50), (0.95, -0.50), (-0.95, 0.50), (-0.95, -0.50), (0.50, 0.95), (0.50, -0.95), (-0.50, 0.95), (-0.50, -0.95))
            ] + [b_np + 1.80 * d_np + u * e1 + v * e2 for u, v in ((0.275, 0.0), (-0.275, 0.0), (0.0, 0.275), (0.0, -0.275))]
            for pt in verts:
                r_xy = math.hypot(float(pt[0]), float(pt[1]))
                y_w = ay + side * float(pt[2])
                min_ct_l = min(
                    min_ct_l,
                    float(np.hypot(np.abs(np.hypot(liner_pts[:, 0] - ax, liner_pts[:, 2] - az) - r_xy), liner_pts[:, 1] - y_w).min()) - R.LINER_R,
                )
                min_ct_w = min(
                    min_ct_w,
                    float(np.hypot(np.abs(np.hypot(p_pts[:, 0] - ax, p_pts[:, 2] - az) - r_xy), p_pts[:, 1] - y_w).min()) - P.WRIST_TENDON_WIRE_DIAMETER / 2,
                )
    cap_l_floor = math.floor(min_cap_l * 100.0) / 100.0
    ct_l_floor = math.floor(min_ct_l * 100.0) / 100.0
    cap_floor = math.floor(min_cap_w * 100.0) / 100.0
    ct_floor = math.floor(min_ct_w * 100.0) / 100.0
    assert f"`>= +{cap_l_floor:.2f} mm` cap, `>= +{ct_l_floor:.2f} mm` exact 3D crimp+tail" in rows["L4"], (cap_l_floor, ct_l_floor, rows["L4"])
    assert f">= +{cap_l_floor:.2f} mm cap, >= +{ct_l_floor:.2f} mm" in params_src, (cap_l_floor, ct_l_floor)
    m_cal_ct_l = re.search(r"overhead PTFE liners by\s+`>=\s*(\d+\.\d+)\s*mm`", cal_text)
    assert m_cal_ct_l and float(m_cal_ct_l.group(1)) == pytest.approx(ct_l_floor, abs=1e-9), (
        f"NEON-R23-I1: docs/calibration.md liner crimp+tail clearance {m_cal_ct_l and m_cal_ct_l.group(1)} != live floor {ct_l_floor:.2f}"
    )
    m_cal_cap_l = re.search(r"stepped anchor cap itself clears all liners by\s+`>=\s*(\d+\.\d+)\s*mm`", cal_text)
    assert m_cal_cap_l and float(m_cal_cap_l.group(1)) == pytest.approx(cap_l_floor, abs=1e-9), (
        f"NEON-R23-I1: docs/calibration.md liner cap clearance {m_cal_cap_l and m_cal_cap_l.group(1)} != live floor {cap_l_floor:.2f}"
    )
    assert f"`>= +{cap_floor:.2f} mm` cap at J01, `>= +{ct_floor:.2f} mm` crimp+tail" in rows["L4"], (cap_floor, ct_floor, rows["L4"])
    assert f">= +{cap_floor:.2f} mm cap at J01, >= +{ct_floor:.2f} mm crimp+tail" in params_src
    m_cal_wr = re.search(r"wrist ropes by\s+`>=\s*(\d+\.\d+)\s*mm`", cal_text)
    assert m_cal_wr and float(m_cal_wr.group(1)) == pytest.approx(ct_floor, abs=1e-9), (
        f"CARBON-R19-1: docs/calibration.md wrist-rope crimp+tail clearance {m_cal_wr and m_cal_wr.group(1)} != live floor {ct_floor:.2f}"
    )

    # 4. OPUS-R18-1 & NEON-R18-5: <= 8 mm tab screw length and spine recess/riser note in assembly.md and guide book.py
    asm8 = asm_text.split("## 8. Forearm")[1].split("## 9. Tendons")[0]
    for needle in ("≤ 8 mm under the head", "measure the bag screws", "1.22 mm recessed pocket", "0.87 mm `+Y` tab riser", "0.40 mm outward tab riser"):
        assert needle in asm8, f"docs/assembly.md §8 missing {needle!r}"
    step_mg = next(s for s in book.steps() if s.title == "MG90S into the spine")
    for needle in ("≤ 8 mm under the head", "measure the bag screws", "1.22 mm -Y recess", "0.87 mm +Y riser", "0.40 mm outward riser"):
        assert needle in step_mg.text, f"tools/guide/book.py Step 'MG90S into the spine' missing {needle!r}: {step_mg.text}"


def test_wiring_protocol_documents_dtr_session_reset():
    """OPUS-R13-2 / OPUS-R14-1: docs/wiring.md §5 must document RP2040 DTR handling, TinyUSB buffered TX
    survival on disconnect, and the host 100 ms flush / V <seq> resync rule."""
    sec5 = (DOCS / "wiring.md").read_text().split("## 5. Serial protocol", 1)[1]
    assert "DTR" in sec5 and "partial command line" in sec5 and r"\0\r\n" in sec5
    assert "TinyUSB" in sec5 and "100 ms" in sec5 and "discard" in sec5 and "V <seq>" in sec5


def test_readme_known_gaps_consistent_with_bom_loads_and_shell_length():
    """CARBON-R18-4: README.md Known Gaps must not contradict README.md, bom/bom.csv, tools/loads.py, or
    docs/decisions.md with stale pre-H1E-08/pre-E10 figures (19.2 A, $134.24, unqualified 57 mm)."""
    from decimal import Decimal

    from bom import total as BOM
    from tools import loads as L

    readme = (ROOT / "README.md").read_text()
    gaps = readme[readme.index("## Known gaps and unverified items") :]
    assert "19.2 A" not in readme
    assert "$134.24" not in readme
    assert f"behind the {L.all_stalled_a():.1f} A" in gaps
    est_sum = sum((ln.total for ln in BOM.load() if ln.note.startswith("Estimate")), Decimal("0.00"))
    assert f"(${est_sum:.2f} together)" in gaps
    assert "57 mm longer than L2's 190 mm" in gaps and "72 mm" in gaps


def test_calibration_save_trims_snippet_closes_and_reopens_port_across_usb_replug():
    """DEEP-H1FW-M5: docs/calibration.md section 4 must close hc.link and reopen SerialLink after USB
    replug before calling hc.trims() instead of reading through a dead file descriptor."""
    cal = (DOCS / "calibration.md").read_text()
    sec4 = cal[cal.index("## 4. Trim each joint") : cal.index("## 5. Check the range and the scale")]
    blocks = re.findall(r"```python\n(.*?)```", sec4, re.S)
    assert len(blocks) >= 2
    save_block = blocks[1]
    assert "hc.save_trims()" in save_block
    assert "hc.link.close()" in save_block
    assert "HandClient(SerialLink(" in save_block
    assert "print(hc.trims())" in save_block
    assert (
        save_block.index("hc.save_trims()")
        < save_block.index("hc.link.close()")
        < save_block.index("HandClient(SerialLink(")
        < save_block.index("print(hc.trims())")
    )


def test_calibration_save_trims_switches_servo_power_off_before_usb_unplug():
    """NEON-R19-2: docs/calibration.md section 4 must instruct switching servo power off before
    unplugging Pico USB, and plugging USB back in before switching servo power back on, matching
    the RP2040 Table 643 protection-diode rule in docs/wiring.md and docs/safety.md."""
    cal = (DOCS / "calibration.md").read_text()
    sec4 = cal[cal.index("## 4. Trim each joint") : cal.index("## 5. Check the range and the scale")]
    blocks = re.findall(r"```python\n(.*?)```", sec4, re.S)
    assert len(blocks) >= 2
    save_block = blocks[1]
    prose = sec4[: sec4.index(save_block)].lower()
    assert "switch servo power off before you unplug usb" in prose
    assert "plug usb back in before you switch servo power on" in prose
    sb = save_block.lower()
    for phrase in (
        "switch servo power off",
        "unplug usb",
        "plug usb back in",
        "switch servo power back on",
    ):
        assert phrase in sb, f"missing {phrase!r} in calibration.md §4 save_trims block"
    assert (
        save_block.index("hc.link.close()")
        < sb.index("switch servo power off")
        < sb.index("unplug usb")
        < sb.index("plug usb back in")
        < sb.index("switch servo power back on")
        < save_block.index("HandClient(SerialLink(")
    )


def test_wiring_documents_v_sync_tag_64_char_cap():
    """CARBON-R19-2: docs/wiring.md §5 must document the 1–64 character ASCII alphanumeric
    cap on V <seq> matching firmware/src/controller.h and app/sim.py."""
    wiring = (DOCS / "wiring.md").read_text()
    v_rows = [ln for ln in wiring.splitlines() if ln.startswith("| `V` |")]
    assert len(v_rows) == 1
    assert "1–64" in v_rows[0] and "ASCII alphanumeric" in v_rows[0], v_rows[0]
