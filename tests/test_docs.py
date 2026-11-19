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
