"""Acceptance check 7.4 (docs/spec.md, decisions D4): the firmware compiles, and the
safety rules E1-E5 hold.

The device build uses arduino-cli with the rp2040:rp2040 core for the Raspberry Pi Pico
and must produce a .uf2. The protocol, joint limits, slew limit, command timeout and
calibration bounds live in hardware-free C++ (firmware/src/controller.cpp,
kinematics.cpp), which is compiled and run here with the host C++ compiler. A check whose
tool is missing is skipped with the reason, never passed.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cad import parameters as P

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware"
FQBN = "rp2040:rp2040:rpipico"


def test_config_h_is_generated_from_parameters():
    r = subprocess.run(
        [sys.executable, str(FW / "gen_config.py"), "--check"], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_config_h_joint_table_matches_parameters():
    """Decisions E4: the firmware's limits are the same as the CAD's and the app's."""
    text = (FW / "config.h").read_text()
    rows = re.findall(
        r'\{"(J\d\d)", "(\w+)", (-?[\d.]+)f, (-?[\d.]+)f, (-?[\d.]+)f, ([\d.]+)f, (\d), (\d+), (\d)\}', text
    )
    assert len(rows) == len(P.JOINTS) == 18
    for row, j in zip(rows, P.JOINTS):
        code, name, lo, hi, home, ratio, board, ch, _ = row
        assert (code, name) == (j.code, j.name)
        assert (float(lo), float(hi), float(home), float(ratio)) == (j.lo, j.hi, j.home, j.ratio)
        assert (int(board), int(ch)) == (j.board, j.channel)
    assert f"#define COMMAND_TIMEOUT_MS {P.COMMAND_TIMEOUT_MS}" in text
    assert '#define HAND1_NAME "hand1"' in text


def test_firmware_core_host_unit_tests(tmp_path: Path):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no host C++ compiler")
    exe = tmp_path / "firmware_host_test"
    build = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(FW),
            str(FW / "src" / "controller.cpp"),
            str(FW / "src" / "kinematics.cpp"),
            str(ROOT / "tests" / "firmware_host_test.cpp"),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout
    assert " 0 failures" in run.stdout


def test_firmware_compiles_for_pico(tmp_path: Path):
    cli = shutil.which("arduino-cli")
    if not cli:
        pytest.skip("arduino-cli not installed (see README: Firmware)")
    cores = subprocess.run([cli, "core", "list"], capture_output=True, text=True, timeout=120).stdout
    if "rp2040:rp2040" not in cores:
        pytest.skip("arduino-cli rp2040:rp2040 core not installed (see README: Firmware)")
    out = tmp_path / "out"
    r = subprocess.run(
        [cli, "compile", "-b", FQBN, "--warnings", "all", "--output-dir", str(out), str(FW)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    ours = [ln for ln in (r.stdout + r.stderr).splitlines() if "warning" in ln and str(FW) in ln]
    assert not ours, "\n".join(ours)
    uf2 = out / "firmware.ino.uf2"
    assert uf2.exists() and uf2.stat().st_size > 10_000
