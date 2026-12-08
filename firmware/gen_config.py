"""Generate firmware/config.h from cad/parameters.py.

Usage: uv run python firmware/gen_config.py [--check]

The joint map, joint limits, servo ratios, cross ratios, signs and speeds, PWM timing and the firmware rules
(docs/decisions.md E1-E5, E8, E9, E11, L5) live in cad/parameters.py, which the CAD, the app and the tests
also read. The firmware gets them from config.h, which this script writes, so the
firmware's limits cannot drift from everything else (decisions E4). With --check it
writes nothing and exits 1 if config.h is out of date; tests/test_firmware.py runs that.
"""

from __future__ import annotations

import argparse
import math
import numbers
import re
import struct
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cad import parameters as P  # noqa: E402

CONFIG_H = Path(__file__).with_name("config.h")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$", re.ASCII)
_JOINT_CODE_SHADOW_RE = re.compile(r"^[Jj]\d+$", re.ASCII)
_FW_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", re.ASCII)
_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$", re.ASCII)
_FLOAT32_MAX = 3.4e38  # strictly below FLT_MAX (3.40282347e+38) so C++ float literals never overflow
_FLOAT32_NORMAL_MIN = 1e-30  # strictly above FLT_MIN and RP2040 subnormal-flush threshold
_PARSE_FLOAT_LIMIT = 1.0e6  # controller.cpp parse_float() rejects |v| >= 1.0e6f
_FIXED2_LIMIT = 2.0e7  # controller.cpp Writer::fixed2() prints "nan" for |v| >= 2.0e7f
_REPLY_TX_CAPACITY = 4096  # mirrors hand1::ReplyTx::CAPACITY in firmware/src/serial_tx.hpp
_REPLY_MAX_LEN_MAX = (_REPLY_TX_CAPACITY - 3) // 2 - 2  # 2044: CAPACITY >= 2 * (REPLY_MAX_LEN + 2) + 3
_LINE_MAX_LEN_MAX = 2048  # safe for Controller::handle() stack buffer on RP2040 8 KB scratch stack (CARBON-R18-2)
_SYNC_TAG_MAX_LEN = 64  # matches hand1::SYNC_TAG_MAX_LEN in firmware/src/controller.h and app/sim.py (CARBON-R19-2)
_RP2040_WATCHDOG_MAX_MS = 0x00FFFFFF // 2000  # 8388 ms: 24-bit WATCHDOG_LOAD_BITS / (1000 * WATCHDOG_XFACTOR=2)
_PCA9685_OSC_HZ = 25_000_000  # mirrors hand1::pca::OSC_HZ in firmware/src/pca9685_regs.h
_PCA9685_PWM_HZ_MIN = 24  # PCA9685 datasheet §7.3.5 minimum frequency (PRE_SCALE <= 255)
_PCA9685_PWM_HZ_MAX = 1526  # PCA9685 datasheet §7.3.5 maximum frequency (PRE_SCALE >= 3)
_UINT32_MAX = 0xFFFFFFFF
_MAX_BAUD = 0x7FFFFFFF  # matches app/client.py:_MAX_BAUD (C signed 32-bit int max for macOS IOSSIOSPEED; NEON-R19-3, OPUS-R19-1)
_RP2040_I2C0_SDA_PINS = frozenset(range(0, 29, 4))  # RP2040 Wire (I2C0) SDA: {0, 4, 8, 12, 16, 20, 24, 28}
_RP2040_I2C0_SCL_PINS = frozenset(range(1, 30, 4))  # RP2040 Wire (I2C0) SCL: {1, 5, 9, 13, 17, 21, 25, 29}
_RP2040_ADC_PINS = frozenset(range(26, 30))  # RP2040 ADC0..ADC3: {26, 27, 28, 29}


def _f32(fv: float) -> float:
    """Pack and unpack as IEEE-754 binary32, verifying C++ float finiteness."""
    try:
        v32 = struct.unpack("<f", struct.pack("<f", fv))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError(f"float out of binary32 range: {fv!r}") from exc
    if not math.isfinite(v32):
        raise ValueError(f"float out of binary32 range: {fv!r}")
    return v32


def _fixed2_str(fv: float) -> str:
    """Exact formatting length matching firmware Writer::fixed2(float)."""
    v32 = _f32(fv)
    if not (-_FIXED2_LIMIT < v32 < _FIXED2_LIMIT):
        return "nan"
    c = int(_f32(_f32(v32 * 100.0) + (0.5 if v32 >= 0.0 else -0.5)))
    sign = "-" if c < 0 else ""
    a = abs(c)
    return f"{sign}{a // 100}.{a % 100:02d}"


def _finite_real(name: str, v: object) -> float:
    if isinstance(v, bool) or not isinstance(v, (numbers.Real, Decimal)):
        raise ValueError(f"{name} must be a finite number, got {v!r}")
    try:
        fv = float(v)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a finite number, got {v!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if abs(fv) > _FLOAT32_MAX:
        raise ValueError(f"{name} exceeds float32 range (+/-{_FLOAT32_MAX:g}), got {v!r}")
    if fv != 0.0 and abs(fv) < _FLOAT32_NORMAL_MIN:
        raise ValueError(f"{name} magnitude is below float32 normal floor ({_FLOAT32_NORMAL_MIN:g}), got {v!r}")
    _f32(fv)
    return fv


def _f(v: float) -> str:
    if isinstance(v, bool):
        raise ValueError(f"config float must not be bool: {v!r}")
    if not isinstance(v, (numbers.Real, Decimal)):
        raise ValueError(f"non-finite config float: {v!r}")
    try:
        fv = float(v)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError(f"non-finite config float: {v!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"non-finite config float: {v!r}")
    if abs(fv) > _FLOAT32_MAX or (fv != 0.0 and abs(fv) < _FLOAT32_NORMAL_MIN):
        raise ValueError(f"config float out of binary32 range: {v!r}")
    _f32(fv)
    return f"{fv!r}f"


def _strict_int(name: str, v: object) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{name} must be an integer, got {v!r}")
    return v


def _int_in_range(name: str, v: object, lo: int, hi: int) -> int:
    iv = _strict_int(name, v)
    if not (lo <= iv <= hi):
        raise ValueError(f"{name} must be in {lo}..{hi}, got {v!r}")
    return iv


def _positive_int(name: str, v: object) -> int:
    iv = _strict_int(name, v)
    if iv <= 0:
        raise ValueError(f"{name} must be positive, got {v!r}")
    return iv


def _positive_real(name: str, v: object) -> float:
    fv = _finite_real(name, v)
    if not (fv >= _FLOAT32_NORMAL_MIN):
        raise ValueError(f"{name} must be finite and positive (>= {_FLOAT32_NORMAL_MIN:g}), got {v!r}")
    return fv


def _validate_ident(kind: str, val: object) -> str:
    if not isinstance(val, str) or not _IDENT_RE.fullmatch(val):
        raise ValueError(f"invalid joint {kind}: {val!r}")
    if kind == "name" and _JOINT_CODE_SHADOW_RE.fullmatch(val):
        raise ValueError(f"invalid joint name {val!r}: collides with 1-based J<n> code syntax")
    return val


def _validate() -> None:
    if not isinstance(P.FIRMWARE_NAME, str) or not _FW_NAME_RE.fullmatch(P.FIRMWARE_NAME):
        raise ValueError(f"invalid FIRMWARE_NAME: {P.FIRMWARE_NAME!r}")
    if not isinstance(P.FIRMWARE_VERSION, str) or not _SEMVER_RE.fullmatch(P.FIRMWARE_VERSION):
        raise ValueError(f"invalid FIRMWARE_VERSION: {P.FIRMWARE_VERSION!r}")

    if not isinstance(P.PCA9685_ADDRESSES, (tuple, list)) or len(P.PCA9685_ADDRESSES) != 2:
        raise ValueError(f"PCA9685_ADDRESSES must contain exactly 2 I2C addresses, got {P.PCA9685_ADDRESSES!r}")
    addrs: list[int] = []
    for idx, raw_addr in enumerate(P.PCA9685_ADDRESSES):
        addr = _strict_int(f"PCA9685_ADDRESSES[{idx}]", raw_addr)
        if not (0x08 <= addr <= 0x77):
            raise ValueError(f"PCA9685_ADDRESSES[{idx}] must be a 7-bit I2C address in 0x08..0x77, got {addr:#x}")
        addrs.append(addr)
    if len(set(addrs)) != len(addrs):
        raise ValueError(f"duplicate PCA9685_ADDRESSES: {[hex(a) for a in addrs]}")

    pins = {
        "I2C_SDA_PIN": _strict_int("I2C_SDA_PIN", P.I2C_SDA_PIN),
        "I2C_SCL_PIN": _strict_int("I2C_SCL_PIN", P.I2C_SCL_PIN),
        "PCA_OE_PIN": _strict_int("PCA_OE_PIN", P.PCA_OE_PIN),
        "RAIL_SENSE_PIN": _strict_int("RAIL_SENSE_PIN", P.RAIL_SENSE_PIN),
    }
    for pin_name, pin_val in pins.items():
        if not (0 <= pin_val <= 29):
            raise ValueError(f"{pin_name} must be an RP2040 GPIO in 0..29, got {pin_val}")
    if pins["I2C_SDA_PIN"] not in _RP2040_I2C0_SDA_PINS:
        raise ValueError(
            f"I2C_SDA_PIN must be an RP2040 I2C0 SDA GPIO in {sorted(_RP2040_I2C0_SDA_PINS)}, got {pins['I2C_SDA_PIN']}"
        )
    if pins["I2C_SCL_PIN"] not in _RP2040_I2C0_SCL_PINS:
        raise ValueError(
            f"I2C_SCL_PIN must be an RP2040 I2C0 SCL GPIO in {sorted(_RP2040_I2C0_SCL_PINS)}, got {pins['I2C_SCL_PIN']}"
        )
    if pins["RAIL_SENSE_PIN"] not in _RP2040_ADC_PINS:
        raise ValueError(f"RAIL_SENSE_PIN must be an RP2040 ADC GPIO in 26..29, got {pins['RAIL_SENSE_PIN']}")
    if len(set(pins.values())) != len(pins):
        raise ValueError(f"duplicate GPIO pin assignments: {pins}")

    _int_in_range("I2C_HZ", P.I2C_HZ, 10_000, 1_000_000)
    _int_in_range("SERIAL_BAUD", P.SERIAL_BAUD, 1, _MAX_BAUD)

    pwm_hz = _int_in_range("PWM_FREQUENCY_HZ", P.PWM_FREQUENCY_HZ, _PCA9685_PWM_HZ_MIN, _PCA9685_PWM_HZ_MAX)
    prescale_p = (_PCA9685_OSC_HZ + 2048 * pwm_hz) // (4096 * pwm_hz)
    prescale = max(4, min(256, prescale_p)) - 1
    prescale_div = prescale + 1
    quantized_period_us = (4096 * prescale_div) / (_PCA9685_OSC_HZ / 1_000_000.0)
    pulse_min_us = _positive_int("SERVO_PULSE_MIN_US", P.SERVO_PULSE_MIN_US)
    pulse_max_us = _positive_int("SERVO_PULSE_MAX_US", P.SERVO_PULSE_MAX_US)
    min_pulse_ticks = (pulse_min_us * (_PCA9685_OSC_HZ // 1_000_000) + prescale_div // 2) // prescale_div
    max_pulse_ticks = (pulse_max_us * (_PCA9685_OSC_HZ // 1_000_000) + prescale_div // 2) // prescale_div
    if not (
        pulse_min_us < pulse_max_us <= 65535
        and pulse_max_us < quantized_period_us
        and 1 <= min_pulse_ticks < max_pulse_ticks < 4095
    ):
        raise ValueError(
            f"SERVO_PULSE_MIN_US ({pulse_min_us}) and SERVO_PULSE_MAX_US ({pulse_max_us}) "
            f"must satisfy 0 < min < max < quantized PCA9685 period ({quantized_period_us:.2f} us) "
            f"with 1 <= ticks_for(min, prescale={prescale}) < ticks_for(max, prescale={prescale}) < 4095 "
            f"(got {min_pulse_ticks}..{max_pulse_ticks})"
        )
    servo_range_deg = _positive_real("SERVO_RANGE_DEG", P.SERVO_RANGE_DEG)

    _int_in_range("COMMAND_TIMEOUT_MS", P.COMMAND_TIMEOUT_MS, 1, _UINT32_MAX)
    _int_in_range("WATCHDOG_MS", P.WATCHDOG_MS, 1, _RP2040_WATCHDOG_MAX_MS)
    _positive_real("SLEW_DEG_PER_S", P.SLEW_DEG_PER_S)
    _positive_real("TRIM_SLEW_DEG_PER_S", P.TRIM_SLEW_DEG_PER_S)
    _int_in_range("CONTROL_PERIOD_MS", P.CONTROL_PERIOD_MS, 1, _UINT32_MAX)
    trim_limit = _finite_real("CAL_TRIM_LIMIT_DEG", P.CAL_TRIM_LIMIT_DEG)
    if trim_limit < 0.0 or not (abs(_f32(trim_limit)) < _PARSE_FLOAT_LIMIT):
        raise ValueError(f"CAL_TRIM_LIMIT_DEG must be in [0, {_PARSE_FLOAT_LIMIT:g}), got {P.CAL_TRIM_LIMIT_DEG!r}")
    line_max_len = _int_in_range("LINE_MAX_LEN", P.LINE_MAX_LEN, 1, _LINE_MAX_LEN_MAX)
    reply_max_len = _int_in_range("REPLY_MAX_LEN", P.REPLY_MAX_LEN, 1, _REPLY_MAX_LEN_MAX)
    _positive_real("RAIL_DIVIDER", P.RAIL_DIVIDER)
    rail_min_v = _positive_real("RAIL_MIN_V", P.RAIL_MIN_V)
    if not (abs(_f32(rail_min_v)) < _FIXED2_LIMIT):
        raise ValueError(f"RAIL_MIN_V must be < {_FIXED2_LIMIT:g} for Writer::fixed2, got {P.RAIL_MIN_V!r}")
    _int_in_range("RAIL_LOW_PERIODS", P.RAIL_LOW_PERIODS, 1, 255)
    _positive_real("PIP_DIP_RATIO", P.PIP_DIP_RATIO)
    _positive_real("THUMB_IP_RATIO", P.THUMB_IP_RATIO)

    if not isinstance(P.JOINTS, (list, tuple)) or not (1 <= len(P.JOINTS) <= 127):
        got = len(P.JOINTS) if isinstance(P.JOINTS, (list, tuple)) else type(P.JOINTS).__name__
        raise ValueError(f"JOINTS must be a non-empty sequence of at most 127 joints, got {got}")

    for attr in ("name", "code"):
        seen: set[str] = set()
        dups: set[str] = set()
        for j in P.JOINTS:
            val = _validate_ident(attr, getattr(j, attr))
            if val in seen:
                dups.add(val)
            seen.add(val)
        if dups:
            raise ValueError(f"duplicate joint {attr}s: {sorted(dups)}")
    for idx, j in enumerate(P.JOINTS):
        expected_code = f"J{idx + 1:02d}"
        if j.code != expected_code:
            raise ValueError(
                f"joint {idx} ({j.name!r}): code {j.code!r} must be {expected_code!r} "
                f"(firmware parse_joint resolves J<n> by 1-based position)"
            )
    outputs: dict[tuple[int, int], str] = {}
    by_name = {j.name: j for j in P.JOINTS}
    for j in P.JOINTS:
        if not isinstance(j.servo, str) or j.servo not in P.SERVO_PULSE_TURN or j.servo not in P.SERVO_SPEED_DEG_PER_S:
            raise ValueError(f"{j.code}: unknown servo model {j.servo!r}")
        _positive_real(f"{j.code}: servo {j.servo!r} speed", P.SERVO_SPEED_DEG_PER_S[j.servo])
        board = _strict_int(f"{j.code}: board", j.board)
        channel = _strict_int(f"{j.code}: channel", j.channel)
        turn = _strict_int(f"{j.code}: turn", j.turn)
        if turn not in (1, -1):
            raise ValueError(f"{j.code}: turn {turn} must be +1 or -1")
        pulse_turn = _strict_int(f"{j.code}: SERVO_PULSE_TURN[{j.servo!r}]", P.SERVO_PULSE_TURN[j.servo])
        if pulse_turn not in (1, -1):
            raise ValueError(f"{j.code}: SERVO_PULSE_TURN[{j.servo!r}] {pulse_turn} must be +1 or -1")
        sign = _strict_int(f"{j.code}: sign", j.sign)
        if sign not in (1, -1):
            raise ValueError(f"{j.code}: sign {sign} must be +1 or -1")
        if sign != turn * pulse_turn:
            raise ValueError(
                f"{j.code}: sign {sign} disagrees with turn * SERVO_PULSE_TURN[{j.servo!r}] ({turn * pulse_turn})"
            )
        lo = _finite_real(f"{j.code}: lo", j.lo)
        hi = _finite_real(f"{j.code}: hi", j.hi)
        home = _finite_real(f"{j.code}: home", j.home)
        for bound_name, bound_val in (("lo", lo), ("hi", hi), ("home", home)):
            if not (abs(_f32(bound_val)) < _PARSE_FLOAT_LIMIT):
                raise ValueError(
                    f"{j.code}: {bound_name} {bound_val!r} outside firmware parse_float range "
                    f"(-{_PARSE_FLOAT_LIMIT:g}, {_PARSE_FLOAT_LIMIT:g})"
                )
        ratio = _positive_real(f"{j.code}: ratio", j.ratio)
        cross = _finite_real(f"{j.code}: cross", j.cross)
        if j.cross_from:
            if j.cross_from == j.name:
                raise ValueError(f"{j.code}: its cross term names itself")
            if not isinstance(j.cross_from, str) or j.cross_from not in by_name:
                raise ValueError(f"{j.code}: cross_from names unknown joint {j.cross_from!r}")
            if not cross:
                raise ValueError(f"{j.code}: cross_from {j.cross_from!r} requires a non-zero cross ratio")
            f = by_name[j.cross_from]
            f_lo = _finite_real(f"{j.code}: cross_from joint {f.code} lo", f.lo)
            f_hi = _finite_real(f"{j.code}: cross_from joint {f.code} hi", f.hi)
            if not (f_lo <= f_hi):
                raise ValueError(f"{j.code}: cross_from joint {f.code} has lo > hi")
        else:
            f = None
            f_lo = f_hi = 0.0
        if cross and f is None:
            raise ValueError(f"{j.code}: cross ratio {cross} names no joint")
        if (board, channel) in outputs:  # two servos on one output would both follow one joint
            raise ValueError(f"{j.code}: board {board} channel {channel} is already {outputs[(board, channel)]}'s")
        outputs[(board, channel)] = j.code
        if not 0 <= board < len(addrs) or not 0 <= channel < 16:
            raise ValueError(f"{j.code}: board {board} channel {channel} out of range")
        if not lo <= home <= hi:
            raise ValueError(f"{j.code}: home {home} outside [{lo}, {hi}]")
        if abs(lo + hi) > _FLOAT32_MAX or abs(hi - lo) > _FLOAT32_MAX:
            raise ValueError(f"{j.code}: joint range [{lo}, {hi}] overflows float32")
        span = ratio * (hi - lo) + (abs(cross) * (f_hi - f_lo) if f is not None else 0.0)  # the servo's travel over the joint box
        if not (math.isfinite(span) and span <= servo_range_deg):
            raise ValueError(f"{j.code}: servo span {span} deg exceeds {servo_range_deg}")

    # Structural buffer lower bounds matching firmware/src/controller.cpp (CARBON-R17-4, CARBON-R19-2).
    max_name_len = max(len(j.name) for j in P.JOINTS)
    joint_val_widths = [max(len(_fixed2_str(j.lo)), len(_fixed2_str(j.hi))) for j in P.JOINTS]
    p_limits_len = 1 + sum(1 + w for w in joint_val_widths)
    v_line_len = 2 + _SYNC_TAG_MAX_LEN  # "V " + max 64-char ASCII alphanumeric sync tag
    min_line_len = max(2 + 12 * len(P.JOINTS), 2 + max_name_len + 12, p_limits_len, v_line_len)
    if line_max_len < min_line_len:
        raise ValueError(
            f"LINE_MAX_LEN ({line_max_len}) is too small for {len(P.JOINTS)} joints (needs >= {min_line_len})"
        )
    l_reply_len = 1 + sum(
        (1 if idx else 0) + len(f" {j.code} {j.name} {_fixed2_str(j.lo)} {_fixed2_str(j.hi)} {_fixed2_str(j.home)}")
        for idx, j in enumerate(P.JOINTS)
    )
    q_vals_len = sum(1 + w for w in joint_val_widths)
    q_reply_len = len("Q 0 timeout 4294967295") + q_vals_len + len(" |") + q_vals_len
    c_reply_len = 1 + len(P.JOINTS) * (1 + len(_fixed2_str(-trim_limit)))
    v_reply_len = len(f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION}") + 1 + _SYNC_TAG_MAX_LEN
    s_reply_len = max(
        len(f"OK S {j.code} ") + w + len(" clamped") for j, w in zip(P.JOINTS, joint_val_widths)
    )
    ok_c_reply_len = max(len(f"OK C {j.code} {_fixed2_str(-trim_limit)}") for j in P.JOINTS)
    err_reply_len = max(
        len("ERR send P first: after a stop E needs a new pose"),
        len(f"ERR no servo power: rail -19999998.00 V, needs {_fixed2_str(rail_min_v)} V"),
        len(f"ERR trim outside +/-{_fixed2_str(trim_limit)}"),
        len("ERR unknown command or wrong arguments"),
    )
    min_reply_len = max(
        l_reply_len, q_reply_len, c_reply_len, v_reply_len, s_reply_len, ok_c_reply_len, err_reply_len
    ) + 1
    if reply_max_len < min_reply_len:
        raise ValueError(
            f"REPLY_MAX_LEN ({reply_max_len}) is too small for firmware replies (needs >= {min_reply_len})"
        )


def render() -> str:
    _validate()
    addrs = ", ".join(f"0x{a:02X}" for a in P.PCA9685_ADDRESSES)
    out = [
        "// Generated by firmware/gen_config.py from cad/parameters.py. Do not edit by hand:",
        "// change cad/parameters.py, then run `uv run python firmware/gen_config.py`.",
        "#pragma once",
        "",
        "#include <stdint.h>",
        "",
        f'#define HAND1_NAME "{P.FIRMWARE_NAME}"',
        f'#define HAND1_VERSION "{P.FIRMWARE_VERSION}"',
        f"#define NUM_JOINTS {len(P.JOINTS)}",
        f"#define NUM_BOARDS {len(P.PCA9685_ADDRESSES)}",
        "",
        "// Pins and buses (decisions E1, E2)",
        f"#define I2C_SDA_PIN {P.I2C_SDA_PIN}",
        f"#define I2C_SCL_PIN {P.I2C_SCL_PIN}",
        f"#define I2C_HZ {P.I2C_HZ}",
        f"#define OE_PIN {P.PCA_OE_PIN}",
        f"#define SERIAL_BAUD {P.SERIAL_BAUD}",
        "",
        "// Servo pulse mapping",
        f"#define PWM_FREQUENCY_HZ {P.PWM_FREQUENCY_HZ}",
        f"#define SERVO_PULSE_MIN_US {P.SERVO_PULSE_MIN_US}",
        f"#define SERVO_PULSE_MAX_US {P.SERVO_PULSE_MAX_US}",
        f"#define SERVO_RANGE_DEG {_f(P.SERVO_RANGE_DEG)}",
        "",
        "// Safety and motion rules (decisions E3, E5)",
        f"#define COMMAND_TIMEOUT_MS {P.COMMAND_TIMEOUT_MS}",
        f"#define WATCHDOG_MS {P.WATCHDOG_MS}",
        f"#define SLEW_DEG_PER_S {_f(P.SLEW_DEG_PER_S)}",
        f"#define TRIM_SLEW_DEG_PER_S {_f(P.TRIM_SLEW_DEG_PER_S)}",
        f"#define CONTROL_PERIOD_MS {P.CONTROL_PERIOD_MS}",
        f"#define CAL_TRIM_LIMIT_DEG {_f(P.CAL_TRIM_LIMIT_DEG)}",
        f"#define LINE_MAX_LEN {P.LINE_MAX_LEN}",
        f"#define REPLY_MAX_LEN {P.REPLY_MAX_LEN}",
        "",
        "// Servo rail sense (decisions E11)",
        f"#define RAIL_SENSE_PIN {P.RAIL_SENSE_PIN}",
        f"#define RAIL_DIVIDER {_f(P.RAIL_DIVIDER)}",
        f"#define RAIL_MIN_V {_f(P.RAIL_MIN_V)}",
        f"#define RAIL_LOW_PERIODS {P.RAIL_LOW_PERIODS}",
        "",
        "// Coupled joints (decisions M5, M12)",
        f"#define PIP_DIP_RATIO {_f(P.PIP_DIP_RATIO)}",
        f"#define THUMB_IP_RATIO {_f(P.THUMB_IP_RATIO)}",
        "",
        f"static const uint8_t PCA_ADDRESS[NUM_BOARDS] = {{{addrs}}};",
        "",
        "struct JointConfig {",
        "  const char *code;",
        "  const char *name;",
        "  float lo, hi, home;  // joint-space limits and home, degrees (spec section 4.2)",
        "  float ratio;  // servo degrees per joint degree, always positive",
        "  int8_t sign;  // +1: a rising joint angle lengthens the pulse, -1: shortens it (decisions E9)",
        "  float speed;  // the servo model's no-load speed at the bus voltage, servo degrees per second (decisions E8)",
        "  uint8_t board, channel;  // PCA9685 index and output (decisions E1)",
        "  uint8_t coupled;  // 1: PIP drives DIP, 2: thumb MCP drives IP, 0: none",
        "  float cross;  // servo degrees per degree of joint cross_from, signed (decisions L5)",
        "  int8_t cross_from;  // the joint whose angle adds cross x (angle - its mid-range) to this servo, -1 for none",
        "};",
        "",
        "static const JointConfig JOINTS[NUM_JOINTS] = {",
    ]
    index_by_name = {j.name: idx for idx, j in enumerate(P.JOINTS)}
    for j in P.JOINTS:
        coupled = 1 if j.name.endswith("_pip_flex") else 2 if j.name == "thumb_mcp_flex" else 0
        cross_from = index_by_name[j.cross_from] if j.cross_from else -1
        out.append(
            f'    {{"{j.code}", "{j.name}", {_f(j.lo)}, {_f(j.hi)}, {_f(j.home)}, {_f(j.ratio)}, {j.sign:+d}, '
            f"{_f(P.SERVO_SPEED_DEG_PER_S[j.servo])}, {j.board}, {j.channel}, {coupled}, {_f(j.cross)}, {cross_from}}},"
        )
    out += ["};", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if config.h is out of date")
    args = ap.parse_args(argv)
    text = render()
    if args.check:
        current = CONFIG_H.read_text() if CONFIG_H.exists() else ""
        if current != text:
            print(f"{CONFIG_H} is out of date: run uv run python firmware/gen_config.py")
            return 1
        print(f"{CONFIG_H} is up to date")
        return 0
    CONFIG_H.write_text(text)
    print(f"wrote {CONFIG_H}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
