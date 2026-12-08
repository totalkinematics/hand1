"""Simulated hand1: the firmware's command protocol and safety rules in Python.

It mirrors firmware/src/controller.cpp and firmware/src/kinematics.cpp (docs/decisions.md
E2-E5, E8, E9, E11, L5). It has the same commands and replies, joint clamping, each joint's sign
and the PIP's cross term where its angle becomes a pulse, the 360 deg/s slew limit, the 300 ms command timeout that
turns every output off, the servo rail sense, the check that both PCA9685 boards answer and are still set up, and
calibration trims. The rail is present and both boards answer unless a test says otherwise. tests/test_app.py replays one command script
through this class and through the compiled firmware core and compares the replies and the
pulses, so the simulation cannot drift from the firmware.
Times are integer milliseconds supplied by the caller, so runs are deterministic.
"""

from __future__ import annotations

import math
import re
import struct

from cad import parameters as P

_FLOAT = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_INT = re.compile(r"[+-]?\d+", re.ASCII)
_SEP = re.compile(r"[ \t\r\n,]+", re.ASCII)
_ALNUM = re.compile(r"[A-Za-z0-9]+", re.ASCII)
SYNC_TAG_MAX_LEN = 64  # matches hand1::SYNC_TAG_MAX_LEN in firmware/src/controller.h (CARBON-R19-2)


def _ascii_upper(s: str) -> str:
    """Mirror C toupper((unsigned char)c) in the C locale: uppercase ASCII a-z only."""
    return s.upper() if s.isascii() else s


def _f32(v: float) -> float:
    """Round a float to IEEE-754 binary32 (float32), saturating finite overflow to +-inf like C float."""
    try:
        return struct.unpack("<f", struct.pack("<f", v))[0]
    except OverflowError:
        return math.copysign(math.inf, v)


def _u32(v: int) -> int:
    """Wrap an integer to unsigned 32-bit milliseconds matching RP2040 uint32_t millis() (CARBON-R9-2)."""
    return int(v) & 0xFFFFFFFF


# --- kinematics.cpp ------------------------------------------------------------------
def clamp_joint(j: int, deg: float) -> float:
    c = P.JOINTS[j]
    lo, hi, home = _f32(c.lo), _f32(c.hi), _f32(c.home)
    if math.isnan(deg):
        return home
    deg = _f32(deg)
    if deg < lo:
        return lo
    if deg > hi:
        return hi
    return deg


def _mid(j: int) -> float:
    c = P.JOINTS[j]
    return _f32(0.5 * _f32(_f32(c.lo) + _f32(c.hi)))


def _cross_from(joints, j: int) -> int:
    name = joints[j].cross_from
    if not name:
        return -1
    for idx, other in enumerate(joints):
        if other.name == name:
            return idx
    raise KeyError(f"{joints[j].code}: cross term names no joint {name!r}")


def servo_deg(j: int, q, trim: float) -> float:
    joints = P.JOINTS
    c = joints[j]
    ratio = _f32(c.ratio)
    cross = _f32(c.cross)
    sign = _f32(float(c.sign))
    servo_range = _f32(P.SERVO_RANGE_DEG)
    half_range = _f32(0.5 * servo_range)
    k = _cross_from(joints, j)
    d = _f32(ratio * _f32(clamp_joint(j, q[j]) - _mid(j)))
    if k >= 0:
        d = _f32(d + _f32(cross * _f32(clamp_joint(k, q[k]) - _mid(k))))
    s = _f32(half_range + _f32(sign * _f32(d + _f32(trim))))
    if not s > 0.0:
        return 0.0
    return servo_range if s > servo_range else s


def pulse_us(s: float) -> int:
    servo_range = _f32(P.SERVO_RANGE_DEG)
    pulse_min = _f32(P.SERVO_PULSE_MIN_US)
    pulse_span = _f32(P.SERVO_PULSE_MAX_US - P.SERVO_PULSE_MIN_US)
    s = _f32(s)
    if not s > 0.0:
        s = 0.0
    elif s > servo_range:
        s = servo_range
    us = _f32(pulse_min + _f32(pulse_span * _f32(s / servo_range)))
    return int(_f32(us + 0.5))


def approach(a: float, b: float, step: float) -> float:
    a, b, step = _f32(a), _f32(b), _f32(step)
    d = _f32(b - a)
    if d > step:
        return _f32(a + step)
    if d < -step:
        return _f32(a - step)
    return b


# --- controller.cpp helpers ----------------------------------------------------------
def fixed2(v: float) -> str:
    if not math.isfinite(v) or abs(v) >= 2.1e7:  # guard float32 pack overflow before range check
        return "nan"
    v = _f32(v)
    if not -2.0e7 < v < 2.0e7:  # NaN, inf or too large, as the firmware prints them
        return "nan"
    c = int(_f32(_f32(v * 100.0) + (0.5 if v >= 0.0 else -0.5)))
    return f"{'-' if c < 0 else ''}{abs(c) // 100}.{abs(c) % 100:02d}"


def parse_float(s: str) -> float | None:
    if not _FLOAT.fullmatch(s):
        return None
    v = float(s)
    if not math.isfinite(v) or not -1.0e7 < v < 1.0e7:
        return None
    # Match controller.cpp parse_float(): double -> flush tiny (< 1e-30) to 0 -> float32 (OPUS-R5-1).
    if abs(v) < 1.0e-30:
        v = 0.0
    v = _f32(v)
    return v if -1.0e6 < v < 1.0e6 else None


def parse_joint(s: str) -> int:
    """J01..J18, 1..18 or the joint name. Returns the index, or -1."""
    joints = P.JOINTS
    p = s[1:] if s[:1] in ("J", "j") else s
    if p and _INT.fullmatch(p):
        try:
            n = int(p)
        except ValueError:
            return -1
        return n - 1 if 1 <= n <= len(joints) else -1
    for j, c in enumerate(joints):
        if s == c.name:
            return j
    return -1


def trims_ok(trims) -> bool:
    lim = _f32(P.CAL_TRIM_LIMIT_DEG)
    return len(trims) == len(P.JOINTS) and all(-lim <= t <= lim for t in trims)


class SimulatedHand:
    """In-process stand-in for the Pico, both PCA9685 boards and the 18 servos."""

    def __init__(self) -> None:
        joints = P.JOINTS
        n = len(joints)
        self.trims = [0.0] * n
        self.trim_now = [0.0] * n  # the trims the pulses use: while on they slew to self.trims (review 2026-12-02, M16)
        self.saved_trims: list[float] | None = None
        self.goal = [_f32(c.home) for c in joints]
        self.target = list(self.goal)
        self.estimate = list(self.goal)
        self.enabled = False
        self.reason = "boot"
        self.oe = False  # PCA9685 output enable, True when outputs are live
        self.pulses: dict[tuple[int, int], int] = {}  # (board, channel) -> pulse in us
        self.last_cmd = 0
        self.last_tick = 0
        self.rail_v = P.SERVO_BUS_V  # the servo rail the Pico reads on GP26, volts
        self.boards_answer = [True] * len(P.PCA9685_ADDRESSES)  # False: that board does not answer on I2C
        self.boards_reset = [False] * len(P.PCA9685_ADDRESSES)  # True: it answers but lost its setup (its supply dipped)
        self.low_rail = 0
        self.need_pose = False  # a stop since the last P: E waits for a new pose

    def begin(self, now_ms: int, trims=None) -> None:
        joints = P.JOINTS
        n = len(joints)
        self.trims = [_f32(float(t)) for t in trims] if trims is not None and trims_ok(trims) else [0.0] * n
        self.trim_now = list(self.trims)
        self.goal = [_f32(c.home) for c in joints]
        self.target = list(self.goal)
        self.estimate = list(self.goal)
        now = _u32(now_ms)
        self.last_cmd = self.last_tick = now
        self.enabled = True
        self._stop("boot")
        self.need_pose = False  # the goals are home

    def _stop(self, reason: str) -> None:
        self.enabled = False
        self.reason = reason  # the goals stay, but the next E waits for a new P (review 2026-12-02, C17)
        self.need_pose = True
        self.oe = False
        self.pulses.clear()

    def _write_all(self, q=None, trims=None) -> int | None:
        """Write every channel in joint order. Returns None, or the board of the first write that was not taken."""
        if q is None:
            q = self.target
        if trims is None:
            trims = self.trim_now
        for j, c in enumerate(P.JOINTS):
            if not self.boards_answer[c.board]:
                return c.board
            self.pulses[(c.board, c.channel)] = pulse_us(servo_deg(j, q, trims[j]))
        return None

    def _board_setup(self, b: int) -> bool:
        if self.boards_answer[b]:
            self.boards_reset[b] = False
        return self.boards_answer[b]

    def _board_check(self, b: int) -> bool:
        return self.boards_answer[b] and not self.boards_reset[b]

    def tick(self, now_ms: int) -> None:
        now = _u32(now_ms)
        dt_ms = min(_u32(now - self.last_tick), 100)
        self.last_tick = now
        if not self.enabled:
            return
        if _u32(now - self.last_cmd) > P.COMMAND_TIMEOUT_MS:
            self._stop("timeout")
            return
        if not _f32(self.rail_v) >= _f32(P.RAIL_MIN_V):
            self.low_rail += 1
            if self.low_rail >= P.RAIL_LOW_PERIODS:
                self._stop("rail")
                return
        else:
            self.low_rail = 0
        dt = _f32(_f32(float(dt_ms)) / 1000.0)
        trim_step = _f32(_f32(P.TRIM_SLEW_DEG_PER_S) * dt)
        slew_step = _f32(_f32(P.SLEW_DEG_PER_S) * dt)
        for j, c in enumerate(P.JOINTS):
            ratio = _f32(c.ratio)
            speed = _f32(P.SERVO_SPEED_DEG_PER_S[c.servo])
            if self.target[j] == self.goal[j]:  # a trim slews only once the pose has arrived (hand1-code-4 F1)
                self.trim_now[j] = approach(self.trim_now[j], self.trims[j], trim_step)
            self.target[j] = approach(self.target[j], self.goal[j], slew_step)
            est_step = _f32(_f32(speed * dt) / ratio)  # joint space: no sign (E9)
            self.estimate[j] = approach(self.estimate[j], self.target[j], est_step)
        dead = self._write_all()
        if dead is None:
            dead = next((b for b in range(len(self.boards_answer)) if not self._board_check(b)), None)
        if dead is not None:
            self._stop("board")

    def handle(self, line: str, now_ms: int) -> tuple[bool, str | None]:
        """Handle one command line. Returns (accepted, reply without newline), or (False, None)
        for an empty line (0 bytes before the line end), matching firmware.ino LineReader::NONE."""
        if not line:
            return False, None
        # LineReader rejects overlong/NUL-tainted frames before Controller::handle(), so timeout checks
        # only run once a framed line reaches Controller::handle() (CARBON-R5-2).
        if len(line.replace("\x00", "").encode()) > P.LINE_MAX_LEN:
            return False, "ERR line too long"
        if "\x00" in line:
            return False, "ERR bad byte in line"
        now = _u32(now_ms)
        if self.enabled and _u32(now - self.last_cmd) > P.COMMAND_TIMEOUT_MS:
            self._stop("timeout")
        tok = [t for t in _SEP.split(line) if t]
        if len(tok) > len(P.JOINTS) + 2:
            return False, "ERR too many fields"
        if not tok:
            return False, "ERR empty command"
        if len(tok[0]) != 1 or not tok[0].isascii():
            return False, "ERR unknown command"
        cmd = _ascii_upper(tok[0])
        ok, reply = self._dispatch(cmd, tok, _u32(now - self.last_cmd), now)
        if ok and cmd in "HSPE":  # only a command that drives the hand keeps it on (review 2026-12-02, M16)
            self.last_cmd = now
        return ok, reply

    def _dispatch(self, cmd: str, tok: list[str], since: int, now_ms: int) -> tuple[bool, str]:
        nt = len(tok)
        if cmd == "H" and nt == 1:
            return True, "OK H"
        if cmd == "V" and (nt == 1 or (nt == 2 and len(tok[1]) <= SYNC_TAG_MAX_LEN and _ALNUM.fullmatch(tok[1]))):
            return True, f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION}" + (f" {tok[1]}" if nt == 2 else "")
        if cmd == "E" and nt == 1:
            ready = self._board_check if self.enabled else self._board_setup
            dead = next((b for b in range(len(self.boards_answer)) if not ready(b)), None)
            rail_ok = _f32(self.rail_v) >= _f32(P.RAIL_MIN_V)
            if dead is None and rail_ok and not self.enabled and not self.need_pose:
                dead = self._write_all(self.goal, self.trims)  # every channel written before OE goes low
                if dead is not None:
                    self.pulses.clear()
                else:
                    self.target = list(self.goal)  # commit only after every channel succeeded (hand1-firmware-app-8)
                    self.trim_now = list(self.trims)
            if dead is not None:
                if self.enabled:
                    self._stop("board")
                return False, f"ERR board {chr(ord('A') + dead)} not answering"
            if not rail_ok:
                if self.enabled:
                    self._stop("rail")
                return False, f"ERR no servo power: rail {fixed2(self.rail_v)} V, needs {fixed2(P.RAIL_MIN_V)} V"
            if not self.enabled and self.need_pose:
                return False, "ERR send P first: after a stop E needs a new pose"
            self.enabled, self.low_rail, self.reason, self.last_cmd, self.oe = True, 0, "none", now_ms, True
            return True, "OK E"
        if cmd == "X" and nt == 1:
            self._stop("host")
            return True, "OK X"
        if cmd == "S" and nt == 3:
            j, v = parse_joint(tok[1]), parse_float(tok[2])
            if j < 0:
                return False, "ERR unknown joint"
            if v is None:
                return False, "ERR bad angle"
            c = clamp_joint(j, v)
            self.goal[j] = c
            return True, f"OK S {P.JOINTS[j].code} {fixed2(c)}{' clamped' if c != v else ''}"
        if cmd == "P" and nt == len(P.JOINTS) + 1:
            joints = P.JOINTS
            vals = [parse_float(t) for t in tok[1:]]
            for j, v in enumerate(vals):
                if v is None:
                    return False, f"ERR bad angle for {joints[j].code}"
            clamped = 0
            for j, v in enumerate(vals):
                c = clamp_joint(j, v)
                clamped += c != v
                self.goal[j] = c
            self.need_pose = False
            return True, f"OK P clamped={clamped}"
        if cmd == "Q" and nt == 1:
            t = "".join(" " + fixed2(v) for v in self.target)
            e = "".join(" " + fixed2(v) for v in self.estimate)
            return True, f"Q {int(self.enabled)} {self.reason} {since}{t} |{e}"
        if cmd == "L" and nt == 1:
            rows = [f" {c.code} {c.name} {fixed2(c.lo)} {fixed2(c.hi)} {fixed2(c.home)}" for c in P.JOINTS]
            return True, "L" + ";".join(rows)
        if cmd == "C" and nt == 2 and tok[1] == "?":
            return True, "C" + "".join(" " + fixed2(t) for t in self.trims)
        if cmd == "C" and nt == 2 and _ascii_upper(tok[1]) == "R":
            self.trims = [0.0] * len(P.JOINTS)  # while on, tick() slews the pulses to it
            return True, "OK C R"
        if cmd == "C" and nt == 2 and _ascii_upper(tok[1]) == "S":
            if self.enabled:
                return False, "ERR stop first: C S writes flash"
            self.saved_trims = list(self.trims)
            return True, "OK C S"
        if cmd == "C" and nt == 3:
            j, v = parse_joint(tok[1]), parse_float(tok[2])
            if j < 0:
                return False, "ERR unknown joint"
            if v is None:
                return False, "ERR bad trim"
            trim_limit = _f32(P.CAL_TRIM_LIMIT_DEG)
            if not -trim_limit <= v <= trim_limit:
                return False, f"ERR trim outside +/-{fixed2(trim_limit)}"
            self.trims[j] = v  # while on, tick() slews the pulse to it
            return True, f"OK C {P.JOINTS[j].code} {fixed2(v)}"
        return False, "ERR unknown command or wrong arguments"
