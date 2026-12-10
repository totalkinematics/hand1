"""Links and a client for hand1.

The same HandClient calls drive the real hand over USB serial (SerialLink) or the
simulated hand in-process (SimLink), using the line protocol of docs/decisions.md E2.
SimLink takes a clock: time.monotonic for the GUI, a ManualClock for the test mode and
the tests.
"""

from __future__ import annotations

import math
import re
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from app.sim import SimulatedHand, parse_joint
from cad import kinematics as K
from cad import parameters as P

try:
    import termios as _termios
except ImportError:  # pragma: no cover - non-POSIX
    _termios = None

_SERIAL_ERRORS: tuple[type[BaseException], ...] = (
    (OSError, _termios.error) if _termios is not None else (OSError,)
)
_FIXED2 = re.compile(r"-?\d+\.\d{2}", re.ASCII)
_IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*", re.ASCII)
_SEMVER = re.compile(r"\d+\.\d+\.\d+", re.ASCII)
_STOP_REASONS = frozenset({"boot", "host", "timeout", "rail", "board"})
_ENABLE_REFUSAL_RE = re.compile(
    r"^(?:ERR send P first: after a stop E needs a new pose"
    r"|ERR board [A-Z] not answering"
    r"|ERR no servo power: rail (?:-?\d+\.\d{2}|nan) V, needs -?\d+\.\d{2} V)$",
    re.ASCII,
)


def _resolve_joint_code(name: str) -> str | None:
    idx = parse_joint(name)
    return P.JOINTS[idx].code if idx >= 0 else None


def _validate_command_line(line: object, *, allow_empty: bool) -> str:
    if (
        not isinstance(line, str)
        or (not allow_empty and not line)
        or not line.isascii()
        or not line.isprintable()
    ):
        raise ValueError(f"not a single ASCII command line: {K._preview(line)}")
    return line


_MAX_TIMEOUT_S = 3600.0


def _validate_port(port: object) -> str:
    if not isinstance(port, str) or not port.strip() or not port.isprintable():
        raise ValueError(f"port must be a non-empty printable serial device path, got {K._preview(port)}")
    return port


_MAX_BAUD = 0x7FFFFFFF  # C signed 32-bit int max for macOS pyserial IOSSIOSPEED (NEON-R18-2)


def _validate_baud(baud: object) -> int:
    baud_val = P.SERIAL_BAUD if baud is None else baud
    if isinstance(baud_val, bool) or not isinstance(baud_val, int) or not (1 <= baud_val <= _MAX_BAUD):
        raise ValueError(f"baud must be an integer in 1..{_MAX_BAUD}, got {K._preview(baud_val)}")
    return baud_val


def _validate_timeout_s(timeout_s: object) -> float:
    val = K.real_degrees("timeout_s", timeout_s)
    if not (0.0 < val <= _MAX_TIMEOUT_S):
        raise ValueError(f"timeout_s must be in (0, {_MAX_TIMEOUT_S:g}], got {K._preview(timeout_s)}")
    return val


def _finite_real(val: object, label: str) -> float:
    return K.real_degrees(label, val)


class LinkError(RuntimeError):
    """The link did not answer (a comm drop)."""


class HandError(RuntimeError):
    """The hand answered with an error, or with something the client cannot parse.

    `refused` is True only when the firmware explicitly refused an 'E' command with a
    complete documented refusal reply; all other errors leave `refused=False` and arm
    link resync so callers fail safe on side-effecting commands such as 'E'
    (CARBON-R10-1, CARBON-R12-1, NEON-R12-2).
    """

    def __init__(self, message: str, *, refused: bool = False) -> None:
        super().__init__(message)
        self.refused = refused


class ManualClock:
    def __init__(self, start_ms: int = 0) -> None:
        self.now_ms = start_ms

    def __call__(self) -> int:
        return self.now_ms

    def advance(self, ms: int) -> None:
        self.now_ms += int(ms)


def monotonic_ms() -> int:
    return int(time.monotonic() * 1000)


SAVE_TIMEOUT_S = 1.0  # C S erases a 4 KB flash sector: up to 0.4 s on the Pico's flash, past the usual reply wait
_REPLY_READ_CAP_EXTRA = 5
_RECOVERY_SEPARATORS = frozenset((b"\n", b"\r\n", b"\x00\n", b"\x00\r\n", b"\r\x00\r\n"))


def _reply_read_cap() -> int:
    """Maximum bytes read per serial line: P.REPLY_MAX_LEN payload + up to 4-byte
    \\r\\x00\\r\\n poison terminator + 1-byte sentinel separating timeout cuts from
    overlong corrupt frames (CARBON-R36-2, CARBON-R37-6)."""
    return P.REPLY_MAX_LEN + _REPLY_READ_CAP_EXTRA

_SYNC_SEQ_LOCK = threading.Lock()
_SYNC_SESSION = 0


def _fresh_sync_seq() -> int:
    """Start each SerialLink session in a fresh, non-repeating numeric band so a stale
    prior-session 'V <name> <ver> <seq>' surviving in TinyUSB's TX FIFO can never
    false-match the new session's startup resync (NEON-R17-1)."""
    global _SYNC_SESSION
    with _SYNC_SEQ_LOCK:
        _SYNC_SESSION += 1
        session = _SYNC_SESSION
    return (session << 40) | (secrets.randbelow((1 << 40) - 2) + 1)


class SimLink:
    """In-process link to a SimulatedHand. The hand ticks every CONTROL_PERIOD_MS of clock time."""

    def __init__(self, sim: SimulatedHand | None = None, clock: Callable[[], int] = monotonic_ms) -> None:
        self.sim = sim or SimulatedHand()
        self.clock = clock
        self._last = clock()
        self.sim.begin(self._last)

    def poll(self, now: int | None = None) -> None:
        if now is None:
            now = self.clock()
        while self._last + P.CONTROL_PERIOD_MS <= now:
            if not self.sim.enabled:  # off, a tick only moves the tick clock: skip the rest of the gap at once
                self._last += (now - self._last) // P.CONTROL_PERIOD_MS * P.CONTROL_PERIOD_MS
                self.sim.tick(self._last)
                break
            self._last += P.CONTROL_PERIOD_MS
            self.sim.tick(self._last)

    def request(self, line: str, timeout_s: float | None = None) -> str:
        line = _validate_command_line(line, allow_empty=True)
        if timeout_s is not None:
            _validate_timeout_s(timeout_s)
        now = self.clock()
        self.poll(now)
        _, reply = self.sim.handle(line, now)
        if reply is None:
            raise LinkError(f"no reply to {line!r}")
        return reply

    def mark_dirty(self) -> None:
        pass

    def close(self) -> None:
        pass


class SerialLink:
    """USB CDC serial link to the Pico (115200 baud, one reply line per command)."""

    def __init__(self, port: str, baud: int | None = None, timeout_s: float = 0.05) -> None:
        port = _validate_port(port)
        baud_rate = _validate_baud(baud)
        timeout_val = _validate_timeout_s(timeout_s)

        try:
            import serial  # pyserial, imported here so the simulator needs no serial port
        except ImportError as exc:
            raise LinkError("serial port support needs pyserial (uv sync)") from exc

        # A reply takes a few milliseconds. 50 ms for the read and for the write, and no query on a tick whose command
        # was lost, keep two ticks' waits and a lost command well inside the firmware's 300 ms timeout, and a Pico that
        # stops reading cannot hold the app's window (review 2026-12-02, M18; Neon re-check, hand1-code-5 F1).
        self.timeout_s = timeout_val
        self._port_name = port
        # Arm V <seq> resync with a fresh non-repeating starting token on every session so any
        # surviving TinyUSB CDC TX FIFO bytes (including a prior session's V reply) are drained
        # deterministically (NEON-R15-1 / OPUS-1 / NEON-R17-1).
        self._dirty_tx = True
        self._sync_seq = _fresh_sync_seq()
        self._closed = False
        serial_exc = getattr(serial, "SerialException", None)
        serial_errors = (
            (*_SERIAL_ERRORS, serial_exc)
            if isinstance(serial_exc, type) and issubclass(serial_exc, BaseException)
            else _SERIAL_ERRORS
        )
        self._serial_errors = serial_errors
        try:
            self.ser = serial.Serial(port, baud_rate, timeout=timeout_val, write_timeout=timeout_val)
        except serial_errors as exc:
            self._closed = True
            self.ser = None
            raise LinkError(f"{port!r}: {exc}") from exc
        try:
            time.sleep(0.1)
            self.ser.reset_input_buffer()
        except serial_errors as exc:
            self._close_ser_best_effort()
            raise LinkError(f"{port!r}: {exc}") from exc
        except BaseException:
            self._close_ser_best_effort()
            raise

    def _close_ser_best_effort(self, *, _again: bool = True) -> None:
        try:
            ser = self.ser
            if ser is None:
                self._closed = True
                return
            serial_errors = self._serial_errors
            closed = False
            try:
                for attempt in range(2):
                    try:
                        ser.close()
                        closed = True
                        return
                    except serial_errors:
                        closed = True
                        return
                    except Exception:  # noqa: BLE001
                        return
                    except BaseException:  # noqa: BLE001 - retry ser.close() once on KI/SystemExit
                        if attempt == 1:
                            return
            finally:
                try:
                    if closed:
                        self._closed = True
                        self.ser = None
                except BaseException:
                    if closed:
                        self._closed = True
                        self.ser = None
                    raise
        except BaseException:
            if _again:
                try:
                    self._close_ser_best_effort(_again=False)
                except BaseException:  # noqa: BLE001, S110 - best-effort cleanup before re-raising
                    pass
            raise

    def poll(self) -> None:
        pass

    def mark_dirty(self) -> None:
        """Arm V-tag resync before the next command (NEON-R12-2, CARBON-R12-1)."""
        self._dirty_tx = True

    def _write_all(self, data: bytes) -> None:
        written = self.ser.write(data)
        if written is not None and written < len(data):
            raise OSError(f"short serial write ({written}/{len(data)})")

    def _readline_nonempty(self, timeout_s: float | None = None) -> bytes:
        """Read one newline-terminated non-empty reply line within the deadline, skipping only
        exact documented recovery separators (b'\\n', b'\\r\\n', b'\\x00\\n', b'\\x00\\r\\n',
        b'\\r\\x00\\r\\n') emitted by ReplyTx after a TX stall when the partial prefix was already
        flushed (NEON-2, CARBON-R1-1, CARBON-R9-1, NEON-R37-3). Lines containing multi-NUL
        corruption or a partial payload followed by NUL+CR/LF (up to P.REPLY_MAX_LEN + 4 wire
        bytes) are returned so request() rejects them with HandError; read_cap = _reply_read_cap()
        leaves a 1-byte sentinel to distinguish genuine read timeouts from overlong corrupt lines
        (CARBON-R36-2, CARBON-R37-6). Only mutates ser.timeout when a different timeout is needed
        so normal 20 Hz requests do zero port reconfigurations (NEON-R2-2, CARBON-R2-1)."""
        budget = _validate_timeout_s(self.timeout_s if timeout_s is None else timeout_s)
        read_cap = _reply_read_cap()
        deadline = time.monotonic() + budget
        prev = self.ser.timeout
        timeout_changed = False
        try:
            if budget != prev:
                timeout_changed = True
                self.ser.timeout = budget
            for _ in range(64):
                raw = self.ser.read_until(b"\n", read_cap)
                if not raw.endswith(b"\n"):
                    return raw
                if raw not in _RECOVERY_SEPARATORS:
                    return raw
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return b""
                timeout_changed = True
                self.ser.timeout = remaining
            return b""
        finally:
            if timeout_changed:
                try:
                    self.ser.timeout = prev
                except self._serial_errors:
                    pass

    def _flush_dirty_tx(self, timeout_s: float | None = None) -> None:
        """Poison and discard any truncated line left in the Pico's LineReader after a write error
        using b'\\x00\\n' (never bare b'\\n', which would execute valid prefixes such as E, C S,
        S J02 9, or truncated P), then send a monotonic read-only sync tag 'V <seq>\\n' and drain
        replies within timeout_s until the exact 'V hand1 ... <seq>' reply arrives (NEON-1,
        CARBON-R1-2, NEON-R2-1, CARBON-R2-1, OPUS-3, OPUS-R4-1, NEON-R5-1, CARBON-R11-1,
        CARBON-R36-2)."""
        budget = _validate_timeout_s(self.timeout_s if timeout_s is None else timeout_s)
        read_cap = _reply_read_cap()
        self.ser.reset_input_buffer()
        self._sync_seq += 1
        seq_bytes = str(self._sync_seq).encode("ascii")
        v_name = P.FIRMWARE_NAME.encode("ascii")
        self._write_all(b"\x00\nV " + seq_bytes + b"\n")
        deadline = time.monotonic() + budget
        prev = self.ser.timeout
        timeout_changed = False
        in_overlong = False
        try:
            if budget != prev:
                timeout_changed = True
                self.ser.timeout = budget
            for _ in range(1024):
                raw = self.ser.read_until(b"\n", read_cap)
                if not raw.endswith(b"\n"):
                    if len(raw) < read_cap:
                        break
                    in_overlong = True
                elif in_overlong:
                    in_overlong = False
                else:
                    stripped = raw[:-2] if raw.endswith(b"\r\n") else raw[:-1]
                    if stripped and all(0x20 <= b < 0x7F for b in stripped):
                        parts = stripped.split(b" ")
                        if (
                            len(parts) == 4
                            and parts[0] == b"V"
                            and parts[1] == v_name
                            and _SEMVER.fullmatch(parts[2].decode("ascii"))
                            and parts[3] == seq_bytes
                        ):
                            self.ser.reset_input_buffer()
                            self._dirty_tx = False
                            return
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                timeout_changed = True
                self.ser.timeout = remaining
        finally:
            if timeout_changed:
                try:
                    self.ser.timeout = prev
                except self._serial_errors:
                    pass
        try:
            self.ser.reset_output_buffer()
        except self._serial_errors:
            pass
        port = self._port_name or getattr(self.ser, "port", None)
        port_prefix = f"{port}: " if isinstance(port, str) and port else ""
        raise LinkError(
            f"{port_prefix}no reply to 'V {P.FIRMWARE_NAME}' sync within {budget:g} s "
            f"(check cable/port — is this the {P.FIRMWARE_NAME} Pico, flashed with this firmware?)"
        )

    def request(self, line: str, timeout_s: float | None = None) -> str:
        _validate_command_line(line, allow_empty=True)
        effective_timeout = _validate_timeout_s(self.timeout_s if timeout_s is None else timeout_s)
        req_timeout = None if timeout_s is None else effective_timeout
        if self._closed or self.ser is None:
            raise LinkError("serial link is closed")
        payload = (line + "\n").encode("ascii")
        serial_errors = self._serial_errors
        try:
            if self._dirty_tx:
                self._flush_dirty_tx(req_timeout)
            self.ser.reset_input_buffer()  # drop already-buffered bytes; late in-flight replies arm _dirty_tx resync
            self._dirty_tx = True
            self._write_all(payload)
            raw = self._readline_nonempty(req_timeout)
        except serial_errors as exc:  # serial.SerialException / termios.error on cable pull or write timeout
            self._dirty_tx = True
            try:
                self.ser.reset_output_buffer()
            except serial_errors:
                pass
            raise LinkError(f"{line!r}: {exc}") from exc
        except BaseException:  # KeyboardInterrupt / SystemExit mid-write or mid-read must arm resync (NEON-R12-1)
            self._dirty_tx = True
            try:
                self.ser.reset_output_buffer()
            except serial_errors:
                pass
            raise
        max_reply = P.REPLY_MAX_LEN
        read_cap = _reply_read_cap()
        if not raw.endswith(b"\n"):  # nothing, timeout-cut line, or overlong corrupt line past cap
            if len(raw) >= read_cap:
                raise HandError(f"overlong reply to {line!r}")
            raise LinkError(f"no reply to {line!r}")
        if b"\x00" in raw:  # ReplyTx mid-line stall/overflow poison terminator (\x00\r\n) (CARBON-R9-1)
            raise HandError(f"truncated reply to {line!r}: {raw!r}")
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError as exc:
            raise HandError(f"non-ASCII reply to {line!r}: {raw!r}") from exc
        reply_body = text[:-2] if text.endswith("\r\n") else text[:-1]
        if len(reply_body) > max_reply:
            raise HandError(f"overlong reply to {line!r}")
        if any(ord(c) < 0x20 or ord(c) == 0x7F for c in reply_body):
            raise HandError(f"control byte in reply to {line!r}: {raw!r}")
        reply = reply_body.strip(" ")
        if not reply:
            raise LinkError(f"no reply to {line!r}")
        self._dirty_tx = False
        return reply

    def close(self) -> None:
        try:
            if self._closed:
                return
            ser = self.ser
            if ser is None:
                self._closed = True
                return
            serial_errors = self._serial_errors
            first_exc: BaseException | None = None
            closed = False
            loop_done = False
            try:
                for attempt in range(2):
                    try:
                        ser.close()
                        closed = True
                        break
                    except serial_errors as exc:
                        closed = True
                        if first_exc is None:
                            err = LinkError(f"close failed: {exc}")
                            err.__cause__ = exc
                            first_exc = err
                        break
                    except Exception as exc:  # noqa: BLE001 - propagate non-serial Exception after leaving ser retryable
                        if first_exc is None:
                            first_exc = exc
                        break
                    except BaseException as exc:  # noqa: BLE001 - retry ser.close() once on KI/SystemExit before re-raising
                        if first_exc is None:
                            first_exc = exc
                        if attempt == 1:
                            break
                loop_done = True
            finally:
                try:
                    if closed:
                        self._closed = True
                        self.ser = None
                except BaseException:
                    if closed:
                        self._closed = True
                        self.ser = None
                    raise
            if first_exc is not None:
                raise first_exc
        except BaseException:
            try:
                was_done = loop_done
            except UnboundLocalError:
                was_done = False
            if not was_done and not self._closed and self.ser is not None:
                try:
                    self._close_ser_best_effort(_again=False)
                except BaseException:  # noqa: BLE001, S110 - best-effort OS fd close before re-raising
                    pass
            raise


@dataclass(frozen=True)
class Status:
    enabled: bool
    reason: str  # boot, none, host, timeout, rail or board
    since_ms: int  # since the last accepted H, S, P or E: only those keep the hand on
    targets: dict[str, float]  # slew-limited targets
    estimates: dict[str, float]  # open-loop position estimate


def _floats(tokens: list[str], what: str, n: int) -> list[float]:
    if len(tokens) != n or not all(_FIXED2.fullmatch(t) for t in tokens):
        raise HandError(f"bad {what}: {tokens}")
    vals = [float(t) for t in tokens]
    if not all(math.isfinite(v) for v in vals):
        raise HandError(f"bad {what}: {tokens}")
    return vals


class HandClient:
    def __init__(self, link) -> None:
        self.link = link
        self.drops = 0  # requests that got no reply

    def _mark_link_dirty(self) -> None:
        mark = getattr(self.link, "mark_dirty", None)
        if callable(mark):
            mark()

    def _hand_error(self, message: str, *, refused: bool = False) -> HandError:
        if not refused:
            self._mark_link_dirty()
        return HandError(message, refused=refused)

    def _parse_floats(self, tokens: list[str], what: str, n: int) -> list[float]:
        try:
            return _floats(tokens, what, n)
        except HandError:
            self._mark_link_dirty()
            raise

    def request(self, line: str, timeout_s: float | None = None) -> str:
        _validate_command_line(line, allow_empty=False)  # one non-empty command, one line (M18; hand1-firmware-app-6; OPUS-R5-2; CARBON-R12-3)
        if timeout_s is not None:
            timeout_s = _validate_timeout_s(timeout_s)
        try:
            reply = self.link.request(line) if timeout_s is None else self.link.request(line, timeout_s)
        except LinkError:
            self.drops += 1
            raise
        if "\x00" in reply:
            raise self._hand_error(f"truncated reply to {line!r}: {reply!r}")
        if not reply.isascii() or any(ord(c) < 0x20 or ord(c) == 0x7F for c in reply):
            raise self._hand_error(f"non-ASCII or control reply to {line!r}: {reply!r}")
        return reply

    def _ok(self, line: str, prefix: str | None = None, timeout_s: float | None = None, *, exact: bool = False) -> str:
        """Send a command and check its reply starts with (or exactly equals) prefix."""
        _validate_command_line(line, allow_empty=False)
        toks = line.split()
        if not toks:
            raise ValueError(f"empty command: {line!r}")
        reply = self.request(line, timeout_s)
        want = prefix or f"OK {toks[0]}"
        if reply != want if exact else not reply.startswith(want):
            refused = len(toks) == 1 and toks[0].upper() == "E" and bool(_ENABLE_REFUSAL_RE.fullmatch(reply))
            raise self._hand_error(f"{line!r} -> {reply!r}", refused=refused)
        return reply

    def version(self) -> str:
        reply = self._ok("V", "V ")
        parts = reply.split()
        if (
            len(parts) != 3
            or parts[0] != "V"
            or not _IDENT.fullmatch(parts[1])
            or not _SEMVER.fullmatch(parts[2])
        ):
            raise self._hand_error(f"'V' -> {reply!r}")
        return f"{parts[1]} {parts[2]}"

    def limits(self) -> dict[str, tuple[float, float, float]]:
        reply = self._ok("L", "L ")
        joints = P.JOINTS
        rows = reply[1:].split(";")
        if len(rows) != len(joints):
            raise self._hand_error(f"expected {len(joints)} limit rows, got {len(rows)}: {reply!r}")
        out: dict[str, tuple[float, float, float]] = {}
        seen_codes: set[str] = set()
        for i, (row, j) in enumerate(zip(rows, joints)):
            parts = row.split()
            if len(parts) != 5:
                raise self._hand_error(f"bad limit row {row!r}")
            if parts[0] != j.code or parts[1] != j.name:
                raise self._hand_error(f"limit row {i} is {parts[0]} {parts[1]}, expected {j.code} {j.name}")
            if parts[0] in seen_codes:
                raise self._hand_error(f"duplicate joint code in limits: {parts[0]!r}")
            seen_codes.add(parts[0])
            if parts[1] in out:
                raise self._hand_error(f"duplicate joint in limits: {parts[1]!r}")
            out[parts[1]] = tuple(self._parse_floats(parts[2:], "limit row", 3))
        return out

    def check_limits(self) -> None:
        """Decisions E4: the hand's limits must match cad/parameters.py."""
        lim = self.limits()
        for j in P.JOINTS:
            got = lim.get(j.name)
            if got is None or any(abs(a - b) > 0.005 + 1e-9 for a, b in zip(got, (j.lo, j.hi, j.home))):
                raise self._hand_error(f"{j.name}: hand reports {got}, parameters say {(j.lo, j.hi, j.home)}")

    def enable(self) -> None:
        self._ok("E", "OK E", exact=True)

    def stop(self) -> None:
        self._ok("X", "OK X", exact=True)

    def heartbeat(self) -> None:
        self._ok("H", "OK H", exact=True)

    def set_joint(self, name: str, deg: float) -> str:
        expected_code = _resolve_joint_code(name) if isinstance(name, str) else None
        if expected_code is None:
            raise ValueError(f"unknown joint: {K._preview(name)}")
        deg = _finite_real(deg, "angle")
        cmd = f"S {name} {deg:.2f}"
        reply = self._ok(cmd, "OK S ")
        parts = reply.split()
        if (
            len(parts) not in (4, 5)
            or parts[:2] != ["OK", "S"]
            or parts[2] != expected_code
            or (len(parts) == 5 and parts[4] != "clamped")
        ):
            raise self._hand_error(f"{cmd!r} -> {reply!r}")
        self._parse_floats([parts[3]], "angle", 1)
        return reply

    def set_pose(self, pose: Mapping[str, float]) -> int:
        """Send every joint at once (missing joints go home). Returns how many the hand clamped."""
        q = K.clamp(pose)
        names = K.joint_names()
        reply = self._ok("P " + " ".join(f"{q[n]:.2f}" for n in names), "OK P clamped=")
        tail = reply.removeprefix("OK P clamped=")
        if not tail.isascii() or not tail.isdigit():
            raise self._hand_error(f"bad reply to P: {reply!r}")
        try:
            clamped = int(tail)
        except ValueError as exc:
            raise self._hand_error(f"bad reply to P: {reply!r}") from exc
        if clamped > len(names):
            raise self._hand_error(f"bad reply to P: {reply!r}")
        return clamped

    def query(self) -> Status:
        names = K.joint_names()
        reply = self._ok("Q", "Q ")
        head, sep, est = reply.partition(" |")
        parts = head.split()
        if not sep or len(parts) != 4 + len(names) or parts[0] != "Q":
            raise self._hand_error(f"bad query reply {reply!r}")
        if parts[1] not in ("0", "1") or not (parts[3].isascii() and parts[3].isdigit()):
            raise self._hand_error(f"bad query reply {reply!r}")
        try:
            since_ms = int(parts[3])
        except ValueError as exc:
            raise self._hand_error(f"bad query reply {reply!r}") from exc
        if since_ms > 0xFFFFFFFF:
            raise self._hand_error(f"bad query reply {reply!r}")
        enabled = parts[1] == "1"
        reason = parts[2]
        if (enabled and reason != "none") or (not enabled and reason not in _STOP_REASONS):
            raise self._hand_error(f"bad query reply {reply!r}")
        targets = self._parse_floats(parts[4:], "targets", len(names))
        estimates = self._parse_floats(est.split(), "estimates", len(names))
        return Status(
            enabled, reason, since_ms, dict(zip(names, targets)), dict(zip(names, estimates))
        )

    def trims(self) -> dict[str, float]:
        names = K.joint_names()
        reply = self._ok("C ?", "C ")
        parts = reply.split()
        if parts[0] != "C":
            raise self._hand_error(f"bad trims reply {reply!r}")
        return dict(zip(names, self._parse_floats(parts[1:], "trims", len(names))))

    def set_trim(self, name: str, deg: float) -> None:
        expected_code = _resolve_joint_code(name) if isinstance(name, str) else None
        if expected_code is None:
            raise ValueError(f"unknown joint: {K._preview(name)}")
        deg = _finite_real(deg, "trim")
        cmd = f"C {name} {deg:.2f}"
        reply = self._ok(cmd, "OK C ")
        parts = reply.split()
        if (
            len(parts) != 4
            or parts[:2] != ["OK", "C"]
            or parts[2] != expected_code
        ):
            raise self._hand_error(f"{cmd!r} -> {reply!r}")
        self._parse_floats([parts[3]], "trim", 1)

    def save_trims(self) -> None:
        self._ok("C S", "OK C S", timeout_s=SAVE_TIMEOUT_S, exact=True)

    def reset_trims(self) -> None:
        self._ok("C R", "OK C R", exact=True)


def hold_until_enter(hc: HandClient, prompt: str) -> None:
    """Enable the hand and keep it enabled until the builder presses Enter (docs/calibration.md). Send the pose first:
    E takes every servo straight to it, and after a stop the firmware refuses E until a new pose has been sent. A thread sends the heartbeat every 50 ms while input() waits, inside the
    firmware's 300 ms timeout, and checks query().enabled every 100 ms (plus once after Enter) so a rail, board or
    timeout stop is caught immediately rather than mistaking a limp joint for one held (NEON-4). A single transient
    LinkError is retried once; on persistent heartbeat failure the thread sends X and prints whether outputs are
    confirmed off or stopping within 300 ms, and raises after Enter. Ctrl-C sends X, so the outputs go off at once."""
    done = threading.Event()
    failed: list[Exception] = []
    confirmed_off = [False]

    def beat() -> None:
        consecutive_drops = 0
        beats_since_query = 0
        while not done.wait(0.05):
            try:
                hc.heartbeat()
                beats_since_query += 1
                if beats_since_query >= 2:
                    st = hc.query()
                    beats_since_query = 0
                    if not isinstance(st, Status):
                        raise HandError(f"bad status from query(): {st!r}")
                    if not st.enabled:
                        confirmed_off[0] = True
                        msg = f"hand stopped ({st.reason}): outputs are off and the joint is limp"
                        failed.append(HandError(msg))
                        print(f"\n{msg}", flush=True)
                        return
                consecutive_drops = 0
            except LinkError as exc:
                consecutive_drops += 1
                if consecutive_drops < 2:  # tolerate one transient 50 ms drop inside the 300 ms timeout (hand1-firmware-app-9)
                    continue
                failed.append(exc)
                try:
                    hc.stop()
                except (HandError, LinkError, *_SERIAL_ERRORS):
                    print(
                        f"\nheartbeat failed ({exc}): stop not confirmed — wait {P.COMMAND_TIMEOUT_MS} ms "
                        f"before touching until outputs time out and the joint is limp",
                        flush=True,
                    )
                else:
                    confirmed_off[0] = True
                    print(f"\nheartbeat failed ({exc}): outputs stopped (X confirmed) and the joint is limp", flush=True)
                return
            except Exception as exc:  # noqa: BLE001 - any other failure: attempt X and report honestly (hand1-firmware-app-9)
                failed.append(exc)
                try:
                    hc.stop()
                except (HandError, LinkError, *_SERIAL_ERRORS):
                    print(
                        f"\nheartbeat failed ({exc}): stop not confirmed — wait {P.COMMAND_TIMEOUT_MS} ms "
                        f"before touching until outputs time out and the joint is limp",
                        flush=True,
                    )
                else:
                    confirmed_off[0] = True
                    print(f"\nheartbeat failed ({exc}): outputs stopped (X confirmed) and the joint is limp", flush=True)
                return

    enable_refused = False
    thread: threading.Thread | None = None

    def _stop_thread() -> None:
        done.set()
        if thread is not None:
            limbo = getattr(threading, "_limbo", None)
            if isinstance(limbo, dict) and thread in limbo:
                started = getattr(thread, "_started", None)
                if started is not None:
                    started.wait(timeout=0.5)
            if thread.is_alive():
                thread.join()

    try:
        try:
            hc.enable()
        except BaseException as exc:
            if isinstance(exc, HandError) and exc.refused:
                enable_refused = True
            raise
        try:
            thread = threading.Thread(target=beat, daemon=True)
            thread.start()
            input(prompt)
        finally:
            _stop_thread()
        if failed:
            raise failed[0]
        st = hc.query()
        if not isinstance(st, Status):
            raise HandError(f"bad status from query(): {st!r}")
        if not st.enabled:
            confirmed_off[0] = True
            msg = f"hand stopped ({st.reason}): outputs are off and the joint is limp"
            print(f"\n{msg}", flush=True)
            raise HandError(msg)
    except BaseException:
        try:
            _stop_thread()
        finally:
            if not enable_refused and not confirmed_off[0]:  # Ctrl-C or an error: the outputs off now, not 300 ms later
                for attempt in range(2):
                    try:
                        hc.stop()
                        break
                    except (HandError, LinkError, *_SERIAL_ERRORS):
                        break
                    except Exception:
                        raise
                    except BaseException:  # noqa: BLE001 - retry once on KI/SystemExit while re-raising original
                        if attempt == 1:
                            break
        raise
