"""Links and a client for hand1.

The same HandClient calls drive the real hand over USB serial (SerialLink) or the
simulated hand in-process (SimLink), using the line protocol of docs/decisions.md E2.
SimLink takes a clock: time.monotonic for the GUI, a ManualClock for the test mode and
the tests.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from app.sim import SimulatedHand
from cad import kinematics as K
from cad import parameters as P

try:
    import termios as _termios
except ImportError:  # pragma: no cover - non-POSIX
    _termios = None

_SERIAL_ERRORS: tuple[type[BaseException], ...] = (
    (OSError, _termios.error) if _termios is not None else (OSError,)
)
_BAD_BYTE_ERR = b"ERR bad byte in line"
_POISON_ERR_PREFIXES = (_BAD_BYTE_ERR, b"ERR line too long")


def _is_poison_err(raw: bytes) -> bool:
    return raw.startswith(_POISON_ERR_PREFIXES)


def _is_late_poison_err(raw: bytes) -> bool:
    """Only retry poison writes (P_2, P_3, ... -> 2-byte b'\\x00\\n' into a reset LineReader) can
    remain owed after _flush_dirty_tx() consumes a poison reply; those can only elicit
    'ERR bad byte in line', never 'ERR line too long' (CARBON-R4-2)."""
    return raw.startswith(_BAD_BYTE_ERR)


NAMES = K.JOINT_NAMES


class LinkError(RuntimeError):
    """The link did not answer (a comm drop)."""


class HandError(RuntimeError):
    """The hand answered with an error, or with something the client cannot parse."""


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


class SimLink:
    """In-process link to a SimulatedHand. The hand ticks every CONTROL_PERIOD_MS of clock time."""

    def __init__(self, sim: SimulatedHand | None = None, clock: Callable[[], int] = monotonic_ms) -> None:
        self.sim = sim or SimulatedHand()
        self.clock = clock
        self._last = clock()
        self.sim.begin(self._last)

    def poll(self) -> None:
        now = self.clock()
        while self._last + P.CONTROL_PERIOD_MS <= now:
            if not self.sim.enabled:  # off, a tick only moves the tick clock: skip the rest of the gap at once
                self._last += (now - self._last) // P.CONTROL_PERIOD_MS * P.CONTROL_PERIOD_MS
                self.sim.tick(self._last)
                break
            self._last += P.CONTROL_PERIOD_MS
            self.sim.tick(self._last)

    def request(self, line: str, timeout_s: float | None = None) -> str:
        self.poll()
        return self.sim.handle(line, self.clock())[1]

    def close(self) -> None:
        pass


class SerialLink:
    """USB CDC serial link to the Pico (115200 baud, one reply line per command)."""

    _dirty_tx: bool = False
    _owed_poison_errs: int = 0

    def __init__(self, port: str, baud: int = P.SERIAL_BAUD, timeout_s: float = 0.05) -> None:
        import serial  # pyserial, imported here so the simulator needs no serial port

        # A reply takes a few milliseconds. 50 ms for the read and for the write, and no query on a tick whose command
        # was lost, keep two ticks' waits and a lost command well inside the firmware's 300 ms timeout, and a Pico that
        # stops reading cannot hold the app's window (review 2026-12-02, M18; Neon re-check, hand1-code-5 F1).
        self.timeout_s = timeout_s
        self._dirty_tx = False
        self._owed_poison_errs = 0
        serial_exc = getattr(serial, "SerialException", None)
        serial_errors = (
            (*_SERIAL_ERRORS, serial_exc)
            if isinstance(serial_exc, type) and issubclass(serial_exc, BaseException)
            else _SERIAL_ERRORS
        )
        self.ser = serial.Serial(port, baud, timeout=timeout_s, write_timeout=timeout_s)
        try:
            time.sleep(0.1)
            self.ser.reset_input_buffer()
        except serial_errors as exc:
            try:
                self.ser.close()
            except serial_errors:
                pass
            raise LinkError(f"{port!r}: {exc}") from exc
        except BaseException:
            try:
                self.ser.close()
            except serial_errors:
                pass
            raise

    def poll(self) -> None:
        pass

    def _write_all(self, data: bytes) -> None:
        written = self.ser.write(data)
        if written is not None and written < len(data):
            raise OSError(f"short serial write ({written}/{len(data)})")

    def _readline_nonempty(self, timeout_s: float | None = None, *, skip_poison_err: bool = False) -> bytes:
        """Read one newline-terminated non-empty reply line within the deadline, skipping any
        blank CR/LF framing lines emitted by ReplyTx after a TX stall (NEON-2, CARBON-R1-1)
        and, when requested, any late owed poison ERR replies (OPUS-3). Only mutates ser.timeout
        when a different timeout is needed so normal 20 Hz requests do zero port reconfigurations
        (NEON-R2-2, CARBON-R2-1)."""
        budget = self.timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + budget
        prev = self.ser.timeout
        timeout_changed = False
        try:
            if timeout_s is not None and timeout_s != prev:
                timeout_changed = True
                self.ser.timeout = timeout_s
            for _ in range(64):
                raw = self.ser.readline()
                if not raw.endswith(b"\n"):
                    return raw
                if raw.strip(b"\r\n"):
                    if skip_poison_err and self._owed_poison_errs > 0 and _is_late_poison_err(raw):
                        self._owed_poison_errs -= 1
                    else:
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
                except _SERIAL_ERRORS:
                    pass

    def _flush_dirty_tx(self) -> None:
        """Poison and discard any truncated line left in the Pico's LineReader after a write error
        using b'\\x00\\n' (never bare b'\\n', which would execute valid prefixes such as E, C S,
        S J02 9, or truncated P), then drain until its guaranteed ERR reply arrives within
        timeout_s (NEON-1, CARBON-R1-2, NEON-R2-1, CARBON-R2-1, OPUS-3, OPUS-R4-1)."""
        self.ser.reset_input_buffer()
        # Count the owed poison ERR before attempting the write: pyserial can hand the bytes to
        # the OS via os.write() and then raise SerialTimeoutException('Write timeout') (OPUS-R4-1).
        self._owed_poison_errs += 1
        self._write_all(b"\x00\n")
        deadline = time.monotonic() + self.timeout_s
        wait: float | None = None
        for _ in range(64):
            raw = self._readline_nonempty(wait)
            if not raw.endswith(b"\n") or not raw.strip(b"\r\n"):
                break
            if _is_poison_err(raw):
                self._owed_poison_errs = max(0, self._owed_poison_errs - 1)
                self.ser.reset_input_buffer()
                self._dirty_tx = False
                return
            wait = deadline - time.monotonic()
            if wait <= 0.0:
                break
        try:
            self.ser.reset_output_buffer()
        except _SERIAL_ERRORS:
            pass
        raise LinkError("no reply to dirty-TX flush")

    def request(self, line: str, timeout_s: float | None = None) -> str:
        try:
            if self._dirty_tx:
                self._flush_dirty_tx()
            self.ser.reset_input_buffer()  # a reply that came after its request timed out must not answer this one
            self._write_all((line + "\n").encode("ascii"))
            raw = self._readline_nonempty(timeout_s, skip_poison_err=self._owed_poison_errs > 0)
        except _SERIAL_ERRORS as exc:  # serial.SerialException / termios.error on cable pull or write timeout
            self._dirty_tx = True
            try:
                self.ser.reset_output_buffer()
            except _SERIAL_ERRORS:
                pass
            raise LinkError(f"{line!r}: {exc}") from exc
        reply = raw.decode("ascii", "replace").strip()
        if not reply or not raw.endswith(b"\n"):  # nothing, or a line the timeout cut short
            raise LinkError(f"no reply to {line!r}")
        self._owed_poison_errs = 0  # FIFO wire: a real reply to `line` means all earlier poison ERRs are gone
        return reply

    def close(self) -> None:
        self.ser.close()


@dataclass(frozen=True)
class Status:
    enabled: bool
    reason: str  # boot, none, host, timeout, rail or board
    since_ms: int  # since the last accepted H, S, P or E: only those keep the hand on
    targets: dict[str, float]  # slew-limited targets
    estimates: dict[str, float]  # open-loop position estimate


def _floats(tokens: list[str], what: str, n: int = len(NAMES)) -> list[float]:
    try:
        vals = [float(t) for t in tokens]
    except ValueError as exc:
        raise HandError(f"bad {what}: {tokens}") from exc
    if len(vals) != n or not all(math.isfinite(v) for v in vals):
        raise HandError(f"bad {what}: {tokens}")
    return vals


class HandClient:
    def __init__(self, link) -> None:
        self.link = link
        self.drops = 0  # requests that got no reply

    def request(self, line: str, timeout_s: float | None = None) -> str:
        if "\n" in line or "\r" in line or "\x00" in line or not line.isascii():  # one command, one line (M18; hand1-firmware-app-6)
            raise ValueError(f"not a single ASCII command line: {line!r}")
        try:
            return self.link.request(line) if timeout_s is None else self.link.request(line, timeout_s)
        except LinkError:
            self.drops += 1
            raise

    def _ok(self, line: str, prefix: str | None = None, timeout_s: float | None = None, *, exact: bool = False) -> str:
        """Send a command and check its reply starts with (or exactly equals) prefix."""
        reply = self.request(line, timeout_s)
        want = prefix or f"OK {line.split()[0]}"
        if reply != want if exact else not reply.startswith(want):
            raise HandError(f"{line!r} -> {reply!r}")
        return reply

    def version(self) -> str:
        return self._ok("V", "V ")[2:]

    def limits(self) -> dict[str, tuple[float, float, float]]:
        reply = self._ok("L", "L")
        rows = reply[1:].split(";")
        if len(rows) != len(NAMES):
            raise HandError(f"expected {len(NAMES)} limit rows, got {len(rows)}: {reply!r}")
        out: dict[str, tuple[float, float, float]] = {}
        for row in rows:
            parts = row.split()
            if len(parts) != 5:
                raise HandError(f"bad limit row {row!r}")
            if parts[1] in out:
                raise HandError(f"duplicate joint in limits: {parts[1]!r}")
            out[parts[1]] = tuple(_floats(parts[2:], "limit row", 3))
        if set(out) != set(NAMES):
            raise HandError(f"limit joints mismatch: {sorted(out)}")
        return out

    def check_limits(self) -> None:
        """Decisions E4: the hand's limits must match cad/parameters.py."""
        lim = self.limits()
        for j in P.JOINTS:
            got = lim.get(j.name)
            if got is None or any(abs(a - b) > 0.005 for a, b in zip(got, (j.lo, j.hi, j.home))):
                raise HandError(f"{j.name}: hand reports {got}, parameters say {(j.lo, j.hi, j.home)}")

    def enable(self) -> None:
        self._ok("E", "OK E", exact=True)

    def stop(self) -> None:
        self._ok("X", "OK X", exact=True)

    def heartbeat(self) -> None:
        self._ok("H", "OK H", exact=True)

    def set_joint(self, name: str, deg: float) -> str:
        return self._ok(f"S {name} {deg:.2f}", "OK S ")

    def set_pose(self, pose: Mapping[str, float]) -> int:
        """Send every joint at once (missing joints go home). Returns how many the hand clamped."""
        q = K.clamp(pose)
        reply = self._ok("P " + " ".join(f"{q[n]:.2f}" for n in NAMES), "OK P clamped=")
        try:
            return int(reply.rsplit("=", 1)[1])
        except ValueError as exc:
            raise HandError(f"bad reply to P: {reply!r}") from exc

    def query(self) -> Status:
        reply = self._ok("Q", "Q ")
        head, _, est = reply.partition(" |")
        parts = head.split()
        if len(parts) != 4 + len(NAMES):
            raise HandError(f"bad query reply {reply!r}")
        targets = _floats(parts[4:], "targets")
        estimates = _floats(est.split(), "estimates")
        if parts[1] not in ("0", "1") or not parts[3].isdigit():
            raise HandError(f"bad query reply {reply!r}")
        return Status(
            parts[1] == "1", parts[2], int(parts[3]), dict(zip(NAMES, targets)), dict(zip(NAMES, estimates))
        )

    def trims(self) -> dict[str, float]:
        return dict(zip(NAMES, _floats(self._ok("C ?", "C ").split()[1:], "trims")))

    def set_trim(self, name: str, deg: float) -> None:
        reply = self._ok(f"C {name} {deg:.2f}", "OK C ")
        if len(reply.split()) != 4:
            raise HandError(f"'C {name} {deg:.2f}' -> {reply!r}")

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
    hc.enable()
    done = threading.Event()
    failed: list[Exception] = []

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
                except (HandError, LinkError, OSError):
                    print(
                        f"\nheartbeat failed ({exc}): stop not confirmed — wait {P.COMMAND_TIMEOUT_MS} ms "
                        f"before touching until outputs time out and the joint is limp",
                        flush=True,
                    )
                else:
                    print(f"\nheartbeat failed ({exc}): outputs stopped (X confirmed) and the joint is limp", flush=True)
                return
            except Exception as exc:  # any other failure: attempt X and report honestly (hand1-firmware-app-9)
                failed.append(exc)
                try:
                    hc.stop()
                except (HandError, LinkError, OSError):
                    print(
                        f"\nheartbeat failed ({exc}): stop not confirmed — wait {P.COMMAND_TIMEOUT_MS} ms "
                        f"before touching until outputs time out and the joint is limp",
                        flush=True,
                    )
                else:
                    print(f"\nheartbeat failed ({exc}): outputs stopped (X confirmed) and the joint is limp", flush=True)
                return

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    answered = False
    try:
        input(prompt)
        answered = True
    finally:
        done.set()
        thread.join()
        if not answered:  # Ctrl-C or an error: the outputs off now, not 300 ms later
            try:
                hc.stop()
            except (HandError, LinkError, OSError):
                pass
    if failed:
        raise failed[0]
    try:
        st = hc.query()
        if not isinstance(st, Status):
            raise HandError(f"bad status from query(): {st!r}")
    except Exception:
        try:
            hc.stop()
        except (HandError, LinkError, OSError):
            pass
        raise
    if not st.enabled:
        msg = f"hand stopped ({st.reason}): outputs are off and the joint is limp"
        print(f"\n{msg}", flush=True)
        raise HandError(msg)
