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

    def __init__(self, port: str, baud: int = P.SERIAL_BAUD, timeout_s: float = 0.05) -> None:
        import serial  # pyserial, imported here so the simulator needs no serial port

        # A reply takes a few milliseconds. 50 ms for the read and for the write, and no query on a tick whose command
        # was lost, keep two ticks' waits and a lost command well inside the firmware's 300 ms timeout, and a Pico that
        # stops reading cannot hold the app's window (review 2026-12-02, M18; Neon re-check, hand1-code-5 F1).
        self.timeout_s = timeout_s
        self.ser = serial.Serial(port, baud, timeout=timeout_s, write_timeout=timeout_s)
        time.sleep(0.1)
        self.ser.reset_input_buffer()

    def poll(self) -> None:
        pass

    def request(self, line: str, timeout_s: float | None = None) -> str:
        try:
            self.ser.reset_input_buffer()  # a reply that came after its request timed out must not answer this one
            self.ser.write((line + "\n").encode("ascii"))
            if timeout_s is None:
                raw = self.ser.readline()
            else:  # one slow command (C S) waits longer
                self.ser.timeout = timeout_s
                try:
                    raw = self.ser.readline()
                finally:
                    self.ser.timeout = self.timeout_s
        except OSError as exc:  # serial.SerialException: the cable pulled, the Pico reset, a write that timed out
            raise LinkError(f"{line!r}: {exc}") from exc
        reply = raw.decode("ascii", "replace").strip()
        if not reply or not raw.endswith(b"\n"):  # nothing, or a line the timeout cut short
            raise LinkError(f"no reply to {line!r}")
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
        if "\n" in line or "\r" in line or not line.isascii():  # one command, one line (review 2026-12-02, M18)
            raise ValueError(f"not a single ASCII command line: {line!r}")
        try:
            return self.link.request(line) if timeout_s is None else self.link.request(line, timeout_s)
        except LinkError:
            self.drops += 1
            raise

    def _ok(self, line: str, prefix: str | None = None, timeout_s: float | None = None) -> str:
        """Send a command and check its reply starts with prefix, by default OK and the command's letter."""
        reply = self.request(line, timeout_s)
        if not reply.startswith(prefix or f"OK {line.split()[0]}"):
            raise HandError(f"{line!r} -> {reply!r}")
        return reply

    def version(self) -> str:
        return self._ok("V", "V ")[2:]

    def limits(self) -> dict[str, tuple[float, float, float]]:
        reply = self._ok("L", "L")
        out = {}
        for row in reply[1:].split(";"):
            parts = row.split()
            if len(parts) != 5:
                raise HandError(f"bad limit row {row!r}")
            out[parts[1]] = tuple(_floats(parts[2:], "limit row", 3))
        return out

    def check_limits(self) -> None:
        """Decisions E4: the hand's limits must match cad/parameters.py."""
        lim = self.limits()
        for j in P.JOINTS:
            got = lim.get(j.name)
            if got is None or any(abs(a - b) > 0.005 for a, b in zip(got, (j.lo, j.hi, j.home))):
                raise HandError(f"{j.name}: hand reports {got}, parameters say {(j.lo, j.hi, j.home)}")

    def enable(self) -> None:
        self._ok("E")

    def stop(self) -> None:
        self._ok("X")

    def heartbeat(self) -> None:
        self._ok("H")

    def set_joint(self, name: str, deg: float) -> str:
        return self._ok(f"S {name} {deg:.2f}")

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
        self._ok(f"C {name} {deg:.2f}")

    def save_trims(self) -> None:
        self._ok("C S", timeout_s=SAVE_TIMEOUT_S)

    def reset_trims(self) -> None:
        self._ok("C R")


def hold_until_enter(hc: HandClient, prompt: str) -> None:
    """Enable the hand and keep it enabled until the builder presses Enter (docs/calibration.md). Send the pose first:
    E takes every servo straight to it, and after a stop the firmware refuses E until a new pose has been sent. A thread sends the heartbeat every 50 ms while input() waits, inside the
    firmware's 300 ms timeout, so a joint being crimped or measured stays held by its servo. If a heartbeat fails, the
    outputs go off within 300 ms: that is printed at once and raised after Enter, so a joint measured limp is not
    taken for one measured held. Ctrl-C sends X, so the outputs go off at once."""
    hc.enable()
    done = threading.Event()
    failed: list[Exception] = []

    def beat() -> None:
        while not done.wait(0.05):
            try:
                hc.heartbeat()
            except Exception as exc:  # any failure: the outputs go off and the joint is limp, so say so
                failed.append(exc)
                print(f"\nheartbeat failed ({exc}): the outputs are off and the joint is limp", flush=True)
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
            except (HandError, LinkError):
                pass
    if failed:
        raise failed[0]
