"""hand1 control app: per-joint sliders, gesture presets, saved poses and hand tracking.

Usage:
  uv run python app/main.py                 simulated hand (default)
  uv run python app/main.py --port PORT     real hand over USB serial
  uv run python app/main.py --camera 0      add webcam hand tracking (optional extras, decisions D6)
  uv run python app/main.py --test-mode     headless self-test against the simulated hand

The app sends the whole pose with P whenever a slider moves and a heartbeat (H) every
50 ms otherwise, well inside the firmware's 300 ms command timeout (decisions E3). If the
app stops, the hand turns its outputs off by itself.
"""

from __future__ import annotations

import argparse
import collections
import functools
import gc
import json
import math
import signal
import sys
import threading
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app import teleop  # noqa: E402
from app.client import (  # noqa: E402
    _SERIAL_ERRORS,
    HandClient,
    HandError,
    LinkError,
    ManualClock,
    SerialLink,
    SimLink,
    monotonic_ms,
)
from app.poses import PRESETS_FILE, PoseFileError, PoseStore, load_presets  # noqa: E402
from cad import kinematics as K  # noqa: E402
from cad import parameters as P  # noqa: E402

HEARTBEAT_MS = 50
QUERY_MS = 200
SETTLE_MS = 400  # long enough for a 100 deg move at 360 deg/s
ENABLE_NOTE = "Enable moved the hand at full servo speed to the slider pose"
STOP_NOTE = "The stop put the sliders back at the open pose; Enable sends the hand to the sliders"


# --- Headless test mode (acceptance check 7.6) ---------------------------------------
def _settle(hc: HandClient, clock: ManualClock, ms: int) -> None:
    for _ in range(ms // HEARTBEAT_MS):
        clock.advance(HEARTBEAT_MS)
        hc.heartbeat()


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _pulses_ok(link: SimLink) -> bool:
    pulses = link.sim.pulses
    return len(pulses) == len(P.JOINTS) and all(
        P.SERVO_PULSE_MIN_US <= u <= P.SERVO_PULSE_MAX_US for u in pulses.values()
    )


def run_test_mode(seed: int = 0, frames: int = 25) -> dict:
    """Drive the simulated hand through the presets and `frames` synthetic hand-tracking
    frames, then let the command timeout fire. Returns a report; report['ok'] is True only
    if every check passed."""
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise ValueError(f"frames must be an integer >= 1, got {K._preview(frames)}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be an integer >= 0, got {K._preview(seed)}")
    report: dict = {"checks": {}, "frames": frames, "seed": seed, "ok": False}
    checks = report["checks"]
    clock = ManualClock()
    link = SimLink(clock=clock)
    hc = HandClient(link)
    try:
        checks["version"] = hc.version().split()[0] == P.FIRMWARE_NAME
        hc.check_limits()
        checks["limits_match_parameters"] = True
        st = hc.query()
        checks["starts_with_outputs_off"] = not st.enabled and st.reason == "boot" and not link.sim.oe
        hc.enable()

        presets = load_presets()
        if "fist" not in presets:
            raise PoseFileError(f"{PRESETS_FILE}: missing required 'fist' preset")
        preset_err, pulses_ok = 0.0, True
        for q in presets.values():
            hc.set_pose(q)
            _settle(hc, clock, SETTLE_MS)
            st = hc.query()
            preset_err = max(preset_err, max(abs(st.targets[j.name] - q[j.name]) for j in P.JOINTS))
            pulses_ok &= _pulses_ok(link)
        checks["presets_reached"] = preset_err <= 0.011
        report["preset_max_error_deg"] = round(preset_err, 4)

        rng = np.random.default_rng(seed)
        worst, finite, within = 0.0, True, True
        for _ in range(frames):
            truth = {}
            for j in P.JOINTS:
                if j.name in teleop.ARM_JOINTS:
                    continue
                hi = min(j.hi, 70.0) if j.name.endswith("_mcp_flex") else j.hi  # abduction stays observable
                truth[j.name] = float(rng.uniform(j.lo, hi))
            lm = teleop.landmarks_from_pose(
                truth, scale=float(rng.uniform(0.002, 0.01)), rotation=_random_rotation(rng), offset=rng.normal(size=3)
            )
            q = teleop.retarget(lm)
            finite &= all(math.isfinite(v) for v in q.values())
            within &= all(j.lo <= q[j.name] <= j.hi for j in P.JOINTS)
            worst = max(worst, max(abs(q[n] - truth[n]) for n in truth))
            hc.set_pose(q)
            _settle(hc, clock, SETTLE_MS)
            st = hc.query()
            finite &= all(math.isfinite(v) for v in (*st.targets.values(), *st.estimates.values()))
            pulses_ok &= _pulses_ok(link)
        # Also verify high-flexion fist retargeting (hand1-firmware-app-2)
        fist = presets["fist"]
        q_fist = teleop.retarget(teleop.landmarks_from_pose(fist, scale=0.004), base=fist)
        checks["teleop_high_flex"] = all(abs(q_fist[f"{f}_pip_flex"] - fist[f"{f}_pip_flex"]) < 0.05 for f in P.FINGER_NAMES)
        checks["teleop_angles_finite"] = finite
        checks["teleop_angles_within_limits"] = within
        checks["teleop_round_trip"] = worst < 0.05
        checks["servo_pulses_in_range"] = pulses_ok
        report["teleop_max_error_deg"] = round(worst, 6)

        try:
            teleop.retarget(np.full((21, 3), np.nan))
            checks["bad_frame_rejected"] = False
        except ValueError:
            checks["bad_frame_rejected"] = True

        clock.advance(P.COMMAND_TIMEOUT_MS + 2 * P.CONTROL_PERIOD_MS)
        st = hc.query()
        checks["timeout_turns_outputs_off"] = (
            not st.enabled and st.reason == "timeout" and not link.sim.oe and not link.sim.pulses
        )
        checks["no_comm_drops"] = hc.drops == 0
    except (HandError, LinkError, ValueError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["drops"] = hc.drops
    report["ok"] = "error" not in report and bool(checks) and all(checks.values())
    return report


# --- GUI ---------------------------------------------------------------------------
_DETACHED_TB_HEADER = "Original traceback (frames detached to prevent Tk ref pinning):\n"
_EXC_TB_GET = BaseException.__traceback__.__get__
_EXC_TB_SET = BaseException.__traceback__.__set__
_EXC_CAUSE_GET = BaseException.__cause__.__get__
_EXC_CAUSE_SET = BaseException.__cause__.__set__
_EXC_CONTEXT_GET = BaseException.__context__.__get__
_EXC_CONTEXT_SET = BaseException.__context__.__set__
_EXC_SUPPRESS_CONTEXT_GET = BaseException.__suppress_context__.__get__
_EXC_SUPPRESS_CONTEXT_SET = BaseException.__suppress_context__.__set__
_EXC_DICT_GET = BaseException.__dict__["__dict__"].__get__
_EXC_GROUP_EXCS_GET = BaseExceptionGroup.exceptions.__get__
_TB_NEXT_GET = types.TracebackType.tb_next.__get__
_TB_NEXT_SET = types.TracebackType.tb_next.__set__
_TB_FRAME_GET = types.TracebackType.tb_frame.__get__
_FRAME_CLEAR = types.FrameType.clear
_SYS_LAST_ATTRS = ("last_exc", "last_value", "last_traceback", "last_type")
_MISSING = object()
_MAX_SNAPSHOT_EXCS = 4096
_MAX_SNAPSHOT_TBS = 16384
_EMPTY_FROZENSET: frozenset[int] = frozenset()
_GUI_PROTECTED = threading.local()


class _GuiEntrySnapshot:
    """Bounded, zero-hook entry snapshot of ``sys.last_*``, active ``sys.exc_info()``,
    and C-descriptor links of caller-owned exceptions/tracebacks before ``run_gui()``."""

    __slots__ = (
        "pre_last",
        "pre_exc_links",
        "pre_tb_links",
        "protected_ids",
        "refs",
    )

    def __init__(
        self,
        pre_last: dict[str, object],
        pre_exc_links: list[tuple[BaseException, object, object, object, bool]],
        pre_tb_links: list[tuple[types.TracebackType, object]],
        protected_ids: frozenset[int],
        refs: tuple[object, ...],
    ) -> None:
        self.pre_last = pre_last
        self.pre_exc_links = pre_exc_links
        self.pre_tb_links = pre_tb_links
        self.protected_ids = protected_ids
        self.refs = refs

    def clear(self) -> None:
        self.pre_last.clear()
        self.pre_exc_links.clear()
        self.pre_tb_links.clear()
        self.protected_ids = _EMPTY_FROZENSET
        self.refs = ()


def _has_any_sys_last() -> bool:
    return (
        hasattr(sys, "last_exc")
        or hasattr(sys, "last_value")
        or hasattr(sys, "last_traceback")
        or hasattr(sys, "last_type")
    )


def _get_protected_stack() -> list[_GuiEntrySnapshot]:
    stack = getattr(_GUI_PROTECTED, "stack", None)
    if stack is None:
        stack = []
        _GUI_PROTECTED.stack = stack
    return stack


def _push_protected_snapshot(snapshot: _GuiEntrySnapshot) -> tuple[_GuiEntrySnapshot, frozenset[int]]:
    stack = _get_protected_stack()
    prev_ids = getattr(_GUI_PROTECTED, "ids", _EMPTY_FROZENSET)
    if not snapshot.protected_ids:
        new_ids = prev_ids
    elif not prev_ids:
        new_ids = snapshot.protected_ids
    else:
        new_ids = prev_ids | snapshot.protected_ids
    guard = (snapshot, prev_ids)
    stack.append(snapshot)
    _GUI_PROTECTED.ids = new_ids
    return guard


def _pop_protected_snapshot(guard: tuple[_GuiEntrySnapshot, frozenset[int]]) -> None:
    snapshot, prev_ids = guard
    stack = getattr(_GUI_PROTECTED, "stack", None)
    try:
        if stack:
            if stack[-1] is snapshot:
                stack.pop()
            else:
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx] is snapshot:
                        del stack[idx]
                        break
    finally:
        _GUI_PROTECTED.ids = prev_ids
        snapshot.clear()


def _capture_entry_snapshot(
    *,
    include_sys_last: bool,
    inherit_enclosing: bool,
) -> _GuiEntrySnapshot:
    """Snapshot caller-owned exceptions/tracebacks and their current C-descriptor links
    using only C descriptors and ``id()`` (bounded, zero user hooks). Strong references are
    retained in ``refs`` until teardown finishes so no captured ``id()`` can be reused while
    protected (OPUS-R32-1, NEON-R32-1, NEON-R32-2, CARBON-R32-1, CARBON-R33-1, NEON-R33-1)."""
    pre_last = {attr: getattr(sys, attr, _MISSING) for attr in _SYS_LAST_ATTRS} if include_sys_last else {}
    _exc_type, active_exc, active_tb = sys.exc_info()
    exc_queue: collections.deque[BaseException] = collections.deque()
    tb_queue: collections.deque[types.TracebackType] = collections.deque()

    protected: set[int] = set()
    refs: list[object] = []
    pre_exc_links: list[tuple[BaseException, object, object, object, bool]] = []
    pre_tb_links: list[tuple[types.TracebackType, object]] = []

    def _record_exc(exc: BaseException) -> None:
        tb = _EXC_TB_GET(exc)
        cause = _EXC_CAUSE_GET(exc)
        context = _EXC_CONTEXT_GET(exc)
        suppress = _EXC_SUPPRESS_CONTEXT_GET(exc)
        pre_exc_links.append((exc, tb, cause, context, suppress))
        if type(tb) is types.TracebackType:
            tb_queue.append(tb)
        if cause is not None and issubclass(type(cause), BaseException):
            exc_queue.append(cause)
        if context is not None and issubclass(type(context), BaseException):
            exc_queue.append(context)
        if issubclass(type(exc), BaseExceptionGroup):
            sub = _EXC_GROUP_EXCS_GET(exc)
            if type(sub) is tuple:
                for child in sub:
                    if issubclass(type(child), BaseException):
                        exc_queue.append(child)

    def _record_tb(tb_node: types.TracebackType) -> None:
        nxt = _TB_NEXT_GET(tb_node)
        pre_tb_links.append((tb_node, nxt))
        if type(nxt) is types.TracebackType:
            tb_queue.append(nxt)

    # Inherit every exception/traceback already protected by active enclosing snapshots so
    # nested run_gui() always snapshots & restores links on every ID in _GUI_PROTECTED.ids
    # even when sys.last_* was deleted/overwritten or outer exc_info is inactive (CARBON-R33-1).
    if inherit_enclosing:
        enclosing = getattr(_GUI_PROTECTED, "stack", None)
        if enclosing:
            for prev_snap in enclosing:
                for prev_exc, _, _, _, _ in prev_snap.pre_exc_links:
                    exc_id = id(prev_exc)
                    if exc_id in protected:
                        continue
                    protected.add(exc_id)
                    refs.append(prev_exc)
                    _record_exc(prev_exc)
                for prev_tb, _ in prev_snap.pre_tb_links:
                    tb_id = id(prev_tb)
                    if tb_id in protected:
                        continue
                    protected.add(tb_id)
                    refs.append(prev_tb)
                    _record_tb(prev_tb)

    for val in pre_last.values():
        if val is _MISSING or val is None:
            continue
        if issubclass(type(val), BaseException):
            exc_queue.append(val)
        elif type(val) is types.TracebackType:
            tb_queue.append(val)
    if active_exc is not None and issubclass(type(active_exc), BaseException):
        exc_queue.append(active_exc)
    if type(active_tb) is types.TracebackType:
        tb_queue.append(active_tb)
    _exc_type = None
    active_exc = None
    active_tb = None

    exc_count = 0
    while exc_queue and exc_count < _MAX_SNAPSHOT_EXCS:
        exc = exc_queue.popleft()
        exc_id = id(exc)
        if exc_id in protected:
            exc = None
            continue
        protected.add(exc_id)
        refs.append(exc)
        exc_count += 1
        _record_exc(exc)
        exc = None

    tb_count = 0
    while tb_queue and tb_count < _MAX_SNAPSHOT_TBS:
        tb_node = tb_queue.popleft()
        tb_id = id(tb_node)
        if tb_id in protected:
            tb_node = None
            continue
        protected.add(tb_id)
        refs.append(tb_node)
        tb_count += 1
        _record_tb(tb_node)
        tb_node = None

    return _GuiEntrySnapshot(
        pre_last=pre_last,
        pre_exc_links=pre_exc_links,
        pre_tb_links=pre_tb_links,
        protected_ids=frozenset(protected) if protected else _EMPTY_FROZENSET,
        refs=tuple(refs),
    )


def _capture_gui_entry_snapshot() -> _GuiEntrySnapshot:
    return _capture_entry_snapshot(include_sys_last=True, inherit_enclosing=True)


def _effective_stop_ids(stop_ids: frozenset[int] | set[int] | None) -> frozenset[int] | set[int]:
    active = getattr(_GUI_PROTECTED, "ids", _EMPTY_FROZENSET)
    if not stop_ids or stop_ids is active:
        return active
    if not active:
        return stop_ids
    return active | stop_ids


def _clear_tb_frames(
    tb: types.TracebackType | None,
    *,
    stop_ids: frozenset[int] | set[int] | None = None,
) -> None:
    """Clear local references in finished traceback frames along *tb*, stopping
    immediately before any protected pre-session traceback node in *stop_ids* or
    ``_GUI_PROTECTED.ids`` (NEON-R32-1, CARBON-R32-1)."""
    effective_stop = _effective_stop_ids(stop_ids)
    cur = tb
    tb = None
    try:
        while type(cur) is types.TracebackType:
            if effective_stop and id(cur) in effective_stop:
                break
            frame = _TB_FRAME_GET(cur)
            try:
                _FRAME_CLEAR(frame)
            except RuntimeError:
                # Ignore frames that are still executing (matches traceback.clear_frames).
                pass
            finally:
                frame = None
            cur = _TB_NEXT_GET(cur)
    finally:
        cur = None


def _record_detached_tb_note(exc: BaseException, tb) -> None:
    """Preserve formatted traceback frames as a plain-string PEP 678 note before detaching
    __traceback__, prepending outer caller frames as the exception unwinds without adding
    duplicate notes, invoking user descriptors/overridden add_note or user __eq__/__hash__
    on non-exact-str __dict__ keys, failing on non-list __notes__, or pinning any frame/Tk
    references (OPUS-R26-2, NEON-R27-2, CARBON-R27-3, OPUS-R31-4)."""
    exc_dict = None
    notes = None
    k = None
    v = None
    try:
        tb_text = "".join(traceback.format_tb(tb))
        if not tb_text:
            return
        exc_dict = _EXC_DICT_GET(exc)
        if type(exc_dict) is not dict:
            return
        has_notes = False
        has_non_exact_str_key = False
        for k, v in dict.items(exc_dict):
            if type(k) is str:
                if k == "__notes__":
                    has_notes = True
                    notes = v
            else:
                has_non_exact_str_key = True
        k = None
        v = None
        if not has_notes:
            if has_non_exact_str_key:
                # dict.__setitem__(exc_dict, "__notes__", ...) probes hash-colliding keys via
                # user __eq__ whenever a non-exact-str key is present; skip adding a note
                # rather than invoking user hooks (OPUS-R31-4).
                return
            dict.__setitem__(exc_dict, "__notes__", [_DETACHED_TB_HEADER + tb_text])
            return
        if type(notes) is not list:
            return
        for idx, note in enumerate(notes):
            if type(note) is str and note.startswith(_DETACHED_TB_HEADER):
                existing = note[len(_DETACHED_TB_HEADER) :]
                if tb_text not in existing:
                    notes[idx] = _DETACHED_TB_HEADER + tb_text + existing
                return
        notes.append(_DETACHED_TB_HEADER + tb_text)
    except Exception:  # noqa: BLE001
        return
    finally:
        exc = None
        tb = None
        exc_dict = None
        notes = None
        k = None
        v = None


def _clear_exc_frames(
    exc: BaseException | None,
    *,
    preserve_tb: bool = True,
    stop_ids: frozenset[int] | set[int] | None = None,
) -> None:
    """Clear local references in finished traceback frames and detach __traceback__ on *exc*
    (recursively across __cause__, __context__, and BaseExceptionGroup.exceptions using C
    descriptors so custom properties never run) so propagating exceptions can never pin
    Tk/widget/Variable/TkappObject/App instances or CPython frame->f_funcobj closures
    (e.g. tkinter.Misc.after.<locals>.callit) across threads (CARBON-R24-1, NEON-R24-1,
    NEON-R24-2, OPUS-R24-1, NEON-R25-2, CARBON-R25-3, NEON-R27-2, CARBON-R27-3, CARBON-R28-3).
    Stops immediately before any pre-existing caller exception or traceback node whose ``id()``
    is in *stop_ids* or the active thread-local ``_GUI_PROTECTED.ids`` (CARBON-R32-1).
    When *preserve_tb* is True, formatted frame text is preserved via PEP 678 __notes__
    before detaching __traceback__ (OPUS-R26-2). If interrupted (e.g. KeyboardInterrupt during
    traceback.format_tb disk reads), remaining reachable non-protected exceptions are drained
    in memory with preserve_tb=False so no chained or grouped session exception retains live
    frames."""
    effective_stop = _effective_stop_ids(stop_ids)
    stack: list[BaseException] = []
    if exc is not None and issubclass(type(exc), BaseException):
        stack.append(exc)
    seen: set[int] = set()
    cur: BaseException | None = None

    def _push_children(node: BaseException) -> None:
        cause = _EXC_CAUSE_GET(node)
        if cause is not None and issubclass(type(cause), BaseException):
            stack.append(cause)
        context = _EXC_CONTEXT_GET(node)
        if context is not None and issubclass(type(context), BaseException):
            stack.append(context)
        if issubclass(type(node), BaseExceptionGroup):
            sub = _EXC_GROUP_EXCS_GET(node)
            if type(sub) is tuple:
                for child in sub:
                    if issubclass(type(child), BaseException):
                        stack.append(child)

    def _detach_tb(node: BaseException) -> None:
        node_tb = _EXC_TB_GET(node)
        if node_tb is not None:
            try:
                _clear_tb_frames(node_tb, stop_ids=effective_stop)
            finally:
                _EXC_TB_SET(node, None)
                node_tb = None

    try:
        while stack:
            cur = stack.pop()
            obj_id = id(cur)
            if obj_id in seen or (effective_stop and obj_id in effective_stop):
                cur = None
                continue
            seen.add(obj_id)
            _push_children(cur)
            tb = _EXC_TB_GET(cur)
            if tb is not None:
                try:
                    if preserve_tb:
                        _record_detached_tb_note(cur, tb)
                except BaseException as note_exc:
                    # Detach note_exc's own traceback frames (which hold parameter `tb`
                    # -> frame->f_funcobj -> App/Tk) and queue its children before re-raising.
                    if not (effective_stop and id(note_exc) in effective_stop):
                        _detach_tb(note_exc)
                        _push_children(note_exc)
                    raise
                finally:
                    try:
                        _clear_tb_frames(tb, stop_ids=effective_stop)
                    finally:
                        _EXC_TB_SET(cur, None)
                        tb = None
            cur = None
    finally:
        if cur is not None:
            cur_id = id(cur)
            if not (effective_stop and cur_id in effective_stop):
                seen.add(cur_id)
                _push_children(cur)
                _detach_tb(cur)
            cur = None
        rem: BaseException | None = None
        while stack:
            rem = stack.pop()
            rem_id = id(rem)
            if rem_id in seen or (effective_stop and rem_id in effective_stop):
                rem = None
                continue
            seen.add(rem_id)
            _push_children(rem)
            _detach_tb(rem)
            rem = None
        exc = None


def _enter_app_exc_guard() -> tuple[_GuiEntrySnapshot, frozenset[int]] | None:
    """Capture a lightweight entry stop-set on direct or in-callback ``App`` entry points
    when an active ``sys.exc_info()`` exception/traceback (or ``sys.last_*`` outside
    ``run_gui()``) is not already protected, with zero allocations on the common path
    (NEON-R33-1, CARBON-R33-2)."""
    active_stack = getattr(_GUI_PROTECTED, "stack", None)
    active_ids = getattr(_GUI_PROTECTED, "ids", _EMPTY_FROZENSET)
    _exc_type, active_exc, active_tb = sys.exc_info()
    need_exc = (active_exc is not None and id(active_exc) not in active_ids) or (
        active_tb is not None and id(active_tb) not in active_ids
    )
    include_sys_last = (not active_stack) and _has_any_sys_last()
    _exc_type = None
    active_exc = None
    active_tb = None
    if not need_exc and not include_sys_last:
        return None
    snapshot = _capture_entry_snapshot(include_sys_last=include_sys_last, inherit_enclosing=False)
    if not snapshot.protected_ids:
        snapshot.clear()
        return None
    return _push_protected_snapshot(snapshot)


def _restore_app_exc_guard(
    guard: tuple[_GuiEntrySnapshot, frozenset[int]] | None,
    exc: BaseException,
) -> None:
    if guard is not None:
        _restore_protected_links(guard[0])
    active_stack = getattr(_GUI_PROTECTED, "stack", None)
    if active_stack:
        exc_id = id(exc)
        for snap in reversed(active_stack):
            if exc_id in snap.protected_ids:
                if guard is None or snap is not guard[0]:
                    _restore_protected_links(snap)
                break


def _clear_app_exc(fn):
    """Wrap App methods/properties so any escaping BaseException drops bound self/args first
    and detaches its traceback (preserving formatted frame text via PEP 678 note) before
    unwinding, preventing direct callers that destroy root without app.close() from pinning
    App -> root -> TkappObject across threads while protecting active caller exceptions
    (CARBON-R25-3, NEON-R26-2, OPUS-R26-2, NEON-R27-2, CARBON-R27-3, NEON-R33-1, CARBON-R33-2)."""

    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        guard = _enter_app_exc_guard()
        try:
            try:
                return fn(*args, **kwargs)
            except BaseException as exc:
                args = ()
                kwargs = {}
                try:
                    _clear_exc_frames(exc)
                finally:
                    args = ()
                    kwargs = {}
                    _restore_app_exc_guard(guard, exc)
                raise
        finally:
            if guard is not None:
                _pop_protected_snapshot(guard)
                guard = None

    _wrapped._clears_app_exc = True  # type: ignore[attr-defined]
    return _wrapped


def _destroy_tk_root(root) -> None:
    """Destroy *root*, tolerating already-gone TclError/Exception and retrying once if a
    BaseException (e.g. a second SIGINT) interrupts teardown mid-destroy so Tcl commands and
    ``tkinter._default_root`` are still cleaned up on the GUI thread before re-raising
    (NEON-R33-2)."""
    try:
        try:
            root.destroy()
        except Exception:  # noqa: BLE001, S110 - tkinter.TclError: the window is already gone
            pass
        except BaseException as exc:
            try:
                _clear_exc_frames(exc)
            finally:
                try:
                    root.destroy()
                except Exception:  # noqa: BLE001, S110
                    pass
                except BaseException as retry_exc:  # noqa: BLE001 - original exc is re-raised after cleanup
                    _clear_exc_frames(retry_exc)
            raise
    finally:
        root = None


def _import_tk():
    """Import tkinter together with tkinter.ttk so partial Tk installations fail cleanly
    before any tk.Tk() window is created (NEON-R25-3)."""
    try:
        import tkinter as tk
        from tkinter import ttk
    except ImportError as exc:
        detail = _format_cli_error(exc)
        raise RuntimeError(
            f"GUI/Tk unavailable ({detail}; install Tk support, e.g. python-tk / python3-tk, "
            "or use a uv-managed Python); use --test-mode for a headless self-test"
        ) from exc
    return tk, ttk


def _restore_snapshot_state(snapshot: _GuiEntrySnapshot, *, restore_sys_last: bool) -> None:
    """Restore any in-place mutated C-descriptor links on pre-existing caller exceptions and
    tracebacks (and optionally all four ``sys.last_*`` attributes atomically) back to their
    exact entry state, clearing frames on only newly created session exceptions/tracebacks
    (O(1) per entry slot/link, zero user hooks, stopping at ``protected_ids``; OPUS-R32-1,
    NEON-R32-1, NEON-R32-2, CARBON-R32-1, CARBON-R33-1, OPUS-R33-2)."""
    pre_last = snapshot.pre_last
    pre_exc_links = snapshot.pre_exc_links
    pre_tb_links = snapshot.pre_tb_links
    if not restore_sys_last and not pre_exc_links and not pre_tb_links:
        return
    protected_ids = _effective_stop_ids(snapshot.protected_ids)
    changed: list[object] = []

    def _restore_state() -> None:
        if restore_sys_last:
            # 1. Atomically restore all four sys.last_* attributes to their exact entry state
            #    so a torn post-mortem triple (e.g. last_type without last_value) is never left.
            for attr in _SYS_LAST_ATTRS:
                pre_val = pre_last.get(attr, _MISSING)
                cur = getattr(sys, attr, _MISSING)
                if cur is pre_val:
                    cur = None
                    pre_val = None
                    continue
                if cur is not _MISSING:
                    changed.append(cur)
                cur = None
                if pre_val is _MISSING:
                    try:
                        delattr(sys, attr)
                    except AttributeError:
                        pass
                else:
                    setattr(sys, attr, pre_val)
                pre_val = None

        # 2. Restore any in-place mutated C-descriptor links (__traceback__, __cause__,
        #    __context__, __suppress_context__) on pre-existing caller exceptions.
        for exc, pre_tb, pre_cause, pre_context, pre_suppress in pre_exc_links:
            cur_tb = _EXC_TB_GET(exc)
            if cur_tb is not pre_tb:
                if type(cur_tb) is types.TracebackType and id(cur_tb) not in protected_ids:
                    changed.append(cur_tb)
                cur_tb = None
                _EXC_TB_SET(exc, pre_tb)
            else:
                cur_tb = None

            cur_cause = _EXC_CAUSE_GET(exc)
            if cur_cause is not pre_cause:
                if (
                    cur_cause is not None
                    and issubclass(type(cur_cause), BaseException)
                    and id(cur_cause) not in protected_ids
                ):
                    changed.append(cur_cause)
                cur_cause = None
                _EXC_CAUSE_SET(exc, pre_cause)
                _EXC_SUPPRESS_CONTEXT_SET(exc, pre_suppress)
            else:
                cur_cause = None
                if _EXC_SUPPRESS_CONTEXT_GET(exc) is not pre_suppress:
                    _EXC_SUPPRESS_CONTEXT_SET(exc, pre_suppress)

            cur_context = _EXC_CONTEXT_GET(exc)
            if cur_context is not pre_context:
                if (
                    cur_context is not None
                    and issubclass(type(cur_context), BaseException)
                    and id(cur_context) not in protected_ids
                ):
                    changed.append(cur_context)
                cur_context = None
                _EXC_CONTEXT_SET(exc, pre_context)
            else:
                cur_context = None
            exc = None

        # 3. Restore any in-place mutated tb_next links on pre-existing caller tracebacks.
        mutated_tbs: list[tuple[types.TracebackType, object]] = []
        for tb_node, pre_next in pre_tb_links:
            cur_next = _TB_NEXT_GET(tb_node)
            if cur_next is pre_next:
                cur_next = None
                continue
            if type(cur_next) is types.TracebackType and id(cur_next) not in protected_ids:
                changed.append(cur_next)
            cur_next = None
            mutated_tbs.append((tb_node, pre_next))
        if mutated_tbs:
            for tb_node, _ in mutated_tbs:
                _TB_NEXT_SET(tb_node, None)
            for tb_node, pre_next in mutated_tbs:
                _TB_NEXT_SET(tb_node, pre_next)
            mutated_tbs.clear()

    def _drain_changed() -> None:
        while changed:
            val = changed.pop()
            try:
                if protected_ids and id(val) in protected_ids:
                    continue
                if issubclass(type(val), BaseException):
                    _clear_exc_frames(val, preserve_tb=False, stop_ids=protected_ids)
                elif type(val) is types.TracebackType:
                    _clear_tb_frames(val, stop_ids=protected_ids)
            finally:
                val = None

    try:
        _restore_state()
        _drain_changed()
    finally:
        try:
            _restore_state()
        finally:
            _drain_changed()


def _restore_protected_links(snapshot: _GuiEntrySnapshot) -> None:
    _restore_snapshot_state(snapshot, restore_sys_last=False)


def _clear_session_sys_last(snapshot: _GuiEntrySnapshot) -> None:
    _restore_snapshot_state(snapshot, restore_sys_last=True)


class App:
    def __init__(
        self,
        root,
        hc: HandClient,
        link,
        camera: int | None = None,
        store: PoseStore | None = None,
    ):
        self.root = None
        self.tk = None
        self.vis = None
        self.hc, self.link = hc, link
        self._tick_after_id: str | None = None
        self.vars: dict[str, object] = {}
        self.view = None
        self.status = None
        self.canvas = None
        self.estimate_label = None
        self.listbox = None
        self._status_label = None
        self._save_var = None
        self._save_prompt = None
        self._save_entry = None
        self._save_ok_btn = None
        self._save_cancel_btn = None
        self._pending_save_pose: dict[str, float] | None = None
        self._camera_stop = threading.Event()
        self._camera_thread: threading.Thread | None = None
        guard = _enter_app_exc_guard()
        try:
            try:
                tk, ttk = _import_tk()
                from app import visualizer

                self.tk = tk
                self.vis = visualizer
                self._init_ui(root, tk, ttk, visualizer, camera, store)
            except BaseException as exc:
                try:
                    self._camera_stop.set()
                    self._cancel_tick()
                    self._clear_tk_refs()
                finally:
                    root = None
                    self = None
                    try:
                        _clear_exc_frames(exc)
                    finally:
                        _restore_app_exc_guard(guard, exc)
                raise
        finally:
            if guard is not None:
                _pop_protected_snapshot(guard)
                guard = None

    @_clear_app_exc
    def _init_ui(self, root, tk, ttk, visualizer, camera: int | None, store: PoseStore | None) -> None:
        self.store = store or PoseStore()
        home = K.home_pose()
        self.presets = load_presets()
        self.root = root
        self.pose = dict(home)
        self.shown = dict(home)
        self.dirty = True
        self.closing = False
        self._teleop_lock = threading.Lock()
        self._teleop_pose: dict[str, float] | None = None
        self._teleop_gen = 0
        self._camera_error: str | None = None
        self._hand_base = {n: home[n] for n in teleop.hand_joints()}
        self.teleop_filter = teleop.TeleopFilter()
        self.teleop_filter.reset(self._hand_base)
        self.last_query = 0
        self.view = tk.StringVar(master=root, value="iso")
        self.status = tk.StringVar(master=root, value="outputs off: press Enable")
        self.note = ""  # shown with the status
        self.action_error = ""  # persistent error from Enable / Save / Delete / Load (hand1-firmware-app-3)
        self.tick_error = ""  # transient error from background P / H / Q ticks
        self.camera_error = ""  # persistent error from camera thread
        self.was_enabled = False  # the outputs are on, as far as the app knows: set by Enable and by each status query
        self.stop_pending = False  # STOP pressed and X not yet taken: nothing that keeps the hand on goes out

        left = ttk.Frame(root, padding=6)
        left.grid(row=0, column=0, sticky="ns")
        for i, j in enumerate(P.JOINTS):
            ttk.Label(left, text=f"{j.code} {j.name}").grid(row=i, column=0, sticky="w")
            var = tk.DoubleVar(master=root, value=j.home)
            tk.Scale(
                left,
                from_=j.lo,
                to=j.hi,
                orient="horizontal",
                resolution=0.5,
                length=220,
                variable=var,
                command=lambda v, n=j.name: self.on_slider(n, float(v)),
            ).grid(row=i, column=1)
            self.vars[j.name] = var

        mid = ttk.Frame(root, padding=6)
        mid.grid(row=0, column=1, sticky="nsew")
        self.canvas = tk.Canvas(mid, width=420, height=640, background="white", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.estimate_label = ttk.Label(
            mid,
            text="Estimate, not measured: each joint moving towards its target at its servo's no-load speed. "
            "Nothing senses where the hand is, so a blocked joint is drawn where it was sent.",
            wraplength=420,
        )
        self.estimate_label.pack()
        views = ttk.Frame(mid)
        views.pack()
        for v in visualizer.VIEWS:
            ttk.Radiobutton(views, text=v, value=v, variable=self.view, command=self.redraw).pack(side="left")

        right = ttk.Frame(root, padding=6)
        right.grid(row=0, column=2, sticky="ns")
        ttk.Button(right, text="Enable", command=self.enable).pack(fill="x")
        ttk.Button(right, text="STOP", command=self.stop).pack(fill="x", pady=(0, 8))
        ttk.Label(right, text="Gestures").pack(anchor="w")
        for name in self.presets:
            ttk.Button(right, text=name, command=lambda n=name: self.apply(self.presets[n])).pack(fill="x")
        ttk.Label(right, text="Saved poses").pack(anchor="w", pady=(8, 0))
        self.listbox = tk.Listbox(right, height=8)
        self.listbox.pack(fill="x")
        row = ttk.Frame(right)
        row.pack(fill="x")
        for text, cmd in (("Save", self.save_pose), ("Load", self.load_pose), ("Delete", self.delete_pose)):
            ttk.Button(row, text=text, command=cmd).pack(side="left", expand=True, fill="x")
        self._save_var = tk.StringVar(master=root, value="")
        self._save_prompt = ttk.Frame(right)
        ttk.Label(self._save_prompt, text="Pose name:").pack(anchor="w")
        self._save_entry = ttk.Entry(self._save_prompt, textvariable=self._save_var)
        self._save_entry.pack(fill="x")
        self._save_entry.bind("<Return>", self._on_save_return)
        self._save_entry.bind("<Escape>", self._on_save_escape)
        save_btns = ttk.Frame(self._save_prompt)
        save_btns.pack(fill="x", pady=(2, 0))
        self._save_ok_btn = ttk.Button(save_btns, text="OK", command=self.commit_save_pose)
        self._save_ok_btn.pack(side="left", expand=True, fill="x")
        self._save_cancel_btn = ttk.Button(save_btns, text="Cancel", command=self.cancel_save_pose)
        self._save_cancel_btn.pack(side="left", expand=True, fill="x")
        self._status_label = ttk.Label(right, textvariable=self.status, wraplength=200, justify="left")
        self._status_label.pack(anchor="w", pady=(8, 0))
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        self.refresh_list()
        self.redraw()
        self._tick_after_id = root.after(HEARTBEAT_MS, self.tick)
        if camera is not None:
            self._camera_thread = threading.Thread(target=self.camera_loop, args=(camera,), daemon=True)
            self._camera_thread.start()

    @property
    @_clear_app_exc
    def teleop_pose(self) -> dict[str, float] | None:
        with self._teleop_lock:
            return None if self._teleop_pose is None else dict(self._teleop_pose)

    @teleop_pose.setter
    @_clear_app_exc
    def teleop_pose(self, value: dict[str, float] | None) -> None:
        with self._teleop_lock:
            self._teleop_pose = None if value is None else dict(value)

    @_clear_app_exc
    def _clear_teleop(self) -> None:
        with self._teleop_lock:
            self._teleop_pose = None
            self._teleop_gen += 1
            self.teleop_filter.reset(self._hand_base)

    @_clear_app_exc
    def _compose_status(self, base: str) -> str:
        parts = [p for p in (base, self.note, self.action_error, self.tick_error, self.camera_error) if p]
        return ". ".join(parts)

    @_clear_app_exc
    def _set_status(self, text: str) -> None:
        if getattr(self, "status", None) is not None:
            self.status.set(text)

    @_clear_app_exc
    def _cancel_tick(self) -> None:
        after_id = getattr(self, "_tick_after_id", None)
        self._tick_after_id = None
        root = getattr(self, "root", None)
        try:
            if after_id is not None and root is not None:
                try:
                    root.after_cancel(after_id)
                except Exception:  # noqa: BLE001, S110 - tkinter.TclError: timer already fired or window gone
                    pass
        finally:
            root = None
            self = None

    @_clear_app_exc
    def _clear_tk_refs(self) -> None:
        """Break all App -> Tkapp/widget/variable references on the Tk creator thread so a slow
        _camera_thread outliving join(timeout=0.5) can never deallocate TkappObject off-thread
        (CARBON-R23-1)."""
        self._tick_after_id = None
        self._pending_save_pose = None
        if isinstance(getattr(self, "vars", None), dict):
            self.vars.clear()
        self.view = None
        self.status = None
        self.canvas = None
        self.listbox = None
        self.estimate_label = None
        self._status_label = None
        self._save_var = None
        self._save_prompt = None
        self._save_entry = None
        self._save_ok_btn = None
        self._save_cancel_btn = None
        self.root = None

    @_clear_app_exc
    def call(self, fn, ok_msg: str | None = None, *, action: bool = False):
        try:
            result = fn()
        except (HandError, LinkError) as exc:
            msg = f"error: {exc}"
            if action:
                self.action_error = msg
            else:
                self.tick_error = msg
            self._set_status(self._compose_status(""))
            return None
        if action:
            self.action_error = ""
        else:
            self.tick_error = ""
        if ok_msg:
            self._set_status(self._compose_status(ok_msg))
        return result

    @_clear_app_exc
    def on_slider(self, name: str, value: float) -> None:
        self.pose[name] = value
        if name in self._hand_base:
            with self._teleop_lock:
                self._hand_base[name] = value
                self._teleop_pose = None
                self._teleop_gen += 1
                self.teleop_filter.reset(self._hand_base)
        self.dirty = True
        self.clear_stop_note()

    @_clear_app_exc
    def apply(self, pose) -> None:
        q = K.clamp(pose)
        self.pose = dict(q)
        for n, v in q.items():
            if n in self.vars:
                self.vars[n].set(v)
        with self._teleop_lock:
            for n in teleop.hand_joints():
                self._hand_base[n] = q[n]
            self._teleop_pose = None
            self._teleop_gen += 1
            self.teleop_filter.reset(self._hand_base)
        self.dirty = True
        self.clear_stop_note()

    @_clear_app_exc
    def _apply_hand(self, pose) -> None:
        """Apply only the tracked hand joints so wrist/roll slider drags are never overwritten (hand1-firmware-app-4)."""
        hand_names = teleop.hand_joints()
        merged = dict(self.pose)
        for n in hand_names:
            if n in pose:
                merged[n] = pose[n]
        q = K.clamp(merged)
        for n in hand_names:
            self.pose[n] = q[n]
            if n in self.vars:
                self.vars[n].set(q[n])
        with self._teleop_lock:
            for n in hand_names:
                self._hand_base[n] = q[n]
        self.dirty = True
        self.clear_stop_note()

    @_clear_app_exc
    def clear_stop_note(self) -> None:
        # "the sliders are back at the open pose" stops being true once the operator picks another pose
        if self.note == STOP_NOTE:
            self.note = ""

    @_clear_app_exc
    def enable(self) -> None:
        if self.stop_pending:  # P would feed the hand's timeout while a STOP has not got through (hand1-code-3 F2)
            self._set_status(self._compose_status("STOP not confirmed: Enable waits until the hand takes the stop"))
            return

        def go() -> None:
            self._clear_teleop()  # discard any pre-enable or in-flight camera frame before going live (hand1-firmware-app-4)
            try:
                if self.was_enabled:
                    # Query real hardware state before sending anything else: an unpolled (<200 ms) rail/board/timeout
                    # stop must release sliders back to open pose instead of clearing need_pose_ with the stopped grasp
                    # (CARBON-R18-1).
                    st = self.hc.query()
                    if not st.enabled:
                        self.release()
                already_on = self.was_enabled
                if not already_on:
                    # E from off goes to the last pose sent: the sliders, never the pose at the last stop.
                    # Never send P before E when Q confirmed enabled (already_on=True): if a timeout, rail, or board
                    # stop fires between Q and E, need_pose_ stays true on the firmware so E is atomically refused and
                    # releases sliders to home instead of snapping unslewed into the stopped grasp (NEON-R19-1).
                    self.hc.set_pose(self.pose)
                    self.dirty = False
                try:
                    self.hc.enable()
                except LinkError:
                    # E may have reached the hand with only its reply lost: count the outputs on, so a stop it reports
                    # before the next query still opens the sliders (hand1-code-3 F2)
                    self.was_enabled = True
                    raise
                except HandError as exc:
                    if exc.refused:
                        if self.was_enabled:
                            # An explicit firmware E refusal while outputs were thought on (e.g. rail/board fault
                            # detected inside E, or a stop between Q and E leaving need_pose_ set) guarantees outputs
                            # are now off: release sliders to open pose immediately (CARBON-R18-1, NEON-R19-1).
                            # Pre-enable refusals (was_enabled=False) keep sliders intact.
                            self.release()
                    else:
                        # A truncated/NUL-poisoned/garbled reply to E happens after the Pico may already have energized
                        # outputs: count outputs on so webcam-disconnect auto-stop and fault slider release stay armed
                        # (CARBON-R10-1).
                        self.was_enabled = True
                    raise
                self.note = ENABLE_NOTE
                # On from now, not from the next status query, so a stop the hand reports before that query still puts the
                # sliders back at the open pose (review 2026-12-02, C18).
                self.was_enabled = True
                self.stop_pending = False
                if already_on and self.dirty:
                    self.hc.set_pose(self.pose)
                    self.dirty = False
            finally:
                self._clear_teleop()  # discard any frame delivered during set_pose()/enable() even on LinkError (NEON-6)

        self.call(go, "outputs on", action=True)

    @_clear_app_exc
    def stop(self) -> None:
        self.action_error = ""
        self.stop_pending = True
        self.release()
        self.send_stop()

    @_clear_app_exc
    def send_stop(self) -> None:
        """Send X until the hand takes it. Until then tick() sends no P and no H, the commands that keep the hand on, so
        the firmware's timeout turns the outputs off even if X never gets through (review 2026-12-02, C18)."""
        try:
            self.hc.stop()
        except (HandError, LinkError) as exc:
            self._set_status(
                self._compose_status(
                    f"STOP not confirmed ({exc}): sending only X, so the hand turns its outputs off by itself within "
                    f"{P.COMMAND_TIMEOUT_MS} ms"
                )
            )
            return
        self.stop_pending = False
        # A query between a lost X and this one may have marked the outputs on: they are off now, and a frame tracked
        # before the stop must not replace the open pose (Neon re-check 2026-12-02, hand1-code-3 F1).
        self.was_enabled = False
        self._clear_teleop()
        self._set_status(self._compose_status("stopped: outputs off"))

    @_clear_app_exc
    def release(self) -> None:
        # after any stop the next Enable must open the hand, never jump back into the grasp it was stopped in
        self.was_enabled = False
        self._close_save_prompt(clear_teleop=False, ignore_tk_errors=True)
        self._clear_teleop()  # a camera frame from before the stop must not replace the open pose
        self.apply(K.home_pose())
        self.note = STOP_NOTE

    @_clear_app_exc
    def tick(self) -> None:
        try:
            self._cancel_tick()
            if self.closing:
                return
            try:
                self.step()
            except BaseException as exc:
                _clear_exc_frames(exc)
                raise
            finally:  # an error in one tick must not end the heartbeat, the status or the STOP retries
                if not self.closing and self.root is not None:
                    try:
                        self._tick_after_id = self.root.after(HEARTBEAT_MS, self.tick)
                    except BaseException as exc:
                        _clear_exc_frames(exc)
                        raise
        finally:
            self = None

    @_clear_app_exc
    def step(self) -> None:
        with self._teleop_lock:
            pose, self._teleop_pose = self._teleop_pose, None
            cam_err, self._camera_error = self._camera_error, None
        if cam_err is not None:
            self.camera_error = cam_err
            pose = None
            if self.was_enabled and not self.stop_pending:
                # Mid-session camera failure/disconnect while outputs are on: stop and de-energize the hand
                # immediately instead of letting 50 ms H heartbeats hold the last tracked grasp (CARBON-R4-1).
                self.action_error = ""
                self.stop_pending = True
                self.release()
            else:
                self._set_status(self._compose_status(""))
        if pose is not None and self.was_enabled and not self.stop_pending and self._pending_save_pose is None:
            # Hand tracking moves only the 15 hand sliders while outputs are on and pauses while naming a saved
            # pose, so Enable always sends the sliders, tracked poses slew cleanly, wrist/roll sliders are never
            # stomped, and the energized hand stays still while typing a pose name (review 2026-12-02, C18;
            # hand1-firmware-app-4; NEON-R26-1; OPUS-R26-3).
            self._apply_hand(pose)
        self.link.poll()
        sent = True
        if self.stop_pending:
            self.send_stop()
        elif self.dirty:
            sent = self.call(lambda: self.hc.set_pose(self.pose)) is not None
            if sent:
                self.dirty = False  # a P that did not get through is sent again next tick (review 2026-12-02, M18)
        else:
            sent = self.call(lambda: self.hc.heartbeat() or True) is not None  # H returns nothing
        now = monotonic_ms()
        # A tick whose command was lost skips its query, so the next command is not held up past the hand's timeout
        # by two lost replies in a row (Neon re-check 2026-12-02, hand1-code-5 F1).
        if sent and now - self.last_query >= QUERY_MS:
            self.last_query = now
            if self.stop_pending:  # keep the STOP warning up: a failed query must not replace it (hand1-code-3 F3)
                try:
                    st = self.hc.query()
                except (HandError, LinkError):
                    st = None
            else:
                st = self.call(self.hc.query)
            if st is not None:
                self.shown = st.estimates
                if self.was_enabled and not st.enabled:  # the hand stopped itself (timeout, fault)
                    self.release()
                if not st.enabled:
                    self.stop_pending = False  # already off: nothing left to stop
                if not self.stop_pending:  # on while a STOP is unconfirmed says nothing new (hand1-code-3 F1)
                    self.was_enabled = st.enabled
                state = "on" if st.enabled else f"off ({st.reason})"
                if self.stop_pending:
                    state += ", STOP not confirmed: sending only X"
                self._set_status(self._compose_status(f"outputs {state}; comm drops {self.hc.drops}"))
                self.redraw()

    @_clear_app_exc
    def redraw(self) -> None:
        if self.canvas is not None and self.view is not None:
            self.vis.draw(self.canvas, self.shown, self.view.get())

    @_clear_app_exc
    def refresh_list(self) -> None:
        if self.listbox is None:
            return
        self.listbox.delete(0, "end")
        for name in self.store.names():
            self.listbox.insert("end", name)

    @_clear_app_exc
    def selected(self) -> str | None:
        if self.listbox is None:
            return None
        sel = self.listbox.curselection()
        return self.listbox.get(sel[0]) if sel else None

    @_clear_app_exc
    def _close_save_prompt(self, *, clear_teleop: bool = True, ignore_tk_errors: bool = False) -> None:
        was_open = getattr(self, "_pending_save_pose", None) is not None
        self._pending_save_pose = None
        tcl_error = getattr(getattr(self, "tk", None), "TclError", ())
        try:
            save_var = getattr(self, "_save_var", None)
            if save_var is not None:
                save_var.set("")
            save_prompt = getattr(self, "_save_prompt", None)
            if save_prompt is not None:
                save_prompt.pack_forget()
        except BaseException as exc:
            if ignore_tk_errors and tcl_error and isinstance(exc, tcl_error):
                pass
            elif tcl_error and isinstance(exc, tcl_error) and self.closing:
                pass
            else:
                raise
        finally:
            if clear_teleop and was_open and hasattr(self, "_teleop_lock"):
                self._clear_teleop()

    @_clear_app_exc
    def _persist_pose(self, name: str | None, pose: dict[str, float]) -> None:
        if self.closing or not name or not name.strip():
            return
        try:
            self.store.save(name, pose)
        except (ValueError, OSError) as exc:
            self.action_error = f"pose not saved: {exc}"
            self._set_status(self._compose_status(""))
            return
        self.action_error = ""
        self.refresh_list()

    @_clear_app_exc
    def _on_save_return(self, _event=None) -> str:
        self.commit_save_pose()
        return "break"

    @_clear_app_exc
    def _on_save_escape(self, _event=None) -> str:
        self.cancel_save_pose()
        return "break"

    @_clear_app_exc
    def save_pose(self, name: str | None = None) -> None:
        """Open the non-modal inline pose-name prompt (zero grab_set() / wait_window()) and
        snapshot the current pose. Live teleop tracking pauses while the prompt is open so
        energized servos stay still while naming a pose, and the GUI STOP button stays
        immediately clickable at all times (NEON-R26-1, OPUS-R26-3)."""
        if self.root is None or self.closing:
            return
        if name is not None:
            self._persist_pose(name, dict(self.pose))
            return
        tcl_error = getattr(getattr(self, "tk", None), "TclError", ())
        if getattr(self, "_pending_save_pose", None) is not None:
            try:
                if self._save_entry is not None:
                    self._save_entry.focus_set()
            except BaseException as exc:
                if tcl_error and isinstance(exc, tcl_error) and self.closing:
                    return
                raise
            return
        self._pending_save_pose = dict(self.pose)
        if hasattr(self, "_teleop_lock"):
            self._clear_teleop()
        try:
            if self._save_var is not None:
                self._save_var.set("")
            if self._save_prompt is not None:
                pack_kw: dict[str, object] = {"fill": "x", "pady": (4, 0)}
                if self._status_label is not None:
                    pack_kw["before"] = self._status_label
                self._save_prompt.pack(**pack_kw)
            if self._save_entry is not None:
                self._save_entry.focus_set()
        except BaseException as exc:
            self._pending_save_pose = None
            if self._save_prompt is not None:
                try:
                    self._save_prompt.pack_forget()
                except Exception:  # noqa: BLE001, S110
                    pass
            if tcl_error and isinstance(exc, tcl_error) and self.closing:
                return
            raise

    @_clear_app_exc
    def commit_save_pose(self) -> None:
        """Save the pose snapshotted when Save was clicked under the name in the inline prompt,
        then close the prompt and resume live teleop tracking."""
        pose = getattr(self, "_pending_save_pose", None)
        if pose is None:
            return
        if self.closing:
            self._close_save_prompt()
            return
        tcl_error = getattr(getattr(self, "tk", None), "TclError", ())
        try:
            name = self._save_var.get() if self._save_var is not None else ""
        except BaseException as exc:
            self._close_save_prompt(ignore_tk_errors=True)
            if tcl_error and isinstance(exc, tcl_error) and self.closing:
                return
            raise
        self._close_save_prompt()
        self._persist_pose(name, pose)

    @_clear_app_exc
    def cancel_save_pose(self) -> None:
        """Cancel the inline Save-pose prompt without saving and resume live teleop tracking."""
        self._close_save_prompt()

    @_clear_app_exc
    def load_pose(self) -> None:
        name = self.selected()
        if name is not None:
            try:
                pose = self.store.get(name)
            except KeyError:
                self.action_error = f"pose not found: {name}"
                self._set_status(self._compose_status(""))
                return
            self.action_error = ""
            self.apply(pose)

    @_clear_app_exc
    def delete_pose(self) -> None:
        name = self.selected()
        if name is not None:
            try:
                self.store.delete(name)
            except (KeyError, OSError) as exc:
                self.action_error = f"pose not deleted: {exc}"
                self._set_status(self._compose_status(""))
                return
            self.action_error = ""
            self.refresh_list()

    @_clear_app_exc
    def camera_loop(self, camera: int) -> None:
        try:
            for lm in teleop.camera_landmarks(camera, stop=self._camera_stop):
                if self.closing or self._camera_stop.is_set():
                    break
                with self._teleop_lock:
                    gen = self._teleop_gen
                    base = dict(self._hand_base)
                try:
                    raw = teleop.retarget(lm, base=base)
                except ValueError:
                    continue  # keep the last good pose
                with self._teleop_lock:
                    if self._teleop_gen != gen or self.closing or self._camera_stop.is_set():
                        continue
                    filtered = self.teleop_filter.update(raw)
                    self._teleop_pose = {n: filtered[n] for n in teleop.hand_joints()}
        except RuntimeError as exc:
            with self._teleop_lock:
                self._teleop_pose = None
                if not self.closing and not self._camera_stop.is_set():
                    self._camera_error = f"camera: {str(exc).strip() or type(exc).__name__}"
        except Exception as exc:  # noqa: BLE001 - cv2.error, AttributeError (mediapipe API), driver errors (NEON-6)
            with self._teleop_lock:
                self._teleop_pose = None
                if not self.closing and not self._camera_stop.is_set():
                    msg = str(exc).strip()
                    detail = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
                    self._camera_error = f"camera: {detail}"

    @_clear_app_exc
    def close(self) -> None:
        try:
            if self.closing:
                return
            self.closing = True
            self._camera_stop.set()
            try:
                try:
                    self.hc.stop()
                except (HandError, LinkError, *_SERIAL_ERRORS):
                    pass
            finally:
                try:
                    self.link.close()
                except (LinkError, *_SERIAL_ERRORS):
                    pass
                finally:
                    try:
                        if self._camera_thread is not None and self._camera_thread is not threading.current_thread():
                            self._camera_thread.join(timeout=0.5)
                    finally:
                        try:
                            self._cancel_tick()
                            if self.root is not None:
                                _destroy_tk_root(self.root)
                        finally:
                            self._clear_tk_refs()
        finally:
            self = None


def run_gui(hc: HandClient, link, title: str, camera: int | None = None) -> int:
    """Open the Tk control window and run its event loop until closed or interrupted.

    Teardown contract (GUI-thread finalization & O(1) ``sys.last_*`` identity snapshot):
    - A custom ``report_callback_exception`` prints Tk callback tracebacks directly to
      ``sys.stderr`` and clears their frames without writing ``sys.last_*``.
    - Any ``BaseException`` escaping ``run_gui()`` or an ``App`` method has its session
      traceback frames cleared and detached (preserving formatted frame text via PEP 678
      ``__notes__``), while stopping before pre-existing caller-owned exceptions and
      tracebacks captured on entry (``sys.last_*`` and active ``sys.exc_info()``).
    - On entry, ``run_gui()`` snapshots strong references to
      ``sys.{last_exc, last_value, last_traceback, last_type}``, active ``sys.exc_info()``,
      and C-descriptor links (``__traceback__``, ``__cause__``, ``__context__``,
      ``__suppress_context__``, ``tb_next``) of pre-existing caller exceptions/tracebacks
      (preventing address reuse during the session). On teardown on the GUI thread, all four
      ``sys.last_*`` attributes and any in-place mutated links on pre-existing caller
      exceptions/tracebacks are atomically restored to their exact entry state, and frames on
      newly created session exceptions/tracebacks are cleared via pure ``is`` / ``id()``
      checks (zero user hooks, zero raw pointer reads, zero heap scanning).
    - All local Tk/App references are released and ``gc.collect()`` runs on the GUI thread
      before ``run_gui()`` returns so Tk/Tcl objects created during the session finalize on
      the GUI thread."""
    snapshot = _capture_gui_entry_snapshot()
    guard: tuple[_GuiEntrySnapshot, frozenset[int]] | None = None
    unwound_exc = False
    try:
        guard = _push_protected_snapshot(snapshot)
        return _run_gui_body(hc, link, title, camera, snapshot)
    except BaseException as exc:
        unwound_exc = True
        try:
            _clear_exc_frames(exc, stop_ids=_GUI_PROTECTED.ids)
        finally:
            if id(exc) in _GUI_PROTECTED.ids:
                _restore_protected_links(snapshot)
        raise
    finally:
        if guard is not None:
            _pop_protected_snapshot(guard)
            guard = None
        else:
            snapshot.clear()
        snapshot = None
        if unwound_exc:
            gc.collect()


def _run_gui_body(
    hc: HandClient,
    link,
    title: str,
    camera: int | None,
    snapshot: _GuiEntrySnapshot,
) -> int:
    tk, _ttk = _import_tk()

    is_main = threading.current_thread() is threading.main_thread()
    prev_sigint = signal.getsignal(signal.SIGINT) if is_main else None
    root = None
    app: App | None = None
    tk_interp = None
    _unwind_toplevels = None
    _report_callback_exception = None
    fallback_closed = False
    escaping_box: list[BaseException] = []

    def _teardown() -> None:
        nonlocal fallback_closed
        if app is not None:
            app.close()
            return
        if fallback_closed:
            return
        fallback_closed = True
        try:
            try:
                try:
                    hc.stop()
                except Exception:  # noqa: BLE001, S110
                    pass
            finally:
                try:
                    if link is not None:
                        link.close()
                except (LinkError, *_SERIAL_ERRORS):
                    pass
                finally:
                    if root is not None:
                        _destroy_tk_root(root)
        except BaseException as exc:
            _clear_exc_frames(exc)
            raise

    try:
        try:
            root = tk.Tk()
            if is_main:
                # Tk 9 on macOS installs a C-level SIGINT handler (Tcl_Exit(1)) in TkpInit that bypasses Python's
                # KeyboardInterrupt / finally teardown; restore default_int_handler (or keep SIG_IGN if ignored)
                # so Ctrl-C sends X and closes the port cleanly, then restore prev_sigint in finally (DEEP-H1FW-M7, NEON-R19-4).
                signal.signal(
                    signal.SIGINT,
                    signal.SIG_IGN if prev_sigint == signal.SIG_IGN else signal.default_int_handler,
                )
            interrupted = False
            tk_interp = getattr(root, "tk", None)
            if tk_interp is not None and hasattr(tk_interp, "eval"):
                # On Python 3.12 + macOS Tk 9, SIGINT delivered on entry to tkinter.CallWrapper.__call__ raises
                # KeyboardInterrupt before CallWrapper's try/except, bypassing report_callback_exception: _tkinter
                # records errorInCmd=1 and returns TCL_ERROR with an empty message to Tcl, which invokes interp
                # bgerror while a nested `tkwait window` on any child Toplevel otherwise
                # stays blocked forever. Unwinding child Toplevels (never root itself inside a callback, which
                # frees Tcl_Interp under active AfterProc on Tk 9) exits tkwait immediately so mainloop raises
                # KeyboardInterrupt and finally sends X, closes link, and destroys root (CARBON-R19-1).
                tk_interp.eval(
                    """
set _hand1_orig_bgerror [interp bgerror {}]
proc _hand1_unwind_toplevels {parent} {
    foreach w [winfo children $parent] {
        if {[winfo exists $w]} {
            _hand1_unwind_toplevels $w
            if {[winfo exists $w] && [winfo toplevel $w] eq $w} {
                catch {destroy $w}
            }
        }
    }
}
proc _hand1_bgerror {msg opts} {
    global _hand1_orig_bgerror
    if {$msg eq ""} {
        _hand1_unwind_toplevels .
        return
    }
    if {[llength $_hand1_orig_bgerror] > 0} {
        uplevel #0 [list {*}$_hand1_orig_bgerror $msg $opts]
    }
}
interp bgerror {} _hand1_bgerror
"""
                )

            def _unwind_toplevels() -> None:
                if tk_interp is not None and hasattr(tk_interp, "eval"):
                    try:
                        tk_interp.eval("_hand1_unwind_toplevels .")
                    except Exception:  # noqa: BLE001, S110
                        pass

            def _report_callback_exception(exc, val, tb) -> None:
                nonlocal interrupted
                try:
                    if isinstance(exc, type) and issubclass(exc, KeyboardInterrupt):
                        interrupted = True
                        # Destroy child modal Toplevels (unblocking tkwait window without destroying root mid-callback)
                        # and quit mainloop so finally below sends X, closes link, and destroys root safely (DEEP-H1FW-M7, CARBON-R19-1).
                        _unwind_toplevels()
                        try:
                            root.quit()
                        except Exception:  # noqa: BLE001, S110
                            pass
                        return
                    if interrupted:
                        return
                    # Format and print directly to sys.stderr instead of calling tk.Tk.report_callback_exception,
                    # which writes sys.last_exc/sys.last_value/sys.last_traceback pinning CallWrapper/Misc.mainloop/
                    # callit.__closure__ -> root -> TkappObject past run_gui() (NEON-R25-1, CARBON-R25-1, OPUS-R25-1).
                    if sys.stderr is not None:
                        try:
                            print("Exception in Tkinter callback", file=sys.stderr)
                            traceback.print_exception(exc, val, tb, file=sys.stderr)
                        except (OSError, ValueError):
                            pass
                finally:
                    try:
                        _clear_exc_frames(val, preserve_tb=False)
                    finally:
                        try:
                            if type(tb) is types.TracebackType:
                                _clear_tb_frames(tb)
                        finally:
                            try:
                                if snapshot is not None:
                                    _restore_protected_links(snapshot)
                            finally:
                                exc = None
                                val = None
                                tb = None

            root.report_callback_exception = _report_callback_exception
            root.title(title)
            app = App(root, hc, link, camera)
            root.protocol("WM_DELETE_WINDOW", app.close)
            try:
                root.mainloop()
            except KeyboardInterrupt as kb_exc:
                _clear_exc_frames(kb_exc)
                interrupted = True
            if interrupted:
                raise KeyboardInterrupt
        except BaseException as body_exc:  # noqa: BLE001 - parked in escaping_box and re-raised after finally
            # Detach traceback frames on any escaping Tk/App exception before finally runs
            # gc.collect() so root/App references finalize strictly on the GUI thread.
            _clear_exc_frames(body_exc)
            escaping_box.append(body_exc)
            body_exc = None
    finally:  # Ctrl-C or an error during App() or Tk still sends X, closes link, destroys root, restores sys.last_* & entry links in O(1), breaks Tk closure cycles, runs gc.collect() on the GUI thread, and restores SIGINT
        try:
            try:
                _teardown()
            finally:
                try:
                    _clear_session_sys_last(snapshot)
                finally:
                    try:
                        if isinstance(getattr(root, "__dict__", None), dict):
                            root.__dict__.pop("report_callback_exception", None)
                    finally:
                        _unwind_toplevels = None
                        _report_callback_exception = None
                        _teardown = None
                        app = None
                        root = None
                        tk_interp = None
                        snapshot = None  # type: ignore[assignment]
                        gc.collect()
        finally:
            if is_main and prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
    if escaping_box:
        raise escaping_box.pop()
    return 0


def _non_empty_port(raw: str) -> str:
    if not raw or not raw.strip() or not raw.isprintable() or any(ord(c) < 0x20 or ord(c) == 0x7F for c in raw):
        raise argparse.ArgumentTypeError(f"port must be a non-empty serial device path, got {K._preview(raw)}")
    return raw


def _non_negative_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {K._preview(raw)}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {K._preview(raw)}")
    return value


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {K._preview(raw)}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {K._preview(raw)}")
    return value


_MAX_CAMERA_INDEX = 0x7FFFFFFF  # C signed 32-bit int passed to cv2.VideoCapture (CARBON-R17-2)


def _camera_index(raw: str) -> int:
    value = _non_negative_int(raw)
    if value > _MAX_CAMERA_INDEX:
        raise argparse.ArgumentTypeError(f"must be <= {_MAX_CAMERA_INDEX}, got {K._preview(raw)}")
    return value


def main(argv: list[str] | None = None) -> int:
    fw_name = P.FIRMWARE_NAME
    ap = argparse.ArgumentParser(prog=fw_name, description="hand1 control app")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--sim", action="store_true", help="drive the simulated hand (default)")
    src.add_argument("--port", type=_non_empty_port, help="serial port of the hand1 Pico, e.g. /dev/cu.usbmodem1101")
    ap.add_argument("--camera", type=_camera_index, help="webcam index for hand tracking (needs opencv-python and mediapipe)")
    ap.add_argument("--test-mode", action="store_true", help="headless self-test against the simulated hand")
    ap.add_argument("--frames", type=_positive_int, default=None, help="hand-tracking frames in test mode (>= 1, default: 25)")
    ap.add_argument("--seed", type=_non_negative_int, default=None, help="random seed for test mode (>= 0, default: 0)")
    args = ap.parse_args(argv)
    if args.test_mode:
        if args.port is not None or args.camera is not None:
            ap.error("--test-mode runs against the simulated hand only and cannot be combined with --port or --camera")
        frames = 25 if args.frames is None else args.frames
        seed = 0 if args.seed is None else args.seed
        report = run_test_mode(seed, frames)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    if args.frames is not None or args.seed is not None:
        ap.error("--frames and --seed require --test-mode")
    if args.port is not None:
        link, title = SerialLink(args.port), f"{fw_name} - {args.port}"
    else:
        link, title = SimLink(), f"{fw_name} - simulated hand"
    hc = HandClient(link)
    try:
        hc.check_limits()
        return run_gui(hc, link, title, args.camera)
    finally:
        try:
            link.close()  # a refused limit check or a window that did not open still frees the serial port
        except (LinkError, *_SERIAL_ERRORS):
            pass


def _cli_tcl_errors() -> tuple[type[BaseException], ...]:
    errs: list[type[BaseException]] = []
    for mod_name in ("tkinter", "_tkinter"):
        mod = sys.modules.get(mod_name)
        err = getattr(mod, "TclError", None)
        if isinstance(err, type) and issubclass(err, Exception) and err not in errs:
            errs.append(err)
    return tuple(errs)


def _format_cli_error(exc: BaseException) -> str:
    detail = " ".join(part.strip() for part in str(exc).splitlines() if part.strip())
    return detail or type(exc).__name__


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except _cli_tcl_errors() as exc:
        detail = _format_cli_error(exc)
        hint = "use --test-mode for a headless self-test"
        if "display" not in detail.lower():
            hint = f"GUI/Tk unavailable; {hint}"
        print(f"{P.FIRMWARE_NAME}: error: {detail} ({hint})", file=sys.stderr, flush=True)
        raise SystemExit(1) from None
    except (LinkError, HandError, ValueError, RuntimeError, OSError) as exc:
        print(f"{P.FIRMWARE_NAME}: error: {_format_cli_error(exc)}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None
