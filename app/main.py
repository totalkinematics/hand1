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
import gc
import json
import math
import signal
import sys
import threading
import traceback
import types
import weakref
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
    _validate_port,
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
_EXC_TB_GET = BaseException.__traceback__.__get__
_EXC_CAUSE_GET = BaseException.__cause__.__get__
_EXC_CONTEXT_GET = BaseException.__context__.__get__
_EXC_GROUP_EXCS_GET = BaseExceptionGroup.exceptions.__get__
_TB_NEXT_GET = types.TracebackType.tb_next.__get__
_TB_FRAME_GET = types.TracebackType.tb_frame.__get__
_FRAME_CLEAR = types.FrameType.clear
_SYS_LAST_ATTRS = ("last_exc", "last_value", "last_traceback", "last_type")
_MISSING = object()
_MAX_STOP_EXCS = 4096
_MAX_STOP_TBS = 16384


def _snapshot_caller_exc_ids(
    pre_last: dict[str, object],
) -> tuple[frozenset[int], list[object]]:
    """Collect read-only identity stop-set (with strong refs preventing id reuse) of
    pre-existing caller exceptions and tracebacks in *pre_last* and active ``sys.exc_info()``
    using only C descriptors (zero user hooks)."""
    _exc_type, active_exc, active_tb = sys.exc_info()
    exc_queue: collections.deque[BaseException] = collections.deque()
    tb_queue: collections.deque[types.TracebackType] = collections.deque()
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
    _exc_type = active_exc = active_tb = None

    seen_excs: set[int] = set()
    tb_ids: set[int] = set()
    refs: list[object] = []
    exc_count = 0
    while exc_queue and exc_count < _MAX_STOP_EXCS:
        exc = exc_queue.popleft()
        exc_id = id(exc)
        if exc_id in seen_excs:
            continue
        seen_excs.add(exc_id)
        refs.append(exc)
        exc_count += 1
        tb = _EXC_TB_GET(exc)
        if type(tb) is types.TracebackType:
            tb_queue.append(tb)
        cause = _EXC_CAUSE_GET(exc)
        if cause is not None and issubclass(type(cause), BaseException):
            exc_queue.append(cause)
        context = _EXC_CONTEXT_GET(exc)
        if context is not None and issubclass(type(context), BaseException):
            exc_queue.append(context)
        if issubclass(type(exc), BaseExceptionGroup):
            sub = _EXC_GROUP_EXCS_GET(exc)
            if type(sub) is tuple:
                for child in sub:
                    if issubclass(type(child), BaseException):
                        exc_queue.append(child)
    tb_count = 0
    while tb_queue and tb_count < _MAX_STOP_TBS:
        tb_node = tb_queue.popleft()
        tb_id = id(tb_node)
        if tb_id in tb_ids:
            continue
        tb_ids.add(tb_id)
        refs.append(tb_node)
        tb_count += 1
        nxt = _TB_NEXT_GET(tb_node)
        if type(nxt) is types.TracebackType:
            tb_queue.append(nxt)
    return frozenset(tb_ids), refs


def _clear_tb_locals(tb: types.TracebackType | None, stop_ids: frozenset[int] = frozenset()) -> None:
    """Clear local references in finished traceback frames along *tb* without detaching
    ``__traceback__``, stopping before any pre-existing caller node in *stop_ids*."""
    cur = tb
    tb = None
    try:
        while type(cur) is types.TracebackType:
            if stop_ids and id(cur) in stop_ids:
                break
            frame = _TB_FRAME_GET(cur)
            try:
                _FRAME_CLEAR(frame)
            except RuntimeError:
                pass
            finally:
                frame = None
            cur = _TB_NEXT_GET(cur)
    finally:
        cur = None


def _clear_exc_locals(exc: BaseException | None, stop_ids: frozenset[int] = frozenset()) -> None:
    """Clear finished-frame locals across *exc*, ``__cause__``, ``__context__``, and
    ``BaseExceptionGroup.exceptions`` using C descriptors (zero user hooks), keeping
    ``__traceback__`` chains intact and stopping before pre-existing caller traceback frames."""
    stack: list[BaseException] = []
    if exc is not None and issubclass(type(exc), BaseException):
        stack.append(exc)
    seen: set[int] = set()
    cur: BaseException | None = None
    try:
        while stack:
            cur = stack.pop()
            obj_id = id(cur)
            if obj_id in seen:
                cur = None
                continue
            seen.add(obj_id)
            tb = _EXC_TB_GET(cur)
            if type(tb) is types.TracebackType:
                try:
                    _clear_tb_locals(tb, stop_ids)
                finally:
                    tb = None
            cause = _EXC_CAUSE_GET(cur)
            if cause is not None and issubclass(type(cause), BaseException):
                stack.append(cause)
            context = _EXC_CONTEXT_GET(cur)
            if context is not None and issubclass(type(context), BaseException):
                stack.append(context)
            if issubclass(type(cur), BaseExceptionGroup):
                sub = _EXC_GROUP_EXCS_GET(cur)
                if type(sub) is tuple:
                    for child in sub:
                        if issubclass(type(child), BaseException):
                            stack.append(child)
            cur = None
    finally:
        cur = None
        exc = None


def _scrub_exc(exc: BaseException | None, stop_ids: frozenset[int] | None) -> None:
    """Clear finished-frame locals on *exc*: when *stop_ids* was snapshotted, walk full
    exception chains stopping before pre-existing caller tracebacks; when *stop_ids* is
    ``None`` (line-1 interrupt before snapshot), clear only *exc*'s own traceback frames
    so pre-existing caller ``sys.exc_info()`` locals reachable via ``__context__`` are
    never wiped (NEON-R42-6)."""
    if exc is None or not issubclass(type(exc), BaseException):
        return
    if stop_ids is not None:
        _clear_exc_locals(exc, stop_ids)
    else:
        tb = _EXC_TB_GET(exc)
        if type(tb) is types.TracebackType:
            try:
                _clear_tb_locals(tb)
            finally:
                tb = None
    exc = None


def _restore_sys_last(pre_last: dict[str, object]) -> None:
    """Atomically restore all four ``sys.last_*`` attributes to their exact entry state
    using pure identity checks (O(1), zero user hooks)."""
    for attr in _SYS_LAST_ATTRS:
        pre_val = pre_last.get(attr, _MISSING)
        if getattr(sys, attr, _MISSING) is not pre_val:
            if pre_val is _MISSING:
                try:
                    delattr(sys, attr)
                except AttributeError:
                    pass
            else:
                setattr(sys, attr, pre_val)


def _raise_detached_tcl_error(*_args: object, **_kwargs: object) -> None:
    tk_mod = sys.modules.get("tkinter")
    tcl_err = getattr(tk_mod, "TclError", RuntimeError)
    raise tcl_err("application has been destroyed")


class _DetachedTk:
    """Inert sentinel stored in ``widget.__dict__['tk']`` after Tk teardown.
    Holds no ``_tkinter.TkappType`` reference (preventing off-thread ``Tcl_AsyncDelete``)
    and raises ``tkinter.TclError`` on Tcl interpreter calls so stdlib ``after()`` /
    ``Misc.destroy()`` ``except TclError:`` guards stay silent instead of printing
    ``AttributeError: 'NoneType' object has no attribute 'deletecommand'``."""

    __slots__ = ()

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return "<detached Tk interpreter>"

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _raise_detached_tcl_error


_DETACHED_TK = _DetachedTk()


class _DetachedMaster:
    """Inert sentinel stored in ``widget.__dict__['master']`` after Tk widget detachment.
    Holds zero ``TkappObject`` or widget references while exposing an empty read-only
    ``children`` mapping, ``master = None`` (so ``Misc._root()`` terminates cleanly), and a
    safe ``report_callback_exception`` (so an exception escaping a detached widget's callback
    never raises ``AttributeError``, mutates ``sys.last_*``, or poisons ``errorInCmd``)
    (CARBON-R43-2, NEON-R43-5, NEON-R44-7)."""

    __slots__ = ()
    master: None = None
    children: types.MappingProxyType[str, object] = types.MappingProxyType({})

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return "<detached Tk master>"

    def report_callback_exception(self, exc, val, tb) -> None:
        stops = getattr(val, "_hand1_stop_ids", frozenset())
        try:
            if sys.stderr is not None:
                try:
                    print("Exception in Tkinter callback", file=sys.stderr)
                    traceback.print_exception(exc, val, tb, file=sys.stderr)
                except (OSError, ValueError):
                    pass
        finally:
            try:
                _clear_exc_locals(val, stops)
            finally:
                try:
                    if type(tb) is types.TracebackType:
                        _clear_tb_locals(tb, stops)
                finally:
                    exc = val = tb = stops = None


_DETACHED_MASTER = _DetachedMaster()


def _is_live_tkapp(obj: object) -> bool:
    return obj is not None and obj is not _DETACHED_TK


def _needs_root_teardown(root: object, destroyed: bool) -> bool:
    if root is None:
        return False
    tk_attr = getattr(root, "tk", _MISSING)
    return (not destroyed) if tk_attr is _MISSING else _is_live_tkapp(tk_attr)


def _is_root_destroy_in_progress(root: object) -> bool:
    """Return True if *root* is currently mid-``<Destroy>`` inside Tcl
    (``bind <w> <Destroy>`` succeeds while ``winfo exists <w>`` is false),
    distinguishing an active ``<Destroy>`` callback from both a live window
    and a completed raw Tcl ``destroy .``."""
    try:
        root_dict = getattr(root, "__dict__", None)
        root_tk = root_dict.get("tk") if type(root_dict) is dict else getattr(root, "tk", None)
        if not _is_live_tkapp(root_tk):
            return False
        w_path = getattr(root, "_w", ".")
        try:
            root_tk.call("bind", w_path, "<Destroy>")
            return not root_tk.getboolean(root_tk.call("winfo", "exists", w_path))
        except Exception:  # noqa: BLE001
            return False
    finally:
        root = root_dict = root_tk = None


def _quit_tk_root(root: object) -> None:
    """Best-effort quit of *root*'s Tk event loop via live ``root.tk.quit()`` (or ``root.quit()``)."""
    try:
        rtk: object = None
        quit_fn: object = None
        if root is None:
            return
        try:
            rtk = getattr(root, "tk", None)
            if _is_live_tkapp(rtk):
                rtk.quit()
            else:
                quit_fn = getattr(root, "quit", None)
                if callable(quit_fn):
                    quit_fn()
        except Exception:  # noqa: BLE001, S110
            pass
    finally:
        rtk = quit_fn = root = None


def _delete_post_destroy_binding(
    root: object,
    tag: str | None,
    cmd: str | None,
    *,
    trace_target: str | None = None,
    exec_trace: bool = False,
    remove_tag: bool = False,
) -> None:
    """Remove post-destroy Tcl command/execution trace (on *trace_target*) or trailing ``<Destroy>``
    bindtag *tag* (optionally from ``root.bindtags()``) and delete its Tcl command *cmd*
    from *root* without holding ``TkappObject`` in locals."""
    try:
        root_dict: object = None
        root_tk: object = None
        root_cmds: object = None
        top_root: object = None
        if remove_tag and tag and callable(getattr(root, "bindtags", None)):
            try:
                tags = root.bindtags()
                if tag in tags:
                    root.bindtags(tuple(t for t in tags if t != tag))
            except Exception:  # noqa: BLE001, S110
                pass
        root_dict = getattr(root, "__dict__", None)
        root_tk = root_dict.get("tk") if type(root_dict) is dict else getattr(root, "tk", None)
        if _is_live_tkapp(root_tk):
            if trace_target and cmd:
                if exec_trace:
                    try:
                        root_tk.call("trace", "remove", "execution", trace_target, "leave", cmd)
                    except Exception:  # noqa: BLE001, S110
                        pass
                try:
                    root_tk.call("trace", "remove", "command", trace_target, "delete", cmd)
                except Exception:  # noqa: BLE001, S110
                    pass
            if tag:
                try:
                    root_tk.call("bind", tag, "<Destroy>", "")
                except Exception:  # noqa: BLE001, S110
                    pass
            if cmd:
                tkapp_box: list[object] = [root_tk]
                try:
                    _delete_tcl_commands([cmd], tkapp_box)
                finally:
                    tkapp_box.clear()
                if callable(getattr(root, "_root", None)):
                    try:
                        top_root = root._root()
                    except Exception:  # noqa: BLE001
                        top_root = None
                for owner in (root, top_root if top_root is not root else None):
                    if owner is None:
                        continue
                    root_cmds = getattr(owner, "_tclCommands", None)
                    if isinstance(root_cmds, list):
                        try:
                            root_cmds.remove(cmd)
                        except ValueError:
                            pass
    finally:
        root = root_dict = root_tk = root_cmds = top_root = owner = None


def _run_post_destroy(
    event: object,
    app_ref: weakref.ReferenceType[object],
    root_ref: weakref.ReferenceType[object],
    tag: str | None,
    detach_box: list[bool],
    cmd_box: list[str | None],
    *,
    trace_target: str | None = None,
    exec_trace: bool = False,
    trace_args: tuple[object, ...] = (),
) -> None:
    """Post-destroy handler running synchronously on the GUI thread AFTER every ``<Destroy>``
    binding on ``root`` (via Tcl ``trace add command ::destroy delete`` on ``.`` roots, plus
    ``trace add execution ::destroy leave`` on non-``.`` roots such as ``tk.Toplevel``, or
    trailing ``<Destroy>`` bindtag fallback when ``::destroy`` is absent). Always fires even
    when a ``<Destroy>`` handler returns ``'break'`` or raises ``SystemExit``, skips nested
    unrelated/re-entrant ``::destroy`` invocations while ``root`` is still mid-``<Destroy>``,
    ensures ``App._on_root_destroy()`` runs if a pre-App ``<Destroy>`` skipped it, drains
    pending Tk exceptions before detaching ``root.tk`` when ``app.close()`` ran during
    ``<Destroy>``, and deletes its own Tcl traces/command cleanly (CARBON-R41-1, NEON-R41-3,
    CARBON-R42-1, NEON-R42-5, NEON-R43-5, CARBON-R43-2, NEON-R44-3, NEON-R44-4)."""
    try:
        root: object = None
        app: object = None
        root_dict: object = None
        root_tk: object = None
        root = root_ref()
        if root is None or (event is not None and getattr(event, "widget", None) is not root):
            return
        if exec_trace:
            root_dict = getattr(root, "__dict__", None)
            root_tk = root_dict.get("tk") if type(root_dict) is dict else getattr(root, "tk", None)
            if _is_live_tkapp(root_tk):
                w_path = getattr(root, "_w", ".")
                if len(trace_args) >= 4 and trace_args[3] == "leave":
                    try:
                        cmd_words = root_tk.splitlist(trace_args[0])
                    except Exception:  # noqa: BLE001
                        cmd_words = ()
                    if cmd_words and not any(
                        p == "." or p == w_path or w_path.startswith(f"{p}.") for p in cmd_words[1:]
                    ):
                        return
                try:
                    if root_tk.getboolean(root_tk.call("winfo", "exists", w_path)):
                        return
                except Exception:  # noqa: BLE001, S110 - interpreter/window already gone
                    pass
                if _is_root_destroy_in_progress(root):
                    return
            root_dict = root_tk = None
        app = app_ref()
        cmd = cmd_box[0] if cmd_box else None
        detach = bool(detach_box[0]) if detach_box else False
        if detach_box:
            detach_box[0] = False
        if cmd_box:
            cmd_box[0] = None
        try:
            if app is not None and not getattr(app, "_root_destroyed", False):
                _try_ignore(lambda: app._on_root_destroy(event=None))  # type: ignore[union-attr]
        finally:
            if app is not None:
                app._post_destroy_tag = None  # type: ignore[attr-defined]
                app._post_destroy_cmd = None  # type: ignore[attr-defined]
                app._post_destroy_trace_target = None  # type: ignore[attr-defined]
                app._post_destroy_exec_trace = False  # type: ignore[attr-defined]
            if detach:
                _delete_post_destroy_binding(root, tag, None)
                if app is not None:
                    app._owned_root = None  # type: ignore[attr-defined]
                try:
                    _drain_tk_pending_exc(root)
                finally:
                    try:
                        if cmd:
                            _delete_post_destroy_binding(
                                root, None, cmd, trace_target=trace_target, exec_trace=exec_trace
                            )
                    finally:
                        _detach_tk_widgets([root])
            else:
                _delete_post_destroy_binding(root, tag, cmd, trace_target=trace_target, exec_trace=exec_trace)
                if not exec_trace and trace_target == "::destroy":
                    _cleanup_destroyed_root(root, None, None)
    finally:
        root = app = event = root_dict = root_tk = trace_args = None  # type: ignore[assignment]


def _teardown_app_root(app: object, root: object, owned: list[object] | tuple[object, ...] = ()) -> None:
    destroyed = bool(getattr(app, "_root_destroyed", False))
    if not _needs_root_teardown(root, destroyed):
        return
    has_cd = hasattr(app, "_close_depth")
    cd_inc = False
    try:
        if has_cd:
            app._close_depth += 1  # type: ignore[attr-defined]
            cd_inc = True
        if _is_root_destroy_in_progress(root):
            app._root_destroyed = True  # type: ignore[attr-defined]
            detach_box = getattr(app, "_detach_after_destroy_box", None)
            if isinstance(detach_box, list) and detach_box:
                detach_box[0] = True
            post_cmd = getattr(app, "_post_destroy_cmd", None)
            _cleanup_destroyed_root(
                root,
                None,
                getattr(app, "_pre_existing_children", None),
                skip_cmds=(post_cmd,) if post_cmd else (),
            )
            if owned:
                _detach_tk_widgets(list(owned))
        elif not destroyed:
            try:
                if _destroy_tk_root(root, owned):
                    app._root_destroyed = True  # type: ignore[attr-defined]
            except BaseException:
                if not _needs_root_teardown(root, False):
                    app._root_destroyed = True  # type: ignore[attr-defined]
                raise
        else:
            try:
                _drain_tk_pending_exc(root)
            finally:
                _detach_tk_widgets([root, *owned])
    finally:
        if cd_inc:
            app._close_depth -= 1  # type: ignore[attr-defined]


_TERM_SIGNALS = tuple(s for s in (getattr(signal, n, None) for n in ("SIGINT", "SIGTERM", "SIGHUP")) if s is not None)
_DEFER_STACK: list[_DeferSignals] = []


def _deliver_signal(sig_num: int, target_map: dict[int, object] | None) -> None:
    """Deliver *sig_num* according to its restored disposition in *target_map*."""
    disp = target_map.get(sig_num) if target_map is not None else None
    if disp == signal.SIG_IGN:
        return
    if callable(disp):
        frame: object = None
        try:
            frame = sys._getframe(2)
        except ValueError:
            pass
        try:
            disp(sig_num, frame)
        finally:
            frame = None
    elif sig_num == signal.SIGINT:
        raise KeyboardInterrupt
    else:
        raise SystemExit(128 + sig_num)


def _make_gui_signal_handler(
    session_sig: list[int | None],
    root_ref_box: list[weakref.ReferenceType[object] | None],
):
    """Build a record-only main-thread signal handler for ``run_gui()`` that records the first
    received OS signal and requests ``root.quit()`` without raising asynchronously mid-session
    or mid-teardown (OPUS-R41-2)."""

    def _gui_signal_handler(signum: int, _frame: object) -> None:
        if session_sig[0] is None:
            session_sig[0] = signum
        ref = root_ref_box[0]
        _quit_tk_root(ref() if ref is not None else None)

    _gui_signal_handler._hand1_gui_sig = True  # type: ignore[attr-defined]
    return _gui_signal_handler


def _block_sigset(sigs: set[int], box: list[frozenset[int]]) -> None:
    """POSIX C-level ``pthread_sigmask(SIG_BLOCK)`` for signals in *sigs* not already masked,
    recording the newly blocked set in 1-element *box* BEFORE calling ``SIG_BLOCK`` so any
    interrupt leaves *box* safe to unblock idempotently."""
    if sigs and hasattr(signal, "pthread_sigmask"):
        cur_mask = signal.pthread_sigmask(signal.SIG_BLOCK, ())
        to_block = frozenset(sigs - set(cur_mask))
        if to_block:
            box[0] = to_block
            signal.pthread_sigmask(signal.SIG_BLOCK, to_block)


def _unblock_sigset(box: list[frozenset[int]]) -> None:
    """Idempotently unblock any signals stored in 1-element *box* via ``pthread_sigmask``,
    retrying once on ``BaseException`` so an interrupt can never leave signals masked."""
    try:
        blocked = box[0] if box else frozenset()
        if blocked and hasattr(signal, "pthread_sigmask"):
            signal.pthread_sigmask(signal.SIG_UNBLOCK, blocked)
            box[0] = frozenset()
    except BaseException:
        blocked = box[0] if box else frozenset()
        if blocked and hasattr(signal, "pthread_sigmask"):
            _try_ignore(lambda: signal.pthread_sigmask(signal.SIG_UNBLOCK, blocked))
            box[0] = frozenset()
        raise


def _is_live_defer_handler(handler: object) -> bool:
    """Return True only when *handler* belongs to a currently active ``_DeferSignals``
    instance on ``_DEFER_STACK`` (stale/finished closures are treated as dead, OPUS-R42-1)."""
    owner = getattr(handler, "_hand1_defer_owner", None)
    return owner is not None and owner in _DEFER_STACK


def _merge_restore_map(
    saved: dict[int, object],
    restore: dict[int, object] | None,
) -> dict[int, object]:
    """Merge *saved* and *restore* without letting a ``None`` entry in *restore* override a
    concrete saved handler (which would leave ``_record`` installed, OPUS-R42-1)."""
    merged = dict(saved)
    if restore is not None:
        for sig_num, handler in restore.items():
            if handler is not None:
                merged[sig_num] = handler
    return merged


def _reassert_gui_signals(prev_signals: dict[int, object], gui_handler: object) -> None:
    """Re-assert Python / SIG_IGN / active-outer-deferral handlers over macOS Tk 9's C
    Tcl_Exit(1) handlers installed in TkpInit without clobbering an active enclosing
    ``_DeferSignals`` handler; continues re-asserting every remaining signal on per-signal
    failure before re-raising the first exception so no remaining signal stays on Tk 9's
    C ``Tcl_Exit(1)`` handler (CARBON-R41-3, OPUS-R41-2, OPUS-R42-1, NEON-R44-8)."""
    first_exc: BaseException | None = None
    for sig_num, prev_handler in prev_signals.items():
        target = (
            signal.SIG_IGN
            if prev_handler == signal.SIG_IGN
            else (prev_handler if _is_live_defer_handler(prev_handler) else gui_handler)
        )
        try:
            signal.signal(sig_num, target)  # type: ignore[arg-type]
        except BaseException as exc:  # noqa: BLE001 - continue re-asserting remaining signals before re-raising
            if first_exc is None:
                first_exc = exc
    if first_exc is not None:
        raise first_exc


def _restore_signal_map(target_map: dict[int, object]) -> tuple[BaseException | None, dict[int, object]]:
    """Restore every ``(sig_num, handler)`` in *target_map* (reverse insertion order so
    ``SIGHUP`` restores first and ``SIGINT`` restores last), retrying each failed signal once
    and always continuing to remaining signals so a repeated fault on one signal can never
    abandon other signals on ``_record`` (NEON-R41-2)."""
    first_exc: BaseException | None = None
    failed: dict[int, object] = {}
    for sig_num, handler in reversed(list(target_map.items())):
        if handler is None:
            continue
        ok = False
        for attempt in range(2):
            try:
                signal.signal(sig_num, handler)  # type: ignore[arg-type]
                ok = True
                break
            except BaseException as exc:  # noqa: BLE001
                if first_exc is None:
                    first_exc = exc
                if attempt == 1:
                    break
        if not ok:
            failed[sig_num] = handler
    return first_exc, failed


class _DeferSignals:
    """Re-entrant main-thread context manager deferring SIGINT/SIGTERM/SIGHUP (preserving SIG_IGN)
    using POSIX C-level ``pthread_sigmask(SIG_BLOCK)`` (when available) together with a record-only
    Python handler so teardown runs structurally uninterruptible by OS signals; unblocks, restores
    handlers, and delivers the first recorded signal on outermost exit when no primary exception
    is escaping."""

    __slots__ = ("_active", "_saved", "_restore", "_pending", "_suppress", "_record_fn", "_blocked_box")

    def __init__(
        self,
        *,
        restore_handlers: dict[int, object] | None = None,
        suppress_delivery: bool = False,
    ) -> None:
        self._active = False
        self._saved: dict[int, object] = {}
        self._restore: dict[int, object] | None = dict(restore_handlers) if restore_handlers is not None else None
        self._pending: int | None = None
        self._suppress = suppress_delivery
        self._record_fn: object = None
        self._blocked_box: list[frozenset[int]] = [frozenset()]

    def _merge_to_outer(self, handlers: dict[int, object] | None) -> tuple[bool, dict[int, object] | None]:
        """If nested under an outer deferrer on the main thread, immediately restore any signals
        actively saved by *self* (or holding a clobbered outer ``_record`` or non-deferral
        handler differing from *handlers*), and forward caller *handlers* onto the active
        enclosing deferrer owning that signal ONLY while its live ``_record`` is still installed,
        never clobbering ``outer._saved`` or polluting unowned ``outer._restore`` (CARBON-R41-3,
        NEON-R42-4, NEON-R43-2, NEON-R43-3, CARBON-R43-3, NEON-R44-1)."""
        is_main = threading.current_thread() is threading.main_thread()
        if is_main and _DEFER_STACK and _DEFER_STACK[0] is not self:
            outer = _DEFER_STACK[0]
            if self._blocked_box[0]:
                _unblock_sigset(self._blocked_box)
            to_restore: dict[int, object] = {}
            if self._saved:
                for sig_num, saved_h in self._saved.items():
                    target = handlers.get(sig_num) if handlers is not None else None
                    to_restore[sig_num] = target if target is not None else saved_h
            if handlers is not None:
                for sig_num, handler in handlers.items():
                    if handler is None or sig_num in self._saved:
                        continue
                    cur = signal.getsignal(sig_num)
                    owner = getattr(handler, "_hand1_defer_owner", None)
                    if owner is not None and owner is not self and owner in _DEFER_STACK:
                        if cur is not handler:
                            to_restore[sig_num] = handler
                        continue
                    cur_owner = getattr(cur, "_hand1_defer_owner", None)
                    if cur_owner is not None and cur_owner is not self and cur_owner in _DEFER_STACK:
                        cur_owner._restore = (
                            {**cur_owner._restore, sig_num: handler}
                            if cur_owner._restore is not None
                            else {sig_num: handler}
                        )
                    elif cur != handler:
                        to_restore[sig_num] = handler
            if to_restore:
                exc, failed = _restore_signal_map(to_restore)
                if failed:
                    fallback = {
                        s: h
                        for s, h in failed.items()
                        if not _is_live_defer_handler(h)
                        and not any(s in d._saved for d in _DEFER_STACK if d is not self)
                    }
                    if fallback:
                        outer._restore = {**outer._restore, **fallback} if outer._restore is not None else fallback
                if exc is not None:
                    raise exc
            return True, (to_restore or None)
        return False, None

    def set_restore(self, restore_handlers: dict[int, object] | None) -> None:
        if restore_handlers is not None:
            self._restore = (
                {**self._restore, **restore_handlers} if self._restore is not None else dict(restore_handlers)
            )

    def _force_restore_and_pop(self) -> None:
        try:
            is_main = threading.current_thread() is threading.main_thread()
            if is_main:
                _try_ignore(lambda: _unblock_sigset(self._blocked_box))
            is_nested, _ = self._merge_to_outer(self._restore)
            if not is_nested and is_main:
                tmap = _merge_restore_map(self._saved, self._restore)
                if tmap:
                    _restore_signal_map(tmap)
        finally:
            self._active = False
            self._pending = None
            self._record_fn = None
            if self in _DEFER_STACK:
                _DEFER_STACK.remove(self)
            self._saved = {}
            self._restore = None

    def __enter__(self) -> _DeferSignals:
        try:
            if threading.current_thread() is not threading.main_thread():
                return self
            _DEFER_STACK.append(self)
            nested = _DEFER_STACK[0] is not self
            block_candidates = {
                sig_num
                for sig_num in _TERM_SIGNALS
                if (cur := signal.getsignal(sig_num)) != signal.SIG_IGN
                and cur is not None
                and not (nested and _is_live_defer_handler(cur))
            }
            if not block_candidates:
                return self
            self._active = True

            def _record(signum: int, _frame: object) -> None:
                if self._pending is None:
                    self._pending = signum

            _record._hand1_defer_owner = self  # type: ignore[attr-defined]
            self._record_fn = _record

            _block_sigset(block_candidates, self._blocked_box)
            for sig_num in _TERM_SIGNALS:
                cur = signal.getsignal(sig_num)
                if cur != signal.SIG_IGN and cur is not None and not (nested and _is_live_defer_handler(cur)):
                    self._saved[sig_num] = cur
                    signal.signal(sig_num, _record)
            # Unblock POSIX sigmask now that record-only _record is installed on every signal:
            # signals arriving during the swap drain synchronously into self._pending, and keeping
            # the main thread unblocked with _record avoids cross-thread routing delays to macOS
            # AppKit/Tcl background threads while remaining structurally uninterruptible.
            _unblock_sigset(self._blocked_box)
            return self
        except BaseException:
            self._cleanup(deliver=False)
            raise

    def _cleanup(self, *, deliver: bool) -> None:
        try:
            restore_exc: BaseException | None = None
            pending_sig: int | None = None
            target_map: dict[int, object] | None = None
            failed_map: dict[int, object] = {}
            active = self._active
            is_main = threading.current_thread() is threading.main_thread()
            try:
                is_nested, nested_map = self._merge_to_outer(self._restore)
                if is_nested:
                    target_map = nested_map
                    self._active = False
                    pending_sig, self._pending = self._pending, None
                    self._restore = None
                elif is_main and (active or self._saved or self._restore is not None or self._blocked_box[0]):
                    _unblock_sigset(self._blocked_box)
                    target_map = _merge_restore_map(self._saved, self._restore)
                    restore_exc, failed_map = _restore_signal_map(target_map)
                    if failed_map:
                        exc2, failed_map = _restore_signal_map(failed_map)
                        if restore_exc is None:
                            restore_exc = exc2
                    self._active = False
                    pending_sig, self._pending = self._pending, None
            except BaseException as exc:  # noqa: BLE001 - ensure signals restored and stack popped before re-raising
                restore_exc = exc
                _try_ignore(self._force_restore_and_pop)
            finally:
                try:
                    self._active = False
                    if self in _DEFER_STACK:
                        _DEFER_STACK.remove(self)
                except BaseException as exc:  # noqa: BLE001 - guarantee stack removal before re-raising
                    if restore_exc is None:
                        restore_exc = exc
                    _try_ignore(lambda: _DEFER_STACK.remove(self) if self in _DEFER_STACK else None)
                finally:
                    self._active = False
                    self._record_fn = None
                    if failed_map:
                        self._saved = failed_map
                        self._restore = None
                    else:
                        self._saved = {}
                        self._restore = None
            if restore_exc is not None:
                raise restore_exc
            if active and deliver and pending_sig is not None and not self._suppress:
                _deliver_signal(pending_sig, target_map)
        except BaseException:
            _try_ignore(self._force_restore_and_pop)
            raise

    def __exit__(self, exc_type, _exc, _tb) -> None:
        self._cleanup(deliver=(exc_type is None))


def _ensure_defer(st: dict[str, object]) -> None:
    """Ensure *st* holds a live ``_DeferSignals(suppress_delivery=True)`` deferrer on
    ``_DEFER_STACK`` (on the main thread), replacing any deactivated deferrer left in
    ``st['defer']`` by a failed ``__enter__()`` or completed ``_cleanup(deliver=True)``
    (NEON-R42-2, CARBON-R42-4)."""
    try:
        cur = st.get("defer")
        is_main = threading.current_thread() is threading.main_thread()
        if cur is None or (is_main and cur not in _DEFER_STACK):
            if cur is not None:
                _try_ignore(lambda: cur._cleanup(deliver=False))  # type: ignore[union-attr]
            d = _DeferSignals(suppress_delivery=True)
            st["defer"] = d
            d.__enter__()
    except BaseException:
        cur2 = st.get("defer")
        if cur2 is not None and threading.current_thread() is threading.main_thread() and cur2 not in _DEFER_STACK:
            _try_ignore(lambda: cur2._cleanup(deliver=False))  # type: ignore[union-attr]
            if st.get("defer") is cur2:
                st.pop("defer", None)
        raise


def _release_block_set(defer: object) -> set[int]:
    """Return termination signals whose restored disposition is a Python callable (so
    blocking them across ``_release_defer()`` prevents Python-level signal interrupts
    without delaying ``SIG_DFL`` signals past handler restore into a hard process kill)."""
    sigs: set[int] = set()
    saved = getattr(defer, "_saved", None)
    restore = getattr(defer, "_restore", None)
    for sig_num in _TERM_SIGNALS:
        target = (
            restore[sig_num]
            if isinstance(restore, dict) and sig_num in restore and restore[sig_num] is not None
            else (saved[sig_num] if isinstance(saved, dict) and sig_num in saved else signal.getsignal(sig_num))
        )
        if callable(target):
            sigs.add(sig_num)
    return sigs


def _release_defer(defer: object, st: dict[str, object] | None = None) -> None:
    """Idempotently clean up *defer* (or ``st.get('defer')``) without delivering signals,
    protecting the release path with POSIX ``SIG_BLOCK`` and line-1 ``try:`` retry while
    keeping ``st['defer']`` intact until cleanup finishes so neither a line-1 nor a lookup
    interrupt can orphan a live deferrer (OPUS-R41-3, CARBON-R42-4)."""
    try:
        blocked: list[frozenset[int]] = [frozenset()]
        d: object = None
        try:
            peek = defer if defer is not None else (st["defer"] if st is not None and "defer" in st else None)
            if peek is not None and threading.current_thread() is threading.main_thread():
                _try_ignore(lambda: _block_sigset(_release_block_set(peek), blocked))
            d = defer if defer is not None else (st.get("defer") if st is not None else None)
            if d is not None:
                try:
                    _try_ignore(lambda: d._cleanup(deliver=False))  # type: ignore[union-attr]
                finally:
                    if st is not None and st.get("defer") is d:
                        st.pop("defer", None)
        finally:
            _try_ignore(lambda: _unblock_sigset(blocked))
    except BaseException:
        b2: list[frozenset[int]] = [frozenset()]
        try:
            d2 = defer
            if d2 is None and st is not None and "defer" in st:
                d2 = st["defer"]
            if d2 is not None and threading.current_thread() is threading.main_thread():
                _try_ignore(lambda: _block_sigset(_release_block_set(d2), b2))
            if d2 is not None:
                _try_ignore(lambda: d2._cleanup(deliver=False))  # type: ignore[union-attr]
        finally:
            _try_ignore(lambda: _unblock_sigset(b2))
        raise


def _try_ignore(fn) -> None:
    """Run *fn()* suppressing any BaseException (used for best-effort secondary retry while re-raising primary)."""
    try:
        fn()
    except BaseException:  # noqa: BLE001, S110 - original BaseException re-raised by caller
        pass


def _run_all(*steps) -> BaseException | None:
    """Run every callable in *steps*, returning the first BaseException raised (or None)."""
    first: BaseException | None = None
    for step in steps:
        try:
            step()
        except BaseException as err:  # noqa: BLE001
            if first is None:
                first = err
    return first


def _retry_ki(fn) -> BaseException | None:
    """Run *fn()* once, retrying once on non-Exception BaseException (KeyboardInterrupt/SystemExit)."""
    first_exc: BaseException | None = None
    for attempt in range(2):
        try:
            fn()
            return first_exc
        except Exception as exc:  # noqa: BLE001
            return first_exc or exc
        except BaseException as exc:  # noqa: BLE001
            if first_exc is None:
                first_exc = exc
            if attempt == 1:
                return first_exc
    return first_exc


def _detach_tk_var(var: object, *, _again: bool = True) -> None:
    """Delete a ``tkinter.Variable``'s Tcl trace commands, unset its Tcl global, and break
    its links to its Tk interpreter on the creator thread so neither C-level trace cycles
    nor ``Variable.__del__`` can leak ``PY_VAR*`` globals or touch ``TkappObject`` later.
    Retries once if a ``BaseException`` interrupts teardown before re-raising."""
    try:
        d: object = getattr(var, "__dict__", None)
        tkapp: object = d.get("_tk") if type(d) is dict else None
        tkapp_box: list[object] = []
        if type(d) is dict and _is_live_tkapp(tkapp):
            cmds = d.get("_tclCommands")
            if cmds:
                tkapp_box.append(tkapp)
                try:
                    _delete_tcl_commands(cmds, tkapp_box)
                finally:
                    tkapp_box.clear()
                d["_tclCommands"] = None
            name = d.get("_name")
            if isinstance(name, str) and name:
                try:
                    if tkapp.getboolean(tkapp.call("info", "exists", name)):
                        tkapp.globalunsetvar(name)
                except Exception:  # noqa: BLE001, S110 - interpreter gone or TclError
                    pass
    except BaseException:
        if _again:
            _try_ignore(lambda: _detach_tk_var(var, _again=False))
        raise
    finally:
        try:
            if type(d) is dict:
                for key in ("_tclCommands", "_tk", "_root"):
                    if key in d:
                        d[key] = None
        except UnboundLocalError:
            pass
        try:
            tkapp_box.clear()
        except UnboundLocalError:
            pass
        tkapp = tkapp_box = d = var = None  # type: ignore[assignment]


def _collect_tk_widgets(root: object, out: list[object] | None = None) -> list[object]:
    """Snapshot all Python widget objects under *root* before ``root.destroy()`` clears
    ``children`` dicts."""
    widgets = [] if out is None else out
    stack: list[object] = [root]
    seen: set[int] = {id(w) for w in widgets}
    while stack:
        w = stack.pop()
        wid = id(w)
        if wid in seen:
            continue
        seen.add(wid)
        widgets.append(w)
        children = getattr(w, "children", None)
        if isinstance(children, dict):
            stack.extend(children.values())
    return widgets


def _delete_tcl_commands(cmds: object, tkapp_box: list[object], *, _again: bool = True) -> None:
    """Delete each Tcl command in *cmds* on *tkapp_box[0]*, retrying once if a
    ``BaseException`` interrupts anywhere (including pre-loop setup) before re-raising,
    and clearing locals in ``finally``. Takes a 1-element mutable box (cleared by the caller
    in ``finally``) instead of a raw ``TkappType`` parameter so an interrupt at entry cannot
    pin ``TkappObject`` in the escaping frame (NEON-R41-4)."""
    try:
        tkapp: object = tkapp_box[0] if tkapp_box else None
        pending: list[object] | None = None
        name: object = None
        first_exc: BaseException | None = None
        if cmds and _is_live_tkapp(tkapp):
            for attempt in range(2):
                try:
                    if pending is None:
                        pending = list(cmds)
                    while pending:
                        name = pending.pop()
                        try:
                            tkapp.deletecommand(name)
                        except Exception:  # noqa: BLE001, S110 - command already gone or interpreter dead
                            pass
                        name = None
                    break
                except BaseException as exc:  # noqa: BLE001 - retry remaining commands once then re-raise
                    if attempt == 0:
                        first_exc = exc
                        if name is not None:
                            if pending is not None:
                                pending.append(name)
                            name = None
                    else:
                        break
        if first_exc is not None:
            raise first_exc
    except BaseException:
        if _again and cmds and tkapp_box:
            try:
                rem = list(pending) if pending is not None else list(cmds)  # type: ignore[arg-type]
            except UnboundLocalError:
                rem = list(cmds)  # type: ignore[arg-type]
            if rem:
                _try_ignore(lambda: _delete_tcl_commands(rem, tkapp_box, _again=False))
        raise
    finally:
        try:
            if pending is not None:
                pending.clear()
        except UnboundLocalError:
            pass
        pending = cmds = tkapp = tkapp_box = name = first_exc = None  # type: ignore[assignment]


def _destroy_tcl_window(root: object, entered: list[bool] | None = None, *, _again: bool = True) -> None:
    """Best-effort GUI-thread Tcl window teardown when ``root.destroy()`` did not finish
    cleanly, initializing ``TkappObject`` locals inside ``try`` and clearing them in
    ``finally`` so an interrupt at any line cannot pin ``TkappObject`` in the escaping frame."""
    try:
        if entered is not None:
            entered.append(True)
        root_dict = getattr(root, "__dict__", None)
        root_tk = root_dict.get("tk") if type(root_dict) is dict else getattr(root, "tk", None)
        if root_tk is not None:
            if root_tk is not _DETACHED_TK:
                w_path = getattr(root, "_w", ".")
                try:
                    root_tk.call("destroy", w_path)
                except Exception:  # noqa: BLE001, S110 - window already gone or interpreter dead
                    pass
    except BaseException:
        if _again:
            _try_ignore(lambda: _destroy_tcl_window(root, entered, _again=False))
        raise
    finally:
        root = root_dict = root_tk = w_path = entered = None


def _detach_tk_widgets(widgets: list[object], *, _again: bool = True) -> None:
    """Delete any leftover Tcl commands and detach ``tk`` (``TkappObject``) and parent/child
    links from destroyed Tkinter widgets (and any remaining ``children`` descendants) on the
    creator thread so neither C-level Tcl command cycles nor surviving Python frames/closures
    can pin or deallocate ``TkappObject`` off-thread. Replaces ``d['tk']`` with inert
    ``_DETACHED_TK`` (no ``TkappObject`` ref) so active stdlib ``after()`` ``finally``
    ``deletecommand()`` calls catch ``TclError`` cleanly instead of printing ``AttributeError``.
    Retries once if a ``BaseException`` interrupts anywhere (including pre-loop setup) before
    re-raising (NEON-R41-4)."""
    try:
        tk_mod = sys.modules.get("tkinter")
        seen: set[int] = set()
        stack: list[object] = list(widgets)
        tkapp_box: list[object] = []
        w: object = None
        d: object = None
        tkapp: object = None
        children: object = None
        master: object = None
        master_children: object = None
        first_exc: BaseException | None = None
        for attempt in range(2):
            try:
                while stack:
                    w = stack.pop()
                    wid = id(w)
                    if wid in seen:
                        continue
                    seen.add(wid)
                    d = getattr(w, "__dict__", None)
                    if type(d) is dict:
                        children = d.get("children")
                        if isinstance(children, dict):
                            if children:
                                stack.extend(children.values())
                            children.clear()
                        master = d.get("master")
                        if master is not None:
                            master_children = getattr(master, "children", None)
                            w_name = d.get("_name")
                            if (
                                isinstance(master_children, dict)
                                and isinstance(w_name, str)
                                and master_children.get(w_name) is w
                            ):
                                master_children.pop(w_name, None)
                            master_children = None
                        master = None
                        tkapp = d.get("tk")
                        if _is_live_tkapp(tkapp):
                            tkapp_box.clear()
                            tkapp_box.append(tkapp)
                            _delete_tcl_commands(d.get("_tclCommands"), tkapp_box)
                            tkapp_box.clear()
                        if d.get("master") is not None:
                            d["master"] = _DETACHED_MASTER
                        if "_tclCommands" in d:
                            d["_tclCommands"] = None
                        if "tk" in d:
                            d["tk"] = _DETACHED_TK
                    if tk_mod is not None and getattr(tk_mod, "_default_root", None) is w:
                        tk_mod._default_root = None
                    w = None
                break
            except BaseException as exc:  # noqa: BLE001 - re-raised after best-effort detach retry
                if attempt == 0:
                    first_exc = exc
                    if w is not None:
                        seen.discard(id(w))
                        stack.append(w)
                        w = None
                else:
                    break
        if first_exc is not None:
            raise first_exc
    except BaseException:
        if _again:
            try:
                rem = list(stack) if stack else []
            except UnboundLocalError:
                rem = list(widgets)
            if rem:
                _try_ignore(lambda: _detach_tk_widgets(rem, _again=False))
        raise
    finally:
        try:
            widgets.clear()
        except Exception:  # noqa: BLE001, S110
            pass
        try:
            stack.clear()
            tkapp_box.clear()
        except UnboundLocalError:
            pass
        stack = tkapp_box = w = d = tkapp = children = master = master_children = first_exc = widgets = None  # type: ignore[assignment]


def _tk_stack_state() -> tuple[bool, bool]:
    """Return ``(in_mainloop, in_call_wrapper)`` by walking active frames.
    Only an active ``mainloop()`` on the call stack prevents ``_drain_tk_pending_exc()``
    from draining ``errorInCmd``; synchronous ``CallWrapper.__call__`` invocations under
    ``root.update()``, ``Button.invoke()``, ``event_generate()``, or Tcl traces with no
    enclosing ``mainloop()`` still drain ``errorInCmd`` without re-raising ``SystemExit``
    into ``CallWrapper`` (NEON-R41-5, CARBON-R42-3)."""
    tk_mod = sys.modules.get("tkinter")
    if tk_mod is None:
        return False, False
    misc = getattr(tk_mod, "Misc", None)
    cw = getattr(tk_mod, "CallWrapper", None)
    mainloop_codes = {
        fn.__code__
        for fn in (getattr(misc, "mainloop", None), getattr(tk_mod, "mainloop", None))
        if hasattr(fn, "__code__")
    }
    cw_fn = getattr(cw, "__call__", None)
    cw_code = cw_fn.__code__ if hasattr(cw_fn, "__code__") else None
    if not mainloop_codes and cw_code is None:
        return False, False
    cw_seen = mainloop_seen = False
    frame: object = None
    try:
        frame = sys._getframe(1)
        while frame is not None:
            code = frame.f_code  # type: ignore[union-attr]
            if code in mainloop_codes:
                mainloop_seen = True
            elif cw_code is not None and code is cw_code:
                cw_seen = True
            frame = frame.f_back  # type: ignore[union-attr]
        return mainloop_seen, cw_seen
    finally:
        frame = None


def _in_tk_event_loop() -> bool:
    """Return True if a Tkinter ``mainloop()`` is active on the call stack."""
    return _tk_stack_state()[0]


def _suppress_cw_sysexit(exc: BaseException | None) -> bool:
    """Return True when *exc* is a ``SystemExit`` about to escape into
    ``tkinter.CallWrapper.__call__`` outside any active ``mainloop()`` (e.g.
    ``Button.invoke()``, ``root.update()``, or a synchronous Tcl event/trace),
    where re-raising would park it in ``_tkinter``'s global ``errorInCmd`` slot
    and poison the next unrelated ``Tk.mainloop()`` (CARBON-R42-3, NEON-R43-4)."""
    if not isinstance(exc, SystemExit):
        return False
    in_mainloop, in_cw = _tk_stack_state()
    return in_cw and not in_mainloop


def _drain_tk_pending_exc(root: object) -> None:
    """Drain any ``SystemExit`` (or ``KeyboardInterrupt``) parked in ``_tkinter``'s global
    ``errorInCmd`` slot during ``root.destroy()`` without entering the Tcl event loop
    (threshold ``0x7FFFFFFF`` skips ``Tcl_DoOneEvent`` even if other Tk roots exist),
    ONLY when no Tk ``mainloop()`` is active on the Python call stack so an active sibling
    root's ``quit()`` flag is never consumed."""
    try:
        root_dict: object = None
        root_tk: object = None
        mainloop: object = None
        if _in_tk_event_loop():
            return
        root_dict = getattr(root, "__dict__", None)
        root_tk = root_dict.get("tk") if type(root_dict) is dict else getattr(root, "tk", None)
        if _is_live_tkapp(root_tk):
            mainloop = getattr(root_tk, "mainloop", None)
            if callable(mainloop):
                try:
                    mainloop(0x7FFFFFFF)
                except SystemExit as exc:
                    if _tk_stack_state()[1]:
                        # Re-raising SystemExit into CallWrapper outside mainloop() would
                        # immediately re-park it in _tkinter's global errorInCmd slot and
                        # poison the next unrelated Tk.mainloop() (NEON-R41-5, CARBON-R42-3).
                        _clear_exc_locals(exc)
                        return
                    raise
                except Exception:  # noqa: BLE001, S110 - ignore mock signature/TclError; propagate KI
                    pass
    finally:
        root = root_dict = root_tk = mainloop = None


def _destroy_tk_root(root, extra_widgets: list[object] | tuple[object, ...] = ()) -> bool:
    """Destroy *root*, tolerating already-gone TclError/Exception and retrying once if a
    BaseException (e.g. a second SIGINT) interrupts teardown mid-destroy so the Tcl window,
    Tcl commands, ``tkinter._default_root``, parked ``SystemExit`` state, and Python
    ``TkappObject`` references are always cleaned up on the GUI thread before re-raising."""
    try:
        widgets: list[object] = list(extra_widgets)
        dtw_entered: list[bool] = []
        destroyed_ok = False
        first_exc: BaseException | None = None
        try:
            try:
                _collect_tk_widgets(root, widgets)
                root.destroy()
                destroyed_ok = True
            except Exception:  # noqa: BLE001, S110 - tkinter.TclError: the window is already gone
                pass
            except BaseException as exc:  # noqa: BLE001
                first_exc = exc
                _try_ignore(lambda: _collect_tk_widgets(root, widgets))

                def _retry_destroy() -> None:
                    nonlocal destroyed_ok
                    root.destroy()
                    destroyed_ok = True

                _try_ignore(_retry_destroy)
        finally:
            try:
                if not destroyed_ok:
                    for attempt in range(2):
                        try:
                            _destroy_tcl_window(root, dtw_entered)
                            destroyed_ok = True
                            break
                        except BaseException as exc:  # noqa: BLE001
                            if first_exc is None:
                                first_exc = exc
                            if attempt == 0 and not dtw_entered:
                                continue
                            if dtw_entered:
                                destroyed_ok = True
                            break
            finally:
                try:
                    try:
                        _drain_tk_pending_exc(root)
                    except BaseException as exc:  # noqa: BLE001
                        if first_exc is None:
                            first_exc = exc
                        else:
                            _clear_exc_locals(exc)
                            exc = None
                finally:
                    try:
                        widgets.append(root)
                        for attempt in range(2):
                            try:
                                _detach_tk_widgets(widgets)
                                break
                            except BaseException as exc:  # noqa: BLE001
                                if first_exc is None:
                                    first_exc = exc
                                if attempt == 0 and widgets:
                                    continue
                                break
                    finally:
                        widgets.clear()
                        dtw_entered.clear()
        if first_exc is not None:
            raise first_exc
        return destroyed_ok
    finally:
        try:
            widgets.clear()
            dtw_entered.clear()
        except UnboundLocalError:
            pass
        widgets = dtw_entered = root = first_exc = None  # type: ignore[assignment]
        extra_widgets = ()


def _cleanup_destroyed_root(
    root: object,
    bind_id: str | None,
    pre_existing: frozenset[str] | None,
    *,
    skip_cmds: tuple[str, ...] = (),
    _again: bool = True,
) -> None:
    """Remove App-owned entries from ``root.children`` and delete App's ``<Destroy>`` plus
    all dead protocol/event Tcl commands on *root* during ``<Destroy>`` (preserving
    ``tkerror``, ``exit``, *skip_cmds*, and active ``<Destroy>`` bindings across all
    bindtags of *root*) so raw Tcl ``destroy .`` leaves zero immortal ``Tk``/``Frame``/``App``
    C-level cycles without disrupting an in-progress ``Tk.destroy()`` or caller
    instance/class/``all``/custom-bindtag ``<Destroy>`` callbacks. Retries once on
    ``BaseException`` before re-raising (NEON-R45-1)."""
    try:
        if root is None:
            return
        extra_children: list[object] = []
        cmds_to_del: list[str] = []
        tkapp_box: list[object] = []
        destroy_scripts: list[str] = []
        bind_tags: tuple[object, ...] = ()
        root_dict = getattr(root, "__dict__", None)
        root_tk = root_dict.get("tk") if type(root_dict) is dict else getattr(root, "tk", None)
        if pre_existing is not None:
            root_children = getattr(root, "children", None)
            if isinstance(root_children, dict):
                for key in [k for k in tuple(root_children) if k not in pre_existing]:
                    child = root_children.pop(key, None)
                    if child is not None:
                        extra_children.append(child)
                    child = None
        if extra_children:
            _detach_tk_widgets(extra_children)
        if _is_live_tkapp(root_tk):
            root_cmds = getattr(root, "_tclCommands", None)
            w_path = getattr(root, "_w", ".")
            try:
                destroy_scripts.append(str(root_tk.call("bind", w_path, "<Destroy>")))
            except Exception:  # noqa: BLE001, S110
                pass
            try:
                bind_tags = tuple(root_tk.splitlist(root_tk.call("bindtags", w_path)))
            except Exception:  # noqa: BLE001
                bind_tags = ("Tk", "all") if w_path == "." else ("all",)
            for tag in bind_tags:
                if isinstance(tag, str) and tag and tag != w_path:
                    try:
                        tag_script = str(root_tk.call("bind", tag, "<Destroy>"))
                        if tag_script:
                            destroy_scripts.append(tag_script)
                    except Exception:  # noqa: BLE001, S110
                        pass
            destroy_script = "\n".join(destroy_scripts)
            if bind_id:
                cmds_to_del.append(bind_id)
            if isinstance(root_cmds, list):
                for cmd_name in tuple(root_cmds):
                    if (
                        isinstance(cmd_name, str)
                        and cmd_name
                        and cmd_name not in ("tkerror", "exit")
                        and cmd_name not in skip_cmds
                        and cmd_name != bind_id
                        and cmd_name not in destroy_script
                    ):
                        cmds_to_del.append(cmd_name)
            if cmds_to_del:
                tkapp_box.append(root_tk)
                try:
                    _delete_tcl_commands(cmds_to_del, tkapp_box)
                finally:
                    tkapp_box.clear()
                    if isinstance(root_cmds, list):
                        for cmd_name in cmds_to_del:
                            try:
                                root_cmds.remove(cmd_name)
                            except ValueError:
                                pass
        tk_mod = sys.modules.get("tkinter")
        if tk_mod is not None and getattr(tk_mod, "_default_root", None) is root:
            tk_mod._default_root = None
    except BaseException:
        if _again:
            _try_ignore(
                lambda: _cleanup_destroyed_root(root, bind_id, pre_existing, skip_cmds=skip_cmds, _again=False)
            )
        raise
    finally:
        try:
            extra_children.clear()
            cmds_to_del.clear()
            tkapp_box.clear()
            destroy_scripts.clear()
        except UnboundLocalError:
            pass
        extra_children = cmds_to_del = tkapp_box = destroy_scripts = None  # type: ignore[assignment]
        bind_tags = ()
        child = root = root_dict = root_tk = root_cmds = root_children = None


def _resolve_rce_root(root: object) -> object:
    """Resolve the Tcl root (``tk.Tk``) that ``tkinter.Misc._report_exception()`` dispatches
    ``report_callback_exception`` to, falling back to *root* if detached or non-Tk
    (NEON-R44-2)."""
    try:
        top: object = None
        root_fn: object = None
        if root is None:
            return None
        root_fn = getattr(root, "_root", None)
        if callable(root_fn):
            try:
                top = root_fn()
            except Exception:  # noqa: BLE001
                top = None
            if top is not None and top is not _DETACHED_MASTER:
                return top
        return root
    finally:
        root = top = root_fn = None


def _make_safe_callback_exception_handler(
    root_ref: weakref.ReferenceType[object] | None,
    stop_ids: frozenset[int],
    cb_state: dict[str, object],
    *,
    holders: dict[object, frozenset[int]] | None = None,
    prev_rce: object = _MISSING,
):
    """Build a ``report_callback_exception`` handler that prints tracebacks directly to
    ``sys.stderr`` without mutating ``sys.last_*``, scrubs ``val``/``tb`` locals while
    respecting all active holders' *stop_ids*, records ``KeyboardInterrupt`` in *cb_state*,
    and holds only a weakref to *root* so it cannot form a closure cycle with ``Tk``
    (NEON-R44-2, NEON-R44-9)."""
    rce_holders: dict[object, frozenset[int]] = holders if holders is not None else {}

    def _report_callback_exception(exc, val, tb) -> None:
        r: object = None
        eff_stops: frozenset[int] = stop_ids
        try:
            cb_state["had_exc"] = True
            if isinstance(exc, type) and issubclass(exc, KeyboardInterrupt):
                cb_state["interrupted"] = True
                r = root_ref() if root_ref is not None else None
                if r is not None:
                    try:
                        r.quit()
                    except Exception:  # noqa: BLE001, S110
                        pass
                return
            if cb_state["interrupted"]:
                return
            if sys.stderr is not None:
                try:
                    print("Exception in Tkinter callback", file=sys.stderr)
                    traceback.print_exception(exc, val, tb, file=sys.stderr)
                except (OSError, ValueError):
                    pass
        finally:
            val_stops: object = None
            try:
                if len(rce_holders) > 1:
                    eff_stops = frozenset().union(*rce_holders.values())
                elif len(rce_holders) == 1:
                    eff_stops = next(iter(rce_holders.values()))
                val_stops = getattr(val, "_hand1_stop_ids", None)
                if isinstance(val_stops, frozenset) and val_stops:
                    eff_stops = eff_stops | val_stops
                _clear_exc_locals(val, eff_stops)
            finally:
                try:
                    if type(tb) is types.TracebackType:
                        _clear_tb_locals(tb, eff_stops)
                finally:
                    r = None
                    exc = None
                    val = None
                    tb = None
                    val_stops = None

    _report_callback_exception._hand1_safe_rce = True  # type: ignore[attr-defined]
    _report_callback_exception._hand1_cb_state = cb_state  # type: ignore[attr-defined]
    _report_callback_exception._hand1_rce_holders = rce_holders  # type: ignore[attr-defined]
    _report_callback_exception._hand1_rce_prev = prev_rce  # type: ignore[attr-defined]
    return _report_callback_exception


def _install_safe_rce(
    root: object,
    stop_ids: frozenset[int],
    out: dict[str, object] | None = None,
) -> tuple[bool, weakref.ReferenceType[object] | None, object, dict[str, object]]:
    """Install a safe ``report_callback_exception`` handler on *root*'s real Tcl master
    (``root._root()`` for ``tk.Toplevel``/child widgets) unless an enclosing boundary
    (``run_gui``, outer ``with App``, or sibling ``App`` on the same ``tk.Tk`` master)
    already installed one, in which case the enclosing handler and ``cb_state`` dict are
    reference-counted via a per-installation token so overlapping LIFO and non-LIFO
    lifecycles never drop protection prematurely or leak handlers. When *out* is supplied,
    records ownership/token/ref metadata BEFORE mutating ``rce_root`` so return-line
    interrupts can never leave caller ``report_callback_exception`` un-restored
    (NEON-R40-4, NEON-R44-2)."""
    try:
        cb_state: dict[str, object] = {
            "interrupted": False,
            "had_exc": False,
            "destroy_exc": None,
            "destroy_excs": {},
        }
        rce_root: object = None
        root_dict: object = None
        existing: object = _MISSING
        root_ref: weakref.ReferenceType[object] | None = None
        handler: object = None
        token: object = None
        owns_installed = False
        if out is not None:
            out["owns_rce"] = False
            out["root_ref"] = None
            out["prev_rce"] = _MISSING
            out["rce_token"] = None
            out["cb_state"] = cb_state
        rce_root = _resolve_rce_root(root)
        if rce_root is None:
            return False, None, _MISSING, cb_state
        root_dict = getattr(rce_root, "__dict__", None)
        if type(root_dict) is not dict:
            return False, None, _MISSING, cb_state
        existing = root_dict.get("report_callback_exception", _MISSING)
        if getattr(existing, "_hand1_one_shot_rce", False):
            existing = _MISSING
        if getattr(existing, "_hand1_safe_rce", False):
            shared_state = getattr(existing, "_hand1_cb_state", None)
            state_ret = shared_state if isinstance(shared_state, dict) else cb_state
            holders = getattr(existing, "_hand1_rce_holders", None)
            if isinstance(holders, dict):
                try:
                    root_ref = weakref.ref(rce_root)
                except TypeError:
                    root_ref = None
                if root_ref is not None:
                    token = object()
                    if out is not None:
                        out["root_ref"] = root_ref
                        out["rce_token"] = token
                        out["cb_state"] = state_ret
                    holders[token] = stop_ids
                    return False, root_ref, _MISSING, state_ret
            if out is not None:
                out["cb_state"] = state_ret
            return False, None, _MISSING, state_ret
        try:
            root_ref = weakref.ref(rce_root)
        except TypeError:
            return False, None, _MISSING, cb_state
        token = object()
        handler = _make_safe_callback_exception_handler(
            root_ref, stop_ids, cb_state, holders={token: stop_ids}, prev_rce=existing
        )
        if out is not None:
            out["root_ref"] = root_ref
            out["prev_rce"] = existing
            out["rce_token"] = token
            out["owns_rce"] = True
        owns_installed = True
        rce_root.report_callback_exception = handler
        return True, root_ref, existing, cb_state
    except BaseException:
        if out is None and root_ref is not None:
            _try_ignore(lambda: _restore_safe_rce(owns_installed, root_ref, existing, rce_token=token))
        raise
    finally:
        root = None
        rce_root = None
        root_dict = None
        existing = _MISSING
        root_ref = None
        handler = None
        token = None
        out = None


def _restore_safe_rce(
    owns_rce: bool,
    root_ref: weakref.ReferenceType[object] | None,
    prev_rce: object,
    *,
    rce_token: object = None,
) -> bool:
    """Release *rce_token* from a shared safe ``report_callback_exception`` handler on
    *root_ref()*, restoring or deleting ``report_callback_exception`` once the last
    holder releases (or immediately when *owns_rce* is True and *rce_token* is None).
    Returns True when the handler was restored/deleted (NEON-R44-2)."""
    try:
        r: object = None
        r_dict: object = None
        cur_rce: object = _MISSING
        holders: object = None
        restore_val: object = _MISSING
        if root_ref is None or (not owns_rce and rce_token is None):
            return False
        r = root_ref()
        if r is None:
            return False
        r_dict = getattr(r, "__dict__", None)
        cur_rce = r_dict.get("report_callback_exception", _MISSING) if type(r_dict) is dict else _MISSING
        if rce_token is not None and getattr(cur_rce, "_hand1_safe_rce", False):
            holders = getattr(cur_rce, "_hand1_rce_holders", None)
            if isinstance(holders, dict):
                if rce_token not in holders:
                    return False
                holders.pop(rce_token, None)
                if holders:
                    return False
                restore_val = getattr(cur_rce, "_hand1_rce_prev", prev_rce)
                cur_rce._hand1_rce_prev = _MISSING  # type: ignore[attr-defined]
            elif not owns_rce:
                return False
            else:
                restore_val = prev_rce
        elif owns_rce:
            restore_val = prev_rce
        else:
            return False
        if restore_val is _MISSING:
            try:
                delattr(r, "report_callback_exception")
            except AttributeError:
                pass
        else:
            try:
                setattr(r, "report_callback_exception", restore_val)
            except AttributeError:
                pass
        return True
    finally:
        r = r_dict = cur_rce = holders = restore_val = None
        root_ref = None
        prev_rce = None
        rce_token = None


class _EnterAbortError(RuntimeError):
    """Non-``SystemExit`` ``RuntimeError`` raised by ``App.__enter__()`` when a ``SystemExit``
    is suppressed inside ``tkinter.CallWrapper.__call__`` outside ``mainloop()`` so the caller's
    ``with app:`` body never runs on a closed ``App`` without poisoning ``_tkinter``'s global
    ``errorInCmd`` slot (NEON-R44-7)."""


def _clear_one_shot_rce(
    rr: weakref.ReferenceType[object],
    fr: weakref.ReferenceType[object],
) -> None:
    """Remove a one-shot ``_EnterAbortError`` handler from *rr()* if still installed."""
    r_obj = rr()
    fn = fr()
    d = getattr(r_obj, "__dict__", None) if r_obj is not None else None
    if fn is not None and type(d) is dict and d.get("report_callback_exception") is fn:
        try:
            delattr(r_obj, "report_callback_exception")
        except AttributeError:
            pass
    r_obj = fn = d = None


def _arm_cw_enter_abort(stop_ids: frozenset[int] | None) -> _EnterAbortError:
    """Construct ``_EnterAbortError`` with caller traceback stop-IDs and arm a self-cleaning
    one-shot safe ``report_callback_exception`` on an enclosing ``CallWrapper`` root only when
    it currently inherits unmodified stdlib ``Tk.report_callback_exception`` (never shadowing
    instance or ``tk.Tk`` subclass overrides, and auto-removing via ``weakref.finalize`` as
    soon as a caught ``_EnterAbortError`` is discarded) (NEON-R44-7, NEON-R45-3)."""
    err = _EnterAbortError("App.__enter__ aborted by SystemExit")
    if stop_ids is not None:
        eff_stops = stop_ids
    else:
        eff_stops, srefs = _snapshot_caller_exc_ids({attr: getattr(sys, attr, _MISSING) for attr in _SYS_LAST_ATTRS})
        srefs.clear()
        del srefs
    err._hand1_stop_ids = eff_stops  # type: ignore[attr-defined]
    frame: object = None
    cw_self: object = None
    cw_widget: object = None
    cw_root: object = None
    try:
        tk_mod = sys.modules.get("tkinter")
        cw_cls = getattr(tk_mod, "CallWrapper", None)
        cw_fn = getattr(cw_cls, "__call__", None)
        cw_code = cw_fn.__code__ if hasattr(cw_fn, "__code__") else None
        tk_cls = getattr(tk_mod, "Tk", None)
        std_rce = getattr(tk_cls, "report_callback_exception", None)
        if cw_code is not None:
            frame = sys._getframe(1)
            while frame is not None:
                if frame.f_code is cw_code:  # type: ignore[union-attr]
                    cw_self = frame.f_locals.get("self")  # type: ignore[union-attr]
                    cw_widget = getattr(cw_self, "widget", None)
                    root_fn = getattr(cw_widget, "_root", None)
                    if callable(root_fn):
                        try:
                            cw_root = root_fn()
                        except Exception:  # noqa: BLE001
                            cw_root = None
                    if cw_root is not None and cw_root is not _DETACHED_MASTER:
                        rd = getattr(cw_root, "__dict__", None)
                        existing_rce = rd.get("report_callback_exception", _MISSING) if type(rd) is dict else None
                        if (
                            type(rd) is dict
                            and (existing_rce is _MISSING or getattr(existing_rce, "_hand1_one_shot_rce", False))
                            and std_rce is not None
                            and getattr(type(cw_root), "report_callback_exception", None) is std_rce
                        ):
                            try:
                                r_ref = weakref.ref(cw_root)
                                e_ref = weakref.ref(err)
                            except TypeError:
                                r_ref = e_ref = None
                            if r_ref is not None and e_ref is not None:

                                def _one_shot_rce(
                                    exc_t, val, tb, _rr=r_ref, _er=e_ref, _stops=eff_stops
                                ) -> None:
                                    r_obj: object = None
                                    target_err: object = None
                                    r_dict: object = None
                                    try:
                                        r_obj = _rr()
                                        if r_obj is not None:
                                            r_dict = getattr(r_obj, "__dict__", None)
                                            if type(r_dict) is dict and r_dict.get("report_callback_exception") is _one_shot_rce:
                                                try:
                                                    delattr(r_obj, "report_callback_exception")
                                                except AttributeError:
                                                    pass
                                        target_err = _er()
                                        if target_err is not None and val is target_err:
                                            if sys.stderr is not None:
                                                try:
                                                    print("Exception in Tkinter callback", file=sys.stderr)
                                                    traceback.print_exception(exc_t, val, tb, file=sys.stderr)
                                                except (OSError, ValueError):
                                                    pass
                                            return
                                        if r_obj is not None:
                                            r_obj.report_callback_exception(exc_t, val, tb)
                                    finally:
                                        if target_err is not None and val is target_err:
                                            try:
                                                _clear_exc_locals(val, _stops)
                                            finally:
                                                if type(tb) is types.TracebackType:
                                                    _clear_tb_locals(tb, _stops)
                                        r_obj = target_err = r_dict = exc_t = val = tb = None

                                _one_shot_rce._hand1_one_shot_rce = True  # type: ignore[attr-defined]
                                weakref.finalize(err, _clear_one_shot_rce, r_ref, weakref.ref(_one_shot_rce))
                                cw_root.report_callback_exception = _one_shot_rce
                    break
                frame = frame.f_back  # type: ignore[union-attr]
    finally:
        frame = cw_self = cw_widget = cw_root = None
    return err


def _raise_cw_enter_abort(stop_ids: frozenset[int] | None) -> None:
    """Arm and raise ``_EnterAbortError`` with zero frame-local exception cycle so catching
    and discarding ``RuntimeError`` triggers synchronous one-shot RCE cleanup (NEON-R45-3)."""
    raise _arm_cw_enter_abort(stop_ids) from None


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


class App:
    def __init__(
        self,
        root,
        hc: HandClient,
        link,
        camera: int | None = None,
        store: PoseStore | None = None,
    ):
        try:
            s: dict[str, object] = {}
            self.root = self._owned_root = self._destroy_bind_id = None
            self._pending_destroy_bind_id: str | None = None
            self._post_destroy_tag: str | None = None
            self._post_destroy_cmd: str | None = None
            self._post_destroy_trace_target: str | None = None
            self._post_destroy_exec_trace: bool = False
            self._detach_after_destroy_box: list[bool] = [False]
            self._post_destroy_cmd_box: list[str | None] = [None]
            self._post_destroy_tag_box: list[str | None] = [None]
            self._post_destroy_trace_box: list[tuple[str | None, bool]] = [(None, False)]
            self._pre_destroy_state: tuple[str | None, frozenset[str] | None] | None = None
            self._pre_post_destroy_cmds: frozenset[str] | None = None
            self._pre_tick_after_state: tuple[frozenset[str] | None, frozenset[str] | None] | None = None
            self._pre_existing_children: frozenset[str] | None = None
            self._saved_grid_weights: tuple[int, int] | None = None
            self._owned_frames: list[object] = []
            self._owned_widgets: list[object] = []
            self._owned_vars: list[object] = []
            self._root_destroyed = self._hw_stopped = self._hw_stop_failed = False
            self._link_closed = self._link_close_failed = self.closing = False
            self._suppress_cb_ki = 0
            self._close_depth = 0
            self._enter_stack: list[tuple[object, ...]] = []
            self.tk = self.vis = self._tick_after_id = None
            self.hc, self.link = hc, link
            self.vars: dict[str, object] = {}
            self.view = self.status = self.canvas = self.estimate_label = self.listbox = None
            self._status_label = self._save_var = self._save_prompt = None
            self._save_entry = self._save_ok_btn = self._save_cancel_btn = None
            self._pending_save_pose: dict[str, float] | None = None
            self._teleop_lock = threading.Lock()
            self._teleop_pose: dict[str, float] | None = None
            self._teleop_gen = 0
            self._camera_error: str | None = None
            self._hand_base: dict[str, float] = {}
            self.teleop_filter = teleop.TeleopFilter()
            self._camera_stop = threading.Event()
            self._camera_thread: threading.Thread | None = None

            pre_last = {attr: getattr(sys, attr, _MISSING) for attr in _SYS_LAST_ATTRS}
            s["stop_ids"], s["stop_refs"] = _snapshot_caller_exc_ids(pre_last)
            pre_last.clear()
            try:
                tk, ttk = _import_tk()
                from app import visualizer

                self.tk, self.vis = tk, visualizer
                self._init_ui(root, tk, ttk, visualizer, camera, store)
            except BaseException as exc:
                try:
                    s["init_exc"] = exc
                    self._cleanup_failed_init(s)
                except BaseException as exc2:
                    s["cleanup_exc"] = exc2
                    if not s.get("cleanup_done"):
                        _try_ignore(lambda: self._cleanup_failed_init(s))
                    elif s.get("defer") is not None:
                        _try_ignore(lambda: _release_defer(None, s))
                    raise
                raise
        finally:
            try:
                st = s
            except UnboundLocalError:
                st = {}
            try:
                if st.get("defer") is not None:
                    _try_ignore(lambda: _release_defer(None, st))
                sids = st.get("stop_ids")
                if st.get("cleanup_exc") is not None:
                    _scrub_exc(st["cleanup_exc"], sids)  # type: ignore[arg-type]
                if st.get("init_exc") is not None:
                    _scrub_exc(st["init_exc"], sids)  # type: ignore[arg-type]
            finally:
                refs = st.get("stop_refs")
                if isinstance(refs, list):
                    refs.clear()
                st.clear()
                self = root = s = st = refs = None  # type: ignore[assignment]

    def _cleanup_failed_init(self, st: dict[str, object]) -> None:
        """Idempotently clean up partially-built UI state and camera thread on ``App.__init__``
        failure under ``_DeferSignals`` so double interrupts can never leak frames, ``PY_VAR*``
        globals, or worker threads (CARBON-R41-2, CARBON-R42-4)."""
        try:
            defer: object = None
            cleanup_err: BaseException | None = None
            try:
                _ensure_defer(st)
                defer = st.get("defer")
                cleanup_err = _run_all(
                    self._camera_stop.set,
                    self._join_camera_thread,
                    self._cancel_tick,
                    self._unbind_root_destroy,
                    self._restore_grid_weights,
                    self._destroy_owned_widgets,
                    self._clear_tk_refs,
                )
                self._owned_root = None
                st["cleanup_done"] = True
                if cleanup_err is not None:
                    st["cleanup_exc"] = cleanup_err
                    raise cleanup_err
            finally:
                _release_defer(defer, st)
        finally:
            self = defer = cleanup_err = None  # type: ignore[assignment]

    def _finish_failed_enter(self, d: dict[str, object], exc: BaseException | None) -> None:
        """Idempotently roll back a failed/interrupted ``App.__enter__()`` under ``_DeferSignals``
        so double interrupts can never leave servos energized, camera threads running, or caller
        ``report_callback_exception`` / ``sys.last_*`` un-restored (CARBON-R41-2)."""
        try:
            defer: object = None
            try:
                _ensure_defer(d)
                defer = d.get("defer")
                try:
                    entry = d.get("entry")
                    if entry is not None and self._enter_stack and self._enter_stack[-1] is entry:
                        self._enter_stack.pop()
                finally:
                    try:
                        if not d.get("rce_restored"):
                            _restore_safe_rce(
                                bool(d.get("owns_rce", False)),
                                d.get("root_ref"),  # type: ignore[arg-type]
                                d.get("prev_rce", _MISSING),
                                rce_token=d.get("rce_token"),
                            )
                            d["rce_restored"] = True
                    finally:
                        try:
                            if self._needs_close_finish():
                                _try_ignore(self.close)
                        finally:
                            pl = d.get("pre_last")
                            try:
                                if isinstance(pl, dict) and pl:
                                    _restore_sys_last(pl)
                            finally:
                                sids = d.get("stop_ids")
                                if exc is not None:
                                    _scrub_exc(exc, sids)  # type: ignore[arg-type]
                                if isinstance(pl, dict):
                                    pl.clear()
                                refs = d.get("stop_refs")
                                if isinstance(refs, list):
                                    refs.clear()
                                defer = d.get("defer")
                                d.clear()
                                d["done"] = True
                                gc.collect()
            finally:
                _release_defer(defer, d)
        finally:
            self = defer = entry = pl = refs = exc = None  # type: ignore[assignment]

    def __enter__(self) -> App:
        try:
            st: dict[str, object] = {}
            defer = _DeferSignals()
            st["defer"] = defer
            defer.__enter__()
            pre_last = {attr: getattr(sys, attr, _MISSING) for attr in _SYS_LAST_ATTRS}
            st["pre_last"] = pre_last
            stop_ids, stop_refs = _snapshot_caller_exc_ids(pre_last)
            st["stop_ids"], st["stop_refs"] = stop_ids, stop_refs
            _install_safe_rce(self.root, stop_ids, st)
            owns_rce = bool(st.get("owns_rce", False))
            if not owns_rce:
                pre_last.clear()
            entry: tuple[object, ...] = (
                pre_last,
                stop_ids,
                stop_refs,
                owns_rce,
                st.get("root_ref"),
                st.get("prev_rce", _MISSING),
                st["cb_state"],
                st.get("rce_token"),
            )
            st["entry"] = entry
            self._enter_stack.append(entry)
            try:
                defer._cleanup(deliver=True)
            finally:
                if defer not in _DEFER_STACK and st.get("defer") is defer:
                    st.pop("defer", None)
            return self
        except BaseException as exc:
            abort_cw = False
            abort_sids: frozenset[int] | None = None
            try:
                try:
                    abort_sids = st.get("stop_ids")  # type: ignore[assignment]
                    self._finish_failed_enter(st, exc)
                except UnboundLocalError:
                    st = {}
                    self._finish_failed_enter(st, exc)
                if _suppress_cw_sysexit(exc):
                    abort_cw = True
            except BaseException as exc2:
                try:
                    d2 = st
                except UnboundLocalError:
                    d2 = {}
                sids2 = d2.get("stop_ids")
                if abort_sids is None:
                    abort_sids = sids2  # type: ignore[assignment]
                try:
                    if not d2.get("done"):
                        self._finish_failed_enter(d2, exc)
                finally:
                    _scrub_exc(exc2, sids2)  # type: ignore[arg-type]
                    suppress2 = _suppress_cw_sysexit(exc2)
                    exc2 = None
                if suppress2:
                    if not isinstance(exc, SystemExit):
                        raise exc
                    abort_cw = True
                else:
                    raise
            finally:
                self = st = defer = pre_last = stop_refs = entry = None  # type: ignore[assignment]
            if abort_cw:
                _raise_cw_enter_abort(abort_sids)
            raise

    def _needs_close_finish(self) -> bool:
        return (
            not self.closing
            or (not self._hw_stopped and not self._hw_stop_failed)
            or (not self._link_closed and not self._link_close_failed)
            or self.root is not None
            or self._owned_root is not None
        )

    def __exit__(self, _exc_type, exc, tb) -> None:
        try:
            s: dict[str, object] = {
                "had_exc": exc is not None,
                "entry": self._enter_stack[-1] if self._enter_stack else None,
            }
            primary_exc: BaseException | None = None
            defer = _DeferSignals(suppress_delivery=bool(s["had_exc"]))
            s["defer"] = defer
            defer.__enter__()
            inc = False
            try:
                self._suppress_cb_ki += 1
                inc = True
                self.close()
            finally:
                if inc:
                    self._suppress_cb_ki -= 1
            entry = s.get("entry")
            if entry is not None and not s["had_exc"] and entry[6]["interrupted"]:  # type: ignore[index]
                entry[6]["interrupted"] = False  # type: ignore[index]
                raise KeyboardInterrupt
        except BaseException as err:
            primary_exc = err
            try:
                s["close_exc"], s["had_exc"] = err, True
            except UnboundLocalError:
                pass
            if _suppress_cw_sysexit(err):
                primary_exc = None
                return
            raise
        finally:
            try:
                try:
                    self._finish_exit(s, exc, tb)
                except UnboundLocalError:
                    s = {"had_exc": True, "entry": self._enter_stack[-1] if self._enter_stack else None}
                    self._finish_exit(s, exc, tb)
            except BaseException as fin_exc:
                try:
                    st2: dict[str, object] = s
                except UnboundLocalError:
                    st2 = {"had_exc": True, "entry": self._enter_stack[-1] if self._enter_stack else None}
                    s = st2
                sids = st2.get("stop_ids")
                try:
                    if st2:
                        st2["had_exc"] = True
                        self._finish_exit(st2, exc, tb)
                finally:
                    _scrub_exc(fin_exc, sids)  # type: ignore[arg-type]
                    suppress_fin = _suppress_cw_sysexit(fin_exc)
                    fin_exc = None
                if suppress_fin:
                    try:
                        p_exc = primary_exc
                    except UnboundLocalError:
                        p_exc = None
                    if p_exc is not None:
                        try:
                            raise p_exc
                        finally:
                            p_exc = None
                    return
                raise
            finally:
                self = s = defer = entry = _exc_type = exc = tb = primary_exc = None  # type: ignore[assignment]

    def _finish_exit(self, st: dict[str, object], exc: BaseException | None, tb: object) -> None:
        try:
            defer: object = None
            _ensure_defer(st)
            if "entry" not in st:
                st["entry"] = self._enter_stack[-1] if self._enter_stack else None
            entry = st.get("entry")
            pre_last, stop_ids, stop_refs, owns_rce, root_ref, prev_rce, cb_state, rce_token = (
                entry
                if entry is not None
                else (
                    {},
                    st.get("stop_ids"),
                    [],
                    False,
                    None,
                    _MISSING,
                    {"interrupted": False, "had_exc": False, "destroy_exc": None, "destroy_excs": {}},
                    None,
                )
            )
            if entry is not None:
                st["stop_ids"] = stop_ids
                if owns_rce:
                    st["owns_rce"] = True
            body_done = False
            try:
                if self._needs_close_finish():
                    inc = False
                    try:
                        self._suppress_cb_ki += 1
                        inc = True
                        self.close()
                    except BaseException as err:  # noqa: BLE001
                        st.setdefault("close_exc", err)
                        st["had_exc"] = True
                    finally:
                        if inc:
                            self._suppress_cb_ki -= 1
                body_done = True
            finally:
                if body_done:
                    released_rce = False
                    try:
                        released_rce = _restore_safe_rce(owns_rce, root_ref, prev_rce, rce_token=rce_token)
                    finally:
                        try:
                            if owns_rce:
                                _restore_sys_last(pre_last)
                        finally:
                            if entry is not None and self._enter_stack and self._enter_stack[-1] is entry:
                                self._enter_stack.pop()
                            deliver = False
                            try:
                                defer = st.get("defer")
                                deliver = not st.get("had_exc")
                                ce = st.get("close_exc")
                                if isinstance(ce, BaseException):
                                    _scrub_exc(ce, stop_ids)  # type: ignore[arg-type]
                                if exc is not None:
                                    _scrub_exc(exc, stop_ids)  # type: ignore[arg-type]
                                if type(tb) is types.TracebackType:
                                    _clear_tb_locals(tb, stop_ids if stop_ids is not None else frozenset())  # type: ignore[arg-type]
                                should_gc = (owns_rce or released_rce or bool(st.get("owns_rce"))) and (
                                    cb_state["had_exc"] or cb_state["interrupted"] or st.get("had_exc")
                                )
                                destroy_excs = cb_state.get("destroy_excs")
                                if isinstance(destroy_excs, dict):
                                    destroy_excs.pop(id(self), None)
                                if released_rce or (owns_rce and (root_ref is None or root_ref() is None)):
                                    cb_state["destroy_exc"] = None
                                    if isinstance(destroy_excs, dict):
                                        destroy_excs.clear()
                                pre_last.clear()
                                stop_refs.clear()
                                st.clear()
                                entry = ce = exc = tb = root_ref = prev_rce = rce_token = destroy_excs = None
                                if should_gc:
                                    gc.collect()
                            except BaseException:
                                _release_defer(defer, st)
                                raise
                            if defer is not None:
                                defer._cleanup(deliver=deliver)  # type: ignore[union-attr]
        except BaseException:
            try:
                d_cur = defer
            except UnboundLocalError:
                d_cur = None
            _release_defer(d_cur, st)
            d_cur = None
            raise
        finally:
            self = defer = d_cur = entry = ce = exc = tb = root_ref = prev_rce = rce_token = pre_last = stop_refs = cb_state = destroy_excs = None  # type: ignore[assignment]

    def _on_root_destroy(self, event=None, *, _again: bool = True) -> None:
        try:
            root: object = None
            rce: object = None
            cb_state: object = None
            done = False
            owned = self._owned_root() if self._owned_root is not None else None
            target_root = self.root if self.root is not None else owned
            if event is None or getattr(event, "widget", None) is target_root:
                self._root_destroyed = True
                was_closing = self.closing
                self.closing = True
                root = target_root
                bind_id = self._destroy_bind_id or self._pending_destroy_bind_id
                post_cmd = self._post_destroy_cmd
                pre_existing = self._pre_existing_children
                self._pending_destroy_bind_id = None
                step_err = _run_all(
                    self._camera_stop.set,
                    *([] if was_closing else [self._join_camera_thread]),
                    self._cancel_tick,
                    self._clear_tk_refs,
                    lambda: _cleanup_destroyed_root(
                        root, bind_id, pre_existing, skip_cmds=(post_cmd,) if post_cmd else ()
                    ),
                )
                done = True
                if step_err is not None:
                    raise step_err
        except BaseException as exc:
            try:
                did_done = done
            except UnboundLocalError:
                did_done = False
            try:
                cur_root = root
            except UnboundLocalError:
                cur_root = None
            if cur_root is None:
                cur_root = (
                    self.root
                    if self.root is not None
                    else (self._owned_root() if self._owned_root is not None else None)
                )
            if _again and not did_done and (event is None or getattr(event, "widget", None) is cur_root):
                _try_ignore(lambda: self._on_root_destroy(event=None, _again=False))
            rce_root = _resolve_rce_root(cur_root)
            rce = getattr(rce_root, "report_callback_exception", None) if rce_root is not None else None
            cb_state = getattr(rce, "_hand1_cb_state", None)
            if isinstance(cb_state, dict):
                holders = getattr(rce, "_hand1_rce_holders", None)
                if self._close_depth > 0 or self._enter_stack:
                    destroy_excs = cb_state.get("destroy_excs")
                    if isinstance(destroy_excs, dict):
                        destroy_excs.setdefault(id(self), exc)
                    elif cb_state.get("destroy_exc") is None:
                        cb_state["destroy_exc"] = exc
                    if isinstance(exc, KeyboardInterrupt):
                        cb_state["interrupted"] = True
                    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                        _quit_tk_root(rce_root)
                    return
                if cur_root is rce_root and not holders:
                    if cb_state.get("destroy_exc") is None:
                        cb_state["destroy_exc"] = exc
                    if isinstance(exc, KeyboardInterrupt):
                        cb_state["interrupted"] = True
                    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                        _quit_tk_root(rce_root)
                    return
            raise
        finally:
            self = root = cur_root = rce_root = owned = target_root = event = rce = cb_state = holders = destroy_excs = None  # type: ignore[assignment]

    def _new_tk_var(self, var_cls, root, value):
        """Allocate and register a ``tkinter.Variable`` before calling ``__init__`` so a
        mid-``__init__`` ``KeyboardInterrupt`` (after ``self._tk = master.tk`` and before
        ``self._name`` is assigned) is always detached by ``_clear_tk_refs()`` and never
        triggers an unraisable ``Variable.__del__`` ``AttributeError`` or off-thread
        ``Tcl_AsyncDelete``."""
        if isinstance(var_cls, type):
            var = var_cls.__new__(var_cls)
            d = getattr(var, "__dict__", None)
            if type(d) is dict:
                d.setdefault("_name", "")
                if not hasattr(var, "_tk"):
                    d["_tk"] = None
            self._owned_vars.append(var)
            try:
                var_cls.__init__(var, master=root, value=value)
            except BaseException:
                var = None
                d = None
                raise
            return var
        var = var_cls(master=root, value=value)
        self._owned_vars.append(var)
        return var

    def _init_ui(self, root, tk, ttk, visualizer, camera: int | None, store: PoseStore | None) -> None:
        self.store = store or PoseStore()
        home = K.home_pose()
        self.presets = load_presets()
        root_children = getattr(root, "children", None)
        pre_existing = frozenset(root_children) if isinstance(root_children, dict) else frozenset()
        self._pre_existing_children = pre_existing
        self.root = root
        try:
            self._owned_root = weakref.ref(root)
        except TypeError:
            self._owned_root = None
        root_tk = getattr(root, "tk", None)
        w_path = getattr(root, "_w", ".")
        pre_destroy_script: str | None = None
        pre_root_cmds: frozenset[str] | None = None
        if _is_live_tkapp(root_tk):
            try:
                pre_destroy_script = str(root_tk.call("bind", w_path, "<Destroy>"))
            except Exception:  # noqa: BLE001, S110
                pass
            rc = getattr(root, "_tclCommands", None)
            if isinstance(rc, list):
                pre_root_cmds = frozenset(c for c in rc if isinstance(c, str))
        self._pre_destroy_state = (pre_destroy_script, pre_root_cmds)
        self._destroy_bind_id = root.bind("<Destroy>", self._on_root_destroy, add="+")
        self._pre_destroy_state = None
        has_destroy_trace = False
        if _is_live_tkapp(root_tk) and callable(getattr(root, "_register", None)):
            try:
                has_destroy_trace = bool(root_tk.call("info", "commands", "::destroy"))
            except Exception:  # noqa: BLE001
                has_destroy_trace = False
        if self._owned_root is not None and (
            has_destroy_trace or (callable(getattr(root, "bindtags", None)) and callable(getattr(root, "bind_class", None)))
        ):
            app_ref = weakref.ref(self)
            root_ref = self._owned_root
            detach_box = self._detach_after_destroy_box
            cmd_box = self._post_destroy_cmd_box
            tag_box = self._post_destroy_tag_box
            trace_box = self._post_destroy_trace_box

            def _post_destroy(
                *args,
                _ar=app_ref,
                _rr=root_ref,
                _tb=tag_box,
                _db=detach_box,
                _cb=cmd_box,
                _trb=trace_box,
            ) -> None:
                ev = args[0] if len(args) == 1 else None
                tr_target, tr_exec = _trb[0]
                _run_post_destroy(
                    ev, _ar, _rr, _tb[0], _db, _cb, trace_target=tr_target, exec_trace=tr_exec, trace_args=args
                )

            if _is_live_tkapp(root_tk):
                try:
                    self._pre_post_destroy_cmds = frozenset(
                        str(c) for c in root_tk.splitlist(root_tk.call("info", "commands", "*_post_destroy"))
                    )
                except Exception:  # noqa: BLE001, S110
                    pass
            if has_destroy_trace:
                exec_trace = w_path != "."
                self._post_destroy_trace_target = "::destroy"
                self._post_destroy_exec_trace = exec_trace
                trace_box[0] = ("::destroy", exec_trace)
                post_cmd = root._register(_post_destroy, needcleanup=0)
                self._post_destroy_cmd = post_cmd
                cmd_box[0] = post_cmd
                self._pre_post_destroy_cmds = None
                if exec_trace:
                    root_tk.call("trace", "add", "execution", "::destroy", "leave", post_cmd)
                root_tk.call("trace", "add", "command", "::destroy", "delete", post_cmd)
            else:
                post_tag = f"_hand1_post_destroy_{id(root)}_{id(self)}"
                self._post_destroy_tag = post_tag
                tag_box[0] = post_tag
                post_cmd = root.bind_class(post_tag, "<Destroy>", _post_destroy)
                self._post_destroy_cmd = post_cmd
                cmd_box[0] = post_cmd
                self._pre_post_destroy_cmds = None
                cur_tags = root.bindtags()
                if post_tag not in cur_tags:
                    root.bindtags((*cur_tags, post_tag))
        root_tk = None
        self.pose = dict(home)
        self.shown = dict(home)
        self.dirty = True
        self._hand_base = {n: home[n] for n in teleop.hand_joints()}
        self.teleop_filter.reset(self._hand_base)
        self.last_query = 0
        self.view = self._new_tk_var(tk.StringVar, root, "iso")
        self.status = self._new_tk_var(tk.StringVar, root, "outputs off: press Enable")
        self.note = ""  # shown with the status
        self.action_error = ""  # persistent error from Enable / Save / Delete / Load (hand1-firmware-app-3)
        self.tick_error = ""  # transient error from background P / H / Q ticks
        self.camera_error = ""  # persistent error from camera thread
        self.was_enabled = False  # the outputs are on, as far as the app knows: set by Enable and by each status query
        self.stop_pending = False  # STOP pressed and X not yet taken: nothing that keeps the hand on goes out

        left = ttk.Frame(root, padding=6)
        self._owned_frames.append(left)
        left.grid(row=0, column=0, sticky="ns")
        for i, j in enumerate(P.JOINTS):
            ttk.Label(left, text=f"{j.code} {j.name}").grid(row=i, column=0, sticky="w")
            var = self.vars[j.name] = self._new_tk_var(tk.DoubleVar, root, j.home)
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

        mid = ttk.Frame(root, padding=6)
        self._owned_frames.append(mid)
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
        self._owned_frames.append(right)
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
        self._save_var = self._new_tk_var(tk.StringVar, root, "")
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
        col_cfg = root.grid_columnconfigure(1)
        row_cfg = root.grid_rowconfigure(0)
        self._saved_grid_weights = (
            int(col_cfg["weight"]) if isinstance(col_cfg, dict) and "weight" in col_cfg else 0,
            int(row_cfg["weight"]) if isinstance(row_cfg, dict) and "weight" in row_cfg else 0,
        )
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        owned: list[object] = []
        cur_children = getattr(root, "children", None)
        if isinstance(cur_children, dict):
            for key, child in cur_children.items():
                if key not in pre_existing:
                    _collect_tk_widgets(child, owned)
        self._owned_widgets = owned
        self.refresh_list()
        self.redraw()
        rtk_after = getattr(root, "tk", None)
        pre_after_ids: frozenset[str] | None = None
        pre_after_cmds: frozenset[str] | None = None
        if _is_live_tkapp(rtk_after):
            try:
                pre_after_ids = frozenset(str(x) for x in rtk_after.splitlist(rtk_after.call("after", "info")))
            except Exception:  # noqa: BLE001, S110
                pass
            rc_after = getattr(root, "_tclCommands", None)
            if isinstance(rc_after, list):
                pre_after_cmds = frozenset(c for c in rc_after if isinstance(c, str))
        rtk_after = None
        self._pre_tick_after_state = (pre_after_ids, pre_after_cmds)
        self._tick_after_id = root.after(HEARTBEAT_MS, self.tick)
        self._pre_tick_after_state = None
        if camera is not None:
            th = threading.Thread(target=self.camera_loop, args=(camera,), daemon=True)
            try:
                th.start()
                self._camera_thread = th
            except BaseException:
                limbo = getattr(threading, "_limbo", None)
                if th.is_alive() or (isinstance(limbo, dict) and th in limbo):
                    self._camera_thread = th
                raise

    @property
    def teleop_pose(self) -> dict[str, float] | None:
        with self._teleop_lock:
            return None if self._teleop_pose is None else dict(self._teleop_pose)

    @teleop_pose.setter
    def teleop_pose(self, value: dict[str, float] | None) -> None:
        with self._teleop_lock:
            self._teleop_pose = None if value is None else dict(value)

    def _clear_teleop(self) -> None:
        with self._teleop_lock:
            self._teleop_pose = None
            self._teleop_gen += 1
            self.teleop_filter.reset(self._hand_base)

    def _compose_status(self, base: str) -> str:
        parts = [p for p in (base, self.note, self.action_error, self.tick_error, self.camera_error) if p]
        return ". ".join(parts)

    def _set_status(self, text: str) -> None:
        if self.status is not None:
            self.status.set(text)

    def _tcl_error(self) -> type[BaseException] | tuple[()]:
        return () if self.tk is None else self.tk.TclError

    def _cancel_tick(self, *, _again: bool = True) -> None:
        try:
            after_id, root = self._tick_after_id, self.root
            rtk: object = None
            rc: object = None
            if after_id is not None and root is not None:
                try:
                    root.after_cancel(after_id)
                except Exception:  # noqa: BLE001, S110 - timer already fired or window gone
                    pass
            self._tick_after_id = None
            pre_after = self._pre_tick_after_state
            if after_id is None and pre_after is not None and root is not None:
                pre_ids, pre_cmds = pre_after
                rtk = getattr(root, "tk", None)
                if _is_live_tkapp(rtk):
                    if pre_ids is not None:
                        try:
                            cur_ids = [str(x) for x in rtk.splitlist(rtk.call("after", "info"))]
                            for aid in cur_ids:
                                if aid not in pre_ids:
                                    try:
                                        root.after_cancel(aid)
                                    except Exception:  # noqa: BLE001, S110
                                        pass
                        except Exception:  # noqa: BLE001, S110
                            pass
                    if pre_cmds is not None:
                        rc = getattr(root, "_tclCommands", None)
                        if isinstance(rc, list):
                            delta = [c for c in tuple(rc) if isinstance(c, str) and c not in pre_cmds]
                            if delta:
                                box: list[object] = [rtk]
                                try:
                                    _delete_tcl_commands(delta, box)
                                finally:
                                    box.clear()
                                for c in delta:
                                    try:
                                        rc.remove(c)
                                    except ValueError:
                                        pass
            self._pre_tick_after_state = None
        except BaseException:
            if _again:
                _try_ignore(lambda: self._cancel_tick(_again=False))
            self._tick_after_id = None
            self._pre_tick_after_state = None
            raise
        finally:
            after_id = root = rtk = rc = pre_after = None

    def _join_camera_thread(self) -> None:
        th = self._camera_thread
        if th is None or th is threading.current_thread():
            return
        limbo = getattr(threading, "_limbo", None)
        if isinstance(limbo, dict) and th in limbo:
            started = getattr(th, "_started", None)
            if started is not None:
                started.wait(timeout=0.5)
        if th.is_alive():
            th.join(timeout=0.5)

    def _unbind_root_destroy(self, *, _again: bool = True) -> None:
        try:
            bind_id, root = self._destroy_bind_id, self.root
            post_tag, post_cmd = self._post_destroy_tag, self._post_destroy_cmd
            trace_target, exec_trace = self._post_destroy_trace_target, self._post_destroy_exec_trace
            rtk: object = None
            rc: object = None
            if bind_id and root is not None:
                try:
                    root.unbind("<Destroy>", bind_id)
                except Exception:  # noqa: BLE001, S110 - root already gone
                    pass
            self._destroy_bind_id = None
            pre_dest = self._pre_destroy_state
            if not bind_id and pre_dest is not None and root is not None:
                pre_script, pre_cmds = pre_dest
                rtk = getattr(root, "tk", None)
                if _is_live_tkapp(rtk):
                    w_path = getattr(root, "_w", ".")
                    if pre_script is not None:
                        try:
                            rtk.call("bind", w_path, "<Destroy>", pre_script)
                        except Exception:  # noqa: BLE001, S110
                            pass
                    if pre_cmds is not None:
                        rc = getattr(root, "_tclCommands", None)
                        if isinstance(rc, list):
                            delta = [c for c in tuple(rc) if isinstance(c, str) and c not in pre_cmds]
                            if delta:
                                box: list[object] = [rtk]
                                try:
                                    _delete_tcl_commands(delta, box)
                                finally:
                                    box.clear()
                                for c in delta:
                                    try:
                                        rc.remove(c)
                                    except ValueError:
                                        pass
            self._pre_destroy_state = None
            if (post_tag or post_cmd) and root is not None:
                _delete_post_destroy_binding(
                    root, post_tag, post_cmd, trace_target=trace_target, exec_trace=exec_trace, remove_tag=True
                )
            pre_pd = self._pre_post_destroy_cmds
            if pre_pd is not None and root is not None:
                rtk = getattr(root, "tk", None)
                if _is_live_tkapp(rtk):
                    try:
                        cur_pd = [str(c) for c in rtk.splitlist(rtk.call("info", "commands", "*_post_destroy"))]
                        for cname in cur_pd:
                            if cname not in pre_pd:
                                _delete_post_destroy_binding(
                                    root, None, cname, trace_target=trace_target, exec_trace=exec_trace
                                )
                    except Exception:  # noqa: BLE001, S110
                        pass
            self._pre_post_destroy_cmds = None
            self._post_destroy_tag = self._post_destroy_cmd = self._post_destroy_trace_target = None
            self._post_destroy_exec_trace = False
            if self._post_destroy_cmd_box:
                self._post_destroy_cmd_box[0] = None
            if self._post_destroy_tag_box:
                self._post_destroy_tag_box[0] = None
            if self._post_destroy_trace_box:
                self._post_destroy_trace_box[0] = (None, False)
        except BaseException:
            if _again:
                _try_ignore(lambda: self._unbind_root_destroy(_again=False))
            self._destroy_bind_id = self._post_destroy_tag = self._post_destroy_cmd = self._post_destroy_trace_target = None
            self._post_destroy_exec_trace = False
            self._pre_destroy_state = self._pre_post_destroy_cmds = None
            if self._post_destroy_cmd_box:
                self._post_destroy_cmd_box[0] = None
            if self._post_destroy_tag_box:
                self._post_destroy_tag_box[0] = None
            if self._post_destroy_trace_box:
                self._post_destroy_trace_box[0] = (None, False)
            raise
        finally:
            bind_id = post_tag = post_cmd = trace_target = root = rtk = rc = pre_dest = pre_pd = None

    def _restore_grid_weights(self, *, _again: bool = True) -> None:
        try:
            saved, root = self._saved_grid_weights, self.root
            if saved is not None and root is not None:
                col1_weight, row0_weight = saved
                try:
                    root.columnconfigure(1, weight=col1_weight)
                except Exception:  # noqa: BLE001, S110 - root already gone
                    pass
                try:
                    root.rowconfigure(0, weight=row0_weight)
                except Exception:  # noqa: BLE001, S110 - root already gone
                    pass
            self._saved_grid_weights = None
        except BaseException:
            if _again:
                _try_ignore(lambda: self._restore_grid_weights(_again=False))
            self._saved_grid_weights = None
            raise
        finally:
            saved = root = None

    def _destroy_owned_widgets(self, *, _again: bool = True) -> None:
        """Destroy and detach partially-built UI frames and any half-registered children on
        ``App.__init__`` failure without touching the caller-owned ``root`` window or
        pre-existing caller widgets. Retries once on ``BaseException`` before re-raising."""
        try:
            widgets: list[object] = []
            to_destroy: list[object] = []
            seen_destroy: set[int] = set()
            root = root_children = child = frame = w = first_exc = None
            for attempt in range(2):
                try:
                    if self._owned_widgets:
                        widgets.extend(self._owned_widgets)
                        self._owned_widgets.clear()
                    if self._owned_frames:
                        for frame in self._owned_frames:
                            fid = id(frame)
                            if fid not in seen_destroy:
                                seen_destroy.add(fid)
                                to_destroy.append(frame)
                        frame = None
                        self._owned_frames.clear()
                    root = self.root
                    pre_existing = self._pre_existing_children
                    if root is not None and pre_existing is not None:
                        root_children = getattr(root, "children", None)
                        if isinstance(root_children, dict):
                            for key in [k for k in tuple(root_children) if k not in pre_existing]:
                                child = root_children.pop(key, None)
                                if child is not None:
                                    cid = id(child)
                                    if cid not in seen_destroy:
                                        seen_destroy.add(cid)
                                        to_destroy.append(child)
                                child = None
                    while to_destroy:
                        w = to_destroy.pop()
                        _collect_tk_widgets(w, widgets)
                        try:
                            w.destroy()
                        except Exception:  # noqa: BLE001, S110 - widget already gone or half-created
                            pass
                        w = None
                    if widgets:
                        _detach_tk_widgets(widgets)
                    break
                except BaseException as exc:  # noqa: BLE001 - retry remaining widgets once then re-raise
                    if attempt == 0:
                        first_exc = exc
                        if w is not None:
                            to_destroy.append(w)
                            w = None
                    else:
                        break
            if first_exc is not None:
                raise first_exc
        except BaseException:
            if _again and (
                self._owned_frames
                or self._owned_widgets
                or (
                    self.root is not None
                    and self._pre_existing_children is not None
                    and isinstance(getattr(self.root, "children", None), dict)
                    and any(k not in self._pre_existing_children for k in self.root.children)
                )
            ):
                _try_ignore(lambda: self._destroy_owned_widgets(_again=False))
            raise
        finally:
            self._owned_frames.clear()
            self._owned_widgets.clear()
            try:
                widgets.clear()
                to_destroy.clear()
                seen_destroy.clear()
            except UnboundLocalError:
                pass
            root = root_children = child = frame = w = first_exc = None

    def _clear_tk_refs(self, *, _again: bool = True) -> None:
        """Break all App -> Tkapp/widget/variable references on the Tk creator thread so a slow
        _camera_thread outliving join(timeout=0.5) or a caller-held App reference can never
        deallocate TkappObject off-thread. Detaches non-root owned widgets (never root.tk
        itself, so calling this inside <Destroy> never disrupts Tk.destroy()). Retries once if
        a ``BaseException`` interrupts teardown before re-raising."""
        try:
            pending_vars: list[object] = []
            seen_vars: set[int] = set()
            non_root: list[object] = []
            var = first_exc = None
            for attempt in range(2):
                try:
                    if self.root is not None and not self._root_destroyed:
                        err = _run_all(
                            *(
                                step
                                for active, step in (
                                    (
                                        self._tick_after_id is not None or self._pre_tick_after_state is not None,
                                        self._cancel_tick,
                                    ),
                                    (
                                        bool(
                                            self._destroy_bind_id
                                            or self._post_destroy_tag
                                            or self._post_destroy_cmd
                                            or self._post_destroy_trace_target
                                            or self._pre_destroy_state is not None
                                            or self._pre_post_destroy_cmds is not None
                                        ),
                                        self._unbind_root_destroy,
                                    ),
                                    (self._saved_grid_weights is not None, self._restore_grid_weights),
                                )
                                if active
                            )
                        )
                        first_exc = first_exc or err
                    if self._root_destroyed and self._destroy_bind_id and self._pending_destroy_bind_id is None:
                        self._pending_destroy_bind_id = self._destroy_bind_id
                    self._tick_after_id = self._destroy_bind_id = self._saved_grid_weights = self._pending_save_pose = None
                    self._pre_destroy_state = self._pre_post_destroy_cmds = self._pre_tick_after_state = None
                    if (
                        self._owned_vars
                        or self.vars
                        or self.view is not None
                        or self.status is not None
                        or self._save_var is not None
                    ):
                        candidates = (*self._owned_vars, *self.vars.values(), self.view, self.status, self._save_var)
                        pending_vars.extend(
                            v for v in candidates if v is not None and id(v) not in seen_vars and not seen_vars.add(id(v))
                        )
                        candidates = ()
                        self._owned_vars.clear()
                        self.vars.clear()
                        self.view = self.status = self._save_var = None
                    if self._owned_widgets:
                        non_root.extend(self._owned_widgets)
                        self._owned_widgets.clear()
                    if self._owned_frames:
                        non_root.extend(self._owned_frames)
                        self._owned_frames.clear()
                    non_root.extend(
                        w
                        for w in (
                            self.canvas,
                            self.listbox,
                            self.estimate_label,
                            self._status_label,
                            self._save_prompt,
                            self._save_entry,
                            self._save_ok_btn,
                            self._save_cancel_btn,
                        )
                        if w is not None
                    )
                    self.canvas = self.listbox = self.estimate_label = self._status_label = None
                    self._save_prompt = self._save_entry = self._save_ok_btn = self._save_cancel_btn = None
                    self.root = None
                    while pending_vars:
                        var = pending_vars.pop()
                        _detach_tk_var(var)
                        var = None
                    if non_root:
                        _detach_tk_widgets(non_root)
                    break
                except BaseException as exc:  # noqa: BLE001 - retry remaining vars/widgets once then re-raise
                    if attempt == 0:
                        if first_exc is None:
                            first_exc = exc
                        if var is not None:
                            if _is_live_tkapp(getattr(var, "_tk", None)):
                                pending_vars.append(var)
                            var = None
                    else:
                        break
            if first_exc is not None:
                raise first_exc
        except BaseException:
            if _again and (
                self.root is not None
                or self._owned_vars
                or self.vars
                or self.view is not None
                or self.status is not None
                or self._save_var is not None
                or self._owned_widgets
                or self._owned_frames
                or self.canvas is not None
            ):
                _try_ignore(lambda: self._clear_tk_refs(_again=False))
            raise
        finally:
            if self._root_destroyed and self._destroy_bind_id and self._pending_destroy_bind_id is None:
                self._pending_destroy_bind_id = self._destroy_bind_id
            self._tick_after_id = self._destroy_bind_id = self._saved_grid_weights = self._pending_save_pose = None
            self._owned_vars.clear()
            self.vars.clear()
            self._owned_widgets.clear()
            self._owned_frames.clear()
            self.view = self.status = self._save_var = self.canvas = self.listbox = None
            self.estimate_label = self._status_label = self._save_prompt = self._save_entry = None
            self._save_ok_btn = self._save_cancel_btn = self.root = None
            try:
                pending_vars.clear()
                seen_vars.clear()
                non_root.clear()
            except UnboundLocalError:
                pass
            var = first_exc = None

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

    def clear_stop_note(self) -> None:
        # "the sliders are back at the open pose" stops being true once the operator picks another pose
        if self.note == STOP_NOTE:
            self.note = ""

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

    def stop(self) -> None:
        self.action_error = ""
        self.stop_pending = True
        self.release()
        self.send_stop()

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

    def release(self) -> None:
        # after any stop the next Enable must open the hand, never jump back into the grasp it was stopped in
        self.was_enabled = False
        self._close_save_prompt(clear_teleop=False, ignore_tk_errors=True)
        self._clear_teleop()  # a camera frame from before the stop must not replace the open pose
        self.apply(K.home_pose())
        self.note = STOP_NOTE

    def tick(self) -> None:
        self._cancel_tick()
        if self.closing or self.root is None:
            return
        try:
            self.step()
        finally:  # an error in one tick must not end the heartbeat, the status or the STOP retries
            if not self.closing and self.root is not None:
                self._tick_after_id = self.root.after(HEARTBEAT_MS, self.tick)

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

    def redraw(self) -> None:
        if self.canvas is not None and self.view is not None:
            self.vis.draw(self.canvas, self.shown, self.view.get())

    def refresh_list(self) -> None:
        if self.listbox is None:
            return
        self.listbox.delete(0, "end")
        for name in self.store.names():
            self.listbox.insert("end", name)

    def selected(self) -> str | None:
        if self.listbox is None:
            return None
        sel = self.listbox.curselection()
        return self.listbox.get(sel[0]) if sel else None

    def _close_save_prompt(self, *, clear_teleop: bool = True, ignore_tk_errors: bool = False) -> None:
        was_open = self._pending_save_pose is not None
        self._pending_save_pose = None
        tcl_error = self._tcl_error()
        try:
            if self._save_var is not None:
                self._save_var.set("")
            if self._save_prompt is not None:
                self._save_prompt.pack_forget()
        except BaseException as exc:
            if ignore_tk_errors and tcl_error and isinstance(exc, tcl_error):
                pass
            elif tcl_error and isinstance(exc, tcl_error) and self.closing:
                pass
            else:
                raise
        finally:
            if clear_teleop and was_open:
                self._clear_teleop()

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

    def _on_save_return(self, _event=None) -> str:
        self.commit_save_pose()
        return "break"

    def _on_save_escape(self, _event=None) -> str:
        self.cancel_save_pose()
        return "break"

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
        tcl_error = self._tcl_error()
        if self._pending_save_pose is not None:
            try:
                if self._save_entry is not None:
                    self._save_entry.focus_set()
            except BaseException as exc:
                if tcl_error and isinstance(exc, tcl_error) and self.closing:
                    return
                raise
            return
        self._pending_save_pose = dict(self.pose)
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

    def commit_save_pose(self) -> None:
        """Save the pose snapshotted when Save was clicked under the name in the inline prompt,
        then close the prompt and resume live teleop tracking."""
        pose = self._pending_save_pose
        if pose is None:
            return
        if self.closing:
            self._close_save_prompt()
            return
        tcl_error = self._tcl_error()
        try:
            name = self._save_var.get() if self._save_var is not None else ""
        except BaseException as exc:
            self._close_save_prompt(ignore_tk_errors=True)
            if tcl_error and isinstance(exc, tcl_error) and self.closing:
                return
            raise
        self._close_save_prompt()
        self._persist_pose(name, pose)

    def cancel_save_pose(self) -> None:
        """Cancel the inline Save-pose prompt without saving and resume live teleop tracking."""
        self._close_save_prompt()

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

    def camera_loop(self, camera: int) -> None:
        if self.closing or self._camera_stop.is_set():
            return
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

    def _stop_hardware_and_link(self, *, _again: bool = True) -> None:
        """Stop camera, send hardware stop (X) before closing link, close link, and join camera.
        Completes ``hc.stop()`` attempts (tolerating double interrupts) BEFORE closing the link,
        retries link close once on ``BaseException`` before latching ``_link_close_failed``,
        never latches ``_hw_stopped = True`` on a closed-link error, and never re-retries plain
        Exceptions across teardown layers (NEON-R41-6, CARBON-R41-4)."""
        try:
            first_exc: BaseException | None = None
            err: BaseException | None = None
            hw_tried = False
            try:
                first_exc = _retry_ki(self._camera_stop.set)
            finally:
                try:
                    for attempt in range(3):
                        try:
                            hw_tried = True
                            if self._hw_stopped or self._hw_stop_failed or self._link_closed:
                                break
                            self.hc.stop()
                            self._hw_stopped = True
                            break
                        except (HandError, LinkError, *_SERIAL_ERRORS):
                            self._hw_stop_failed = True
                            break
                        except Exception as exc:  # noqa: BLE001
                            self._hw_stop_failed = True
                            first_exc = first_exc or exc
                            break
                        except BaseException as exc:  # noqa: BLE001
                            first_exc = first_exc or exc
                            if attempt == 2:
                                self._hw_stop_failed = True
                                break
                finally:
                    try:
                        if _again and not hw_tried:
                            _try_ignore(lambda: self._stop_hardware_and_link(_again=False))
                    finally:
                        try:
                            for attempt in range(2):
                                try:
                                    if self._link_closed or self._link_close_failed:
                                        break
                                    self.link.close()
                                    self._link_closed = True
                                    break
                                except (LinkError, *_SERIAL_ERRORS):
                                    self._link_closed = True
                                    break
                                except Exception as exc:  # noqa: BLE001
                                    self._link_close_failed = True
                                    first_exc = first_exc or exc
                                    break
                                except BaseException as exc:  # noqa: BLE001
                                    first_exc = first_exc or exc
                                    if attempt == 1:
                                        self._link_close_failed = True
                                        break
                        finally:
                            err = _retry_ki(self._join_camera_thread)
                            first_exc = first_exc or err
            if first_exc is not None:
                raise first_exc
        finally:
            first_exc = err = None

    def close(self) -> None:
        try:
            s: dict[str, object] = {}
            primary_exc: BaseException | None = None
            defer = _DeferSignals()
            s["defer"] = defer
            defer.__enter__()
            pre_last = {attr: getattr(sys, attr, _MISSING) for attr in _SYS_LAST_ATTRS}
            s["pre_last"] = pre_last
            stop_ids, stop_refs = _snapshot_caller_exc_ids(pre_last)
            s["stop_ids"], s["stop_refs"] = stop_ids, stop_refs
            root = self.root if self.root is not None else (self._owned_root() if self._owned_root is not None else None)
            s["root"] = root
            if self._owned_widgets:
                s["owned"] = list(self._owned_widgets)
            _install_safe_rce(root, stop_ids, s)
            cb_state = s["cb_state"]
            if not s.get("owns_rce"):
                pre_last.clear()
            self.closing = True
            self._stop_hardware_and_link()
            self._cancel_tick()
            _teardown_app_root(self, root, s.get("owned", ()))  # type: ignore[arg-type]
            destroy_excs = cb_state.get("destroy_excs")  # type: ignore[union-attr]
            if isinstance(destroy_excs, dict):
                d_exc = destroy_excs.pop(id(self), None)
            else:
                d_exc = cb_state.get("destroy_exc")  # type: ignore[union-attr]
                if isinstance(d_exc, BaseException):
                    cb_state["destroy_exc"] = None  # type: ignore[index]
            if isinstance(d_exc, BaseException):
                if isinstance(d_exc, KeyboardInterrupt):
                    cb_state["interrupted"] = False  # type: ignore[index]
                raise d_exc
            if not self._suppress_cb_ki and cb_state["interrupted"]:  # type: ignore[index]
                cb_state["interrupted"] = False  # type: ignore[index]
                raise KeyboardInterrupt
        except BaseException as err:
            primary_exc = err
            try:
                s["close_exc"] = err
            except UnboundLocalError:
                pass
            if _suppress_cw_sysexit(err):
                # Re-raising SystemExit into CallWrapper.__call__ outside mainloop() parks it
                # in _tkinter's global errorInCmd slot and poisons future mainloops (CARBON-R42-3).
                primary_exc = None
                return
            raise
        finally:
            try:
                try:
                    self._finish_close(s)
                except UnboundLocalError:
                    s = {"had_exc": True}
                    self._finish_close(s)
            except BaseException as fin_exc:
                try:
                    st2: dict[str, object] = s
                except UnboundLocalError:
                    st2 = {}
                sids = st2.get("stop_ids")
                try:
                    if st2 or self._needs_close_finish():
                        st2["had_exc"] = True
                        self._finish_close(st2)
                finally:
                    _scrub_exc(fin_exc, sids)  # type: ignore[arg-type]
                    suppress_fin = _suppress_cw_sysexit(fin_exc)
                    fin_exc = None
                if suppress_fin:
                    try:
                        p_exc = primary_exc
                    except UnboundLocalError:
                        p_exc = None
                    if p_exc is not None:
                        try:
                            raise p_exc
                        finally:
                            p_exc = None
                    return
                raise
            finally:
                self = s = defer = root = d_exc = destroy_excs = pre_last = stop_ids = stop_refs = cb_state = primary_exc = None  # type: ignore[assignment]

    def _finish_close(self, st: dict[str, object]) -> None:
        try:
            defer: object = None
            _ensure_defer(st)
            close_exc = st.get("close_exc")
            cleanup_exc: BaseException | None = None
            root = st.get("root")
            owned = st.get("owned")
            if not isinstance(owned, list):
                owned = []
            body_done = False
            try:
                try:
                    self.closing = True
                    steps = []
                    if (not self._hw_stopped and not self._hw_stop_failed) or (
                        not self._link_closed and not self._link_close_failed
                    ):
                        steps.append(self._stop_hardware_and_link)
                    if self._tick_after_id is not None:
                        steps.append(self._cancel_tick)
                    if root is None:
                        root = (
                            self.root
                            if self.root is not None
                            else (self._owned_root() if self._owned_root is not None else None)
                        )
                    if _needs_root_teardown(root, self._root_destroyed):
                        if not owned and self._owned_widgets:
                            owned = list(self._owned_widgets)
                        steps.append(lambda: _teardown_app_root(self, root, owned))
                    step_err = _run_all(*steps)
                    if close_exc is None and step_err is not None:
                        close_exc = step_err
                    step_err = None
                    owned.clear()
                    if (
                        root is None
                        or not _is_live_tkapp(getattr(root, "tk", None))
                        or _is_root_destroy_in_progress(root)
                    ):
                        try:
                            self._clear_tk_refs()
                        except BaseException as err:
                            cleanup_exc = err
                            raise
                    body_done = True
                finally:
                    if root is None or not _is_live_tkapp(getattr(root, "tk", None)):
                        self._owned_root = None
                    root = None
            finally:
                if body_done or cleanup_exc is not None:
                    owns_rce = bool(st.get("owns_rce", False))
                    rce_root_ref = st.get("root_ref")
                    pre_last_d = st.get("pre_last")
                    sids = st.get("stop_ids")
                    cb_st = st.get("cb_state")
                    released_rce = False
                    try:
                        released_rce = _restore_safe_rce(
                            owns_rce,
                            rce_root_ref,  # type: ignore[arg-type]
                            st.get("prev_rce", _MISSING),
                            rce_token=st.get("rce_token"),
                        )
                    finally:
                        try:
                            if isinstance(pre_last_d, dict) and pre_last_d:
                                _restore_sys_last(pre_last_d)
                        finally:
                            had_exc = True
                            try:
                                defer = st.get("defer")
                                if cleanup_exc is not None:
                                    _scrub_exc(cleanup_exc, sids)  # type: ignore[arg-type]
                                if isinstance(close_exc, BaseException):
                                    _scrub_exc(close_exc, sids)  # type: ignore[arg-type]
                                had_exc = close_exc is not None or cleanup_exc is not None or bool(st.get("had_exc"))
                                should_gc = (owns_rce or released_rce or bool(pre_last_d)) and (
                                    had_exc
                                    or (isinstance(cb_st, dict) and (cb_st.get("had_exc") or cb_st.get("interrupted")))
                                )
                                if isinstance(cb_st, dict):
                                    destroy_excs = cb_st.get("destroy_excs")
                                    if isinstance(destroy_excs, dict):
                                        destroy_excs.pop(id(self), None)
                                    if released_rce or (
                                        owns_rce and (rce_root_ref is None or rce_root_ref() is None)  # type: ignore[operator]
                                    ):
                                        cb_st["destroy_exc"] = None
                                        if isinstance(destroy_excs, dict):
                                            destroy_excs.clear()
                                if isinstance(pre_last_d, dict):
                                    pre_last_d.clear()
                                refs = st.get("stop_refs")
                                if isinstance(refs, list):
                                    refs.clear()
                                st.clear()
                                close_exc = cleanup_exc = owned = pre_last_d = cb_st = destroy_excs = refs = steps = rce_root_ref = None  # type: ignore[assignment]
                                if should_gc:
                                    gc.collect()
                            except BaseException:
                                _release_defer(defer, st)
                                raise
                            if defer is not None:
                                defer._cleanup(deliver=not had_exc)  # type: ignore[union-attr]
        except BaseException:
            try:
                d_cur = defer
            except UnboundLocalError:
                d_cur = None
            _release_defer(d_cur, st)
            d_cur = None
            raise
        finally:
            self = defer = d_cur = close_exc = cleanup_exc = root = owned = pre_last_d = cb_st = destroy_excs = refs = steps = rce_root_ref = None  # type: ignore[assignment]


def _stop_hw_and_close_link(
    hc: HandClient,
    link,
    *,
    _again: bool = True,
    _stop_hw: bool = True,
    _close_link: bool = True,
    suppress_recovered_ki: bool = False,
    ran_box: list[bool] | None = None,
) -> None:
    """Send hardware stop (X) with up to 3 attempts on KeyboardInterrupt/SystemExit BEFORE
    closing *link*, matching ``App._stop_hardware_and_link()``'s stop-before-close guarantee,
    and propagate *first_exc* unless a primary exception is already escaping and only a
    recovered ``KeyboardInterrupt`` occurred (CARBON-R41-4, NEON-R42-7)."""
    try:
        first_exc: BaseException | None = None
        hw_tried = not _stop_hw
        hw_stopped = not _stop_hw
        link_closed = (not _close_link) or (link is None)
        done = False
        try:
            if _stop_hw:
                for attempt in range(3):
                    try:
                        hw_tried = True
                        hc.stop()
                        hw_stopped = True
                        break
                    except (HandError, LinkError, *_SERIAL_ERRORS):
                        break
                    except Exception as exc:  # noqa: BLE001
                        first_exc = first_exc or exc
                        break
                    except BaseException as exc:  # noqa: BLE001
                        first_exc = first_exc or exc
                        if attempt == 2:
                            break
        finally:
            try:
                if _again and not hw_tried:
                    _try_ignore(lambda: _stop_hw_and_close_link(hc, link, _again=False, _close_link=False))
            finally:
                if _close_link and link is not None:
                    for attempt in range(2):
                        try:
                            link.close()
                            link_closed = True
                            break
                        except (LinkError, *_SERIAL_ERRORS):
                            link_closed = True
                            break
                        except Exception as exc:  # noqa: BLE001
                            first_exc = first_exc or exc
                            break
                        except BaseException as exc:  # noqa: BLE001
                            first_exc = first_exc or exc
                            if attempt == 1:
                                break
                done = True
                if ran_box is not None:
                    ran_box[0] = True
        if first_exc is not None and not (
            suppress_recovered_ki and isinstance(first_exc, KeyboardInterrupt) and hw_stopped and link_closed
        ):
            raise first_exc
    except BaseException:  # retry once on pre-loop interrupt then propagate
        try:
            already_done = done
        except UnboundLocalError:
            already_done = False
        try:
            did_hw = hw_tried
        except UnboundLocalError:
            did_hw = False
        try:
            did_close = link_closed
        except UnboundLocalError:
            did_close = False
        if _again and not already_done:
            _try_ignore(
                lambda: _stop_hw_and_close_link(
                    hc,
                    link,
                    _again=False,
                    _stop_hw=not did_hw,
                    _close_link=not did_close,
                    ran_box=ran_box,
                )
            )
        raise


def _finish_run_gui(
    st: dict[str, object],
    hc: HandClient,
    link,
    pre_last: dict[str, object],
    run_state: dict[str, object] | None = None,
) -> None:
    """Non-interruptible GUI teardown helper for ``_run_gui_body()``'s ``finally`` block.
    Enters ``_DeferSignals`` as its first guarded action so OS signals arriving during
    teardown are blocked/deferred, runs hardware stop/link close/Tk teardown unconditionally
    even if signal deferral entry fails, restores caller signal handlers and ``sys.last_*``,
    and cleans up ``_DeferSignals`` unconditionally."""
    try:
        defer: _DeferSignals | None = None
        _app: object = None
        _root: object = None
        cb_st: object = None
        has_primary = True
        defer_entered = False
        try:
            tib = st.get("tk_init_blocked")
            if isinstance(tib, list):
                _try_ignore(lambda: _unblock_sigset(tib))
            defer = _DeferSignals(suppress_delivery=True)
            try:
                defer.__enter__()
                defer_entered = True
            finally:
                _app = st.get("app")
                _root = st.get("root")
                eb = st.get("escaping_box")
                cb_st = st.get("cb_state")
                ss = st.get("session_sig")
                has_primary = (
                    bool(eb)
                    or (isinstance(cb_st, dict) and bool(cb_st.get("interrupted")))
                    or (isinstance(ss, list) and bool(ss) and ss[0] is not None)
                    or not st
                    or bool(st.get("force_suppress"))
                )
                defer._suppress = has_primary
                try:
                    if not st.get("teardown_ran"):
                        if _app is not None:
                            try:
                                _app.close()  # type: ignore[union-attr]
                            finally:
                                try:
                                    _teardown_app_root(_app, _root, getattr(_app, "_owned_widgets", ()))
                                finally:
                                    hw_done = not hasattr(_app, "_hw_stopped") or (
                                        getattr(_app, "_hw_stopped", False) or getattr(_app, "_hw_stop_failed", False)
                                    )
                                    link_done = not hasattr(_app, "_link_closed") or (
                                        getattr(_app, "_link_closed", False) or getattr(_app, "_link_close_failed", False)
                                    )
                                    if hw_done and link_done and not _needs_root_teardown(
                                        _root, bool(getattr(_app, "_root_destroyed", False))
                                    ):
                                        st["teardown_ran"] = True
                        else:
                            try:
                                if not st.get("hw_stopped"):
                                    hw_ran = [False]
                                    try:
                                        _stop_hw_and_close_link(
                                            hc, link, suppress_recovered_ki=bool(eb), ran_box=hw_ran
                                        )
                                    finally:
                                        if hw_ran[0]:
                                            st["hw_stopped"] = True
                            finally:
                                try:
                                    if _root is not None and _needs_root_teardown(
                                        _root, bool(st.get("root_destroyed"))
                                    ):
                                        if _destroy_tk_root(_root):
                                            st["root_destroyed"] = True
                                finally:
                                    if _root is None or not _needs_root_teardown(
                                        _root, bool(st.get("root_destroyed"))
                                    ):
                                        st["root_destroyed"] = True
                                    if st.get("hw_stopped") and st.get("root_destroyed"):
                                        st["teardown_ran"] = True
                finally:
                    prev_sigs = st.get("prev_signals")
                    restore_sigs = prev_sigs if isinstance(prev_sigs, dict) and prev_sigs else None
                    try:
                        if st.get("teardown_ran"):
                            try:
                                _restore_sys_last(pre_last)
                            finally:
                                try:
                                    if _root is not None:
                                        try:
                                            del _root.report_callback_exception
                                        except AttributeError:
                                            pass
                                finally:
                                    if isinstance(cb_st, dict):
                                        cb_st["destroy_exc"] = None
                                        destroy_excs = cb_st.get("destroy_excs")
                                        if isinstance(destroy_excs, dict):
                                            destroy_excs.clear()
                                        destroy_excs = None
                                    for k in (
                                        "app",
                                        "root",
                                        "escaping_box",
                                        "cb_state",
                                        "prev_signals",
                                        "session_sig",
                                        "tk_init_blocked",
                                    ):
                                        st.pop(k, None)
                                    if isinstance(run_state, dict):
                                        run_state["teardown_done"] = True
                                    st["done"] = True
                                    _app = _root = cb_st = eb = ss = None
                                    gc.collect()
                    finally:
                        if restore_sigs is not None:
                            defer.set_restore(restore_sigs)
                        prev_sigs = restore_sigs = None
        except BaseException:
            try:
                rs_exc = restore_sigs
            except UnboundLocalError:
                rs_exc = st.get("prev_signals")
            if defer is not None and defer._restore is None and isinstance(rs_exc, dict) and rs_exc:
                defer._restore = dict(rs_exc)
            rs_exc = None
            _release_defer(defer)
            raise
        if defer is not None:
            defer._cleanup(deliver=defer_entered and not has_primary)
    except BaseException:
        try:
            d_cur = defer
        except UnboundLocalError:
            d_cur = None
        _release_defer(d_cur)
        d_cur = None
        raise
    finally:
        defer = d_cur = _app = _root = cb_st = prev_sigs = restore_sigs = rs_exc = None  # type: ignore[assignment]


def run_gui(hc: HandClient, link, title: str, camera: int | None = None) -> int:
    """Open the Tk control window and run its event loop until closed or interrupted.

    Ownership & teardown contract:
    - ``run_gui()`` owns the Tk root and ``App`` lifetime on the calling (GUI) thread,
      guaranteeing ``hc.stop()``, ``link.close()``, ``_destroy_tk_root(root)``, and
      ``gc.collect()`` on normal exit, ``KeyboardInterrupt``, ``SIGTERM``/``SIGHUP``, or
      error (including ``_import_tk()`` and mid-``Tk.__init__`` failures).
    - A custom ``report_callback_exception`` prints Tk callback tracebacks directly to
      ``sys.stderr`` without writing ``sys.last_*``; any session writes to ``sys.last_*``
      are atomically restored to their exact entry values in O(1) without user hooks.
    - Escaping session exceptions clear finished session frame locals (leaving inner
      tracebacks intact and pre-existing caller ``sys.exc_info()`` / ``sys.last_*``
      untouched) while destroyed widgets detach ``TkappObject`` references on the GUI thread."""
    try:
        s: dict[str, object] = {}
        pre_last = {attr: getattr(sys, attr, _MISSING) for attr in _SYS_LAST_ATTRS}
        s["pre_last"] = pre_last
        s["stop_ids"], s["stop_refs"] = _snapshot_caller_exc_ids(pre_last)
        return _run_gui_body(hc, link, title, camera, pre_last, s["stop_ids"], s)  # type: ignore[arg-type]
    except BaseException as exc:
        try:
            s["unwound"] = True
            _scrub_exc(exc, s.get("stop_ids"))  # type: ignore[arg-type]
        except UnboundLocalError:
            _scrub_exc(exc, None)
        raise
    finally:
        try:
            st = s
        except UnboundLocalError:
            st = {}
        try:
            if not st.get("teardown_done"):
                body_st = st.get("body_state")
                pre_last_f = st.get("pre_last")
                if isinstance(body_st, dict) and not body_st.get("done"):
                    body_st["force_suppress"] = True
                    _finish_run_gui(
                        body_st,
                        hc,
                        link,
                        pre_last_f if isinstance(pre_last_f, dict) else {},
                        st,
                    )
                else:
                    defer = _DeferSignals(suppress_delivery=True)
                    try:
                        defer.__enter__()
                    finally:
                        try:
                            _stop_hw_and_close_link(hc, link, suppress_recovered_ki=bool(st.get("unwound")))
                        finally:
                            _try_ignore(lambda: defer._cleanup(deliver=False))
        finally:
            pre_last_d = st.get("pre_last")
            try:
                if isinstance(pre_last_d, dict) and pre_last_d:
                    _restore_sys_last(pre_last_d)
            finally:
                unwound = bool(st.get("unwound"))
                body_st = st.pop("body_state", None)
                if isinstance(body_st, dict):
                    body_st.clear()
                if isinstance(pre_last_d, dict):
                    pre_last_d.clear()
                refs = st.get("stop_refs")
                if isinstance(refs, list):
                    refs.clear()
                st.clear()
                s = st = pre_last_d = refs = pre_last = body_st = None  # type: ignore[assignment]
                if unwound:
                    gc.collect()


def _run_gui_body(
    hc: HandClient,
    link,
    title: str,
    camera: int | None,
    pre_last: dict[str, object],
    stop_ids: frozenset[int],
    run_state: dict[str, object] | None = None,
) -> int:
    try:
        s: dict[str, object] = {}
        if isinstance(run_state, dict):
            run_state["body_state"] = s
        is_main = threading.current_thread() is threading.main_thread()
        prev_signals: dict[int, object] = {}
        escaping_box: list[BaseException] = []
        cb_state: dict[str, object] = {
            "interrupted": False,
            "had_exc": False,
            "destroy_exc": None,
            "destroy_excs": {},
        }
        session_sig: list[int | None] = [None]
        root_ref_box: list[weakref.ReferenceType[object] | None] = [None]
        gui_handler = _make_gui_signal_handler(session_sig, root_ref_box)
        s["escaping_box"], s["cb_state"], s["session_sig"] = escaping_box, cb_state, session_sig
        try:
            tk, _ttk = _import_tk()
            tk_cls = tk.Tk
            if is_main:
                for sig_num in _TERM_SIGNALS:
                    h = signal.getsignal(sig_num)
                    if h is None:
                        # CPython reports None for a foreign C handler installed before interpreter
                        # init; Tk 9's TkpInit replaces it at the C level anyway, so normalize to a
                        # concrete Python disposition once _import_tk() succeeds so teardown never
                        # leaves a dead _record installed without disturbing foreign C handlers on
                        # missing-Tk failure (OPUS-R42-1, CARBON-R43-IMP-1).
                        h = signal.default_int_handler if sig_num == signal.SIGINT else signal.SIG_DFL
                    prev_signals[sig_num] = h
                s["prev_signals"] = prev_signals
            root: object = None
            tk_init_blocked: list[frozenset[int]] = [frozenset()]
            s["tk_init_blocked"] = tk_init_blocked
            try:
                if is_main and prev_signals:
                    # Block ALL tracked termination signals (including inherited SIG_IGN) across
                    # Tk.__init__, even when nested inside an active outer _DeferSignals, because
                    # macOS Tk 9's TkpInit unconditionally overwrites SIG_IGN with C Tcl_Exit(1).
                    # _reassert_gui_signals() restores SIG_IGN (discarding any pending ignored
                    # signals in the kernel) BEFORE _unblock_sigset() runs (NEON-R42-1, CARBON-R42-2,
                    # NEON-R43-1, CARBON-R43-1).
                    _block_sigset(set(prev_signals), tk_init_blocked)
                if isinstance(tk_cls, type) and hasattr(tk_cls, "_loadtk"):
                    root = tk_cls.__new__(tk_cls)
                    root.master, root.children, root._tkloaded, root.tk = None, {}, False, None
                    s["root"] = root
                    tk_cls.__init__(root)
                else:
                    root = tk_cls()
                    s["root"] = root
            finally:
                try:
                    if is_main and prev_signals:
                        # Tk 9 on macOS installs C-level SIGINT/SIGTERM/SIGHUP handlers (Tcl_Exit(1)) in TkpInit;
                        # re-assert record-only / SIG_IGN / outer-deferral handlers immediately before unblocking
                        # so neither Tk 9's C handler nor async exceptions can interrupt teardown (OPUS-R41-2).
                        _reassert_gui_signals(prev_signals, gui_handler)
                finally:
                    _unblock_sigset(tk_init_blocked)
            try:
                root_ref_box[0] = weakref.ref(root)
            except TypeError:
                pass
            run_gui_rce_token = object()
            try:
                root.report_callback_exception = _make_safe_callback_exception_handler(
                    root_ref_box[0],
                    stop_ids,
                    cb_state,
                    holders={run_gui_rce_token: stop_ids},
                )
            except AttributeError:
                pass
            if session_sig[0] is None:
                root.title(title)
            if session_sig[0] is None:
                with App(root, hc, link, camera) as app:
                    s["app"] = app

                    def _on_wm_delete() -> None:
                        try:
                            try:
                                root.quit()
                            except Exception:  # noqa: BLE001, S110
                                pass
                        finally:
                            app.close()

                    root.protocol("WM_DELETE_WINDOW", _on_wm_delete)
                    if session_sig[0] is None:
                        after_idle = getattr(root, "after_idle", None)
                        if callable(after_idle):
                            def _check_early_sig(_ss=session_sig, _rrb=root_ref_box) -> None:
                                if _ss[0] is not None:
                                    ref = _rrb[0]
                                    _quit_tk_root(ref() if ref is not None else None)

                            try:
                                after_idle(_check_early_sig)
                            except Exception:  # noqa: BLE001, S110
                                pass
                        try:
                            root.mainloop()
                        except KeyboardInterrupt as kb_exc:
                            _clear_exc_locals(kb_exc, stop_ids)
                            cb_state["interrupted"] = True
            if cb_state["interrupted"]:
                raise KeyboardInterrupt
        except BaseException as body_exc:  # noqa: BLE001 - parked in escaping_box and re-raised after finally
            _clear_exc_locals(body_exc, stop_ids)
            escaping_box.append(body_exc)
            body_exc = None
    finally:  # Ctrl-C, SIGTERM/SIGHUP, or error runs non-interruptible teardown and restores prior signals
        try:
            try:
                _finish_run_gui(s, hc, link, pre_last, run_state)
            except UnboundLocalError:
                _finish_run_gui({}, hc, link, pre_last, run_state)
        finally:
            try:
                try:
                    if not s.get("done"):
                        s["force_suppress"] = True
                        _finish_run_gui(s, hc, link, pre_last, run_state)
                except UnboundLocalError:
                    if run_state is None or not run_state.get("teardown_done"):
                        _finish_run_gui({}, hc, link, pre_last, run_state)
            finally:
                try:
                    root_ref_box[0] = None
                except UnboundLocalError:
                    pass
                _on_wm_delete = app = root = s = gui_handler = root_ref_box = None  # type: ignore[assignment]
    sig = session_sig[0]
    if sig is not None and not (escaping_box and isinstance(escaping_box[0], (KeyboardInterrupt, SystemExit))):
        session_sig[0] = None
        escaped = escaping_box.pop() if escaping_box else None
        if escaped is not None and sys.stderr is not None:
            try:
                traceback.print_exception(type(escaped), escaped, escaped.__traceback__, file=sys.stderr)
            except (OSError, ValueError):
                pass
        try:
            _deliver_signal(sig, prev_signals)
        except BaseException as sig_exc:
            if escaped is not None and sig_exc is not escaped and sig_exc.__context__ is None:
                sig_exc.__context__ = escaped
            raise
        if escaped is not None:
            raise escaped
    if escaping_box:
        raise escaping_box.pop()
    if cb_state["interrupted"]:
        raise KeyboardInterrupt
    return 0


def _non_empty_port(raw: str) -> str:
    try:
        return _validate_port(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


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


def _camera_index(raw: str) -> int:
    value = _non_negative_int(raw)
    if value > teleop._MAX_CAMERA_INDEX:
        raise argparse.ArgumentTypeError(f"must be <= {teleop._MAX_CAMERA_INDEX}, got {K._preview(raw)}")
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
