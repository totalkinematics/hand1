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
import builtins
import collections
import ctypes
import datetime
import decimal
import functools
import gc
import itertools
import json
import math
import re
import signal
import sys
import threading
import traceback
import types
import typing
import weakref
import zlib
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
_PTR_SIZE = ctypes.sizeof(ctypes.c_void_p)
_OBJECT_SIZEOF = object.__sizeof__
_TPFLAGS_HEAPTYPE = 1 << 9
_TPFLAGS_HAVE_GC = 1 << 14
_TYPE_FLAGS_GET = type.__dict__["__flags__"].__get__
_TYPE_MRO_GET = type.__dict__["__mro__"].__get__
_TYPE_NAME_GET = type.__dict__["__name__"].__get__
_TYPE_QUALNAME_GET = type.__dict__["__qualname__"].__get__
_MODULE_DICT_GET = types.ModuleType.__dict__["__dict__"].__get__
_PEP695_NAME_GETTERS: dict[int, object] = {
    id(cls): cls.__dict__["__name__"].__get__
    for name in ("TypeVar", "ParamSpec", "TypeVarTuple", "TypeAliasType")
    if isinstance(cls := getattr(typing, name, None), type) and "__name__" in cls.__dict__
}
_SRE_SCANNER_TYPE = type(re.compile("").scanner(""))
_ZLIB_COMPRESS_TYPE = type(zlib.compressobj())
_ZLIB_DECOMPRESS_TYPE = type(zlib.decompressobj())
_TK_SCAN_SKIP_EXACT_TYPES = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    bytearray,
    range,
    type(Ellipsis),
    type(NotImplemented),
)
_TK_SCAN_SKIP_EXACT_IDS = frozenset(map(id, _TK_SCAN_SKIP_EXACT_TYPES))
_TK_SCAN_EMPTY_CONTAINER_TYPES = (dict, list, tuple, set, frozenset)
_TK_SCAN_EMPTY_CONTAINER_IDS = frozenset(map(id, _TK_SCAN_EMPTY_CONTAINER_TYPES))
_EXC_TB_GET = BaseException.__traceback__.__get__
_EXC_TB_SET = BaseException.__traceback__.__set__
_EXC_CAUSE_GET = BaseException.__cause__.__get__
_EXC_CONTEXT_GET = BaseException.__context__.__get__
_EXC_ARGS_GET = BaseException.args.__get__
_EXC_DICT_GET = BaseException.__dict__["__dict__"].__get__
_EXC_GROUP_EXCS_GET = BaseExceptionGroup.exceptions.__get__
_MV_OBJ_GET = memoryview.obj.__get__
_CODE_ATTR_GETTERS = tuple(
    types.CodeType.__dict__[name].__get__
    for name in (
        "co_consts",
        "co_names",
        "co_varnames",
        "co_freevars",
        "co_cellvars",
        "co_code",
        "co_linetable",
        "co_exceptiontable",
        "co_filename",
        "co_name",
        "co_qualname",
    )
    if name in types.CodeType.__dict__
)
_NP_NDARRAY_BASE_GET = np.ndarray.base.__get__
_NP_NDARRAY_DTYPE_GET = np.ndarray.dtype.__get__
_NP_NDARRAY_FLAT_GET = np.ndarray.flat.__get__
_NP_NDARRAY_SHAPE_GET = np.ndarray.__dict__["shape"].__get__
_NP_NDARRAY_STRIDES_GET = np.ndarray.__dict__["strides"].__get__
_NP_NDARRAY_VIEW = np.ndarray.__dict__["view"]
_NP_NDARRAY_GETITEM = np.ndarray.__getitem__
_NP_VOID_BASE_GET = np.void.__dict__["base"].__get__
_NP_VOID_DTYPE_GET = np.void.__dict__["dtype"].__get__
_NP_GENERIC_ITEM = np.generic.__dict__["item"]
_NP_DTYPE_TYPE_GET = np.dtype.__dict__["type"].__get__
_NP_DTYPE_HASOBJECT_GET = np.dtype.__dict__["hasobject"].__get__
_NP_DTYPE_KIND_GET = np.dtype.__dict__["kind"].__get__
_NP_DTYPE_ITEMSIZE_GET = np.dtype.__dict__["itemsize"].__get__
_NP_DTYPE_METADATA_GET = np.dtype.__dict__["metadata"].__get__
_NP_DTYPE_FIELDS_GET = np.dtype.__dict__["fields"].__get__
_NP_DTYPE_SUBDTYPE_GET = np.dtype.__dict__["subdtype"].__get__
_NP_DTYPE_BASE_GET = np.dtype.__dict__["base"].__get__
_NP_DTYPE_NAMES_GET = np.dtype.__dict__["names"].__get__
_NP_DTYPE_META = type(np.dtype)
_NP_STRING_DTYPE = getattr(getattr(np, "dtypes", None), "StringDType", None)
_NP_STRING_DTYPE_NA_GET = (
    _NP_STRING_DTYPE.na_object.__get__
    if isinstance(_NP_STRING_DTYPE, type) and hasattr(_NP_STRING_DTYPE, "na_object")
    else None
)
_NP_FLAGS_TYPE = type(np.empty(0, dtype=np.uint8).flags)
_NP_ARRAY_CONVERTER_TYPE = getattr(
    getattr(getattr(np, "_core", None), "_multiarray_umath", None),
    "_array_converter",
    None,
)
_NP_ARRAY_CONVERTER_LEN = (
    _NP_ARRAY_CONVERTER_TYPE.__dict__["__len__"]
    if isinstance(_NP_ARRAY_CONVERTER_TYPE, type) and "__len__" in _NP_ARRAY_CONVERTER_TYPE.__dict__
    else None
)
_NP_ARRAY_CONVERTER_GETITEM = (
    _NP_ARRAY_CONVERTER_TYPE.__dict__["__getitem__"]
    if isinstance(_NP_ARRAY_CONVERTER_TYPE, type) and "__getitem__" in _NP_ARRAY_CONVERTER_TYPE.__dict__
    else None
)
_NP_FLATITER_BASE_GET = np.flatiter.base.__get__
_NP_BROADCAST_ITERS_GET = np.broadcast.iters.__get__
_NP_NDITER_OPERANDS_GET = np.nditer.operands.__get__
_NP_NDITER_DTYPES_GET = np.nditer.dtypes.__get__
_NP_NDITER_ITVIEWS_GET = np.nditer.itviews.__get__
_DT_DATETIME_TZINFO_GET = datetime.datetime.tzinfo.__get__
_DT_TIME_TZINFO_GET = datetime.time.tzinfo.__get__
_DT_TIMEZONE_UTCOFFSET = datetime.timezone.utcoffset
_DT_TIMEZONE_TZNAME = datetime.timezone.tzname


def _read_ptr_at(addr: int) -> int:
    return int.from_bytes(ctypes.string_at(addr, _PTR_SIZE), sys.byteorder)


def _read_pyobj_at(addr: int) -> object:
    ptr = _read_ptr_at(addr)
    if not ptr:
        return None
    return ctypes.cast(ptr, ctypes.py_object).value


def _calibrate_np_flags_arr_offset() -> int | None:
    """Self-calibrate ``PyArrayFlagsObject->arr`` offset against two live arrays (zero hardcoded offsets)."""
    a1 = np.empty(0, dtype=np.uint8)
    f1 = a1.flags
    a2 = np.empty(2, dtype=np.float64)
    f2 = a2.flags
    sz = min(_OBJECT_SIZEOF(f1), _OBJECT_SIZEOF(f2))
    offs = [
        off
        for off in range(2 * _PTR_SIZE, sz - _PTR_SIZE + 1, _PTR_SIZE)
        if _read_ptr_at(id(f1) + off) == id(a1) and _read_ptr_at(id(f2) + off) == id(a2)
    ]
    return offs[0] if len(offs) == 1 else None


def _calibrate_np_array_data_offset() -> int | None:
    """Self-calibrate ``PyArrayObject->data`` offset against two live arrays."""
    a1 = np.empty(1, dtype=np.uint8)
    a2 = np.empty(2, dtype=np.int64)
    d1 = a1.ctypes.data
    d2 = a2.ctypes.data
    sz = min(_OBJECT_SIZEOF(a1), _OBJECT_SIZEOF(a2))
    offs = [
        off
        for off in range(2 * _PTR_SIZE, sz - _PTR_SIZE + 1, _PTR_SIZE)
        if _read_ptr_at(id(a1) + off) == d1 and _read_ptr_at(id(a2) + off) == d2
    ]
    return offs[0] if len(offs) == 1 else None


def _calibrate_np_void_obval_offset() -> int | None:
    """Self-calibrate ``PyVoidScalarObject->obval`` offset against two live structured scalars."""
    dt = np.dtype([("x", object)])
    a1 = np.empty(1, dtype=dt)
    a1[0]["x"] = object()
    v1 = a1[0]
    a2 = np.empty(1, dtype=dt)
    a2[0]["x"] = object()
    v2 = a2[0]
    d1 = a1.ctypes.data
    d2 = a2.ctypes.data
    sz = min(_OBJECT_SIZEOF(v1), _OBJECT_SIZEOF(v2))
    offs = [
        off
        for off in range(2 * _PTR_SIZE, sz - _PTR_SIZE + 1, _PTR_SIZE)
        if _read_ptr_at(id(v1) + off) == d1 and _read_ptr_at(id(v2) + off) == d2
    ]
    return offs[0] if len(offs) == 1 else None


def _calibrate_np_array_converter_orig_layout() -> tuple[int, int] | None:
    """Self-calibrate ``_array_converter`` inline ``orig_object`` ``(base_offset, stride)``."""
    if not isinstance(_NP_ARRAY_CONVERTER_TYPE, type):
        return None
    x1, x2, x3 = object(), object(), object()
    c1 = _NP_ARRAY_CONVERTER_TYPE(x1)
    c2 = _NP_ARRAY_CONVERTER_TYPE(x1, x2)
    c3 = _NP_ARRAY_CONVERTER_TYPE(x1, x2, x3)
    sz1, sz2, sz3 = _OBJECT_SIZEOF(c1), _OBJECT_SIZEOF(c2), _OBJECT_SIZEOF(c3)
    base_offs = [
        off
        for off in range(2 * _PTR_SIZE, sz1 - _PTR_SIZE + 1, _PTR_SIZE)
        if _read_ptr_at(id(c1) + off) == id(x1) and _read_ptr_at(id(c2) + off) == id(x1)
    ]
    if len(base_offs) != 1:
        return None
    base_off = base_offs[0]
    second_offs = [
        off
        for off in range(base_off + _PTR_SIZE, sz2 - _PTR_SIZE + 1, _PTR_SIZE)
        if _read_ptr_at(id(c2) + off) == id(x2)
    ]
    if len(second_offs) != 1:
        return None
    stride = second_offs[0] - base_off
    if stride <= 0 or stride != sz2 - sz1 or base_off + 2 * stride + _PTR_SIZE > sz3:
        return None
    if _read_ptr_at(id(c3) + base_off + 2 * stride) != id(x3):
        return None
    return base_off, stride


def _calibrate_heaptype_slots_offset() -> int | None:
    """Self-calibrate ``PyHeapTypeObject->ht_slots`` offset using GC-tracked slot tuples
    (zero unsafe pointer dereferences; works even after ``del C.__slots__`` / ``delattr``)."""

    class _SlotProbeStr(str):
        pass

    u1 = _SlotProbeStr("_hand1_ht_slot_1")
    c1 = type("_Hand1HtSlotProbe1", (), {"__slots__": (u1,)})
    del c1.__slots__
    u2a = _SlotProbeStr("_hand1_ht_slot_2a")
    u2b = _SlotProbeStr("_hand1_ht_slot_2b")
    c2 = type("_Hand1HtSlotProbe2", (), {"__slots__": (u2a, u2b)})
    del c2.__slots__
    c3 = type("_Hand1HtSlotProbe3", (), {})

    t1_ids = {id(t) for t in gc.get_referrers(u1) if type(t) is tuple and len(t) == 1 and t[0] is u1}
    t2_ids = {
        id(t)
        for t in gc.get_referrers(u2a)
        if type(t) is tuple and len(t) == 2 and t[0] is u2a and t[1] is u2b
    }
    if not t1_ids or not t2_ids:
        return None
    sz = min(_OBJECT_SIZEOF(c1), _OBJECT_SIZEOF(c2), _OBJECT_SIZEOF(c3))
    offs = [
        off
        for off in range(2 * _PTR_SIZE, sz - _PTR_SIZE + 1, _PTR_SIZE)
        if _read_ptr_at(id(c1) + off) in t1_ids
        and _read_ptr_at(id(c2) + off) in t2_ids
        and not _read_ptr_at(id(c3) + off)
    ]
    if len(offs) != 1:
        return None
    delattr(c1, u1)
    recovered = _read_pyobj_at(id(c1) + offs[0])
    if type(recovered) is not tuple or len(recovered) != 1 or recovered[0] is not u1:
        return None
    return offs[0]


def _calibrate_sre_scanner_string_offset() -> int | None:
    """Self-calibrate ``_sre.SRE_Scanner`` subject string offset across ``str`` and ``bytearray``."""

    class _SreProbeStr(str):
        pass

    s1 = _SreProbeStr("_hand1_sre_probe_1")
    sc1 = re.compile("_").scanner(s1)
    b2 = bytearray(b"_hand1_sre_probe_2")
    sc2 = re.compile(b"_").scanner(b2)
    sz = min(_OBJECT_SIZEOF(sc1), _OBJECT_SIZEOF(sc2))
    offs = [
        off
        for off in range(2 * _PTR_SIZE, sz - _PTR_SIZE + 1, _PTR_SIZE)
        if _read_ptr_at(id(sc1) + off) == id(s1) and _read_ptr_at(id(sc2) + off) == id(b2)
    ]
    return offs[0] if len(offs) == 1 else None


_NP_FLAGS_ARR_OFFSET = _calibrate_np_flags_arr_offset()
_NP_ARRAY_DATA_OFFSET = _calibrate_np_array_data_offset()
_NP_VOID_OBVAL_OFFSET = _calibrate_np_void_obval_offset()
_NP_ARRAY_CONVERTER_ORIG_LAYOUT = _calibrate_np_array_converter_orig_layout()
_HEAPTYPE_SLOTS_OFFSET = _calibrate_heaptype_slots_offset()
_SRE_SCANNER_STRING_OFFSET = _calibrate_sre_scanner_string_offset()


def _collect_dtype_object_offsets(
    dt: np.dtype,
    base_off: int = 0,
    *,
    _depth: int = 0,
    _max_offsets: int = 65_536,
) -> list[int] | None:
    """Return all byte offsets of ``PyObject*`` (``kind == 'O'``) slots inside one element of
    *dt* using pure-C ``np.dtype`` descriptors and ``fields.values()`` (never hashing or
    comparing field-name keys, so ``EvilStr`` / custom-metaclass hooks never execute). Returns
    ``None`` if recursion depth or offset count exceeds bounds (fail closed)."""
    if _depth > 32:
        return None
    if not _NP_DTYPE_HASOBJECT_GET(dt):
        return []
    if _NP_STRING_DTYPE is not None and type(dt) is _NP_STRING_DTYPE:
        return []
    sub = _NP_DTYPE_SUBDTYPE_GET(dt)
    if type(sub) is tuple and len(sub) >= 2:
        sub_dt, sub_shape = sub[0], sub[1]
        inner = _collect_dtype_object_offsets(sub_dt, 0, _depth=_depth + 1, _max_offsets=_max_offsets)
        if inner is None:
            return None
        if not inner:
            return []
        elem_sz = _NP_DTYPE_ITEMSIZE_GET(sub_dt)
        total = 1
        for dim in sub_shape if type(sub_shape) is tuple else (sub_shape,):
            total *= dim
            if total * len(inner) > _max_offsets:
                return None
        out: list[int] = []
        for idx in range(total):
            elem_base = base_off + idx * elem_sz
            for off in inner:
                out.append(elem_base + off)
        return out
    fields = _NP_DTYPE_FIELDS_GET(dt)
    if fields is not None:
        out = []
        seen_specs: set[tuple[int, int]] = set()
        for spec in fields.values():
            if type(spec) is not tuple or len(spec) < 2:
                return None
            fdt, foff = spec[0], spec[1]
            spec_key = (foff, id(fdt))
            if spec_key in seen_specs:
                continue
            seen_specs.add(spec_key)
            inner = _collect_dtype_object_offsets(
                fdt,
                base_off + foff,
                _depth=_depth + 1,
                _max_offsets=_max_offsets,
            )
            if inner is None or len(out) + len(inner) > _max_offsets:
                return None
            out.extend(inner)
        return out
    if _NP_DTYPE_KIND_GET(dt) == "O":
        return [base_off]
    return None


def _collect_builtin_non_heap_subclasses(root_cls: type) -> tuple[type, ...]:
    out: list[type] = []
    stack = [root_cls]
    seen: set[int] = set()
    while stack:
        cls = stack.pop()
        cid = id(cls)
        if cid in seen:
            continue
        seen.add(cid)
        if not (_TYPE_FLAGS_GET(cls, type) & _TPFLAGS_HEAPTYPE):
            out.append(cls)
            stack.extend(cls.__subclasses__())
    return tuple(out)


def _collect_builtin_dtype_types() -> tuple[type, ...]:
    out: list[type] = []
    seen: set[int] = set()
    for cls in vars(getattr(np, "dtypes", None) or types.SimpleNamespace()).values():
        if isinstance(cls, type) and issubclass(cls, np.dtype):
            for base in _TYPE_MRO_GET(cls, type):
                bid = id(base)
                if bid not in seen and not (_TYPE_FLAGS_GET(base, type) & _TPFLAGS_HEAPTYPE):
                    seen.add(bid)
                    out.append(base)
    return tuple(out)


_TK_SCAN_KNOWN_NP_DTYPE_TYPES = _collect_builtin_dtype_types()
_TK_SCAN_KNOWN_NON_GC_TYPES = (
    object,
    *_TK_SCAN_SKIP_EXACT_TYPES,
    types.CodeType,
    datetime.date,
    datetime.datetime,
    datetime.time,
    datetime.timedelta,
    datetime.timezone,
    datetime.tzinfo,
    decimal.Decimal,
    _ZLIB_COMPRESS_TYPE,
    _ZLIB_DECOMPRESS_TYPE,
    np.ndarray,
    np.dtype,
    *_TK_SCAN_KNOWN_NP_DTYPE_TYPES,
    *_collect_builtin_non_heap_subclasses(np.generic),
    np.flatiter,
    np.broadcast,
    np.nditer,
    *((_NP_FLAGS_TYPE,) if _NP_FLAGS_ARR_OFFSET is not None else ()),
    *(
        (_NP_ARRAY_CONVERTER_TYPE,)
        if _NP_ARRAY_CONVERTER_TYPE is not None
        and _NP_ARRAY_CONVERTER_LEN is not None
        and _NP_ARRAY_CONVERTER_GETITEM is not None
        and _NP_ARRAY_CONVERTER_ORIG_LAYOUT is not None
        else ()
    ),
)
_TK_SCAN_KNOWN_NON_GC_IDS = frozenset(map(id, _TK_SCAN_KNOWN_NON_GC_TYPES))


def _dtype_has_only_exact_str_keys(dt: np.dtype, *, _depth: int = 0) -> bool:
    """Return True iff every field/title key in *dt* (recursively) is an exact str so
    NumPy C field lookup / void.item() can never invoke user str-subclass __hash__/__eq__."""
    if _depth > 32:
        return False
    fields = _NP_DTYPE_FIELDS_GET(dt)
    if fields is not None:
        names = _NP_DTYPE_NAMES_GET(dt)
        if type(names) is not tuple:
            return False
        for name in names:
            if type(name) is not str:
                return False
        for key, spec in fields.items():
            if type(key) is not str:
                return False
            if type(spec) is tuple and spec:
                if not _dtype_has_only_exact_str_keys(spec[0], _depth=_depth + 1):
                    return False
    sub = _NP_DTYPE_SUBDTYPE_GET(dt)
    if type(sub) is tuple and sub:
        if not _dtype_has_only_exact_str_keys(sub[0], _depth=_depth + 1):
            return False
    return True


def _record_detached_tb_note(exc: BaseException, tb) -> None:
    """Preserve formatted traceback frames as a plain-string PEP 678 note before detaching
    __traceback__, prepending outer caller frames as the exception unwinds without adding
    duplicate notes, invoking user descriptors/overridden add_note, failing on non-list
    __notes__, or pinning any frame/Tk references (OPUS-R26-2, NEON-R27-2, CARBON-R27-3)."""
    try:
        tb_text = "".join(traceback.format_tb(tb))
        if not tb_text:
            return
        exc_dict = _EXC_DICT_GET(exc)
        if type(exc_dict) is not dict:
            return
        if "__notes__" not in exc_dict:
            exc_dict["__notes__"] = [_DETACHED_TB_HEADER + tb_text]
            return
        notes = exc_dict["__notes__"]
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


def _clear_exc_frames(exc: BaseException | None, *, preserve_tb: bool = True) -> None:
    """Clear local references in finished traceback frames and detach __traceback__ on *exc*
    (recursively across __cause__, __context__, and BaseExceptionGroup.exceptions using C
    descriptors so custom properties never run) so propagating exceptions can never pin
    Tk/widget/Variable/TkappObject/App instances or CPython frame->f_funcobj closures
    (e.g. tkinter.Misc.after.<locals>.callit) across threads (CARBON-R24-1, NEON-R24-1,
    NEON-R24-2, OPUS-R24-1, NEON-R25-2, CARBON-R25-3, NEON-R27-2, CARBON-R27-3, CARBON-R28-3).
    When *preserve_tb* is True, formatted frame text is preserved via PEP 678 __notes__
    before detaching __traceback__ (OPUS-R26-2). If interrupted (e.g. KeyboardInterrupt during
    traceback.format_tb disk reads), remaining reachable exceptions are drained in memory with
    preserve_tb=False so no chained or grouped exception retains live frames."""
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
                traceback.clear_frames(node_tb)
            finally:
                _EXC_TB_SET(node, None)
                node_tb = None

    try:
        while stack:
            cur = stack.pop()
            obj_id = id(cur)
            if obj_id in seen:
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
                    _detach_tb(note_exc)
                    _push_children(note_exc)
                    raise
                finally:
                    try:
                        traceback.clear_frames(tb)
                    finally:
                        _EXC_TB_SET(cur, None)
                        tb = None
            cur = None
    finally:
        if cur is not None:
            _push_children(cur)
            _detach_tb(cur)
            cur = None
        rem: BaseException | None = None
        while stack:
            rem = stack.pop()
            rem_id = id(rem)
            if rem_id in seen:
                rem = None
                continue
            seen.add(rem_id)
            _push_children(rem)
            _detach_tb(rem)
            rem = None
        exc = None


def _clear_app_exc(fn):
    """Wrap App methods/properties so any escaping BaseException drops bound self/args first
    and detaches its traceback (preserving formatted frame text via PEP 678 note) before
    unwinding, preventing direct callers that destroy root without app.close() from pinning
    App -> root -> TkappObject across threads (CARBON-R25-3, NEON-R26-2, OPUS-R26-2,
    NEON-R27-2, CARBON-R27-3)."""

    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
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
            raise

    _wrapped._clears_app_exc = True  # type: ignore[attr-defined]
    return _wrapped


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


def _scan_tk_ref(
    roots: tuple[object, ...],
    tk_types: tuple[type, ...],
    target_ids: set[int],
    *,
    max_depth: int | None = None,
    max_nodes: int = 250_000,
) -> tuple[bool, bool]:
    """Return ``(found, saw_opaque)`` for a pure-C FIFO BFS starting at *roots*.

    - *found* is True if any object transitively pins a Tk/App instance (or one of *target_ids*)
      via tracebacks, frames (including non-module f_globals/f_builtins), functions (including
      non-module __globals__/__builtins__), all CodeType PyObject* slots, closures, annotations,
      type params, bound methods, functools.partial, heap classes, memoryviews, NumPy arrays/
      scalars/dtypes/iterators, datetime/time/timezone tzinfo & offset/name, containers, object
      __dict__/__slots__, or chained exceptions, or if a traversal cap or unexpected error occurs
      (fail-closed).
    - *saw_opaque* is True if the scan visited any non-GC C type outside the explicitly
      audited/allowlisted set (or a custom np.void/str-subclass structured scalar whose C object
      slots cannot be read without invoking user hooks), signaling callers to run the reverse-BFS
      unaccounted-refcount liveness check after GC (OPUS-R28-2, CARBON-R29-2, CARBON-R29-3).
    - Every object added to *seen* is held in *keepalive* for the scan's duration and cleared in
      ``finally:`` so CPython allocator address reuse on scan-created temporaries can never skip
      subgraphs (OPUS-R29-1).
    - Type checks use pure pointer/id identity and pure-C descriptors so zero user properties,
      descriptors, __getattr__, or metaclass __hash__/__eq__/__getattribute__ can ever run
      (OPUS-R28-1, CARBON-R28-1, CARBON-R28-2, CARBON-R29-3)."""
    saw_opaque = False
    queue: collections.deque[tuple[object, int]] = collections.deque()
    keepalive: list[object] = []
    try:
        live_module_skip_ids: set[int] = {id(builtins.__dict__)}
        for mod in tuple(sys.modules.values()):
            if mod is not None and issubclass(type(mod), types.ModuleType):
                live_module_skip_ids.add(id(mod))
                mod_dict = _MODULE_DICT_GET(mod)
                if mod_dict is not None:
                    live_module_skip_ids.add(id(mod_dict))

        seen: set[int] = set()
        type_opaque_cache: dict[int, bool] = {}
        flat_steps = 0

        def _enqueue(candidate: object, depth: int) -> bool:
            cand_id = id(candidate)
            cand_type = type(candidate)
            if cand_id in target_ids or issubclass(cand_type, tk_types):
                return True
            if cand_id in seen or cand_id in live_module_skip_ids:
                return False
            cand_type_id = id(cand_type)
            if cand_type_id in _TK_SCAN_SKIP_EXACT_IDS:
                return False
            if cand_type_id in _TK_SCAN_EMPTY_CONTAINER_IDS and not candidate:
                return False
            if issubclass(cand_type, type) and not (_TYPE_FLAGS_GET(candidate, type) & _TPFLAGS_HEAPTYPE):
                return False
            if (max_depth is not None and depth > max_depth) or len(seen) + flat_steps >= max_nodes:
                return True
            seen.add(cand_id)
            keepalive.append(candidate)
            queue.append((candidate, depth))
            return False

        for root in roots:
            if root is not None and _enqueue(root, 0):
                return True, saw_opaque

        while queue:
            obj, depth = queue.popleft()
            obj_type = type(obj)
            obj_type_id = id(obj_type)
            next_depth = depth + 1

            is_opaque = type_opaque_cache.get(obj_type_id)
            if is_opaque is None:
                is_opaque = False
                for base in _TYPE_MRO_GET(obj_type, type):
                    if not (_TYPE_FLAGS_GET(base, type) & _TPFLAGS_HAVE_GC):
                        if id(base) not in _TK_SCAN_KNOWN_NON_GC_IDS:
                            is_opaque = True
                            break
                type_opaque_cache[obj_type_id] = is_opaque
            if is_opaque:
                saw_opaque = True

            if obj_type is types.TracebackType:
                tb_frame = obj.tb_frame
                if tb_frame is not None and _enqueue(tb_frame, next_depth):
                    return True, saw_opaque
                tb_next = obj.tb_next
                if tb_next is not None and _enqueue(tb_next, depth):
                    return True, saw_opaque
                continue

            if obj_type is types.FrameType:
                f_back = obj.f_back
                if f_back is not None and _enqueue(f_back, depth):
                    return True, saw_opaque
                f_globals = obj.f_globals
                f_builtins = obj.f_builtins
                if f_globals is not None and _enqueue(f_globals, next_depth):
                    return True, saw_opaque
                if f_builtins is not None and _enqueue(f_builtins, next_depth):
                    return True, saw_opaque
                for ref in gc.get_referents(obj):
                    if _enqueue(ref, next_depth):
                        return True, saw_opaque
                continue

            if obj_type is types.FunctionType:
                fn_globals = obj.__globals__
                fn_builtins = obj.__builtins__
                if fn_globals is not None and _enqueue(fn_globals, next_depth):
                    return True, saw_opaque
                if fn_builtins is not None and _enqueue(fn_builtins, next_depth):
                    return True, saw_opaque
                for ref in gc.get_referents(obj):
                    if _enqueue(ref, next_depth):
                        return True, saw_opaque
                continue

            if obj_type is types.CellType:
                for ref in gc.get_referents(obj):
                    if _enqueue(ref, next_depth):
                        return True, saw_opaque
                continue

            if obj_type is types.CodeType:
                for getter in _CODE_ATTR_GETTERS:
                    child = getter(obj)
                    if child is not None and _enqueue(child, next_depth):
                        return True, saw_opaque
                continue

            if obj_type is np.flatiter:
                flat_base = _NP_FLATITER_BASE_GET(obj)
                if flat_base is not None and _enqueue(flat_base, next_depth):
                    return True, saw_opaque
                continue

            if obj_type is np.broadcast:
                iters = _NP_BROADCAST_ITERS_GET(obj)
                if iters is not None and _enqueue(iters, next_depth):
                    return True, saw_opaque
                continue

            if obj_type is np.nditer:
                for getter in (_NP_NDITER_OPERANDS_GET, _NP_NDITER_DTYPES_GET, _NP_NDITER_ITVIEWS_GET):
                    try:
                        part = getter(obj)
                    except ValueError:
                        part = None
                    if part is not None and _enqueue(part, next_depth):
                        return True, saw_opaque
                continue

            if obj_type is _NP_FLAGS_TYPE:
                if _NP_FLAGS_ARR_OFFSET is not None and _OBJECT_SIZEOF(obj) >= _NP_FLAGS_ARR_OFFSET + _PTR_SIZE:
                    flags_arr = _read_pyobj_at(id(obj) + _NP_FLAGS_ARR_OFFSET)
                    if flags_arr is not None and _enqueue(flags_arr, next_depth):
                        return True, saw_opaque
                else:
                    saw_opaque = True
                continue

            if _NP_ARRAY_CONVERTER_TYPE is not None and obj_type is _NP_ARRAY_CONVERTER_TYPE:
                if _NP_ARRAY_CONVERTER_LEN is not None and _NP_ARRAY_CONVERTER_GETITEM is not None:
                    n_items = _NP_ARRAY_CONVERTER_LEN(obj)
                    for idx in range(n_items):
                        conv_arr = _NP_ARRAY_CONVERTER_GETITEM(obj, idx)
                        if conv_arr is not None and _enqueue(conv_arr, next_depth):
                            return True, saw_opaque
                    if _NP_ARRAY_CONVERTER_ORIG_LAYOUT is not None:
                        ac_base, ac_stride = _NP_ARRAY_CONVERTER_ORIG_LAYOUT
                        ac_size = _OBJECT_SIZEOF(obj)
                        for idx in range(n_items):
                            off = ac_base + idx * ac_stride
                            if off + _PTR_SIZE > ac_size:
                                saw_opaque = True
                                break
                            orig_item = _read_pyobj_at(id(obj) + off)
                            if orig_item is not None and _enqueue(orig_item, next_depth):
                                return True, saw_opaque
                    else:
                        saw_opaque = True
                else:
                    saw_opaque = True
                continue

            if obj_type is datetime.timezone:
                tz_offset = _DT_TIMEZONE_UTCOFFSET(obj, None)
                if tz_offset is not None and _enqueue(tz_offset, next_depth):
                    return True, saw_opaque
                tz_name = _DT_TIMEZONE_TZNAME(obj, None)
                if tz_name is not None and _enqueue(tz_name, next_depth):
                    return True, saw_opaque
                continue

            if issubclass(obj_type, type):
                ht_name = _TYPE_NAME_GET(obj, type)
                if ht_name is not None and _enqueue(ht_name, next_depth):
                    return True, saw_opaque
                ht_qualname = _TYPE_QUALNAME_GET(obj, type)
                if ht_qualname is not None and _enqueue(ht_qualname, next_depth):
                    return True, saw_opaque
                if _TYPE_FLAGS_GET(obj, type) & _TPFLAGS_HEAPTYPE:
                    if _HEAPTYPE_SLOTS_OFFSET is not None and _OBJECT_SIZEOF(obj) >= _HEAPTYPE_SLOTS_OFFSET + _PTR_SIZE:
                        ht_slots = _read_pyobj_at(id(obj) + _HEAPTYPE_SLOTS_OFFSET)
                        if ht_slots is not None and _enqueue(ht_slots, next_depth):
                            return True, saw_opaque
                    else:
                        saw_opaque = True
            elif obj_type_id in _PEP695_NAME_GETTERS:
                tp_name = _PEP695_NAME_GETTERS[obj_type_id](obj)
                if tp_name is not None and _enqueue(tp_name, next_depth):
                    return True, saw_opaque
            elif obj_type is _SRE_SCANNER_TYPE:
                if _SRE_SCANNER_STRING_OFFSET is not None and _OBJECT_SIZEOF(obj) >= _SRE_SCANNER_STRING_OFFSET + _PTR_SIZE:
                    sre_str = _read_pyobj_at(id(obj) + _SRE_SCANNER_STRING_OFFSET)
                    if sre_str is not None and _enqueue(sre_str, next_depth):
                        return True, saw_opaque
                else:
                    saw_opaque = True
            elif issubclass(obj_type, BaseException):
                for linear in (_EXC_CAUSE_GET(obj), _EXC_CONTEXT_GET(obj)):
                    if linear is not None and _enqueue(linear, depth):
                        return True, saw_opaque
                for child in (_EXC_TB_GET(obj), _EXC_ARGS_GET(obj)):
                    if child is not None and _enqueue(child, next_depth):
                        return True, saw_opaque
                if issubclass(obj_type, BaseExceptionGroup):
                    if _enqueue(_EXC_GROUP_EXCS_GET(obj), next_depth):
                        return True, saw_opaque
            elif issubclass(obj_type, np.ndarray):
                arr_base = _NP_NDARRAY_BASE_GET(obj)
                if arr_base is not None and _enqueue(arr_base, next_depth):
                    return True, saw_opaque
                arr_dtype = _NP_NDARRAY_DTYPE_GET(obj)
                if arr_dtype is not None:
                    if _enqueue(arr_dtype, next_depth):
                        return True, saw_opaque
                    if _NP_DTYPE_HASOBJECT_GET(arr_dtype) and type(arr_dtype) is not _NP_STRING_DTYPE:
                        arr_fields = _NP_DTYPE_FIELDS_GET(arr_dtype)
                        if arr_fields is not None and _dtype_has_only_exact_str_keys(arr_dtype):
                            base_arr = _NP_NDARRAY_VIEW(obj, np.ndarray)
                            arr_names = _NP_DTYPE_NAMES_GET(arr_dtype)
                            for fname in arr_names:
                                spec = arr_fields[fname]
                                if _NP_DTYPE_HASOBJECT_GET(spec[0]):
                                    field_arr = _NP_NDARRAY_GETITEM(base_arr, fname)
                                    if _enqueue(field_arr, next_depth):
                                        return True, saw_opaque
                        elif arr_fields is not None or _NP_DTYPE_SUBDTYPE_GET(arr_dtype) is not None:
                            obj_offsets = _collect_dtype_object_offsets(arr_dtype)
                            if obj_offsets is not None and _NP_ARRAY_DATA_OFFSET is not None:
                                if obj_offsets:
                                    data_ptr = _read_ptr_at(id(obj) + _NP_ARRAY_DATA_OFFSET)
                                    arr_shape = _NP_NDARRAY_SHAPE_GET(obj)
                                    arr_strides = _NP_NDARRAY_STRIDES_GET(obj)
                                    if data_ptr:
                                        for coord in itertools.product(*(range(d) for d in arr_shape)):
                                            elem_addr = data_ptr
                                            for c_i, s_i in zip(coord, arr_strides):
                                                elem_addr += c_i * s_i
                                            for off in obj_offsets:
                                                item = _read_pyobj_at(elem_addr + off)
                                                if item is not None and _enqueue(item, next_depth):
                                                    return True, saw_opaque
                                                flat_steps += 1
                                                if len(seen) + flat_steps >= max_nodes:
                                                    return True, saw_opaque
                            else:
                                saw_opaque = True
                        else:
                            base_arr = _NP_NDARRAY_VIEW(obj, np.ndarray)
                            for item in _NP_NDARRAY_FLAT_GET(base_arr):
                                if item is not None and _enqueue(item, next_depth):
                                    return True, saw_opaque
                                flat_steps += 1
                                if len(seen) + flat_steps >= max_nodes:
                                    return True, saw_opaque
            elif issubclass(obj_type, np.void):
                void_base = _NP_VOID_BASE_GET(obj)
                if void_base is not None and _enqueue(void_base, next_depth):
                    return True, saw_opaque
                void_dtype = _NP_VOID_DTYPE_GET(obj)
                if void_dtype is not None:
                    if _enqueue(void_dtype, next_depth):
                        return True, saw_opaque
                    if _NP_DTYPE_HASOBJECT_GET(void_dtype):
                        if (
                            obj_type is np.void or obj_type is np.record
                        ) and _dtype_has_only_exact_str_keys(void_dtype):
                            if _enqueue(_NP_GENERIC_ITEM(obj), next_depth):
                                return True, saw_opaque
                        else:
                            obj_offsets = _collect_dtype_object_offsets(void_dtype)
                            if obj_offsets is not None and _NP_VOID_OBVAL_OFFSET is not None:
                                if obj_offsets:
                                    obval_ptr = _read_ptr_at(id(obj) + _NP_VOID_OBVAL_OFFSET)
                                    if obval_ptr:
                                        for off in obj_offsets:
                                            item = _read_pyobj_at(obval_ptr + off)
                                            if item is not None and _enqueue(item, next_depth):
                                                return True, saw_opaque
                            else:
                                saw_opaque = True
            elif type(obj_type) is _NP_DTYPE_META or obj_type is np.dtype:
                dt_type = _NP_DTYPE_TYPE_GET(obj)
                if dt_type is not None and _enqueue(dt_type, next_depth):
                    return True, saw_opaque
                dt_meta = _NP_DTYPE_METADATA_GET(obj)
                if dt_meta is not None and _enqueue(dt_meta, next_depth):
                    return True, saw_opaque
                dt_fields = _NP_DTYPE_FIELDS_GET(obj)
                if dt_fields is not None and _enqueue(dt_fields, next_depth):
                    return True, saw_opaque
                dt_sub = _NP_DTYPE_SUBDTYPE_GET(obj)
                if dt_sub is not None and _enqueue(dt_sub, next_depth):
                    return True, saw_opaque
                dt_base = _NP_DTYPE_BASE_GET(obj)
                if dt_base is not None and dt_base is not obj and _enqueue(dt_base, next_depth):
                    return True, saw_opaque
                dt_names = _NP_DTYPE_NAMES_GET(obj)
                if dt_names is not None and _enqueue(dt_names, next_depth):
                    return True, saw_opaque
                if _NP_STRING_DTYPE_NA_GET is not None and obj_type is _NP_STRING_DTYPE:
                    na_obj = _NP_STRING_DTYPE_NA_GET(obj)
                    if na_obj is not None and _enqueue(na_obj, next_depth):
                        return True, saw_opaque
            elif issubclass(obj_type, datetime.datetime):
                dt_tz = _DT_DATETIME_TZINFO_GET(obj)
                if dt_tz is not None and _enqueue(dt_tz, next_depth):
                    return True, saw_opaque
            elif issubclass(obj_type, datetime.time):
                t_tz = _DT_TIME_TZINFO_GET(obj)
                if t_tz is not None and _enqueue(t_tz, next_depth):
                    return True, saw_opaque

            if (
                obj_type is types.MethodType
                or obj_type is types.BuiltinMethodType
                or obj_type is types.MethodWrapperType
            ):
                bound_self = obj.__self__
                if bound_self is not None and _enqueue(bound_self, next_depth):
                    return True, saw_opaque
            elif obj_type is memoryview:
                try:
                    mv_obj = _MV_OBJ_GET(obj)
                except ValueError:
                    mv_obj = None
                if mv_obj is not None and _enqueue(mv_obj, next_depth):
                    return True, saw_opaque

            for ref in gc.get_referents(obj):
                if _enqueue(ref, next_depth):
                    return True, saw_opaque

        return False, saw_opaque
    except Exception:  # noqa: BLE001
        return True, True
    finally:
        keepalive.clear()
        queue.clear()


def _unaccounted_refcount_and_referrers(node: object) -> tuple[int, list[object]]:
    """Return ``(unaccounted_refs, gc_referrers)`` for *node*.

    Caller must pass *node* directly from a GC container (e.g. ``queue[0]``) without holding an
    extra unmaterialized fast-local reference to *node* so the exact overhead is 2 (parameter
    ``node`` + temporary arg to ``sys.getrefcount``)."""
    rc = sys.getrefcount(node)
    refs = gc.get_referrers(node)
    gc_edges = 0
    for rr in refs:
        for it in gc.get_referents(rr):
            if it is node:
                gc_edges += 1
    return rc - 2 - gc_edges, refs


def _has_unaccounted_opaque_tk_pin(
    tk_types: tuple[type, ...],
    *,
    target_ids: set[int] | None = None,
    tracked_interps: list[object] | tuple[object, ...] = (),
    extra_own_ids: set[int] | None = None,
    weak_targets: list[object] | tuple[object, ...] = (),
    max_nodes: int = 50_000,
) -> bool:
    """Return True iff any destroyed or targeted Tk/App object (primary, secondary, or tracked
    TkappType) or any transitive GC holder of one has a strong reference unaccounted for by
    GC-tracked referrers, or iff any explicit target ID could not be resolved among tracked/GC
    objects (fail closed on hidden non-GC TkappType pins: NEON-R30-1, CARBON-R30-1).

    Excludes unrelated still-live (undestroyed) ``tk.Tk`` windows not in *target_ids* (whose
    Tcl C command tables hold legitimate non-GC ``PythonCmd_ClientData`` refs) and pure-Python
    module globals (e.g. ``GLOBAL_TK_REF = root``), so unrelated opaque objects in ``sys.last_*``
    (``np.zeros(2).flags``, ``cq.Vector``, ``zlib.compressobj()``) are preserved even while
    unrelated live Tk windows or ``GLOBAL_TK_REF`` exist (CARBON-R29-2, NEON-R30-2, CARBON-R30-2)."""
    queue: collections.deque[object] = collections.deque()
    keepalive: list[object] = []
    try:
        gc.collect()

        live_module_dict_ids: set[int] = {id(builtins.__dict__)}
        for mod in tuple(sys.modules.values()):
            if mod is not None and issubclass(type(mod), types.ModuleType):
                d = _MODULE_DICT_GET(mod)
                if d is not None:
                    live_module_dict_ids.add(id(d))

        _tk = sys.modules.get("_tkinter")
        tkapp_type_ids = frozenset(
            id(cls)
            for name in ("TkappType", "TkttType", "Tcl_Obj")
            if type(cls := getattr(_tk, name, None)) is type
        )
        tk_mod = sys.modules.get("tkinter")
        misc_cls = getattr(tk_mod, "Misc", None)
        if type(misc_cls) is not type:
            misc_cls = None
        misc_dict_get = (
            misc_cls.__dict__["__dict__"].__get__
            if misc_cls is not None and "__dict__" in misc_cls.__dict__
            else None
        )
        tk_dict_getters: list[tuple[type, object]] = []
        for cls_name in ("Misc", "Variable", "Image"):
            cls = getattr(tk_mod, cls_name, None)
            if type(cls) is type and "__dict__" in cls.__dict__:
                tk_dict_getters.append((cls, cls.__dict__["__dict__"].__get__))
        tk_dict_getters_t = tuple(tk_dict_getters)

        effective_target_ids: set[int] = set(target_ids) if target_ids else set()
        visited_ids: set[int] = set()

        for interp in tracked_interps:
            if interp is not None:
                iid = id(interp)
                if iid not in visited_ids:
                    visited_ids.add(iid)
                    keepalive.append(interp)
                    queue.append(interp)
        interp = None

        for wr in weak_targets:
            if wr is not None:
                wobj = wr()
                if wobj is not None:
                    wid = id(wobj)
                    effective_target_ids.add(wid)
                    if wid not in visited_ids:
                        visited_ids.add(wid)
                        keepalive.append(wobj)
                        queue.append(wobj)
                wobj = None
        wr = None

        all_gc = gc.get_objects()

        live_unrelated_tkapp_ids: set[int] = set()
        if misc_cls is not None and misc_dict_get is not None:
            for o in all_gc:
                if issubclass(type(o), misc_cls) and id(o) not in effective_target_ids:
                    d = misc_dict_get(o)
                    if type(d) is dict and d.get("_tkloaded"):
                        cmds = d.get("_tclCommands")
                        if type(cmds) is list and cmds:
                            tk_obj = d.get("tk")
                            if tk_obj is not None and id(tk_obj) not in effective_target_ids:
                                live_unrelated_tkapp_ids.add(id(tk_obj))
            o = None
            d = None
            cmds = None
            tk_obj = None

        def _is_live_unrelated_tk(candidate: object) -> bool:
            if not live_unrelated_tkapp_ids:
                return False
            cid = id(candidate)
            if cid in effective_target_ids:
                return False
            if cid in live_unrelated_tkapp_ids:
                return True
            cand_t = type(candidate)
            for cls, d_get in tk_dict_getters_t:
                if issubclass(cand_t, cls):
                    cd = d_get(candidate)
                    if type(cd) is dict:
                        c_interp = cd.get("tk")
                        if c_interp is None:
                            c_interp = cd.get("_tk")
                        if c_interp is not None and id(c_interp) in live_unrelated_tkapp_ids:
                            return True
                    return False
            return False

        for o in all_gc:
            oid = id(o)
            if (issubclass(type(o), tk_types) or oid in effective_target_ids) and not _is_live_unrelated_tk(o):
                if oid not in visited_ids:
                    visited_ids.add(oid)
                    keepalive.append(o)
                    queue.append(o)
            if tkapp_type_ids or effective_target_ids:
                for el in gc.get_referents(o):
                    eid = id(el)
                    if (
                        id(type(el)) in tkapp_type_ids or eid in effective_target_ids
                    ) and not _is_live_unrelated_tk(el):
                        if eid not in visited_ids:
                            visited_ids.add(eid)
                            keepalive.append(el)
                            queue.append(el)
                el = None
        all_gc = None
        o = None

        if effective_target_ids:
            for tid in effective_target_ids:
                if tid not in visited_ids:
                    return True

        if not queue:
            return False

        own_container_ids: set[int] = {id(queue), id(keepalive)}
        if type(tracked_interps) is list or type(tracked_interps) is tuple:
            own_container_ids.add(id(tracked_interps))
        if extra_own_ids:
            own_container_ids.update(extra_own_ids)

        while queue:
            unacc, refs = _unaccounted_refcount_and_referrers(queue[0])
            if unacc > 0:
                refs = None
                return True
            queue.popleft()
            for rr in refs:
                rr_id = id(rr)
                if rr_id in own_container_ids or rr_id in visited_ids or rr_id in live_module_dict_ids:
                    continue
                if len(visited_ids) >= max_nodes:
                    refs = None
                    rr = None
                    return True
                visited_ids.add(rr_id)
                keepalive.append(rr)
                queue.append(rr)
            refs = None
            rr = None

        return False
    except Exception:  # noqa: BLE001
        return True
    finally:
        queue.clear()
        keepalive.clear()


def _obj_has_tk_ref(
    roots: tuple[object, ...],
    tk_types: tuple[type, ...],
    target_ids: set[int],
    *,
    max_depth: int | None = None,
    max_nodes: int = 250_000,
) -> bool:
    """Return True if any object in *roots* transitively pins a Tk/App instance (or one of
    *target_ids*) via pure-C FIFO BFS with zero user descriptor/property/__getattr__/
    metaclass execution (NEON-R26-3, NEON-R27-1, NEON-R27-3, CARBON-R27-1, CARBON-R27-2,
    OPUS-R27-1, OPUS-R27-2, CARBON-R28-1, CARBON-R28-2, OPUS-R28-1, OPUS-R28-2, CARBON-R29-2).

    Linear chain hops (tb_next, f_back, __cause__, __context__) do not count toward
    *max_depth*. Fails closed (returns True) if a traversal cap is exceeded, an unexpected
    error occurs, or an opaque non-GC C object is encountered while a live Tk object has an
    unaccounted non-GC C reference."""
    found, saw_opaque = _scan_tk_ref(
        roots,
        tk_types,
        target_ids,
        max_depth=max_depth,
        max_nodes=max_nodes,
    )
    if found:
        return True
    if saw_opaque:
        return _has_unaccounted_opaque_tk_pin(tk_types, target_ids=target_ids)
    return False


def _clear_sys_last_attrs() -> None:
    """Clear traceback frames on sys.last_* and delete all four sys.last_* attributes."""
    for attr in ("last_exc", "last_value", "last_traceback", "last_type"):
        val = getattr(sys, attr, None)
        try:
            if val is not None and issubclass(type(val), BaseException):
                _clear_exc_frames(val, preserve_tb=False)
            elif attr == "last_traceback" and type(val) is types.TracebackType:
                traceback.clear_frames(val)
        finally:
            val = None
            if hasattr(sys, attr):
                delattr(sys, attr)


def _scrub_sys_last_tk(
    tk_mod,
    *targets,
    _tracked_interps=(),
    _extra_own_ids=(),
    _weak_targets=(),
) -> bool:
    """Ensure no Tk/TkappObject/App references linger in sys.last_* after teardown while leaving
    unrelated pre-existing sys.last_* entries intact (NEON-R25-1, CARBON-R25-1, OPUS-R25-1,
    NEON-R26-3, CARBON-R27-2, CARBON-R28-1, OPUS-R28-1, OPUS-R28-2, CARBON-R29-2, NEON-R30-1..2,
    CARBON-R30-1..2, OPUS-R30-1).

    When ``_scan_tk_ref`` encounters an opaque non-GC C object without direct reachability,
    performs a post-GC reverse-BFS unaccounted-refcount check across destroyed/targeted Tk/App
    objects (including secondary ``tk.Tk()`` instances and ``_tracked_interps``) and scrubs
    ``sys.last_*`` iff an unaccounted non-GC C pin or unresolved target exists. Returns True
    iff ``sys.last_*`` was scrubbed."""
    tk_type_list: list[type] = [App]
    for name in ("Misc", "Variable", "Image"):
        cls = getattr(tk_mod, name, None)
        if type(cls) is type:
            tk_type_list.append(cls)
    _tk = sys.modules.get("_tkinter")
    for name in ("TkappType", "TkttType", "Tcl_Obj"):
        cls = getattr(_tk, name, None)
        if type(cls) is type:
            tk_type_list.append(cls)
    tk_types = tuple(tk_type_list)

    target_ids: set[int] = set()
    tracked_list: list[object] = []
    extra_own_ids: set[int] = set(_extra_own_ids) if _extra_own_ids else set()
    if type(_tracked_interps) is list or type(_tracked_interps) is tuple:
        extra_own_ids.add(id(_tracked_interps))
    for ti in _tracked_interps:
        if ti is not None:
            target_ids.add(id(ti))
            tracked_list.append(ti)
    ti = None
    for t in targets:
        if t is None:
            continue
        if type(t) is int:
            target_ids.add(t)
        else:
            target_ids.add(id(t))
            tracked_list.append(t)
    t = None
    targets = ()
    _tracked_interps = ()

    scan_target_ids: set[int] = set(target_ids)
    for wr in _weak_targets:
        if wr is not None:
            wobj = wr()
            if wobj is not None:
                scan_target_ids.add(id(wobj))
            wobj = None
    wr = None

    try:
        roots = tuple(
            val
            for val in (
                getattr(sys, "last_traceback", None),
                getattr(sys, "last_exc", None),
                getattr(sys, "last_value", None),
                getattr(sys, "last_type", None),
            )
            if val is not None
        )
        if not roots:
            return False
        scrub_all, saw_opaque = _scan_tk_ref(roots, tk_types, scan_target_ids)
        roots = ()

        if not scrub_all and saw_opaque:
            scrub_all = _has_unaccounted_opaque_tk_pin(
                tk_types,
                target_ids=target_ids,
                tracked_interps=tracked_list,
                extra_own_ids=extra_own_ids,
                weak_targets=_weak_targets,
            )

        if scrub_all:
            _clear_sys_last_attrs()
            gc.collect()
            return True
        return False
    finally:
        tracked_list.clear()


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
                _clear_exc_frames(exc)
            raise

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
                                try:
                                    self.root.destroy()
                                except Exception:  # noqa: BLE001, S110 - tkinter.TclError: the window is already gone
                                    pass
                        finally:
                            self._clear_tk_refs()
        finally:
            self = None


def run_gui(hc: HandClient, link, title: str, camera: int | None = None) -> int:
    try:
        return _run_gui_body(hc, link, title, camera)
    except BaseException as exc:
        _clear_exc_frames(exc)
        raise


def _run_gui_body(hc: HandClient, link, title: str, camera: int | None = None) -> int:
    tk, _ttk = _import_tk()

    is_main = threading.current_thread() is threading.main_thread()
    gui_ident = threading.get_ident()
    prev_sigint = signal.getsignal(signal.SIGINT) if is_main else None
    root = None
    root_wr = None
    app: App | None = None
    app_wr = None
    tk_interp = None
    _unwind_toplevels = None
    _report_callback_exception = None
    fallback_closed = False
    _tk_c_mod = sys.modules.get("_tkinter")
    orig_tk_create = getattr(_tk_c_mod, "create", None) if _tk_c_mod is not None else None
    tracked_interps: list[object] = []
    track_active = [True]
    _track_tk_create = None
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
                    try:
                        root.destroy()
                    except Exception:  # noqa: BLE001, S110
                        pass

    try:
        try:
            if callable(orig_tk_create):

                def _track_tk_create(
                    *c_args,
                    _orig=orig_tk_create,
                    _gui_ident=gui_ident,
                    _active=track_active,
                    _tracked=tracked_interps,
                    **c_kwargs,
                ):
                    interp = _orig(*c_args, **c_kwargs)
                    if _active[0] and threading.get_ident() == _gui_ident:
                        _tracked.append(interp)
                    return interp

                try:
                    _tk_c_mod.create = _track_tk_create
                except (AttributeError, TypeError):
                    orig_tk_create = None
                    _track_tk_create = None
            root = tk.Tk()
            try:
                root_wr = weakref.ref(root)
            except TypeError:
                root_wr = None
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
                                traceback.clear_frames(tb)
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
            # Clear frames on any escaping Tk/App exception and park it in a GC-tracked list
            # BEFORE finally runs _scrub_sys_last_tk so neither traceback frames nor CPython's
            # non-GC _PyErr_StackItem can falsely trigger opaque scrubbing of unrelated sys.last_*
            # entries (NEON-R29-4, CARBON-R30-2).
            _clear_exc_frames(body_exc)
            escaping_box.append(body_exc)
            body_exc = None
    finally:  # Ctrl-C or an error during App() or Tk still sends X, closes link, destroys root, breaks Tk closure cycles, scrubs sys.last_* (with post-GC reverse-BFS refcount check for opaque C containers across destroyed/tracked Tk instances), drops all tracked GUI-thread interps on the Tk thread, and restores SIGINT (CARBON-R13-3, DEEP-H1FW-M7, NEON-R19-4, CARBON-R19-1, CARBON-R23-1, CARBON-R24-1, NEON-R25-1, CARBON-R25-1, OPUS-R25-1, OPUS-R28-2, NEON-R29-4, CARBON-R29-2, OPUS-R30-2, CARBON-R30-2)
        try:
            _teardown()
        finally:
            try:
                track_active[0] = False
                if orig_tk_create is not None and _tk_c_mod is not None:
                    if getattr(_tk_c_mod, "create", None) is _track_tk_create:
                        _tk_c_mod.create = orig_tk_create
                _track_tk_create = None
                orig_tk_create = None
                if isinstance(getattr(root, "__dict__", None), dict):
                    root.__dict__.pop("report_callback_exception", None)
                app_wr = weakref.ref(app) if app is not None else None
                fallback_root_id = id(root) if (root is not None and root_wr is None) else None
                if tk_interp is not None:
                    already_tracked = False
                    for ti in tracked_interps:
                        if ti is tk_interp:
                            already_tracked = True
                            break
                    ti = None
                    if not already_tracked:
                        tracked_interps.append(tk_interp)
                _unwind_toplevels = None
                _report_callback_exception = None
                _teardown = None
                app = None
                root = None
                tk_interp = None
                live_targets: list[int] = []
                for ti in tracked_interps:
                    live_targets.append(id(ti))
                ti = None
                weak_targets: list[object] = []
                if root_wr is not None:
                    if root_wr() is not None:
                        weak_targets.append(root_wr)
                elif fallback_root_id is not None:
                    live_targets.append(fallback_root_id)
                if app_wr is not None:
                    if app_wr() is not None:
                        weak_targets.append(app_wr)
                _scrub_sys_last_tk(
                    tk,
                    *live_targets,
                    _tracked_interps=tracked_interps,
                    _extra_own_ids={id(escaping_box)},
                    _weak_targets=tuple(weak_targets),
                )
            finally:
                try:
                    track_active[0] = False
                    if orig_tk_create is not None and _tk_c_mod is not None:
                        if getattr(_tk_c_mod, "create", None) is _track_tk_create:
                            _tk_c_mod.create = orig_tk_create
                    _track_tk_create = None
                    orig_tk_create = None
                    tracked_interps.clear()
                    tk_interp = None
                    root_wr = None
                    app_wr = None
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
