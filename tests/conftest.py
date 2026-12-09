"""Pytest configuration and macOS background-only Tk helper for hand1 tests.

Only loaded during test runs (never imported by production ``app/main.py``), so
interactive user launches of ``app/main.py`` remain completely unchanged while
automated test suites never pop up visible foreground windows or steal macOS
focus.
"""

from __future__ import annotations

import ctypes
import functools
import sys

_MACOS_POLICY_APPLIED = False
_MACOS_OBJC_FUNCS: tuple[object, object, object, object, object] | None = None
_NS_APP_ACTIVATION_POLICY_PROHIBITED = 2


def _apply_macos_background_policy() -> None:
    """Apply ``NSApplicationActivationPolicyProhibited`` (2) via ``libobjc``.

    IMPORTANT: Must only be called AFTER a real ``tk.Tk.__init__`` has succeeded.
    Calling ``[NSApplication sharedApplication]`` before ``Tk_Init`` crashes
    Tcl/Tk 9 on macOS because ``Tk_Init`` instantiates its own ``TKApplication``
    subclass.
    """
    global _MACOS_POLICY_APPLIED, _MACOS_OBJC_FUNCS
    if sys.platform != "darwin" or _MACOS_POLICY_APPLIED:
        return
    try:
        if _MACOS_OBJC_FUNCS is None:
            objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.dylib")
            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            msg_send_0 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
                ("objc_msgSend", objc)
            )
            msg_send_1_long = ctypes.CFUNCTYPE(
                ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long
            )(("objc_msgSend", objc))
            ns_app_cls = objc.objc_getClass(b"NSApplication")
            sel_shared = objc.sel_registerName(b"sharedApplication")
            sel_set_policy = objc.sel_registerName(b"setActivationPolicy:")
            if not (ns_app_cls and sel_shared and sel_set_policy):
                return
            _MACOS_OBJC_FUNCS = (msg_send_0, msg_send_1_long, ns_app_cls, sel_shared, sel_set_policy)
        msg_send_0, msg_send_1_long, ns_app_cls, sel_shared, sel_set_policy = _MACOS_OBJC_FUNCS
        ns_app = msg_send_0(ns_app_cls, sel_shared)
        if ns_app:
            msg_send_1_long(ns_app, sel_set_policy, _NS_APP_ACTIVATION_POLICY_PROHIBITED)
            _MACOS_POLICY_APPLIED = True
    except (OSError, AttributeError, TypeError, ValueError, ctypes.ArgumentError):
        return


def install_macos_background_tk() -> None:
    """Idempotently wrap ``tkinter.Tk.__init__`` and ``tkinter.Toplevel.__init__`` on macOS
    so every test window is withdrawn immediately after initialization and the process never
    activates, shows a Dock icon, or flashes foreground windows.

    No-op on non-macOS platforms or when ``tkinter`` cannot be imported (preserving all
    no-Tk skip-matrix modes).
    """
    if sys.platform != "darwin":
        return
    try:
        import tkinter as tk
    except ImportError:
        return

    orig_tk_init = getattr(tk.Tk, "__init__", None)
    if callable(orig_tk_init) and not getattr(orig_tk_init, "_hand1_bg_tk_wrapped", False):
        tcl_error = getattr(tk, "TclError", Exception)

        @functools.wraps(orig_tk_init)
        def _bg_tk_init(self, *args, **kwargs):
            orig_tk_init(self, *args, **kwargs)
            # Only withdraw & set NSApplication policy when Tk_Init actually loaded
            # (tk.Tcl() calls Tk.__init__(useTk=False) leaving _tkloaded == 0, before
            # Tcl/Tk 9 has instantiated its TKApplication subclass).
            if getattr(self, "_tkloaded", False):
                try:
                    self.withdraw()
                except (tcl_error, AttributeError):
                    pass
                _apply_macos_background_policy()

        _bg_tk_init._hand1_bg_tk_wrapped = True  # type: ignore[attr-defined]
        tk.Tk.__init__ = _bg_tk_init  # type: ignore[method-assign]

    orig_top_init = getattr(tk.Toplevel, "__init__", None)
    if callable(orig_top_init) and not getattr(orig_top_init, "_hand1_bg_tk_wrapped", False):
        tcl_error = getattr(tk, "TclError", Exception)

        @functools.wraps(orig_top_init)
        def _bg_toplevel_init(self, *args, **kwargs):
            orig_top_init(self, *args, **kwargs)
            try:
                self.withdraw()
            except (tcl_error, AttributeError):
                pass

        _bg_toplevel_init._hand1_bg_tk_wrapped = True  # type: ignore[attr-defined]
        tk.Toplevel.__init__ = _bg_toplevel_init  # type: ignore[method-assign]


def pytest_configure() -> None:
    install_macos_background_tk()
