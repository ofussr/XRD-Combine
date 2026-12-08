"""Optional native startup window. Importing the package loads neither Qt nor Pillow."""

from __future__ import annotations

import logging
import os
import sys
from threading import Event, Thread

from ..application_resources import resource_path


_LOG = logging.getLogger(__name__)


def _desktop():
    if sys.platform == "win32":
        from .win32 import Desktop
    elif sys.platform == "darwin":
        from .appkit import Desktop
    elif sys.platform == "linux":
        if os.environ.get("WAYLAND_DISPLAY"):
            from .wayland import Desktop as WaylandDesktop

            try:
                return WaylandDesktop()
            except OSError:
                if not os.environ.get("DISPLAY"):
                    raise
        from .x11 import Desktop
    else:
        return None
    return Desktop()


def _can_show() -> bool:
    platform_plugin = os.environ.get("QT_QPA_PLATFORM", "").split(":", 1)[0].lower()
    if platform_plugin in {"offscreen", "minimal", "minimalegl", "vnc"}:
        return False
    if sys.platform == "linux":
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return sys.platform in {"win32", "darwin"}


class StartupSplash:
    """Show a splash without delaying the real application's initialization."""

    def __init__(self) -> None:
        self._stop = Event()
        self._thread = None
        self._inline_desktop = None

    def start(self) -> None:
        if self._stop.is_set() or not _can_show():
            return
        try:
            if sys.platform == "darwin":
                # Called after Qt has initialized AppKit, on the main thread.
                self._inline_desktop = self._open()
            else:
                if sys.platform == "linux" and os.environ.get("DISPLAY"):
                    # XInitThreads has to run before either UI uses Xlib.
                    from .x11 import prepare_threads

                    try:
                        prepare_threads()
                    except OSError:
                        # The Wayland path uses no Xlib and is still available.
                        if not os.environ.get("WAYLAND_DISPLAY"):
                            raise
                self._thread = Thread(target=self._run, name="xrd-startup-splash", daemon=True)
                self._thread.start()
        except Exception:
            # This window is optional, including when a native API is missing.
            _LOG.debug("Could not start the native splash", exc_info=True)

    def _open(self):
        asset = resource_path("startup_splash.png")
        if asset is None or self._stop.is_set():
            return None
        from .layout import TITLE, splash_art

        desktop = _desktop()
        if desktop is None:
            return None
        try:
            if self._stop.is_set():
                desktop.close()
                return None
            desktop.open(TITLE, splash_art(asset), splash=True)
        except Exception:
            self._close_desktop(desktop)
            raise
        return desktop

    def _run(self) -> None:
        desktop = None
        try:
            desktop = self._open()
            if desktop is not None:
                while not self._stop.is_set():
                    desktop.pump()
                    self._stop.wait(0.012)
        except Exception:
            _LOG.debug("The native splash is unavailable", exc_info=True)
        finally:
            self._close_desktop(desktop)

    @staticmethod
    def _close_desktop(desktop) -> None:
        if desktop is not None:
            try:
                desktop.close()
            except Exception:
                _LOG.debug("Could not close the native splash", exc_info=True)

    def close(self) -> None:
        self._stop.set()
        desktop, self._inline_desktop = self._inline_desktop, None
        self._close_desktop(desktop)

    def wait(self, timeout: float = 0.25) -> None:
        if self._thread is not None and self._thread.ident is not None:
            self._thread.join(timeout)
