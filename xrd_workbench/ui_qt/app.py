"""Command-line bootstrap for XRD Combine."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import sys

from ..version import APP_VERSION


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="XRD Combine",
        description="XRD Combine desktop application.",
    )
    parser.add_argument("paths", nargs="*", help="measurement and CIF files to open")
    parser.add_argument("--no-splash", action="store_true", help="skip the startup window")
    parser.add_argument("--version", action="version", version=APP_VERSION)
    return parser


def _qt_application():
    # Configure shared OpenGL contexts before constructing QApplication.
    from unit_cell_gui import configure_qt_opengl

    configure_qt_opengl()
    from PySide6.QtWidgets import QApplication
    application = QApplication.instance() or QApplication(sys.argv[:1])
    application.setApplicationName("XRD Combine")
    application.setApplicationVersion(APP_VERSION)
    return application


def _close_after_paint(window, close) -> None:
    from PySide6.QtCore import QEvent, QObject, QTimer

    class FirstPaint(QObject):
        def finish(self):
            window.removeEventFilter(self)
            close()
            self.deleteLater()

        def eventFilter(self, watched, event):
            if watched is window and event.type() == QEvent.Type.Paint:
                # The filter runs before Qt paints; close on the next turn.
                window.removeEventFilter(self)
                self.timer.start(0)
            return False

    observer = FirstPaint(window)
    window.installEventFilter(observer)
    observer.timer = QTimer(observer)
    observer.timer.setSingleShot(True)
    observer.timer.timeout.connect(observer.finish)
    # A minimized or hidden window may not get a paint event at startup.
    observer.timer.start(1500)


def _launch(arguments) -> int:
    from .single_instance import SingleInstance

    instance = SingleInstance()
    splash = None
    try:
        try:
            primary = instance.start_or_forward(arguments.paths, defer_mailbox=True)
        except OSError as exc:
            application = _qt_application()
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(None, "XRD Combine", str(exc))
            return 2
        if not primary:
            return 0
        if not arguments.no_splash:
            from ..startup_splash import StartupSplash

            splash = StartupSplash()
            if sys.platform != "darwin":
                splash.start()
        application = _qt_application()
        instance.start_mailbox()
        if splash is not None and sys.platform == "darwin":
            splash.start()  # AppKit shares Qt's NSApplication on the main thread.

        # The IPC thread now accepts requests while scientific modules load.
        from PySide6.QtGui import QIcon
        from ..application_resources import resource_path
        from .main_window import MainWindow

        icon_path = resource_path("xrd_combine.ico")
        if icon_path is not None:
            application.setWindowIcon(QIcon(str(icon_path)))
        window = MainWindow(initial_paths=arguments.paths)
        if splash is not None:
            _close_after_paint(window, splash.close)
        window.show()
        instance.attach(window.open_external_files)
        return application.exec()
    finally:
        if splash is not None:
            splash.close()
            splash.wait()
        instance.close()


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(list(argv) if argv is not None else None)
    try:
        return _launch(arguments)
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith(("PySide6", "unit_cell_gui")):
            raise
        print(
            "PySide6 and unit-cell-gui are required for XRD Combine 3. "
            "Install dependencies with: py -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 2
    except ImportError as exc:
        print(f"The Qt runtime could not be loaded: {exc}", file=sys.stderr)
        return 2


__all__ = ["main"]
