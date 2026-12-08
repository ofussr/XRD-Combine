"""The real Qt bootstrap hands off from an optional native startup window."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image, ImageChops

from qt_test_support import PYSIDE_AVAILABLE
from xrd_workbench.startup_splash.layout import SPLASH_SIZE, splash_image
from xrd_workbench.version import APP_VERSION

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "xrd_workbench" / "resources" / "startup_splash.png"


def test_original_art_and_runtime_version_survive_high_dpi():
    with Image.open(ASSET) as asset:
        assert asset.size == (1536, 1024)
        wanted = tuple(2 * value for value in SPLASH_SIZE)
        direct = asset.convert("RGB").resize(wanted, Image.Resampling.LANCZOS)
    big = splash_image(ASSET, size=wanted)
    assert big.size == wanted
    right_art = (600, 0, wanted[0], wanted[1] - 48)
    assert big.crop(right_art).tobytes() == direct.crop(right_art).tobytes()
    former_caption = (30, 690, 480, 750)
    assert big.crop(former_caption).tobytes() == direct.crop(former_caption).tobytes()
    corner = (1000, wanted[1] - 48, *wanted)
    assert ImageChops.difference(big.crop(corner), direct.crop(corner)).getbbox()
    same = splash_image(ASSET, version=APP_VERSION, size=wanted)
    assert big.tobytes() == same.tobytes()
    new = splash_image(ASSET, version="9.9.9", size=wanted)
    x0, y0, x1, y1 = ImageChops.difference(big, new).getbbox()
    assert 52 <= x0 < x1 <= 400 and 625 <= y0 < y1 <= 680


BOOTSTRAP = r'''
import importlib.abc
import os
import sys
import threading
from PySide6.QtCore import QEvent, QObject, QTimer
from xrd_workbench import startup_splash
from xrd_workbench.ui_qt import app, single_instance

path, scenario = sys.argv[1:]
single_instance.instance_name = lambda: 'xrd-splash-check'
startup_splash._can_show = lambda: True
opened, closed, painted = threading.Event(), threading.Event(), threading.Event()
actual_app = app._qt_application
observations = []

class Desktop:
    def open(self, title, art, *, splash):
        assert splash and art.render(2).size == (1300, 866)
        opened.set()
    def pump(self):
        pass
    def close(self):
        closed.set()

# Force a failure in the optional startup window in one otherwise real launch.
def backend():
    if scenario == 'missing-display':
        raise OSError('native display not available')
    return Desktop()
startup_splash._desktop = backend

class SeeMainImport(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'xrd_workbench.ui_qt.main_window' and scenario == 'normal':
            assert opened.wait(3), 'native startup had not opened during bootstrap'
            assert not closed.is_set(), 'startup window closed before the UI loaded'

class ObservePaint(QObject):
    def eventFilter(self, watched, event):
        if not painted.is_set() and type(watched).__name__ == 'MainWindow' and event.type() == QEvent.Type.Paint:
            painted.set()
            observations.append(('before-paint', closed.is_set()))
            QTimer.singleShot(250, self.finish)
        return False

    def finish(self):
        observations.append(('running', closed.is_set()))
        qa.quit()

sys.meta_path.insert(0, SeeMainImport())
def observed_app():
    global qa, observer
    qa = actual_app()
    observer = ObservePaint(qa)
    qa.installEventFilter(observer)
    QTimer.singleShot(10000, qa.quit)
    return qa
app._qt_application = observed_app
assert app.main([path]) == 0
assert painted.is_set(), 'real main window did not paint'
assert observations == [('before-paint', False), ('running', scenario == 'normal')], observations
assert opened.is_set() == (scenario == 'normal')
assert closed.is_set() == (scenario == 'normal')
assert len(qa.topLevelWidgets()) > 0
print('painted and handed off')
'''


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 is unavailable")
@pytest.mark.parametrize("scenario", ["normal", "missing-display"])
def test_source_bootstrap_reaches_the_real_main_window(tmp_path, scenario):
    measurement = tmp_path / "measurement.xy"
    measurement.write_text("10 4\n11 8\n12 4\n", encoding="utf-8")
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", TMPDIR=str(tmp_path),
               TMP=str(tmp_path), TEMP=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path))
    result = subprocess.run([sys.executable, "-B", "-c", BOOTSTRAP, str(measurement), scenario],
                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "painted and handed off" in result.stdout
