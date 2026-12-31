# -*- mode: python ; coding: utf-8 -*-
"""One-directory build with the same startup resources on each platform."""

import os
from pathlib import Path
import runpy
import sys

from PyInstaller.utils.hooks import collect_all


project = Path(os.environ.get("XRD_COMBINE_SOURCE_DIR", SPECPATH)).resolve()
resources = project / "xrd_workbench" / "resources"
runtime_files = (
    "xrd_combine.ico",
    "xrd_combine.png",
    "atom_styles.json",
    "space_groups.json",
    "f0_WaasKirf.dat",
    "startup_splash.png",
)
datas = [(str(resources / name), ".") for name in runtime_files]
for name in ("new_year_trees.png", "new_year_ded_moroz.png"):
    if (resources / name).is_file():
        datas.append((str(resources / name), "."))
datas += [
    (str(project / "xrd_workbench" / "pivo.json"), "."),
    (str(project / "LICENSE"), "."),
    (str(project / "THIRD_PARTY_NOTICES.txt"), "."),
]
# The workflow may also build an older source tag without the examples.
examples = resources / "examples"
if examples.is_dir():
    datas += [(str(examples), "examples")]
binaries = []
hiddenimports = []
for package in ("unit_cell_gui", "pyqtgraph", "spglib"):
    package_datas, package_binaries, package_hiddenimports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hiddenimports

a = Analysis(
    [str(project / "run_xrd_combine.py")],
    pathex=[str(project)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pyi_splash", "tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="XRD Combine",
    console=False,
    contents_directory="_internal" if sys.platform == "darwin" else ".",
    icon=str(resources / "xrd_combine.ico") if sys.platform == "win32" else None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    name="XRD Combine",
)

if sys.platform == "darwin":
    version = runpy.run_path(str(project / "xrd_workbench" / "version.py"))["APP_VERSION"]
    app = BUNDLE(
        coll,
        name="XRD Combine.app",
        icon=str(resources / "xrd_combine.png"),
        bundle_identifier="io.github.ofussr.xrd-combine",
        version=version,
        info_plist={"NSHighResolutionCapable": True},
    )
