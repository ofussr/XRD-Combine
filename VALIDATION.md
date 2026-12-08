# XRD Combine 3.0.4 validation

## Release checks

- The full suite passed: **814 tests and 94 subtests**. One test was skipped
  because Qt offscreen could not create an OpenGL context.
- The English interface shows `Colours` and `Search peaks in selection`.
  The splash version and the small signature were checked at 1× and 2×.
- A project and a Viewer tab written by 3.0.3 were opened in 3.0.4. The
  original measurement and its accepted peak were restored; the saved
  layout uses the default plot theme.
- PyInstaller 6.22.3 built the Linux application with the splash artwork,
  Qt SVG library, reference list, native structure viewer and license files.
  The executable reports `3.0.4` and starts in Qt offscreen mode.
- The source ZIP contains the code, resources, workflow and tests, without a
  Git working directory or built executables. Windows and macOS binaries
  were not built in this environment.

The test environment was Linux x86_64 with Python 3.12.16, NumPy 2.5.4,
SciPy 1.18.1, PySide6 6.12.0, PyQtGraph 0.14.0 and unit-cell-gui 0.3.0.
