# XRD Combine 3.0.3 validation

## Automated checks

The release checks cover independent workspaces, migration from 3.0.2,
peak and background persistence, reference peaks, CIF symmetry, and the cell
indexing dialog. **59 tests and 14 subtests passed** on Linux with Qt offscreen, Python 3.12.14,
NumPy 2.5.4, SciPy 1.18.1, PySide6 6.12.0 and unit-cell-gui 0.3.0.

## Windows checks

- A synthetic silicon pattern gave the expected cubic cell and transferred
  all 11 indexed lines to its phase. A cubic I indexing candidate opened in
  the phase editor with Im-3m and retained the indexed cell dimensions.
- On one measured KTN powder pattern, Boultif–Louër found the expected cell.
  Visser did not find that cell on the same input.
- The reference-peak editor, indexing report export, CIF symmetry import and
  transparency controls were checked in the application.

## Source archive

The ZIP contains the source tree, resources, tests and migration fixtures.
The command `python run_xrd_combine.py --version` reports `3.0.3` after
extraction. Building the Windows executable is a separate step.
