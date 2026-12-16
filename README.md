<p align="center">
  <img src="xrd_workbench/resources/xrd_combine.png" width="220" alt="XRD Combine">
</p>

<h1 align="center">XRD Combine</h1>

<p align="center">
  <strong>3.0.5</strong><br>
  <a href="https://github.com/ofussr/XRD-Combine/releases">Releases</a> ·
  <a href="RELEASE_NOTES_3.0.5.md">Release notes</a> ·
  <a href="USER_GUIDE.md">User guide</a> ·
  <a href="POWDER_REFINEMENT.md">Powder refinement</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="VALIDATION.md">Validation</a>
</p>

XRD Combine is a desktop application for X-ray diffraction analysis. You can
inspect a scan, fit peaks, index a unit cell, compare measurements with CIF
structures and refine a powder pattern in the same project. The structure
viewer, pole figures and reciprocal-space maps share the project’s phases.

The interface is available in English, French and Russian. The desktop build
targets Windows, Linux and macOS on x64 and ARM64.

## Quick start

### Try a built-in project

Choose **File → Examples → Refinement**. Both projects use the same synthetic
two-phase powder pattern. The pdCIF pattern, two structural CIFs and both project
files are included with the application and work offline.

| Example | What to try |
| --- | --- |
| **Starting project — ZnO + Al2O3** | In Viewer, expand **Phases** and click **Open Refinement tab**. Set the background polynomial degree to 2 in **Profile**. Start by refining the background and scales. |
| **Completed refinement — ZnO + Al2O3** | In Refinement, choose one of the seven calculations in the history at the bottom and click **Restore**. Compare the first and last difference curves. Select **PNG / SVG** to inspect the overlap around 68°. |

Follow the [seven stages](POWDER_REFINEMENT.md#worked-example) to reproduce
the final fit. Its Rwp is 3.449% and its estimated ZnO mass fraction is
40.024%. This example illustrates the calculation on synthetic data.
[Experimental checks](VALIDATION.md) show how results can depend on the
structural model, instrument and specimen.

Opening an example replaces the current project. If data are open, you can
save first, continue without saving or cancel. **Ctrl+S** asks for a filename
the first time you save your copy.

### Open your own data

1. Drag scans or CIFs into the window, or use **Open files…** in **Project data**.
   Check the objects to use in the active tab.
2. Select the scan and verify its axis and radiation. For a two-column file,
   use **Assign…** to identify the first column.
3. For individual peaks, use **Find background** and **Search whole scan…**
   in Viewer. For whole-pattern refinement with known
   phases, go directly to **Phases → Open Refinement tab**.
4. Save the project with **Ctrl+Shift+S**. Keep the original data files
   alongside it when moving to another computer.

## Main workspace

Right-click a tab to open another instance, duplicate it or close it. Drag
tabs to change their order. Each instance has its own assignments and
radiation settings. Use two Viewers to compare different processing choices
on the same source, or two Refinement tabs to test different models.

| Workspace | Main tasks |
| --- | --- |
| [Viewer](USER_GUIDE.md#viewer) | Inspect scans, correct axes, fit background and Voigt peaks, analyse Kα doublets, assign reflections, index cells and export phase plots. |
| [Structures](USER_GUIDE.md#structures) | Inspect CIF structures and unit cells, orient a 3D view, calculate diffraction patterns and reflection tables, and save PNG or SVG drawings. |
| [Pole figures](USER_GUIDE.md#pole-figures) | View experimental pole figures, rotate one or two calculated phases, locate hkl, select a rotation axis and draw a zone trace. |
| [RSM](USER_GUIDE.md#reciprocal-space-maps-rsm) | Inspect measured reciprocal-space maps and calculate reflection positions for a chosen geometry. |
| [Refinement](USER_GUIDE.md#refinement) | Refine a powder profile, calibrate an instrument, inspect residuals, estimate crystalline phase fractions and analyse a series. |

### Peaks and phase assignment

**Find background** proposes possible steps. Inspect them on the plot and
clear false detections before accepting. A suggested position can be
adjusted. **Search whole scan…** opens a candidate table. Check the peaks you
want to fit and use **Do Fit** to refine them together.

On uniformly spaced scans the Fourier window shows the power spectrum.
When XRDML contains suitable detector geometry, dashed guides mark the
expected detector frequency and its harmonics. Drag a triangular handle or
its line to move a boundary. Select an interval away from the edges to
reject a band. The original points remain available.

Use **Detected peaks… → Assign to phases…** to compare primary peaks with
visible phases. Review unique matches, overlaps and unexplained reflections.
For an unknown cell, follow the [indexing guide](INDEXING.md).

### Refining a powder pattern

| Available information | Workflow |
| --- | --- |
| Atomic structure for each phase | Use Rietveld refinement and inspect both the profile and the structural parameters. |
| Unit cell from indexing | Fit a single pattern with Pawley or Le Bail. Link a compatible atomic structure for Rietveld refinement. |
| Instrument standard | Use **Calibrate with standard** and save the instrumental contribution for other measurements with the same optics. |
| Series of scans | Fit in sequence or jointly with selected shared parameters. |

Start with the scales and background. Check the zero offset and unit-cell
parameters before refining profile widths. Release structural parameters
in small groups. Compare the residual curve, uncertainties and correlations
at each stage. The history lets you return to an earlier calculation.

The powder model targets laboratory Bragg–Brentano measurements. Crystalline
mass fractions depend on the supplied structures and corrections. A low Rwp
can coexist with biased composition. See [known limitations](VALIDATION.md),
including the tests on mixtures containing NiO.

### Files and export

Read XRDML/XML, supported Bruker RAW v3/v4 scans, two-column XY, TXT, DAT
or CSV data, CIF structures and [powder CIF profiles](USER_GUIDE.md#powder-cif-import).
Open a `.cif` or `.pdcif` file and select a scan in **Project data**. Choose
**View pdCIF profile…** to inspect observed and calculated intensities, their
difference, background, linked phases and reflections when present. See [supported files](USER_GUIDE.md#supported-files)
for axes and format limitations.

Use **Graph export…** in Viewer or **PNG / SVG** in Refinement for a preview
with phase markers and reflection labels. Refinement can export profiles and
parameters to CSV, calculations to JSON and eligible structures to a new CIF.

## Saving projects and tabs

**File → Save project** saves the entire workspace. **Save current tab…**
saves one tab and its accepted analysis. Source files are referenced by
path and checksum. Keep them with the saved file. Read the
[recovery instructions](USER_GUIDE.md#saving-projects-and-tabs) before
substituting changed data.

This version reads schemas 1–8 and writes schema 8. **3.0.4 reads up to
schema 4.** If you still use 3.0.4, keep your original project and use
**Save project as…** in 3.0.5 to write a new file. The new file cannot
be opened in 3.0.4. The [session format](SESSION_FORMAT.md) describes
how optional records, calculation history and unknown features are handled.

## Installation

For a desktop package, extract the complete archive and launch XRD Combine
from the extracted folder. Keep the bundled resources beside the executable.

For a source installation, use Python 3.12 and a dedicated virtual environment.
From the project root, create it with `python -m venv .venv`. Activate it using
`.\.venv\Scripts\Activate.ps1` in Windows PowerShell or
`source .venv/bin/activate` on Linux and macOS.

```bash
python -m pip install -r requirements.txt
python run_xrd_combine.py --version
python run_xrd_combine.py
```

You can also use `python -m xrd_workbench` or supply files at startup.

```bash
python run_xrd_combine.py measurement.xrdml structure.cif
```

## Building the desktop application

From the same environment, use the supplied PyInstaller specification.

```bash
python -m pip install pyinstaller==6.22.3
python -m PyInstaller --clean --noconfirm XRD_Combine.spec
```

Distribute the whole `dist/XRD Combine` directory on Windows and Linux or
`dist/XRD Combine.app` on macOS. The specification includes both refinement
projects, their inputs, application artwork, crystallographic resources,
reference peaks and notices. Use `--no-splash` to skip the startup window.

The manual [desktop workflow](.github/workflows/build-desktop.yml) builds
six platform and architecture combinations. It checks the bundled resources,
native architecture and executable version before uploading each archive.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

Use `python -m pytest -m "base or diffraction"` for a subset. See
[the test groups](tests/conftest.py) and [validation record](VALIDATION.md)
for additional checks, external data sources and known limitations.
External experimental datasets are kept outside the repository.

## Documentation

- [User guide](USER_GUIDE.md) · [Mouse controls](USER_GUIDE.md#mouse-controls) · [Interface settings](USER_GUIDE.md#interface-settings)
- [Peak fitting](FITTING_SPEC.md) · [Indexing](INDEXING.md) · [Whole-pattern refinement](POWDER_REFINEMENT.md)
- [Session format](SESSION_FORMAT.md) · [Architecture](ARCHITECTURE.md) · [Validation](VALIDATION.md)
- [Release notes](RELEASE_NOTES_3.0.5.md) · [Changes since 3.0.4](CHANGELOG.md#305) · [Release history](CHANGELOG.md) · [Roadmap](ROADMAP.md)

## License

Copyright (c) 2026 Mikhail Mirushchenko. XRD Combine is distributed under
the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.txt)
for bundled components and reference data.

## How to cite

If you use `XRD Combine` in academic work, please cite the Zenodo record:

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22809711-blue.svg)](https://doi.org/10.5281/zenodo.22809711)
