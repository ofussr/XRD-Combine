# XRD Combine 3.0.5

XRD Combine 3.0.5 brings whole-pattern powder diffraction analysis into
the application. Open a measurement in **Viewer**, add your phases and
choose **Phases → Open Refinement tab**. You can compare models in
separate tabs and return to a saved calculation at any stage.

**Upgrading from 3.0.4?** Use **Save project as…** to keep a copy of your
original project. Version 3.0.5 reads project and tab files in schemas 1–8
and writes schema 8. Version 3.0.4 can only read through schema 4. Keep
the original measurements and structures with your saved files.

## Try the two built-in examples

Choose **File → Examples → Refinement**. Both projects use the same
synthetic ZnO and Al2O3 powder pattern and work offline.

- **Starting project** opens the measurement and both structures in Viewer.
  Start by refining the background and scale factors.
- **Completed refinement** lets you restore seven stages. Compare the first
  and last difference curves and inspect the phase contributions. The final
  fit gives Rwp = 3.449% and 40.024% ZnO by mass. The simulated mixture
  contains 40% ZnO and 60% Al2O3.

## Refine a single pattern or a series

- Use **Rietveld** with atomic structures. If you have only an indexed cell,
  start with **Pawley** or **Le Bail** on one pattern. You can attach a
  compatible atomic structure later.
- Refine parameters in stages with **Auto-refine** or choose them individually.
  Calibrate the instrument against a standard and reuse the profile. Model
  specimen displacement, peak asymmetry, size, strain and preferred orientation.
- Edit atomic coordinates, occupancies and displacement parameters. Define
  parameter links, site totals, distance restraints and angle restraints
  in the interface.
- Fit a series sequentially or jointly. Choose the phases for each scan,
  share selected parameters and plot trends across the series.
- Inspect crystalline mass fractions, uncertainties, parameter correlations
  and residuals. Optional stability checks repeat the fit from different
  starting values and test predictions on withheld intervals.

## Read and compare powder CIFs

Open a one-dimensional powder pattern from a **.cif** or **.pdcif** file.
One file can contain multiple scans and linked structures. Select a scan
in **Project data → View pdCIF profile…** to inspect the deposited curves,
phase fractions and reflection markers. Imported calculations stay separate
from your local fit history. Refinement uses the supplied point weights and
excludes points with zero weight.

## Review peaks and export figures

- Inspect periodic noise in the Fourier window. Where the XRDML detector
  geometry permits, dashed lines mark expected instrumental frequencies.
  Check background steps and candidate peaks against the original data.
- Fit linked Kα1/Kα2 doublets, review likely Kβ peaks and compare observed
  peaks with visible phases. Inspect overlaps and unexplained reflections,
  then refine the unit cell from assigned peaks.
- Use **Graph export…** in Viewer or **PNG / SVG** in Refinement to prepare
  figures with phase markers, hkl labels and a magnified interval.
  Export profiles and parameters as CSV, calculation records as JSON and
  eligible refined structures as new structural CIFs. This version supports
  pdCIF import only.

## Structures and pole figures

The current view shows the selected plane or a nearby plane and its angular
error after manual rotation. Pole figures keep the grid fixed during rotation
and restore hkl labels when you release the mouse. Set a rotation axis or
trace a zone from the plot or **Locate hkl**.

## Compatibility and known limitations

- Whole-pattern refinement is experimental and targets laboratory
  Bragg–Brentano powder scans.
  A small residual alone cannot establish composition. Some NiO mixtures
  showed systematic deviations in the validation runs.
- The application uses PyQtGraph throughout. The Matplotlib dependency and
  renderer selector have been removed.
- The Bruker RAW command-line reader has moved to
  `python -m xrd_workbench.tools.bruker_raw`.
- Viewer and Refinement currently use different plot controls. An intermittent
  stall during automated Qt plotting tests remains under investigation.
