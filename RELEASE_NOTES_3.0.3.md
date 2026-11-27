# XRD Combine 3.0.3

Changes since **XRD Combine 3.0.2**.

## Independent tabs

- Right-click a Viewer, Structures, Pole figures or RSM heading to open a new
  empty instance, duplicate the clicked one, or close it. The menu acts on the
  clicked heading even when another tab is active. Repeated tabs get numbered
  headings and can be reordered by dragging.
- Each instance has its own assigned objects, settings and **radiation**.
  Changing the radiation in one tab does not change another.
- Closing a tab keeps shared project sources; unsaved local processing or
  analysis asks for confirmation. At least one instance of each type stays
  open.

## Viewer processing

- **Replace** updates only the current Viewer's working measurement; the
  project source and other tabs keep their data. Accepted peaks, background and
  hkl assignments of that measurement in that Viewer are invalidated.
- **Reset tab** (added in 3.0.2) now acts on one instance: it restores default
  settings and radiation of the active instance while keeping its sources, accepted analysis and applied local corrections.

## Projects and tab files

- Projects store all instances, their order and the active one; a tab file
  stores one instance with the sources it needs. **Load tab** replaces the
  matching instance and leaves the others alone.
- 3.0.3 writes session schema 4 and reads schemas 1–3, including projects
  and tab files saved by 3.0.2. The shared radiation of a 3.0.2 project
  is copied into each instance. Version 3.0.2 cannot open schema-4 files.

## Reference peaks

The reference-peak editor saves its editable `pivo.json` in the per-user data
directory (`%LOCALAPPDATA%\XRD Combine` on Windows), so an installation in
Program Files does not need administrator rights for this operation. An
existing list beside the EXE is read until the first save and carried into
the user copy together with the edits. That copy, including an empty list,
then takes precedence. The installation's file is left intact. A failed save
keeps the edits in the open editor and reports the error.

Before saving, add any newly entered peak to the list or clear its input
fields. This prevents the editor from silently discarding pending input.

## Peaks and background

- **Do Fit** refines all peaks of a measurement together with a smooth spline
  background over the whole scan, from the original data, with Poisson or
  estimated noise weights and robust weights for reflections that are not in
  the table. A result is applied only after a converged refinement; otherwise
  the previous result stays and a message explains why. Repeating Do Fit on
  unchanged data does not drift.
- Drawn and found peaks become *prepared* components (grey rows, dashed
  outlines) without changing the background. **Draw peak** always adds a
  component, also under an existing peak; **Redraw selected…** redraws one.
- The peak table shows standard errors. An asymmetric (split-Voigt) profile is
  chosen when the data need it; the **Asymmetry** column can keep a peak
  symmetric. Each peak's width is limited to about five times its drawn or
  found width.
- **Background change scale** (presets 1, 2, 3, 5, 8; default 3°) sets the
  narrowest bend of the background away from peaks.
- **Find background** proposes background steps (β-filter edges of strong
  reflections and other abrupt jumps) for confirmation; **Straighten
  background in region…** and **Ignore region in fit…** handle special
  intervals.
- Refinements run in the background with **Cancel**; the measurement's peak
  and background controls are locked meanwhile and a result is discarded if
  its inputs changed.

The behaviour is specified in FITTING_SPEC.md.

## Cell indexing

- **Detected peaks… > Index cell…** is available by default. In 3.0.2 it
  required a Debug setting. Indexing uses the primary peaks as the
  peak table shows them, including an unapplied correction preview; changing
  the measurement, peaks or correction invalidates open results.
- **Boultif–Louër**, implemented from Boultif & Louër (1991, 2004): dichotomy
  search of all cells within the limits, crystal systems from cubic to
  triclinic, optional zero-shift estimate from reflection pairs (Dong et al.
  1999) and zero refinement. After each run the window states what was
  covered: the planned volume range completed, a stop after the first credible
  solution (default; **Scan every volume shell** continues), or a stop at the
  domain budget with the volume reached. An incomplete search does not exclude
  the cells it did not reach.
- **Visser**, implemented from Visser (1969): zone search, combination of the
  best zones and the Bravais test. It is not exhaustive and needs accurate
  first lines; it makes no completeness claim.
- Both methods assign lines one to one, indexing as many lines as possible
  within each line's tolerance. Candidates show system and centring, cell,
  M(N), F(N) and the zero correction; cells that predict the same lines are
  listed in decreasing symmetry. Tolerances can come from the Do Fit errors
  (max(3σ, 0.01°)); with a Kα doublet the window offers Kα1 or the weighted Kα
  mean.
- **Add cell to project…** offers a starting group in the Cell Phase editor
  that preserves the candidate's cell and centring. For example, a cubic I
  candidate opens with Im-3m, which can be changed in the editor. Accepting
  unchanged cell parameters transfers the indexed hkl to the peak table.
  **Save report…** writes the settings, search coverage, candidates and lines
  of the selected cell to a UTF-8 text file, including diagnostics when the
  search found no candidates.
- **Peaks and settings** keeps the input controls and method notes together.
  **Candidates** gives the window to the candidate and reflection tables,
  with a draggable divider between them.
- Unexpected candidate-reduction or refinement errors are reported as
  calculation failures instead of silently removing candidates. Expected
  singular/reduction failures and the existing reflection limit still reject
  a trial cell.

The algorithms, their deviations from the papers and their limits are in
INDEXING.md. Positions alone cannot separate cells that predict the same lines,
and no indexing result is guaranteed to be the true cell: check candidates
against intensities, systematic absences and chemistry.

## CIF import, rendering and dependencies

- When no symmetry operations are listed in the CIF, a uniquely identified
  space-group setting supplies them to the structure, powder reflections and
  poles. The cell metric must agree with the setting; ambiguous or conflicting
  metadata is rejected rather than interpreted as P1.
- Both Weighted Blended OIT options are off by default. Open the shared
  controls with Shift + right-click on the 3D canvas or through **About >
  Debug > 3D transparency**. Changes take effect on confirmation; existing
  saved choices remain in effect.
- Requirements: **Python 3.12 or newer**, NumPy ≥ 2.5.4, SciPy ≥ 1.18.1,
  unit-cell-gui ≥ 0.3.0 and spglib (see requirements.txt).

## Known limitations

- A broad peak on a background that changes on a comparable scale cannot be
  separated from it by the data alone; the fit reports a large area error.
- A peak cut by a filter edge is described by neither profile.
- Long scans need time for a converged background (about 50 s for Find
  background on a 25 767-point scan with 12 peaks at the 3° scale).
- Boultif–Louër in the monoclinic and triclinic systems can take minutes; a
  wrong zero hypothesis may run to the domain budget.

See [VALIDATION.md](VALIDATION.md) for the release checks.
