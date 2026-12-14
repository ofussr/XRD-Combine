# XRD Combine architecture

Version 3 uses PySide6, PyQtGraph and unit-cell-gui.

## Dependency direction

```text
ui_qt ────────────────┐
  │                   │
  ▼                   ▼
services ────────► unit-cell-gui
  │                 (rendering only)
  ▼
models ◄──────────── io
  ▲
  └──── localization
```

The intended rules are:

- `models`, `services`, `io` and `localization` import no GUI toolkit
- `ui_qt` owns widgets, dialogs, the Qt event loop and PyQtGraph plots
- `unit-cell-gui` receives immutable display input and owns unit-cell painting,
  hatching, camera interaction, and orientation events;
- neither the core calculation layer nor `unit-cell-gui` owns project files or
  application navigation.

These rules and the absence of Tkinter imports are checked by
`tests/test_architecture.py`.

## Source-file intake and startup

`ui_qt.app` parses `--version` before importing GUI dependencies and configures
shared OpenGL before constructing QApplication. `ui_qt.single_instance` elects
one owner with a lifetime QLockFile whose identity is independent of version and
portable-copy location. A private local mailbox uses atomic JSON publication,
request IDs, generation IDs and acknowledgements; its worker thread continues
accepting paths while heavy imports and window construction block the main thread.
It transports only paths and activation requests, never project objects. A stale
lock is recovered only after Qt detects that the owning process is dead. Failed
handoff reports an error rather than creating a duplicate main window.

The secondary process grants Windows foreground permission before publishing its
request and exits before importing MainWindow. The primary attaches its receiver
after constructing its window. The receiver restores/activates the window and
queues imports on the UI thread, deferring them while a modal dialog is active.
Each queued batch captures its destination workspace when received.

`ui_qt.file_drop` filters file-URL drag events across the main window's nested
widgets, shows an accepted-drop hint and rejects unsupported batches, directories,
remote URLs and saved sessions. Ordinary text/internal drags retain normal handling.
The shared source-extension policy lives in `services.project_files`; dropped,
forwarded and file-dialog source paths all enter MainWindow.import_paths and the
existing ProjectFileService. Saved projects/tabs retain SessionActions routing.

## Main components

- `xrd_workbench.models.project` owns shared source documents and the ordered
  `WorkspaceInstance` registry. Each instance owns assignments, accepted state,
  radiation, analysis and local working replacements. `WorkspaceContext` scopes
  the existing page-facing project API to one stable instance identity. The
  default-type properties remain compatibility aliases for the initial instances.
- `xrd_workbench.models.analysis.MeasurementAnalysis`, owned by each workspace instance,
  is the single owner of that instance's accepted peaks, stable peak IDs, spectral relationships,
  hkl assignments and per-measurement/per-axis backgrounds. `SessionPeak` and
  the background models live in `models`; numeric arrays are read-only snapshots.
  `FittedBackground` (spline coefficients, accepted and rejected steps, excluded
  and ignored intervals) is written by the refinement; `BackgroundAnchors` is
  kept to show backgrounds saved in session schemas 1 and 2 until recalculated.
  Collections are read through snapshots and changed through the model API.
  Model events coalesce compound edits before updating the Viewer and tables.
  `services.analysis` owns Do Fit, background recalculation, step suggestions
  and companion suggestions. `services.spectral_lines` holds the second-line
  geometry (Kα2, Kβ positions and their derivative) and the positional
  pairing shared by the table companion search, peak search and Do Fit;
  `services.scan_axes` assigns the abscissa of XY files.
  `services.smoothing` holds the Whittaker, Savitzky–Golay and Fourier
  filters; a measurement's `SmoothingSettings` live in `MeasurementAnalysis`
  and the measured points are never replaced.
  Both refinements call `services.joint_fit`: one
  penalised-spline background plus all Voigt or split-Voigt peaks of a
  measurement axis, with peak-dependent background stiffness, model-based noise
  weights, robust treatment of unaccepted reflections, level hints from drawn
  peaks, background steps and ignored intervals. Linear parameters are solved
  exactly (variable projection); only centres, widths and asymmetry ratios are
  optimised. Asymmetric profiles are chosen automatically by a score test.
  Only converged results are committed, once. `services.background_steps`
  detects β-filter edges of strong reflections and other sharp steps; the UI
  shows them for confirmation (`ui_qt.background_steps_dialog`). Peaks accepted
  from a search or a drawing are stored with `refined=False` until Do Fit.
  The behaviour is specified in FITTING_SPEC.md. A refinement is split into
  `prepare_fit` (snapshot on the GUI thread), `run_fit` (pure, run by Viewer in
  its analysis QThreadPool with a cancellation event) and `commit_fit` (GUI
  thread; rejects stale results by a signature of the fit-relevant peak fields
  and the background identity, keeping fill/hkl edits). The optimiser uses
  Kaufman's variable-projection Jacobian and windowed sparse profiles.
  Project replacement/removal invalidates measurement results or phase-linked
  hkl before project notifications, even when no Viewer exists. Workspace
  unassignment of a scan from Viewer clears its analysis on all axes while
  retaining the project document and assignments to other workspaces. This
  cleanup belongs to ProjectStore and also runs without a Viewer widget.
  Plot visibility changes preserve results. Viewer tracks source payload identity
  so replacements also discard provisional previews. Cursor/drag state,
  provisional fits and dialogs remain in Qt. Accepted analysis is included in project/Viewer-tab serialization.
  Comparison is outside workflow/tab persistence;
  its existing display-bound preset files remain sufficient.
- `cif_lexer` streams the existing CIF tokens. `io.cif` groups scalar values
  and loops into named `CifData` blocks. The strict `read_cif_data` entry
  point still accepts one block. `io.pdcif_profile` handles point tables,
  grids and weight precedence. `io.pdcif` resolves phase and radiation
  references. `cif_document.build_cif_document` and `Scan1D` construct the
  usual models. `services.pdcif` applies the source weights and exclusions
  when preparing local fits. The profile inspector and fit editor share
  plot styling. No additional parser or refinement engine is required.
- `xrd_workbench.services.project_files` coordinates injected CIF, RAW, and
  scan readers with the project model and records source checksums at import.
  `services.correction` appends replayable per-axis operations to scan metadata;
  cumulative scalar metadata alone is not used to reconstruct corrected scans.
- `services.reference_peaks` validates, reads and atomically writes reference
  peak dictionaries without Qt imports. Its legacy resource locator is used
  only as a read-only fallback. `ui_qt.reference_peaks` chooses the write
  destination with `QStandardPaths.GenericDataLocation` and the fixed
  `XRD Combine/pivo.json` suffix, independently of the current executable or
  QApplication name. Viewer correction and the editor use the same destination.
  Only a missing user file falls back to the old portable/bundled list;
  saving creates the user copy, including an empty list. An existing malformed
  file is not silently replaced with defaults. Reference lists are user-wide,
  separate from project/tab persistence.
- `models.viewer.PlotAppearance` holds accepted PyQtGraph custom labels,
  line width, grid/legend and tick visibility. Viewer and structure calculation
  state own separate instances; the plot adapter reads and writes those fields.
- `xrd_workbench.io.session_codec` registers explicit model classes and accepted
  fields, with typed validation and JSON tags for tuples, mappings, numeric
  analysis arrays and sets. Runtime payloads, caches and callbacks are excluded.
  The unbounded upper d limit for a zero-degree pole range is encoded as `null`,
  never a nonstandard JSON infinity. No pickle or dynamic imports are used.
- `xrd_workbench.services.sessions` owns the versioned project/tab manifest,
  relative/absolute source references, checksums, source selectors, manual-cell
  recipes, analysis and ordered correction replay. It validates identities and
  relationships before reading sources, stages a fresh store, restores payload
  bindings, and rebuilds derived cache keys and pole reflections. A source
  resolver supplies locate/skip/cancel/use-changed decisions without a Qt import.
  Changed or missing sources invalidate dependent results before rendering.
  Tab import stages a copy, replaces only its workspace, remaps identities and
  reuses matching source/recipe objects without replacing other workspaces.
  Saves use a temporary file in the destination directory and atomic replacement;
  source files cannot be used as a save destination.
- `ui_qt.session_actions` adapts File commands to these services, resolves source
  issues and installs replacement pages only after successful model restoration.
  Old store listeners, auxiliary analysis windows and workers are detached.
  Whole-project files include validated application appearance; tab files keep
  current appearance and restore the destination instance's radiation. Appearance restoration does
  not overwrite global language/theme/atom-colour preferences.
- `xrd_workbench.models.scan` and `xrd_workbench.io` own one-dimensional scan
  data, axis selection, cloning, and format readers/writers.
- `xrd_workbench.io.bruker_raw` is the single Bruker RAW v3/v4 parser used by
  ordinary scans, reciprocal-space maps, and experimental pole figures. Its
  `ScanPath` records per-point drive motion and `MeasurementGeometry` records
  the inner and outer dimensions of a complete measurement.
  `io.bruker_raw_export` writes CSV and the JSON diagnostic report. The
  command-line tool `xrd_workbench.tools.bruker_raw` builds on both; its
  `--plot` loads `ui_qt.raw_preview` only when asked. Reader errors are
  `XRDDataError` codes; `localization.data_error_text` words them in the
  current language from `data_error.*` catalogue keys, which also give the
  English `str()` of those codes. `models`, `services`,
  `io`, `localization` and `indexing` never import `ui_qt` or `tools`
  (`tests/test_architecture.py`).
- `xrd_workbench.models.viewer` owns toolkit-independent viewer presentation
  state and numeric navigation geometry. The Viewer instance owns its lifetime,
  independently of `ViewerPage`. Assignment creates working scan clones before
  notifications; replacement refreshes clones and angle contexts in the model.
  Unassignment/removal clears object-local presentation and geometry settings.
  Visibility, colours, order, active axes, correction previews, peak-sum display,
  selection, processing result mode and default background spacing (shown as the background change scale, 4 × spacing) live here.
  Plot state contains scales, wavelength, phase rendering parameters, accepted
  manual limit entries and the current measurement/phase viewports. Viewports
  use display coordinates. The log limits remain physical
  counts, while sqrt/square limits use transformed Y coordinates. Qt adapters
  record pan/zoom changes and restore views after their initial draw. Rendering
  caches, source-identity bookkeeping and worker requests are runtime data, excluded from the project-file format.
- `xrd_workbench.models.pole_state` defines accepted calculated and experimental
  pole-figure state. Each Pole figures instance owns phase/source UIDs, layer roles,
  centring, orientation matrices, display settings, accepted ranges and manual
  experimental geometry. Unassignment, replacement and overlay promotion happen
  before notifications, including when no pole page exists. Removing a primary
  phase promotes the surviving layer's geometry, selection and styling. Runtime
  payloads, measurement grids, projected points and reflection/intensity caches
  are excluded from the settings codec and rebuilt from referenced sources.
  `ui_qt.pole_state_binding` exposes these fields to the controllers and commits validated display values. Numeric drafts,
  transient hkl outlines, drag state, timers and widgets stay in Qt. Experimental
  and calculated plot adapters record accepted navigation and restore it on
  recreation. Circular plots retain equal aspect; a different widget shape may
  expand one axis to fit the saved view. The compact structure preview owns a
  separate `StructureViewState` in the calculated pole state; its orientation
  still follows the pole controller.
- `xrd_workbench.models.structures_state`, owned by each Structures instance,
  holds the assigned phase, structure orientation, component/site visibility and
  styling, display options and numeric camera state. Pan is normalized to canvas
  width/height so a different widget size preserves relative displacement.
  `ui_qt.structure_canvas_state` records unit-cell-gui camera interactions.
  Both structure previews restore accepted settings before applying background
  geometry results. Calculated patterns and reflection tables retain accepted
  parameters, plot style and viewport, sorting, column widths, selection by
  `(hkl, radiation, wavelength)`, and active subtab. Replacement/unassignment
  clears source-local geometry, styles, navigation, selection and reflection
  caches before notifications. General display/calculation options remain.
- `xrd_workbench.models.rsm_state`, owned by each RSM instance, holds effective
  experimental sources, accepted XY angle series and the derived field, coordinate
  mode, intensity scale, colour map, extent, overlay phase and sample orientation.
  Calculated state holds the source, accepted orientation, target, per-coordinate
  display ranges, labels and target marker. Both maps retain numeric navigation
  and the workspace retains its active subtab. RAW sources take priority over
  assigned XY scans. A changed effective source set clears map-specific geometry,
  navigation and caches; replacing/removing an overlay phase invalidates its
  geometry independently. Qt owns invalid or unfinished numeric drafts, plot
  markers, renderer objects and widget bookkeeping. Payload references, map data,
  reflection rows and request/cache identities are runtime data, not a file schema.
- `xrd_workbench.models.diffraction` and
  `xrd_workbench.services.diffraction` own powder-reflection and calculated
  profile data and calculations.
- `xrd_workbench.models.crystal` owns the parsed crystal, symmetry expansion,
  bases, d spacings, and display atoms.
- `xrd_workbench.models.phase_scan` defines oriented scan geometry, per-phase
  orientation, and reflection rows with a separate plotted angular coordinate.
  `ViewerState.phase_scan` owns the accepted mode, reference measurement, selected
  phase, maximum index, numeric angle bounds and orientations. Angle contexts
  use stable `(measurement_uid, axis_name)` keys. Reading fixed measurement
  metadata and seeding the default ±0.1-degree bounds requires no GUI.
  `xrd_workbench.services.phase_scan` enumerates signed hkl, checks systematic
  and structure-factor extinctions, and intersects their directions with a
  four-circle scan path using the existing RSM sample basis. Powder families
  are not reused because their merged labels lose signed reciprocal vectors.
  `ui_qt.phase_scan_controls` adapts this model to controls and owns unfinished or
  invalid input drafts. Invalid committed drafts block the corresponding live
  calculation without replacing accepted model values. Recreated controls use
  accepted state. Viewer runs calculations in its worker pool; requests include the
  geometry, orientation, radiation, limits, and payload identity. Superseded
  requests are cancelled and their results are ignored on the GUI thread.
  Fixed-angle windows are intersected using exact four-circle solutions
  parameterised by phi. Analytic boundary roots divide the solution curve
  into segments; feasible segments and boundary points are checked before
  selecting one representative position near the nominal settings. A phi
  scan caches a full turn at zero offset; offset changes shift and crop its
  periodic copies on the GUI thread without recalculating structure factors.
  Viewer cursor updates use separate labels beside the status counters and
  the coordinate mapping of each rendering adapter, with no plot redraw.
- `xrd_workbench.services.structure_scene` constructs cached bonds and
  coordination polyhedra without drawing them.
- `xrd_workbench.ui_qt.structure_preparation` observes project imports and
  prepares geometry and immutable renderer scenes in a Python worker pool.
  A GUI-thread timer collects results; widgets and OpenGL are never accessed
  by the worker. Structures and pole previews share the per-payload cache.
  Removed/replaced payloads invalidate cached or pending results. Closing the
  main window stops result polling and cancels queued work without waiting.
- `xrd_workbench.models.pole_figure` and
  `xrd_workbench.services.pole_figure` own pole data, projections, orientation
  matrices, rotations, marker scaling, and label placement.
  The service also converts reflection intervals between d and 2theta using
  the same wavelength as calculated poles. The Qt controller owns a separate
  hkl locator and a restartable two-second timer. Its geometric poles are
  projected independently of the filtered reflection list in PyQtGraph.
  Redraws follow the current phase orientation. Locating a pole does not modify
  the persistent selection, centring or range. Removing its phase clears the
  transient locator.
- `services.orientation` computes signed view normals from the reciprocal
  basis, signed rotations, the twist of a 3D gesture, and projected zone traces.
  `ui_qt.pole_tools` owns the temporary axis and two-pole selection.
  `ui_qt.pyqtgraph_pole` keeps the grid, scatter items and trace across frames.
  `ui_qt.orientation_label` formats the current view for both pages.
- `xrd_workbench.services.experimental_pole` prepares pole grids from the
  shared RAW model or numbered XY exports without interpolation.
- `xrd_workbench.services.rsm` constructs measured RSM grids from shared
  RAW/scan models, preserves incomplete ranges, and computes reciprocal-lattice
  point coordinates from the shared crystal model without a second CIF parser.
  It also calculates bounds of measured or declared cells and selects only
  reflections that intersect an acquired cell; the UI owns plot markers.
- `xrd_workbench.models.substrate_compare` and
  `xrd_workbench.services.substrate_compare` own comparison groups and plot
  preparation. Comparison remains outside workflow/tab persistence and retains
  its existing JSON display-bound preset files.
- `xrd_workbench.localization` owns stable translation keys and catalogues for
  English, French, and Russian.
- `xrd_workbench.ui_qt` owns the main window, Viewer, Structures, pole figures,
  measured and calculated RSM pages,
  comparison, reference-peak editor, application themes, and Qt controls.
- `ui_qt.viewer_page.ViewerPage` combines mixins from the `ui_qt.viewer`
  package: `ui_build`, `documents`, `processing`, `peaks`, `analysis`,
  `background`, `phases` and `plotting`, plus `dialogs`, `workers` and
  `common`. The mixins share the page's attributes; `viewer_page` keeps the
  constructor, Qt event overrides and the historical import names.
  `CollapsibleSection` lives in `ui_qt.collapsible`.
- `xrd_workbench.indexing` contains the GUI-independent Visser and
  Boultif–Louër numerical methods, shared scientific models, service validation,
  bibliography, and Niggli reduction. Its public residual convention is
  observed minus calculated. `dichotomy` is the exhaustive interval search in
  reciprocal-metric space (no I/O, no refinement); `indexing_boultif_louer`
  prepares lines, runs the system/shell strategy, refines, reviews and ranks;
  `lattice` holds calculated lines with cell-derived index ranges, one-to-one
  matching, M(N)/F(N) and reduced-cell comparison shared by both methods;
  `zero_shift` is the reflection-pair estimate. Progress is reported to the
  service through a plain callback receiving dictionaries. Boultif–Louër
  records a status per system and zero hypothesis (`completed`,
  `stopped_after_solution`, `domain_limit`) with the volume covered; the
  service derives `search_status` and `exhaustive_search` from them (Visser:
  `zone_search`, never exhaustive).
- `services.phase_assignment` matches measured primary peaks, expressed in
  °2θ of the Kα1 line, with Kα1 reflections of the displayed phases. It is
  GUI-independent: one-to-one nearest matching per reflection, per-peak
  tolerance, statuses, common-shift and Kα2 hints. `ui_qt.phase_assignment_dialog`
  calculates the reflections in a Python worker with GUI timer polling and
  emits only the checked proposals; `ViewerAnalysisMixin` re-checks a
  signature of peaks, corrections, displayed phases and the line before
  writing them to the existing `hkl_assignments`. Nothing new is persisted.
- `models.structure_factors` is the single implementation of systematic
  absences (from symmetry operations) and |F|² (Waasmaier–Kirfel f₀,
  occupancy, isotropic B or full fractional covariance), vectorised over hkl with scalar wrappers.
  `models.displacement` converts CIF components, projects onto the site
  symmetry and constructs independent tensor coordinates. `services.powder_model`
  keeps the original site, equivalent images, displacement maps and rotations
  distinct. `ui_qt.powder_rules` builds ordered links and weighted restraints
  for `services.whole_pattern`. `io.refined_cif` verifies a temporary structural
  model before opening the destination in exclusive-create mode.
  `services.diffraction` uses the array forms; `CrystalStructure.
  is_systematically_absent` and the phase-scan |F|² use the scalar ones, so
  pole figures, RSM and phase scans share it without being batched.
  An optional element → (f′, f″) mapping makes each atom scatter with
  f₀ + f′ + i f″. `dispersion_for(λ)` returns it only for the preset lines
  tabulated in `models.anomalous_dispersion` (generated by
  `tools/generate_anomalous_dispersion.py` from xraylib 4.3.0 EPDL97 files);
  near absorption edges arbitrary wavelengths cannot be interpolated reliably
  from a coarse grid, so a custom line keeps f₀. `_raw_reflection_rows`
  computes |F|² once per tabulated line. `calculate_reflections`,
  `integrated_intensities` and `calculated_intensity_by_spacing` take
  `anomalous=True`; the display switch is `ui_qt.anomalous_scattering.
  AnomalousScatteringSetting`, one QSettings value owned by `MainWindow` and
  shared by Viewer, Structures and Poles (it is part of their cache keys).
- `services.quantitative` computes the cell mass from the atoms already
  expanded by `models.crystal` (occupancies counted, Z not applied again)
  and Hill–Howard fractions W = S·m·V / Σ S·m·V from given scales. It
  returns problem codes with context and leaves wording to the interface.
  Masses come from `models.atomic_masses`, generated by
  `tools/generate_atomic_masses.py` from the CIAAW 2024 abridged table and
  AME2026; an element without a standard weight needs an explicit nuclide
  or mass, never a silent choice.
- `services.diffraction.integrated_intensities` shares `_raw_reflection_rows`
  with `calculate_reflections`, which only normalises and thresholds them.
  `services.quantitative.estimate_scales` reads SessionPeak fields
  (`source_area`, `errors["area"]`, `hkl_assignments`, `kind`) and matches
  each assigned hkl to the calculated family of the same d; it never splits
  an overlap. `tests/qpa_pipeline.py` drives seeding, Do Fit and the
  estimate for the synthetic test and the optional IUCr check
  (`XRD_QARR_DIR`).
- `services.powder_model` builds constrained phase and instrument parameters,
  symmetry-preserving site displacements, line families and profiles.
  `services.powder_broadening` supplies normalized FCJ quadrature and the
  symmetry-invariant Stephens basis. An enabled basis becomes part of the
  line grouping key, so coincident families can have different widths.
  `services.whole_pattern` enforces instrument locks on variables and link
  targets, checks exact width dependencies and builds mode-specific plans.
  It fits arrays in memory, separates amplitudes and
  background from nonlinear variables, and calculates uncertainties using
  the full Jacobian. `automatic_plan` groups selected variables by purpose.
  `automatic_refine` reuses `refine` at each step and records acceptance,
  rank, bounds and objective. The worker forwards progress and cancellation
  at both levels. `io.xrdml` stores optional `powder_optics` per measurement.
  Only an explicit user action can transfer those values to the slit field.
  `services.powder_diagnostics` computes segmented residual statistics
  and runs optional diagnostic fits. Only the editor's worker requests
  extra fits. The solver never calls the stability check recursively.
  `ui_qt.powder_diagnostics` translates the diagnostic fields for display.
  `services.powder_corrections` provides the slit geometry,
  the point-group projection and the optional particle contrast correction.
  `models.rietveld_state` owns an ordered selection and a serializable draft.
  `ui_qt.rietveld_page` embeds the editor from `ui_qt.powder_dialog`, which
  owns the worker and never edits input models. Retiring an editor requests
  cancellation and discards late callbacks. `io.powder_result` creates result
  records for the tab and can still read older Viewer records. See [the numerical model](POWDER_REFINEMENT.md#numerical-model).
  For multiple measurements, `ui_qt.powder_series` creates a single editor on
  demand and coordinates one cancellable worker. `services.powder_series`
  maps per-pattern variable names to the ordered phase list and uses the
  compiled forward model from `services.whole_pattern`. The group record in
  `io.powder_series` refers to ordinary profile results by ID.
  Offline dataset readers in `tools/validate_*.py` stay outside the application.
- `services.cell_refinement` refines a cell from (hkl, °2θ, σ) observations
  with `scipy.optimize.least_squares`, constrained by
  `space_groups.cell_parameter_rules` (setting recognised from the phase's
  symmetry operations, metric rules for P1 or unknown settings). A numerical
  Jacobian rank test keeps only the parameters, and the zero shift, that the
  reflections determine. It also rewrites the `_cell_*` values of CIF text.
  `ui_qt.cell_refinement_dialog` is opened from the phase assignment window;
  `ViewerAnalysisMixin` re-checks the same signature before creating the Cell
  Phase and moving hkl assignments, and imports a saved CIF through the main
  window's `import_paths` callback.
- Indexing is available by default: the peak table always offers
  **Index cell…**; the former `debug/indexation_enabled` QSettings key is no
  longer read. `ui_qt.indexing_dialog` snapshots primary session peaks through the
  Viewer adapter and uses a Python worker plus GUI timer polling. Workers
  receive no Qt objects; cancellation checks occur in numerical loops.
  Viewer invalidates changed sources and transfers accepted assignments by
  stable peak ID after the existing Cell Phase editor confirms the phase.
  Its input page groups settings and peaks in a vertical splitter;
  a separate results page splits the candidate and reflection tables. Numeric
  fields keep their natural width, and notes stay on the input page.
  `pyqtgraph_pole` is the calculated-pole surface;
  `pyqtgraph_experimental` draws the original measured polar cells;
  `pyqtgraph_viewer` renders the main one-dimensional Viewer. The shared
  `pyqtgraph_interaction` module defines right-button panning for all three
  surfaces. Calculations, Viewer state, phase reflections, and RAW/XY grid
  preparation remain in `models` and `services`.

## Unit-cell display boundary

`xrd_workbench.ui_qt.unit_cell_adapter` converts the scene calculated by
`services.structure_scene` into a `unit_cell_gui.Scene`. The external package
receives:

- ready Cartesian atom positions and occupancy components;
- ready bonds and polygonal polyhedron faces;
- basis vectors, labels, style overrides, and display options;
- the current 3×3 orientation matrix.

It does not receive a CIF path, a parser, a symmetry engine, diffraction state,
or a project store. Orientation changes emitted by the widget are sent back to
the calculated pole-figure controller, which provides bidirectional synchronized
rotation.

## Entry points and versioning

`run_xrd_combine.py` and `python -m xrd_workbench` both call the lazy
`xrd_workbench.ui_qt` entry point. There is one application version in
`xrd_workbench.version.APP_VERSION` and one dependency file,
`requirements.txt`.


## 3.0.2 workspace interactions

`models.scan_admission` validates workspace assignments from the shared scan
geometry reader. `ProjectStore.can_assign` and `assignment_error` are used by
the project tree and file import; direct assignments enforce the same policy.
Full RAW parents retain ownership of their maps when child scans are imported.

`ExperimentalPoleState.source_uids` retains the ordered measured scan identities;
`source_documents`, projected paths and intensities are runtime attachments.
The session codec omits these caches and rebuilds measured paths from verified
sources. A calculated pole source may own both independently oriented layers.

`services.workspace_reset.default_workspace` creates a fresh active workspace
model and reattaches the assigned documents. `SessionActions.reset_tab` installs
its page, disconnects analysis notifications and cancels old page timers and
calculations. A hidden Viewer with a running QThreadPool is retired after that
pool completes, avoiding a blocking pool destructor in the reset command.
Accepted project analysis and source objects are not modified by a reset.

## Tab identity and persistence

`MainWindow.pages` and tab-bar data use stable instance IDs. The model registry
records tab order and the active ID. Context menus capture the clicked header's
ID before an action runs; imports capture their destination instance. Navigation
targets the current or most recently used instance of the requested type.

`WorkspaceContext.replace_scan` creates a local source-document overlay and
refreshes the instance's working scan. The shared project document is unchanged.
Unassignment clears the overlay and local analysis. Explicit project-source
changes invalidate dependent state across all instances. Default workspace
recreation reattaches the overlays, retaining accepted corrections and analysis.
Page-owned workers, listeners and auxiliary windows are retired per instance.

[Session schema 8](SESSION_FORMAT.md) contains source records once and an ordered `tabs` list. Each
record contains its ID/type, assignments, accepted state, radiation, Viewer item
settings, analysis and additional working-scan correction steps. Runtime caches
and callbacks remain excluded. Local correction histories must extend the shared
source recipe; only the suffix is replayed over the restored common source.
Acceptance of a changed source drops local replacements and stale analysis.

The existing explicit typed codec and ownership validator validate each instance.
Sources are verified and reconstructed before accepted states are attached. Schema
1 uses the retained legacy loader and copies its shared radiation into separate
instance models. Single-tab loading stages a full store copy, remaps only source
identities, and replaces one destination instance while preserving its ID/order.
The incoming tab's radiation belongs only to that destination.

`ui_qt.hkl_editor` supplies the shared labelled Miller-index controls.
Measured pole and rocking services transform only acquired samples using the
existing four-circle and RSM geometry. Grid readers and powder/structure
calculations keep their existing algorithms.

## Tab closure and rendering policy

`ProjectStore.close_instance` preserves at least one instance of each type and
chooses the next active identity by tab order. The shell removes and retires the
clicked page, clears its navigation target and keeps all project documents.
Queued imports with a removed target are discarded. Runtime result fingerprints
cover accepted peaks/backgrounds, local correction recipes and unapplied Viewer
transforms. Successful project saves/loads checkpoint all instances; single-tab
saves/loads checkpoint that instance only. These fingerprints are never written
to session files.

`DebugFeatures` persists the two WBOIT flags in application QSettings. All
`StatefulCrystalCanvas` widgets bind to the same controller. The canvas injects
the policy on every `set_display_options`, including full DisplayOptions
replacement. This also covers new/restored widgets without work on every paint
frame. The host subclass suppresses the library's local quality menu; unit-cell-gui
itself is unchanged. The library retains its colour-only and Always-priority
rendering rules.
