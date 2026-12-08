<p align="center">
  <img src="xrd_workbench/resources/xrd_combine.png" width="220" alt="XRD Combine">
</p>

<h1 align="center">XRD Combine</h1>

Current version: **3.0.4**.

XRD Combine is a desktop application for viewing, comparing, correcting, and
interpreting X-ray diffraction data. It brings measured scans, crystal
structures, calculated diffraction patterns, reflection tables, and pole
figures together in one project-oriented interface.

The application is intended for day-to-day work with individual measurements,
sample series, reference phases, and crystallographic models. Original input
files remain unchanged unless an exported result is explicitly saved.

## Opening files

Drag one or several measurement or CIF files into the main window, including its
plots and dataset tables. A hint appears for a supported batch. Files are added
to **Project data** and compatible objects are assigned to the active page.
Accepted source extensions are `.xrdml`, `.xml`, `.raw`, `.xy`, `.txt`, `.dat`,
`.csv` and `.cif`, including uppercase variants. Directories, remote links and
batches containing unsupported items are rejected. Saved `.xrdproject` and
`.xrdtab` files use the File-menu commands described below.

In Windows Explorer, choose **Open with… > XRD Combine.exe**. Opening source
files again uses the existing window, including when it is minimized. Starting
another copy without files brings the running window forward. Requests arriving
during startup are queued; a modal dialog delays import until it is closed.
Paths with spaces and Unicode, multiple files and parallel launches are supported.
The queued request retains the workspace active when the running window receives
it. Incompatible objects stay in Project data for assignment to another page.
No file association is installed automatically.

Text measurements accept whitespace, tab, comma and semicolon separators.
Decimal commas work in whitespace/tab/semicolon columns and quoted CSV fields.
Headers, malformed rows and nonfinite points are skipped.

Opening an already loaded source reuses its working data, accepted analysis
and original checksum. It does not reload a changed file automatically. When
loading a saved project or tab, a changed source requires an explicit choice;
accepting the changed file resets results tied to its previous contents.
Deleting a parent measurement or RAW map keeps its child curves as independent
project documents, including their corrections and analysis.

Multiple CIF `data_` blocks are currently unsupported and rejected explicitly
to prevent mixing cells and atoms from different structures.
Cell lengths must be positive and finite, angles must lie strictly between
0 and 180 degrees, and the cell metric must be nondegenerate.
Quoted or multiline CIF values retain their literal meaning, including text
that resembles a CIF command. Independent coincident atom components retain
their individual occupancies and isotropic displacement parameters. Symmetry
operations must preserve the lattice and agree with the cell metric.
An explicit operation list takes precedence. Without one, XRD Combine uses a
Hall or Hermann–Mauguin symbol or an International Tables number and any
stated setting, provided they identify a single set of operations compatible
with the cell. Ambiguous or conflicting declarations are reported. When
there is no symmetry declaration, the legacy P1 fallback still applies.

If a source changes during import, the import is rejected before new objects
are added to the project. Retry after the source finishes updating. XRDML files
with unreadable ranges retain their valid ranges and report the skipped range
numbers. Corrected XY and XRDML exports replace an existing file only after the
new output has been written successfully.

## Main workspace

Files are opened in the **Project data** panel and can then be assigned to the
appropriate tab instance with their checkboxes. There are four workspace types:
Viewer, Structures, Pole figures and RSM. The panel width and all three table-column widths can be adjusted
with the mouse and are preserved between sessions. Multiple measurements read
from one source file are collected under an expandable source-file node.

Right-click a tab heading and choose **Open new** for an empty tab of the same
type, or **Duplicate** for an independent copy of its accepted data, analysis,
settings, orientation, navigation and active subtab. The menu targets the
heading clicked, including an inactive tab. Numbered headings distinguish
instances; drag headings to change their order.

**Close** removes the clicked instance and keeps its sources in Project data.
Unsaved processing or analysis requires confirmation; cancelling keeps the tab
open. At least one tab of each type remains available. Closing an active tab
selects its neighbour on the right, or on the left when it was the last tab.

Each instance has its own radiation profile and source assignments. Project data
shows assignments for the active instance. Viewer processing in **Replace** mode
changes only that instance's working measurement and clears its dependent
analysis. Other Viewers and the project source retain their data. **Add** creates
a separate project document assigned to the current Viewer. Hiding a curve keeps
its analysis; unassigning it clears its local analysis and working replacement.

### Viewer

Resize the **Loaded datasets** columns by dragging their header boundaries.
All four widths are included in saved project and Viewer-tab files.

The Viewer is used to inspect and compare measured scans and calculated phase
patterns. A single loaded measurement is selected automatically; adding
another measurement preserves the current selection.

Choose **Plot settings → Plot theme → Colours** to make the background,
joint fit, and shaded peaks easier to distinguish. The choice is saved with the
Viewer. With several measurements visible, their individual colors are retained.
The PyQtGraph **Save figure** button exports the visible plot in PNG, SVG, or PDF.

- display several measurements and phases on the same plot;
- select the coordinate and intensity axes contained in a measurement;
- overlay compatible phases on a measured angular scan or display them
  separately;
- show a calculated phase as reflection sticks or as a broadened profile;
- use linear, logarithmic, square-root, or squared intensity scaling;
- change curve visibility, color, order, and vertical arrangement;
- apply manual coordinate and intensity corrections;
- align data using selected peaks or stored reference reflections;
- use **Search peaks in selection** to find up to six distinguishable Voigt peaks,
  preview the profiles, and confirm individual components;
- use **Search whole scan…** to review peak candidates over the full measurement,
  with checked candidates marked on the plot;
- use **Draw peak** to add a component by its center, height, and full width
  at half maximum (FWHM) and the background level beneath it — also under an
  existing peak; **Redraw selected…** in the peak table redraws an existing one;
- use **Do Fit** to refine every accepted peak together with the background;
- calculate a background for each measurement and coordinate axis, review
  automatically found background steps, straighten the background across a
  region, or leave a region (e.g. a saturated substrate peak) out of the fit;
- inspect peak positions, heights, FWHM, and integrated profile areas with
  their standard errors in a separate peak table for each measurement;
- assign hkl indices using loaded CIF or Cell Phase structures, and control
  the shaded profile of each peak with its **Fill** checkbox;
- match existing peaks with expected Kα2 or Kβ positions and review the
  proposed spectral classifications;
- display **Show background + fitted peaks** to compare the summed model
  with the experiment;
- calibrate the angular axis from two or three orders of one substrate
  reflection family, with or without a known true peak position;
- switch compatible 2theta data and calculated phase positions to d-spacing
  using one selected wavelength;
- add a corrected result to the project or replace the current working object;
- send selected data to the Comparison window;
- configure axis labels, major and minor ticks, legend, line width, and grid;
- read the cursor coordinates beside the visible-object counters;
- save the current plot as a PNG image.

**Phases > Phase scan** adds oriented CIF and Cell Phase positions for φ, χ,
and ω/θ rocking scans, coupled 2θ–ω scans, and detector-only 2θ scans at fixed
ω. **Auto** follows a φ, χ, or ω measurement; 2θ retains the powder calculation
unless an oriented mode is selected explicitly.

Select **Geometry from** to fill **From … To** ranges for the fixed angles
available in the measurement. Each imported position initially receives a
±0.1° window. Missing bounds remain blank and must be entered before
reflections are drawn. Each window can be narrowed or widened independently;
equal bounds represent an exact fixed angle.
Manual values are retained when switching between measurements; **Use
measurement angles** restores the imported positions with the initial ±0.1°
windows. The scanned coordinate keeps the measurement's scan limits. Ranges
must run from lower to higher values; a φ window crossing zero can be written
as 359.9° … 360.1°.

| Phase scan | Fixed geometry |
| --- | --- |
| φ | 2θ, ω, χ |
| χ | 2θ, ω, φ |
| ω / θ | 2θ, χ, φ |
| 2θ–ω | χ, φ, ω − θ offset |
| 2θ, fixed ω | ω, χ, φ |

Set each phase's surface-normal hkl, an in-plane reference hkl defining sample
X, and φ zero offset. The linked slider and numeric field adjust the offset
for the selected phase. In φ mode this immediately shifts cached reflections
without a new calculation. The reference reciprocal vector is projected onto the
surface plane, as in RSM. The initial orientation is (001) with (100) defining
X; adjust it to the sample. The four-circle convention matches RSM at χ = φ =
0 and uses `q_sample = Rz(-φ) Rx(-χ) q_RSM`; the φ zero offset is subtracted
from the instrument φ. Check the instrument's angle conventions when comparing
positions.

These oriented modes predict reflection **positions**. Sticks have equal height;
profile FWHM is illustrative and does not predict measured intensity, mosaic
spread, or instrumental broadening. An oriented reflection is included when
an exact diffraction geometry exists within all the fixed-angle windows.
One representative position near their nominal midpoints is shown, with
periodic copies where the scan crosses a full turn. **Maximum |h|, |k|, |l|**
sets the finite reflection search range (10 by default). Calculations run in
the background and outdated results are discarded after geometry changes.
Oriented settings belong to the project for the current session. Fixed-angle
ranges are retained separately for each measurement and source axis; phase
orientations and φ offsets are retained per phase. Recreating Viewer restores
these accepted values. Unfinished or invalid text remains a local input draft.

Moving the cursor over a scan or the separate phase panel shows the coordinate
and Y value beside **Visible measurements / phases**. The readout follows that
panel's axes and units, including d-spacing and nonlinear intensity ticks,
and clears when the cursor leaves the plot. Point selection is independent.

CIF rendering is disabled while any visible measurement uses X, Y, Z, or
another unsupported coordinate. The phase remains loaded. Overlay requires
matching angular coordinates; different supported coordinates use separate
plots. Oriented scan coordinates remain in degrees; d-spacing display is
available for the powder 2θ mode.

Peak search limits candidate centers to the selected interval while fitting
their tails against neighbouring measured points. A confirmed or drawn peak is
added as a *prepared* component: its table row is grey, its outline dashed, and
the shared background is not changed. A drawn peak's height is measured from
the drawn background level, minus any accepted peaks already present there;
the level itself is kept as a soft hint for the fit.

**Do Fit** refines all peaks of the measurement axis together with a smooth
spline background, over the whole scan and starting from the original data.
Near each peak the background is not allowed to bend more sharply than about
four peak widths, so a broad feature that you have declared a peak is not
absorbed back into the background. Raw integer counts use Poisson weights;
other data use a noise law estimated from the scan, so negative points are
handled. Unaccepted reflections elsewhere lose influence automatically. The
result is accepted only when the refinement converges; otherwise the previous
results remain and a message explains why. Repeating Do Fit on unchanged data
gives the same result within a small fraction of each error.

Refinements run in the background. **Do Fit** shows estimated progress and
**Cancel** beside the status line. The estimate can move back if the fit needs
another pass to refine peak asymmetry. The controls that change this
measurement's peaks or background are locked; plotting, zooming and other
measurements remain available. The result is applied only if the peaks and
background it was based on are unchanged; fill and hkl edits are kept.

Each peak is symmetric unless the data clearly need an asymmetric (split)
profile, with different low- and high-angle widths. The **Asymmetry** column
shows the left/right width ratio; unchecking it keeps that peak symmetric. An
asymmetric peak and two unresolved neighbours can look alike, so check flagged
peaks.

**Find background** first looks for sharp steps: filter absorption edges in the
white-radiation tail of strong reflections (Ni for Cu, Fe for Co, Zr for Mo,
V for Cr, Mn for Fe), attenuator or detector range changes. Found steps are
listed with checkboxes; unchecked ones are remembered and not suggested again,
and a step can be added by its approximate position. **Background steps…**
reopens the list.

**Background change scale** is the narrowest bend the background may form away
from peaks, in source-axis units (degrees for 2θ; presets 1, 2, 3, 5, 8; new
measurements use 3°). A larger scale keeps the background away from weak peaks
that are not in the table; a smaller one suits a broad drawn peak on a steeply
changing background. Changing it refits the background.
**Straighten background in region…** bridges the background straight across an
interval whose points still refine the peaks; **Ignore region in fit…** removes
an interval altogether. See FITTING_SPEC.md for the full behaviour.

Accepted peaks, backgrounds, spectral classifications, and hkl assignments
belong to the project model for the current session. Hiding a graph with the
Viewer visibility checkbox or reopening its peak table preserves them.
Removing a measurement from Viewer clears its analysis on every axis, even
though the measurement itself remains in the project. This applies both to
the project's Viewer checkbox and to Viewer's Remove/Clear actions; assigning
the measurement again starts with no accepted peaks or background. Replacing
or deleting measurement data also clears its analysis. Deleting a phase or
editing its cell clears only hkl assignments linked to that phase. Project and Viewer-tab files preserve these accepted results. A broad peak lying on a
background that itself changes on a comparable scale (a steep low-angle rise)
cannot be separated from it by the data alone; the fit then reports a large
area error rather than a confident value.

Viewer presentation settings also belong to the project: dataset order, active
source axes, visibility, colours, correction previews, selected dataset,
intensity and horizontal scales, current plot limits, phase layout, profile
width and phase heights. Recreating the tab restores these settings in either
plot renderer, including independent measurement and phase views. Removing an
object from Viewer discards its Viewer settings; hiding its graph preserves
them. Replacing a measurement refreshes its working data and measured-angle
defaults while preserving its colour and visibility. Save a project or Viewer-tab file to restore these settings after restarting.

**Find Kα2** supports Cu and Co radiation presets; **Find Kβ** is available
for Cu. These actions classify existing table entries without adding peaks
or running a new fit. Custom radiation is not classified automatically.

**Cell indexing** opens from **Detected peaks… > Index cell…** (enabled when
the measurement has primary peaks and no fit is running). **Peaks and settings**
contains the search parameters, input peaks and method notes. **Candidates**
uses the window for the candidate and reflection tables; drag their divider
to change their relative heights. Choose Visser or
Boultif–Louër, review the primary peaks, their tolerances (optionally 3σ of the
Do Fit centre errors, at least 0.01°), the wavelength (Kα1 or the weighted Kα
mean when the radiation has Kα2) and the search limits, run the calculation in
the background with progress shown, and inspect candidate cells, M(N)/F(N) and
residuals. **Add cell to project…** opens the Cell Phase editor with a
starting group compatible with the candidate's cell and centring. You can
choose a different group in the editor. Accepting the unchanged cell brings
its hkl assignments back to the peak table. **Save report…** keeps a text record of the run, including its
search settings, coverage, candidates and the lines of the selected cell.

Boultif–Louër (implemented from Boultif & Louër 1991 and 2004) searches every
cell within the limits, optionally with an a-priori zero-shift estimate and zero
refinement. After a run it states what was covered: the planned volume range
completed, a stop after the first credible solution (the default; **Scan every
volume shell** continues), or a stop at the domain budget with the volume
reached. A search that is not complete does not exclude cells it did not reach.
Visser
(implemented from Visser 1969) combines the best zones of the pattern into
lattices and determines the Bravais type; it is not exhaustive and needs
accurate first lines. Their deviations from the papers are described in
INDEXING.md. Positions alone cannot separate cells that predict the same lines,
so review the alternatives. Indexing receives the positions and heights shown in
the peak table, including an unapplied correction preview from Processing; the
d-spacing display mode is not applied. A line above the peak table and in the
indexing window states whether a correction is applied, previewed or absent,
and changing the correction marks open indexing results as out of date. See
[INDEXING.md](INDEXING.md) for the workflow, validation and scientific limits.

### Structures

The Structures page combines crystal-structure inspection with diffraction
calculations.

**Structure view**

- display atoms, bonds, the unit-cell box, basis vectors, and polyhedra;
- control visibility, color, and opacity by element or crystallographic site;
- display mixed and partially occupied positions;
- include neighbouring atoms and bonds outside the selected unit cell;
- use color or black-and-white presentation modes;
- apply engraving and face hatching to polyhedra;
- orient the structure along direct or reciprocal lattice directions, or an
  `hkl` plane normal;
- rotate, pan, and zoom the model interactively;
- save the current 3D view as PNG or editable SVG with the buttons below it.

Structure scenes are prepared in the background as soon as a CIF is added to
the project, including files opened in Viewer. A small nonmodal **Loading
structure...** window stays visible during preparation. The Structures page
and calculated pole preview share the cached scene and any pending job.
Switching pages reuses the prepared geometry; the first display still
initializes the OpenGL buffers. The notice is localized in all three interface
languages.

**Calculated pattern**

- calculate a powder diffraction pattern from a CIF structure;
- display individual reflection sticks or a broadened profile;
- set the angular range, minimum intensity, peak width, and radiation lines;
- save the calculated plot as a PNG image.

**Reflection table**

- inspect `hkl`, d-spacing, θ and 2θ, wavelength, line weight, multiplicity,
  structure factor, and calculated intensity;
- sort the table by any displayed quantity;
- export the table to CSV.

A **Cell Phase** can also be created manually from a space group and unit-cell
parameters when an atom-free phase is sufficient for the intended operation.
Filter its space-group list by one or several crystal systems; leaving all
seven checkboxes clear shows every setting. Filtering keeps the current group
and cell values. The selected group and setting determine the editable cell
parameters: dependent lengths and angles are greyed out and filled
automatically. Monoclinic unique axes and trigonal H/R settings are respected.
Manual entry by group number, symbol or Hall setting remains available.

Structures settings belong to the project for the current session. Recreating
the page restores orientation, atom and polyhedron visibility, site colours,
opacity, engraving and hatching, atom size, and camera pan/zoom. The calculated
pattern and reflection table retain accepted calculation parameters, pattern
style, plot bounds, table sorting, column widths and the selected reflection.
The active subtab is retained as well. Changing or unassigning the structure
clears its geometry, site overrides, selected reflection and calculated caches;
general display and calculation options remain available for the next structure.

### Pole figures

The Pole figures page supports both measured and calculated pole data.
Experimental plots show the full **χ = 0–90°** circle in both renderers,
including when a grid or scan covers only a smaller tilt interval. Unmeasured
regions remain blank. Reset zoom restores the full circle.

- open experimental pole-figure data from supported RAW and text formats;
- define angular coordinates manually when they are not stored in the source;
- inspect individual points and their values;
- choose intensity scaling, solid fill and plot presentation;
- calculate crystallographic poles from a CIF structure or Cell Phase;
- combine first- and second-phase pole sets;
- configure orientations, pole labels, and marker sizes;
- locate an entered hkl with a temporary outline, including outside the
  displayed reflection range;
- set the displayed reflection range in d-spacing or 2θ;
- inspect θ and 2θ in calculated reflection details and centring choices;
- view the corresponding crystal structure beside a calculated pole figure;
- rotate the pole figure and structure synchronously in either direction.

The shared **h**, **k** and **l** controls use the same layout as Structures.
This also applies to phase orientation, RSM targets and peak hkl assignments.

**Align selected pole** is below the plot beside **Save figure**. Select a
point in either phase, then choose +X, −X, +Y or −Y. The footer shows which
phase and hkl will be aligned. With **Rotate phases together** enabled, either
selection rotates both layers together. The same CIF or Cell Phase can supply
both layers; project and tab files retain their separate orientations.

Use **Open measurements…** in the Experimental subtab to open a full RAW pole
figure or individual φ/χ scans from supported RAW, XRDML or XML files directly.
The direct command uses the same metadata validation as **Project data**.

Individual measured **φ** and **χ** scans can also be assigned in **Project data**.
A φ scan requires recorded fixed 2θ, ω/θ and χ; a χ scan requires fixed 2θ,
ω/θ and φ. A recorded zero is valid. Missing positions are not inferred.
The scans appear as measured point trajectories in either renderer, with their
original intensities and gaps. They do not fill an unmeasured pole grid.

In **Calculated > Locate hkl**, choose the phase, enter h, k and l, and press
**OK** or Enter. An orange outline marks that pole in the phase's current
orientation for two seconds. A new request restarts the timer. The locator
also works outside the displayed range, without changing the range, rotation,
centring or selected pole. It marks a reciprocal-lattice direction; an outline
does not imply a nonzero diffraction intensity.

In **Displayed reflections**, select **d, Å** or **2θ, °**. Switching modes
converts the existing interval with Bragg's law. The pole figure uses the
shortest wavelength among the selected radiation lines, consistent with its
reflection details. In 2θ mode, changing radiation preserves the entered angular
limits and recalculates which reflections fall inside them. A lower angular
bound of zero corresponds to an unbounded upper d limit.

Pole-figure settings belong to the project for the current session. Recreating
this page restores phase order, centring and rotations, joint rotation, labels,
marker styling, projection and accepted reflection ranges. Removing the primary
phase promotes the overlay with its orientation and styling intact. Unassigning
a phase discards that layer's temporary geometry; assigning it again starts with
the default orientation. Replacing a phase's cell resets its orientation and
reflection cache without changing the other layer.

Experimental pole figures retain accepted manual tilt-angle series, intensity
limits, scale, fill colour and plot navigation. Changing the assigned source
or removing it from the page clears its manual geometry, limits and zoom.
Invalid or unfinished numeric input stays in the controls and does not replace
accepted model values. The active Experimental/Calculated tab is also retained.
Project and Pole-figures-tab files preserve these accepted settings. The compact structure preview retains its own atom visibility,
colours, display settings and camera in the project model, independently of
the Structures page. Its orientation follows the calculated pole figure.

### Reciprocal-space maps (RSM)

The RSM page has separate **Experimental** and **Calculated** tabs.

**Open measurements…** in Experimental RSM accepts full RAW maps and
individual rocking curves in supported RAW, XRDML or XML files. The existing
numbered RAW detector-map and XY-series workflows remain available.

Individual **ω/θ rocking curves** can also be assigned through **Project data**
when the source contains a valid fixed 2θ. They are drawn at their acquired
positions in angular or Qx/Qz coordinates. Manual XY-series angle inputs are
hidden for this mode. CIF markers are limited to acquired positions; no grid
is synthesized between separate curves. Assigning a regular map or series
replaces rocking-curve assignments in this workspace, and vice versa; the
project documents remain available.

- Open an RSM RAW file, numbered RAW files, or a series of two-column XY files;
- select the data and a CIF through Project data, or open them from the RSM page;
- show an experimental intensity map in angular coordinates or Qx/Qz,
  in linear or logarithmic scale with selectable color maps;
- keep unfinished RAW ranges as gaps instead of filling unmeasured points;
- switch the plot between **Real** (measured area) and **Full** (all declared
  RAW ranges), without changing the saved data or interpolating gaps;
- for an XY series, treat X as 2Theta and enter two of the first, step, and
  last Omega values; the third value is filled in automatically, and the
  application does not change the underlying scan axes;
- read the first, step, and last Omega positions automatically from RAW data;
- choose a loaded CIF or open another one and add its indexed reflection
  markers to measured cells in the experimental map. Enter the surface normal
  and in-plane reference for that overlay; change the wavelength in the
  common radiation selector;
- calculate reciprocal-lattice points from the already loaded CIF and its
  symmetry, with a surface normal, an in-plane direction, and a target given
  as hkl, angular coordinates, or Qx/Qz;
- configure the scattering-plane tolerance, limits, point labels, and target
  marker, then save a PNG of the map.

Mouse wheel and mouse-drag zoom are disabled on both RSM maps. Right-button
drag still pans; display bounds come from Real/Full or the calculated map's
range fields.

RSM uses the same radiation setting as the other pages. The calculated map
shows allowed reciprocal-lattice points; it does not synthesize measured
intensities or model an instrument resolution function.

RSM settings also belong to the project for the current session. Recreating
the page restores accepted XY angles, coordinate and intensity modes, colour
map, Real/Full extent, reflection-overlay phase and orientation, calculated
target and ranges, labels, target marker, plot navigation and the active subtab.
Unfinished or invalid calculation inputs stay local to the controls and do not
replace accepted values. Adding an XY file keeps the two entered angles and
recalculates the derived value for the longer series. Replacing or removing
map sources clears their manual geometry and navigation; changing the
calculated phase clears its previous calculation and orientation.

### Comparison

Open **Send to comparison** in the Viewer's **Loaded datasets** section to
present related scans as a set.

- assemble measured curves and reference or substrate scans;
- switch between overlaid and vertically offset presentation;
- control curve colors, order, and intensity scaling;
- browse the result as a thumbnail gallery and open a detailed plot;
- copy or save the resulting figures.

Comparison keeps its existing file-based display-bound presets. Its composition
and window state are outside project and tab save/load.

## Resetting the current tab

**File > Reset tab** restores default settings for the active workspace while
retaining its assigned sources. It resets calculation options, display settings,
orientation, radiation, source selections within controls and navigation. The active
Experimental/Calculated subtab remains selected. Other workspaces keep their
settings.

Project documents, accepted peaks, backgrounds, spectral classifications and
hkl assignments are retained. Corrections already applied to a working source
are retained as well; temporary Viewer display transforms return to defaults.
A Viewer reset cancels pending phase calculations without waiting for a worker
on the interface thread.

## Saving projects and tabs

Use **File > Save project** (`Ctrl+S`) or **Save project as…** (`Ctrl+Shift+S`)
for a complete `.xrdproject` file. **Open project…** (`Ctrl+O`) replaces the
current project with the saved documents, workspace assignments and accepted
settings, all tab instances, their order and the active tab.
**Save current tab…** creates an `.xrdtab` for the current instance of Viewer,
Structures, Pole figures or RSM. **Load tab…** replaces the active instance when
its type matches the file. Otherwise it targets the most recently active
instance of that type, or the initial instance. Its previous assignments
are replaced, while the other instances and their analysis remain in the project.
Existing project objects are reused when their source and correction recipe match;
a different saved version is imported separately.

Files contain source paths and checksums, workspace settings, accepted peaks
with their errors, the background model and its steps and regions, spectral
relationships and hkl assignments. 3.0.4 writes session schema 4 and reads
schemas 1–4, including files from 3.0.2 and 3.0.3. For schemas 1 and 2, the saved background
is shown unchanged until Do Fit or Find background recalculates it. Original scan
and CIF contents are **not embedded**. Manually defined Cell Phases are stored
as cell parameters and a space-group setting. Applied corrections are recorded
as ordered operations, including the axis used at each step. Shared source
recipes are restored once; local Viewer replacements replay their additional
operations once. A new corrected curve remains linked to its
parent measurement. PyQtGraph plot formatting also restores line width, custom axis labels, grids,
legend and tick visibility in Viewer and calculated patterns, and the plot theme
in Viewer. Numeric source
arrays, calculated caches, widgets, unfinished input, active dialogs, pending
calculations and direct Matplotlib toolbar edits are not serialized. The previous
in-memory undo/replacement snapshots are not restored.

Keep the session file and its input files together when moving work to another
computer. Relative paths are tried first; the original absolute path is also
stored. If a file cannot be found, use **Locate file…**, skip that source or
cancel loading. If its contents changed, choose the original file or explicitly
use the changed data. Using changed data retains applicable settings and replays
project-source corrections, but discards local working replacements and clears dependent accepted analysis, hkl assignments,
source-specific orientation and navigation. Skipping an unavailable source also
omits its derived curves and unavailable relationships. Cancelling or failing
source/format validation leaves the current project open.

A complete project also restores each instance's radiation, active workspace, language, theme,
plot renderer, atom palette/custom colours, window size and project-panel layout.
Loading a tab keeps the current application appearance and changes radiation
only in the destination instance. Version-1 project and tab files from 3.0.2
remain readable. Their shared radiation is copied into separate settings for
each initial workspace. New saves use version 2; older applications require
their original version-1 files. Comparison remains outside these files and uses its existing bound
presets. Save/load does not reopen its window or alter its composition.

The files use versioned JSON and can be inspected in a text editor. Writes
replace a previous save only after successful serialization. The reader rejects
unsupported schema versions, invalid settings, duplicate identities and malformed
relationships. The maximum session-file size is 64 MiB. There is no automatic
project reopening or autosave; use the File commands explicitly.

## Supported files

| Format | Typical use |
| --- | --- |
| XRDML / XML | Measured scans with instrument axes and metadata |
| Bruker RAW v3 / v4 | Measured scans, supported pole figures, and reciprocal-space maps |
| XY / TXT / DAT / CSV | Two-column diffraction data and supported pole data |
| CIF | Crystal structures, calculated patterns, reflections, and poles |
| XRDPROJECT / XRDTAB | Saved project or individual workspace; original input files remain separate |

The exact information available after import depends on the contents of the
source file. For example, an XRDML file may provide several coordinate or
intensity axes, while a simple two-column file normally contains only one of
each.

Bruker RAW v3 and v4 files are read by one shared parser for Viewer, reciprocal
space maps, and experimental pole figures. Each range retains a `ScanPath`
describing every known moving drive, including coupled motion, while the file
retains a `MeasurementGeometry` describing its inner and outer scan axes. For
RAW1.01 (v3), confirmed primary-axis codes cover locked coupled and detector
scans, Theta, Chi, Phi, X-Drive, and Z-Drive. The imported scan uses the recorded
starting coordinate and step. Fixed motor positions remain in the metadata
rather than appearing as selectable per-point axes; confirmed coordinates
that vary during a range remain selectable. Original channels, file and range
metadata, acquisition timing, generator settings, and measurement status are
retained. Technical codes 9999 and 129 remain indexed by point until their
physical coordinates are established; unknown codes are retained without
guessing an axis.

To export decoded RAW metadata and complete source headers without intensity
arrays, run:

```bash
python -m xrd_workbench.bruker_raw measurement.raw --json report.json
```

## Installation

Python 3.12 or newer is required by the numerical dependencies. Using a dedicated
virtual environment is strongly advised. The dependency baseline is NumPy 2.5.4,
SciPy 1.18.1 and unit-cell-gui 0.3.0.

```bash
python -m pip install -r requirements.txt
```

Start the application with:

```bash
python run_xrd_combine.py
```

The package entry point is also available:

```bash
python -m xrd_workbench
```

Files may be supplied on the command line:

```bash
python run_xrd_combine.py measurement.xrdml structure.cif
```

To print the installed application version without opening a window:

```bash
python run_xrd_combine.py --version
```

## Quick start

1. Open one or more measurement, text, RAW, or CIF files from the Project data
   panel.
2. Select **Viewer**, **Structures**, **Pole figures**, or **RSM**.
3. Enable the required objects with their checkboxes.
4. Expand the controls on the left to choose axes, display modes, limits, and
   calculation parameters.
5. Save plots, reflection tables, or corrected data explicitly when needed.

## Mouse controls

For two-dimensional plots:

- left button: select a point or pole where selection is available;
- left-button drag: select an interval or draw a peak when the corresponding
  peak or background tool is active;
- right-button drag: pan the plot;
- rectangle-zoom tool: enlarge a selected region;
- Home button: restore the full view.

For the three-dimensional structure view:

- left-button drag: rotate the structure;
- right-button drag: pan the structure;
- mouse wheel: zoom.

## Interface settings

XRD Combine includes Russian, English, and French interface languages, along
with system, light, and dark application themes. Radiation settings and stored
reference peaks can be configured from the application menus.

The reference-peak editor saves `pivo.json` in the per-user data directory
chosen by Qt (`%LOCALAPPDATA%\XRD Combine` on Windows), so saving does not
require write access to the installation. Until the first save, it reads the
existing list beside the EXE, or the bundled list. Saving preserves those
entries and your edits in the user copy; subsequent launches use that copy.
An intentionally empty user list remains empty. The legacy file is not modified.
Add a new peak to the table or clear the input fields before saving.

Compiled Windows builds also provide experimental per-user file associations
under **About > Debug**. XRDML, RAW, XY, and CIF associations can be registered
or removed without administrator rights. The application does not claim the
generic XML, TXT, DAT, or CSV extensions.

**Computation timings** in **About > Debug** records the wall time of peak
search, background step detection, background refinement, Do Fit, and indexing.
Enable recording and click **OK**, run the operation, then return to Debug
to view or copy the report. Do Fit shows the result status, input sizes and
time spent in the nonlinear solver, analytic Voigt derivatives, Jacobian calculations,
and other major stages. Indexing reports the method, its search status,
numbers of selected lines and candidates, and stage timings. For Visser,
these include zone search, combination and lattice testing. For
Boultif–Louër, they include time by crystal system (summed over zero
hypotheses), domain subdivision and candidate testing. Nested times overlap. Recording is off initially
and the 100 most recent entries are kept in memory for the current launch.
Time spent waiting for confirmation dialogs is excluded.

**3D transparency** in Debug controls Weighted Blended OIT for every structure
view and pole-figure structure preview. Shift + right-click on the 3D canvas
opens the same controls directly. Both options are off by default and changes
take effect on confirmation. If both are enabled, **Always** takes priority.
Saved preferences apply in colour mode independently of project files and are
retained between launches, display changes, scene rebuilds and tab restoration.

Closing the main application window, including through the File menu, asks
for confirmation. **Cancel** leaves the application open.

## Packaging the application icon

For PyInstaller, use the ICO as the executable icon and include both runtime
images:

```text
--icon "xrd_workbench\resources\xrd_combine.ico" --add-data "xrd_workbench\resources\xrd_combine.ico:." --add-data "xrd_workbench\resources\xrd_combine.png:."
```

**PyInstaller build with the startup window**

Build from the project directory using the supplied `XRD_Combine.spec`:

```powershell
py -m pip install -r requirements.txt
py -m pip install pyinstaller
py -m PyInstaller --clean --noconfirm XRD_Combine.spec
```

The build uses **onedir** with no console window and keeps dependencies beside
`dist\XRD Combine\XRD Combine.exe`. Distribute the complete
`dist\XRD Combine` folder. The spec includes the application images, reference
database, runtime resources, required packages, and license notices.

Source and packaged launches use the same startup window, with the version and
a small signature drawn over `xrd_workbench/resources/startup_splash.png` at the display's
pixel density. It opens only for the first instance, before loading the main
interface, and closes after the first paint of the main window. The window uses
Win32 on Windows, X11 or Wayland on Linux, and AppKit on macOS, with no separate
executable. If the startup window is unavailable, the application proceeds as
usual. Use `--no-splash` to skip it explicitly.

For Nuitka, use:

```text
--windows-icon-from-ico=xrd_workbench/resources/xrd_combine.ico --include-data-file=xrd_workbench/resources/xrd_combine.ico=xrd_combine.ico --include-data-file=xrd_workbench/resources/xrd_combine.png=xrd_combine.png
```

## Tests

Run the automated test suite from the project directory:

```bash
python -m pip install pytest
python -m pytest -q
```

See `VALIDATION.md` for the validation record supplied with this release.

## Documentation

- [CHANGELOG.md](CHANGELOG.md) — consolidated release history;
- [RELEASE_NOTES_3.0.4.md](RELEASE_NOTES_3.0.4.md) — what is new in 3.0.4 compared with 3.0.3;
- [RELEASE_NOTES_3.0.3.md](RELEASE_NOTES_3.0.3.md) — what is new in 3.0.3 compared with 3.0.2;
- [INDEXING.md](INDEXING.md) — indexing workflow, algorithm, search status, deviations and limits;
- [FITTING_SPEC.md](FITTING_SPEC.md) — specification of the peak and background refinement;
- `VALIDATION.md` — automated and manual validation record;
- `ARCHITECTURE.md` — internal module boundaries and design notes;
- `THIRD_PARTY_NOTICES.txt` — notices for bundled third-party components.

## License

XRD Combine is distributed under the MIT License. See `LICENSE` for the full
license text.

Copyright (c) 2026 Mikhail Mirushchenko.

## How to cite

If you use `XRD Combine` in academic work, cite the version used. Citation
metadata for this version is available in [`CITATION.cff`](CITATION.cff).

Earlier archive: [Zenodo record](https://doi.org/10.5281/zenodo.22809711).
