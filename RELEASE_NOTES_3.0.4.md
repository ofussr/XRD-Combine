# XRD Combine 3.0.4

Changes since **XRD Combine 3.0.3**.

## Peaks and background

- **Search whole scan…** works independently of the visible range. Check
  candidates in the review table and see their markers update on the plot.
  The selected row is highlighted if checked. Confirm to add the checked peaks
  as prepared components without changing the accepted background.
- **Search peaks in selection** continues to search a drawn interval. Peak
  search can use a temporary Sonneveld–Visser background averaged over shifted
  grids. If a confirmed background step crosses the selection, search estimates
  the initial background on each side of the step.
- **Do Fit** uses analytic Voigt derivatives. A progress indicator reports
  the current stage; its estimate can move back when another pass is needed
  to refine asymmetry. The tip changes colour if convergence slows. A failed
  or cancelled fit keeps the accepted result.
- Enable **Computation timings** under **About > Debug** to inspect peak
  search, background step detection, background refinement, fitting, and
  the main stages of Boultif–Louër and Visser indexing.

## Plots and workflow

- The **Colours** theme distinguishes the background, the sum of the fitted
  peaks and background, and each shaded peak contribution. Multiple measured
  curves retain their individual colours. Viewer saves the theme with the tab.
- Save PyQtGraph plots as PNG, SVG or PDF. Exports follow the visible range
  and keep labels, legends and colour scales. PNG is rendered at twice the
  logical on-screen size; SVG and PDF preserve vector geometry.
- The rectangle zoom tool shows a magnifier cursor. Logarithmic plots draw
  non-positive intensities towards the lower edge without altering the data.
- **Send to comparison** is now in **Loaded datasets**. The project object
  count and save/open messages appear in **Project data**, giving the plot
  more vertical room.
- Right-click a calculated reflection to prefill the reference-peak editor
  with its position. The entry can be reviewed and saved there.

## Structure drawings

- Use **Save PNG…** or **Save SVG…** beneath the 3D structure view. PNG
  captures the displayed frame. Editable SVG follows the camera, styles and
  visibility in colour and engraving modes.
- The view uses unit-cell-gui 0.3.2, including improved hatch continuity and
  depth clipping at oblique viewing angles.

## Startup and compatibility

- Source and packaged launches share the native startup splash, which draws
  the running version at the display's pixel density. The startup splash
  is optional; use `--no-splash` to skip it.
- The GitHub Actions workflow builds six desktop packages from a selected
  source revision: Windows, Linux and macOS on x64 and ARM64.
- The release reads projects and tab files from 3.0.3, retaining
  the existing session schema.
