# Specification: joint refinement of background and peaks

This document specifies the expected behaviour in 3.0.3. The tests in
`tests/test_joint_fit.py`, `tests/test_analysis.py` and
`tests/test_fit_sessions.py` check exactly this, not implementation details.

## 1. Purpose

The user decides what counts as a peak. A broad feature that the initial
estimate assigned to the background becomes a peak once the user has drawn it.
The algorithm must respect that decision: after Do Fit the background must not
absorb the drawn component back.

Position, height, FWHM and area of each component, and their uncertainties,
are the quantities that matter.

## 2. Data

- Typical input is diffractometer counts, including scaled or normalised
  counts. Negative points are allowed (subtracted detector background,
  processing at export).
- Noise model: point variance `σ² = a + k·max(μ, 0)`, where `μ` is the model
  intensity. For plain counts `a ≈ 0, k ≈ 1` (Poisson); for normalised counts
  `k` is the scale; for data after subtraction `a > 0`. If all points are
  non-negative integers they are raw counts and the Poisson variance is used.
  Otherwise `a` and `k` are estimated from the data themselves.
- The uncertainty estimate uses robust weights: strong unaccepted reflections
  elsewhere in the scan do not inflate the uncertainties of the accepted ones.
  The weights are computed from the model, not from the measured values, so
  negative points do not break the calculation.

## 3. Model

```
μ(x) = background(x) + Σ_i Voigt_i(x)
```

- **Background** — a sum of terms: a cubic B-spline with uniform knots every
  `spacing` and steps (4.7). The flexibility of the spline is limited by a
  penalty on second differences of its coefficients; steps are not penalised.
- **Background change scale** — a user setting: the narrowest bend the
  background can form away from peaks is 4·`spacing` (in units of the source
  axis, degrees for 2θ). Default 3°. There is no automatic choice: information
  criteria (AIC/BIC) on real scans choose the most flexible background because
  it "explains" weak unaccepted peaks, and with such peaks masked they choose a
  stiff background where a broad drawn peak sits on a steep background. A
  stiff background (3–5°) does not reach towards unaccepted peaks; a soft one
  (1–2°) is needed for a broad peak on a steeply changing background — at
  3–5° the area of such a peak is underestimated by 25–30 %, and its
  uncertainty does not cover that.
- **Air scattering** (`A/2θ`) is not part of the model. Together with a
  flexible spline it is not determined by the data: without constraints the
  term grew above the measured intensity on AM092 (327 at 10° with a
  background of 121) while the spline went negative; with the constraint "the
  rest of the background ≥ 0" the refinement of the broad hump of LB067 near
  the filter edge alternated between two shapes. The term makes sense together
  with a low-order background (Chebyshev polynomial + `1/2θ`), as in Rietveld
  programs; such a background type may be added separately. The experiment is
  kept on the `air-scatter-experiment` branch.
- **Background stiffness** depends on position: within ±1 FWHM of a
  component centre the background cannot form a bend narrower than
  `κ·FWHM` (`κ = 4`). Away from components the bend scale is 4·`spacing`. This
  is how the user's gesture separates a "broad peak" from "background". A
  wider stiff zone (±3 FWHM) gave a systematic underestimate of the area of a
  broad peak on a steep background in synthetic tests.
- **Peak** — a Voigt profile (height, centre, σ, γ). The asymmetric variant
  (split-Voigt) has low-angle widths `r` times larger, with `r` refined
  (0.2–5); area and FWHM are computed from both halves. Asymmetry is chosen
  automatically: after a symmetric fit a score test is computed for each peak
  (the residual projected on the "change r" direction after removing shift,
  widths, height and local background). If it is ≥ 3σ, split-Voigt is tried
  and kept only if |r − 1| ≥ 3 of its uncertainties. The user can forbid
  asymmetry for a peak (the **Asymmetry** column of the peak table).
- **Width limit.** The FWHM of a peak cannot exceed about five times the
  width with which it was drawn or found (`max_fwhm` is stored with the peak;
  σ and γ are limited to a third of it, so a symmetric profile stays within
  ~1.2·`max_fwhm`). Without this, each refinement round allowed a fivefold
  growth from the previous width, and on a stiff background a narrow peak next
  to a feature the background cannot follow (the tail of a saturated substrate
  reflection) became a band several degrees wide after a few Do Fit runs and
  replaced the background. To make a peak broad it must be redrawn. Peaks from
  older projects get the limit at their next fit.
- **Level hints** — soft constraints "the background at x is about L", taken
  from the low point of the gesture. The uncertainty of a hint is 15 % of the
  drawn peak height plus noise. A hint is stored as an intention (point,
  level), not as an offset from the current background.
- **Unaccepted narrow peaks** must not lift the background. Points above the
  model lose weight by Cauchy, points below by soft L1 (threshold 3σ,
  iterative reweighting).

### 3.1 Spectral lines

With **Kα2** checked (2θ axis, Cu or Co), every primary component is a
doublet:

```
Voigt(x; c, σ, γ, r) + q · Voigt(x; c₂(c), σ, γ, r),   sin(c₂/2) = (λ₂/λ₁) sin(c/2)
```

with the user's area ratio `q` (default 0.5). The height, centre, widths
and asymmetry are those of Kα1; Kα2 adds no parameter. The derivative with
respect to the centre includes dc₂/dc = (λ₂/λ₁) cos(c/2) / cos(c₂/2). The
Kα2 line is stored as a linked row (`kind="ka2"`, `linked`), recomputed from
its parent by every Do Fit. Kβ is never constrained: peak search only marks
maxima at the Kβ position of a stronger peak, and they stay free
components (`kind="kb"`).

### 3.2 Smoothing

A measurement axis may carry `SmoothingSettings` (Whittaker, Savitzky–Golay
or Fourier band mask; `services.smoothing`). The measured points are not
changed. With `search` (default) peak search finds maxima on the smoothed
curve; its threshold is 5 σ of the noise left on that curve, and profiles are
fitted to the measured points. With `fit` (off by default) Do Fit refines
against the smoothed values and marks the components `smoothed`: the points
are then correlated and the reported errors are understated.

## 4. User actions

### 4.1 Drawing a peak → ✓
- Drawing **always adds** a new component, also directly under an existing
  peak (a broad component under a narrow one has the same centre). An
  existing peak is replaced only explicitly: **Redraw selected…** in the peak
  table; number, hkl and fill are kept.
- A **prepared component** is created: gesture centre, width `2·|Δx|`,
  height `top − level − contribution of already accepted components at the
  centre`.
- The low point of the gesture is kept as a background level hint.
- The accepted common background **does not change**. Several components can
  be prepared.
- A prepared component is shown as a grey row in the peak table (without
  uncertainties) and as a dashed outline on the plot.

### 4.2 Search in a region → ✓
Found peaks become prepared components like drawn ones, but without a level
hint. The search subtracts already accepted profiles. A fresh search can use
a temporary Sonneveld–Visser background averaged over 30 shifted grids.
The selected interval supplies the background samples; the surrounding
margin still constrains peak tails. When a confirmed step crosses the
selection, the search estimates the background separately on either side
and uses the measured transition width to join the estimates. Manual
exclusions and very short segments retain the existing background path.
If a systematically
overestimated background hides a prominent maximum, the preview can fit a
local linear correction alongside the peaks. The correction retains the
background's existing shape and any steps. It applies only to the preview;
confirming the peaks leaves the accepted background unchanged until Do Fit
or an explicit background recalculation.

**Search whole scan…** works independently of the visible plot range. It
proposes resolved maxima from overlapping local windows with the same
temporary background estimator, and accounts for already accepted steps.
It then fits Voigt profiles in local groups, using nearby samples to constrain
the wings. Each component keeps its own centre bounds. The local fit uses the
accepted background when available, otherwise a temporary estimate. A group
whose fit fails retains its original candidates. There is no six-peak limit
over the complete scan. The review table shows position and estimated
height in source measurement units. While the review is open, checked
candidates are marked on the measured curve and its current row is
highlighted if checked. The plot remains available for zoom and pan.
Add the selected rows as prepared
components; use Do Fit to refine them. Closing the review leaves accepted
peaks and the accepted background unchanged.

### 4.3 Do Fit
- **All** components of the measurement and the background are refined
  together, over the whole scan, from the source data. There is no grouping.
- Starting point: current component parameters; background — the current
  accepted one, or an initial estimate from `data − Σ components` if there is
  no background yet.
- The result is accepted as a whole or not at all.

### 4.4 Repeated Do Fit
On unchanged data the result is stable: every parameter changes by less than
0.1 of its standard uncertainty.

### 4.5 Changing the scale, recomputing the background
A new initial estimate is built from `data − Σ accepted components`, then
Do Fit runs. Level hints are kept. The background is not reset and does not
absorb assigned components. Component parameters change within their
uncertainties as long as the spacing stays finer than the narrowest
background bend.

### 4.6 Excluding an interval from the background
Inside the interval the background becomes a straight bridge between the
edges (maximum stiffness), as before. Points of the interval still take part
in the refinement of the components.

### 4.7 Background step
An abrupt background jump: the absorption edge of a β filter in the "white"
tail of a strong reflection, a change of attenuator or detector range.

**Automatic search** (`services/background_steps.py`) proposes steps from two
sources:
- *filter edge*: for each strong narrow reflection the angle is computed where
  the filter edge cuts its white tail (Ni for Cu, Fe for Co, Zr for Mo, V for
  Cr, Mn for Fe). The data must confirm the rise in intensity towards higher
  angles (significance ≥ 5σ);
- *data*: any other abrupt jump with significance ≥ 10σ.

A candidate is accepted if a local model "parabola + smoothed step" describes
the data (χ²r ≤ 2–3), the transition is sharp (σ ≤ max(0.035°, 4 data
steps)) and the new level persists for 0.1–0.4° after the transition (at least
half of the jump) — this rejects peak flanks. Found steps are proposals: the
user confirms or rejects them and can add one, giving its position
approximately (refined within ~0.1°).

Confirmed steps are used in the initial background estimate (each segment
between steps is estimated separately) and in the joint fit (free height;
width from the local fit or a few data steps, at least 0.01°). A step inside
an ignored interval is not used.
The same confirmed positions and widths are used by the local peak search.

**Interface.** **Find background** first searches for steps. If new ones are
found (neither accepted nor rejected before), a window lists them: check box,
position, jump height, source. While the window is open the checked steps are
shown on the plot. **Add…** refines a step from an approximate position. OK
accepts the checked steps and remembers the unchecked ones as rejected;
Cancel changes nothing. **Background steps…** opens the same window at any
time.

### 4.8 Ignored interval
The interval (for example a saturated substrate reflection) is removed from
the fit entirely; the background is carried through it by stiffness alone.
Unlike 4.6, points of the interval do not take part in the refinement of the
components either.

### 4.9 Execution
The refinement runs in a background thread (snapshot of the inputs →
calculation → application in the interface thread). During the calculation
the buttons that change peaks and background of this measurement are locked;
cancelling is available. The result is applied only if the peaks (fields that
affect the fit) and the background have not changed and no cancel was
requested — including when Cancel is pressed after the calculation has
finished but before it is applied; edits of fill and hkl are kept.

## 5. Convergence and errors

- Result states: `converged` (convergence criterion reached), `limit`
  (iteration limit exhausted), `failed` (calculation error).
- The outer loop recomputes robust weights, the noise model and the stiff
  zones at components from a reference model; inside, the non-linear
  parameters are optimised (the linear ones — background and heights — are
  solved exactly). The projected Jacobian for the nonlinear solver uses
  analytic derivatives of each normalized Voigt profile, including the
  left-side width ratio for split profiles. These are evaluated through
  SciPy on the same local windows as the profiles. Convergence criterion: the solution of the previous pass is
  worse than the current one for the objective of the current pass by less
  than Δχ² = 0.01, i.e. no combination of parameters moved by more than ~0.1
  of its uncertainty. At most 25 passes; otherwise `limit`.
- The reference model is the latest solution. The weights depend on the
  solution, and near a strong unaccepted reflection or with two almost equal
  profile shapes the passes can alternate between two states indefinitely. If
  the change has stopped decreasing (not less than half of the change two
  passes earlier), the reference becomes the mean model of the following
  solutions; it converges. A repeated fit with a given background starts from
  the weights of that model.
- The point variance is at least `(10⁻⁴·level)²`, so that calculated
  (noise-free) patterns converge too; for counting data this addition is
  negligible.
- `converged` is accepted. `limit` and `failed` are not: the previous result
  stays and the user sees a message with the reason.
- For each parameter the standard uncertainty from the covariance at the
  solution, scaled by the reduced χ², is returned.

## 6. Saving a project

Session schema 7 adds the below-limit colour choice of experimental pole
figures; nothing in fitting changes. Session schema 6 adds each axis's smoothing settings and the `smoothed`
mark of components. Schema 5 adds the spectral-line settings of each
measurement axis and linked Kα2 rows; files of schemas 2–4 open with the
lines off, files of schemas 2–5 without smoothing.
Session schema 4 saves component parameters, their
uncertainties, width limit, state (prepared / refined), asymmetry and the
asymmetry ban, level hints; background — spacing, spline knots and
coefficients, accepted and rejected steps, straightened and ignored
intervals. A saved spacing is not changed: 0.25 is shown as a 1° scale.
Schema 3 files open; the width limit of their peaks is set at
the next fit.

Schema 1 (including 3.0.2) and schema 2 files open: the saved background
(`BackgroundAnchors` with `local_levels` and fit corrections) is shown
unchanged and the peaks count as refined without uncertainties. The new model
appears only after Do Fit or **Find background**; the excluded intervals of the
old background are kept. Old `local_levels` are not turned into hints: they
mean an offset from the previous background.

## 7. Known limitation

If a broad peak sits on a background that itself changes on a scale
comparable to the peak width (a steep rise at low angles), the data cannot
separate them: the peak tails and the background bend are interchangeable.
The algorithm does not guess in this case but reports a large area
uncertainty (test `test_ambiguous_halo_reports_an_honest_uncertainty`). Only
additional information can reduce it: level hints at several points or a
given background shape (for example an exponential for air scattering).

## 8. Not included

- A component cut by a filter edge. On scan LB067 the hump at 13.8–20° ends
  exactly at the Ni filter edge: neither a symmetric nor an asymmetric profile
  describes this cut-off, and the background sags before the step. A local
  check with a "profile × transmission" component gives a transmission below
  the edge of ≈ 0, which is typical of white radiation rather than of a Kα
  reflection. How to model such cases is still open.
- An automatic "peak or background" decision without the user.

## 9. Open questions

- The values `κ = 4`, the ±1 FWHM zone and the 15 % hint uncertainty were
  chosen on synthetic data; they should be checked on real measurements. A
  wider stiff zone at strong peaks was tested and is not needed:
  the 3° scale itself removes the background dip under a strong peak, and for
  a broad drawn peak a wide zone underestimates the area by ~45 %.
- The background change scale is one for the whole scan. If a broad peak
  sits on a steep background while the rest of the scan needs a stiff
  background, a local scale will be needed.
- A single level hint hardly affects the result with a stiff background.
  Perhaps the gesture should set the level at two points (at the peak edges).
- An unaccepted narrow peak nearby still lifts the background by about 6 % of
  its height.
- Whether to show uncertainties in the peak table.
