# Whole-pattern refinement in XRD Combine 3.0.5

Experimental, for laboratory Bragg–Brentano powder patterns on a 2θ axis.
The program fits the phases you provide. A wrong phase, an incomplete model
or an inappropriate instrumental profile can give a converged, biased fit.
See [validation and data sources](VALIDATION.md).

## Refining an imported powder CIF

Open the file in an empty **Refinement** tab to use its compatible observed
profiles and structures directly. In **Viewer**, select the scans and show
the phases before transferring the series. Verify radiation, scan order and
the phase checkboxes in each row. When a file has both raw and processed
intensities, choose the intended observations once. They may describe the
same exposure. Treat a net profile as already background-subtracted.

The [pdCIF viewer](USER_GUIDE.md#powder-cif-import) displays the deposited
curves and phase fractions. Opening the file creates no accepted local fit.
Only a calculation run in XRD Combine can be restored as a local result.

The existing solver receives standard uncertainties. Positive least-squares
weights give `sigma = 1/sqrt(w)`. Explicit zero weights remain visible in the
profile and are excluded from the fit, together with any regions selected
by the user. An uncertainty column takes precedence over parenthesized
uncertainties when there is no weight column. Without explicit errors,
counts use the usual `sqrt(max(I, 1))` estimate. Other intensities receive
unit weights. Statistical estimates depend on those assumptions.

## Worked example

Choose **File → Examples → Refinement**. Both projects use a simulated
laboratory powder scan in pdCIF with 5,001 points, Cu Kα1 and Kα2 radiation and two
starting structures. Save your work under a new name. The built-in files
are protected against overwriting.

### Reproduce the fit

1. Open **Starting project — ZnO + Al2O3**. In Viewer, check that the scan
   and both phases are visible. Expand **Phases** and click **Open Refinement tab**.
2. Keep the two phases in order. The model uses `p0` for ZnO and `p1` for
   Al2O3. Verify that the relative line intensities are 1 and 0.5.
3. In **Profile**, set the background polynomial degree to 2. Use the original
   intensities. The solver fits the background and scales directly.

In **Model**, start with no parameters checked. For each row, keep previous
checks, add the listed parameters and click **Refine** once. Wait for a new
entry in the history before continuing. These are manual stages. The default
**Auto-refine** sequence releases a different set of parameters.

| Stage | Additional parameters | Checked | Rwp (%) |
| --- | --- | ---: | ---: |
| 1. Scales and background | None. The solver fits both scales and three background coefficients. | 0 | 31.484 |
| 2. Zero | `zero` | 1 | 19.664 |
| 3. Unit cells | `p0.a`, `p0.c`, `p1.a`, `p1.c` | 5 | 12.852 |
| 4. Widths | `W`, `X` | 7 | 4.896 |
| 5. Angular dependence | `U` | 8 | 4.544 |
| 6. Atomic coordinates | `p0.O1.z`, `p1.Al1.z`, `p1.O1.x` | 11 | 3.575 |
| 7. Displacement parameters | `p0.Zn1.B`, `p0.O1.B`, `p1.Al1.B`, `p1.O1.B`. Also enable **Check stability**. | 15 | 3.449 |

Fix `p0.Zn1.z` at 0.5 to define the origin along the polar axis. Leave the
occupancies at 1. The input mixture contains 40% ZnO and 60% Al2O3 by mass.
The stored solution gives 40.024% and 59.976%, with GoF 0.986. At stage 6
the GoF is already 1.022, yet ZnO is still low by 0.514 percentage points.
Compare the difference curves and the residuals around overlapping peaks.

**Completed refinement — ZnO + Al2O3** opens the last stage in Refinement.
Select a calculation in the history at the bottom and click **Restore**.
Use **PNG / SVG** to inspect the phase contributions, the difference
curve and the positions of individual reflections.

### Origin of the example

This exercise tests reproducibility on synthetic data. The
[validation record](VALIDATION.md) describes comparisons with experimental data.

The starting models are modified versions of the two structure definitions
in [the existing test fixture](tests/qpa_pipeline.py), based on the
[IUCr CPD round robin](https://www.iucr.org/what-we-do/digital-standards/data/datasets/qarr/data)
(`strucs.txt`). The zincite model follows Wyckoff, *Crystal Structures*, vol. 1,
2nd ed. The corundum model follows Ishizawa et al., *Acta Cryst.* B36 (1980),
228. See [Madsen et al. (2001)](https://doi.org/10.1107/S0021889801007476)
for the round robin. The mixture, counting noise and seven saved fits were
created for this exercise.

## Series refinement

Transfer several visible 2θ scans from Viewer or assign them directly. A series
uses a single radiation setting. Each row has its own x transformation,
background, excluded ranges and structural phases. Associate an indexed
cell with an atomic structure first. Pawley, Le Bail and the multi-start
stability check remain single-measurement operations.

1. Choose the active phases for each row. Returning to a previous selection
   restores its draft while this panel stays open. Only the active draft is
   saved. A new combination starts with fresh phase parameters and rules.
   Switching directly between nonempty models carries over available instrument
   and background settings and excluded ranges. Review the shared settings
   after a change. Removing all but one scan keeps that scan's phase subset,
   draft and last result.
   Move the rows to set the processing order. X is a plotting coordinate
   and never sorts the rows or modifies 2θ.
2. Double-click a scan name to edit it. Select parameters manually or keep
   automatic selection. If no parameters are marked, automatic selection
   takes the existing instrument-specific defaults. With automatic selection
   off and an empty selection only linear terms are fit, plus any requested
   common composition. Copying a model replaces settings on all rows with
   the same phase list and preserves local masks and background choices.
3. **Sequential** runs the existing fit or staged automatic refinement in
   order. Only variables refined in the last accepted step and selected
   in the next model are transferred, matched by phase identity and clipped
   to explicit parameter limits. The next solver validates linked limits.
   An invalid fit, cancellation or loss of rank leaves the previous series
   intact. No partial series is committed.
4. **Joint** fits the selected variables together in one bounded optimisation.
   Check the shared keys. Parameter numbers here use the series phase list,
   while a scan editor uses local numbering. One shared key has one column,
   starts from its first occurrence and uses the intersection of its limits.
   Each scan uses its own nonnegative scales, polynomial background and mask.
   The smallest evaluation budget among rows applies to the joint optimisation.
   Running sequentially first supplies useful initial estimates.
5. For repeated scans of one composition, **Same mass fractions** replaces
   independent phase scales by one positive relative composition and a separate
   intensity factor per scan. This requires identical phase identities.
   Do not impose it when the composition may vary.
6. In **Series results**, choose a plotted parameter and inspect its one
   standard deviation error bars when available. Double-click a row to
   inspect the calculated profile, residual or refined CIF. CSV contains
   the plotted quantities, available uncertainties, mode, series Rwp and GoF,
   active limits and warnings. The plotted Rwp column uses percent. The
   machine-readable series_Rwp is a fraction. JSON adds group statistics,
   ordered phase names, indices mapping each scan to that list and per-scan
   model records. Save the tab or project to preserve the measured and
   calculated data together.

### Joint statistics

The objective stacks weighted intensity residuals and per-model restraint
residuals. At every trial the existing linear solver projects out the local
background and scales. For P common phases use P−1 bounded log mass ratios
relative to the last phase, with limits ±25. Normalise their exponentials
to obtain positive mass fractions w. For scan j and phase i use
`S_ji = K_j w_i tau_ji / (ZM_ji V_ji)` with unit tau unless the particle
correction is enabled. Recompute the cell contents, volume and any contrast
at the current structure. The normalized fractions cover the modelled
crystalline phases only. An absent phase should be deselected.

Global Rwp uses summed weighted squared residuals divided by summed weighted
squared observations, followed by a square root. GoF uses the same numerator
and the number of included data points minus the independent parameter count.
Restraints enter the information matrix but do not add diffraction points.
The full Jacobian includes all fitted linear terms. Linked variables, physical
scales and compositions use propagated covariance. Singular fits are rejected.
An active bound suppresses ordinary covariance estimates. Full matrices are
written for up to 256 variables. Larger dense problems are guarded by a
25 million element working-array limit. In a joint profile, Rp and Rwp
describe the scan. Rank, number of independent variables, degrees of freedom,
Rexp, GoF, condition and active limits describe the entire series. A profile
can therefore have a higher rank than its local parameter count. Its covariance
is projected onto the local quantities. Use the group record for cross-scan
correlations. Sequential fits have separate covariances.

## Start from a measurement

1. In Viewer, show the measurement and the phases to include. Select the measurement
   when more than one 2θ scan is visible. Check the radiation selector. The fit
   uses the original intensities and the current affine transformation of 2θ.
   Plot offsets, smoothing and display subtraction are ignored. An accepted
   background can instead be included once as an additive reference curve.
   Avoid applying the same zero correction twice.
2. Press **Phases → Open Refinement tab**. An empty target accepts the inputs.
   A populated target is preserved and a new instance opens. The scan, visible
   phases, radiation, accepted background and primary peak markers are copied.
   The Viewer stays available. You can also assign one 2θ scan and one or more
   CIFs or Cell Phases in the Refinement tab. Peak search is optional.
   The initial parameter list depends
   on the symmetry of each structure. Phase numbers start at p0 and follow the
   displayed order. Select **Rietveld** for CIFs with atoms.
3. In **Profile**, check the Chebyshev degree, optional monochromator angle and
   the 2θ intervals to exclude (for example `10 15; 70 72`). Each pair is closed.
   Load a calibrated profile only for matching radiation and optics. This sets
   **Fixed profile**. The instrument file stores zero, U, V, W, X, Y, the split
   ratio, FCJ ratios, radiation lines and the monochromator field.
   The optional slit geometry belongs to the individual sample and stays in the
   tab. With **Viewer background + polynomial**, the accepted background is
   evaluated on the native axis. The polynomial fits the remaining background.
   Counting weights and reported residuals still refer to the measured signal.
   **Estimate W from peaks** uses the median positive Gaussian intercept after
   numerically inverting the symmetric Voigt FWHM for the current U, V, X and Y.
   Treat it as a starting estimate only. A peak width can include sample
   broadening, overlaps and unresolved doublets.
4. In **Model**, **Refine** with no boxes ticked fits the linear background
   and phase scales. Inspect the difference curve and reflection markers.
   Select parameters to vary, review Min and Max, then press **Refine** again.
   A successful run updates the values for the next run. Untick a box to hold
   its value fixed. For example, refine zero and cell, then the justified
   width terms, then selected structural parameters. Keep an origin fixed in
   polar groups. The application cannot determine an absolute origin from
   powder intensities.
5. The graph shows measured and calculated intensities, background, each phase
   contribution, reflection positions and the difference on a linked axis.
   **Results** lists independent variables, uncertainties when available,
   warnings and stored correlations with absolute value above 0.9.
   **Stop** requests cancellation at the next calculation boundary.
6. Each converged run enters the tab history. A run that reaches an iteration
   limit remains a preview. Use **Restore** to recall a previous run.
   The current input draft and the last converged profile are independent.
   Save the tab or project to write it to disk. Restore with the same measurement
   and the same phases in the same order. Restore verifies a fingerprint of
   transformed angles, intensities, models and radiation. A recalled calculation
   can be exported or used as the next starting point. Model edits do not change
   a previously calculated snapshot. Remove unwanted snapshots before removing
   their referenced documents.
7. **CSV / JSON** exports the last calculation. **Profile** CSV includes
   original y, calculated y, difference, background, inclusion mask and phase
   curves. **Parameters** CSV gives the role, recorded start, result, available
   standard uncertainty and bounds, plus convergence, statistics and warnings.
   A blank means unavailable or inapplicable. Rwp values are fractions.
   Mass fractions in rows ending in wt_percent are percentages. For joint
   variables the table gives the effective common start and limits. Older
   runs may lack these fields. A linked variable has no independent start.
   The parameter inspector separates the current manual selection from the
   last calculation. An automatic run can select a different set of variables.
   JSON contains the recipe, identity references, fitted parameters, cells,
   expanded atoms, grouped intensities, curves, ticks and diagnostics.
   The record needs the referenced source documents to restart. The project keeps its
   existing schema 8. Input files remain untouched.

## Start from indexing

Use **Detected peaks → Index cell** and **Add cell to project…** to create a Cell Phase.
Check the basis, centring and setting. A metric solution alone does not identify
the space group or the atomic sites. The [indexing algorithms](INDEXING.md)
are unchanged.

- Show the Cell Phase and the measured pattern. Select **Pawley** or **Le Bail**
  to work with free integrated intensities. These methods return no weight fractions.
- Load a candidate atomic CIF in Project data and leave it unassigned in the
  Refinement tab. In **Phases**, select the Cell Phase row,
  choose the CIF, and press **Attach to selected phase**. Repeat for other
  cell-only phases. The tab switches to Rietveld once every phase has atoms.
  The original Cell Phase and CIF are preserved. The tab remembers the new phase order.
- The check requires a compatible metric (2.5% relative tolerance by default),
  the same centring and a cell consistent with the new symmetry. It assumes
  the same basis. Verify the origin and axis convention yourself. The check
  cannot establish phase identity. No automatic structure solution is performed.

## Parameters and constraints

Angles, shifts and FWHMs use degrees. Lattice lengths and wavelengths use Å.
The angle of a reflection is 2θ + zero + displacement cos(θ). The displacement
coefficient is −2h/R converted to degrees. Calibrate the instrument with a
suitable standard. Specimen height can differ between mounts.

| Control | Meaning |
|---|---|
| U, V, W | Gaussian FWHM squared equals U tan^2(θ) + V tan(θ) + W and must remain positive. |
| X, Y | Instrumental Cauchy FWHM equals X sec(θ) + Y tan(θ). |
| asymmetry | Ratio of low-angle to high-angle widths in a split Voigt. The default 1 is symmetric. |
| fcj_s, fcj_h | Axial half-lengths of the sample and receiving aperture divided by the instrument radius. Dimensionless, from 0 to 0.2. |
| p0.S400, … | Select S in Phases for Gaussian broadening from the variance of reciprocal spacing squared. |
| p0.size_nm | Optional coherent size L in nm. Enter L in Phases and apply phase options to enable it. Adds 0.9 λ / (10 L cos(θ)) radians to the Cauchy width. |
| p0.strain | Fractional strain in the Cauchy convention, adding 4 ε tan(θ) radians. |
| p0.march | March–Dollase parameter r for the reciprocal direction specified in Phases. The isotropic value is 1. |
| p0.a … p0.gamma | Independent cell parameters after symmetry constraints. |
| p0.site.x, y, z | Independent fractional coordinates. Names use the original unique CIF site labels. |
| p0.site.occ, p0.site.B | Occupancy and isotropic B in Å^2. The model uses B = 8 π^2 U. |

Changing mode or applying phase options rebuilds the parameter list. Existing
bounds remain attached to matching parameter names. Recheck bounds and links after a change. Avoid varying Y with all strains,
X with all sizes, or every occupancy against a free phase scale. These parameters
can be exactly dependent or strongly correlated.

## Structural parameters

In **Phases → ADP**, choose the parameterization per phase.

| Choice | Values in Model |
|---|---|
| CIF | Use complete Uij or Bij tensors from the input. Otherwise use isotropic B. |
| Biso | Isotropic `.B` for each site in Å^2. |
| Uiso | Isotropic `.Uiso` in Å^2. Switching between scalar modes converts the values and limits via B = 8 π^2 U. |
| Uij | Independent entries from `.U11`, `.U22`, `.U33`, `.U12`, `.U13`, `.U23` in Å^2. Use input tensors where present. Other sites start from their input B, or U = 0.005 Å^2 if no positive B is available. |

The tensor mode uses the original structure when new keys appear. Recheck
links and selections after changing parameterizations. A complete tensor
needs six defined entries in the same CIF loop for a site. Incomplete
loops only contribute to the existing equivalent-B fallback. The scalar
mode prefers reported Biso or Uiso over the fallback. No beta_ij import
or temperature dependence is inferred.

For reciprocal axis lengths D = diag(a*, b*, c*) without 2π, fractional
covariance is U* = D U D. Bij is divided by 8 π^2 before conversion.
The amplitude factor for vector h is exp(−2 π^2 hᵀ U* h). Each symmetry
rotation R acts as R U* Rᵀ. The site stabilizer is averaged on symmetric
matrices. Independent rows of the resulting projector define the free
components. The conversion is recomputed for the current cell. In an
oblique cell an isotropic Cartesian model can have nonzero off-diagonal
CIF entries. Trials with a negative eigenvalue beyond numerical tolerance
are rejected. An active tensor at its semidefinite limit suppresses covariance.

For coordinates, averaging the displacement maps over operations fixing a
site gives its independent directions. A coordinate that symmetry fixes is
absent from Model. Initially equivalent images keep their identity throughout
a fit. The 0.02 Å site tolerance also guards against a change of multiplicity
within an orbit. Fix one origin along each undetermined polar direction.

### Links, site balances and geometry

Use **Profile → Edit links and restraints…**. Select a row to edit or remove
it. Order links with the arrow buttons. Cancel discards changes to the dialog.

- **Link** fixes a dependent parameter to an offset plus a common multiplier
  times the sum of the source parameters. Define a dependent source before
  using it. Cycles, duplicate targets and unknown names are invalid.
- **Occupancies** preselects the first unlinked set of coincident components.
  Check the labels and enter the total. For 4% vacancies set the total to 0.96.
  With Ta1 as the source, Nb1 follows 0.96 − occ(Ta1). Add more sources for
  three or more components. Select the independent variables in Model. The
  dependent value is read-only. A partially occupied single site can be
  edited directly. Covariance propagation includes cross terms between sources.
- **Linear restraint** applies a Gaussian penalty to a weighted sum. For
  similar B values, use coefficients +1 and −1, target zero and an appropriate
  standard uncertainty in Å^2. This does not impose an exact equality.
- **Distance** or **Angle** selects a phase and two or three symmetry images.
  Each entry shows its zero-based index, label and fractional coordinates.
  Set integer unit-cell shifts for each image, the target and a positive σ
  in Å or degrees. B is the central atom for A–B–C. Images stay fixed during
  refinement without nearest-neighbour reassignment.

Coincidence uses the input expanded fractional coordinates rounded to seven
decimals modulo the lattice. A shared site cannot exceed total occupancy 1
within numerical tolerance. Component positions and displacement parameters
are separate unless linked. There is no automatic chemical assignment, charge
balance, split-site detection or distinction between a vacancy and an omitted
species. Deficits are displayed as vacancies under the supplied model.

### Export a structural CIF

Under **Results**, choose a phase from a converged full-rank Rietveld result.
Save a new CIF or save and open it in **Structures**. This uses the last
accepted calculation, even if the draft has changed or a subsequent stage
was rejected. The writer emits the refined cell, explicit symmetry operations,
one representative per orbit, occupancies and Biso or Uij. The formula is
recomputed with the source Z, using the full cell and Z = 1 when Z is missing.
A temporary CIF is read back and checked before creating the destination.
The writer refuses to overwrite a file. This is a structural model without
the source publication metadata, full profile, restraints or uncertainty
annotations. Keep the project for the complete refinement record.

## Calibration and transfer

1. Open a scan of a standard with a known cell in the measurement setting.
   Use one Cell Phase and Pawley intensities, or one atomic CIF and Rietveld.
   Set the cell value for the measurement temperature. Set displacement and
   strain to zero, leave L empty and turn S off. This assumes negligible
   specimen broadening. Any remaining contribution enters the calibration.
2. Select **Profile → Calibrate with standard**. With no selection the
   automatic sequence keeps the standard cell and structure fixed. Only
   instrument variables can be selected. To fit axial divergence instead
   of a split width, check **FCJ with equal ratios**. A new ratio starts at
   0.02. Inspect the residuals and the parameter limits before saving.
3. Choose **Save instrument**. On a scan with the same optics, select
   **Load instrument**. The reader compares the radiation components,
   restores the profile and monochromator, resets instrument bounds and
   switches to **Fixed profile**. Check the physical instrument, slit
   arrangement and axial dimensions separately. Equal wavelengths alone
   cannot establish that the calibration transfers. Version 1 files load
   with zero FCJ ratios. The scan keeps its own specimen displacement.
4. In **Phases**, enter a positive starting L to enable size refinement.
   L describes coherent domains in nm. The D column describes the particle
   diameter in micrometres for microabsorption. Apply the phase options.
   Select individual variables explicitly to refine strain alone, to vary
   displacement, or to keep the cell fixed. The fixed profile blocks
   changes by either parameter selection or link targets.
5. The preset does not propagate uncertainty from the calibration to a
   different scan. Inspect correlations, the angular range and the effect
   of plausible calibration changes before interpreting size and strain.

### Axial divergence

For the optional Finger–Cox–Jephcoat (FCJ) model, let A be the Bragg
position in 2θ, s = S/L and h = H/L. Here L is the instrument radius.
The shift at axial separation t in units of L is
`acos(cos(A) sqrt(1+t^2)) - A`. The overlap of two uniform axial intervals
is constant up to |s-h| and decreases linearly to zero at s+h. A point
aperture uses a uniform interval. The domain ends at min(s+h, |tan(A)|).
The density in t is proportional to the overlap divided by
`(1+t^2) sin(A+shift)`. Substitution `t = |tan(A)| sin(b)` removes the
endpoint singularity. Integrate both parts by composite 12-point
Gauss–Legendre quadrature, normalize the kernel, then convolve it with the
symmetric Voigt. The kernel collapses at 90° or when both ratios are zero.
The tail changes side above 90°. Extremely long spans exceeding 512 panels
per part are rejected.

Keep split asymmetry at 1 for FCJ. With the equal-ratio option one variable
controls both ratios. For independent values leave that option off, enter
the two ratios in Model and explicitly select which to vary. Start a free
ratio above zero. Interchanging the ratios produces the same kernel.
Two equal, independently varied ratios are locally indistinguishable.

### Stephens coefficients

The S box is available for Rietveld models with atoms. Let M = 1/d^2, in
Å^(-2). Project the 15 quartic monomials in h, k, l onto the reciprocal
point group of the actual setting and reduce to independent columns.
The model uses `Var(M) = 10^(-6) sum(Spqr h^p k^q l^r)` in Å^(-4), with
dependent monomial coefficients generated by symmetry. Indices in a name
refer to the powers of the raw monomial. There are no multinomial factors.
For cubic symmetry the polynomial inside the sum is

    S400 (h^4 + k^4 + l^4) + S220 (h^2 k^2 + h^2 l^2 + k^2 l^2).

Add `(tan(θ)/M)^2 Var(M)` to the angular variance of 2θ in radians squared
before conversion to degrees. Families sharing a spacing retain different
profiles when their invariant polynomials differ. Starting coefficients
give an isotropic relative RMS spread of 0.0005. The optional isotropic
Cauchy strain is a separate term. Negative variance is rejected on the
generated families and an integer grid from -4 through 4 along each axis.
These discrete checks do not prove positivity in every direction.

The solver flags Y varied with every phase strain, U varied with all
Stephens coefficients of all phases and X varied with every size for a
single wavelength. For multiple wavelengths the last combination is flagged
as coupled. Exact degeneracies suppress fractions and uncertainties for
that trial. Where formal errors are available, a fitted axial ratio, size
or strain no greater than its standard uncertainty raises a warning.
This diagnostic is conditional on the fitted model and counting weights.

## Reliability of a composition

In **Results** each accepted Rietveld composition lists the scale S, unit-cell
mass ZM in u, volume V in Å^3 and product S·ZM·V. Divide each product by the
sum of all products to recover the raw mass fraction. Any Brindley correction
comes afterwards. The sum covers the supplied crystalline phases only.

The weighted residual e is (observed − calculated) divided by the input
standard deviation or by sqrt(max(observed, 1)). Within continuous segments
compute d = sum((e[i+1] − e[i])^2) / sum(e[i]^2). Each included point with
a neighbour contributes once to the denominator. Never pair across an
excluded point or a gap larger than three median grid steps. r(1) is the
uncentred cosine similarity between the left and right vectors of the same
pairs. Near-zero fits (Rwp below 10^(-10)) are omitted. At least 30 pairs and
|r(1)| ≥ 0.5 trigger a warning. This is a review threshold. It supplies no
p-value, causal diagnosis or rescaling of the covariance matrix. See
[Hill & Flack (1987)](https://doi.org/10.1107/S0021889887086485) for d in
Rietveld analysis. Here the index is segmented for discontinuous measurements.

Select **Model → Check stability** before **Refine** or **Auto-refine**.
The extra calculations run in the same worker and support Stop. They are
off by default. A linear-only fit or a fit without an accepted full-rank
composition skips the checks.

1. Repeat the final variable set twice from perturbations of the original
   entries. Keep the fixed values, links, restrictions, radiation and
   exclusions. Typical perturbations are 0.025° in zero, 0.045% in cell
   lengths, 0.002 in fractional coordinates and 0.015 in occupancy. Clip
   to bounds. If the entire step is blocked, try half of the inward step.
   A failed start stays visible. Report the range over successful solutions,
   including the original. Flag a range above one percentage point in any
   phase, a drop above 1% in the objective, or an incomplete set of starts.
   The objective includes restraint penalties. A lower value never silently
   replaces the primary solution.
2. Withhold every fifth angular block starting with block five. Width is the
   smaller of 1° and one twentieth of the included span, measured from the
   first included angle. Fit the previous accepted stage on the remaining
   points and then release the final group. For a manual run compare with
   scales and background alone. Refit scales and background each time.
   Report both Rwp pairs. A decrease on fitted points with an increase on
   withheld points flags possible overfitting. Skip this part with a Viewer
   background derived from the entire scan or insufficient control data.

The comparison uses one partition and a model chosen on the scan. Adjacent
parts of the same peak may occur in both sets. Treat it as a sensitivity
check. Independent specimens, calibration and evidence for the supplied
structures are still needed to evaluate accuracy. In particular, repeatable
solutions can share a large systematic bias.

## Automatic sequence

**Auto-refine** uses the same model, starting values, bounds, excluded intervals,
weights, links, restraints and cancellation mechanism as **Refine**. With
checked variables, only those variables are released. Without a selection
the default **Free profile** sequence releases these cumulative groups.

1. Fit linear background and amplitudes with the starting model.
2. Refine zero and the independent cell parameters of all included phases.
3. Add W and X.
4. Add split asymmetry or the shared FCJ ratio. Independent nonzero FCJ ratios stay fixed unless selected.
5. Add U and V together, allowing a decreasing width before its minimum.
6. Add Y.

With no selection, **Calibrate with standard** omits the cell step variables.
**Fixed profile** fits the linear part, cell, enabled sizes, isotropic
strains for phases with L and without S, then any enabled Stephens terms.
An explicit selection replaces each default. Displacement enters with
positions. Size, strain, Stephens terms and texture follow. The final
cumulative groups are atomic coordinates, atomic displacement parameters
and occupancies. Only explicitly selected atomic parameters are released. Empty steps are omitted. Linked
targets follow their sources. Fixed values remain in the model from the
first step, including nonzero starting U and Y.

The evaluation limit applies to each step. The displayed total counts all
residual evaluations, including those used for numerical derivatives by
the optimizer. **Results** and JSON retain outcomes and fractions by stage.
The first unconverged or rank-deficient trial stops the sequence. So does
an increase in the weighted sum of squared residuals including restraints
beyond relative tolerance 1e-8 plus absolute tolerance 1e-12. The previous
accepted fit is retained with a warning. Without an accepted step only a
preview is available. An invalid starting model raises an error. Cancellation
discards the pending calculation. A boundary is reported and suppresses
formal uncertainties. No target fractions are used to choose steps.
Uncertainties describe the retained model conditional on its fixed variables.

Where XRDML supplies incident radius and a nominal angle in the name of
a fixed divergence slit, **Profile** can copy both to the footprint field.
Enter the specimen length along the beam in mm, or leave the entire field
empty to disable this correction. A mask width does not specify that length.
Header wavelengths and filter names are displayed for reference. The radiation
selector still defines the lines and their strengths. A listed Kβ wavelength
alone gives no information about residual Kβ intensity.

## Numerical model

The service uses the existing reflection generator, space-group operations,
cell constraints, atomic scattering factors and dispersion table, radiation
settings and Hill–Howard mass calculation. The site stabilizer projects allowed
coordinate changes onto the symmetry-preserving subspace. Orbit membership
stays fixed. A transition onto a new special position requires a new model.

Each signed reciprocal vector contributes once. The geometric factor is
(1 + P cos^2(2θ)) / (sin^2(θ) cos(θ)), with P = 1 or cos^2(2θ_M) for a
monochromator. Intensities include the configured relative line weights.
Rietveld sums |F|^2 over the individual vectors, including their March weights
(r^2 cos^2 α + sin^2 α / r)^(-3/2), before grouping. α is the reciprocal-space
angle to the texture axis. Scattering uses the existing neutral-atom tables
and available wavelength-specific dispersion corrections. The Viewer anomalous
scattering display switch does not turn off these corrections in a quantitative
fit. A custom wavelength outside the table uses the normal scattering factor. No extra multiplicity
or volume factor is applied to the calculated lines.

For V below zero the minimum of the Gaussian squared width is checked
over the full scan. With U positive this is the vertex at −V/(2U) in tan θ,
clamped to the measured interval. With U zero the minimum is at the upper
endpoint. Widths at computed reflections outside the scan are checked too.

Profiles have unit area on the infinite axis before smooth numerical truncation.
The last tenth of the numerical support is tapered. Its radius is the larger of
2° and 40 times the sum of Gaussian and Cauchy FWHMs, enlarged for low-angle
asymmetry. A cropped peak retains only its sampled part. The structural search
uses an 8° guard band by default. Rietveld calculates the in-band families
from the current cell at every lattice change and smoothly attenuates the
outer tenth of the guard band. The initial candidate pool allows 3% expansion
in d. It grows when the largest singular value of the change in direct basis
requires it. The angular support remains finite, which matters for very broad
peaks. Pawley and Le Bail keep their original independent intensity columns.

- **Rietveld** uses one nonnegative scale per phase. Mass fractions are
  proportional to scale × cell mass × cell volume and normalized over the
  included crystalline phases.
- **Pawley** solves jointly for nonnegative amplitudes per independent powder
  line after eliminating the signed polynomial background by weighted QR.
  Wavelength components of a line share an amplitude. Exact metric overlaps
  that remain coincident under the allowed cell variations are grouped.
- **Le Bail** iteratively partitions positive background-subtracted intensity
  in proportion to profile contributions on a uniform grid. The background
  updates each cycle. The inner stopping test uses the change of the sampled
  profile at relative tolerance 1e-7, with 2000 cycles by default. This is
  an extraction method with its own convergence test.

Nonlinear least squares uses bounds, with the linear variables recalculated
at each trial. The service accepts a positive standard deviation per point.
The GUI approximates sigma by sqrt(max(y, 1)). Treat GoF and uncertainties
with caution for normalized, interpolated, low-count or correlated data.
Rp = sum |y − calc| / sum |y|. Rwp = sqrt(sum w (y − calc)^2 / sum w y^2)
with w = 1 / sigma^2. Rexp uses the nominal degrees of freedom in the numerator
and GoF = Rwp / Rexp. Excluded points and restraint penalties do not enter these
profile residuals. Degrees of freedom count included points minus linear and
independent nonlinear parameters. This approximation includes amplitudes at zero.

The covariance uses a column-normalized full Jacobian, including background,
scales, nonlinear derivatives and restraints, scaled by the profile GoF squared.
Rank counts singular values above 1e-7 of the largest. Rank deficiency suppresses
quantification. Bound hits, iteration limits and Le Bail extraction suppress
covariance estimates. Fraction uncertainties include the derivatives of cell
mass and volume. They exclude systematic errors. The record stores both matrices
up to 256 variables. A high-correlation warning appears above |r| = 0.98 when
a correlation matrix can be computed.

## Physical corrections

**Illuminated fraction.** Leave all three entries in the slit field blank to
disable the correction. Otherwise enter the instrument radius R in mm, full
fixed divergence angle in degrees, and specimen length along the beam in mm,
separated by spaces. The model assumes a centered flat plate of length 2a,
a point source and uniform flux per angle. For each side, take the smaller of
the half opening and atan2(a sin θ, R ± a cos θ). Divide the sum by the full
opening. This multiplies integrated intensities before profile convolution.
The displacement coefficient remains an independent first-order correction.
This geometry does not describe variable slits, axial divergence, transmission
or partial interception in the transverse direction.

**Texture.** Leave H blank for March–Dollase. Set H to 2 or 4 and apply phase
options for a single specimen axis with crystal symmetry. The code evaluates
real even spherical harmonics of the Cartesian reciprocal direction. Positive
orders use cosine and sine columns from the real and imaginary parts with
the Condon–Shortley phase. RMS normalization is one before projection.
Averaging over unique rotations of the reciprocal point group and retaining
independent columns removes forbidden terms. The unity term fixes the
spherical average. For example, a cubic phase has no second-degree coefficient
and one independent fourth-degree coefficient. The fitted density must remain
positive on the reflection list and a 1024-direction control grid. The sampling
check cannot certify every direction on the continuum. Do not mix the two
texture models on one phase. These corrections do not model epitaxial films.

**Particle contrast.** Supply the linear absorption coefficient μ at the working
energy in 1/cm and the independently measured particle diameter D in µm for
every phase. Blank inputs disable this correction. D and coherent length L
describe different quantities. Each phase uses a single spherical diameter.
The code integrates exp[−(μ_i − μ_mix) × path] over a sphere using 16 radial
and 16 polar Gauss nodes and 32 azimuths. The path is the sum of incoming and
outgoing segments for a representative scattering angle 2θ = 30°. This is a
single-angle approximation for mass fractions. It leaves the fitted profile
and Rwp unchanged. The solver determines μ_mix by volume weighting, using
fractions divided by the density from cell mass and volume. The normalized
corrected fractions are proportional to S × cell mass × cell volume / τ.
Results retain raw and corrected fractions, τ, μD and μ_mix. Uncertainties
include the implicit correction with μ and D held fixed. Errors in particle
diameter, absorption and particle shape remain outside the covariance.

For μD below 0.01 the effect should normally be small. For μD from 0.1 to 1
the correction is approximate, particularly unreliable near 1. The program
rejects μD or absolute contrast times diameter at or above 1. It warns for
coarse particles and negligible absorption. Entering partially known diameters
cannot support a correction. See the [IUCr sensitivity check](VALIDATION.md#physical-checks-in-305a7).

**Identifiability.** The condition number is that of the column-normalized
Jacobian. Values above 1e5 trigger a warning. A profile change below 64 machine
epsilons times the weighted calculated peak norm is treated as numerical
roundoff before normalization, retaining independent restraint derivatives.
This catches the vanishing derivative of March r at unity for a cubic powder.
Linear links propagate source uncertainties through the absolute multiplier.
Pairs with |r| above 0.98 remain available as diagnostics when a bound prevents
formal uncertainty reporting. A wavelength without a dispersion entry is flagged.

## Reusing the service

```python
from xrd_workbench.models.radiation import RadiationSettings
from xrd_workbench.services.whole_pattern import Phase, stages

lines = RadiationSettings("cu_ka12").lines()
phases = [Phase(document) for document in cif_documents]
fit = stages(x, y, phases, lines, [[], ["zero"], ["zero", "W", "X"]],
             background_degree=5, excluded=[(10, 12)])
print(fit.converged, fit.warnings, fit.rwp, fit.fractions)
```

Use `parameters(phases, mode=...)` to discover valid names and limits.
For a cumulative run, import `automatic_refine` from the same module and call
`automatic_refine(x, y, phases, lines, vary=["zero", "W", "X"])`. Omitting
`vary` uses the default sequence above. Inspect `fit.history` for rejected trials.
`stages` keeps previous values and stops after nonconvergence or rank loss.
`indexed_phase(candidate)` and `attach_structure(phase, document)` expose the
same two entry points without Qt. The solver limits free intensity matrices
to 25 million elements and reflection boxes to three million vectors.

This build has no amorphous-content correction,
fundamental-parameters instrument model, multi-bank
fit, time-of-flight model or automatic phase identification. A single fitted
phase has a normalized fraction of 100% by definition. That result cannot
establish purity.

## Method references

- [IUCr core CIF dictionary, aniso U](https://www.iucr.org/__data/iucr/cifdic_html/3/CORE_DIC/Iatom_site_aniso.U_11.html) and [IUCr atomic displacement nomenclature](https://www.iucr.org/who-we-are/commissions/commission-on-crystallographic-nomenclature/published-reports/adp).
- [Finger, Cox & Jephcoat (1994)](https://doi.org/10.1107/S0021889894004218), axial divergence.
- [Stephens (1999)](https://doi.org/10.1107/S0021889898006001), anisotropic broadening by a distribution of lattice metrics.
- [Rietveld (1969)](https://doi.org/10.1107/S0021889869006558) and [McCusker et al. (1999)](https://doi.org/10.1107/S0021889898009856), profile refinement and IUCr guidance.
- [Pawley (1981)](https://doi.org/10.1107/S0021889881009618) and [Le Bail, Duroy & Fourquet (1988)](https://doi.org/10.1016/0025-5408(88)90019-0), whole-pattern decomposition.
- [Caglioti, Paoletti & Ricci (1958)](https://doi.org/10.1016/0369-643X(58)90029-X) and [Dollase (1986)](https://doi.org/10.1107/S0021889886089458), width and preferred-orientation models.
- [Hill & Howard (1987)](https://doi.org/10.1107/S0021889887086199) and [Bish & Howard (1988)](https://doi.org/10.1107/S0021889887009415), quantitative phase analysis.

- [M. Järvinen (1993)](https://journals.iucr.org/paper?buy=yes&cnor=sr0101), symmetry and preferred orientation.
- [Divergence slit corrections for Bragg–Brentano diffractometers](https://www.cambridge.org/core/journals/powder-diffraction/article/abs/divergence-slit-corrections-for-braggbrentano-diffractometers-with-rectangular-sample-surface/34CA8FA9F8854B003102E49F6A39B0ED), geometry context. The centered angular coverage above is derived directly from the specimen endpoints.
- [International Tables for Crystallography, H, 3.9](https://onlinelibrary.wiley.com/iucr/itc/Ha/ch3o9v0001/), Brindley model, equations 3.9.48–49 and applicability.
- [Madsen et al. (2001)](https://doi.org/10.1107/S0021889801007476), tables 3 and 16 and discussion of microabsorption.
