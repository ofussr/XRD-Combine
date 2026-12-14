# XRD Combine validation

## 3.0.5 release checks

The release preserves the RC2 calculations, interface and test sources.
The application version and the two example project headers now say
3.0.5. The seven saved calculations keep their original provenance.

- All 1,129 tests passed on Linux x86-64 with Python 3.12.16 and
  PySide6 6.12.1. The grouped offscreen runs passed 1,128 tests.
  The remaining 3D preview and PNG/SVG export test passed on an X11
  virtual display with software OpenGL. The intermittent Qt stall
  described below did not recur in this run. Its cause is still open.
- Repeating the seven manual refinement stages through the Qt interface
  reproduced each saved Rwp and both mass fractions within 0.0001
  percentage point. The final result was Rwp = 3.44935%, 40.02437% ZnO
  and 59.97563% Al2O3 by mass.
- The Linux PyInstaller build reported 3.0.5 and opened its main window
  with the three bundled input files supplied at startup. Both packaged
  example projects passed the source checksum and history length checks.
  Windows and macOS binaries were not tested in this environment.

## 3.0.5rc2 release checks

The Linux x86-64 run used Python 3.12 and Qt offscreen. Across separate
test groups 1,128 of 1,129 tests passed. The native OpenGL preview and
export test requires a graphics context and was skipped. Two runs stalled
while Qt was drawing Viewer curves with background tasks active. The 13
Qt powder tests passed when run separately. The cause of the intermittent
stall remains unresolved. Windows and macOS need native checks.

The Linux PyInstaller executable reported 3.0.5rc2. Both packaged projects
passed the checks for their source digests and calculation counts. The
synthetic pdCIF has the same 5,001 angles and count values as the RC1
measurement, with exact array equality. Rerunning the seven stages through
the Qt interface reproduced the saved Rwp and both fractions at each stage
within 0.0001 percentage point. At the final stage Rwp was 3.44935% and
the estimated mass fractions were 40.02437% ZnO and 59.97563% Al2O3.

### External powder CIF checks

The format reference is the [IUCr powder dictionary](https://it.iucr.org/Gb/ch4o6v0001/cif_pd.html).
The application uses its own text CIF reader and numerical models.
Only synthetic examples and generated test inputs ship with the project.

The external profiles come from M. R. Rowles (2022), *Journal of Applied
Crystallography* **55**, 631–637, [doi:10.1107/S1600576722003478](https://doi.org/10.1107/S1600576722003478).
The large file is `first/first.cif` from [supplement 2](https://doi.org/10.1107/S1600576722003478/yr5087sup2.zip).
The other five inputs are [data examples at revision 960a13f](https://github.com/rowlesmr/pdCIFplotter/tree/960a13f19a58915c44ed13b78140fd0fa6585d0e/data).
The reference files were read outside the source tree. No reference software
was used to implement the importer.

| External file | Structural documents | Profiles | Restored documents |
|---|---:|---:|---:|
| first.cif | 16 | 8 | 24 |
| ideal_condensed.cif | 10 | 5 | 15 |
| multi_many.cif | 9 | 9 | 18 |
| multi_one.cif | 3 | 3 | 6 |
| single_list.cif | 18 | 9 | 27 |
| single_one.cif | 2 | 1 | 3 |

Each of the eight long profiles had 20,001 points, two linked phases and
87 reflection records. The test reconstructed
`Rwp = sqrt(sum(w*(Iobs-Icalc)^2) / sum(w*Iobs^2))` over the source curves.
The maximum absolute difference from the deposited values was 0.000005105
as a fraction, or about 0.00051 percentage point. This checks parsing and
alignment. It does not measure the accuracy of a new refinement. The Qt
checks exercised direct import and transfer from Viewer, two selected
phases per scan and project reconstruction. Short examples exercise the
reader only. In particular, some contain no positive signal.

The [Crystallography Open Database](https://www.crystallography.net/cod/)
entries [2300450](https://www.crystallography.net/cod/2300450.html),
[4329323](https://www.crystallography.net/cod/4329323.html),
[2300296](https://www.crystallography.net/cod/2300296.html) and
[4329325](https://www.crystallography.net/cod/4329325.html) each produced
one structural document and no spurious scan.

## 3.0.5rc1 release checks

The Linux x86-64 run used Python 3.12 and Qt offscreen. Of 1,100 collected
tests, 1,099 passed and one native 3D preview and export test was skipped
because the offscreen platform lacked an OpenGL context. The initial combined
run stalled. The counts come from rerunning the suite in groups with separate
Qt settings.

Repeated opens exposed an intermittent stall during construction of the
workspace. Restoring a project now queues reflection and 3D preparation jobs
until the replacement widgets have been installed. The relocation test
checks that the new workers stay idle during construction and that both
phase reflection tables are populated afterwards.

The Linux PyInstaller build reported 3.0.5rc1. Both packaged projects
passed the checks for the number of calculations and the SHA-256 digests of
the XRDML and CIF inputs. An instrumented build exercised the two menu
actions, restored all seven results and saved and reopened a copy.
Windows and macOS packages still need native checks.

The [worked example](POWDER_REFINEMENT.md#worked-example) uses synthetic data.
Repeating all seven fits from the starting project through the Qt interface
reproduced the saved Rwp and both mass fractions to within 0.0001 percentage
point at every stage. The last fit gave Rwp = 3.44935%, GoF = 0.98639,
40.02437% ZnO and 59.97563% Al2O3 by mass. This checks reproducibility.
For the limits of quantitative analysis on measured samples, see the
experimental comparisons below.

## Detector checks and graph export in 3.0.5rc1.dev1

The detector test uses the diffracted beam radius and equatorial pitch
in mm, or the angular active length and explicit equatorial channel count.
It checks uniform sampling and an angular 2θ axis. The prediction is the
angular pixel pitch divided by the scan increment. In the existing even
extension of N samples, a period P corresponds to frequency index 2N/P.
The guides are independent of filter settings.

For automatic detection the predicted period must span 4–32 samples, with
at least 192 cycles and 768 samples. A windowed spectrum of clipped,
detrended square-root intensities must show a peak within 2.5% of the
predicted frequency. The peak-to-local-noise ratios are 25 for the full
trace and 12 in at least three of six blocks, with agreement to within
1.5 block frequency bins. These are engineering thresholds. They do not
establish an instrumental cause.

For a rejected step near a whole-sample period (within 0.25 sample), sum
non-overlapping cycles and repeat the existing fit for two grid origins.
Use the local shoulder scatter in variance-stabilised counts, bounded
between one and two times the counting standard deviation. Require the
same sign and agreement within one cycle. The ordinary step criteria are
unchanged. For peak search, use a centred cycle average only for location.
Check the integrated excess over two flanking blocks in the original
measurements and require at least 2.5 samples across the fitted FWHM.
The optional calibrated Voigt core width includes split asymmetry and
allows one sampling interval of tolerance. Axial tails are not part of this
lower bound. Unresolved shoulders and very weak peaks still require review.

Two private scans were used for regression only. With the Viewer Cu preset,
Kα2 and Kβ enabled, no profile loaded and no steps accepted, the modulated
scan went from 69 to 26 proposals and from one to three step suggestions.
The second scan retained 39 proposals and three steps. Using the exact
wavelengths reported in the first file yields 25 proposals. The difference
is on a strong peak flank. No complete phase or peak labels are available
for these scans.

Repeated the [external checks](#external-data-and-attribution) on the same
inputs. The 1,052 CNRS, 21 HKUST-A and 40 Dara records returned the same
per-scan summaries as the previous control run. Eight CNRS axes failed
the input check. All 1,105 remaining profiles had finite backgrounds and
valid candidate widths and areas. The search counts were 79,206, 527 and
1,679 respectively. No external measurement files are distributed with
this build.

The new offline tests use synthetic counts and the existing model structures.
They check the absence of false activation without local spectral evidence,
the raw-data veto, calibration, reading detector metadata, interval handles
with and without prior hover, distinct phase ticks, SVG paths without
embedded bitmaps, PNG dimensions, and reopening results from a project or tab.

## Regression and export checks in 3.0.5a13

Use the a12 preparation and protocol below with the same
[external sources](#external-data-and-attribution). Run
`python -m tools.validate_series EXTERNAL --roundtrip` from the source tree.
The flag checks the JSON record, mask and profile CSV, writes each refined
structure to temporary CIF, reloads it and recalculates the pattern. It
keeps the measured grid, radiation, scale, background, instrumental parameters
and nonstructural profile terms fixed. No fitting occurs in the replay.
These series use ordinary CIF phases, with default size and texture.

| Mode | Pairs | MAE, pp | Median Rwp | Pairs at a bound | Max relative L2 before | Max relative L2 after |
|---|---:|---:|---:|---:|---:|---:|
| Sequential | 20 | 4.140 | 5.797% | 15 | 1.6843e-6 | 7.832e-13 |
| Joint | 20 | 4.063 | 5.816% | 13 | 1.6152e-6 | 4.114e-13 |

The last two columns compare the calculated pattern to its CIF replay before
and after correcting the reflection window. Each pass covers 80 profiles and
200 CIFs. The maximum change in any fitted mass percentage between versions
was 0.020 pp sequentially and 0.000081 pp jointly. For V2O5 and NiO the
joint NiO result is still 73.328% against 60.034% weighed, despite Rwp of
2.959%. No NiO correction was introduced. Reproducible export does not
establish accuracy of a phase model.

The signed-index comparison gave a maximum relative difference below 1.03e-13
across 1,691 non-negligible integrated lines in eleven CIFs including the
H-complete working copy. For the eight IUCr CPD mixtures the automatic mean
absolute error was 0.727 pp and median Rwp was 10.792%. Recomputing the
linear scale balance as in a11 changed fractions by less than 9e-14 pp.
In ten [NIST SRM 660c](https://doi.org/10.18434/mds2-2315) transfer pairs
the median test Rwp was 9.695% for FCJ and 15.179% for split asymmetry.
FCJ gave a lower Rwp in nine pairs. Five FCJ calibrations reached a bound.

The 92,552-record opXRD audit, CNRS, HKUST-A and Dara peak checks repeated
the counts reported below. Among six cubic-metric HKUST-A trials, three
had too few peaks, two yielded no candidate and one reached a 0.030% relative
cell error. The latter proceeded through Pawley and an attached atomic model
to a Rietveld fit with an active bound. With supplied structural labels
19 of 21 scans converged, 17 at a limit. Two were rejected for excess
occupancy. These are exploratory checks with assumed instrument settings.

Automated tests cover both directions of lattice change, expansion with
Stephens broadening, linked mixed-site CIF export into Structures, recalculation,
joint bounds, phase subsets after removing a scan, tab and project reload.
The series editor was exercised in English, French and Russian on Linux Qt.
The external datasets, temporary CIFs and benchmark software are not bundled.

## Series checks in 3.0.5a12

Use `python -m tools.validate_series EXTERNAL` with the Dara and COD files
described under [external data and attribution](#external-data-and-attribution).
Use the same H-complete La(OH)3 working copy as in a11. The script accepts
`--part I --parts N` for zero-based partitions. All data stay external.
The known phase lists are inputs. The weighed fractions are only used
for scoring. The 40 scans are 20 pairs of repeat exposures of 10 binary
and 10 ternary powders. These previously examined specimens are regression
checks. They do not constitute a fresh blind evaluation.

Process each complete 2 min scan before the 8 min scan, using the Cu doublet,
degree 8 background, initial U = 0.023, W = 0.019, X = 0.06 and an evaluation
budget of 60 per step. Initialise the joint fit from the two sequential fits.
Share the selected profile and cell parameters except zero, use common mass
fractions and retain independent intensity, zero and background. No adjustment
was selected from the weighed fractions.

| Group | Pairs | Sequential MAE, pp | Joint MAE, pp | Sequential median Rwp | Joint median Rwp |
|---|---:|---:|---:|---:|---:|
| Binary | 10 | 5.161 | 5.210 | 6.165% | 6.188% |
| Ternary | 10 | 3.121 | 2.916 | 5.596% | 5.601% |
| All | 20 | 4.141 | 4.063 | 5.797% | 5.816% |

Each pair has equal weight after averaging absolute phase errors within
each scan and averaging both scans. All 20 pairs completed in both modes.
15 sequential pairs had at least one active bound and 13 joint fits had
active bounds. For the V2O5 and NiO pair the joint result was 73.328% NiO
against 60.034% by mass. The small joint Rwp of 2.959% did not establish
composition accuracy. Equality between the two fitted compositions is a
constraint. This experiment cannot identify the cause of the NiO discrepancy.

Synthetic tests independently sum profiles of CaF2 and ZnO with a 35/65 mass
ratio, a 0.012° shift and a fourfold intensity change. They check reversed
phase order, noisy propagated errors, different phase lists, failed bounds,
singular models and cancellation. The interface test checks editing, copying,
export, tab duplication and both saved scopes.

## Reliability checks in 3.0.5a11

The fit and the reference composition are kept separate. The
[external data and attribution](#external-data-and-attribution) below
apply to this section as well. Use the same input directory as in a10,
including the temporary H-complete La(OH)3 file. For the alternative NiO
models add the following external files under `DATA/alt`.

| File | Source | SHA-256 |
|---|---|---|
| [4329325.cif](https://www.crystallography.net/cod/4329325.cif) | [Malingowski et al. (2012)](https://doi.org/10.1021/ic202715c) | `94ad19e4c53f835bd914253964bcf26a5512878709820097b9efb0697e1f5541` |
| [1526380.cif](https://www.crystallography.net/cod/1526380.cif) | [Rodic et al. (2000)](https://onlinelibrary.wiley.com/doi/abs/10.1002/1521-3951%28200004%29218%3A2%3C527%3A%3AAID-PSSB527%3E3.0.CO%3B2-I) | `26066e9c10ecbd8cfdc307186365b71f3a9921a3449ddddea9150d0a23386f7e` |

Run from the source directory with the tests available. Replace DATA with
the external path. The tools emit summaries to standard output.

```sh
python -m tools.validate_reliability DATA --iucr
python -m tools.validate_reliability DATA --repeat
python -m tools.validate_uncertainty
```

**Quantitative check.** Repeat the free-profile six-stage run described for
a8, using a10 tensor handling. Keep the final cell and line profile fixed.
Compute ZM independently from the stated chemical formula, Z and the same
elemental weight table. Compute V from lengths and angle cosines. Divide
each phase curve by its scale. Use all these columns and a degree-eight
Legendre background in one weighted, column-normalised SVD least-squares
solve. Check rank and require positive original scales. Compare the
resulting normalised S·ZM·V terms with the main solver, which eliminates
a Chebyshev background and solves for nonnegative scales. The check shares
the reflection profiles, counting weights and cell parameters. The separate
signed-index intensity check below tests the reflection calculation.

| Set | Scans | Mean absolute error, percentage points | Median Rwp | At a limit | Correlated residual warning |
|---|---:|---:|---:|---:|---:|
| IUCr CPD 1a–1h | 8 | 0.727 | 10.792% | 1 | 0 |
| Dara, 20 preparations | 40 | 4.140 | 5.902% | 28 | 39 |

All 48 runs accepted the six stages. Across both sets the largest absolute
mass discrepancy was zero at machine precision. The maximum discrepancies
were below 1.2 × 10^(-12) Å^3 for V, 3.2 × 10^(-14) relative for the scales,
and 4 × 10^(-13) percentage points for the mass fractions. An independent
scale solver cannot rule out a common deficiency in the phase profiles.
Per-scan errors are averages of absolute differences over constituent
phases. The same measurements were used in earlier iterations.

**NiO sensitivity.** Use `--nickel-only` for the 14 exposures of seven
preparations. In each trial refit scales and background at the original
final profile. For alternative CIFs preserve the refined volume per formula
unit. The trigonal setting keeps its c/a ratio. The tabulated B variations
affect the Ni site alone. The 0.97 occupancy is a numerical perturbation
with the mass recomputed. It has no measured chemical justification.
Apply each March–Dollase test along (0 0 1) to NiO or to all its partners.

| Trial | Mean signed NiO error, percentage points | Mean absolute NiO error, percentage points | Mean Rwp |
|---|---:|---:|---:|
| Reference cubic 4329323 | +6.161 | 6.161 | 4.057% |
| Ni B −0.2 Å^2 | +5.679 | 5.757 | 4.039% |
| Ni B +0.2 Å^2 | +6.633 | 6.633 | 4.085% |
| Ni occupancy 0.97 | +6.832 | 6.832 | 4.036% |
| March on NiO, 0.9 / 1.1 | +6.013 / +6.062 | 6.019 / 6.062 | 4.027% / 4.030% |
| March on partners, 0.9 / 1.1 | +6.547 / +7.061 | 6.547 / 7.061 | 4.735% / 4.676% |
| Cubic 4329325 | +4.674 | 4.993 | 4.045% |
| Trigonal 1526380, missing B treated as zero | +4.313 | 4.734 | 3.988% |
| Trigonal 1526380 with the reference B values | +6.279 | 6.279 | 4.010% |
| Reference cubic with both B values set to zero | +4.181 | 4.661 | 4.053% |
| Brindley, 0.1 / 1 / 5 µm | +6.096 / +5.503 / +2.563 | 6.096 / 5.503 / 3.059 | 4.057% |

With B held constant the crystallographic change alone moved the estimated
NiO fraction by at most 0.227 points. Setting B to zero has a much larger
effect. No alternate structure or B value was selected by composition error.

The Brindley rows use the spherical model and the photoabsorption estimate
from the [a8 sensitivity check](#quantitative-checks-in-305a8), with the
same assumed diameter for every phase. This post-processing preserves Rwp.
At 5 µm every scan triggered the approximation warning, with maximum μD
about 0.965. The largest change was 13.86 points. The binary Bi2O3/NiO
error reversed sign while the binary V2O5/NiO error remained above 10
points. These are hypothetical sizes. The default fit has no automatic
particle correction.

**Starting points and prediction.** Two two-minute scans were checked
using [the optional diagnostic](POWDER_REFINEMENT.md#reliability-of-a-composition).
Each comparison added Y to the preceding stage using 1657 fitted points and
414 withheld points. All four alternate starts converged. The maximum range
of any phase was under 0.00007 percentage points. The table shows Rwp.

| Mixture | Fit | Prediction |
|---|---:|---:|
| V2O5 / NiO | 3.310% → 3.306% | 2.668% → 2.666% |
| NiO / La(OH)3 / TiO2 | 6.837% → 6.835% | 8.438% → 8.401% |

The binary example also ran through Viewer, the Rietveld tab and both
save formats. The full-scan result was 72.216% NiO against 60.034% by
weighing. It reached the Y limit and had correlated residuals. The a10
structural tests below were repeated. In two of the three tests releasing
the structural parameters worsened prediction.

**Statistical check.** A synthetic fluorite/zincite mixture has 35% fluorite
by mass. Independently sum Gaussian profiles and impose the known pointwise
standard deviations, keeping the instrument fixed. The seed is 30511. Each
case uses 100 draws. For AR(1), the first innovation has unit standard
deviation and subsequent innovations use 0.6 with lag coefficient 0.8.

| Noise | Observed SD, points | Mean reported uncertainty, points | Within one reported SD | Alerts |
|---|---:|---:|---:|---:|
| Poisson | 0.0229 | 0.0236 | 68/100 | 0 |
| Gaussian | 0.0216 | 0.0236 | 76/100 | 0 |
| Correlated Gaussian | 0.0574 | 0.0234 | 29/100 | 100 |

In the real scans with reported uncertainties the nominal masses were
within one estimated standard deviation for 2/21 IUCr and 3/30 Dara phase
entries. The entries are dependent through normalisation and paired
exposures. They illustrate the gap between conditional precision and
accuracy. The residual warning has a heuristic threshold and missed
systematic effects in the IUCr set. No blanket error multiplier was applied.

**Pipeline regression.** The opXRD audit counted 92,552 entries, including
352 axes that failed the monotonicity check and six flat signals. Of the
1,052 CNRS scans, eight failed the input check. Background, search and
positive peak-parameter checks passed on the other 1,044, all 21 HKUST-A
scans and all 40 Dara exposures. These are execution checks. The peak
positions have no independent labels in this comparison. The six cubic
indexing cases again produced three insufficient lists, two empty searches
and one candidate with 0.030% relative cell error. Nineteen of 21 HKUST-A
structural fits converged. The same two input models as in a10 were
rejected. The area-based method produced fractions on 15/40 Dara scans
with mean absolute error 9.238 points on those 15. On the ten NIST 660c
pairs the median transfer Rwp was 15.18% for split Voigt and 9.69% for
FCJ, with nine improvements. See the a9 setup and a10 checks below.

## Structure checks in 3.0.5a10

Use the external inputs and source references listed below for Dara, COD,
IUCr, NIST and opXRD. Keep the data and the temporary export files outside
the repository. Run the following from the source directory.

```sh
python -m tools.validate_structural /path/to/external
python -m tools.check_powder_intensities /path/to/external/cif/*.cif
```

The structural check uses three two-minute scans and withholds 414 of 2071
points per scan in repeated closed 1° intervals beginning 4° after the first
point and spaced by 5°. Both fits exclude those points, including the linear
background fit. Fit the default free profile with an eighth-degree background
and a limit of 150 evaluations per stage. The first run with a limit of 60
stopped before the structure step for TiO2/ZnO. The rerun used the same
higher limit for all three scans. Keep the resulting cell and profile fixed
and release the listed coordinates first, then the displacement parameters.
Re-estimate scales and background each time. Write and reread the six models
in a temporary directory. Evaluate held-out Rwp with weights 1/max(y, 1).

| Mixture | Released variables | Training Rwp (%) | Held-out Rwp (%) |
|---|---|---|---|
| In2O3 / MnCO3 | MnCO3 O x, Mn U11 and U33 | 4.642 → 4.603 | 3.949 → 3.992 |
| Li2CO3 / ZrO2 | Li2CO3 O1 y and U22 | 7.055 → 6.378 | 6.118 → 5.824 |
| TiO2 / ZnO | ZnO O z and Zn B | 6.688 → 6.616 | 7.564 → 7.644 |

All baseline fits had a profile coefficient at a limit. The second fits are
conditional on those profile and cell estimates. These scans have been used
before. This within-scan diagnostic supplies no reference atomic coordinates
or independent displacement measurements. Training Rwp decreased in every
case. Prediction improved in only one. Structural releases remain opt-in.

Independent Cartesian signed-index summation for the ten COD-derived models
used 1611 grouped lines and the same imported atoms and scattering tables.
The maximum relative discrepancy with the powder path was 1.03e-13 or less
using the documented floor for extinct lines. Separate synthetic tests cover
hexagonal restrictions, a general monoclinic tensor, special positions,
unidentifiable origin and scale, two and three occupants, vacancy balances,
covariance propagation, and the path from the Qt editor through a saved tab
and new structural CIF. The exact K/Ta/Nb/O recovery is a consistency check
with the same forward model, not an experimental composition measurement.

The 8 IUCr free-profile runs reproduced a9 (mean absolute phase error 0.727
percentage points). All 40 Dara runs completed. Treating the supplied full
tensors affected 12 scans containing MnCO3 or Li2CO3. Their error changed
from 3.764 to 3.742 points and the overall error from 4.147 to 4.140.
Median Rwp was 5.902%. In 28 scans a parameter hit a limit. The 14 scans
containing NiO still overestimated its fraction by 6.161 points on average.
The area method returned fractions on only 15 of 40 scans, with mean error
9.238 points on those scans. These comparisons use known phase lists.
The NIST transfer, opXRD axis audit, peak lists and cubic indexing checks
matched a9. In HKUST-A the 19 accepted structural checks matched a9.
Patterns 7 and 13 are now rejected because their expanded input labels
place multiple fully occupied species on the same site, with totals up to
2 and 4 respectively. No missing proportions were inferred.

## Instrument and broadening checks in 3.0.5a9

The checks use an external [NIST SRM 660c dataset](https://doi.org/10.18434/mds2-2315),
version 1.0.1. Download the [certification archive](https://data.nist.gov/od/ds/mds2-2315/srm_660c_cifs_20201029_081700.zip)
outside the source tree. The tool verifies its published SHA-256 digest.
See the [NIST licence](https://www.nist.gov/open/license), the
[certification paper](https://doi.org/10.1017/S0885715620000068)
and the [certificate](https://tsapps.nist.gov/srmext/certificates/660c.pdf).

```sh
python -m tools.validate_660c /path/to/srm_660c_cifs_20201029_081700.zip --cell 4.156826
```

The check uses twenty LaB6 measurements, 5332 points in 24 angular windows
each, from 20.300° to 150.908°. Only the measured block and its point weights
enter the fit. Use one fixed cubic cell (Pm-3m), the Cu Kα doublet preset,
a graphite monochromator angle of 26.6°, fifth-degree background and Pawley
amplitudes. The certificate gives a at 22.5 ℃. The files list a specimen
temperature of 20.85 ℃. No thermal adjustment is applied. These measurements
contributed to the certification itself. This is a relative profile comparison
within one instrument, with no claim of independent metrological accuracy.

For each numeric identifier from 100 through 1000, fit the a scan in
calibration mode, then keep the instrument fixed on the b scan. Only
displacement, amplitudes and background can change on b. Compare the split
Voigt with [FCJ](https://doi.org/10.1107/S0021889894004218) using a single
ratio S/L = H/L initially set to 0.02. The two fits use equal numbers of
free nonlinear parameters. The pairing is a validation convention.

| Profile | Median calibration Rwp | Median transfer Rwp | Calibration fits at a bound |
|---|---:|---:|---:|
| Split | 15.20% | 15.18% | 1/10 |
| FCJ | 9.58% | 9.69% | 5/10 |

All twenty transfers converged. FCJ reduced Rwp on nine b scans. On 900b
it increased from 12.249% to 12.367%. The axial ratio on 900a was smaller
than its standard uncertainty. U hit its lower bound for five other FCJ
calibrations. In a preliminary comparison with the individual cell edges
reported in each file, the two median transfer values were 14.60% and
9.87%. The common-cell calculation above removes those individual inputs.
Neither calculation recovers independently measured slit dimensions.

The numerical tests compare FCJ to direct axial integration on both sides
of 90°. They check the [Stephens](https://doi.org/10.1107/S0021889898006001)
basis for nine space groups and fit an independently broadened cubic pattern
including coincident 511 and 333 families. A two-phase synthetic test with
a fixed instrument recovers 68.08 and 142.21 nm for 68 and 142 nm and
0.000602 and 0.001400 for strains of 0.0006 and 0.0014. The comparison
generator uses full Voigt tails while the fit tapers distant tails.
These are numerical checks. The mixtures below have no independently
calibrated instrumental response with certified size and strain.

All 48 automatic fits in the next section were repeated in free mode.
After excluding the two new zero-valued FCJ fields, the numerical records
matched 3.0.5a8. The area checks, opXRD audit, CNRS and HKUST-A processing
and the six cubic indexing checks also matched. No profiles were transferred
between the NIST and mixture instruments.

## Quantitative checks in 3.0.5a8

**Scope.** The inputs are external. The program was given the constituent
phases. No weights, reference refinements or material-specific multipliers
entered the fit. Each scan contributes its own mean absolute error across
its modelled phases, in percentage points of mass fraction. The table
averages those errors over scans. The 40 Dara files represent 20 separate
preparations with two exposures each. Both partitions have already been
examined. This comparison measures repeatability on known data.

| Set | Scans | Two-step MAE | Automatic MAE | Automatic median Rwp | Automatic fits at a bound |
|---|---:|---:|---:|---:|---:|
| IUCr 1a–1h | 8 | 0.725 | 0.727 | 10.79% | 1 |
| Dara development | 32 | 4.649 | 4.463 | 5.28% | 21 |
| Dara previously reserved | 8 | 2.902 | 2.882 | 8.49% | 7 |
| Dara combined | 40 | 4.299 | 4.147 | 5.90% | 28 |

Use the [external setup](#whole-pattern-checks-in-305a6) below. From the
repository root run these commands with an external path in place of DATA.

```sh
python -m tools.validate_mixtures DATA iucr --automatic
python -m tools.validate_mixtures DATA dara --automatic
python -m tools.validate_mixtures DATA dara --automatic --final
python -m tools.check_powder_intensities DATA/cif/4329323.cif DATA/cif/LaOH.cif
```

Replace `--automatic` with `--whole` for the two-step control. The automatic
checks used the same starting instrument, Cu doublet, eighth-degree background,
monochromator setting and 60 evaluations per step as the control. No slit,
microabsorption, texture or sample broadening correction was enabled. The
[automatic sequence](POWDER_REFINEMENT.md#automatic-sequence) completed
all six steps on all 48 scans. Median Rwp on Dara fell from 6.38% to 5.90%.
The composition error fell on 27 scans and on 13 of the 20 preparations
after averaging the two exposures. Average absolute change in phase
percentages between 2 and 8 minutes was 0.263 points. A reproducible fit
can still have a large systematic error.

**Widths.** V was fixed at zero in the two-step control. Allowing U and V
to move together gave negative V in 39/40 automatic fits. U reached its
lower bound on 1 scan, down from 28. Y reached it on 27 scans, down from
38. A negative V permits a width minimum. It does not establish a unique
instrument response. Releasing V only after the control had already reached
its bounds hit a 45-evaluation limit in four trials. In a separate test,
fixing U and Y at zero with V fixed at zero left just one boundary hit but
gave a mean error of 4.256. Adding displacement to zero gave strong
correlations on all 40 scans and a mean error of 4.330. The symmetric
profile gave 4.305. These are sensitivity tests, with no change to presets.

**Structure and absolute intensities.** The ten [COD models](#external-data-and-attribution)
have expanded cell contents matching stoichiometry and Z, including the
documented H site in the temporary La(OH)3 model. The site occupancies
are one. Model B values are zero for every site of Bi2O3, TiO2 and La(OH)3.
Filling those zero entries with 0.5 Å^2 as a sensitivity check on the 26
affected scans changed MAE from 3.726 to 3.438 but increased mean Rwp from
6.27% to 6.46%. This value was not adopted.

The independent checker constructs the reciprocal basis by cross products,
sums complex amplitudes for all signed hkl, then groups by 2θ rounded to
seven decimal places. It shares the expanded atoms, atomic tables and
wavelengths with the program. It uses no generated reflection list,
symmetry filter, normalized intensities or fitted scales. For both Cu lines
between 20° and 96°, 1,611 resolved line sums agreed to better than
2 × 10^(-13) relative error. A floor of 10^(-12) of the strongest line per
phase and wavelength handles rounded special positions. Two ZnO residues
near 10^(-8) in absolute units dropped below 2 × 10^(-27) when the two
fractional coordinates were written with 16 digits. This arithmetic check
cannot certify that a chosen CIF represents the powder in the holder.

**NiO and preparation.** The mean signed NiO error over 14 scans changed
from +6.499 to +6.210 points. An independent comparison with the authors'
known-phase fits in [Fei et al., supplement S6](https://doi.org/10.1021/acs.chemmater.5c02820.s001)
gave +4.778 points for those published fits using the same mass labels.
Their overall MAE from 40 figure legends was 3.255. Their ICSD models
differ from the COD models here. The labels in the filenames were
normalized by their sum. Published fit results were used only for separate scoring.

For V2O5/NiO the mass labels give 60.034% NiO. On the 8-minute scan the
published known-phase fit gave 70.32% and the automatic run here gave
73.53%. The latter was also repeated through the Qt tab and recovered
from a saved project. A low Rwp does not resolve this discrepancy.

Additional trials started from the two-step fit. A rhombohedral R-3m:H
NiO model with Ni at the origin and O at (0, 0, 1/2), using the 1,500 nm
row in [Mironova-Ulmane et al., Table 1](https://dragon.lv/oxidephys/papers/ak147.pdf),
retained the original thermal factors and raised signed bias to +6.817.
Independent effective Cauchy size terms with X fixed to zero gave +5.614.
Releasing March factors on the noncubic partners gave +6.994. The
fourth-order V2O5 texture test below reproduced the previous result. These
are separate trials. The width terms cannot be interpreted as measured
particle diameters. Using the reported XRDML doublet wavelengths with
dispersion held at the preset Cu lines changed MAE on these 14 scans by
less than 0.001 point.

[Fei et al., S1](https://doi.org/10.1021/acs.chemmater.5c02820.s001) describe
wet milling with zirconia media followed by drying, and a spinning sample.
The 13 mm mask gives no specimen length along the beam. A hypothetical
length of 10 mm with the reported radius of 145 mm and 1° slit changed
the two-step MAE to 3.770. It is not a measured correction.

For a separate particle sensitivity test, linear photoabsorption was
estimated from the existing EPDL97 f″ at Cu Kα1 using
μ = 2 r_e λ sum(occupancy × f″) / V, with lengths in Å and conversion by
10^8 to 1/cm. See the [X-Ray Data Booklet](https://amo-csd.lbl.gov/downloads/xraydatabooklet.pdf#page=75).
Applying the existing spherical correction to the same control fractions
at common assumed diameters 0.1, 1 and 5 µm gave MAE of 4.261, 3.911 and
4.040. The signed Bi2O3 error changed from −9.840 to +3.830 at 5 µm, where
μD was about 0.97. Particle sizes for these mixtures are unknown. No
automatic correction was enabled. The earlier IUCr particle sensitivity
test also reproduced its increase in MAE.

The opXRD audit, background and peak-search subsets, HKUST-A structure and
indexing checks and area-based mixture checks reproduced their earlier
output. The external data, results from other programs and temporary
alternative structures are excluded from the distribution.

## Physical checks in 3.0.5a7

Independent checks in `tests/test_whole_pattern.py` cover an analytic complex
Friedel pair, isotope-independent occupancy and B damping, centring extinctions,
a six-vector cubic family, monochromator polarization, March weights, a split
unit-area Voigt, U/V/W/X/Y recovery, and a plate with a known angular span.
The displacement and zero test separates the two terms in a synthetic pattern
and detects their large correlation. Mixture tests include nearly coincident
structures, identical phases, propagation of linked occupancies, mass/volume
changes and the spherical contrast correction. At vanishing contrast the
derivative of τ with respect to (μ_i − μ_mix)D equals −3/4. The integration
passes this test. Symmetry tests check one cubic and five orthorhombic harmonic
columns through degree four. A cubic powder with March r = 1 loses rank when
r is released. The tests verify that it returns no misleading uncertainty.

The old recipe was run again for all 48 independent measurement files in the
[mixture checks](#whole-pattern-checks-in-305a6) below. All emitted per-file
records matched 3.0.5a6. For Dara each specimen has two exposures, so the 40
files represent 20 different preparations. The reserved partition is a
repeatability check here, having already been examined in 3.0.5a6.

| Same default recipe | Scans | Mean absolute error in percentage points | Median Rwp | Fits at a bound |
|---|---:|---:|---:|---:|
| IUCr 1a–1h | 8 | 0.725 | 10.83% | 3 |
| Dara development | 32 | 4.649 | 5.56% | 32 |
| Dara previously reserved | 8 | 2.902 | 8.90% | 8 |

**Particle size sensitivity.** For a separate run of the eight IUCr files,
use the same two-stage recipe in `tools.validate_mixtures.whole`. For each
source phase compute the density in g/cm^3 as cell mass in u divided by
cell volume in Å^3 times 1.6605390666. Multiply the Cu mass absorption
coefficient in Table 3 of [Madsen et al.](https://doi.org/10.1107/S0021889801007476)
by this density. Supply the product as `Phase.mu_cm` and the particle diameter
from Table 16, replicate 4, as `Phase.diameter_um`. Do this in the same phase
order at both stages. All eight fits warned about coarse particles. The mean
absolute error increased from 0.725 to 1.564 percentage points. The profiles
and Rwp were unchanged by design. Neither coherent length nor a diameter
selected by minimizing error against the targets is a suitable substitute for
independently determined particle sizes.

**Texture sensitivity.** For the binary V2O5/NiO scans at nominal 39.966%
V2O5, take the second stage solution, replace the V2O5 phase with one using
`harmonic_order=4`, remove its March parameter and release the five invariant
`p0.H*` parameters along with the second-stage variables. Keep the same
Chebyshev degree, weights, lines and bounds. At 2 minutes, Rwp fell from
3.288% to 3.033% and the estimate moved from 26.986% to 27.621%. At 8 minutes,
Rwp fell from 2.984% to 2.808% and V2O5 changed from 25.800% to 27.724%.
Both runs hit the lower bound on Y. A better residual alone does not validate
the fractions. The source of this discrepancy has not been established.

**End-to-end checks.** The 8-minute mixture was loaded through the native Qt
Viewer and transferred to the new tab. Both stages and their history reloaded
from a project. Repeat runs of the 21 HKUST-A structure fits, the six cubic
indexing trials and the 29 reserved searches (21 HKUST-A and 8 Dara) matched
the prior records. Only one of the six indexing trials reached Rietveld with a
supplied atomic basis. The [data citations and COD records](#whole-pattern-checks-in-305a6)
below apply to these reruns. No reference patterns or external CIF downloads
are bundled.

Tab tests cover transfer, cell-to-CIF attachment, working on another page
during a fit, replacement during a job, independent drafts and radiation,
restoring a result and rejecting inconsistent references. A project saved
with 3.0.5a6 opens with an empty Rietveld tab. A 3.0.5a7 project containing a
fit was saved through 3.0.5a6, then reloaded in 3.0.5a7 with draft and result
intact. See [the guide](POWDER_REFINEMENT.md) for units and assumptions.

## 3.0.4 release checks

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


## Quantitative phase analysis prototype (3.0.5 alpha, not in the interface)

Scales from Do Fit areas of assigned Kα1 peaks, Hill–Howard fractions,
IUCr CPD round-robin data (column files), structures from the round robin's
`strucs.txt`, 20–140° 2θ fitted in 20° segments, graphite monochromator
(2θ_M = 26.57°). Reproduce with `XRD_QARR_DIR=<folder> pytest
tests/test_qpa_iucr.py -s`.

Intensities with f₀ + f′ + i f″ (EPDL97, 3.0.5a4); in brackets, f₀ only (3.0.5a3).

| Sample | Phase | Weighed wt% | Found wt% | Difference | Reflections |
|---|---|---:|---:|---:|---:|
| 1b | corundum | 94.31 | 94.39 ± 0.14 | +0.08 (+0.28) | 27 |
| 1b | fluorite | 4.33 | 4.17 ± 0.13 | −0.16 (−0.10) | 9 |
| 1b | zincite | 1.36 | 1.45 ± 0.05 | +0.09 (−0.19) | 12 |
| 1g | corundum | 31.37 | 34.75 ± 0.68 | +3.38 (+5.29) | 22 |
| 1g | fluorite | 34.42 | 31.68 ± 0.46 | −2.74 (+1.45) | 11 |
| 1g | zincite | 34.21 | 33.57 ± 0.43 | −0.64 (−6.74) | 21 |

- 1b: the 120–140° segment did not converge in Do Fit and was left out.
- 1g: with f′ and f″ the 40–60° segment did not converge in Do Fit and was
  left out (the seeds above 5 σ changed with the intensities), so fewer
  reflections were used than with f₀ only. The zincite bias is mostly gone;
  the zincite residuals still fall with angle and its strong 002 and 101
  peaks stand above the fit: preferred orientation or particle statistics
  of the unspun sample, or microabsorption, none of which the method models.
- Using Kα1 + Kα2 pair areas against Kα1 + Kα2 intensities kept more
  low-angle reflections and lowered χ² for 1b (+0.31, −0.26, −0.05 wt%), but
  did not remove the 1g bias.
- A synthetic 1g-like mixture through the same steps is recovered within
  3 σ (`test_synthetic_mixture_through_do_fit`).
- 1g with the Kα2 doublet model (3.0.5a4, Kα2 as linked lines with area
  ratio 0.5 instead of free components): every segment converges, the
  40–60° one included. Corundum 33.28 ± 0.12 (+1.91, 28 reflections),
  fluorite 33.48 ± 0.09 (−0.94, 15), zincite 33.24 ± 0.08 (−0.97, 22). The
  standard errors are about five times smaller than with free Kα2 lines; the
  differences still exceed them, so they understate the error of the method.
  The linked-area baseline can now be rerun with the external validation tool.


## Development build 3.0.5a5

### Calculated pole figure rotation

The table compares the source build 3.0.5a4 with 3.0.5a5 on the same Linux
machine with Qt offscreen. Each cubic phase contains 128 reflections.
Both layers rotate together in the two-phase run. Measurements include the
drag update and synchronous preview preparation. They exclude screen
presentation, the linked 3D view and final annotation layout on release.
Each cell reports the median and 95th percentile of 30 frames in milliseconds
after three warm-up frames. Run `python tools/benchmark_pole_rotation.py`
from the project root to repeat the measurement.

| Phases | hkl labels | 3.0.5a4 median / p95 | 3.0.5a5 median / p95 |
| --- | --- | ---: | ---: |
| 1 | Off | 24.16 / 25.27 | 1.60 / 1.83 |
| 1 | On | 46.02 / 56.92 | 1.64 / 1.80 |
| 2 | Off | 27.90 / 29.25 | 2.92 / 3.59 |
| 2 | On | 53.58 / 57.82 | 2.89 / 3.03 |

The Qt tests check marker and grid identity, annotation visibility, context
menus, right-button panning and the final pointer position. The geometry tests
cover both projections, signed normals, zone axes and degenerate gestures.
Export tests write PNG, SVG and PDF and check the trace colour in the SVG.

### Save compatibility

The unmodified 3.0.5a4 code wrote a schema 7 project and four separate tabs
from the shared project fixture. The new reader opened each file, wrote
schema 8 and reopened it with the same document and workspace identities.
Regression tests also exercise optional extension data, a foreign source,
an unknown tab, protected references, results and mandatory feature rejection.

## Whole-pattern checks in 3.0.5a6

The [refinement guide](POWDER_REFINEMENT.md) defines the model, controls and
method references. The implementation uses XRD Combine's own services and
existing numerical dependencies. Only data and published descriptions were
used from external research projects. All newly acquired measurements and
reference models remained outside this source tree. No downloads occur
during application use or ordinary tests.

The full Linux run passed **1016 tests and 94 subtests** with both optional
data paths configured. One 3D preview test skipped because Qt offscreen could
not create an OpenGL context. Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1,
PySide6-Essentials 6.12.1, PyQtGraph 0.14.0, spglib 2.8.0 and unit-cell-gui
0.3.2 were used. This is a source build. No Windows or macOS build was tested.

### Background, peak finding and spectral assignment

A count simulation independent of the fitting profiles used eight lines, a
curved background, Poisson noise with seed 128, steps of 0.01° and 0.04°,
linked Kα2 at half area, and either zero or 15% Kβ. In all four runs,
mean absolute background errors were below six counts initially and two
after joint fitting. All eight primary centres were within 0.005°, each
area within 2.5%, and the number of Kβ tags was correct. Separate regressions
cover conflicting parent candidates and coincident wavelengths. The stronger
child check now precedes matching. The background algorithm was unchanged.
A separate structural fit with Kα1, Kα2 and an explicitly configured 8% Kβ
line recovered one common phase scale with Rwp below 1e-8.

The raw opXRD audit checked all **92,552** records, of which 352 had duplicate
or decreasing coordinates and six had constant intensities. 92,194 passed
these basic checks. The eight rejected CNRS scans all had repeated positions.
No sorting, averaging of duplicate points or synthetic jitter was used to
pass the audit. The following smaller cohorts went through both background
estimators and whole-scan peak search.

| Series | Input | Valid axis | Finite backgrounds | Peak candidates |
|---|---:|---:|---:|---:|
| CNRS, opXRD | 1052 | 1044 | 1044 | 79,206 |
| HKUST-A, opXRD, reserved | 21 | 21 | 21 | 527 |
| Dara development | 32 | 32 | 32 | 1330 |
| Dara reserved | 8 | 8 | 8 | 349 |

All returned candidates were in range and had positive finite areas and
widths. This tests numerical behaviour only. The files do not provide
pointwise true backgrounds, complete peak labels or residual Kβ intensities.
The controlled simulation tests accuracy for those quantities. Dara searches
used the recorded Kα wavelengths 1.540598 and 1.544426 Å, weight ratio 0.5.
The opXRD search used no imposed doublet. No mass fraction was inferred from
any peak count.

### Indexing and the two entry points

The [indexing methods and literature tests](INDEXING.md) were kept unchanged.
An independent synthetic cubic peak list and a second list from the measured
points of a synthetic profile both recovered the target 5 Å cell within
0.002 Å using Boultif–Louër. The chain includes cell least squares, Pawley,
transfer to a compatible CIF, and Rietveld. The final synthetic Rwp was below
1e-6. Incompatible cell transfer is tested separately.

For the six single-phase cubic-metric records of HKUST-A, the crystal system
was supplied. The search used all detected centres with uncertainty equal to
the larger of 0.03° and half the median step, Cu Kα1 and default cubic
Boultif–Louër limits. Three records had fewer than the required eight peaks.
Two searches returned no candidates. The 16.96 Å model in record 1 is outside
the default 2500 Å^3 volume limit in its labelled conventional cell.
Record 4 returned one candidate from nine centres. Its conventional edge
differed by 0.030% from the label. The default P setting was retained.
This establishes a metric match only and does not establish centring.

For that record, Pawley gave Rwp 13.32%. The external expanded atomic basis
was reduced under the candidate setting only after checking that re-expansion
reproduced the supplied sites. Rietveld gave Rwp 15.60% and a = 6.12378 Å
with a bound warning. This step used a known structure. It did not solve
the atomic positions from indexing. The other five records remain unsuccessful
in this end-to-end trial.

A separate known-structure check of all 21 HKUST-A scans used the supplied
expanded sites in P1, with labels stripped of charge suffixes, fixed metrics,
no refined atomic variables, background degree 5 and variable zero, W, X, U.
All 21 fits converged, 17 reached a bound and median Rwp was 28.65%.
The labels list 1.54439 and 1.54056 Å in that order. The test used the
program's Cu Kα1/Kα2 preset with the shorter line stronger. This was an
explicit instrument assumption. The four mixtures lack independent weighed
fractions. No quantitative accuracy is claimed for this series.

### Weighed mixtures

Both methods received the same **known phase list** for each scan. The area
baseline seeds reflections from CIFs, merges overlaps, runs the existing
Do Fit with linked Kα2 in nominal 20° segments with a 1° overlap and uses
the assigned Kα1 areas. It can skip failed segments. The whole-pattern fit
uses the measured points directly. Neither quantitative comparison is an
automatic phase identification test.

For each scan, MAE is the arithmetic mean of the absolute mass-fraction
errors across its phases, in percentage points. The table averages those
values equally by scan. Two exposures of one specimen stay in the same set.
Only the two central error columns compare identical successful scans.

| Set | Area results | Whole results | Area MAE on common scans | Whole MAE on common scans | Whole MAE on all scans | Median whole Rwp |
|---|---:|---:|---:|---:|---:|---:|
| IUCr 1a–1h | 8/8 | 8/8 | 0.835 | 0.725 | 0.725 | 10.83% |
| Dara development, 16 specimens | 11/32 | 32/32 | 9.259 | 4.834 | 4.649 | 5.56% |
| Dara reserved, 4 specimens | 4/8 | 8/8 | 9.058 | 2.641 | 2.902 | 8.90% |

The area baseline skipped 3, 67 and 16 segments respectively. Only 6, 3 and
2 returned results respectively without any skipped segments. Whole-pattern
MAE improved on 6/8, 7/11 and 4/4 common scans. Both full-profile stages
converged on each of the 48 measurements. The exposure pairs are correlated.
The reserved set contains just four independent specimens.

Both series used the Cu Kα1/Kα2 preset (1.54056 and 1.54443 Å, weights 1
and 0.5) and the existing preset-specific dispersion tables. The nonlinear
fit used a Chebyshev background of degree 8, nonnegative scales, fixed atoms,
a first stage varying zero, W, X, U and independent cell parameters, and a
second stage also varying asymmetry and Y. The limit was 60 nonlinear
evaluations per stage. The IUCr run used the default instrument and graphite
monochromator at 26.57° over 20–140°. Dara used the complete scan, no
monochromator term, initial U = 0.023, W = 0.019 and X = 0.06. The fits
used no preferred-orientation, size, strain or microabsorption adjustments.

| IUCr | Area MAE | Whole MAE | Whole Rwp | GoF | At bound |
|---|---:|---:|---:|---:|---|
| 1a | 0.036 | 0.099 | 14.47% | 1.253 | — |
| 1b | 0.136 | 0.177 | 11.25% | 1.278 | — |
| 1c | 0.373 | 0.308 | 8.80% | 1.357 | U |
| 1d | 0.837 | 0.804 | 11.50% | 1.239 | — |
| 1e | 1.482 | 1.316 | 10.84% | 1.180 | — |
| 1f | 1.212 | 1.044 | 9.76% | 1.283 | U |
| 1g | 1.274 | 1.060 | 10.42% | 1.198 | U |
| 1h | 1.330 | 0.992 | 10.81% | 1.227 | — |

The 1g test and the historical differences above now use the column order
from Madsen et al., Table 1. The CPD web table places zincite before fluorite.
Earlier tests transposed their targets. Correcting them did not change fitted
values. The new two-stage fit gave corundum 32.960%, fluorite 33.606% and
zincite 33.434%. The largest single IUCr absolute error was 1.979 points
on sample 1e.

An independent branch from stage one of 1g varied Al1 z and O1 x in corundum
and O1 z in zincite, leaving Zn1 z fixed. Rwp changed from 11.525% to 11.509%.
This small improvement alone cannot validate the refined coordinates.
Holding first-stage geometry fixed, 96 free intensity groups gave Rwp
10.775% with Pawley and 11.176% with Le Bail. Both had strong correlations.
Pawley also had amplitudes on the lower bound.

All 40 Dara profile fits reached at least one lower bound. In all eight
reserved scans both U and Y reached a bound. The largest reserved phase
error was 6.403 points for La(OH)3 in a ternary mixture. For the development
set the largest error was 14.166 points in the 8-minute V2O5/NiO scan at
Rwp 2.984%. In a separate diagnostic, freeing only the additional V2O5
March coefficient along (0 0 1) lowered Rwp to 2.875% while raising the
absolute error to 14.721 points. The same trend occurred at 2 minutes
(12.980 to 13.799 points). This diagnostic was excluded from the comparison.
The cause of the bias is unresolved. The default profile and structural
models require further validation before routine quantitative use.

### Reproduce offline

Use a folder outside the repository. Supply `opxrd.zip` at its root,
40 original XRDML files directly in `dara/`, the 8 `cpd-1?.prn` column files
in `iucr/`, and `iucr/weighed.json` as a mapping from 1a through 1h to the
three numbers on each Weighed row of Madsen et al., Table 1, in printed order
(corundum, fluorite, zincite). Use the printed rounded values unchanged.
In `cif/`, use the COD accession as the filename with suffix .cif.
For La(OH)3 create the separate working copy described below.
The scripts read these inputs and write JSON lines to standard output.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen
export XRD_QARR_DIR="$DATA/iucr" XRD_XRAYLIB_DIR="$DATA/xrddeps"
python -m pytest -q -rs
python -m tools.validate_powder "$DATA" --audit
python -m tools.validate_powder "$DATA" --final --audit
python -m tools.validate_powder "$DATA" --cnrs 1052
python -m tools.validate_powder "$DATA" --final
python -m tools.validate_hkust "$DATA"
python -m tools.validate_hkust "$DATA" --structure
for series in iucr dara; do
    python -m tools.validate_mixtures "$DATA" "$series"
    python -m tools.validate_mixtures "$DATA" "$series" --whole
done
python -m tools.validate_mixtures "$DATA" dara --final
python -m tools.validate_mixtures "$DATA" dara --whole --final
```

Set DATA to the external directory before running. The optional dispersion
test needs the numerical tables fi.dat and fii.dat in xrddeps as documented
in the existing anomalous-dispersion tests. Unset the two XRD variables for
ordinary offline testing without external inputs. For Dara, remove the
exposure suffix beginning with `--` from each file stem. Sort the UTF-8
specimen keys by SHA-256 separately for binary and ternary samples. Reserve
the first two of each. Obtain the targets from the encoded masses in the
filename normalized to 100%. The split never separates exposure pairs.
The separate HKUST-A group was reserved for input and exploratory model checks.

Input fingerprints below are SHA-256 of concatenated binary SHA-256 digests of
each file in ascending filename order. No reference data are embedded.

| Batch | Digest |
|---|---|
| 40 XRDML | `f8fad5f6a16483d15998f5aae3e27b0fcd46338cafa7485eca9d3ba52e90cc7b` |
| 8 PRN | `0618025363b2518ecbd693e738182be537efa51068d87bf2c6b04572cb6bcffe` |
| 10 original COD CIFs | `7ca4b886168c3af1eedbc1bcbd4cc908b17aa0055dd0d5a3135eed2ad99c0c60` |

### External data and attribution

- D. Hollarek et al., [opXRD, Advanced Intelligent Discovery (2025)](https://doi.org/10.1002/aidi.202500044).
  [opXRD v11, Zenodo](https://doi.org/10.5281/zenodo.15298026),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The source ZIP MD5 was `e8e9800a8ecd2b7f01a764fdf77d5c53`.
  Uses include an archive audit, CNRS and HKUST-A search and temporary
  structural conversion of HKUST-A labels, including data contributed by
  Tong-yi Zhang. The reported summaries and fits were computed here.
- Y. Fei et al., [Dara, Chemistry of Materials 38 (2026), 1364–1376](https://doi.org/10.1021/acs.chemmater.5c02820).
  [Supplementary data, Zenodo](https://doi.org/10.5281/zenodo.17410051).
  Measurements came from the
  [precursor mixture data at revision 1fd9bed](https://github.com/CederGroupHub/dara/tree/1fd9bed26798072f9aa1e7356dcb9bca44a5dbae/dataset/precursor_mixture).
  The XRDML files and their specimen identifiers were used, with independently
  selected COD models. No Dara program was used. For the 3.0.5a8 comparison only, the
  [supplementary information](https://doi.org/10.1021/acs.chemmater.5c02820.s001)
  ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), S1, S6)
  provided instrument details and independent known-phase results for scoring.
  This project provides original statistical summaries without reproducing
  the supplement or its figures.
- I. C. Madsen, N. V. Y. Scarlett, L. M. D. Cranswick & T. Lwin,
  [IUCr CPD round robin, J. Appl. Cryst. 34 (2001), 409–426](https://doi.org/10.1107/S0021889801007476),
  Table 1, [official data page](https://www.iucr.org/what-we-do/digital-standards/data/datasets/qarr/data)
  and [CPD results](https://www.iucr.org/__data/iucr/powder/QARR/results.htm).
  The column files were obtained from this
  [data mirror](https://github.com/yue-here/rietx/tree/d49eaadb9b82861d5a6520888f7d666ca2041c70/tests/data/qarr).
  The application used the existing synthetic-test structure definitions
  in `tests/qpa_pipeline.py`, which cite the original round-robin structures.
- [Crystallography Open Database](https://www.crystallography.net/cod/).
  The following research records were used to model the named Dara phases.
  Structural choices represent one model per phase and do not establish the
  precise structure of each material in the mixtures.

| Phase | COD record | Original publication |
|---|---|---|
| NiO | [4329323](https://www.crystallography.net/cod/4329323.html) | [Malingowski et al. (2012)](https://doi.org/10.1021/ic202715c) |
| V2O5 | [2020756](https://www.crystallography.net/cod/2020756.html) | [Enjalbert & Galy (1986)](https://doi.org/10.1107/S0108270186091825) |
| La(OH)3 | [4031381](https://www.crystallography.net/cod/4031381.html) | [Beall, Milligan & Wolcott (1977)](https://doi.org/10.1016/0022-1902(77)80434-X) |
| MnCO3 | [2101387](https://www.crystallography.net/cod/2101387.html) | [Maslen et al. (1995)](https://doi.org/10.1107/S0108768195006434) |
| Bi2O3 | [1526458](https://www.crystallography.net/cod/1526458.html) | [Ivanov et al. (2001)](https://doi.org/10.1154/1.1401200) |
| Li2CO3 | [9008283](https://www.crystallography.net/cod/9008283.html) | [Effenberger & Zemann (1979)](https://doi.org/10.1524/zkri.1979.150.1-4.133) |
| TiO2, anatase | [7206075](https://www.crystallography.net/cod/7206075.html) | [Rezaee et al. (2011)](https://doi.org/10.1039/C1CE05185G) |
| ZnO | [2300450](https://www.crystallography.net/cod/2300450.html) | [Schreyer et al. (2014)](https://doi.org/10.1107/S1600576714003379) |
| In2O3 | [2310009](https://www.crystallography.net/cod/2310009.html) | [Marezio (1966)](https://doi.org/10.1107/S0365110X66001749) |
| ZrO2 | [2300296](https://www.crystallography.net/cod/2300296.html) | [Suzuki-Muresan et al. (2010)](https://doi.org/10.1107/S0021889810032358) |

COD 4031381 lacks the H atom in its site loop. For the external working copy
`LaOH.cif` the La and O sites were retained and the H site was added from
[M. Méndez Málaga, Universitat Rovira i Virgili, T.186-2013, Table 5.3](https://repositori.urv.cat/repositori/getDocument/TDX%3A1158?ds=Memoria&mime=application%2Fpdf#page=160).
Use full occupancy and zero Uiso as an assumed value. This modification supplies
the hydrogen contribution to the cell mass and scattering and is a source of
model uncertainty. The deposited CIF itself was left unchanged.
