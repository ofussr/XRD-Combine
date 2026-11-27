# Powder pattern indexing

Status: 3.0.3. The Boultif–Louër method is implemented from the papers of
Boultif & Louër (1991, 2004), with an a-priori zero-shift estimate after
Dong et al. (1999); Louër & Louër (1972) is the origin of the dichotomy method,
but no code was written from that paper. The Visser method is implemented from
Visser (1969) (section 8). Both implementations are independent: the authors'
programs (DICVOL, ITO and others) and their source code were not used.
This document describes the expected behaviour; the tests in
`tests/test_indexing_boultif_louer.py`, `tests/test_indexing_lattice.py`,
`tests/test_indexing_common.py`, `tests/test_indexing_visser.py`,
`tests/test_indexing_errors.py` and
`tests/test_indexing_qt.py` check exactly this.

## 1. Where and how

Indexing is available by default: **Detected peaks… > Index cell…** in the
Viewer. The *Toggle indexation* setting from 3.0.2 is ignored. The
button is enabled when the measurement has primary peaks and no Do Fit is
running. The window receives the primary peaks as the peak table shows them
(including a correction preview that is not applied yet). Kα2 and Kβ
companions are not passed. The axis must be 2θ or d; the wavelength comes from
the radiation of the Viewer instance that owns the peak table.

In the window:

- **Peaks and settings** contains the parameters, the input peak table,
  correction information, method notes and bibliography. Settings scroll on
  short windows; their divider with the peak table can be dragged.
- **Candidates** contains only the candidate and reflection tables. Drag
  their divider to give either table more space; the search settings do not
  take space from the results. **Diagnostics** is a separate tab.

- **Method** — Boultif–Louër (default) or Visser.
- **λ** — for radiation with a Kα1/Kα2 doublet the window offers Kα1, the
  weighted mean Kα (Cu: (1.54056 + 0.5·1.54443)/1.5 = 1.54185 Å) or a value of
  your own (section 5).
- **Position tolerance** — the largest accepted difference between observed
  and calculated positions for peaks without a tolerance of their own
  (Boultif & Louër 2004 and Visser 1969: 0.03° 2θ). The **Tolerance** column
  of the peak list sets it for individual peaks.
- **Tolerance from Do Fit errors** — fills that column with
  `max(3σ, 0.01°)`, where σ is the standard error of the peak centre after
  Do Fit (scaled by the correction). Peaks without an error keep the common
  tolerance. 2θ axis only. The 0.01° floor is there because σ does not include
  systematic position errors (sample displacement, asymmetry, Kα2).
- Cell limits: lengths (2.5–25 Å). Boultif–Louër only: volume (2500 Å³),
  monoclinic β (≤ 130°), crystal systems, the number of unindexed lines allowed
  among the search lines (default 0), **Scan every volume shell**, and the
  zero-shift estimate and refinement. Visser has no search settings: indices
  and thresholds are fixed by the paper (section 8).
- While a search runs the status line shows its stage: for Boultif–Louër the
  system, the volume shell, the first-lines hypothesis (triclinic) and the
  number of domains examined; for Visser the zone search, the zone
  combinations and the number of lattices tested. During a run the settings,
  the peak list, **Run**, **Add cell to project…** and **Save report…** are locked; **Cancel**
  (or closing the window) stops the search within a fraction of a second.

Results: the candidate table (system and centring, cell, V, indexed / reviewed
lines, M(N), F(N), zero correction), the line table of the selected candidate
(Qobs, Qcalc, ΔQ = Qobs − Qcalc, hkl, Δ2θ = 2θobs − 2θcalc) and the
**Diagnostics** tab (search status and coverage first, then all settings, the
course of the search by system and shell, deviations from the papers, warnings
and bibliography). Column headers have tooltips with the definitions.
**Add cell to project…** opens the phase editor and preselects a starting
group compatible with the candidate's cell and centring: for example, a
cubic I candidate opens with Im-3m. If the indexing method does not supply
centring, the editor offers a primitive group. The filter follows the
selected group's crystal system and other groups remain available. If the
default would require changing the indexed cell parameters, the group field
starts empty. Indexing does not assign a space group. Accepting the unchanged
cell also transfers its hkl to the peak table. **Save report…** writes a UTF-8 text file with the input peaks,
settings, search coverage, candidates and indexed/unindexed lines of the
selected candidate. A completed run with no candidates can also be exported.

If the measurement, its peaks or the correction change while the window is
open, its results are invalidated: **Run**, **Add cell to project…** and **Save report…** are
disabled and the window asks to be reopened. Removing the measurement from
the Viewer, closing the Viewer tab or the main window closes the indexing
window and stops a running search.

## 2. Boultif–Louër: what is implemented from the papers

The search is a successive dichotomy (the method of Louër & Louër 1972 as
described in the 1991 and 2004 papers): a parameter domain is kept while every
observed line (apart from the allowed number of unindexed ones) falls within
the bounds [Q₋(hkl) − ΔQ, Q₊(hkl) + ΔQ] of some reflection, and is then halved.
Within the given limits a domain is discarded only when it contains no
solution; whether the whole volume range was actually covered is reported
after the run (section 3a).

- **Order of systems** (Boultif & Louër 2004): cubic → tetragonal →
  hexagonal → orthorhombic → monoclinic → triclinic. If a credible solution
  (M ≥ 10) is found in a higher symmetry, the volume limit of the lower ones is
  replaced by the volume of that cell (with a deviation, see section 3).
- **Volume shells of 400 Å³** from the smallest volume: solutions of the
  smallest volume are found first.
- **hkl limits for the triclinic system** (2004): |h|+|k|+|l| < 6 for the
  first five lines and < 9 for the others; 17 hkl hypotheses for the first two
  lines (14 from the 1991 paper and (100,210), (100,2‑10), (100,012) from the
  2004 paper). The other systems have no index limit: every reflection that a
  cell within the length limits can place at or below the last line is
  considered (|h| ≤ a_max·|d*|max), so long axes are indexed.
- **A domain is discarded when two neighbouring (distinguishable) lines can
  only be indexed by the same reflection** (Boultif & Louër 1991). When
  unindexed lines are allowed, such a case uses up that allowance.
- **Unindexed lines** (2004): the given number of search lines may stay
  without an index. The default is 0; the paper warns that this is a remedy
  for single inaccurate lines, not for phase mixtures.
- **Refinement**: least squares on the indexed lines with weights 1/ΔQ and
  iterative reassignment of reflections; optionally together with the zero
  shift (linearisation `Q(2θ+z) ≈ Q(2θ) + z·dQ/d2θ`).
- **Review of all lines** (2004): a solution found from the first N lines
  (usually 20) is refined on all input lines (up to 80); hkl, ΔQ, Δ2θ and the
  unindexed lines are computed for them.
- **Reduced-cell analysis** (2004): solutions are compared by their Niggli
  reduced cell (allowing for axis permutations and signs); a lattice is shown
  once, in its highest-symmetry description. A triclinic cell is reported
  reduced.
- **Zero shift**: estimate before the search from reflection pairs and
  refinement together with the cell (section 4).

## 3. Deviations from the papers

The deviations are made for speed in Python or for correctness, and are
listed in the **Diagnostics** tab.

1. **Q-space parameters for all systems.** Q(hkl) is linear in the
   parameters of the reciprocal metric, so the domain bounds are exact. The
   1991 paper does this for the triclinic system; for the others the papers
   use direct lengths and angle. It is the same set of cells.
2. **Monoclinic cells in the reduced setting of the ac net**:
   a ≤ c, |2a·c| ≤ a², hence β ≤ 120°. Every monoclinic lattice has this
   setting, so no lattice is lost, while repeated descriptions of one lattice
   (with β up to 130°) are not searched. The monoclinic search up to 2500 Å³
   became 3–9 times faster.
3. **Triclinic shells from the bottom up.** The ±30 % window around the
   volume estimate of Smith (1977), where the 1991 paper starts, found a
   supercell first (670 Å³ instead of 335 Å³ on a test) and took minutes;
   searching from the bottom finds the smallest cell in a fraction of a second.
4. **Lower symmetries are searched below the volume of the solution found**,
   not up to it: at the same volume only descriptions of the same lattice in
   lower symmetry are found (on the cubic test about 60 000 such domains in
   the monoclinic system). Subcells (hexagonal → orthorhombic V/2 and so on)
   remain in the search.
5. **Stop after the first shell with a credible solution** (M ≥ 10) in each
   system. In the 2004 paper every system is searched up to the volume limit;
   **Scan every volume shell** (slow) does that.
6. **End of a domain.** A domain is resolved when each line has one possible
   reflection left, or its narrowest one is known within three line
   tolerances; the cell is then obtained by least squares on that assignment.
   The papers perform a fixed number of final dichotomy levels.
7. **Domain budget per system** (2 000 000 per zero hypothesis) bounds the
   time. When it is reached the search is marked incomplete and the volume up
   to which it was complete is reported (smaller volumes are examined first).

Speed-up without changing the result: domains are shrunk by constraint
propagation (if only one reflection can index a line in a domain and no
unindexed lines are left in the allowance, it must index it, and the domain
shrinks to the slab `Q₋ ≤ c·p ≤ Q₊`). Only parameter values without a
solution are removed.

## 3a. What a finished search covered

Each system and zero hypothesis ends in one of three states, shown per run in
**Diagnostics** (`system_runs[].status`, `coverage`):

| State | Meaning |
|---|---|
| `completed` | every volume shell up to the volume limit of that run was searched. The limit is either the setting or, for lower systems, just below a credible higher-symmetry solution (deviation 4); `coverage` says which. |
| `stopped_after_solution` | the run stopped after the first shell with a credible solution (deviation 5). Volumes between `complete_up_to_volume` and the limit were **not** searched. |
| `domain_limit` | the domain budget ran out inside a shell. The run is complete only up to `complete_up_to_volume`. |

The overall `search_status` is the least complete state of all runs
(`domain_limit`, then `stopped_after_solution`, then `completed`);
`status_counts` gives the number of runs in each state.
`exhaustive_search` is true only when every run completed its plan. The
status line says the same in words: the planned search was completed; or it
stopped after a credible solution in the named systems (and **Scan every
volume shell** continues it); or the domain limit stopped it, with the volume
reached for each affected system, and cells beyond those volumes are not
excluded. A cancelled search shows no result and is not reported as complete;
an error shows the error and no result. Visser reports `zone_search` and makes
no completeness claim.

An unexpected reduction or refinement error stops the calculation with an
error message and no result. It is distinct from a successful search that
finds zero candidates. Expected singular or unreducible trial cells are still
rejected individually; cancellation is not converted into a rejected cell.

Finding no candidate in an incomplete search is not evidence that no cell
exists. Even a completed plan covers only its limits (lengths, volume,
β, systems, tolerances, the allowed number of unindexed lines).

## 4. Zero shift

- **Estimate before the search** (Dong, Wu & Chen 1999): two lines with
  d = m·d′ (m integer) give the correction
  `2θz = 2·arctan[(sin θ′ − m sin θ)/(m cos θ − cos θ′)]`, which is added to
  the observed 2θ. Pairs are taken among all lines with an integer ratio of
  d-spacings and a correction inside the window (0.20°); lines below 10° 2θ
  are not used; at least three pairs are needed. Pairs are split by the sign
  of the correction (Boultif & Louër 2004): a category is accepted if it has
  at least two more pairs, otherwise the search is run for both mean
  corrections. If the means of the two categories differ by less than the
  line tolerance, this is one small shift and the common mean is used (our
  rule). On the Bi-2201 example of the paper (12 00l lines) the same 12 pairs
  and the same mean correction −0.0334° are found.
- **Refinement** together with the cell — for small shifts (2004: < 0.03°);
  the correction is limited to ±1°.
- Sign convention: 2θ corrected = 2θ observed + correction. Qobs and
  Δ2θ = (2θobs + correction) − 2θcalc in the line table use corrected
  positions; the **Zero correction** column shows the correction added.

## 5. Wavelength and Kα2

If the peaks were refined with Kα2 companions, the centre of a primary peak
belongs to Kα1 and λ(Kα1) is needed. Without companions and with radiation
that contains Kα2, an unresolved doublet at low angles is centred near the
weighted mean Kα, while resolved peaks at high angles are Kα1. The window
proposes the weighted mean λ when no peak has a companion and Kα1 when
companions exist; with partial companions it shows a warning. For data
without companions it is more reliable to refine Kα2 companions (Find Kα2) or
to widen the tolerance.

## 6. Figures of merit and order of candidates

- **Line matching** is shared by both methods. Each observed line
  and each calculated reflection is used at most once, and every pair lies
  within the observed line's own tolerance. Among such assignments the one
  with the largest number of pairs is chosen; among those with that number,
  the one with the smallest sum of (ΔQ / tolerance)². A line can therefore
  stay unindexed although a reflection lies within its tolerance, when
  another line takes that reflection in the chosen assignment. Lines compete
  only through shared reflections, so the problem splits into groups with
  overlapping tolerance windows. A single line takes its closest reflection;
  conflicting groups are solved exactly (Hungarian method,
  `scipy.optimize.linear_sum_assignment`) with an "unindexed" option for each
  line whose cost exceeds the sum of all pair costs of the group, so the
  number of pairs always comes first. With greedy assignment (closest pairs
  first), a line that fits only one reflection could
  stay unindexed if a neighbouring line was slightly closer to it. On a
  synthetic 20-line case supplied by a reviewer one line was lost that way and
  Boultif–Louër rejected the true cell. A side effect permitted by the
  definition of the tolerance: to gain one more pair, a line may receive a
  more distant reflection within its tolerance.
- **M(N)** (de Wolff 1968) = Q_N / (2·⟨|ΔQ|⟩·N_calc) and **F(N)** (Smith &
  Snyder 1979) = (1/⟨|Δ2θ|⟩)·(N/N_calc) over the indexed lines among the first
  20; N is their number (M20, F20 when N = 20), N_calc the number of distinct
  calculated Q values up to Q_N over all reflections of the cell. When N ≠ 20
  the table shows "(N=…)".
- **Credibility threshold M ≥ 10** is taken from de Wolff (1968): an indexing
  with M20 ≥ 10 and no more than two unindexed lines among the first 20 is
  essentially correct (unless there are geometrical ambiguities). In
  Boultif–Louër it stops the volume scan of a system and sets the volume
  limit for lower symmetries; it is the `min_merit` setting.
- Candidates are ordered by M(N); ties by symmetry and volume. The exception
  are metric singularities (Boultif & Louër 2004, section 4.2), where the
  positions cannot distinguish the cells: (a) cells that predict the same lines
  within the tolerances (hexagonal and orthorhombic V/2); (b) credible cells
  indexing the same lines with volumes in a simple ratio (1/4…4; face-centred
  cubic and tetragonal V/2). For the conventional cell of a centred lattice
  M(N) is lowered by the absent reflections counted in N_calc, so by M alone
  the derived lower-symmetry cell would come first (silicon: tetragonal
  3.84 × 5.43 Å, M = 6237, against cubic 5.431 Å, M = 5877). Such a group is
  listed in decreasing symmetry at the place of its best member.
- The search finds all cells that index the lines within the tolerances,
  including subcells of high-symmetry lattices in lower systems. Choosing
  among them needs intensities, systematic absences and chemistry.

## 7. Speed

Times on synthetic patterns (20 lines, 2θ rounded to 0.001°, tolerance 0.03°,
all systems, default settings) are illustrative and depend on the computer:

| Cell | Time | Where it goes |
|---|---|---|
| cubic 7 Å | 45 s | triclinic system below 113 Å³ (subcells) |
| tetragonal, hexagonal, orthorhombic, monoclinic | 15–31 s | triclinic system below the volume found |
| triclinic 319 and 335 Å³ | 37–69 s | monoclinic system up to 2500 Å³, 17 hypotheses in the first shell |
| monoclinic with a 0.1° zero shift, the estimate gave two hypotheses | 88 s | wrong hypothesis: search up to the domain limit (incomplete) |

If no system has a solution (or with a wrong zero hypothesis), the monoclinic
and triclinic systems run up to the volume limit or the domain limit — up to
one and a half minutes per hypothesis. Restricting the systems and the volume
from the chemistry of the sample shortens the time.

## 8. Visser: what is implemented from the 1969 paper

Zone method (Runge–Ito–de Wolff as described by Visser 1969), Q = 1/d².

1. **Zones.** For Q′ from the first three lines and Q″ from the first six
   (including Q′ = Q″), all observed Q and m, n ∈ {1, 2},
   |R| = |Q − m²Q′ − n²Q″|/(mn) is computed. Values of R that occur at least
   four times define a zone Q(h, k) = h²Q′ + k²Q″ + hkR (up to four per
   pair). The zone is reduced to its shortest axes.
2. **Zone quality.** Halving of each axis and centring (adding and removing)
   are tested. The quality of a zone is 1/C, where C is the probability of a
   chance coincidence: C = Nc!/(No!(Nc−No)!)·p^No·(1−p)^(Nc−No), p being the
   fraction of the Q range covered by the line tolerances. A line and its
   higher orders count once; three parameters are subtracted. The zone is
   refined by one least-squares step; the six best go on.
3. **Combining zones.** Each pair of the six best zones (and a zone with
   itself) with a common row among their four shortest points gives
   A, B, C, E, F. The last constant D is taken from the most frequent values
   of (Q − h²A − k²B − l²C − hlE − hkF)/(kl), −2 ≤ h ≤ 2, k = ±1, ±2, l = 1, 2.
4. **Reduction.** First the three shortest non-coplanar vectors, then two
   symmetry tests: two equal axes with a non-zero angular term, and an angular
   term equal to an axial one. The lattice is then redescribed on orthogonal
   axes as centred.
5. **Final test.** The first 20 lines are indexed with least-squares
   refinement. The Bravais type (P, A, B, C, I, F) follows from whether every
   indexed line allows a centred reflection. The procedure is repeated once,
   then M20 is computed.

Deviations (listed in the **Diagnostics** tab):

- **Tolerances** are the line tolerances (from the user or from Do Fit), not
  a fixed 0.3 % in Q. R and D values are grouped within their propagated
  errors rather than by memory cells.
- **Zone threshold**: four occurrences of R, or all points with m, n ≤ 2 that
  the zone can give within the line list. Otherwise a rectangular zone needs a
  line at Q = 4(Q′ + Q″), usually beyond the last line; on the tests
  orthorhombic zones were not found without this.
- **Probability C** is the binomial tail P(X ≥ No). The paper writes a single
  term for exactly No coincidences; it is small also when a zone explains
  fewer lines than chance would. On the tests such false zones with hundreds
  of calculated points took the first places.
- **Halving and centring of a zone** are accepted if they raise 1/C. The
  paper says "a sufficient number" of coincidences without a number.
- **Additional D values** are kept if they occur at least half as often as the
  best one ("not much less frequent"). With 3/4 the true D of a long axis was
  lost.
- **The lattice before the symmetry tests** is tested too. Each lattice is
  reported in its standard conventional cell with its centring (spglib) and
  refined with the constraints of its system. As the paper notes, the
  reduction copes poorly with symmetry above second order: an fcc lattice
  turned into a singular orthorhombic one.
- **If the lines allow a centring that the metric cannot have** ("C-centred
  cubic" is a primitive tetragonal lattice of half the volume), both lattices
  are kept.
- **Order of candidates** follows de Wolff (1968): first the cells with no
  more than two unindexed lines among the first 20, then the others. Within
  each group by M20, in which an unindexed line counts with an error equal to
  its tolerance; the usual M(N) is shown. The paper sorts by the number of
  indexed lines first. With measurement errors a cell predicting many extra
  lines often indexes one line more and came above the true one.
- **Cells giving the same lines** are listed in decreasing symmetry (as in
  Boultif–Louër).
- **A separate test** for special centred monoclinic lattices is not
  described in the paper and not implemented.

Limitations of the method, as in the paper: the first lines must be accurate
and belong to the phase. An impurity line among the first six can push an
axis out of the pair search (on tests with two impurities, 9 of 12 cells were
found first). The method is not exhaustive. At least 10 lines are needed (the
paper uses 20). Times on the tests are 2–15 s.

On the reviewer's 20-line orthorhombic regression case
(`tests/fixtures/matching_regression`) the full Visser search gives no
candidate: its first two lines are displaced by 0.02° with wide tolerances
while the others have 0.001°, and Visser builds its zones from the first lines.
The final test at the true cell indexes all 20 lines. The limitation arises
during zone construction, before final line matching.

## 9. References

- D. Louër, M. Louër, J. Appl. Cryst. 5 (1972) 271–275. DOI 10.1107/S0021889872009483
- A. Boultif, D. Louër, J. Appl. Cryst. 24 (1991) 987–993. DOI 10.1107/S0021889891006441
- A. Boultif, D. Louër, J. Appl. Cryst. 37 (2004) 724–731. DOI 10.1107/S0021889804014876
- C. Dong, F. Wu, H. Chen, J. Appl. Cryst. 32 (1999) 850–853. DOI 10.1107/S0021889899007396
- P. M. de Wolff, J. Appl. Cryst. 1 (1968) 108–113. DOI 10.1107/S002188986800508X
- G. S. Smith, R. L. Snyder, J. Appl. Cryst. 12 (1979) 60–65. DOI 10.1107/S002188987901178X
- J. W. Visser, J. Appl. Cryst. 2 (1969) 89–95. DOI 10.1107/S0021889869006649
