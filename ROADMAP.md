# XRD Combine roadmap

## 3.0.5 milestones

| Version | Scope | Acceptance check |
|---|---|---|
| 3.0.5a12 | Joint and sequential refinement, shared parameters, phase selection per scan, easier editing and series plots | Single-scan compatibility, synthetic recovery, paired measurements and save/reopen |
| 3.0.5a13 | Final alpha. Reviewed the physics, interface and export | [Regression results](VALIDATION.md) include CIF recalculation, joint statistics and saved projects |
| 3.0.5rc1.dev1 | Detector checks, Fourier controls, graph export and Refinement tab | [Checks](VALIDATION.md) on two measurements, synthetic plots and external regressions |
| 3.0.5rc1 | Release candidate with two built-in refinement examples | Regression suite, saved projects, packaging and platform checks |
| 3.0.5rc2 | Powder CIF import and portable synthetic examples | Verify phase links, grid alignment, point weights, source profile display and project recovery |
| 3.0.5 | [Release](RELEASE_NOTES_3.0.5.md) with the RC2 interface and calculations | [Linux release checks](VALIDATION.md#305-release-checks) |

## Release follow-up

See the [3.0.5 release notes](RELEASE_NOTES_3.0.5.md) and
[validation record](VALIDATION.md). Check native Windows and macOS packages,
including startup, project recovery, both refinement examples and exports.
Investigate intermittent stalls in the Qt plotting tests. Confirm the
background and peak workflow on the original measurements and keep step
suggestions adjustable and optional.

Track the systematic NiO discrepancy in [validation](VALIDATION.md).
Avoid composition-specific adjustment or choosing models by reference weights.
Keep benchmark measurements and downloaded structures outside the project.
Preserve the published indexing methods.

## Proposed for 3.0.6

- Export pdCIF profiles, with explicit coordinates, intensities, uncertainties
  and excluded points. For a fit, link the calculated profile, background,
  structures, phase fractions and reflections. Check files with an independent
  reader and compare the values after reimport. Version 3.0.5 supports pdCIF import only.

## Later work

- **Unify the Viewer and Refinement interfaces.** Review both sets of
  controls before choosing the common behaviour. Cover the option to
  disable mouse zoom, the zoom button and its active state, plot styling
  and theme settings. Preserve the useful controls from both tabs and
  the linked horizontal scale of the profile and difference plots.
- Apply Fourier filtering to selected angular regions only. Check boundary
  artefacts, the preview and preservation of measurements outside the selection.

- Internal standard and quantification of amorphous content.
- Further defect and microstructure models.
- Additional measurement geometries and specialised thin-film and substrate analysis.
