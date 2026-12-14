# XRD Combine session schema 8

Both `.xrdproject` and `.xrdtab` use the same UTF-8 JSON manifest. The program
reads schemas 1 through 8 and writes schema 8. The schema number describes the
file layout. `application_version` identifies the writer for diagnostics.
The existing typed models, line settings, linked Kα2 peaks, smoothing settings,
working scans, background and peak analysis retain their original meaning.

## Bundled examples

The two examples use ordinary schema 8 projects. Their relative paths point
to the adjacent input directory. Opening a template leaves the save path
unset and preserves the user's appearance settings. A saved copy follows
the usual relative and absolute path rules. If its bundled input has moved,
the application also checks the current installation for the same example
input and verifies its SHA-256 digest. There is one narrow migration for
the missing synthetic RC1 exercise. Its original path suffix and SHA-256
must match, and the bundled pdCIF must have the verified replacement
digest. This maps the old XRDML range 1 to pdCIF profile 0.

## Powder CIF sources

Schema 8 stores one document per scan or structure, each with a reference
to the same file and its digest. Powder scans and block-specific CIFs
declare `pdcif.v1`. Scan recipes retain `index` and `profile_id`, which
encodes the source block, diffractogram, coordinate and intensity tags, and
occurrence. Structural recipes record `index` and `block_id`. Restoring a
changed source requires explicit acceptance, then a unique matching identity.
A missing profile cannot fall through to a different scan at the same index.
The measurement arrays and deposited fit curves come from the source file.
Existing single-structure recipes and earlier schemas remain readable.

## Ownership and record layout

| Location | Fields and interpretation |
| --- | --- |
| Root | `format` is `xrd-combine-session`. The root contains `schema_version`, `application_version`, `scope`, `active_tab`, `documents`, `tabs` and `application`. |
| Documents | Ordered by their stored position. The stable identifier is `uid`. The internal type is `kind`. The optional `source_format` identifies the originating format independently. |
| Tabs | The stable identifier is `id`. A project keeps its ordered tabs and at least one of each built-in workspace. A tab file contains one tab of the type specified in `scope`. |
| Built-in records | `version` is 1. Documents still use the validated source and recipe fields. Tabs keep assignments, state, radiation, Viewer items, analysis and working scans. |
| Future records | Use a stable `kind`, a positive integer `version`, a type-specific `data` value and public document `references`. Use `id` for tabs and results, `uid` for sources. |
| Optional results | A `results` array belongs to its project, document or tab. IDs are unique within each array. Store parameters that affect the interpretation of a result with that result. |
| Optional extensions | An `extensions` object maps stable names to records containing a positive integer `version` and a JSON `data` value. Omit unused entries. |
| Tab file metadata | During import, root-level extensions, features, references and results of the tab file stay with the imported tab. In a project they appear in `tab_file`. Re-export restores them at the tab file root. |

### Rietveld workspace from 3.0.5a7

The version-1 `rietveld` record uses a typed `RietveldState`. Its scan reference
and ordered phase references must match the assigned documents. Through a11 a tab had at most one
2θ scan. A tab may be incomplete while the user is choosing inputs.
Axis scale and shift, an optional Viewer background model, primary peak positions
and widths, draft controls and the last recalled result ID travel with the tab.
Source processing steps are replayed from `working_scans`. Results use
`xrd.whole_pattern` version 1. New fields for raw fractions, absorption, strong
correlations and condition are optional. A result is recalled only when the
source fingerprint matches. Worker state is transient.

Starting with a12 a series adds `patterns` and `series_options` to the state.
Single scans omit both. Each child has one distinct assigned 2θ scan, an
ordered subset of the phases, its own transformation, background, peaks,
draft and last result. The first scan is also the parent scan. Nested
series are invalid. The series options hold mode, flags, shared keys, axis
values by scan UID, axis title, plotted metric and the last group ID.

A completed run appends the ordinary profiles and one version-1
`xrd.powder_series` result together. It references the scans and phases and
stores ordered profile IDs and statistics. The last series table is restored
only if the sources, order, phase assignments and radiation match. A previous
profile remains a historical result after edits to the next starting model.
A series needs an a12-capable reader. This change keeps schema 8 and does
not require new fields to load a single-scan file written by a7–a11.

In a13, joint profiles add optional `statistics_scope` and fields under
`diagnostics.joint`. They preserve effective starts and bounds, scan and
phase indices, shared keys, composition mode, Rexp, condition and up to ten
strong correlations. Group statistics retain the full variable ordering and
an initial-value map for nonlinear variables. Local Rp, Rwp and projected
covariances accompany group rank, degrees of freedom, GoF, Rexp and active
bounds. A reader can recover available group statistics from an a12 result
without changing the historical record. Missing values remain unavailable.
Alternative drafts in an open series editor are transient. Only the selected
model per scan is saved. The file format remains schema 8.

Since 3.0.5a8, an automatic run adds an optional `config.automatic` flag and
uses the existing `history` list for stage records. Each entry describes
the active variables, trial values, fractions when available, objective,
fit statistics, bounds, warnings and acceptance. A rejected final trial can
follow the accepted fit represented by the top-level curves. Manual runs
and records without these fields retain their existing interpretation.

In 3.0.5a9 the optional draft keys `profile_mode` (free, calibrate, fixed),
`equal_fcj` (boolean) and `stephens` (zero-based phase indices) default to
free, false and an empty list. The five strings of each phase row remain
unchanged. Result configurations carry the instrument mode, equal-ratio
flag and the per-phase `stephens` boolean. Missing FCJ parameters default
to zero. Older builds cannot run the new models or enforce instrument locks.
The separate instrument JSON now has version 2. It includes the two FCJ
ratios, radiation, monochromator and profile values. The reader also accepts
version 1 and discards its specimen displacement.

In 3.0.5a10 the optional draft array `adp` selects `cif`, `B`, `U` or
`tensor` for each phase. Configurations use the same per-phase key. Its
absence in legacy drafts and result recipes selects isotropic B. New tabs
start in CIF mode. Ordered links in `extra` may add an `others` array of
sources with the same multiplier. The GUI serializes these controls without
requiring users to edit JSON. Geometry uses the original phase order, expanded
atom indices and explicit lattice translations.

For a new result `fingerprint_version = 2` includes the source tensors.
An absent version uses the legacy fingerprint. Expanded result atoms may
carry `u_star` in fractional coordinates, ordered 11, 22, 33, 12, 13, 23.
The CIF writer uses the accepted snapshot, independently of draft edits.
Use a10 or later for tensor and multi-source recipes. Earlier versions
cannot enforce these rules or reproduce the calculation.

From 3.0.5a11 the optional boolean `stability` in the draft and result
configuration defaults to false. The optional `data.diagnostics` holds
`residual` (pair count, segmented d, lag-one similarity and warning),
`phases` (scale, mass in u, volume in Å^3 and their product, before
absorption correction), and, on request, `stability`. The latter records
the variable sets, starting values, repeat outcomes, fraction ranges,
held-out intervals in degrees, comparison scores, flags or reasons for
skipping checks. Fractions, ranges and Rwp are stored as ratios.
These are summary records. The primary curves, recipe and accepted
parameters stay authoritative. Opening a result never runs extra fits.

Projects predating this tab open with an extra empty workspace. The writer
includes an empty `data` object for the schema-8 unknown-tab reader and keeps
the active tab in `active_tab`. This lets 3.0.5a6 preserve a Rietveld workspace
through project save without interpreting it. The standalone tab file uses
scope `rietveld`. Old Viewer results remain in their original tab and matching
records are copied on transfer.

### Example of a future tab

A possible tab in a later version could refer to two structures.

```json
{
  "id": "alignment-1",
  "kind": "compare.cif",
  "version": 1,
  "references": [
    {"role": "substrate", "uid": "cif-a"},
    {"role": "film", "uid": "cif-b"}
  ],
  "extensions": {
    "viewer.display": {"version": 1, "data": {"curve_color": "#31688e"}}
  },
  "data": {"offset_deg": 25}
}
```

The example requires both documents in the file. The reader keeps their links
and the entire opaque value, including unfamiliar nested keys. Identity conflicts
that would redirect opaque links stop tab import. Deleting a referenced source
is blocked. If the reader skips an unavailable linked source, it retains its
record so a subsequent reader can locate the file. External source files still
need to accompany a project.

## Compatibility rules

- A writer lists only indispensable capabilities in `required_features`, an
  array of unique versioned strings. Optional display features need no entry.
  This reader recognises `session.records.v1`, `session.extensions.v1` and `pdcif.v1`.
  Unrecognised required features and incompatible versions of built-in records
  stop loading before a new project is installed.
- Unknown optional tabs keep their position. Unknown sources and results stay
  available for re-saving. The typed codec never decodes the opaque `data`.
  Existing typed fields retain their validation and allowlists.
- Future readers can supply a read-only scan representation even when the
  instrument format is new. Use a vendor source record with `source_format`
  and `data`. Store the standard curve in `representation`, or supply a
  result with an array of `curves`. Each curve has `kind` equal to `scan`,
  `version` equal to 1, `axis`, `x_unit`, `y_unit`, finite numeric arrays
  `x` and `y` of equal length and an optional `name`. Only curves with
  matching axes and units share a plot. Embedded curves are for inspection.
  A compatible calculation engine is needed to resume the calculation.
- New optional capabilities can use new record types and extensions. A change
  in base identity or coordinate semantics needs a new schema and migration.

## Verification

The regression suite covers project and individual-tab import, unknown tabs,
foreign sources, results, required features, malformed references, duplicate
identities, versioned data, view restoration, and replacement of active projects.
The writer validates its own manifest before atomically replacing the destination.
The file size limit remains 64 MiB.

## Optional whole-pattern results

Viewer can write `kind = xrd.whole_pattern`, version 1, in its existing
`results` array. The record references the measurement, then ordered phases
with roles p0, p1, etc. Its data includes application version, input fingerprint,
radiation, controls, fitted values, residuals, flags and optional statistics.
The first three scan curves are calculation, background and observed minus
calculated. Phase contributions follow. Restore checks the source fingerprint
before loading the recipe. A result cannot silently overwrite a measurement,
an indexed solution or a source CIF. See [POWDER_REFINEMENT.md](POWDER_REFINEMENT.md).
