# Architecture

This page is the map for someone about to change the code: how a command's
data flows from source files to output, how the package tree is layered, which
direction imports may flow, and how the two conversion tracks mirror each
other. Every structural claim below is enforced by a named test, so the page
cannot drift far from the tree without a failing build. All paths are under
`src/novomodelo_bridge/`.

## A command, end to end

`novomodelo-bridge convert newave SRC DST` crosses four layers, top to bottom:

1. **`cli/`** parses the command line into a frozen args dataclass
   (`cli/args.py`) and calls one handler per command (`cli/convert.py`,
   `cli/check.py`, `cli/compare.py`, `cli/compare_version.py`,
   `cli/dashboard.py`). The handler owns what the user sees: exit codes, the
   `--json` envelope (`cli/verdict.py`), `--validate`, and the provenance
   manifest (`cli/conversion_manifest.py`).
2. **`newave/`** is the track. `files.py` discovers the source files,
   `case.py` parses each one once and caches it, `id_map.py` gives each
   hydro, thermal and bus its deck code as id, `preflight.py` implements
   `check`, and `pipeline.py` calls the converters under `converters/` in
   order, reporting coarse phases to the progress bar.
3. **`core/`** holds the track-independent building blocks: the `Diagnostic`
   model and its `collect()`/`emit()` sink, the typed `BridgeError` hierarchy,
   the conversion runner both tracks call (`run_conversion`, which refuses an
   occupied destination without `--force` and rolls back a failed run), hydro
   physics and productivity, calendar and stage weighting, the
   generic-constraint wire format (expression text and bound intervals) and
   builder, the electrical-constraint formula language NEWAVE and DECOMP write
   their constraint files in and its translation into Novomodelo's terms, the
   treatment of a constraint term on an entity outside the case, bound-table
   merging, and the emission self-checks run on output tables before they are
   written.
4. **`novomodelo/`** is the Novomodelo side: `CaseWriter`, the single funnel every JSON
   and Parquet file passes through (it owns `--dry-run`); the `$schema` URL
   registry; the minimum-novomodelo-version policy; readers for Novomodelo's
   `output/` tree; and a probe of the partitions and columns an output holds
   (`novomodelo/probe.py`).

Converters are functions from the parsed case to tables and dicts. They do
not write files, print, or format messages. A degraded input becomes a
`Diagnostic` (code, severity, title, summary, an optional per-entity table,
a remediation hint) emitted into the sink the CLI opened around the run.
Afterwards the CLI renders the collected diagnostics through `ui/console.py`
or serialises them into the `--json` verdict. Rich is imported nowhere else.

`compare` has the same shape with `comparators/` in the track's place:
readers for the source model (`comparators/newave/readers.py`,
`comparators/decomp/readers.py`) and for Novomodelo (`novomodelo/readers.py`), an
alignment step, one `ComparisonDataset` model, exporters, and the HTML report
assembled from `comparators/charts/`.
`dashboard/` loads a solved case's `output/` into one `DashboardData` object
and renders one module per tab under `dashboard/tabs/`. Both read each
plant's chart bounds through `novomodelo/plant_bounds.py` and derive the pumped
flows with `novomodelo/hydro_derived.py`, so they draw the same values. Both
reuse `ui/theme.py` and `ui/html/` and neither touches the Rich console.

The alignment step pairs by code, and one implementation serves every
`compare` command. `comparators/code_alignment.py` pairs hydro plants, thermal
plants and buses by their id and lines by the paired buses at their ends; a
name labels an entity and never makes or breaks a pair.
`comparators/alignment_findings.py` builds the findings of that alignment, for
the entities one side only holds, the pairs named differently and the source
plants the conversion does not carry, so their codes and columns are the same
on every command that reports them. A pair becomes a row the verdict reads. An
entity on one side only becomes a `SideValue` (`comparators/model.py`), which
the report and the exported data draw alone and the verdict never reads. A case
that numbers its plants by position is refused before the alignment
(`refuse_case_numbered_by_position` in `novomodelo/readers.py`).
`tests/comparators/test_code_alignment.py` and
`tests/comparators/test_alignment_findings.py` pin the rules.

The inflow indicators of the `dashboard` take their own path.
`dashboard/inflow_quality.py` builds the indicator table once per run and holds
it in `DashboardData`, where the Stochastic Model tab and the indicators file
both read it. It composes the scenario sets and kernels of
`novomodelo/inflow_scenarios.py`, `novomodelo/inflow_scenario_set.py`,
`novomodelo/inflow_indicators.py`, `novomodelo/inflow_model_moments.py`,
`novomodelo/inflow_burn_in.py` and `novomodelo/inflow_dry_spells.py` under the
`config.json` settings of `novomodelo/inflow_settings.py`, and reports what the
table leaves blank through `dashboard/inflow_findings.py`. The sides are joined
by `novomodelo/inflow_indicator_table.py`, and the table's columns and vocabulary
are those of `novomodelo/inflow_indicators_schema.py`. The kernels sit in `novomodelo/` and
the dashboard imports them, never the reverse (`test_import_direction`). Every
scan of `output/simulation/` goes through `scan_simulation_entity` in
`novomodelo/readers.py`, which leaves out the coupling auxiliary plants
(`test_simulation_scans_leave_out_coupling_auxiliary_rows`) and reads an absent
partition as empty
(`test_simulation_scans_are_empty_without_a_simulation_directory`). A partition
that exists and cannot be read raises `NovomodeloReadError`, which stops the
command with exit 1
(`test_load_with_an_unreadable_simulation_entity_raises_naming_the_directory`),
all in `tests/dashboard/test_dashboard.py`. `dashboard/inflow_indicators_file.py`
writes the Parquet, and `build_dashboard` writes it before the page, so a
failure of the indicators leaves no new page.
`test_the_dashboard_writes_the_indicators_beside_the_html` pins the file's place
and
`test_the_command_exits_1_before_it_writes_the_html_when_the_indicators_fail`
the order, both in `tests/dashboard/test_inflow_indicators_file.py`.
`docs/real-deck-checks.md` holds the figures: the time and memory of the
indicator path on whole real decks, against its budget, and the cost of the
whole command, recorded there as an observation.

`compare novomodelo` sets two Novomodelo outputs against each other through
`comparators/version/`, with no source model. It decides from the probe which
sections both outputs can supply, reads those sections with the readers of
`novomodelo/readers.py`, and pairs entities by code, with the baseline as the
reference, and generic constraints by name. It then fills
the same `ComparisonDataset`, with the baseline in the slots the source model
fills for `compare newave` and `compare decomp`, so the exporters, the verdict
and the chart code are the shared ones.

## Package map

| Package       | Role                                                                                                                                                      |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `core`        | Shared foundation for both tracks: diagnostics, errors, units, physics, calendar, generic-constraint format and builder, the electrical-constraint language and its translation, compare agreement bands. Imports only itself. |
| `novomodelo`       | Novomodelo-side I/O: the case writer, the schema registry, version compatibility, output readers, the output probe, the inflow scenario sets and indicator kernels.                                            |
| `newave`      | The NEWAVE track: spine modules plus `converters/`.                                                                                                       |
| `decomp`      | The DECOMP track: spine modules plus `converters/` and `fcf/` (boundary cost-to-go import).                                                               |
| `dessem`      | The DESSEM export of a solved DECOMP-track case's cost-to-go function (`export dessem`). Reads the DECOMP deck through `decomp`.                          |
| `comparators` | Source-vs-Novomodelo comparison, twin-tracked under `comparators/newave/` and `comparators/decomp/`, with shared chart code under `comparators/charts/`; the comparison of two Novomodelo runs under `comparators/version/`. |
| `ui`          | Rich terminal rendering (`ui/console.py`) and the HTML theme and document helpers (`ui/theme.py`, `ui/html/`). The only package that imports Rich.       |
| `dashboard`   | The interactive Plotly dashboard: a data layer, one module per tab and the inflow indicators file.                                                                                  |
| `cli`         | Typer wiring and the command handlers. Top of the stack; nothing imports it.                                                                             |

There are no loose modules at the package root, and no module shadows a
standard-library name (`test_no_loose_root_modules`,
`test_no_stdlib_shadowing_modules`).

## Import direction

A package may import itself and the packages below it, never sideways or up:

| Package       | May import                                                                          |
| ------------- | ----------------------------------------------------------------------------------- |
| `core`        | `core`                                                                              |
| `novomodelo`       | `core`, `novomodelo`                                                                     |
| `ui`          | `core`, `novomodelo`, `ui`                                                               |
| `newave`      | `core`, `novomodelo`, `newave`                                                           |
| `decomp`      | `core`, `novomodelo`, `decomp`                                                           |
| `dessem`      | `core`, `novomodelo`, `decomp`, `dessem`                                                 |
| `comparators` | `core`, `novomodelo`, `comparators`, plus `ui.theme` and `ui.html` (not the Rich console) |
| `dashboard`   | `core`, `novomodelo`, `dashboard`, plus `ui.theme` and `ui.html`                         |
| `cli`         | everything                                                                          |

Two refinements: `comparators/newave/` may additionally import `newave`, and
`comparators/decomp/` may additionally import `decomp`; modules directly under
`comparators/` import neither track. `comparators/version/`, the comparison of
two Novomodelo runs, belongs to the plain `comparators` package, so it imports
neither track and neither track comparator, and `test_import_direction`
enforces it. `ui/theme.py` is a leaf that depends only on `core`, so
presentation-consuming packages share colours and layout without pulling in
Rich.

The table is a readability aid. The enforced rule is the `_ALLOWED` map in
`tests/test_package_boundaries.py`: `test_import_direction` fails on any edge
the map does not permit, `test_no_private_cross_package_imports` forbids
importing an underscore-private name across any package boundary, and
`test_nothing_imports_cli` holds with no allowlist at all. Imports made only
under `TYPE_CHECKING` are exempt from the direction rule but pinned as an
exact census in the same file, so adding one is a visible diff.

## Twin-track spine

`newave/` and `decomp/` are two conversions of the same shape. Each exposes
the same five spine modules at its top (`case`, `files`, `id_map`,
`pipeline`, `preflight`) and each carries a `converters/` subpackage;
`decomp/` also has `fcf/`. `test_track_packages_are_structurally_symmetric`
enforces this. Other loose modules at a track's top are that track's shared
infrastructure; converter-role code belongs under `converters/`.

The rule the spine serves: a behaviour added to one track (a CLI flag, an
exit-code rule, an emission check, a preflight policy) lands on both tracks in
the same change, and physics or calendar math both tracks need has one
implementation in `core/`. A flag lives on one track only when the other
track has no counterpart concept: `--study-months` and `--post-study-months`
exist on `convert newave` and `check newave` because DECOMP has no
study/post-study transition for them to move, and `--no-fcf` exists on
`convert decomp` only. Such a flag is recorded as a known asymmetry. Two
near-identical implementations that differ at the edges is the bug class
`compare` exists to catch, in our own tool.
Track-private helpers are never imported across the boundary; when both
tracks need one, it moves to `core/`.

The electrical constraints follow that rule. Both tracks translate their
electrical-constraint file through `core/`: `electrical_language.py` parses the
formula language NEWAVE and DECOMP share into a tree that keeps what the author
wrote, and `electrical_translate.py` maps each source term to Novomodelo's term
and entity id through the entity tables and scope the track supplies.
`electrical_conditions.py` refuses a condition that reads more than input data,
and `electrical_lowering.py` a text Novomodelo cannot lower to one linear form.
`outside_terms.py` decides by its cause whether a term on an entity outside the
case leaves its sum with a note or its whole constraint with a warning, for
DECOMP's restriction registers too. A malformed text raises `FieldParseError`
naming the file and field. A text Novomodelo cannot represent, or one the
conversion does not convert yet, raises `UnsupportedSourceError`, the first
kind at a `TRACKED NOVOMODELO-GAP` marker. Each track's `preflight.py` runs the
same translation, so `check` refuses what `convert` refuses, with the same
error.

## Extension points

- **A new converter** is a module under a track's `converters/` that takes
  the parsed case and the id map and returns tables or dicts. Wire it into
  that track's `pipeline.py`, write its output through the `CaseWriter`, and
  for a new output file register the `$schema` URL in `novomodelo/schemas.py`.
  Emit a `Diagnostic` for anything degraded. Describe the output's fields and
  their deck sources in the track's TOML under `docs/lineage/` and regenerate
  the data map; the lineage tests fail on an emitted field with no entry.
- **A shared rule** (physics, calendar, a constraint expression) goes in
  `core/`, with both tracks calling it.
- **A new CLI flag** goes where its reach says. A flag both tracks takes is
  declared in `cli/app.py` on both tracks' commands and is a field of the
  shared class in `cli/args.py` (`ConvertArgs`, `CheckArgs`). A one-track flag
  is declared on that track's commands only and is a field of the track's
  class (`NewaveConvertArgs`, `DecompConvertArgs`, `NewaveCheckArgs`);
  `test_convert_args_has_no_single_track_field` and
  `test_check_args_has_no_single_track_field` keep one-track fields off the
  shared classes. The flag is handled in the handler module. Regenerate
  `docs/cli.md` afterwards.
- **A new section of the version comparison** is declared in
  `comparators/version/requirements.py` with the partitions and columns it
  needs, built in `comparators/version/results.py`, and given a tab in
  `comparators/version/report.py`. Its name is written into `comparison.json`
  when the section is left out, so it is not renamed once released.
- **A novomodelo limitation** the bridge has to work around is marked at the site
  with a `TRACKED NOVOMODELO-GAP` comment, surfaced as a log line or diagnostic,
  and recorded with its removal condition in the novomodelo repository. It is never
  adopted silently, and the comment is never removed in a cleanup pass.
- **User-facing text** is self-contained: no repository paths, internal
  symbols, or build tooling in a CLI message, because most users have no
  checkout.

Testing conventions, quality gates, and the contribution workflow are in
`CONTRIBUTING.md`.
