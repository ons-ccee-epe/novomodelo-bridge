# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

novomodelo-bridge is a fork of [cobre-bridge](https://github.com/cobre-rs/cobre-bridge),
and its version numbers continue cobre-bridge's: novomodelo-bridge 0.18.0 is
cobre-bridge 0.18.0 under the new name, paired with novomodelo 0.18.0.
cobre-bridge's release history up to the fork point follows under
"cobre-bridge history" as cobre-bridge published it, so its names, commands and
links are cobre-bridge's.

## [Unreleased]

### Changed

#### Compare and dashboard

- **BREAKING: `compare newave`, `compare decomp` and `compare novomodelo`
  refuse a case converted before 0.24.0** (`case-numbered-by-position`, exit
  2). Convert the deck again and run novomodelo on the new case.
- **BREAKING: `compare decomp --json` lists in `unmapped` the deck codes of
  the plants the conversion does not carry**, in ascending order. Update
  scripts that read it.
- **BREAKING: `compare newave` reports the deck plants the case leaves out as
  `plants-not-converted`** in place of `fictitious-plants-excluded`. Update
  scripts that filter on it.
- **The `compare` commands pair hydro plants, thermal plants and buses by
  code and lines by their end buses**, and no longer stop when names or plant
  sets differ. A renamed pair is noted.
- **`compare` shows a plant, bus or line that one side only has on its own,
  and lists it in a warning**, outside the verdict. SIN and bus sums count
  every plant of each side, so results change.
- **`compare decomp` compares the GNL thermal plants of `dadgnl`**, so results
  change.
- **`compare newave` compares each line by NEWAVE's net flow**, the flow one way
  less the flow the other, so line results change.
- **`compare decomp` warns about DECOMP results it leaves out** because the deck
  does not declare their plant, bus or interchange.

#### All commands

- **BREAKING: every command's `--json` envelope has `schema_version` 3.**
  Update scripts that read it.

### Removed

- **BREAKING: the `line-bus-unmapped` and `line-bus-pair-ambiguous` findings
  of `compare`.** Update scripts that filter on them.

## [0.24.0] - 2026-12-22

Pairs the bridge with the **novomodelo 0.24.1** release and pins
`novomodelo-python` to it. Convert NEWAVE and DECOMP cases again and run
novomodelo on them, as both releases change the results.

### Added

- **`dashboard` writes `<name>_inflow_indicators.parquet` beside
  `<name>.html`**: inflow statistics of the history, scenarios and fitted model
  by plant, bus, SIN and season. The Stochastic Model tab shows them. Notes list
  the statistics left blank and why. `--json` gives its path. Rerun `dashboard`.
- **`dashboard` compares each plant, bus and the SIN from the end of its own
  warm-up**, so a recent PMO now shows the simulated scenarios; the Stochastic
  Model tab gives where each comparison starts. A note says when the scenario
  scheme does not draw from the fitted model. Rerun `dashboard`.
- **`export dessem` writes `infofcf.dat` and `ptoper.dat`** from the case's
  simulation output, fixing each GNL plant's generation beyond and inside
  DESSEM's horizon, and warns where it varies. Without a complete simulation
  it writes `mapcut` and `cortdeco` alone; run novomodelo's simulation first.

### Changed

#### Both tracks

- **BREAKING: `convert newave` and `convert decomp` give each hydro, thermal,
  bus and pumping station its deck code as id** (`confhd.dat`, `conft.dat`,
  `sistema.dat`, `estacao-bombeamento.csv`; `UH`, `CT`, `TG`, `SB`, `UE`);
  `IV` is bus 6. Reconvert, rerun novomodelo, adapt scripts.
- **BREAKING: `convert newave` and `convert decomp` refuse a deck that
  declares one of those codes twice** (`source-field-parse`, naming the file,
  record and codes), or a `TG` code that `CT` also declares. Renumber or
  remove the repeated record; `check` reports the refusal.
- **BREAKING: `convert newave` and `convert decomp` refuse a deck with a
  hydro plant coded 1000 or above**, and `convert decomp` one that declares
  subsystem 6 in `SB`. Neither is converted yet; `check` reports both.
- **`convert newave` and `convert decomp` give each plant its real start date**
  in `system/hydros.json` and `system/thermals.json`. The dates reorder the
  plants and the inflow draws, so results change; reconvert. A note lists the
  plants the bridge has no date for, which keep a date taken from the deck.
- **`convert decomp` and `convert newave` write a zero NCS block factor as
  `0.0`** in `scenarios/non_controllable_factors.json`, so a source idle in a
  block (solar in the light block) keeps its real zero there; it was written as
  a tiny positive factor before. Reconvert such decks.

#### NEWAVE

- **`convert newave` writes the lognormal inflow noise for a deck that trains
  and then simulates the historical series**; it kept the normal noise and
  warned (`par-residual-lognormal-unavailable`, now removed). Reconvert such
  cases; results change.

#### DECOMP

- **BREAKING: `system/hydros.json` gives a plant whose `AC` sets its level a
  storage range out to each stage's volume, past the `hidr.dat` range**. Take
  a run-of-river plant's useful volume from the storage
  `constraints/hydro_bounds.parquet` holds it at.
- **BREAKING: `convert decomp` stops with `source-field-parse` when the
  `hidr.dat` volume-cota polynomial, prolonged past its range, does not reach
  an `AC` level.** Fix the `AC` or `hidr.dat` record; `check decomp` reports it.
- **`convert decomp` follows each stage's level set by `AC COTVOL` or by
  `AC VOLMIN` equal to `AC VOLMAX`, dated or not, past the `hidr.dat` range
  too**: the FPHA reads that level, as DECOMP does, and evaporation one level a
  month. A note lists the plants. Results change; reconvert.
- **`convert decomp` warns about an `AC` level point left out of the curve, an
  `AC VOLMIN`/`VOLMAX` level apart from the `AC COTVOL` level and a level the
  conversion does not follow.** Check those `AC` registers against `hidr.dat`.

#### Check

- **BREAKING: `check decomp` exits 1 on `decomp-ac-level-out-of-order`,
  `decomp-ac-cotvol-level-conference` or `decomp-ac-cotvol-not-followed`.** It
  exits 2 when an `AC` level stops the conversion. A script that reads the exit
  code must expect both.

#### Compare and dashboard

- **BREAKING: `compare newave`, `compare decomp` and `export dessem` refuse a
  case that is not the deck's** (`case-deck-mismatch`): its hydro plant names
  differ, or it lacks a thermal plant or subsystem of the deck. Run them
  against the deck the case was converted from.
- **BREAKING: `compare newave`, `compare decomp` and `export dessem` refuse a
  deck or case that gives one name to two plants or subsystems**
  (`case-deck-mismatch`). Give each its own name in the deck and reconvert.
- **BREAKING: `compare newave`, `compare decomp`, `compare novomodelo`,
  `dashboard` and `export dessem` refuse a run output left from an earlier
  conversion of the case** (`case-deck-mismatch`; `dashboard` and `export
  dessem` exit 1). Run novomodelo on the case again.
- **BREAKING: `compare newave` and `compare novomodelo` name the incremental
  inflow `incremental_inflow_m3s`** in their files and in `--json`; it was
  `inflow_m3s`. Update scripts that filter on it. They and `dashboard` keep
  showing the incremental inflow for runs of novomodelo 0.24.0.
- **`dashboard`, `compare decomp` and `compare novomodelo` take the percentile
  bands of a case with scenario probabilities as novomodelo does in
  `output/simulation/statistics/`.** The bands change, and no longer differ
  between two runs of the case. Rerun the command.
- **`compare decomp` and `dashboard` measure the useful volume of a plant
  the case holds on every stage from each stage's held storage.**
  Results change for a reservoir whose `AC` holds it on every stage at a level
  that changes over the horizon.
- **`compare` and `dashboard` read runs of novomodelo 0.24.0 and of earlier
  releases,** and show the total inflow novomodelo writes from 0.24.0 on. In
  chronological stages they show the hours-weighted mean water value and the
  storage at the end of the stage.
- **The system inflow charts of `compare` and of the stochastic tab of
  `dashboard` are now labelled "Total Incremental Inflow",** the quantity they
  already added up.
- **`compare newave`, `compare decomp` and `export dessem` pair the deck and
  the case by name,** so they read a case converted before or after ids took
  the deck's codes, with its own run output, and report the same results.
- **`dashboard` warns and goes on when an inflow file cannot be read**: an
  unreadable `scenarios/inflow_history.parquet` used to stop it with an error.
  So did `output/simulation/inflow_lags/`, `inflow_seasonal_stats.parquet` and
  `inflow_ar_coefficients.parquet` in `output/stochastic/`.
- **`dashboard` stops with `novomodelo-output-unreadable` on an unreadable
  result in `output/simulation/` other than `inflow_lags/`**: it used to stop
  with `unexpected-error`. The error names the directory. It still exits 1.
- **`dashboard` shows the Stochastic Model tab without
  `output/stochastic/`**: the tab used to be left out. It now shows the
  history and simulated inflow statistics and says what is missing. Rerun
  `dashboard`.

#### DESSEM export

- **BREAKING: `export dessem` refuses a deck with GNL plants and no
  `cortesh.dat`**: its shares split the month after the study, 730.5 h as in
  DECOMP, in `mapcut` register 9. ONS's DECOMP zip lacks the file: copy it
  from the NEWAVE run whose cuts `FC NEWV21` names. Results change; re-export.
- **BREAKING: `export dessem` needs `--force` for an output directory holding
  `infofcf.dat` or `ptoper.dat`**, even alone, and then deletes it. A script
  exporting into a directory with DECODESS's `infofcf.dat` now exits 1; export
  to a new one.
- **`export dessem` writes in `mapcut` register 10 the cost of the GNL
  generation the study signals**, from `infofcf.dat`'s `GTERF`, in the first
  and last stages. Results change; re-export.
- **`export dessem` exports a single-stage case with GNL plants**, which it
  refused before.
- **`export dessem` writes in `export_manifest.json` a P17 that cites the
  storage `constraints/hydro_bounds.parquet` holds for a run-of-river plant
  at the pool stage.** The cuts it writes do not change.

### Removed

- **`dashboard` no longer reads `output/policy` or shows Policy states in the
  Overview tab**: reading the policy's cuts got it killed for lack of memory on
  a case with a large `output/policy`.
- **`compare novomodelo` no longer reports `kind-missing` as the upper-bound
  comparability** in `report.html` and `comparison.json`. An output whose
  `output/training/convergence.parquet` does not record how its upper bound was
  computed is now reported unreadable, and its final bounds count as missing.
- **`export dessem` no longer warns of a GNL coefficient of exactly zero**
  (`dessem-fcf-gnl-coefficient-zero`). The zero is normal in the first
  iterations and is written unchanged. A script that filters on the code can
  drop it.

### Fixed

#### Both tracks

- **`convert newave` and `convert decomp` hold a reservoir's area flat where
  the `hidr.dat` polynomial makes it fall as the volume rises**, also past the
  range at a DECOMP `AC` level. novomodelo refused those cases. The
  `hydro-geometry-area-flattened` warning lists the plants. Reconvert them.

#### NEWAVE

- **`convert newave` computes the productivities that price the `penalid.dat`
  penalties as NEWAVE's `pmo.dat` does**, for daily and weekly regulating
  plants and for plants entering through `exph.dat`. Results change. Reconvert
  and rerun novomodelo.
- **`convert newave` no longer converts the fictitious twin of a future plant in
  `exph.dat`**, which duplicated its inflow, and links the real plant to the
  twin's cascade, not to the sea. Results change; reconvert. A new warning
  lists twins whose real plant has only machines.
- **`convert newave` reads the `vazpast.dat` values shifted one column to the
  right**, which left the next month without an inflow. The bridge now requires
  inewave 1.18.2 or newer; installing it into an existing environment upgrades
  it. Reconvert such decks.
- **`convert newave` refuses a `vazpast.dat` with a blank or unreadable month at
  a posto the converted plants use** (`source-field-parse`), naming the posto
  and the month. It wrote a `boundary_conditions.json` novomodelo could not
  parse. Correct the listed months in the deck.

#### DECOMP

- **`convert decomp` and `check decomp` warn when the `FC` records of
  `dadger.rvN` name missing cut files**: the case was converted without a
  boundary cost-to-go under a note that the deck has none. `check decomp` now
  exits 1 on such decks (`boundary-fcf-cut-files-missing`).
- **`convert decomp` stopped with `unexpected-error` on a `cortesh.dat` that
  is not a NEWAVE cut header**, and `check decomp` gave a bare buffer-size
  message. Both now name the file in a `source-field-parse` error.

#### Compare and dashboard

- **`dashboard` Stochastic Model tab showed a wrong inflow spread per bus and
  for the SIN, and a Synthetic correlation map of the fitted model, not the
  scenarios**. Both follow the case's seasons, with a map per side, none for
  the fitted model under lognormal residuals. Rerun `dashboard`.
- **`dashboard` Overview and Energy Balance tabs showed an error in place of
  their charts on a case without non-controllable sources**, thermals or
  hydros. They now show the generation of the sources the case has. Rerun
  `dashboard`.

#### DESSEM export

- **`export dessem` priced a delivery already commanded before the study** in
  each GNL plant's cuts, so a plant got 0.0 or a value 5% under DECOMP's. It
  now prices the delivery decided in the first stage, so results change;
  re-export. It refuses a policy with two such deliveries, or a later one.

## [0.23.2] - 2026-12-09

Pairs the bridge with the **novomodelo 0.23.2** release and pins
`novomodelo-python` to it; convert DECOMP cases with a boundary FCF again,
as novomodelo 0.23.2 refuses a boundary FCF converted for 0.23.1.

### Fixed

- **`convert decomp` imports the boundary FCF from a consolidated
  `cortes.dat`**: an archive over 2 GiB stopped the conversion, and a smaller
  one gave at most 10000 cuts of the boundary stage. Every cut is read now;
  reconvert such decks.
- **`convert decomp` needs less memory to import the boundary FCF**: a large
  NEWAVE cut file could exhaust the machine's memory and stop the conversion.
- **`convert decomp` names the file and field when it stops on a truncated
  `cortes.dat`, a broken chain of cuts or a PAR(p) order other than 12 in
  `cortesh.dat`**; it stopped with an internal error before.

## [0.23.1] - 2026-12-08

Pairs the bridge with the **novomodelo 0.23.1** release and pins
`novomodelo-python` to it; convert NEWAVE and DECOMP cases again and run
novomodelo on them, as both releases change the results.

### Added

#### NEWAVE

- **BREAKING: `convert newave` and `check newave` read `micropenalidades.dat`**
  and use its micro-penalties, listed in a note; a blank value counts as 0.
  They stop on a negative entry, or a 0 in INTERCAMBIO, VERTIMENTO EM PERIODOS
  INDIV. or EXCESSO DE ENERGIA: fix the deck. Results change; reconvert.
- **`convert newave` converts `modif.dat` VAZMAXT into
  `constraints/hydro_bounds.parquet`**, only when `dger.dat` REST. DEFL. MAXIMA
  is 1; a missing value counts as 0. Reconvert NEWAVE cases whose `modif.dat`
  has VAZMAXT; results change.
- **`convert newave` converts the flow constraints of `restricao-vazao.csv`**
  when `dger.dat` REST.HID. VAZAO(RHQ) is 1; a missing value counts as 0.
  `convert newave` and `check newave` refuse piecewise-linear constraints or
  an unknown term. Reconvert NEWAVE cases that carry the file; results change.

#### DECOMP

- **`convert decomp` converts the dead-volume filling of `UH` plants**: a plant
  with an initial dead volume starts at it, fills at its `VM` rates and `DF`
  outflows, and operates from `UH` field 7. A plant without `VM` rates is still
  warned about. Reconvert DECOMP cases with a dead volume; results change.

#### Check

- **BREAKING: `check newave` and `check decomp` now exit 1 on a deck with a
  canal plant whose outflow has a floor**, which they report as the warning
  `hydro-canal-plant-outflow-floor`. A script that reads the exit code must
  expect it; DECOMP decks with a diversion and a minimum outflow show it too.

#### Compare and dashboard

- **`dashboard`'s Plant Explorer plots each plant's total inflow**, realized
  withdrawal, diverted and pumped flows, and its evaporation, minimum turbined
  flow and minimum outflow violations. The Energy Balance tab sums all but the
  total inflow for the SIN and for each submarket.
- **`compare`'s plant detail plots the Plant Explorer's Novomodelo series it
  lacked**, when the run wrote them. These are the diverted and pumped flows,
  the equivalent productivity, the evaporation, minimum turbined flow and
  minimum outflow violations, and thermal dispatch cost and generation energy.

### Changed

#### NEWAVE

- **`convert newave` skips the `modif.dat` block of a plant whose `confhd.dat`
  MODIF is 0**, as NEWAVE does, and warns with the plant and the records left
  out. Set MODIF to 1 in `confhd.dat` for a block that should apply, then
  reconvert; results change for a deck with blocks under MODIF 0.
- **`convert newave` fills a plant still filling its dead volume at the case's
  end at its `exph.dat` rate**; it raised the rate to reach the minimum storage
  by the last stage. The case now ends with the plant partly filled. Reconvert
  such NEWAVE cases; results change.
- **`convert newave` repeats the last study year's minimum and maximum thermal
  generation in the post-study months when `dger.dat` SAZ. GTMIN E GTMAX is 1**,
  in `constraints/thermal_bounds.parquet`. At 0 or with no such line they stay
  at the last study month's. Reconvert those NEWAVE cases; results change.

#### DECOMP

- **BREAKING: `convert decomp` and `check decomp` refuse a filling that cannot
  complete**: `UH` field 7 blank or 1, a second `VM` or `DF` record, or `VM`
  rates short of the dead volume by field 7. Lengthen `VM`, move field 7 later
  or merge the records.
- **`convert decomp` starts a plant marked `NW` at 0 hm3** and gives it no
  storage value in the boundary cuts. It accepts an `NW` reservoir whose `UH`
  row gives a volume, which it refused, and ignores the volume, as DECOMP does.
  Reconvert DECOMP cases; results change.
- **`convert decomp` writes no cost on the flow a plant diverts (`QDES`)**, as
  DECOMP does; it used the spillage cost. Reconvert DECOMP cases with a
  diversion; results change.
- **`convert decomp` gives a plant still filling its dead volume when the study
  ends no storage value in the boundary cuts**, as for a plant marked `NW`, and
  warns, naming it. Reconvert such DECOMP cases with their cuts; results change.

#### Compare and dashboard

- **BREAKING: `compare newave` and `compare decomp` exit 1 when the source run
  left no results** (`source-run-incomplete`): no `MEDIAS-*.CSV` or
  `dec_oper_*.csv`. They reported nothing and exited 0; `compare decomp` now
  quotes the run's first `relato.rvN` error. Rerun the model, then compare.
- **`dashboard`'s generic-constraint chart plots the violation's P50 and P90**
  on a second axis. It shades each stage by the share of scenarios that violate
  it, where it shaded every stage that any scenario violated.
- **`compare novomodelo`'s Evaporation Slack Pos and Neg charts draw the
  candidate run's P10-P90 band**, as its other violation charts do.

#### All commands

- **The bridge requires inewave 1.18.0 and idecomp 1.21.0 or newer**, the
  releases that read `micropenalidades.dat`, the `dger.dat` line SAZ. GTMIN E
  GTMAX and the `dadger.rvN` records VM and DF; installing the bridge into an
  existing environment upgrades them.

### Fixed

#### NEWAVE

- **`convert newave --study-months` and `--post-study-months`** started a plant
  whose filling begins at or after the cutoff with its dead volume full; it now
  starts at its `exph.dat` dead volume. Reconvert such NEWAVE cases; results
  change.
- **`convert newave` wrote a case that did not pass `novomodelo validate`** when
  an `exph.dat` filling plant had its dead volume already full (100 % or more).
  The plant now starts at its minimum storage with no filling and is listed in
  a note. Reconvert such NEWAVE cases.
- **`convert newave --force` removes a `post_study_stages.json` left in the
  output directory by an earlier `convert decomp`**, which made novomodelo
  refuse the case.

#### DECOMP

- **`convert decomp` reads a blank field inside a `dadger.rvN` or `dadgnl.rvN`
  record as DECOMP does.** Such decks converted with the later values one stage
  or block early; a blank `DP` duration or `CD` limit is now refused. Reconvert
  such DECOMP cases; results change.
- **`convert decomp` couples a plant that has `AC NUMPOS` and no `AC NPOSNW` on
  its `NUMPOS` posto**. It used the `hidr.dat` posto, for both the boundary cuts
  and the recent inflows in `boundary_conditions.json`. Reconvert DECOMP cases;
  results change for those plants.
- **`convert decomp` and `check decomp` stopped on a `dadgnl.rvN` `GL` record
  with a blank patamar duration** when idecomp 1.21.0 or newer was installed.

#### Check

- **`check decomp` now fails a deck whose boundary cuts need a coupling
  auxiliary plant that `convert decomp` refuses**, instead of passing it.
  Convert such a deck with `--no-fcf`.

#### Compare and dashboard

- **The plant charts of `dashboard` drew a missing bound at 0 and hid a bound
  of 0, and `compare`'s left out the spillage, diversion, pumping and thermal
  bounds.** Both draw the bounds of the run's own solve, or the case files'
  bounds when the run's output lacks `training/dictionaries/bounds.parquet`.
- **`dashboard`'s Plant Explorer showed each thermal plant's dispatch cost and
  generation energy as a mean over the stage's blocks**, not the stage's total,
  on cases with more than one block per stage.

## [0.23.0] - 2026-12-04

Pairs the bridge with the **novomodelo 0.23.0** release and pins
`novomodelo-python` to it; convert NEWAVE and DECOMP cases again and run
novomodelo on them, as both releases change the results.

### Added

#### Both tracks

- **`convert newave` and `convert decomp` check the deficit depths they write
  to `constraints/penalty_overrides_bus_deficit.parquet`.** A missing or extra
  segment (`bus-deficit-curve-incomplete`) or a curve Novomodelo rejects
  (`bus-deficit-curve-invalid`) stops the conversion; report it with the deck.

#### NEWAVE

- **`convert newave --study-months N` keeps only the first N study months.**
  The post-study follows month N, ignores the POS records and keeps later
  entries from operating; an N above the deck's study months stops it with
  `study-months-out-of-range`. Results differ from the NEWAVE run of the deck.
- **`convert newave --post-study-months Q` sets the post-study to Q months.**
  Plants entering in months cut stay without operating; added months repeat
  the post-study values month by month, and nothing dated from the deck's end
  on enters. Results differ from NEWAVE's unless Q is 12 x num_anos_pos_estudo.

#### DECOMP

- **`convert decomp` notes when the boundary cuts price an inflow month before
  the study** that `vazoes.rvN` does not carry.
- **`convert decomp` reads the short names of the electrical-constraint
  records** (`RE`, `RE-HORIZ-PER`, `ALIAS-ELET` and the rest) as their long
  forms. It also reads the horizon and limit cards by date, the formula cards by
  period and by date, and the per-period violation treatment.
- **`convert decomp` reports how it translates the electrical constraints.** It
  lists what it converted, the restrictions split or renumbered, the names
  changed or declared twice, the unread cells written as 0.0, the unreached
  records left out and the ignored `hard` costs.
- **`convert decomp` warns when it leaves out an electrical constraint on a
  machine set that shares its bus with another set of the plant.** The case
  runs without that limit.

#### Check

- **`check newave` takes `--study-months` and `--post-study-months`** and
  gives the verdict `convert newave` gives on that horizon, including the
  refusal of an N above the deck's study months.

#### Compare and dashboard

- **`compare novomodelo BASELINE_OUTPUT CANDIDATE_OUTPUT` compares two solved
  Novomodelo runs** of the same or different novomodelo versions. It warns about
  what only one output holds and writes to
  `CANDIDATE_OUTPUT/version_comparison_artifacts/`.
- **`compare newave` reads the case's study and post-study months from its
  `conversion_manifest.json`**, states them in every format and marks a
  shortened study's end on the charts. Without the manifest, or when it does
  not fit `stages.json`, it compares on the deck's horizon and says so.

### Changed

#### Both tracks

- **BREAKING: `convert newave` and `convert decomp` write
  `boundary_conditions.json`** and the post-study lists of `stages.json`, not
  `initial_conditions.json` and `post_study_stages.json`. Run the case on
  novomodelo 0.23 and update old readers; results hold.
- **`convert newave` and `convert decomp` write per-stage, per-load-block
  deficit depths to `constraints/penalty_overrides_bus_deficit.parquet`.**
  Results change for NEWAVE decks with two or more deficit tiers; reconvert
  them.
- **`convert newave` and `convert decomp` convert an electrical-constraint term
  multiplied or divided by a number written after it** (`ger_usih(66) * 2`),
  which they refused.

#### NEWAVE

- **BREAKING: `convert newave` stops on a `restricao-eletrica.csv` limit written
  as an expression (`source-unsupported`) or neither a number nor an expression
  (`source-field-parse`).** It used to stop with `source-file-missing`; update
  a script that reads the error id.
- **BREAKING: `convert newave` converts `se` in `restricao-eletrica.csv`.** An
  unknown name or a condition on an LP term stops it (`source-field-parse`), as
  do `se` branches of different terms (`source-unsupported`); an undeclared
  subsystem's `ener_interc` drops its constraint. Results change; reconvert.
- **BREAKING: `convert newave` and `check newave` stop with `source-field-parse`
  on a `sistema.dat` deficit curve with an unpriced declared tier, a blank or
  negative depth, or non-increasing costs.** So does an unreadable submarket
  code. Fix the deck.
- **`convert newave` splits each backward trial point into at most five
  opening blocks in `config.json`, instead of two:** the backward pass of a run
  with many workers waits less. Results change; reconvert NEWAVE cases.
- **`convert newave` ignores priced `sistema.dat` deficit tiers past the
  declared count.** Results change for decks that price them; reconvert those
  NEWAVE cases.
- **`convert newave` scores `level1` cut selection over the last ten
  iterations, not two.** Results change for decks that turn cut selection on
  in `dger.dat`; reconvert them.

#### DECOMP

- **BREAKING: `convert decomp` writes the deck's pre-study inflows to
  `boundary_conditions.json` in every case** and notes a deck with none.
  `novomodelo validate` may warn on negative values and a partly observed
  month. Update a reader that adds its own past inflows; reconvert DECOMP cases.
- **BREAKING: `convert decomp` writes each LIBS electrical restriction as
  `constraint_<code>`, split into `constraint_<code>_<k>`, not `LIBS_ELEC_*`.**
  A `hard` one has no slack, a `soft` one without a cost pays DECOMP's big-M;
  one it cannot translate stops it: fix the deck. Results change; reconvert.
- **BREAKING: `convert decomp` stops with `source-field-parse` on an
  electrical-constraint card whose range ends before it starts or gives a period
  outside the study.** It dropped or kept the range, or gave `unexpected-error`
  on the period. Correct the file and field the error names.
- **BREAKING: `convert decomp` stops with `source-field-parse` on a
  `dadger.rvN` whose `CI` and `CE` records share a contract number.** Give
  each contract its own number.
- **BREAKING: `convert decomp` stops with `source-unsupported` on a LIBS
  electrical file that declares its own `carga_ande`** and reads the Itaipu
  submarket or system load beside an `RI` ANDE load. Rename the declaration.
- **BREAKING: `convert decomp`, `check decomp` and `compare decomp` refuse more
  `dadger.rvN` `CD` curves.** A blank, zero or non-increasing cost or a stage
  outside the study gives `source-field-parse`; a curve starting after stage 1
  or a loaded subsystem with no `CD` gives `source-unsupported`. Fix the deck.
- **`convert decomp` prices every hard-limit slack at DECOMP's big-M, not ten
  times the deficit cost, and an `HE` record at its own positive penalty
  whatever its field 9.** An `HE` without a penalty takes the big-M, and `HV`
  slacks are charged per hm³. Results change; reconvert DECOMP cases.
- **The bridge requires idecomp 1.19.0 or newer**, which reads `dadger.rvN`
  fields in the columns of the DECOMP manual, as DECOMP does. `convert decomp`
  results change for decks the older releases read otherwise; reconvert them.
- **`convert decomp` and `compare decomp` take several `dadger.rvN` `CD` deficit
  curves per subsystem, and limits below 100 %.** Each curve is one deficit
  segment, and compare prices the deficit curve by curve. Limits that add up to
  under 100 % of a load block are refused; make them reach 100 %.

#### Check

- **`check newave` and `check decomp` fail on an electrical constraint that
  `convert` refuses**, with the same error, and warn about the constraints as
  `convert` does.

#### Compare and dashboard

- **BREAKING: `compare newave`, `compare decomp`, `compare novomodelo` and
  `dashboard` read novomodelo 0.23's `generic_constraints/rows.parquet` and
  `terms.parquet`.** Rerun a 0.22 case with novomodelo 0.23. A bound evaluated
  in each solve or held under an activation condition is not drawn.

#### DESSEM export

- **`export dessem` writes each `cortdeco` cut's right-hand side in useful
  volume,** measured from each plant's minimum storage in force at the cut's
  stage. Results change; run `export dessem` again.
- **`export dessem` reads a case holding `boundary_conditions.json` or the
  deprecated `initial_conditions.json`**, and refuses a case holding both.
  Delete the one you do not use.

### Removed

- **BREAKING: `convert newave` no longer reports
  `deficit-depth-from-mean-load`:** the converted deficit depths follow each
  stage's load. Update scripts that filter on it.
- **`convert decomp` reports its electrical translation as
  `decomp-libs-electrical-translated`**, no longer as
  `decomp-libs-electrical-converted` or `decomp-libs-electrical-present`.
- **`convert decomp` translates `disp_usih` and `ener_comerc`.** It no longer
  emits `decomp-electrical-disp-usih-substituted`,
  `decomp-electrical-disp-usih-unresolved` or
  `decomp-electrical-ener-comerc-deferred`.
- **`convert decomp` translates GNL plant generation and activation rules and no
  longer emits** `decomp-electrical-gnl-patamar-values` or
  `decomp-electrical-restriction-inactive`.
- **`convert decomp` stops on an undeclared name or a data term without a value
  and no longer emits** `decomp-electrical-bucket-b-unresolved` or
  `decomp-electrical-unrecognized-token`.

### Fixed

#### NEWAVE

- **`convert newave` dropped a filling plant's modif.dat and ghmin.dat limits
  until all its machines were in** and let an expanding plant exceed its
  machines in service. The limits now hold within those machines; a VAZMINT
  before filling starts is left out with a note. Results change; reconvert.
- **`convert newave` let Novomodelo draw the years of a historical final
  simulation (`tipo_simulacao_final` 2) at random**, repeating some and leaving
  others out. Each start year is now simulated once, as in NEWAVE. Results
  change; reconvert NEWAVE cases.
- **`convert newave` priced deficit at a fictitious submarket at the first
  submarket's first deficit tier** on decks with two or more tiers.
  Deficit and excess there now cost the highest deficit cost of the real
  submarkets, so results change for those decks; reconvert them.

#### DECOMP

- **`convert decomp` stopped with `unexpected-error`, and `check decomp` passed,
  on Itaipu `MP`/`FD` rows that do not cut it into two frequency halves.** Both
  now stop with `source-field-parse` naming the record; correct the deck.

#### Check

- **`check decomp` stopped on a `dadgnl.rvN` week inside the study that
  declares no patamar durations**, which `convert decomp` converts; it now
  reads the week as the conversion does.

#### Compare and dashboard

- **`compare newave` crashed with a traceback on a deck `convert newave`
  refuses**, such as one with an unreadable `sistema.dat` submarket code. It
  now exits 1 with the error, inside the `--json` envelope too.

## [0.22.1] - 2026-11-24

Pairs the bridge with **novomodelo 0.22.0**, as 0.22.0 did; convert NEWAVE and
DECOMP cases again and run novomodelo on them, as the results change.

### Changed

- **`convert decomp` prices the last-stage coupling inflow of boundary cuts:**
  auxiliary plants `ACOPL-<code> <name>` carry it, hidden from `compare` and
  `dashboard`; a coupled plant coded 1000 or above is refused. Results change;
  reconvert. Warning `boundary-fcf-coupling-inflow-unrepresented` is removed.
- **`convert newave` writes the lognormal inflow noise NEWAVE draws in
  `config.json`:** a deck that trains and then simulates the historical
  series keeps the normal noise and gets a warning. Results change;
  reconvert NEWAVE cases.
- **Installing the bridge requires `typer` 0.29.1 or newer**, the release whose
  help and usage messages the bridge documents.

### Fixed

- **`convert decomp` no longer lets `NW` plants decide `VL`, `VU` and `VA`
  records:** a `VA` whose gauge an `NW` plant shares with an operated plant is
  kept, as in DECOMP, not dropped as ambiguous. Results change for such decks;
  reconvert them.
- **`compare newave` and `compare decomp` stopped with a traceback** on a case
  whose `system/hydros.json` gives a `tailrace_flow` a null
  `own_outflow_factor`; it now reads as 1, as in novomodelo.

## [0.22.0] - 2026-11-24

Pairs the bridge with the **novomodelo 0.22.0** release and pins
`novomodelo-python` to it; convert NEWAVE and DECOMP cases again and run
novomodelo on them, as both releases change the results.

### Added

- **`convert decomp` writes `VL`, `VU` and `VA` as `tailrace_flow` in
  `system/hydros.json`**, and `check decomp` reports them, with `tailrace-*`
  warnings for records it drops or merges. Results change for decks with
  these records; reconvert them.

### Changed

- **`convert newave` zeroes negative inflows at no cost:** the converted
  `config.json` sets the `truncation` method in place of
  `truncation_with_penalty`. Results change; reconvert NEWAVE cases.
- **`convert decomp` keeps Itaipu's 50 Hz generation at or above the ANDE
  load:** the generic constraint `RI_ANDE` in
  `constraints/generic_constraints.json` holds it there. Results change where
  the `RI` 50 Hz minimum is below the ANDE load; reconvert DECOMP cases.
- **`dashboard` and `compare` read only the outputs of the paired novomodelo
  release.** Outputs and cases an older novomodelo wrote no longer load; run
  the case again with the paired release.
- **`convert decomp` writes each plant's `UH` spill ceiling to
  `system/hydros.json`** and keeps it in `constraints/hydro_bounds.parquet` only
  where an RHQ `QVER` bound also applies. Results are unchanged.

### Removed

- **BREAKING: `convert newave` no longer writes
  `scenarios/inflow_seasonal_stats.parquet`.** Novomodelo fits the inflow
  statistics from the history; read them from `output/stochastic/`. Results
  change; reconvert NEWAVE cases.

## [0.21.0] - 2026-11-16

Pairs the bridge with the **novomodelo 0.21.0** release and pins
`novomodelo-python` to it; convert NEWAVE and DECOMP cases again and run
novomodelo on them, as both releases change the results.

### Added

#### Both tracks

- **`convert newave` and `convert decomp` warn about per-stage turbined-flow,
  generation and outflow floors above a plant's capacity.** The floors are
  written as the deck has them, and novomodelo charges the shortfall as a
  violation.
- **`convert newave` and `convert decomp` warn about electric constraints
  written with `demanda` or `demanda_sin`**, whose multiplier the case's CMO
  leaves out where they bind. Write the term as `val_demanda` or
  `val_demanda_sin` where the multiplier should not count.

#### NEWAVE

- **`convert newave` converts the `ger_usit`, `re(X)`, demand and constant
  terms of `restricao-eletrica.csv`**, which it dropped without notice.
  Results change; reconvert those decks. A constraint with a term the case
  cannot carry is left out with a warning.

#### DECOMP

- **`convert decomp` converts `RHV` constraints on stage volumes (`CV` types
  `VDEF`, `VDES` and `VBOM`)**, which it skipped with
  `decomp-rhv-volume-tipo-deferred`. Results change; reconvert those decks. A
  `VBOM` term with no `UE` pumping station leaves its constraint out.

#### Compare and dashboard

- **`dashboard` draws each load block of a generic constraint against its own
  bound** in a "By block" view of the Constraints tab. It and `compare decomp`
  also evaluate constraints with thermal, outflow, diversion, pumping or
  stage-volume terms.
- **`compare newave` and `compare decomp` give each hydro gap without the
  ties** in an Excl. ties column, leaving out the points where water or energy
  is worth nothing in either model. Run `compare` again to update a report.
- **`compare decomp` warns that DECOMP and Novomodelo read the monthly
  evaporation coefficients on different calendars**, so the evaporation rows
  differ even where storage agrees.

### Changed

#### Both tracks

- **BREAKING: `convert newave` and `convert decomp` omit `system/lines.json`
  and `system/thermals.json` when the deck has no lines or no thermal
  plants.** A script that reads converted cases must treat a missing file as
  an empty list.
- **`convert newave` and `convert decomp` drop only a constraint term that is
  zero in the source model too**, with a note: a term on an interchange no
  line joins or a plant that generates nothing. They dropped or stopped on the
  whole constraint. Results change; reconvert such decks.
- **`convert newave` and `convert decomp` make curtailing a park free in
  `penalties.json`.** Only DECOMP `centralizado` parks can be curtailed, so
  only their results change.
- **`convert newave` and `convert decomp` price generation above a plant's
  FPHA planes in `penalties.json`**, which the paired novomodelo release
  requires; reconvert cases. `compare newave` sets the cost against NEWAVE's
  `VIOLACAO FPHA` parcel, and `dashboard` lists it with the violation costs.
- **`convert newave` and `convert decomp` stop with `source-field-parse` on a
  malformed electrical formula**, naming the file, the constraint and its
  record. `convert newave` dropped the malformed part
  (`electric-constraint-malformed-term`) and `convert decomp` failed.
- **`convert newave`, `convert decomp` and `export dessem` refuse to write
  over an earlier run with `output-exists`**, where they reported
  `conversion-error` or `unexpected-error`; pass `--force` to overwrite.
- **`convert` reports a converted case that fails its own checks as
  `case-self-check-failed`** instead of `unexpected-error`, with the panel of
  each failed check.

#### NEWAVE

- **BREAKING: `convert newave` fits the inflow model on the years `confhd.dat`
  gives the plants**, not on the whole history, and stops with
  `source-unsupported` on plants with different windows. Give the converted
  plants one window; results change, so reconvert NEWAVE cases.
- **BREAKING: `convert newave` stops with `source-unsupported` on a
  `restricao-eletrica.csv` term multiplied or divided by a constant written
  after it** (`ger_usih(1) * 2`). Write the factor before the term
  (`2 * ger_usih(1)`); `convert decomp` refuses such a LIBS formula too.
- **`convert newave` raises a per-stage turbined-flow, generation, outflow or
  storage ceiling below the stage's floor up to that floor.** It reports this as
  `hydro-bounds-raised-to-declared-minimum`, not
  `hydro-bounds-clamped-to-declared-capacity`. Results change; reconvert.
- **`convert newave` lists electric constraints with no limit on any stage in
  `electric-constraint-unbounded`**, not `electric-constraint-skipped`.

#### DECOMP

- **BREAKING: `convert decomp` converts `UH` plants marked `NW` as hydros that
  enter after the horizon**, so the boundary cuts price them; hydro ids shift,
  so reconvert such decks. An `NW` reservoir above its minimum volume, or a
  `VI` record on or into an `NW` plant, stops it with `source-unsupported`.
- **BREAKING: `convert decomp` stops with `source-unsupported` on an `RE` `FT`
  term on a GNL thermal whose number a `CT` record gives in another
  subsystem**, which it converted as a normal thermal. Renumber one of the two
  plants or remove the term.
- **BREAKING: `convert decomp` and `check decomp` stop with
  `source-field-parse` on a `QDES` or `VDES` term on a plant with no
  diversion**, which it wrote on a diversion the case lacks or stopped on
  later. Add an `AC DESVIO` record for the plant, or remove the term.
- **`convert decomp` converts an `RE` constraint with an `FT` term on a GNL
  thermal of `dadgnl.rvN`**, moving the `GL` commitment onto the limits, where
  it left the constraint out. Results change; reconvert such decks. A GNL term
  in a stage where no `GL` week starts stops it, as it stops DECOMP.
- **`convert decomp` writes DECOMP's own spillage, turbining, diversion and
  exchange penalties** instead of NEWAVE's. Results change; reconvert DECOMP
  cases and rerun novomodelo.
- **`convert decomp` writes each load block's own `CT` unit cost (CVU) in
  `constraints/thermal_bounds.parquet`** where a plant's CVUs differ between
  load blocks, not their hours-weighted mean. Results change; reconvert such
  decks.
- **`convert decomp` writes `post_study_stages.json` in the layout the paired
  novomodelo release reads**, with a water stage to the month's end for a deck
  with `VI` travel times. A travel time longer than that stage stops it with
  `source-unsupported`. Reconvert DECOMP cases.
- **`convert decomp` stops with `source-unsupported` on a deck it cannot
  convert, and with `source-field-parse` on a malformed record**, naming the
  file, field and fix, where it failed with `unexpected-error`. `compare
  decomp` and `export dessem` report them the same way.
- **`convert decomp` leaves out, with a note, `HQ` and `HV` terms whose
  coefficient is zero at every stage**, and a constraint left with no term.
  Such a constraint whose limits exclude zero stops it with
  `source-field-parse`.
- **`convert decomp` warns about the `AC` registers it does not read.**

#### Check

- **BREAKING: `check newave` and `check decomp` raise the warnings `convert`
  raises for what it leaves out or keeps soft, and fail where it stops.**
  Update scripts that expect `check` to exit 0 on such decks.

#### Compare and dashboard

- **BREAKING: `compare decomp` exits 1, not 2, when it stops on the DECOMP
  deck**, as on `source-unsupported`, `source-field-parse` or
  `source-file-missing`; it still exits 2 on a Novomodelo output it cannot
  read. Update scripts that read its exit code.
- **BREAKING: `compare`'s status is `ok` only when every variable is close.**
  Its `--json` summary counts the variables in each agreement band and lists
  the far ones, and `summary.parquet` has one row per entity type and
  variable. Update scripts that read either.
- **`compare newave` and `compare decomp` judge each variable by its overall
  gap, and `--tolerance` defaults to 5%.** The console labels each variable
  close, moderate or far, and ends with each model's final lower bound and
  simulated mean cost.
- **`compare newave` and `compare decomp` judge the exchanges by each
  subsystem's net import**, and judge buses that share a hydro plant as one
  group (`SE+IV`). Tied line routes and each bus's own import move out of the
  headline. Run the comparison again to update a report.
- **`compare decomp` and `export dessem` stop with `case-deck-mismatch` on a
  case converted from another deck** (exit 2 and 1). Run them against the
  deck the case came from.
- **The `compare` report's Hydro and Thermal Details tabs lead with a
  per-plant gap table**, worst plant first, and the Productivity tab lists
  only the plants that differ. Build the report again to update it.
- **`dashboard` and `compare` name and colour each cost the same way**, by
  cost category and component. Build the dashboard and the report again to
  update them.
- **`dashboard` and `compare` no longer stop on a file they can go without
  and cannot read**; a warning says what the report leaves out, where
  `compare newave` exited 2 and `dashboard` stopped with a traceback.

#### DESSEM export

- **`export dessem` leaves `NW` plants out of the cuts** and stops with
  `dessem-fcf-export-failed` on an operated plant that drains into one.
- **`export dessem` reports a missing DECOMP deck as `source-file-missing`
  and a missing case as `novomodelo-output-unreadable`**, not
  `conversion-error`. A checkpoint with no trained cuts or an unwritable
  output directory is `dessem-fcf-export-failed`.

#### All commands

- **BREAKING: every command's `--json` envelope has `schema_version` 2.**
  Update scripts that read it.
- **BREAKING: every command reports each kind of finding once, with a table
  of what it concerns.** `convert decomp`, `compare` and `dashboard` gave one
  `--json` entry per record; update scripts that count entries. Stages and
  load blocks in DECOMP tables are numbered from 0.
- **Every command reports as notes and warnings the findings it only
  logged**, in the console, `conversion_manifest.json` and `--json`, and a
  failed command still reports what it found before the failure.
- **`convert` and `check` warn only where the results will differ from
  NEWAVE's or DECOMP's**, and give notes elsewhere. `check` exits 0 on a deck
  whose only warnings were `libs-unindexed-file` or
  `decomp-ac-out-of-horizon`.
- **Every command prints a warning as one line, with the first plants it
  names, and the notes as one count**; `--validate` prints repeated Novomodelo
  warnings once with a count. `-v` prints all of it and the `compare` legend;
  `conversion_manifest.json` and `comparison.json` keep every finding.

### Removed

- **BREAKING: `convert decomp` no longer reports
  `decomp-re-generation-clamped` or `decomp-qtur-turbined-clamped`.** Such a
  cap is `hydro-bounds-clamped-to-declared-capacity`, or
  `decomp-re-unit-group-generation-clamped` at a unit group. Update scripts.
- **BREAKING: `convert decomp` no longer reports
  `boundary-fcf-coupling-lag-carried-share`**: Novomodelo evaluates the
  boundary cut's first inflow lag on the whole month. Update scripts that
  filter on it.
- **BREAKING: `convert newave` and `convert decomp` no longer report
  `legacy-warning`**: each finding it stood for has its own id. Update scripts
  that filter on it.

### Fixed

#### Both tracks

- **`convert newave` and `convert decomp` let per-stage storage limits
  (`VMAXT`, `VMINT`, `HV`) leave the reservoir.** Limits outside it now move
  to its edge with a note, but a floor above it, or above the stage's ceiling,
  stops with `source-field-parse`. Results change; reconvert such decks.
- **A failed `convert newave` or `convert decomp` left an empty case
  directory behind.** It now removes the directories it created; one it
  cannot remove adds an `output-rollback-incomplete` error. Delete that
  directory before running again.

#### NEWAVE

- **`convert newave` wrote no security-curve (VminOP) constraints for a deck
  whose `curva.dat` lines end in spaces.** It now requires `inewave` 1.17.2
  and `cfinterface` 1.10.4, and stops on a curve naming a REE `ree.dat` does
  not declare; reconvert these decks.
- **`convert newave` reported a spurious `hydro-geometry-extended` note** for
  a plant whose FPHA reference volume equals one of its storage bounds.

#### DECOMP

- **`convert decomp` gave the boundary cuts the wrong past inflows on decks
  whose first week starts in the previous month**, moving the case's prices
  away from DECOMP's. Results change; reconvert those decks.
- **`convert decomp` evaporated reservoirs differently from DECOMP**: it
  ignored `AC COFEVA` and the reference volume of the `EV` record. Results
  change for decks with evaporating plants; reconvert them.
- **`convert decomp` let novomodelo violate at the `HE` penalty the `RHE`
  constraints DECOMP holds as hard** (field 9 at 0 or blank). Results change
  for decks with `RHE`; reconvert them. An invalid or varying field 9 stops
  the conversion with `source-field-parse`.
- **`convert decomp` committed a different GNL dispatch from DECOMP's**
  around the end of the study and across an RV0, and took a LIBS `ger_usit` or
  `RE` `FT` GNL term off the limits outside the plant's `TG` range. Results
  change for decks with GNL plants; reconvert them.
- **`convert decomp` priced some post-study GNL weeks at the wrong month's
  `TG` record**; each now takes the month `GS` books it to, as in DECOMP.
  Results change where `TG` differs between those months; reconvert them.
- **`convert decomp` stopped with `unexpected-error` on deck limits that put
  a floor above the ceiling.** It writes both limits with a warning where
  novomodelo prices the violation, and stops with `source-field-parse`
  naming the records where it holds both limits.
- **`convert decomp` stopped on an operative week that ends on the first of
  a month, on an `RE`, `HQ` or `HV` constraint on a plant the case does not
  operate, and on a deck whose only thermal plants are GNL.** Such decks now
  convert; the constraints are left out with a warning.
- **`convert decomp` listed restrictions it then left out**: `HQ` restrictions
  on a missing `UE` station among the conflicting flow restrictions, and LIBS
  restrictions in `decomp-electrical-disp-usih-substituted`.

#### Check

- **`check decomp` warned about a `RESTRICAO-ELETRICA-ESPECIAL` file that
  `convert decomp` converts, and reported `AC NPOSNW` as not converted.** It
  now warns only when `convert decomp` leaves the file out, and fails on a
  file it cannot read.

#### Compare and dashboard

- **`compare decomp` set DECOMP's thermal cost, with GNL counted on delivery,
  against Novomodelo's, which counts GNL when committed.** DECOMP's costs are
  now on that basis too, and the cost breakdown splits out the committed GNL.
  Run `compare decomp` again to update a report.
- **`compare decomp` put Novomodelo's REE stored and inflow energies far from
  DECOMP's**; they are now valued as DECOMP values them, along each plant's
  energy chain at the current head. Run `compare decomp` again.
- **`compare decomp` counted diverted flow in DECOMP's outflow, left out the
  lines to the `IV` node, and drew storage bands on total volume.** Outflow
  is turbined plus spilled flow and the bands are on useful volume. Run
  `compare decomp` again.
- **`compare decomp` read DECOMP's side of an `HV` storage constraint too
  low on the stages where an `AC VOLMIN` raises the storage floor.** Run
  `compare decomp` again.
- **`compare newave` and `compare decomp` drew the source model's stored
  energy 0.07% low**, at 730 hours a month instead of the 730.5-hour mean
  month. Run the comparison again to update a report.
- **`dashboard` showed wrong costs**: the total hydro violation beside the
  costs it sums, an undiscounted cost as an NPV, a Thermal card without GNL,
  and a constraint's cost summed over scenarios. Build the dashboard again.
- **`dashboard` and `compare` drew generic constraints far from their
  bounds**, setting a stage's unweighted block mean against its first block's
  bound. Build the dashboard and the report again.
- **`dashboard` and `compare` treated a converted DECOMP case's scenarios as
  equally likely**, and the `dashboard-unweighted-tree-averages` warning is
  gone. Build the dashboard and the report again.
- **`dashboard` and `compare decomp` left Itaipu out of every per-bus view**,
  with a `hydro-unit-groups-multi-bus` warning; a plant split across buses now
  counts at the one with load. Build the dashboard and the report again.
- **`dashboard` and `compare` charts had overlapping labels.** Stage axes label
  at most eight stages and legends sit below the plot; build the dashboard and
  the report again.
- **`dashboard` stopped with a traceback on a Novomodelo output it could not
  read.** It and `compare` now exit with `novomodelo-output-unreadable`
  naming the file, and `dashboard` with `output-write-failed` on an output
  path it cannot write.
- **`compare decomp` stopped with `unexpected-error` when a DECOMP result file
  it reads was missing or could not be read**, such as `relato.rvN`. It now
  leaves out what the file feeds and says so in a note or warning.
- **`compare` dropped the warnings its HTML report raised**, and a bad
  `--format` value stopped it only after the comparison ran.

#### All commands

- **Error and warning panels cut a long path short with "…".** They now wrap
  it onto the next line.

## [0.20.0] - 2026-11-03

Pairs the bridge with the **novomodelo 0.20.0** release and pins
`novomodelo-python` to it; convert NEWAVE and DECOMP cases again and run
novomodelo on them, as both releases change the results.

### Added

- **`convert newave` and `convert decomp` take `--json-float-digits N`**, the
  significant digits of the case's JSON floats (1 to 17, default 15), so the
  JSON files differ from an earlier conversion's. Pass 17 for full precision;
  below about 10, novomodelo can reject the case.
- **`convert decomp` converts the `FE` contract terms of `RE` constraints.** A
  term that matches no single `CI`/`CE` contract of its submarket drops the
  constraint, with a `decomp-fe-no-contract` warning.

### Changed

- **`export dessem` writes the GNL coefficients in `cortdeco`** for the
  delivery of the case's second stage, that stage's load-block hours in
  `mapcut` record 9, and the cost of the GNL generation committed before
  the study in `mapcut` record 10, instead of zeros; export existing cases
  again to get them. `dessem-fcf-gnl-coefficients-exported`,
  `dessem-fcf-gnl-delivery-missing`, `dessem-fcf-gnl-coefficient-zero` and
  `dessem-fcf-gnl-submarket-repeated` replace
  `dessem-fcf-gnl-coefficients-zeroed`, and
  `dessem-fcf-gnl-committed-cost-exported` reports the committed cost.
- **`convert newave` and `convert decomp` write each hydro plant's available
  power and turbined-flow limit on every stage, binding or not**, in
  `constraints/hydro_bounds.parquet` and
  `constraints/hydro_unit_group_bounds.parquet`, and `convert decomp` gives
  Itaipu its total available power. Results change only at floating-point
  rounding.
- **`convert decomp` applies `AC ALTEFE` overrides to the head of the
  turbined-flow limit**; it reported and ignored them. Reconvert decks that
  carry them.
- **The bridge requires idecomp 1.18.3, inewave 1.17.1 and cfinterface 1.10.3
  or newer.**
- **BREAKING:** `convert newave` and `convert decomp` read the record names of
  the electrical-constraint file only complete and in upper case. A lower-case
  name, which `convert newave` read, or a misspelled one starting with `RE`,
  read as an `RE` constraint, is now skipped and listed in a
  `libs-unread-lines` warning; correct it in the deck.
- **BREAKING:** `convert newave` and `convert decomp` stop on a LIBS index line
  without a file name, as on a blank file name; they skipped it. Remove the
  line or name its file.
- **BREAKING:** `convert newave` reads only each plant's first `USINA` block of
  `modif.dat`, as the NEWAVE manual allows, and lists the records it skips in a
  `modif-records-ignored` warning; merge each plant into one block to keep
  them. `CDESVIO` is read only in upper case, like the other records, and a
  maximum flow that is not a number drops the channel with
  `diversion-channel-dropped` instead of stopping the conversion.
- **BREAKING:** `compare decomp` exits 1 when the DECOMP deck is not found, as
  `compare newave` does; it exited 2. An unreadable novomodelo output still
  exits 2 on both tracks.

### Fixed

- **`convert decomp` applies an `AC` record of a January study from the week
  it names**; it took effect a week late or early, or stopped the conversion
  for a later month with a blank year. Reconvert January DECOMP cases.
- **`convert decomp` takes both Itaipu frequency halves' available power for a
  LIBS `disp_usih(66)` term**; on a stage with only one half under maintenance
  it took that half alone. `decomp-electrical-disp-usih-substituted` is now
  always informational.
- **`convert decomp` caps each Itaipu frequency half at its `RI` maximum
  generation**; a maximum below the other limits was ignored, so the converted
  ceiling could sit above DECOMP's. Reconvert decks whose `RI` maxima bind.
- **`export dessem` exports a case whose water in transit outlives the study**;
  it failed with `year -214749 is out of range`. A cut coefficient on water
  arriving after the study ends is dropped, with a
  `dessem-fcf-undated-buckets-priced` warning.
- **`convert newave` reads the deficit depths in `sistema.dat` as a share of
  load**: a 5 % segment was written as 0.05 MW, so nearly all deficit was
  priced at the last segment's cost. Each depth is now that share of the
  submarket's mean study load (`deficit-depth-from-mean-load`); reconvert
  NEWAVE cases.
- **`convert decomp` converts the GNL plants of a month's later revisions**,
  which failed or did not pass `novomodelo validate`, and keeps a plant whose
  `GL` commits 0 MW. A `GL` week without patamar durations that `cortesh.dat`
  does not cover gets a `decomp-gnl-block-hours-fallback` warning. Reconvert
  DECOMP cases with GNL plants.
- **`convert newave` reads a blank `RE-LIM-FORM-PER-PAT` limit as unbounded**,
  as the NEWAVE manual states; it stopped the conversion, or dropped the line
  when the upper limit was left off. A conditional limit (`se(...)`) stops the
  conversion with a message naming it.
- **`convert newave` points `agrint.dat` and electrical-constraint terms at
  the right line when an interchange pair first appears after the study's
  first month**; they could point at another pair's line.
- **`convert newave` no longer reads a mandatory minimum interchange (`flag` 1
  in `sistema.dat`) as an interchange limit**; it is left out.
- **BREAKING:** `convert newave` stops, naming the group, when an `agrint.dat`
  limit record has no first-block limit; it shifted the other blocks' limits.
  A blank later block still repeats the previous block's limit.
- **`--json` prints the verdict envelope when the command line is rejected**:
  an unknown option or command, a missing argument or an invalid value left
  stdout empty. The envelope carries status `error` and a `usage-error`
  diagnostic, and the exit code is still 2.
- **Every command reads and writes its text files as UTF-8 on every
  platform, and writes UTF-8 to a Windows pipe or redirect.** On Windows,
  accented text in a file could be misread, and output to a pipe crashed with
  `UnicodeEncodeError`.
- **`export dessem` exports a DECOMP deck that has no `dadgnl`**, with no GNL
  thermals; it failed with an internal error.
- **`convert newave` and `convert decomp` name the missing register when a
  deck lacks one they need** (a DECOMP deck with no `UH` records, a `dger.dat`
  with no study start); they crashed with an internal `AttributeError` or
  `TypeError`.
- **`export dessem` writes its files on Windows**; it stopped at the first one
  with `PermissionError`.
- **`convert --dry-run` wraps a long path in its listing** instead of cutting it
  short.
- **`compare decomp` reads each `dec_oper_*.csv` in the layout of the DECOMP
  release named in its banner**: with DECOMP 32.9 or later, deficit, marginal
  cost and the energy balance came from shifted `dec_oper_sist.csv` columns,
  and a DECOMP 31.0 output was read with a later release's columns. A release
  older than every known layout stops the comparison with a message naming it.
  Rerun `compare decomp` on DECOMP 32.9 or later results.
- **`compare` draws each line's capacity on the Network tab as the hours-weighted
  mean of its block limits**, the same weighting as the plotted flow: a line
  whose limit changes by block no longer shows a stage below its lower bound.

## [0.19.1] - 2026-10-26

Pairs the bridge with the **novomodelo 0.19.1** release and pins
`novomodelo-python` to it; convert again a DECOMP case whose boundary FCF an
earlier bridge imported.

### Added

- **`export dessem` exports water travel time** in the `mapcut`/`cortdeco`
  files; a case with water travel time used to be refused.
- **`compare newave` and `compare decomp` compare both models at their
  operating points.** The Productivity tab splits each plant's productivity
  gap into a part from the production functions and a part from where each
  model operates, with each model's fit inputs. NEWAVE's operating points
  need the `nwlistop.dat` plant list set to `999`.
- **Both `compare` reports net the penalties out of the lower bounds**, in a
  table under the Overview convergence chart.
- **`convert decomp` accepts decks with a multi-month trunk or with monthly
  stages only.**
- **`convert decomp` converts water travel time** (`VI`). The boundary cost
  then differs from DECOMP's by the value of the water in transit, and a note
  lists the plants.
- **New warnings in `convert`:**
  - plants whose turbined-flow limit lacks part of its `hidr.dat` data
    (`turbine-limit-data-missing`);
  - FPHA plants whose spill the source model keeps out of the tailrace, which
    Novomodelo cannot do yet (`fpha-spill-outside-tailrace`);
  - negative incremental inflows in a DECOMP deck.

### Changed

- **The FPHA is fitted as the source model fits it.** Results change for
  most FPHA plants, and the cases need the paired novomodelo release.
  - `convert newave` takes the reference volume from `volumes-referencia.csv`,
    fits turbined flow over NEWAVE's range and spillage up to twice the
    station's largest monthly mean inflow, and reads the levels of daily and
    run-of-river plants at the volume they are held at.
  - `convert decomp` fits over DECOMP's volume window and `FP` records,
    DECOMP's turbined range and twice the largest `mlt.dat` mean inflow, and
    gives a stage with a zero turbined limit zero productivity.
- **Turbined-flow and generation caps follow the source model.** `convert
  decomp` caps turbined flow stage by stage at DECOMP's own limit. `convert
  newave` caps generation at the plant's available power on every stage.
- **The bridge requires idecomp 1.17.1, pandas 3.1 and polars 2.1 or newer**,
  the releases it is tested with.
- **`convert decomp` lets `centralizado` renewable parks be curtailed**, from
  their `PEE-CONFIG-PER` state, as the cheapest way to absorb a surplus;
  results change for decks with such parks.

### Fixed

- **`convert decomp` couples the boundary cuts plant by plant, as DECOMP
  does.** Notes and warnings list the plants that borrow another plant's
  coefficients and what cannot be represented.
- **`convert decomp` reads values written without a decimal point as DECOMP
  does** (a `TG` cost `299` is 2.99).
- **`convert decomp` converts two conflicting flow restrictions on one
  plant** as soft constraints, as DECOMP does, with a warning, instead of
  failing.
- **Itaipu in `convert decomp`:** an `MP` or `FD` row without a frequency
  applies to both halves.
- **`convert decomp` reads a `dadgnl` with a single `GL` register.**
- **`convert newave` scores `level1` cut selection over the last two
  iterations**, as `lml1` did; 0.19.0 scored the whole run, which kept about
  three times as many cuts active and slowed training.
- **`compare decomp` puts DECOMP's cost breakdown at present value**, and
  adds its deficit, contracts and unitemized penalties.
- **`compare decomp` counts the ANDE load in Net Load and shows the system
  ENA in MW.**
- **`compare decomp` renders the report when DECOMP's lower bound
  overflowed.**
- **The convergence chart compares the source model's best upper bound with
  Novomodelo's best**, and `compare newave` also compares the per-iteration
  upper bounds.
- **`convert decomp` keeps the renewable parks of a `renovaveis` file
  that uses the `PEE-GER-PER-PAT` card**; they used to be dropped with no
  warning.
- **`convert decomp` converts more LIBs electrical restrictions**: those
  with `peq_` terms or with the `ger_usit` of a `dadgnl` GNL plant (its `GL`
  commanded generation), those declared only by
  `RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR` rows, and numbers such as
  `1E+31`.

## [0.19.0] - 2026-10-20

Pairs the bridge with the **novomodelo 0.19.0** release. novomodelo loads a
policy checkpoint only in the version that wrote it, so a DECOMP case whose
boundary FCF an earlier bridge imported must be converted again.

### Added

- **`export dessem` command** exports a solved Novomodelo case's policy checkpoint
  to the DECOMP-format `mapcut`/`cortdeco` binaries DESSEM reads as its future
  cost function. The command takes the DECOMP deck the case was converted
  from, `export dessem DECOMP_DIR CASE_DIR`. The deck supplies the output
  revision, the `hidr.dat` plant codes and each GNL plant's lag months from
  its `NL` record, and a deck whose operated hydro or GNL plants differ from
  the case's is refused. The checkpoint is read through
  `novomodelo-python`, cut values are converted from the run's cost scale to R$
  and then to DECOMP's 10³ R$, and each export records the conversion premises it applied in
  `export_manifest.json`; `--audit-csv` adds per-pool CSVs of the cuts as read
  and as written. GNL coefficients are written as zeros, and a policy carrying
  travel-time state is refused.
- **DECOMP: the `UH` spillage ceiling is converted.** Field 9 of the `UH`
  register, the plant's maximum spillage in m³/s, becomes a
  `max_spillage_m3s` bound in `constraints/hydro_bounds.parquet` for every
  stage; the field was ignored before. A blank field or DECOMP's default of
  1.0e+21 adds no bound, and where a single-plant `HQ` restriction on `QVER`
  also limits the plant, the lower ceiling applies. A zero ceiling is kept,
  so a plant fed only through a diversion channel, such as BELO MONTE, spills
  nothing, as in DECOMP.
- **NEWAVE: Pumping station conversion.** When the deck declares
  `ESTACAO-BOMBEAMENTO` and `ESTACAO-BOMBEAMENTO-SUBMERCADO` in `indices.csv`
  and the `ESTACOES BOMBEAMENTO` switch is on, the converter generates
  `system/pumping_stations.json` and `constraints/pumping_bounds.parquet`.
  Open-ended limit periods (blank `data_fim`) extend to the last stage.
- **NEWAVE: diversion channels.** A `CDESVIO` record in a plant's `USINA`
  block of `modif.dat` now gives that plant a diversion channel in
  `hydros.json`, to the record's target plant and up to its maximum flow, when
  the `CANAL DE DESVIO` switch of `dger.dat` is on. A maximum flow of
  9 999 999 m³/s or more, NEWAVE's value for no limit, gives a channel
  without a limit and is reported. Plants fed only by a
  channel, such as BELO MONTE below PIMENTAL, now receive that water. The
  `desvio` code of `hidr.dat` alone declares no channel. A record without a
  maximum flow, or whose target plant is not in the case, converts to no
  channel and is reported; with the switch off the records are ignored and
  reported.

### Changed

- **`novomodelo-python` is pinned to 0.19.0**, and `MIN_NOVOMODELO_VERSION`
  moves with it.
- **The bridge requires polars 2, pyarrow 26 and typer 0.27.3 or newer**, the
  releases it is tested with, so installing it into an existing environment
  upgrades them.
- **Both tracks simulate with the cuts active when training ended.**
  `config.json` now sets `simulation.cut_set` to `active` rather than leaving
  it to novomodelo's default, `all`, which also loads the cuts the selection
  deactivated and makes the simulation LPs larger than the training ones.
  `convert decomp` turns on no cut selection, so its simulation loads every
  trained cut either way. `convert newave` warns when `dger.dat` turns on the
  cut window (`janela_de_cortes`), which Novomodelo does not have: every cut is
  kept.
- **Both tracks supply each plant's own stored-energy productivity to
  novomodelo.** `system/hydro_energy_productivity.parquet` has a new
  `integrated_equivalent_productivity_mw_per_m3s` column, which novomodelo now
  requires. novomodelo sums it down the cascade for the integrated accumulated
  productivity and the maximum stored energy that VminOP and RHE read. The
  value is the source model's own convention: NEWAVE integrates the head of
  monthly reservoirs between minimum and maximum volume and takes the point
  at `volume_referencia` for the other plants, with each stage's `CFUGA` and
  `CMONT`, matching `pmo.dat`; DECOMP integrates the head of `M` and `S`
  reservoirs and takes the point for `D` plants, with each stage's `AC`
  overrides. The `equivalent_productivity_mw_per_m3s` column now sets only
  the generation productivity, so without the new column VminOP and RHE
  would weigh storage by novomodelo's integral of the plant geometry. A DECOMP
  FPHA plant now has a row as well, with a NULL generation productivity.
- **LIBS files are read from the files the deck declares, not by name.** The
  CSV inputs of the LIBS family were found by fixed file name or prefix; now
  each record is read from the file the deck's LIBS index lists for its key,
  as the source models read them. The index is `indices.csv` in a NEWAVE case
  directory and the file the `FA` register names in a DECOMP deck (the `FJ`
  register still names the tailrace-curve file on its own). A deck without an
  index has no LIBS records; an index key whose file is missing, an `FJ` that
  disagrees with the index, or renewable records spread over several files
  now fail the conversion. A file with a usual LIBS name that nothing declares
  is ignored, and `check` and `convert` warn about it on both tracks.
- **`convert decomp` pins the inflow non-negativity method to `penalty`.**
  `config.json` now carries `modeling.inflow_non_negativity.method` =
  `"penalty"` instead of `"truncation_with_penalty"`, the method 0.18.1 set
  and novomodelo's default. Its unbounded, priced inflow correction keeps the
  first forward pass feasible when a single-plant volume target (`HV`)
  becomes a hard storage floor at a later stage; under the bounded correction
  the boundary FCF import's one-iteration run can fail with an infeasible
  subproblem. `convert newave` keeps `truncation_with_penalty`.
- **VminOP (NEWAVE) and RHE (DECOMP) bound stored energy in MWh with novomodelo's
  MWh parameters.** The bridge no longer computes the integrated
  accumulated productivity itself: expressions reference novomodelo's
  `integrated_accumulated_productivity_mwh_per_hm3` (`@rho_acum_mwh_h{id}`,
  MWh/hm³) and `max_stored_energy_mwh` (`@earm_max_mwh_h{id}`, MWh). VminOP
  bounds useful stored energy,
  `Σ @rho_acum_mwh_h{id} * hydro_useful_volume_final(id) >=
  @pct_vminop_ree{code} * (Σ @earm_max_mwh_h{id})`, with the curve as a
  per-stage fraction. RHE bounds useful stored energy the same way, the base
  of the source model's `%EAMAX`: a percentage limit is a per-stage fraction
  `@pct_rhe{code}` of the maximum, and an absolute limit is converted from
  MWmês to MWh with the stage hours.
- **Every generic-constraint slack declares how novomodelo charges its penalty.**
  Each soft constraint now carries `slack.penalty_basis`, which novomodelo
  requires. VminOP and RHE are `per_unit`: the source model's penalty is
  charged per MWh of violation, so each stays one constraint per REE or
  record (`VminOP_<REE>`, `RHE_<code>`) on months of 672–744 h and on weekly
  DECOMP stages alike. Electric, `RE`, `HQ`, `HV` and LIBS constraints are
  `per_hour`, novomodelo's previous charge of penalty × the row's hours, so their
  costs do not change. The constraint families emitted after VminOP and RHE
  get lower ids than with one constraint per stage.
- **RHE (DECOMP) values each reservoir along its energy chain, as DECOMP
  does.** The chain follows the `AC JUSENA` energy link where the deck
  declares one, else the water route, so the Paraíba do Sul reservoirs count
  through NILO PECANHA, GUARAPIRANGA and BILLINGS through HENRY BORDEN, and
  ITAPARICA through COMP PAF-MOX (176), a plant outside the configuration
  that enters as a `per_stage` constant. A reservoir with an `EZ` record has
  its chain cut where it leaves its REE: the plants above the cut count in its
  own REE, and up to `EZ` % of its useful volume counts in the REE below the
  cut (SERRA MESA 55% in NORTE). A reservoir without its own `EZ` record
  counts its whole chain in its own REE. Chains that depart from the
  `hydros.json` water route are `expression` parameters over novomodelo's
  productivities, and their maximum stored energy reads the new computed
  `min_storage`/`max_storage` parameters (`@min_storage_h{id}`,
  `@max_storage_h{id}`, declared for every hydro on both tracks) instead of
  volumes written into the expression. On mar-26-rv2 every REE's maximum
  stored energy matches DECOMP's to within 0.01%; before, SUDESTE was 8.6% and NORDESTE 2.4% low and NORTE 37% high. A
  `decomp-rhe-ree-hydraulic-coupling` note lists the cut reservoirs with
  their `EZ` %. Because a generic constraint cannot cap a volume term, the
  share counts the whole volume; a `decomp-rhe-ez-cap-unmodeled` warning names
  any stage where that can make the constraint looser than DECOMP's. The
  `check decomp` note that `EZ` records are ignored is gone.
- **`compare` and `dashboard` read generic constraints from novomodelo's echo.**
  The Constraints tabs take each term's coefficient and each row's bounds
  from `output/generic_constraints/resolved_echo.parquet`, as the LP received
  them, instead of re-deriving them from the expression text and
  `generic_parameters.json`. VminOP and RHE are shown as one constraint per
  REE or record across their stages, and each penalty says whether it is
  charged per hour or per unit; VminOP reads as useful stored energy in MWh
  against the curve fraction of its maximum, and the source-model side
  weights `VARMUH` by the same coefficients. The DECOMP RHE achieved value is
  converted from stage-average MW to MWh. A constraint with a term the
  simulation output cannot value is left out of the novomodelo-side LHS instead of
  being evaluated partially.
- **`generic_parameters.json` declares the MWh per-hydro parameters.** Every
  hydro also gets `rho_eq_mwh_h{id}`, `rho_acum_mwh_h{id}` and
  `earm_max_mwh_h{id}` (novomodelo's `integrated_equivalent_productivity_mwh_per_hm3`,
  `integrated_accumulated_productivity_mwh_per_hm3` and `max_stored_energy_mwh`),
  and `rho_acum_h{id}` is always novomodelo's computed point productivity.
- **`convert newave` turns cut selection on with `level1`.** novomodelo removed
  the `lml1` method; the converted `config.json` now names `level1`, checked
  every iteration over the trial states of the whole run. Level-1 selection
  keeps exactly the cuts that are highest at some stored trial state, so
  results can differ from a run made with `lml1`.
- **`convert decomp` writes the boundary FCF in novomodelo's current policy
  format.** The checkpoint no longer carries a cut id or a pool's list of
  active cuts; each cut states its own activity.
- **`dashboard` reads novomodelo's per-pool cut-selection report.** The cut counts
  of a stage now sum the row pools of its nodes, and the pool size is read
  from `cuts_in_pool`.

### Fixed

- **The README links the published novomodelo documentation**,
  <https://docs.modelossetoreletrico.org.br/>, which the package's PyPI page
  shows too.
- **DECOMP: Itaipu's 50 Hz and 60 Hz `RE` limits bound only their own half.**
  A single-term `RE` whose `FU` term names a frequency now bounds that
  frequency's unit group in `constraints/hydro_unit_group_bounds.parquet`.
  Before, it bounded the whole plant in `constraints/hydro_bounds.parquet`,
  which capped Itaipu's total at one half's limit once novomodelo started capping
  a plant's total across its buses, and made novomodelo warn that the plant
  minimum had no effect. A ceiling above the half's installed capacity is
  clamped to it with one warning per unit group, and a frequency on any plant
  other than Itaipu stops the conversion.
- **NEWAVE: `CFUGA`/`CMONT` levels after the last record now follow the
  source model.** During the study, each `modif.dat` record holds until the
  next one. With the `dger.dat` seasonal flag on, the post-study repeats the
  last study year month by month. Previously, every month after the last
  record took the latest record naming that calendar month in any year, so a
  month declared only in an early year came back in the last study year and
  in every post-study year. That record could be, for example, Tucuruí's
  September and October tailrace in the first year. Per-stage productivity in
  `hydro_energy_productivity.parquet`, the generation caps and the
  stored-energy productivity change for those plants and stages.
- **`convert newave` gives every plant on a shared gauging station its own
  inflow series, and zero inflow on the artificial gauge.** Inflows were
  attributed per station, so when several plants shared one, only the last
  received a history and the others failed Novomodelo's validation, and the upstream
  stations of all of them were subtracted from that one plant. A deck that puts
  several plants on posto 300, NEWAVE's artificial gauge for plants without
  natural inflow, gave one plant a negative series and left the rest without
  history. Each plant now subtracts only its own upstream stations; a plant on
  posto 300 gets zero history, seasonal statistics and recent inflows, and an
  artificial plant upstream is not subtracted. Both tracks list the plants on
  the artificial gauge, and warn when a gauged plant sits below an artificial
  plant that has gauged plants further upstream. Cases without shared stations
  convert as before.
- **NEWAVE: every record of `modif.dat` is read.** The last record of the
  file was dropped, a plant with more than one `USINA` block kept only its
  first, and a file with a single block failed to convert. The records of all
  blocks now apply in file order, so PIMENTAL in a deck whose second block
  carries the `VAZMINT` series now gets those minimum outflows. A dated
  record that repeats a month now replaces the earlier one, where the larger
  value used to win, and before the study start the latest record is the one
  in force.
- **`convert decomp` routes bounded diversions to their target plant.** A
  plant whose single-term `QDES` restriction allowed a positive diversion but
  set no positive floor got diversion bounds and no Novomodelo diversion channel,
  so Novomodelo removed the diverted water from the system instead of passing it
  to the plant that receives it (such as TOCOS to LAJES and VIGARIO to
  FONTES AB). Every plant whose diversion can be positive now gets the
  channel to its `AC DESVIO` or `hidr.dat` target, limited by the `AC DESVIO`
  flow, and the `QDES` bounds still apply stage by stage. A floored plant
  whose target has no `AC DESVIO` limit now gets its channel instead of being
  reported. When the target plant is not in the case, the diversion ceiling
  is closed and reported, so the water stays in the plant's own river.
- **`convert decomp` leaves a diversion channel unlimited when DECOMP does.**
  A `desvio` without an `AC DESVIO` limit, or with the "no limit" value of
  9 999 999 m³/s or more, was capped at the receiving plant's turbine
  capacity, which DECOMP's own solutions exceed (MOXOTO to P.AFONSO 4). The
  channel now carries no limit, and a base `desvio` no longer writes a
  `max_diversion_m3s` bound. Channels given the "no limit" value are reported
  on both tracks.
- **`convert` refuses a case where diverted water reaches no plant.** Both
  `convert newave` and `convert decomp` now fail before writing when a plant
  can divert water (a positive diversion floor or ceiling) but has no
  diversion channel to a receiving plant, which Novomodelo rejects. The failure
  names each plant, the bound and its stages.
- **NEWAVE: Hydro plants referenced by pumping stations are no longer
  classified as fictitious.** Previously, zero-productivity reservoirs used
  for pumped storage (e.g., VIGÁRIO) were removed, which could break cascade
  topology and cause a RecursionError.
- **NEWAVE: Cascade cycle detection now raises a clear error instead of
  RecursionError.** The error names the cycle path and points to the fictitious
  classification as the likely cause.
- **`convert decomp` reads special-constraint coefficients stage by stage.**
  Each `FU`/`FT`/`FI`, `CQ` and `CV` line declares a coefficient from its
  `estagio` onward, but the reader kept a term's first coefficient for every
  stage and counted a term from the constraint's first stage even when the
  deck declares it later. A coefficient that changes between stages, or a
  term that joins later and is absent before that stage, as DECOMP reads it,
  is now a `per_stage` parameter `@coef_<family><code>_t<k>` in
  `generic_parameters.json`; a constant coefficient stays a literal, so decks
  without such lines convert as before. A single-term constraint lowers to an
  entity bound only when its coefficient is ±1 at every stage. A `RE`, `HQ`
  or `HV` with no coefficient at its first stage, a deck DECOMP rejects, now
  fails the conversion.
- **`convert newave` applies the FPHA plane reduction only when the case
  declares it.** A `tratamento-fpha.csv` in the case directory set
  `fpha_plane_reduction` even when `indices.csv` left out or commented out
  `HIDRELETRICA-FPHA-METODO-REDUCAO-CORTES`, the line that makes NEWAVE use
  it. Such a case now converts without the block, so Novomodelo keeps every FPHA
  plane, and FPHA results change for those cases.
- **A commented-out LIBS index line no longer triggers the DECOMP
  electrical-constraint warning.** The check scanned the raw index text, so
  an `&RESTRICAO-ELETRICA-ESPECIAL` line counted as present.
- **`convert newave` reads a Latin-1 `tratamento-fpha.csv`.** The file was
  read as UTF-8 only, so a Latin-1 one failed the conversion, while the
  electrical-constraint file was read as Latin-1 only. Decks mix the two
  encodings, so each of these files, and the LIBS index on both tracks, is
  now read as UTF-8 when it is valid UTF-8 and as Latin-1 otherwise.

## [0.18.1] - 2026-10-15

Pairs the bridge with the **novomodelo 0.18.1** release. novomodelo loads a
policy checkpoint only in the version that wrote it, so a DECOMP case whose
boundary FCF an earlier bridge imported must be converted again.

### Added

- **`check` and `convert` warn about tabs in fixed-column inputs**, on both
  tracks. The NEWAVE text files `arquivos.dat` names and DECOMP's
  `dadger`/`dadgnl` are read by column position, so a tab where the layout expects spaces shifts the fields
  after it; a DECOMP register line that starts with a tab is not read at all.
  The warning names each file and its lines (DECOMP comment lines are
  skipped), and a `check` that finds one reports ready with warnings.

### Changed

- **`novomodelo-python` is pinned to 0.18.1**, and `MIN_NOVOMODELO_VERSION`
  moves with it.
- **`convert decomp` sets the inflow non-negativity method.** `config.json`
  now carries `modeling.inflow_non_negativity.method` =
  `"truncation_with_penalty"`, the method `convert newave` already sets,
  instead of leaving it to novomodelo's default, which 0.18.1 moves from
  `penalty` to that method. The inflow slack is capped at the amount a plant's
  incremental inflow falls below zero, so it is zero wherever the tree's
  inflow is non-negative; under `penalty` it could add water at any inflow.
  DECOMP results can change where the LP used that slack.
- **NEWAVE comparisons can show negative novomodelo inflows.** From 0.18.1,
  novomodelo's truncation methods keep the PAR inflow raw: `inflow_m3s`,
  `incremental_inflow_m3s` and `incremental_inflow_energy_mw` report the raw
  draw, which can be negative, and `inflow_nonnegativity_slack_m3s` reports the
  correction that lifts it to zero in the water balance. `compare newave`
  compares the values novomodelo reports, so where the correction acts, the
  incremental inflow, the total inflow and the natural inflow energy are lower
  than under 0.18.0.

### Fixed

- **`convert decomp` fits each plant's FPHA over its whole storage range.**
  The fitting window was a band of ±10 % of useful volume around the initial
  storage. Below the band, novomodelo's production planes are negative at zero
  turbined flow, so a plant drawn down past the band's lower edge had to
  turbine a minimum flow; where its inflow could not supply that flow, the
  stage was infeasible and the boundary FCF import failed with "infeasible
  subproblem". Under the `penalty` inflow method the case solved, but the
  inflow slack supplied the missing water and inflated the costs. The window
  and the `hydro_geometry.parquet` volume grid now span the plant's storage
  envelope over the study (a single reference volume for a run-of-river
  plant), as `convert newave` fits its reservoirs over their whole storage
  range. DECOMP results change for every FPHA plant whose band did not cover
  its storage range.
- **A failed `convert` keeps the warnings found before the failure.** Both
  tracks reported only the error, so a warning that explained it, such as a
  tab that misaligned a fixed-column file, was lost. The rendered notes and the
  `--json` verdict now list those warnings next to the error.
- **`dashboard` builds for a case run with the simulation disabled.**
  novomodelo creates the `output/simulation/` directories even when it does not
  simulate, and the dashboard failed on the empty inflow-lag and
  generic-violation directories instead of treating the case as
  training-only.
- **`dashboard` builds for a simulation-only case.** A run with training
  disabled, simulating from a stored policy, writes no
  `output/training/convergence.parquet`, which the dashboard required. Such a
  case now gets no Training tab, its Overview takes the version, run date and
  duration from the simulation metadata, and its Performance tab leaves out
  the training sections and cards. A training-only case likewise gets no
  Simulation section or cards in the Performance tab.
- **Overview quick-look links highlight the tab they open.** They addressed
  the navigation buttons by position, so the wrong button was highlighted
  whenever the set of tabs differed from the one the positions assumed, as
  it does when the Stochastic Model tab is present.

## [0.18.0] - 2026-10-08

### Changed

- **BREAKING:** the product is renamed. The CLI and the package are
  `novomodelo-bridge` (`import novomodelo_bridge`), the configuration file is
  `novomodelo-bridge.toml`, environment variables such as
  `COBRE_BRIDGE_OUT_DIR` are now `NOVOMODELO_BRIDGE_OUT_DIR`, and the bridge
  converts cases for, and reads the outputs of, novomodelo 0.18.0 through
  `novomodelo-python`. Everything else behaves as in cobre-bridge 0.18.0.

# cobre-bridge history

## [cobre-bridge 0.18.0] - 2026-10-07

Pairs with cobre 0.18.0, which refuses policy checkpoints written by 0.17.0 or
earlier: convert a DECOMP case with an imported boundary again.

### Changed

- **`cobre-python` is pinned to exactly the paired cobre release**, so an
  installer cannot pick a cobre that refuses the converted boundary.

### Fixed

- **`compare` records the cobre version in its comparison manifest.**

## [0.17.0] - 2026-10-01

Pairs with cobre 0.17.0. A DECOMP case with an imported boundary runs only
under the cobre release that matches the installed `cobre-python`.

### Added

- **`modif.dat` `POTEFE`, `VOLCOTA` and `COTAREA` records are applied**;
  they were skipped without a warning.

### Fixed

- **NEWAVE hydros under expansion (`EE`) are converted** instead of dropped.
- **NEWAVE thermal limits follow `conft.dat`, `term.dat` and `expt.dat` as
  NEWAVE reads them**, and no longer produce bounds cobre rejects.
- **NEWAVE `S` plants hold their reference volume**, as `D` plants do.
- **NEWAVE `VAZMINT` records marked `PRE` or `POS` are converted**; they
  aborted the conversion.
- **NEWAVE electric constraints stop at the end of their declared period.**
- **A 600-posto `vazoes.dat` is read at its width.**
- **NEWAVE decks with empty or single-block files convert without false
  warnings**, and files named with another extension in `arquivos.dat` are
  read.
- **No GTMIN warning for a minimum the deck rounded to its capacity.**
- **DECOMP `RQ` minimum outflow is read per stage**, and released for
  run-of-river headwater plants as DECOMP does.
- **DECOMP `S` plants count as reservoirs.**
- **DECOMP GNL plants follow their `TG` records stage by stage.**
- **A plant with zero rated turbined flow or rated power stays on constant
  productivity** instead of making cobre's FPHA fit abort.
- **The dashboard's Stochastic Model tab renders again.**
- **`--log-file` creates missing parent directories.**
- **Failure output names the command that ran.**

## [0.16.0] - 2026-09-22

Pairs with cobre 0.16.0.

### Added

- **Data maps in Portuguese.** `docs/newave-data-map.md` and
  `docs/decomp-data-map.md` trace each converted field to the deck file,
  record and column it comes from, and list what is not converted yet.

### Changed

- **`dger.dat` switches are honoured**: inputs a switch turns off are left
  out, as NEWAVE leaves them out, and reported.
- **`cobre run <case>` loads the DECOMP boundary** without `--output`.
- **The README walks the check → convert → solve → compare → dashboard
  flow**, with per-track pages `docs/newave.md` and `docs/decomp.md`.

### Fixed

- **`modif.dat` volume records honour their unit column** (hm³ or % of
  useful volume).
- **`check decomp` and `convert decomp --help` no longer list converted
  inputs as deferred.**

## [0.15.0] - 2026-08-24

Pairs with cobre 0.15.0.

### Added

- **`convert decomp` carries GNL deliveries committed past the horizon.**
- **The boundary policy checkpoint describes its own layout**, so a
  mismatched one fails at load.

### Changed

- **Exit codes and `--json` agree**: an error status always comes with a
  non-zero exit code, and every failure emits the `--json` envelope.
- **`convert decomp` accepts `--force`**, as `convert newave` does.

### Fixed

- **Chart titles render again** under plotly.js 3.
- **`convert decomp` splits Itaipu's 50 Hz and 60 Hz groups across their
  buses with the ANDE load**, as DECOMP does.
- **The dashboard's VminOP and RHE charts** plot the constraint and its bound
  on one scale.
- **`compare` writes its JSON artifacts** instead of failing at export.

## [0.14.3] - 2026-08-19

Pairs with cobre 0.14.3.

### Fixed

- **`convert decomp` keeps the boundary's inflow-lag terms**, which were
  dropped when cobre loaded the boundary.

## [0.14.2] - 2026-08-18

Pairs with cobre 0.14.2.

### Added

- **`compare decomp` weights DECOMP's results across its scenario fan**, and
  the Overview cost includes the monthly fan stage.
- **`compare decomp` reads DECOMP's results from the deck directory**; the
  `saidas/` subfolder is no longer used.
- **`compare decomp` file exports and `--json` match the HTML report.**

### Changed

- **`cobre-python` is a required dependency**, so `convert decomp` works on
  a plain `pip install`. The `validation` and `test-roundtrip` extras are
  removed.
- **Error messages give a `pip install` or `--no-fcf` remedy** instead of
  developer build steps.

### Fixed

- **`convert newave` clamps per-stage hydro bounds into the plant's declared
  range**, with a warning, instead of writing bounds cobre rejects.
- **`convert decomp --boundary-fcf` works on lag-coupled decks.**
- **`compare decomp --json` no longer crashes on network corridors.**
- **`compare decomp` compares REE energy and convergence bounds in matching
  units.**
- **Dashboard per-submarket charts show only the real submarkets**, and the
  Constraints tab lays out tall grids correctly.

## [0.14.1] - 2026-08-18

Pairs with cobre 0.14.1; converted cases need cobre 0.14.1 or newer.

### Added

- **`compare decomp --format html` builds the full multi-tab report**, as
  `compare newave` does, plus REE energy, generic constraints and
  evaporation.

### Changed

- **`compare decomp --json` reports a within-tolerance `status`**, set by the
  new `--tolerance` option. The command still exits 0.

## [0.12.0] - 2026-07-22

Pairs with cobre 0.12.0; converted cases need cobre 0.12.0 or newer.

### Added

- **`convert newave` sets cobre's backward-pass scheduler from the deck's
  number of openings.**

## [0.10.0] - 2026-07-10

Pairs with cobre 0.10.0; converted cases need cobre 0.10.0 or newer.

### Changed

- **`compare results` is renamed `compare newave`.**
- **`convert --validate` skips** (`cobre-python-too-old`) when the installed
  `cobre-python` is older than the converted case needs.

### Removed

- **The `compare bounds` command**, its `[compare.bounds]` config table and
  its environment variable.

## [0.9.1] - 2026-06-27

Pairs with cobre 0.9.1, which fixes the discounting of future cost. Cases with
`NE` plants need cobre 0.9.1 or newer.

### Added

- **NEWAVE `NE` plants are converted**, with their dead-volume filling and
  unit entry schedule from `exph.dat`; they were dropped before.
- **`check newave`** reports a case's diagnostics without writing output.
- **`convert --dry-run`** runs the conversion without writing files.
- **`dashboard --open`** opens the dashboard in the browser.
- **`--json` on every command** prints one machine-readable verdict.
- **`--log-file PATH`** writes the full log to a file.
- **`cobre-bridge.toml` and `COBRE_BRIDGE_*` environment variables** set the
  `compare` defaults; flags override both.
- **`conversion_manifest.json`** records each conversion's source, versions
  and time.
- **`docs/cli.md`**, the command reference generated from the CLI.

### Changed

- **Storage and filling penalties are derived from the deficit cost**
  instead of fixed values.
- **`-v` shows INFO and `-vv` DEBUG**; a single `-v` used to show DEBUG.

### Fixed

- **The turbined-flow cap uses each stage's head**, so run-of-river plants
  such as STO ANTONIO and JIRAU are no longer under-capped.

## [0.8.2] - 2026-06-17

Pairs with cobre 0.8.2; converted cases need cobre 0.8.2 or newer.

### Added

- **FPHA cases are converted with FPHA production models**, fitted by cobre
  from the plant geometry and the `polinjus` tailrace curves, with the
  `volref_saz.dat` reference volumes and the `tratamento-fpha` plane
  reduction.
- **`compare results` compares the FPHA production functions** in the
  Productivity tab.

### Changed

- **The turbined-flow cap is head-corrected and the generation cap is the
  installed power**, so an FPHA reservoir's turbined cap no longer overshoots.

## [0.8.1] - 2026-06-13

Pairs with cobre 0.8.1.

### Added

- **`compare` writes queryable artifacts**: `comparison.parquet`,
  `summary.parquet`/`summary.json`, `top_divergences.json` and the
  `comparison.json` manifest.
- **Per-REE stored energy in the VminOP comparison.**

### Changed

- **`compare` takes `--format` and `--out-dir`.** Breaking: `--output`/`-o`
  is removed.

### Fixed

- **NEWAVE `S` plants are converted as reservoirs.**
- **Fictitious plants are identified by structure**, keeping orphaned
  reservoirs.
- **The `modif.dat` `VOLMIN` override applies to the initial storage.**
- **Thermal GTMIN follows `expt.dat` maintenance windows.**
- **Load-block indices are mapped correctly** for renewables and load
  factors.
- **The NEWAVE VminOP comparison uses linear stored energy.**
- **Truncation with penalty is the default inflow treatment.**

## [0.8.0] - 2026-06-01

### Added

- **`compare results` explains productivity**: static productivities against
  `pmo.dat`, realized productivity per stage and a table of each model's
  inputs.
- **The Overview cost breakdown adds thermal and other costs**, and sums
  NEWAVE's generic-violation parcels against Cobre's.
- **Each comparison reports `WithinTol` and `sMAPE`.**
- **The Energy Balance comparison reads the full-horizon net load** from
  nwlistop.
- **A warning for `curva.dat` FIXA penalization**, which Cobre does not
  support.
- **Per-stage hydro penalty overrides.**
- **`convert` exports the visited states** when the NEWAVE case exports them.

### Changed

- **Production-size dashboards are about 20 times smaller.**
- **VminOP constraints cover only real reservoirs**, with productivities that
  match `pmo.dat`.
- **NEWAVE penalty productivities match `pmo.dat`.**
- **GNL anticipated dispatch carries the `adterm.dat` values** instead of
  zeros.

### Fixed

- **Plant, line and case names are HTML-escaped** in the dashboard and the
  report.
- **Thermal GTMIN is kept when `FCMAX` lowers the maximum.**
- **Post-study thermal, exchange-group and seasonal values** follow NEWAVE.
- **`compare results` fails on unreadable Cobre output** instead of reporting
  no divergence, and uses the right line direction and thermal `POTEF`.

## [0.7.0] - 2026-05-24

### Added

- **GNL anticipated thermal dispatch** from `adterm.dat`.
- **A head-corrected turbined-flow cap**, as NEWAVE computes it.
- **The PIMENTAL → BELO MONTE diversion.**
- **NC plants.**
- **Hydro slack charts** in the dashboard and in `compare results`, with
  NEWAVE's withdrawal violations and the plant bounds overlaid.
- **`convert` logs the risk measure** it selects.

### Changed

- **Cut selection defaults to `lml1`.**
- **Inflow non-negativity defaults to `truncation_with_penalty`**, and its
  penalty sits above the withdrawal penalty.
- **`D` plants start at `volume_referencia`.**

### Fixed

- **Withdrawal slack labels in `compare results`** match NEWAVE's sign
  convention.
- **P10–P90 bands and hover** in the slack charts.
- **Pre-horizon GNL commitments, which cobre rejected, are zeroed with a
  warning.**

## [0.6.2] - 2026-05-21

### Added

- **`compare results` gains Network and Performance tabs**, per-bus Hydro
  Operation charts, more Hydro Details panels, per-plant summary tables of the
  largest differences, and thermal-generation cost cards.

### Changed

- **Withdrawal and evaporation are compared as realized values** on both
  sides, in m³/s.
- **`dsvagua.dat` is skipped when `dger.dat` turns other water uses off**, as
  NEWAVE does.
- **Non-simulated sources are must-run**, as in NEWAVE.

### Fixed

- **`dsvagua.dat` plant codes are read as plant codes**, not gauging
  stations; reconvert cases that have the file.
- **The Network tab lays out five or more lines.**

### Removed

- **The Network capacity heatmap, the Hydro Operation spillage-energy section
  and the `GHMAX_FPHC` overlay.**

## [0.6.1] - 2026-05-18

First release for cobre 0.6.x, with every change since 0.5.1.

### Added

- **Converted cases use cobre 0.6's production-model files**, with
  per-stage productivity for `CFUGA`/`CMONT` changes.
- **Stored energy (EARM) and natural inflow energy (ENA)** in the dashboard
  and the comparison report.
- **Plants whose cascade passes through NEWAVE fictitious plants** get the
  right downstream plant.
- **The PAR(p) order selection follows `dger.dat`.**
- **The VminOP bound uses each stage's productivity.**
- **Dashboards are about 40 % smaller.**

### Changed

- **Penalties follow NEWAVE's penalty families.**
- **Comparison charts show only the stages both models share**, with a
  unified hover.

### Fixed

- **The evaporation penalty is scaled by productivity again.**
- **`config.json` no longer carries the inflow penalty cost cobre ignores.**

## Earlier releases

Releases 0.4.0 through 0.5.1 predate this changelog; their history is in the
git log (`git log v0.4.0..v0.5.1`).
