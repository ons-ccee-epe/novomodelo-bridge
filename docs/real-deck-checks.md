# Real-deck checks

This page is for contributors. It catalogues the end-to-end checks that need
a whole real NEWAVE or DECOMP deck, which no test may read, and records what
each one needs so it can run as a test for everyone. It also records checks
run by hand on a real deck.

## Why they are not tests

A test that reads a real deck skips unless the deck is present under the
gitignored `example/` tree, and some also need a locally built `novomodelo`
binary at a fixed path under the developer's home directory. None of those
inputs is part of the repository, so:

- CI never runs such a test, and on any checkout whose local decks differ
  from the author's it skips silently. A test that has passed on one
  machine at one point in time is a snapshot, not a regression guard, and a
  permanent skip reads as coverage in the tree.
- Its pinned numbers come from decks no reviewer can open, so nobody can
  tell whether a pin encodes correct behaviour or a bug of the day.

The code these checks exercise keeps its unit tests on synthetic inputs; the
check against real data is what this page records.

## The policy

Every test runs from the repository alone. `tests/test_local_data_policy.py`
fails the build if any test module builds a path into `example/` or resolves
one through the developer's home directory. Real-format inputs are committed
as small excerpts under `tests/fixtures/` (NEWAVE result files, DECOMP result
files, novomodelo's contract schema and its example case), and the synthetic
mini-decks under `tests/decks/` drive the end-to-end conversions.

Each check's test code is in git history. To read one:

```bash
git log -S"<test function name>" --oneline -- tests   # the commit that removed it
git show <that commit>^:tests/<path to the module>    # the module as it was
```

## The checks and what each needs

The deck identifiers below name directories under `example/` on the author's
machine. They are not in the repository; treat each as "a deck with these
properties".

### A full NEWAVE case (`newave_rodada`, with its `cortesh.dat` and `cortes.dat`)

| Test (in git history) | Verified |
| --- | --- |
| `test_rule43_regression.py` (whole module) | Converting the case yields no `hydro_bounds.parquet` row whose `max_turbined_m3s` or `max_generation_mw` exceeds the plant's declared value in `hydros.json` (novomodelo's semantic rule 43), over at least a thousand rows. The in-pipeline mirror, `check_hydro_bounds_no_raising` in `src/novomodelo_bridge/core/emission_checks.py`, keeps its unit tests in `tests/core/test_emission_checks.py`. |
| `TestConvertLineBoundsRealDeckFidelity` in `test_convert_network.py` | Every per-block line-bound row equals the base capacity times the block factor recomputed independently from `sistema.dat` and `patamar.dat`, and the row count equals the number of genuinely differing (line, stage, block) combinations. |
| Six real-deck tests in `test_fcf_cortes.py` | Cut-file readers on a non-GNL deck: header facts (plant count, individualized layout, no GNL lag), record shapes at the boundary stage (one storage coefficient per plant, twelve inflow lags per plant, no GNL slots), per-cut provenance fields, which plants carry nonzero storage and lag coefficients, and the cut-family summary. |

### A full DECOMP deck with its cut files (`decomp-mar-26-rv2`), plus a novomodelo binary

| Test (in git history) | Verified |
| --- | --- |
| Three real-deck tests in `test_fcf_cortes.py` | Cut-file readers on a hybrid deck (aggregated stages then plant-space cuts): plant count after excluding fictitious plants, GNL slot width, boundary stage taken from the trailer, record count and raw column count, zero SAR columns, right-hand-side magnitude. |
| Three end-to-end tests in `test_fcf_importer.py` | Convert plus boundary import: every anticipated plant's covered ring lane is priced and its in-study lane is not; the post-study calendar has the expected shape; `novomodelo validate` reports zero case errors; a bounded `novomodelo run <case>` loads the boundary with no panic, no empty-lag warning, and no dropped delivery; the operator command `novomodelo-bridge convert decomp` run as a subprocess authors a populated boundary and reports it in the `--json` verdict. |

### The reduced DECOMP deck (`decomp-mar-26-rv2-reduced`, a two-leaf terminal fan)

| Test (in git history) | Verified |
| --- | --- |
| One end-to-end test in `test_fcf_importer.py` | The bootstrap resolves a real terminal node id (never the -1 sentinel), `policy.boundary.source_stage` equals that graph stage, and the already-committed months carry no dated ring slot while a signalled month does. |
| Two tests in `test_anticipated.py` | The already-committed set derived from the `gl` records matches the prior-revision markers in `relgnl` for SANTA CRUZ; a full conversion emits the seven-stage post-study calendar, prunes the post-study thermal bounds to the signalled stages, tiles the committed windows with the deck's own MW, and keeps the lead uncapped. |
| `test_anticipated_e2e.py` (whole module; also needs `novomodelo-python`'s checkpoint writer) | The CLI conversion with boundary import trains and simulates in-process; the anticipated-lanes output partition is populated; the post-horizon split matches the deck's declaration and the run reaches every post-study delivery. |
| Nine result-reader tests in `tests/comparators/test_decomp_readers.py` | Each reader returns rows with the expected columns on the deck's real result files. Four of them (`dec_oper_gnl.csv`, `dec_oper_ree.csv`, `decomp.tim`, `dec_desvfpha.rvN`) run against committed excerpts; the rest are listed under "Excerpts still to capture". |

### The reduced deck plus its solved novomodelo case (`novomodelo-mar-26-rv2-reduced`)

| Test (in git history) | Verified |
| --- | --- |
| Ten tests in `test_decomp_full_report_smoke.py` | `compare decomp` builds the full multi-tab report end to end: every navigation tab is present; the energy balance, network, cost, performance, constraints, REE, evaporation, and FPHA sections render with data; the `DECOMP` reference label leaves no `NEWAVE` literal. |
| One test in `tests/dashboard/test_energy_balance.py` | The block-hours-weighted system spillage rate on the solved case equals a pinned value (59,001.5 m³/s at capture), guarding against summing per-block rows without weighting. |

### A DECOMP deck with electrical-constraint files (`decomp-abr-26-lpp`), plus a novomodelo binary

| Check | Needs |
| --- | --- |
| Translation of the LIBs electrical-constraint file | Convert the deck: every term of every formula, inequality, override, expression and activation-rule condition translates without a conversion error. The constraints and expressions the file adds to `constraints/generic_constraints.json`, its rows of `constraints/generic_constraint_bounds.parquet` and its entries of `constraints/generic_parameters.json` hold none of the deck's term names (`ger_usih`, `ener_interc`, `se`, `re` and the rest of the table in [the DECOMP track](decomp.md#electrical-constraints)) and no DECOMP code where an entity id belongs; the names the deck gives its expressions, aliases and data terms stay. Then `novomodelo validate` on the converted case exits 0. The conversion needs only the deck, the validation the novomodelo binary. |

### A DECOMP deck carrying `VI` water travel time, plus a novomodelo binary

| Check | Verifies |
| --- | --- |
| Convert a deck with at least one operated `VI` arc, then `novomodelo run` the case to convergence | The transit-bucket cut generation produces a valid policy: training converges on a non-negative gap (no lower bound driven past the upper bound), and the solved case prices the in-transit water. `novomodelo validate` alone does not exercise this — it checks the `past_defluences` coverage rule at config time but not the cut arithmetic — so this needs the solver binary, not just the validator. The emission shape is unit-tested in `test_travel_time.py` and the loadability in `test_convert_decomp_e2e.py` (tier-2, `novomodelo validate`). |

### A full DECOMP deck with boundary cuts and `dadgnl`, converted, run by Novomodelo, compared and exported, with sparse ids

The deck needs cut files for the boundary, a `dadgnl` with GNL plants, and a plant set whose deck codes are not 0 to n-1, as a real deck's are. It is converted into a new directory, solved with novomodelo, then compared with `compare decomp` and exported with `export dessem` using `--output` set to a new directory. The committed mini decks reach none of the paths with sparse ids below, so no test does.

| Check | Passes when |
| --- | --- |
| `convert decomp` | The deck converts and exits 0. Every hydro id in `system/hydros.json` is the plant's `UH` code, every thermal id in `system/thermals.json` is the plant's `CT` code, and every bus id in `system/buses.json` is a `SB` code, with the `IV` node as bus 6. The auxiliary coupling plants, if the cuts need any, carry id 1000 plus the plant code. Every GNL thermal id is the plant's `TG` code. Every pumping station id in `system/pumping_stations.json` is the station's `UE` code, and `constraints/pumping_bounds.parquet` and the `pumping_flow` terms of `constraints/generic_constraints.json` name the stations by the same codes. |
| `novomodelo validate` and `novomodelo run` | The case is valid and the run loads the boundary cuts without a panic or a dropped delivery, so the cut file's plant order and the GNL slots meet the sparse ids. |
| LIBS electrical constraints | When the deck carries LIBS electrical files, each `constraint_<code>` in `constraints/generic_constraints.json` reads the plants, thermals and buses its terms name by their codes, and the run solves with them. |
| `compare decomp` | The comparison writes its report, and the plants it compares are the deck's, matched by name. The same deck converted by an earlier version, numbered by position, and its own run output give the same report. A copy of the case with a renamed plant is refused with exit 2 and `case-deck-mismatch`; the run output of an earlier conversion is refused the same way. |
| `export dessem` | The export succeeds. In `mapcut` and `cortdeco`, each plant's cut coefficients sit on the plant the deck code names, each submarket is its `SB` code, and the GNL coefficients sit on the GNL plants in `TG` order. |

This check has not been run yet.

### Vendored novomodelo files

Four tests in `tests/decomp/test_contracts.py` read novomodelo's
`energy_contracts.schema.json` and its `d41-energy-contracts` example from
copies vendored under `tests/fixtures/novomodelo_schemas/` and
`tests/fixtures/novomodelo_d41/`, so the tests run everywhere. Refresh both
copies from the novomodelo repository whenever `MIN_NOVOMODELO_VERSION` moves.

`tests/fixtures/novomodelo_contracts/` holds the contract fixtures that
novomodelo owns and its own loader accepts, `generic_constraints_contract.json`
and `generic_constraint_bounds_contract.parquet`, and
`tests/fixtures/novomodelo_schemas/` holds novomodelo's
`generic_constraints.schema.json` and `generic_parameters.schema.json`.
`tests/decomp/test_generic_constraints_contract.py` converts synthetic cards,
in their long and their short forms, and checks that the generic-constraints
document equals the JSON fixture byte for byte, that the bounds table equals
the Parquet fixture column by column (names, types, nullability and values,
since the Parquet bytes carry the writer's version), that the fixture, the
document and the parameter entries validate against the two schemas, and that
every `@name` the texts cite is a declared expression or parameter. These four
files are `cp` copies from the novomodelo repository: when novomodelo changes
one, copy it again; never edit it here or generate it from the emitter. A
failing contract test means the two repositories now disagree on the format,
not that a fixture is out of date and needs regenerating: settle the change in
whichever repository is wrong.

## Checks run by hand

These checks are run by hand and recorded so they can be repeated.

### The reduced DECOMP deck, run by DECOMP with its coupling report

| Check | Verified |
| --- | --- |
| Boundary coupling convention | Run with `IR ACOPLA` and `IR CORTES` added to a copy of `dadger.rvN`, DECOMP reports each boundary cut's terms and the inflows it evaluates them on. In each terminal scenario, the largest cut re-evaluated from the deck alone reproduces the cost-to-go value DECOMP reports to within a relative 5×10⁻⁷: the constant term, plus the storage terms of the `M` and `S` plants above their minimum volume, plus the inflow-lag terms on the coupling gauges, all scaled by the mean month, plus the GNL terms. Copying a downstream reservoir's storage price onto in-transit water breaks the match, so that deck's boundary prices no water in transit. Captured with DECOMP 32.0.1 in October 2026. |

### The reduced DECOMP deck, converted and trained by Novomodelo

| Check | Verified |
| --- | --- |
| Per-plant lag-1 points against DECOMP's `IR ACOPLA` listing | `convert decomp` on the reduced deck and `novomodelo run` on the converted case, with the stopping rules its `config.json` carries, which stop training on the gap rule at iteration 12 and simulate 2 scenarios. A plant's lag-1 point, the inflow at which the boundary cut evaluates its first inflow lag, is rebuilt from `output/simulation/hydros` as `W·z₂ + w·z₃`, where `z` is a stage's `incremental_inflow_m3s`, stage 2 (28 March to 4 April) and stage 3 (4 April to 1 May) are the two stages that reach April, and `W` and `w` are the hours each spends in April over April's 720 hours, read from `stages.json`: 72/720 = 0.1 and 648/720 = 0.9. It is compared with the plant's `LAG=1` `QINCR` in the calculation listing DECOMP writes under `IR ACOPLA`, for one cut and one scenario (cut 1, scenario 1), divided by 730.5 h × 3600 s / 10⁶ (hm³ per m³/s), within an absolute 1×10⁻⁶ m³/s. The Novomodelo scenario compared is the one whose stage-3 incremental inflows equal DECOMP's stage-4 scenario 1: their largest difference is 0 m³/s over 149 plants, against 11886 m³/s for DECOMP's scenario 2. All 151 plants compared are within the tolerance, and the largest difference is 1.8×10⁻¹² m³/s (TUCURUI). They are the 169 converted plants less the 18 whose cut inflow is read on another posto (37, 76, 77, 107, 117, 118, 119, 124, 125, 129, 130, 131, 146, 169, 180, 181, 288, 314), the plants the note `boundary-fcf-coupling-auxiliary-plants` lists. They include ESTRELA (260), the `NW` plant, and SALTO (262), the plant below it, whose inflow the conversion splits between them: 109.4 and 36.2 m³/s, within 1.4×10⁻¹⁴ and 7.1×10⁻¹⁵. No compared plant has a non-zero inflow non-negativity slack in stage 2 or 3. Captured with DECOMP 32.0.1 and a novomodelo 0.20.0 build of commit 25cee797 in November 2026. |
| Boundary cost against the converted cuts | This row compares Novomodelo's θ with the converted cuts evaluated at Novomodelo's own terminal state, not with DECOMP's future cost; the lag-1 row above is this check's only comparison with DECOMP. On the same case and run, the active cuts of the terminal pool in the case's `boundary/` (10000 of 10000), with intercepts and coefficients in dollars, are evaluated at the state each simulated scenario leaves its last stage in, one value for each of the pool's 2208 slots: a hydro's `storage_final_hm3`; for its first inflow lag, the lag-1 point of the row above, and for lag depth `d ≥ 2`, the stage's incoming lag `d − 2` from `output/simulation/inflow_lags`; for a transit bucket, `in_transit_volume_hm3` from `in_transit`; for a GNL thermal slot, the `carried_committed_mw` of the `anticipated_lanes` row of the stage where the thermal's 1512 h lead time puts the decision for that slot's delivery interval. The three post-study stages before the first slot (1 May, 2 to 9 May and 9 to 16 May) are fixed deliveries and belong to no slot. The largest cut value is compared with θ_T, the last stage's `future_cost` divided by θ's objective coefficient in the stage LP, which is the stage's one-step discount factor 1/(1+0.12)^(27/365.25) = 0.99166 and not the cumulative `discount_factor` of the `costs` table, within a relative 5×10⁻⁷. The relative difference is 2.0×10⁻¹⁶ in the first scenario (θ_T of 1.19396×10¹² $) and 4.4×10⁻¹⁶ in the second (1.11054×10¹² $). The terminal pool the run installs has the same 2208 slots and the same intercepts to 1.1×10⁻¹⁶. Its coefficients differ only on the two in-transit slots of SOBRADINHO which carry no arrival date because they fall past the post-study water calendar, and which `boundary/` prices and the installed pool does not; both scenarios hold 0 hm³ in them, so the installed cuts evaluated at the same states give the same values. The last-stage inflow terms of the 18 plants whose cut inflow is read on another posto are missing from the converted cuts and from the LP alike, so they cancel in this comparison. Captured with DECOMP 32.0.1 and a novomodelo 0.20.0 build of commit 25cee797 in November 2026, before the conversion wrote the auxiliary plants of the note `boundary-fcf-coupling-auxiliary-plants`, which carry those terms in the cuts and the LP; the cancellation and the counts above are those of a case without them. |

### The reduced DECOMP deck with water travel time, exported back to DECOMP's cut files

| Check | Verified |
| --- | --- |
| `export dessem` against DECOMP's own `mapcut` and `cortdeco` | DECOMP run on the reduced deck writes its own pair, and `convert decomp`, `novomodelo run` and `export dessem` on the same deck write the bridge's. Register 6's integers through the lag-start array and every travel-time record match byte for byte, and each node's latest cut values the in-transit water within 0.2% of DECOMP's. Two runs on edited copies of `dadger.rvN`, one with a `VI` travel time of 100 h and one with the two `VI` records swapped, fixed the conventions the unit tests pin in `test_travel_time.py`, `test_layout.py` and `test_mapcut_writer.py`: the lag array is stage-major with plants inner, the plants are numbered in `VI` record order, and the in-transit coefficients are lag-major with plants inner. Captured with DECOMP 32.0.1 in October 2026. |

### A full DECOMP deck with water travel time, whose last stages leave transit buckets undated

| Check | Verified |
| --- | --- |
| `export dessem` on transit buckets past the study end | On a seven-stage deck whose two plants, each with a 360 h travel time, leave transit buckets undated in its last stages, the export completes, reports three undated buckets in the travel-time note and, in its log, one in the fifth stage's pool and two in the sixth's, raises no dropped-coefficient warning (every cut's coefficient on them is zero), and writes a pair that passes the read-back check. The first four stages' pools carry no undated bucket, so the undated-bucket rule does not touch their in-transit coefficients. Captured with novomodelo 0.19.1 in October 2026. |

### The reduced DECOMP deck and a monthly-stage deck, run by DECOMP with its turbined-flow report

| Check | Verified |
| --- | --- |
| Turbined-flow limit against DECOMP's `avl_turb_max.csv` | With `IR ARQCSV`, DECOMP writes `avl_turb_max.csv`, whose `Qmax dc pl` column is the turbined-flow limit it applies to each plant on each stage. The bridge side is the sum of the plant's unit-group limits for the stage, read from `hydro_unit_group_bounds.parquet` or else the group's envelope in `hydros.json`; for Itaipu it is capped by the plant's `max_turbined_m3s` row in `hydro_bounds.parquet`. Every plant matches within 0.5% on every stage DECOMP reports, on both decks, and no fixed point fails to converge. The largest difference is Itaipu, above DECOMP's limit, because the turbined-flow limit leaves its `VL` lateral inflow out of the tailrace level. Captured with DECOMP 32.0.1 in October 2026. |

### The reduced DECOMP deck and a monthly-stage deck, run by DECOMP with their FPHA reports

| Check | Verified |
| --- | --- |
| DECOMP's plane form and exact production function | DECOMP's planes in `avl_cortesfpha_dec.rvN`, evaluated with the storage above the `hidr.dat` minimum and the `VU` lateral flow of the same block, reproduce the `Ghid (FPHA)` column of `dec_desvfpha.rvN`, so the comparison reads them in that form. The exact production function rebuilt from the deck (cota polynomial, `polinjus` families read at the downstream plant's printed forebay, `VL`, `VU` and `VA` flows, `hidr.dat` losses, the `eco_fpha_.rvN` generation limit) reproduces its `Ghid (FPH)` column on the reduced deck within 0.004 MW at the median point and 0.62 MW at the worst, a plant with a drowned tailrace. The monthly deck's run writes no `dec_desvfpha.rvN`, which is why the comparison does not depend on it. The unit tests in `tests/comparators/test_decomp_operating_points.py` pin the same conventions on one plant's committed excerpt. Captured with DECOMP 32.0.1 in October 2026. |

### `decomp-out-26-rv0`, with AC levels below the `hidr.dat` range, run by DECOMP and trained by Novomodelo

The October 2026 RV0 PMO, with six weekly stages from 26/09/2026 and November as a monthly stage, and DECOMP's `avl_cortesfpha_dec.rvN`, `eco_fpha_.rvN`, `dec_oper_evap.csv` and `dec_oper_usih.csv`. Its dated `AC COTVOL` records hold JIRAU (285) at 82.50 m on stages 0 to 4, 83.30 m on stage 5 and 84.47 m on stage 6; STO ANTONIO (287) at 71.30 m on every stage; and BELO MONTE (288) and PIMENTAL (314) at 95.32 m on stages 0 to 4 and 96.01 m on stages 5 and 6, where their dated `AC VOLMIN` and `AC VOLMAX` hold the storage at 1715.01 hm³ and then 1934.91 hm³. The 82.50 m and 95.32 m levels lie below the level of each plant's `hidr.dat` minimum volume, 82.575 m and 95.499 m, and `convert decomp` prolongs the plant's volume-cota polynomial below that minimum down to them. P. ESTRELA (135) and CACU (311) carry undated `AC VOLMIN = VOLMAX` records that hold them at one level on every stage, 95.37 hm³ and 214.08 hm³. The case was converted into a new directory without boundary cuts, as `convert decomp --no-fcf` writes it, and novomodelo trained it for two iterations, writing its output under the case, in `case/output`: `compare decomp` takes the case as the parent of the output directory it is given, and with the output elsewhere it finds no storage floor and compares absolute storage. Stage ids are 0-based, and DECOMP's period is the stage id plus 1. Two tests run the first row's comparison on the mini deck: `test_dated_cotvol_fpha_matches_decomp_planes` against the excerpts in `tests/fixtures/decomp_results_dated_cotvol/`, from the March 2026 RV2 PMO, whose levels all lie within the plants' `hidr.dat` volume ranges, and `test_ac_levels_below_the_range_match_the_october_decomp_planes` against this deck's JIRAU and BELO MONTE excerpts for periods 1 to 4 in `tests/fixtures/decomp_results_ac_levels_below_range/`, on a copy of the mini deck that carries this deck's `AC` levels.

| Check | Verified |
| --- | --- |
| FPHA generation and forebay level | On all seven stages of JIRAU, BELO MONTE and PIMENTAL, the lowest of the planes novomodelo fits, `kappa·gamma_0 + gamma_v·V + gamma_q·Q` from `hydro_models/fpha_hyperplanes.parquet` with `V` the absolute storage, is compared with the lowest of the period's planes in `avl_cortesfpha_dec.rvN`, `FCorrec·(RHS + Coef. Vutil·V_u + Coef. Qtur·Q)` with `V_u` the storage above the `hidr.dat` minimum. Both are evaluated at 5 turbined flows evenly spaced from 0 to the period's `Qmax` in `eco_fpha_.rvN`, at that file's storage (its `Vmin` equals its `Vmax`), with spillage and lateral flow at zero. The largest gap is 1.4×10⁻⁴ of DECOMP's generation at `Qmax` (BELO MONTE, stage 6: 1.36 MW of 9777.8 MW), within the 1% tolerance. On the same stages, `system/hydro_geometry.parquet`, interpolated linearly at the stage's `fitting_window` volume in `system/hydro_production_models.json`, gives the `AC COTVOL` level within 3×10⁻¹⁴ m, within the 0.01 m tolerance, because the stage's volume and level are a row of the table. It needs the deck's two FPHA reports and the trained case's `hydro_models/`. Captured with DECOMP 32.15.1 and novomodelo 0.23.2 in December 2026. |
| Stages below the `hidr.dat` minimum volume | On stages 0 to 4 of JIRAU, BELO MONTE and PIMENTAL, the `fitting_window` lies below the plant's `hidr.dat` minimum volume, on the prolonged polynomial: 1239.916 hm³ for JIRAU, under its 1249.83 hm³, where the polynomial gives the 82.50 m level, and 1715.01 hm³ for BELO MONTE and PIMENTAL, their `AC VOLMIN = VOLMAX` storage, under their 1770.93 hm³, where the polynomial gives 95.319 m, 0.0008 m below the 95.32 m level. With the first row's method, the largest generation gap is 1.8×10⁻⁶ of DECOMP's generation at `Qmax` for JIRAU (0.0035 MW of 1894.5 MW), 7.1×10⁻⁵ for BELO MONTE (stage 4: 0.70 MW of 9777.8 MW) and 4.2×10⁻⁸ for PIMENTAL (10⁻⁵ MW of 233.1 MW), within the 1% tolerance, and the geometry gives the `AC COTVOL` level at the window volume with a gap of 0 m, within the 0.01 m tolerance. It needs the same reports and case. Captured with DECOMP 32.15.1 and novomodelo 0.23.2 in December 2026. |
| The first stage at a new level | Stage 5 is the first at a new level for JIRAU (83.30 m), BELO MONTE and PIMENTAL (96.01 m), and stage 6 for JIRAU again (84.47 m). Each starts a stage range in `system/hydro_production_models.json` whose `fitting_window` is the new level's volume, 1349.365 and then 1526.502 hm³ for JIRAU and 1934.910 hm³ for BELO MONTE and PIMENTAL, the volumes `decomp-ac-cotvol-held-levels` lists. On stages 5 and 6 of the three plants, the first row's comparisons hold: the generation within 1.4×10⁻⁴ of DECOMP's at `Qmax` (BELO MONTE, stage 6, still at stage 5's level: 1.36 MW of 9777.8 MW), and the level within 2.8×10⁻¹⁴ m. It needs the same reports and case. Captured with DECOMP 32.15.1 and novomodelo 0.23.2 in December 2026. |
| Evaporation area against `dec_oper_evap.csv` | For each stage of JIRAU, STO ANTONIO, BELO MONTE, P. ESTRELA and CACU, DECOMP's area is the `Evap. Calc` volume of `dec_oper_evap.csv` (hm³ over the stage, from the period's first row: the monthly stage has one row per scenario) turned into km² as E·730.5 / (k·10⁻³·h), with `h` the stage's hours and `k` the plant's coefficient (mm) for the stage's operative month, `hidr.dat`'s with `AC COFEVA` applied. Novomodelo's is the stage's `intercept_m3s` in `hydro_models/evaporation_models.parquet` divided by k/(86.4·d) m³/s per km², with `k` the coefficient of the month the stage starts in, as `system/hydros.json` gives it, and `d` that month's days. PIMENTAL's coefficient is zero in every month, so neither model evaporates it. `Evap. Calc` is printed to 0.01 hm³, so DECOMP's area is known within half that step, the tolerance here: ±0.27 km² on a week and ±0.10 km² in November for JIRAU and STO ANTONIO (k = −82 and −66 mm), ±1.21 and ±0.16 km² for BELO MONTE (18 and 41 mm), ±0.68 and ±2.11 km² for P. ESTRELA (32 and 3 mm), and ±1.14 and ±0.91 km² for CACU (19 and 7 mm). In the months whose stages sit at one level the tolerance holds: STO ANTONIO is 0.12 km² below `Evap. Calc` on every week and 0.07 km² below in November, P. ESTRELA 0.33 and 0.18 km² above, CACU 0.03 and 0.32 km² below, and JIRAU and BELO MONTE are 0.02 and 0.66 km² below on stage 0, the only stage starting in September, and 0.01 km² above and 0.04 km² below in November. October is the month whose stages sit at different levels, for JIRAU (82.50 m on stages 1 to 4, 83.30 m on stage 5) and BELO MONTE (95.32 m and 96.01 m), and there the tolerance does not hold on any stage. Novomodelo reads one area per plant and month, at the month's volume in `system/hydros.json`, the hours-weighted mean of the volumes of the stages starting in it: 1261.806 hm³ for JIRAU and 1758.99 hm³ for BELO MONTE in October. DECOMP reads each stage's own area: against `Evap. Calc`, stages 1 to 4 are 1.75 km² (JIRAU) and 4.05 km² (BELO MONTE) above and stage 5 is 7.26 km² and 17.69 km² below, while the October mean weighted by hours is 0.05 km² and 0.30 km² below, within the tolerance. The October gap is that one monthly area spread over stages at two levels. It needs `dec_oper_evap.csv` and the trained case's `hydro_models/`. Captured with DECOMP 32.15.1 and novomodelo 0.23.2 in December 2026. |
| Useful volume of the plants held at one level | DECOMP gives P. ESTRELA, CACU, BELO MONTE and PIMENTAL no useful storage: `dec_oper_usih.csv` reports a useful maximum of 0 hm³ for each, and `dec_oper_evap.csv` a useful storage of 0 hm³ at the start and end of every stage. In the case, P. ESTRELA and CACU declare `[X, X]` in `system/hydros.json`, at 95.37 and 214.08 hm³, so their useful storage measured from the entity minimum is zero and they carry no storage floor. BELO MONTE and PIMENTAL, run-of-river, declare the range widened to 1715.01 to 2276.29 hm³, and `constraints/hydro_bounds.parquet` locks them at 2276.29 hm³ on every stage, the storage floor `compare decomp`, `dashboard` and `export dessem` read stage by stage. `compare decomp`, given the deck and `case/output` with `--format parquet`, writes the `storage_final_hm3` rows of `comparison.parquet` (DECOMP's side labelled `newave`), where Novomodelo's useful storage of the four plants is within 9.1×10⁻¹³ hm³ of DECOMP's 0 on all seven stages (BELO MONTE), within the 10⁻⁶ hm³ tolerance. TUCURUI (275), whose `HV` sets equal `LV` limits on stages 5 and 6 only, so that `constraints/hydro_bounds.parquet` holds its storage at 32086.0 and 24507.9 hm³ there, carries no storage floor and is measured from its entity minimum, 11293.0 hm³, as DECOMP measures it: on those stages Novomodelo's useful storage matches DECOMP's 20793.0 and 13214.9 hm³ within 7.3×10⁻¹² hm³. It needs `dec_oper_usih.csv`, `dec_oper_evap.csv` and the trained case, with its output under it. Captured with DECOMP 32.15.1 and novomodelo 0.23.2 in December 2026. |

### A January DECOMP deck, whose first week starts in December

| Check | Verified |
| --- | --- |
| Dated `AC` records against DECOMP's `oper_disp_usih.csv` | On the January 2026 PMO, whose `DT` week starts on 27/12/2025, the dated `AC` records name January weeks 1 to 6 and February week 1, all with the year. Each plant's available generation on each stage, the sum of its unit groups' `max_generation_mw` read from `hydro_unit_group_bounds.parquet` or else the group's envelope in `hydros.json`, matches the `GhidrMax` column of DECOMP's `oper_disp_usih.csv` to its print resolution on every plant and stage. That includes the first week, where `AC NUMMAQ` takes Tucuruí's third set from 11 to 9 machines. Itaipu's rows are per block and also carry its `RE` ceilings, so its availability is read with those ceilings set apart. A three-iteration `novomodelo run` of the converted case loads the same per-stage unit-group limits, as its `training/dictionaries/bounds.parquet` shows; no full run is needed for this check. The unit tests in `tests/decomp/test_cadastro_calendar.py` and `tests/decomp/test_cadastro_machine.py` pin the same week resolution on a synthetic January calendar. Captured with DECOMP 32.0.1 and novomodelo 0.19.1 in November 2026. |
| Boundary future cost against `relato2.rvN` | On the January 2026 PMO, whose `vazoes.rvN` holds eleven monthly observations and no weekly ones, `convert decomp` writes every hydro's `recent_inflows` in `boundary_conditions.json` from February to December 2025, the last ending at the study start. The converted boundary cuts are evaluated, as in the reduced-deck row "Boundary cost against the converted cuts", at the state each scenario leaves the last stage in, with each hydro's storage replaced by DECOMP's end storage (`VutilFim` of `dec_oper_usih.csv` plus the plant's minimum) and the first inflow lag raised by the last-stage inflow of the plants whose cut inflow is read on another posto. Divided by the last stage's discount factor, 1.12^(22/365.25), the largest cut gives the "Valor esperado do custo futuro" of `relato2.rvN` within a relative 1×10⁻⁴ in each scenario, and it is the cut DECOMP binds. With the observations dated from the `DT` month instead, the same evaluation is about 1% off. Captured with DECOMP 32.0.1 and a novomodelo 0.20.0 build in November 2026, before the conversion wrote the auxiliary plants of the note `boundary-fcf-coupling-auxiliary-plants`, which carry that last-stage inflow in a converted case; the raised lag stands in for them. |
| `export dessem` right-hand sides in useful volume against a `cortdeco` shifted by hand | `convert decomp` on the January 2026 PMO, `novomodelo run` on the case and `export dessem --audit-csv` gave a total-volume `cortdeco`, which a standalone script then shifted: it added to each record's right-hand side, after the division by 1000, each written plant's `pi_varm` times its `reservoir.min_storage_hm3` in `system/hydros.json`, and checked the result against the intercepts of the ECO CSVs. `export dessem` with premise P17, run on the same case with `--output` set to a new directory, writes 925 records whose right-hand sides agree with the shifted file's within a relative 1.1×10⁻¹⁵, 597 of them bit for bit; the others differ only by where the division by 1000 falls. Every other byte of every record equals the total-volume export's, and so do `mapcut` and the ECO CSVs. All 168 written plants have a positive minimum, and 102 of them run of the river, their minimum equal to their maximum. The 19 coupling auxiliary plants, priced in every cut, have a zero minimum, so leaving them out of the shift changes nothing. The plant marked `NW` has a zero storage coefficient in every cut, so the check does not exercise P16's frozen storage beside the shift; `TestUsefulVolumeRhs` in `tests/dessem/test_pipeline_integration.py` does. The deck's dated `AC VOLMIN` records name two run-of-river plants, which keep their `reservoir.min_storage_hm3`, so no reservoir's minimum varies across the stages and the check does not reach the per-stage minimum that `TestStageMinimumRhs` in `tests/dessem/test_pipeline_integration.py` pins. The reference is the bridge's own convention, not a DESSEM run. Captured with novomodelo 0.22.0 in December 2026. |
| `export dessem` `infofcf.dat` with two GNL plants in one submarket | On the January 2026 PMO, whose three GNL plants all have a lag of 2 months, LUIZORMELO (15) and SANTA CRUZ (86) in submarket 1 and PSERGIPE I (224) in submarket 3, `export dessem` with `--output` set to a new directory, run on its case solved with a simulation of 116 scenarios over seven stages, exits 0 and writes `infofcf.dat` beside the pair, and `export_manifest.json` lists it under `outputs`. The two plants of submarket 1 share one SISGNL, so the file holds SISGNL for submarkets 1 and 3 only, with DURPAT 84.00, 224.00 and 220.00 h, the load-block hours of the last study stage, once per SISGNL. All nine FCFFIX GTERF values are 0.00, including each plant's first block, which the simulation holds as -0.0, and the export raises no `dessem-fcf-gnl-generation-varies` warning. TVIAG lists plants 156 and 162. BENFUT holds one value per SB submarket and stage, equal at 2 decimals to the spot-price means computed separately from the case files: 161.93, 160.38, 157.98 and 156.92 in the first four stages for every submarket but N, which holds 289.25 in the first six stages and 289.45 in the seventh; 153.79 and 151.09 for SE and S and 151.05 and 150.84 for NE and FC in the fifth and sixth stages; and 123.55 for SE, 124.96 for S and 104.86 for NE and FC in the seventh. `read_infofcf` (`src/novomodelo_bridge/dessem/exporters/fcf/core/infofcf_writer.py`) reads the file back, and its bytes equal the rendering of the expected records. `mapcut.rv0` and `cortdeco.rv0` are byte-identical to the pair the 0.23.2 release writes on the same case. Captured with the first novomodelo-bridge source that writes `infofcf.dat`, novomodelo-python 0.23.2 and the case solved by novomodelo 0.23.0, in December 2026. The `DURPAT` and `GTERF` values of this row follow the earlier rule, the last study stage's load-block hours and generation; the check has not been repeated on this deck since. |

### A NEWAVE FPHA run with every plant's nwlistop tables, plus its solved novomodelo case

| Check | Verified |
| --- | --- |
| NEWAVE's operating-point conventions against its printed heads and exact production | With the `nwlistop.dat` plant list set to `999`, nwlistop writes each plant's per-block generation, flows, storage, heads (`hmont`, `hjus`, `hliq`) and exact production (`gh_fphexat`). The planes in `fpha_cortes.csv`, evaluated with the stage's mean storage above the `hidr.dat` minimum, reproduce `ghiduh`. The exact production function rebuilt from the deck (cota polynomial at that storage, `polinjus` families read at the downstream plant's forebay at the same point, spill in the tailrace only where `hidr.dat` says it reaches it, `hidr.dat` losses, the `fpha_eco.csv` generation limit) reproduces `gh_fphexat` for every plant and stage within 0.07 MW, the print resolution of a block's MWmes divided by its share of the month. `compare newave` reports that gap in the fit-inputs table, so rerunning it on such a run repeats the check. The unit tests in `tests/comparators/test_newave_operating_points.py` pin the storage, generation and tie conventions on the mini-deck. Captured on a September 2024 case with a historical final simulation, NEWAVE 30.0.4, in October 2026. |

### A LIBs shadow-process DECOMP deck, with its parks on either generation card

| Check | Verified |
| --- | --- |
| `PEE-GER-PER-PAT` read like `PEE-GER-PER-PAT-CEN` | The deck declares its parks' generation on the scenario-free `PEE-GER-PER-PAT` card. A copy with the same generation rewritten on `PEE-GER-PER-PAT-CEN`, the scenario column added, converts to the same renewable registry, `non_controllable_stats.parquet` and `external_ncs_scenarios.parquet`. A bridge that reads only `PEE-GER-PER-PAT-CEN` converts the original deck with its `PQ` series alone, and warns about nothing. Captured in October 2026. |

### The same shadow-process deck, with `centralizado` and `fixo` parks

| Check | Verified |
| --- | --- |
| `PEE-CONFIG-PER` operating state against curtailment | The deck's `PEE-CONFIG-PER` declares each park `centralizado` or `fixo`. Matching each park to its converted source by name, every `centralizado` park and no other carries `allow_curtailment: true`; the `fixo` parks and every `PQ` series stay must-run, and `penalties.json` prices curtailment at `PCORTEOL`. Captured in October 2026. |

### A DECOMP deck with GNL plants, exported back to DECOMP's cut files

| Check | Verified |
| --- | --- |
| `export dessem` GNL coefficients against DECOMP's own `mapcut` and `cortdeco`, when the export priced the second stage's delivery | `convert decomp` on `DEC_ONS_082026_RV2`, `novomodelo run` on the case, and `export dessem` with `--output` set to a new directory (the default writes inside the solved case) gave the bridge's pair; DECOMP's own pair of the same revision is the reference. In the latest cut of the first cut-building node of each file, each GNL plant's exported coefficient was compared with the mean of DECOMP's load-block values for the same plant, weighted by the load-block hours of the case's second stage. PSERGIPE I agreed within 0.2%, inside the check's 2% tolerance, and within 0.5% when DECOMP's values are weighted by the hours of its own `mapcut` register 9 instead. SANTA CRUZ was written as 0.0 in every cut of that node, while DECOMP prices it close to PSERGIPE I. The export priced the delivery that starts with the case's second stage, which the plants have already commanded before the study, and the June check below shows the same symptom on that slot and its removal once the export prices the delivery decided in the first stage. The numbers of this row therefore describe the earlier rule, and the check has not been repeated on this deck since. Captured with novomodelo 0.19.1 after 7 training iterations, against a DECOMP pair of 6 iterations whose DECOMP version is not recorded, in October 2026. |
| `export dessem` committed GNL cost against DECOMP's own `mapcut` | `export dessem` with `--output` set to a new directory, run on the case that the row above converted and solved, gives the bridge's `mapcut`; DECOMP's `mapcut` of the same revision is the reference. Register 10's committed GNL cost is compared at the four study stages, with the relative 10⁻⁹ tolerance of the bridge's float comparison. The largest relative difference is 1.7×10⁻¹⁶ (10662.792 against 10662.792000000001 in the first and second stages, 1713.663 in the third, 3808.14 in the fourth, in 10³ R$), so the values differ only by floating-point rounding. Register 10's other four cost parcels are zeros. Only SANTA CRUZ contributes, because PSERGIPE I commits 0 MW. The case's commitment windows coincide with its stages, so the refusal of a window that covers a stage only in part is not exercised. `convert decomp` of the same deck, whose `boundary_conditions.json`, `stages.json` and `system/thermals.json` are byte-identical to the solved case's, reported no clamping of a `GL` commitment into its plant's `TG` range, so no stage's register 10 is shifted by a clamp. The check does not show how DESSEM uses the field. Captured with novomodelo 0.19.1 in November 2026. |
| `export dessem` `infofcf.dat` against values computed from the solved case | `export dessem` with `--output` set to a new directory, run on `DEC_ONS_082026_RV2` and its case solved with a simulation of 303 scenarios, exits 0 and writes `infofcf.dat` beside the pair, and `export_manifest.json` lists it under `outputs`. Its records equal, at 2 decimals, values computed separately from the case files: TVIAG for plants 156 and 162; SISGNL for submarkets 1 and 3, each with lag 2 and 3 load blocks; DURPAT 102.00, 250.00 and 272.00 h, the load-block hours of the last study stage, once per SISGNL; FCFFIX GTERF 205.88, 0.00 and 0.00 MW for SANTA CRUZ (86) and 0.00 MW on every block for PSERGIPE I (224), whose first block the simulation holds as -0.0; and BENFUT for the five SB submarkets in each of the four stages: 139.06, 142.52, 145.26 and 123.36 for SE, NE and FC, the same for S except 122.50 in the fourth stage, and 581.48 in the first three stages and 289.25 in the fourth for N. The GNL generation is the same in every scenario, so the export raises no `dessem-fcf-gnl-generation-varies` warning. `read_infofcf` (`src/novomodelo_bridge/dessem/exporters/fcf/core/infofcf_writer.py`) reads the file back, and its bytes equal the rendering of the expected records, so no line is added or missing. `mapcut.rv2` and `cortdeco.rv2` are byte-identical to the pair the 0.23.2 release writes on the same case. Captured with the first novomodelo-bridge source that writes `infofcf.dat`, novomodelo-python 0.23.2 and the case solved by novomodelo 0.22.0, in December 2026. The `DURPAT` and `GTERF` values of this row follow the earlier rule, the last study stage's load-block hours and generation; the check has not been repeated on this deck since. |

### A June DECOMP deck with two GNL plants, exported for the DESSEM deck of its first week

| Check | Verified |
| --- | --- |
| `export dessem` `ptoper.dat` against the one in the DESSEM deck of the same week | On `DEC_ONS_062026_RV1_VE` and its case solved with a simulation of 513 scenarios and complete, the simulation holds the two anticipated thermals, ids 95 and 96, at 500.0 and 0.0 MW in every scenario and load block of the first stage. `export dessem` with `--output` set to a new directory exits 0 and writes `ptoper.dat` beside `infofcf.dat` and the pair, and `export_manifest.json` lists it under `outputs`. The file holds `PTOPER USIT    86 GERA    6  0 0 F` with value 500. and `PTOPER USIT   224 GERA    6  0 0 F` with value 0., the start day 6 being the day of the first stage's start date, and `read_ptoper` (`src/novomodelo_bridge/dessem/exporters/fcf/core/ptoper_writer.py`) reads back `Ptoper(86, 6, 500.0)` and `Ptoper(224, 6, 0.0)`. Its three comment lines and two records equal those of the `ptoper.dat` in `DS_ONS_062026_RV1D06`, the DESSEM deck of the same week, line by line once each line's trailing spaces are stripped; the deck's first record line carries 49 trailing spaces that the export does not write. The export raises no `dessem-fcf-ptoper-generation-varies` warning. Captured with the first novomodelo-bridge source that writes `ptoper.dat`, novomodelo-python 0.23.2 and the case solved and simulated by novomodelo 0.23.2, in December 2026. |
| `export dessem` GNL coefficients at the delivery decided in the first stage, against DECOMP's own `mapcut` and `cortdeco` | `convert decomp` on `DEC_ONS_062026_RV1_VE`, `novomodelo run` on the case, and `export dessem` with `--output` set to a new directory give the bridge's pair; the pair of the official DESSEM case of the same revision, `DS_ONS_062026_RV1D06`, is the reference. The two GNL plants' lead time is 1512 h and the first stage is the week from 06/06, so the delivery each commits in the first stage is the slot of 08/08 to 15/08, not the one starting on 13/06 where the second stage begins. In the latest cut of the first cut-building node, SANTA CRUZ is exported at 240.8 R$/MWh and PSERGIPE I at 240.7, the same on the three load blocks. DECOMP's values weighted by the load-block hours of its own `mapcut` register 9 are 241.7 and 241.6, so both agree within 0.4%. The export before the change wrote 0.0 and 229.4, 5% under DECOMP's, from the slot of 13/06. The first iteration's cut holds 0.0 at the decided slot, and every other node's cuts are zero. Against that earlier export the `mapcut` is identical and the `cortdeco` differs only in the GNL block of the first node's cuts. `mapcut` register 9's trailing block then held the week hours of the second stage (15, 64 and 89 h); the row below checks the month hours it holds since. Captured with novomodelo-python 0.23.2 after 5 training iterations, in December 2026. |
| `export dessem` GNL load-block hours of `mapcut` register 9, from `cortesh.dat`, against DECOMP's own `mapcut` | `export dessem` on the case of the row above, with `--output` set to a new directory, gives the bridge's `mapcut`; the official DESSEM case's `mapcut` of the same revision is the reference. The study ends on 1 August, so register 9 holds August's 744 calendar hours split by the patamar duration shares the deck's `cortesh.dat` gives for August, 0.0847, 0.3763 and 0.539: 63.0168, 279.9672 and 401.016 h for each GNL plant. The official `mapcut` holds 61.87335, 274.88715 and 393.7395 h, the same shares of an average month of 730.5 h, so the exported hours are 1.85% above DECOMP's. The shares times the calendar hours equal, within 10⁻¹³ h, the block hours `convert newave` writes for every month that `cortesh.dat` and the converted `deck_newave_2026_06_rev1` both cover. Against the export before the change, `cortdeco.rv1`, `infofcf.dat` and `ptoper.dat` are byte-identical and `mapcut.rv1` differs only in the last bit of register 9's first load block, so the two rows below hold. A copy of the deck without `cortesh.dat` is refused with `source-file-missing`, exit 1, before the output directory is created. Captured with novomodelo-python 0.23.2 in December 2026, when the export took the month's calendar hours: the same shares of 730.5 h, which it takes now, are the official `mapcut`'s hours. |
| `export dessem` `infofcf.dat` `DURPAT` and `GTERF` against the one in the DESSEM deck of the same week | On the case of the rows above, the simulation's `output/simulation/anticipated_lanes` holds, in each of the 513 scenarios, the first stage's decision for the delivery from 08/08 to 15/08 that the cuts price: 350.0 MW for SANTA CRUZ (86, thermal 95) and 0.0 MW for PSERGIPE I (224, thermal 96). `export dessem` with `--output` set to a new directory exits 0 and writes `infofcf.dat`, whose `FCFFIX USIT GTERF` records hold 350.00 MW for plant 86 and 0.00 MW for plant 224 on each of the three load blocks, equal to the `infofcf.dat` of `DS_ONS_062026_RV1D06`, and raises no `dessem-fcf-gnl-generation-varies` warning. Its `DURPAT` records hold 63.02, 279.97 and 401.02 h once per `SISGNL`, the August hours of `mapcut` register 9 rounded to 2 decimals, where the DESSEM deck's file holds 61.87, 274.89 and 393.74 h, the same load-block shares of 730.5 h. `mapcut.rv1`, `cortdeco.rv1` and `ptoper.dat` are byte-identical to those the export wrote before `DURPAT` and `GTERF` changed, and `infofcf.dat` differs from that export only in its `DURPAT` and `GTERF` lines. The DESSEM deck's `BENFUT` values differ from the export's, which this row does not check. Captured with the first novomodelo-bridge source that takes `GTERF` from the anticipated lanes, novomodelo-python 0.23.2 and the case solved and simulated by novomodelo 0.23.2, in December 2026, when the export took the month's calendar hours: the same shares of 730.5 h, which it takes now, are the DESSEM deck's `DURPAT` hours. |
| `export dessem` signalled GNL cost of `mapcut` register 10 against DECOMP's own `mapcut` | On the case of the rows above, `export dessem` with `--output` set to a new directory exits 0. Register 10's signalled GNL generation holds 34556.65 in the first stage, 0.0 in the three middle stages and 42167.15 in the monthly last stage, in 10³ R$, where the `mapcut` of `DS_ONS_062026_RV1D06` holds 33929.61, 0.0 and 42782.08: 1.85% over and 1.44% under. Only SANTA CRUZ (86, thermal 95) contributes, at its `GTERF` of 350.0 MW. The first stage prices August at its 744 calendar hours, for 4/5 of the month: the simulation's anticipated lanes hold the deliveries from 8, 15, 22 and 29 August, and `boundary_conditions.json` the window from 1 August. It is discounted over the 56 days from the study's start on 06/06 to 01/08 at the case's 12% a year. The last stage prices September whole at its 720 calendar hours and at that stage's discount factor. Both values equal DECOMP's to the printed decimals when the month's hours are taken as 730.5 h, the average month DECOMP's `mapcut` uses, so the differences are the ratio of the hours. DECOMP's last-stage value is the one of its 504 scenarios out of 513 that signal 350 MW for September, not their probability-weighted mean. The committed GNL cost in the same register is unchanged and equal to DECOMP's. `cortdeco.rv1`, `infofcf.dat` and `ptoper.dat` are byte-identical to the export before the change, and `mapcut.rv1` differs only in the register 10 records of the first and last stages. Captured with the first novomodelo-bridge source that writes the signalled GNL cost, novomodelo-python 0.23.2 and the case solved and simulated by novomodelo 0.23.2, in December 2026, when the export took the month's calendar hours; it now takes 730.5 h. |

### Two full DECOMP decks and both mini decks, with capacity bounds written on every stage

| Check | Verified |
| --- | --- |
| Capacity bounds on every stage leave the solved case unchanged | Each deck converted twice: once writing a plant's or unit group's available power and turbined-flow limit only where they bind, and once writing them on every stage. Only `hydro_bounds.parquet` and `hydro_unit_group_bounds.parquet` differ. Every added value equals the declared value novomodelo applied in its place. The exception is Itaipu's plant row, which carries the sum of its two frequency groups and sits at or above their summed ceilings on every block. `novomodelo validate` reports the same on both conversions. Converted with `--json-float-digits 17` and trained for a few iterations, the two conversions give bit-identical lower and upper bounds. The LP bounds novomodelo resolves differ only on Itaipu's plant row and on per-block copies of a group's turbined-flow limit that were already in force at stage level. At the default JSON precision, the restated values carry the parquet's full precision, where the other conversion fell back on the rounded `hydros.json` value, so the costs differ at floating-point rounding. Captured with novomodelo 0.19.1 in November 2026. |

### A full DECOMP deck with a fictitious subsystem, converted before and after the DECOMP micro-penalty change

| Check | Verified |
| --- | --- |
| Micro-penalties against the previous release | Convert the deck into a new directory with this version and with the previous release, and compare the two cases. Only `penalties.json` and `system/lines.json` differ. In `penalties.json`, only the hydro spillage, diversion and turbining costs and the line exchange cost change, to the values the DECOMP data map gives. In `system/lines.json`, a per-line `exchange_cost` of half the global value appears on exactly the lines whose source or target bus has no `deficit_segments` in `system/buses.json`. `check decomp` reports the same findings for both, `novomodelo validate` reports no penalty-ordering warning that the previous conversion did not, and `novomodelo run` on the new case completes. Flows on parallel paths (a direct line against a two-line route through a fictitious subsystem) can split differently from DECOMP's own dispatch at the same cost, so a line-flow comparison is not expected to match line by line. Not yet captured; run it before tagging the release that ships this change, and replace this sentence with the capture line. |

### A reduced DECOMP deck with cut files and one plant marked `NW`, and two full decks, one with two plants marked `NW` and no cut files, one with cut files and one plant marked `NW`

Run the `UE` check on each deck's `dadger.rvN` before converting it. It prints
the deck's `NW` codes, then `none` or the `UE` rows that name one of them:

```bash
.venv/bin/python -c "import sys; from idecomp.decomp import Dadger; from novomodelo_bridge.decomp.plants import dormant_codes; d = Dadger.read(sys.argv[1]); nw = set(dormant_codes(d.uh(df=True))); ue = d.ue(df=True); hits = None if ue is None else ue[ue['codigo_usina_montante'].isin(nw) | ue['codigo_usina_jusante'].isin(nw)]; print('NW', sorted(nw)); print('none' if hits is None or hits.empty else hits.to_string())" <dadger>
```

| Check | Verified |
| --- | --- |
| Dormant conversion and its findings | `novomodelo-bridge convert decomp <deck> <case> --validate --diagnostics-json <file> --force` exits 0 on all three decks, and `novomodelo.io.validate` on each converted case reports it valid with no errors. Each `NW` plant is in `system/hydros.json` with `entry_stage_id` equal to the case's stage count (4 on the reduced deck, 6 on both full decks): ESTRELA (260) on the reduced deck and on the full deck with cut files, FOZ DO PRATA (96) and ESTRELA on the full deck without cut files. ESTRELA's `downstream_id` is SALTO's id on all three. None of the three diagnostics holds `decomp-nw-inflow-split-fallback`, so every `NW` group passed the split on the deck's own inflow tables, the full deck with cut files included. On the two decks with cut files the boundary import runs, and at capture the plants whose last-stage cut inflow is read on another posto are the same 18 on both, neither 260 nor 262 among them, and `boundary-fcf-source-only-plants-dropped` is on neither. The full deck without cut files holds `boundary-fcf-cut-files-absent` and imports no boundary. `decomp-coupling-only-plants-excluded` is on none of the three. Captured with novomodelo 0.20.0 (build 15f53bc5) in November 2026, before the conversion wrote the auxiliary plants of the note `boundary-fcf-coupling-auxiliary-plants`. |
| Boundary run, and the exported `mapcut` | On the reduced deck and the full deck with cut files, `policy.boundary.path` in the converted case's `config.json` points at the `boundary` directory the conversion wrote (`manifest.bin`, `cuts`, `basis`), which holds 10000 imported cuts on the reduced deck and 6000 on the full one. `novomodelo.run.run('<case>', output_dir='<case>/output')` on the reduced case, with the stopping rules its `config.json` carries, loads the 10000 cuts and reconciles them with 2197 copied, 9 fanned out, 0 filled from storage, 0 defaulted to 0.0 and 0 source slots dropped. Training stops on the gap rule at iteration 11 with a gap of 0.00085%, and the simulation completes on its 2 scenarios. `novomodelo-bridge export dessem <deck> <case> --output <dir> --force` on the trained case exits 0. `read_mapcut` (`src/novomodelo_bridge/dessem/exporters/fcf/core/cross_check.py`) reads the same `codigos_uhes` and `codigos_uhes_jusante` from the exported `mapcut.rv2` as from DECOMP's own: 168 plants each, SALTO (262) in both and ESTRELA (260) in neither, so the export leaves out the same `NW` plant DECOMP's `mapcut` leaves out. The full deck's case is converted and validated, not run. Captured with novomodelo 0.20.0 (build 15f53bc5) in November 2026. |
| Comparison of the plant below an `NW` plant | On the reduced deck, `novomodelo-bridge compare decomp <deck> <case>/output --json` exits 0, so the case-identity check passes, and its `diagnostics` list is empty: neither `ree-membership-plant-unmapped` nor `evaporation-plant-one-sided` names ESTRELA. The 168 plants of its hydro results, and its masked-hydro and productivity tables, hold no ESTRELA row. Only the tables of Novomodelo's own simulation, stage means and percentile bands, carry it, as they carry every simulated hydro, with its inflow reported, no turbining, spillage or outflow, and its storage held. SALTO's water balance, in m³/s per stage, is its incremental inflow plus the outflow of the plants above it, less its turbined flow, spillage and storage change. Novomodelo's side takes the block means of `output/simulation/hydros` weighted by the block hours of `stages.json`, and the storage change from the stage's first and last storage over its hours. DECOMP's side takes SALTO's row without a patamar in `dec_oper_usih.csv`: `vazao_incremental_m3s`, `vazao_montante_m3s`, `vazao_turbinada_m3s` and `vazao_vertida_m3s`, with no volumes, since SALTO has none there. DECOMP's residual is 0.82, 0.83, 0.83 and 1.36 on the four stages, the evaporation and withdrawal the balance leaves out. Novomodelo's is -193.2, -155.2, -139.2 and -104.6, and -149.6 on the last stage's second scenario. SALTO's turbined flow, spillage and outflow agree with DECOMP's within 0.02 on every stage, and its incremental inflow is lower than DECOMP's by ESTRELA's own inflow (194, 156, 140 and 106, or 151), which the split gives ESTRELA. ESTRELA, dormant, reports zero outflow, so that water is in no term of SALTO's balance. To the third decimal, SALTO's outflow equals its incremental inflow plus ESTRELA's inflow, less its evaporation and the 0.3 (0.4 on the last stage) withdrawal DECOMP reports, and the residual counting ESTRELA's inflow as water passed on is 0.817, 0.817, 0.817 and 1.376. By this balance the water-balance gap reported for the plant below an `NW` plant still shows, since every stage leaves a Novomodelo residual above 1 m³/s, and the gap is the water a dormant plant passes on, which the simulation output does not report as its outflow. Captured with DECOMP 32.0.1 and novomodelo 0.20.0 (build 15f53bc5) in November 2026. |
| `NW` shapes: the `UE` register and the downstream route | The `UE` check above prints `NW [260]` and `none` on the reduced deck and on the full deck with cut files, and `NW [96, 260]` and `none` on the full deck without cut files, so no `UE` record names a plant marked `NW` on any of them. The route check runs on each converted case. It reads `system/hydros.json` (`downstream_id`, `entry_stage_id` and `generation.model`) and `constraints/generic_constraints.json` (the `hydro_useful_volume_final(<id>)` terms of the `RHE_<n>` constraints). For each hydro without an `entry_stage_id` it follows `downstream_id` until it reaches one with an `entry_stage_id`, or the end of the chain. It prints one line per operated hydro that reaches one, giving its id and name, the first `NW` hydro reached, `directly` or `through operated plants`, its `generation.model` and `RHE` when an `RHE_` constraint carries its stored energy, or `none` when no operated hydro reaches one. It prints `none` on all three converted cases, so at capture neither shape occurs on these decks: no operated plant's water route reaches an `NW` plant, and no `UE` record names one. Captured with novomodelo 0.20.0 (build 15f53bc5) in November 2026. |

### Three DECOMP decks whose `dadgnl` `TG` records reach past the study horizon

| Check | Verified |
| --- | --- |
| Conversion and preflight | The October 2026 RV4 and the November 2026 RV0 and RV2 PMOs give their GNL plants `TG` records for the months after the study horizon. On each, as published and with its last stage's openings cut to two, `novomodelo-bridge convert decomp <deck> <case> --validate --json` exits 0 and the converted case validates with no errors, and `novomodelo-bridge check decomp <deck> --json` exits 0 with every check passed. Captured with a novomodelo 0.20.0 build in November 2026. |
| `TG` stages past the horizon | `TG` stage n+1 of an n-stage study is the month that begins at the horizon end, and each later stage the month after it. On the November RV0, whose six stages end on 01/01/2027, DECOMP's published `relgnl.rv0` lists SANTA CRUZ's `TG` stages 7 and 8 at zero capacity and cost and PSERGIPE I's at 1593 MW and 494.03. The converted case's `boundary_conditions.json` gives each plant those values on every post-study stage of January and February 2027. On all three decks, the GNL dispatch the `GL` records command before the study, in `boundary_conditions.json`, is week for week the block-hour mean of the `GL` listing in `relgnl.rvN`. Captured with the published DECOMP results of November 2026, DECOMP 32.0.1 on the October deck and a novomodelo 0.20.0 build in November 2026. |
| `GS` month of a post-study week | The October 2026 RV4 PMO's `GS` records give December six intervals, the last starting on 02/01/2027. On a copy that sets SANTA CRUZ's December `TG` cost to 1.00, and on one that sets it to 2.00, DECOMP commits SANTA CRUZ at 350 MW in both the 26/12/2026 and the 02/01/2027 weeks, and `relgnl.rv4` gives each week the patamar hours 21.60, 53.51 and 46.64: 121.75 h, a sixth of 730.5 h. Each week's cost doubles with the price. Converted from the deck as published, with its last stage's openings cut to two, the case's `boundary_conditions.json` gives SANTA CRUZ both weeks at 350 MW and 199.15, December's `TG` values, and `convert decomp` lists both in `decomp-gnl-post-study-interval-hours` at 121.75 h for DECOMP and 168 h for the case. Captured with DECOMP 32.0.1 and a novomodelo 0.20.0 build in November 2026. |
| Clamp month of a committed post-horizon week | `convert decomp` clamps each committed GNL week after the study horizon into the `TG` range of the last study stage, not of the month `GS` books the week to: `convert_gnl` clamps every committed window that `classify_gnl_windows` places after the horizon against the last study stage's range. That rests on the converter's code, since no deck run has reached it. On the November 2026 RV0, `novomodelo-bridge convert decomp <deck> <case> --no-fcf --diagnostics-json <file>` exits 0 and the deck commits no GNL week after the horizon: its six stages end on 01/01/2027, SANTA CRUZ's and PSERGIPE I's last `GL` week starts on 26/12/2026, and DECOMP's published `relgnl.rv0` lists their weeks from 02/01/2027 as signaled at zero. The only window either plant has past the horizon is the 0 MW stub from 01/01/2027 to 02/01/2027, which lies inside the last study stage's `TG` range of each, 0 to 350 MW and 0 to 1593 MW. The conversion reported no `anticipated-commitment-clamped` finding, so the run did not show which month the clamp reads for a committed week, or whether that month would change a value. Captured in November 2026 with a novomodelo-bridge build of the `boundary_conditions.json` converter changes, before their release, and the published DECOMP results of November 2026. |

### A DECOMP deck whose only operative week ends on the first of a month

| Check | Verified |
| --- | --- |
| Operative calendar | The July 2026 RV4 PMO has one operative week, 25/07 to 01/08 2026, then August as a monthly stage. As published and with its last stage's openings cut to two, `novomodelo-bridge convert decomp <deck> <case> --validate --json` exits 0 and the converted case validates with no errors, and `novomodelo-bridge check decomp <deck> --json` exits 0, with its operative calendar check reading 2 stages from 2026-07-25 to 2026-09-01. The case's `stages.json` holds the week with the 15, 64 and 89 h blocks of its `DP` records and August with 63, 280 and 401 h. Captured with a novomodelo 0.20.0 build in November 2026. |

### A full DECOMP deck with `UH` spillage ceilings and `QVER` restrictions, converted before and after the ceiling moved to `hydros.json`

The deck is a copy of `DEC_ONS_112026_RV0_VE`, run without its boundary FCF (`--no-fcf`). Its own `UH` records carry one spillage ceiling, a zero, and no `RHQ` reads `QVER`, so the copy adds ceilings of 1000, 800 and 600 m³/s to three plants in field 9. It also adds two single-term `RHQ`s on `QVER`. One gives one of those plants per-block ceilings of 400, 500 and 700 m³/s, all below its `UH` ceiling, on stages 1–2. The other gives a second plant a floor of 5 m³/s and a ceiling of 900 m³/s, above its `UH` ceiling, on stage 3. Each case is converted with the previous bridge and with this one, at `--json-float-digits 17`, and with this one again at the default precision.

| Check | Verified |
| --- | --- |
| File-diff scope | Only `system/hydros.json` and `constraints/hydro_bounds.parquet` differ, apart from `conversion_manifest.json`. The four plants with a ceiling carry it as `spillage.max_spillage_m3s`. `hydro_bounds.parquet` keeps spillage rows only on the `RHQ` cells. On the floor-only `RHQ`'s stage, those rows pair the floor with the `UH` ceiling. |
| Effective spillage bounds | Resolved per plant, stage and block with the precedence of `tests/decomp/test_spillage_lp_equivalence.py` (block row, then stage row, then the `hydros.json` value), the two conversions give identical floors and ceilings on every cell. |
| `novomodelo validate` | Valid on all three cases. |
| Training bounds | Two training iterations on each 17-digit case give bit-identical lower and upper bounds. |
| Entity value at the default precision | Each plant's `spillage.max_spillage_m3s` equals, as a parsed double, its `max_spillage_m3s` in the previous conversion's `hydro_bounds.parquet` on every stage where that row came from the `UH` ceiling alone. |

Captured with a novomodelo 0.21.0 build that accepts the `spillage` object, in November 2026.

### Three full DECOMP decks, converted before and after the hard-slack price change

| Check | Verified |
| --- | --- |
| Hard-slack prices against hand-priced cases, and trained runs | The decks are the November 2026 RV0 PMO, a copy of it with several hard constraints forced past feasibility, and the October 2026 RV2 PMO. Each is converted with the previous release and with this version. A hand-priced case takes the previous release's conversion and sets every hard-slack price to 850 times the largest deficit cost plus 50 $/MWh, 7047612.5 on all three decks, with the flow slacks scaled by the largest equivalent productivity of the operated plants and the `HV` slack charged per hm³. The hard slacks are eight prices in `penalties.json` (generation floor, outflow floor and ceiling, turbined-flow floor, evaporation, water withdrawal, inflow non-negativity and FPHA), and in `constraints/generic_constraints.json` 3 `HQ`, 1 `HV`, 7 `RHE` without their own penalty and 1 `RI_ANDE` slacks, plus 45 `LIBS_ELEC_*` slacks on the two November decks and 58 `RE` slacks on the October deck. Every price the hand-priced case sets equals its value in this version's conversion within relative 1e-12, the largest difference being 3.7e-15. The 7 `RHE` slacks with their own penalty and every other key of `penalties.json` are equal to the hand-priced case's exactly. The storage floor is the one price that differs by design: the hand-priced case left it at the previous price, and this version charges it per hm³ at the same big-M times the largest equivalent productivity, times 1e6/3600, and matches that product within relative 1e-12. Nothing else changed. In `constraints/generic_constraints.json` only the `slack` objects differ from the previous conversion, and every other file is byte-identical to it apart from the output directory, commit and time in `conversion_manifest.json` and the creation time in `boundary/manifest.bin`. `novomodelo.io.validate` reports each case valid with no errors, and the same number of warnings and the same diagnostic codes as the previous conversion. Trained to a 0.001 % gap, all three cases converge, in 30, 31 and 19 iterations, against 27, 31 and 17 for the hand-priced cases. Their final lower and upper bounds are within relative 1e-5 of the hand-priced cases' runs, by at most 2.5e-6 on a lower bound and 1.2e-6 on an upper bound, and are not equal to them: the prices differ in their last digits, and the training path follows. A run of the hand-priced case with only its storage floor changed to this version's value reproduces the hand-priced run exactly, in iterations and in both bounds, so the storage floor has no effect on these decks. Captured with novomodelo 0.22.0 in November 2026, before the conversion priced an `HE` record at its own positive penalty whatever its field 9: the 7 `RHE` slacks priced at the big-M above now carry their own penalty, and on the forced copy `RHE_109`, flag 1 with no penalty, takes the big-M instead of 1000. |

### A full NEWAVE case with its `parpvaz.dat`, converted and run by Novomodelo

| Check | Verified |
| --- | --- |
| Inflow statistics against NEWAVE's `parpvaz.dat` | `convert newave` on a January 2026 case, then `novomodelo run` on the converted case with one training iteration and `exports.stochastic` on. For every plant and calendar month, the mean and standard deviation in `output/stochastic/inflow_seasonal_stats.parquet` equal the first `MEDIA AMOSTRAL DAS VAZOES` and `DESVIO PADRAO AMOSTRAL DAS VAZOES` tables of that plant's section of `parpvaz.dat` within 0.005 m³/s, the print resolution: 159 plants, 1908 plant-months. They include the 91 plant-months NEWAVE holds at a constant, with a standard deviation of 0, among them Xingó in every month, Fontes from June to October and Belo Monte in April at 13900 m³/s; NEWAVE's own forward scenarios hold the same values in every stage. Captured with a novomodelo 0.21.0 build in November 2026. |

### Two solved Novomodelo cases of one deck, from two novomodelo releases

No run of this check is recorded yet; the row says what a run verifies.

| Check | Verifies |
| --- | --- |
| `compare novomodelo` on two real outputs | One deck is converted with two bridge releases, each into a new directory, and each case is solved by the novomodelo release its bridge pairs with. `novomodelo-bridge compare novomodelo <older case>/output <newer case>/output --format all --out-dir <new directory>` then exits 0. The terminal header and the report title carry each run's version. Plants, buses and lines pair by name, with none reported on one side only. The per-stage bound lines of the plant detail are drawn from the candidate output's `training/dictionaries/bounds.parquet`, and the line limits of the network tab from `constraints/line_bounds.parquet`, which only a real case holds. A result the older release did not write is listed under Results unavailable and does not stop the run. The final lower bounds and gaps of the Overview tab equal the last rows of each run's `training/convergence.parquet`. The newer output compared with itself gives the `--json` status `ok` and the `same-output-compared` note. An existing `comparison_artifacts/` in either output is left as it was. |

### A NEWAVE case with entries past its 36th study month, converted with each horizon option

No run of this check is recorded yet; the rows say what a run verifies.

Both rows use the same deck and the same NEWAVE run: a case with its published results and nwlistop tables, whose `exph.dat` or `expt.dat` hold entries dated after its 36th study month and within its post-study. Each case is converted into a new directory and solved by the novomodelo release the bridge pairs with before `compare newave --format all` runs against the NEWAVE run.

| Check | Verifies |
| --- | --- |
| `--study-months 36` | `stages.json` holds 36 study stages plus the deck's post-study stages. The shortened-study summary and the table of entries kept from operating list the entries the deck dates after month 36. `compare newave` exits 0 with no mismatch warning, states 36 study months beside the deck's on the console and the Overview tab, and draws the study-end line on the stage charts, Hydro Detail and Thermal Detail included, which only a real result deck draws. A run records how many NEWAVE months are published past the case's last month. |
| `--post-study-months Q`, with Q below 12 times the deck's `num_anos_pos_estudo` and not a multiple of 12 (a part year, such as 18) | A run states Q against the deck's post-study months, the months cut, and whether Q is a whole number of years. `stages.json` holds the deck's study months plus Q stages. The table of entries kept from operating lists the entries dated in the months cut. `compare newave` states both post-study lengths with no mismatch warning. A run records how many NEWAVE months are published past the case's last month, the novomodelo version and the capture month. |

When a run finds a published tail long enough to mislead on the charts, the comparison gains a case-end mark in a change of its own.

### A full NEWAVE case with two deficit tiers, converted and run by Novomodelo with and without its deficit depth file

The deck is a copy of an August 2026 case whose `sistema.dat` is edited to declare two deficit tiers on each real submarket: the first at half the submarket's deficit cost with a depth of 1 % of the load, the second at the full cost. The published case and the copy are converted, then the copy is solved with and without its deficit depth file, each run with one training iteration, one forward pass and 2 simulated scenarios.

| Check | Verified |
| --- | --- |
| `convert newave` | The published case and the copy both convert and exit 0. Only the copy writes `constraints/penalty_overrides_bus_deficit.parquet`, with 2712 rows: 4 real buses, 113 stages, 3 blocks and 2 segments. |
| `novomodelo validate` | The converted copy is valid, with no errors. |
| Deficit cost with the file | For each of the 226 (scenario, stage) pairs, the `deficit_cost` that `simulation/costs` writes for the stage equals the sum, over buses and blocks, of the block's hours times the bus's piecewise-linear deficit cost at its simulated `deficit_mw`. The curve takes the segment costs of `system/buses.json` and the depths of the file, and the tolerance is 10⁻⁶ relative or 10⁻³ absolute. It holds on the value before discounting, with a worst relative residual of 1.8 × 10⁻¹⁶; divided by `discount_factor` it fails on 2 pairs. The deficit is nonzero in 16 bus cells, on the four real buses in two stages, and 14 of them are discriminating: the file's depths and `system/buses.json`'s price them differently. With `system/buses.json`'s depths in place of the file's, the same output fails on 2 pairs, with a worst relative residual of 0.13. |
| Deficit cost without the file | The copy with the depth file removed, solved the same way, satisfies the identity on `system/buses.json`'s depths: 226 pairs, worst relative residual 2.2 × 10⁻¹⁶, on the same basis. The two runs' total deficit cost over the 226 pairs is 3.75 × 10⁹ with the file and 3.41 × 10⁹ without it; this comparison describes the runs and is not a check. |

Captured with a novomodelo 0.22.0 build of commit 70944bf6 in November 2026.

### A full DECOMP deck with two `CD` deficit curves, converted and run by Novomodelo with and without its deficit depth file

The deck is a copy of a DECOMP deck whose `dadger.rvN` `CD` records are edited to declare two deficit curves on each of the four real subsystems from stage 1: the first at 4145.63 R$/MWh with a limit of 1 % of the load, the second at 8291.25 R$/MWh with a limit of 100 %. The copy is converted into a new directory, then solved with and without its deficit depth file, each run with training stopped at 2 iterations and the simulation its `config.json` declares, on a novomodelo build that reads `constraints/penalty_overrides_bus_deficit.parquet`.

| Check | Passes when |
| --- | --- |
| `convert decomp` | The copy converts and exits 0, and writes `constraints/penalty_overrides_bus_deficit.parquet` with one row per real subsystem, calendar stage, load block and curve. |
| `novomodelo validate` | The converted copy is valid, with no errors. |
| Deficit cost with the file | For each (scenario, stage) pair, the `deficit_cost` that `simulation/costs` writes for the stage, before discounting, equals the sum over buses and load blocks of the block's hours times the bus's deficit cost at its simulated `deficit_mw`, each curve filled in cost order up to its depth. The costs come from `system/buses.json` and the depths from the file, and the tolerance is 10⁻⁶ relative or 10⁻³ absolute. At least one bus cell is discriminating: the file's depths and `system/buses.json`'s price it differently. |
| Deficit cost without the file | The copy with the depth file removed, solved the same way, satisfies the identity on `system/buses.json`'s depths on every pair. The two runs' per-stage deficit costs may be set side by side; that comparison describes the runs and is not a check. |

Not yet captured; replace this sentence with the capture line (the novomodelo build and the month) once the check is run.

### A full NEWAVE case whose `modif.dat` blocks all sit under MODIF 1

A run is recorded; the rows say what it verifies and what it found.

The deck is a whole NEWAVE case, with its `confhd.dat` and `modif.dat`, in which every plant that has a `modif.dat` block has MODIF 1 in `confhd.dat`. It is converted with the release before the MODIF gate and with the release that has it, each into a new directory.

| Check | Verifies |
| --- | --- |
| `convert newave` before and after the MODIF gate | Both conversions exit 0, and the two directories hold the same case files, compared file by file. The comparison covers, for every plant with a `modif.dat` block (identified by its `confhd.dat` code), the `hydros.json` reservoir bounds, minimum outflow, installed power and turbined flow, and the rows of `constraints/hydro_bounds.parquet`. The conversion with the gate raises no `modif-block-skipped-unmodified-plant` warning. A run records the novomodelo-bridge versions compared and the capture month. At capture, both conversions of a January 2026 NEWAVE deck exited 0 and the two directories held the same case files; its 100 plants with a `modif.dat` block all have MODIF 1, and the conversion with the gate raised no `modif-block-skipped-unmodified-plant` warning. |

Captured with the novomodelo-bridge source of the 0.23.1 release, and for the before-and-after rows with the source just before the change, with novomodelo-python 0.23.1, in December 2026; no novomodelo run is involved.

### A full NEWAVE case with `modif.dat` VAZMAXT records

A run is recorded; the rows say what it verifies and what it found.

The deck is a whole NEWAVE case whose `dger.dat` has REST. DEFL. MAXIMA at 1 and whose `modif.dat` has `VAZMAXT` records, converted into a new directory. A second whole case with no `VAZMAXT` record is converted with the release before the VAZMAXT conversion and with the release that has it.

| Check | Verifies |
| --- | --- |
| `max_outflow_m3s` against the records | For every plant with `VAZMAXT` records (identified by its `confhd.dat` code), `max_outflow_m3s` in `constraints/hydro_bounds.parquet` at each stage equals an independent reading of the records: the value of the latest record dated at or before the stage, held until the next record, and null from a record of 99999.0. A value below the stage's floor reads as the floor. A run records the capture month. At capture, an independent reading of `modif.dat` with `inewave` gave, for the 39 plants of the guide deck with `VAZMAXT` records (78 records), the same `max_outflow_m3s` at all 2808 plant-stages of its 72 stages, and no cap at the plants without a record; 148 plant-stages carry a cap, the 39 plants at their first two stages and one plant to the last stage, and the other 2660 are null from a record of 99999.0; no cap fell below its floor, so the raise to the floor was not exercised. |
| A deck without `VAZMAXT` | Both conversions exit 0, and the two directories hold the same case files, compared file by file. At capture, both conversions of an October 2026 NEWAVE deck with REST. DEFL. MAXIMA at 0 and no `VAZMAXT` record exited 0 and the two directories held the same case files. |

Captured with the novomodelo-bridge source of the 0.23.1 release, and for the before-and-after rows with the source just before the change, with novomodelo-python 0.23.1, in December 2026; no novomodelo run is involved.

### The guide's NEWAVE deck and a January 2026 NEWAVE deck, with `restricao-vazao.csv` flow constraints

A run is recorded; the rows say what it verifies and what it found.

The first deck, the guide deck, is the team's NEWAVE deck prepared for the guide of the hydro-coupling experiments run on novomodelo, with seven canal plants; its `restricao-vazao.csv` holds the `RHQ_1` constraint. The second is a whole January 2026 NEWAVE case with no flow constraint. Each is converted into a new directory.

| Check | Verifies |
| --- | --- |
| The guide deck with `REST.HID. VAZAO(RHQ)` at 1 | The conversion exits 0, and `constraints/generic_constraints.json` holds `RHQ_1`: the `hydro_outflow` of Foz do Chapecó plus Quebra Queixo at 125 m³/s or more in every block of each stage before the month in `ree.dat` from which the plants stop being represented individually. A run records the capture month. At capture, the conversion exited 0 and `RHQ_1` is `hydro_outflow` of Foz do Chapecó plus Quebra Queixo at 125 m³/s or more, with no upper bound, in each of the 3 blocks of all 72 stages, since the `ree.dat` month is January 2032, after the last stage. |
| The January 2026 deck | The conversion exits 0 and writes no `RHQ_` constraint, and the case files equal those of the release before the RHQ conversion, compared file by file. At capture, the conversion of the January 2026 deck exited 0 and wrote no `RHQ_` constraint, and its case files equal those of the source just before the change. |
| The guide deck with the switch at 0 | The conversion exits 0, writes no `RHQ_` constraint and reports the informational diagnostic that the file is switched off. At capture, the conversion of a copy of the guide deck with the line at 0 exited 0, wrote no `RHQ_` constraint, reported the informational `dger-switch-off` diagnostic for `restricao-vazao.csv`, and differs from the conversion with the line at 1 only in `constraints/generic_constraints.json` and `constraints/generic_constraint_bounds.parquet`. |

Captured with the novomodelo-bridge source of the 0.23.1 release, and for the before-and-after rows with the source just before the change, with novomodelo-python 0.23.1, in December 2026; no novomodelo run is involved.

### The guide's NEWAVE deck and a January 2026 NEWAVE deck, with canal plants that have a minimum outflow

A run is recorded; the rows say what it verifies and what it found.

The first deck is the guide deck, the NEWAVE deck of the hydro-coupling experiments' guide described above. The second is a whole January 2026 NEWAVE case. Each is converted into a new directory and checked with `check newave`.

| Check | Verifies |
| --- | --- |
| The guide deck, `convert newave` | The conversion exits 0 and warns `hydro-canal-plant-outflow-floor` at JORDAO, LAJES and PIMENTAL, and at no plant whose floor is 0. A run records the capture month. At capture, the conversion exited 0 and warned at JORDAO (10 m³/s, `VAZMIN`), LAJES (5.5 m³/s, `VAZMINT`) and PIMENTAL (6000 m³/s, `VAZMINT`); BILLINGS, MOXOTO, TOCOS and VIGARIO, the other plants that divert flow, have a floor of 0 and are not listed. |
| The guide deck, `check newave` | The command exits 1 with the same rows. At capture, the command exited 1 with the same three rows. |
| The January 2026 deck | The conversion gives no `hydro-canal-plant-outflow-floor` warning. At capture, the conversion exited 0 with no such warning, and `check newave` exited 0. |

Captured with the novomodelo-bridge source of the 0.23.1 release, with novomodelo-python 0.23.1, in December 2026; no novomodelo run is involved.

### `decomp-jan-26` and the guide's DECOMP deck built from it, converted with `--no-fcf`, for the terminal-stage unit-group cap

A run is recorded; the rows say what it verifies and what it found.

The guide deck of this section is the DECOMP deck of the same hydro-coupling experiments: `decomp-jan-26` with the guide's edits applied, which delete the `AC NUMPOS` and `AC NPOSNW` records among other lines, and with its `vazoes.rv0` replaced by the output of a GEVAZP run; every other file is the official deck's. Each deck is converted into a new directory with `--no-fcf`. Two more decks are built from the official one, each into its own directory: one with only the guide's `dadger.rv0` and one with only the guide's `vazoes.rv0`.

| Check | Verifies |
| --- | --- |
| The two conversions, `constraints/hydro_unit_group_bounds.parquet` | Both exit 0 and the tables have the same rows. The cells differ only in `max_turbined_m3s` on the terminal stage, at plants whose terminal-stage inflow, less the room in their reservoir, exceeds the head-limited flow while the head-limited flow at that inflow is below the flow their available power allows. At capture they are SIMPLICIO (129), COARACY NUNES (280) and PONTE PEDRA (281), by `hidr.dat` code, differing by +0.0018, +0.0019 and −0.0005 m³/s on caps of about 289, 382 and 75 m³/s. |
| The terminal-stage inflow behind those cells | The two decks' `vazoes.rv0` hold different terminal-stage probabilities, and the weighted mean inflow differs at most plants. A plant whose available power sets its cap keeps it, however its inflow moves, and every weekly stage's cap is equal in both. |
| The official deck with only the guide's `vazoes.rv0` | The table equals the guide conversion's, cell by cell: the cells above move with the inflow fan. |
| The official deck with only the guide's `dadger.rv0` | The table equals the official conversion's, cell by cell: the deleted `AC NUMPOS` and `AC NPOSNW` records move no cap on this deck. |

Captured with the novomodelo-bridge source after 0.23.0, before the next release, in December 2026; no novomodelo run is involved. The unit test `test_inflow_above_the_limit_sets_the_limit_at_that_outflow` in `tests/decomp/test_turbine_limit.py` pins the rule behind the cells.

### A DECOMP deck with plants that declare `AC NUMPOS` and no `AC NPOSNW`, converted with `--no-fcf`

A run is recorded; the rows say what it verifies and what it found.

The deck is a whole DECOMP deck, with its `vazoes.rvN` and `hidr.dat`, in which some plants declare `AC NUMPOS` without `AC NPOSNW`. It is converted with `--no-fcf` with the release before the `NUMPOS` fallback and with the release that has it, each into a new directory.

| Check | Verifies |
| --- | --- |
| `recent_inflows` on the `NUMPOS` posto | For every plant that declares `AC NUMPOS` without `NPOSNW` (identified by its `hidr.dat` code), `hydros[].recent_inflows` in `boundary_conditions.json` equals the `vazoes.rvN` observations of its `NUMPOS` posto. Every other value in the case files equals the previous release's conversion, compared file by file. A run records the novomodelo-bridge versions compared and the capture month. At capture, on eleven whole 2026 DECOMP decks, `decomp-jan-26` among them, both conversions of each deck wrote, for the four plants that declare `AC NUMPOS` without `NPOSNW` (FONTES AB (147), P.AFONSO 4 (175), VIGARIO (182) and ITIQUIRA II (305)), the 11 monthly observations that an independent reading of `vazoes.rvN` with `idecomp` gives at their `NUMPOS` posto, 300; those observations are 0 at posto 300 and at posto 252, ITIQUIRA II's `hidr.dat` posto, so the reading does not tell the source just before the change from the one that has it, although the coupling posto of ITIQUIRA II moves from 252 to 300 between them; the two directories of each deck differ only in the initial and minimum storage of the plants marked `NW`, ESTRELA and, on seven of the decks, FOZ DO PRATA, which start at 0 hm3 with the source that has the change, as the changelog entry for `convert decomp` that starts a plant marked `NW` at 0 hm3 says, and every other value is equal. |

Captured with the novomodelo-bridge source of the 0.23.1 release, and for the before-and-after rows with the source just before the change, with novomodelo-python 0.23.1, in December 2026; no novomodelo run is involved.

### A DECOMP deck with cut files and plants coupled on `NUMPOS`, run by DECOMP with its coupling report

A run is recorded for the rows that say what it found; the others say why they wait.

The deck is a whole DECOMP deck with its cut files, in which every posto rule occurs: plants with `AC NPOSNW`, plants with `AC NUMPOS` only (ITIQUIRA II on posto 300 on the decks studied), and plants with neither. It is converted into a new directory and run by DECOMP with `IR ACOPLA` added to a copy of `dadger.rvN`.

| Check | Verifies |
| --- | --- |
| Plants with `NPOSNW` | Every plant with `AC NPOSNW` couples on the same posto as in the release before the `NUMPOS` fallback. At capture, with each source reading the coupling posto of every plant on twelve whole 2026 DECOMP decks, `decomp-jan-26` among them, the 27 plants with `AC NPOSNW` of each deck couple on the same posto in both, and ITIQUIRA II (305) is the only plant of any deck whose posto differs; the two conversions of `decomp-jan-26` with its cut files hold the same `boundary/cuts/`. |
| Plants coupled on `NUMPOS` | Each plant with `AC NUMPOS` and no `NPOSNW` couples on its `NUMPOS` posto, and that posto equals the one DECOMP's `IR ACOPLA` output lists for the plant. A run records the DECOMP version and the capture month. At capture, the source that has the fallback couples ITIQUIRA II (305) on posto 300, its `NUMPOS` posto, where the source just before it coupled on posto 252, its `hidr.dat` posto; FONTES AB (147), P.AFONSO 4 (175) and VIGARIO (182), whose `hidr.dat` posto is 300 too, couple on it with both. Not run at capture: the comparison with the posto in DECOMP's listing needs a DECOMP run, and no DECOMP binary is at hand. |

Captured with the novomodelo-bridge source of the 0.23.1 release, and for the before-and-after rows with the source just before the change, with novomodelo-python 0.23.1, in December 2026; no novomodelo run is involved.

### Two full DECOMP decks with plants marked `NW`, converted with `--no-fcf` and with their cuts

A run is recorded; the rows say what it verifies and what it found.

Each deck is converted into a new directory with `--no-fcf` and again with its cut files, with the release before the `NW` plants start at 0 hm3 and with the release that has it.

#### `decomp-jan-26`, with ESTRELA marked `NW`

| Check | Verifies |
| --- | --- |
| ESTRELA (260) in `hydros.json` | The plant's initial storage is 0.0, its minimum storage 0.0, its maximum storage 232.54 and its `entry_stage_id` 7. Every other value in the case files equals the previous release's conversion, compared file by file, except the `boundary/cuts/` of the conversion with the cut files, which now carry no storage term for an `NW` reservoir a cut couples. At capture, the conversions of the release source, with `--no-fcf` and with the cut files, gave ESTRELA an initial storage of 0.0, a minimum storage of 0.0, a maximum storage of 232.54 and an `entry_stage_id` of 7; against the source just before the change, each pair of directories differs only in ESTRELA's initial storage in `boundary_conditions.json` and its minimum storage in `system/hydros.json`, both 232.54 before; the two `boundary/cuts/` are identical, since ESTRELA is a run-of-river plant and takes no storage term in the cuts with either source, and `boundary/manifest.bin` differs only in the creation time it records, as it does between two conversions of the same source. |
| `novomodelo validate` | Both converted cases are valid, with no errors. At capture, `convert decomp --validate` with the release source exited 0 on the conversion with `--no-fcf` and on the one with the cut files, with warnings and no error. |

#### `decomp-ago-26`, with ESTRELA and FOZ DO PRATA marked `NW`

| Check | Verifies |
| --- | --- |
| FOZ DO PRATA (96) and ESTRELA in `boundary_conditions.json` | Both plants start at 0 hm3. A run records the novomodelo-bridge versions compared and the capture month. At capture, the conversion of the source that has the change started FOZ DO PRATA (96) and ESTRELA at 0 hm3 in `boundary_conditions.json`, with a minimum storage of 0 hm3 in `system/hydros.json`, where the source just before the change started them at 17 and 232.54 hm3; no other value differs between the two directories; the deck's directory holds no cut file, so its conversion with its cuts imports none and holds the same case files as the one with `--no-fcf`, in the source just before the change, in the source that has it and in the release source. |
| `novomodelo validate` | Both converted cases are valid, with no errors. At capture, `convert decomp --validate` with the release source exited 0 on the conversion with `--no-fcf` and on the one with its cuts, which imports none, with warnings and no error. |

Captured with the novomodelo-bridge source of the 0.23.1 release, and for the before-and-after rows with the source just before the change, with novomodelo-python 0.23.1, in December 2026; no novomodelo run is involved.

### A NEWAVE case converted with `--study-months` so that a filling starts after the cutoff

A run is recorded for the rows that say what it found; the others say why they wait.

The deck is a whole NEWAVE case whose `exph.dat` has a filling plant that starts after the cutoff chosen with `--study-months`. It is converted into a new directory.

| Check | Verifies |
| --- | --- |
| Storage of the filling plant | The plant's initial storage equals its `exph.dat` dead-volume share of its minimum storage, and its minimum storage equals that initial storage. `novomodelo validate` on the converted case exits 0. At capture, on a November 2026 NEWAVE deck converted with `--study-months 24`, FOZ DO PRATA, whose filling starts at stage 33 with 0 % of its dead volume filled, started at 0 hm³ with a minimum storage of 0 hm³, which is 0 % of the deck's 17 hm³, and `convert newave --validate` exited 0 with warnings and no error, where the source just before the change started the plant at 17 hm³ with a minimum storage of 17 hm³. |
| A held plant with a `modif.dat` `VMINT` above its seed | The plant stays at its seed storage and the conversion keeps the stage floor that `VMINT` gives, which sits above the initial storage. Passing means the case validates and trains: `novomodelo validate` exits 0 and a short `novomodelo run` completes its first iteration, since no test or run covers whether novomodelo accepts that floor at stage 0. A run records the novomodelo version and the capture month. Not run at capture: it needs `novomodelo run`, and the novomodelo binary at hand prints 0.23.0, not 0.23.1. |

Captured with the novomodelo-bridge source of the 0.23.1 release, and for the before-and-after rows with the source just before the change, with novomodelo-python 0.23.1, in December 2026; no novomodelo run is involved.

### The guide's NEWAVE deck with SAZ. GTMIN E GTMAX at 1 and a January 2026 NEWAVE deck without the line

A run is recorded; the rows say what it verifies and what it found.

The first deck is the guide deck, the NEWAVE deck of the hydro-coupling experiments' guide described above, whose `dger.dat` has SAZ. GTMIN E GTMAX at 1. The second is a whole January 2026 NEWAVE case whose `dger.dat` has no such line; it is converted with the release before this change and with the one that has it, each into a new directory.

| Check | Verifies |
| --- | --- |
| Post-study thermal limits on the guide deck | For every thermal plant (identified by its `conft.dat` code) that operates in the last study year (2028 on that deck), `min_generation_mw` and `max_generation_mw` in `constraints/thermal_bounds.parquet` at each post-study stage equal those at the stage of the same calendar month in the last study year, and `cost_per_mwh`, where set, equals the last study month's. A run records the capture month. At capture, `min_generation_mw` and `max_generation_mw` equal those of the same calendar month of 2028 at all 3852 post-study plant-stages of the 107 thermal plants, which all operate in 2028, and `cost_per_mwh` equals the last study month's at the 2772 plant-stages where that month sets it; the same deck with the line at 0 differs from the 2028 months at 360 of the 3852 plant-stages. |
| A deck without the line | Both conversions exit 0, and `constraints/thermal_bounds.parquet` and `system/thermals.json` hold the same values in both directories. A run records the novomodelo-bridge versions compared. At capture, both conversions exited 0 and the two directories held the same case files, `constraints/thermal_bounds.parquet` and `system/thermals.json` among them. |

Captured with the novomodelo-bridge source of the 0.23.1 release, and for the before-and-after rows with the source just before the change, with novomodelo-python 0.23.1, in December 2026; no novomodelo run is involved.

### The guide's DECOMP deck and `decomp-jan-26`, converted with `--no-fcf`, for the cost of diverted flow

A run is recorded; the rows say what it verifies and what it found.

The first deck is the guide deck, the DECOMP deck of the hydro-coupling experiments' guide described above. The second is `decomp-jan-26`. Each is converted with `--no-fcf` into a new directory.

| Check | Verifies |
| --- | --- |
| The guide deck, `convert decomp --no-fcf` | The conversion exits 0 and writes a 0 diversion cost. Every other value equals the previous release's conversion of the same deck, and `novomodelo validate` on the converted case exits 0. At capture, the conversion exited 0 and wrote a 0 diversion cost in `penalties.json`, where the source just before the change wrote 0.00036, the spillage cost; no other value differs between the two directories; `convert decomp --no-fcf --validate` with the release source exited 0 with warnings and no error. |
| `decomp-jan-26`, `convert decomp --no-fcf` | The seven plants that divert flow (JORDAO, BILLINGS, LAJES, MOXOTO, TOCOS, VIGARIO and PIMENTAL) get a 0 diversion cost, and `novomodelo validate` on the converted case exits 0. At capture, the seven plants carry a diversion in `system/hydros.json`, and `penalties.json` holds one diversion cost for the whole case, 0, where the source just before the change wrote 0.00036; no other value differs between the two directories; `convert decomp --no-fcf --validate` with the release source exited 0 with warnings and no error. |

Captured with the novomodelo-bridge source of the 0.23.1 release, and for the before-and-after rows with the source just before the change, with novomodelo-python 0.23.1, in December 2026; no novomodelo run is involved.

### A NEWAVE deck with a plant filling its dead volume at the case's end, converted with the deck's horizon and with `--study-months`

No run of this check is recorded yet; the rows say what a run verifies.

The deck is a whole NEWAVE case whose `exph.dat` has a plant that is still filling its dead volume at the end of the case. It is converted twice into new directories: with the deck's horizon, and with `--study-months` set so that the cutoff falls inside the filling.

| Check | Verifies |
| --- | --- |
| `filling_min_rate_m3s` of the plant | The value for the plant in `system/hydros.json` is the same in both converted cases. |
| `novomodelo validate` | It exits 0 on each converted case. |

### The guide's NEWAVE deck with and without `micropenalidades.dat` and a January 2026 NEWAVE deck without the file

A run is recorded; the rows say what it verifies and what it found.

The first deck is the guide deck, the NEWAVE deck of the hydro-coupling experiments' guide described above, whose `micropenalidades.dat` gives NEWAVE's defaults except a 0 diverted-flow entry. It is also used as a copy without that file. The second is a whole January 2026 NEWAVE case that has no `micropenalidades.dat`. Each conversion goes into a new directory.

| Check | Verifies |
| --- | --- |
| The guide deck and its copy without the file, `convert newave` with the same release | The two cases differ only in the diverted-flow cost, 0 with the file, in `penalties.json` and, when written, `constraints/penalty_overrides_hydro.parquet`. At capture, both conversions exited 0 and the cases differed only in the diverted-flow cost, which is 0 in `penalties.json` with the file and the spillage cost, about 1.8 × 10⁻⁴, without it; without the file `constraints/penalty_overrides_hydro.parquet` also holds that cost as one more column, `diversion_cost`, and every other value is equal. |
| `check newave` on the guide deck | It passes its micro-penalty check and lists the file's eight entries. At capture, the command passed its micro-penalty check and listed the eight entries of the file, and exited 1 on the canal-plant warning of the guide deck. |
| `novomodelo validate` on the converted guide deck | It exits 0. At capture, the conversion with `--validate` exited 0, and the validation of novomodelo-python 0.23.1 reported warnings and no error. |
| The January 2026 deck, converted with the release before this change and with the one that has it | Both conversions write the same `penalties.json`, and `check newave` lists `micropenalidades.dat` among the absent optional inputs. At capture, both conversions exited 0 and wrote the same `penalties.json`, the two directories holding the same case files, and `check newave` listed `micropenalidades.dat` among the absent optional inputs and exited 0. |

A run records the novomodelo version and the capture month.

Captured with the novomodelo-bridge source of the 0.23.1 release, and for the before-and-after rows with the source just before the change, with novomodelo-python 0.23.1, in December 2026; no novomodelo run is involved.

### A DECOMP deck with cut files and a `VMORTOINI` plant filling past the study, run by DECOMP with its coupling report

No run of this check is recorded yet; the rows say what a run verifies.

The deck is a whole DECOMP deck with its cut files in which a `UH` reservoir has an initial dead volume (field 8), `VM` filling rates and a field 7 stage after the last stage. It is converted into a new directory with its cuts and again with `--no-fcf`, and run by DECOMP with `IR ACOPLA` added to a copy of `dadger.rvN`, which writes `memcal.xxx` and `energia_acopla.xxx` (DECOMP user manual, sections 3.4.8.6, 4.4.4.1 and 4.4.4.2).

| Check | Verifies |
| --- | --- |
| The plant in the converted cuts | `convert decomp` lists the plant in `boundary-fcf-filling-storage-unpriced` with the β of its cut row, and `boundary/cuts/` carries no storage term for it and keeps its inflow terms. `novomodelo validate` passes on both converted cases. |
| The plant in DECOMP's coupling | `memcal.xxx` and `energia_acopla.xxx` show whether DECOMP counts the plant's storage in the coupling energy. If DECOMP leaves it out, the boundary agrees with DECOMP's and the finding can become a note. A run records the DECOMP version and the capture month. |

### A DECOMP deck with `UH` plants filling their dead volume, with `VM` and `DF` records, converted with `--no-fcf`

No run of this check is recorded yet; the rows say what a run verifies.

The deck is a whole DECOMP deck in which a `UH` reservoir has an initial dead volume (field 8) below its minimum volume, `VM` rates, `DF` bottom outflows and a field 7 stage inside the study, and another `UH` plant has an initial dead volume at or above its minimum. It is converted into a new directory with `--no-fcf` and trained by Novomodelo.

| Check | Verifies |
| --- | --- |
| The filling plant in the case files | `boundary_conditions.json` starts the plant at its field 8 volume, `system/hydros.json` gives it the entry stage of field 7 counted from 1, and `constraints/hydro_bounds.parquet` carries its `VM` rate and its `DF` outflow floor on each stage before that entry. |
| The plant whose dead volume is full | It starts at its field 8 volume, held in its storage range, fills nothing and enters at its field 7 stage. |
| `novomodelo validate` and a short `novomodelo run` | The case is valid and its first training iteration completes. A run records the novomodelo version and the capture month. |

### A whole NEWAVE case solved by Novomodelo, opened with `dashboard`

No run of this check is recorded yet; the rows say what a run verifies.

The case is converted into a new directory, its `config.json` set to a truncating inflow method (`truncation` or `truncation_with_penalty`), and solved by the novomodelo release the bridge pairs with; `novomodelo-bridge dashboard <case>` then exits 0. Under the `penalty` method the water balance also carries the inflow penalty slack, which the total inflow leaves out, so the storage row would not close. `tests/decks/newave_mini` has this shape, but its solve takes minutes, so the balance is checked here and not in the suite.

| Check | Verifies |
| --- | --- |
| Storage balance | From the hydro rows `DashboardData.load` builds for the case, for every plant, stage and scenario except a plant that is neither filling nor operating at the stage: the final storage less the initial storage equals the total inflow less the outflow, the evaporation, the realized withdrawal, the diverted flow sent and the pumped flow out, plus the pumped flow in, each as a volume over the stage, within 1e-6 hm³. |
| Plant Explorer | Each plant shows Total Inflow beside Incremental Inflow; Realized Withdrawal, Diverted Outflow, Diverted Inflow, Pumped Out and Pumped In on the plants that have them; and the evaporation, minimum turbined flow and minimum outflow violation charts on the plants the run wrote them for. Each chart of a bounded variable draws the bounds of `training/dictionaries/bounds.parquet`, a bound of 0 included, and no line for an unbounded side. On a case with a plant whose `exph.dat` filling starts after the first stage, the first operating plant below counts its inflow until the filling starts. |
| Energy Balance | The Hydro Flows and Violations section has one card per series the run wrote. On a run with one simulation scenario, each card's SIN line equals the sum of its submarket lines plus the plants that have no home bus. |
| Constraints | For a generic constraint some scenario violates, a VminOP constraint when the case has one, the chart plots Violation P50 and P90 on a right axis in the constraint's unit; the P90 at a stage is the 90th percentile over the scenarios of that stage's slack in `violations/generic`, and a stage that k of n equally likely scenarios violate is shaded at k/n of the darkest red. In a browser, the block view's violation axes sit on their own panels. |
| Stochastic Model tab | In a browser, on a case with `exports.stochastic` on and an inflow history. The Spatial Correlation section draws the historical, synthetic and model maps for the selected season, three across from a window width of about 1670 px, two across from 768 px and one across below that. Under three-parameter lognormal residuals it has no model map and its title names only the historical and synthetic sides; the two maps sit two across from 768 px and one across below that. A side with no value for the season shows its reason in place of its map, and changing the season swaps the reason and the map back and forth. The Inflow Indicators table lists the SIN, the buses and each plant; a click on a row draws that entity's statistics in the detail table beside it, under a line that gives the occurrence its simulated series is compared from or says the series is left blank, and a blank statistic shows a dash with its reason on hover. The Inflow by Bus bar facets keep each panel's title, tick labels and axis title inside the chart margin. The tab opens with the System-Wide Inflow section. |

A run records the novomodelo version, the solve time and the capture month.

### A whole DECOMP deck with `VI` travel time and pumping stations, solved by Novomodelo and opened with `dashboard`

No run of this check is recorded yet; the rows say what a run verifies.

The deck is converted into a new directory, its `config.json` set to a truncating inflow method as in the NEWAVE check above, and solved by the novomodelo release the bridge pairs with; `novomodelo-bridge dashboard <case>` then exits 0. `tests/decks/decomp_mini` closes the same balance in the suite; a whole deck adds the `VI` records, the pumping stations and the past outflows of a real case.

| Check | Verifies |
| --- | --- |
| Storage balance | The storage row of the NEWAVE check above, on this case. A plant below a `VI` travel time counts the release of the plant above it from the stages the travel time spans, and in the first stages the outflows before the study that `boundary_conditions.json` gives. |
| Plant Explorer | The Plant Explorer row of the NEWAVE check above; Pumped Out and Pumped In appear on each station's source and destination plants. |
| Energy Balance | The Energy Balance row of the NEWAVE check above, with Itaipu counted at its submarket's bus. |
| Constraints | The Constraints row of the NEWAVE check above, for a generic constraint of the deck that some scenario violates. |
| Stochastic Model tab | The Stochastic Model tab row of the NEWAVE check above, on a case that has no inflow history and no exported stochastic model. The Spatial Correlation section draws the synthetic map and gives the reason in place of the historical and model maps, wrapping at the same width. The Inflow Indicators table shows dashes with their reasons in the Historical and Model columns, and the legend under it gives the reasons. |

A run records the novomodelo version, the solve time and the capture month.

### A December NEWAVE PMO case with its vazoes.dat history, converted and solved by Novomodelo, read for its inflow indicators

The deck is a December 2026 PMO case: `dger.dat` asks for five study years from 2026 and five post-study years, and `vazoes.dat` holds the monthly history from 1931. `convert newave` turns it into a new directory with 161 plants, 167 thermal plants, 5 buses, 6 lines and 109 monthly stages from December 2026, and writes `exports.stochastic: true` with the truncating inflow method. As converted, the training asks for 50 iterations of 200 forward passes and an iteration takes 75 to 82 minutes on 12 threads, so the `iteration_limit` stopping rule was lowered to 3 and the rest of the configuration kept: the fitted model, the 2000 simulated scenarios and the horizon. The policy is therefore not converged, with the lower bound above the upper bound estimate at the second and third iterations, and the cost and bound values of this case carry no meaning. The indicators read the history, the fitted model and the simulated inflows. The storage balance of the whole-case entry above is an identity of each stage's water balance and does not depend on convergence. `novomodelo-bridge dashboard <case> -o <new directory>/dashboard.html --json` then reads the solved case.

The page is read with a throwaway script kept outside the repository. It takes the JSON of `window._stochIndicatorData = (...);` by the pattern of `_indicator_text` in `tests/dashboard/test_stochastic.py`, runs `node --check` on each inline script of the tab, and evaluates the page's scripts under node with a fake DOM and a fake Plotly that records its calls, then opens each entity of the indicator explorer and each plant of the plant explorer and changes the season of the correlation maps.

| Check | Verified |
| --- | --- |
| Indicators file | The command exits 0 with status `ok`, and `dashboard_inflow_indicators.parquet` is written beside the page. The envelope carries two findings, both INFO: `inflow-burn-in-exceeds-horizon`, described in the next row, and `inflow-zero-variance` for 11 plants whose inflow is constant, with a standard deviation of 0, in some seasons. On the historical side that is 5 plants: Itutinga, Paranapanema, P. Passos and Itiquira II in all 12 months, and Pimental in June, July and December. On the synthetic side it is the same 5 plants, Pimental in 10 months, and 6 more, A.S. Oliveira (12), Jacui (76), Fontes (93), Xingo (111), Coaracy Nune (144) and Belo Monte (151), in 91 plant-seasons in all. The model side lists none, since its skewness is blank for another reason, `no_closed_form_lognormal`. The finding gives each plant's seasons and its sides as two separate lists, so its Pimental row, which reads January, February and May to December with the sides Historical and Synthetic, is the union of the two sides and does not say which side holds which month. The file holds 562002 rows for 161 plants, 4 buses and the SIN, 187334 on each side. The historical side has 178522 valued rows, 8766 `zero_variance` and 46 `insufficient_sample`, because its dry spells are cut per entity, in the per-entity window designed for the historical side. The model side has 25847 valued rows, the mean of each entity, the standard deviation of each plant and the autocorrelation of each plant, with 159396 `no_closed_form_lognormal`, 830 `no_closed_form` and 1261 `zero_variance`, the autocorrelations of the 11 plants whose fitted standard deviation is 0 in some season. The synthetic side has 159707 valued rows, 12522 `burn_in_exceeds_horizon`, 15062 `zero_variance` and 43 `insufficient_sample`; the `burn_in_exceeds_horizon` rows are the 197 rows of each of the six blank plants and the 11340 plant-pair correlations that hold one of them. The header reads `scenario_scheme` `out_of_sample`, `scenario_selection` `sampled`, `weighting` `uniform`, `comparison_valid` true and `residual_distribution` `lognormal_3p`. The last column, `burn_in_occurrences`, holds the burn-in of the entity a synthetic row describes, and the larger of the two entities' burn-ins on the rows of a pair. The header keys that describe the burn-in are in the next row. |
| Burn-in | The header reads `burn_in_scope` `entity`: each simulated series leaves out its own burn-in, the occurrences until the initial state no longer moves its mean and variance. The burn-ins of the 161 plants run from 0 to 120 occurrences, with a median of 36 (`burn_in_entity_min_occurrences` 0, `burn_in_entity_median_occurrences` 36.0 and `burn_in_entity_max_occurrences` 120), the SIN's is 60, and buses 0 to 3 have 72, 36, 48 and 48. `burn_in_occurrences` and `dry_spell_window_occurrences` are null, `dry_spell_window_step_occurrences` is 12, `horizon_occurrences` is 109 and `burn_in_entities_without_window` is 6. The header also reads `burn_in_rule` `conditional_mean`, `burn_in_mean_tolerance` 0.02236, `burn_in_variance_tolerance` 0.05 and `burn_in_amplitude_tolerance` 0.01118; the rule did not fall to `amplitude`. The case has 109 stages, so a series whose burn-in leaves less than one cycle, 12 occurrences, is left blank: the 6 plants of `burn_in_entities_without_window` are Jupia (34), Ponte de Pedra (145), Espora (152) and Itiquira I (153), each with a burn-in of 120, and Jauru (117) and Salto Verdinho (128), each with 108. No bus and not the SIN is left blank. `max_lag` is 12, the cycle length: the limit that the compared sample sets, the 109 occurrences less the earliest start, occurrence 0, less 1, is 108, so the cap of 12 binds. The historical side has 23184 plant autocorrelation rows (161 plants, 12 seasons, 12 lags), 22545 valued and 639 `zero_variance`, the model side has 23184, 21923 valued and 1261 `zero_variance`, and the synthetic side has 23184, 21059 valued, 864 `burn_in_exceeds_horizon` (the 6 blank plants' 12 seasons and 12 lags) and 1261 `zero_variance`. The envelope carries one INFO finding for the blank plants, `inflow-burn-in-exceeds-horizon`, titled "Simulated inflows left blank: burn-in leaves less than one cycle (6)". Its summary says that the burn-in of each listed series leaves less than one cycle of a simulation of 109 season occurrences, so the Stochastic Model tab and the indicators file leave its simulated statistics blank, and that the other series, the history and the fitted model keep theirs. Its table has the columns Level, ID, Name and Burn-in (occurrences), with one Plant row for each of the six. |
| History | `history_window` is 1931 to 2024 and `history_years` is 94. The case's `scenarios/inflow_history.parquet` holds monthly rows for the 161 plants from January 1931 to November 2026, and the converted `estimation.history_years` window ends in 2024, so the months of 2025 and 2026 are outside the statistics. The envelope has no `inflow-history-partial-months` finding: no plant has a month that the history covers in part. |
| Indicator payload | `window._stochIndicatorData` is 2754374 characters for 161 plants, 4 buses and the SIN (166 entities), against the limit of 3000000. It carries a `starts` entry for each entity, the line the explorer shows above that entity's table: "Simulated series compared from occurrence 36 (73 of 109)." for a plant with a burn-in of 36, "Simulated series compared from occurrence 0 (109 of 109)." for a plant with none, "Simulated series compared from occurrence 60 (49 of 109)." for the SIN, and "Simulated series left blank: its burn-in of 120 occurrences leaves less than one cycle of the 109 simulated." for Jupia. |
| Tab scripts | The tab holds 7 inline scripts and `node --check` passes on each. Under node the scripts raise no exception: the indicator explorer drew a table for each of the 166 entities, the SIN first, under its start line, with 10 columns by 197 rows; the plant explorer drew 161 plants with 1431 traces, 155 plants with 9 traces and 6 with 6; the correlation maps redrew for all 12 seasons, with the historical and the synthetic maps holding values in every season and the model map holding none, which shows "The statistic has no closed form under the three-parameter lognormal residual." in place of its map; and 1513 traces were captured over 192 Plotly calls in all. The reader takes each explorer table by its tag, because the start line is a paragraph that comes first in the container: a reader that takes the container's first child counts 0 columns by 0 rows for the SIN, though the table is drawn in full. A copy of the scripts with `rows.forEach` renamed `rows.forEachBroken` made the same reader report 167 exceptions, one in the load handler and one for each of the 166 entities, the first reading "TypeError: entry.rows.forEachBroken is not a function", and no table for the SIN, so a clean run is not vacuous. The page of this run still drew a model panel; the tab now leaves it out under three-parameter lognormal residuals, so a new run of this case draws the historical and synthetic maps only, with fewer Plotly calls than counted here. |
| Time and memory | Measured in December 2026 at 2000 scenarios, 161 plants and 109 monthly stages of 3 blocks, on 16 CPUs, with the novomodelo-bridge development source that follows the 0.23.1 release, novomodelo 0.23.1 and polars 2.2.0. The budget is 60 s of wall time and 2 GB of peak resident memory for the inflow scenario quality path: the synthetic reader with its compare-start copy, the indicator table and the data of the Stochastic Model tab. A throwaway script kept outside the repository calls what `dashboard` calls for that path, in the same order and from the temporal and entity loaders to the write of `dashboard_inflow_indicators.parquet`, with only the training half of the output metadata, which is all the path reads. Under `/usr/bin/time -v` on the virtual environment's Python it took 142.5, 45.2 and 58.3 s in three sequential runs, a median of 58.3 s against the 60 s budget. The runs are of the same code, case and environment, yet the wall time varied from 45.2 to 142.5 s; at least 37 GB of memory was available before and after each run, the server is shared, and the cause of the spread was not investigated. The median is 1.7 s under the budget and the first run alone took more than twice it, so the margin of the time budget is thin. The process's peak resident memory in the loading step, `load_inflow_quality`, read inside the script, was 1 526 168, 1 596 356 and 1 573 544 kB, a maximum of 1.60 GB, within the 2 GB budget; an independent sampling of the resident memory reads at most 1.54 GB. The maximum that `/usr/bin/time -v` reports, 0.91 GB at most, is not quoted: it equals the peak of the script's last step, the write of the table, because the script resets its peak counter between steps. An earlier measure of this path, made while the global burn-in left the whole synthetic side blank so that the synthetic kernels did not run, took a median of 10.0 s; the time rose because the synthetic side is now computed. A fourth run, with the functions of the loading step wrapped to time them (its memory figures are not budget figures, since the wrappers reset the peak counter), spent 40.21 s in the loading step: the two correlation kernels, `correlation_rows` and `autocorrelation_rows`, took 20.19 s of it (50.2 %), 18.32 s on the synthetic side, and the computation of the burn-ins 0.20 s, about 0.5 %. The synthetic reader with its compare-start copy took 5.05 s in that run; that is the time of one step inside the breakdown, not a measure of the reader alone, and it has no memory figure of its own. The whole `dashboard` command is outside that budget by design and is recorded as an observation: one run took 554.3 s and peaked at 32.11 GB, so no median is stated. An earlier measure of the command, under the global burn-in, was a median of 326.7 s over three runs with a peak of 32.2 GB at most, and put the cost in the loaders and tabs that read the simulated hydro output (`simulation/hydros`, 6.2 GB on disk), not in the inflow path; that attribution was not measured again for the single run. |

Captured with novomodelo 0.23.1 and the novomodelo-bridge development source that follows the 0.23.1 release, in December 2026. The solve took 5 h 28 min on 12 threads: 3 training iterations of 75 to 82 minutes each, then the 2000-scenario simulation in 95 minutes.

### A January DECOMP deck, converted and solved by Novomodelo, read for its inflow indicators

The deck is a January RV0 with six weekly stages from 27 December and one stage of 528 h that closes February, 169 plants, 104 thermal plants, 6 buses (four submarkets and two fictitious nodes) and the cut file of the boundary. `convert decomp` turns it into a new directory and leaves `exports.stochastic` off. The converter's `penalty` inflow method was set to `truncation`, as the whole-deck entries above ask, and novomodelo solved the case on 3 threads, converging by the gap rule at the 38th iteration with a gap of 0.0008 %. `novomodelo-bridge dashboard <case> -o <new directory>/dashboard.html --json` then reads it, and the page is read as in the NEWAVE entry above.

| Check | Verified |
| --- | --- |
| Indicators file | The command exits 0 with status `ok`, and `dashboard_inflow_indicators.parquet` is written beside the page. The envelope carries two INFO findings: `inflow-scenario-comparison-invalid`, because the simulation uses the `external` scheme, and `inflow-zero-variance` for all 169 plants, whose inflow is the same in each of the 116 scenarios in January, and in February too for 17 of them. The file holds 545202 rows for 169 plants, 4 buses and the SIN. The header reads `scenario_scheme` `external`, `scenario_selection` `enumerated`, `weighting` `probability`, `comparison_valid` false, `burn_in_rule` `none`, `burn_in_occurrences` 0, `max_lag` 1 and `residual_distribution` `normal`; it also reads `burn_in_scope` `global` and `horizon_occurrences` 2, and its per-entity keys, `burn_in_entity_min_occurrences`, `burn_in_entity_median_occurrences`, `burn_in_entity_max_occurrences` and `burn_in_entities_without_window`, are null. The last column of the file, `burn_in_occurrences`, is 0 on every synthetic row and null on every other row. Against the same case run with the code before the per-entity burn-in, the file differs in that column and in floating-point round-off only: the column names and types, the key columns, `sample_size`, `unit`, `null_reason` and the rows that hold a value are equal, and so are the two findings. The 12683 valued rows agree with that run within 1e-12 of their scale, the larger of 1, the value and the mean of the same entity, season and side, and by at most 5.8×10⁻¹⁶ of it, but 10273 of them are not bit-equal, because the scenario weights are now divided by their sum once instead of twice. That cause rests on the code change and on a synthetic reproduction; the case's own probabilities were not read. |
| No history | The historical side is null on all 181734 rows with `no_history`, and `history_window` and `history_years` are null. The model side is null on all 181734 rows with `no_stochastic_export`, which is expected while `convert decomp` leaves the export off. The synthetic side has 12683 valued rows, 150703 `insufficient_sample` (the seasons of the year the 7 stages do not reach), 17478 `zero_variance` and 870 `no_history`, the dry-spell indicators, whose threshold is a historical season mean. |
| Hours weighting | The synthetic mean of a season weights each stage by its hours, but no season of this deck separates that mean from the simple mean of its stages: the six weeks are season 0 at 168 h each, and the stage of 528 h is season 1 alone. For the 169 plants and both seasons the hours-weighted mean and the simple mean, computed from the case's simulated inflows, differ by 0.0, and each equals the file's value to within 8×10⁻¹² m³/s, a gap that is round-off in the synthetic means. This deck leaves the weighting to `tests/novomodelo/test_synthetic_inflow_scenarios.py` (`test_consecutive_stages_of_one_season_make_one_occurrence_weighted_by_hours`). |
| Indicator payload | `window._stochIndicatorData` is 633341 characters for 169 plants, 4 buses and the SIN (174 entities), against the limit of 3000000. Its `starts` entry for each of the 174 entities reads "Simulated series compared from occurrence 0 (2 of 2)." |
| Tab scripts | The tab holds 5 inline scripts and `node --check` passes on each. Under node the scripts raise no exception: the indicator explorer drew a table for each of the 174 entities, the SIN first with 10 columns by 65 rows; the plant explorer drew 169 plants with 507 traces; the correlation maps redrew for all 12 seasons, with only the synthetic map holding values; and 526 traces were captured over 173 Plotly calls in all. |

Captured with novomodelo 0.23.1 and the novomodelo-bridge development source that follows the 0.23.1 release, in December 2026. The solve took 805 s on 3 threads.

### The NEWAVE deck of the PDE 2035 reference case, converted before and after the fictitious twins of future plants were left out

The deck is the reference case EPE built for NEWAVE 30.0.4. Four of its future plants fill their dead volume in `exph.dat` beside a fictitious twin on the same posto that has a filling of its own: TELEM BORBA (56) and FIC TELEM B (316), MIRADOR (250) and FIC MIRADOR (293), FORMOSO (493) and FIC FORMOSO (494), APERTADOS (578) and FIC APERTADO (353). `convert newave` converts it into two new directories, once with the source before the change and once with the source after it, and the two cases are compared file by file. The check needs only the deck.

| Check | Verified |
| --- | --- |
| Plants of the case | The case holds 168 hydros, against 172 before. The codes 293, 316, 353 and 494 are in no plant reference of its JSON files and in no `hydro_id` column of its parquet files. |
| Cascade | FORMOSO drains to SOBRADINHO (169) and APERTADOS to ITAIPU (66), where both drained to the sea before. No other plant changes its downstream plant, and every downstream plant is in the case. |
| Inflow history | `scenarios/inflow_history.parquet` equals the earlier one once the rows of the four plants are dropped from it. The mean inflows of the plants add up to 70848.1 m³/s, against 71695.5 before: the difference, 847.4 m³/s, is the inflow the four twins duplicated. |
| Penalties | `penalties.json` is byte for byte the earlier one, and `constraints/penalty_overrides_hydro.parquet` equals the earlier one once the rows of the four plants are dropped from it. |
| Findings | `fictitious-plants-excluded` lists 20 plants, the 16 of before and the four twins. `ne-filling-plant` lists 8, against 12 before, and none is fictitious. |

Captured with the novomodelo-bridge development source that follows the 0.23.2 release, in December 2026.

### A full NEWAVE case whose `hidr.dat` cota-area polynomial makes a reservoir's area fall as the volume rises

| Check | Verified |
| --- | --- |
| The held area against `novomodelo validate` | On the PDE 2035 case, the `hidr.dat` level-to-area polynomial of FORMOSO (493) has its minimum near level 506.1 m, above the plant's minimum level of 505.3 m, so the area falls from 259.24 to 258.93 km² before it grows, and novomodelo refused the converted case. Converted into a new directory by the bridge source that holds the area flat, together with the changes that leave out displaced filling twins and refuse unreadable `vazpast.dat` months, the case's `system/hydro_geometry.parquet` holds the area at the largest value reached at smaller volumes, and the `hydro-geometry-area-flattened` warning lists only FORMOSO, raised from 1432.09 to 1745.33 hm³ by at most 0.316 km² (0.12%). `novomodelo validate`, built from novomodelo `main` before its 0.24.0 release, reports 0 errors and 9 warnings. The solver was not run. Of 20 other local decks, the 12 that convert get no such warning. The other 8, all DECOMP decks, stopped on the zero NCS block factor that novomodelo 0.23.2 refuses, so the DECOMP side of the hold has no real-deck check yet. It is due once the novomodelo-python pin accepts that factor. It needs a novomodelo binary. Captured in December 2026. |

### A March DECOMP deck, with and without its cut files, solved with and without `scenarios/inflow_seasonal_stats.parquet`

The deck is a March 2026 RV3 with three stages from 21 March, a terminal fan of 143 scenarios and 169 plants; with its cut files the converted case carries 19 more plants, the coupling auxiliaries. Each form of the deck is converted into a new directory by the bridge source that still writes `scenarios/inflow_seasonal_stats.parquet` and by the source that does not, and a third case is the first conversion with that file deleted. Novomodelo solves every case with the configuration `convert decomp` writes, on 3 threads.

| Check | Verified |
| --- | --- |
| Converted case | The two conversions of each form differ in `conversion_manifest.json`, in the absence of `scenarios/inflow_seasonal_stats.parquet` and, with cut files, in `boundary/manifest.bin`, whose season descriptor no longer lists the plants. Every other file is byte for byte the same. |
| `novomodelo validate` | Every case is valid, with no errors. |
| Results | For each form, the three runs write the same bytes in every file under `output/` except ten: the cuts and bases of `output/policy`, every simulation partition and every training table but those listed here are identical. `training/convergence.parquet` and both `solver/iterations.parquet` differ in their timing columns only, `training/timing/iterations.parquet`, the three `metadata.json` and `training/dictionaries/codes.json` in times of the run, `output/policy/manifest.bin` in its season descriptor, and `training/model_provenance.json` in its inflow `estimation_path`, which reads `user_stats_white_noise` with the file and `deterministic` without it. |
| A boundary converted without the file, in a case that has it | The `boundary/` of the new conversion, copied into the earlier conversion of the same deck, is refused by `novomodelo validate` with one error on `policy.boundary`, which names the first plant that the case models and the boundary does not. The opposite pairing, the earlier `boundary/` in a case without the file, is accepted and gives the results above. |

Captured with novomodelo 0.24.1 and the novomodelo-bridge development source that follows the 0.24.0 release, in December 2026. With cut files the training stopped at the 14th iteration; without them, at the 35th.

## Excerpts still to capture

These would turn the remaining reader checks into ordinary tests. Take the
file from any deck that has it, keep the header and the first few stages'
rows, confirm the reader parses it, and commit it under
`tests/fixtures/decomp_results/`.

| Reader | File | Columns the test asserted |
| --- | --- | --- |
| `read_relato_costs`, `read_relato_membership` | `relato.rvN` | rows present; membership has `codigo_usina` and `codigo_ree`. The parser needs the complete report, so a head excerpt does not work; a block-wise excerpt tool or a deliberately larger fixture is required. |
| `read_dec_estatfpha` | `dec_estatfpha.rvN` | `variavel`, `valor` |
| `read_dec_oper_evap` | `dec_oper_evap.csv` | `evaporacao_calculada_hm3`; no `patamar` column |
| `read_dec_oper_rhesoft` | `dec_oper_rhesoft.csv` | `codigo_restricao`, `limite_MW`, `valor_MW`, `violacao_absoluta_MW` |

`read_eco_fpha` runs against a committed `eco_fpha_.rvN` excerpt, and its
absent-file contract is covered synthetically.

## Restoring the whole-deck checks

The checks in the tables above genuinely need a whole deck, a solved novomodelo
case, or the solver binary. They are worth having, as a separate suite that
runs where the data is rather than as skipped tests in the default one:

1. Host the decks and solved cases outside git, in a location every
   contributor can fetch from, with one script that downloads them to a
   directory of the caller's choice.
2. Read that directory and the solver path from environment variables (for
   example `NOVOMODELO_BRIDGE_DECK_ROOT` and `NOVOMODELO_BIN`) instead of fixed paths,
   and select the suite with a dedicated pytest marker so it is never mixed
   into the default run.
3. Run it on a schedule or on demand in CI with the fetch step, so a failure
   is seen and a skip is impossible.
4. Attach the deck identifier and the capture date to every pinned value, so
   a reviewer knows what the number is a fact about.

Until that suite exists, this page records what those checks verify.
