# novomodelo-bridge

`novomodelo-bridge` converts hydrothermal dispatch cases written for the Brazilian
planning models **NEWAVE** (long term) and **DECOMP** (short term) into the
input format of [Novomodelo](https://github.com/ons-ccee-epe/novomodelo), an open-source
SDDP solver, and compares the two models' results once both have been run.
It also compares two Novomodelo runs with each other, such as one case solved
by two novomodelo releases.

It is a command-line tool. A session typically goes:

1. `check` that a source case is complete enough to convert;
2. `convert` it into a Novomodelo case directory;
3. solve that directory with the `novomodelo` solver;
4. `compare` the source model's published results against Novomodelo's simulation;
5. open an interactive `dashboard` of the Novomodelo run.

## Installation

```bash
uv tool install novomodelo-bridge    # isolated, on-PATH CLI (recommended)
pipx install novomodelo-bridge       # alternative
pip install novomodelo-bridge        # into the current environment
```

Requires Python 3.12 or newer. The install pulls in `novomodelo-python`, Novomodelo's
Python bindings, so `convert --validate`, `compare`, and the DECOMP boundary
cost-to-go import work without further setup. `novomodelo-python` ships prebuilt
wheels for common platforms; if pip reports that none matches yours, see the
[novomodelo repository](https://github.com/ons-ccee-epe/novomodelo) for build options.

The `novomodelo` solver itself is a separate install: `cargo install --locked
novomodelo-cli`, or a prebuilt archive from the
[novomodelo releases](https://github.com/ons-ccee-epe/novomodelo/releases)
(see the novomodelo README). novomodelo-bridge does not need it to convert or
compare. You need it to solve the converted case between those two steps.

### Versions

A novomodelo-bridge release targets one novomodelo release of the same minor
version, which its CHANGELOG section names: the converted case follows that
novomodelo release's input contract, and the bridge depends on exactly that
`novomodelo-python` release. A fix to the bridge alone raises only the bridge's
patch number, so the two patch numbers can differ. The pin is exact because novomodelo loads a
DECOMP boundary imported by `convert decomp` only in the version of the
`novomodelo-python` that wrote it (see the
[DECOMP track page](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/docs/decomp.md#running-a-case-with-an-imported-boundary)).
`convert --validate` skips its validation step, with a note, when the
installed `novomodelo-python` is older than the paired release.

## Quick start

```bash
# 1. Preflight the source case. Exit 0 = ready, 1 = ready with warnings, 2 = will not convert.
novomodelo-bridge check newave /path/to/newave_case

# 2. Convert into a new Novomodelo case directory (--force overwrites a non-empty one).
novomodelo-bridge convert newave /path/to/newave_case ./my_case

# 3. Solve with novomodelo. By default the solver writes its results to ./my_case/output/.
novomodelo run ./my_case

# 4. Compare NEWAVE's published results with Novomodelo's simulation. Differences do not change the exit code.
novomodelo-bridge compare newave /path/to/newave_case ./my_case/output --format html

# 5. Browse the Novomodelo run.
novomodelo-bridge dashboard ./my_case --open
```

Replace `newave` with `decomp` for a DECOMP deck; the flow is the same. The
DECOMP track imports the deck's boundary cost-to-go function by default, which
adds one rule for running the case; see the
[DECOMP track page](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/docs/decomp.md).

## Commands

| Command                                        | What it does                                                                                                        |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `convert newave SRC DST`                       | Convert a NEWAVE case directory into a Novomodelo case directory.                                                        |
| `convert decomp SRC DST`                       | Convert a DECOMP deck revision into a Novomodelo case directory.                                                         |
| `check newave SRC` / `check decomp SRC`        | Validate the source inputs without writing anything; report missing inputs and what the conversion would leave out. |
| `compare newave NEWAVE_DIR NOVOMODELO_OUTPUT_DIR`   | Compare NEWAVE's published results (`MEDIAS-*.CSV`, `pmo.dat`) against a Novomodelo simulation output directory.         |
| `compare decomp DECOMP_DIR NOVOMODELO_OUTPUT_DIR`   | Compare a DECOMP run's operation tables (`dec_oper_*.csv`) against a Novomodelo simulation output directory.             |
| `compare novomodelo BASELINE_OUTPUT CANDIDATE_OUTPUT` | Compare two Novomodelo simulation output directories with each other: two novomodelo versions, or two runs of one. |
| `export dessem DECOMP_DIR CASE_DIR` | Export a Novomodelo case's FCF to DESSEM-compatible `mapcut`/`cortdeco` files, and `infofcf.dat` and `ptoper.dat` from its simulation output. |
| `dashboard CASE_DIR`                           | Build an interactive HTML dashboard from a solved Novomodelo case (reads `CASE_DIR/output/`).                            |

Every command accepts `--json`, `-v`/`-vv`, `--log-file PATH`, `--no-color`,
and `--quiet`. `convert` adds `--validate`, `--force`, `--dry-run`,
`--diagnostics-json PATH`, and `--json-float-digits N`; `convert decomp` also
has `--no-fcf`.
`convert newave` and `check newave` also have `--study-months` and `--post-study-months`.
`compare` adds `--tolerance`, `--format`, and `--out-dir`. `export dessem` adds
`--output`, `--force`, `--audit-csv`, and `--include-terminal`. `dashboard`
adds `--output` and `--open`. The generated reference with every option's help
text is [docs/cli.md](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/docs/cli.md).
Shell completion: `novomodelo-bridge --install-completion`.

### What `convert` writes

`DST` becomes a Novomodelo case directory: `config.json`, `stages.json`,
`penalties.json`, and `boundary_conditions.json` at the top, entity registries
under `system/`, inflow and load data under `scenarios/`, and bounds and
generic constraints under `constraints/`. Stage-varying tables are Parquet;
everything else is JSON. The layout is Novomodelo's documented input format (see
the [novomodelo documentation](https://docs.modelossetoreletrico.org.br/)).

Next to the case, `conversion_manifest.json` records provenance: the bridge
version and git commit, the source directory, a hash of every input file read,
the entity counts, every diagnostic raised during the run, and, for a NEWAVE
conversion, the study and post-study months it was given.
`compare newave` reads them back.

Diagnostics go to stderr. A warning means the converted case will not give
the source model's results on this deck; an error stops the conversion; a
note records a translation that leaves the results unchanged. An error prints
in full, with its fix. Each warning prints as one line, its title and the
first plants it lists, and the notes as one count; `-v` prints both in full,
with the affected plants and stages and how the results differ, and
`conversion_manifest.json` keeps them all. With `--validate`, Novomodelo
warnings that differ only in their numbers print as one line with a count,
and `-v` lists each one. `--diagnostics-json` saves every diagnostic to a
file once the conversion completes; a conversion that stops reports its
findings on stderr and in `--json`. `--dry-run` runs the whole conversion in
memory and lists what would be written.

### What `compare` writes

`compare` prints a per-variable summary table and writes artifacts to
`NOVOMODELO_OUTPUT_DIR/comparison_artifacts/` (or `--out-dir`). `--format` chooses
the set: `parquet` and `json` (the tidy comparison dataset) by default, `csv`,
`html` for a multi-tab `report.html` covering costs, system and energy
balance, network, convergence, performance, and per-plant detail, or `all`.
The console summary gives each variable's gap, its summed absolute difference
over the summed reference values, and labels it close up to `--tolerance` (5%
by default), far beyond four times it, and moderate in between. `-v` adds a
legend under the table and the comparison notes in full; `comparison.json`
keeps every note.
`comparison.parquet` holds one row per entity, stage, variable, `source` and
`statistic`. `source` names the side a value comes from: `newave` or `decomp`
for the source model and `novomodelo` for the case. `statistic` is `mean` for
the compared value and `p10`, `p50` or `p90` for the percentiles across
Novomodelo's scenarios. `top_divergences.json` gives the source model's value as
`reference_value`.
`compare` is informational: differences between the two models never change the
exit code, and the report is where you judge them.

`compare novomodelo` prints the same summary for the candidate against the
baseline and writes to `CANDIDATE_OUTPUT/version_comparison_artifacts/` (or
`--out-dir`). That default directory is not `comparison_artifacts/`, so a
`compare newave` or `compare decomp` run on the same output keeps its files
untouched. Its `comparison.json` also records what only one of the two outputs
holds. See
[Comparing two Novomodelo runs](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/docs/compare-novomodelo.md).

### What `dashboard` writes

`dashboard` writes the page to `--output` (default `CASE_DIR/dashboard.html`)
and, beside it, `<stem>_inflow_indicators.parquet`, where `<stem>` is the page's
file name without its extension. The file holds the inflow statistics behind the
Stochastic Model tab, one Parquet row per statistic, for each plant, each bus
and the SIN, on the historical, synthetic and model sides. A statistic that
cannot be computed has a null `value` and a `null_reason`, never a zero. The
command writes the Parquet file first: if the indicators fail, it exits 1 and
writes no page, so a page from an earlier run stays as it was. A run with
nothing to compute the indicators from still writes the file, with no rows.

The settings the table was computed under travel as JSON in the Parquet file's
metadata, under the key `novomodelo_bridge.inflow_indicators`, together with
`schema_version`. A reader checks `schema_version` and accepts values it does
not know in the vocabulary columns (`indicator`, `side`, `entity_type`,
`origin`, `unit` and `null_reason`) and columns it does not know: neither
changes the version. A renamed or dropped column, a changed column type, a
change in the unit or meaning of an existing value, and a change in the key
that identifies a row each give a new `schema_version`.

On the synthetic rows, the column `burn_in_occurrences` gives the burn-in: the
season occurrences the comparison leaves out. Under the rules that judge the
fitted model, `conditional_mean` and `amplitude`, each plant, each bus and the
SIN leave out their own, and a correlation between two of them takes the later
of the two; under the other rules every synthetic row carries the same value.
Under `conditional_mean` and `amplitude`, a series whose burn-in leaves less
than one cycle of the simulation has a null synthetic `value`, with
`null_reason` `burn_in_exceeds_horizon`, and keeps its burn-in in the column.
Under the other rules the synthetic rows are blank only when the burn-in covers
the whole simulation. The column is null on the historical and model rows.

The settings name the case that applies in `burn_in_scope`, `entity` or
`global`, and give the simulated season occurrences in `horizon_occurrences`.
Under `entity`, `burn_in_entity_min_occurrences`,
`burn_in_entity_median_occurrences` and `burn_in_entity_max_occurrences` give
the smallest, median and largest burn-in of the plants, the buses and the SIN,
and `burn_in_entities_without_window` counts those left with less than one
cycle. Also under `entity`, the settings keys `burn_in_occurrences` and
`dry_spell_window_occurrences`, which hold one value for every series under
`global`, are null. Under `global`, the keys that summarise the entities are
null.

With `--json`, `summary.output` is the page's path and
`summary.inflow_indicators` is the file's. The
[novomodelo documentation](https://docs.modelossetoreletrico.org.br/), on its
Case conversion page, explains each indicator.

### Machine-readable output

With `--json`, a command prints exactly one JSON document to stdout,
`{schema_version, command, status, summary, diagnostics}`, and nothing else on
stdout, including when it fails. Human-readable rendering is suppressed.

| Command     | Exit codes                                                                                               |
| ----------- | -------------------------------------------------------------------------------------------------------- |
| `check`     | 0 ready, 1 ready with warnings, 2 will not convert                                                       |
| `convert`   | 0 converted, 1 conversion error, 2 `--validate` reported a load failure                                  |
| `compare newave`, `compare decomp` | 0 compared, 1 source case not found or refused, or its run left no results, 2 case from another deck, deck or case that gives one name to two plants or subsystems, Novomodelo output from an earlier conversion of the case, or output unreadable |
| `compare novomodelo` | 0 compared, 1 an output directory not found, or its hydro or bus list missing or malformed, 2 a directory that is not a Novomodelo output, a file that cannot be read, or an output from an earlier conversion of its case |
| `dashboard` | 0 written, 1 error |
| `export`    | 0 exported, 1 export failed, including a case from another deck |

A command line the parser rejects (unknown option or command, missing argument,
invalid value) exits 2 on every command. Under `--json` it prints the same
envelope, with status `error` and a `usage-error` diagnostic, and nothing on
stderr. An error status and a non-zero exit code always travel together.

## Configuration

Defaults for the `compare` options can live in a `novomodelo-bridge.toml`:

```toml
[compare]
format = ["console", "html"]   # or one string; same tokens as --format
out_dir = "comparisons"

[compare.results]
tolerance = 0.05               # largest gap that counts as close
```

The file is looked up in the working directory and its parents, then
`$XDG_CONFIG_HOME/novomodelo-bridge/config.toml`, then
`~/.config/novomodelo-bridge/config.toml`; the first one found is used. The same
settings exist as environment variables (`NOVOMODELO_BRIDGE_RESULTS_TOLERANCE`,
`NOVOMODELO_BRIDGE_FORMAT`, `NOVOMODELO_BRIDGE_OUT_DIR`). Precedence is flag >
environment > file > built-in default.

## Documentation

- [CLI reference](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/docs/cli.md), generated from the command help.
- [NEWAVE track](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/docs/newave.md): inputs, what the converter changes, comparing results.
- [DECOMP track](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/docs/decomp.md): inputs, deferred features, the boundary cost-to-go import, running the case.
- [DESSEM export](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/docs/dessem.md): exporting Novomodelo FCF to DESSEM-compatible format.
- [Comparing two Novomodelo runs](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/docs/compare-novomodelo.md): inputs, how the two runs are aligned, the convergence verdict, exit codes.
- [Mapa de dados NEWAVE](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/docs/newave-data-map.md) and [Mapa de dados DECOMP](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/docs/decomp-data-map.md), in Portuguese: which deck file, record, and column feeds each Novomodelo file and field, and what is not converted yet.
- [Architecture](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/docs/architecture.md): how the code is organised, for contributors.
- [Contributing](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/CONTRIBUTING.md): development setup, tests, quality gates, releasing.
- [Changelog](https://github.com/ons-ccee-epe/novomodelo-bridge/blob/main/CHANGELOG.md).

## Origin and credits

novomodelo-bridge is developed by Operador Nacional do Sistema Elétrico - ONS,
Câmara de Comercialização de Energia Elétrica - CCEE and Empresa de Pesquisa
Energética - EPE, with other contributors, as a fork of
[cobre-bridge](https://github.com/cobre-rs/cobre-bridge). The fork was created
from the cobre-bridge v0.18.0 release (commit `8ca8e38`, tagged `fork-point` in
this repository); every commit up to and including it is cobre-bridge's and is
preserved unchanged here.

## License

Apache-2.0
