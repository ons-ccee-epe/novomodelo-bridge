# `novomodelo-bridge`

Convert power system data to Novomodelo input format.

**Usage**:

```console
$ novomodelo-bridge [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--version`: Show the version and exit.
* `--install-completion`: Install completion for the current shell.
* `--show-completion`: Show completion for the current shell, to copy it or customize the installation.
* `--help`: Show this message and exit.

**Commands**:

* `dashboard`: Generate an interactive HTML dashboard...
* `convert`: Convert data from a source format to...
* `compare`: Compare source model inputs/results...
* `check`: Validate source-model inputs without...
* `export`: Export Novomodelo artifacts to external...

## `novomodelo-bridge dashboard`

Generate an interactive HTML dashboard from Novomodelo simulation results.

**Usage**:

```console
$ novomodelo-bridge dashboard [OPTIONS] {case_dir}
```

**Arguments**:

* `case_dir <path>`: Path to the Novomodelo case directory.  [required]

**Options**:

* `-o, --output <path>`: Output HTML file path (default: &lt;case_dir&gt;/dashboard.html).
* `--open`: Open the generated dashboard in the default web browser after writing it.
* `--json`: Emit a single machine-readable JSON verdict to stdout and suppress the human-readable (Rich) output.
* `-v, --verbose`: Print warnings and notes in full and raise the console log level (-v INFO, -vv DEBUG).  [default: 0]
* `--log-file PATH`: Write the full DEBUG log to PATH (the console verbosity is unaffected).
* `--no-color`: Disable coloured output (also honoured via the NO_COLOR env var).
* `--quiet`: Suppress the summary and info notes; warnings/errors still show.
* `--help`: Show this message and exit.

## `novomodelo-bridge convert`

Convert data from a source format to Novomodelo JSON.

**Usage**:

```console
$ novomodelo-bridge convert [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `newave`: Convert a NEWAVE case directory to a...
* `decomp`: Convert a DECOMP deck revision to a...

### `novomodelo-bridge convert newave`

Convert a NEWAVE case directory to a Novomodelo case directory.

**Usage**:

```console
$ novomodelo-bridge convert newave [OPTIONS] {src} {dst}
```

**Arguments**:

* `src <path>`: Path to the NEWAVE case directory.  [required]
* `dst <path>`: Path to the output Novomodelo case directory.  [required]

**Options**:

* `--validate`: After conversion, validate the output with the novomodelo package.
* `--force`: Overwrite destination directory if it already contains files.
* `--diagnostics-json PATH`: Also write the conversion diagnostics (counts + findings) as JSON once the conversion completes.
* `--json`: Emit a single machine-readable JSON verdict to stdout and suppress the human-readable (Rich) output.
* `--dry-run`: Run the full conversion in memory and report what would be written, without creating or modifying the destination directory.
* `--json-float-digits N`: Write every float in the case&#x27;s JSON files with N significant digits (1-17); 17 keeps full precision. Parquet files are unaffected. Below 10 digits novomodelo may reject the case, since it cross-checks JSON values against Parquet tables and unit-group sums to a 1e-9 relative tolerance.  [default: 15; 1&lt;=x&lt;=17]
* `--study-months N`: Keep only the first N study months (12 up to the deck&#x27;s study months in dger.dat). Below the deck&#x27;s, the post-study months follow month N and take their values from the last study year in place of the deck&#x27;s POS records, and plants that enter from month N on stay in the case without operating. Results differ from the NEWAVE run of the same deck unless N equals the deck&#x27;s study months.  [x&gt;=12]
* `--post-study-months Q`: Use Q post-study months in place of the 12 x num_anos_pos_estudo in dger.dat; plants that enter in the months cut stay in the case without operating, and added months repeat the post-study values month by month. Results differ from the NEWAVE run of the same deck unless Q equals 12 x num_anos_pos_estudo.  [x&gt;=0]
* `-v, --verbose`: Print warnings and notes in full and raise the console log level (-v INFO, -vv DEBUG).  [default: 0]
* `--log-file PATH`: Write the full DEBUG log to PATH (the console verbosity is unaffected).
* `--no-color`: Disable coloured output (also honoured via the NO_COLOR env var).
* `--quiet`: Suppress the summary and info notes; warnings/errors still show.
* `--help`: Show this message and exit.

### `novomodelo-bridge convert decomp`

Convert a DECOMP deck revision to a Novomodelo case directory.

Deck features the conversion leaves out (``check decomp`` lists them per
deck) are reported as warnings, never dropped silently. The boundary FCF is
imported by default whenever the deck declares its cut files; ``--no-fcf``
skips it.

**Usage**:

```console
$ novomodelo-bridge convert decomp [OPTIONS] {src} {dst}
```

**Arguments**:

* `src <path>`: Path to the DECOMP deck directory.  [required]
* `dst <path>`: Path to the output Novomodelo case directory.  [required]

**Options**:

* `--force`: Overwrite destination directory if it already contains files.
* `--validate`: After conversion, validate the output with the novomodelo package.
* `--diagnostics-json PATH`: Also write the conversion diagnostics (counts + findings) as JSON once the conversion completes.
* `--json`: Emit a single machine-readable JSON verdict to stdout and suppress the human-readable (Rich) output.
* `--dry-run`: Run the full conversion in memory and report what would be written, without creating or modifying the destination directory.
* `--json-float-digits N`: Write every float in the case&#x27;s JSON files with N significant digits (1-17); 17 keeps full precision. Parquet files are unaffected. Below 10 digits novomodelo may reject the case, since it cross-checks JSON values against Parquet tables and unit-group sums to a 1e-9 relative tolerance.  [default: 15; 1&lt;=x&lt;=17]
* `--no-fcf`: Skip importing the deck&#x27;s boundary FCF. By default, when the deck declares cortes/cortesh files (its FC records), they are imported as a terminal-stage novomodelo policy checkpoint via an in-process 1-iteration novomodelo pass (slow; requires novomodelo-python). Pass this for a quick conversion without the terminal FCF. The FCF is always skipped under --dry-run.
* `-v, --verbose`: Print warnings and notes in full and raise the console log level (-v INFO, -vv DEBUG).  [default: 0]
* `--log-file PATH`: Write the full DEBUG log to PATH (the console verbosity is unaffected).
* `--no-color`: Disable coloured output (also honoured via the NO_COLOR env var).
* `--quiet`: Suppress the summary and info notes; warnings/errors still show.
* `--help`: Show this message and exit.

## `novomodelo-bridge compare`

Compare source model inputs/results against Novomodelo, or two Novomodelo outputs against each other.

**Usage**:

```console
$ novomodelo-bridge compare [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `decomp`: Compare a DECOMP run&#x27;s published operation...
* `newave`: Compare NEWAVE published results against...
* `novomodelo`: Compare the results of two Novomodelo runs.

### `novomodelo-bridge compare decomp`

Compare a DECOMP run&#x27;s published operation against Novomodelo&#x27;s simulation.

Informational: divergences never change the exit code. Exits 1 if the source
case is not found or is refused, or holds no dec_oper_*.csv table (the DECOMP
run did not finish), and 2 if the case was converted from another deck, the
Novomodelo output was written from an earlier conversion of the case, or the
output cannot be read.

The Overview tab&#x27;s cost breakdown is at present value on both sides:
each stage&#x27;s DECOMP parcels are discounted by that stage&#x27;s ratio of
present-value to nominal cost, both printed in DECOMP&#x27;s cost report.
Percentile bands are omitted (or labelled low-N where one would
otherwise appear) for a deterministic tree with too few scenarios to
report a spread without synthesizing it.

**Usage**:

```console
$ novomodelo-bridge compare decomp [OPTIONS] {decomp_dir} {novomodelo_output_dir}
```

**Arguments**:

* `decomp_dir <path>`: Path to the DECOMP deck directory (deck + dec_oper_*.csv result files, all directly in it).  [required]
* `novomodelo_output_dir <path>`: Path to the Novomodelo output directory.  [required]

**Options**:

* `--tolerance <float>`: Largest gap, as a fraction, at which a variable counts as close (default 0.05); beyond four times it a variable is far. Overridable via NOVOMODELO_BRIDGE_RESULTS_TOLERANCE or novomodelo-bridge.toml.  [env var: NOVOMODELO_BRIDGE_RESULTS_TOLERANCE]
* `--format FORMAT`: Output formats: console,html,csv,parquet,json,all. Comma-separated and/or repeatable. Overridable via NOVOMODELO_BRIDGE_FORMAT or novomodelo-bridge.toml. (default: console,parquet,json)  [env var: NOVOMODELO_BRIDGE_FORMAT]
* `--out-dir <path>`: Directory for file artifacts. Overridable via NOVOMODELO_BRIDGE_OUT_DIR or novomodelo-bridge.toml. (default: &lt;novomodelo_output_dir&gt;/comparison_artifacts).  [env var: NOVOMODELO_BRIDGE_OUT_DIR]
* `--json`: Emit a single machine-readable JSON verdict to stdout and suppress the human-readable (Rich) output.
* `-v, --verbose`: Print warnings and notes in full and raise the console log level (-v INFO, -vv DEBUG).  [default: 0]
* `--log-file PATH`: Write the full DEBUG log to PATH (the console verbosity is unaffected).
* `--no-color`: Disable coloured output (also honoured via the NO_COLOR env var).
* `--quiet`: Suppress the summary and info notes; warnings/errors still show.
* `--help`: Show this message and exit.

### `novomodelo-bridge compare newave`

Compare NEWAVE published results against Novomodelo simulation output.

Informational: divergences never change the exit code. Exits 1 if the source
case is not found or is refused, or holds no MEDIAS-*.CSV table (the NEWAVE
run, or nwlistop on it, did not finish), and 2 if the case was converted from
another deck, the Novomodelo output was written from an earlier conversion of
the case, or the output cannot be read.

**Usage**:

```console
$ novomodelo-bridge compare newave [OPTIONS] {newave_dir} {novomodelo_output_dir}
```

**Arguments**:

* `newave_dir <path>`: Path to the NEWAVE case directory (case + MEDIAS-*.CSV result files, all directly in it).  [required]
* `novomodelo_output_dir <path>`: Path to the Novomodelo output directory.  [required]

**Options**:

* `--tolerance <float>`: Largest gap, as a fraction, at which a variable counts as close (default 0.05); beyond four times it a variable is far. Overridable via NOVOMODELO_BRIDGE_RESULTS_TOLERANCE or novomodelo-bridge.toml.  [env var: NOVOMODELO_BRIDGE_RESULTS_TOLERANCE]
* `--format FORMAT`: Output formats: console,html,csv,parquet,json,all. Comma-separated and/or repeatable. Overridable via NOVOMODELO_BRIDGE_FORMAT or novomodelo-bridge.toml. (default: console,parquet,json)  [env var: NOVOMODELO_BRIDGE_FORMAT]
* `--out-dir <path>`: Directory for file artifacts. Overridable via NOVOMODELO_BRIDGE_OUT_DIR or novomodelo-bridge.toml. (default: &lt;novomodelo_output_dir&gt;/comparison_artifacts).  [env var: NOVOMODELO_BRIDGE_OUT_DIR]
* `--json`: Emit a single machine-readable JSON verdict to stdout and suppress the human-readable (Rich) output.
* `-v, --verbose`: Print warnings and notes in full and raise the console log level (-v INFO, -vv DEBUG).  [default: 0]
* `--log-file PATH`: Write the full DEBUG log to PATH (the console verbosity is unaffected).
* `--no-color`: Disable coloured output (also honoured via the NO_COLOR env var).
* `--quiet`: Suppress the summary and info notes; warnings/errors still show.
* `--help`: Show this message and exit.

### `novomodelo-bridge compare novomodelo`

Compare the results of two Novomodelo runs.

The first directory is the baseline and the second the candidate; the two
runs may come from different novomodelo versions or from the same one.

Informational: divergences never change the exit code. Exits 1 if an output
directory is not found or lacks its hydro or bus list, and 2 if a directory
is not a Novomodelo output, one of its files cannot be read, or it was
written from an earlier conversion of its case.

**Usage**:

```console
$ novomodelo-bridge compare novomodelo [OPTIONS] {baseline_output} {candidate_output}
```

**Arguments**:

* `baseline_output <path>`: Path to the Novomodelo output directory of the baseline run.  [required]
* `candidate_output <path>`: Path to the Novomodelo output directory of the candidate run.  [required]

**Options**:

* `--baseline-label <str>`: Name of the baseline run in the report and the terminal (default: Novomodelo &lt;version&gt; when the versions differ, else the case directory name).
* `--candidate-label <str>`: Name of the candidate run, defaulting as --baseline-label.
* `--tolerance <float>`: Largest gap, as a fraction, at which a variable counts as close (default 0.05); beyond four times it a variable is far. Overridable via NOVOMODELO_BRIDGE_RESULTS_TOLERANCE or novomodelo-bridge.toml.  [env var: NOVOMODELO_BRIDGE_RESULTS_TOLERANCE]
* `--format FORMAT`: Output formats: console,html,csv,parquet,json,all. Comma-separated and/or repeatable. Overridable via NOVOMODELO_BRIDGE_FORMAT or novomodelo-bridge.toml. (default: console,parquet,json)  [env var: NOVOMODELO_BRIDGE_FORMAT]
* `--out-dir <path>`: Directory for file artifacts. Overridable via NOVOMODELO_BRIDGE_OUT_DIR or novomodelo-bridge.toml. (default: &lt;candidate_output&gt;/version_comparison_artifacts).  [env var: NOVOMODELO_BRIDGE_OUT_DIR]
* `--json`: Emit a single machine-readable JSON verdict to stdout and suppress the human-readable (Rich) output.
* `-v, --verbose`: Print warnings and notes in full and raise the console log level (-v INFO, -vv DEBUG).  [default: 0]
* `--log-file PATH`: Write the full DEBUG log to PATH (the console verbosity is unaffected).
* `--no-color`: Disable coloured output (also honoured via the NO_COLOR env var).
* `--quiet`: Suppress the summary and info notes; warnings/errors still show.
* `--help`: Show this message and exit.

## `novomodelo-bridge check`

Validate source-model inputs without converting.

**Usage**:

```console
$ novomodelo-bridge check [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `newave`: Validate a NEWAVE case directory without...
* `decomp`: Validate a DECOMP deck revision without...

### `novomodelo-bridge check newave`

Validate a NEWAVE case directory without converting or writing any files.

**Usage**:

```console
$ novomodelo-bridge check newave [OPTIONS] {src}
```

**Arguments**:

* `src <path>`: Path to the NEWAVE case directory.  [required]

**Options**:

* `--json`: Emit a single machine-readable JSON verdict to stdout and suppress the human-readable (Rich) output.
* `--study-months N`: Keep only the first N study months (12 up to the deck&#x27;s study months in dger.dat). Below the deck&#x27;s, the post-study months follow month N and take their values from the last study year in place of the deck&#x27;s POS records, and plants that enter from month N on stay in the case without operating. Results differ from the NEWAVE run of the same deck unless N equals the deck&#x27;s study months.  [x&gt;=12]
* `--post-study-months Q`: Use Q post-study months in place of the 12 x num_anos_pos_estudo in dger.dat; plants that enter in the months cut stay in the case without operating, and added months repeat the post-study values month by month. Results differ from the NEWAVE run of the same deck unless Q equals 12 x num_anos_pos_estudo.  [x&gt;=0]
* `-v, --verbose`: Print warnings and notes in full and raise the console log level (-v INFO, -vv DEBUG).  [default: 0]
* `--log-file PATH`: Write the full DEBUG log to PATH (the console verbosity is unaffected).
* `--no-color`: Disable coloured output (also honoured via the NO_COLOR env var).
* `--quiet`: Suppress the summary and info notes; warnings/errors still show.
* `--help`: Show this message and exit.

### `novomodelo-bridge check decomp`

Validate a DECOMP deck revision without converting or writing any files.

Also reports what the conversion will leave behind, so a deferred feature
is never a silent omission.

**Usage**:

```console
$ novomodelo-bridge check decomp [OPTIONS] {src}
```

**Arguments**:

* `src <path>`: Path to the DECOMP deck directory.  [required]

**Options**:

* `--json`: Emit a single machine-readable JSON verdict to stdout and suppress the human-readable (Rich) output.
* `-v, --verbose`: Print warnings and notes in full and raise the console log level (-v INFO, -vv DEBUG).  [default: 0]
* `--log-file PATH`: Write the full DEBUG log to PATH (the console verbosity is unaffected).
* `--no-color`: Disable coloured output (also honoured via the NO_COLOR env var).
* `--quiet`: Suppress the summary and info notes; warnings/errors still show.
* `--help`: Show this message and exit.

## `novomodelo-bridge export`

Export Novomodelo artifacts to external formats (DESSEM, etc.).

**Usage**:

```console
$ novomodelo-bridge export [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `dessem`: Export Novomodelo FCF to DESSEM-compatible...

### `novomodelo-bridge export dessem`

Export Novomodelo FCF to DESSEM-compatible mapcut, cortdeco, infofcf.dat and ptoper.dat files.

Reads a Novomodelo policy checkpoint from a solved case directory and writes
DECOMP-format mapcut and cortdeco binary files that DESSEM can consume. The
arguments follow the chain of models: the medium-term case, the DECOMP deck,
then the solved short-term case.

MEDIUM_TERM_DIR is the medium-term Novomodelo case, such as one converted
from NEWAVE. Only its stages.json is read, so a directory holding that file
alone is enough.

DECOMP_DIR is the deck the case was converted from. Its caso.dat names the
revision, which sets the output file extension (mapcut.rv0, cortdeco.rv0,
etc.), its hidr.dat codes label the hydro plants in the cut files, its
dadgnl NL records give each GNL plant&#x27;s lag in months, and the order of
its VI records numbers the plants with a water travel time.

The cuts of the first cut-building node carry each GNL plant&#x27;s coefficient
for the delivery the plant commits in the case&#x27;s first stage, in R$/MWh
and the same on every load block. mapcut register 9 carries the load-block
hours of the month after the study, from the stage of MEDIUM_TERM_DIR&#x27;s
stages.json that runs that whole month. The policy&#x27;s other GNL
coefficients are left out and counted in the export notes. A plant with
no coefficient for that delivery gets 0.0 and a warning. Each stage&#x27;s mapcut
register 10 also carries the cost of the GNL generation committed before
the study, from the case&#x27;s boundary_conditions.json (or the deprecated
initial_conditions.json), in 10³ R$. Every export warns that mapcut&#x27;s
physical records and register 10&#x27;s remaining cost parcels are zeros.

When the case holds its simulation output, the export also writes
infofcf.dat: the GNL generation the first study stage decides for the
delivery the cuts price (FCFFIX GTERF), the load-block hours of register 9
(DURPAT) and each submarket&#x27;s mean spot price per stage (BENFUT), with
submarkets numbered by the deck&#x27;s SB records. It writes ptoper.dat too: the
GNL generation of the first study stage, PTOPER, which fixes the GNL plants
over the DESSEM horizon, from the day that stage starts to the end of the
study. The export assumes the DESSEM study starts on that day and reads no
DESSEM deck. Register 10 then prices the GTERF generation for the month
after the study and, in the last stage, the month after that one. A case
without simulation output, or with an incomplete one, gets the pair and a
warning instead, and an earlier infofcf.dat or ptoper.dat in the output
directory is deleted. --force is needed to write into a directory that
holds any of these files.

**Usage**:

```console
$ novomodelo-bridge export dessem [OPTIONS] {medium_term_dir} {decomp_dir} {case_dir}
```

**Arguments**:

* `medium_term_dir <path>`: Path to the medium-term Novomodelo case; only its stages.json is read.  [required]
* `decomp_dir <path>`: Path to the DECOMP deck directory the case was converted from.  [required]
* `case_dir <path>`: Path to the solved Novomodelo case directory.  [required]

**Options**:

* `-o, --output <path>`: Output directory. Default: CASE_DIR/dessem_fcf/
* `--force`: Overwrite existing outputs.
* `--include-terminal`: Include terminal pool in ECO CSV output.
* `--audit-csv`: Emit audit CSVs (eco/ and content/ directories).
* `--json`: Emit a single machine-readable JSON verdict to stdout.
* `-v, --verbose`: Print warnings and notes in full and raise the console log level (-v INFO, -vv DEBUG).  [default: 0]
* `--log-file PATH`: Write the full DEBUG log to PATH.
* `--no-color`: Disable coloured output.
* `--quiet`: Suppress info messages; warnings/errors still show.
* `--help`: Show this message and exit.
