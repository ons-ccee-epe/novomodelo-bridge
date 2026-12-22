# DESSEM FCF Export

`export dessem` converts the policy checkpoint of a solved Novomodelo case into the
DECOMP-format binary cut files (`mapcut`, `cortdeco`) that DESSEM reads as its
future cost function. When the case also holds its simulation output, it writes
`infofcf.dat` and `ptoper.dat`, the text files DESSEM reads beside them. This
page covers the workflow, the output artifacts, the conversion premises, and
the current limitations.

## Quick start

```bash
novomodelo-bridge export dessem /path/to/decomp-deck /path/to/case
```

The output appears in `<case>/dessem_fcf/` unless `--output` names another
directory.

## Input

`DECOMP_DIR` is the DECOMP deck the case was converted from with
`convert decomp`. The export reads from it:

- the revision named in `caso.dat`, which sets the output file suffix;
- the hydro plants `convert decomp` converts: the `UH` records with an initial
  volume and those marked `NW`;
- their `hidr.dat` codes, which label the plants in `mapcut`;
- each reservoir's minimum volume at every stage, its `hidr.dat` minimum
  with the deck's `AC VOLMIN` records applied, which sets the useful volume
  of premise P17;
- each GNL plant's lag in months, from its `NL` record in `dadgnl`, which
  `mapcut` carries per GNL plant;
- when the deck has GNL plants, the patamar duration shares of `cortesh.dat`,
  the header of the NEWAVE cuts its `FC NEWV21` record names, which split
  the hours of the months after the study;
- the order of its `VI` records, which numbers the plants with a water travel
  time in `mapcut`;
- its `SB` records, whose codes number the submarkets in `infofcf.dat`.

`mapcut` register 9 carries the load-block hours of the month after the study
(premise P12). That month is the first calendar month starting on or after
the day the case's last stage ends: August for a June DECOMP deck, whose
monthly stage ends on 1 August. Each load block's hours are DECOMP's mean
month of 730.5 h times that load block's duration share for the month in
`cortesh.dat`, as in the `mapcut` DECOMP writes. When the case has more than
one stage, the export takes the hours of the month after that one the same
way, September for a June deck, which price the GNL generation the last stage
signals (premise P25). A deck with GNL plants is refused when it holds no
`cortesh.dat`, when the file cannot be read as a NEWAVE cut header, when it
gives no shares for one of those months, or when it gives another number of
shares than the case's load blocks. A deck without GNL plants is exported
without reading `cortesh.dat`. ONS's DECOMP zip does not include the file: it
comes with the NEWAVE cuts the deck's `FC NEWV21` record names. Copy it from
the NEWAVE run those cuts belong to into the folder the record points to,
relative to the deck folder.

The export pairs each hydro plant and subsystem of the deck with the entity
of the same name in the case, the `IV` node with the case's bus named `IV`.
Names are compared with the blanks around them removed and the letter case
ignored. So a case converted by an earlier version, whose ids are positions
and not the deck's codes, exports the same files as one converted by this
version: `mapcut` and `cortdeco` carry the deck's plant and subsystem codes
either way. The raw-cut audit under `eco/` keeps the case's own ids, as the
policy checkpoint holds them.

The deck must hold exactly the case's hydro plants, under the names the case
gives them. Otherwise the export fails with a message listing the names only
one of them holds. It fails too when the case lacks a subsystem of the deck,
when the deck or the case gives one name to two hydro plants or two
subsystems, when the case has no bus named `IV`, and
when the deck holds another number of stages than the case. Premise P16
describes the `NW` plants, which the export leaves out of the cuts. Likewise
the deck's GNL plants, in ascending code order, must match the case's
anticipated thermals in id order and by name, as a case lists them in
ascending code order whichever way it was converted, and each must have an
`NL` record.

`CASE_DIR` is a Novomodelo case that novomodelo has solved, so `CASE_DIR/output/policy/`
holds its policy checkpoint. The checkpoint is read through `novomodelo-python`, so
it must have been written by the novomodelo release this bridge pairs with; an
older checkpoint is refused with an error naming its format version, and so is
one that holds no cut past its warm-start cuts, from a run that trained none.
A checkpoint whose storage hydros are not the case's, as one written before
the case was converted again, is refused with `case-deck-mismatch`; run
novomodelo on the case again. The export also reads the case's `stages.json`,
`boundary_conditions.json` (or the deprecated `initial_conditions.json`; a
case holding both is refused),
`system/hydros.json`, `system/thermals.json`, and `system/buses.json`.
When `CASE_DIR/output/simulation/` exists, the export reads the simulation
output there to write `infofcf.dat` and `ptoper.dat`; see
[The `infofcf.dat` file](#the-infofcfdat-file) and
[The `ptoper.dat` file](#the-ptoperdat-file).

A plant whose `hydros.json` entry carries `travel_time_hours` is one of
`mapcut`'s travel-time plants, and it must have a `VI` record in the deck.
Each cut then also values the water those plants released that has not yet
reached the plant downstream, per stage of release, from the cut's
transit-bucket coefficients (premise P3).

Each GNL plant's cuts price the delivery the plant commits in the case's
first stage (premise P14). That delivery is the policy slot whose end, less
the plant's lead time, falls in the first stage, a boundary going to the
earlier stage, as novomodelo names the stage that decides a delivery. The
export finds the slot by its delivery dates, never by its position in the
policy's ring of slots. It divides the plant's coefficient by the hours of
that slot's own interval, changes its sign, and writes the result in R$/MWh,
the same on every load block. Only the cuts of the first cut-building node
carry it. `mapcut` register 9 carries, for every GNL plant, the load-block
hours of the month after the study from `cortesh.dat`, which are not the
divisor. A plant for
which the policy holds no slot for that delivery is written as 0.0 with a
warning, and a coefficient of exactly zero is written unchanged. The export
is refused when a plant has more than one slot decided in the first stage,
when a plant has a slot delivering later than the one decided there (refused
with `case-deck-mismatch`: the policy does not match the case's lead time, so
run novomodelo on the case again), or when the first cut-building node is not
at the case's first stage.

`mapcut` register 10 carries, for each study stage, the cost of the GNL
generation committed before the study (premise P11). For every GNL plant, the
export takes the commitment windows in the case's `boundary_conditions.json`
(`thermals[].commitments`), or in the deprecated `initial_conditions.json`
(`past_anticipated_commitments`).
It multiplies the MW of each window that covers the whole stage by the sum of
the stage's load-block hours in `stages.json` and by the plant's
`cost_per_mwh` in `system/thermals.json`. It sums the plants and writes the
result in 10³ R$, not discounted. A stage no window covers gets 0.0. The
export is refused when:

- a window covers a stage only in part;
- a covered stage's load-block hours differ from its calendar span;
- a GNL plant has no window;
- a window names a plant that is not a GNL plant;
- a window starts before the study's end and runs past it;
- two windows of one plant cover the same stage.

A window that lies entirely before the study, or starts at or after the
study's end, counts for no stage and adds nothing.

When the export writes `infofcf.dat`, `mapcut` register 10 also carries the
cost of the GNL generation the study signals past its end (premise P25), in
10³ R$. Each GNL plant's signalled generation is its `GTERF` value, which
stands for the whole month it is delivered in:

- The first stage prices the month after the study: the MW times that
  month's load-block hours from `cortesh.dat` times the plant's
  `cost_per_mwh`, times the share of the month's deliveries the study
  decides. The share counts the deliveries starting in the month in the
  simulation's `output/simulation/anticipated_lanes` over those plus the
  commitment windows of `boundary_conditions.json` starting in it; in a
  June deck, the weekly deliveries from 8 August over those and the window
  from 1 August, 4/5. The value is discounted, as the stage factors are,
  from the study's start to the month's first day.
- The last stage, when it is not the first, prices the month after that one
  whole, with that month's hours from `cortesh.dat`, at the stage's
  own discount factor.
- The other stages hold 0.0, and every stage does when `infofcf.dat` is not
  written.

The `dessem-fcf-gnl-signalled-cost-exported` note lists each priced stage
with its month, hours, plants, share and value.

Novomodelo stores cut values in the run's scaled cost units and records the scale
in each pool's `cost_scale_factor`. The export multiplies every intercept and
coefficient by that factor to get R$. Novomodelo builds the cuts in total
volume, and DESSEM couples them to useful volume, the storage above each
plant's minimum. The export therefore writes each cut's right-hand side in
useful volume (premise P17): it adds to the intercept, for every plant it
writes, run-of-river plants included, the plant's storage coefficient times
its minimum storage. A reservoir's minimum is the one in force at the end of
the stage the cut's pool belongs to, which the deck gives as its `hidr.dat`
minimum with its `AC VOLMIN` records applied. A run-of-river plant takes its
`reservoir.min_storage_hm3` in `system/hydros.json`; when
`constraints/hydro_bounds.parquet` holds its storage at one value on each
stage of the study, a value that may change between stages, while
`system/hydros.json` declares a wider range, it takes the value of the stage
the cut's pool belongs to as its minimum instead. The export then divides the
right-hand sides and the storage and in-transit water coefficients by 1000 for
DECOMP's 10³ R$; the GNL coefficients are written in R$/MWh and are not
divided.

## The `infofcf.dat` file

DESSEM reads `infofcf.dat` beside the cut files. Its `FCFFIX USIT GTERF`
records give the GNL generation already decided beyond DESSEM's horizon,
which, as the DESSEM manual describes, DESSEM multiplies by each cut's GNL
coefficient and takes off the cut's right-hand side; its `BENFUT` records give
each submarket's mean marginal cost per stage. The export takes every value
from the case's simulation output, never from the DECOMP deck or a DECOMP run;
the deck supplies only codes and order. The records, in file order:

| Record | Content |
|--------|---------|
| `MAPFCF TVIAG` | The travel-time plants of `mapcut`, in the order of the deck's `VI` records. |
| `MAPFCF SISGNL` | One record per submarket and `NL` lag of the GNL plants, in the order of each pair's first plant, with the number of load blocks of the month after the study. |
| `MAPFCF DURPAT` | For each `SISGNL` record, the hours of each load block of the month after the study, from `cortesh.dat`: the hours `mapcut` register 9 carries. |
| `FCFFIX USIT GTERF` | For each GNL plant, the generation in MW the first study stage decides for the delivery whose coefficient the cuts carry: the probability-weighted mean over the simulation scenarios, written on every load block. |
| `BENFUT` | For each study stage and submarket, the bus's spot price averaged over the load blocks by their hours and over the scenarios by their probability, in R$/MWh. |

Submarkets are numbered by the deck's `SB` codes, as in `mapcut`: each case
bus takes the code of the deck subsystem of the same name, and the `IV`
transhipment bus is left out (premise P18). Values are written with 2
decimals, `-0.00` as `0.00`, and a value too wide for its column refuses the
export (premise P22). The file follows the layout of the `infofcf.dat` written
by DECODESS, the program that hands DECOMP's results to DESSEM: fixed columns,
CRLF line ends and the same comment lines, except the `BENFUT` column header,
which reads `CMO medio Novomodelo` where DECODESS writes `CMO medio Decomp`. It
holds no other record the DESSEM manual describes.

Each `GTERF` value comes from the simulation's
`output/simulation/anticipated_lanes`, which holds, per scenario, what each GNL
plant decides in a stage for a delivery after the study. The export reads the
first stage's decision for the delivery that the cuts price (premise P14),
so the cut's GNL coefficient and the generation DESSEM multiplies it by belong
to the same delivery. novomodelo decides one value per delivery, so the
record repeats it on every load block. A plant the policy holds no such
delivery for, which the `dessem-fcf-gnl-delivery-missing` warning lists, gets
0.00 on every load block, as its coefficient is 0.0.

Where a GNL plant's decision differs between scenarios at 2 decimals, the file
carries the mean, and the `dessem-fcf-gnl-generation-varies` warning lists the
plant and its delivery with the mean, minimum and maximum.

The file is written only from a complete simulation: `metadata.json`, when
present, reports the run complete with no failed scenario,
`scenario_summary.parquet` exists, and every scenario has a finite spot price
for every stage, load block and bus, a generation for every GNL plant and load
block of the first study stage, and a first-stage decision for every GNL
plant's priced delivery. When the simulation output is absent, unreadable or
incomplete, or a GNL plant's mean generation or decision would be written
below zero, the export writes `mapcut` and `cortdeco` without `infofcf.dat`,
exits 0, and the `dessem-fcf-infofcf-unwritten` warning says why. Run the
case's simulation in novomodelo and export again to get the file. The same
condition governs [`ptoper.dat`](#the-ptoperdat-file): the export writes both
files or neither, and the warning's title names both.

The file name carries no revision suffix. The export deletes an earlier
`infofcf.dat` in the output directory before it writes `mapcut`, so an
`infofcf.dat` beside the pair always comes from the same export, and the
warning or the failure message notes the deletion. An output directory that
holds `infofcf.dat`, even with no other output, therefore needs `--force`.

## The `ptoper.dat` file

DESSEM's `ptoper.dat` fixes variables at an operating point. The export uses
it for one purpose, the GNL generation inside DESSEM's horizon: one
`PTOPER USIT GERA` record per GNL plant, which DESSEM reads as the plant's
generation, in MW, from the first hour of its study to the end of it. Beyond
the horizon the GNL generation is `infofcf.dat`'s `FCFFIX USIT GTERF` record.

The export takes every value from the case's simulation output, as for
`infofcf.dat`, and none from the DECOMP deck. Each plant's value is its
generation in the first study stage: the mean over the simulation scenarios by
their probability, then over the stage's load blocks by their hours, written
with at most 2 decimals and trailing zeros dropped (`500.`, `56.43`). The
records follow the ascending order of the deck's GNL plant codes, and each
carries its plant's code (premise P23).

Each record starts on the day of the month of the first study stage's start
date, at hour 0, and runs to the end of the study. The export assumes DESSEM's
study starts on that date. It reads no DESSEM deck, so it cannot detect a
DESSEM study that starts on another day.

A GNL plant that generates differently in the load blocks of the first stage
gets the hours-weighted mean, the one value its record holds. The
`dessem-fcf-ptoper-generation-varies` warning lists those plants with the
mean, minimum and maximum.

`ptoper.dat` is written only when `infofcf.dat` is, from the same complete
simulation; a case with no GNL plant gets no `ptoper.dat`. When the simulation
output is absent,
unreadable or incomplete, or a GNL plant's first-stage mean would be written
below zero, the export writes the pair alone and the
`dessem-fcf-infofcf-unwritten` warning says why.

The file name carries no revision suffix. As for `infofcf.dat`, the export
deletes an earlier `ptoper.dat` in the output directory before it writes
`mapcut` and notes the deletion, and an output directory that holds
`ptoper.dat`, even with no other output, needs `--force`. For a case with no
GNL plant, which gets no `ptoper.dat`, the note is the
`dessem-fcf-ptoper-removed` finding.

## Options

| Option | Description |
|--------|-------------|
| `--output, -o` | Output directory. Default: `CASE_DIR/dessem_fcf/`. |
| `--force` | Overwrite existing outputs. |
| `--audit-csv` | Write the audit CSVs (`eco/` and `content/`). |
| `--include-terminal` | Also write the terminal pool's audit CSV (with `--audit-csv`). |
| `--json` | Print one machine-readable JSON verdict to stdout. |
| `-v`, `-vv` | Increase console log verbosity (INFO, DEBUG). |

`docs/cli.md` lists every option with its help text.

## Outputs

| Artifact | Description |
|----------|-------------|
| `mapcut.<rev>` | DECOMP cut-header binary: iteration and cut counts, hydro plant codes in Novomodelo's plant order, each plant's downstream plant (as its 1-based position in that list, as DECOMP writes it), the node tree, discount factors, the per-node cut-chain heads, and, per travel-time plant, the share of each stage's release that arrives in each later stage. Per GNL plant it also holds the submarket, the lag in months and the load-block hours of the month after the study, from `cortesh.dat`. Each stage's register 10 holds the discount factor, the cost of the GNL generation committed before the study and the cost of the GNL generation the stage signals past it, in 10³ R$. |
| `cortdeco.<rev>` | DECOMP cut binary: one record per cut with its right-hand side in useful volume (premise P17), storage coefficients, coefficients of the water released and still in transit, and GNL coefficients. |
| `infofcf.dat` | Text file in DESSEM's fixed-column format, written when the case holds a complete simulation output: the `MAPFCF` travel-time, GNL submarket and load-block hours records, each GNL plant's generation decided in the first study stage for its priced delivery (`FCFFIX USIT GTERF`), and each submarket's mean spot price per stage (`BENFUT`). Its name carries no revision suffix. |
| `ptoper.dat` | Text file in DESSEM's fixed-column format, written with `infofcf.dat` when the case has GNL plants: one `PTOPER USIT GERA` record per GNL plant, fixing its first-stage generation in MW from the first study day to the end of the study. Its name carries no revision suffix. |
| `eco/*.csv` | With `--audit-csv`: one CSV per pool with every cut as read from the checkpoint, already converted to R$, its intercept still in total volume. |
| `content/*.csv` | With `--audit-csv`: the values actually written to `mapcut` and `cortdeco`, read back from the binaries, so each `cortdeco` right-hand side is in useful volume. `mapcut` register 9's GNL hours take one row per GNL plant and load block. |
| `export_manifest.json` | Provenance: tool and library versions, the case and deck paths, settings, the full text of every premise applied, output paths (those of `infofcf.dat` and `ptoper.dat` only when written), and status. |

A successful export writes `export_manifest.json` with `"status": "ok"`. A
failed one writes it with `"status": "failed"` and a `"failed_step"` field,
and the command prints the reason (or, under `--json`, carries it in the
verdict's `diagnostics`).

After writing both binaries the export reads them back and checks that they
parse and agree. If that check fails, both files are renamed with a
`.rejected` suffix so a later DESSEM run cannot pick them up.

`infofcf.dat` is written after the pair passes that check. The export writes it
under a temporary name, reads it back and compares it with the records it was
built from, and only then gives it its name. If that check fails, the pair is
kept, the file is kept as `infofcf.dat.rejected`, and the export exits 1 with
`"failed_step"` `write infofcf.dat`. `ptoper.dat` is written and checked the
same way after `infofcf.dat`, and a failed check keeps the file as
`ptoper.dat.rejected` and exits 1 with `"failed_step"` `write ptoper.dat`.

## Premises

The conversion follows a fixed set of numbered premises. Their full text is
the `PREMISES` tuple in `novomodelo_bridge.dessem.exporters.fcf.core.premises`,
and every export copies it into `export_manifest.json`. In brief:

| Premise | Effect |
|---------|--------|
| P1 | `mapcut` physical records (0-based indices 4–17) are written as zeros, which every export reports in its `dessem-fcf-mapcut-fields-zero` warning. |
| P2 | Intercepts and the storage and in-transit water coefficients are divided by 1000 (R$ to 10³ R$); GNL coefficients stay in R$/MWh. |
| P3 | Travel-time plants follow the deck's `VI` records; each release's in-transit water is valued from the transit buckets it arrives in. A bucket with no arrival window (water that would arrive after the study ends) takes no weight; a coefficient found on one is dropped with a warning. |
| P4 | GNL coefficients change sign (Novomodelo negative, DECOMP positive). |
| P5 | A delivery's GNL value is written unchanged on every load block, never split by block hours. |
| P6 | Submarket is the `SB` subsystem code of the deck bus paired with the case bus by name; the `IV` transhipment bus is excluded. |
| P7 | Only trunk pools are converted; the terminal pool is excluded. |
| P8 | Inflow-lag coefficients are dropped; a policy that has any gets a `dessem-fcf-inflow-lag-coefficients-dropped` warning counting them per pool. |
| P9 | Discount factors are `(1+r)^(-days/365.25)` from the stage dates. |
| P10 | Every populated cut past the warm-start slots is written; `is_active` is recorded, not used as a filter. |
| P11 | `mapcut` register 10 holds the committed GNL cost from the case's commitment windows, load-block hours and plant costs, in 10³ R$ and not discounted, and the signalled GNL cost of P25; its other three cost parcels are written as zeros. |
| P12 | `mapcut` register 9's trailing GNL hours block holds the load-block hours of the month after the study: DECOMP's mean month of 730.5 h split by the deck's `cortesh.dat` duration shares for that month. |
| P13 | `cortdeco` holds one extra record duplicating the last cut. |
| P14 | The first cut-building node's cuts carry each GNL plant's coefficient for the delivery the plant commits in the case's first stage, divided by the hours of that delivery's own slot; the other GNL coefficients are dropped and counted in the `dessem-fcf-gnl-coefficients-exported` note. |
| P15 | GNL lag months are read from the deck's `NL` records; a GNL plant with no `NL` record is refused. |
| P16 | A hydro that never enters the case's horizon is left out of `mapcut` and `cortdeco`, and each cut's intercept takes its storage coefficient times its initial storage. The export is refused unless these hydros are exactly the deck's `NW` plants, and when another plant drains into one, a cut prices a transit bucket of one, or `boundary_conditions.json` (or the deprecated `initial_conditions.json`) gives one no storage. |
| P17 | Each cut's right-hand side is written in useful volume: its intercept takes, for every plant written to the pair, the plant's storage coefficient times its minimum storage, run-of-river plants included. A reservoir's minimum is the one in force at the end of the stage the cut's pool belongs to, from the deck's `hidr.dat` and `AC VOLMIN` records; a run-of-river plant's is its `reservoir.min_storage_hm3` in `system/hydros.json`, or, when `constraints/hydro_bounds.parquet` holds its storage at one value on each stage of the study, a value that may change between stages, while `system/hydros.json` declares a wider range, the value of the stage the cut's pool belongs to. The coefficients are unchanged, and the hydros P16 leaves out take no such term. The export is refused when the deck holds another number of stages than the case. |
| P18 | `infofcf.dat` numbers submarkets as `mapcut` does (P6): each case bus takes the `SB` code of the deck subsystem of the same name, and the `IV` bus is left out. |
| P19 | `MAPFCF TVIAG` lists `mapcut`'s travel-time plants in `VI` order; `MAPFCF SISGNL` holds one record per submarket and `NL` lag of the GNL plants, with the load-block count of the month after the study; `MAPFCF DURPAT` repeats, per `SISGNL`, the hours of that month's load blocks, those of `mapcut` register 9 (P12). |
| P20 | Each `FCFFIX USIT GTERF` value is the GNL plant's generation in MW that the first study stage decides for the delivery whose coefficient the cuts carry (P14), read from `output/simulation/anticipated_lanes`: the probability-weighted mean over the scenarios, written on every load block. A plant the policy holds no such delivery for gets 0.00. The `dessem-fcf-gnl-generation-varies` warning lists the plants whose minimum and maximum differ at 2 decimals. |
| P21 | Each `BENFUT` value is the bus's simulated spot price averaged over the load blocks by their hours and over the scenarios by their probability, for every study stage. |
| P22 | `infofcf.dat` values are rounded to 2 decimals and `-0.00` is written `0.00`; a value too wide for its column refuses the export. When the simulation output is absent, unreadable or incomplete, or a GNL mean rounds below zero, the pair is written without `infofcf.dat` and the `dessem-fcf-infofcf-unwritten` warning says so; an earlier `infofcf.dat` is deleted before `mapcut` is written. |
| P23 | `ptoper.dat` fixes each GNL plant's generation over the DESSEM horizon with one `PTOPER USIT GERA` record per GNL plant, in ascending deck code order, from the day of the first study stage's start date at hour 0 to the end of the study. The export assumes the DESSEM study starts on that date and never reads a DESSEM deck. A case with no GNL plant gets no `ptoper.dat`. |
| P24 | Each `PTOPER` value is the GNL plant's simulated generation in MW in the first study stage: the probability-weighted mean over the scenarios, then the mean over the stage's load blocks weighted by their hours, written with at most 2 decimals, trailing zeros dropped and `-0.00` as `0`. A value too wide for its column refuses the export, and a mean that writes as negative leaves `infofcf.dat` and `ptoper.dat` unwritten with a warning. `ptoper.dat` is written with `infofcf.dat` or not at all, and an earlier `ptoper.dat` is deleted before `mapcut` is written. |
| P25 | `mapcut` register 10's signalled GNL generation holds, in 10³ R$, the cost of each GNL plant's `GTERF` generation (P20) taken for a whole month. The first stage prices the month after the study (P12) for the share of its deliveries the study decides, discounted to the month's first day; the last stage, when it is not the first, prices the month after that one whole, at its own discount factor (P9), and the export is refused when `cortesh.dat` gives no shares for that month. The other stages hold 0.0, and every stage does when `infofcf.dat` is not written. |

## Exit codes

| Code | Meaning |
|------|---------|
| 0 | Export succeeded, including an export that wrote `mapcut` and `cortdeco` without `infofcf.dat` and `ptoper.dat` and gave the `dessem-fcf-infofcf-unwritten` warning. |
| 1 | Export failed: deck or case not found, a deck with GNL plants that holds no `cortesh.dat`, a deck file that cannot be read, the deck is not the one the case was converted from, outputs (`infofcf.dat` and `ptoper.dat` included) exist without `--force`, an output directory that cannot be written, an unreadable checkpoint or one with no trained cuts, a premise refused the case, a case with a complete simulation whose buses do not match the deck's `SB` records, a value too wide for its `infofcf.dat` or `ptoper.dat` column, or the read-back check of the pair, of `infofcf.dat` or of `ptoper.dat` failed. |
| 2 | Invalid command line, such as a missing `DECOMP_DIR`. |

## Known limitations

1. **GNL coefficients for one delivery only (P14).** Only the first
   cut-building node's cuts carry GNL coefficients, and only for the
   delivery the plant commits in the case's first stage. The policy's other
   GNL coefficients are not folded into the cut intercept, so the cuts price
   those commitments as zero. The export notes give their count, and the log,
   which `-v` shows and `--log-file` records, their count per pool.
2. **One GNL value per delivery (P5, P20).** Novomodelo prices and decides
   one value per GNL delivery, so `cortdeco` holds the same coefficient and
   `infofcf.dat`'s `GTERF` the same generation on every load block, where
   DECOMP prices and commits each load block separately.
3. **`mapcut` register 10's other cost parcels are zeros (P11).** The
   thermal minimum-generation cost and the import and export contract
   minimum costs are DECOMP quantities that a Novomodelo policy does not
   hold. Every export lists them, with the
   physical records of P1, in its `dessem-fcf-mapcut-fields-zero` warning.
4. **The committed GNL cost is priced from the case's values (P11).** The
   export prices every committed stage at the plant's `cost_per_mwh` in
   `system/thermals.json` and does not read the stage-level costs in
   `constraints/thermal_bounds.parquet`. For a deck whose GNL plant's `TG`
   unit cost varies across the committed stages, the value therefore
   differs from DECOMP's. The [DECOMP data map](decomp-data-map.md) shows
   where the case's thermal costs come from. The export also prices the
   committed MW the case holds: when a deck's `GL` record commits a GNL
   plant outside the range between the inflexibility and the availability
   of its `TG` record, `convert decomp` clamps the committed MW into that
   range with an `anticipated-commitment-clamped` warning, and the value
   then differs from DECOMP's on those stages. How DESSEM uses this field is
   not documented, so matching DECOMP's value does not show an effect on
   dispatch.
5. **How DESSEM combines the GNL hours with the coefficients is not
   documented (P12, P14, P19).** The coefficient is divided by the hours of
   its own delivery's slot, where `mapcut` register 9 and `infofcf.dat`'s
   `DURPAT` carry the load-block hours of the month after the study.
6. **Terminal pool excluded (P7).** DESSEM supplies its own terminal value.
7. **Run-of-river plants measure useful volume from their locked storage
   (P17).** A run-of-river plant's useful volume is measured from its
   `reservoir.min_storage_hm3` in `system/hydros.json`, or, when
   `constraints/hydro_bounds.parquet` holds its storage at one value on each
   stage of the study, a value that may change between stages, while
   `system/hydros.json` declares a wider range, from the value of the stage
   the cut's pool belongs to.
   How DESSEM reads the minimum volume of such a plant is not documented.
   Where it is another value, the right-hand side differs from the one DESSEM
   expects by the plant's storage coefficient times the difference.
8. **No mean marginal cost record in `mapcut` (P21).** A `mapcut` written by
   DECOMP holds one more record, the mean marginal cost per stage and
   submarket. The export does not write it; `infofcf.dat`'s `BENFUT` records
   carry that quantity, from the simulation's spot prices. The DESSEM manual
   says DESSEM uses `BENFUT` only with its `TRATA_TERM_TON` option, where
   `BENFUT` prevails over the value in `mapcut`.
9. **One `SISGNL` record per submarket and lag is not confirmed (P19).** GNL
   plants that share a submarket and an `NL` lag share one `SISGNL` record and
   its `DURPAT` records. The DECODESS file whose layout the export follows has
   no two GNL plants in one submarket and lag, so whether DECODESS writes one
   record for them, or one per plant, is not confirmed.
10. **`ptoper.dat` carries one value per GNL plant (P24).** The case holds a
    GNL plant to its commitment for the stage, not to each load block's `GL`
    value in the DECOMP deck, so the simulated generation can differ between
    the first stage's load blocks. The file holds their hours-weighted mean,
    which `dessem-fcf-ptoper-generation-varies` reports.
11. **The DESSEM start day is assumed (P23).** `ptoper.dat` starts on the
    first study stage's start date; the export reads no DESSEM deck and
    cannot check that DESSEM's study starts there.
12. **The signalled GNL cost takes one decision for a month (P25).** DECOMP
    prices the generation each stage signals from its own decisions; the
    export takes the first stage's `GTERF` decision for the whole month,
    and the last stage reuses it for the month after. Its hours, the share
    of decided deliveries and the discounting reproduce the `mapcut`
    of one June DECOMP deck, which [real-deck checks](real-deck-checks.md)
    records; how DESSEM uses this field is not documented.

## See also

- [DECOMP track](decomp.md): converting DECOMP decks to Novomodelo.
- [CLI reference](cli.md): every command and option.
