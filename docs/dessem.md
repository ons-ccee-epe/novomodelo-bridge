# DESSEM FCF Export

`export dessem` converts the policy checkpoint of a solved Novomodelo case into the
DECOMP-format binary cut files (`mapcut`, `cortdeco`) that DESSEM reads as its
future cost function. This page covers the workflow, the output artifacts, the
conversion premises, and the current limitations.

## Quick start

```bash
novomodelo-bridge export dessem /path/to/medium-term-case /path/to/decomp-deck /path/to/case
```

The three arguments follow the chain of models: the medium-term case, the
DECOMP deck, and the solved short-term case converted from that deck.

The output appears in `<case>/dessem_fcf/` unless `--output` names another
directory.

## Input

`MEDIUM_TERM_DIR` is a medium-term Novomodelo case, such as one converted from
the NEWAVE deck of the same month with `convert newave`. The export reads only
its `stages.json`, so a directory holding that file alone is enough; the case
does not need to be solved. From it the export takes the load-block hours of
the month after the study, which `mapcut` register 9 carries (premise P12).
That month is the first calendar month starting on or after the day the
short-term case's last stage ends: August for a June DECOMP deck, whose
monthly stage ends on 1 August. The export takes the stage of
`MEDIUM_TERM_DIR/stages.json` that runs from that month's first day to the
next month's, and is refused, when the case has GNL plants, if there is no
such stage, if there is more than one, or if its number of load blocks
differs from the short-term case's.

`DECOMP_DIR` is the DECOMP deck the case was converted from with
`convert decomp`. The export reads from it:

- the revision named in `caso.dat`, which sets the output file suffix;
- the hydro plants `convert decomp` converts: the `UH` records with an initial
  volume and those marked `NW`;
- their `hidr.dat` codes, which label the plants in `mapcut`;
- each reservoir's minimum volume at every stage, its `hidr.dat` minimum
  with the dated `AC VOLMIN` records applied, which sets the useful volume
  of premise P17;
- each GNL plant's lag in months, from its `NL` record in `dadgnl`, which
  `mapcut` carries per GNL plant;
- the order of its `VI` records, which numbers the plants with a water travel
  time in `mapcut`.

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
hours of the month after the study from `MEDIUM_TERM_DIR`, which are not the
divisor. A plant for
which the policy holds no slot for that delivery is written as 0.0 with a
warning, and a coefficient of exactly zero is written unchanged. The export
is refused when a plant has more than one slot decided in the first stage,
when a plant has a slot delivering later than the one decided there, or when
the first cut-building node is not at the case's first stage.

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

Novomodelo stores cut values in the run's scaled cost units and records the scale
in each pool's `cost_scale_factor`. The export multiplies every intercept and
coefficient by that factor to get R$. Novomodelo builds the cuts in total
volume, and DESSEM couples them to useful volume, the storage above each
plant's minimum. The export therefore writes each cut's right-hand side in
useful volume (premise P17): it adds to the intercept, for every plant it
writes, run-of-river plants included, the plant's storage coefficient times
its minimum storage. A reservoir's minimum is the one in force at the end of
the stage the cut's pool belongs to, which the deck gives as its `hidr.dat`
minimum with the dated `AC VOLMIN` records applied. A run-of-river plant takes
its `reservoir.min_storage_hm3` in `system/hydros.json`. It then divides the
right-hand sides and the storage and in-transit water coefficients by 1000
for DECOMP's 10³ R$; the GNL coefficients are written in R$/MWh and are not
divided.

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
| `mapcut.<rev>` | DECOMP cut-header binary: iteration and cut counts, hydro plant codes in Novomodelo's plant order, each plant's downstream plant (as its 1-based position in that list, as DECOMP writes it), the node tree, discount factors, the per-node cut-chain heads, and, per travel-time plant, the share of each stage's release that arrives in each later stage. Per GNL plant it also holds the submarket, the lag in months and the load-block hours of the month after the study, from the medium-term case. Each stage's register 10 holds the discount factor and the cost of the GNL generation committed before the study, in 10³ R$. |
| `cortdeco.<rev>` | DECOMP cut binary: one record per cut with its right-hand side in useful volume (premise P17), storage coefficients, coefficients of the water released and still in transit, and GNL coefficients. |
| `eco/*.csv` | With `--audit-csv`: one CSV per pool with every cut as read from the checkpoint, already converted to R$, its intercept still in total volume. |
| `content/*.csv` | With `--audit-csv`: the values actually written to `mapcut` and `cortdeco`, read back from the binaries, so each `cortdeco` right-hand side is in useful volume. `mapcut` register 9's GNL hours take one row per GNL plant and load block. |
| `export_manifest.json` | Provenance: tool and library versions, the medium-term case, case and deck paths, settings, the full text of every premise applied, output paths, and status. |

A successful export writes `export_manifest.json` with `"status": "ok"`. A
failed one writes it with `"status": "failed"` and a `"failed_step"` field,
and the command prints the reason (or, under `--json`, carries it in the
verdict's `diagnostics`).

After writing both binaries the export reads them back and checks that they
parse and agree. If that check fails, both files are renamed with a
`.rejected` suffix so a later DESSEM run cannot pick them up.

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
| P11 | `mapcut` register 10 holds the committed GNL cost from the case's commitment windows, load-block hours and plant costs, in 10³ R$ and not discounted; its other four cost parcels are written as zeros. |
| P12 | `mapcut` register 9's trailing GNL hours block holds the load-block hours of the month after the study, from the medium-term case's `stages.json`. |
| P13 | `cortdeco` holds one extra record duplicating the last cut. |
| P14 | The first cut-building node's cuts carry each GNL plant's coefficient for the delivery the plant commits in the case's first stage, divided by the hours of that delivery's own slot; the other GNL coefficients are dropped and counted in the `dessem-fcf-gnl-coefficients-exported` note. |
| P15 | GNL lag months are read from the deck's `NL` records; a GNL plant with no `NL` record is refused. |
| P16 | A hydro that never enters the case's horizon is left out of `mapcut` and `cortdeco`, and each cut's intercept takes its storage coefficient times its initial storage. The export is refused unless these hydros are exactly the deck's `NW` plants, and when another plant drains into one, a cut prices a transit bucket of one, or `boundary_conditions.json` (or the deprecated `initial_conditions.json`) gives one no storage. |
| P17 | Each cut's right-hand side is written in useful volume: its intercept takes, for every plant written to the pair, the plant's storage coefficient times its minimum storage, run-of-river plants included. A reservoir's minimum is the one in force at the end of the stage the cut's pool belongs to, from the deck's `hidr.dat` and dated `AC VOLMIN` records; a run-of-river plant's is its `reservoir.min_storage_hm3` in `system/hydros.json`. The coefficients are unchanged, and the hydros P16 leaves out take no such term. The export is refused when the deck holds another number of stages than the case. |

## Exit codes

| Code | Meaning |
|------|---------|
| 0 | Export succeeded. |
| 1 | Export failed: deck or case not found, a deck file that cannot be read, the deck is not the one the case was converted from, outputs exist without `--force`, an output directory that cannot be written, an unreadable checkpoint or one with no trained cuts, a premise refused the case, or the read-back check failed. |
| 2 | Invalid command line, such as a missing `DECOMP_DIR`. |

## Known limitations

1. **GNL coefficients for one delivery only (P14).** Only the first
   cut-building node's cuts carry GNL coefficients, and only for the
   delivery the plant commits in the case's first stage. The policy's other
   GNL coefficients are not folded into the cut intercept, so the cuts price
   those commitments as zero. The export notes give their count, and the log,
   which `-v` shows and `--log-file` records, their count per pool.
2. **One GNL value per delivery (P5).** Novomodelo prices one value per GNL
   delivery, so the file holds the same value on every load block, where
   DECOMP prices each load block separately.
3. **`mapcut` register 10's other cost parcels are zeros (P11).** The
   thermal minimum-generation cost, the import and export contract minimum
   costs and the signalled GNL generation are DECOMP quantities that a
   Novomodelo policy does not hold. Every export lists them, with the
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
5. **The GNL hours are the calendar month's (P12).** `mapcut` register 9
   carries the load-block hours of the month after the study as the
   medium-term case gives them, which sum to that month's calendar hours,
   where a `mapcut` written by DECOMP splits an average month of 730.5 h in
   the same load-block shares. The coefficient is divided by the hours of its
   own delivery's slot. How DESSEM combines these hours with the GNL
   coefficients is not documented.
6. **Terminal pool excluded (P7).** DESSEM supplies its own terminal value.
7. **Run-of-river plants keep one minimum volume (P17).** A run-of-river
   plant's useful volume is measured from its `reservoir.min_storage_hm3` in
   `system/hydros.json` at every stage. How DESSEM reads the minimum volume of
   such a plant is not documented. Where it is another value, the
   right-hand side differs from the one DESSEM expects by the plant's
   storage coefficient times the difference.

## See also

- [DECOMP track](decomp.md): converting DECOMP decks to Novomodelo.
- [CLI reference](cli.md): every command and option.
