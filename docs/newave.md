# The NEWAVE track

`convert newave`, `check newave`, and `compare newave` work on a NEWAVE case
directory. This page describes what the converter reads, what it changes on
the way to a Novomodelo case, and how to read a comparison. Flags and their help
text are in the [CLI reference](cli.md).

## Inputs

A case is discovered the way NEWAVE itself does it: `caso.dat` names the file
index (`arquivos.dat` by default) and the index names every other data file.
File-name lookups are case-insensitive. The two binary registries the index
does not list, `hidr.dat` and `vazoes.dat`, are found by scanning the
directory.

The CSV inputs of the LIBS family are found through their own index,
`indices.csv` in the case directory. Each line of it names a record key and the
file that holds it, and the converter reads each LIBS record from the file
listed for its key: `HIDRELETRICA-CADASTRO-RESERVATORIO-CURVAJUSANTE` (the
tailrace curves), `HIDRELETRICA-CADASTRO-RESERVATORIO` (the per-period
reference volumes), `HIDRELETRICA-FPHA-METODO-REDUCAO-CORTES` (the FPHA plane
reduction method) and `RESTRICAO-ELETRICA-ESPECIAL` (the electrical
constraints). Lines starting with `&` are comments. Without `indices.csv`, or
with a key left out or commented out, that record is not part of the case: no
tailrace curves, no electrical constraints from the CSV, and no plane
reduction, which Novomodelo then leaves off. A key listed without a file name,
or whose file is not in the directory, makes the case fail to convert. A file
with a usual LIBS name, such as `polinjus.csv`, that the index does not list is
ignored, and `check newave` and `convert newave` report it in a
`libs-unindexed-file` note (`-v` prints it in full). `indices.csv`,
the plane-reduction file and the electrical-constraint file are each read as
UTF-8 when they are valid UTF-8 and as Latin-1 otherwise.

The electrical-constraint file is read record by record, and a record name is
recognized only in upper case, as the manual writes it. `check newave` and
`convert newave` warn about every line that is not a record it reads
(`libs-unread-lines`). A blank limit is unbounded, as the manual states. A limit
written as an expression, such as a conditional `se(...)` limit, is not
converted yet, and makes the case fail to convert; so does a limit that is
neither a number nor an expression.

`check newave` converts the electric constraints of a file that holds records
as `convert newave` does, writing nothing. A constraint that makes the case
fail to convert fails the check with the same error, and the check raises the
warnings and notes the conversion raises on the constraints.

Many inputs are optional (`modif.dat`, `cvar.dat`, `curva.dat`, `agrint.dat`,
and others). `check newave` prints one line per optional input that is absent
and states that the conversion proceeds without it. A required input that is
missing or unreadable makes `check` exit 2, and `convert` fails before writing
anything. Run `check newave` first when a case comes from an unfamiliar
source.

Several optional inputs are also gated by a switch line in `dger.dat`, such
as `CONSIDERA GHMIN` for `ghmin.dat`, `AGRUPAMENTO LIVRE` for `agrint.dat`,
`CONS. CARGA ADICIONAL` for `c_adic.dat`, the two `RESTRICOES ELETRICAS`
lines for `re.dat` and `restricao-eletrica.csv`, `DESCONSIDERA VAZMIN` for
minimum outflow, `REST. TURBINAMENTO` for the dated turbining records of
`modif.dat`, `REST. DEFL. MAXIMA` for its `VAZMAXT` records, and
`CANAL DE DESVIO` for its `CDESVIO` records. A file that is present but
switched off is ignored, as NEWAVE ignores it, and both `check newave` and
`convert newave` say so with an informational diagnostic. A switch line absent
from `dger.dat` counts as on, except `REST. DEFL. MAXIMA` and
`REST.HID. VAZAO(RHQ)`: a missing value reads as 0, as NEWAVE reads it, so the
`VAZMAXT` records and the `restricao-vazao.csv` flow constraints are off.

`convert newave` converts the dated `VAZMAXT` records of `modif.dat` into the
per-stage maximum outflow of `constraints/hydro_bounds.parquet`, only when
`REST. DEFL. MAXIMA` in `dger.dat` is 1. Each value holds from its month until
the plant's next `VAZMAXT` record, and a value of 99999.0 means no limit, so
the plant has no maximum outflow from that month. A cap below the stage's
minimum outflow is raised to that minimum, with the
`hydro-bounds-raised-to-declared-minimum` warning. With the switch off, the
records are ignored and the informational diagnostic names the plants whose
records it turns off.

`modif.dat` is read one `USINA` block per plant, as the NEWAVE manual allows.
The records of a later block for the same plant, and any record before the
first `USINA` record, are ignored, and `convert newave` lists them in a
`modif-records-ignored` warning; merge each plant's records into one block to
keep them.

A plant's `modif.dat` block applies only when its `confhd.dat` MODIF flag is 1,
as in NEWAVE. With MODIF 0, `convert newave` skips the whole block, the plant
keeps its `hidr.dat` data, and the `modif-block-skipped-unmodified-plant`
warning names the plant and the records left out. A plant with MODIF 1 and no
block gets the informational `modif-flag-without-block` note. To make a block
apply, set the plant's MODIF to 1 in `confhd.dat` and reconvert.

NEWAVE's text files are read by fixed columns, so a tab where the layout
expects spaces shifts every field after it on its line, and a data line can
read with wrong or missing values. `check newave` and `convert newave` warn
about every text file `arquivos.dat` names that contains a tab, and name its
lines; replace each tab with the spaces that restore the columns.

The field-by-field map from deck files to the converted case, including what
the converter does not convert yet, is the [NEWAVE data map](newave-data-map.md)
(in Portuguese).

## What the converter changes

Novomodelo's input format differs from NEWAVE's in ways the converter has to
resolve. Every step is deterministic: converting the same case twice produces
the same output.

- **Entity ids.** A hydro, a thermal and a bus each take their NEWAVE code as
  id in every output file: `codigo_usina` of `confhd.dat` for a hydro,
  `codigo_usina` of `conft.dat` for a thermal, and the subsystem code of
  `sistema.dat` (or of `ree.dat`) for a bus. A pumping station takes its
  `codigo_estacao` of `estacao-bombeamento.csv`. Each file lists them in
  ascending id order. A deck with an active hydro plant coded 1000 or above
  is refused, since a converted case keeps those ids for auxiliary coupling
  plants. A deck that declares one code on two rows of `confhd.dat`,
  `conft.dat`, the deficit cost block of `sistema.dat` or
  `estacao-bombeamento.csv` is refused with `source-field-parse`, which
  names the file and the repeated codes; `check newave` reports the same
  refusal. `compare newave` reads the same codes from the source case, so
  results trace back to them.
- **Which plants exist.** A hydro becomes a Novomodelo entity when `confhd.dat`
  marks it in service — either already operating (`EX`) or operating with an
  expansion still to come (`EE`). Plants that do not yet exist are left out,
  except a future plant whose `exph.dat` schedule has it filling its dead
  volume during the horizon. A future plant whose `exph.dat` dead volume is
  already full starts at its minimum storage, fills nothing and operates
  from its `exph.dat` entry, as DECOMP does for a filling whose initial volume
  reaches the dead volume; `convert newave` lists the plant in a note.
  A filling that ends after the case's last stage fills at its `exph.dat` rate,
  and the case ends with the plant partly filled.
  NEWAVE's fictitious accounting plants are also removed. They are identified structurally, as a zero-productivity plant
  sharing its inflow gauge with a generating plant, rather than by the `FICT.`
  name prefix, so a cascade reduced to a subset of plants still classifies
  correctly. The rule covers future plants that fill their dead volume too, so
  the fictitious twin of such a plant stays out of the case. When `exph.dat`
  gives the twin a filling but the real plant only machines, both stay out, the
  inflow of their gauge goes to the next plant downstream, and a warning lists
  the pair. Cascade links that ran through a removed plant are rewired to the
  next real plant downstream, preserving the water-balance topology.
- **Plants under expansion.** An `EE` plant operates from the first stage at
  the machine configuration `modif.dat` declares for the study start, and
  reaches the `hidr.dat` configuration as the machines listed in `exph.dat`
  enter service. The capacity before each entry is written as a per-stage
  bound, and the plant declares the configuration it ends with. On those
  stages, as on a filling plant's stages before all its machines are in, a
  `modif.dat` turbined-flow limit or a `ghmin.dat` minimum is held to the
  machines in service, with a warning when a minimum is lowered. When the deck
  declares no study-start configuration, the converter takes the registry minus
  the machines still to enter rather than crediting them twice.
- **Horizon.** The case's horizon starts at the start month and year of
  `dger.dat` and has N study months followed by Q post-study months: N + Q
  monthly stages, and every per-stage table is sized to it. N is the deck's
  study months unless `--study-months` gives fewer; Q is 12 ×
  `num_anos_pos_estudo` unless `--post-study-months` gives another count,
  a whole number of years or not. Each option's range is in the
  [CLI reference](cli.md). Data NEWAVE provides only for the study years
  (loads, block factors, some bounds) is extended into the post-study months
  by repeating the last study year's seasonal values.
  - The thermal minimum and maximum generation follow `dger.dat` SAZ. GTMIN E
    GTMAX. At 1, each post-study month repeats the same month of the last 12
    study months. At 0, or with no such line (a missing value reads as 0, as
    NEWAVE reads it), the post-study months hold the last study month's
    values. The thermal cost holds the last study month's value either way. A
    plant that enters only in the post-study takes the 12 months that end at
    the last month the case shares with the deck's horizon.
  - A shortened study (`--study-months` below the deck's study months): the
    post-study starts after month N; each post-study month takes its values
    from the same month of the last 12 study months, or holds those of month
    N; the deck's POS records are ignored.
  - The months cut, by either option: an entity the deck dates in them stays
    in the case with the same id and never operates. `convert newave` lists
    those entries in a table and counts the dated changes to operating
    entries it leaves out. A plant whose filling starts at or after the cutoff
    starts at its `exph.dat` dead-volume percentage of its minimum storage
    (empty when the percentage is zero), its minimum storage is lowered to that
    start, and a note lists the plant.
  - The months added (`--post-study-months` above the deck's): the added
    months repeat the post-study values month by month, and nothing the deck
    dates from its horizon end on enters the case.
  - No post-study (`--post-study-months 0`): stored water has no value at
    the case's end, so the case draws the reservoirs down in the last study
    months.
  - The `shist.dat` range of a historical simulation follows the case's
    horizon: a scenario covers every calendar year the case spans, so a longer
    horizon moves the latest start year earlier, and `convert newave` warns
    when that leaves no range.
  - The results: with either option the policy and the results differ from
    the NEWAVE run of the deck in every stage, most of all in the last study
    years. `check newave` takes both options and gives the verdict
    `convert newave` gives. `conversion_manifest.json` records both values
    as given.
- **Diversion channels.** A `CDESVIO` record in a plant's block of
  `modif.dat` becomes that plant's Novomodelo diversion channel, to the record's
  target plant and capped at its maximum flow; a maximum flow of 9 999 999
  m³/s or more, NEWAVE's "no limit" value, gives a channel without a limit
  and is reported. Only `CDESVIO` declares a channel; the `desvio` code of
  `hidr.dat` alone does not. A record with no maximum flow (or one that is not
  a number), or whose target plant is not in the case, converts to no channel
  and is reported, and so the plant releases only to its downstream plant. The
  minimum storage for operating the channel (`volume_desvio` in `hidr.dat`) is
  not converted. A plant with a channel and a positive minimum outflow raises
  the warning `hydro-canal-plant-outflow-floor`, which describes the converted
  case and not an error in the deck. The floor binds the plant's river outflow,
  its turbined plus spilled flow, and not the flow sent down the channel, so
  the case releases at least the floor to the river whatever the plant
  diverts. The table lists each plant and the record that sets its floor:
  `hidr.dat`, `VAZMIN` or `VAZMINT` (its largest stage value). `check newave`
  reports the warning too and then exits 1.
- **Constraints.** The minimum-storage security curve (`curva.dat`), electric
  constraints (`restricao-eletrica.csv` and `re.dat`), and interchange group
  limits (`agrint.dat`) all become Novomodelo generic constraints: linear
  expressions over storage, generation, and exchange variables with per-stage
  bounds. A `restricao-eletrica.csv` formula is translated term by term into
  Novomodelo's vocabulary and entity ids, as the DECOMP electrical-constraint
  file is: `ger_usih` and `ger_usit` become the plant's generation,
  `ener_interc(x, y)` the flow from `x` to `y`, `demanda` and `val_demanda` the
  subsystem's load, `demanda_sin` and `val_demanda_sin` the sum of every
  subsystem's load, `se(c, a, b)` an `if(c, a, b)`, and `re(R)` a reference to
  constraint R's formula, which `constraints/generic_constraints.json` writes
  among its expressions. The bounds hold the limits as the file declares them:
  the load and the constants of the formula shift them in Novomodelo as they do
  in NEWAVE. NEWAVE adds the multiplier of a constraint that writes a bare
  `demanda` or `demanda_sin` to the marginal cost of the subsystems whose load
  it reads, and Novomodelo does not, so a warning lists those constraints. A
  formula that does not parse, names a function or a name NEWAVE lacks, gives a
  term other arguments than it takes (a block argument among them), reads with
  `re` a constraint without a formula, is not linear (a product of two
  generation or interchange terms, or a division by an expression that reads
  one), divides by zero, holds a value that is not finite, or reads formulas in
  a cycle makes the case fail to convert, and so does a `se` whose branches
  write different generation or interchange terms, or whose condition, which
  reads input data only, reads such a term, directly or through `re`. A
  constraint with a term the case cannot carry (`ener_comerc`, `ger_pee`,
  `ger_conjh`, `disp_usih`, `carga_ande` or a `peq_` series), or with a term on
  a subsystem `sistema.dat` does not declare, is left out with a warning naming
  the term. A term that is zero in NEWAVE too is left out of its sum with a
  note and the rest of the constraint is kept: an interchange term on a
  subsystem pair without a line, or, in an electric constraint, a term on a
  `confhd.dat` plant the case leaves out because it generates nothing
  (fictitious, `NC`, or `NE` with no row in `exph.dat`). An electric-constraint
  term on a plant `confhd.dat` or `conft.dat` does not declare, or on an `NE`
  plant with unit rows but no filling row in `exph.dat`, which the case does
  not hold yet, leaves the whole constraint out with a warning naming the term.

  The flow constraints of `restricao-vazao.csv` convert only when
  `REST.HID. VAZAO(RHQ)` in `dger.dat` is 1; at 0 the file is not converted and
  an informational diagnostic says so. Each formula is translated term by term:
  `qtur` becomes `hydro_turbined`, `qver` `hydro_spillage`, `qdef`
  `hydro_outflow`, `qdes` `hydro_diversion` and `qbom` `pumping_flow`. The
  bounds come per stage and block from `RHQ-HORIZ-PER` and
  `RHQ-LIM-FORM-PER-PAT`; a blank limit or 1.1e30 means no limit. Only the
  stages before the month in `ree.dat` from which the plants stop being
  represented individually carry the constraint, the only period in which
  NEWAVE applies it. A violation is
  priced at the RESTHQ value of `penalid.dat`, or at the VAZMIN price when
  RESTHQ is absent, times the system's mean productivity, per hour. A formula
  with a term that is not a flow, or a limit that is not a number, makes the
  conversion fail with an error naming `restricao-vazao.csv`; a constraint with
  a plant or pumping station the case lacks is left out with a warning. The
  piecewise-linear flow constraints (`RHQ-LS-LPP-VOLI`) are not converted yet,
  and a deck that holds them is refused by `convert newave` and `check newave`.
- **Risk.** The CVaR setting in `dger.dat` selects expectation, constant CVaR,
  or per-stage CVaR from `cvar.dat`. If `dger.dat` asks for CVaR and
  `cvar.dat` is absent, the converter falls back to expectation and says so.
- **Penalties.** NEWAVE's flow-domain penalties (`penalid.dat`) are converted
  to Novomodelo's cost basis with the same system-mean productivity NEWAVE applies,
  so a violation is priced the same way in both models. The micro-penalties
  (interchange, energy excess, and the individualized spillage, turbined-flow
  and diverted-flow entries) come from `micropenalidades.dat` when the case has
  it and from NEWAVE's defaults otherwise, as in NEWAVE; a blank value reads as
  0. The equivalent-reservoir spillage entries are not used, and wind
  curtailment has no cost. `convert newave` and `check newave` stop on a
  negative entry and on a 0 in INTERCAMBIO, VERTIMENTO EM PERIODOS INDIV. or
  EXCESSO DE ENERGIA, which Novomodelo does not accept; a 0 diverted-flow entry
  converts.
- **Stochastic data.** Historical inflows (`vazoes.dat`, `vazpast.dat`), load
  (`sistema.dat`, `c_adic.dat`), and block factors (`patamar.dat`) are written
  under `scenarios/`, stage-varying tables as Parquet. The conversion stops when
  `vazpast.dat` has a blank or unreadable month at a posto the converted plants
  use, and names the posto and the month.
- **Inflow model fit years.** Novomodelo fits the inflow model on the years
  `confhd.dat` gives the plants (INIC.HIST to FIM HIST). It fits every plant
  on one window, so the converter refuses a deck whose converted plants give
  different windows, or a window outside the inflow history before the study
  start. When a plant leaves either year blank, NEWAVE takes its years from
  `postos.dat`, which the converter does not read: `convert newave` warns and
  the fit uses every year of the history.
- **Inflow noise.** NEWAVE draws the noise of its synthetic inflow series
  from a three-parameter lognormal distribution, and the converted
  `config.json` selects it where Novomodelo's default is the normal
  distribution, also for a deck that trains and then simulates the historical
  series (`tipo_simulacao_final` 2): Novomodelo trains on the lognormal noise
  and simulates the inflows of the history. A deterministic deck, or a
  simulation-only run on the historical series, draws no noise and keeps the
  default. `novomodelo validate` warns about each plant whose seasonal mean
  inflow is zero or negative, which falls back to the normal noise.
- **Historical final simulation.** A deck whose final simulation runs on the
  historical series (`tipo_simulacao_final` 2) simulates each start year of
  that series once, as NEWAVE does; the number of synthetic series in
  `dger.dat` sets the scenario count of the other final simulations.
- **Incremental inflows.** NEWAVE records natural inflow per gauging station
  (posto); Novomodelo takes each plant's incremental inflow. The converter
  subtracts, for each plant, the natural inflow of the stations of the plants
  directly upstream of it. Plants that share a station each get their own
  series. A plant on posto 300, NEWAVE's artificial gauge, has no natural
  inflow: it gets a zero series, so Novomodelo treats its inflow as deterministic
  zero, and an artificial plant upstream is not subtracted. `convert newave`
  lists these plants, and warns when a gauged plant sits below an artificial
  plant that has gauged plants further upstream, since their inflow may then
  be counted twice. A negative incremental inflow is lifted to zero at no
  cost, as NEWAVE does, and the inflow lags of later stages keep the negative
  value; the [NEWAVE data map](newave-data-map.md) lists the setting.
- **Production function.** When `dger.dat` selects the hydro production
  function (FPHA), Novomodelo fits each eligible plant's planes itself. The
  converter sets the spillage range of that fit to twice the largest
  calendar-month mean natural inflow of the plant's station in `vazoes.dat`,
  over the record before the study start. DECOMP applies the same rule to its
  long-term means. A plant on posto 300 gets no range, and Novomodelo fits over
  twice its maximum turbined flow.
- **FPHA reference volume.** Each plant of an FPHA case declares, per stage,
  the volume NEWAVE reads its forebay level at: the head of its own turbined
  fit range and the downstream level of the plant above it. A daily or
  run-of-river plant reads `volume_referencia`. A monthly reservoir reads the
  `CADH-VOL-REF-PER` row of `volumes-referencia.csv` that covers the stage's
  month when `VOLUME-REFERENCIAL-TIPO-PADRAO` is 1, or `volume_referencia`
  when it has no row. Without the file, with type 0 or without the record,
  every monthly reservoir reads its initial storage. Rows that leave a stage
  uncovered or give one month twice fail the conversion, as they stop NEWAVE.
  `volref_saz.dat` and the `modif.dat` temporal records do not move this
  volume; `volref_saz.dat` sets the evaporation reference and the head of the
  equivalent productivity. A volume outside the plant's storage range widens
  its sampled geometry to cover it.
- **Turbined fit range.** Each FPHA plant's fit runs up to the flow its
  machine sets swallow at the turbine head, or the lower flow at which its
  generators together reach the plant's rated power at the generator head,
  NEWAVE's rule, with no outage derating. The turbine head runs from the
  forebay at the reference volume down to the `polinjus` tailrace at that
  flow, read at the forebay of the plant `hidr.dat` names downstream, and the
  generator head from the mean forebay over the plant's operating range.
- **Spill and the tailrace.** Where `hidr.dat` keeps a plant's spilled flow
  out of its tailrace (`influencia_vertimento_canal_fuga` 0), NEWAVE's planes
  carry no spillage term. Novomodelo's fit always raises the tailrace with the
  spilled flow, so such an FPHA plant generates less than in NEWAVE whenever
  it spills, and `convert newave` warns, naming these plants.
- **Turbine and generation limits.** Under FPHA and constant productivity
  alike, a plant generates at most its rated power scaled by its TEIF and IP
  availability, and turbines at most its engolimento: its rated flow
  corrected for the operating head, capped by the flow that reaches the
  rated power at that head, and scaled by the same availability. The
  operating head of a monthly reservoir runs from the mean forebay level
  between its minimum volume and 65% of its useful volume, that of a daily
  or run-of-river plant from the forebay at `volume_referencia`, down to the
  tailrace and less the hydraulic losses. A `CFUGA` record replaces the
  tailrace and a `CMONT` record the forebay level, stage by stage;
  `volref_saz.dat` does not enter the head. `hydro_bounds.parquet` gives the
  available power on every stage, and the turbined cap on the stages a
  `CFUGA`/`CMONT` record or a machine entry moves it, while the declared
  `max_generation_mw` stays the rated power the fit is capped at.

Anything the converter cannot carry over faithfully is reported rather than
dropped silently: `convert newave` prints one line per warning, naming the
first plants it affects, and counts the notes. `-v` prints both in full with
the plants and stages they affect, `conversion_manifest.json` and
`--diagnostics-json` save them, and `--json` includes them in the verdict.

## Pumping stations

The converter reads pumping station data from LIBS files declared in
`indices.csv`:

| Index key | Content |
|-----------|---------|
| `ESTACAO-BOMBEAMENTO` | Station definitions and temporal limits |
| `ESTACAO-BOMBEAMENTO-SUBMERCADO` | Station-to-subsystem mapping |

Both keys must be listed for pumping conversion to proceed. Files present
in the deck directory but not declared in `indices.csv` are ignored and
listed in the `libs-unindexed-file` note.

### Switch

The feature respects the `ESTACOES BOMBEAMENTO` register in `dger.dat`:

| Value | Behavior |
|-------|----------|
| `1` (or absent) | Pumping converted |
| `0` | Pumping skipped; `pumping_stations.json` has an empty list |

When the switch is off but the files are present, a diagnostic notes that
the input was skipped.

### Fictitious filter exemption

Hydro plants referenced as origin or destination by a pumping station are
excluded from the fictitious-plant filter. Without this exemption, a
zero-productivity reservoir used for pumped storage would be removed,
potentially breaking cascade topology.

### Open-ended periods

A temporal limit row with a blank `data_fim` applies from `data_inicio`
to the last stage of the study horizon.

### Validation

The converter raises `SourceFileError` when:

- A station has no entry (or multiple entries) in the submercado file
- `codigo_usina_origem` or `codigo_usina_destino` references a hydro not
  in `confhd.dat`
- A limits row references an undefined station
- `patamar` is outside the horizon's block range

### Output files

| File | When written |
|------|--------------|
| `system/pumping_stations.json` | Always (empty list when no stations) |
| `constraints/pumping_bounds.parquet` | Only when temporal limits exist |

## Comparing results

`compare newave NEWAVE_DIR NOVOMODELO_OUTPUT_DIR` needs, on the NEWAVE side, the
`MEDIAS-*.CSV` result files and `pmo.dat` directly in `NEWAVE_DIR`, and on the
Novomodelo side the `output/` directory `novomodelo run` produced. It aligns
entities through the conversion's id mapping, aggregates Novomodelo's scenarios to
NEWAVE's published level, and gives each variable's gap: the summed absolute
difference over every stage and entity, relative to the summed NEWAVE values. A
gap up to `--tolerance` (5% by default) is close, one beyond four times it is far,
and the `--json` status is `ok` only when every variable is close. The water
values and the convergence bounds stay out of that judgement; below the table the
console prints each model's final lower bound and simulated mean cost, the total
of the report's cost breakdown. It also re-evaluates the converted generic
constraints against both models' operation. A bound Novomodelo evaluates in each
solve, or one that holds only where an activation condition does, is not drawn,
and the `generic-constraint-limit-not-drawn` note lists those constraints. With
`--format html` it writes a multi-tab report. Whenever the case's horizon differs
from the deck's, the two runs' convergence bounds are totals over horizons of
different lengths. With a post-study other than 12 × `num_anos_pos_estudo`, the
case's lower bound and cost totals are biased down when Q is below it and up when
above, and at `--post-study-months 0` they leave the post-study out entirely.

nwlistop writes the `MEDIAS-*.CSV` tables from a finished NEWAVE run. When
`NEWAVE_DIR` holds none, because NEWAVE did not finish or nwlistop was not run
on its results, the command stops before parsing the deck and exits 1 with the
`source-run-incomplete` error.

`compare newave` reads the study and post-study months from the
`conversion_manifest.json` next to the case's `stages.json` and checks that
the stage count of `stages.json` is their sum. When it is, the comparison
runs on that horizon. When it is not, it warns and compares on the deck's
horizon.
`--json` and `comparison.json` record the compared horizon. When it differs
from the deck's, the console and the Overview tab state the case's study and
post-study months beside the deck's and the month the case ends, and the stage
charts mark a shortened study's end. Only the months both runs have count in
the gaps and the agreement; NEWAVE months published after the case's end are
drawn without a Novomodelo pair.

The command pairs each hydro plant, thermal plant and subsystem of the deck
with the entity of the same code (id) in the case's `system/hydros.json`,
`system/thermals.json` and `system/buses.json`. Names play no part: a plant the
two sides name differently is still one plant, shown under NEWAVE's name, and
the `entity-renamed` note lists it with both names. A name two plants share is
no obstacle either. An interchange pairs with the line of `system/lines.json`
between the same two paired subsystems, in either direction, and several lines
between the same two pair by line id.

The two sides do not need the same entities. The NEWAVE side holds what
`convert newave` converts, and the case side what its `system/` files hold,
without the coupling auxiliary plants. A hydro plant, thermal plant, subsystem
or line that only one side has is drawn alone, with the values of its own side:

- the Hydro and Thermal Plant Details tabs list a plant in an "Only in NEWAVE"
  or "Only in Novomodelo" group of the plant selector and in a table of the
  plants on one side only;
- the System tab lists the subsystems in a "Buses on one side only" table;
- the Overview tab counts them in one line, outside the verdict;
- the exported data holds rows of that side's source alone.

The `entity-one-sided` warning lists each one with its code, name and side.
They are left out of the gaps, the counts, the `--json` status and
`top_divergences.json`, so the verdict covers the pairs only. The SIN and
per-subsystem sums do count every plant of each side. A renumbered subsystem,
one whose name the two sides give to different codes, gets no panel of its own:
only the table and the warning show it.

The Constraints tab sets each generic constraint of the case against its value
in NEWAVE's results, which adds the terms on the plants and lines the deck has.
A constraint that also has a term on one only the case has is titled `partial
NEWAVE sum`: Novomodelo's line holds that term and NEWAVE's does not, so the
two are not comparable. A stage where NEWAVE has no value for a term of the
deck has no NEWAVE point.

The `plants-not-converted` note lists the deck plants that the conversion does
not carry to the case although they run in NEWAVE or share a gauge station with
a plant that does, each with its reason: fictitious plants, the plants left out
with their fictitious twins, and `NE` plants that only get units. They are not
among the one-sided entities. When a plant is left out with its twin, the
`fictitious-plant-twin-not-converted` warning still explains it.

The command does not check that the case was converted from `NEWAVE_DIR`:
against another deck it compares the codes the two share and lists the rest as
one-sided. It does refuse two cases, both with exit 2:

- `case-numbered-by-position`: the case was converted by a version of the
  bridge before 0.24.0, which numbered the plants by position and not by deck
  code. The `bridge_version` of `conversion_manifest.json` tells; without a
  readable one, a hydro plant with id 0 does. Convert the deck again, run
  novomodelo on the new case and rerun the command.
- `case-deck-mismatch`: the run output holds a hydro id that the case's
  `system/hydros.json` does not, because it was written before the case was
  converted again. `compare newave` exits 2 and `dashboard` exits 1; run
  novomodelo on the case again. Without `system/hydros.json` beside the output
  there is nothing to check against, so the comparison takes the ids the run
  wrote and lists the extra ones as one-sided.

A case whose `system/lines.json` gives one id to two lines cannot be compared
either, and ends with exit 2.

With `--json`, the document has `schema_version` 3.

The exchanges between subsystems are judged by each subsystem's net import,
the flow its lines carry in less the flow they carry out, against the nwlistop
interchange tables (`int*.out`) in `NEWAVE_DIR`. A fictitious subsystem has no
load and no net import row. Each line is also compared by its flow, except on
a loop of lines whose exchange costs split into two halves of equal cost: both
models pay the same to carry an exchange along either half, each settles on
its own split, and the flows on those lines differ where the net imports
agree. A direct line and its route through a fictitious subsystem form such a
loop, because NEWAVE halves the exchange penalty on each line that touches a
fictitious subsystem and the conversion keeps it. Those lines show as Net flow
on tied routes, outside the headline and the `--json` status, and the
`line-routes-tied` warning names the loops.

Before treating a difference as a converter defect, confirm the two runs are
comparable:

- The security curve uses fixed penalization (`TIPO DE PENALIZACAO` 0, FIXA)
  in `curva.dat`. The bridge models the curve as a per-stage slack at the
  fixed cost and does not reproduce MAXPEN (value 1); `convert newave` warns
  when the deck selects it.
- NEWAVE's final simulation has preventive rationing enabled in `dger.dat`.
  With it disabled, NEWAVE drains reservoirs to avoid deficit while Novomodelo
  follows the converted policy, and the two diverge by construction.
- Both runs use the same kind of hydro production function. When `dger.dat`
  selects FPHA, Novomodelo fits its own planes rather than reading NEWAVE's; the
  Productivity tab compares the two.
- You know whether the final simulation is deterministic or stochastic. A
  single historical series makes the inflow model irrelevant on both sides.
- No input `.dat` file is newer than the NEWAVE outputs. Otherwise the
  converted case and the published results come from different decks.
- The case's `conversion_manifest.json` is still next to its `stages.json`:
  `compare newave` reads from it the horizon the case was converted with and,
  without it, compares on the deck's horizon.

Then read the report cost-first: the cost breakdown says which component
differs, the per-stage costs say where, and the system and per-bus operation
tabs localize it. The convergence chart sets NEWAVE's upper bound at each
iteration, `ZSUP ITER` in `pmo.dat`, against Novomodelo's, and NEWAVE's `ZSUP`,
the lowest upper bound so far, against Novomodelo's running minimum. Below the
chart, a table nets each model's expected constraint-violation penalties out
of its final lower bound, so a slack priced far above any real cost on one
side does not hide how close the priced operation is. Load and non-controllable generation are converted directly
from the inputs and are rarely the cause.

In an FPHA run, the Productivity tab compares the two models' fitted planes on
NEWAVE's fit grid, read from `fpha_cortes.csv` and `fpha_eco.csv`, and the two
models at the operating points each one reached, per plant, stage, series and
block. The operating points come from the nwlistop plant tables (`ghiduh`,
`qturuh`, `qvertuh`, `gh_fphexat`, `varmuh` and `cmarg`), which nwlistop
writes only for the plants in the plant list of `nwlistop.dat`. Set that list
to `999` (every plant) and rerun nwlistop; without the tables the tab leaves
the operating points out and says so. For each plant and stage the tab splits
the gap between the two realized productivities into a part from the fitted
planes, Novomodelo's planes evaluated at NEWAVE's operating points, and a part from
where Novomodelo operates, and plots generation against turbined flow at NEWAVE's
mean operating point for both models' planes and the exact production
function.

The exact function follows NEWAVE's conventions: the forebay at the stage's
mean storage, the mean of its initial and final storage in `varmuh`, starting
from the `confhd.dat` initial storage, with a daily or run-of-river plant held
at its `volume_referencia`; the tailrace at the turbined flow, plus the spill
where `hidr.dat` says it reaches the tailrace, read between `polinjus`
families at the downstream plant's forebay; the losses of `hidr.dat`; and the
`fpha_eco.csv` generation limit. The fit-inputs table gives the largest gap
between that function and NEWAVE's printed `gh_fphexat` for each plant and
stage. A point where NEWAVE's marginal cost (`cmarg`) is zero, or where
Novomodelo's spot price or water value is, is a tie, handled as on the DECOMP
report (see [the DECOMP guide](decomp.md#comparing-results)).

The `dashboard`'s Plant Explorer shows each plant's total inflow as Novomodelo
writes it from 0.24.0 on. For an older run it derives the total from the run's
flows: the incremental inflow, with its non-negativity correction under a
truncating inflow method, the turbined and spilled flow of the plants directly
upstream, which reaches the plant in the same stage, and the diverted flow the
plant receives. A plant that is
neither filling its dead volume nor operating at a stage, such as one whose
`exph.dat` filling starts after the first stage, passes its inflow and the
releases of the plants above it to the first operating plant below. The rest
of the Plant Explorer, the Energy Balance tab's SIN and submarket sums and the
Constraints tab read as on a DECOMP case, as does the plant detail of
`compare newave` (see [the DECOMP guide](decomp.md#comparing-results)).

The history that the `dashboard`'s Stochastic Model tab compares with the run
is the deck's own: `vazoes.dat` becomes `scenarios/inflow_history.parquet` in
the converted case, and the tab reads it from there.
