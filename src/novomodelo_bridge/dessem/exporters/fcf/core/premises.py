"""Conversion premises for Novomodelo → DECOMP mapcut/cortdeco export.

PREMISES is the single source of truth for the v1 premises. Documentation
quotes it rather than restating it, so code and prose cannot drift apart.

A premise that another premise has taken off the code path is marked DORMANT
in its own text rather than deleted. A manifest that asserts a rule with no
effect on the output pair is an auditability defect, and so is one that drops
a rule the code still carries: naming the dormancy is what distinguishes
the two.
"""

from __future__ import annotations

P1 = (
    "P1: mapcut record indices 4-17 emitted as zeros, reported as a warning; "
    "physical hydro data deferred"
)

P2 = (
    "P2: the intercept, pi_varm and pi_qdefp are divided by 1000 (DECOMP is in "
    "10^3 R$); verified to 1 ulp on a matched pair; not configurable. pi_gnl is "
    "not divided: it prices energy and is written in R$/MWh"
)

P3 = (
    "P3: each hydro with a travel time to its downstream plant is a mapcut "
    "travel-time plant, numbered in the order of the source deck's VI records; "
    "the export is refused when such a plant has no VI record, its travel time "
    "is not a whole number of hours, or it has no downstream plant. Reg 6 holds "
    "each stage's last release lag per plant, stage-major with plants inner, "
    "then the reg 7/8 index where each plant's stage begins. Regs 7/8 hold, per "
    "plant, stage and lag, the share of that lag's release arriving within the "
    "stage, for a release spread evenly over its stage and arriving that many "
    "hours later over an equally long span; periods before the study are as "
    "long as its first stage. cortdeco's pi_qdefp prices each plant's release "
    "over max_lag lags, lag-major with plants inner, in R$ per hm3 released: "
    "the downstream plant's HydroTransitBucket coefficients, each weighted by "
    "the share of the release that is still in transit at the stage's end and "
    "arrives within the bucket's window. The export is refused when a pool's "
    "buckets do not cover that water or belong to no travel-time plant's "
    "downstream plant. A bucket with no arrival window, which Novomodelo keeps "
    "for water that would arrive after the study ends, takes no weight; such "
    "buckets are counted in the log, and a non-zero coefficient a cut carries "
    "on one is left out of pi_qdefp with a counted warning. Regs 6-8 match the "
    "reference DECOMP's own mapcut byte for byte, and pi_qdefp its cortdeco to 0.2%"
)

P4 = (
    "P4: GNL coefficients are negated once, when the cut is serialized "
    "(Novomodelo negative, DECOMP positive), in one named, tested, documented "
    "function, negate_gnl_array"
)

P5 = (
    "P5: the converted GNL value is written unchanged on every load block of "
    "the delivery, because Novomodelo prices one value per delivery; it is "
    "never split by block hours"
)

P6 = "P6: submarket = bus id; bus 6 (IV) excluded; n_submercados = 5"

P7 = (
    "P7: only trunk pools converted; terminal pool (last pool_id, the "
    "warm-start fan) excluded"
)

P8 = (
    "P8: inflow-lag coefficients dropped with a counted audit report, "
    "never a silent truncation"
)

P9 = (
    "P9: discount rate duration-proportional (1+r)^(-cumulative_days/365.25); "
    "the day-count basis is 365.25, solved from the reference series and "
    "exact to 3.7e-13, not 365"
)

P10 = (
    "P10: every populated cut past the warm-start slots emitted; is_active "
    "recorded as an ECO column, not used as a filter"
)

P11 = (
    "P11: mapcut reg 10's geracao_termica_minima_gerada_gnl holds, per stage, the "
    "cost of the GNL generation committed before the study: for each GNL thermal, "
    "the value_mw of the boundary_conditions.json commitment window that covers the "
    "stage (the deprecated initial_conditions.json is also read), times the "
    "stage's block hours from stages.json, times the thermal's "
    "cost_per_mwh from thermals.json, summed, converted to 10^3 R$ as in P2 and "
    "not discounted. Novomodelo treats these commitments as sunk, so its cut "
    "intercepts leave this cost out. geracao_termica_minima_sinalizada_gnl holds "
    "the P25 signalled cost. parcela_custo_geracao_termica_minima, "
    "parcela_custo_contrato_importacao_minimo and "
    "parcela_custo_contrato_exportacao_minimo are written as zeros: they are "
    "DECOMP operational quantities from the deck's own data, non-zero in the "
    "reference, and are not derivable from a Novomodelo policy checkpoint. "
    "taxa_desconto holds the P9 discount factors."
)

P12 = (
    "P12: mapcut reg 9's trailing float64 block holds the load-block hours of "
    "the month after the study, patamar-major with GNL entries inner: "
    "ngnl*npat values, each patamar's hours once per GNL plant, then record "
    "padding. That month is the first calendar month starting on or after the "
    "day the case's last stage ends. Each patamar's hours are DECOMP's mean "
    "month of 730.5 h times the patamar's duration share for that month in the "
    "deck's cortesh.dat, the header of the NEWAVE cuts the dadger FC NEWV21 "
    "record names, as in the mapcut DECOMP writes. cortesh.dat is read only "
    "when the deck has GNL plants, and then the export is refused if the deck "
    "holds none, if it gives no shares for that month, or if their count "
    "differs from the case's load blocks"
)

P13 = (
    "P13: cortdeco holds numero_cortes + 1 records, and the extra one "
    "duplicates the last cut-building node's last cut. The reference deck "
    "holds the next backward-pass cut there, written but not yet exposed in "
    "the head table, which a checkpoint with a whole number of completed "
    "iterations cannot supply. Nothing points to that record, since the "
    "chains only step backwards from the heads. A duplicate is mathematically "
    "inert, because a repeated hyperplane adds nothing to an FCF, while a "
    "zero-filled record would fabricate theta >= 0."
)

P14 = (
    "P14: for each GNL plant in mapcut reg 9 order, the first cut-building "
    "node's cuts carry the coefficient the first cut-building pool prices on "
    "the delivery the plant commits in the case's first stage, divided by that "
    "delivery's own hours (the hours of its slot's interval, not the stage's or "
    "the month's), at the first position of the pi_gnl block's middle axis; "
    "every other position and every later node's cut is 0.0. That delivery is "
    "the one whose end, less the plant's lead time, falls in the first stage, "
    "a boundary going to the earlier stage, which is how novomodelo names the "
    "stage that decides a delivery; its slot is found by its delivery interval, "
    "never by its ring index, and must be the plant's latest-starting slot in "
    "the pool. The first cut-building pool's other priced deliveries, already "
    "commanded before the study, and every GNL coefficient of the later "
    "cut-building pools are dropped without being folded into the cut "
    "intercept, with a counted audit report per pool, never a silent "
    "truncation, so the exported coefficient is not the whole of the policy's "
    "GNL value. A plant with no such slot is written as 0.0 with a warning, "
    "and an exact zero is written unchanged, with no warning. The export is "
    "refused when a plant has more than one slot decided in the first stage, "
    "or when a plant has a slot delivering later than the one decided there"
)

P15 = (
    "P15: mapcut reg 9's lag_meses_gnl is each GNL plant's dispatch-anticipation "
    "lag in whole months, read from the source deck's dadgnl NL record. The "
    "case's lead_time_hours is not converted back to months: it is measured from "
    "the deck's own calendar, so no single hours-to-months rule recovers the "
    "deck's lag. The deck's GNL plants pair with the case's anticipated thermals "
    "in ascending code order, and the export is refused when their count or "
    "names differ or a plant has no NL record."
)

P16 = (
    "P16: mapcut and cortdeco leave out every hydro that never enters the "
    "horizon, one whose entry_stage_id is at or past the stage count. Its "
    "storage stays at its boundary_conditions.json value (the deprecated "
    "initial_conditions.json is also read), so its term in a cut "
    "is a constant: the export adds each cut's coefficient on that storage "
    "times the value to the cut's intercept, in R$ and hm3 before P2's "
    "division, and leaves every other coefficient unchanged. The hydros left "
    "out must be exactly the source deck's NW plants, the plants DECOMP leaves "
    "out of its own pair. The export is refused when they are not, when a kept "
    "hydro drains into one, when a cut-building pool prices a transit bucket "
    "of one, or when one has no initial storage in boundary_conditions.json "
    "(or the deprecated initial_conditions.json)."
)

P17 = (
    "P17: each cut's right-hand side is written in useful volume, the storage "
    "above the plant's minimum, to which DESSEM couples the cuts; Novomodelo "
    "builds them in total volume. The export adds to each cut's "
    "intercept, for every plant written to mapcut and cortdeco, the plant's "
    "storage coefficient times its minimum storage, in R$ and hm3 before P2's "
    "division. A reservoir's minimum is the one in force at the end of the "
    "stage the cut's pool belongs to, from the deck's hidr.dat and its "
    "AC VOLMIN records; the export is refused when the deck holds another "
    "number of stages than the case. A run-of-river plant takes its "
    "reservoir.min_storage_hm3 in system/hydros.json; when "
    "constraints/hydro_bounds.parquet holds its storage at one value on each "
    "stage of the study, a value that may change between stages, while "
    "system/hydros.json declares a wider range, it takes the value of the "
    "stage the cut's pool belongs to as its minimum instead. The coefficients are "
    "unchanged. The hydros P16 leaves out take no such term: their storage is "
    "already a constant in the intercept."
)

P18 = (
    "P18: infofcf.dat numbers submarkets as mapcut does (P6): each case bus "
    "takes the SB code of the deck subsystem of the same name; the IV bus is "
    "left out."
)

P19 = (
    "P19: infofcf.dat's MAPFCF TVIAG lists mapcut's travel-time plants in VI "
    "order; MAPFCF SISGNL holds one record per (SB submarket, NL lag) of the "
    "GNL plants, in the order of each pair's first plant, with the block count "
    "of the month after the study; MAPFCF DURPAT repeats, per SISGNL, the hours "
    "of each block of that month, the hours mapcut reg 9 carries (P12)."
)

P20 = (
    "P20: each FCFFIX USIT GTERF value is the GNL plant's generation in MW the "
    "first study stage decides for the delivery whose coefficient the cuts "
    "carry (P14), read from the simulation's anticipated lanes: the "
    "probability-weighted mean over the scenarios, written on every block of "
    "the plant, since novomodelo decides one value per delivery. A plant the "
    "policy holds no such delivery for gets 0.0. A warning lists the plants "
    "whose minimum and maximum differ at 2 decimals."
)

P21 = (
    "P21: each BENFUT value is the bus's simulated spot price averaged over "
    "the blocks by their hours and over the scenarios by their probability, "
    "for every study stage, stage-major with the submarkets in SB order."
)

P22 = (
    "P22: infofcf.dat values are rounded to 2 decimals and -0.00 is written "
    "0.00; a value too wide for its column refuses the export. When the "
    "simulation output is absent, unreadable or incomplete, or a GNL mean "
    "rounds below zero, the pair is written without infofcf.dat and a warning "
    "says so; an earlier infofcf.dat is deleted before mapcut is written."
)

P23 = (
    "P23: ptoper.dat fixes each GNL plant's generation over the DESSEM horizon "
    "with one PTOPER USIT GERA record per GNL plant, in ascending deck code "
    "order, from the day of the first study stage's start date at hour 0 to the "
    "end of the study. The export assumes the DESSEM study starts on that date "
    "and never reads a DESSEM deck. A case with no GNL plant gets no ptoper.dat."
)

P24 = (
    "P24: each PTOPER value is the GNL plant's simulated generation in MW in the "
    "first study stage: the probability-weighted mean over the scenarios, then "
    "the mean over the stage's load blocks weighted by their hours, written with "
    "at most 2 decimals, trailing zeros dropped and -0.00 as 0. A value too wide "
    "for its column refuses the export, and a mean that writes as negative "
    "leaves infofcf.dat and ptoper.dat unwritten with a warning. ptoper.dat is "
    "written with infofcf.dat or not at all, and an earlier ptoper.dat is "
    "deleted before mapcut is written."
)

P25 = (
    "P25: mapcut reg 10's geracao_termica_minima_sinalizada_gnl holds the cost "
    "of the GNL generation a stage signals past the study, in 10^3 R$ as in P2. "
    "Each GNL plant's signal is its P20 GTERF generation, the decision of the "
    "first stage for the delivery P14 prices, and it stands for a whole month. "
    "The first stage signals the month after the study (P12): the MW times "
    "that month's load-block hours as P12 gives them times the "
    "plant's cost_per_mwh from thermals.json, times the share of the month's "
    "deliveries the study decides, those starting in the month in the "
    "simulation's anticipated lanes over those plus the commitment windows "
    "starting in it, discounted as in P9 from the study's start to the "
    "month's first day. The last stage, when it is not the first, signals the "
    "month after that one whole, with that month's hours as P12 gives them, "
    "at its P9 discount factor; the export is refused when cortesh.dat gives "
    "no shares for that month. The other stages hold 0.0, and every stage does "
    "when infofcf.dat is not written."
)


PREMISES: tuple[str, ...] = (
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
    P7,
    P8,
    P9,
    P10,
    P11,
    P12,
    P13,
    P14,
    P15,
    P16,
    P17,
    P18,
    P19,
    P20,
    P21,
    P22,
    P23,
    P24,
    P25,
)
