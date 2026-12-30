"""Results comparison engine: aligns the source model output with Novomodelo simulation
means.

Reads the source model MEDIAS / pmo.dat output and Novomodelo simulation parquets, pairs
their entities as a ``NewaveAlignment`` says, and computes per-variable absolute and
relative differences.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import pandas as pd
import polars as pl

from novomodelo_bridge.comparators.code_alignment import (
    COMPARED,
    REFERENCE,
    Alignment,
    CodedEntity,
    LineAlignment,
    LineEnds,
    Side,
)
from novomodelo_bridge.comparators.line_ties import mark_tied_lines
from novomodelo_bridge.comparators.model import (
    PercentileData,
    ResultComparison,
    SideValue,
    result_diff,
)
from novomodelo_bridge.comparators.plant_buses import merge_shared_plant_buses
from novomodelo_bridge.core.agreement import DEFAULT_TOLERANCE
from novomodelo_bridge.core.compared_horizon import METADATA_KEY, ComparedHorizon
from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    Severity,
    emit,
    exception_reason,
    report_file_unreadable_diagnostic,
)
from novomodelo_bridge.core.pandas_utils import as_int
from novomodelo_bridge.novomodelo.case_io import case_dir_for
from novomodelo_bridge.novomodelo.hydro_derived import (
    MIN_TURBINED_M3S,
    with_realized_slack_flows,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from novomodelo_bridge.comparators.dataset import ComparisonDataset
    from novomodelo_bridge.comparators.newave.alignment import NewaveAlignment
    from novomodelo_bridge.newave.case import NewaveCase

_LOG = logging.getLogger(__name__)


def _make_result(
    entity_type: str,
    entity_name: str,
    newave_code: int,
    novomodelo_id: int,
    stage: int,
    variable: str,
    nw_value: float,
    novomodelo_value: float,
) -> ResultComparison:
    """Build a ResultComparison with computed diffs."""
    abs_diff, rel_diff = result_diff(nw_value, novomodelo_value)
    return ResultComparison(
        entity_type=entity_type,
        entity_name=entity_name,
        newave_code=newave_code,
        novomodelo_id=novomodelo_id,
        stage=stage,
        variable=variable,
        newave_value=nw_value,
        novomodelo_value=novomodelo_value,
        abs_diff=abs_diff,
        rel_diff=rel_diff,
    )


# MEDIAS variable name -> our standard variable name.
_HYDRO_VAR_MAP: dict[str, str] = {
    "VARMUH": "storage_final_hm3",
    "GHIDUH": "generation_mw",
    "QTURUH": "turbined_m3s",
    "QVERTUH": "spillage_m3s",
    "QINCRUH": "incremental_inflow_m3s",
    "PIVARM": "water_value_per_hm3",
    "VEVAPUH": "evaporation_m3s",
    # Novomodelo emits water withdrawal as an input constant (target) in
    # ``constraints/hydro_bounds.parquet`` rather than as a per-stage
    # simulation result; ``read_novomodelo_hydro_withdrawal`` joins it onto
    # ``novomodelo_hydro`` so this map entry still resolves.
    "VRETIRUH": "withdrawal_m3s",
    # QAFLUH = total inflow at the plant: incremental + Σ upstream
    # (turbined + spilled). Computed Novomodelo-side by
    # ``read_novomodelo_hydro_total_flows``; merged into ``novomodelo_hydro``.
    "QAFLUH": "total_inflow_m3s",
}

_SYSTEM_VAR_MAP: dict[str, str] = {
    "CMO": "spot_price",
    "DEFT": "deficit_mw",
}

# MEDIAS-USIT prints GTMIN, GTERM (generation above GTMIN) and their sum
# GTERMTOT; Novomodelo's generation_mw is the sum.
_THERMAL_GENERATION_VAR = "GTERMTOT"


def _nw_stage_offset(nw_df: pl.DataFrame) -> int:
    """Return the minimum stage number in a source-model MEDIAS DataFrame.

    The source model v29+ MEDIAS columns are numbered from the study start month (e.g. 3
    for March).  We subtract this offset to convert to 0-based stage indices matching
    Novomodelo convention.
    """
    stages = nw_df["stage"].drop_nulls()
    if stages.is_empty():
        return 1
    return as_int(stages.min())


# MEDIAS-USIH reports VEVAPUH, VRETIRUH and their VIOL_POS_* / VIOL_NEG_* slacks as
# monthly *volumes* in hm³, not flows; Novomodelo emits m³/s. The source model rounds the
# month-length factor to 2.63 in its own output reporting (≈ 730 h × 3600 s / 10⁶), so
# dividing by the same rounded constant compares like with like; the input-data conversion
# has no analogous rounding. Divide by it per variable, never by a V*-prefix heuristic.
_HM3_PER_MONTH_PER_M3S = 2.63

# WITHDRAWAL pos/neg are SWAPPED on purpose: Novomodelo's sign convention for the withdrawal
# slack is the inverse of the source model's, so the column the source model calls
# ``VIOL_POS_VRETIRUH`` lines up physically with Novomodelo's
# ``water_withdrawal_violation_neg_m3s`` (and vice versa).  Mapping them this way keeps
# the comparison HTML's "Withdrawal Slack Pos / Neg" panels self-consistent under the
# source model's labelling — the display labels in ``_HYDRO_NOVOMODELO_ONLY_VARIABLES`` /
# ``report_builder.slack_specs`` are correspondingly swapped so each panel shows the
# column that matches its header.  Evaporation pos/neg share the source model's
# convention and don't need the swap.
_NW_HYDRO_SLACK_VARS: dict[str, str] = {
    "VIOL_POS_VRETIRUH": "water_withdrawal_violation_neg_m3s",
    "VIOL_NEG_VRETIRUH": "water_withdrawal_violation_pos_m3s",
    "VIOL_POS_EVAP": "evaporation_violation_pos_m3s",
    "VIOL_NEG_EVAP": "evaporation_violation_neg_m3s",
}
_NW_HYDRO_SLACK_COLUMNS: tuple[str, ...] = tuple(_NW_HYDRO_SLACK_VARS.values())


def _compute_nw_hydro_slacks(
    nw_hydro: pl.DataFrame,
    codes: Iterable[int],
) -> pl.DataFrame:
    """Build a per-(entity_id, stage_id) frame of the source model hydro slacks.

    Surfaces ``VIOL_POS_VRETIRUH`` / ``VIOL_NEG_VRETIRUH`` (water withdrawal) and
    ``VIOL_POS_EVAP`` / ``VIOL_NEG_EVAP`` (evaporation) from MEDIAS-USIH for the
    plants in *codes*, ``entity_id`` their code and ``stage_id`` 0-based, in m³/s.
    The chart layer joins this against the matching Novomodelo slack columns so
    the Hydro Operation tab can render the source model alongside Novomodelo on
    per-bus and SIN-total slack panels.
    """
    empty = pl.DataFrame(
        schema={
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            "water_withdrawal_violation_pos_m3s": pl.Float64,
            "water_withdrawal_violation_neg_m3s": pl.Float64,
            "evaporation_violation_pos_m3s": pl.Float64,
            "evaporation_violation_neg_m3s": pl.Float64,
        }
    )
    wanted = frozenset(codes)
    if nw_hydro.is_empty() or not wanted:
        return empty

    offset = _nw_stage_offset(nw_hydro)
    rows: dict[tuple[int, int], dict[str, float]] = {}
    for row in nw_hydro.iter_rows(named=True):
        if row["value"] is None:
            continue
        var_raw = str(row["variable"]).strip().upper()
        col = _NW_HYDRO_SLACK_VARS.get(var_raw)
        if col is None:
            continue
        code = int(row["newave_code"])
        if code not in wanted:
            continue
        stage = int(row["stage"]) - offset
        rows.setdefault((code, stage), {})[col] = (
            float(row["value"]) / _HM3_PER_MONTH_PER_M3S
        )

    if not rows:
        return empty

    return (
        pl.DataFrame(
            [
                {
                    "entity_id": eid,
                    "stage_id": sid,
                    **{col: cols.get(col, 0.0) for col in _NW_HYDRO_SLACK_COLUMNS},
                }
                for (eid, sid), cols in rows.items()
            ]
        )
        .cast(
            {
                "entity_id": pl.Int64,
                "stage_id": pl.Int64,
                "water_withdrawal_violation_pos_m3s": pl.Float64,
                "water_withdrawal_violation_neg_m3s": pl.Float64,
                "evaporation_violation_pos_m3s": pl.Float64,
                "evaporation_violation_neg_m3s": pl.Float64,
            }
        )
        .sort("entity_id", "stage_id")
    )


def _nw_hydro_values(
    nw_hydro: pl.DataFrame,
    codes: Iterable[int],
    min_storage: Mapping[int, float],
) -> dict[tuple[int, int, str], float]:
    """The MEDIAS-USIH values of *codes* as the comparison reads them, by
    ``(code, stage, variable)``.

    Evaporation and withdrawal are the realized ones, in m³/s; storage is useful
    storage plus *min_storage* (hm³), left out for a plant *min_storage* lacks.
    """
    wanted = frozenset(codes)
    offset = _nw_stage_offset(nw_hydro)
    # VEVAPUH/VRETIRUH are the *scheduled* values and VIOL_POS_* / VIOL_NEG_* the
    # over- and under-application: realized = scheduled + POS − NEG. The slacks are
    # read here and kept out of ``_HYDRO_VAR_MAP``, which would compare them too.
    slack_pairs = {
        "evaporation_m3s": ("VIOL_POS_EVAP", "VIOL_NEG_EVAP"),
        "withdrawal_m3s": ("VIOL_POS_VRETIRUH", "VIOL_NEG_VRETIRUH"),
    }
    values: dict[tuple[int, int, str], float] = {}
    slacks: dict[tuple[int, int, str], float] = {}
    for row in nw_hydro.iter_rows(named=True):
        if row["value"] is None:
            continue
        code = int(row["newave_code"])
        if code not in wanted:
            continue
        stage = int(row["stage"]) - offset
        var = str(row["variable"]).strip().upper()
        if var in _NW_HYDRO_SLACK_VARS:
            slacks[(code, stage, var)] = float(row["value"])
        elif (mapped := _HYDRO_VAR_MAP.get(var)) is not None:
            values[(code, stage, mapped)] = float(row["value"])

    for code, stage, variable in list(values):
        key = (code, stage, variable)
        if variable in slack_pairs:
            pos, neg = (
                slacks.get((code, stage, v), 0.0) for v in slack_pairs[variable]
            )
            values[key] = (values[key] + pos - neg) / _HM3_PER_MONTH_PER_M3S
        elif variable == "storage_final_hm3":
            if code in min_storage:
                values[key] += min_storage[code]
            else:
                del values[key]

    # No MEDIAS code for the total outflow: turbined + spillage.
    values.update(
        {
            (code, stage, "outflow_m3s"): turbined + spillage
            for (code, stage, variable), turbined in values.items()
            if variable == "turbined_m3s"
            and (spillage := values.get((code, stage, "spillage_m3s"))) is not None
        }
    )
    return values


def _novomodelo_hydro_values(
    novomodelo_hydro: pl.DataFrame,
) -> dict[tuple[int, int, str], float]:
    """Novomodelo's hydro means, by ``(hydro id, stage, variable)``."""
    columns = [*_HYDRO_VAR_MAP.values(), "outflow_m3s"]
    values: dict[tuple[int, int, str], float] = {}
    for row in novomodelo_hydro.iter_rows(named=True):
        eid = int(row["entity_id"])
        sid = int(row["stage_id"])
        for col in columns:
            val = row.get(col)
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                values[(eid, sid, col)] = round(float(val), 2)
    return values


def _realized_productivity(
    values: Mapping[tuple[int, int, str], float],
) -> dict[tuple[int, int, str], float]:
    """Generation over turbined flow, in MW per m³/s, per plant and stage that
    turbines more than ``MIN_TURBINED_M3S`` (below it the ratio is 0/0 noise)."""
    return {
        (code, stage, "productivity_mw_per_m3s"): round(generation / turbined, 4)
        for (code, stage, variable), turbined in values.items()
        if variable == "turbined_m3s"
        and turbined > MIN_TURBINED_M3S
        and (generation := values.get((code, stage, "generation_mw"))) is not None
    }


def _paired_results(
    entity_type: str,
    labels: Mapping[int, str],
    nw_values: Mapping[tuple[int, int, str], float],
    novomodelo_values: Mapping[tuple[int, int, str], float],
) -> list[ResultComparison]:
    """One row per ``(code, stage, variable)`` both sides have for a paired code."""
    return [
        _make_result(
            entity_type,
            labels[code],
            code,
            code,
            stage,
            variable,
            value,
            novomodelo_values[(code, stage, variable)],
        )
        for (code, stage, variable), value in sorted(nw_values.items())
        if code in labels and (code, stage, variable) in novomodelo_values
    ]


def _side_values(
    entity_type: str,
    entities: Sequence[CodedEntity],
    values: Mapping[tuple[int, int, str], float],
    side: Side,
) -> list[SideValue]:
    """The values *side* gives the entities only it has."""
    by_code = {entity.code: entity for entity in entities}
    return [
        SideValue(
            entity_type=entity_type,
            entity_id=code,
            entity_name=by_code[code].name or str(code),
            stage=stage,
            variable=variable,
            side=side,
            value=value,
            bus=by_code[code].bus,
        )
        for (code, stage, variable), value in sorted(values.items())
        if code in by_code
    ]


def _slack_side_values(
    slacks: pl.DataFrame, plants: Sequence[CodedEntity]
) -> list[SideValue]:
    """The slacks of the plants only NEWAVE has, which the per-bus slack charts
    place at the plant's own bus."""
    values = {
        (row["entity_id"], row["stage_id"], column): row[column]
        for row in slacks.iter_rows(named=True)
        for column in _NW_HYDRO_SLACK_COLUMNS
    }
    return _side_values("hydro", plants, values, REFERENCE)


def _compare_hydros(
    nw_hydro: pl.DataFrame,
    novomodelo_hydro: pl.DataFrame,
    hydros: Alignment,
    novomodelo_meta: dict[int, dict],
    reference_min_storage: Mapping[int, float],
) -> tuple[list[ResultComparison], list[SideValue]]:
    """Compare the paired hydro plants; a plant only one side has keeps its own
    values, outside the comparison."""
    labels = {pair.code: pair.label for pair in hydros.pairs}
    lone = [entity.code for entity in hydros.only_in_reference]
    nw_values = _nw_hydro_values(
        nw_hydro,
        [*labels, *lone],
        {
            **{c: reference_min_storage[c] for c in lone if c in reference_min_storage},
            **{
                c: novomodelo_meta[c].get("min_storage_hm3", 0.0)
                for c in labels
                if c in novomodelo_meta
            },
        },
    )
    novomodelo_values = _novomodelo_hydro_values(novomodelo_hydro)
    nw_productivity = _realized_productivity(nw_values)
    novomodelo_productivity = _realized_productivity(novomodelo_values)

    results = [
        *_paired_results("hydro", labels, nw_values, novomodelo_values),
        *_paired_results("hydro", labels, nw_productivity, novomodelo_productivity),
    ]
    one_sided = [
        *_side_values(
            "hydro",
            hydros.only_in_reference,
            {**nw_values, **nw_productivity},
            REFERENCE,
        ),
        *_side_values(
            "hydro",
            hydros.only_in_compared,
            {**novomodelo_values, **novomodelo_productivity},
            COMPARED,
        ),
    ]
    return results, one_sided


def _compare_thermals(
    nw_thermal: pl.DataFrame,
    novomodelo_thermal: pl.DataFrame,
    thermals: Alignment,
) -> tuple[list[ResultComparison], list[SideValue]]:
    """Compare the paired thermal plants; a plant only one side has keeps its own
    values, outside the comparison."""
    offset = _nw_stage_offset(nw_thermal)
    nw_values = {
        (int(row["newave_code"]), int(row["stage"]) - offset, "generation_mw"): float(
            row["value"]
        )
        for row in nw_thermal.iter_rows(named=True)
        if row["value"] is not None
        and str(row["variable"]).strip().upper() == _THERMAL_GENERATION_VAR
    }
    novomodelo_values = {
        (int(row["entity_id"]), int(row["stage_id"]), "generation_mw"): round(
            float(row["generation_mw"]), 2
        )
        for row in novomodelo_thermal.iter_rows(named=True)
        if row.get("generation_mw") is not None
    }
    labels = {pair.code: pair.label for pair in thermals.pairs}
    return (
        _paired_results("thermal", labels, nw_values, novomodelo_values),
        [
            *_side_values("thermal", thermals.only_in_reference, nw_values, REFERENCE),
            *_side_values(
                "thermal", thermals.only_in_compared, novomodelo_values, COMPARED
            ),
        ],
    )


def _nwlistop_net_import(nw_intercambio: pl.DataFrame) -> pl.DataFrame:
    """Each subsystem's net import per stage (``newave_code``, ``stage``,
    ``value``), from :func:`read_nwlistop_intercambio`'s pairs: the flow in
    from every pair less the flow out.

    NWLISTOP writes one file per pair of subsystems, its flow signed from the
    first to the second.
    """
    inflow = nw_intercambio.select(
        pl.col("to_submarket_code").alias("newave_code"), "stage", "value"
    )
    outflow = nw_intercambio.select(
        pl.col("from_submarket_code").alias("newave_code"),
        "stage",
        -pl.col("value"),
    )
    return (
        pl.concat([inflow, outflow])
        .group_by("newave_code", "stage")
        .agg(pl.col("value").sum())
        .sort("newave_code", "stage")
    )


def _compare_buses(
    nw_system: pl.DataFrame,
    novomodelo_bus: pl.DataFrame,
    buses: Alignment,
    nw_net_import: pl.DataFrame,
) -> tuple[list[ResultComparison], list[SideValue]]:
    """Compare the paired buses/subsystems; a bus only one side has keeps its own
    values, outside the comparison.

    *nw_net_import* is :func:`_nwlistop_net_import`'s frame, on MEDIAS's
    stage numbering; *novomodelo_bus* carries ``net_import_mw`` for the load
    buses only, so a fictitious subsystem gets no net import row.
    """
    nw_values: dict[tuple[int, int, str], float] = {}
    if not nw_system.is_empty():
        offset = _nw_stage_offset(nw_system)
        for row in nw_system.iter_rows(named=True):
            mapped = _SYSTEM_VAR_MAP.get(str(row["variable"]).strip().upper())
            if mapped is not None and row["value"] is not None:
                stage = int(row["stage"]) - offset
                nw_values[(int(row["newave_code"]), stage, mapped)] = float(
                    row["value"]
                )
        for row in nw_net_import.iter_rows(named=True):
            stage = int(row["stage"]) - offset
            # NWLISTOP also prints the months before the study.
            if stage >= 0:
                key = (int(row["newave_code"]), stage, "net_import_mw")
                nw_values[key] = float(row["value"])

    novomodelo_values: dict[tuple[int, int, str], float] = {}
    for row in novomodelo_bus.iter_rows(named=True):
        for column in ("spot_price", "deficit_mw", "net_import_mw"):
            value = row.get(column)
            if value is not None and not math.isnan(value):
                key = (int(row["entity_id"]), int(row["stage_id"]), column)
                novomodelo_values[key] = round(float(value), 2)

    labels = {pair.code: pair.label for pair in buses.pairs}
    return (
        _paired_results("bus", labels, nw_values, novomodelo_values),
        [
            *_side_values("bus", buses.only_in_reference, nw_values, REFERENCE),
            *_side_values("bus", buses.only_in_compared, novomodelo_values, COMPARED),
        ],
    )


def _compare_convergence(
    nw_conv: pl.DataFrame,
    novomodelo_conv: pl.DataFrame,
) -> list[ResultComparison]:
    """Compare convergence data."""
    results: list[ResultComparison] = []

    def _load(df: pl.DataFrame) -> dict[int, dict[str, float]]:
        out: dict[int, dict[str, float]] = {}
        for row in df.iter_rows(named=True):
            lb = row["lower_bound"]
            ub = row["upper_bound"]
            # Skip iterations where either bound is missing — robust against
            # pmo.dat layouts that inewave parses partially (NaNs in tail rows).
            if lb is None or ub is None:
                continue
            out[int(row["iteration"])] = {
                "lower_bound": float(lb),
                "upper_bound": float(ub),
            }
        return out

    nw_lookup = _load(nw_conv)
    novomodelo_lookup = _load(novomodelo_conv)

    for it in sorted(set(nw_lookup) & set(novomodelo_lookup)):
        for var in ("lower_bound", "upper_bound"):
            nw_val = nw_lookup[it][var]
            novomodelo_val = novomodelo_lookup[it][var]
            results.append(
                _make_result(
                    "convergence",
                    f"iteration_{it}",
                    it,
                    it,
                    it,
                    var,
                    nw_val,
                    novomodelo_val,
                )
            )

    return results


def newave_line_flows(
    nw_intercambio: pl.DataFrame, deck_lines: Iterable[LineEnds], nw_offset: int
) -> dict[tuple[int, int], float]:
    """NEWAVE's mean net flow of each deck line per ``(line code, 0-based
    stage)``, positive from the line's source bus to its target bus.

    NWLISTOP signs a file's flow from its first submarket to its second, so a
    file that starts at the line's target is negated, and the files of one pair
    add up as in :func:`_nwlistop_net_import`. The months before the study are
    left out.
    """
    directions: dict[tuple[int, int], tuple[int, float]] = {}
    for line in deck_lines:
        directions[(line.source_bus, line.target_bus)] = (line.code, 1.0)
        directions[(line.target_bus, line.source_bus)] = (line.code, -1.0)

    flows: dict[tuple[int, int], float] = {}
    for row in nw_intercambio.iter_rows(named=True):
        ends = (row["from_submarket_code"], row["to_submarket_code"])
        if ends not in directions or row["value"] is None:
            continue
        code, sign = directions[ends]
        stage = int(row["stage"]) - nw_offset
        if stage >= 0:
            flows[(code, stage)] = flows.get((code, stage), 0.0) + sign * float(
                row["value"]
            )
    return flows


def _compare_lines(
    nw_intercambio: pl.DataFrame,
    novomodelo_line: pl.DataFrame,
    lines: LineAlignment,
    nw_offset: int,
) -> tuple[list[ResultComparison], list[SideValue]]:
    """Compare the net flow of the paired lines, in the case's direction; a line
    only one side has keeps its own flow, outside the comparison."""
    from novomodelo_bridge.comparators.newave.alignment import line_entity_ids

    nw_flows = newave_line_flows(
        nw_intercambio,
        [*(pair.reference for pair in lines.pairs), *lines.only_in_reference],
        nw_offset,
    )
    case_flows: dict[tuple[int, int], float] = {}
    for row in novomodelo_line.iter_rows(named=True):
        value = row.get("net_flow_mw")
        if value is not None and not math.isnan(value):
            key = (int(row["entity_id"]), int(row["stage_id"]))
            case_flows[key] = round(float(value), 2)

    results = [
        _make_result(
            "line",
            pair.reference.name,
            pair.reference.source_bus,
            pair.compared.code,
            stage,
            "net_flow_mw",
            -value if pair.reversed else value,
            case_flows[(pair.compared.code, stage)],
        )
        for pair in sorted(lines.pairs, key=lambda pair: pair.compared.code)
        for (code, stage), value in sorted(nw_flows.items())
        if code == pair.reference.code and (pair.compared.code, stage) in case_flows
    ]
    entity_ids = line_entity_ids(lines)
    flows_by_side = {REFERENCE: nw_flows, COMPARED: case_flows}
    one_sided = [
        SideValue(
            entity_type="line",
            entity_id=entity_ids[line],
            entity_name=line.name,
            stage=stage,
            variable="net_flow_mw",
            side=side,
            value=value,
        )
        for line, side in lines.one_sided
        for (code, stage), value in sorted(flows_by_side[side].items())
        if code == line.code
    ]
    return results, one_sided


_SYSTEM_SPILLAGE_VAR_MAP: dict[str, str] = {
    "VERTOT": "spill_energy_total_mw",
    "VERTCONT": "spill_energy_reservoir_mw",
    "VERTFIO": "spill_energy_rorov_mw",
}


def _compare_system_spillage(
    nw_sin: pl.DataFrame,
    novomodelo_spill_energy: pl.DataFrame,
) -> list[ResultComparison]:
    """Compare system spillage in MWmes between the source model SIN and Novomodelo.

    The source model MEDIAS-SIN reports ``VERTOT`` (total), ``VERTcont`` (reservoir
    cascades), and ``VERTfio`` (run-of-river) — all in MWmes (stage-mean MW). Novomodelo
    values come from :func:`read_novomodelo_spillage_energy` which already produces
    stage-mean MW per category.
    """
    results: list[ResultComparison] = []
    if nw_sin.is_empty() or novomodelo_spill_energy.is_empty():
        return results

    offset = _nw_stage_offset(nw_sin)

    # The source model side: (stage_0based, mapped_var) -> value.
    nw_lookup: dict[tuple[int, str], float] = {}
    for row in nw_sin.iter_rows(named=True):
        if row["value"] is None:
            continue
        var = str(row["variable"]).strip().upper()
        mapped = _SYSTEM_SPILLAGE_VAR_MAP.get(var)
        if mapped is None:
            continue
        stage = int(row["stage"]) - offset
        nw_lookup[(stage, mapped)] = float(row["value"])

    novomodelo_cols = {
        "spill_energy_total_mw": "total_mw",
        "spill_energy_reservoir_mw": "reservoir_mw",
        "spill_energy_rorov_mw": "rorov_mw",
    }
    novomodelo_lookup: dict[tuple[int, str], float] = {}
    for row in novomodelo_spill_energy.iter_rows(named=True):
        sid = int(row["stage_id"])
        for mapped, col in novomodelo_cols.items():
            val = row.get(col)
            if val is None or (isinstance(val, float) and math.isnan(val)):
                continue
            novomodelo_lookup[(sid, mapped)] = float(val)

    for (stage, mapped), nw_val in sorted(nw_lookup.items()):
        novomodelo_val = novomodelo_lookup.get((stage, mapped))
        if novomodelo_val is None:
            continue
        results.append(
            _make_result(
                "system_spillage",
                "SIN",
                0,
                0,
                stage,
                mapped,
                nw_val,
                novomodelo_val,
            )
        )
    return results


@dataclass(frozen=True)
class _EntityMetadata:
    """Both sides' entity names plus Novomodelo's per-entity metadata."""

    nw_hydro_names: dict[int, str]
    nw_thermal_names: dict[int, str]
    nw_bus_names: dict[int, str]
    novomodelo_hydro_meta: dict[int, dict]
    novomodelo_thermal_meta: dict[int, dict]
    novomodelo_bus_meta: dict[int, dict]


def _read_entity_metadata(
    case: NewaveCase, novomodelo_output_dir: Path, buses: Alignment
) -> _EntityMetadata:
    """Read the source model's entity names and Novomodelo's entity metadata.

    Only paired buses are named on the source-model side, and each goes by the
    pair's label on both: the report groups and matches buses by name.
    """
    from novomodelo_bridge.comparators.newave.alignment import read_reference_names
    from novomodelo_bridge.novomodelo.readers import (
        read_novomodelo_bus_metadata,
        read_novomodelo_hydro_bus_labels,
        read_novomodelo_hydro_metadata,
        read_novomodelo_thermal_metadata,
    )

    nw_hydro_names, nw_thermal_names, _ = read_reference_names(case)
    nw_bus_names = {pair.code: pair.label for pair in buses.pairs}
    novomodelo_bus_meta = read_novomodelo_bus_metadata(novomodelo_output_dir)
    for code, label in nw_bus_names.items():
        if code in novomodelo_bus_meta:
            novomodelo_bus_meta[code]["name"] = label
    novomodelo_hydro_meta = read_novomodelo_hydro_metadata(novomodelo_output_dir)
    # ``read_novomodelo_hydro_metadata`` carries plant physics only;
    # merge in the plant->bus *label* from the hydro_bus_generation
    # partition so ``dataset.metadata["novomodelo_hydro_meta"]`` -- the single
    # channel report_builder.py already threads into the per-bus hydro chart
    # helpers -- keeps carrying a bus label without those callers changing.
    # A plant absent from the partition (e.g. it has no simulation output at
    # all) gets no "bus_ids" key, and the per-bus helpers skip it.
    for hid, bus_ids in read_novomodelo_hydro_bus_labels(novomodelo_output_dir).items():
        if hid in novomodelo_hydro_meta:
            # Sorted list, not the reader's frozenset: this lands in the
            # JSON-serialized metadata side-table, which rejects a frozenset.
            novomodelo_hydro_meta[hid]["bus_ids"] = sorted(bus_ids)
    return _EntityMetadata(
        nw_hydro_names=nw_hydro_names,
        nw_thermal_names=nw_thermal_names,
        nw_bus_names=nw_bus_names,
        novomodelo_hydro_meta=novomodelo_hydro_meta,
        novomodelo_thermal_meta=read_novomodelo_thermal_metadata(novomodelo_output_dir),
        novomodelo_bus_meta=novomodelo_bus_meta,
    )


def _novomodelo_hydro(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Novomodelo hydro means joined with the derived flows MEDIAS-USIH reports."""
    from novomodelo_bridge.novomodelo.readers import (
        read_novomodelo_hydro_means,
        read_novomodelo_hydro_total_flows,
        read_novomodelo_hydro_withdrawal,
    )

    novomodelo_hydro = read_novomodelo_hydro_means(novomodelo_output_dir)
    if novomodelo_hydro.is_empty():
        return novomodelo_hydro
    # Merge derived per-(hydro, stage) quantities:
    # - total_inflow_m3s (≡ QAFLUH): incremental + Σ upstream outflow
    # - withdrawal_m3s (≡ VRETIRUH): input target from hydro_bounds
    total_flows = read_novomodelo_hydro_total_flows(
        novomodelo_output_dir, novomodelo_hydro
    )
    if not total_flows.is_empty():
        novomodelo_hydro = novomodelo_hydro.join(
            total_flows, on=["entity_id", "stage_id"], how="left"
        )
    withdrawal = read_novomodelo_hydro_withdrawal(novomodelo_output_dir)
    if not withdrawal.is_empty():
        novomodelo_hydro = novomodelo_hydro.join(
            withdrawal, on=["entity_id", "stage_id"], how="left"
        )
    return with_realized_slack_flows(novomodelo_hydro)


def _nw_stage_range(nw_hydro: pl.DataFrame) -> tuple[int, int | None]:
    """Return MEDIAS-USIH's study-start offset and its largest stage label.

    ``(0, None)`` when MEDIAS-USIH is empty.
    """
    if nw_hydro.is_empty():
        return 0, None
    nw_offset = _nw_stage_offset(nw_hydro)
    nw_max_stage_1based: int | None = None
    stages_col = nw_hydro["stage"].drop_nulls()
    if not stages_col.is_empty():
        max_val = stages_col.max()
        if max_val is not None:
            nw_max_stage_1based = as_int(max_val)
    return nw_offset, nw_max_stage_1based


@dataclass(frozen=True)
class _MediasComparison:
    """The MEDIAS/nwlistop side of a run: its result rows, frames and stage range.

    The defaults are the state without source-model result files: no rows,
    empty frames, ``nw_offset = 0`` and no known last stage.
    """

    results: list[ResultComparison] = field(default_factory=list)
    one_sided: list[SideValue] = field(default_factory=list)
    nw_hydro: pl.DataFrame = field(default_factory=pl.DataFrame)
    novomodelo_hydro: pl.DataFrame = field(default_factory=pl.DataFrame)
    novomodelo_thermal: pl.DataFrame = field(default_factory=pl.DataFrame)
    nw_hydro_slacks: pl.DataFrame = field(default_factory=pl.DataFrame)
    nw_intercambio: pl.DataFrame = field(default_factory=pl.DataFrame)
    novomodelo_line: pl.DataFrame = field(default_factory=pl.DataFrame)
    nw_offset: int = 0
    nw_max_stage_1based: int | None = None

    @property
    def nw_max_stage_0based(self) -> int | None:
        """The source model's last stage as a Novomodelo 0-based ``stage_id``."""
        # ``nw_max_stage_1based`` is the largest stage label appearing in MEDIAS
        # files; convert to Novomodelo's 0-based stage_id by subtracting the
        # source model start-month offset.
        if self.nw_max_stage_1based is None:
            return None
        return self.nw_max_stage_1based - self.nw_offset


def _compare_medias(
    source_dir: Path,
    novomodelo_output_dir: Path,
    entities: _EntityMetadata,
    aligned: NewaveAlignment,
    reference_min_storage: Mapping[int, float],
) -> _MediasComparison:
    """Compare the MEDIAS hydro/thermal/bus means and the nwlistop interchange."""
    from novomodelo_bridge.comparators.newave.readers import (
        read_medias_hydro,
        read_medias_market,
        read_medias_thermal,
        read_nwlistop_intercambio,
    )
    from novomodelo_bridge.novomodelo.readers import (
        read_novomodelo_bus_means,
        read_novomodelo_line_means,
        read_novomodelo_thermal_means,
    )

    results: list[ResultComparison] = []
    one_sided: list[SideValue] = []

    nw_hydro = read_medias_hydro(source_dir)
    novomodelo_hydro = _novomodelo_hydro(novomodelo_output_dir)
    nw_offset, nw_max_stage_1based = _nw_stage_range(nw_hydro)
    if not nw_hydro.is_empty() or not novomodelo_hydro.is_empty():
        _LOG.info("Comparing hydro results...")
        rows, lone = _compare_hydros(
            nw_hydro,
            novomodelo_hydro,
            aligned.hydros,
            entities.novomodelo_hydro_meta,
            reference_min_storage,
        )
        results.extend(rows)
        one_sided.extend(lone)
    nw_hydro_slacks = _compute_nw_hydro_slacks(
        nw_hydro,
        [
            *(pair.code for pair in aligned.hydros.pairs),
            *(entity.code for entity in aligned.hydros.only_in_reference),
        ],
    )
    one_sided.extend(
        _slack_side_values(nw_hydro_slacks, aligned.hydros.only_in_reference)
    )

    nw_thermal = read_medias_thermal(source_dir)
    novomodelo_thermal = read_novomodelo_thermal_means(novomodelo_output_dir)
    if not nw_thermal.is_empty() or not novomodelo_thermal.is_empty():
        _LOG.info("Comparing thermal results...")
        rows, lone = _compare_thermals(nw_thermal, novomodelo_thermal, aligned.thermals)
        results.extend(rows)
        one_sided.extend(lone)

    nw_intercambio = read_nwlistop_intercambio(source_dir)
    nw_system = read_medias_market(source_dir)
    novomodelo_bus = read_novomodelo_bus_means(novomodelo_output_dir)
    if not nw_system.is_empty() or not novomodelo_bus.is_empty():
        _LOG.info("Comparing bus results...")
        rows, lone = _compare_buses(
            nw_system,
            novomodelo_bus,
            aligned.buses,
            _nwlistop_net_import(nw_intercambio),
        )
        results.extend(rows)
        one_sided.extend(lone)

    # nw_offset is the MEDIAS-derived study-start offset (e.g., 9 for a
    # September-start study). int*.out files emit absolute the source model stages
    # including pre-study calendar months with all-zero values, so we reuse this
    # offset to filter them out and align the remainder with Novomodelo's 0-based
    # stage_id.
    novomodelo_line = read_novomodelo_line_means(novomodelo_output_dir)
    if not nw_intercambio.is_empty() or not novomodelo_line.is_empty():
        _LOG.info("Comparing line interchange...")
        rows, lone = _compare_lines(
            nw_intercambio, novomodelo_line, aligned.lines, nw_offset
        )
        results.extend(mark_tied_lines(rows, novomodelo_output_dir))
        one_sided.extend(lone)

    return _MediasComparison(
        results=merge_shared_plant_buses(results, novomodelo_output_dir),
        one_sided=one_sided,
        nw_hydro=nw_hydro,
        novomodelo_hydro=novomodelo_hydro,
        novomodelo_thermal=novomodelo_thermal,
        nw_hydro_slacks=nw_hydro_slacks,
        nw_intercambio=nw_intercambio,
        novomodelo_line=novomodelo_line,
        nw_offset=nw_offset,
        nw_max_stage_1based=nw_max_stage_1based,
    )


def _productivity_detail(
    case: NewaveCase, hydros: Alignment, novomodelo_output_dir: Path
) -> pl.DataFrame:
    """Build the Productivity tab's static conversion-fidelity table.

    Per plant, the source model's pmo productivities vs the *static*
    productivities novomodelo-bridge computes from the same HIDR cadastro +
    cascade, plus the converted building blocks.
    """
    from novomodelo_bridge.comparators.analyze import build_productivity_detail
    from novomodelo_bridge.comparators.newave.readers import (
        read_pmo_productivity_detail,
    )
    from novomodelo_bridge.newave.converters.hydro import read_cadastro
    from novomodelo_bridge.novomodelo.readers import (
        read_novomodelo_productivity_detail,
    )

    _LOG.info("Building productivity detail...")
    nw_prod_detail = read_pmo_productivity_detail(case.files.directory)
    novomodelo_prod_detail = read_novomodelo_productivity_detail(novomodelo_output_dir)
    cb_accumulated: dict[int, float] = {}
    try:
        nw_cadastro = read_cadastro(case)
    except Exception as exc:
        emit(
            report_file_unreadable_diagnostic(
                "hidr.dat",
                case.files.hidr,
                "the report's Productivity tab leaves out the cadastro building "
                "blocks and the accumulated productivities.",
                exc,
            ),
            logger=_LOG,
        )
        nw_cadastro = pd.DataFrame()
    if not nw_cadastro.empty:
        try:
            from novomodelo_bridge.newave.converters.constraints import (
                compute_accumulated_integrated_productivities,
            )

            confhd_df = case.hydro_plants
            cb_accumulated = compute_accumulated_integrated_productivities(
                nw_cadastro, confhd_df, fictitious=case.fictitious_codes
            )
        except Exception as exc:
            emit(
                Diagnostic(
                    code="productivity-accumulated-unavailable",
                    severity=Severity.WARNING,
                    category="Compare data",
                    title="Accumulated productivities not computed",
                    summary=(
                        "The accumulated productivities could not be computed "
                        "from hidr.dat and confhd.dat, so the report's "
                        "Productivity tab leaves them out."
                    ),
                    notes=[f"Reason: {exception_reason(exc)}"],
                ),
                logger=_LOG,
            )
    return build_productivity_detail(
        hydros, nw_prod_detail, nw_cadastro, novomodelo_prod_detail, cb_accumulated
    )


def _clamp_to_stage(frame: pl.DataFrame, max_stage_0based: int | None) -> pl.DataFrame:
    """Keep ``frame``'s rows up to the source model's last stage, when known.

    The source model typically reports a shorter horizon than Novomodelo, so the
    Novomodelo-side per-stage frames are cut to it to compare like-for-like.
    """
    if max_stage_0based is None or frame.is_empty():
        return frame
    return frame.filter(pl.col("stage_id") <= max_stage_0based)


def _truncate_to_stage(
    frame: pl.DataFrame, max_stage_0based: int | None
) -> pl.DataFrame:
    """:func:`_clamp_to_stage`, passing a frame without ``stage_id`` through."""
    if "stage_id" not in frame.columns:
        return frame
    return _clamp_to_stage(frame, max_stage_0based)


class _OverviewCostFields(TypedDict):
    """The Overview tab's cost fields of
    :class:`~novomodelo_bridge.comparators.model.PercentileData`."""

    nw_costs: dict[str, float]
    novomodelo_costs: dict[str, float]
    novomodelo_stage_costs: pl.DataFrame


def _overview_cost_fields(
    newave_dir: Path, novomodelo_output_dir: Path, nw_max_stage_0based: int | None
) -> _OverviewCostFields:
    """Both models' cost breakdowns and Novomodelo's per-stage costs.

    Novomodelo's cost sum and per-stage costs are restricted to the source
    model's stage range so the totals compare like-for-like.
    """
    from novomodelo_bridge.comparators.newave.readers import read_pmo_cost_breakdown
    from novomodelo_bridge.novomodelo.readers import (
        read_novomodelo_cost_breakdown,
        read_novomodelo_stage_costs,
    )

    _LOG.info(
        "Reading cost breakdowns (NEWAVE max stage_0based=%s)...", nw_max_stage_0based
    )
    return {
        "nw_costs": read_pmo_cost_breakdown(newave_dir),
        "novomodelo_costs": read_novomodelo_cost_breakdown(
            novomodelo_output_dir, max_stage_id=nw_max_stage_0based
        ),
        "novomodelo_stage_costs": _clamp_to_stage(
            read_novomodelo_stage_costs(novomodelo_output_dir), nw_max_stage_0based
        ),
    }


def _energy_balance_frames(
    case: NewaveCase,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return the Energy Balance tab's ``(nw_market, nw_net_load, nw_sin)`` frames.

    ``nw_net_load`` is the source model's deterministic net load (load - NCS
    from sistema.dat); the MEDIAS frames stay empty without result files.
    """
    from novomodelo_bridge.comparators.newave.readers import (
        read_medias_market,
        read_medias_sin,
        read_newave_net_load,
    )

    source_dir = case.files.directory
    nw_market = pl.DataFrame()
    nw_sin = pl.DataFrame()
    if source_dir.is_dir():
        nw_market = read_medias_market(source_dir)
        nw_sin = read_medias_sin(source_dir)
    nw_net_load = read_newave_net_load(case.files)
    return nw_market, nw_net_load, nw_sin


class _PerformanceFields(TypedDict):
    """The Performance tab's timing fields of
    :class:`~novomodelo_bridge.comparators.model.PercentileData`."""

    nw_tim_iterations: pl.DataFrame
    nw_tim_stages: dict[str, float]
    novomodelo_training_seconds: float
    novomodelo_iteration_timing: pl.DataFrame


def _performance_fields(
    newave_dir: Path, novomodelo_output_dir: Path
) -> _PerformanceFields:
    """Both models' wall-clock timings, per iteration and per phase."""
    from novomodelo_bridge.comparators.newave.readers import (
        read_newave_tim_iterations,
        read_newave_tim_stages,
    )
    from novomodelo_bridge.novomodelo.readers import (
        read_novomodelo_iteration_timing,
        read_novomodelo_training_duration,
    )

    return {
        "nw_tim_iterations": read_newave_tim_iterations(newave_dir),
        "nw_tim_stages": read_newave_tim_stages(newave_dir),
        "novomodelo_training_seconds": read_novomodelo_training_duration(
            novomodelo_output_dir
        ),
        "novomodelo_iteration_timing": read_novomodelo_iteration_timing(
            novomodelo_output_dir
        ),
    }


class _GenericConstraintFields(TypedDict):
    """The Constraints tab's ``gc_*`` fields of
    :class:`~novomodelo_bridge.comparators.model.PercentileData`."""

    gc_constraints: list[dict]
    gc_bounds: pl.DataFrame
    gc_lhs_newave: pl.DataFrame
    gc_lhs_novomodelo: pl.DataFrame


def _generic_constraint_fields(
    source_dir: Path,
    novomodelo_output_dir: Path,
    medias: _MediasComparison,
    aligned: NewaveAlignment,
) -> _GenericConstraintFields:
    """Both models' generic-constraint LHS (RE/AGRINT/VminOP) and their bounds.

    The Novomodelo case directory is one level above the simulation output dir
    (novomodelo_output_dir ends in ``output/``); the constraint definitions
    live in the case's ``constraints/``, their resolved coefficients and bounds
    in the run's ``generic_constraints/`` echo.
    """
    from novomodelo_bridge.comparators.constraints import (
        evaluate_lhs_novomodelo,
        stage_bounds_novomodelo,
    )
    from novomodelo_bridge.comparators.newave.constraints import evaluate_lhs_newave
    from novomodelo_bridge.novomodelo.readers import (
        read_novomodelo_resolved_generic_constraints,
    )

    novomodelo_case_dir = case_dir_for(novomodelo_output_dir)
    gc_resolved = read_novomodelo_resolved_generic_constraints(
        novomodelo_case_dir, novomodelo_output_dir
    )
    gc_constraints = gc_resolved.constraints
    if gc_constraints and source_dir.is_dir():
        _LOG.info(
            "Comparing %d generic constraints (RE/AGRINT/VminOP)...",
            len(gc_constraints),
        )
        gc_lhs_nw = evaluate_lhs_newave(
            gc_resolved,
            medias.nw_hydro,
            medias.nw_intercambio,
            aligned.hydros,
            aligned.lines,
            medias.nw_offset,
        )
        gc_lhs_cb = evaluate_lhs_novomodelo(gc_resolved, novomodelo_output_dir)
    else:
        gc_lhs_nw = pl.DataFrame()
        gc_lhs_cb = pl.DataFrame()
    return {
        "gc_constraints": gc_constraints,
        "gc_bounds": stage_bounds_novomodelo(gc_resolved, novomodelo_output_dir),
        "gc_lhs_newave": gc_lhs_nw,
        "gc_lhs_novomodelo": gc_lhs_cb,
    }


def _yyyy_mm(year_month: tuple[int, int]) -> str:
    year, month = year_month
    return f"{year:04d}-{month:02d}"


def study_horizon_record(case: NewaveCase) -> ComparedHorizon:
    """The record of the horizon *case* is compared on, beside its deck's."""
    horizon = case.horizon
    return ComparedHorizon(
        study_months=horizon.study_months,
        deck_study_months=horizon.deck_study_months,
        transition_month=_yyyy_mm(horizon.year_month(horizon.study_months)),
        deck_study_end_month=_yyyy_mm(
            horizon.year_month(horizon.deck_study_months - 1)
        ),
        post_study_months=horizon.pos_months,
        deck_post_study_months=horizon.deck_pos_months,
        case_end_month=_yyyy_mm(horizon.year_month(horizon.total_stages - 1)),
    )


def compare_results(
    case: NewaveCase,
    aligned: NewaveAlignment,
    novomodelo_output_dir: Path,
    tolerance: float = DEFAULT_TOLERANCE,
) -> ComparisonDataset:
    """Compare the source model output results against Novomodelo simulation means.

    Hydro and thermal plants and buses are paired by code, and lines by the
    buses at their ends; what only one side has is carried with its own values,
    outside the comparison.

    The percentile frames and raw rows live in the returned dataset's
    render-only metadata.

    Returns
    -------
    ComparisonDataset
        The validated canonical comparison dataset, its metadata holding the
        :func:`study_horizon_record` of *case*.

    Parameters
    ----------
    case:
        Parsed source model case (for names, cadastro, and locating pmo.dat).
    aligned:
        The deck's and the case's entities, paired by code.
    novomodelo_output_dir:
        Path to Novomodelo output directory.
    tolerance:
        The close band of each summary row's gap (see
        :mod:`novomodelo_bridge.core.agreement`).

    """
    from novomodelo_bridge.comparators.analyze import build_results_dataset
    from novomodelo_bridge.comparators.newave.operating_points import (
        compare_operating_points,
    )
    from novomodelo_bridge.comparators.newave.readers import read_pmo_convergence
    from novomodelo_bridge.comparators.operating_points import operating_point_fields
    from novomodelo_bridge.novomodelo.plant_bounds import read_novomodelo_plant_bounds
    from novomodelo_bridge.novomodelo.readers import (
        read_novomodelo_bus_aggregates,
        read_novomodelo_bus_percentiles,
        read_novomodelo_convergence,
        read_novomodelo_hydro_percentiles,
        read_novomodelo_line_percentiles,
        read_novomodelo_network_lines,
        read_novomodelo_spillage_energy,
        read_novomodelo_thermal_percentiles,
    )

    entities = _read_entity_metadata(case, novomodelo_output_dir, aligned.buses)
    reference_min_storage = {
        int(code): float(volume)
        for code, volume in case.hidr.cadastro["volume_minimo"].dropna().items()
    }

    # The source-model result files (MEDIAS-*.CSV, nwlistop-*.out) live directly
    # in the case directory (no saidas/ subfolder).
    source_dir = case.files.directory
    medias = _compare_medias(
        source_dir,
        novomodelo_output_dir,
        entities,
        aligned,
        reference_min_storage,
    )
    results = list(medias.results)

    nw_conv = read_pmo_convergence(case.files.directory)
    novomodelo_conv = read_novomodelo_convergence(novomodelo_output_dir)
    if not nw_conv.is_empty() and not novomodelo_conv.is_empty():
        _LOG.info("Comparing convergence data...")
        results.extend(_compare_convergence(nw_conv, novomodelo_conv))

    productivity_detail = _productivity_detail(
        case, aligned.hydros, novomodelo_output_dir
    )
    operating_points = compare_operating_points(
        case, aligned.hydros, novomodelo_output_dir
    )

    max_stage = medias.nw_max_stage_0based
    cost_fields = _overview_cost_fields(
        case.files.directory, novomodelo_output_dir, max_stage
    )
    plant_bounds = read_novomodelo_plant_bounds(novomodelo_output_dir)
    nw_hydro_slacks = _clamp_to_stage(medias.nw_hydro_slacks, max_stage)

    _LOG.info("Computing bus-level aggregates...")
    bus_aggregates = read_novomodelo_bus_aggregates(novomodelo_output_dir)
    nw_market, nw_net_load, nw_sin = _energy_balance_frames(case)

    _LOG.info("Computing Novomodelo percentile statistics...")
    hydro_pct = read_novomodelo_hydro_percentiles(novomodelo_output_dir)
    thermal_pct = read_novomodelo_thermal_percentiles(novomodelo_output_dir)
    bus_pct = read_novomodelo_bus_percentiles(novomodelo_output_dir)
    line_pct = read_novomodelo_line_percentiles(novomodelo_output_dir)
    line_bounds, line_meta = read_novomodelo_network_lines(novomodelo_output_dir)

    performance_fields = _performance_fields(
        case.files.directory, novomodelo_output_dir
    )
    constraint_fields = _generic_constraint_fields(
        source_dir, novomodelo_output_dir, medias, aligned
    )

    novomodelo_spill_energy = _clamp_to_stage(
        read_novomodelo_spillage_energy(novomodelo_output_dir), max_stage
    )
    if not nw_sin.is_empty() and not novomodelo_spill_energy.is_empty():
        _LOG.info("Comparing system spillage energy...")
        results.extend(_compare_system_spillage(nw_sin, novomodelo_spill_energy))

    pctiles = PercentileData(
        hydro=_truncate_to_stage(hydro_pct, max_stage),
        thermal=_truncate_to_stage(thermal_pct, max_stage),
        bus=_truncate_to_stage(bus_pct, max_stage),
        bus_aggregates=_truncate_to_stage(bus_aggregates, max_stage),
        nw_convergence=nw_conv,
        novomodelo_convergence=novomodelo_conv,
        nw_market=nw_market,
        nw_net_load=nw_net_load,
        nw_sin=nw_sin,
        novomodelo_hydro_means=_truncate_to_stage(medias.novomodelo_hydro, max_stage),
        novomodelo_thermal_means=_truncate_to_stage(
            medias.novomodelo_thermal, max_stage
        ),
        novomodelo_bus_meta=entities.novomodelo_bus_meta,
        novomodelo_hydro_meta=entities.novomodelo_hydro_meta,
        nw_bus_names=entities.nw_bus_names,
        nw_hydro_names=entities.nw_hydro_names,
        **cost_fields,
        novomodelo_hydro_bounds=_clamp_to_stage(plant_bounds.hydro, max_stage),
        novomodelo_thermal_bounds=_clamp_to_stage(plant_bounds.thermal, max_stage),
        nw_hydro_slacks=nw_hydro_slacks,
        nw_offset=medias.nw_offset,
        nw_max_stage=max_stage,
        novomodelo_spillage_energy=novomodelo_spill_energy,
        line=_truncate_to_stage(line_pct, max_stage),
        line_bounds=line_bounds,
        line_meta=line_meta,
        nw_line_means=medias.nw_intercambio,
        **performance_fields,
        **constraint_fields,
        productivity_detail=productivity_detail,
        **operating_point_fields(operating_points),
    )

    # NEWAVE's last stage bounds the case's values, as for every other frame.
    one_sided = [
        value
        for value in medias.one_sided
        if max_stage is None or value.stage <= max_stage
    ]

    _LOG.info("Results comparison: %d total comparisons", len(results))
    dataset = build_results_dataset(results, pctiles, tolerance, one_sided=one_sided)
    dataset.metadata[METADATA_KEY] = study_horizon_record(case).to_dict()
    return dataset
