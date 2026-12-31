"""Assemble the full HTML comparison report from results data.

Combines chart implementations and the HTML template into a single HTML file
that loads plotly.js from a CDN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from novomodelo_bridge.comparators import analyze
from novomodelo_bridge.comparators.charts import (
    _BALANCE_VARS,
    constraints_comparison_chart,
    convergence_chart,
    cost_breakdown_chart,
    cost_breakdown_table,
    fpha_detail_chart,
    fpha_metrics_table,
    fpha_slice_chart,
    fpha_split_table,
    future_cost_chart,
    hydro_aggregate_chart,
    hydro_per_bus_chart,
    hydro_slack_aggregate_chart,
    hydro_slack_per_bus_chart,
    immediate_cost_chart,
    line_summary_chart,
    net_of_penalties_table,
    novomodelo_aggregate_chart,
    other_costs_chart,
    overview_metrics,
    performance_fwd_bwd_split_chart,
    performance_iteration_chart,
    performance_metric_cards,
    productivity_blocks_table,
    productivity_comparison_scatter,
    productivity_per_stage_chart,
    ree_energy_chart,
    system_comparison_chart,
    system_per_bus_chart,
    thermal_cost_chart,
    thermal_generation_chart,
    tie_share_table,
)
from novomodelo_bridge.comparators.charts._shared import (
    _BAND_FILL,
    _BAND_LINE,
    _GAP_TABLE_JS,
    _REAL_SUBMARKET_ORDER,
    _build_interactive_detail_html,
    _enrich_with_percentiles,
    _plant_gap_table,
    band_polygon,
    mark_transition,
    one_sided_plant_table,
)
from novomodelo_bridge.comparators.charts.names import SOURCE_MODEL_NAMES, ChartNames
from novomodelo_bridge.comparators.charts.overview import (
    one_sided_overview_parts,
    study_horizon_parts,
)
from novomodelo_bridge.comparators.charts.system import one_sided_bus_table
from novomodelo_bridge.comparators.code_alignment import COMPARED, REFERENCE
from novomodelo_bridge.comparators.constraints import per_stage_bounds
from novomodelo_bridge.comparators.html_report import (
    COLOR_NEWAVE,
    COLOR_NOVOMODELO,
    build_comparison_html,
    chart_grid,
    section_title,
    wrap_chart,
)
from novomodelo_bridge.comparators.model import (
    ResultComparison,
    ResultsSummary,
    ResultVariableStats,
    SideValue,
)
from novomodelo_bridge.core.agreement import DEFAULT_TOLERANCE, Band
from novomodelo_bridge.core.compared_horizon import (
    ComparedHorizon,
    compared_horizon_of,
)
from novomodelo_bridge.core.pandas_utils import as_int
from novomodelo_bridge.core.summary_counts import footer_counts, summary_tolerance
from novomodelo_bridge.core.units import MEAN_MONTH_HOURS
from novomodelo_bridge.novomodelo.plant_bounds import (
    HYDRO_BOUND_COLUMNS,
    THERMAL_BOUND_COLUMNS,
)
from novomodelo_bridge.ui.html.plotly import plotly_div as _plotly_div

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from novomodelo_bridge.comparators.code_alignment import Side
    from novomodelo_bridge.comparators.dataset import ComparisonDataset


def _results_summary_from_dataset(dataset: ComparisonDataset) -> ResultsSummary:
    """Reconstruct a :class:`ResultsSummary` from the canonical dataset.

    Rebuilds the summary object that ``overview_metrics`` consumes straight from
    the already-computed ``dataset.summary`` rows (one
    :class:`ResultVariableStats` per ``(entity_type, variable)``) and the
    ``footer_counts`` metadata
    (``total`` + ``by_entity_type``), so no per-row statistic is recomputed. The
    per-variable ``mean_rel_diff`` / ``max_rel_diff`` fields aren't carried in
    ``SUMMARY_SCHEMA`` (and aren't read by ``overview_metrics``); they keep their
    dataclass defaults of ``0.0``.
    """
    total, by_entity_type = footer_counts(dataset.metadata)

    by_variable: dict[tuple[str, str], ResultVariableStats] = {}
    for row in dataset.summary.to_dicts():
        correlation = row["correlation"]
        gap = row["gap"]
        by_variable[(str(row["entity_type"]), str(row["variable"]))] = (
            ResultVariableStats(
                count=int(row["count"]),
                gap=None if gap is None else float(gap),
                band=Band(row["band"]),
                mean_abs_diff=float(row["mean_abs_diff"]),
                max_abs_diff=float(row["max_abs_diff"]),
                within_tol_rate=float(row["within_tol_rate"]),
                mean_smape=float(row["mean_smape"]),
                max_smape=float(row["max_smape"]),
                correlation=float(correlation) if correlation is not None else None,
            )
        )

    return ResultsSummary(
        total=total,
        by_entity_type=by_entity_type,
        by_variable=by_variable,
    )


def _aggregate_values(dataset: ComparisonDataset) -> list[SideValue]:
    """What the aggregate charts add to one side beside the paired rows."""
    return [*dataset.render.one_sided, *dataset.render.unmatched]


def _ordered_real_buses(
    bus_meta: dict[int, dict], nw_bus_names: dict[int, str]
) -> list[tuple[int, int, str]]:
    """The buses matched by name, as ``(source code, Novomodelo bus id, name)``;
    a bus whose id is the source code takes it over another of the same name.

    Real submarkets only, fixed order for a clean 2x2 (fictitious/transhipment
    buses — NEWAVE NOFICT*, DECOMP FC/IV — are excluded, never faceted).
    """
    novomodelo_name_to_id: dict[str, int] = {
        m["name"].strip().upper(): eid for eid, m in bus_meta.items()
    }
    matched: dict[int, tuple[int, str]] = {}
    for nw_code, raw_name in nw_bus_names.items():
        nw_name = raw_name.strip().upper()
        same_code = str(bus_meta.get(nw_code, {}).get("name", "")).strip().upper()
        cid = nw_code if same_code == nw_name else novomodelo_name_to_id.get(nw_name)
        if cid is not None:
            matched[nw_code] = (cid, nw_name)

    ordered_buses = []
    for bname in _REAL_SUBMARKET_ORDER:
        for nw_code, (cid, name) in matched.items():
            if name == bname:
                ordered_buses.append((nw_code, cid, name))
                break
    return ordered_buses


def build_energy_balance_tab(
    nw_market: pl.DataFrame,
    bus_agg: pl.DataFrame,
    bus_meta: dict[int, dict],
    nw_bus_names: dict[int, str],
    *,
    nw_net_load: pl.DataFrame | None = None,
    reference_label: str = "NEWAVE",
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None = None,
) -> str:
    """Build per-bus energy balance charts with p10/p90 bands.

    One 2x2 faceted chart per variable, with the source model mean + Novomodelo p10/p50/p90.
    """
    if bus_agg.is_empty() and nw_market.is_empty():
        return "<p>No energy balance data available.</p>"

    nw_offset = 0
    if not nw_market.is_empty():
        nw_offset = as_int(nw_market["stage"].min())

    # Merge the source model net load into nw_market if available.
    if nw_net_load is not None and not nw_net_load.is_empty():
        nw_market = pl.concat([nw_market, nw_net_load], how="diagonal_relaxed")
        if nw_offset == 0:
            nw_offset = as_int(nw_net_load["stage"].min())

    ordered_buses = _ordered_real_buses(bus_meta, nw_bus_names)
    if not ordered_buses:
        return "<p>No matching buses found.</p>"

    # Pre-index the source model data: {(nw_code, var_upper): {stage_0based: value}}
    nw_lookup: dict[tuple[int, str], dict[int, float]] = {}
    for row in nw_market.iter_rows(named=True):
        if row["value"] is None:
            continue
        code = int(row["newave_code"])
        stage = int(row["stage"]) - nw_offset
        var = str(row["variable"]).strip().upper()
        nw_lookup.setdefault((code, var), {})[stage] = float(row["value"])

    # Pre-index Novomodelo percentile data: {bus_id: {stage: row_dict}}
    novomodelo_lookup: dict[int, dict[int, dict]] = {}
    for row in bus_agg.iter_rows(named=True):
        bid = int(row["bus_id"])
        sid = int(row["stage_id"])
        novomodelo_lookup.setdefault(bid, {})[sid] = row

    parts: list[str] = []

    for display_label, nw_var, cb_var, unit in _BALANCE_VARS:
        p10_col = f"{cb_var}_p10"
        p50_col = f"{cb_var}_p50"
        p90_col = f"{cb_var}_p90"

        # Check if Novomodelo has this variable.
        has_novomodelo = not bus_agg.is_empty() and p50_col in bus_agg.columns
        has_newave = bool(nw_var)

        if not has_novomodelo and not has_newave:
            continue

        parts.append(section_title(display_label))
        charts: list[str] = []

        ncols = 2
        nrows = (len(ordered_buses) + 1) // ncols
        traces: list[dict] = []
        layout: dict = {"title": f"{display_label} ({unit})"}
        first = True

        for idx, (nw_code, cid, bname) in enumerate(ordered_buses):
            row_i = idx // ncols
            col_i = idx % ncols
            ax_idx = idx + 1

            xa = f"x{ax_idx}" if ax_idx > 1 else "x"
            ya = f"y{ax_idx}" if ax_idx > 1 else "y"

            # Fixed-stride domains (0.52/0.47/0.44) — intentionally NOT
            # facet_grid: its gap formula yields different col_w/row_h and
            # would drift this chart's golden.
            x0 = col_i * 0.52
            x1 = x0 + 0.47
            y1 = 1.0 - row_i * 0.52
            y0 = y1 - 0.44

            xa_key = f"xaxis{ax_idx}" if ax_idx > 1 else "xaxis"
            ya_key = f"yaxis{ax_idx}" if ax_idx > 1 else "yaxis"
            layout[xa_key] = {
                "domain": [round(x0, 3), round(x1, 3)],
                "title": "Stage" if row_i == nrows - 1 else "",
                "anchor": ya,
            }
            layout[ya_key] = {
                "domain": [round(y0, 3), round(y1, 3)],
                "title": bname,
                "anchor": xa,
            }

            # Determine stage range from Novomodelo data.
            bus_pct = novomodelo_lookup.get(cid, {})
            nw_data = nw_lookup.get((nw_code, nw_var), {}) if nw_var else {}
            all_stages = sorted(set(bus_pct.keys()) | set(nw_data.keys()))
            if not all_stages:
                continue

            # Novomodelo P10-P90 band.
            if has_novomodelo and bus_pct:
                # A null in a row is a bus without that kind of plant, so zero;
                # a stage without a row has no data.
                p10, p50, p90 = (
                    [
                        float(bus_pct[s].get(column) or 0) if s in bus_pct else None
                        for s in all_stages
                    ]
                    for column in (p10_col, p50_col, p90_col)
                )
                traces.append(
                    {
                        **band_polygon(all_stages, p10, p90),
                        "fill": "toself",
                        "fillcolor": _BAND_FILL,
                        "line": {"color": _BAND_LINE},
                        "name": f"{names.candidate} P10–P90",
                        "hoverinfo": "skip",
                        "type": "scatter",
                        "xaxis": xa,
                        "yaxis": ya,
                        "legendgroup": "band",
                        "showlegend": first,
                    }
                )
                traces.append(
                    {
                        "x": all_stages,
                        "y": p50,
                        "name": f"{names.candidate} Median",
                        "type": "scatter",
                        "mode": "lines",
                        "line": {"color": COLOR_NOVOMODELO, "width": 2},
                        "xaxis": xa,
                        "yaxis": ya,
                        "legendgroup": "cb",
                        "showlegend": first,
                    }
                )

            # The source model mean line.
            if has_newave and nw_data:
                nw_y = [nw_data.get(s) for s in all_stages]
                traces.append(
                    {
                        "x": all_stages,
                        "y": nw_y,
                        "name": reference_label,
                        "type": "scatter",
                        "mode": "lines",
                        "line": {"color": COLOR_NEWAVE, "width": 2},
                        "xaxis": xa,
                        "yaxis": ya,
                        "legendgroup": "nw",
                        "showlegend": first,
                    }
                )

            first = False

        if traces:
            mark_transition(layout, transition, names=names)
            charts.append(
                wrap_chart(_plotly_div(traces, layout, height=nrows * 300 + 80))
            )
            parts.append(chart_grid(charts, single=True))

    if not parts:
        return "<p>No energy balance data available.</p>"
    return "\n".join(parts)


def _hydro_variables(names: ChartNames) -> list[tuple[str, str]]:
    return [
        ("storage_final_hm3", "Storage (hm³)"),
        ("generation_mw", "Generation (MW)"),
        ("turbined_m3s", "Turbined (m³/s)"),
        ("productivity_mw_per_m3s", "Productivity = Gen / Turbined (MW per m³/s)"),
        ("spillage_m3s", "Spillage (m³/s)"),
        ("outflow_m3s", "Total Outflow (m³/s)"),
        ("incremental_inflow_m3s", "Incremental Inflow (m³/s)"),
        ("total_inflow_m3s", f"{names.total_inflow} (m³/s)"),
        ("evaporation_m3s", "Evaporation (m³/s)"),
        ("withdrawal_m3s", "Water Withdrawal (m³/s)"),
        ("water_value_per_hm3", "Water Value (R$/hm³)"),
    ]


# Novomodelo-only per-plant variables (no per-plant equivalent in the source model).
#
# Withdrawal-slack ``pos``/``neg`` labels follow the source model's convention,
# the *inverse* of Novomodelo's column-name convention: Novomodelo's
# ``water_withdrawal_violation_pos_m3s`` is the physical equivalent of the source
# model's ``VIOL_NEG_VRETIRUH`` and vice versa. ``_NW_HYDRO_SLACK_VARS`` in
# ``results.py`` is swapped to match, so each panel pairs the right Novomodelo column
# with the right source-model series under a source-model-style label.
# Evaporation slacks share the source model's convention, so no swap is needed.
_HYDRO_NOVOMODELO_ONLY_VARIABLES = [
    ("stored_energy_initial_mwh", "Stored Energy Initial (MWh)"),
    ("stored_energy_final_mwh", "Stored Energy Final (MWh)"),
    ("incremental_inflow_energy_mw", "Natural Inflow Energy (MW)"),
    ("water_withdrawal_violation_neg_m3s", "Withdrawal Slack Pos (m³/s)"),
    ("water_withdrawal_violation_pos_m3s", "Withdrawal Slack Neg (m³/s)"),
    ("inflow_nonnegativity_slack_m3s", "Inflow Non-Negativity Slack (m³/s)"),
]

# Plant Explorer series drawn beside the paired panels, Novomodelo-only. Each is
# written only when the means frame has a non-null value of it: the reader
# null-fills a column the run lacks, so the column's presence proves nothing.
_HYDRO_ADDED_VARIABLES = [
    ("diverted_outflow_m3s", "Diverted Outflow (m³/s)"),
    ("diverted_inflow_m3s", "Diverted Inflow (m³/s)"),
    ("pumped_out_m3s", "Pumped Out (m³/s)"),
    ("pumped_in_m3s", "Pumped In (m³/s)"),
    ("equivalent_productivity_mw_per_m3s", "Equivalent Productivity (MW/(m³/s))"),
    ("evaporation_violation_pos_m3s", "Evaporation Slack Pos (m³/s)"),
    ("evaporation_violation_neg_m3s", "Evaporation Slack Neg (m³/s)"),
    ("turbined_slack_m3s", "Turbined Minimum Slack (m³/s)"),
    ("outflow_slack_below_m3s", "Outflow Minimum Slack (m³/s)"),
]
_THERMAL_ADDED_VARIABLES = [
    ("generation_cost", "Dispatch Cost (R$)"),
    ("generation_mwh", "Generation Energy (MWh)"),
]

_NW_WITHDRAWAL_SLACK_VARS = (
    "water_withdrawal_violation_pos_m3s",
    "water_withdrawal_violation_neg_m3s",
)

type _PlantKey = tuple[str, int]
type _PlantComparisons = dict[str, dict[int, tuple[float, float]]]
type _EntityStageIndex = dict[int, dict[str, dict[int, float]]]
# (code, name, side) of a plant only one side has, and its variable -> stage -> value.
type _SideKey = tuple[int, str, Side]
type _SideValues = dict[str, dict[int, float]]


@dataclass(frozen=True)
class _HydroPlantOverlays:
    """Per-``novomodelo_id`` side data layered onto each hydro plant's charts."""

    # novomodelo_id -> {var: {stage: value}} for novomodelo-only variables.
    novomodelo_series: _EntityStageIndex
    # novomodelo_id -> {var: {stage_id: nw_value}} for the two withdrawal slacks. Drives the
    # source model line on the matching novomodelo-only chart panels.
    nw_slacks: _EntityStageIndex
    # novomodelo_id -> bound column -> {stage: value}, the bounded cells of the
    # plant bounds.
    bounds: _EntityStageIndex


def _index_by_entity_stage(
    frame: pl.DataFrame | None, columns: Sequence[str] | None = None
) -> _EntityStageIndex:
    """Index a per-(entity_id, stage_id) frame as entity -> column -> stage -> value.

    ``columns`` defaults to every column besides the two keys; columns absent
    from ``frame`` and null cells are skipped.
    """
    index: _EntityStageIndex = {}
    if frame is None or frame.is_empty():
        return index
    if columns is None:
        columns = [c for c in frame.columns if c not in ("entity_id", "stage_id")]
    present = [c for c in columns if c in frame.columns]
    for row in frame.iter_rows(named=True):
        eid = int(row["entity_id"])
        sid = int(row["stage_id"])
        by_column = index.setdefault(eid, {})
        for col in present:
            val = row[col]
            if val is None:
                continue
            by_column.setdefault(col, {})[sid] = float(val)
    return index


def _panels_with_values(
    series: _EntityStageIndex, panels: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    return [
        (key, label)
        for key, label in panels
        if any(key in by_column for by_column in series.values())
    ]


def _group_plant_results(
    results: list[ResultComparison], entity_type: str
) -> tuple[dict[_PlantKey, _PlantComparisons], dict[_PlantKey, int]]:
    plants: dict[_PlantKey, _PlantComparisons] = {}
    novomodelo_ids: dict[_PlantKey, int] = {}
    for r in results:
        if r.entity_type != entity_type:
            continue
        key = (r.entity_name, r.newave_code)
        plants.setdefault(key, {}).setdefault(r.variable, {})[r.stage] = (
            r.newave_value,
            r.novomodelo_value,
        )
        novomodelo_ids[key] = r.novomodelo_id
    return plants, novomodelo_ids


def _comparison_series(
    var_data: _PlantComparisons, variables: list[tuple[str, str]]
) -> dict[str, list]:
    series: dict[str, list] = {}
    for var_key, _var_label in variables:
        stage_data = var_data.get(var_key, {})
        stages = sorted(stage_data.keys())
        series[f"{var_key}_stages"] = stages
        series[f"{var_key}_nw"] = [stage_data[s][0] for s in stages]
        series[f"{var_key}_cb"] = [stage_data[s][1] for s in stages]
    return series


def _novomodelo_only_series(
    variables: list[tuple[str, str]],
    novomodelo_series: dict[str, dict[int, float]],
    nw_slacks: dict[str, dict[int, float]],
) -> dict[str, list]:
    series: dict[str, list] = {}
    for var_key, _var_label in variables:
        stage_data_co = novomodelo_series.get(var_key, {})
        stages = sorted(stage_data_co.keys())
        series[f"{var_key}_stages"] = stages
        nw_stage_map = nw_slacks.get(var_key)
        if nw_stage_map:
            series[f"{var_key}_nw"] = [
                round(nw_stage_map.get(s, 0.0), 2) for s in stages
            ]
        else:
            series[f"{var_key}_nw"] = []
        series[f"{var_key}_cb"] = [round(stage_data_co[s], 2) for s in stages]
    return series


def _bound_lines(
    entry: dict,
    bounds: dict[str, dict[int, float]],
    columns: Mapping[str, tuple[str, str]],
) -> dict[str, list[float | None]]:
    """``{var}_bound_min`` and ``{var}_bound_max`` of one plant along each
    panel's ``{var}_stages``, for the variables of *columns*.

    A stage whose side is unbounded, or without a row, is null: a gap in the
    line. A side null at every stage has no array.
    """
    lines: dict[str, list[float | None]] = {}
    for var_key, pair in columns.items():
        var_stages = entry.get(f"{var_key}_stages", [])
        for side, column in zip(("min", "max"), pair, strict=True):
            by_stage = bounds.get(column, {})
            series = [by_stage.get(s) for s in var_stages]
            if any(value is not None for value in series):
                lines[f"{var_key}_bound_{side}"] = [
                    None if value is None else round(value, 4) for value in series
                ]
    return lines


def _hydro_plant_entry(
    name: str,
    nw_code: int,
    novomodelo_id: int,
    var_data: _PlantComparisons,
    overlays: _HydroPlantOverlays,
    variables: list[tuple[str, str]],
    novomodelo_only: list[tuple[str, str]],
) -> dict:
    entry: dict = {
        "name": name,
        "code": nw_code,
        "novomodelo_id": novomodelo_id,
    }
    entry.update(_comparison_series(var_data, variables))
    novomodelo_series = overlays.novomodelo_series.get(novomodelo_id, {})
    entry.update(
        _novomodelo_only_series(
            novomodelo_only,
            novomodelo_series,
            overlays.nw_slacks.get(novomodelo_id, {}),
        )
    )
    entry.update(
        _bound_lines(entry, overlays.bounds.get(novomodelo_id, {}), HYDRO_BOUND_COLUMNS)
    )
    return entry


def _one_sided_plants(
    one_sided: Sequence[SideValue],
    entity_type: str,
    paired_codes: Collection[int],
) -> dict[_SideKey, _SideValues]:
    plants: dict[_SideKey, _SideValues] = {}
    for v in one_sided:
        if v.entity_type != entity_type:
            continue
        if v.entity_id in paired_codes:
            msg = f"{entity_type} {v.entity_id} is both paired and on one side"
            raise ValueError(msg)
        by_variable = plants.setdefault((v.entity_id, v.entity_name, v.side), {})
        by_variable.setdefault(v.variable, {})[v.stage] = v.value
    return plants


def _one_sided_series(
    values: _SideValues, variables: list[tuple[str, str]], side: Side
) -> dict[str, list]:
    present, absent = ("nw", "cb") if side == REFERENCE else ("cb", "nw")
    series: dict[str, list] = {}
    for var_key, _var_label in variables:
        stage_data = values.get(var_key, {})
        stages = sorted(stage_data)
        series[f"{var_key}_stages"] = stages
        series[f"{var_key}_{present}"] = [stage_data[s] for s in stages]
        series[f"{var_key}_{absent}"] = []
    return series


def _one_sided_entries(
    plants: dict[_SideKey, _SideValues],
    variables: list[tuple[str, str]],
    novomodelo_only: list[tuple[str, str]],
    novomodelo_series: _EntityStageIndex,
    bounds: _EntityStageIndex,
    bound_columns: Mapping[str, tuple[str, str]],
) -> dict[str, dict]:
    """The ``js_plants`` entries of the plants only one side has.

    The case's own series and bounds reach a compared-side plant only: a
    reference-side plant has no id in the case, so its ``novomodelo_id`` is -1.
    """
    entries: dict[str, dict] = {}
    for (code, name, side), values in sorted(plants.items()):
        novomodelo_id = code if side == COMPARED else -1
        entry: dict = {
            "name": name,
            "code": code,
            "novomodelo_id": novomodelo_id,
            "side": side,
        }
        entry.update(_one_sided_series(values, variables, side))
        entry.update(
            _novomodelo_only_series(
                novomodelo_only, novomodelo_series.get(novomodelo_id, {}), {}
            )
        )
        entry.update(_bound_lines(entry, bounds.get(novomodelo_id, {}), bound_columns))
        entries[f"{code}_{name}"] = entry
    return entries


def _plant_tables(gap_table: str, one_sided_table: str) -> str:
    """The tables above a detail tab's dropdown. The gap table carries the
    row-click script; without one it is added for the one-sided table."""
    if one_sided_table and not gap_table:
        one_sided_table += f"<script>{_GAP_TABLE_JS}</script>"
    tables = gap_table + one_sided_table
    return f'<div style="margin-bottom:32px">{tables}</div>' if tables else ""


def build_hydro_detail_tab(
    results: list[ResultComparison],
    pct_df: pl.DataFrame | None = None,
    novomodelo_hydro: pl.DataFrame | None = None,
    novomodelo_hydro_bounds: pl.DataFrame | None = None,
    nw_hydro_slacks: pl.DataFrame | None = None,
    reference_label: str = "NEWAVE",
    masked_hydro: pl.DataFrame | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None = None,
    one_sided: Sequence[SideValue] = (),
) -> str:
    """Build interactive per-plant hydro detail with JS dropdown.

    Comparison variables (the source model + Novomodelo) are populated from ``results``.
    Novomodelo-only variables (EARM, ENA, plus the three operational slacks:
    withdrawal pos/neg and inflow non-negativity) are populated from
    ``novomodelo_hydro`` if provided — these display only the Novomodelo line and
    band.

    When ``novomodelo_hydro_bounds`` (the hydro frame of
    :func:`~novomodelo_bridge.novomodelo.plant_bounds.read_novomodelo_plant_bounds`)
    is supplied, each bound of a plant is drawn as a dashed reference line on
    the chart of the variable it bounds, with a gap at a stage where the side
    is unbounded.

    When ``nw_hydro_slacks`` is supplied, the source model ``VIOL_POS_VRETIRUH`` /
    ``VIOL_NEG_VRETIRUH`` series (converted to m³/s) are rendered as a source-model line
    on the two withdrawal-slack panels alongside the existing Novomodelo Mean + p10/p90 band.
    The inflow-non-negativity slack stays Novomodelo-only because the source model has no
    direct counterpart.

    The Plant Explorer's series (diverted and pumped flows, equivalent
    productivity, the evaporation and minimum-flow slacks) follow as further
    Novomodelo-only panels with their own p10 to p90 band and no source-model
    line. Each is drawn only when ``novomodelo_hydro`` has a non-null value of
    it for some plant, and a plant without one has the chart cleared.

    When ``masked_hydro`` is non-empty, the per-plant gap table takes the
    variables it carries from it (averaged over the points that are not ties)
    and says so in its caption; the charts keep every point. *tolerance* sets
    the bands of that table.

    Each hydro plant of *one_sided* joins the dropdown with its own side's
    series and stays out of the gap table.
    """
    plants, novomodelo_ids = _group_plant_results(results, "hydro")
    lone = _one_sided_plants(one_sided, "hydro", novomodelo_ids.values())
    if not plants and not lone:
        return "<p>No hydro data available.</p>"

    novomodelo_series = _index_by_entity_stage(
        novomodelo_hydro,
        [v for v, _ in _HYDRO_NOVOMODELO_ONLY_VARIABLES + _HYDRO_ADDED_VARIABLES],
    )
    added = _panels_with_values(novomodelo_series, _HYDRO_ADDED_VARIABLES)
    novomodelo_only = _HYDRO_NOVOMODELO_ONLY_VARIABLES + added
    overlays = _HydroPlantOverlays(
        novomodelo_series=novomodelo_series,
        nw_slacks=_index_by_entity_stage(nw_hydro_slacks, _NW_WITHDRAWAL_SLACK_VARS),
        bounds=_index_by_entity_stage(novomodelo_hydro_bounds),
    )

    hydro_vars = _hydro_variables(names)
    js_plants: dict[str, dict] = {}
    for (name, nw_code), var_data in sorted(plants.items()):
        cid = novomodelo_ids.get((name, nw_code), -1)
        js_plants[f"{nw_code}_{name}"] = _hydro_plant_entry(
            name, nw_code, cid, var_data, overlays, hydro_vars, novomodelo_only
        )
    js_plants.update(
        _one_sided_entries(
            lone,
            hydro_vars,
            novomodelo_only,
            overlays.novomodelo_series,
            overlays.bounds,
            HYDRO_BOUND_COLUMNS,
        )
    )

    all_vars = hydro_vars + novomodelo_only
    _enrich_with_percentiles(js_plants, all_vars, pct_df)

    if masked_hydro is not None and not masked_hydro.is_empty():
        summary_table = _plant_gap_table(
            analyze.with_masked_hydro_rows(results, masked_hydro),
            "hydro",
            hydro_vars,
            "hydro",
            tolerance,
            reference_label,
            note=(
                "Generation, turbined flow, productivity, spillage and outflow "
                "are averaged over the points that are not ties (see the "
                "Productivity tab); the other columns use every point"
            ),
            names=names,
        )
    else:
        summary_table = _plant_gap_table(
            results,
            "hydro",
            hydro_vars,
            "hydro",
            tolerance,
            reference_label,
            names=names,
        )
    detail_html = _build_interactive_detail_html(
        js_plants,
        all_vars,
        "hydro",
        "Hydro Plant",
        reference_label,
        names=names,
        transition=transition,
        optional=frozenset(key for key, _ in added),
    )
    lone_table = one_sided_plant_table(
        list(lone), "hydro", "hydro", reference_label, names=names
    )
    return _plant_tables(summary_table, lone_table) + detail_html


def build_thermal_detail_tab(
    results: list[ResultComparison],
    pct_df: pl.DataFrame | None = None,
    reference_label: str = "NEWAVE",
    tolerance: float = DEFAULT_TOLERANCE,
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None = None,
    novomodelo_thermal: pl.DataFrame | None = None,
    novomodelo_thermal_bounds: pl.DataFrame | None = None,
    one_sided: Sequence[SideValue] = (),
) -> str:
    """Build interactive per-plant thermal detail with JS dropdown; *tolerance*
    sets the bands of its per-plant gap table, which keeps Generation only.

    *novomodelo_thermal_bounds* (the thermal frame of
    :func:`~novomodelo_bridge.novomodelo.plant_bounds.read_novomodelo_plant_bounds`)
    draws each generation bound of a plant as a dashed reference line, with a
    gap at a stage where the side is unbounded.

    The Plant Explorer's dispatch cost and generation energy follow Generation
    as Novomodelo-only panels with their own p10 to p90 band and no
    source-model line. Each is drawn only when *novomodelo_thermal* has a
    non-null value of it for some plant, and a plant without one has the chart
    cleared.

    Each thermal plant of *one_sided* joins the dropdown with its own side's
    series and stays out of the gap table.
    """
    plants, novomodelo_ids = _group_plant_results(results, "thermal")
    lone = _one_sided_plants(one_sided, "thermal", novomodelo_ids.values())
    if not plants and not lone:
        return "<p>No thermal data available.</p>"

    thermal_vars = [("generation_mw", "Generation (MW)")]
    novomodelo_series = _index_by_entity_stage(
        novomodelo_thermal, [v for v, _ in _THERMAL_ADDED_VARIABLES]
    )
    added = _panels_with_values(novomodelo_series, _THERMAL_ADDED_VARIABLES)
    bounds = _index_by_entity_stage(novomodelo_thermal_bounds)

    js_plants: dict[str, dict] = {}
    for (name, nw_code), var_data in sorted(plants.items()):
        pid = f"{nw_code}_{name}"
        entry: dict = {
            "name": name,
            "code": nw_code,
            "novomodelo_id": novomodelo_ids.get((name, nw_code), -1),
        }
        entry.update(_comparison_series(var_data, thermal_vars))
        entry.update(
            _novomodelo_only_series(
                added, novomodelo_series.get(entry["novomodelo_id"], {}), {}
            )
        )
        entry.update(
            _bound_lines(
                entry, bounds.get(entry["novomodelo_id"], {}), THERMAL_BOUND_COLUMNS
            )
        )
        js_plants[pid] = entry
    js_plants.update(
        _one_sided_entries(
            lone,
            thermal_vars,
            added,
            novomodelo_series,
            bounds,
            THERMAL_BOUND_COLUMNS,
        )
    )

    detail_vars = thermal_vars + added
    _enrich_with_percentiles(js_plants, detail_vars, pct_df)

    summary_table = _plant_gap_table(
        results,
        "thermal",
        thermal_vars,
        "thermal",
        tolerance,
        reference_label,
        names=names,
    )
    detail_html = _build_interactive_detail_html(
        js_plants,
        detail_vars,
        "thermal",
        "Thermal Plant",
        reference_label,
        names=names,
        transition=transition,
        optional=frozenset(key for key, _ in added),
    )
    lone_table = one_sided_plant_table(
        list(lone), "thermal", "thermal", reference_label, names=names
    )
    return _plant_tables(summary_table, lone_table) + detail_html


def _full_width_chart(chart_html: str) -> str:
    return chart_grid([wrap_chart(chart_html)], single=True)


def _build_overview_tab(
    dataset: ComparisonDataset,
    summary: ResultsSummary,
    reference_label: str,
    *,
    names: ChartNames,
    transition: ComparedHorizon | None,
) -> str:
    nw_costs = dataset.render.nw_costs
    novomodelo_costs = dataset.render.novomodelo_costs
    nw_sin = dataset.render.nw_sin
    novomodelo_stage_costs = dataset.render.novomodelo_stage_costs
    nw_offset = dataset.render.nw_offset
    nw_conv = dataset.render.nw_convergence
    cb_conv = dataset.render.novomodelo_convergence
    parts = [
        *study_horizon_parts(transition, reference_label, names=names),
        *one_sided_overview_parts(dataset.render.one_sided),
        overview_metrics(
            summary, nw_costs, novomodelo_costs, reference_label, names=names
        ),
        section_title("Cost Breakdown"),
        chart_grid(
            [
                wrap_chart(
                    cost_breakdown_chart(
                        nw_costs, novomodelo_costs, reference_label, names=names
                    )
                ),
                wrap_chart(
                    cost_breakdown_table(
                        nw_costs,
                        novomodelo_costs,
                        reference_label,
                        dataset.render.gnl_delivered,
                        names=names,
                    )
                ),
            ],
        ),
        section_title("Per-Stage Cost"),
        # Two side-by-side charts — immediate and future cost have very
        # different scales (one is per-stage operating cost, the other is a
        # cumulative future expectation), so we don't share an axis.
        chart_grid(
            [
                wrap_chart(
                    immediate_cost_chart(
                        nw_sin,
                        novomodelo_stage_costs,
                        nw_offset,
                        reference_label,
                        names=names,
                        transition=transition,
                    )
                ),
                wrap_chart(
                    future_cost_chart(
                        nw_sin,
                        novomodelo_stage_costs,
                        nw_offset,
                        reference_label,
                        names=names,
                        transition=transition,
                    )
                ),
            ],
        ),
        # Thermal-only (CTERM, live on both sides) and the non-thermal remainder (COPER −
        # CTERM) — the latter goes negative for the source model in the post-study because
        # COPER is frozen at the last study value while CTERM stays live.
        chart_grid(
            [
                wrap_chart(
                    thermal_cost_chart(
                        nw_sin,
                        novomodelo_stage_costs,
                        nw_offset,
                        reference_label,
                        names=names,
                        transition=transition,
                    )
                ),
                wrap_chart(
                    other_costs_chart(
                        nw_sin,
                        novomodelo_stage_costs,
                        nw_offset,
                        reference_label,
                        names=names,
                        transition=transition,
                    )
                ),
            ],
        ),
        section_title("Convergence"),
        _full_width_chart(
            convergence_chart(nw_conv, cb_conv, reference_label, names=names)
        ),
    ]
    net_table = net_of_penalties_table(
        nw_conv, cb_conv, nw_costs, novomodelo_costs, reference_label, names=names
    )
    if net_table:
        parts.append(_full_width_chart(net_table))
    return "\n".join(parts)


def _build_system_tab(
    dataset: ComparisonDataset,
    reference_label: str,
    *,
    names: ChartNames,
    transition: ComparedHorizon | None,
) -> str:
    results = dataset.render.results
    bus_pct = dataset.render.bus
    lone_buses = {
        (v.entity_id, v.entity_name, v.side)
        for v in dataset.render.one_sided
        if v.entity_type == "bus"
    }
    bus_table = one_sided_bus_table(list(lone_buses), reference_label, names=names)
    return "\n".join(
        [
            section_title("Spot Price by Bus"),
            _full_width_chart(
                system_per_bus_chart(
                    results,
                    "spot_price",
                    f"{names.spot_price_title} by Bus",
                    bus_pct,
                    reference_label,
                    names=names,
                    transition=transition,
                    one_sided=dataset.render.one_sided,
                )
            ),
            section_title("Deficit"),
            _full_width_chart(
                system_comparison_chart(
                    results,
                    "deficit_mw",
                    "Deficit",
                    bus_pct,
                    reference_label,
                    names=names,
                    transition=transition,
                    one_sided=_aggregate_values(dataset),
                )
            ),
            section_title("Net Import by Bus"),
            _full_width_chart(
                system_per_bus_chart(
                    results,
                    "net_import_mw",
                    "Net Import by Bus (MW)",
                    bus_pct,
                    reference_label,
                    names=names,
                    transition=transition,
                    one_sided=dataset.render.one_sided,
                )
            ),
            *([bus_table] if bus_table else []),
        ]
    )


def _system_energy_charts(
    dataset: ComparisonDataset,
    earm_title: str,
    ena_title: str,
    reference_label: str,
    *,
    names: ChartNames,
    transition: ComparedHorizon | None,
) -> list[str]:
    # System-level EARM and ENA (Novomodelo per-hydro aggregate vs the source model SIN). The
    # source model EARMF is in MWmes over NEWAVE's mean month (MEAN_MONTH_HOURS), which
    # DECOMP also uses; ENA is already in MW (mean power) on both sides.
    novomodelo_hydro_means = dataset.render.novomodelo_hydro_means
    hydro_pct = dataset.render.hydro
    nw_sin = dataset.render.nw_sin
    nw_offset = dataset.render.nw_offset
    return [
        wrap_chart(
            novomodelo_aggregate_chart(
                novomodelo_hydro_means,
                "stored_energy_final_mwh",
                earm_title,
                "MWh",
                hydro_pct,
                nw_sin=nw_sin,
                nw_variable="EARMF",
                nw_factor=MEAN_MONTH_HOURS,
                nw_offset=nw_offset,
                reference_label=reference_label,
                names=names,
                transition=transition,
            )
        ),
        wrap_chart(
            novomodelo_aggregate_chart(
                novomodelo_hydro_means,
                "incremental_inflow_energy_mw",
                ena_title,
                "MW",
                hydro_pct,
                nw_sin=nw_sin,
                nw_variable="ENA",
                nw_factor=1.0,
                nw_offset=nw_offset,
                reference_label=reference_label,
                names=names,
                transition=transition,
            )
        ),
    ]


def _build_balance_tab(
    dataset: ComparisonDataset,
    reference_label: str,
    *,
    names: ChartNames,
    transition: ComparedHorizon | None,
) -> str:
    balance_html = build_energy_balance_tab(
        dataset.render.nw_market,
        dataset.render.bus_aggregates,
        dataset.render.novomodelo_bus_meta,
        dataset.render.nw_bus_names,
        nw_net_load=dataset.render.nw_net_load,
        reference_label=reference_label,
        names=names,
        transition=transition,
    )
    energy_balance_extra: list[str] = []
    if not dataset.render.novomodelo_hydro_means.is_empty():
        energy_balance_extra.append(
            section_title(
                "System Energy"
                + names.tag(names.stored_energy_code, names.inflow_energy_code)
            )
        )
        energy_balance_extra.append(
            chart_grid(
                _system_energy_charts(
                    dataset,
                    "System Stored Energy" + names.tag(names.stored_energy_code),
                    "System Natural Inflow Energy"
                    + names.tag(names.inflow_energy_code),
                    reference_label,
                    names=names,
                    transition=transition,
                )
            )
        )
    # REE energy rollup (additive; absent for `compare newave` datasets, which
    # never carry `entity_type == "ree"` rows).
    results = dataset.render.results
    if any(r.entity_type == "ree" for r in results):
        energy_balance_extra.append(
            section_title(
                "REE Energy"
                + names.tag(names.inflow_energy_code, names.stored_energy_code)
            )
        )
        energy_balance_extra.append(
            chart_grid(
                [
                    wrap_chart(
                        ree_energy_chart(
                            results,
                            "ena_mwmes",
                            "REE Natural Inflow Energy"
                            + names.tag(names.inflow_energy_code),
                            reference_label,
                            names=names,
                            transition=transition,
                        )
                    ),
                    wrap_chart(
                        ree_energy_chart(
                            results,
                            "earm_final_mwmes",
                            "REE Stored Energy" + names.tag(names.stored_energy_code),
                            reference_label,
                            names=names,
                            transition=transition,
                        )
                    ),
                ]
            )
        )
    return balance_html + "\n" + "\n".join(energy_balance_extra)


def _build_network_tab(
    dataset: ComparisonDataset,
    reference_label: str,
    *,
    names: ChartNames,
    transition: ComparedHorizon | None,
) -> str:
    return "\n".join(
        [
            section_title("Line Net Flow"),
            _full_width_chart(
                line_summary_chart(
                    dataset.render.results,
                    dataset.render.line,
                    dataset.render.line_bounds,
                    dataset.render.line_meta,
                    reference_label,
                    names=names,
                    transition=transition,
                    one_sided=dataset.render.one_sided,
                )
            ),
        ]
    )


def _build_constraints_tab(
    dataset: ComparisonDataset,
    reference_label: str,
    *,
    names: ChartNames,
    transition: ComparedHorizon | None,
) -> str:
    # Both LHS sides and the bound are hours-weighted stage values (see
    # `evaluate_lhs_novomodelo` and `stage_bounds_novomodelo`).
    gc_lhs_nw = dataset.render.gc_lhs_newave
    gc_lhs_cb = dataset.render.gc_lhs_novomodelo
    gc_max_stage = dataset.render.nw_max_stage
    bound_lookup = per_stage_bounds(dataset.render.gc_bounds, max_stage=gc_max_stage)
    if gc_max_stage is not None:
        gc_lhs_nw = (
            gc_lhs_nw.filter(pl.col("stage_id") <= gc_max_stage)
            if not gc_lhs_nw.is_empty()
            else gc_lhs_nw
        )
        gc_lhs_cb = (
            gc_lhs_cb.filter(pl.col("stage_id") <= gc_max_stage)
            if not gc_lhs_cb.is_empty()
            else gc_lhs_cb
        )
    return "\n".join(
        [
            section_title("Generic Constraints — LHS vs Bound"),
            _full_width_chart(
                constraints_comparison_chart(
                    dataset.render.gc_constraints,
                    gc_lhs_nw,
                    gc_lhs_cb,
                    bound_lookup,
                    reference_label,
                    names=names,
                    transition=transition,
                )
            ),
        ]
    )


def _hydro_slack_sections(
    dataset: ComparisonDataset,
    reference_label: str,
    *,
    names: ChartNames,
    transition: ComparedHorizon | None,
) -> list[str]:
    # Slack variables: same per-bus + SIN-total treatment as the operational
    # variables above, but driven by the per-(entity_id, stage_id) Novomodelo frame and the
    # source model slack frame (no ResultComparison rows exist for slacks).  The inflow
    # non-negativity slack has no source-model counterpart, so its the source model
    # source is passed as None — the chart still renders the Novomodelo Mean + p10/p90 band,
    # just without an overlaid the source model line.
    novomodelo_hydro_means = dataset.render.novomodelo_hydro_means
    nw_hydro_slacks = dataset.render.nw_hydro_slacks
    hydro_pct = dataset.render.hydro
    # Withdrawal pos/neg are SWAPPED to follow the source model's sign convention; the
    # ``_NW_HYDRO_SLACK_VARS`` mapping in ``results.py`` is correspondingly swapped so
    # each panel pairs the right Novomodelo column with the right The source model series.
    # Evaporation pos/neg already share the source model's convention.
    slack_specs: list[tuple[str, str, bool]] = [
        ("water_withdrawal_violation_neg_m3s", "Withdrawal Slack Pos (m³/s)", True),
        ("water_withdrawal_violation_pos_m3s", "Withdrawal Slack Neg (m³/s)", True),
        ("evaporation_violation_pos_m3s", "Evaporation Slack Pos (m³/s)", True),
        ("evaporation_violation_neg_m3s", "Evaporation Slack Neg (m³/s)", True),
        ("inflow_nonnegativity_slack_m3s", "Inflow Non-Negativity Slack (m³/s)", False),
    ]
    parts: list[str] = []
    for var, slack_title, has_newave in slack_specs:
        parts.append(section_title(slack_title + " by Bus"))
        parts.append(
            _full_width_chart(
                hydro_slack_per_bus_chart(
                    novomodelo_hydro_means,
                    nw_hydro_slacks if has_newave else None,
                    var,
                    slack_title + " by Bus",
                    hydro_pct,
                    dataset.render.novomodelo_hydro_meta,
                    dataset.render.novomodelo_bus_meta,
                    reference_label=reference_label,
                    names=names,
                    transition=transition,
                    one_sided=dataset.render.one_sided,
                )
            )
        )

    parts.append(section_title("Hydro Slacks" + names.tag(names.system_code)))
    slack_sin_charts = [
        wrap_chart(
            hydro_slack_aggregate_chart(
                novomodelo_hydro_means,
                nw_hydro_slacks if has_newave else None,
                var,
                slack_title,
                hydro_pct,
                reference_label=reference_label,
                names=names,
                transition=transition,
            )
        )
        for var, slack_title, has_newave in slack_specs
    ]
    parts.append(chart_grid(slack_sin_charts))
    return parts


def _build_hydro_operation_tab(
    dataset: ComparisonDataset,
    reference_label: str,
    *,
    names: ChartNames,
    transition: ComparedHorizon | None,
) -> str:
    results = dataset.render.results
    hydro_pct = dataset.render.hydro

    hydro_parts: list[str] = []
    for var, title in [
        ("storage_final_hm3", "Storage by Bus (hm³)"),
        ("generation_mw", "Hydro Generation by Bus (MW)"),
        ("spillage_m3s", "Spillage by Bus (m³/s)"),
        ("turbined_m3s", "Turbined by Bus (m³/s)"),
        ("incremental_inflow_m3s", "Inflow by Bus (m³/s)"),
        ("water_value_per_hm3", "Water Value by Bus (R$/hm³)"),
    ]:
        hydro_parts.append(section_title(title))
        hydro_parts.append(
            _full_width_chart(
                hydro_per_bus_chart(
                    results,
                    var,
                    title,
                    hydro_pct,
                    dataset.render.novomodelo_hydro_meta,
                    dataset.render.novomodelo_bus_meta,
                    reference_label,
                    names=names,
                    transition=transition,
                    one_sided=dataset.render.one_sided,
                    unmatched=dataset.render.unmatched,
                )
            )
        )

    hydro_parts.append(section_title("Aggregate Energy Variables"))
    hydro_parts.append(
        chart_grid(
            _system_energy_charts(
                dataset,
                "Stored Energy" + names.tag(names.stored_energy_code),
                "Natural Inflow Energy" + names.tag(names.inflow_energy_code),
                reference_label,
                names=names,
                transition=transition,
            )
        )
    )

    # System-aggregate (SIN) totals for each hydro variable. Sums Novomodelo plant values per
    # stage and overlays the source model total. Mirrors the per-bus facet section but
    # collapses across buses — useful as a one-glance global view alongside the per-bus
    # disaggregation.
    hydro_parts.append(section_title("System Totals" + names.tag(names.system_code)))
    aggregate_charts: list[str] = []
    for var, title in [
        ("storage_final_hm3", "Total Storage (hm³)"),
        ("generation_mw", "Hydro Generation (MW)"),
        ("spillage_m3s", "Total Spillage (m³/s)"),
        ("turbined_m3s", "Total Turbined (m³/s)"),
        ("incremental_inflow_m3s", "Total Incremental Inflow (m³/s)"),
        ("water_value_per_hm3", "Water Value (R$/hm³)"),
    ]:
        aggregate_charts.append(
            wrap_chart(
                hydro_aggregate_chart(
                    results,
                    var,
                    title,
                    hydro_pct,
                    reference_label,
                    names=names,
                    transition=transition,
                    one_sided=_aggregate_values(dataset),
                )
            )
        )
    hydro_parts.append(chart_grid(aggregate_charts))

    hydro_parts.extend(
        _hydro_slack_sections(
            dataset,
            reference_label,
            names=names,
            transition=transition,
        )
    )
    return "\n".join(hydro_parts)


def _build_thermal_operation_tab(
    dataset: ComparisonDataset,
    reference_label: str,
    *,
    names: ChartNames,
    transition: ComparedHorizon | None,
) -> str:
    return "\n".join(
        [
            section_title("Thermal Generation Comparison"),
            _full_width_chart(
                thermal_generation_chart(
                    dataset.render.results,
                    dataset.render.thermal,
                    reference_label,
                    names=names,
                    transition=transition,
                    one_sided=_aggregate_values(dataset),
                )
            ),
        ]
    )


def _productivity_sections(
    dataset: ComparisonDataset,
    reference_label: str,
    *,
    names: ChartNames,
    transition: ComparedHorizon | None,
) -> list[str]:
    prod_df = dataset.render.productivity_detail
    per_stage_df = dataset.render.productivity_per_stage
    parts: list[str] = []
    static_title = (
        "Static productivity — pmo vs novomodelo-bridge conversion "
        "(point / equivalent / accumulated)"
    )
    # The static (pmo-derived) and realized (per-stage) halves are disjoint
    # data sources -- a source with no pmo.dat (e.g. DECOMP) carries a
    # non-empty ``per_stage_df`` while ``prod_df`` stays empty -- so each
    # section is gated on its own frame.
    if not prod_df.is_empty():
        parts.append(section_title(static_title))
        parts.append(
            chart_grid(
                [
                    wrap_chart(
                        productivity_comparison_scatter(
                            prod_df,
                            "point",
                            "Point — pmo altura_65 vs compute_productivity",
                            reference_label,
                        )
                    ),
                    wrap_chart(
                        productivity_comparison_scatter(
                            prod_df,
                            "equivalent",
                            "Equivalent — pmo vs stored_energy_productivity",
                            reference_label,
                        )
                    ),
                    wrap_chart(
                        productivity_comparison_scatter(
                            prod_df,
                            "accumulated",
                            "Accumulated — pmo vs novomodelo-bridge cascade",
                            reference_label,
                        )
                    ),
                ]
            )
        )

    if not per_stage_df.is_empty():
        parts.append(section_title("Realized productivity across stages"))
        parts.append(
            '<p style="color:#64748B;margin:-8px 0 12px">Productivity is constant'
            " within a stage but varies across stages, tracking the reservoir"
            f" head reached each stage — pick a reservoir to compare {reference_label}"
            f" vs {names.candidate}.</p>"
        )
        # Reuses the shared per-plant dropdown widget (same as the hydro/thermal
        # detail tabs), so every reservoir is selectable — not a fixed subset.
        parts.append(
            productivity_per_stage_chart(
                per_stage_df, reference_label, names=names, transition=transition
            )
        )

    if not prod_df.is_empty():
        parts.append(section_title("Productivity Building Blocks"))
        parts.append(
            _full_width_chart(
                productivity_blocks_table(prod_df, reference_label, names=names)
            )
        )
    return parts


def _operating_point_sections(
    dataset: ComparisonDataset, reference_label: str, *, names: ChartNames
) -> list[str]:
    fpha_split = dataset.render.fpha_split
    tie_share = dataset.render.tie_share
    parts: list[str] = []
    if not fpha_split.is_empty():
        parts.append(section_title("Why the realized productivities differ"))
        parts.append(
            '<p style="color:#64748B;margin:-8px 0 12px">Each row splits the gap'
            " between the two realized productivities of a plant and stage into"
            f" a part from the fitted production functions ({names.candidate}'s planes against"
            f" {reference_label}'s realized generation at {reference_label}'s"
            f" operating points) and a part from where {names.candidate} operates. Largest gap"
            " in MW first.</p>"
        )
        parts.append(fpha_split_table(fpha_split, reference_label, names=names))
    elif not tie_share.is_empty():
        parts.append(section_title("Tie points"))
    if not tie_share.is_empty():
        parts.append(
            _full_width_chart(tie_share_table(tie_share, reference_label, names=names))
        )
    fpha_slices = dataset.render.fpha_slices
    if not fpha_slices.is_empty():
        lone_note = (
            " A plant only one side has shows that side's planes and mean point alone."
            if "side" in fpha_split.columns and fpha_split["side"].is_not_null().any()
            else ""
        )
        parts.append(section_title("Production function at the operating point"))
        parts.append(
            '<p style="color:#64748B;margin:-8px 0 12px">Generation against'
            f" turbined flow at {reference_label}'s mean storage, spill and lateral"
            f" flow for the stage: {reference_label}'s planes, {names.candidate}'s planes, the"
            " exact production function, and"
            f" {names.candidate}'s planes at {names.candidate}'s own mean"
            " storage and spill (dashed); below, each model's planes minus the exact"
            " function. The table lists each model's fit inputs and the head"
            " components at its mean operating point. Pick a plant and stage."
            f"{lone_note}</p>"
        )
        parts.append(
            fpha_slice_chart(
                fpha_slices,
                dataset.render.fpha_fit_inputs,
                fpha_split,
                reference_label,
                names=names,
            )
        )
    return parts


def _fpha_surface_sections(
    dataset: ComparisonDataset, reference_label: str, *, names: ChartNames
) -> list[str]:
    # Present only when both sides fitted FPHA hyperplanes; compares the production
    # surfaces GH(V, Q) the two solvers fit, on a shared grid (run-of-river plants
    # reduce to a Q-curve).
    fpha_metrics = dataset.render.fpha_metrics
    if fpha_metrics.is_empty():
        return []
    return [
        section_title("Fitted production functions (FPHA)"),
        '<p style="color:#64748B;margin:-8px 0 12px">'
        f"{names.both_sides} fit the"
        " hydro production surface GH(V, Q, S) as a set of hyperplanes; this"
        " compares the resulting surfaces at the fitting-grid nodes. Use the"
        f" {reference_label} / {names.candidate} / Both / Difference buttons to isolate"
        f" each surface or their difference ({names.candidate} − {reference_label}, MW);"
        " they"
        " nearly coincide at S = 0. Spillage (S) is shown separately at the max"
        " V/Q corner. Pick a plant and stage.</p>",
        fpha_detail_chart(
            dataset.render.fpha_surface,
            dataset.render.fpha_spill,
            reference_label,
            names=names,
        ),
        section_title("FPHA surface fidelity by plant"),
        _full_width_chart(
            fpha_metrics_table(fpha_metrics, reference_label, names=names)
        ),
    ]


def _build_productivity_tab(
    dataset: ComparisonDataset,
    reference_label: str,
    *,
    names: ChartNames,
    transition: ComparedHorizon | None,
) -> str:
    prod_parts = [
        *_productivity_sections(
            dataset, reference_label, names=names, transition=transition
        ),
        *_operating_point_sections(dataset, reference_label, names=names),
        *_fpha_surface_sections(dataset, reference_label, names=names),
    ]
    if not prod_parts:
        prod_parts.append("<p>No productivity data available.</p>")
    return "\n".join(prod_parts)


def _build_performance_tab(
    dataset: ComparisonDataset, reference_label: str, *, names: ChartNames
) -> str:
    nw_tim_iters = dataset.render.nw_tim_iterations
    cb_conv_perf = dataset.render.novomodelo_iteration_timing
    return "\n".join(
        [
            performance_metric_cards(
                dataset.render.nw_tim_stages,
                dataset.render.novomodelo_training_seconds,
                reference_label,
                names=names,
            ),
            section_title("Time per Iteration"),
            _full_width_chart(
                performance_iteration_chart(
                    nw_tim_iters, cb_conv_perf, reference_label, names=names
                )
            ),
            section_title("Forward / Backward Split"),
            _full_width_chart(
                performance_fwd_bwd_split_chart(
                    nw_tim_iters, cb_conv_perf, reference_label, names=names
                )
            ),
        ]
    )


def build_comparison_tabs(
    dataset: ComparisonDataset,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
) -> dict[str, str]:
    """Build the HTML content of every comparison tab, keyed by tab id.

    The study-horizon record in ``dataset.metadata``, when the case's study is
    shortened, marks its end on the per-stage charts.

    Every tab sources its non-tidy inputs from ``dataset.render`` (see
    :class:`~novomodelo_bridge.comparators.dataset.RenderInputs`): each tab reads
    its own named, already-typed fields, and the chart functions that still
    take ``list[ResultComparison]`` directly read ``dataset.render.results``.

    Parameters
    ----------
    dataset:
        The canonical comparison dataset.
    reference_label:
        Display name for the reference series (trace names, chart titles, prose).
    names:
        What the charts call the compared side and the reference series.

    Returns
    -------
    dict[str, str]
        Tab content in the order of ``html_report.COMPARISON_TABS``.
    """
    results = dataset.render.results
    # Reconstruct the overview summary from the dataset's already-computed
    # summary rows + footer counts rather than recomputing it from the raw
    # ``results`` list — the chart functions below still consume ``results``
    # directly, but ``overview_metrics`` reads only the reconstructed summary.
    summary = _results_summary_from_dataset(dataset)
    tolerance = summary_tolerance(dataset.metadata)
    transition = compared_horizon_of(dataset.metadata)

    return {
        "tab-overview": _build_overview_tab(
            dataset, summary, reference_label, names=names, transition=transition
        ),
        "tab-system": _build_system_tab(
            dataset, reference_label, names=names, transition=transition
        ),
        "tab-balance": _build_balance_tab(
            dataset, reference_label, names=names, transition=transition
        ),
        "tab-network": _build_network_tab(
            dataset, reference_label, names=names, transition=transition
        ),
        "tab-constraints": _build_constraints_tab(
            dataset, reference_label, names=names, transition=transition
        ),
        "tab-hydro": _build_hydro_operation_tab(
            dataset, reference_label, names=names, transition=transition
        ),
        "tab-hydro-detail": build_hydro_detail_tab(
            results,
            dataset.render.hydro,
            dataset.render.novomodelo_hydro_means,
            novomodelo_hydro_bounds=dataset.render.novomodelo_hydro_bounds,
            nw_hydro_slacks=dataset.render.nw_hydro_slacks,
            reference_label=reference_label,
            masked_hydro=dataset.render.hydro_masked,
            tolerance=tolerance,
            names=names,
            transition=transition,
            one_sided=dataset.render.one_sided,
        ),
        "tab-thermal": _build_thermal_operation_tab(
            dataset, reference_label, names=names, transition=transition
        ),
        "tab-thermal-detail": build_thermal_detail_tab(
            results,
            dataset.render.thermal,
            reference_label,
            tolerance,
            names=names,
            transition=transition,
            novomodelo_thermal=dataset.render.novomodelo_thermal_means,
            novomodelo_thermal_bounds=dataset.render.novomodelo_thermal_bounds,
            one_sided=dataset.render.one_sided,
        ),
        "tab-productivity": _build_productivity_tab(
            dataset, reference_label, names=names, transition=transition
        ),
        "tab-performance": _build_performance_tab(
            dataset, reference_label, names=names
        ),
    }


def build_comparison_report(
    dataset: ComparisonDataset, reference_label: str = "NEWAVE"
) -> str:
    """Build a complete HTML comparison report.

    Parameters
    ----------
    dataset:
        The canonical comparison dataset. Its ``render`` carries every render
        input (named per-tab fields plus the ``results`` list).
    reference_label:
        Display name for the reference series (trace names, chart titles,
        prose). Defaults to ``"NEWAVE"``; ``compare decomp`` passes ``"DECOMP"``.

    Returns
    -------
    str
        Complete HTML document string.
    """
    tab_contents = build_comparison_tabs(dataset, reference_label)
    return build_comparison_html(
        title=f"Novomodelo vs {reference_label} Results Comparison",
        tab_contents=tab_contents,
    )
