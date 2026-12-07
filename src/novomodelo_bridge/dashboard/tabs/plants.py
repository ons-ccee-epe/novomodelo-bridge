"""v2 Plant Explorer tab — hydro and thermal sub-tabs.

Provides a master-detail split-pane layout for both hydro and thermal plants.
Left pane: searchable/sortable table.  Right pane: detail charts rendered
client-side via Plotly.react() using precomputed per-plant p10/p50/p90
percentile bands.  Sub-tab switching is handled by SUB_TAB_JS.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import pandas as pd
import polars as pl

from novomodelo_bridge.dashboard.data import hydro_bus_label
from novomodelo_bridge.novomodelo.scenario_weights import ScenarioWeights
from novomodelo_bridge.ui.html.document import (
    chart_grid,
    collapsible_section,
    escape_attr,
    escape_text,
    json_for_script,
    plant_explorer_table,
    section_title,
    sparkline_svg,
    wrap_chart,
)
from novomodelo_bridge.ui.html.js import PLANT_EXPLORER_JS, SUB_TAB_JS
from novomodelo_bridge.ui.html.plotly import stage_x_dates

if TYPE_CHECKING:
    from novomodelo_bridge.dashboard.data import DashboardData

# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------

TAB_ID = "tab-plants"
TAB_LABEL = "Plant Explorer"
TAB_ORDER = 50
REQUIRED_JS: list[str] = [SUB_TAB_JS, PLANT_EXPLORER_JS]

# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

# Flow variables: block-hours weighted average
_FLOW_VARS: list[str] = [
    "generation_mw",
    "turbined_m3s",
    "spillage_m3s",
    "evaporation_m3s",
    # Operational slack columns surfaced as novomodelo-only series so the user can see at a
    # glance which constraints the LP had to relax.  These have no source-model
    # counterpart — they're plotted with the standard p10/p50/p90 band like any other
    # flow variable.
    "water_withdrawal_violation_pos_m3s",
    "water_withdrawal_violation_neg_m3s",
    "inflow_nonnegativity_slack_m3s",
    "evaporation_violation_pos_m3s",
    "evaporation_violation_neg_m3s",
    "turbined_slack_m3s",
    "outflow_slack_below_m3s",
    "withdrawal_m3s",
    "diverted_outflow_m3s",
    "diverted_inflow_m3s",
    "pumped_out_m3s",
    "pumped_in_m3s",
]

# Stage-level variables: filter block_id == 0
_STAGE_VARS: list[str] = [
    "storage_final_hm3",
    "inflow_m3s",
    # The stage value on every block row of the stage: read once, not block-weighted.
    "total_inflow_m3s",
    "water_value_per_hm3",
    # novomodelo HEAD energy columns: stage-level at block_id=0
    "stored_energy_final_mwh",
    "incremental_inflow_energy_mw",
    "equivalent_productivity_mw_per_m3s",
]


def _block_hours_dict(bh_df: pl.DataFrame) -> dict[tuple[int, int], float]:
    """Materialize the ``(stage_id, block_id) -> hours`` map from ``bh_df``.

    ``bh_df`` (columns ``stage_id``, ``block_id``, ``_bh``) is the same
    block-hours table the percentile aggregation joins on; this reuses it as the
    weighting basis for :func:`_weighted_lp_generation_bounds` so the bound and
    the generation series are aggregated over an identical block layout.
    """
    return {
        (int(r["stage_id"]), int(r["block_id"])): float(r["_bh"])
        for r in bh_df.iter_rows(named=True)
    }


def _weighted_lp_generation_bounds(
    lp_bounds: pd.DataFrame,
    entity_type_code: int,
    block_hours: dict[tuple[int, int], float],
) -> dict[int, dict[int, dict[int, float]]]:
    """``entity_id -> stage_id -> {bound_type_code -> block-hours-weighted bound}``.

    novomodelo's LP-bounds dump (``output/training/dictionaries/bounds.parquet``)
    records a generation bound per ``(entity, stage, bound_type_code)`` either
    as a single stage-level row (``block_id`` NULL, in force for every block)
    **or** as per-block override rows (``block_id`` 0..n-1) that replace the
    stage-level value for their own block. The simulated generation series the
    detail charts plot against these bounds is a block-hours weighted mean over
    the stage's blocks (see :func:`_compute_hydro_percentiles` /
    :func:`_compute_thermal_percentiles`), so the bound has to be aggregated the
    same way: the effective per-block bound (the override where present, else
    the stage-level value) weighted by block hours. Collapsing the per-block
    rows by ``bound_type_code`` alone — ignoring ``block_id`` — lets one block's
    value stand in for the whole stage and yields a bound the plotted
    generation appears to exceed (e.g. a must-run thermal fixed at 568/544/516
    MW across the heavy/medium/light blocks reads as a flat 516 MW cap while its
    534.6 MW hours-weighted mean sits above it).
    """
    result: dict[int, dict[int, dict[int, float]]] = {}
    if lp_bounds.empty:
        return result

    stage_blocks: dict[int, list[tuple[int, float]]] = {}
    for (sid, bid), hours in block_hours.items():
        stage_blocks.setdefault(sid, []).append((bid, hours))

    # entity_id -> stage_id -> btc -> (stage_level_value, {block_id: value})
    raw: dict[int, dict[int, dict[int, tuple[float | None, dict[int, float]]]]] = {}
    sub = lp_bounds[lp_bounds["entity_type_code"] == entity_type_code]
    # A frame without a block_id column (or with a NULL block_id) carries only
    # stage-level rows — every value is a base with no per-block override.
    has_block = "block_id" in sub.columns
    for row in sub.itertuples(index=False):
        eid = int(row.entity_id)
        sid = int(row.stage_id)
        btc = int(row.bound_type_code)
        btcs = raw.setdefault(eid, {}).setdefault(sid, {})
        base, overrides = btcs.get(btc, (None, {}))
        block_id = row.block_id if has_block else None
        if block_id is None or pd.isna(block_id):
            base = float(row.bound_value)
        else:
            overrides[int(block_id)] = float(row.bound_value)
        btcs[btc] = (base, overrides)

    for eid, stages in raw.items():
        for sid, btcs in stages.items():
            blocks = stage_blocks.get(sid, [])
            for btc, (base, overrides) in btcs.items():
                if not overrides:
                    # Only a stage-level row: the weighted mean is that value.
                    weighted = base
                elif blocks:
                    num = den = 0.0
                    for bid, hours in blocks:
                        eff = overrides.get(bid, base)
                        if eff is None:
                            continue
                        num += eff * hours
                        den += hours
                    weighted = num / den if den else base
                else:
                    # No block-hours metadata for the stage: fall back to an
                    # unweighted mean of the overrides rather than dropping them.
                    vals = list(overrides.values())
                    weighted = sum(vals) / len(vals)
                if weighted is not None:
                    result.setdefault(eid, {}).setdefault(sid, {})[btc] = weighted
    return result


def _percentile_bands(columns: list[str], weights: ScenarioWeights) -> list[pl.Expr]:
    """``<column>_p10``/``_p50``/``_p90`` of each column across scenarios."""
    return [
        weights.quantile(m, q).alias(f"{m}_p{round(q * 100)}")
        for m in columns
        for q in (0.1, 0.5, 0.9)
    ]


def _compute_hydro_percentiles(
    hydros_lf: pl.LazyFrame,
    bh_df: pl.DataFrame,
    *,
    weights: ScenarioWeights,
) -> pl.DataFrame:
    """Compute per-plant p10/p50/p90 percentiles for all 7 variables.

    Flow variables (generation_mw, turbined_m3s, spillage_m3s, evaporation_m3s)
    are aggregated via block-hours weighted average before computing percentiles
    across scenarios.

    Stage-level variables (storage_final_hm3, inflow_m3s, water_value_per_hm3)
    are filtered to block_id == 0 before computing percentiles.

    Returns a single DataFrame with columns:
        hydro_id, stage_id, <var>_p10, <var>_p50, <var>_p90 for each var.
    """
    schema = hydros_lf.collect_schema()

    # --- Flow variables -------------------------------------------------------
    available_flow = [v for v in _FLOW_VARS if v in schema]
    flow_pcts: pl.DataFrame | None = None
    if available_flow:
        flow_pcts = (
            hydros_lf.join(bh_df.lazy(), on=["stage_id", "block_id"])
            .group_by(["scenario_id", "stage_id", "hydro_id"])
            .agg(
                [
                    (pl.col(m) * pl.col("_bh")).sum() / pl.col("_bh").sum()
                    for m in available_flow
                ]
            )
            .pipe(weights.attach)
            .group_by(["stage_id", "hydro_id"])
            .agg(_percentile_bands(available_flow, weights))
            .sort(["hydro_id", "stage_id"])
            .collect(engine="streaming")
        )

    # --- Stage-level variables ------------------------------------------------
    available_stage = [v for v in _STAGE_VARS if v in schema]
    stage_pcts: pl.DataFrame | None = None
    if available_stage:
        stage_pcts = (
            hydros_lf.filter(pl.col("block_id") == 0)
            .group_by(["scenario_id", "stage_id", "hydro_id"])
            .agg([pl.col(m).mean() for m in available_stage])
            .pipe(weights.attach)
            .group_by(["stage_id", "hydro_id"])
            .agg(_percentile_bands(available_stage, weights))
            .sort(["hydro_id", "stage_id"])
            .collect(engine="streaming")
        )

    # --- Merge ---------------------------------------------------------------
    if flow_pcts is not None and stage_pcts is not None:
        return flow_pcts.join(
            stage_pcts, on=["stage_id", "hydro_id"], how="full", coalesce=True
        )
    if flow_pcts is not None:
        return flow_pcts
    if stage_pcts is not None:
        return stage_pcts
    # Neither set of variables is available — return empty
    return pl.DataFrame(
        {
            "hydro_id": pl.Series([], dtype=pl.Int32),
            "stage_id": pl.Series([], dtype=pl.Int32),
        }
    )


def _build_hydro_json(
    hydro_meta: dict[int, dict],
    percentiles: pl.DataFrame,
    stages: list[int],
    stage_dates: dict[int, str],
    bus_names: dict[int, str],
    hydro_bounds: pd.DataFrame,
    lp_bounds: pd.DataFrame,
    block_hours: dict[tuple[int, int], float],
) -> tuple[dict[str, dict], list[str]]:
    """Build per-plant data dict for JS embedding.

    Returns ``(hydro_data_dict, xdates_list)`` where ``hydro_data_dict``
    maps string plant-id keys to dicts containing percentile arrays and
    optional bounds arrays.
    """
    xdates = stage_x_dates(stages, stage_dates)
    hydro_data: dict[str, dict] = {}

    # Pre-index percentiles by (hydro_id, stage_id)
    pct_index: dict[tuple[int, int], dict] = {}
    for row in percentiles.iter_rows(named=True):
        pct_index[(row["hydro_id"], row["stage_id"])] = row

    # Pre-process hydro_bounds once: {hydro_id: {stage_id: row}}
    hb_index: dict[int, dict[int, dict]] = {}
    if not hydro_bounds.empty:
        for _, row in hydro_bounds.iterrows():
            hid = int(row["hydro_id"])
            sid = int(row["stage_id"])
            hb_index.setdefault(hid, {})[sid] = row.to_dict()

    # Pre-process lp_bounds for hydro generation (entity_type_code == 0):
    # hid -> {stage_id -> {bt_code -> block-hours-weighted bound}}. Weighting
    # keeps the bound comparable to the block-hours weighted generation series
    # (see _weighted_lp_generation_bounds).
    lp_index = _weighted_lp_generation_bounds(lp_bounds, 0, block_hours)

    all_vars = _FLOW_VARS + _STAGE_VARS
    column_vars = {
        chart.column
        for _, charts in _HYDRO_CHART_SECTIONS
        for chart in charts
        if chart.column
    }

    for hid, meta in sorted(hydro_meta.items()):
        name: str = meta.get("name", str(hid))
        bus = hydro_bus_label(meta, bus_names)
        max_gen_mw: float = float(meta.get("max_gen_mw", 0) or 0)
        vol_max: float = float(meta.get("vol_max", 0) or 0)

        entry: dict = {
            "name": name,
            "bus": bus,
            "max_gen_mw": round(max_gen_mw, 1),
            "vol_max": round(vol_max, 1),
        }

        # Percentile arrays for each variable. A variable a chart reads from a
        # column the case may lack or leave null keeps a null stage as null (a gap,
        # not a zero flow) and is left out of the entry when null at every stage.
        for var in all_vars:
            short = _var_short(var)
            for sfx in ["p10", "p50", "p90"]:
                col = f"{var}_{sfx}"
                if var in column_vars:
                    series = [pct_index.get((hid, s), {}).get(col) for s in stages]
                    if any(value is not None for value in series):
                        entry[f"{short}_{sfx}"] = [
                            None if value is None else round(float(value), 4)
                            for value in series
                        ]
                    continue
                entry[f"{short}_{sfx}"] = [
                    round(float(pct_index.get((hid, s), {}).get(col, 0) or 0), 4)
                    for s in stages
                ]

        # Derived outflow = turbined + spillage (sum of p50 arrays for display)
        for sfx in ("p50", "p10", "p90"):
            turb = entry.get(f"turb_{sfx}", [])
            spill = entry.get(f"spill_{sfx}", [])
            entry[f"outflow_{sfx}"] = [
                round(float(t + sp), 4) for t, sp in zip(turb, spill)
            ]

        # hydro_bounds: storage and turbined/outflow min/max
        if hid in hb_index:
            hb_stages = hb_index[hid]
            bound_cols = [
                ("min_storage_hm3", "stor_min"),
                ("max_storage_hm3", "stor_max"),
                ("min_turbined_m3s", "turb_min"),
                ("max_turbined_m3s", "turb_max"),
                ("min_outflow_m3s", "outflow_min"),
                ("max_outflow_m3s", "outflow_max"),
            ]
            for col, key in bound_cols:
                entry[key] = [
                    round(float(hb_stages.get(s, {}).get(col, 0) or 0), 4)
                    for s in stages
                ]
        else:
            for key in [
                "stor_min",
                "stor_max",
                "turb_min",
                "turb_max",
                "outflow_min",
                "outflow_max",
            ]:
                entry[key] = []

        # Spillage: the entity value from hydros.json holds at every stage a
        # hydro_bounds row does not replace it. Both lines are drawn from
        # arrays, or neither is.
        spill_cols = [
            ("min_spillage_m3s", "spill_min"),
            ("max_spillage_m3s", "spill_max"),
        ]
        no_spill_source = hid not in hb_index and all(
            meta.get(col) is None for col, _ in spill_cols
        )
        for col, key in spill_cols:
            entry[key] = (
                []
                if no_spill_source
                else [
                    _stage_bound(hb_index.get(hid, {}), s, col, meta.get(col))
                    for s in stages
                ]
            )

        # lp_bounds: generation min/max (bound_type_code 6=min, 7=max)
        if hid in lp_index:
            lp_stages = lp_index[hid]
            entry["gen_min"] = [
                round(lp_stages.get(s, {}).get(6, 0.0), 4) for s in stages
            ]
            entry["gen_max"] = [
                round(lp_stages.get(s, {}).get(7, 0.0), 4) for s in stages
            ]
        else:
            entry["gen_min"] = []
            entry["gen_max"] = []

        hydro_data[str(hid)] = entry

    return hydro_data, xdates


def _stage_bound(
    hb_stages: dict[int, dict], stage: int, col: str, fallback: float | None
) -> float:
    """The *col* value of the plant's ``hydro_bounds`` row at *stage*.

    A missing row or a null cell (``None`` or ``NaN``) falls through to
    *fallback*, and to 0 when that is ``None`` too.
    """
    value = hb_stages.get(stage, {}).get(col)
    if value is None or pd.isna(value):
        value = fallback
    return round(float(0 if value is None else value), 4)


def _var_short(var: str) -> str:
    """Map a column name to its short JSON key prefix."""
    _MAP: dict[str, str] = {
        "generation_mw": "gen",
        "turbined_m3s": "turb",
        "spillage_m3s": "spill",
        "evaporation_m3s": "evap",
        "storage_final_hm3": "stor",
        "inflow_m3s": "inflow",
        "water_value_per_hm3": "wv",
        "stored_energy_final_mwh": "earm",
        "incremental_inflow_energy_mw": "ena",
        "equivalent_productivity_mw_per_m3s": "rhoeq",
        "water_withdrawal_violation_pos_m3s": "wpos",
        "water_withdrawal_violation_neg_m3s": "wneg",
        "inflow_nonnegativity_slack_m3s": "innn",
        "evaporation_violation_pos_m3s": "epos",
        "evaporation_violation_neg_m3s": "eneg",
        "turbined_slack_m3s": "tmin",
        "outflow_slack_below_m3s": "omin",
        "total_inflow_m3s": "qafl",
        "withdrawal_m3s": "wret",
        "diverted_outflow_m3s": "dout",
        "diverted_inflow_m3s": "din",
        "pumped_out_m3s": "pout",
        "pumped_in_m3s": "pin",
    }
    return _MAP.get(var, var)


# ---------------------------------------------------------------------------
# Thermal helpers
# ---------------------------------------------------------------------------

_THERMAL_FLOW_VARS: list[str] = [
    "generation_mw",
    "generation_cost",
    "generation_mwh",
]

_THERMAL_VAR_SHORT: dict[str, str] = {
    "generation_mw": "gen",
    "generation_cost": "cost",
    "generation_mwh": "energy",
}


def _compute_thermal_percentiles(
    thermals_lf: pl.LazyFrame,
    bh_df: pl.DataFrame,
    *,
    weights: ScenarioWeights,
) -> pl.DataFrame:
    """Compute per-plant p10/p50/p90 percentiles for all 3 thermal variables.

    All thermal metrics are flow variables (generation_mw, generation_cost,
    generation_mwh) — aggregate via block-hours weighted average before
    computing percentiles across scenarios.

    Returns a DataFrame with columns:
        thermal_id, stage_id, <var>_p10, <var>_p50, <var>_p90 for each var.
    """
    schema = thermals_lf.collect_schema()
    available = [m for m in _THERMAL_FLOW_VARS if m in schema]

    if not available:
        return pl.DataFrame(
            {
                "thermal_id": pl.Series([], dtype=pl.Int32),
                "stage_id": pl.Series([], dtype=pl.Int32),
            }
        )

    return (
        thermals_lf.join(bh_df.lazy(), on=["stage_id", "block_id"])
        .group_by(["scenario_id", "stage_id", "thermal_id"])
        .agg(
            [(pl.col(m) * pl.col("_bh")).sum() / pl.col("_bh").sum() for m in available]
        )
        .pipe(weights.attach)
        .group_by(["stage_id", "thermal_id"])
        .agg(_percentile_bands(available, weights))
        .sort(["thermal_id", "stage_id"])
        .collect(engine="streaming")
    )


def _build_thermal_json(
    thermal_meta: dict[int, dict],
    percentiles: pl.DataFrame,
    stages: list[int],
    stage_dates: dict[int, str],
    bus_names: dict[int, str],
    lp_bounds: pd.DataFrame,
    block_hours: dict[tuple[int, int], float],
) -> tuple[dict[str, dict], list[str]]:
    """Build per-plant data dict for JS embedding (thermal).

    Returns ``(thermal_data_dict, xdates_list)`` where ``thermal_data_dict``
    maps string plant-id keys to dicts containing percentile arrays and
    optional LP bounds arrays.
    """
    xdates = stage_x_dates(stages, stage_dates)
    thermal_data: dict[str, dict] = {}

    # Pre-index percentiles by (thermal_id, stage_id)
    pct_index: dict[tuple[int, int], dict] = {}
    for row in percentiles.iter_rows(named=True):
        pct_index[(row["thermal_id"], row["stage_id"])] = row

    # Pre-process lp_bounds for thermals (entity_type_code == 1):
    # tid -> {stage_id -> {bt_code -> block-hours-weighted bound}}. Weighting
    # keeps the bound comparable to the block-hours weighted generation series
    # (see _weighted_lp_generation_bounds) — otherwise a must-run plant whose
    # per-block levels differ reads as violating its own cap.
    lp_index = _weighted_lp_generation_bounds(lp_bounds, 1, block_hours)

    for tid, meta in sorted(thermal_meta.items()):
        name: str = meta["name"]
        bus_id: int = meta["bus_id"]
        bus: str = bus_names.get(bus_id, str(bus_id))
        max_mw: float = float(meta["max_mw"])
        cost_per_mwh: float = float(meta["cost_per_mwh"])

        entry: dict = {
            "name": name,
            "bus": bus,
            "max_mw": round(max_mw, 1),
            "cost_per_mwh": round(cost_per_mwh, 2),
        }

        # Percentile arrays for each variable
        for var in _THERMAL_FLOW_VARS:
            k = _THERMAL_VAR_SHORT[var]
            for sfx in ["p10", "p50", "p90"]:
                col = f"{var}_{sfx}"
                entry[f"{k}_{sfx}"] = [
                    round(float(pct_index.get((tid, s), {}).get(col, 0) or 0), 4)
                    for s in stages
                ]

        # lp_bounds: generation min/max (bound_type_code 6=min, 7=max)
        if tid in lp_index:
            lp_stages = lp_index[tid]
            entry["gen_min"] = [
                round(lp_stages.get(s, {}).get(6, 0.0), 4) for s in stages
            ]
            entry["gen_max"] = [
                round(lp_stages.get(s, {}).get(7, 0.0), 4) for s in stages
            ]
        else:
            entry["gen_min"] = []
            entry["gen_max"] = []

        thermal_data[str(tid)] = entry

    return thermal_data, xdates


# ---------------------------------------------------------------------------
# Explorer layout helpers
# ---------------------------------------------------------------------------

_BAND_TOGGLE_HTML = (
    '<div class="explorer-band-toggle" style="padding:4px 8px;">'
    '<label><input type="checkbox" id="pe-band-toggle" checked> Show p10-p90</label>'
    "</div>"
)


def _percentile_stages(percentiles: pl.DataFrame) -> list[int]:
    """Sorted stage ids present in a per-plant percentile frame."""
    if percentiles.is_empty() or "stage_id" not in percentiles.columns:
        return []
    return sorted(percentiles["stage_id"].unique().to_list())


def _gen_sparkline(gen_p50: list[float], color: str) -> str:
    """Generation sparkline SVG, or ``""`` for a flat-zero or single-point series."""
    if len(gen_p50) >= 2 and any(v != 0 for v in gen_p50):
        return sparkline_svg(gen_p50, color)
    return ""


def _explorer_table_pane(
    prefix: str, columns: list[tuple[str, str]], rows_html: str
) -> str:
    """Left pane: the searchable, sortable plant table with ``{prefix}-*`` ids."""
    return (
        '<div class="explorer-table-pane" style="width:480px;min-width:320px;flex-shrink:0;">'
        + plant_explorer_table(
            f"{prefix}-tbody", f"{prefix}-search", columns, rows_html
        )
        + "</div>"
    )


def _chart_div(div_id: str, note: str = "") -> str:
    """Empty chart placeholder that the detail render functions fill, then its *note*."""
    caption = f'<p class="fold-summary">{escape_text(note)}</p>' if note else ""
    return f'<div id="{div_id}" style="width:100%;height:350px;"></div>{caption}'


def _charts_section(
    title: str,
    div_ids: list[str],
    *,
    single: bool = False,
    notes: dict[str, str] | None = None,
) -> str:
    """Collapsible section holding one chart placeholder per id, with its entry of
    *notes* (by id) under it."""
    notes = notes or {}
    return collapsible_section(
        title,
        chart_grid(
            [
                wrap_chart(_chart_div(div_id, notes.get(div_id, "")))
                for div_id in div_ids
            ],
            single=single,
        ),
    )


def _explorer_script(
    data_var: str,
    plant_data: dict[str, dict],
    xdates: list[str],
    render_js: str,
) -> str:
    """``<script>`` binding ``data_var``/``{data_var}_DATES`` ahead of ``render_js``.

    Only the data and the per-explorer render functions go here:
    ``PLANT_EXPLORER_JS`` is declared in ``REQUIRED_JS`` and emitted once by
    the document shell.
    """
    return (
        "<script>\n"
        + f"\nvar {data_var} = {json_for_script(plant_data)};\n"
        + f"var {data_var}_DATES = {json_for_script(xdates)};\n"
        + render_js
        + "\n</script>"
    )


# ---------------------------------------------------------------------------
# Thermal explorer
# ---------------------------------------------------------------------------


def _thermal_table_pane(options: list[tuple[str, dict]]) -> str:
    """Thermal table: name, bus, capacity, unit cost and a generation sparkline."""
    table_rows: list[str] = []
    for tid, d in options:
        name: str = d["name"]
        bus: str = d["bus"]
        max_mw: float = d["max_mw"]
        cost_per_mwh: float = d["cost_per_mwh"]
        gen_spark = _gen_sparkline(d.get("gen_p50", []), "#F5A623")
        table_rows.append(
            f'<tr data-name="{escape_attr(name.lower())}" data-index="{tid}">'
            f'<td><input type="checkbox" class="compare-checkbox" data-id="{tid}"></td>'
            f"<td>{escape_text(name)}</td>"
            f"<td>{escape_text(bus)}</td>"
            f'<td data-sort-value="{max_mw:.0f}">{max_mw:.0f}</td>'
            f'<td data-sort-value="{cost_per_mwh:.2f}">{cost_per_mwh:.2f} R$/MWh</td>'
            f"<td>{gen_spark}</td>"
            f"</tr>"
        )
    columns: list[tuple[str, str]] = [
        ("Cmp", "none"),
        ("Name", "string"),
        ("Bus", "string"),
        ("Capacity (MW)", "number"),
        ("Cost (R$/MWh)", "number"),
        ("Gen", "none"),
    ]
    return _explorer_table_pane("tt", columns, "".join(table_rows))


def _thermal_detail_pane() -> str:
    """Thermal detail pane: band toggle plus the charts ``renderThermalDetail`` fills."""
    return (
        '<div id="tt-detail" class="explorer-detail-pane">'
        + _BAND_TOGGLE_HTML
        + _charts_section("Generation", ["tt-gen"], single=True)
        + _charts_section("Economics", ["tt-cost", "tt-energy"])
        + "</div>"
    )


_THERMAL_EXPLORER_JS: str = """
var _TC = {responsive: true};

function renderThermalDetail(containerId, d) {
  if (!d) { return; }
  var lbl = TT_DATES;

  var ttGenBand = plotlyBand(lbl, d.gen_p10, d.gen_p90, 'rgba(245,166,35,0.15)', 'P10\u2013P90');
  ttGenBand.visible = _peBandVisible;
  var genTraces = [
    ttGenBand,
    plotlyLine(lbl, d.gen_p50, '#F5A623', 'P50'),
    plotlyLine(lbl, d.gen_p10, '#F5A623', 'P10', 1, 'dot'),
    plotlyLine(lbl, d.gen_p90, '#F5A623', 'P90', 1, 'dot'),
  ];
  if (d.gen_max && d.gen_max.length > 0 && d.gen_max.some(function(v) { return v > 0; })) {
    genTraces.push(plotlyRef(lbl, d.gen_max, '#DC4C4C', 'Gen Max (LP)'));
  }
  if (d.gen_min && d.gen_min.length > 0 && d.gen_min.some(function(v) { return v > 0; })) {
    genTraces.push(plotlyRef(lbl, d.gen_min, '#4A8B6F', 'Gen Min (LP)'));
  }
  Plotly.react('tt-gen', genTraces,
    plotlyLayout({title: d.name + ' \u2014 Generation (MW)', yaxis: {title: 'MW'}}), _TC);

  var ttCostBand = plotlyBand(lbl, d.cost_p10, d.cost_p90, 'rgba(220,76,76,0.12)', 'P10\u2013P90');
  ttCostBand.visible = _peBandVisible;
  Plotly.react('tt-cost', [
    ttCostBand,
    plotlyLine(lbl, d.cost_p50, '#DC4C4C', 'P50'),
    plotlyLine(lbl, d.cost_p10, '#DC4C4C', 'P10', 1, 'dot'),
    plotlyLine(lbl, d.cost_p90, '#DC4C4C', 'P90', 1, 'dot'),
  ], plotlyLayout({title: 'Dispatch Cost (R$)', yaxis: {title: 'R$'}}), _TC);

  var ttEnergyBand = plotlyBand(lbl, d.energy_p10, d.energy_p90, 'rgba(74,139,111,0.15)', 'P10\u2013P90');
  ttEnergyBand.visible = _peBandVisible;
  Plotly.react('tt-energy', [
    ttEnergyBand,
    plotlyLine(lbl, d.energy_p50, '#4A8B6F', 'P50'),
    plotlyLine(lbl, d.energy_p10, '#4A8B6F', 'P10', 1, 'dot'),
    plotlyLine(lbl, d.energy_p90, '#4A8B6F', 'P90', 1, 'dot'),
  ], plotlyLayout({title: 'Generation Energy (MWh)', yaxis: {title: 'MWh'}}), _TC);
}

var _TT_PALETTE = ['#2196F3', '#FF9800', '#4CAF50'];

function renderThermalComparison(entries, labels) {
  if (!entries || entries.length === 0) { return; }
  var lbl = labels || TT_DATES;

  function _buildTraces(p50key) {
    return entries.map(function(d, i) {
      var c = _TT_PALETTE[i % _TT_PALETTE.length];
      return plotlyLine(lbl, d[p50key] || [], c, d.name || ('Plant ' + i));
    });
  }

  Plotly.react('tt-gen', _buildTraces('gen_p50'),
    plotlyLayout({title: 'Generation (MW) \u2014 Comparison', yaxis: {title: 'MW'}}), _TC);
  Plotly.react('tt-cost', _buildTraces('cost_p50'),
    plotlyLayout({title: 'Dispatch Cost (R$) \u2014 Comparison', yaxis: {title: 'R$'}}), _TC);
  Plotly.react('tt-energy', _buildTraces('energy_p50'),
    plotlyLayout({title: 'Generation Energy (MWh) \u2014 Comparison', yaxis: {title: 'MWh'}}), _TC);
}

initPlantExplorer({
  tableId: 'tt-tbody',
  searchInputId: 'tt-search',
  detailContainerId: 'tt-detail',
  dataVar: 'TT',
  labelsVar: 'TT_DATES',
  renderDetail: renderThermalDetail
});

initComparisonMode({
  tableId: 'tt-tbody',
  dataVar: 'TT',
  labelsVar: 'TT_DATES',
  chartIds: ['tt-gen','tt-cost','tt-energy'],
  renderComparison: renderThermalComparison,
  renderDetail: renderThermalDetail,
  maxCompare: 3
});

syncHover(['tt-gen','tt-cost','tt-energy']);
"""


def build_thermal_explorer(
    thermals_lf: pl.LazyFrame,
    thermal_meta: dict[int, dict],
    bus_names: dict[int, str],
    stage_dates: dict[int, str],
    lp_bounds: pd.DataFrame,
    bh_df: pl.DataFrame,
    *,
    weights: ScenarioWeights,
) -> str:
    """Build the HTML for the thermal plant explorer sub-tab (data + JS only).

    Returns an HTML string with the explorer layout and embedded data/JS.
    Returns a no-data paragraph if ``thermal_meta`` is empty.

    Note: PLANT_EXPLORER_JS must NOT be emitted here; it is emitted once
    in ``render()`` to avoid duplicate JS function definitions.
    """
    if not thermal_meta:
        return "<p>No thermal plant data available.</p>"

    percentiles = _compute_thermal_percentiles(thermals_lf, bh_df, weights=weights)
    thermal_data, xdates = _build_thermal_json(
        thermal_meta=thermal_meta,
        percentiles=percentiles,
        stages=_percentile_stages(percentiles),
        stage_dates=stage_dates,
        bus_names=bus_names,
        lp_bounds=lp_bounds if lp_bounds is not None else pd.DataFrame(),
        block_hours=_block_hours_dict(bh_df),
    )

    options = sorted(thermal_data.items(), key=lambda x: x[1]["name"])
    if not options:
        return "<p>No thermal plant data available.</p>"

    explorer_html = (
        '<div class="explorer-container">'
        + _thermal_table_pane(options)
        + _thermal_detail_pane()
        + "</div>"
    )
    return explorer_html + _explorer_script(
        "TT", thermal_data, xdates, _THERMAL_EXPLORER_JS
    )


# ---------------------------------------------------------------------------
# Hydro explorer
# ---------------------------------------------------------------------------


def _hydro_table_pane(options: list[tuple[str, dict]]) -> str:
    """Hydro table: name, bus, capacity, max volume and a generation sparkline."""
    table_rows: list[str] = []
    for hid, d in options:
        name: str = d.get("name", "")
        bus: str = d.get("bus", "")
        max_gen_mw: float = d.get("max_gen_mw", 0)
        vol_max: float = d.get("vol_max", 0)
        gen_spark = _gen_sparkline(d.get("gen_p50", []), "#2196F3")
        table_rows.append(
            f'<tr data-name="{escape_attr(name.lower())}" data-index="{hid}">'
            f'<td><input type="checkbox" class="compare-checkbox" data-id="{hid}"></td>'
            f"<td>{escape_text(name)}</td>"
            f"<td>{escape_text(bus)}</td>"
            f'<td data-sort-value="{max_gen_mw:.0f}">{max_gen_mw:.0f}</td>'
            f'<td data-sort-value="{vol_max:.0f}">{vol_max:.0f}</td>'
            f"<td>{gen_spark}</td>"
            f"</tr>"
        )
    columns: list[tuple[str, str]] = [
        ("Cmp", "none"),
        ("Name", "string"),
        ("Bus", "string"),
        ("Max Gen (MW)", "number"),
        ("Vol Max (hm3)", "number"),
        ("Gen", "none"),
    ]
    return _explorer_table_pane("hp", columns, "".join(table_rows))


@dataclass(frozen=True)
class _HydroChart:
    """One hydro explorer chart, handed to the render script as ``HP_CHARTS``.

    ``key`` is the JSON prefix of the chart's _p10/_p50/_p90 arrays and ``refs``
    the (key, colour, label) of each reference line, in drawing order.
    ``named`` puts the plant name ahead of the detail title; ``optional`` draws
    the chart only when the plant's P50 array is non-empty (in comparison, when
    every plant has it), and clears it otherwise.

    ``column`` is the hydro-rows column the chart reads when the case may lack
    it: without the column the chart is left out of the pane and of ``HP_CHARTS``,
    and its arrays keep a null stage as null. ``note`` is shown under the chart.
    Neither reaches the script.
    """

    div_id: str
    key: str
    title: str
    unit: str
    color: str
    band: str
    named: bool = False
    optional: bool = False
    refs: tuple[tuple[str, str, str], ...] = ()
    column: str | None = None
    note: str = ""


_TOTAL_INFLOW_NOTE = (
    "Total inflow is derived from the run's flows: the incremental inflow, with its "
    "non-negativity correction under a truncating inflow method, the releases of the "
    "plants upstream, with their travel time, and the diverted flow received. Pumped "
    "flow is shown apart."
)

_HYDRO_CHART_SECTIONS: tuple[tuple[str, tuple[_HydroChart, ...]], ...] = (
    (
        "Water Balance",
        (
            _HydroChart(
                "hp-stor",
                "stor",
                "Storage",
                "hm³",
                "#2196F3",
                "rgba(33,150,243,0.15)",
                named=True,
                refs=(
                    ("stor_min", "#4A8B6F", "Min Storage"),
                    ("stor_max", "#DC4C4C", "Max Storage"),
                ),
            ),
            _HydroChart(
                "hp-inflow",
                "inflow",
                "Incremental Inflow",
                "m³/s",
                "#4CAF50",
                "rgba(76,175,80,0.15)",
            ),
            _HydroChart(
                "hp-qafl",
                "qafl",
                "Total Inflow",
                "m³/s",
                "#2E7D32",
                "rgba(46,125,50,0.15)",
                optional=True,
                column="total_inflow_m3s",
                note=_TOTAL_INFLOW_NOTE,
            ),
            _HydroChart(
                "hp-spill",
                "spill",
                "Spillage",
                "m³/s",
                "#FF9800",
                "rgba(255,152,0,0.15)",
                refs=(
                    ("spill_min", "#4A8B6F", "Min Spillage"),
                    ("spill_max", "#DC4C4C", "Max Spillage"),
                ),
            ),
            _HydroChart(
                "hp-evap",
                "evap",
                "Evaporation",
                "m³/s",
                "#9C27B0",
                "rgba(156,39,176,0.12)",
            ),
        ),
    ),
    (
        "Generation",
        (
            _HydroChart(
                "hp-gen",
                "gen",
                "Generation",
                "MW",
                "#F5A623",
                "rgba(245,166,35,0.15)",
                named=True,
                refs=(
                    ("gen_max", "#DC4C4C", "Gen Max (LP)"),
                    ("gen_min", "#4A8B6F", "Gen Min (LP)"),
                ),
            ),
            _HydroChart(
                "hp-turb",
                "turb",
                "Turbined",
                "m³/s",
                "#03A9F4",
                "rgba(3,169,244,0.15)",
                refs=(
                    ("turb_min", "#4A8B6F", "Min Turbined"),
                    ("turb_max", "#DC4C4C", "Max Turbined"),
                ),
            ),
            _HydroChart(
                "hp-outflow",
                "outflow",
                "Outflow",
                "m³/s",
                "#00BCD4",
                "rgba(0,188,212,0.15)",
                refs=(
                    ("outflow_min", "#4A8B6F", "Min Outflow"),
                    ("outflow_max", "#DC4C4C", "Max Outflow"),
                ),
            ),
            _HydroChart(
                "hp-wv",
                "wv",
                "Water Value",
                "R$/hm³",
                "#E91E63",
                "rgba(233,30,99,0.12)",
            ),
        ),
    ),
    (
        "Withdrawal, Diversion and Pumping",
        (
            _HydroChart(
                "hp-wret",
                "wret",
                "Realized Withdrawal",
                "m³/s",
                "#FFC107",
                "rgba(255,193,7,0.18)",
                optional=True,
                column="withdrawal_m3s",
            ),
            _HydroChart(
                "hp-dout",
                "dout",
                "Diverted Outflow",
                "m³/s",
                "#FF5722",
                "rgba(255,87,34,0.15)",
                optional=True,
                column="diverted_outflow_m3s",
            ),
            _HydroChart(
                "hp-din",
                "din",
                "Diverted Inflow",
                "m³/s",
                "#8BC34A",
                "rgba(139,195,74,0.15)",
                optional=True,
                column="diverted_inflow_m3s",
            ),
            _HydroChart(
                "hp-pout",
                "pout",
                "Pumped Out",
                "m³/s",
                "#607D8B",
                "rgba(96,125,139,0.15)",
                optional=True,
                column="pumped_out_m3s",
            ),
            _HydroChart(
                "hp-pin",
                "pin",
                "Pumped In",
                "m³/s",
                "#CDDC39",
                "rgba(205,220,57,0.20)",
                optional=True,
                column="pumped_in_m3s",
            ),
        ),
    ),
    (
        "Energy",
        (
            _HydroChart(
                "hp-earm",
                "earm",
                "Stored Energy",
                "MWh",
                "#3F51B5",
                "rgba(63,81,181,0.15)",
                optional=True,
            ),
            _HydroChart(
                "hp-ena",
                "ena",
                "Inflow Energy",
                "MW",
                "#009688",
                "rgba(0,150,136,0.15)",
                optional=True,
            ),
            _HydroChart(
                "hp-rhoeq",
                "rhoeq",
                "Equivalent Productivity",
                "MW/(m³/s)",
                "#795548",
                "rgba(121,85,72,0.15)",
                optional=True,
            ),
        ),
    ),
    # wpos/wneg: water-withdrawal violation, positive = over-withdrew and
    # negative = under-withdrew; innn: inflow non-negativity slack.
    (
        "Operational Slacks",
        (
            _HydroChart(
                "hp-wpos",
                "wpos",
                "Withdrawal Slack Pos",
                "m³/s",
                "#F44336",
                "rgba(244,67,54,0.15)",
            ),
            _HydroChart(
                "hp-wneg",
                "wneg",
                "Withdrawal Slack Neg",
                "m³/s",
                "#F44336",
                "rgba(244,67,54,0.15)",
            ),
            _HydroChart(
                "hp-innn",
                "innn",
                "Inflow Non-Negativity Slack",
                "m³/s",
                "#9C27B0",
                "rgba(156,39,176,0.15)",
            ),
            _HydroChart(
                "hp-epos",
                "epos",
                "Evaporation Slack Pos",
                "m³/s",
                "#F44336",
                "rgba(244,67,54,0.15)",
                optional=True,
                column="evaporation_violation_pos_m3s",
            ),
            _HydroChart(
                "hp-eneg",
                "eneg",
                "Evaporation Slack Neg",
                "m³/s",
                "#F44336",
                "rgba(244,67,54,0.15)",
                optional=True,
                column="evaporation_violation_neg_m3s",
            ),
            _HydroChart(
                "hp-tmin",
                "tmin",
                "Turbined Minimum Slack",
                "m³/s",
                "#F44336",
                "rgba(244,67,54,0.15)",
                optional=True,
                column="turbined_slack_m3s",
            ),
            _HydroChart(
                "hp-omin",
                "omin",
                "Outflow Minimum Slack",
                "m³/s",
                "#F44336",
                "rgba(244,67,54,0.15)",
                optional=True,
                column="outflow_slack_below_m3s",
            ),
        ),
    ),
)


def _sections_for_columns(
    columns: Collection[str],
) -> tuple[tuple[str, tuple[_HydroChart, ...]], ...]:
    """``_HYDRO_CHART_SECTIONS`` without the charts whose ``column`` is not in
    *columns*, and without a section left with no chart."""
    sections = (
        (
            title,
            tuple(c for c in charts if c.column is None or c.column in columns),
        )
        for title, charts in _HYDRO_CHART_SECTIONS
    )
    return tuple((title, charts) for title, charts in sections if charts)


def _hydro_detail_pane(
    sections: tuple[tuple[str, tuple[_HydroChart, ...]], ...],
) -> str:
    """Hydro detail pane: band toggle plus the charts ``renderHydroDetail`` fills."""
    return (
        '<div id="hp-detail" class="explorer-detail-pane">'
        + _BAND_TOGGLE_HTML
        + "".join(
            _charts_section(
                title,
                [chart.div_id for chart in charts],
                notes={chart.div_id: chart.note for chart in charts},
            )
            for title, charts in sections
        )
        + "</div>"
    )


_HYDRO_EXPLORER_JS: str = """
var _HC = {responsive: true};
var _peBandVisible = true;

document.addEventListener('change', function(e) {
  if (e.target.id !== 'pe-band-toggle') return;
  _peBandVisible = e.target.checked;
  var activeRow = document.querySelector('.explorer-row-selected');
  if (activeRow) activeRow.click();
});

function renderHydroDetail(containerId, d) {
  if (!d) { return; }
  var lbl = HP_DATES;
  HP_CHARTS.forEach(function(c) {
    var p50 = d[c.key + '_p50'];
    if (c.optional && !(p50 && p50.length > 0)) { Plotly.purge(c.div_id); return; }
    var band = plotlyBand(lbl, d[c.key + '_p10'], d[c.key + '_p90'], c.band, 'P10–P90');
    band.visible = _peBandVisible;
    var traces = [
      band,
      plotlyLine(lbl, p50, c.color, 'P50'),
      plotlyLine(lbl, d[c.key + '_p10'], c.color, 'P10', 1, 'dot'),
      plotlyLine(lbl, d[c.key + '_p90'], c.color, 'P90', 1, 'dot'),
    ];
    c.refs.forEach(function(ref) {
      var v = d[ref[0]];
      if (v && v.length > 0 && v.some(function(x){return x>0;})) {
        traces.push(plotlyRef(lbl, v, ref[1], ref[2]));
      }
    });
    var title = c.title + ' (' + c.unit + ')';
    Plotly.react(c.div_id, traces,
      plotlyLayout({title: c.named ? d.name + ' — ' + title : title, yaxis: {title: c.unit}}), _HC);
  });
  syncHover(_HP_CHART_IDS);
}

var _HP_PALETTE = ['#2196F3', '#FF9800', '#4CAF50'];

function renderHydroComparison(entries, labels) {
  if (!entries || entries.length === 0) { return; }
  var lbl = labels || HP_DATES;
  HP_CHARTS.forEach(function(c) {
    var p50key = c.key + '_p50';
    if (c.optional && !entries.every(function(d){return d && d[p50key];})) { Plotly.purge(c.div_id); return; }
    var traces = entries.map(function(d, i) {
      var color = _HP_PALETTE[i % _HP_PALETTE.length];
      return plotlyLine(lbl, d[p50key] || [], color, d.name || ('Plant ' + i));
    });
    Plotly.react(c.div_id, traces,
      plotlyLayout({title: c.title + ' (' + c.unit + ') — Comparison', yaxis: {title: c.unit}}), _HC);
  });
  syncHover(_HP_CHART_IDS);
}

var _HP_CHART_IDS = HP_CHARTS.map(function(c) { return c.div_id; });

initPlantExplorer({
  tableId: 'hp-tbody',
  searchInputId: 'hp-search',
  detailContainerId: 'hp-detail',
  dataVar: 'HP',
  labelsVar: 'HP_DATES',
  renderDetail: renderHydroDetail
});

initComparisonMode({
  tableId: 'hp-tbody',
  dataVar: 'HP',
  labelsVar: 'HP_DATES',
  chartIds: _HP_CHART_IDS,
  renderComparison: renderHydroComparison,
  renderDetail: renderHydroDetail,
  maxCompare: 3
});
"""


def build_hydro_explorer(
    hydros_lf: pl.LazyFrame,
    hydro_meta: dict[int, dict],
    bus_names: dict[int, str],
    stage_dates: dict[int, str],
    bh_df: pl.DataFrame,
    hydro_bounds: pd.DataFrame,
    lp_bounds: pd.DataFrame,
    *,
    weights: ScenarioWeights,
) -> str:
    """Build the HTML for the hydro plant explorer sub-tab.

    Returns the complete HTML string (explorer layout + embedded JS + data).
    Returns a no-data paragraph if ``hydro_meta`` is empty.
    """
    if not hydro_meta:
        return "<p>No hydro plant data available.</p>"

    percentiles = _compute_hydro_percentiles(hydros_lf, bh_df, weights=weights)
    hydro_data, xdates = _build_hydro_json(
        hydro_meta=hydro_meta,
        percentiles=percentiles,
        stages=_percentile_stages(percentiles),
        stage_dates=stage_dates,
        bus_names=bus_names,
        hydro_bounds=hydro_bounds if hydro_bounds is not None else pd.DataFrame(),
        lp_bounds=lp_bounds if lp_bounds is not None else pd.DataFrame(),
        block_hours=_block_hours_dict(bh_df),
    )

    options = sorted(hydro_data.items(), key=lambda x: x[1]["name"])
    if not options:
        return "<p>No hydro plant data available.</p>"

    sections = _sections_for_columns(hydros_lf.collect_schema().names())
    explorer_html = (
        '<div class="explorer-container">'
        + _hydro_table_pane(options)
        + _hydro_detail_pane(sections)
        + "</div>"
    )
    hydro_charts = [
        {
            key: value
            for key, value in asdict(chart).items()
            if key not in ("column", "note")
        }
        for _, charts in sections
        for chart in charts
    ]
    return explorer_html + _explorer_script(
        "HP",
        hydro_data,
        xdates,
        f"var HP_CHARTS = {json_for_script(hydro_charts)};" + _HYDRO_EXPLORER_JS,
    )


# ---------------------------------------------------------------------------
# Tab interface
# ---------------------------------------------------------------------------


def can_render(data: DashboardData) -> bool:
    """Plant Explorer renders only when simulation data is available."""
    return data.simulation_available


def render(data: DashboardData) -> str:
    """Return the full HTML string for the Plant Explorer tab content area.

    Wraps the hydro and thermal sub-tabs in a sub-tab bar with switching.
    SUB_TAB_JS and PLANT_EXPLORER_JS are declared via REQUIRED_JS and emitted
    once in the document shell, not inline here.
    """
    hydro_content = build_hydro_explorer(
        hydros_lf=data.hydros_lf,
        hydro_meta=data.hydro_meta,
        bus_names=data.bus_names,
        stage_dates=data.stage_dates,
        bh_df=data.bh_df,
        hydro_bounds=data.hydro_bounds,
        lp_bounds=data.lp_bounds,
        weights=data.scenario_weights,
    )
    thermal_content = build_thermal_explorer(
        thermals_lf=data.thermals_lf,
        thermal_meta=data.thermal_meta,
        bus_names=data.bus_names,
        stage_dates=data.stage_dates,
        lp_bounds=data.lp_bounds,
        bh_df=data.bh_df,
        weights=data.scenario_weights,
    )

    sub_tab_bar = (
        '<div class="sub-tab-bar">'
        "<button class=\"sub-tab-btn active\" onclick=\"switchSubTab('plants-hydro', 'plants-explorer')\">Hydro</button>"
        "<button class=\"sub-tab-btn\" onclick=\"switchSubTab('plants-thermal', 'plants-explorer')\">Thermal</button>"
        "</div>"
    )

    hydro_panel = (
        '<div id="plants-hydro" class="sub-tab-panel" style="display:block;">'
        + hydro_content
        + "</div>"
    )
    thermal_panel = (
        '<div id="plants-thermal" class="sub-tab-panel" style="display:none;">'
        + thermal_content
        + "</div>"
    )

    group = (
        '<div data-subtab-group="plants-explorer">'
        + sub_tab_bar
        + hydro_panel
        + thermal_panel
        + "</div>"
    )

    return section_title("Plant Explorer") + group
