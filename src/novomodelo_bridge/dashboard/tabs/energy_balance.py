"""v2 Energy Balance tab — system-wide generation mix and per-bus breakdown.

Implements the sections of the Energy Balance tab (Tab 4):
  A. Metrics row — 6 cards (hydro, thermal, NCS GWh; deficit GWh;
     spillage m3/s; curtailment GWh).
  B. System generation mix hero chart — stacked area of hydro/thermal/NCS
     vs LP load (dashed overlay), stage-average MW.
  C. Generation by bus — collapsible facet with one subplot per
     non-fictitious bus.
  D. Deficit & Excess — two side-by-side charts, one line per bus,
     with mean+p50+p10-p90 band.
  E. Reservoir Storage — system aggregate trajectory with vol_min/vol_max
     reference lines, plus per-bus storage as % useful volume.
  F. NCS & Curtailment — NCS generation vs available capacity (left),
     curtailment by source horizontal bar chart (right).
  G. Stored Energy (EARM) — system p10/p50/p90 band plus per-bus bands.
  H. Natural Inflow Energy (ENA) — system p10/p50/p90 band.
  I. Hydro Flows and Violations — per plant flow or violation, the SIN
     p10/p50/p90 band with a p50 line per submarket (m3/s).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from novomodelo_bridge.dashboard.chart_helpers import (
    add_mean_p50_band,
    compute_percentiles,
    make_chart_card,
)
from novomodelo_bridge.dashboard.data import (
    _compute_lp_load,
    _stage_avg_mw,
    entity_name,
    has_output,
)
from novomodelo_bridge.dashboard.scenario_batches import reduce_in_scenario_batches
from novomodelo_bridge.novomodelo.row_layout import stage_level_rows
from novomodelo_bridge.novomodelo.scenario_weights import ScenarioWeights
from novomodelo_bridge.ui.html.document import (
    chart_grid,
    collapsible_section,
    metric_card,
    metrics_grid,
    section_title,
)
from novomodelo_bridge.ui.html.plotly import (
    LEGEND_DEFAULTS as _LEGEND,
)
from novomodelo_bridge.ui.html.plotly import (
    MARGIN_DEFAULTS as _MARGIN,
)
from novomodelo_bridge.ui.html.plotly import (
    apply_stage_date_axis,
    apply_standard_layout,
    stage_x_dates,
    stage_x_labels,
)
from novomodelo_bridge.ui.theme import BUS_COLORS, COLORS, GENERATION_COLORS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from novomodelo_bridge.dashboard.data import DashboardData, ScenarioRange

# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------

TAB_ID = "tab-energy-balance"
TAB_LABEL = "Energy Balance"
TAB_ORDER = 30

# ---------------------------------------------------------------------------
# Private metric helpers
# ---------------------------------------------------------------------------


def _compute_total_gwh(
    lf: pl.LazyFrame, mwh_col: str, weights: ScenarioWeights
) -> float:
    """Return mean total GWh across scenarios for *mwh_col*.

    Sums *mwh_col* per scenario, averages across scenarios with *weights*, then converts
    MWh to GWh (divide by 1000).  Returns ``0.0`` when the LazyFrame is
    empty, *mwh_col* is absent, or any computation error occurs.

    Args:
        lf: Simulation LazyFrame containing ``scenario_id`` and *mwh_col*.
        mwh_col: Column name holding energy values in MWh.

    Returns:
        Mean total GWh as a float, or ``0.0`` on any failure.
    """
    try:
        result = (
            lf.group_by("scenario_id")
            .agg(pl.col(mwh_col).sum())
            .pipe(weights.attach)
            .select(weights.mean(mwh_col))
            .collect(engine="streaming")
        )
        if result.height == 0:
            return 0.0
        value = result[mwh_col][0]
        return float(value) / 1_000.0 if value is not None else 0.0
    except (ValueError, TypeError, KeyError, pl.exceptions.ColumnNotFoundError):
        return 0.0


def _block_weighted_avg_rate(
    lf: pl.LazyFrame,
    col: str,
    bh_df: pl.DataFrame,
    weights: ScenarioWeights,
) -> float:
    """Return the block-hours-weighted horizon mean of a system-total rate.

    Sums *col* across entities per (scenario, stage, block), joins block
    hours, reduces to one Σ(col·hours)/Σ(hours) scalar per scenario over the
    whole horizon, then averages across scenarios with *weights* — mirrors the
    ``available_mw`` weighting in ``_render_ncs_curtailment``.  Returns
    ``0.0`` on any failure.

    Args:
        lf: Simulation LazyFrame containing ``scenario_id``, ``stage_id``,
            ``block_id``, and *col*.
        col: Rate column name to aggregate (e.g. m3/s), never an MWh
            accumulation.
        bh_df: Block-hours frame with ``stage_id``, ``block_id``, ``_bh``
            (``data.bh_df`` — the single shared block-hours source).

    Returns:
        Mean block-hours-weighted rate as a float, or ``0.0`` on any failure.
    """
    try:
        # col is a rate (m3/s) — weight by block hours (Σ(rate·hours)/Σ(hours)),
        # never a bare row sum (inflates the value by the row count).
        result = (
            lf.group_by(["scenario_id", "stage_id", "block_id"])
            .agg(pl.col(col).sum())
            .join(bh_df.lazy(), on=["stage_id", "block_id"])
            .group_by("scenario_id")
            .agg(
                (pl.col(col) * pl.col("_bh")).sum().alias("_w"),
                pl.col("_bh").sum().alias("_h"),
            )
            .with_columns((pl.col("_w") / pl.col("_h")).alias("_avg"))
            .pipe(weights.attach)
            .select(weights.mean("_avg"))
            .collect(engine="streaming")
        )
        if result.height == 0:
            return 0.0
        value = result["_avg"][0]
        return float(value) if value is not None else 0.0
    # degrade to 0.0 rather than raise — an absent/malformed rate column must
    # not crash the metrics row.
    except (ValueError, TypeError, KeyError, pl.exceptions.ColumnNotFoundError):
        return 0.0


# ---------------------------------------------------------------------------
# Section A — Metrics row
# ---------------------------------------------------------------------------


def _build_metrics_row(data: DashboardData) -> str:
    """Build a 6-card metrics grid for the Energy Balance tab.

    Cards: Hydro GWh, Thermal GWh, NCS GWh, Deficit GWh, Avg Spillage
    (m3/s), Curtailment GWh.

    Args:
        data: Full :class:`~novomodelo_bridge.dashboard.data.DashboardData` instance.

    Returns:
        An HTML string containing the section title and metrics grid.
    """
    hydro_gwh = _compute_total_gwh(
        data.hydros_lf, "generation_mwh", data.scenario_weights
    )
    thermal_gwh = _compute_total_gwh(
        data.thermals_lf, "generation_mwh", data.scenario_weights
    )
    ncs_gwh = _compute_total_gwh(data.ncs_lf, "generation_mwh", data.scenario_weights)

    # Deficit: filter to non-fictitious buses only
    try:
        deficit_gwh = _compute_total_gwh(
            data.buses_lf.filter(pl.col("bus_id").is_in(data.non_fictitious_bus_ids)),
            "deficit_mwh",
            data.scenario_weights,
        )
    except (ValueError, TypeError, KeyError, pl.exceptions.ColumnNotFoundError):
        deficit_gwh = 0.0

    # Spillage: expressed as average m3/s (not GWh — no productivity data here)
    spillage_avg = _block_weighted_avg_rate(
        data.hydros_lf, "spillage_m3s", data.bh_df, data.scenario_weights
    )

    # Curtailment: expressed in GWh
    curtailment_gwh = _compute_total_gwh(
        data.ncs_lf, "curtailment_mwh", data.scenario_weights
    )

    cards = [
        metric_card(
            f"{hydro_gwh:,.0f} GWh",
            "Total Hydro GWh",
            color=GENERATION_COLORS["hydro"],
        ),
        metric_card(
            f"{thermal_gwh:,.0f} GWh",
            "Total Thermal GWh",
            color=GENERATION_COLORS["thermal"],
        ),
        metric_card(
            f"{ncs_gwh:,.0f} GWh",
            "Total NCS GWh",
            color=GENERATION_COLORS["ncs"],
        ),
        metric_card(
            f"{deficit_gwh:,.0f} GWh",
            "Total Deficit GWh",
            color=COLORS["deficit"],
        ),
        metric_card(
            f"{spillage_avg:,.1f} m\u00b3/s",
            "Avg Spillage (m\u00b3/s)",
            color=COLORS["spillage"],
        ),
        metric_card(
            f"{curtailment_gwh:,.0f} GWh",
            "Total Curtailment GWh",
            color=COLORS["curtailment"],
        ),
    ]
    return section_title("Energy Metrics") + metrics_grid(cards)


# ---------------------------------------------------------------------------
# Section B — System generation mix hero chart
# ---------------------------------------------------------------------------


def _chart_gen_mix_hero(data: DashboardData) -> go.Figure:
    """Build the system-wide generation mix stacked area hero chart.

    Shows stage-average MW for hydro, thermal, and NCS (stacked areas) plus
    LP load as a dashed overlay.  Uses ``data.non_fictitious_bus_ids`` for
    the LP load filter instead of a hardcoded bus list.

    Args:
        data: Full :class:`~novomodelo_bridge.dashboard.data.DashboardData` instance.

    Returns:
        A :class:`plotly.graph_objects.Figure`.
    """
    h_gen = _stage_avg_mw(
        data.hydros_lf, "generation_mwh", data.stage_hours, data.scenario_weights
    )
    t_gen = _stage_avg_mw(
        data.thermals_lf, "generation_mwh", data.stage_hours, data.scenario_weights
    )
    n_gen = _stage_avg_mw(
        data.ncs_lf, "generation_mwh", data.stage_hours, data.scenario_weights
    )

    load_ser = _compute_lp_load(
        data.load_stats,
        data.load_factors_list,
        data.stage_hours,
        data.block_hours,
        bus_filter=data.non_fictitious_bus_ids,
    )

    stages = sorted({*h_gen, *t_gen, *n_gen}) or sorted(data.stage_hours)
    xlabels = stage_x_labels(stages, data.stage_labels)
    xdates = stage_x_dates(stages, data.stage_dates)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xdates,
            y=[h_gen.get(s, 0) for s in stages],
            name="Hydro",
            stackgroup="gen",
            mode="lines",
            line={"color": GENERATION_COLORS["hydro"]},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xdates,
            y=[t_gen.get(s, 0) for s in stages],
            name="Thermal",
            stackgroup="gen",
            mode="lines",
            line={"color": GENERATION_COLORS["thermal"]},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xdates,
            y=[n_gen.get(s, 0) for s in stages],
            name="NCS",
            stackgroup="gen",
            mode="lines",
            line={"color": GENERATION_COLORS["ncs"]},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xdates,
            y=[load_ser.get(s, 0) for s in stages],
            name="LP Load",
            line={"color": COLORS["load"], "width": 2.5, "dash": "dash"},
            mode="lines",
        )
    )
    fig.update_layout(
        xaxis_title="Stage",
        yaxis_title="MW",
        hovermode="x unified",
        legend=_LEGEND,
        margin=_MARGIN,
    )
    apply_stage_date_axis(fig, xdates, xlabels)
    return fig


# ---------------------------------------------------------------------------
# Section C — Generation by bus (collapsible facet)
# ---------------------------------------------------------------------------


class _BusGenerationSeries(NamedTuple):
    """Per-bus stage-average MW series on the stage axis shared by every subplot."""

    stages: list[int]
    xlabels: list[str]
    xdates: list[str]
    hydro: pl.DataFrame
    thermal: pl.DataFrame
    ncs: pl.DataFrame
    net_import: dict[int, dict[int, float]]


def _bus_stage_avg_mw(
    lf: pl.LazyFrame,
    mwh_col: str,
    hours_df: pl.DataFrame,
    weights: ScenarioWeights,
) -> pl.DataFrame:
    """Per-bus stage-average MW of *mwh_col* over *lf*, whose rows carry
    ``bus_id``; no row when *lf* has no output."""
    if not has_output(lf):
        return pl.DataFrame(
            schema={"stage_id": pl.Int32, "bus_id": pl.Int32, "_avg_mw": pl.Float64}
        )
    return (
        lf.group_by(["scenario_id", "stage_id", "bus_id"])
        .agg(pl.col(mwh_col).sum())
        .join(hours_df.lazy(), on="stage_id")
        .with_columns((pl.col(mwh_col) / pl.col("_hours")).alias("_avg_mw"))
        .pipe(weights.attach)
        .group_by(["stage_id", "bus_id"])
        .agg(weights.mean("_avg_mw"))
        .sort("stage_id")
        .collect(engine="streaming")
    )


def _with_plant_bus(
    lf: pl.LazyFrame, plant_key: str, bus_by_plant: Mapping[int, int]
) -> pl.LazyFrame:
    """*lf* with the ``bus_id`` of each row's plant, or as it is without output."""
    if not has_output(lf):
        return lf
    buses = pl.LazyFrame(
        {plant_key: list(bus_by_plant.keys()), "bus_id": list(bus_by_plant.values())}
    )
    return lf.join(buses, on=plant_key)


def _bus_net_import_mw(
    data: DashboardData,
    bus_ids: list[int],
    hours_df: pl.DataFrame,
) -> dict[int, dict[int, float]]:
    """Scenario-mean stage-average MW imported into each bus over its lines."""
    ex_import: dict[int, dict[int, float]] = {}
    for bus_id in bus_ids:
        parts: list[pl.DataFrame] = []
        for ln in data.line_meta:
            lid, src, tgt = ln["id"], ln["source_bus_id"], ln["target_bus_id"]
            if src != bus_id and tgt != bus_id:
                continue
            sign = 1.0 if tgt == bus_id else -1.0
            part = (
                data.exchanges_lf.filter(pl.col("line_id") == lid)
                .group_by(["scenario_id", "stage_id"])
                .agg((pl.col("net_flow_mwh") * sign).sum().alias("_imp_mwh"))
                .join(hours_df.lazy(), on="stage_id")
                .with_columns((pl.col("_imp_mwh") / pl.col("_hours")).alias("_mw"))
                .pipe(data.scenario_weights.attach)
                .group_by("stage_id")
                .agg(data.scenario_weights.mean("_mw"))
                .collect(engine="streaming")
            )
            parts.append(part)
        if parts:
            combined = pl.concat(parts)
            agg = (
                combined.group_by("stage_id").agg(pl.col("_mw").sum()).sort("stage_id")
            )
            ex_import[bus_id] = dict(
                zip(agg["stage_id"].to_list(), agg["_mw"].to_list())
            )
        else:
            ex_import[bus_id] = {}
    return ex_import


def _bus_generation_series(
    data: DashboardData, bus_ids: list[int]
) -> _BusGenerationSeries:
    """Per-bus hydro, thermal, NCS and net-import series for ``_chart_gen_by_bus``.

    Hydro generation comes per bus from ``simulation/hydro_bus_generation``,
    not from ``data.hydro_bus_map``: a plant split across buses, such as
    Itaipu, generates at each of them, and the map holds one bus per plant.
    """
    thermal_bus_map = {k: v["bus_id"] for k, v in data.thermal_meta.items()}
    hours_df = pl.DataFrame(
        {
            "stage_id": list(data.stage_hours.keys()),
            "_hours": list(data.stage_hours.values()),
        }
    )
    h_by_bus = _bus_stage_avg_mw(
        data.hydro_bus_generation_lf,
        "generation_mwh",
        hours_df,
        data.scenario_weights,
    )
    t_by_bus = _bus_stage_avg_mw(
        _with_plant_bus(data.thermals_lf, "thermal_id", thermal_bus_map),
        "generation_mwh",
        hours_df,
        data.scenario_weights,
    )
    n_by_bus = _bus_stage_avg_mw(
        _with_plant_bus(data.ncs_lf, "non_controllable_id", data.ncs_bus_map),
        "generation_mwh",
        hours_df,
        data.scenario_weights,
    )

    # Collect the union of stage IDs across all entity types
    stages_all = sorted(
        set(h_by_bus["stage_id"].to_list())
        | set(t_by_bus["stage_id"].to_list())
        | set(n_by_bus["stage_id"].to_list())
    )
    if not stages_all:
        stages_all = sorted(data.stage_hours.keys())
    return _BusGenerationSeries(
        stages=stages_all,
        xlabels=stage_x_labels(stages_all, data.stage_labels),
        xdates=stage_x_dates(stages_all, data.stage_dates),
        hydro=h_by_bus,
        thermal=t_by_bus,
        ncs=n_by_bus,
        net_import=_bus_net_import_mw(data, bus_ids, hours_df),
    )


def _bus_stage_map(df: pl.DataFrame, bus_id: int) -> dict[int, float]:
    """``stage_id -> _avg_mw`` for one bus of a ``_bus_stage_avg_mw`` frame."""
    sub = df.filter(pl.col("bus_id") == bus_id)
    return dict(zip(sub["stage_id"].to_list(), sub["_avg_mw"].to_list()))


def _bus_generation_traces(
    data: DashboardData,
    series: _BusGenerationSeries,
    bus_id: int,
    show_legend: bool,
) -> list[go.Scatter]:
    """Stacked generation and net-import areas plus the dashed LP load of one bus."""
    h_gen = _bus_stage_map(series.hydro, bus_id)
    t_gen = _bus_stage_map(series.thermal, bus_id)
    n_gen = _bus_stage_map(series.ncs, bus_id)
    load_s = _compute_lp_load(
        data.load_stats,
        data.load_factors_list,
        data.stage_hours,
        data.block_hours,
        bus_filter=[bus_id],
    )
    net_imp = series.net_import.get(bus_id, {})

    traces = [
        go.Scatter(
            x=series.xdates,
            y=[vals.get(s, 0) for s in series.stages],
            name=name,
            stackgroup=f"g{bus_id}",
            mode="lines",
            line={"color": color},
            legendgroup=lgroup,
            showlegend=show_legend,
        )
        for name, vals, color, lgroup in [
            ("Hydro", h_gen, GENERATION_COLORS["hydro"], "hydro"),
            ("Thermal", t_gen, GENERATION_COLORS["thermal"], "thermal"),
            ("NCS", n_gen, GENERATION_COLORS["ncs"], "ncs"),
            ("Net Import", net_imp, COLORS["exchange"], "import"),
        ]
    ]
    traces.append(
        go.Scatter(
            x=series.xdates,
            y=[load_s.get(s, 0) for s in series.stages],
            name="LP Load",
            mode="lines",
            line={"color": COLORS["load"], "width": 2, "dash": "dash"},
            legendgroup="load",
            showlegend=show_legend,
        )
    )
    return traces


def _chart_gen_by_bus(data: DashboardData) -> go.Figure:
    """Build subplots per non-fictitious bus: hydro+thermal+NCS+net import vs LP load.

    One row per bus in ``data.non_fictitious_bus_ids``.  Each subplot shows
    stacked area traces for hydro, thermal, and NCS generation plus a net
    import area trace and a dashed LP load overlay.  Y-axis scales are
    independent across buses.

    Args:
        data: Full :class:`~novomodelo_bridge.dashboard.data.DashboardData` instance.

    Returns:
        A :class:`plotly.graph_objects.Figure` with one subplot row per bus.
    """
    bus_ids = sorted(data.non_fictitious_bus_ids)
    n_buses = len(bus_ids)

    if n_buses == 0:
        fig = go.Figure()
        fig.update_layout(
            title="No non-fictitious buses found",
            legend=_LEGEND,
            margin=_MARGIN,
        )
        return fig

    series = _bus_generation_series(data, bus_ids)

    n_cols = 2
    n_rows = math.ceil(n_buses / n_cols)
    subplot_titles = [data.bus_names.get(b, str(b)) for b in bus_ids]
    # Pad to fill the grid
    while len(subplot_titles) < n_rows * n_cols:
        subplot_titles.append("")

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        shared_xaxes=False,
        subplot_titles=subplot_titles,
        vertical_spacing=0.18,
        horizontal_spacing=0.08,
    )

    for idx, bus_id in enumerate(bus_ids):
        row = idx // n_cols + 1
        col = idx % n_cols + 1
        for trace in _bus_generation_traces(data, series, bus_id, idx == 0):
            fig.add_trace(trace, row=row, col=col)

    fig.update_layout(
        height=350 * n_rows,
        legend=_LEGEND,
        margin=dict(l=60, r=30, t=80, b=50),
    )
    apply_stage_date_axis(fig, series.xdates, series.xlabels)
    return fig


# ---------------------------------------------------------------------------
# Section D — Deficit & Excess by bus (collapsible)
# ---------------------------------------------------------------------------


def _render_deficit_excess(data: DashboardData) -> str:
    """Build two side-by-side charts: deficit by bus (left) and excess by bus (right).

    Each chart shows one mean+p50+band line per non-fictitious bus.  Data
    source is ``buses_lf`` with columns ``deficit_mwh`` and ``excess_mwh``,
    converted to stage-average MW by dividing by stage hours.

    Args:
        data: Full :class:`~novomodelo_bridge.dashboard.data.DashboardData` instance.

    Returns:
        An HTML string: a ``collapsible_section`` wrapping a ``chart_grid``
        with two chart cards.
    """
    bus_ids = sorted(data.non_fictitious_bus_ids)
    hours_df = pl.DataFrame(
        {
            "stage_id": list(data.stage_hours.keys()),
            "_hours": list(data.stage_hours.values()),
        }
    )

    def _bus_mw_collected(col: str) -> pl.DataFrame:
        """Return per-(scenario, stage, bus) MW for *col* from buses_lf."""
        try:
            return (
                data.buses_lf.filter(pl.col("bus_id").is_in(bus_ids))
                .group_by(["scenario_id", "stage_id", "bus_id"])
                .agg(pl.col(col).sum())
                .join(hours_df.lazy(), on="stage_id")
                .with_columns((pl.col(col) / pl.col("_hours")).alias("_mw"))
                .select(["scenario_id", "stage_id", "bus_id", "_mw"])
                .sort("stage_id")
                .collect(engine="streaming")
            )
        except (pl.exceptions.ColumnNotFoundError, KeyError):
            return pl.DataFrame()

    def _bus_chart(col: str, title: str, y_label: str) -> go.Figure:
        """Build a go.Figure with one mean+p50+band line per bus."""
        raw = _bus_mw_collected(col)
        fig = go.Figure()
        if raw.is_empty():
            fig.add_annotation(
                text="No data.",
                showarrow=False,
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
            )
            fig.update_layout(
                xaxis_title="Stage", yaxis_title=y_label, legend=_LEGEND, margin=_MARGIN
            )
            return fig

        stages = sorted(raw["stage_id"].unique().to_list())
        xlabels = stage_x_labels(stages, data.stage_labels)
        xdates = stage_x_dates(stages, data.stage_dates)

        for i, bus_id in enumerate(bus_ids):
            sub = (
                raw.filter(pl.col("bus_id") == bus_id)
                .select(["scenario_id", "stage_id", "_mw"])
                .to_pandas()
            )
            if sub.empty:
                continue
            pct = compute_percentiles(
                sub, ["stage_id"], "_mw", weights=data.scenario_weights
            )
            # Map stage_id -> ISO date x-position (proportional date axis)
            pct["_x"] = pct["stage_id"].map(dict(zip(stages, xdates)))
            color = BUS_COLORS[i % len(BUS_COLORS)]
            bus_name = data.bus_names.get(bus_id, str(bus_id))
            add_mean_p50_band(fig, pct, "_x", bus_name, color)

        fig.update_layout(
            xaxis_title="Stage", yaxis_title=y_label, legend=_LEGEND, margin=_MARGIN
        )
        apply_stage_date_axis(fig, xdates, xlabels)
        return fig

    deficit_fig = _bus_chart("deficit_mwh", "Deficit by Bus", "Deficit (MW)")
    excess_fig = _bus_chart("excess_mwh", "Excess by Bus", "Excess (MW)")

    deficit_card = make_chart_card(
        deficit_fig,
        "Deficit by Bus (stage-avg MW)",
        "v2-energy-deficit-by-bus",
        height=420,
    )
    excess_card = make_chart_card(
        excess_fig,
        "Excess by Bus (stage-avg MW)",
        "v2-energy-excess-by-bus",
        height=420,
    )

    return collapsible_section(
        "Deficit & Excess",
        chart_grid([deficit_card, excess_card]),
        section_id="v2-energy-deficit-excess-section",
        default_collapsed=False,
    )


# ---------------------------------------------------------------------------
# Section E — Reservoir Storage (collapsible, collapsed by default)
# ---------------------------------------------------------------------------


def _vol_min_at(meta: dict, stage: int) -> float:
    return float(meta.get("vol_min_by_stage", {}).get(stage, meta.get("vol_min", 0)))


def _hydro_stage_values(
    data: DashboardData, columns: list[str], *, weighted: bool = False
) -> pl.LazyFrame:
    """One row per (scenario, stage, plant) with each of *columns* at stage level,
    from the stage row or the blocks of either layout of ``simulation/hydros``.

    With *weighted*, a column that only the blocks hold is their mean weighted by
    the hours of ``data.bh_df``.

    The rows are reduced one batch of scenarios at a time, so a column the hydros
    frame lacks raises :class:`polars.exceptions.ColumnNotFoundError` here, not
    when the result is collected.
    """
    block_hours = data.bh_df.rename({"_bh": "hours"}) if weighted else None

    def values_of(scenarios: ScenarioRange) -> pl.LazyFrame:
        start, stop = scenarios
        hydros_lf = data.hydros_lf
        if start is not None:
            hydros_lf = hydros_lf.filter(pl.col("scenario_id") >= start)
        if stop is not None:
            hydros_lf = hydros_lf.filter(pl.col("scenario_id") < stop)
        return stage_level_rows(hydros_lf, "hydro_id", columns, block_hours)

    return reduce_in_scenario_batches(
        values_of,
        data.scenario_ids,
        rows_per_scenario=data.bh_df.height * len(data.hydro_meta),
    )


def _sum_or_null(column: str) -> pl.Expr:
    return pl.when(pl.col(column).is_not_null().any()).then(pl.col(column).sum())


def _system_storage_pct_fig(data: DashboardData) -> go.Figure:
    """System storage as % of each stage's total useful volume: p10/p50/p90
    lines per stage."""
    try:
        sys_stor = (
            _hydro_stage_values(data, ["storage_final_hm3"])
            .group_by(["scenario_id", "stage_id"])
            .agg(_sum_or_null("storage_final_hm3"))
            .sort("stage_id")
            .collect(engine="streaming")
        )
    except (pl.exceptions.ColumnNotFoundError, KeyError):
        sys_stor = pl.DataFrame()

    stage_ids = [] if sys_stor.is_empty() else sys_stor["stage_id"].unique().to_list()
    total_vol_max = sum(float(m.get("vol_max", 0)) for m in data.hydro_meta.values())
    floor = {
        s: sum(_vol_min_at(m, s) for m in data.hydro_meta.values()) for s in stage_ids
    }
    useful = {s: total_vol_max - f for s, f in floor.items()}

    sys_fig = go.Figure()
    if any(u > 0 for u in useful.values()):
        df_sys = sys_stor.to_pandas()
        stage_floor = df_sys["stage_id"].map(floor)
        stage_useful = df_sys["stage_id"].map(useful)
        df_sys["_pct"] = (
            (df_sys["storage_final_hm3"] - stage_floor) / stage_useful * 100.0
        ).where(stage_useful > 0, 0.0)
        pct = compute_percentiles(
            df_sys, ["stage_id"], "_pct", weights=data.scenario_weights
        )
        stages = sorted(pct["stage_id"].tolist())
        xlabels_sys = stage_x_labels(stages, data.stage_labels)
        xdates_sys = stage_x_dates(stages, data.stage_dates)

        for q_col, q_name, dash in [
            ("p10", "P10", "dot"),
            ("p50", "P50", "solid"),
            ("p90", "P90", "dot"),
        ]:
            sys_fig.add_trace(
                go.Scatter(
                    x=xdates_sys,
                    y=pct[q_col].tolist(),
                    name=q_name,
                    mode="lines",
                    line={
                        "color": COLORS["hydro"],
                        "width": 2 if q_col == "p50" else 1.5,
                        "dash": dash,
                    },
                )
            )
        apply_stage_date_axis(sys_fig, xdates_sys, xlabels_sys)

    else:
        sys_fig.add_annotation(
            text="No data.",
            showarrow=False,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
        )

    sys_fig.update_layout(
        xaxis_title="Stage",
        yaxis_title="% Useful Volume",
        yaxis=dict(range=[0, 105]),
        hovermode="x unified",
        legend=_LEGEND,
        margin=_MARGIN,
    )
    return sys_fig


def _bus_useful_volumes(
    data: DashboardData, stage_ids: list[int]
) -> tuple[dict[int, dict[int, float]], dict[int, dict[int, float]]]:
    """Per-bus ``(useful volume, floor)`` totals in hm³ over the bus's hydros at
    each of *stage_ids*, as ``{bus_id: {stage_id: hm³}}``."""
    bus_useful_vol: dict[int, dict[int, float]] = {}
    bus_vol_min: dict[int, dict[int, float]] = {}
    for hid, bus_id in data.hydro_bus_map.items():
        meta = data.hydro_meta.get(hid, {})
        vol_max = float(meta.get("vol_max", 0))
        useful = bus_useful_vol.setdefault(bus_id, {})
        floor = bus_vol_min.setdefault(bus_id, {})
        for stage in stage_ids:
            vol_min = _vol_min_at(meta, stage)
            useful[stage] = useful.get(stage, 0.0) + vol_max - vol_min
            floor[stage] = floor.get(stage, 0.0) + vol_min
    return bus_useful_vol, bus_vol_min


def _bus_storage_pct_fig(data: DashboardData, active_bus_ids: list[int]) -> go.Figure:
    """Per-bus storage as % of useful volume, one subplot per bus, or a no-data figure."""
    try:
        hbus_df = pl.DataFrame(
            {
                "hydro_id": list(data.hydro_bus_map.keys()),
                "bus_id": list(data.hydro_bus_map.values()),
            }
        )
        bus_stor = (
            _hydro_stage_values(data, ["storage_final_hm3"])
            .join(hbus_df.lazy(), on="hydro_id")
            .filter(pl.col("bus_id").is_in(active_bus_ids))
            .group_by(["scenario_id", "stage_id", "bus_id"])
            .agg(_sum_or_null("storage_final_hm3"))
            .sort("stage_id")
            .collect(engine="streaming")
        )
    except (pl.exceptions.ColumnNotFoundError, KeyError):
        bus_stor = pl.DataFrame()

    n_buses = len(active_bus_ids)
    if n_buses > 0 and not bus_stor.is_empty():
        n_cols_bus = 2
        n_rows_bus = math.ceil(n_buses / n_cols_bus)
        bus_titles = [data.bus_names.get(b, str(b)) for b in active_bus_ids]
        while len(bus_titles) < n_rows_bus * n_cols_bus:
            bus_titles.append("")

        bus_fig = make_subplots(
            rows=n_rows_bus,
            cols=n_cols_bus,
            shared_xaxes=False,
            subplot_titles=bus_titles,
            vertical_spacing=0.18,
            horizontal_spacing=0.08,
        )
        all_stages = sorted(bus_stor["stage_id"].unique().to_list())
        xlabels = stage_x_labels(all_stages, data.stage_labels)
        xdates = stage_x_dates(all_stages, data.stage_dates)
        bus_useful_vol, bus_vol_min = _bus_useful_volumes(data, all_stages)

        for idx, bus_id in enumerate(active_bus_ids):
            row = idx // n_cols_bus + 1
            col = idx % n_cols_bus + 1
            sub = bus_stor.filter(pl.col("bus_id") == bus_id).to_pandas()
            useful_vol = sub["stage_id"].map(bus_useful_vol.get(bus_id, {}))
            vmin = sub["stage_id"].map(bus_vol_min.get(bus_id, {}))
            sub = sub.copy()
            sub["_pct"] = (
                (sub["storage_final_hm3"] - vmin) / useful_vol * 100.0
            ).where(useful_vol > 0.0, 0.0)

            pct = compute_percentiles(
                sub, ["stage_id"], "_pct", weights=data.scenario_weights
            )
            pct["_x"] = pct["stage_id"].map(dict(zip(all_stages, xdates)))
            color = BUS_COLORS[idx % len(BUS_COLORS)]
            bus_name = data.bus_names.get(bus_id, str(bus_id))
            add_mean_p50_band(bus_fig, pct, "_x", bus_name, color, row=row, col=col)
            bus_fig.update_yaxes(title_text="%", row=row, col=col)

        bus_fig.update_layout(
            height=320 * n_rows_bus + 60,
            legend=_LEGEND,
            margin=dict(l=60, r=30, t=80, b=50),
        )
        apply_stage_date_axis(bus_fig, xdates, xlabels)
    else:
        bus_fig = go.Figure()
        bus_fig.add_annotation(
            text="No data.", showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5
        )
        bus_fig.update_layout(legend=_LEGEND, margin=_MARGIN)
    return bus_fig


def _render_reservoir_storage(data: DashboardData) -> str:
    """Build system aggregate storage trajectory and per-bus storage % charts.

    Left chart: sum of ``storage_final_hm3`` across all hydros per stage, as
    p10/p50/p90 percentages of the system useful volume at that stage.

    Right chart: per-bus storage as percentage of useful volume
    (``vol_max`` less the stage floor, over the hydros in that bus), one
    subplot per non-fictitious bus that has hydros.

    Args:
        data: Full :class:`~novomodelo_bridge.dashboard.data.DashboardData` instance.

    Returns:
        An HTML string: a ``collapsible_section`` wrapping a ``chart_grid``
        with two chart cards.
    """
    bus_ids = sorted(data.non_fictitious_bus_ids)
    sys_fig = _system_storage_pct_fig(data)

    hydro_bus_ids = set(data.hydro_bus_map.values())
    active_bus_ids = [b for b in bus_ids if b in hydro_bus_ids]
    bus_fig = _bus_storage_pct_fig(data, active_bus_ids)
    n_buses = len(active_bus_ids)

    sys_card = make_chart_card(
        sys_fig,
        "Aggregate Storage Trajectory (% useful volume)",
        "v2-energy-storage-system",
        height=420,
    )
    n_rows_bus_h = math.ceil(n_buses / 2) if n_buses > 0 else 1
    bus_card = make_chart_card(
        bus_fig,
        "Storage by Bus (% useful volume)",
        "v2-energy-storage-by-bus",
        height=max(320 * n_rows_bus_h + 60, 420),
    )

    content = chart_grid([sys_card], single=True) + chart_grid([bus_card], single=True)
    return collapsible_section(
        "Reservoir Storage",
        content,
        section_id="v2-energy-storage-section",
        default_collapsed=False,
    )


# ---------------------------------------------------------------------------
# Section G — Stored Energy (EARM) and Section H — Natural Inflow Energy (ENA)
# ---------------------------------------------------------------------------


def _aggregate_hydro_column(stage: pl.LazyFrame, column: str) -> pl.DataFrame:
    """Sum *column* of the stage-level plant rows *stage* (see
    :func:`_hydro_stage_values`) per (scenario_id, stage_id).
    """
    return (
        stage.group_by(["scenario_id", "stage_id"])
        .agg(_sum_or_null(column))
        .sort("stage_id")
        .collect(engine="streaming")
    )


def _aggregate_hydro_column_by_bus(
    data: DashboardData, stage: pl.LazyFrame, column: str
) -> pl.DataFrame:
    """Sum *column* across hydros per (scenario_id, stage_id, bus_id)."""
    hbus_df = pl.DataFrame(
        {
            "hydro_id": list(data.hydro_bus_map.keys()),
            "bus_id": list(data.hydro_bus_map.values()),
        }
    )
    return (
        stage.join(hbus_df.lazy(), on="hydro_id")
        .group_by(["scenario_id", "stage_id", "bus_id"])
        .agg(_sum_or_null(column))
        .sort("stage_id")
        .collect(engine="streaming")
    )


def _energy_quantiles_fig(
    df: pl.DataFrame,
    value_col: str,
    *,
    stage_labels: dict[int, str],
    stage_dates: dict[int, str],
    y_title: str,
    color: str,
    weights: ScenarioWeights,
    scale: float = 1.0,
) -> go.Figure:
    """Build a stage-axis p10/p50/p90 figure from a (scenario, stage, value) frame.

    *scale* is applied to the value (e.g. 1/1000 to convert MWh→GWh); the
    percentiles use *weights*.
    """
    fig = go.Figure()
    if df.is_empty():
        fig.add_annotation(
            text="No data.",
            showarrow=False,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
        )
        fig.update_layout(margin=_MARGIN, legend=_LEGEND)
        return fig

    pdf = df.to_pandas().copy()
    pdf["_scaled"] = pdf[value_col] * scale
    pct = compute_percentiles(pdf, ["stage_id"], "_scaled", weights=weights)
    stages = sorted(pct["stage_id"].tolist())
    xlabels = stage_x_labels(stages, stage_labels)
    xdates = stage_x_dates(stages, stage_dates)

    for q_col, q_name, dash in [
        ("p10", "P10", "dot"),
        ("p50", "P50", "solid"),
        ("p90", "P90", "dot"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=xdates,
                y=pct[q_col].tolist(),
                name=q_name,
                mode="lines",
                line={
                    "color": color,
                    "width": 2 if q_col == "p50" else 1.5,
                    "dash": dash,
                },
            )
        )

    fig.update_layout(
        xaxis_title="Stage",
        yaxis_title=y_title,
        hovermode="x unified",
        legend=_LEGEND,
        margin=_MARGIN,
    )
    apply_stage_date_axis(fig, xdates, xlabels)
    return fig


def _render_stored_energy(data: DashboardData) -> str:
    """Stored energy (EARM) section.

    Uses novomodelo HEAD's ``stored_energy_final_mwh`` column (per (stage, block,
    hydro)). For each (scenario, stage) sums across all hydros of the stage row,
    converts MWh→GWh, and renders a p10/p50/p90 band. Optionally a per-bus
    breakdown chart alongside.

    Degrades gracefully when the column is absent in the simulation output.
    """
    try:
        stage = _hydro_stage_values(data, ["stored_energy_final_mwh"])
    except pl.exceptions.ColumnNotFoundError:
        return ""
    sys_df = _aggregate_hydro_column(stage, "stored_energy_final_mwh")
    by_bus_df = _aggregate_hydro_column_by_bus(data, stage, "stored_energy_final_mwh")

    if sys_df.is_empty():
        # Column absent — don't render the section at all to avoid an empty card.
        return ""

    sys_fig = _energy_quantiles_fig(
        sys_df,
        "stored_energy_final_mwh",
        stage_labels=data.stage_labels,
        stage_dates=data.stage_dates,
        weights=data.scenario_weights,
        y_title="System EARM (GWh)",
        color=COLORS["hydro"],
        scale=1.0 / 1000.0,
    )

    sys_card = make_chart_card(
        sys_fig,
        "Stored Energy (EARM) — System Aggregate (GWh)",
        "v2-energy-earm-system",
        height=420,
    )

    if not by_bus_df.is_empty():
        bus_ids = sorted(by_bus_df["bus_id"].unique().to_list())
        bus_ids = [b for b in bus_ids if b in data.non_fictitious_bus_ids]
        n_cols = 2
        n_rows = math.ceil(max(len(bus_ids), 1) / n_cols)
        titles = [data.bus_names.get(b, str(b)) for b in bus_ids]
        while len(titles) < n_rows * n_cols:
            titles.append("")

        bus_fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            shared_xaxes=False,
            subplot_titles=titles,
            vertical_spacing=0.18,
            horizontal_spacing=0.08,
        )
        all_stages = sorted(by_bus_df["stage_id"].unique().to_list())
        xlabels = stage_x_labels(all_stages, data.stage_labels)
        xdates = stage_x_dates(all_stages, data.stage_dates)
        for idx, bus_id in enumerate(bus_ids):
            row = idx // n_cols + 1
            col = idx % n_cols + 1
            sub = by_bus_df.filter(pl.col("bus_id") == bus_id).to_pandas().copy()
            sub["_gwh"] = sub["stored_energy_final_mwh"] / 1000.0
            pct = compute_percentiles(
                sub, ["stage_id"], "_gwh", weights=data.scenario_weights
            )
            pct["_x"] = pct["stage_id"].map(dict(zip(all_stages, xdates)))
            color = BUS_COLORS[idx % len(BUS_COLORS)]
            add_mean_p50_band(
                bus_fig,
                pct,
                "_x",
                data.bus_names.get(bus_id, str(bus_id)),
                color,
                row=row,
                col=col,
            )
            bus_fig.update_yaxes(title_text="GWh", row=row, col=col)

        bus_fig.update_layout(
            height=320 * n_rows + 60,
            legend=_LEGEND,
            margin=dict(l=60, r=30, t=80, b=50),
        )
        apply_stage_date_axis(bus_fig, xdates, xlabels)
        bus_card = make_chart_card(
            bus_fig,
            "EARM by Bus (GWh)",
            "v2-energy-earm-by-bus",
            height=max(320 * n_rows + 60, 420),
        )
        content = chart_grid([sys_card], single=True) + chart_grid(
            [bus_card], single=True
        )
    else:
        content = chart_grid([sys_card], single=True)

    return collapsible_section(
        "Stored Energy (EARM)",
        content,
        section_id="v2-energy-earm-section",
        default_collapsed=False,
    )


def _render_inflow_energy(data: DashboardData) -> str:
    """Natural inflow energy (ENA) section.

    Uses ``incremental_inflow_energy_mw`` (a power, MW). System aggregate sums
    across hydros per (scenario, stage) and shows the
    p10/p50/p90 band. Returns an empty string when the column is absent.
    """
    try:
        stage = _hydro_stage_values(data, ["incremental_inflow_energy_mw"])
    except pl.exceptions.ColumnNotFoundError:
        return ""
    sys_df = _aggregate_hydro_column(stage, "incremental_inflow_energy_mw")
    if sys_df.is_empty():
        return ""

    sys_fig = _energy_quantiles_fig(
        sys_df,
        "incremental_inflow_energy_mw",
        stage_labels=data.stage_labels,
        stage_dates=data.stage_dates,
        weights=data.scenario_weights,
        y_title="System ENA (MW)",
        color=GENERATION_COLORS.get("hydro", COLORS["hydro"]),
    )

    sys_card = make_chart_card(
        sys_fig,
        "Natural Inflow Energy (ENA) — System Aggregate (MW)",
        "v2-energy-ena-system",
        height=420,
    )

    return collapsible_section(
        "Natural Inflow Energy (ENA)",
        chart_grid([sys_card], single=True),
        section_id="v2-energy-ena-section",
        default_collapsed=False,
    )


# ---------------------------------------------------------------------------
# Section I — Hydro Flows and Violations
# ---------------------------------------------------------------------------

# (column, label, chart id suffix); every column is a per-block rate in m³/s.
# ``total_inflow_m3s`` is not listed: summed over the plants it counts the same
# water at every plant it passes.
_HYDRO_FLOWS: tuple[tuple[str, str, str], ...] = (
    ("withdrawal_m3s", "Realized Withdrawal", "withdrawal"),
    ("diverted_outflow_m3s", "Diverted Outflow", "diverted-outflow"),
    ("diverted_inflow_m3s", "Diverted Inflow", "diverted-inflow"),
    ("pumped_out_m3s", "Pumped Out", "pumped-out"),
    ("pumped_in_m3s", "Pumped In", "pumped-in"),
    ("evaporation_violation_pos_m3s", "Evaporation Slack Pos", "evaporation-slack-pos"),
    ("evaporation_violation_neg_m3s", "Evaporation Slack Neg", "evaporation-slack-neg"),
    ("turbined_slack_m3s", "Turbined Minimum Slack", "turbined-minimum-slack"),
    ("outflow_slack_below_m3s", "Outflow Minimum Slack", "outflow-minimum-slack"),
)


def _stage_mean_hydro_flows(
    data: DashboardData, columns: list[str], *, by_bus: bool
) -> pl.DataFrame:
    """Stage mean of the plant sum of each m³/s column.

    Each plant's stage value is its stage row's, or the mean of its blocks
    weighed by hours (Σ(rate·hours)/Σ(hours)), never summed (see
    :func:`_hydro_stage_values`). With *by_bus* a plant counts at its home bus,
    ``data.hydro_bus_map``, and one without a home bus drops out; without it
    every plant counts.
    """
    keys = ["scenario_id", "stage_id"]
    lf = _hydro_stage_values(data, columns, weighted=True)
    if by_bus:
        keys.append("bus_id")
        home_bus = pl.DataFrame(
            {
                "hydro_id": list(data.hydro_bus_map),
                "bus_id": list(data.hydro_bus_map.values()),
            },
            schema={"hydro_id": pl.Int64, "bus_id": pl.Int64},
        )
        lf = lf.join(home_bus.lazy(), on="hydro_id")
    return (
        lf.group_by(keys)
        .agg([_sum_or_null(column) for column in columns])
        .collect(engine="streaming")
    )


def _render_hydro_flows(data: DashboardData) -> str:
    """Hydro flows and violations section: one card per ``_HYDRO_FLOWS`` column.

    Each card shows the SIN p10/p50/p90 band and one p50 line per non-fictitious
    submarket, in m³/s. Returns an empty string when the hydros frame holds none
    of the columns.
    """
    schema = data.hydros_lf.collect_schema()
    flows = [flow for flow in _HYDRO_FLOWS if flow[0] in schema]
    if not flows:
        return ""

    columns = [column for column, _, _ in flows]
    sin_df = _stage_mean_hydro_flows(data, columns, by_bus=False)
    bus_df = _stage_mean_hydro_flows(data, columns, by_bus=True)
    bus_ids = sorted(
        bus_id
        for bus_id in bus_df["bus_id"].unique().to_list()
        if bus_id in data.non_fictitious_bus_ids
    )

    cards: list[str] = []
    for column, label, chart_id in flows:
        fig = _energy_quantiles_fig(
            sin_df,
            column,
            stage_labels=data.stage_labels,
            stage_dates=data.stage_dates,
            weights=data.scenario_weights,
            y_title="m³/s",
            color=COLORS["hydro"],
        )
        for idx, bus_id in enumerate(bus_ids):
            pct = compute_percentiles(
                bus_df.filter(pl.col("bus_id") == bus_id),
                ["stage_id"],
                column,
                weights=data.scenario_weights,
            )
            fig.add_trace(
                go.Scatter(
                    x=stage_x_dates(pct["stage_id"].tolist(), data.stage_dates),
                    y=pct["p50"].tolist(),
                    name=data.bus_names.get(bus_id, str(bus_id)),
                    mode="lines",
                    line={"color": BUS_COLORS[idx % len(BUS_COLORS)], "width": 1.5},
                )
            )
        cards.append(
            make_chart_card(
                fig,
                f"{label} — SIN P10–P50–P90 and Submarket P50 (m³/s)",
                f"v2-energy-hydro-{chart_id}",
                height=420,
            )
        )

    return collapsible_section(
        "Hydro Flows and Violations",
        chart_grid(cards),
        section_id="v2-energy-hydro-flows-section",
        default_collapsed=True,
    )


# ---------------------------------------------------------------------------
# Section F — NCS & Curtailment (collapsible, collapsed by default)
# ---------------------------------------------------------------------------


def _chart_curtailment_by_source(data: DashboardData) -> go.Figure | None:
    """Build a horizontal bar chart of total curtailment GWh per NCS source.

    Aggregates ``curtailment_mwh`` by summing over stages and blocks per
    scenario, then takes the mean across scenarios.  Converts MWh to GWh.
    Bars are sorted descending by curtailment volume.  Hover text shows
    source name, GWh value, and percentage of total curtailment.

    Returns ``None`` when ``curtailment_mwh`` is missing, all values are
    zero, or the result DataFrame is empty.

    Args:
        data: Full :class:`~novomodelo_bridge.dashboard.data.DashboardData`
            instance.  Uses ``data.ncs_lf`` and ``data.names``.

    Returns:
        A :class:`plotly.graph_objects.Figure` with horizontal bars, or
        ``None`` when no curtailment data is available.
    """
    try:
        curt_df = (
            data.ncs_lf.group_by(["scenario_id", "non_controllable_id"])
            .agg(pl.col("curtailment_mwh").sum())
            .pipe(data.scenario_weights.attach)
            .group_by("non_controllable_id")
            .agg(data.scenario_weights.mean("curtailment_mwh"))
            .sort("curtailment_mwh", descending=True)
            .collect(engine="streaming")
        )
    except (pl.exceptions.ColumnNotFoundError, KeyError):
        return None

    if curt_df.is_empty() or curt_df["curtailment_mwh"].sum() == 0:
        return None

    ncs_ids = curt_df["non_controllable_id"].to_list()
    gwh_values = [v / 1_000.0 for v in curt_df["curtailment_mwh"].to_list()]
    total_gwh = sum(gwh_values)
    names_list = [
        entity_name(data.names, "non_controllable_sources", nid) for nid in ncs_ids
    ]

    # Filter out zero-curtailment sources
    filtered = [(n, g) for n, g in zip(names_list, gwh_values) if g > 0]
    if not filtered:
        return None
    names_f, gwh_f = zip(*filtered)

    fig = go.Figure(
        go.Bar(
            x=list(gwh_f),
            y=list(names_f),
            orientation="h",
            marker_color=COLORS["curtailment"],
            text=[f"{g:.1f} GWh ({g / total_gwh * 100:.1f}%)" for g in gwh_f],
            textposition="auto",
        )
    )
    apply_standard_layout(
        fig,
        xaxis_title="Curtailment (GWh)",
        yaxis=dict(autorange="reversed"),
    )
    return fig


def _render_ncs_curtailment(data: DashboardData) -> str:
    """Build NCS generation vs available capacity and curtailment by source charts.

    Left chart: stacked area of NCS generation (mean per stage, stage-avg MW)
    with an overlay line for available capacity (block-hours-weighted mean
    ``available_mw`` per stage).

    Right chart: horizontal bar chart of total curtailment GWh per NCS source,
    sorted descending by volume (via :func:`_chart_curtailment_by_source`).
    Falls back to a "No curtailment recorded" annotation when all values are
    zero or the ``curtailment_mwh`` column is absent.

    Args:
        data: Full :class:`~novomodelo_bridge.dashboard.data.DashboardData` instance.

    Returns:
        An HTML string: a ``collapsible_section`` wrapping a ``chart_grid``
        with two chart cards.
    """
    hours_df = pl.DataFrame(
        {
            "stage_id": list(data.stage_hours.keys()),
            "_hours": list(data.stage_hours.values()),
        }
    )
    # Build block-hours lookup LazyFrame for available_mw weighting
    bh_lazy = data.bh_df.lazy()

    # ------------------------------------------------------------------
    # NCS generation (stage-avg MW, mean across scenarios)
    # ------------------------------------------------------------------
    try:
        ncs_gen_raw = (
            data.ncs_lf.group_by(["scenario_id", "stage_id"])
            .agg(pl.col("generation_mwh").sum())
            .join(hours_df.lazy(), on="stage_id")
            .with_columns(
                (pl.col("generation_mwh") / pl.col("_hours")).alias("_gen_mw")
            )
            .pipe(data.scenario_weights.attach)
            .group_by("stage_id")
            .agg(data.scenario_weights.mean("_gen_mw"))
            .sort("stage_id")
            .collect(engine="streaming")
        )
    except (pl.exceptions.ColumnNotFoundError, KeyError):
        ncs_gen_raw = pl.DataFrame()

    # ------------------------------------------------------------------
    # NCS available capacity (block-hours-weighted mean per stage,
    # then mean across scenarios)
    # ------------------------------------------------------------------
    try:
        # Sum available_mw across entities per (scenario, stage, block),
        # then weight by block hours for stage-average MW.
        ncs_avail_raw = (
            data.ncs_lf.group_by(["scenario_id", "stage_id", "block_id"])
            .agg(pl.col("available_mw").sum())
            .join(bh_lazy, on=["stage_id", "block_id"])
            .group_by(["scenario_id", "stage_id"])
            .agg(
                (pl.col("available_mw") * pl.col("_bh")).sum().alias("_wmw"),
                pl.col("_bh").sum().alias("_bh_sum"),
            )
            .with_columns((pl.col("_wmw") / pl.col("_bh_sum")).alias("_avail_mw"))
            .pipe(data.scenario_weights.attach)
            .group_by("stage_id")
            .agg(data.scenario_weights.mean("_avail_mw"))
            .sort("stage_id")
            .collect(engine="streaming")
        )
    except (pl.exceptions.ColumnNotFoundError, KeyError):
        ncs_avail_raw = pl.DataFrame()

    # ------------------------------------------------------------------
    # Build left chart: generation stacked area + available capacity overlay
    # ------------------------------------------------------------------
    gen_fig = go.Figure()

    if not ncs_gen_raw.is_empty():
        stages = sorted(ncs_gen_raw["stage_id"].to_list())
        xlabels = stage_x_labels(stages, data.stage_labels)
        xdates = stage_x_dates(stages, data.stage_dates)
        gen_map = dict(
            zip(ncs_gen_raw["stage_id"].to_list(), ncs_gen_raw["_gen_mw"].to_list())
        )

        # Available capacity area (blue, behind generation)
        if not ncs_avail_raw.is_empty():
            avail_map = dict(
                zip(
                    ncs_avail_raw["stage_id"].to_list(),
                    ncs_avail_raw["_avail_mw"].to_list(),
                )
            )
            gen_fig.add_trace(
                go.Scatter(
                    x=xdates,
                    y=[avail_map.get(s, 0) for s in stages],
                    name="Available Capacity",
                    fill="tozeroy",
                    fillcolor="rgba(59,130,246,0.2)",
                    mode="lines",
                    line={"color": "#3B82F6", "width": 1.5},
                )
            )

        # Generation area (green, on top)
        gen_fig.add_trace(
            go.Scatter(
                x=xdates,
                y=[gen_map.get(s, 0) for s in stages],
                name="NCS Generation",
                fill="tozeroy",
                fillcolor="rgba(16,185,129,0.4)",
                mode="lines",
                line={"color": GENERATION_COLORS["ncs"], "width": 2},
            )
        )
        apply_stage_date_axis(gen_fig, xdates, xlabels)
    else:
        gen_fig.add_annotation(
            text="No data.", showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5
        )

    gen_fig.update_layout(
        xaxis_title="Stage",
        yaxis_title="MW",
        hovermode="x unified",
        legend=_LEGEND,
        margin=_MARGIN,
    )

    # ------------------------------------------------------------------
    # Build right chart: curtailment by source (horizontal bar)
    # ------------------------------------------------------------------
    curtail_by_source_fig = _chart_curtailment_by_source(data)

    if curtail_by_source_fig is None:
        curtail_by_source_fig = go.Figure()
        curtail_by_source_fig.add_annotation(
            text="No curtailment recorded.",
            showarrow=False,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
        )

    gen_card = make_chart_card(
        gen_fig,
        "NCS Generation vs Available Capacity (stage-avg MW)",
        "v2-energy-ncs-gen-avail",
        height=420,
    )
    curtail_card = make_chart_card(
        curtail_by_source_fig,
        "Curtailment by Source (mean GWh, sorted by volume)",
        "v2-energy-ncs-curtailment",
        height=420,
    )

    return collapsible_section(
        "NCS & Curtailment",
        chart_grid([gen_card, curtail_card]),
        section_id="v2-energy-ncs-section",
        default_collapsed=False,
    )


# ---------------------------------------------------------------------------
# Section B — Interactive hero section with scenario selector
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tab interface
# ---------------------------------------------------------------------------


def can_render(data: DashboardData) -> bool:
    """Energy Balance tab renders only when simulation data is available."""
    return data.simulation_available


def render(data: DashboardData) -> str:
    """Return the full HTML string for the v2 Energy Balance tab content area.

    Sections:
      A. 6-card metrics row.
      B. System generation mix hero chart (stacked area + LP load).
      C. Generation by bus — collapsible facet, one subplot per
         non-fictitious bus.
      D. Deficit & Excess — two side-by-side per-bus charts with
         mean+p50+band, expanded by default.
      E. Reservoir Storage — system aggregate trajectory + per-bus %,
         collapsed by default.
      F. NCS & Curtailment — generation vs available + curtailment bar,
         collapsed by default.
      G. Stored Energy (EARM) — system band plus per-bus bands.
      H. Natural Inflow Energy (ENA) — system band.
      I. Hydro Flows and Violations — SIN band and submarket p50 lines of each
         plant flow, collapsed by default.

    Args:
        data: Full :class:`~novomodelo_bridge.dashboard.data.DashboardData` instance.

    Returns:
        An HTML string ready to be inserted into the tab content area.
    """
    # Section A — metrics row
    metrics_html = _build_metrics_row(data)

    # Section B — static hero chart (mean stacked area + load)
    hero_fig = _chart_gen_mix_hero(data)
    hero_html = chart_grid(
        [
            make_chart_card(
                hero_fig,
                "System Generation Mix vs Load (mean, stage-avg MW)",
                "v2-energy-gen-mix-hero",
                height=420,
            )
        ],
        single=True,
    )

    # Section C — generation by bus (collapsible, default expanded)
    by_bus_fig = _chart_gen_by_bus(data)
    n_buses = len(data.non_fictitious_bus_ids)
    by_bus_html = collapsible_section(
        "Generation by Bus",
        chart_grid(
            [
                make_chart_card(
                    by_bus_fig,
                    "Generation + Net Import vs LP Load by Bus (stage-avg MW)",
                    "v2-energy-gen-by-bus",
                    height=max(350 * ((n_buses + 1) // 2), 400),
                )
            ],
            single=True,
        ),
        section_id="v2-energy-gen-by-bus-section",
        default_collapsed=False,
    )

    # Section D — deficit & excess (collapsible, default expanded)
    deficit_excess_html = _render_deficit_excess(data)

    # Section E — reservoir storage (collapsible, default collapsed)
    storage_html = _render_reservoir_storage(data)

    # Section G — stored energy (EARM), new novomodelo HEAD columns; renders empty
    # string when the simulation output lacks the energy columns.
    earm_html = _render_stored_energy(data)

    # Section H — natural inflow energy (ENA), new novomodelo HEAD column.
    ena_html = _render_inflow_energy(data)

    hydro_flows_html = _render_hydro_flows(data)

    # Section F — NCS & curtailment (collapsible, default collapsed)
    ncs_html = _render_ncs_curtailment(data)

    return (
        metrics_html
        + hero_html
        + by_bus_html
        + deficit_excess_html
        + storage_html
        + earm_html
        + ena_html
        + hydro_flows_html
        + ncs_html
    )
