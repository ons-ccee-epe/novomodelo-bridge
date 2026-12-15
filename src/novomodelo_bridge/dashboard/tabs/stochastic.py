"""v2 Stochastic Model tab — inflow, correlation, indicator, noise and AR sections.

Displays collapsible sections:
  Reading notes — the scenario scheme, residual distribution, burn-in and
     autocorrelation lag the statistics were computed under, then the findings
     of ``data.inflow_quality.findings``.
  A. System-Wide Inflow — hero chart of the season mean ± std of the history,
     the simulation and the fitted model.
  B. Inflow by Bus — 2x2 faceted subplots for the first 4 non-fictitious buses.
  C. Per-Hydro Explorer — dropdown selector showing one hydro at a time.
  D. Spatial Correlation — per-pair correlation heatmaps of the history, the
     simulation and the fitted model, by season.
  Inflow Indicators — every statistic of the table except the per-pair plant
     correlation, by entity, with the history, the simulation and the fitted
     model side by side.
  E. Noise Diagnostics — noise histogram and stage-grouped box plot.
  F. AR Model Summary — AR order distribution and reduction reasons.

Sections A to D and Inflow Indicators read ``data.inflow_quality.table`` and
compute no statistic of their own. Sections E and F read the stochastic output
and appear only when it is available (data.stochastic_available); the tab itself
shows with that output or with any value in the table.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import pandas as pd
import plotly.graph_objects as go
import plotly.subplots as ps
import polars as pl

from novomodelo_bridge.core.diagnostics import Diagnostic, counted
from novomodelo_bridge.dashboard.chart_helpers import make_chart_card
from novomodelo_bridge.dashboard.data import hydro_bus_label
from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INDICATORS,
    INFLOW_INDICATORS_SCHEMA,
    NULL_REASONS,
)
from novomodelo_bridge.ui.html.document import (
    NOTE_STYLE,
    chart_grid,
    collapsible_section,
    escape_attr,
    escape_text,
    folded_table,
    json_for_script,
    plant_explorer_table,
    wrap_chart,
)
from novomodelo_bridge.ui.html.js import PLANT_EXPLORER_JS
from novomodelo_bridge.ui.html.plotly import (
    LEGEND_DEFAULTS,
    MARGIN_DEFAULTS,
    stage_axis_ticks,
)
from novomodelo_bridge.ui.theme import COLORS, hex_to_rgba

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from novomodelo_bridge.dashboard.data import DashboardData

# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------

TAB_ID = "tab-stochastic"
TAB_LABEL = "Stochastic Model"
TAB_ORDER = 10
REQUIRED_JS: list[str] = [PLANT_EXPLORER_JS]

_HIST_COLOR: str = COLORS["hydro"]  # #4A90B8 — historical traces
_SYNTH_COLOR: str = COLORS["thermal"]  # #F5A623 — synthetic traces
_MODEL_COLOR: str = COLORS["load"]

# Side -> (trace label, line colour, ±1σ band fill or None for dotted limits).
# The key order is the trace order.
_SIDES: dict[str, tuple[str, str, str | None]] = {
    "historical": ("Historical", _HIST_COLOR, hex_to_rgba(_HIST_COLOR, 0.18)),
    "synthetic": ("Synthetic", _SYNTH_COLOR, hex_to_rgba(_SYNTH_COLOR, 0.18)),
    "model": ("Fitted model", _MODEL_COLOR, None),
}

_NO_INFLOW_STATS = "<p>No inflow statistics for this case.</p>"
_NO_SPATIAL_CORRELATION = "<p>No spatial correlation for this case.</p>"
_NO_SEASON_DATA = "No data for this season."
_NO_INDICATORS = "<p>No inflow indicators for this case.</p>"

_NOT_DECLARED = "{} not declared in <code>config.json</code>."
_NO_STOCHASTIC_EXPORT = (
    "The noise and autoregressive-order sections need the fitted model in "
    "<code>output/stochastic/</code>, which this case does not have."
)
_SCHEME_NOTES: dict[str, str] = {
    "in_sample": (
        "In-sample scenarios: the simulated inflows are drawn from the training "
        "openings, so the sample is limited to them."
    ),
    "out_of_sample": "Out-of-sample scenarios drawn from the fitted model.",
}
_RESIDUAL_NOTES: dict[str, str] = {
    "normal": "Normal residuals.",
    "lognormal_3p": (
        "Three-parameter lognormal residuals: the fitted-model statistics "
        "without a closed form are left blank."
    ),
}
_BURN_IN_RULES: dict[str, str] = {
    "conditional_mean": "until the initial state no longer moves its mean and variance",
    "amplitude": "until the response to the initial state has faded",
    "default_two_cycles": "two cycles, the default when the fitted model gives no rule",
    "none": "",
}
_SKEWNESS_NOTES: dict[str, str] = {
    "normal": (
        "With normal residuals the simulated skewness is expected to be lower "
        "than the historical one; a lower value is not a defect of the model."
    ),
    "lognormal_3p": (
        "With three-parameter lognormal residuals the simulated skewness is "
        "expected to be positive."
    ),
}
_MODEL_DRAWN_SCHEMES = frozenset({"in_sample", "out_of_sample"})

# Side -> its name in the paragraph saying why it has no value. The key order
# is the paragraph order.
_BLANK_SIDE_LABELS: dict[str, str] = {
    "historical": "History",
    "synthetic": "Simulated scenarios",
    "model": "Fitted model",
}

# Side -> id of its spatial-correlation map. The key order is the map order.
_CORRELATION_MAP_IDS: dict[str, str] = {
    "historical": "stoch-corr-hist",
    "synthetic": "stoch-corr-synth",
    "model": "stoch-corr-model",
}

# Entity type -> its label in the indicator list. The key order is the list order.
_ENTITY_TYPE_LABELS: dict[str, str] = {"system": "SIN", "bus": "Bus", "hydro": "Plant"}

# The columns of a statistic that stay the same across the three sides.
_STATISTIC_KEY: list[str] = [
    name
    for name in INFLOW_INDICATORS_SCHEMA.names()
    if name
    not in (
        "side",
        "origin",
        "value",
        "sample_size",
        "null_reason",
        "burn_in_occurrences",
    )
]

# One sentence for every null_reason of the indicator table.
_NULL_REASON_TEXT: dict[str, str] = {
    "zero_variance": "The sample has zero variance, so the statistic is undefined.",
    "insufficient_sample": "The sample is too small to compute the statistic.",
    "no_closed_form": "The fitted model has no closed form for this statistic.",
    "no_closed_form_lognormal": (
        "No closed form under the three-parameter lognormal residual."
    ),
    "noise_variance_inflated": (
        "The fitted noise variance is above 1, so the statistic is undefined."
    ),
    "nonperiodic_inputs": (
        "The fitted values differ within a season, so the model is not periodic."
    ),
    "model_not_stationary": "The fitted model is not stationary.",
    "no_history": "The case has no inflow history.",
    "unsupported_cycle": "The inflow history is read only for a monthly season cycle.",
    "no_stochastic_export": "The solved case has no exported stochastic model.",
    "burn_in_exceeds_horizon": (
        "The burn-in of this simulated series leaves less than one cycle of the "
        "simulation to compare."
    ),
    "input_unreadable": "An input file could not be read, so the statistic is left out.",
}


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def _moments_by_entity(
    table: pl.DataFrame, entity_type: str
) -> dict[int | None, pl.DataFrame]:
    """Season mean and std of each *entity_type* entity in an indicator table.

    Keyed by ``entity_id`` (``None`` for the SIN). Each frame is ordered by
    ``season_id`` and holds ``season_id``, ``season_label`` and the ``mean_*`` and
    ``std_*`` columns of every side in :data:`_SIDES`; a statistic the table
    leaves blank stays null.
    """
    columns = [f"{name}_{side}" for side in _SIDES for name in ("mean", "std")]
    wide = (
        table.filter(
            pl.col("indicator").is_in(["mean", "std"]),
            pl.col("entity_type") == entity_type,
        )
        .with_columns(pl.format("{}_{}", "indicator", "side").alias("series"))
        .pivot(
            on="series",
            index=["entity_id", "season_id", "season_label"],
            values="value",
            aggregate_function="first",
            on_columns=columns,
        )
        .sort("season_id")
    )
    frames = wide.partition_by(
        "entity_id", as_dict=True, include_key=False, maintain_order=True
    )
    return {key[0]: frame for key, frame in frames.items()}


def _has_means(frames: Iterable[pl.DataFrame]) -> bool:
    """Whether any season of any frame has a mean on some side."""
    return any(
        frame.select(pl.any_horizontal(pl.col("^mean_.*$").is_not_null()).any()).item()
        for frame in frames
    )


def _entity_key(entity_type: str, entity_id: int | None) -> str:
    """Key of an entity in the indicator payload; the SIN has no id."""
    return "system" if entity_type == "system" else f"{entity_type}-{entity_id}"


def _synthetic_burn_ins(table: pl.DataFrame) -> pl.DataFrame:
    """The burn-in of each entity whose own synthetic rows carry one.

    One row per entity in first-seen order, with ``entity_type``, ``entity_id``,
    ``burn_in_occurrences`` (its raw burn-in) and ``blank`` (whether the table
    leaves its synthetic rows blank for the burn-in). Pair rows are left out: a
    pair is blank when either of its entities is, so its row would mark the other
    entity blank.
    """
    return (
        table.filter(
            pl.col("side") == "synthetic",
            pl.col("peer_entity_id").is_null(),
            pl.col("burn_in_occurrences").is_not_null(),
        )
        .group_by("entity_type", "entity_id", maintain_order=True)
        .agg(
            pl.col("burn_in_occurrences").max(),
            (pl.col("null_reason") == "burn_in_exceeds_horizon").any().alias("blank"),
        )
    )


def _compared_start_texts(statistics: pl.DataFrame, horizon: object) -> dict[str, str]:
    """The line above the table of each entity that has a burn-in, by entity key.

    It gives the occurrence where the comparison starts, or says the entity is
    left blank. Empty when *horizon* is not an int.
    """
    if not isinstance(horizon, int):
        return {}
    return {
        _entity_key(entity_type, entity_id): (
            "Simulated series left blank: its burn-in of "
            f"{counted(burn_in, 'occurrence')} leaves less than one cycle of the "
            f"{horizon} simulated."
            if blank
            else f"Simulated series compared from occurrence {burn_in} "
            f"({horizon - burn_in} of {horizon})."
        )
        for entity_type, entity_id, burn_in, blank in _synthetic_burn_ins(
            statistics
        ).iter_rows()
    }


def _significant(value: float | None) -> float | None:
    """*value* to 6 significant digits; ``None`` stays ``None``."""
    return None if value is None else float(f"{value:.6g}")


def _minus(left: float | None, right: float | None) -> float | None:
    """``left - right``, ``None`` when either term is ``None``."""
    return None if left is None or right is None else left - right


def _indicator_payload(statistics: pl.DataFrame, horizon: object) -> dict[str, Any]:
    """The rows of the indicator table as the compact payload of the table section.

    Each statistic is one row of its entity: the indicator, season, lag, peer
    name, unit, the history, simulation and fitted-model values, the three
    differences (model − history, simulation − model, simulation − history) and
    the null reason of each side. The indicator, season, unit and reason
    entries are positions in the lists of the payload; a season or reason that
    does not apply is ``None``. The differences are taken before the values are
    rounded, and are ``None`` when either term is. ``starts`` maps an entity to
    the line above its table (:func:`_compared_start_texts`).

    Args:
        statistics: The indicator table without its ``spatial_correlation`` rows.
        horizon: The simulated occurrences of the case, as the header gives them.
    """
    sides = list(_SIDES)
    rank = {name: position for position, name in enumerate(INDICATORS)}
    wide = (
        statistics.pivot(
            on="side",
            index=_STATISTIC_KEY,
            values=["value", "null_reason"],
            aggregate_function="first",
            on_columns=sides,
        )
        .with_columns(pl.col("indicator").replace_strict(rank).alias("rank"))
        .sort("rank", "peer_entity_id", "season_id", "lag", nulls_last=False)
    )
    season_labels = dict(
        wide.select("season_id", "season_label")
        .drop_nulls()
        .unique()
        .sort("season_id")
        .iter_rows()
    )
    season_at = {season_id: at for at, season_id in enumerate(season_labels)}
    indicators: dict[str, int] = {}
    units: dict[str, int] = {}
    reasons: dict[str, int] = {}
    entities: dict[str, list[list[Any]]] = {}
    for row in wide.iter_rows(named=True):
        history, simulation, model = (row[f"value_{side}"] for side in sides)
        entities.setdefault(
            _entity_key(row["entity_type"], row["entity_id"]), []
        ).append(
            [
                indicators.setdefault(row["indicator"], len(indicators)),
                season_at.get(row["season_id"]),
                row["lag"],
                row["peer_entity_name"],
                units.setdefault(row["unit"], len(units)),
                _significant(history),
                _significant(simulation),
                _significant(model),
                _significant(_minus(model, history)),
                _significant(_minus(simulation, model)),
                _significant(_minus(simulation, history)),
                *(
                    None
                    if (reason := row[f"null_reason_{side}"]) is None
                    else reasons.setdefault(reason, len(reasons))
                    for side in sides
                ),
            ]
        )
    return {
        "indicators": list(indicators),
        "seasons": list(season_labels.values()),
        "reasons": list(reasons),
        "units": list(units),
        "entities": entities,
        "starts": _compared_start_texts(statistics, horizon),
    }


# ---------------------------------------------------------------------------
# Band trace helpers
# ---------------------------------------------------------------------------


def _add_side(
    fig: go.Figure,
    moments: pl.DataFrame,
    side: str,
    row: int | None = None,
    col: int | None = None,
) -> None:
    """Add the ±1σ limits and the mean line of *side* to *fig*, in that order.

    A side whose means are all null adds nothing. A null std leaves a gap in
    the limits, never a zero.

    Args:
        fig: Figure to mutate.
        moments: One frame of :func:`_moments_by_entity`.
        side: A key of :data:`_SIDES`.
        row: Subplot row (1-based), or ``None`` for non-subplot figures.
        col: Subplot column (1-based), or ``None`` for non-subplot figures.
    """
    mean = moments[f"mean_{side}"]
    if mean.null_count() == mean.len():
        return
    std = moments[f"std_{side}"]
    label, color, band_fill = _SIDES[side]
    x = moments["season_label"].to_list()
    limits = {
        "x": x,
        "mode": "lines",
        "legendgroup": label,
        "showlegend": False,
        "hoverinfo": "skip",
    }
    if band_fill is None:
        lower = upper = {"line": {"color": color, "width": 1, "dash": "dot"}}
        mean_line = {"color": color, "width": 2, "dash": "dash"}
    else:
        lower = {"line": {"width": 0}}
        upper = {"line": {"width": 0}, "fill": "tonexty", "fillcolor": band_fill}
        mean_line = {"color": color, "width": 2}

    fig.add_trace(
        go.Scatter(y=(mean - std).to_list(), name=f"{label} −1σ", **limits, **lower),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter(y=(mean + std).to_list(), name=f"{label} +1σ", **limits, **upper),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=mean.to_list(),
            name=f"{label} mean",
            legendgroup=label,
            mode="lines",
            line=mean_line,
            hovertemplate=(
                f"{label} mean<br>Season: %{{x}}<br>Mean: %{{y:,.0f}} m³/s<extra></extra>"
            ),
        ),
        row=row,
        col=col,
    )


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------


def _chart_system_inflow(moments: pl.DataFrame) -> go.Figure:
    """Build the system-wide inflow figure: the three sides by season.

    Args:
        moments: The SIN frame of :func:`_moments_by_entity`, in ``season_id`` order.

    Returns:
        A :class:`plotly.graph_objects.Figure`.
    """
    fig = go.Figure()
    for side in _SIDES:
        _add_side(fig, moments, side)
    fig.update_layout(
        yaxis_title="Total Inflow (m³/s)",
        legend=LEGEND_DEFAULTS,
        margin=MARGIN_DEFAULTS,
        template="plotly_white",
    )
    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=moments["season_label"].to_list(),
        title_text="Season",
    )
    return fig


def _chart_bus_facet(
    moments: dict[int | None, pl.DataFrame],
    bus_names: dict[int | None, str],
    bus_ids: list[int],
) -> go.Figure:
    """Build a 2x2 faceted subplot for up to 4 buses.

    Args:
        moments: Bus frames of :func:`_moments_by_entity`.
        bus_names: Bus ``entity_id`` to the panel title.
        bus_ids: Ordered bus IDs to display (up to 4 used).

    Returns:
        A :class:`plotly.graph_objects.Figure` with 4 subplots arranged 2x2.
    """
    selected = bus_ids[:4]
    titles = [bus_names[bus_id] for bus_id in selected]
    fig = ps.make_subplots(
        rows=2,
        cols=2,
        subplot_titles=titles + [""] * (4 - len(titles)),
        shared_xaxes=False,
        vertical_spacing=0.22,
        horizontal_spacing=0.1,
    )

    for (row, col), bus_id in zip(((1, 1), (1, 2), (2, 1), (2, 2)), selected):
        frame = moments[bus_id]
        for side in _SIDES:
            _add_side(fig, frame, side, row=row, col=col)
        fig.update_xaxes(
            type="category",
            categoryorder="array",
            categoryarray=frame["season_label"].to_list(),
            title_text="Season",
            automargin=True,
            row=row,
            col=col,
        )

    # Suppress legend for all traces except the first occurrence of each group
    seen: set[str] = set()
    for trace in fig.data:
        lg = getattr(trace, "legendgroup", None)
        if lg and trace.showlegend is not False:
            if lg in seen:
                trace.showlegend = False
            else:
                seen.add(lg)

    fig.update_layout(
        legend=LEGEND_DEFAULTS,
        margin=dict(l=50, r=20, t=60, b=50),
        template="plotly_white",
    )
    return fig


def _chart_noise_boxplot_by_stage(
    noise_openings: pd.DataFrame,
    stage_labels: dict[int, str],
) -> go.Figure:
    """Build a box plot of noise values grouped by stage (all stages).

    One box per stage along the x-axis.  Each box aggregates across all hydros
    and opening indices for that stage.  Whiskers show the 5th–95th percentile.

    Args:
        noise_openings: DataFrame with columns ``stage_id`` and ``value``.
        stage_labels: Mapping ``stage_id -> label string``.

    Returns:
        A :class:`plotly.graph_objects.Figure`.
    """
    stage_ids = sorted(noise_openings["stage_id"].unique().tolist())

    # Pre-compute percentiles per stage for efficiency instead of
    # sending all 448K samples to Plotly
    rows: list[dict] = []
    for sid in stage_ids:
        vals = noise_openings.loc[noise_openings["stage_id"] == sid, "value"].dropna()
        if vals.empty:
            continue
        rows.append(
            {
                "stage_id": sid,
                "median": float(vals.median()),
                "q1": float(vals.quantile(0.25)),
                "q3": float(vals.quantile(0.75)),
                "lowerfence": float(vals.quantile(0.05)),
                "upperfence": float(vals.quantile(0.95)),
            }
        )

    if not rows:
        return go.Figure()

    stats = pd.DataFrame(rows)
    xlabels = [stage_labels.get(int(s), str(s)) for s in stats["stage_id"]]

    fig = go.Figure()
    fig.add_trace(
        go.Box(
            x=xlabels,
            median=stats["median"],
            q1=stats["q1"],
            q3=stats["q3"],
            lowerfence=stats["lowerfence"],
            upperfence=stats["upperfence"],
            marker_color=COLORS["hydro"],
            fillcolor="rgba(74,144,184,0.3)",
            showlegend=False,
            hovertemplate=(
                "Stage: %{x}<br>"
                "Median: %{median:.3f}<br>"
                "Q1: %{q1:.3f}  Q3: %{q3:.3f}<br>"
                "P5: %{lowerfence:.3f}  P95: %{upperfence:.3f}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="#94A3B8",
        line_width=1,
        annotation_text="0",
        annotation_position="bottom left",
    )
    fig.update_layout(
        xaxis_title="Stage",
        yaxis_title="Noise Value",
        margin=MARGIN_DEFAULTS,
        template="plotly_white",
    )
    tickvals, ticktext = stage_axis_ticks(xlabels, xlabels)
    fig.update_xaxes(tickmode="array", tickvals=tickvals, ticktext=ticktext)
    return fig


def _chart_ar_order_distribution(
    fitting_report: dict,
    hydro_meta: dict[int, dict],
) -> go.Figure:
    """Build a bar chart of selected AR order distribution across hydros.

    Hover text includes the count and list of hydro names for each order.

    Args:
        fitting_report: The loaded ``fitting_report.json`` dict with a
            ``"hydros"`` key mapping hydro IDs to per-hydro fitting data.
        hydro_meta: Mapping ``hydro_id -> {"name": str, ...}``.

    Returns:
        A :class:`plotly.graph_objects.Figure` with one
        :class:`~plotly.graph_objects.Bar`
        trace.
    """
    hydros_data: dict = fitting_report.get("hydros", {})
    order_names: dict[int, list[str]] = {}
    for hid_str, hydro_info in hydros_data.items():
        order = int(hydro_info.get("selected_order", 0))
        hid = int(hid_str)
        name = hydro_meta.get(hid, {}).get("name", str(hid))
        order_names.setdefault(order, []).append(name)

    if not order_names:
        return go.Figure()

    orders = list(range(min(min(order_names), 1), max(order_names) + 1))
    counts = [len(order_names.get(o, [])) for o in orders]

    # Build hover text with hydro names (truncate long lists)
    hover_texts: list[str] = []
    for o in orders:
        names = sorted(order_names.get(o, []))
        n = len(names)
        if n == 0:
            hover_texts.append(f"Order {o}: 0 hydros")
        elif n <= 8:
            names_str = ", ".join(names)
            hover_texts.append(f"Order {o}: {n} hydros<br>{names_str}")
        else:
            shown = ", ".join(names[:8])
            hover_texts.append(
                f"Order {o}: {n} hydros<br>{shown}<br>... and {n - 8} more"
            )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=orders,
            y=counts,
            marker_color=COLORS["hydro"],
            customdata=hover_texts,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Selected AR Order",
        yaxis_title="Number of Hydros",
        xaxis=dict(dtick=1),
        margin=MARGIN_DEFAULTS,
        template="plotly_white",
    )
    return fig


# ---------------------------------------------------------------------------
# Section renderers
# ---------------------------------------------------------------------------


def _render_system_inflow_hero(data: DashboardData) -> str:
    """Render the system-wide inflow hero chart from the indicator table."""
    moments = _moments_by_entity(data.inflow_quality.table, "system")
    if not _has_means(moments.values()):
        return collapsible_section(
            "System-Wide Inflow",
            _NO_INFLOW_STATS,
            section_id="v2-stoch-section-a",
        )

    content = make_chart_card(
        _chart_system_inflow(moments[None]),
        "System-Wide Inflow (Historical, Synthetic and Fitted Model)",
        "v2-stoch-system-inflow",
    )
    return collapsible_section(
        "System-Wide Inflow",
        content,
        section_id="v2-stoch-section-a",
    )


def _render_inflow_by_bus(data: DashboardData) -> str:
    """Render the inflow-by-bus 2x2 faceted subplot section from the indicator table."""
    table = data.inflow_quality.table
    moments = _moments_by_entity(table, "bus")
    if not _has_means(moments.values()):
        return collapsible_section(
            "Inflow by Bus",
            _NO_INFLOW_STATS,
            section_id="v2-stoch-section-b",
        )

    bus_ids = [b for b in data.non_fictitious_bus_ids if b in moments] or sorted(
        b for b in moments if b is not None
    )
    bus_names = dict(
        table.filter(pl.col("entity_type") == "bus")
        .select("entity_id", "entity_name")
        .unique()
        .iter_rows()
    )
    content = make_chart_card(
        _chart_bus_facet(moments, bus_names, bus_ids),
        "Inflow by Bus (Historical, Synthetic and Fitted Model)",
        "v2-stoch-bus-facet",
        height=600,
    )
    return collapsible_section(
        "Inflow by Bus",
        content,
        section_id="v2-stoch-section-b",
    )


def _render_per_hydro_inflow_explorer(data: DashboardData) -> str:
    """Render the per-hydro inflow explorer with plant explorer table."""
    table = data.inflow_quality.table
    moments = _moments_by_entity(table, "hydro")
    if not _has_means(moments.values()):
        return collapsible_section(
            "Per-Hydro Inflow Explorer",
            _NO_INFLOW_STATS,
            section_id="v2-stoch-section-c",
        )

    names = dict(
        table.filter(pl.col("entity_type") == "hydro")
        .select("entity_id", "entity_name")
        .unique()
        .iter_rows()
    )
    hydro_ids = sorted(h for h in moments if h is not None)
    hydro_json = {
        str(hid): {
            "name": names[hid],
            "seasons": moments[hid]["season_label"].to_list(),
            **moments[hid].drop("season_id", "season_label").to_dict(as_series=False),
        }
        for hid in hydro_ids
    }
    sides_json = [
        {"key": side, "label": f"{label} mean", "color": color, "fill": fill}
        for side, (label, color, fill) in _SIDES.items()
    ]

    table_rows: list[str] = []
    for hid in hydro_ids:
        name = names[hid]
        bus_name = hydro_bus_label(data.hydro_meta.get(hid, {}), data.bus_names)
        table_rows.append(
            f'<tr data-name="{escape_attr(name.lower())}" data-index="{hid}">'
            f"<td>{escape_text(name)}</td>"
            f"<td>{escape_text(bus_name)}</td>"
            f"</tr>"
        )

    columns = [("Name", "string"), ("Bus", "string")]
    table_pane = (
        '<div class="explorer-table-pane"'
        ' style="width:300px;min-width:200px;flex-shrink:0;'
        'overflow-y:auto;max-height:500px;">'
        + plant_explorer_table(
            "stoch-hydro-tbody",
            "stoch-hydro-search",
            columns,
            "".join(table_rows),
        )
        + "</div>"
    )

    chart_div = wrap_chart('<div id="stoch-hydro-chart" style="width:100%;"></div>')
    detail_pane = (
        '<div class="explorer-detail-pane"'
        ' style="flex:1;min-width:0;"'
        ' id="stoch-hydro-detail">' + chart_div + "</div>"
    )

    explorer_html = (
        '<div class="explorer-container">' + table_pane + detail_pane + "</div>"
    )

    js = f"""
<script>
window._stochHydroData = {json_for_script(hydro_json)};
function _renderStochHydro(containerId, entry) {{
    var chartDiv = document.getElementById('stoch-hydro-chart');
    if (!chartDiv) return;
    var sides = {json_for_script(sides_json)};
    var offset = function(m, s, sign) {{
        return m === null || s === null ? null : m + sign * s;
    }};
    var traces = [];
    sides.forEach(function(side) {{
        var mean = entry['mean_' + side.key];
        var std = entry['std_' + side.key];
        if (mean.every(function(m) {{ return m === null; }})) return;
        var limits = {{x:entry.seasons, mode:'lines', showlegend:false,
            hoverinfo:'skip', legendgroup:side.key,
            line: side.fill ? {{width:0}}
                            : {{color:side.color, width:1, dash:'dot'}}}};
        traces.push(Object.assign({{y:mean.map(function(m,i){{
            return offset(m, std[i], -1); }})}}, limits));
        traces.push(Object.assign({{y:mean.map(function(m,i){{
            return offset(m, std[i], 1); }})}}, limits,
            side.fill ? {{fill:'tonexty', fillcolor:side.fill}} : {{}}));
        traces.push({{x:entry.seasons, y:mean, mode:'lines', name:side.label,
            line:{{color:side.color, width:2,
                   dash: side.fill ? 'solid' : 'dash'}},
            legendgroup:side.key}});
    }});
    var layout = {{
        height: 500,
        title: {{text: 'Inflow — ' + entry.name, font:{{size:13}},
                 x:0.02, xanchor:'left'}},
        xaxis: {{title:'Season', type:'category', categoryorder:'array',
                categoryarray:entry.seasons, automargin:true}},
        yaxis: {{title:'Inflow (m³/s)'}},
        legend: {json_for_script(LEGEND_DEFAULTS)},
        hovermode: 'x unified',
        margin: {{l:60, r:30, t:60, b:10}},
        template: 'plotly_white'
    }};
    Plotly.newPlot(chartDiv, traces, layout, {{responsive:true}});
}}
document.addEventListener('DOMContentLoaded', function() {{
    initPlantExplorer({{
        tableId: 'stoch-hydro-tbody',
        searchInputId: 'stoch-hydro-search',
        detailContainerId: 'stoch-hydro-detail',
        dataVar: '_stochHydroData',
        renderDetail: _renderStochHydro
    }});
}});
</script>
"""

    content = explorer_html + js
    return collapsible_section(
        "Per-Hydro Inflow Explorer",
        content,
        section_id="v2-stoch-section-c",
    )


def _bus_boundaries(
    sorted_ids: list[int],
    bus_map: dict[int, int],
    bus_names: dict[int, str],
) -> list[dict]:
    """Bus separator positions and labels for the bus-sorted heatmap axes."""
    bus_boundaries: list[dict] = []
    prev_bus: int | None = None
    bus_start = 0
    for i, hid in enumerate(sorted_ids):
        bid = bus_map.get(hid, -1)
        if bid != prev_bus:
            if prev_bus is not None:
                bus_name = bus_names.get(prev_bus, str(prev_bus))
                bus_boundaries.append({"pos": i, "label": bus_name, "start": bus_start})
            bus_start = i
            prev_bus = bid
    if prev_bus is not None:
        bus_name = bus_names.get(prev_bus, str(prev_bus))
        bus_boundaries.append(
            {"pos": len(sorted_ids), "label": bus_name, "start": bus_start}
        )
    return bus_boundaries


def _correlation_maps(
    pairs: pl.DataFrame, plants: list[int], seasons: list[str]
) -> dict[str, dict[str, list[float | None] | str]]:
    """The map of each side and season: the upper triangle or the reason for none.

    A triangle lists the pairs ``i < j`` of *plants* row by row, rounded to 4
    decimals; an undefined correlation stays ``None``, never 0. A side with no
    value in a season is the text of its first null reason.

    Args:
        pairs: The ``spatial_correlation`` rows of the indicator table.
        plants: Plant ids in map order.
        seasons: Season labels.
    """
    slot = {
        frozenset(pair): position
        for position, pair in enumerate(itertools.combinations(plants, 2))
    }
    groups = pairs.partition_by("side", "season_label", as_dict=True)
    maps: dict[str, dict[str, list[float | None] | str]] = {}
    for side in _CORRELATION_MAP_IDS:
        maps[side] = {}
        for season in seasons:
            group = groups.get((side, season))
            triangle: list[float | None] = [None] * len(slot)
            reasons: list[str] = []
            if group is not None:
                reasons = group["null_reason"].drop_nulls().to_list()
                for first, second, value in group.select(
                    "entity_id", "peer_entity_id", pl.col("value").round(4)
                ).iter_rows():
                    triangle[slot[frozenset((first, second))]] = value
            if any(value is not None for value in triangle):
                maps[side][season] = triangle
            else:
                maps[side][season] = (
                    _NULL_REASON_TEXT[reasons[0]] if reasons else _NO_SEASON_DATA
                )
    return maps


def _correlation_season_selector(seasons: list[str]) -> str:
    """Season dropdown (``stoch-corr-season``) that drives every map."""
    options_html = "".join(
        f'<option value="{escape_attr(s)}">{escape_text(s)}</option>' for s in seasons
    )
    dropdown = (
        '<select id="stoch-corr-season" style="'
        "padding:4px 8px;border-radius:4px;border:1px solid #ccc;"
        'font-size:0.875rem;margin-bottom:12px;">' + options_html + "</select>"
    )
    return (
        '<div style="display:flex;align-items:center;gap:8px;'
        'margin-bottom:8px;">'
        "<span><strong>Season:</strong></span>" + dropdown + "</div>"
    )


def _spatial_correlation_script(corr_data: dict) -> str:
    """Script drawing every map from ``corr_data`` and redrawing on season change."""
    sides = [
        {"key": side, "id": map_id, "label": _SIDES[side][0]}
        for side, map_id in _CORRELATION_MAP_IDS.items()
    ]
    return f"""
<script>
(function() {{
    var _cd = {json_for_script(corr_data)};
    var _sides = {json_for_script(sides)};
    // Build bus separator shapes and annotations
    var _shapes = [], _annotations = [];
    _cd.busBoundaries.forEach(function(b) {{
        // Vertical line
        _shapes.push({{
            type:'line', x0:b.pos-0.5, x1:b.pos-0.5,
            y0:-0.5, y1:_cd.n-0.5,
            line:{{color:'#334155',width:1.5}}
        }});
        // Horizontal line
        _shapes.push({{
            type:'line', x0:-0.5, x1:_cd.n-0.5,
            y0:b.pos-0.5, y1:b.pos-0.5,
            line:{{color:'#334155',width:1.5}}
        }});
        // Bus label (on x-axis side, rotated)
        var mid = (b.start + b.pos) / 2;
        _annotations.push({{
            x: mid, y: _cd.n + 2, text: b.label,
            showarrow: false, font:{{size:10,color:'#334155'}},
            xref:'x', yref:'y'
        }});
    }});
    // Square matrix of a triangle: diagonal 1, a null pair stays a gap
    function _square(triangle) {{
        var z = [], k = 0, i, j;
        for (i = 0; i < _cd.n; i++) {{
            z.push(new Array(_cd.n).fill(null));
            z[i][i] = 1;
        }}
        for (i = 0; i < _cd.n; i++) {{
            for (j = i + 1; j < _cd.n; j++) {{
                z[i][j] = z[j][i] = triangle[k++];
            }}
        }}
        return z;
    }}
    function _makeHeatmap(side, season, withScale) {{
        var el = document.getElementById(side.id);
        var panel = _cd.maps[side.key][season];
        var title = side.label + ' — ' + season;
        Plotly.purge(el);
        // purge keeps a reason note drawn for an earlier season beside the new map
        el.replaceChildren();
        if (typeof panel === 'string') {{
            var note = document.createElement('p');
            note.style.padding = '1rem';
            note.textContent = title + ': ' + panel;
            el.appendChild(note);
            return;
        }}
        var trace = {{
            z: _square(panel), type:'heatmap', colorscale:'RdBu',
            zmid:0, zmin:-1, zmax:1, hoverongaps:false,
            x: _cd.labels, y: _cd.labels,
            hovertemplate: '%{{y}} vs %{{x}}: %{{z:.3f}}<extra></extra>',
            colorbar:{{title:'Corr',len:0.8}},
            showscale: withScale
        }};
        var layout = {{
            title:{{text:title, font:{{size:13}}, x:0.02, xanchor:'left'}},
            xaxis:{{showticklabels:false, showgrid:false}},
            yaxis:{{showticklabels:false, showgrid:false, autorange:'reversed'}},
            shapes: _shapes.slice(),
            annotations: _annotations.slice(),
            margin:{{l:20, r:40, t:40, b:40}},
            template:'plotly_white',
            height: Math.max(500, _cd.n * 4 + 80)
        }};
        Plotly.newPlot(side.id, [trace], layout, {{responsive:true}});
    }}
    function _updateCorr() {{
        var s = document.getElementById('stoch-corr-season').value;
        var drawn = _sides.filter(function(side) {{
            return typeof _cd.maps[side.key][s] !== 'string';
        }});
        var scaleSide = drawn.length ? drawn[drawn.length - 1].key : null;
        _sides.forEach(function(side) {{
            _makeHeatmap(side, s, side.key === scaleSide);
        }});
    }}
    document.addEventListener('DOMContentLoaded', function() {{
        var sel = document.getElementById('stoch-corr-season');
        if (sel) {{ sel.addEventListener('change', _updateCorr); _updateCorr(); }}
    }});
}})();
</script>
"""


def _render_spatial_correlation(data: DashboardData) -> str:
    """Render the spatial-correlation section from the indicator table.

    One map per side with a season dropdown; plants are grouped by bus.
    """
    pairs = data.inflow_quality.table.filter(
        pl.col("indicator") == "spatial_correlation"
    )
    if pairs.is_empty():
        return collapsible_section(
            "Spatial Correlation",
            _NO_SPATIAL_CORRELATION,
            section_id="v2-stoch-section-d",
        )

    names = dict(pairs.select("entity_id", "entity_name").iter_rows()) | dict(
        pairs.select("peer_entity_id", "peer_entity_name").iter_rows()
    )
    bus_map = data.hydro_bus_map
    plants = sorted(names, key=lambda h: (h not in bus_map, bus_map.get(h, 0), h))
    seasons = (
        pairs.select("season_id", "season_label")
        .unique()
        .sort("season_id")["season_label"]
        .to_list()
    )
    corr_data = {
        "labels": [names[h] for h in plants],
        "maps": _correlation_maps(pairs, plants, seasons),
        "busBoundaries": _bus_boundaries(plants, bus_map, data.bus_names),
        "n": len(plants),
    }
    cards = chart_grid(
        [
            wrap_chart(f'<div id="{map_id}" style="width:100%;"></div>')
            for map_id in _CORRELATION_MAP_IDS.values()
        ]
    )
    content = (
        _correlation_season_selector(seasons)
        + cards
        + _spatial_correlation_script(corr_data)
    )
    return collapsible_section(
        "Spatial Correlation — Historical, Synthetic and Fitted Model",
        content,
        section_id="v2-stoch-section-d",
    )


def _indicator_table_script(payload: dict[str, Any]) -> str:
    """Script that draws the statistics of the selected entity from the payload."""
    reason_texts = [_NULL_REASON_TEXT[reason] for reason in payload["reasons"]]
    columns = [
        "Indicator",
        "Season",
        "Lag",
        "Unit",
        "Historical",
        "Synthetic",
        "Model",
        "Model − historical (fit)",
        "Synthetic − model (sample)",
        "Synthetic − historical",
    ]
    return f"""
<script>
window._stochIndicatorData = {json_for_script(payload)};
window._stochIndicatorRows = {{}};
Object.keys(window._stochIndicatorData.entities).forEach(function(key) {{
    window._stochIndicatorRows[key] = {{
        rows: window._stochIndicatorData.entities[key],
        start: window._stochIndicatorData.starts[key] || null
    }};
}});
(function() {{
    var _columns = {json_for_script(columns)};
    var _reasonText = {json_for_script(reason_texts)};
    var _noteStyle = {json_for_script(NOTE_STYLE)};
    function _cell(row, text, title) {{
        var cell = row.insertCell();
        cell.textContent = text;
        if (title) {{ cell.title = title; }}
    }}
    function _value(row, value, reason) {{
        if (value === null) {{
            _cell(row, '—', reason === null ? '' : _reasonText[reason]);
        }} else {{
            _cell(row, String(value), '');
        }}
    }}
    function _renderStochIndicators(containerId, entry) {{
        var target = document.getElementById('stoch-ind-table');
        if (!target) return;
        var d = window._stochIndicatorData;
        var table = document.createElement('table');
        table.className = 'explorer-table';
        var head = table.createTHead().insertRow();
        _columns.forEach(function(name) {{
            head.appendChild(document.createElement('th')).textContent = name;
        }});
        var body = table.createTBody();
        entry.rows.forEach(function(r) {{
            var tr = body.insertRow();
            var name = d.indicators[r[0]];
            _cell(tr, name === 'bus_correlation' ? 'Correlation with ' + r[3] : name, '');
            _cell(tr, r[1] === null ? '' : d.seasons[r[1]], '');
            _cell(tr, r[2] === null ? '' : String(r[2]), '');
            _cell(tr, d.units[r[4]], '');
            _value(tr, r[5], r[11]);
            _value(tr, r[6], r[12]);
            _value(tr, r[7], r[13]);
            _value(tr, r[8], null);
            _value(tr, r[9], null);
            _value(tr, r[10], null);
        }});
        if (entry.start) {{
            var line = document.createElement('p');
            line.style.cssText = _noteStyle;
            line.textContent = entry.start;
            target.replaceChildren(line, table);
        }} else {{
            target.replaceChildren(table);
        }}
    }}
    document.addEventListener('DOMContentLoaded', function() {{
        initPlantExplorer({{
            tableId: 'stoch-ind-tbody',
            searchInputId: 'stoch-ind-search',
            detailContainerId: 'stoch-ind-detail',
            dataVar: '_stochIndicatorRows',
            renderDetail: _renderStochIndicators
        }});
    }});
}})();
</script>
"""


def _render_indicator_table(data: DashboardData) -> str:
    """Render the indicator table: a list of entities and the statistics of one."""
    statistics = data.inflow_quality.table.filter(
        pl.col("indicator") != "spatial_correlation"
    )
    payload = _indicator_payload(
        statistics, data.inflow_quality.header.get("horizon_occurrences")
    )
    if not payload["entities"]:
        return collapsible_section(
            "Inflow Indicators",
            _NO_INDICATORS,
            section_id="v2-stoch-section-indicators",
        )

    type_order = list(_ENTITY_TYPE_LABELS)
    entities = sorted(
        statistics.select("entity_type", "entity_id", "entity_name")
        .unique()
        .iter_rows(),
        key=lambda entity: (type_order.index(entity[0]), entity[1] or 0),
    )
    table_rows: list[str] = []
    for entity_type, entity_id, name in entities:
        bus_label = (
            hydro_bus_label(data.hydro_meta.get(entity_id, {}), data.bus_names)
            if entity_type == "hydro"
            else ""
        )
        table_rows.append(
            f'<tr data-name="{escape_attr(name.lower())}"'
            f' data-index="{_entity_key(entity_type, entity_id)}">'
            f"<td>{escape_text(name)}</td>"
            f"<td>{_ENTITY_TYPE_LABELS[entity_type]}</td>"
            f"<td>{escape_text(bus_label)}</td>"
            f"</tr>"
        )
    table_pane = (
        '<div class="explorer-table-pane"'
        ' style="width:360px;min-width:200px;flex-shrink:0;'
        'overflow-y:auto;max-height:500px;">'
        + plant_explorer_table(
            "stoch-ind-tbody",
            "stoch-ind-search",
            [("Name", "string"), ("Type", "string"), ("Bus", "string")],
            "".join(table_rows),
        )
        + "</div>"
    )

    legend = ""
    if payload["reasons"]:
        items = "".join(
            f"<li>{escape_text(_NULL_REASON_TEXT[reason])}</li>"
            for reason in payload["reasons"]
        )
        legend = (
            f'<p style="{NOTE_STYLE};margin-top:12px">'
            "A dash marks a statistic left blank; hover it for the reason."
            f"</p><ul>{items}</ul>"
        )
    detail_pane = (
        '<div class="explorer-detail-pane" style="flex:1;min-width:0;"'
        ' id="stoch-ind-detail">'
        '<div id="stoch-ind-table" style="overflow-x:auto;"></div>' + legend + "</div>"
    )

    note = (
        f'<p style="{NOTE_STYLE}">The full table, with the correlation of every '
        "pair of plants, is in the file named like this page with "
        "<code>_inflow_indicators.parquet</code> in place of <code>.html</code>.</p>"
    )
    content = (
        note
        + '<div class="explorer-container">'
        + table_pane
        + detail_pane
        + "</div>"
        + _indicator_table_script(payload)
    )
    return collapsible_section(
        "Inflow Indicators",
        content,
        section_id="v2-stoch-section-indicators",
    )


def _known(notes: Mapping[str, str], key: object) -> str | None:
    return notes.get(key) if isinstance(key, str) else None


def _blank_entities_sentence(burn_ins: pl.DataFrame) -> str | None:
    """The sentence counting the entities of *burn_ins* left blank, by level."""
    blank = burn_ins.filter(pl.col("blank"))["entity_type"].to_list()
    plants, buses = blank.count("hydro"), blank.count("bus")
    parts = [
        part
        for part in (
            counted(plants, "plant") if plants else "",
            counted(buses, "bus", "buses") if buses else "",
            "the SIN" if "system" in blank else "",
        )
        if part
    ]
    if not parts:
        return None
    listed = parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
    keeps = (
        "keeps less than one cycle and is left blank."
        if len(blank) == 1
        else "keep less than one cycle and are left blank."
    )
    return f"{listed[0].upper()}{listed[1:]} {keeps}"


def _entity_burn_in_note(
    header: Mapping[str, object], table: pl.DataFrame
) -> str | None:
    """The sentence giving the range of the burn-ins of the entities.

    ``None`` when the header lacks the range.
    """
    low = header.get("burn_in_entity_min_occurrences")
    median = header.get("burn_in_entity_median_occurrences")
    high = header.get("burn_in_entity_max_occurrences")
    if not (
        isinstance(low, int)
        and isinstance(high, int)
        and isinstance(median, int | float)
    ):
        return None
    rule = _known(_BURN_IN_RULES, header.get("burn_in_rule"))
    clause = f", {rule}" if rule else ""
    sentence = (
        f"Each simulated series leaves out its own burn-in{clause}: "
        f"from {low} to {high} occurrences, median {median:g}."
    )
    if blank := _blank_entities_sentence(_synthetic_burn_ins(table)):
        sentence += f" {blank}"
    return sentence


def _reading_notes(header: Mapping[str, object], table: pl.DataFrame) -> list[str]:
    """The paragraphs saying under what settings the statistics were computed.

    A key that is null or outside its vocabulary takes the null case of its
    paragraph. *table* says which entities the burn-in leaves blank. Returns HTML.
    """
    scheme = header.get("scenario_scheme")
    residual = header.get("residual_distribution")
    burn_in = header.get("burn_in_occurrences")
    max_lag = header.get("max_lag")

    notes: list[str] = []
    if isinstance(scheme, str):
        generic = f"{scheme.replace('_', ' ').capitalize()} scenarios."
        notes.append(escape_text(_SCHEME_NOTES.get(scheme, generic)))
    else:
        notes.append(_NOT_DECLARED.format("Scenario scheme"))
    residual_note = _known(_RESIDUAL_NOTES, residual)
    notes.append(
        escape_text(residual_note)
        if residual_note
        else _NOT_DECLARED.format("Residual distribution")
    )
    if header.get("burn_in_scope") == "entity":
        if entity_note := _entity_burn_in_note(header, table):
            notes.append(escape_text(entity_note))
    elif isinstance(burn_in, int):
        rule = _known(_BURN_IN_RULES, header.get("burn_in_rule"))
        left_out = (
            f"The first {burn_in} occurrences of each simulated series are left out"
        )
        notes.append(escape_text(f"{left_out}: {rule}." if rule else f"{left_out}."))
    if isinstance(max_lag, int):
        notes.append(escape_text(f"Autocorrelations up to lag {max_lag}."))
    if (
        isinstance(scheme, str)
        and scheme in _MODEL_DRAWN_SCHEMES
        and (skewness := _known(_SKEWNESS_NOTES, residual))
    ):
        notes.append(escape_text(skewness))
    return notes


def _blank_side_notes(table: pl.DataFrame) -> list[str]:
    """One paragraph per side of *table* with no value, saying why. Returns HTML."""
    notes: list[str] = []
    for side, label in _BLANK_SIDE_LABELS.items():
        rows = table.filter(pl.col("side") == side)
        if rows.is_empty() or rows["value"].is_not_null().any():
            continue
        found = set(rows["null_reason"])
        texts = [
            _NULL_REASON_TEXT[reason] for reason in NULL_REASONS if reason in found
        ]
        notes.append(escape_text(f"{label} left blank: {' '.join(texts)}"))
    return notes


def _render_finding(finding: Diagnostic) -> str:
    title = (
        f'<p style="{NOTE_STYLE};margin-bottom:4px">'
        f"<b>{escape_text(finding.title)}</b></p>"
    )
    if finding.table is None:
        return title + f'<p class="fold-summary">{escape_text(finding.summary)}</p>'
    columns = "".join(f"<th>{escape_text(name)}</th>" for name in finding.table.columns)
    rows = "".join(
        "<tr>" + "".join(f"<td>{escape_text(cell)}</td>" for cell in row) + "</tr>"
        for row in finding.table.rows
    )
    table = (
        '<table class="cost-breakdown-table">'
        f"<thead><tr>{columns}</tr></thead><tbody>{rows}</tbody></table>"
    )
    return title + folded_table(finding.summary, "", table, "Show the table")


def _render_reading_notes(data: DashboardData) -> str:
    """Render the settings of the statistics, then the findings about them."""
    quality = data.inflow_quality
    notes = _reading_notes(quality.header, quality.table)
    notes += _blank_side_notes(quality.table)
    if not data.stochastic_available:
        notes.append(_NO_STOCHASTIC_EXPORT)
    content = "".join(
        f'<p style="{NOTE_STYLE}">{note}</p>' for note in notes
    ) + "".join(_render_finding(finding) for finding in quality.findings)
    return collapsible_section(
        "Reading notes", content, section_id="v2-stoch-section-notes"
    )


def _render_noise_diagnostics(data: DashboardData) -> str:
    """Render the noise-diagnostics box plot across all stages."""
    if data.noise_openings.empty:
        return collapsible_section(
            "Noise Diagnostics",
            "<p>No noise data.</p>",
            section_id="v2-stoch-section-e",
        )

    box_fig = _chart_noise_boxplot_by_stage(data.noise_openings, data.stage_labels)
    box_html = make_chart_card(
        box_fig,
        "Noise Distribution by Stage",
        "v2-stoch-noise-boxplot",
    )

    content = chart_grid([box_html], single=True)
    return collapsible_section(
        "Noise Diagnostics",
        content,
        section_id="v2-stoch-section-e",
    )


def _render_ar_model_summary(data: DashboardData) -> str:
    """Render the AR model summary (order distribution histogram)."""
    if not data.fitting_report.get("hydros"):
        return collapsible_section(
            "AR Model Summary",
            "<p>No AR model was fitted for this case.</p>",
            section_id="v2-stoch-section-f",
            default_collapsed=True,
        )

    order_fig = _chart_ar_order_distribution(data.fitting_report, data.hydro_meta)
    order_html = make_chart_card(
        order_fig,
        "AR Order Distribution",
        "v2-stoch-ar-order",
    )

    content = chart_grid([order_html], single=True)
    return collapsible_section(
        "AR Model Summary",
        content,
        section_id="v2-stoch-section-f",
        default_collapsed=True,
    )


# ---------------------------------------------------------------------------
# Tab interface (TabModule protocol)
# ---------------------------------------------------------------------------


def can_render(data: DashboardData) -> bool:
    """Return True when stochastic model output is available or the inflow
    indicator table holds a value."""
    return data.stochastic_available or bool(
        data.inflow_quality.table["value"].is_not_null().any()
    )


def render(data: DashboardData) -> str:
    """Return the full HTML string for the v2 Stochastic Model tab content area."""
    sections = [
        _render_reading_notes(data),
        _render_system_inflow_hero(data),
        _render_inflow_by_bus(data),
        _render_per_hydro_inflow_explorer(data),
        _render_spatial_correlation(data),
        _render_indicator_table(data),
    ]
    if data.stochastic_available:
        sections += [_render_noise_diagnostics(data), _render_ar_model_summary(data)]
    return "".join(sections)
