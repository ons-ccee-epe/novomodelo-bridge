"""System, REE, and per-bus energy-balance tab charts."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from novomodelo_bridge.comparators import analyze
from novomodelo_bridge.comparators.charts._shared import (
    _BAND_FILL,
    _BAND_LINE,
    _REAL_SUBMARKET_ORDER,
    _aggregate_percentile_traces,
    mark_transition,
)
from novomodelo_bridge.comparators.charts.names import SOURCE_MODEL_NAMES, ChartNames
from novomodelo_bridge.comparators.code_alignment import COMPARED, REFERENCE, Side
from novomodelo_bridge.comparators.html_report import (
    COLOR_NEWAVE,
    COLOR_NOVOMODELO,
)
from novomodelo_bridge.comparators.model import ResultComparison, SideValue
from novomodelo_bridge.core.agreement import (
    SHARED_PLANT_NET_IMPORT,
    UNJUDGED_VARIANTS,
)
from novomodelo_bridge.core.compared_horizon import ComparedHorizon
from novomodelo_bridge.core.pandas_utils import as_float
from novomodelo_bridge.ui.html.document import escape_attr, escape_text
from novomodelo_bridge.ui.html.plotly import plotly_div as _plotly_div


def system_comparison_chart(
    results: list[ResultComparison],
    variable: str,
    title: str,
    pct_df: pl.DataFrame | None = None,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None = None,
    one_sided: Sequence[SideValue] = (),
) -> str:
    """Line chart of a system variable, summed over every bus of each side by
    stage, with the p10-p90 band."""
    nw_by_stage, cb_by_stage = analyze.per_stage_sum_from_results(
        results, "bus", variable, one_sided
    )
    if not nw_by_stage and not cb_by_stage:
        return f"<p>No {variable} data available.</p>"

    stages = sorted(set(nw_by_stage) | set(cb_by_stage))
    traces = _aggregate_percentile_traces(pct_df, variable, stages, names=names)
    traces.extend(
        [
            {
                "x": stages,
                "y": [nw_by_stage.get(s, 0) for s in stages],
                "name": reference_label,
                "type": "scatter",
                "mode": "lines",
                "line": {"color": COLOR_NEWAVE, "width": 2},
            },
            {
                "x": stages,
                "y": [cb_by_stage.get(s, 0) for s in stages],
                "name": f"{names.candidate} Mean",
                "type": "scatter",
                "mode": "lines",
                "line": {"color": COLOR_NOVOMODELO, "width": 2},
            },
        ]
    )

    layout = {
        "title": title,
        "xaxis": {"title": "Stage"},
        "yaxis": {"title": variable},
    }
    mark_transition(layout, transition, names=names)
    return _plotly_div(traces, layout)


def ree_energy_chart(
    results: list[ResultComparison],
    variable: str,
    title: str,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None = None,
) -> str:
    """Line chart comparing an REE energy variable by stage.

    Mirrors :func:`system_comparison_chart`'s aggregate-line
    shape (the source model's own value vs Novomodelo's, summed across every
    matched REE per stage), keyed on ``entity_type == "ree"`` instead of
    ``"bus"``. REE carries no Novomodelo percentile band --
    :class:`~novomodelo_bridge.comparators.model.PercentileData` has no ``ree``
    field -- so this omits the optional p10-p90 overlay entirely rather than
    fabricating one.
    """
    ree_data = [r for r in results if r.entity_type == "ree" and r.variable == variable]
    if not ree_data:
        return f"<p>No {variable} data available.</p>"

    nw_by_stage, cb_by_stage = analyze.per_stage_sum_from_results(
        results, "ree", variable
    )
    stages = sorted(set(nw_by_stage) | set(cb_by_stage))
    traces = [
        {
            "x": stages,
            "y": [nw_by_stage.get(s, 0) for s in stages],
            "name": reference_label,
            "type": "scatter",
            "mode": "lines",
            "line": {"color": COLOR_NEWAVE, "width": 2},
        },
        {
            "x": stages,
            "y": [cb_by_stage.get(s, 0) for s in stages],
            "name": f"{names.candidate} Mean",
            "type": "scatter",
            "mode": "lines",
            "line": {"color": COLOR_NOVOMODELO, "width": 2},
        },
    ]

    layout = {
        "title": title,
        "xaxis": {"title": "Stage"},
        "yaxis": {"title": variable},
    }
    mark_transition(layout, transition, names=names)
    return _plotly_div(traces, layout)


_BALANCE_VARS: list[tuple[str, str, str, str]] = [
    # (display_label, newave_var, novomodelo_var, unit)
    ("Hydro Generation", "GHTOT", "hydro_gen_mw", "MW"),
    ("Thermal Generation", "GTERM", "thermal_gen_mw", "MW"),
    ("Net Load", "NET_LOAD", "net_load_mw", "MW"),
    ("Deficit", "DEFT", "deficit_mw", "MW"),
    ("Excess", "EXCESSO", "excess_mw", "MW"),
]


def system_per_bus_chart(
    results: list[ResultComparison],
    variable: str,
    title: str,
    pct_df: pl.DataFrame | None = None,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None = None,
    one_sided: Sequence[SideValue] = (),
) -> str:
    """2x2 faceted per-bus chart with p10-p90 bands.

    Restricted to the real submarket buses (:data:`_REAL_SUBMARKET_ORDER`) so
    the grid is a clean 2x2 — fictitious/transhipment nodes are never faceted.
    A bus sharing a hydro plant with another bus is drawn from its own row,
    labelled as such; the group's row is not faceted. A bus only one side has
    takes its name's panel, with that side's series alone, when no other bus
    has the name.
    """
    buses, pct_by_eid = analyze.bus_groups_and_pct(results, variable, pct_df)
    p10_col = f"{variable}_p10"
    p90_col = f"{variable}_p90"

    bus_values = [v for v in one_sided if v.entity_type == "bus"]
    holders: dict[str, set[tuple[Side, int]]] = {}
    for v in bus_values:
        holders.setdefault(v.entity_name.upper(), set()).add((v.side, v.entity_id))
    shown = {variable, *UNJUDGED_VARIANTS.get(variable, ())}
    lone: dict[str, list[SideValue]] = {}
    for v in bus_values:
        name = v.entity_name.upper()
        if v.variable in shown and name not in buses and len(holders[name]) == 1:
            lone.setdefault(name, []).append(v)

    # Real submarkets only, fixed order for a clean 2x2 (fictitious buses excluded).
    ordered = [b for b in _REAL_SUBMARKET_ORDER if b in buses or b in lone]
    if not ordered:
        return f"<p>No {variable} data available.</p>"

    # 2x2 grid using plotly subplots via xaxis/yaxis domains.
    n = len(ordered)
    ncols = 2
    nrows = (n + 1) // ncols
    traces: list[dict] = []
    layout: dict = {"title": title}
    first = True

    for idx, bus_name in enumerate(ordered):
        row_i = idx // ncols
        col_i = idx % ncols
        ax_idx = idx + 1

        xa = f"x{ax_idx}" if ax_idx > 1 else "x"
        ya = f"y{ax_idx}" if ax_idx > 1 else "y"

        # Fixed-stride domains (0.52/0.47/0.44) — intentionally NOT facet_grid:
        # its gap formula yields different col_w/row_h and would drift this
        # chart's golden.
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
        nw: list[float] | None
        cb: list[float] | None
        if bus_name in lone:
            values = sorted(lone[bus_name], key=lambda v: v.stage)
            side = values[0].side
            label = reference_label if side == REFERENCE else names.candidate
            title_text = f"{bus_name} (only in {label})"
            stages = [v.stage for v in values]
            series = [v.value for v in values]
            nw = series if side == REFERENCE else None
            cb = series if side == COMPARED else None
            band_id = values[0].entity_id if side == COMPARED else None
        else:
            rows_sorted = sorted(buses[bus_name], key=lambda r: r.stage)
            title_text = (
                f"{bus_name} (shares a plant)"
                if rows_sorted[0].variable == SHARED_PLANT_NET_IMPORT
                else bus_name
            )
            stages = [r.stage for r in rows_sorted]
            nw = [r.newave_value for r in rows_sorted]
            cb = [r.novomodelo_value for r in rows_sorted]
            band_id = rows_sorted[0].novomodelo_id
        layout[ya_key] = {
            "domain": [round(y0, 3), round(y1, 3)],
            "title": title_text,
            "anchor": xa,
        }

        # P10-P90 band for this bus.
        bus_pct = pct_by_eid.get(band_id, {}) if band_id is not None else {}
        if bus_pct:
            p10 = [as_float(bus_pct.get(s, {}).get(p10_col, 0) or 0) for s in stages]
            p90 = [as_float(bus_pct.get(s, {}).get(p90_col, 0) or 0) for s in stages]
            traces.append(
                {
                    "x": stages + stages[::-1],
                    "y": p90 + p10[::-1],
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

        if nw is not None:
            traces.append(
                {
                    "x": stages,
                    "y": nw,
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
        if cb is not None:
            traces.append(
                {
                    "x": stages,
                    "y": cb,
                    "name": f"{names.candidate} Mean",
                    "type": "scatter",
                    "mode": "lines",
                    "line": {"color": COLOR_NOVOMODELO, "width": 2},
                    "xaxis": xa,
                    "yaxis": ya,
                    "legendgroup": "cb",
                    "showlegend": first,
                }
            )
        first = False

    # A one-sided panel lacks a side, so the first panel cannot hold the legend.
    if lone:
        listed: set[str] = set()
        for trace in traces:
            trace["showlegend"] = trace["legendgroup"] not in listed
            listed.add(trace["legendgroup"])

    mark_transition(layout, transition, names=names)
    return _plotly_div(traces, layout, height=nrows * 300 + 80)


def one_sided_bus_table(
    buses: Sequence[tuple[int, str, Side]],
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
) -> str:
    """Table of the ``(code, name, side)`` buses only one side has, ``""`` with
    none.
    """
    if not buses:
        return ""
    only_in = {
        REFERENCE: escape_text(f"Only in {reference_label}"),
        COMPARED: escape_text(f"Only in {names.candidate}"),
    }
    rows = "".join(
        f'<tr><td class="cb-num">{code}</td>'
        f'<td class="cb-cat">{escape_attr(name)}</td>'
        f'<td class="cb-cat">{only_in[side]}</td></tr>'
        for code, name, side in sorted(buses, key=lambda b: (b[2] != REFERENCE, b[0]))
    )
    return (
        '<table class="cost-breakdown-table one-sided-table" id="system-one-sided">'
        "<caption>Buses on one side only"
        ' <span class="cb-caption-note">— shown without comparison and left out '
        "of the verdict</span></caption>"
        '<thead><tr><th class="cb-num">Code</th><th class="cb-cat">Name</th>'
        '<th class="cb-cat">Side</th></tr></thead>'
        f"<tbody>{rows}</tbody></table>"
    )
