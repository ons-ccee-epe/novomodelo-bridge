"""Network (line-interchange) tab chart: source-model vs Novomodelo net flow, per line."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

import polars as pl

from novomodelo_bridge.comparators.charts._shared import (
    _BAND_FILL,
    _BAND_LINE,
    mark_transition,
    show_each_legend_group_once,
)
from novomodelo_bridge.comparators.charts.names import SOURCE_MODEL_NAMES, ChartNames
from novomodelo_bridge.comparators.code_alignment import COMPARED, REFERENCE, Side
from novomodelo_bridge.comparators.html_report import (
    COLOR_NEWAVE,
    COLOR_NOVOMODELO,
)
from novomodelo_bridge.comparators.model import ResultComparison, SideValue
from novomodelo_bridge.core.agreement import SHARED_PLANT_NET_FLOW, TIED_NET_FLOW
from novomodelo_bridge.core.compared_horizon import ComparedHorizon
from novomodelo_bridge.core.tolerances import is_effectively_infinite
from novomodelo_bridge.ui.html.plotly import facet_grid
from novomodelo_bridge.ui.html.plotly import plotly_div as _plotly_div

# (line id, title, stages, reference series, compared series, has bounds)
_LinePanel = tuple[int, str, list[int], list[float] | None, list[float] | None, bool]
_Capacity = tuple[float, float]


def _line_percentiles(line_pct: pl.DataFrame | None) -> dict[int, dict[int, dict]]:
    by_line: dict[int, dict[int, dict]] = {}
    if (
        line_pct is not None
        and not line_pct.is_empty()
        and {"net_flow_mw_p10", "net_flow_mw_p90"}.issubset(line_pct.columns)
    ):
        for r in line_pct.iter_rows(named=True):
            lid = int(r["entity_id"])
            sid = int(r["stage_id"])
            by_line.setdefault(lid, {})[sid] = r
    return by_line


def _line_capacities(
    line_meta: list[dict], line_bounds: pl.DataFrame | None
) -> tuple[dict[int, _Capacity], dict[int, dict[int, _Capacity]]]:
    """Each line's ``(direct, reverse)`` capacity in MW, static and per stage."""
    static_caps: dict[int, _Capacity] = {}
    for lm in line_meta:
        cap = lm.get("capacity", {})
        static_caps[int(lm["id"])] = (
            float(cap.get("direct_mw", 0.0) or 0.0),
            float(cap.get("reverse_mw", 0.0) or 0.0),
        )
    stage_caps: dict[int, dict[int, _Capacity]] = {}
    if line_bounds is not None and not line_bounds.is_empty():
        for row in line_bounds.iter_rows(named=True):
            stage_caps.setdefault(int(row["line_id"]), {})[int(row["stage_id"])] = (
                float(row.get("direct_mw", 0.0) or 0.0),
                float(row.get("reverse_mw", 0.0) or 0.0),
            )
    return static_caps, stage_caps


def _line_panels(
    by_line: Mapping[int, list[ResultComparison]],
    lone: Mapping[tuple[Side, int], list[SideValue]],
    bounded_ids: Collection[int],
    reference_label: str,
    candidate_label: str,
) -> list[_LinePanel]:
    """The aligned lines' panels by id, then the one-sided ones, reference
    first; a compared-only line has bounds when it is in *bounded_ids*."""
    panels: list[_LinePanel] = []
    for lid in sorted(by_line):
        rows_list = sorted(by_line[lid], key=lambda r: r.stage)
        title = rows_list[0].entity_name
        if rows_list[0].variable == TIED_NET_FLOW:
            title = f"{title} (tied route)"
        elif rows_list[0].variable == SHARED_PLANT_NET_FLOW:
            title = f"{title} (shares a plant)"
        panels.append(
            (
                lid,
                title,
                [r.stage for r in rows_list],
                [r.newave_value for r in rows_list],
                [r.novomodelo_value for r in rows_list],
                True,
            )
        )
    for side, lid in sorted(lone, key=lambda k: (k[0] != REFERENCE, k[1])):
        values = sorted(lone[side, lid], key=lambda v: v.stage)
        label = reference_label if side == REFERENCE else candidate_label
        series = [v.value for v in values]
        panels.append(
            (
                lid,
                f"{values[0].entity_name} (only in {label})",
                [v.stage for v in values],
                series if side == REFERENCE else None,
                series if side == COMPARED else None,
                side == COMPARED and lid in bounded_ids,
            )
        )
    return panels


def _bound_traces(
    stages: Sequence[int],
    static_cap: _Capacity,
    stage_caps: Mapping[int, _Capacity],
    xa: str,
    ya: str,
    *,
    show_legend: bool,
) -> list[dict]:
    """The dashed direct and −reverse capacity lines of one panel.

    Skips a direction when effectively infinite (the source model big-M sentinel
    99999 used for fictitious connections): those bounds dwarf real flows and
    compress every other trace to a flat strip at zero.
    """
    upper: list[tuple[int, float]] = []
    lower: list[tuple[int, float]] = []
    for s in stages:
        d_cap, r_cap = stage_caps.get(s, static_cap)
        if not is_effectively_infinite(d_cap):
            upper.append((s, d_cap))
        if not is_effectively_infinite(r_cap):
            lower.append((s, -r_cap))
    traces: list[dict] = []
    for name, points, legend in (
        ("Upper bound", upper, show_legend),
        ("Lower bound", lower, False),
    ):
        if points:
            traces.append(
                {
                    "x": [s for s, _ in points],
                    "y": [v for _, v in points],
                    "name": name,
                    "type": "scatter",
                    "mode": "lines",
                    "line": {"color": "#DC4C4C", "width": 1.5, "dash": "dash"},
                    "xaxis": xa,
                    "yaxis": ya,
                    "legendgroup": "bound",
                    "showlegend": legend,
                }
            )
    return traces


def line_summary_chart(
    results: list[ResultComparison],
    line_pct: pl.DataFrame | None,
    line_bounds: pl.DataFrame | None,
    line_meta: list[dict],
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None = None,
    one_sided: Sequence[SideValue] = (),
) -> str:
    """Per-line small-multiples comparing the source model vs Novomodelo net flow.

    One panel per aligned line. Each panel shows the Novomodelo P10–P90 band, Novomodelo median,
    and the source model mean, plus dashed upper/lower capacity bounds (direct /
    −reverse). A line on a tied loop is labelled a tied route, and a line
    between buses that share a hydro plant is labelled as such. A line only one
    side has gets a panel after the aligned ones, with that side's series alone.

    Raises:
        ValueError: a line id is both in *results* and in *one_sided*.
    """
    line_data = [r for r in results if r.entity_type == "line"]
    lone: dict[tuple[Side, int], list[SideValue]] = {}
    for v in one_sided:
        if v.entity_type == "line" and v.variable == "net_flow_mw":
            lone.setdefault((v.side, v.entity_id), []).append(v)
    if not line_data and not lone:
        return "<p>No line interchange data available.</p>"

    # Group by novomodelo_id.
    by_line: dict[int, list[ResultComparison]] = {}
    for r in line_data:
        by_line.setdefault(r.novomodelo_id, []).append(r)
    for _, lid in lone:
        if lid in by_line:
            raise ValueError(f"line {lid} is both paired and on one side")

    pct_by_lid = _line_percentiles(line_pct)
    static_caps, stage_caps = _line_capacities(line_meta, line_bounds)
    lines = _line_panels(by_line, lone, static_caps, reference_label, names.candidate)

    ncols = 2
    nrows = (len(lines) + ncols - 1) // ncols
    # Distribute panels evenly across the [0, 1] y-domain with a
    # constant gap between rows. The previous fixed-stride formula
    # produced negative y-domains for nrows ≥ 3 (rendering the bottom
    # rows outside the chart area) which made bottom panels disappear.
    panels = facet_grid(len(lines), ncols=2)

    traces: list[dict] = []
    layout: dict = {"title": "Net Line Flow (MW)"}
    first = True

    for idx, (lid, title, stages, nw, cb, capped) in enumerate(lines):
        panel = panels[idx]
        row_i = panel.row
        ax_idx = idx + 1
        xa = f"x{ax_idx}" if ax_idx > 1 else "x"
        ya = f"y{ax_idx}" if ax_idx > 1 else "y"

        xa_key = f"xaxis{ax_idx}" if ax_idx > 1 else "xaxis"
        ya_key = f"yaxis{ax_idx}" if ax_idx > 1 else "yaxis"
        layout[xa_key] = {
            "domain": panel.x_domain,
            "title": "Stage" if row_i == nrows - 1 else "",
            "anchor": ya,
        }
        layout[ya_key] = {"domain": panel.y_domain, "title": title, "anchor": xa}

        # P10-P90 band.
        line_pct_map = pct_by_lid.get(lid, {}) if cb is not None else {}
        if line_pct_map:
            p10 = [
                float(line_pct_map.get(s, {}).get("net_flow_mw_p10", 0) or 0)
                for s in stages
            ]
            p90 = [
                float(line_pct_map.get(s, {}).get("net_flow_mw_p90", 0) or 0)
                for s in stages
            ]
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

        if capped:
            traces.extend(
                _bound_traces(
                    stages,
                    static_caps.get(lid, (0.0, 0.0)),
                    stage_caps.get(lid, {}),
                    xa,
                    ya,
                    show_legend=first,
                )
            )

        # The source model + Novomodelo mean.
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

    if lone:
        show_each_legend_group_once(traces)

    mark_transition(layout, transition, names=names)
    return _plotly_div(traces, layout, height=max(nrows * 300 + 80, 360))
