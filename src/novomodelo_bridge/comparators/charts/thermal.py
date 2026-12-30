"""Thermal tab chart."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from novomodelo_bridge.comparators import analyze
from novomodelo_bridge.comparators.charts._shared import (
    _aggregate_percentile_traces,
    mark_transition,
)
from novomodelo_bridge.comparators.charts.names import SOURCE_MODEL_NAMES, ChartNames
from novomodelo_bridge.comparators.html_report import (
    COLOR_NEWAVE,
    COLOR_NOVOMODELO,
)
from novomodelo_bridge.comparators.model import ResultComparison, SideValue
from novomodelo_bridge.core.compared_horizon import ComparedHorizon
from novomodelo_bridge.ui.html.plotly import plotly_div as _plotly_div


def thermal_generation_chart(
    results: list[ResultComparison],
    pct_df: pl.DataFrame | None = None,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None = None,
    one_sided: Sequence[SideValue] = (),
) -> str:
    """Generation of every thermal plant of each side, summed by stage."""
    nw_by_stage, cb_by_stage = analyze.per_stage_sum_from_results(
        results, "thermal", "", one_sided
    )
    if not nw_by_stage and not cb_by_stage:
        return "<p>No thermal generation data.</p>"

    stages = sorted(set(nw_by_stage) | set(cb_by_stage))
    traces = _aggregate_percentile_traces(pct_df, "generation_mw", stages, names=names)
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
        "title": "Thermal Generation",
        "xaxis": {"title": "Stage"},
        "yaxis": {"title": "MW"},
    }

    mark_transition(layout, transition, names=names)
    return _plotly_div(traces, layout)
