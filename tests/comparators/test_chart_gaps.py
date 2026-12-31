"""A stage with no data gets no band and no point, never a zero."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

from novomodelo_bridge.comparators.charts import (
    hydro_aggregate_chart,
    hydro_per_bus_chart,
    hydro_slack_aggregate_chart,
    hydro_slack_per_bus_chart,
    novomodelo_aggregate_chart,
)
from novomodelo_bridge.comparators.model import ResultComparison
from novomodelo_bridge.comparators.report_builder import build_energy_balance_tab
from tests.conftest import plotly_payloads

if TYPE_CHECKING:
    from collections.abc import Callable

_VARIABLE = "generation_mw"
_SLACK = "water_withdrawal_violation_pos_m3s"
_HYDRO_META: dict[int, dict] = {0: {"bus_ids": {100}}}
_BUS_META: dict[int, dict] = {100: {"name": "SUDESTE"}}


def _percentiles(variable: str) -> pl.DataFrame:
    """Plant 0 at stages 0 and 2, with no row for stage 1."""
    return pl.DataFrame(
        {
            "entity_id": [0, 0],
            "stage_id": [0, 2],
            f"{variable}_p10": [8.0, 9.0],
            f"{variable}_p90": [12.0, 13.0],
        }
    )


def _means(variable: str, stages: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "entity_id": [0] * len(stages),
            "stage_id": stages,
            variable: [10.0] * len(stages),
        }
    )


_RESULTS = [
    ResultComparison("hydro", "A", 1, 0, stage, _VARIABLE, 11.0, 10.0, 1.0, 0.1)
    for stage in (0, 1, 2)
]

_BANDED_CHARTS: dict[str, Callable[[], str]] = {
    "hydro-aggregate": lambda: hydro_aggregate_chart(
        _RESULTS, _VARIABLE, "T", _percentiles(_VARIABLE)
    ),
    "hydro-per-bus": lambda: hydro_per_bus_chart(
        _RESULTS, _VARIABLE, "T", _percentiles(_VARIABLE), _HYDRO_META, _BUS_META
    ),
    "novomodelo-aggregate": lambda: novomodelo_aggregate_chart(
        _means(_VARIABLE, [0, 1, 2]), _VARIABLE, "T", "u", _percentiles(_VARIABLE)
    ),
    "hydro-slack-aggregate": lambda: hydro_slack_aggregate_chart(
        _means(_SLACK, [0, 1, 2]), None, _SLACK, "T", _percentiles(_SLACK)
    ),
    "hydro-slack-per-bus": lambda: hydro_slack_per_bus_chart(
        _means(_SLACK, [0, 1, 2]),
        None,
        _SLACK,
        "T",
        _percentiles(_SLACK),
        _HYDRO_META,
        _BUS_META,
    ),
}


def _band(html: str) -> dict[str, Any]:
    traces, _ = plotly_payloads(html)[0]
    return next(trace for trace in traces if "fill" in trace)


@pytest.mark.parametrize("chart", _BANDED_CHARTS)
def test_a_stage_without_percentiles_splits_the_band(chart: str) -> None:
    band = _band(_BANDED_CHARTS[chart]())

    assert band["x"] == [0, 0, None, 2, 2]
    assert band["y"] == [12.0, 8.0, None, 13.0, 9.0]


def test_the_system_lines_stop_where_their_side_has_no_stage() -> None:
    nw_sin = pl.DataFrame(
        {"stage": [1, 2], "variable": ["GHID", "GHID"], "value": [5.0, 6.0]}
    )
    slacks = _means(_SLACK, [1])
    charts = [
        novomodelo_aggregate_chart(
            _means(_VARIABLE, [0]),
            _VARIABLE,
            "T",
            "u",
            nw_sin=nw_sin,
            nw_variable="GHID",
            nw_offset=0,
        ),
        hydro_slack_aggregate_chart(_means(_SLACK, [2]), slacks, _SLACK, "T"),
    ]

    drawn = [[trace["y"] for trace in plotly_payloads(html)[0][0]] for html in charts]

    assert drawn == [
        [[None, 5.0, 6.0], [10.0, None, None]],
        [[10.0, None], [None, 10.0]],
    ]


def test_the_energy_balance_draws_nothing_for_a_stage_one_side_lacks() -> None:
    nw_market = pl.DataFrame(
        {
            "newave_code": [1, 1],
            "stage": [1, 2],
            "variable": ["GHTOT", "GHTOT"],
            "value": [5.0, 6.0],
        }
    )
    bus_percentiles = pl.DataFrame(
        {
            "bus_id": [100, 100],
            "stage_id": [0, 2],
            "hydro_gen_mw_p10": [8.0, 9.0],
            "hydro_gen_mw_p50": [10.0, 11.0],
            "hydro_gen_mw_p90": [12.0, 13.0],
        }
    )

    html = build_energy_balance_tab(
        nw_market, bus_percentiles, _BUS_META, {1: "SUDESTE"}
    )

    traces, _ = plotly_payloads(html)[0]
    drawn = {trace["name"]: (trace["x"], trace["y"]) for trace in traces}
    assert drawn == {
        "Novomodelo P10–P90": ([0, 0, None, 2, 2], [12.0, 8.0, None, 13.0, 9.0]),
        "Novomodelo Median": ([0, 1, 2], [10.0, None, 11.0]),
        "NEWAVE": ([0, 1, 2], [5.0, 6.0, None]),
    }
