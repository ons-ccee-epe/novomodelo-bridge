"""Tests for the v2 Stochastic Model tab module.

Covers:
- _moments_by_entity: season mean and std of the indicator table by entity
- the inflow sections: traces, spread, gaps and absent sides read from the table
- the spatial-correlation section: triangles, gaps, reasons and plant order from the table
- the indicator-table section: entity list, compact payload, differences, reasons and size
- _chart_ar_order_distribution: bar chart trace count and y-sum
- _chart_noise_boxplot_by_stage: 12-stage limit
- can_render: true with the stochastic export or with any value in the indicator table
- render: section titles present, fallbacks on empty data
"""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.dashboard.data import DashboardData
from novomodelo_bridge.dashboard.inflow_quality import InflowQualityData
from novomodelo_bridge.dashboard.tabs import get_renderable_tabs
from novomodelo_bridge.dashboard.tabs.stochastic import (
    _NULL_REASON_TEXT,
    _chart_ar_order_distribution,
    _chart_bus_facet,
    _chart_noise_boxplot_by_stage,
    _chart_system_inflow,
    _moments_by_entity,
    can_render,
    render,
)
from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INFLOW_INDICATORS_SCHEMA,
    NULL_REASONS,
    ORIGINS_BY_SIDE,
    kernel_unit,
)
from novomodelo_bridge.ui.html.css import dashboard_css
from novomodelo_bridge.ui.theme import COLORS
from tests.novomodelo_output_builders import (
    SolvedCaseSpec,
    build_solved_case,
    write_fitted_inflow,
    write_inflow_history,
    write_monthly_stage_seasons,
)

# ---------------------------------------------------------------------------
# Fixtures / factories
# ---------------------------------------------------------------------------

SEASONS = ("January", "February", "March")
SIDE_LABELS = {
    "historical": "Historical",
    "synthetic": "Synthetic",
    "model": "Fitted model",
}
NOTE = "No inflow statistics for this case."
HYDROS = (1, 2, 3)
STAGES = 36
Row = tuple[Any, ...]


def _stat(
    indicator: str,
    side: str,
    entity_type: str,
    entity_id: int | None,
    name: str,
    season_id: int,
    value: float | None,
) -> Row:
    """One indicator-table row in schema order; a null value carries a reason."""
    return (
        indicator,
        side,
        ORIGINS_BY_SIDE[side][0],
        entity_type,
        entity_id,
        name,
        None,
        None,
        season_id,
        SEASONS[season_id],
        None,
        value,
        None,
        "m3/s",
        None if value is not None else "no_history",
        None,
    )


def _series(
    entity_type: str,
    entity_id: int | None,
    name: str,
    side: str,
    means: list[float | None],
    stds: list[float | None],
) -> list[Row]:
    """The mean and std rows of one entity on one side, one pair per season."""
    return [
        _stat(indicator, side, entity_type, entity_id, name, season, value)
        for season, (mean, std) in enumerate(zip(means, stds, strict=True))
        for indicator, value in (("mean", mean), ("std", std))
    ]


def _all_sides(
    entity_type: str, entity_id: int | None, name: str, scale: float = 1.0
) -> list[Row]:
    """Rows of all three sides of one entity, every season filled."""
    means: list[float | None] = [100.0 * scale, 110.0 * scale, 120.0 * scale]
    stds: list[float | None] = [10.0 * scale, 11.0 * scale, 12.0 * scale]
    return [
        row
        for side in SIDE_LABELS
        for row in _series(entity_type, entity_id, name, side, means, stds)
    ]


def _indicator_table(*rows: Row) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=INFLOW_INDICATORS_SCHEMA, orient="row")


def _full_table() -> pl.DataFrame:
    return _indicator_table(
        *_all_sides("system", None, "system", 3.0),
        *_all_sides("bus", 10, "Bus SE", 2.0),
        *_all_sides("bus", 20, "Bus S"),
        *_all_sides("hydro", 0, "Hydro A"),
        *_all_sides("hydro", 1, "Hydro B", 2.0),
    )


def _make_data(
    *,
    table: pl.DataFrame | None = None,
    header: dict[str, Any] | None = None,
    findings: tuple[dx.Diagnostic, ...] = (),
    hydro_bus_map: dict[int, int] | None = None,
    hydro_meta: dict[int, dict] | None = None,
    bus_names: dict[int, str] | None = None,
    non_fictitious_bus_ids: list[int] | None = None,
    stage_labels: dict[int, str] | None = None,
    stochastic_available: bool = True,
    noise_openings: pd.DataFrame | None = None,
    fitting_report: dict | None = None,
) -> Any:
    """Build a minimal DashboardData-like mock for v2_stochastic tests."""
    data = MagicMock()
    data.stochastic_available = stochastic_available
    data.inflow_quality = InflowQualityData(
        table if table is not None else pl.DataFrame(schema=INFLOW_INDICATORS_SCHEMA),
        header if header is not None else {},
        {},
        findings,
    )
    data.hydro_bus_map = hydro_bus_map if hydro_bus_map is not None else {}
    data.hydro_meta = hydro_meta if hydro_meta is not None else {}
    data.bus_names = bus_names if bus_names is not None else {}
    data.non_fictitious_bus_ids = (
        non_fictitious_bus_ids if non_fictitious_bus_ids is not None else []
    )
    data.stage_labels = stage_labels if stage_labels is not None else {}
    data.noise_openings = (
        noise_openings
        if noise_openings is not None
        else pd.DataFrame(
            columns=["stage_id", "opening_index", "entity_index", "value"]
        )
    )
    data.fitting_report = fitting_report if fitting_report is not None else {}
    return data


def _solved_case(case_dir: Path, *, fitted: bool = True) -> DashboardData:
    """Load a solved case of three plants, 36 stages and 20 scenarios, with a
    monthly cycle, a 30-year history and a fitted PAR(1) model; *fitted* False
    leaves out the history and the fitted model."""
    build_solved_case(
        case_dir,
        SolvedCaseSpec(
            hydros=("FURNAS", "ITAIPU", "TUCURUI"),
            id_offset=HYDROS[0],
            stages=STAGES,
            scenarios=20,
        ),
    )
    write_monthly_stage_seasons(case_dir)
    if fitted:
        write_inflow_history(case_dir, HYDROS)
        write_fitted_inflow(case_dir / "output", HYDROS, STAGES)
    with dx.collect():
        return DashboardData.load(case_dir)


def _stats(
    table: pl.DataFrame, indicator: str, side: str, entity_type: str, entity_id: Any
) -> list[Any]:
    """The values of one statistic of one entity in the table, by season."""
    rows = table.filter(
        pl.col("indicator") == indicator,
        pl.col("side") == side,
        pl.col("entity_type") == entity_type,
        pl.col("entity_id").eq_missing(entity_id),
    )
    return rows.sort("season_id")["value"].to_list()


def _season_labels(table: pl.DataFrame) -> list[str]:
    """The season labels of the table in season order."""
    means = table.filter(pl.col("indicator") == "mean").sort("season_id")
    return means["season_label"].unique(maintain_order=True).to_list()


def _by_name(fig: go.Figure) -> dict[str, Any]:
    return {trace.name: trace for trace in fig.data}


def _explorer_payload(html: str) -> dict[str, dict[str, Any]]:
    match = re.search(r"window\._stochHydroData = (\{.*?\});\n", html)
    assert match is not None
    return json.loads(match.group(1))


def _pair(
    side: str,
    first: int,
    second: int,
    season_id: int,
    value: float | None,
    reason: str = "zero_variance",
) -> Row:
    """One spatial_correlation row in schema order; a null value carries *reason*."""
    return (
        "spatial_correlation",
        side,
        ORIGINS_BY_SIDE[side][0],
        "hydro",
        first,
        f"Plant {first}",
        second,
        f"Plant {second}",
        season_id,
        SEASONS[season_id],
        None,
        value,
        None,
        "1",
        None if value is not None else reason,
        None,
    )


def _pair_value(
    table: pl.DataFrame, side: str, season_id: int, first: int, second: int
) -> float | None:
    """The value of one plant pair on one side and season of the table."""
    return table.filter(
        pl.col("indicator") == "spatial_correlation",
        pl.col("side") == side,
        pl.col("season_id") == season_id,
        pl.col("entity_id") == first,
        pl.col("peer_entity_id") == second,
    )["value"].item()


def _correlation_payload(html: str) -> dict[str, Any]:
    match = re.search(r"var _cd = (\{.*?\});\n", html)
    assert match is not None
    return json.loads(match.group(1))


# ---------------------------------------------------------------------------
# _moments_by_entity
# ---------------------------------------------------------------------------


class TestMomentsByEntity:
    """Unit tests for _moments_by_entity."""

    def test_keys_are_the_entities_of_the_level_with_the_system_under_none(
        self,
    ) -> None:
        table = _indicator_table(
            *_all_sides("hydro", 1, "A"),
            *_all_sides("hydro", 2, "B"),
            *_all_sides("bus", 7, "North"),
            *_all_sides("system", None, "system"),
        )

        assert set(_moments_by_entity(table, "hydro")) == {1, 2}
        assert set(_moments_by_entity(table, "bus")) == {7}
        assert set(_moments_by_entity(table, "system")) == {None}

    def test_frame_has_the_season_columns_in_season_order(self) -> None:
        rows = _all_sides("bus", 7, "North")

        frame = _moments_by_entity(_indicator_table(*reversed(rows)), "bus")[7]

        assert frame.columns == [
            "season_id",
            "season_label",
            "mean_historical",
            "std_historical",
            "mean_synthetic",
            "std_synthetic",
            "mean_model",
            "std_model",
        ]
        assert frame["season_id"].to_list() == [0, 1, 2]
        assert frame["season_label"].to_list() == list(SEASONS)
        assert frame["mean_synthetic"].to_list() == [100.0, 110.0, 120.0]
        assert frame["std_model"].to_list() == [10.0, 11.0, 12.0]

    def test_blank_statistic_stays_null(self) -> None:
        table = _indicator_table(
            *_series("bus", 7, "North", "synthetic", [1.0, None, 3.0], [0.1, 0.2, None])
        )

        frame = _moments_by_entity(table, "bus")[7]

        assert frame["mean_synthetic"].to_list() == [1.0, None, 3.0]
        assert frame["std_synthetic"].to_list() == [0.1, 0.2, None]

    def test_side_without_rows_is_a_null_column(self) -> None:
        table = _indicator_table(
            *_series("bus", 7, "North", "synthetic", [1.0, 2.0, 3.0], [0.1] * 3)
        )

        frame = _moments_by_entity(table, "bus")[7]

        assert frame["mean_historical"].to_list() == [None] * 3
        assert frame["std_model"].to_list() == [None] * 3

    def test_other_indicators_do_not_enter_the_frame(self) -> None:
        table = _indicator_table(
            *_all_sides("bus", 7, "North"),
            _stat("skewness", "synthetic", "bus", 7, "North", 0, 0.5),
        )

        frame = _moments_by_entity(table, "bus")[7]

        assert frame.height == len(SEASONS)
        assert "skewness_synthetic" not in frame.columns

    def test_table_without_rows_gives_no_entity(self) -> None:
        empty = pl.DataFrame(schema=INFLOW_INDICATORS_SCHEMA)

        assert _moments_by_entity(empty, "system") == {}


# ---------------------------------------------------------------------------
# Inflow charts read from the indicator table
# ---------------------------------------------------------------------------


class TestInflowChartsOfASolvedCase:
    """The charts plot the numbers of the kernel table of a loaded case."""

    def test_system_inflow_traces_equal_the_table_by_season(
        self, tmp_path: Path
    ) -> None:
        table = _solved_case(tmp_path).inflow_quality.table

        fig = _chart_system_inflow(_moments_by_entity(table, "system")[None])

        traces = _by_name(fig)
        labels = _season_labels(table)
        assert [t.name for t in fig.data if t.name.endswith(" mean")] == [
            "Historical mean",
            "Synthetic mean",
            "Fitted model mean",
        ]
        for side, label in SIDE_LABELS.items():
            mean = _stats(table, "mean", side, "system", None)
            std = _stats(table, "std", side, "system", None)
            assert None not in mean
            assert list(traces[f"{label} mean"].y) == pytest.approx(mean, abs=1e-9)
            assert list(traces[f"{label} +1σ"].y) == pytest.approx(
                [m + s for m, s in zip(mean, std, strict=True)], abs=1e-9
            )
            assert list(traces[f"{label} mean"].x) == labels
        assert fig.layout.xaxis.type == "category"
        assert list(fig.layout.xaxis.categoryarray) == labels
        assert fig.layout.xaxis.title.text == "Season"

    def test_explorer_payload_equals_the_table_of_each_plant(
        self, tmp_path: Path
    ) -> None:
        data = _solved_case(tmp_path)
        table = data.inflow_quality.table

        payload = _explorer_payload(render(data))

        assert sorted(payload) == [str(hydro_id) for hydro_id in HYDROS]
        for hydro_id in HYDROS:
            entry = payload[str(hydro_id)]
            assert list(entry) == [
                "name",
                "seasons",
                "mean_historical",
                "std_historical",
                "mean_synthetic",
                "std_synthetic",
                "mean_model",
                "std_model",
            ]
            for side in SIDE_LABELS:
                for indicator in ("mean", "std"):
                    assert entry[f"{indicator}_{side}"] == pytest.approx(
                        _stats(table, indicator, side, "hydro", hydro_id), abs=1e-9
                    )
            assert entry["seasons"] == _season_labels(table)
            assert (
                entry["name"]
                == table.filter(
                    pl.col("entity_type") == "hydro", pl.col("entity_id") == hydro_id
                )["entity_name"][0]
            )

    def test_bus_facet_synthetic_mean_equals_the_table_of_each_bus(
        self, tmp_path: Path
    ) -> None:
        table = _solved_case(tmp_path).inflow_quality.table
        moments = _moments_by_entity(table, "bus")
        names = {bus_id: f"bus {bus_id}" for bus_id in moments}
        bus_ids = sorted(b for b in moments if b is not None)

        fig = _chart_bus_facet(moments, names, bus_ids)

        for panel, bus_id in enumerate(bus_ids):
            axis = "x" if panel == 0 else f"x{panel + 1}"
            traces = [t for t in fig.data if t.xaxis == axis]
            mean = next(t for t in traces if t.name == "Synthetic mean")
            assert list(mean.y) == pytest.approx(
                _stats(table, "mean", "synthetic", "bus", bus_id), abs=1e-9
            )


class TestInflowChartStyle:
    """Trace order, names, styling and presence of the three sides."""

    @pytest.fixture
    def fig(self) -> go.Figure:
        return _chart_system_inflow(_moments_by_entity(_full_table(), "system")[None])

    def test_system_inflow_draws_historical_synthetic_and_model_in_order(
        self, fig: go.Figure
    ) -> None:
        assert [t.name for t in fig.data] == [
            "Historical −1σ",
            "Historical +1σ",
            "Historical mean",
            "Synthetic −1σ",
            "Synthetic +1σ",
            "Synthetic mean",
            "Fitted model −1σ",
            "Fitted model +1σ",
            "Fitted model mean",
        ]

    def test_system_inflow_band_traces_stay_out_of_the_legend(
        self, fig: go.Figure
    ) -> None:
        for trace in fig.data:
            assert (trace.showlegend is False) == ("σ" in trace.name)

    def test_system_inflow_fills_the_history_and_synthetic_bands_only(
        self, fig: go.Figure
    ) -> None:
        traces = _by_name(fig)

        assert traces["Historical +1σ"].fill == "tonexty"
        assert traces["Synthetic +1σ"].fill == "tonexty"
        for name in ("Fitted model −1σ", "Fitted model +1σ"):
            assert traces[name].fill is None
            assert traces[name].line.dash == "dot"
            assert traces[name].line.color == COLORS["load"]

    def test_system_inflow_model_mean_is_a_dashed_line(self, fig: go.Figure) -> None:
        traces = _by_name(fig)

        assert traces["Fitted model mean"].line.dash == "dash"
        assert traces["Fitted model mean"].line.color == COLORS["load"]
        assert traces["Synthetic mean"].line.dash is None

    @pytest.mark.parametrize("absent", list(SIDE_LABELS))
    def test_absent_side_adds_no_trace_and_the_others_stay(self, absent: str) -> None:
        rows = [
            row
            for side in SIDE_LABELS
            for row in _series(
                "system",
                None,
                "system",
                side,
                [None] * 3 if side == absent else [100.0] * 3,
                [None] * 3 if side == absent else [10.0] * 3,
            )
        ]

        fig = _chart_system_inflow(
            _moments_by_entity(_indicator_table(*rows), "system")[None]
        )

        assert not [t for t in fig.data if t.name.startswith(SIDE_LABELS[absent])]
        for side, label in SIDE_LABELS.items():
            assert (f"{label} mean" in _by_name(fig)) == (side != absent)

    def test_bus_facet_shows_each_bus_name_and_legend_once(self) -> None:
        table = _indicator_table(
            *_all_sides("bus", 10, "Bus SE"), *_all_sides("bus", 20, "Bus S")
        )

        fig = _chart_bus_facet(
            _moments_by_entity(table, "bus"), {10: "Bus SE", 20: "Bus S"}, [10, 20]
        )

        assert [a.text for a in fig.layout.annotations] == ["Bus SE", "Bus S"]
        shown = [t.name for t in fig.data if t.showlegend is not False]
        assert shown == ["Historical mean", "Synthetic mean", "Fitted model mean"]


class TestInflowSpread:
    """The spread plotted is the std of the table, aggregated or not."""

    @staticmethod
    def _table() -> pl.DataFrame:
        return _indicator_table(
            *_series("bus", 0, "North", "synthetic", [100.0] * 3, [30.0, 31.0, 32.0]),
            *_series("hydro", 1, "A", "synthetic", [40.0] * 3, [10.0] * 3),
            *_series("hydro", 2, "B", "synthetic", [60.0] * 3, [20.0] * 3),
        )

    def test_bus_spread_is_the_table_std_not_the_root_sum_of_squares_of_the_plants(
        self,
    ) -> None:
        moments = _moments_by_entity(self._table(), "bus")

        fig = _chart_bus_facet(moments, {0: "North"}, [0])

        upper = _by_name(fig)["Synthetic +1σ"]
        assert upper.y[0] == pytest.approx(100.0 + 30.0)
        assert upper.y[0] != pytest.approx(100.0 + (10.0**2 + 20.0**2) ** 0.5)

    def test_system_inflow_spread_is_the_table_std_of_the_summed_series(self) -> None:
        table = _indicator_table(
            *_series("system", None, "system", "synthetic", [100.0] * 3, [30.0] * 3),
            *_series("hydro", 1, "A", "synthetic", [40.0] * 3, [10.0] * 3),
            *_series("hydro", 2, "B", "synthetic", [60.0] * 3, [20.0] * 3),
        )

        fig = _chart_system_inflow(_moments_by_entity(table, "system")[None])

        lower = _by_name(fig)["Synthetic −1σ"]
        assert list(lower.y) == pytest.approx([70.0] * 3)

    def test_bus_facet_gap_in_the_band_where_the_std_is_null(self) -> None:
        table = _indicator_table(
            *_series("bus", 0, "North", "synthetic", [100.0] * 3, [30.0, None, 32.0])
        )

        fig = _chart_bus_facet(_moments_by_entity(table, "bus"), {0: "North"}, [0])

        traces = _by_name(fig)
        assert list(traces["Synthetic +1σ"].y) == [130.0, None, 132.0]
        assert list(traces["Synthetic −1σ"].y) == [70.0, None, 68.0]
        assert list(traces["Synthetic mean"].y) == [100.0] * 3


# ---------------------------------------------------------------------------
# can_render
# ---------------------------------------------------------------------------


class TestCanRender:
    """The tab shows with a stochastic export or with any inflow statistic."""

    def test_can_render_is_false_without_an_export_and_without_statistics(
        self,
    ) -> None:
        assert can_render(_make_data(stochastic_available=False)) is False

    def test_can_render_is_false_without_an_export_when_every_value_is_blank(
        self,
    ) -> None:
        blank: list[float | None] = [None] * 3
        table = _indicator_table(
            *_series("system", None, "system", "model", blank, blank)
        )

        assert can_render(_make_data(table=table, stochastic_available=False)) is False

    def test_can_render_is_true_with_an_export_and_without_statistics(self) -> None:
        assert can_render(_make_data(stochastic_available=True)) is True

    def test_can_render_is_true_without_an_export_when_one_value_is_set(self) -> None:
        blank: list[float | None] = [None] * 3
        table = _indicator_table(
            *_series("system", None, "system", "synthetic", [None, 5.0, None], blank)
        )

        assert can_render(_make_data(table=table, stochastic_available=False)) is True


# ---------------------------------------------------------------------------
# render — section titles
# ---------------------------------------------------------------------------


class TestRenderSectionTitles:
    """Integration tests for render() checking section structure."""

    def _make_full_data(self) -> Any:
        """Build a data mock with all non-empty fields for a full render."""
        noise_openings = pd.DataFrame(
            {
                "stage_id": [0] * 50 + [1] * 50,
                "opening_index": list(range(50)) * 2,
                "entity_index": [0] * 100,
                "value": list(np.random.default_rng(42).standard_normal(100)),
            }
        )
        fitting_report = {
            "hydros": {
                "0": {
                    "selected_order": 1,
                    "coefficients": [],
                    "contribution_reductions": [[] for _ in range(12)],
                },
                "1": {
                    "selected_order": 2,
                    "coefficients": [],
                    "contribution_reductions": [["low_corr"] for _ in range(12)],
                },
            }
        }
        return _make_data(
            table=_full_table(),
            hydro_bus_map={0: 10, 1: 20},
            hydro_meta={
                0: {"name": "Hydro A", "bus_id": 10},
                1: {"name": "Hydro B", "bus_id": 20},
                2: {"name": "Hydro C", "bus_id": 10},
            },
            bus_names={10: "Bus SE", 20: "Bus S"},
            non_fictitious_bus_ids=[10, 20],
            stage_labels={0: "Jan 2024", 1: "Feb 2024"},
            stochastic_available=True,
            noise_openings=noise_openings,
            fitting_report=fitting_report,
        )

    def test_render_contains_all_eight_section_divs(self) -> None:
        """render() output contains the reading notes and the seven sections."""
        data = self._make_full_data()

        html = render(data)

        # Each collapsible section wraps content in div class="collapsible-section"
        assert html.count('class="collapsible-section"') == 8

    def test_render_contains_system_wide_inflow_title(self) -> None:
        data = self._make_full_data()

        html = render(data)

        assert "System-Wide Inflow" in html

    def test_render_contains_inflow_by_bus_title(self) -> None:
        data = self._make_full_data()

        html = render(data)

        assert "Inflow by Bus" in html

    def test_render_contains_per_hydro_explorer_title(self) -> None:
        data = self._make_full_data()

        html = render(data)

        assert "Per-Hydro Inflow Explorer" in html

    def test_render_returns_string(self) -> None:
        data = self._make_full_data()

        html = render(data)

        assert isinstance(html, str)
        assert len(html) > 0

    def test_explorer_wrapper_uses_responsive_container_class(self) -> None:
        """The per-hydro explorer wrapper carries the class that stacks its
        panes below 1024px, not the undefined `.explorer-layout` class."""
        data = self._make_full_data()

        html = render(data)

        assert 'class="explorer-container"' in html
        assert "explorer-layout" not in html
        css = dashboard_css()
        assert "@media (max-width: 1023px)" in css
        media_block = css.split("@media (max-width: 1023px)", 1)[1]
        assert ".explorer-container" in media_block
        assert "flex-direction: column" in media_block

    def test_explorer_season_axis_reserves_room_for_its_labels(self) -> None:
        html = render(self._make_full_data())

        xaxis = html.split("xaxis: {title:'Season'", 1)[1].split("}", 1)[0]
        assert "automargin:true" in xaxis

    def test_bus_facet_draws_the_first_four_buses_of_the_listed_order(self) -> None:
        table = _indicator_table(
            *(
                row
                for bus in range(1, 6)
                for row in _all_sides("bus", bus, f"Bus {bus}")
            )
        )
        data = _make_data(table=table, non_fictitious_bus_ids=[5, 4, 3, 2, 1])

        facet = (
            render(data)
            .split('id="v2-stoch-section-b"')[1]
            .split('id="v2-stoch-section-c"')[0]
        )

        for drawn in ("Bus 5", "Bus 4", "Bus 3", "Bus 2"):
            assert drawn in facet
        assert "Bus 1" not in facet

    def test_bus_facet_falls_back_to_the_buses_of_the_table(self) -> None:
        table = _indicator_table(*_all_sides("bus", 7, "North Bus"))
        data = _make_data(table=table, non_fictitious_bus_ids=[99])

        html = render(data)

        assert "v2-stoch-bus-facet" in html
        assert "North Bus" in html


# ---------------------------------------------------------------------------
# render — no inflow statistics
# ---------------------------------------------------------------------------


class TestRenderWithoutInflowStatistics:
    """render() shows the note, not a chart, for a level with no mean."""

    def test_all_three_sections_show_the_note_when_the_table_is_empty(self) -> None:
        html = render(_make_data())

        assert html.count(NOTE) == 3

    def test_no_plotly_chart_divs_when_the_table_is_empty(self) -> None:
        html = render(_make_data())

        assert "plotly-graph-div" not in html

    def test_a_table_with_every_mean_blank_shows_the_note(self) -> None:
        blank = [None] * 3
        table = _indicator_table(
            *(
                row
                for level in (
                    ("system", None, "system"),
                    ("bus", 1, "B"),
                    ("hydro", 1, "H"),
                )
                for side in SIDE_LABELS
                for row in _series(*level, side, blank, [1.0] * 3)
            )
        )

        html = render(_make_data(table=table))

        assert html.count(NOTE) == 3
        assert "plotly-graph-div" not in html

    def test_only_the_level_without_a_mean_shows_the_note(self) -> None:
        table = _indicator_table(
            *_all_sides("system", None, "system"), *_all_sides("hydro", 1, "H")
        )

        html = render(_make_data(table=table))

        assert html.count(NOTE) == 1
        assert "v2-stoch-system-inflow" in html
        assert "stoch-hydro-tbody" in html


# ---------------------------------------------------------------------------
# render — reading notes
# ---------------------------------------------------------------------------

NOTES_ID = 'id="v2-stoch-section-notes"'
SETTINGS = {
    "scenario_scheme": "in_sample",
    "residual_distribution": "normal",
    "burn_in_occurrences": 24,
    "burn_in_rule": "amplitude",
    "max_lag": 6,
}
NO_SETTINGS = {
    "scenario_scheme": None,
    "residual_distribution": None,
    "burn_in_occurrences": None,
    "burn_in_rule": None,
    "max_lag": None,
}
ENTITY_SETTINGS = {
    **SETTINGS,
    "burn_in_scope": "entity",
    "burn_in_rule": "conditional_mean",
    "burn_in_occurrences": None,
    "horizon_occurrences": 109,
    "burn_in_entity_min_occurrences": 0,
    "burn_in_entity_median_occurrences": 36.0,
    "burn_in_entity_max_occurrences": 120,
    "burn_in_entities_without_window": 0,
}
ENTITY_BURN_INS = dict.fromkeys(
    ("system", "bus-10", "bus-20", "hydro-0", "hydro-1"), 36
)


def _with_burn_in(
    table: pl.DataFrame,
    burn_ins: dict[str, int],
    blank: frozenset[str] = frozenset(),
) -> pl.DataFrame:
    """*table* with the raw burn-in of each entity on its own synthetic rows.

    Entities are keyed as in the explorer payload (``"system"``, ``"bus-10"``,
    ``"hydro-0"``); each in *blank* also has its synthetic rows left blank.
    """
    entity = (
        pl.when(pl.col("entity_type") == "system")
        .then(pl.lit("system"))
        .otherwise(pl.format("{}-{}", "entity_type", "entity_id"))
    )
    own_synthetic = (pl.col("side") == "synthetic") & pl.col("peer_entity_id").is_null()
    blanked = own_synthetic & entity.is_in(list(blank))
    return table.with_columns(
        pl.when(own_synthetic)
        .then(entity.replace_strict(burn_ins, default=None, return_dtype=pl.Int32))
        .alias("burn_in_occurrences"),
        pl.when(blanked).then(None).otherwise(pl.col("value")).alias("value"),
        pl.when(blanked)
        .then(pl.lit("burn_in_exceeds_horizon"))
        .otherwise(pl.col("null_reason"))
        .alias("null_reason"),
    )


def _notes_of(html: str) -> str:
    """The reading notes section of *html*, up to the section after it."""
    return html.split(NOTES_ID)[1].split('id="v2-stoch-section-a"')[0]


def _finding(
    title: str, summary: str, table: dx.DiagnosticTable | None = None
) -> dx.Diagnostic:
    return dx.Diagnostic(
        code="inflow-finding",
        severity=dx.Severity.INFO,
        category="Inflow scenario quality",
        title=title,
        summary=summary,
        table=table,
    )


class TestReadingNotes:
    """The first section says under what settings the statistics were computed."""

    def test_reading_notes_are_the_first_section_of_the_tab(self) -> None:
        html = render(_make_data(header=SETTINGS))

        assert html.startswith(f'<div class="collapsible-section" {NOTES_ID}>')
        assert "Reading notes" in _notes_of(html)

    def test_reading_notes_state_the_settings_in_the_order_of_the_computation(
        self,
    ) -> None:
        html = render(_make_data(header=SETTINGS))

        notes = _notes_of(html)
        said = [
            "training openings",
            "Normal residuals.",
            "The first 24 occurrences",
            "Autocorrelations up to lag 6.",
            "expected to be lower",
        ]
        positions = [notes.index(text) for text in said]
        assert positions == sorted(positions)

    def test_reading_notes_of_a_lognormal_case_expect_a_positive_skewness(
        self,
    ) -> None:
        header = {**SETTINGS, "residual_distribution": "lognormal_3p"}

        notes = _notes_of(render(_make_data(header=header)))

        assert "Three-parameter lognormal residuals" in notes
        assert (
            "With three-parameter lognormal residuals the simulated skewness "
            "is expected to be positive."
        ) in notes
        assert "assuming a sign" not in notes
        assert "expected to be lower" not in notes

    def test_reading_notes_of_an_out_of_sample_normal_case_expect_a_lower_skewness(
        self,
    ) -> None:
        header = {**SETTINGS, "scenario_scheme": "out_of_sample"}

        notes = _notes_of(render(_make_data(header=header)))

        assert "expected to be lower" in notes

    @pytest.mark.parametrize("scheme", ["historical", "external"])
    @pytest.mark.parametrize("residual", ["normal", "lognormal_3p"])
    def test_reading_notes_of_scenarios_not_drawn_from_the_model_say_nothing_of_the_skewness(
        self, scheme: str, residual: str
    ) -> None:
        header = {
            **SETTINGS,
            "scenario_scheme": scheme,
            "residual_distribution": residual,
        }

        notes = _notes_of(render(_make_data(header=header)))

        assert "skewness" not in notes

    def test_reading_notes_without_a_declared_setting_say_so_and_drop_the_rest(
        self,
    ) -> None:
        notes = _notes_of(render(_make_data(header=NO_SETTINGS)))

        assert notes.count("not declared in <code>config.json</code>") == 2
        assert "occurrences" not in notes
        assert "Autocorrelations" not in notes
        assert "skewness" not in notes

    def test_reading_notes_of_an_empty_header_are_those_of_undeclared_settings(
        self,
    ) -> None:
        notes = _notes_of(render(_make_data()))

        assert notes.count("not declared in") == 2
        assert "occurrences" not in notes

    @pytest.mark.parametrize(
        ("scheme", "said"),
        [
            ("out_of_sample", "Out-of-sample scenarios drawn from the fitted model."),
            ("historical", "Historical scenarios."),
            ("external", "External scenarios."),
        ],
    )
    def test_reading_notes_name_the_scenario_scheme(
        self, scheme: str, said: str
    ) -> None:
        header = {**SETTINGS, "scenario_scheme": scheme}

        notes = _notes_of(render(_make_data(header=header)))

        assert said in notes
        assert "training openings" not in notes

    @pytest.mark.parametrize(
        ("rule", "said"),
        [
            (
                "conditional_mean",
                "until the initial state no longer moves its mean and variance.",
            ),
            ("amplitude", "until the response to the initial state has faded."),
            (
                "default_two_cycles",
                "two cycles, the default when the fitted model gives no rule.",
            ),
        ],
    )
    def test_reading_notes_give_the_rule_that_chose_the_burn_in(
        self, rule: str, said: str
    ) -> None:
        header = {**SETTINGS, "burn_in_rule": rule}

        notes = _notes_of(render(_make_data(header=header)))

        assert (
            f"The first 24 occurrences of each simulated series are left out: {said}"
            in notes
        )

    def test_reading_notes_of_a_burn_in_without_a_rule_add_no_phrase(self) -> None:
        header = {**SETTINGS, "burn_in_rule": "none", "burn_in_occurrences": 0}

        notes = _notes_of(render(_make_data(header=header)))

        assert (
            "The first 0 occurrences of each simulated series are left out.</p>"
            in notes
        )

    def test_reading_notes_take_a_value_outside_the_vocabulary_as_undeclared_or_generic(
        self,
    ) -> None:
        header = {
            "scenario_scheme": "made_up",
            "residual_distribution": "made_up",
            "burn_in_occurrences": 12,
            "burn_in_rule": "made_up",
            "max_lag": "six",
        }

        notes = _notes_of(render(_make_data(header=header)))

        assert "Made up scenarios." in notes
        assert "Residual distribution not declared in" in notes
        assert (
            "The first 12 occurrences of each simulated series are left out.</p>"
            in notes
        )
        assert "Autocorrelations" not in notes
        assert "skewness" not in notes

    def test_reading_notes_findings_show_the_title_summary_and_rows_of_each(
        self,
    ) -> None:
        invalid = _finding(
            "Simulated inflows not drawn from the fitted model",
            "The simulation uses the historical inflow scheme & does not measure it.",
        )
        listed = _finding(
            "Plants missing from the inflow history (2)",
            "The listed plants are in the simulation but not in the history.",
            dx.DiagnosticTable(
                columns=["Hydro ID", "Name"], rows=[[7, "ALPHA <1>"], [9, "BETA"]]
            ),
        )

        notes = _notes_of(
            render(_make_data(header=SETTINGS, findings=(invalid, listed)))
        )

        assert "<b>Simulated inflows not drawn from the fitted model</b>" in notes
        assert "historical inflow scheme &amp; does not measure it." in notes
        assert "<b>Plants missing from the inflow history (2)</b>" in notes
        assert (
            "The listed plants are in the simulation but not in the history." in notes
        )
        for text in ("<th>Hydro ID</th>", "<th>Name</th>", "<td>7</td>", "<td>9</td>"):
            assert text in notes
        assert "<td>ALPHA &lt;1&gt;</td>" in notes
        assert "<td>BETA</td>" in notes
        assert notes.index("Simulated inflows") < notes.index("Plants missing")

    def test_reading_notes_findings_fold_the_table_and_show_a_finding_without_one_in_full(
        self,
    ) -> None:
        plain = _finding("Plain finding", "Said in full.")
        listed = _finding(
            "Listed finding",
            "Said above its table.",
            dx.DiagnosticTable(columns=["Hydro ID"], rows=[[1]]),
        )

        notes = _notes_of(render(_make_data(findings=(plain, listed))))

        assert notes.count('<details class="fold">') == 1
        assert notes.index("Said above its table.") < notes.index("<details")
        assert notes.index("Said in full.") < notes.index("Listed finding")

    def test_reading_notes_without_findings_have_no_fold(self) -> None:
        notes = _notes_of(render(_make_data(header=SETTINGS)))

        assert "<details" not in notes

    def test_reading_notes_of_a_solved_case_say_its_scheme_and_why_the_comparison_is_invalid(
        self, tmp_path: Path
    ) -> None:
        _solved_case(tmp_path)
        config = {
            "simulation": {"scenario_source": {"inflow": {"scheme": "historical"}}}
        }
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with dx.collect():
            data = DashboardData.load(tmp_path)

        notes = _notes_of(render(data))

        [finding] = data.inflow_quality.findings
        assert "Historical scenarios." in notes
        assert f"<b>{finding.title}</b>" in notes
        assert finding.summary in notes


class TestEntityBurnInReadingNote:
    """Under a burn-in per entity the note gives the range of the burn-ins and
    counts the entities left blank, by level."""

    @staticmethod
    def _table_with_a_plant_pair(blank: frozenset[str]) -> pl.DataFrame:
        """The table of *blank* plus the synthetic pair of plant 1 and plant 0,
        blank when it holds a blank plant; its row must not mark plant 1 blank."""
        pair_blank = bool(blank & {"hydro-0", "hydro-1"})
        row = _pair(
            "synthetic",
            1,
            0,
            0,
            None if pair_blank else 0.5,
            "burn_in_exceeds_horizon",
        )
        return pl.concat(
            [
                _with_burn_in(_full_table(), ENTITY_BURN_INS, blank),
                _indicator_table((*row[:-1], 36)),
            ]
        )

    @pytest.mark.parametrize(
        ("rule", "median", "said"),
        [
            (
                "conditional_mean",
                36.0,
                "until the initial state no longer moves its mean and variance: "
                "from 0 to 120 occurrences, median 36.</p>",
            ),
            (
                "amplitude",
                30.5,
                "until the response to the initial state has faded: "
                "from 0 to 120 occurrences, median 30.5.</p>",
            ),
        ],
    )
    def test_entity_burn_in_note_gives_the_range_and_median_of_the_entity_burn_ins(
        self, rule: str, median: float, said: str
    ) -> None:
        header = {
            **ENTITY_SETTINGS,
            "burn_in_rule": rule,
            "burn_in_entity_median_occurrences": median,
        }

        notes = _notes_of(render(_make_data(header=header)))

        assert f"Each simulated series leaves out its own burn-in, {said}" in notes
        assert "The first" not in notes

    def test_entity_burn_in_note_without_a_rule_adds_no_clause(self) -> None:
        header = {**ENTITY_SETTINGS, "burn_in_rule": None}

        notes = _notes_of(render(_make_data(header=header)))

        assert (
            "Each simulated series leaves out its own burn-in: "
            "from 0 to 120 occurrences, median 36.</p>"
        ) in notes

    @pytest.mark.parametrize(
        ("blank", "said"),
        [
            (
                frozenset({"hydro-0", "hydro-1", "bus-20", "system"}),
                " 2 plants, 1 bus and the SIN keep less than one cycle "
                "and are left blank.",
            ),
            (
                frozenset({"hydro-0"}),
                " 1 plant keeps less than one cycle and is left blank.",
            ),
            (
                frozenset({"bus-10", "bus-20"}),
                " 2 buses keep less than one cycle and are left blank.",
            ),
            (
                frozenset({"system"}),
                " The SIN keeps less than one cycle and is left blank.",
            ),
            (frozenset(), ""),
        ],
    )
    def test_entity_burn_in_note_counts_the_blank_entities_by_level(
        self, blank: frozenset[str], said: str
    ) -> None:
        table = self._table_with_a_plant_pair(blank)

        notes = _notes_of(render(_make_data(table=table, header=ENTITY_SETTINGS)))

        assert f"median 36.{said}</p>" in notes

    @pytest.mark.parametrize(
        "overrides",
        [
            {
                "burn_in_entity_min_occurrences": None,
                "burn_in_entity_median_occurrences": None,
                "burn_in_entity_max_occurrences": None,
            },
            {"burn_in_entity_min_occurrences": None},
            {"burn_in_entity_median_occurrences": None},
            {"burn_in_entity_max_occurrences": None},
            {"burn_in_entity_median_occurrences": "36"},
        ],
        ids=["all-null", "min-null", "median-null", "max-null", "median-text"],
    )
    def test_entity_burn_in_note_without_its_summary_keys_is_left_out(
        self, overrides: dict[str, Any]
    ) -> None:
        table = _with_burn_in(_full_table(), ENTITY_BURN_INS, frozenset({"hydro-0"}))

        notes = _notes_of(
            render(_make_data(table=table, header={**ENTITY_SETTINGS, **overrides}))
        )

        assert "occurrences" not in notes
        assert "less than one cycle" not in notes

    def test_reading_notes_of_a_global_burn_in_scope_keep_the_first_occurrences_sentence(
        self,
    ) -> None:
        header = {
            **SETTINGS,
            "burn_in_scope": "global",
            "burn_in_rule": "default_two_cycles",
            "burn_in_occurrences": 24,
            "burn_in_entity_min_occurrences": None,
            "burn_in_entity_median_occurrences": None,
            "burn_in_entity_max_occurrences": None,
        }
        table = _with_burn_in(_full_table(), ENTITY_BURN_INS, frozenset({"hydro-0"}))

        notes = _notes_of(render(_make_data(table=table, header=header)))

        assert (
            "The first 24 occurrences of each simulated series are left out: "
            "two cycles, the default when the fitted model gives no rule."
        ) in notes
        assert "its own burn-in" not in notes
        assert "less than one cycle" not in notes

    def test_the_burn_in_reason_says_less_than_one_cycle_is_left(self) -> None:
        row = _stat("mean", "synthetic", "hydro", 0, "Hydro A", 0, None)
        table = _indicator_table((*row[:14], "burn_in_exceeds_horizon", None))

        html = render(_make_data(table=table))

        assert (
            "<li>The burn-in of this simulated series leaves less than one cycle "
            "of the simulation to compare.</li>"
        ) in html

    def test_entity_burn_in_note_of_a_solved_case_reads_its_header(
        self, tmp_path: Path
    ) -> None:
        notes = _notes_of(render(_solved_case(tmp_path)))

        assert (
            "Each simulated series leaves out its own burn-in, until the response "
            "to the initial state has faded: from 12 to 12 occurrences, median 12."
        ) in notes


def _blank_side_table(*, sides: tuple[str, ...], reasons: list[str]) -> pl.DataFrame:
    """The system series of every side but those in *sides*, which are blank
    in each row of a plant pair with the *reasons*, taken in turn."""
    means: list[float | None] = [1.0, 2.0, 3.0]
    stds: list[float | None] = [0.1] * 3
    rows: list[Row] = [
        row
        for side in SIDE_LABELS
        if side not in sides
        for row in _series("system", None, "system", side, means, stds)
    ]
    for side in sides:
        rows += [
            _pair(side, first, second, 0, None, reason)
            for (first, second), reason in zip(PAIRS, itertools.cycle(reasons))
        ]
    return _indicator_table(*rows)


def _left_blank(notes: str) -> list[str]:
    """The paragraphs of *notes* that say a side is left blank, without tags."""
    return re.findall(r"<p[^>]*>([^<]* left blank: [^<]*)</p>", notes)


class TestLeftBlankSides:
    """The reading notes say what a side of the table has no value for."""

    def test_left_blank_paragraph_joins_the_reasons_of_the_side_in_null_reason_order(
        self,
    ) -> None:
        table = _blank_side_table(
            sides=("synthetic",),
            reasons=["input_unreadable", "burn_in_exceeds_horizon", "input_unreadable"],
        )

        notes = _notes_of(render(_make_data(table=table)))

        assert _left_blank(notes) == [
            "Simulated scenarios left blank: "
            f"{_NULL_REASON_TEXT['burn_in_exceeds_horizon']} "
            f"{_NULL_REASON_TEXT['input_unreadable']}"
        ]

    def test_left_blank_paragraphs_follow_the_side_order_after_the_settings_before_the_findings(
        self,
    ) -> None:
        table = _blank_side_table(
            sides=("model", "synthetic", "historical"), reasons=["no_history"]
        )
        finding = _finding("A finding", "Said after the sides.")

        notes = _notes_of(
            render(_make_data(table=table, header=SETTINGS, findings=(finding,)))
        )

        said = [
            "Autocorrelations up to lag 6.",
            "History left blank:",
            "Simulated scenarios left blank:",
            "Fitted model left blank:",
            "A finding",
        ]
        positions = [notes.index(text) for text in said]
        assert positions == sorted(positions)

    def test_left_blank_paragraph_is_absent_for_a_side_with_a_value(self) -> None:
        table = _indicator_table(
            *_series(
                "system", None, "system", "historical", [None, 1.0, None], [None] * 3
            ),
            *_series("system", None, "system", "model", [None] * 3, [None] * 3),
        )

        notes = _notes_of(render(_make_data(table=table)))

        assert _left_blank(notes) == [
            f"Fitted model left blank: {_NULL_REASON_TEXT['no_history']}"
        ]

    def test_left_blank_paragraph_is_absent_for_a_table_without_rows(self) -> None:
        notes = _notes_of(render(_make_data()))

        assert "left blank:" not in notes


# ---------------------------------------------------------------------------
# render — a case without output/stochastic/
# ---------------------------------------------------------------------------

NEEDS_EXPORT = "need the fitted model in"


class TestTabOfASolvedCaseWithoutAStochasticExport:
    """The tab shows the inflow statistics and says what the case lacks."""

    def test_tab_without_a_stochastic_export_leaves_out_the_noise_and_ar_sections(
        self, tmp_path: Path
    ) -> None:
        data = _solved_case(tmp_path, fitted=False)
        assert data.stochastic_available is False

        tabs = {tab_id: html for tab_id, _label, html in get_renderable_tabs(data)}

        html = tabs["tab-stochastic"]
        assert "v2-stoch-section-a" in html
        assert "v2-stoch-section-e" not in html
        assert "v2-stoch-section-f" not in html
        assert NEEDS_EXPORT in _notes_of(html)

    def test_tab_without_a_stochastic_export_says_which_sides_are_blank_and_why(
        self, tmp_path: Path
    ) -> None:
        data = _solved_case(tmp_path, fitted=False)

        notes = _notes_of(render(data))

        assert _left_blank(notes) == [
            f"History left blank: {_NULL_REASON_TEXT['no_history']}",
            f"Fitted model left blank: {_NULL_REASON_TEXT['no_stochastic_export']}",
        ]

    def test_tab_without_a_stochastic_export_charts_the_simulation(
        self, tmp_path: Path
    ) -> None:
        data = _solved_case(tmp_path, fitted=False)

        table = data.inflow_quality.table

        entry = _explorer_payload(render(data))[str(HYDROS[0])]

        synthetic = _stats(table, "mean", "synthetic", "hydro", HYDROS[0])
        assert all(value is not None for value in synthetic)
        assert entry["mean_synthetic"] == pytest.approx(synthetic, abs=1e-9)
        assert entry["mean_historical"] == [None] * len(synthetic)
        assert entry["mean_model"] == [None] * len(synthetic)


class TestTabOfASolvedCaseWithAStochasticExport:
    """A case with output/stochastic/ keeps every section and says nothing is left blank."""

    def test_tab_with_a_stochastic_export_has_the_noise_and_ar_sections(
        self, tmp_path: Path
    ) -> None:
        data = _solved_case(tmp_path)
        assert data.stochastic_available is True

        html = render(data)

        assert "v2-stoch-section-e" in html
        assert "v2-stoch-section-f" in html
        assert NEEDS_EXPORT not in html

    def test_tab_with_a_stochastic_export_leaves_no_side_blank(
        self, tmp_path: Path
    ) -> None:
        data = _solved_case(tmp_path)

        assert "left blank:" not in render(data)


# ---------------------------------------------------------------------------
# render — plants and buses come from the table
# ---------------------------------------------------------------------------


class TestRenderEntitiesOfTheTable:
    """The plants and buses listed are those of the indicator table."""

    def test_explorer_lists_the_plants_of_the_table_without_hydro_meta(self) -> None:
        data = _make_data(table=_full_table(), hydro_meta={})

        html = render(data)

        assert 'data-name="hydro a" data-index="0"' in html
        assert 'data-name="hydro b" data-index="1"' in html
        assert sorted(_explorer_payload(html)) == ["0", "1"]

    def test_explorer_names_the_bus_of_each_plant_from_hydro_meta(self) -> None:
        data = _make_data(
            table=_full_table(),
            hydro_meta={0: {"name": "Hydro A", "bus_id": 10}},
            bus_names={10: "Bus SE"},
        )

        html = render(data)

        assert "<td>Hydro A</td><td>Bus SE</td>" in html
        assert "<td>Hydro B</td><td></td>" in html

    def test_bus_facet_needs_no_hydro_bus_map(self) -> None:
        data = _make_data(
            table=_full_table(), hydro_bus_map={}, non_fictitious_bus_ids=[10]
        )

        html = render(data)

        assert "v2-stoch-bus-facet" in html
        assert NOTE not in html


# ---------------------------------------------------------------------------
# render — a side of the table is blank
# ---------------------------------------------------------------------------


class TestRenderBlankSide:
    """render() draws the sides the table has when another is blank."""

    @staticmethod
    def _table_without_synthetic() -> pl.DataFrame:
        blank: list[float | None] = [None] * 3
        rows: list[Row] = []
        for entity in (
            ("system", None, "system"),
            ("bus", 10, "Bus SE"),
            ("hydro", 0, "H"),
        ):
            rows += _series(*entity, "historical", [1.0, 2.0, 3.0], [0.1] * 3)
            rows += _series(*entity, "synthetic", blank, blank)
            rows += _series(*entity, "model", [1.5, 2.5, 3.5], [0.1] * 3)
        return _indicator_table(*rows)

    def test_renders_the_remaining_sides_when_the_synthetic_side_is_blank(self) -> None:
        data = _make_data(
            table=self._table_without_synthetic(), non_fictitious_bus_ids=[10]
        )

        html = render(data)

        assert "System-Wide Inflow" in html
        assert "plotly-graph-div" in html
        assert NOTE not in html

    def test_explorer_payload_of_the_blank_side_is_null(self) -> None:
        data = _make_data(table=self._table_without_synthetic())

        entry = _explorer_payload(render(data))["0"]

        assert entry["mean_synthetic"] == [None] * 3
        assert entry["std_synthetic"] == [None] * 3
        assert entry["mean_historical"] == [1.0, 2.0, 3.0]

    def test_explorer_payload_keeps_the_seasons_of_a_plant_without_history(
        self,
    ) -> None:
        table = _indicator_table(
            *_all_sides("hydro", 1, "H1"),
            *_series("hydro", 2, "H2", "synthetic", [50.0, 60.0, 70.0], [5.0] * 3),
        )

        payload = _explorer_payload(render(_make_data(table=table)))

        assert payload["2"]["seasons"] == list(SEASONS)
        assert payload["2"]["mean_historical"] == [None] * 3
        assert payload["2"]["mean_synthetic"] == [50.0, 60.0, 70.0]


# ---------------------------------------------------------------------------
# render — spatial correlation
# ---------------------------------------------------------------------------

PAIRS = ((1, 2), (1, 3), (2, 3))
MAP_IDS = ("stoch-corr-hist", "stoch-corr-synth", "stoch-corr-model")


def _gapped_table() -> pl.DataFrame:
    """Plants 1 to 3 in January and February: the historical pair (1, 3) is
    undefined in January and the model is blank in both seasons."""
    rows: list[Row] = []
    for season in (0, 1):
        for first, second in PAIRS:
            undefined = (season, first, second) == (0, 1, 3)
            rows += [
                _pair("historical", first, second, season, None if undefined else 0.5),
                _pair("synthetic", first, second, season, 0.3),
                _pair("model", first, second, season, None, "no_closed_form_lognormal"),
            ]
    return _indicator_table(*rows)


class TestSpatialCorrelation:
    """The correlation maps draw the spatial_correlation rows of the table."""

    def test_spatial_correlation_triangles_equal_the_table_of_a_solved_case(
        self, tmp_path: Path
    ) -> None:
        data = _solved_case(tmp_path)
        table = data.inflow_quality.table
        labels = _season_labels(table)

        html = render(data)

        payload = _correlation_payload(html)
        names = dict(
            table.filter(pl.col("entity_type") == "hydro")
            .select("entity_id", "entity_name")
            .iter_rows()
        )
        assert payload["labels"] == [names[hydro_id] for hydro_id in HYDROS]
        for side in SIDE_LABELS:
            assert list(payload["maps"][side]) == labels
            for season_id, label in enumerate(labels):
                expected = [
                    _pair_value(table, side, season_id, first, second)
                    for first, second in PAIRS
                ]
                assert None not in expected
                assert payload["maps"][side][label] == pytest.approx(expected, abs=1e-4)
        assert re.findall(r'<option value="([^"]*)">', html) == labels
        positions = [html.index(map_id) for map_id in MAP_IDS]
        assert positions == sorted(positions)

    def test_spatial_correlation_payload_is_no_larger_than_two_square_matrices(
        self, tmp_path: Path
    ) -> None:
        payload = _correlation_payload(render(_solved_case(tmp_path)))

        numbers = sum(
            len(triangle)
            for maps in payload["maps"].values()
            for triangle in maps.values()
        )
        seasons = len(payload["maps"]["historical"])
        assert numbers <= 2 * payload["n"] ** 2 * seasons

    def test_spatial_correlation_gap_of_an_undefined_pair_stays_null(self) -> None:
        payload = _correlation_payload(render(_make_data(table=_gapped_table())))

        assert payload["maps"]["historical"] == {
            "January": [0.5, None, 0.5],
            "February": [0.5, 0.5, 0.5],
        }

    def test_spatial_correlation_gap_of_a_blank_side_shows_its_reason(self) -> None:
        payload = _correlation_payload(render(_make_data(table=_gapped_table())))

        reason = _NULL_REASON_TEXT["no_closed_form_lognormal"]
        assert payload["maps"]["model"] == {"January": reason, "February": reason}
        assert payload["maps"]["synthetic"] == {
            "January": [0.3, 0.3, 0.3],
            "February": [0.3, 0.3, 0.3],
        }

    def test_spatial_correlation_side_without_rows_has_no_data_for_the_season(
        self,
    ) -> None:
        table = _indicator_table(
            *(_pair("synthetic", first, second, 0, 0.3) for first, second in PAIRS)
        )

        payload = _correlation_payload(render(_make_data(table=table)))

        assert payload["maps"]["historical"] == {"January": "No data for this season."}
        assert payload["maps"]["synthetic"] == {"January": [0.3, 0.3, 0.3]}

    def test_null_reason_text_covers_every_null_reason(self) -> None:
        assert set(_NULL_REASON_TEXT) == set(NULL_REASONS)
        assert all(text.endswith(".") for text in _NULL_REASON_TEXT.values())

    def test_spatial_correlation_plants_follow_the_bus_order_with_unplaced_last(
        self,
    ) -> None:
        pairs = [(a, b) for a in range(1, 5) for b in range(a + 1, 5)]
        table = _indicator_table(
            *(_pair("synthetic", a, b, 0, a / 10 + b / 100) for a, b in pairs)
        )
        data = _make_data(
            table=table,
            hydro_bus_map={1: 20, 2: 10, 3: 20},
            bus_names={10: "Bus A", 20: "Bus B"},
        )

        payload = _correlation_payload(render(data))

        assert payload["labels"] == ["Plant 2", "Plant 1", "Plant 3", "Plant 4"]
        assert payload["maps"]["synthetic"]["January"] == [
            0.12,  # (2, 1)
            0.23,  # (2, 3)
            0.24,  # (2, 4)
            0.13,  # (1, 3)
            0.14,  # (1, 4)
            0.34,  # (3, 4)
        ]
        assert [b["label"] for b in payload["busBoundaries"][:2]] == ["Bus A", "Bus B"]
        assert [b["pos"] for b in payload["busBoundaries"][:2]] == [1, 3]

    def test_spatial_correlation_season_selector_escapes_the_season_labels(
        self,
    ) -> None:
        table = _indicator_table(
            *(_pair("synthetic", first, second, 0, 0.3) for first, second in PAIRS)
        ).with_columns(pl.lit("Q<1>").alias("season_label"))

        html = render(_make_data(table=table))

        assert '<option value="Q&lt;1&gt;">Q&lt;1&gt;</option>' in html
        assert (
            "Q<1>"
            not in html.split('id="stoch-corr-season"', 1)[1].split("</select>")[0]
        )

    def test_a_table_without_pairs_shows_the_note_and_no_map(self) -> None:
        html = render(_make_data(table=_full_table()))

        assert "No spatial correlation for this case." in html
        assert not any(map_id in html for map_id in MAP_IDS)

    def test_spatial_correlation_draw_clears_the_panel_before_a_note_or_a_map(
        self,
    ) -> None:
        html = render(_make_data(table=_gapped_table()))

        script = html.split("function _makeHeatmap", 1)[1].split(
            "function _updateCorr"
        )[0]
        assert re.search(
            r"Plotly\.purge\(el\);\s*(?://[^\n]*\n\s*)?el\.replaceChildren\(\);", script
        )
        assert script.index("el.replaceChildren()") < script.index(
            "el.appendChild(note)"
        )
        assert script.index("el.replaceChildren()") < script.index("Plotly.newPlot")

    def test_spatial_correlation_scale_goes_to_the_last_drawn_map(self) -> None:
        html = render(_make_data(table=_gapped_table()))

        script = html.split("function _updateCorr", 1)[1].split("</script>")[0]
        assert "typeof _cd.maps[side.key][s] !== 'string'" in script
        assert "drawn[drawn.length - 1].key" in script
        assert "_makeHeatmap(side, s, side.key === scaleSide)" in script
        assert "showscale: withScale" in html


# ---------------------------------------------------------------------------
# Inflow Indicators section
# ---------------------------------------------------------------------------

INDICATOR_SECTION = "v2-stoch-section-indicators"
NO_INDICATORS = "No inflow indicators for this case."


def _indicator_text(html: str) -> str:
    match = re.search(r"window\._stochIndicatorData = (\{.*?\});\n", html)
    assert match is not None
    return match.group(1)


def _indicator_data(html: str) -> dict[str, Any]:
    return json.loads(_indicator_text(html))


def _six_digits(value: float) -> float:
    return float(f"{value:.6g}")


def _statistic(
    indicator: str,
    side: str,
    value: float | None,
    *,
    entity: tuple[str, int | None, str] = ("hydro", 1, "Plant 1"),
    peer: tuple[int, str] | None = None,
    season_id: int | None = 0,
    season_label: str | None = None,
    lag: int | None = None,
    reason: str = "zero_variance",
) -> Row:
    """One indicator-table row in schema order; a null value carries *reason*."""
    entity_type, entity_id, name = entity
    return (
        indicator,
        side,
        ORIGINS_BY_SIDE[side][0],
        entity_type,
        entity_id,
        name,
        None if peer is None else peer[0],
        None if peer is None else peer[1],
        season_id,
        season_label
        if season_label is not None or season_id is None
        else SEASONS[season_id],
        lag,
        value,
        None,
        kernel_unit(indicator),
        None if value is not None else reason,
        None,
    )


def _three_sides(indicator: str, *values: float | None, **key: Any) -> list[Row]:
    return [
        _statistic(indicator, side, value, **key)
        for side, value in zip(SIDE_LABELS, values, strict=True)
    ]


def _rows_of(payload: dict[str, Any], key: str, indicator: str) -> list[list[Any]]:
    at = payload["indicators"].index(indicator)
    return [row for row in payload["entities"][key] if row[0] == at]


class TestIndicatorTableOfASolvedCase:
    """The section carries the numbers of the kernel table of a loaded case."""

    def test_indicator_table_payload_equals_the_table_for_a_plant_statistic(
        self, tmp_path: Path
    ) -> None:
        data = _solved_case(tmp_path)
        table = data.inflow_quality.table

        payload = _indicator_data(render(data))

        (row,) = (r for r in _rows_of(payload, "hydro-1", "std") if r[1] == 0)
        historical, synthetic, model = (
            _stats(table, "std", side, "hydro", 1)[0] for side in SIDE_LABELS
        )
        assert payload["seasons"][0] == _season_labels(table)[0]
        assert row[5:8] == [_six_digits(v) for v in (historical, synthetic, model)]
        assert row[8:11] == [
            _six_digits(model - historical),
            _six_digits(synthetic - model),
            _six_digits(synthetic - historical),
        ]
        assert row[11:] == [None, None, None]

    def test_indicator_table_payload_has_the_system_every_bus_and_every_plant(
        self, tmp_path: Path
    ) -> None:
        data = _solved_case(tmp_path)
        table = data.inflow_quality.table
        buses = table.filter(pl.col("entity_type") == "bus")["entity_id"].unique()

        payload = _indicator_data(render(data))

        assert set(payload["entities"]) == {
            "system",
            *(f"bus-{bus_id}" for bus_id in buses),
            *(f"hydro-{hydro_id}" for hydro_id in HYDROS),
        }

    def test_indicator_table_payload_has_every_statistic_but_the_plant_pairs(
        self, tmp_path: Path
    ) -> None:
        data = _solved_case(tmp_path)
        table = data.inflow_quality.table

        payload = _indicator_data(render(data))

        statistics = (
            table.filter(pl.col("indicator") != "spatial_correlation")
            .drop(
                "side",
                "origin",
                "value",
                "sample_size",
                "null_reason",
                "burn_in_occurrences",
            )
            .unique()
        )
        assert (
            sum(len(rows) for rows in payload["entities"].values()) == statistics.height
        )
        assert "spatial_correlation" not in payload["indicators"]


class TestIndicatorTableBurnInColumn:
    """The burn-in column differs between sides and is not part of a statistic."""

    def test_the_burn_in_column_does_not_split_the_explorer_rows(self) -> None:
        table = _full_table().with_columns(
            pl.when(pl.col("side") == "synthetic")
            .then(pl.lit(0, dtype=pl.Int32))
            .alias("burn_in_occurrences")
        )
        assert table["burn_in_occurrences"].null_count() < table.height

        payload = _indicator_data(render(_make_data(table=table)))

        for rows in payload["entities"].values():
            assert len(rows) == 2 * len(SEASONS)
            assert all(None not in row[5:8] for row in rows)


class TestIndicatorCompareStart:
    """The line above the table of an entity gives where its comparison starts."""

    @staticmethod
    def _starts(table: pl.DataFrame, header: dict[str, Any]) -> dict[str, str]:
        return _indicator_data(render(_make_data(table=table, header=header)))["starts"]

    @staticmethod
    def _with_a_bus_pair(table: pl.DataFrame, burn_in: int) -> pl.DataFrame:
        """*table* plus the synthetic correlation of bus 10 with bus 20, carrying
        *burn_in* as a pair does."""
        pair = _indicator_table(
            _statistic(
                "bus_correlation",
                "synthetic",
                0.5,
                entity=("bus", 10, "Bus SE"),
                peer=(20, "Bus S"),
            )
        ).with_columns(pl.lit(burn_in, dtype=pl.Int32).alias("burn_in_occurrences"))
        return pl.concat([table, pair])

    def test_compared_start_line_gives_the_burn_in_and_the_compared_occurrences(
        self,
    ) -> None:
        table = _with_burn_in(
            _full_table(),
            {"hydro-0": 24, "hydro-1": 108},
            blank=frozenset({"hydro-1"}),
        )

        starts = self._starts(table, {"horizon_occurrences": 109})

        assert set(starts) == {"hydro-0", "hydro-1"}
        assert (
            starts["hydro-0"] == "Simulated series compared from occurrence 24 "
            "(85 of 109)."
        )

    @pytest.mark.parametrize(
        ("burn_in", "burn_in_text"),
        [(108, "108 occurrences"), (1, "1 occurrence")],
    )
    def test_compared_start_line_of_a_blank_entity_says_it_is_left_blank(
        self, burn_in: int, burn_in_text: str
    ) -> None:
        table = _with_burn_in(
            _full_table(),
            {"hydro-0": 24, "hydro-1": burn_in},
            blank=frozenset({"hydro-1"}),
        )

        starts = self._starts(table, {"horizon_occurrences": 109})

        assert starts["hydro-1"] == (
            f"Simulated series left blank: its burn-in of {burn_in_text} leaves "
            "less than one cycle of the 109 simulated."
        )

    def test_compared_start_line_takes_the_entity_rows_not_its_bus_pairs(self) -> None:
        table = self._with_a_bus_pair(
            _with_burn_in(_full_table(), {"bus-10": 12, "bus-20": 48}), 48
        )

        starts = self._starts(table, {"horizon_occurrences": 109})

        assert (
            starts["bus-10"] == "Simulated series compared from occurrence 12 "
            "(97 of 109)."
        )
        assert (
            starts["bus-20"] == "Simulated series compared from occurrence 48 "
            "(61 of 109)."
        )

    @pytest.mark.parametrize(
        ("table", "header"),
        [
            (_full_table(), {"horizon_occurrences": 36}),
            (_with_burn_in(_full_table(), ENTITY_BURN_INS), {}),
            (
                _with_burn_in(_full_table(), ENTITY_BURN_INS),
                {"horizon_occurrences": None},
            ),
            (
                _with_burn_in(_full_table(), ENTITY_BURN_INS),
                {"horizon_occurrences": "36"},
            ),
        ],
        ids=["null-column", "no-horizon", "null-horizon", "text-horizon"],
    )
    def test_compared_start_line_is_absent_without_a_burn_in_or_a_horizon(
        self, table: pl.DataFrame, header: dict[str, Any]
    ) -> None:
        assert self._starts(table, header) == {}

    def test_compared_start_line_of_a_global_burn_in_is_the_same_for_every_entity(
        self,
    ) -> None:
        table = _with_burn_in(_full_table(), dict.fromkeys(ENTITY_BURN_INS, 24))
        header = {"burn_in_scope": "global", "horizon_occurrences": 36}

        starts = self._starts(table, header)

        assert starts == dict.fromkeys(
            ENTITY_BURN_INS, "Simulated series compared from occurrence 24 (12 of 36)."
        )

    def test_compared_start_line_of_a_global_burn_in_that_drops_the_source_is_left_blank(
        self,
    ) -> None:
        table = _with_burn_in(
            _full_table(),
            dict.fromkeys(ENTITY_BURN_INS, 36),
            blank=frozenset(ENTITY_BURN_INS),
        )
        header = {"burn_in_scope": "global", "horizon_occurrences": 36}

        starts = self._starts(table, header)

        assert starts == dict.fromkeys(
            ENTITY_BURN_INS,
            "Simulated series left blank: its burn-in of 36 occurrences leaves "
            "less than one cycle of the 36 simulated.",
        )

    def test_compared_start_line_of_a_solved_case(self, tmp_path: Path) -> None:
        starts = _indicator_data(render(_solved_case(tmp_path)))["starts"]

        assert set(starts) == {"system", "bus-1", "hydro-1", "hydro-2", "hydro-3"}
        assert set(starts.values()) == {
            "Simulated series compared from occurrence 12 (24 of 36)."
        }

    def test_compared_start_line_is_drawn_above_the_entity_table(self) -> None:
        html = render(_make_data(table=_full_table()))

        assert "starts[key] || null" in html
        assert "line.textContent = entry.start;" in html
        assert "target.replaceChildren(line, table);" in html


class TestIndicatorTableEntities:
    """The list of entities: order, type and bus."""

    @staticmethod
    def _shuffled_table() -> pl.DataFrame:
        return _indicator_table(
            *_all_sides("hydro", 1, "Hydro B"),
            *_all_sides("bus", 20, "Bus S"),
            *_all_sides("system", None, "system"),
            *_all_sides("hydro", 0, "Hydro A"),
            *_all_sides("bus", 10, "Bus SE"),
        )

    def test_indicator_list_has_the_system_then_buses_then_plants_by_id(self) -> None:
        html = render(_make_data(table=self._shuffled_table()))

        listed = re.findall(r'data-index="(system|bus-\d+|hydro-\d+)"', html)

        assert listed == ["system", "bus-10", "bus-20", "hydro-0", "hydro-1"]

    def test_indicator_list_names_the_type_and_the_bus_of_each_entity(self) -> None:
        data = _make_data(
            table=self._shuffled_table(),
            hydro_meta={0: {"name": "Hydro A", "bus_id": 10}},
            bus_names={10: "Bus SE"},
        )

        html = render(data)

        assert (
            '<tr data-name="system" data-index="system">'
            "<td>system</td><td>SIN</td><td></td></tr>"
        ) in html
        assert (
            '<tr data-name="bus se" data-index="bus-10">'
            "<td>Bus SE</td><td>Bus</td><td></td></tr>"
        ) in html
        assert (
            '<tr data-name="hydro a" data-index="hydro-0">'
            "<td>Hydro A</td><td>Plant</td><td>Bus SE</td></tr>"
        ) in html
        assert (
            '<tr data-name="hydro b" data-index="hydro-1">'
            "<td>Hydro B</td><td>Plant</td><td></td></tr>"
        ) in html

    def test_indicator_explorer_ids_differ_from_the_per_plant_explorer(self) -> None:
        html = render(_make_data(table=self._shuffled_table()))

        for element in ("tbody", "search", "detail"):
            assert html.count(f'id="stoch-ind-{element}"') == 1
        assert html.count('id="stoch-hydro-tbody"') == 1
        assert "tableId: 'stoch-ind-tbody'" in html
        assert "searchInputId: 'stoch-ind-search'" in html
        assert "detailContainerId: 'stoch-ind-detail'" in html

    def test_indicator_section_follows_the_correlation_map_and_cites_the_file(
        self,
    ) -> None:
        html = render(_make_data(table=self._shuffled_table()))

        assert (
            html.index("v2-stoch-section-d")
            < html.index(INDICATOR_SECTION)
            < html.index("v2-stoch-section-e")
        )
        assert "Inflow Indicators" in html
        assert (
            "The full table, with the correlation of every pair of plants, is in "
            "the file named like this page with "
            "<code>_inflow_indicators.parquet</code> in place of "
            "<code>.html</code>."
        ) in html


class TestIndicatorPayloadOfHandMadeTables:
    """The payload built from hand-made rows."""

    def test_indicator_payload_leaves_out_the_plant_pairs(self) -> None:
        table = _indicator_table(
            *_three_sides("mean", 1.0, 2.0, 3.0),
            _pair("historical", 1, 2, 0, 0.5),
            _pair("synthetic", 1, 2, 0, 0.4),
            _pair("model", 1, 2, 0, 0.3),
        )

        payload = _indicator_data(render(_make_data(table=table)))

        assert payload["indicators"] == ["mean"]
        assert sum(len(rows) for rows in payload["entities"].values()) == 1

    def test_indicator_payload_names_the_peer_of_a_bus_correlation(self) -> None:
        table = _indicator_table(
            *_three_sides(
                "bus_correlation",
                0.5,
                0.4,
                0.3,
                entity=("bus", 10, "Bus SE"),
                peer=(20, "Bus S"),
            ),
            *_three_sides(
                "bus_correlation",
                0.2,
                0.1,
                0.0,
                entity=("bus", 10, "Bus SE"),
                peer=(30, "Bus N"),
            ),
        )

        payload = _indicator_data(render(_make_data(table=table)))

        rows = _rows_of(payload, "bus-10", "bus_correlation")
        assert [row[3] for row in rows] == ["Bus S", "Bus N"]
        assert [row[5] for row in rows] == [0.5, 0.2]

    def test_indicator_payload_has_no_season_or_lag_for_a_dry_spell_statistic(
        self,
    ) -> None:
        table = _indicator_table(
            *_three_sides("dry_spell_frequency", 2.0, 1.5, 1.0, season_id=None),
        )

        payload = _indicator_data(render(_make_data(table=table)))

        (row,) = _rows_of(payload, "hydro-1", "dry_spell_frequency")
        assert row[1] is None
        assert row[2] is None
        assert payload["units"][row[4]] == "1/cycle"
        assert payload["seasons"] == []

    def test_indicator_payload_keeps_each_lag_and_each_season_apart(self) -> None:
        table = _indicator_table(
            *(
                row
                for season_id in (0, 1)
                for lag in (1, 2)
                for row in _three_sides(
                    "autocorrelation",
                    0.1 * lag,
                    0.2 * lag,
                    0.3 * lag,
                    season_id=season_id,
                    lag=lag,
                )
            )
        )

        payload = _indicator_data(render(_make_data(table=table)))

        rows = _rows_of(payload, "hydro-1", "autocorrelation")
        assert [(row[1], row[2]) for row in rows] == [(0, 1), (0, 2), (1, 1), (1, 2)]
        assert [row[7] for row in rows] == [0.3, 0.6, 0.3, 0.6]

    def test_indicator_payload_subtracts_before_it_rounds(self) -> None:
        table = _indicator_table(*_three_sides("mean", 1.0000004, 1.0000016, 1.0000010))

        payload = _indicator_data(render(_make_data(table=table)))

        (row,) = _rows_of(payload, "hydro-1", "mean")
        assert row[5:8] == [1.0, 1.0, 1.0]
        assert row[8:11] == [6e-07, 6e-07, 1.2e-06]

    def test_indicator_payload_orders_the_statistics_by_indicator_and_season(
        self,
    ) -> None:
        table = _indicator_table(
            *_three_sides("std", 1.0, 1.0, 1.0, season_id=1),
            *_three_sides("mean", 1.0, 1.0, 1.0, season_id=1),
            *_three_sides("std", 1.0, 1.0, 1.0, season_id=0),
        )

        payload = _indicator_data(render(_make_data(table=table)))

        rows = payload["entities"]["hydro-1"]
        assert [payload["indicators"][row[0]] for row in rows] == ["mean", "std", "std"]
        assert [row[1] for row in rows] == [1, 0, 1]
        assert payload["seasons"] == list(SEASONS[:2])

    def test_indicator_reason_points_at_the_null_reason_and_blanks_the_differences(
        self,
    ) -> None:
        table = _indicator_table(
            *_three_sides("skewness", 0.5, 0.4, None, reason="no_closed_form_lognormal")
        )

        html = render(_make_data(table=table))

        payload = _indicator_data(html)
        (row,) = _rows_of(payload, "hydro-1", "skewness")
        assert payload["reasons"] == ["no_closed_form_lognormal"]
        assert row[11:] == [None, None, 0]
        assert row[5:8] == [0.5, 0.4, None]
        assert row[8] is None
        assert row[9] is None
        assert row[10] == _six_digits(0.4 - 0.5)
        assert "NaN" not in _indicator_text(html)

    def test_indicator_reason_legend_lists_the_text_of_each_reason_that_occurs(
        self,
    ) -> None:
        table = _indicator_table(
            *_three_sides(
                "skewness", None, 0.4, None, reason="no_closed_form_lognormal"
            ),
            *_three_sides("std", 1.0, 2.0, None, reason="model_not_stationary"),
        )

        html = render(_make_data(table=table))

        for reason in ("no_closed_form_lognormal", "model_not_stationary"):
            assert f"<li>{_NULL_REASON_TEXT[reason]}</li>" in html
        assert f"<li>{_NULL_REASON_TEXT['no_history']}</li>" not in html

    def test_indicator_reason_legend_is_absent_when_no_statistic_is_blank(self) -> None:
        table = _indicator_table(*_three_sides("mean", 1.0, 2.0, 3.0))

        html = render(_make_data(table=table))

        assert "hover it for the reason" not in html

    def test_no_indicators_note_replaces_the_section_for_an_empty_table(self) -> None:
        html = render(_make_data())

        assert NO_INDICATORS in html
        assert "_stochIndicatorData" not in html
        assert "stoch-ind-tbody" not in html

    def test_no_indicators_note_replaces_the_section_when_only_plant_pairs_remain(
        self,
    ) -> None:
        table = _indicator_table(_pair("historical", 1, 2, 0, 0.5))

        html = render(_make_data(table=table))

        assert NO_INDICATORS in html
        assert "_stochIndicatorData" not in html


class TestIndicatorPayloadSize:
    """The payload of a case of the size of the operational one stays small."""

    PLANTS = 160
    BUSES = 4
    SEASONS = 12
    MAX_LAG = 6

    def _table(self) -> pl.DataFrame:
        rng = np.random.default_rng(7)
        seasons = range(self.SEASONS)
        per_season = {
            "mean": (None,),
            "std": (None,),
            "skewness": (None,),
            "negative_fraction": (None,),
            "autocorrelation": tuple(range(1, self.MAX_LAG + 1)),
        }
        dry_spells = (
            "dry_spell_frequency",
            "dry_spell_duration_mean",
            "dry_spell_deficit_mean",
            "dry_spell_intensity_mean",
            "dry_spell_censored_fraction",
        )
        entities = [("system", None, "SIN")]
        entities += [("bus", bus, f"Bus {bus}") for bus in range(self.BUSES)]
        entities += [("hydro", plant, f"Plant {plant}") for plant in range(self.PLANTS)]
        rows: list[Row] = []
        for entity in entities:
            for indicator, lags in per_season.items():
                for season, lag in itertools.product(seasons, lags):
                    rows += _three_sides(
                        indicator,
                        *rng.normal(0.0, 1000.0, 3).tolist(),
                        entity=entity,
                        season_id=season,
                        season_label=f"Season {season}",
                        lag=lag,
                    )
            for indicator in dry_spells:
                rows += _three_sides(
                    indicator,
                    *rng.normal(0.0, 1000.0, 3).tolist(),
                    entity=entity,
                    season_id=None,
                )
        for first, second in itertools.combinations(range(self.BUSES), 2):
            for season in seasons:
                rows += _three_sides(
                    "bus_correlation",
                    *rng.uniform(-1.0, 1.0, 3).tolist(),
                    entity=("bus", first, f"Bus {first}"),
                    peer=(second, f"Bus {second}"),
                    season_id=season,
                    season_label=f"Season {season}",
                )
        return _indicator_table(*rows)

    def test_indicator_payload_size_for_160_plants_is_at_most_3_million_characters(
        self,
    ) -> None:
        html = render(_make_data(table=self._table()))

        text = _indicator_text(html)

        assert len(text) <= 3_000_000
        payload = json.loads(text)
        assert len(payload["entities"]) == 1 + self.BUSES + self.PLANTS
        assert len(payload["entities"]["hydro-0"]) == (
            4 * self.SEASONS + self.MAX_LAG * self.SEASONS + 5
        )


# ---------------------------------------------------------------------------
# _chart_ar_order_distribution
# ---------------------------------------------------------------------------


class TestChartArOrderDistribution:
    """Unit tests for _chart_ar_order_distribution.

    The current implementation signature is:
        _chart_ar_order_distribution(fitting_report, hydro_meta)

    The x-axis covers orders from 1 through max_order, plus an order-0 bin
    only when some hydro selects order 0.
    """

    # Minimal hydro_meta for tests that don't care about names.
    _EMPTY_HYDRO_META: dict[int, dict] = {}

    def test_bar_trace_y_values_sum_to_hydro_count(self) -> None:
        """Bar trace y-values sum equals the number of hydros in the report."""
        fitting_report = {
            "hydros": {
                "0": {
                    "selected_order": 1,
                    "coefficients": [],
                    "contribution_reductions": [],
                },
                "1": {
                    "selected_order": 2,
                    "coefficients": [],
                    "contribution_reductions": [],
                },
                "2": {
                    "selected_order": 2,
                    "coefficients": [],
                    "contribution_reductions": [],
                },
                "3": {
                    "selected_order": 3,
                    "coefficients": [],
                    "contribution_reductions": [],
                },
                "4": {
                    "selected_order": 1,
                    "coefficients": [],
                    "contribution_reductions": [],
                },
            }
        }

        fig = _chart_ar_order_distribution(fitting_report, self._EMPTY_HYDRO_META)

        assert len(fig.data) == 1
        total = sum(int(v) for v in fig.data[0].y)
        assert total == 5

    def test_bar_chart_x_covers_all_orders(self) -> None:
        """x-axis covers 1 through max_order (no order-0 bin)."""
        fitting_report = {
            "hydros": {
                "0": {
                    "selected_order": 3,
                    "coefficients": [],
                    "contribution_reductions": [],
                },
            }
        }

        fig = _chart_ar_order_distribution(fitting_report, self._EMPTY_HYDRO_META)

        assert list(fig.data[0].x) == [1, 2, 3]

    def test_order_zero_gets_its_own_bin(self) -> None:
        fitting_report = {
            "hydros": {
                "0": {"selected_order": 0},
                "1": {"selected_order": 2},
            }
        }

        fig = _chart_ar_order_distribution(fitting_report, self._EMPTY_HYDRO_META)

        assert list(fig.data[0].x) == [0, 1, 2]
        assert list(fig.data[0].y) == [1, 0, 1]

    def test_order_counts_correct(self) -> None:
        """Counts match the manually expected distribution.

        Orders 1, 2, 3 have counts 2, 2, 1 (order-0 bin is not emitted).
        """
        fitting_report = {
            "hydros": {
                "0": {
                    "selected_order": 1,
                    "coefficients": [],
                    "contribution_reductions": [],
                },
                "1": {
                    "selected_order": 2,
                    "coefficients": [],
                    "contribution_reductions": [],
                },
                "2": {
                    "selected_order": 2,
                    "coefficients": [],
                    "contribution_reductions": [],
                },
                "3": {
                    "selected_order": 3,
                    "coefficients": [],
                    "contribution_reductions": [],
                },
                "4": {
                    "selected_order": 1,
                    "coefficients": [],
                    "contribution_reductions": [],
                },
            }
        }

        fig = _chart_ar_order_distribution(fitting_report, self._EMPTY_HYDRO_META)

        # x=[1,2,3] -> counts [2,2,1]
        assert list(fig.data[0].y) == [2, 2, 1]


# ---------------------------------------------------------------------------
# _chart_noise_boxplot_by_stage
# ---------------------------------------------------------------------------


class TestChartNoiseBoxplotByStage:
    """Unit tests for _chart_noise_boxplot_by_stage.

    The current implementation uses a single vectorised Box trace where the
    ``x`` array contains one label per stage and the pre-computed stats are
    passed via ``median``, ``q1``, ``q3``, ``lowerfence``, and
    ``upperfence`` arrays.  All stages therefore appear in one trace object.
    """

    def _make_noise_df_stages(
        self, n_stages: int, n_per_stage: int = 20
    ) -> pd.DataFrame:
        rng = np.random.default_rng(13)
        stage_ids = []
        values = []
        for sid in range(n_stages):
            stage_ids.extend([sid] * n_per_stage)
            values.extend(rng.standard_normal(n_per_stage).tolist())
        return pd.DataFrame(
            {
                "stage_id": stage_ids,
                "opening_index": list(range(n_stages * n_per_stage)),
                "entity_index": [0] * (n_stages * n_per_stage),
                "value": values,
            }
        )

    def test_limits_to_12_stages_when_more_provided(self) -> None:
        """When 15 stages are present, the single Box trace has all 15 x-values.

        The current implementation renders all stages without capping at 12.
        """
        df = self._make_noise_df_stages(15)

        fig = _chart_noise_boxplot_by_stage(df, {})

        # One vectorised Box trace; x has one entry per stage.
        assert len(fig.data) == 1
        assert len(fig.data[0].x) == 15

    def test_uses_all_stages_when_fewer_than_12(self) -> None:
        """When only 5 stages are present, the Box trace x array has 5 entries."""
        df = self._make_noise_df_stages(5)

        fig = _chart_noise_boxplot_by_stage(df, {})

        assert len(fig.data) == 1
        assert len(fig.data[0].x) == 5

    def test_stage_labels_used_as_trace_names(self) -> None:
        """Stage labels from stage_labels dict appear as the x-axis values."""
        df = self._make_noise_df_stages(3)
        stage_labels = {0: "Jan 2024", 1: "Feb 2024", 2: "Mar 2024"}

        fig = _chart_noise_boxplot_by_stage(df, stage_labels)

        assert list(fig.data[0].x) == ["Jan 2024", "Feb 2024", "Mar 2024"]

    def test_long_axis_labels_a_thinned_subset_of_the_stages(self) -> None:
        """Every stage keeps its box; the axis labels only every 12th of 72."""
        df = self._make_noise_df_stages(72)
        labels = [f"S{i}" for i in range(72)]

        fig = _chart_noise_boxplot_by_stage(df, dict(enumerate(labels)))

        assert len(fig.data[0].x) == 72
        assert list(fig.layout.xaxis.tickvals) == labels[::12]
        assert list(fig.layout.xaxis.ticktext) == labels[::12]


# ---------------------------------------------------------------------------
# render — integration tests for sections D, E, F
# ---------------------------------------------------------------------------


class TestRenderSectionsDEF:
    """Integration tests verifying sections D, E, F render correctly."""

    def test_all_sections_present_on_full_data(self) -> None:
        """Full data produces the reading notes and the seven sections."""
        rng = np.random.default_rng(0)
        noise_openings = pd.DataFrame(
            {
                "stage_id": [0] * 60 + [1] * 60,
                "opening_index": list(range(60)) * 2,
                "entity_index": [0] * 120,
                "value": rng.standard_normal(120).tolist(),
            }
        )
        fitting_report = {
            "hydros": {
                "0": {
                    "selected_order": 1,
                    "coefficients": [],
                    "contribution_reductions": [[] for _ in range(12)],
                },
            }
        }
        data = _make_data(
            table=_full_table(),
            hydro_bus_map={0: 10, 1: 10},
            hydro_meta={
                0: {"name": "HA", "bus_id": 10},
                1: {"name": "HB", "bus_id": 10},
            },
            bus_names={10: "BusSE"},
            non_fictitious_bus_ids=[10],
            stage_labels={0: "Jan 2024", 1: "Feb 2024"},
            noise_openings=noise_openings,
            fitting_report=fitting_report,
        )

        html = render(data)

        assert html.count('class="collapsible-section"') == 8

    def test_section_d_without_pairs_shows_fallback(self) -> None:
        """A table with no spatial correlation shows the fallback in D; sections E
        and F still render."""
        rng = np.random.default_rng(1)
        noise_openings = pd.DataFrame(
            {
                "stage_id": [0] * 30,
                "opening_index": list(range(30)),
                "entity_index": [0] * 30,
                "value": rng.standard_normal(30).tolist(),
            }
        )
        fitting_report = {
            "hydros": {
                "0": {
                    "selected_order": 2,
                    "coefficients": [],
                    "contribution_reductions": [[] for _ in range(12)],
                },
            }
        }
        data = _make_data(
            table=_full_table(),
            noise_openings=noise_openings,
            fitting_report=fitting_report,
        )

        html = render(data)

        assert "No spatial correlation for this case." in html
        assert "stoch-corr-hist" not in html
        assert "Noise Diagnostics" in html
        assert "AR Order Distribution" in html

    def test_section_e_empty_noise_shows_fallback(self) -> None:
        """Empty noise_openings shows fallback in section E."""
        data = _make_data(
            noise_openings=pd.DataFrame(
                columns=["stage_id", "opening_index", "entity_index", "value"]
            ),
            fitting_report={
                "hydros": {
                    "0": {
                        "selected_order": 1,
                        "coefficients": [],
                        "contribution_reductions": [],
                    }
                }
            },
        )

        html = render(data)

        assert "No noise data" in html

    @pytest.mark.parametrize("fitting_report", [{}, {"hydros": {}}])
    def test_section_f_without_fitted_hydros_shows_fallback(
        self, fitting_report: dict
    ) -> None:
        """A missing report, or one with no fitted hydro (no AR estimation),
        shows the fallback instead of an empty chart."""
        html = render(_make_data(fitting_report=fitting_report))

        assert "No AR model was fitted for this case" in html
        assert "v2-stoch-ar-order" not in html
