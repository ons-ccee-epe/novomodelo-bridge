"""Unit tests for novomodelo_bridge.dashboard.tabs.plants.

Covers module constants, can_render, the hydro and thermal percentiles,
_build_hydro_json, build_hydro_explorer,
_build_thermal_json, build_thermal_explorer, and render() sub-tab structure.
Uses real polars/pandas objects; never calls render() with Plotly generation.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import MagicMock

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from novomodelo_bridge.dashboard.tabs import plants
from novomodelo_bridge.dashboard.tabs.plants import (
    _FLOW_VARS,
    _STAGE_VARS,
    TAB_ID,
    TAB_LABEL,
    TAB_ORDER,
    _batched_hydro_values,
    _batched_thermal_values,
    _build_hydro_json,
    _build_thermal_json,
    _hydro_scenario_values,
    _percentiles_across_scenarios,
    _thermal_scenario_values,
    build_hydro_explorer,
    build_thermal_explorer,
    can_render,
    render,
)
from novomodelo_bridge.novomodelo.hydro_derived import with_pumped_flows
from novomodelo_bridge.novomodelo.plant_bounds import (
    HYDRO_BOUND_COLUMNS,
    THERMAL_BOUND_COLUMNS,
    PlantBounds,
)
from novomodelo_bridge.novomodelo.row_layout import ANY_BLOCK
from novomodelo_bridge.novomodelo.scenario_weights import UNIFORM, ScenarioWeights
from tests.novomodelo_output_builders import to_stage_row_layout

if TYPE_CHECKING:
    from collections.abc import Callable

    from novomodelo_bridge.dashboard.data import DashboardData
    from tests.dashboard.conftest import BatchedScans


def _hydro_percentiles(
    hydros_lf: pl.LazyFrame, bh_df: pl.DataFrame, *, weights: ScenarioWeights
) -> pl.DataFrame:
    return _percentiles_across_scenarios(
        _hydro_scenario_values(hydros_lf, bh_df), "hydro_id", weights
    )


def _thermal_percentiles(
    thermals_lf: pl.LazyFrame, bh_df: pl.DataFrame, *, weights: ScenarioWeights
) -> pl.DataFrame:
    return _percentiles_across_scenarios(
        _thermal_scenario_values(thermals_lf, bh_df), "thermal_id", weights
    )


# ---------------------------------------------------------------------------
# Data factories
# ---------------------------------------------------------------------------


def _make_hydros_lf(
    n_scenarios: int = 2,
    n_stages: int = 2,
    n_blocks: int = 1,
    hydro_ids: list[int] | None = None,
) -> pl.LazyFrame:
    """Return a minimal hydros LazyFrame with all expected columns."""
    if hydro_ids is None:
        hydro_ids = [0, 1]
    rows: list[dict] = []
    for scenario_id in range(n_scenarios):
        for stage_id in range(n_stages):
            for block_id in range(n_blocks):
                for hydro_id in hydro_ids:
                    rows.append(
                        {
                            "scenario_id": scenario_id,
                            "stage_id": stage_id,
                            "block_id": block_id,
                            "hydro_id": hydro_id,
                            "storage_initial_hm3": 100.0 + hydro_id,
                            "storage_final_hm3": 90.0 + hydro_id,
                            "incremental_inflow_m3s": 50.0 + hydro_id,
                            "evaporation_m3s": 1.0,
                            "turbined_m3s": 30.0 + hydro_id,
                            "spillage_m3s": 5.0,
                            "generation_mw": 200.0 + hydro_id * 10,
                            "water_value_per_hm3": 150.0,
                        }
                    )
    return pl.DataFrame(rows).lazy()


def _make_bh_df(
    n_stages: int = 2,
    n_blocks: int = 1,
    hours_per_block: float = 720.0,
) -> pl.DataFrame:
    """Return a block-hours DataFrame matching _make_hydros_lf structure."""
    rows: list[dict] = []
    for stage_id in range(n_stages):
        for block_id in range(n_blocks):
            rows.append(
                {
                    "stage_id": stage_id,
                    "block_id": block_id,
                    "_bh": hours_per_block,
                }
            )
    return pl.DataFrame(rows)


def _make_hydro_meta(hydro_ids: list[int] | None = None) -> dict[int, dict]:
    """Return a minimal hydro_meta dict."""
    if hydro_ids is None:
        hydro_ids = [0, 1]
    names = {0: "Agua Vermelha", 1: "Barra Grande"}
    return {
        hid: {
            "bus_id": hid,
            "name": names.get(hid, f"Hydro {hid}"),
            "vol_max": 1000.0 + hid * 100,
            "vol_min": 10.0,
            "max_gen_mw": 300.0 + hid * 50,
            "max_gen_physical": 280.0,
            "max_turbined": 40.0,
            "productivity": 0.9,
            "downstream_id": None,
        }
        for hid in hydro_ids
    }


def _bounds(
    columns: Mapping[str, tuple[str, str]],
    plants: Mapping[int, Sequence[Mapping[str, float | None]]] | None = None,
) -> pl.DataFrame:
    """A bounds frame in the ``PlantBounds`` schema.

    ``plants`` maps a plant id to its bound values by stage (the list index); a
    bound column a stage leaves out is null, an unbounded side.
    """
    names = [name for pair in columns.values() for name in pair]
    rows = [
        {"entity_id": plant, "stage_id": stage, **{n: values.get(n) for n in names}}
        for plant, stages in (plants or {}).items()
        for stage, values in enumerate(stages)
    ]
    schema = {
        "entity_id": pl.Int64,
        "stage_id": pl.Int64,
        **dict.fromkeys(names, pl.Float64),
    }
    return pl.DataFrame(rows, schema=schema)


_NO_PLANT_BOUNDS = PlantBounds(
    hydro=_bounds(HYDRO_BOUND_COLUMNS), thermal=_bounds(THERMAL_BOUND_COLUMNS)
)

_PLANT_BOUNDS: dict[str, float] = {
    "min_storage_hm3": 10.0,
    "max_storage_hm3": 950.0,
    "min_turbined_m3s": 0.0,
    "max_turbined_m3s": 45.0,
    "min_spillage_m3s": 0.0,
    "max_spillage_m3s": 500.0,
    "min_outflow_m3s": 5.0,
    "max_outflow_m3s": 545.0,
    "min_generation_mw": 0.0,
    "max_generation_mw": 300.0,
}


# ---------------------------------------------------------------------------
# 1. Module constants
# ---------------------------------------------------------------------------


def test_module_constants() -> None:
    assert TAB_ID == "tab-plants"
    assert TAB_LABEL == "Plant Explorer"
    assert TAB_ORDER == 50


# ---------------------------------------------------------------------------
# 2. can_render
# ---------------------------------------------------------------------------


def test_can_render_true_when_simulation_available() -> None:
    data = MagicMock()
    data.simulation_available = True
    assert can_render(data) is True


def test_can_render_false_when_simulation_missing() -> None:
    data = MagicMock()
    data.simulation_available = False
    assert can_render(data) is False


# ---------------------------------------------------------------------------
# 3. hydro percentiles
# ---------------------------------------------------------------------------


def test_hydro_percentiles_returns_correct_columns() -> None:
    hydros_lf = _make_hydros_lf(n_scenarios=2, n_stages=2, n_blocks=1, hydro_ids=[0, 1])
    bh_df = _make_bh_df(n_stages=2, n_blocks=1)

    result = _hydro_percentiles(hydros_lf, bh_df, weights=UNIFORM)

    assert isinstance(result, pl.DataFrame)
    # Should have hydro_id and stage_id columns
    assert "hydro_id" in result.columns
    assert "stage_id" in result.columns
    # Verify flow variable percentile columns are present
    for var in ["generation_mw", "turbined_m3s", "spillage_m3s", "evaporation_m3s"]:
        for sfx in ["p10", "p50", "p90"]:
            assert f"{var}_{sfx}" in result.columns, f"Missing column: {var}_{sfx}"
    # Verify stage-level variable percentile columns are present
    for var in ["storage_final_hm3", "incremental_inflow_m3s", "water_value_per_hm3"]:
        for sfx in ["p10", "p50", "p90"]:
            assert f"{var}_{sfx}" in result.columns, f"Missing column: {var}_{sfx}"


def test_hydro_percentiles_correct_row_count() -> None:
    """2 hydros x 2 stages = 4 rows."""
    hydros_lf = _make_hydros_lf(n_scenarios=3, n_stages=2, n_blocks=1, hydro_ids=[0, 1])
    bh_df = _make_bh_df(n_stages=2, n_blocks=1)

    result = _hydro_percentiles(hydros_lf, bh_df, weights=UNIFORM)

    assert len(result) == 4  # 2 hydros x 2 stages


def test_hydro_percentiles_p50_between_p10_p90() -> None:
    """P50 must be between P10 and P90 for each row and variable."""
    hydros_lf = _make_hydros_lf(n_scenarios=5, n_stages=2, n_blocks=1, hydro_ids=[0])
    bh_df = _make_bh_df(n_stages=2, n_blocks=1)

    result = _hydro_percentiles(hydros_lf, bh_df, weights=UNIFORM)

    for var in ["generation_mw", "storage_final_hm3"]:
        p10_col = f"{var}_p10"
        p50_col = f"{var}_p50"
        p90_col = f"{var}_p90"
        if p10_col in result.columns:
            for row in result.iter_rows(named=True):
                p10 = row[p10_col] or 0.0
                p50 = row[p50_col] or 0.0
                p90 = row[p90_col] or 0.0
                assert p10 <= p50 <= p90, (
                    f"{var}: p10={p10} <= p50={p50} <= p90={p90} failed"
                )


# ---------------------------------------------------------------------------
# 4. _build_hydro_json
# ---------------------------------------------------------------------------


def _hydro_entry(bounds: pl.DataFrame, n_stages: int = 3) -> dict[str, Any]:
    """Plant 0's entry of the hydro JSON built over *bounds*."""
    hydros_lf = _make_hydros_lf(n_scenarios=2, n_stages=n_stages, hydro_ids=[0])
    percentiles = _hydro_percentiles(
        hydros_lf, _make_bh_df(n_stages=n_stages), weights=UNIFORM
    )
    hydro_data, _ = _build_hydro_json(
        hydro_meta=_make_hydro_meta([0]),
        percentiles=percentiles,
        stages=sorted(percentiles["stage_id"].unique().to_list()),
        stage_dates={},
        bus_names={0: "Bus-A"},
        bounds=bounds,
    )
    return hydro_data["0"]


_BOUND_KEYS: dict[str, str] = {
    "storage_final_hm3": "stor",
    "turbined_m3s": "turb",
    "outflow_m3s": "outflow",
    "generation_mw": "gen",
    "spillage_m3s": "spill",
    "diverted_outflow_m3s": "dout",
    "diverted_inflow_m3s": "din",
    "pumped_out_m3s": "pout",
    "pumped_in_m3s": "pin",
}


def test_a_hydro_chart_draws_each_bound_the_plant_bounds_give() -> None:
    values: dict[str, float] = {}
    for rank, (low, high) in enumerate(HYDRO_BOUND_COLUMNS.values(), start=1):
        values[low] = rank * 10.0 + 0.12345
        values[high] = rank * 100.0 + 5.55555
    entry = _hydro_entry(_bounds(HYDRO_BOUND_COLUMNS, {0: [values] * 3}))

    assert set(_BOUND_KEYS) == set(HYDRO_BOUND_COLUMNS)
    for column, (low, high) in HYDRO_BOUND_COLUMNS.items():
        assert entry[f"{_BOUND_KEYS[column]}_min"] == [round(values[low], 4)] * 3
        assert entry[f"{_BOUND_KEYS[column]}_max"] == [round(values[high], 4)] * 3


def test_a_bound_of_zero_is_drawn() -> None:
    entry = _hydro_entry(
        _bounds(HYDRO_BOUND_COLUMNS, {0: [{"min_spillage_m3s": 0.0}] * 3})
    )

    assert entry["spill_min"] == [0.0, 0.0, 0.0]


def test_an_unbounded_side_has_no_bound_array() -> None:
    entry = _hydro_entry(
        _bounds(
            HYDRO_BOUND_COLUMNS,
            {0: [{"min_spillage_m3s": 2.0, "max_spillage_m3s": None}] * 3},
        )
    )

    assert entry["spill_min"] == [2.0, 2.0, 2.0]
    assert "spill_max" not in entry


def test_an_unbounded_stage_is_a_gap_in_the_bound_line() -> None:
    stages = [
        {"max_turbined_m3s": 45.0},
        {"max_turbined_m3s": None},
        {"max_turbined_m3s": 45.0},
    ]

    entry = _hydro_entry(_bounds(HYDRO_BOUND_COLUMNS, {0: stages}))
    assert entry["turb_max"] == [45.0, None, 45.0]

    without_last_row = _hydro_entry(_bounds(HYDRO_BOUND_COLUMNS, {0: stages[:2]}))
    assert without_last_row["turb_max"] == [45.0, None, None]


def test_build_hydro_json_with_bounds_has_stor_keys() -> None:
    """Plant 0 has bound rows and plant 1 none, so only plant 0 has bound arrays."""
    hydro_meta = _make_hydro_meta([0, 1])
    hydros_lf = _make_hydros_lf(n_scenarios=2, n_stages=2, hydro_ids=[0, 1])
    bh_df = _make_bh_df(n_stages=2)
    percentiles = _hydro_percentiles(hydros_lf, bh_df, weights=UNIFORM)
    stages = sorted(percentiles["stage_id"].unique().to_list())

    hydro_data, xlabels = _build_hydro_json(
        hydro_meta=hydro_meta,
        percentiles=percentiles,
        stages=stages,
        stage_dates={0: "2024-01-01", 1: "2024-02-01"},
        bus_names={0: "Bus-A", 1: "Bus-B"},
        bounds=_bounds(HYDRO_BOUND_COLUMNS, {0: [_PLANT_BOUNDS] * 2}),
    )

    entry_0 = hydro_data["0"]
    assert entry_0["stor_min"] == [10.0, 10.0]
    assert entry_0["stor_max"] == [950.0, 950.0]

    entry_1 = hydro_data["1"]
    assert "stor_min" not in entry_1
    assert "stor_max" not in entry_1


def test_build_hydro_json_with_generation_bounds_has_gen_keys() -> None:
    """Plant 0's generation bounds reach gen_min / gen_max at every stage."""
    entry = _hydro_entry(
        _bounds(HYDRO_BOUND_COLUMNS, {0: [_PLANT_BOUNDS] * 2}), n_stages=2
    )

    assert entry["gen_min"] == [0.0, 0.0]
    assert entry["gen_max"] == [300.0, 300.0]


def test_build_hydro_json_sorted_alphabetically() -> None:
    """Options dict keys are sorted by plant name."""
    hydro_meta = _make_hydro_meta([0, 1])
    # Plant 0 = "Agua Vermelha", Plant 1 = "Barra Grande"
    hydros_lf = _make_hydros_lf(n_scenarios=2, n_stages=2, hydro_ids=[0, 1])
    bh_df = _make_bh_df(n_stages=2)
    percentiles = _hydro_percentiles(hydros_lf, bh_df, weights=UNIFORM)
    stages = sorted(percentiles["stage_id"].unique().to_list())

    hydro_data, _ = _build_hydro_json(
        hydro_meta=hydro_meta,
        percentiles=percentiles,
        stages=stages,
        stage_dates={},
        bus_names={},
        bounds=_NO_PLANT_BOUNDS.hydro,
    )

    assert hydro_data["0"]["name"] == "Agua Vermelha"
    assert hydro_data["1"]["name"] == "Barra Grande"


def test_build_hydro_json_outflow_is_turbined_plus_spillage() -> None:
    """Derived outflow_p50 should equal turb_p50 + spill_p50 at each stage."""
    hydro_meta = _make_hydro_meta([0])
    hydros_lf = _make_hydros_lf(n_scenarios=2, n_stages=3, hydro_ids=[0])
    bh_df = _make_bh_df(n_stages=3)
    percentiles = _hydro_percentiles(hydros_lf, bh_df, weights=UNIFORM)
    stages = sorted(percentiles["stage_id"].unique().to_list())

    hydro_data, _ = _build_hydro_json(
        hydro_meta=hydro_meta,
        percentiles=percentiles,
        stages=stages,
        stage_dates={},
        bus_names={0: "Bus-A"},
        bounds=_NO_PLANT_BOUNDS.hydro,
    )

    entry = hydro_data["0"]
    for t, sp, of in zip(entry["turb_p50"], entry["spill_p50"], entry["outflow_p50"]):
        assert abs(of - (t + sp)) < 1e-6, f"outflow {of} != turb {t} + spill {sp}"


# ---------------------------------------------------------------------------
# 5. build_hydro_explorer — empty hydro_meta
# ---------------------------------------------------------------------------


def test_build_hydro_explorer_empty_meta_returns_no_data_paragraph() -> None:
    result = build_hydro_explorer(
        weights=UNIFORM,
        hydro_values=_hydro_scenario_values(
            pl.LazyFrame(), pl.DataFrame({"stage_id": [], "block_id": [], "_bh": []})
        ),
        hydro_meta={},
        bus_names={},
        stage_dates={},
        bounds=_NO_PLANT_BOUNDS.hydro,
    )
    assert result == "<p>No hydro plant data available.</p>"


# ---------------------------------------------------------------------------
# 6. build_hydro_explorer — normal path
# ---------------------------------------------------------------------------


def test_build_hydro_explorer_normal_contains_expected_ids() -> None:
    """HTML output must contain key IDs and init calls for JS interactivity."""
    hydros_lf = _make_hydros_lf(n_scenarios=2, n_stages=3, n_blocks=1, hydro_ids=[0, 1])
    bh_df = _make_bh_df(n_stages=3, n_blocks=1)
    hydro_meta = _make_hydro_meta([0, 1])

    html = build_hydro_explorer(
        weights=UNIFORM,
        hydro_values=_hydro_scenario_values(hydros_lf, bh_df),
        hydro_meta=hydro_meta,
        bus_names={0: "Bus-A", 1: "Bus-B"},
        stage_dates={0: "2024-01-01", 1: "2024-02-01", 2: "2024-03-01"},
        bounds=_bounds(HYDRO_BOUND_COLUMNS, {0: [_PLANT_BOUNDS] * 3}),
    )

    # Table structure
    assert 'id="hp-tbody"' in html
    assert 'id="hp-search"' in html

    # Chart div IDs — water balance
    assert 'id="hp-stor"' in html
    assert 'id="hp-inflow"' in html
    assert 'id="hp-spill"' in html
    assert 'id="hp-evap"' in html

    # Chart div IDs — generation
    assert 'id="hp-gen"' in html
    assert 'id="hp-turb"' in html
    assert 'id="hp-outflow"' in html
    assert 'id="hp-wv"' in html

    # JS init calls
    assert "initPlantExplorer" in html
    assert "initComparisonMode" in html
    assert "syncHover" in html


_HYDRO_CHARTS_BY_SECTION = [
    ("Water Balance", ["hp-stor", "hp-inflow", "hp-spill", "hp-evap"]),
    ("Generation", ["hp-gen", "hp-turb", "hp-outflow", "hp-wv"]),
    ("Energy", ["hp-earm", "hp-ena", "hp-rhoeq"]),
    ("Operational Slacks", ["hp-wpos", "hp-wneg", "hp-innn"]),
]


def _normal_hydro_explorer_html(
    hydros_lf: pl.LazyFrame | None = None, bounds: pl.DataFrame | None = None
) -> str:
    if hydros_lf is None:
        hydros_lf = _make_hydros_lf(
            n_scenarios=2, n_stages=3, n_blocks=1, hydro_ids=[0, 1]
        )
    return build_hydro_explorer(
        weights=UNIFORM,
        hydro_values=_hydro_scenario_values(
            hydros_lf, _make_bh_df(n_stages=3, n_blocks=1)
        ),
        hydro_meta=_make_hydro_meta([0, 1]),
        bus_names={0: "Bus-A", 1: "Bus-B"},
        stage_dates={0: "2024-01-01", 1: "2024-02-01", 2: "2024-03-01"},
        bounds=_bounds(HYDRO_BOUND_COLUMNS, {0: [_PLANT_BOUNDS] * 3})
        if bounds is None
        else bounds,
    )


def _charts_by_section(html: str) -> list[tuple[str, list[str]]]:
    placed: list[tuple[str, list[str]]] = []
    for title, chart_id in re.findall(
        r'data-collapsible="true">([^<]+)<'
        r'|<div id="(hp-\w+)" style="width:100%;height:350px;">',
        html,
    ):
        if title:
            placed.append((title, []))
        else:
            placed[-1][1].append(chart_id)
    return placed


def test_hydro_explorer_places_its_charts_by_section() -> None:
    """Each section title precedes its charts, which keep the table's order."""
    html = _normal_hydro_explorer_html()

    assert _charts_by_section(html) == _HYDRO_CHARTS_BY_SECTION


def test_hydro_explorer_script_names_every_chart() -> None:
    """Every chart placeholder id is named inside the explorer's script."""
    html = _normal_hydro_explorer_html()

    script = html[html.rfind("<script>") :]
    for _, chart_ids in _HYDRO_CHARTS_BY_SECTION:
        for chart_id in chart_ids:
            assert chart_id in script


def test_hydro_explorer_binds_hover_after_every_render() -> None:
    """A chart purged and plotted again has lost its handlers, so each render binds anew."""
    html = _normal_hydro_explorer_html()

    script = html[html.rfind("<script>") :]
    detail = script[
        script.index("function renderHydroDetail") : script.index("var _HP_PALETTE")
    ]
    comparison = script[
        script.index("function renderHydroComparison") : script.index(
            "var _HP_CHART_IDS"
        )
    ]
    assert "syncHover(_HP_CHART_IDS)" in detail
    assert "syncHover(_HP_CHART_IDS)" in comparison
    assert script.count("syncHover(_HP_CHART_IDS)") == 2


_FLOW_COLUMNS: dict[str, float] = {
    "total_inflow_m3s": 60.0,
    "withdrawal_m3s": 2.0,
    "diverted_outflow_m3s": 3.0,
    "diverted_inflow_m3s": 4.0,
    "pumped_out_m3s": 5.0,
    "pumped_in_m3s": 6.0,
}


def _flow_explorer_html(**columns: float | pl.Expr) -> str:
    """The normal hydro explorer over rows that also carry *columns*."""
    hydros_lf = _make_hydros_lf(
        n_scenarios=2, n_stages=3, n_blocks=1, hydro_ids=[0, 1]
    ).with_columns(**columns)
    return _normal_hydro_explorer_html(hydros_lf)


def _embedded(html: str, name: str) -> Any:
    marker = f"var {name} = "
    return json.JSONDecoder().raw_decode(html, html.index(marker) + len(marker))[0]


def test_hydro_explorer_plots_the_new_flow_series() -> None:
    html = _flow_explorer_html(**_FLOW_COLUMNS)

    assert _charts_by_section(html) == [
        ("Water Balance", ["hp-stor", "hp-inflow", "hp-qafl", "hp-spill", "hp-evap"]),
        ("Generation", ["hp-gen", "hp-turb", "hp-outflow", "hp-wv"]),
        (
            "Withdrawal, Diversion and Pumping",
            ["hp-wret", "hp-dout", "hp-din", "hp-pout", "hp-pin"],
        ),
        ("Energy", ["hp-earm", "hp-ena", "hp-rhoeq"]),
        ("Operational Slacks", ["hp-wpos", "hp-wneg", "hp-innn"]),
    ]
    plant = _embedded(html, "HP")["0"]
    for prefix, value in {
        "qafl": 60.0,
        "wret": 2.0,
        "dout": 3.0,
        "din": 4.0,
        "pout": 5.0,
        "pin": 6.0,
    }.items():
        for percentile in ("p10", "p50", "p90"):
            assert plant[f"{prefix}_{percentile}"] == [value] * 3


def test_a_case_without_a_new_flow_column_shows_no_chart_for_it() -> None:
    no_pumping = {
        name: value
        for name, value in _FLOW_COLUMNS.items()
        if not name.startswith("pumped_")
    }
    html = _flow_explorer_html(**no_pumping)

    assert "hp-pout" not in html
    assert "hp-pin" not in html
    assert '"pout_p50"' not in html
    assert "Withdrawal, Diversion and Pumping" in html

    html = _flow_explorer_html(total_inflow_m3s=60.0)

    assert "hp-qafl" in html
    assert "Withdrawal, Diversion and Pumping" not in html
    for chart_id in ("hp-wret", "hp-dout", "hp-din", "hp-pout", "hp-pin"):
        assert chart_id not in html


def test_a_plant_whose_total_inflow_is_null_has_no_total_inflow_series() -> None:
    html = _flow_explorer_html(
        **{
            **_FLOW_COLUMNS,
            "total_inflow_m3s": pl.when(pl.col("hydro_id") == 1)
            .then(None)
            .otherwise(60.0),
        }
    )

    plants = _embedded(html, "HP")
    assert "qafl_p50" in plants["0"]
    assert not [key for key in plants["1"] if key.startswith("qafl_")]
    assert plants["1"]["wret_p50"] == [2.0, 2.0, 2.0]


def test_a_null_stage_of_a_flow_series_is_a_gap_not_a_zero() -> None:
    html = _flow_explorer_html(
        **{
            **_FLOW_COLUMNS,
            "total_inflow_m3s": pl.when(
                (pl.col("hydro_id") == 1) & (pl.col("stage_id") == 1)
            )
            .then(None)
            .otherwise(60.0),
        }
    )

    plants = _embedded(html, "HP")
    assert plants["1"]["qafl_p50"] == [60.0, None, 60.0]
    assert plants["0"]["qafl_p50"] == [60.0, 60.0, 60.0]


def test_no_note_follows_the_total_inflow_chart() -> None:
    html = _flow_explorer_html(**_FLOW_COLUMNS)

    assert '<div id="hp-qafl" style="width:100%;height:350px;"></div></div>' in html
    assert "Total inflow is derived" not in html


def test_the_incremental_inflow_chart_is_named_for_what_it_plots() -> None:
    html = _flow_explorer_html(**_FLOW_COLUMNS)

    charts = {chart["div_id"]: chart for chart in _embedded(html, "HP_CHARTS")}
    assert (charts["hp-inflow"]["title"], charts["hp-inflow"]["unit"]) == (
        "Incremental Inflow",
        "m³/s",
    )
    assert (charts["hp-qafl"]["title"], charts["hp-qafl"]["unit"]) == (
        "Total Inflow",
        "m³/s",
    )
    assert "Incremental Inflow" in html


def test_the_incremental_inflow_chart_plots_the_incremental_column() -> None:
    plants = _embedded(_flow_explorer_html(**_FLOW_COLUMNS), "HP")

    assert plants["0"]["inflow_p50"] == [50.0] * 3
    assert plants["1"]["inflow_p50"] == [51.0] * 3


def test_hydro_explorer_clears_a_skipped_optional_chart() -> None:
    html = _flow_explorer_html(**_FLOW_COLUMNS)

    detail = html[html.index("function renderHydroDetail") :]
    detail = detail[: detail.index("function renderHydroComparison")]
    comparison = html[html.index("function renderHydroComparison") :]
    comparison = comparison[: comparison.index("var _HP_CHART_IDS")]
    assert "Plotly.purge(c.div_id)" in detail
    assert "Plotly.purge(c.div_id)" in comparison


_VIOLATION_COLUMNS: dict[str, float] = {
    "evaporation_violation_pos_m3s": 1.0,
    "evaporation_violation_neg_m3s": 2.0,
    "turbined_slack_m3s": 3.0,
    "outflow_slack_below_m3s": 4.0,
}


def test_hydro_explorer_plots_the_violation_series() -> None:
    html = _flow_explorer_html(**_VIOLATION_COLUMNS)

    assert _charts_by_section(html)[-1] == (
        "Operational Slacks",
        ["hp-wpos", "hp-wneg", "hp-innn", "hp-epos", "hp-eneg", "hp-tmin", "hp-omin"],
    )
    charts = {chart["div_id"]: chart for chart in _embedded(html, "HP_CHARTS")}
    for chart_id, title in {
        "hp-epos": "Evaporation Slack Pos",
        "hp-eneg": "Evaporation Slack Neg",
        "hp-tmin": "Turbined Minimum Slack",
        "hp-omin": "Outflow Minimum Slack",
    }.items():
        assert (charts[chart_id]["title"], charts[chart_id]["unit"]) == (title, "m³/s")
        assert charts[chart_id]["optional"]
    plant = _embedded(html, "HP")["0"]
    for prefix, value in {"epos": 1.0, "eneg": 2.0, "tmin": 3.0, "omin": 4.0}.items():
        for percentile in ("p10", "p50", "p90"):
            assert plant[f"{prefix}_{percentile}"] == [value] * 3


def test_a_case_without_a_violation_column_shows_no_chart_for_it() -> None:
    no_outflow_slack = {
        name: value
        for name, value in _VIOLATION_COLUMNS.items()
        if name != "outflow_slack_below_m3s"
    }
    html = _flow_explorer_html(**no_outflow_slack)

    assert "hp-omin" not in html
    assert '"omin_p50"' not in html
    for chart_id in ("hp-epos", "hp-eneg", "hp-tmin"):
        assert f'id="{chart_id}"' in html

    html = _normal_hydro_explorer_html()

    for chart_id in ("hp-epos", "hp-eneg", "hp-tmin", "hp-omin"):
        assert chart_id not in html


def _single_stage_explorer_html(
    *, n_scenarios: int = 1, hours: Sequence[float], **columns: pl.Expr
) -> str:
    """The hydro explorer over plant 0 and one stage of one block per entry of *hours*."""
    n_blocks = len(hours)
    bh_df = pl.DataFrame(
        {
            "stage_id": [0] * n_blocks,
            "block_id": list(range(n_blocks)),
            "_bh": [float(h) for h in hours],
        }
    )
    hydros_lf = _make_hydros_lf(
        n_scenarios=n_scenarios, n_stages=1, n_blocks=n_blocks, hydro_ids=[0]
    ).with_columns(**columns)
    return build_hydro_explorer(
        weights=UNIFORM,
        hydro_values=_hydro_scenario_values(hydros_lf, bh_df),
        hydro_meta=_make_hydro_meta([0]),
        bus_names={0: "Bus-A"},
        stage_dates={0: "2024-01-01"},
        bounds=_bounds(HYDRO_BOUND_COLUMNS, {0: [_PLANT_BOUNDS]}),
    )


def test_the_violation_series_are_block_hours_weighted() -> None:
    html = _single_stage_explorer_html(
        hours=[100.0, 300.0],
        turbined_slack_m3s=pl.when(pl.col("block_id") == 0).then(4.0).otherwise(0.0),
    )

    assert _embedded(html, "HP")["0"]["tmin_p50"] == [1.0]


_BLOCK_FLOW_KEYS: dict[str, str] = {
    "withdrawal_m3s": "wret",
    "diverted_outflow_m3s": "dout",
    "diverted_inflow_m3s": "din",
    "pumped_out_m3s": "pout",
    "pumped_in_m3s": "pin",
    "evaporation_violation_pos_m3s": "epos",
    "evaporation_violation_neg_m3s": "eneg",
    "turbined_slack_m3s": "tmin",
    "outflow_slack_below_m3s": "omin",
}


def _html_with_null_block_flow(column: str, null_where: pl.Expr) -> tuple[str, float]:
    """The hydro explorer with *column* null where *null_where*, and its other value."""
    columns = {**_FLOW_COLUMNS, **_VIOLATION_COLUMNS}
    html = _flow_explorer_html(
        **{**columns, column: pl.when(null_where).then(None).otherwise(columns[column])}
    )
    return html, columns[column]


@pytest.mark.parametrize(("column", "key"), _BLOCK_FLOW_KEYS.items())
def test_a_plant_whose_block_flow_column_is_null_has_no_series_for_it(
    column: str, key: str
) -> None:
    html, value = _html_with_null_block_flow(column, pl.col("hydro_id") == 1)

    plants = _embedded(html, "HP")
    assert not [name for name in plants["1"] if name.startswith(f"{key}_")]
    for percentile in ("p10", "p50", "p90"):
        assert plants["0"][f"{key}_{percentile}"] == [value] * 3


@pytest.mark.parametrize(("column", "key"), _BLOCK_FLOW_KEYS.items())
def test_a_null_stage_of_a_block_flow_series_is_a_gap_not_a_zero(
    column: str, key: str
) -> None:
    html, value = _html_with_null_block_flow(
        column, (pl.col("hydro_id") == 1) & (pl.col("stage_id") == 1)
    )

    plants = _embedded(html, "HP")
    for percentile in ("p10", "p50", "p90"):
        assert plants["1"][f"{key}_{percentile}"] == [value, None, value]
        assert plants["0"][f"{key}_{percentile}"] == [value] * 3


def test_a_block_without_a_value_is_left_out_of_the_stage_mean() -> None:
    html = _single_stage_explorer_html(
        hours=[100.0, 300.0],
        withdrawal_m3s=pl.when(pl.col("block_id") == 0).then(4.0).otherwise(None),
    )

    assert _embedded(html, "HP")["0"]["wret_p50"] == [4.0]


def test_a_scenario_without_a_value_is_left_out_of_the_percentiles() -> None:
    html = _single_stage_explorer_html(
        n_scenarios=2,
        hours=[720.0],
        withdrawal_m3s=pl.when(pl.col("scenario_id") == 0).then(None).otherwise(8.0),
    )

    plant = _embedded(html, "HP")["0"]
    for percentile in ("p10", "p50", "p90"):
        assert plant[f"wret_{percentile}"] == [8.0]


def test_build_hydro_explorer_has_two_table_rows() -> None:
    """With 2 hydro plants, tbody must contain 2 <tr> elements."""
    hydros_lf = _make_hydros_lf(n_scenarios=2, n_stages=2, hydro_ids=[0, 1])
    bh_df = _make_bh_df(n_stages=2)
    hydro_meta = _make_hydro_meta([0, 1])

    html = build_hydro_explorer(
        weights=UNIFORM,
        hydro_values=_hydro_scenario_values(hydros_lf, bh_df),
        hydro_meta=hydro_meta,
        bus_names={0: "Bus-A", 1: "Bus-B"},
        stage_dates={},
        bounds=_NO_PLANT_BOUNDS.hydro,
    )

    # Count <tr elements after hp-tbody opening (simple string count)
    tbody_start = html.find('id="hp-tbody"')
    tbody_end = html.find("</tbody>", tbody_start)
    tbody_html = html[tbody_start:tbody_end]
    tr_count = tbody_html.count("<tr ")
    assert tr_count == 2, f"Expected 2 rows, got {tr_count}"


def test_build_hydro_explorer_rows_sorted_alphabetically() -> None:
    """Table rows must be in alphabetical order by plant name."""
    hydros_lf = _make_hydros_lf(n_scenarios=2, n_stages=2, hydro_ids=[0, 1])
    bh_df = _make_bh_df(n_stages=2)
    hydro_meta = _make_hydro_meta([0, 1])
    # Plant 0 = "Agua Vermelha", Plant 1 = "Barra Grande"

    html = build_hydro_explorer(
        weights=UNIFORM,
        hydro_values=_hydro_scenario_values(hydros_lf, bh_df),
        hydro_meta=hydro_meta,
        bus_names={},
        stage_dates={},
        bounds=_NO_PLANT_BOUNDS.hydro,
    )

    pos_agua = html.find("Agua Vermelha")
    pos_barra = html.find("Barra Grande")
    assert pos_agua != -1
    assert pos_barra != -1
    assert pos_agua < pos_barra, "Agua Vermelha should appear before Barra Grande"


def test_build_hydro_explorer_bounds_json_embedded() -> None:
    """The bound arrays of a plant with bound rows are in the embedded plant data."""
    hydros_lf = _make_hydros_lf(n_scenarios=2, n_stages=2, hydro_ids=[0])
    bh_df = _make_bh_df(n_stages=2)
    hydro_meta = _make_hydro_meta([0])

    html = build_hydro_explorer(
        weights=UNIFORM,
        hydro_values=_hydro_scenario_values(hydros_lf, bh_df),
        hydro_meta=hydro_meta,
        bus_names={0: "Bus-A"},
        stage_dates={0: "2024-01-01", 1: "2024-02-01"},
        bounds=_bounds(HYDRO_BOUND_COLUMNS, {0: [_PLANT_BOUNDS] * 2}),
    )

    plant = _embedded(html, "HP")["0"]
    assert plant["stor_min"] == [10.0, 10.0]
    assert plant["stor_max"] == [950.0, 950.0]


def test_build_hydro_explorer_empty_bounds_skips_bound_keys() -> None:
    """Without bound rows the plant data carries no bound array."""
    hydros_lf = _make_hydros_lf(n_scenarios=2, n_stages=2, hydro_ids=[0])
    bh_df = _make_bh_df(n_stages=2)
    hydro_meta = _make_hydro_meta([0])

    html = build_hydro_explorer(
        weights=UNIFORM,
        hydro_values=_hydro_scenario_values(hydros_lf, bh_df),
        hydro_meta=hydro_meta,
        bus_names={0: "Bus-A"},
        stage_dates={},
        bounds=_NO_PLANT_BOUNDS.hydro,
    )

    plant = _embedded(html, "HP")["0"]
    bound_keys = {
        f"{short}_{side}" for short in _BOUND_KEYS.values() for side in ("min", "max")
    }
    assert not bound_keys & set(plant)


# ---------------------------------------------------------------------------
# Thermal data factories
# ---------------------------------------------------------------------------


def _make_thermals_lf(
    n_scenarios: int = 2,
    n_stages: int = 2,
    n_blocks: int = 1,
    thermal_ids: list[int] | None = None,
) -> pl.LazyFrame:
    """Return a minimal thermals LazyFrame with all expected columns."""
    if thermal_ids is None:
        thermal_ids = [0, 1]
    rows: list[dict] = []
    for scenario_id in range(n_scenarios):
        for stage_id in range(n_stages):
            for block_id in range(n_blocks):
                for thermal_id in thermal_ids:
                    rows.append(
                        {
                            "scenario_id": scenario_id,
                            "stage_id": stage_id,
                            "block_id": block_id,
                            "thermal_id": thermal_id,
                            "generation_mw": 100.0 + thermal_id * 20,
                            "generation_cost": 5000.0 + thermal_id * 500,
                            "generation_mwh": 72000.0 + thermal_id * 5000,
                        }
                    )
    return pl.DataFrame(rows).lazy()


def _make_thermal_meta(thermal_ids: list[int] | None = None) -> dict[int, dict]:
    """Return a minimal thermal_meta dict."""
    if thermal_ids is None:
        thermal_ids = [0, 1]
    names = {0: "Angra 1", 1: "Termeletrica Sul"}
    return {
        tid: {
            "bus_id": tid,
            "name": names.get(tid, f"Thermal {tid}"),
            "max_mw": 500.0 + tid * 100,
            "cost_per_mwh": 150.0 + tid * 50,
        }
        for tid in thermal_ids
    }


# ---------------------------------------------------------------------------
# 7. thermal percentiles
# ---------------------------------------------------------------------------


def test_thermal_percentiles_returns_correct_columns() -> None:
    """Output must have thermal_id, stage_id, and p10/p50/p90 for all 3 metrics."""
    thermals_lf = _make_thermals_lf(
        n_scenarios=2, n_stages=2, n_blocks=1, thermal_ids=[0, 1]
    )
    bh_df = _make_bh_df(n_stages=2, n_blocks=1)

    result = _thermal_percentiles(thermals_lf, bh_df, weights=UNIFORM)

    assert isinstance(result, pl.DataFrame)
    assert "thermal_id" in result.columns
    assert "stage_id" in result.columns
    for var in ["generation_mw", "generation_cost", "generation_mwh"]:
        for sfx in ["p10", "p50", "p90"]:
            assert f"{var}_{sfx}" in result.columns, f"Missing column: {var}_{sfx}"


def test_thermal_percentiles_correct_row_count() -> None:
    """2 thermals x 2 stages = 4 rows."""
    thermals_lf = _make_thermals_lf(
        n_scenarios=3, n_stages=2, n_blocks=1, thermal_ids=[0, 1]
    )
    bh_df = _make_bh_df(n_stages=2, n_blocks=1)

    result = _thermal_percentiles(thermals_lf, bh_df, weights=UNIFORM)

    assert len(result) == 4  # 2 thermals x 2 stages


def test_thermal_percentiles_p50_between_p10_p90() -> None:
    """P50 must be between P10 and P90 for each row."""
    thermals_lf = _make_thermals_lf(
        n_scenarios=5, n_stages=2, n_blocks=1, thermal_ids=[0]
    )
    bh_df = _make_bh_df(n_stages=2, n_blocks=1)

    result = _thermal_percentiles(thermals_lf, bh_df, weights=UNIFORM)

    for var in ["generation_mw", "generation_cost", "generation_mwh"]:
        for row in result.iter_rows(named=True):
            p10 = row[f"{var}_p10"] or 0.0
            p50 = row[f"{var}_p50"] or 0.0
            p90 = row[f"{var}_p90"] or 0.0
            assert p10 <= p50 <= p90, (
                f"{var}: p10={p10} <= p50={p50} <= p90={p90} failed"
            )


def _two_block_thermal_p50(column: str, values: tuple[float, float]) -> float:
    """p50 of one scenario's stage whose blocks last 100 h and 300 h."""
    thermals_lf = pl.LazyFrame(
        {
            "scenario_id": [0, 0],
            "stage_id": [0, 0],
            "block_id": [0, 1],
            "thermal_id": [0, 0],
            column: list(values),
        }
    )
    bh_df = pl.DataFrame(
        {"stage_id": [0, 0], "block_id": [0, 1], "_bh": [100.0, 300.0]}
    )
    result = _thermal_percentiles(thermals_lf, bh_df, weights=UNIFORM)
    return result[f"{column}_p50"].item()


def test_the_thermal_dispatch_cost_is_the_sum_of_the_stage_blocks() -> None:
    assert _two_block_thermal_p50("generation_cost", (10_000.0, 30_000.0)) == 40_000.0


def test_the_thermal_generation_energy_is_the_sum_of_the_stage_blocks() -> None:
    assert _two_block_thermal_p50("generation_mwh", (1_000.0, 6_000.0)) == 7_000.0


def test_the_thermal_power_is_the_hours_weighted_mean_of_the_stage_blocks() -> None:
    assert _two_block_thermal_p50("generation_mw", (10.0, 20.0)) == 17.5


# ---------------------------------------------------------------------------
# 8. _build_thermal_json
# ---------------------------------------------------------------------------


def _thermal_entries(bounds: pl.DataFrame, thermal_ids: list[int]) -> dict[str, dict]:
    thermals_lf = _make_thermals_lf(n_scenarios=2, n_stages=2, thermal_ids=thermal_ids)
    percentiles = _thermal_percentiles(
        thermals_lf, _make_bh_df(n_stages=2), weights=UNIFORM
    )
    thermal_data, _ = _build_thermal_json(
        thermal_meta=_make_thermal_meta(thermal_ids),
        percentiles=percentiles,
        stages=sorted(percentiles["stage_id"].unique().to_list()),
        stage_dates={0: "2024-01-01", 1: "2024-02-01"},
        bus_names={0: "Bus-A", 1: "Bus-B"},
        bounds=bounds,
    )
    return thermal_data


def test_a_thermal_chart_draws_its_generation_bounds() -> None:
    bounds = _bounds(
        THERMAL_BOUND_COLUMNS,
        {
            0: [
                {"min_generation_mw": 0.0, "max_generation_mw": 450.0},
                {"min_generation_mw": 0.0, "max_generation_mw": None},
            ]
        },
    )

    thermal_data = _thermal_entries(bounds, [0, 1])

    assert thermal_data["0"]["gen_min"] == [0.0, 0.0]
    assert thermal_data["0"]["gen_max"] == [450.0, None]
    assert "gen_min" not in thermal_data["1"]
    assert "gen_max" not in thermal_data["1"]


def test_build_thermal_json_with_bounds_has_gen_max() -> None:
    """Plant 0 has a gen_max bound; plant 1 has no bound rows and no gen_max."""
    bounds = _bounds(THERMAL_BOUND_COLUMNS, {0: [{"max_generation_mw": 450.0}] * 2})

    thermal_data = _thermal_entries(bounds, [0, 1])

    assert thermal_data["0"]["gen_max"] == [450.0, 450.0]
    assert "gen_max" not in thermal_data["1"]


def test_build_thermal_json_sorted_alphabetically() -> None:
    """Thermal data dict keys must correspond to plants sorted by name."""
    thermal_data = _thermal_entries(_NO_PLANT_BOUNDS.thermal, [0, 1])

    # Plant 0 = "Angra 1", Plant 1 = "Termeletrica Sul"
    assert thermal_data["0"]["name"] == "Angra 1"
    assert thermal_data["1"]["name"] == "Termeletrica Sul"


def test_build_thermal_json_empty_bounds() -> None:
    """Without bound rows, the entry has neither gen_min nor gen_max."""
    entry = _thermal_entries(_NO_PLANT_BOUNDS.thermal, [0])["0"]

    assert "gen_min" not in entry
    assert "gen_max" not in entry


# ---------------------------------------------------------------------------
# 9. build_thermal_explorer — empty thermal_meta
# ---------------------------------------------------------------------------


def test_build_thermal_explorer_empty_meta_returns_no_data_paragraph() -> None:
    result = build_thermal_explorer(
        weights=UNIFORM,
        thermal_values=_thermal_scenario_values(
            pl.LazyFrame(), pl.DataFrame({"stage_id": [], "block_id": [], "_bh": []})
        ),
        thermal_meta={},
        bus_names={},
        stage_dates={},
        bounds=_NO_PLANT_BOUNDS.thermal,
    )
    assert result == "<p>No thermal plant data available.</p>"


# ---------------------------------------------------------------------------
# 10. build_thermal_explorer — normal path
# ---------------------------------------------------------------------------


def test_build_thermal_explorer_normal_contains_expected_ids() -> None:
    """HTML must contain key IDs and JS init calls for thermal interactivity."""
    thermals_lf = _make_thermals_lf(
        n_scenarios=2, n_stages=3, n_blocks=1, thermal_ids=[0, 1]
    )
    bh_df = _make_bh_df(n_stages=3, n_blocks=1)
    thermal_meta = _make_thermal_meta([0, 1])

    html = build_thermal_explorer(
        weights=UNIFORM,
        thermal_values=_thermal_scenario_values(thermals_lf, bh_df),
        thermal_meta=thermal_meta,
        bus_names={0: "Bus-A", 1: "Bus-B"},
        stage_dates={0: "2024-01-01", 1: "2024-02-01", 2: "2024-03-01"},
        bounds=_bounds(THERMAL_BOUND_COLUMNS, {0: [{"max_generation_mw": 500.0}] * 3}),
    )

    # Table structure
    assert 'id="tt-tbody"' in html
    assert 'id="tt-search"' in html

    # Chart div IDs
    assert 'id="tt-gen"' in html
    assert 'id="tt-cost"' in html
    assert 'id="tt-energy"' in html

    # JS init calls
    assert "initPlantExplorer" in html
    assert "initComparisonMode" in html
    assert "syncHover" in html


def test_build_thermal_explorer_has_two_table_rows() -> None:
    """With 2 thermal plants, tbody must contain 2 <tr> elements."""
    thermals_lf = _make_thermals_lf(n_scenarios=2, n_stages=2, thermal_ids=[0, 1])
    bh_df = _make_bh_df(n_stages=2)
    thermal_meta = _make_thermal_meta([0, 1])

    html = build_thermal_explorer(
        weights=UNIFORM,
        thermal_values=_thermal_scenario_values(thermals_lf, bh_df),
        thermal_meta=thermal_meta,
        bus_names={0: "Bus-A", 1: "Bus-B"},
        stage_dates={},
        bounds=_NO_PLANT_BOUNDS.thermal,
    )

    tbody_start = html.find('id="tt-tbody"')
    tbody_end = html.find("</tbody>", tbody_start)
    tbody_html = html[tbody_start:tbody_end]
    tr_count = tbody_html.count("<tr ")
    assert tr_count == 2, f"Expected 2 rows, got {tr_count}"


def test_build_thermal_explorer_rows_sorted_alphabetically() -> None:
    """Table rows must be in alphabetical order by plant name."""
    thermals_lf = _make_thermals_lf(n_scenarios=2, n_stages=2, thermal_ids=[0, 1])
    bh_df = _make_bh_df(n_stages=2)
    thermal_meta = _make_thermal_meta([0, 1])
    # Plant 0 = "Angra 1", Plant 1 = "Termeletrica Sul"

    html = build_thermal_explorer(
        weights=UNIFORM,
        thermal_values=_thermal_scenario_values(thermals_lf, bh_df),
        thermal_meta=thermal_meta,
        bus_names={},
        stage_dates={},
        bounds=_NO_PLANT_BOUNDS.thermal,
    )

    pos_angra = html.find("Angra 1")
    pos_termo = html.find("Termeletrica Sul")
    assert pos_angra != -1
    assert pos_termo != -1
    assert pos_angra < pos_termo, "Angra 1 should appear before Termeletrica Sul"


# ---------------------------------------------------------------------------
# 11. render() — sub-tab structure
# ---------------------------------------------------------------------------


def test_render_contains_subtab_structure(scenario_data: DashboardData) -> None:
    """render() output must contain sub-tab group, panel IDs, and switchSubTab."""
    html = render(scenario_data)

    # Sub-tab group wrapper
    assert 'data-subtab-group="plants-explorer"' in html

    # Both panel IDs
    assert 'id="plants-hydro"' in html
    assert 'id="plants-thermal"' in html

    # Hydro panel visible by default, thermal hidden
    assert 'style="display:block;"' in html
    assert 'style="display:none;"' in html

    # switchSubTab and initPlantExplorer are declared via REQUIRED_JS and
    # emitted once by the document shell — not inlined here.
    assert "function switchSubTab" not in html
    assert "function initPlantExplorer" not in html

    # Button onclick calls
    assert "switchSubTab('plants-hydro', 'plants-explorer')" in html
    assert "switchSubTab('plants-thermal', 'plants-explorer')" in html


# ---------------------------------------------------------------------------
# 12. Band toggle
# ---------------------------------------------------------------------------


def test_render_band_toggle_checkbox(scenario_data: DashboardData) -> None:
    """render() HTML must contain the pe-band-toggle checkbox and its label."""
    html = render(scenario_data)

    assert 'id="pe-band-toggle"' in html
    assert "Show p10-p90" in html


def test_render_band_toggle_js_variable(scenario_data: DashboardData) -> None:
    """render() HTML must contain the _peBandVisible JS variable declaration."""
    html = render(scenario_data)

    assert "var _peBandVisible = true" in html


def test_render_hydro_detail_respects_band_var() -> None:
    """renderHydroDetail JS body must reference _peBandVisible for band traces."""
    hydros_lf = _make_hydros_lf(n_scenarios=2, n_stages=2, n_blocks=1, hydro_ids=[0])
    bh_df = _make_bh_df(n_stages=2, n_blocks=1)
    hydro_meta = _make_hydro_meta([0])

    html = build_hydro_explorer(
        weights=UNIFORM,
        hydro_values=_hydro_scenario_values(hydros_lf, bh_df),
        hydro_meta=hydro_meta,
        bus_names={0: "Bus-A"},
        stage_dates={0: "2024-01-01", 1: "2024-02-01"},
        bounds=_NO_PLANT_BOUNDS.hydro,
    )

    # The renderHydroDetail function must contain _peBandVisible references
    render_start = html.find("function renderHydroDetail")
    render_end = html.find("function renderHydroComparison", render_start)
    render_body = html[render_start:render_end]
    assert "_peBandVisible" in render_body


def test_render_thermal_detail_respects_band_var() -> None:
    """renderThermalDetail JS body must reference _peBandVisible for band traces."""
    thermals_lf = _make_thermals_lf(
        n_scenarios=2, n_stages=2, n_blocks=1, thermal_ids=[0]
    )
    bh_df = _make_bh_df(n_stages=2, n_blocks=1)
    thermal_meta = _make_thermal_meta([0])

    html = build_thermal_explorer(
        weights=UNIFORM,
        thermal_values=_thermal_scenario_values(thermals_lf, bh_df),
        thermal_meta=thermal_meta,
        bus_names={0: "Bus-A"},
        stage_dates={0: "2024-01-01", 1: "2024-02-01"},
        bounds=_NO_PLANT_BOUNDS.thermal,
    )

    render_start = html.find("function renderThermalDetail")
    render_end = html.find("function renderThermalComparison", render_start)
    render_body = html[render_start:render_end]
    assert "_peBandVisible" in render_body


# ---------------------------------------------------------------------------
# 13. Bound lines
# ---------------------------------------------------------------------------

_DIVERTED_AND_PUMPED_CHARTS: dict[str, tuple[str, str, str]] = {
    "hp-dout": ("dout", "diverted_outflow_m3s", "Diverted Outflow"),
    "hp-din": ("din", "diverted_inflow_m3s", "Diverted Inflow"),
    "hp-pout": ("pout", "pumped_out_m3s", "Pumped Out"),
    "hp-pin": ("pin", "pumped_in_m3s", "Pumped In"),
}


def _hydro_charts(html: str) -> dict[str, dict]:
    return {chart["div_id"]: chart for chart in _embedded(html, "HP_CHARTS")}


def _thermal_explorer_html() -> str:
    return build_thermal_explorer(
        weights=UNIFORM,
        thermal_values=_thermal_scenario_values(
            _make_thermals_lf(n_scenarios=2, n_stages=2, thermal_ids=[0]),
            _make_bh_df(n_stages=2),
        ),
        thermal_meta=_make_thermal_meta([0]),
        bus_names={0: "Bus-A"},
        stage_dates={0: "2024-01-01", 1: "2024-02-01"},
        bounds=_NO_PLANT_BOUNDS.thermal,
    )


def test_the_pumped_and_diverted_charts_carry_their_bound_lines() -> None:
    values = {
        "min_diverted_outflow_m3s": 1.0,
        "max_diverted_outflow_m3s": 11.0,
        "min_diverted_inflow_m3s": 2.0,
        "max_diverted_inflow_m3s": 12.0,
        "min_pumped_out_m3s": 3.0,
        "max_pumped_out_m3s": 13.0,
        "min_pumped_in_m3s": 4.0,
        "max_pumped_in_m3s": 14.0,
    }
    hydros_lf = _make_hydros_lf(
        n_scenarios=2, n_stages=3, n_blocks=1, hydro_ids=[0, 1]
    ).with_columns(**_FLOW_COLUMNS)

    html = _normal_hydro_explorer_html(
        hydros_lf, _bounds(HYDRO_BOUND_COLUMNS, {0: [values] * 3})
    )

    charts = _hydro_charts(html)
    plant = _embedded(html, "HP")["0"]
    for chart_id, (key, column, label) in _DIVERTED_AND_PUMPED_CHARTS.items():
        low, high = HYDRO_BOUND_COLUMNS[column]
        assert charts[chart_id]["refs"] == [
            [f"{key}_min", "#4A8B6F", f"Min {label}"],
            [f"{key}_max", "#DC4C4C", f"Max {label}"],
        ]
        assert plant[f"{key}_min"] == [values[low]] * 3
        assert plant[f"{key}_max"] == [values[high]] * 3
    assert {
        chart_id: [ref[0] for ref in chart["refs"]]
        for chart_id, chart in charts.items()
        if chart["refs"] and chart_id not in _DIVERTED_AND_PUMPED_CHARTS
    } == {
        "hp-stor": ["stor_min", "stor_max"],
        "hp-spill": ["spill_min", "spill_max"],
        "hp-gen": ["gen_min", "gen_max"],
        "hp-turb": ["turb_min", "turb_max"],
        "hp-outflow": ["outflow_min", "outflow_max"],
    }


def test_the_generation_bounds_are_named_for_the_generation() -> None:
    hydro = _normal_hydro_explorer_html()
    thermal = _thermal_explorer_html()

    assert _hydro_charts(hydro)["hp-gen"]["refs"] == [
        ["gen_min", "#4A8B6F", "Min Generation"],
        ["gen_max", "#DC4C4C", "Max Generation"],
    ]
    detail = thermal[
        thermal.index("function renderThermalDetail") : thermal.index(
            "function renderThermalComparison"
        )
    ]
    assert "'Min Generation'" in detail
    assert "'Max Generation'" in detail
    assert "(LP)" not in hydro
    assert "(LP)" not in thermal


def test_the_bound_lines_are_drawn_when_any_stage_has_a_value() -> None:
    hydro = _normal_hydro_explorer_html()
    thermal = _thermal_explorer_html()

    hydro_detail = hydro[
        hydro.index("function renderHydroDetail") : hydro.index("var _HP_PALETTE")
    ]
    thermal_detail = thermal[
        thermal.index("function renderThermalDetail") : thermal.index("var _TT_PALETTE")
    ]
    for detail in (hydro_detail, thermal_detail):
        assert not re.search(r"return\s+\w+\s*>\s*0", detail)
    assert re.search(r"return\s+\w+\s*!==\s*null", hydro_detail)
    assert len(re.findall(r"return\s+\w+\s*!==\s*null", thermal_detail)) == 2


@pytest.mark.parametrize(
    ("batched_values", "scenario_values", "plant_key", "entity"),
    [
        (_batched_hydro_values, _hydro_scenario_values, "hydro_id", "hydros"),
        (_batched_thermal_values, _thermal_scenario_values, "thermal_id", "thermals"),
    ],
    ids=["hydro", "thermal"],
)
def test_the_percentiles_do_not_change_with_the_batch_size(
    scenario_data: DashboardData,
    batched_scans: BatchedScans,
    batched_values: Callable[[DashboardData], pl.LazyFrame],
    scenario_values: Callable[[pl.LazyFrame, pl.DataFrame], pl.LazyFrame],
    plant_key: str,
    entity: str,
) -> None:
    scanned = batched_scans.record(plants)

    batched = batched_values(scenario_data)

    assert scanned[entity] == batched_scans.ranges
    whole = scenario_values(getattr(scenario_data, f"{entity}_lf"), scenario_data.bh_df)
    assert_frame_equal(
        _percentiles_across_scenarios(
            batched, plant_key, scenario_data.scenario_weights
        ),
        _percentiles_across_scenarios(whole, plant_key, scenario_data.scenario_weights),
        rel_tol=1e-9,
        abs_tol=1e-9,
    )


_SEEN_BY_BLOCK_MODE = frozenset(
    {
        "water_value_per_hm3",
        "evaporation_m3s",
        "evaporation_violation_pos_m3s",
        "evaporation_violation_neg_m3s",
    }
)
_PUMPING_STATION = {"id": 0, "source_hydro_id": 1, "destination_hydro_id": 2}
_PUMPED_BY_BLOCK = (40.0, 80.0)
_BLOCK_HOURS = (100.0, 300.0)


def _two_layouts(
    block_mode: Literal["parallel", "chronological"],
) -> list[pl.LazyFrame]:
    """The rows of two plants, two scenarios and two stages of two blocks, as 0.23
    wrote them and as 0.24.0 writes them, both through ``with_pumped_flows``."""
    columns = [c for c in (*_FLOW_VARS, *_STAGE_VARS) if not c.startswith("pumped_")]
    once_per_stage = frozenset(ANY_BLOCK) | (
        _SEEN_BY_BLOCK_MODE if block_mode == "parallel" else frozenset()
    )
    rows: list[dict[str, Any]] = [
        {
            "scenario_id": scenario,
            "stage_id": stage,
            "block_id": block,
            "hydro_id": hydro,
        }
        | {
            column: 10.0 * (k + 1)
            + 3.0 * hydro
            + 5.0 * scenario
            + stage
            + (0.0 if column in once_per_stage else 7.0 * block)
            for k, column in enumerate(columns)
        }
        for scenario in range(2)
        for stage in range(2)
        for hydro in (1, 2)
        for block in range(2)
    ]
    keys = pl.Schema(
        {
            "scenario_id": pl.Int64,
            "stage_id": pl.Int32,
            "block_id": pl.Int32,
            "hydro_id": pl.Int32,
        }
    )
    pumping = pl.LazyFrame(
        {
            "scenario_id": [s for s in range(2) for _ in range(4)],
            "stage_id": [g for _ in range(2) for g in (0, 0, 1, 1)],
            "block_id": [b for _ in range(2) for b in (0, 1, 0, 1)],
            "pumping_station_id": [0] * 8,
            "pumped_flow_m3s": [f for _ in range(4) for f in _PUMPED_BY_BLOCK],
        },
        schema={
            "scenario_id": pl.Int64,
            "stage_id": pl.Int32,
            "block_id": pl.Int32,
            "pumping_station_id": pl.Int32,
            "pumped_flow_m3s": pl.Float64,
        },
    )
    return [
        with_pumped_flows(
            pl.DataFrame(layout, infer_schema_length=None).cast(keys).lazy(),
            pumping,
            [_PUMPING_STATION],
        )
        for layout in (rows, to_stage_row_layout(rows, block_mode))
    ]


def _block_hours_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "stage_id": [0, 0, 1, 1],
            "block_id": [0, 1, 0, 1],
            "_bh": [*_BLOCK_HOURS, *_BLOCK_HOURS],
        },
        schema={"stage_id": pl.Int32, "block_id": pl.Int32, "_bh": pl.Float64},
    )


def test_the_plant_percentiles_are_equal_in_both_layouts() -> None:
    for block_mode in ("parallel", "chronological"):
        old, new = (
            _hydro_percentiles(rows, _block_hours_frame(), weights=UNIFORM)
            for rows in _two_layouts(block_mode)
        )

        assert_frame_equal(new, old, rel_tol=1e-9, abs_tol=1e-9)
        for column in new.columns:
            assert new[column].null_count() < new.height, (block_mode, column)


def test_the_pumped_series_are_equal_in_both_layouts() -> None:
    for rows in _two_layouts("chronological"):
        percentiles = _hydro_percentiles(
            rows, _block_hours_frame(), weights=UNIFORM
        ).sort("hydro_id", "stage_id")

        for suffix in ("p10", "p50", "p90"):
            assert percentiles["pumped_out_m3s_" + suffix].to_list() == [
                70.0,
                70.0,
                0.0,
                0.0,
            ]
            assert percentiles["pumped_in_m3s_" + suffix].to_list() == [
                0.0,
                0.0,
                70.0,
                70.0,
            ]


def test_the_inflow_series_is_the_incremental_column() -> None:
    rows = (
        _make_hydros_lf(n_scenarios=2, n_stages=3, n_blocks=1, hydro_ids=[0, 1])
        .with_columns(
            incremental_inflow_m3s=pl.lit(600.0),
            total_inflow_m3s=pl.lit(5100.0),
        )
        .collect()
        .to_dicts()
    )
    stage_row_lf = pl.DataFrame(
        to_stage_row_layout(rows, "parallel"), infer_schema_length=None
    ).lazy()

    plant = _embedded(_normal_hydro_explorer_html(stage_row_lf), "HP")["0"]

    assert plant["inflow_p50"] == [600.0] * 3
    assert plant["qafl_p50"] == [5100.0] * 3
