"""Tests for ``DashboardData`` loading.

Covers the temporal context, the scenario probabilities a run that enumerates
its leaf paths carries, the sub-struct shims, and the degraded loads of a
partial case (tier-1, no ``novomodelo`` import, no ``example/`` deck).
"""

from __future__ import annotations

import builtins
import dataclasses
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from polars.testing import assert_frame_equal
from typer.testing import CliRunner

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.dashboard.data import (
    DashboardData,
    GenericConstraintData,
    ScenarioRange,
    _cut_selection_per_stage,
    _effective_withdrawal_targets,
    _with_realized_withdrawal,
    _with_total_inflow,
    load_hydro_flow_inputs,
    load_stochastic_data,
    load_temporal_context,
    scan_entity,
    with_derived_hydro_flows,
)
from novomodelo_bridge.novomodelo.constraint_expr import resolve_generic_constraints
from novomodelo_bridge.novomodelo.hydro_derived import plant_total_inflow
from novomodelo_bridge.novomodelo.readers import read_novomodelo_hydros
from novomodelo_bridge.novomodelo.row_layout import stage_level_rows
from tests.conftest import (
    generic_constraint_echo,
    hydro_with_group,
)
from tests.dashboard.conftest import write_hydro_productivity
from tests.novomodelo_output_builders import to_stage_row_layout

_SIMULATION_ENTITIES = (
    "buses",
    "costs",
    "exchanges",
    "hydros",
    "inflow_lags",
    "non_controllables",
    "thermals",
)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _partition(case_dir: Path, entity: str, scenario_id: int) -> Path:
    simulation = case_dir / "output" / "simulation"
    return simulation / entity / f"scenario_id={scenario_id:04d}" / "data.parquet"


def _write_partition(
    case_dir: Path, entity: str, scenario_id: int, columns: Mapping[str, pa.Array]
) -> None:
    path = _partition(case_dir, entity, scenario_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(dict(columns)), path)


#: A DECOMP-shaped node list: a trunk node feeding a two-way terminal fan
#: (mirrors ``decomp.temporal.build_node_graph``'s node shape).
_TREE_NODES: list[dict[str, Any]] = [
    {"id": 0, "stage_id": 0, "scenario_id": 0, "label": "trunk-0"},
    {"id": 1, "stage_id": 1, "scenario_id": 0, "label": "fan-0"},
    {"id": 2, "stage_id": 1, "scenario_id": 1, "label": "fan-1"},
]

#: The probability of each fan branch, and so of each enumerated scenario.
_TREE_PROBABILITIES = (0.25, 0.75)


def _tree_policy_graph() -> dict[str, Any]:
    return {
        "type": "finite_horizon",
        "annual_discount_rate": 0.1,
        "nodes": _TREE_NODES,
        "transitions": [
            {"source_id": 0, "target_id": 1, "probability": _TREE_PROBABILITIES[0]},
            {"source_id": 0, "target_id": 2, "probability": _TREE_PROBABILITIES[1]},
        ],
    }


class TestLoadTemporalContextAbsentLinesJson:
    """``lines.json`` degrades to an empty line set, not a crash: the read goes
    through ``novomodelo_readers.read_novomodelo_lines``."""

    def test_absent_lines_json_yields_empty_line_meta(self, tmp_path: Path) -> None:
        case_dir = tmp_path / "case"
        _write_json(case_dir / "config.json", {"discount_rate": 0.1})
        _write_json(
            case_dir / "stages.json",
            {"stages": [{"id": 0, "blocks": [{"id": 0, "hours": 730.0}]}]},
        )

        context = load_temporal_context(case_dir)

        assert context.line_meta == []

    def test_unparseable_lines_json_yields_empty_line_meta_and_a_warning(
        self, tmp_path: Path
    ) -> None:
        case_dir = tmp_path / "case"
        _write_json(case_dir / "config.json", {"discount_rate": 0.1})
        _write_json(
            case_dir / "stages.json",
            {"stages": [{"id": 0, "blocks": [{"id": 0, "hours": 730.0}]}]},
        )
        (case_dir / "system").mkdir()
        (case_dir / "system" / "lines.json").write_text("{not json", encoding="utf-8")

        with dx.collect() as found:
            context = load_temporal_context(case_dir)

        assert context.line_meta == []
        assert [(d.code, d.title) for d in found] == [
            ("report-file-unreadable", "system/lines.json could not be read")
        ]


def _write_unparseable_config_case(case_dir: Path, stages: dict[str, Any]) -> None:
    case_dir.mkdir()
    (case_dir / "config.json").write_text("{not json", encoding="utf-8")
    _write_json(case_dir / "stages.json", stages)


_ONE_STAGE = [{"id": 0, "blocks": [{"id": 0, "hours": 730.0}]}]


def test_unparseable_config_json_with_a_stages_json_rate_warns_of_the_total_inflow_only(
    tmp_path: Path,
) -> None:
    case_dir = tmp_path / "case"
    _write_unparseable_config_case(
        case_dir,
        {"stages": _ONE_STAGE, "policy_graph": {"annual_discount_rate": 0.1}},
    )

    with dx.collect() as found:
        context = load_temporal_context(case_dir)

    assert context.discount_rate == 0.1
    assert context.inflow_method is None
    config_findings = [d for d in found if d.title == "config.json could not be read"]
    assert [d.code for d in config_findings] == ["report-file-unreadable"]
    assert "the Plant Explorer shows no total inflow" in config_findings[0].summary
    assert "discount rate" not in config_findings[0].summary


def test_unparseable_config_json_without_a_stages_json_rate_warns(
    tmp_path: Path,
) -> None:
    case_dir = tmp_path / "case"
    _write_unparseable_config_case(case_dir, {"stages": _ONE_STAGE})

    with dx.collect() as found:
        context = load_temporal_context(case_dir)

    assert context.discount_rate == 0.0
    assert context.inflow_method is None
    config_findings = [d for d in found if d.title == "config.json could not be read"]
    assert [d.code for d in config_findings] == ["report-file-unreadable"]
    assert (
        "0.0% discount rate, and the Plant Explorer shows no total inflow"
        in config_findings[0].summary
    )


def test_a_config_json_that_cannot_be_opened_warns_like_an_unparseable_one(
    tmp_path: Path,
) -> None:
    case_dir = tmp_path / "case"
    _write_json(case_dir / "stages.json", {"stages": _ONE_STAGE})
    (case_dir / "config.json").mkdir()

    with dx.collect() as found:
        context = load_temporal_context(case_dir)

    assert context.config == {}
    assert context.inflow_method is None
    config_findings = [d for d in found if d.title == "config.json could not be read"]
    assert [d.code for d in config_findings] == ["report-file-unreadable"]


class TestLoadTemporalContextInflowMethod:
    @staticmethod
    def _case(tmp_path: Path, config: dict[str, Any] | None) -> Path:
        case_dir = tmp_path / "case"
        _write_json(case_dir / "stages.json", {"stages": _ONE_STAGE})
        if config is not None:
            _write_json(case_dir / "config.json", config)
        return case_dir

    def test_the_configured_method_is_read(self, tmp_path: Path) -> None:
        config = {"modeling": {"inflow_non_negativity": {"method": "penalty"}}}

        with dx.collect() as found:
            context = load_temporal_context(self._case(tmp_path, config))

        assert context.inflow_method == "penalty"
        assert list(found) == []

    def test_a_config_without_the_key_has_the_default_method(
        self, tmp_path: Path
    ) -> None:
        with dx.collect() as found:
            context = load_temporal_context(self._case(tmp_path, {}))

        assert context.inflow_method == "truncation_with_penalty"
        assert list(found) == []

    def test_an_absent_config_has_the_default_method(self, tmp_path: Path) -> None:
        with dx.collect() as found:
            context = load_temporal_context(self._case(tmp_path, None))

        assert context.inflow_method == "truncation_with_penalty"
        assert list(found) == []

    def test_a_method_that_is_not_a_string_makes_the_config_unreadable(
        self, tmp_path: Path
    ) -> None:
        config = {"modeling": {"inflow_non_negativity": {"method": 3}}}

        with dx.collect() as found:
            context = load_temporal_context(self._case(tmp_path, config))

        assert context.inflow_method is None
        assert context.discount_rate == 0.0
        config_findings = [
            d for d in found if d.title == "config.json could not be read"
        ]
        assert [d.code for d in config_findings] == ["report-file-unreadable"]
        assert (
            "0.0% discount rate, and the Plant Explorer shows no total inflow"
            in config_findings[0].summary
        )
        assert (
            "Reason: an inflow non-negativity method that is not a string"
            in config_findings[0].notes
        )


_NOT_JSON = "{not json"


@pytest.mark.parametrize(
    ("relative", "text"),
    [
        ("system/lines.json", _NOT_JSON),
        ("system/hydros.json", _NOT_JSON),
        ("system/thermals.json", _NOT_JSON),
        ("system/non_controllable_sources.json", _NOT_JSON),
        ("system/buses.json", _NOT_JSON),
        ("system/pumping_stations.json", _NOT_JSON),
        ("config.json", _NOT_JSON),
        ("config.json", '{"discount_rate": "ten"}'),
        ("scenarios/load_factors.json", _NOT_JSON),
        ("scenarios/load_factors.json", '{"load_factors": [{"bus_id": 0}]}'),
        ("output/training/scaling_report.json", _NOT_JSON),
        ("output/training/scaling_report.json", '{"stages": [{"stage_id": 0}]}'),
        ("output/stochastic/fitting_report.json", _NOT_JSON),
        ("output/stochastic/fitting_report.json", '{"hydros": []}'),
        ("output/stochastic/inflow_seasonal_stats.parquet", "not parquet"),
        ("output/stochastic/inflow_ar_coefficients.parquet", "not parquet"),
        ("output/stochastic/inflow_annual_component.parquet", "not parquet"),
        ("output/stochastic/correlation.json", _NOT_JSON),
        ("output/stochastic/correlation.json", '{"profiles": []}'),
        ("output/simulation/metadata.json", _NOT_JSON),
        ("output/simulation/metadata.json", '{"scenarios": {"completed": "2"}}'),
        ("constraints/generic_constraints.json", _NOT_JSON),
        ("constraints/generic_constraints.json", '{"constraints": [{"name": "RE"}]}'),
    ],
)
def test_dashboard_builds_when_a_file_it_can_go_without_is_unusable(
    tmp_path: Path, relative: str, text: str
) -> None:
    from novomodelo_bridge.cli import app

    case_dir = tmp_path / "case"
    (case_dir / "output" / "simulation").mkdir(parents=True)
    _write_json(case_dir / "stages.json", {"stages": _ONE_STAGE})
    (case_dir / relative).parent.mkdir(parents=True, exist_ok=True)
    (case_dir / relative).write_text(text, encoding="utf-8")
    output_path = case_dir / "d.html"

    result = CliRunner().invoke(
        app, ["dashboard", str(case_dir), "--json", "-o", str(output_path)]
    )

    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    assert document["status"] == "ok"
    assert [
        d["title"]
        for d in document["diagnostics"]
        if d["code"] == "report-file-unreadable"
    ] == [f"{relative} could not be read"]
    assert output_path.is_file()


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (None, "stages.json was not found"),
        (_NOT_JSON, "JSONDecodeError"),
        ("[]", "no JSON object"),
        ("{}", "no list of stages"),
        ('{"stages": [{"blocks": []}]}', "a stage without an id"),
        ('{"stages": [{"id": 0}]}', "stage 0 without blocks"),
        ('{"stages": [{"id": 0, "blocks": [{"id": 0}]}]}', "stage 0 without blocks"),
        (
            '{"stages": [], "policy_graph": {"annual_discount_rate": "ten"}}',
            "a discount rate that is not a number",
        ),
    ],
)
def test_an_unusable_stages_json_stops_the_dashboard_with_a_typed_error(
    tmp_path: Path, text: str | None, reason: str
) -> None:
    from novomodelo_bridge.core.errors import NovomodeloOutputError

    case_dir = tmp_path / "case"
    case_dir.mkdir()
    if text is not None:
        (case_dir / "stages.json").write_text(text, encoding="utf-8")

    with pytest.raises(NovomodeloOutputError, match=reason) as raised:
        load_temporal_context(case_dir)

    assert raised.value.path == str(case_dir / "stages.json")


def test_an_unwritable_output_path_is_one_typed_failure(tmp_path: Path) -> None:
    from novomodelo_bridge.cli import app

    case_dir = tmp_path / "case"
    (case_dir / "output" / "simulation").mkdir(parents=True)
    _write_json(case_dir / "stages.json", {"stages": _ONE_STAGE})
    blocker = tmp_path / "a-file"
    blocker.write_text("", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["dashboard", str(case_dir), "--json", "-o", str(blocker / "d.html")],
    )

    assert result.exit_code == 1
    document = json.loads(result.stdout)
    assert document["status"] == "error"
    [error] = [d for d in document["diagnostics"] if d["severity"] == "error"]
    assert error["code"] == "output-write-failed"
    assert f"file: {blocker / 'd.html'}" in error["notes"]


# ---------------------------------------------------------------------------
# Full synthetic case
# ---------------------------------------------------------------------------


def _write_scenario_summary(
    case_dir: Path, probabilities: Sequence[float | None]
) -> None:
    """``simulation/scenario_summary.parquet``, one row per scenario."""
    path = case_dir / "output" / "simulation" / "scenario_summary.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "scenario_id": pa.array(range(len(probabilities)), type=pa.int32()),
                "probability": pa.array(probabilities, type=pa.float64()),
                "discounted_immediate_cost": pa.array(
                    [5.0e8] * len(probabilities), type=pa.float64()
                ),
            }
        ),
        path,
    )


def _build_full_case(tmp_path: Path, *, tree: bool) -> Path:
    """A complete, self-contained Novomodelo case directory ``build_dashboard()`` can
    render end-to-end (mirrors ``TestDashboardIntegration.case_dir``, proven
    against the real ``build_dashboard()`` pipeline). *tree* adds a non-empty
    ``policy_graph.nodes`` list and simulates its two leaf paths, with
    :data:`_TREE_PROBABILITIES`; otherwise the two scenarios are sampled.
    Scenario 1's hydro generation is twice scenario 0's.
    """
    case = tmp_path / ("tree_case" if tree else "linear_case")
    case.mkdir()

    stages_data: dict[str, Any] = {
        "stages": [
            {
                "id": 0,
                "start_date": "2026-01-01",
                "blocks": [
                    {"id": 0, "hours": 120.0},
                    {"id": 1, "hours": 300.0},
                ],
            },
            {
                "id": 1,
                "start_date": "2026-02-01",
                "blocks": [
                    {"id": 0, "hours": 112.0},
                    {"id": 1, "hours": 280.0},
                ],
            },
        ]
    }
    if tree:
        stages_data["policy_graph"] = _tree_policy_graph()
    _write_json(case / "stages.json", stages_data)

    _write_json(case / "config.json", {"num_scenarios": 2, "num_stages": 2})

    _write_json(
        case / "system" / "hydros.json",
        {
            "hydros": [
                hydro_with_group(
                    0,
                    0,
                    name="HYDRO_A",
                    reservoir={"max_storage_hm3": 5000.0, "min_storage_hm3": 100.0},
                    max_generation_mw=1000.0,
                    max_turbined_m3s=12000.0,
                )
            ]
        },
    )
    write_hydro_productivity(case, {0: 0.08})
    _write_json(case / "system" / "buses.json", {"buses": [{"id": 0, "name": "SE"}]})
    _write_json(
        case / "system" / "thermals.json",
        {
            "thermals": [
                {
                    "id": 0,
                    "name": "GAS_A",
                    "bus_id": 0,
                    "cost_per_mwh": 200.0,
                    "generation": {"min_mw": 0.0, "max_mw": 300.0},
                }
            ]
        },
    )
    _write_json(case / "system" / "lines.json", {"lines": []})
    _write_json(
        case / "system" / "non_controllable_sources.json",
        {"non_controllable_sources": [{"id": 0, "name": "WIND_A", "bus_id": 0}]},
    )

    (case / "scenarios").mkdir(parents=True, exist_ok=True)
    load_stats_table = pa.table(
        {
            "bus_id": pa.array([0, 0], type=pa.int32()),
            "stage_id": pa.array([0, 1], type=pa.int32()),
            "mean_mw": pa.array([50000.0, 48000.0], type=pa.float64()),
            "std_mw": pa.array([0.0, 0.0], type=pa.float64()),
        }
    )
    pq.write_table(load_stats_table, case / "scenarios" / "load_seasonal_stats.parquet")
    _write_json(
        case / "scenarios" / "load_factors.json",
        {
            "load_factors": [
                {
                    "bus_id": 0,
                    "stage_id": 0,
                    "block_factors": [
                        {"block_id": 0, "factor": 1.05},
                        {"block_id": 1, "factor": 0.95},
                    ],
                },
                {
                    "bus_id": 0,
                    "stage_id": 1,
                    "block_factors": [
                        {"block_id": 0, "factor": 1.03},
                        {"block_id": 1, "factor": 0.97},
                    ],
                },
            ]
        },
    )

    conv_dir = case / "output" / "training"
    conv_dir.mkdir(parents=True)
    conv_table = pa.table(
        {
            "iteration": pa.array([1, 2], type=pa.int32()),
            "lower_bound": pa.array([1.0e9, 1.1e9], type=pa.float64()),
            "upper_bound": pa.array([1.5e9, 1.4e9], type=pa.float64()),
            "upper_bound_std": pa.array([1.0e7, 9.0e6], type=pa.float64()),
            "gap_percent": pa.array([33.3, 21.4], type=pa.float64()),
            "cuts_added": pa.array([10, 8], type=pa.int32()),
            "cuts_removed": pa.array([0, 0], type=pa.int32()),
            "cuts_active": pa.array([10, 18], type=pa.int64()),
            "time_forward_ms": pa.array([100, 90], type=pa.int64()),
            "time_backward_ms": pa.array([200, 180], type=pa.int64()),
            "time_total_ms": pa.array([300, 270], type=pa.int64()),
            "forward_passes": pa.array([5, 5], type=pa.int32()),
            "lp_solves": pa.array([100, 90], type=pa.int64()),
        }
    )
    pq.write_table(conv_table, conv_dir / "convergence.parquet")

    sim_base = case / "output" / "simulation"

    def _write_sim_parquet(entity: str, scenario_id: int, table: pa.Table) -> None:
        d = sim_base / entity / f"scenario_id={scenario_id:04d}"
        d.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, d / "data.parquet")

    hydro_table = pa.table(
        {
            "stage_id": pa.array([0, 1], type=pa.int32()),
            "block_id": pa.array([0, 0], type=pa.int32()),
            "hydro_id": pa.array([0, 0], type=pa.int32()),
            "generation_mw": pa.array([800.0, 750.0], type=pa.float64()),
            "generation_mwh": pa.array([96000.0, 84000.0], type=pa.float64()),
            "spillage_m3s": pa.array([0.0, 0.0], type=pa.float64()),
            "turbined_m3s": pa.array([10000.0, 9500.0], type=pa.float64()),
            "storage_final_hm3": pa.array([4500.0, 4600.0], type=pa.float64()),
            "storage_initial_hm3": pa.array([4400.0, 4500.0], type=pa.float64()),
            "inflow_m3s": pa.array([500.0, 480.0], type=pa.float64()),
            "outflow_m3s": pa.array([10000.0, 9500.0], type=pa.float64()),
            "incremental_inflow_m3s": pa.array([500.0, 480.0], type=pa.float64()),
            "water_value_per_hm3": pa.array([1.5, 1.4], type=pa.float64()),
            "spillage_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "evaporation_m3s": pa.array([0.0, 0.0], type=pa.float64()),
            "productivity_mw_per_m3s": pa.array([0.08, 0.08], type=pa.float64()),
            "storage_binding_code": pa.array([0, 0], type=pa.int8()),
            "operative_state_code": pa.array([1, 1], type=pa.int8()),
            "turbined_slack_m3s": pa.array([0.0, 0.0], type=pa.float64()),
            "outflow_slack_below_m3s": pa.array([0.0, 0.0], type=pa.float64()),
            "outflow_slack_above_m3s": pa.array([0.0, 0.0], type=pa.float64()),
            "generation_slack_mw": pa.array([0.0, 0.0], type=pa.float64()),
            "storage_violation_below_hm3": pa.array([0.0, 0.0], type=pa.float64()),
            "filling_target_violation_hm3": pa.array([0.0, 0.0], type=pa.float64()),
            "diverted_inflow_m3s": pa.array([0.0, 0.0], type=pa.float64()),
            "diverted_outflow_m3s": pa.array([0.0, 0.0], type=pa.float64()),
            "evaporation_violation_pos_m3s": pa.array([0.0, 0.0], type=pa.float64()),
            "evaporation_violation_neg_m3s": pa.array([0.0, 0.0], type=pa.float64()),
            "inflow_nonnegativity_slack_m3s": pa.array([0.0, 0.0], type=pa.float64()),
            "water_withdrawal_violation_pos_m3s": pa.array(
                [0.0, 0.0], type=pa.float64()
            ),
            "water_withdrawal_violation_neg_m3s": pa.array(
                [0.0, 0.0], type=pa.float64()
            ),
        }
    )
    generation = hydro_table.column("generation_mwh").to_pylist()
    for sid in (0, 1):
        scenario_generation = pa.array(
            [v * (1 + sid) for v in generation], type=pa.float64()
        )
        _write_sim_parquet(
            "hydros",
            sid,
            hydro_table.set_column(
                hydro_table.schema.get_field_index("generation_mwh"),
                "generation_mwh",
                scenario_generation,
            ),
        )
        _write_sim_parquet(
            "hydro_bus_generation",
            sid,
            pa.table(
                {
                    "stage_id": hydro_table.column("stage_id"),
                    "block_id": hydro_table.column("block_id"),
                    "hydro_id": hydro_table.column("hydro_id"),
                    "bus_id": pa.array([0, 0], type=pa.int32()),
                    "turbined_m3s": hydro_table.column("turbined_m3s"),
                    "generation_mw": hydro_table.column("generation_mw"),
                    "generation_mwh": scenario_generation,
                }
            ),
        )

    thermal_table = pa.table(
        {
            "stage_id": pa.array([0, 1], type=pa.int32()),
            "block_id": pa.array([0, 0], type=pa.int32()),
            "thermal_id": pa.array([0, 0], type=pa.int32()),
            "generation_mw": pa.array([200.0, 210.0], type=pa.float64()),
            "generation_mwh": pa.array([24000.0, 23520.0], type=pa.float64()),
            "generation_cost": pa.array([4.8e6, 4.7e6], type=pa.float64()),
            "is_gnl": pa.array([False, False]),
            "gnl_committed_mw": pa.array([0.0, 0.0], type=pa.float64()),
            "gnl_decision_mw": pa.array([0.0, 0.0], type=pa.float64()),
            "operative_state_code": pa.array([1, 1], type=pa.int8()),
        }
    )
    for sid in (0, 1):
        _write_sim_parquet("thermals", sid, thermal_table)

    ncs_table = pa.table(
        {
            "stage_id": pa.array([0, 1], type=pa.int32()),
            "block_id": pa.array([0, 0], type=pa.int32()),
            "non_controllable_id": pa.array([0, 0], type=pa.int32()),
            "generation_mw": pa.array([100.0, 90.0], type=pa.float64()),
            "generation_mwh": pa.array([12000.0, 10080.0], type=pa.float64()),
            "available_mw": pa.array([110.0, 100.0], type=pa.float64()),
            "curtailment_mw": pa.array([10.0, 10.0], type=pa.float64()),
            "curtailment_mwh": pa.array([1200.0, 1120.0], type=pa.float64()),
            "curtailment_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "operative_state_code": pa.array([1, 1], type=pa.int8()),
        }
    )
    for sid in (0, 1):
        _write_sim_parquet("non_controllables", sid, ncs_table)

    bus_table = pa.table(
        {
            "stage_id": pa.array([0, 1], type=pa.int32()),
            "block_id": pa.array([0, 0], type=pa.int32()),
            "bus_id": pa.array([0, 0], type=pa.int32()),
            "load_mw": pa.array([1000.0, 980.0], type=pa.float64()),
            "load_mwh": pa.array([120000.0, 109760.0], type=pa.float64()),
            "deficit_mw": pa.array([0.0, 0.0], type=pa.float64()),
            "deficit_mwh": pa.array([0.0, 0.0], type=pa.float64()),
            "excess_mw": pa.array([0.0, 0.0], type=pa.float64()),
            "excess_mwh": pa.array([0.0, 0.0], type=pa.float64()),
            "spot_price": pa.array([150.0, 145.0], type=pa.float64()),
        }
    )
    for sid in (0, 1):
        _write_sim_parquet("buses", sid, bus_table)

    exchange_table = pa.table(
        {
            "stage_id": pa.array([], type=pa.int32()),
            "block_id": pa.array([], type=pa.int32()),
            "line_id": pa.array([], type=pa.int32()),
            "direct_flow_mw": pa.array([], type=pa.float64()),
            "reverse_flow_mw": pa.array([], type=pa.float64()),
            "net_flow_mw": pa.array([], type=pa.float64()),
            "net_flow_mwh": pa.array([], type=pa.float64()),
            "losses_mw": pa.array([], type=pa.float64()),
            "losses_mwh": pa.array([], type=pa.float64()),
            "exchange_cost": pa.array([], type=pa.float64()),
        }
    )
    for sid in (0, 1):
        _write_sim_parquet("exchanges", sid, exchange_table)

    cost_table = pa.table(
        {
            "stage_id": pa.array([0, 1], type=pa.int32()),
            "block_id": pa.array([None, None], type=pa.int32()),
            "total_cost": pa.array([5.0e9, 4.8e9], type=pa.float64()),
            "immediate_cost": pa.array([5.0e8, 4.8e8], type=pa.float64()),
            "future_cost": pa.array([4.5e9, 4.32e9], type=pa.float64()),
            "discount_factor": pa.array([1.0, 0.99], type=pa.float64()),
            "thermal_cost": pa.array([4.8e6, 4.7e6], type=pa.float64()),
            "contract_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "deficit_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "excess_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "storage_violation_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "filling_target_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "hydro_violation_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "outflow_violation_below_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "outflow_violation_above_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "turbined_violation_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "generation_violation_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "evaporation_violation_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "withdrawal_violation_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "inflow_penalty_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "generic_violation_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "spillage_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "turbined_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "curtailment_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "exchange_cost": pa.array([0.0, 0.0], type=pa.float64()),
            "pumping_cost": pa.array([0.0, 0.0], type=pa.float64()),
        }
    )
    for sid in (0, 1):
        _write_sim_parquet("costs", sid, cost_table)

    _write_scenario_summary(case, _TREE_PROBABILITIES if tree else (None, None))
    return case


@pytest.mark.parametrize("tree", [True, False])
def test_build_full_case_fixture_is_valid(tmp_path: Path, tree: bool) -> None:
    """Guards the fixture itself: ``build_dashboard()`` renders every tab
    whether the scenarios are sampled or enumerated with probabilities,
    independent of the CLI layer."""
    from novomodelo_bridge.dashboard import build_dashboard

    case_dir = _build_full_case(tmp_path, tree=tree)
    output_path = tmp_path / "dashboard.html"

    build_dashboard(case_dir, output_path)

    assert "failed to render" not in output_path.read_text(encoding="utf-8")


def test_dashboard_data_reads_the_plant_bounds_of_the_case(tmp_path: Path) -> None:
    data = DashboardData.load(_build_full_case(tmp_path, tree=False))

    hydro = data.plant_bounds.hydro.filter(pl.col("entity_id") == 0).sort("stage_id")
    assert hydro["max_storage_hm3"].to_list() == [5000.0, 5000.0]
    assert hydro["max_generation_mw"].to_list() == [1000.0, 1000.0]
    thermal = data.plant_bounds.thermal.filter(pl.col("entity_id") == 0)
    assert thermal["max_generation_mw"].to_list() == [300.0, 300.0]


class TestPumpedFlows:
    def test_dashboard_data_attaches_the_pumped_flow_of_the_case(
        self, tmp_path: Path
    ) -> None:
        case_dir = _build_full_case(tmp_path, tree=False)
        _write_json(
            case_dir / "system" / "pumping_stations.json",
            {
                "pumping_stations": [
                    {"id": 0, "source_hydro_id": 0, "destination_hydro_id": 5}
                ]
            },
        )
        for scenario_id in (0, 1):
            _write_partition(
                case_dir,
                "pumping_stations",
                scenario_id,
                {
                    "stage_id": pa.array([0], type=pa.int32()),
                    "block_id": pa.array([0], type=pa.int32()),
                    "pumping_station_id": pa.array([0], type=pa.int32()),
                    "pumped_flow_m3s": pa.array([4.0], type=pa.float64()),
                },
            )

        data = DashboardData.load(case_dir)

        rows = (
            data.hydros_lf.filter(pl.col("hydro_id") == 0)
            .sort("scenario_id", "stage_id")
            .select("scenario_id", "stage_id", "pumped_out_m3s", "pumped_in_m3s")
            .collect()
            .rows()
        )
        assert rows == [
            (0, 0, 4.0, 0.0),
            (0, 1, 0.0, 0.0),
            (1, 0, 4.0, 0.0),
            (1, 1, 0.0, 0.0),
        ]
        assert data.simulation.hydros_lf is data.hydros_lf


_LAGGED_STAGES: list[dict[str, Any]] = [
    {"id": 0, "start_date": "2026-02-01", "end_date": "2026-02-08", "hours": 168.0},
    {"id": 1, "start_date": "2026-02-08", "end_date": "2026-03-02", "hours": 528.0},
]
_LAGGED_PLANTS: list[dict[str, Any]] = [
    {"id": 0, "downstream_id": 1, "travel_time_hours": 360},
    {"id": 1},
]
_PAST_OUTFLOW = {
    "start_date": "2026-01-01",
    "end_date": "2026-02-01",
    "value_m3s": 50.0,
}


def _write_lagged_case(
    tmp_path: Path, *, last_end_date: bool = True, past_outflows: bool = True
) -> Path:
    """Plants 0 and 1 over two one-block stages, plant 0 flowing into plant 1
    across a travel time, with the simulated flows of two scenarios; scenario 1
    doubles plant 0's inflow and outflow. *last_end_date* False leaves the last
    stage undated at its end, *past_outflows* False writes no
    ``boundary_conditions.json``.
    """
    case_dir = tmp_path / "lagged_case"
    stages = [
        {
            "id": stage["id"],
            "start_date": stage["start_date"],
            "end_date": stage["end_date"],
            "blocks": [{"id": 0, "hours": stage["hours"]}],
        }
        for stage in _LAGGED_STAGES
    ]
    if not last_end_date:
        del stages[-1]["end_date"]
    _write_json(case_dir / "stages.json", {"stages": stages})
    _write_json(
        case_dir / "system" / "hydros.json",
        {
            "hydros": [
                hydro_with_group(0, 0, downstream_id=1, travel_time_hours=360),
                hydro_with_group(1, 0),
            ]
        },
    )
    if past_outflows:
        _write_json(
            case_dir / "boundary_conditions.json",
            {"hydros": [{"hydro_id": 0, "past_defluences": [_PAST_OUTFLOW]}]},
        )
    for scenario_id in (0, 1):
        scale = 1.0 + scenario_id
        _write_partition(
            case_dir,
            "hydros",
            scenario_id,
            {
                "stage_id": pa.array([0, 0, 1, 1], type=pa.int32()),
                "block_id": pa.array([0, 0, 0, 0], type=pa.int32()),
                "hydro_id": pa.array([0, 1, 0, 1], type=pa.int32()),
                "incremental_inflow_m3s": pa.array(
                    [100.0 * scale, 10.0, 100.0 * scale, 10.0], type=pa.float64()
                ),
                "inflow_nonnegativity_slack_m3s": pa.array(
                    [0.0] * 4, type=pa.float64()
                ),
                "diverted_inflow_m3s": pa.array([0.0] * 4, type=pa.float64()),
                "outflow_m3s": pa.array(
                    [100.0 * scale, 0.0, 80.0 * scale, 0.0], type=pa.float64()
                ),
            },
        )
    return case_dir


def _total_inflows(frame: pl.LazyFrame) -> dict[tuple[int, int, int], float | None]:
    rows = (
        frame.select("scenario_id", "stage_id", "hydro_id", "total_inflow_m3s")
        .collect()
        .rows()
    )
    return {(scenario, stage, hydro): value for scenario, stage, hydro, value in rows}


class TestTotalInflow:
    def test_dashboard_data_attaches_the_total_inflow_of_each_plant(
        self, tmp_path: Path
    ) -> None:
        data = DashboardData.load(_build_full_case(tmp_path, tree=False))

        assert _total_inflows(data.simulation.hydros_lf) == pytest.approx(
            {(0, 0, 0): 500.0, (0, 1, 0): 480.0, (1, 0, 0): 500.0, (1, 1, 0): 480.0}
        )

    def test_an_unusable_config_attaches_no_total_inflow(self, tmp_path: Path) -> None:
        case_dir = _build_full_case(tmp_path, tree=False)
        (case_dir / "config.json").write_text(_NOT_JSON, encoding="utf-8")

        with dx.collect():
            data = DashboardData.load(case_dir)

        columns = data.simulation.hydros_lf.collect_schema().names()
        assert "total_inflow_m3s" not in columns

    def test_a_plant_below_a_travel_time_counts_the_past_outflows(
        self, tmp_path: Path
    ) -> None:
        case_dir = _write_lagged_case(tmp_path)

        with dx.collect() as found:
            data = DashboardData.load(case_dir)

        rows = pl.scan_parquet(
            str(case_dir / "output" / "simulation" / "hydros" / "**" / "*.parquet"),
            hive_partitioning=True,
        )
        expected = plant_total_inflow(
            rows,
            pl.DataFrame(
                {
                    "stage_id": [stage["id"] for stage in _LAGGED_STAGES],
                    "block_id": [0, 0],
                    "hours": [stage["hours"] for stage in _LAGGED_STAGES],
                }
            ),
            _LAGGED_PLANTS,
            inflow_method="truncation_with_penalty",
            stages=_LAGGED_STAGES,
            past_defluences={0: [_PAST_OUTFLOW]},
        )
        totals = _total_inflows(data.simulation.hydros_lf)
        assert totals == pytest.approx(_total_inflows(expected))
        assert totals[(0, 0, 1)] == pytest.approx(60.0)
        assert [
            d.title
            for d in found
            if d.title.startswith(("stages.json", "boundary_conditions.json"))
        ] == []

    def test_a_run_with_the_stage_row_shows_the_written_total_inflow(
        self, tmp_path: Path
    ) -> None:
        case_dir = _write_lagged_case(
            tmp_path, last_end_date=False, past_outflows=False
        )
        stages = json.loads((case_dir / "stages.json").read_text(encoding="utf-8"))
        for stage in stages["stages"]:
            stage["blocks"] = [{"id": 0, "hours": 100.0}, {"id": 1, "hours": 300.0}]
        _write_json(case_dir / "stages.json", stages)
        (case_dir / "config.json").write_text(_NOT_JSON, encoding="utf-8")
        rows = [
            {
                "stage_id": stage,
                "block_id": block,
                "hydro_id": hydro,
                "total_inflow_m3s": flow,
            }
            for stage in (0, 1)
            for hydro in (0, 1)
            for block, flow in ((None, None), (0, 40.0), (1, 48.0))
        ]
        for scenario_id in (0, 1):
            _write_partition(
                case_dir,
                "hydros",
                scenario_id,
                {
                    "stage_id": pa.array([r["stage_id"] for r in rows], pa.int32()),
                    "block_id": pa.array([r["block_id"] for r in rows], pa.int32()),
                    "hydro_id": pa.array([r["hydro_id"] for r in rows], pa.int32()),
                    "total_inflow_m3s": pa.array(
                        [r["total_inflow_m3s"] for r in rows], pa.float64()
                    ),
                },
            )

        with dx.collect() as found:
            data = DashboardData.load(case_dir)

        totals = data.simulation.hydros_lf.select("total_inflow_m3s").collect()
        assert totals["total_inflow_m3s"].to_list() == pytest.approx([46.0] * 24)
        assert [
            d.title
            for d in found
            if d.title.startswith(("stages.json", "boundary_conditions.json"))
        ] == []

    def test_a_run_with_stage_rows_and_inflow_m3s_derives_the_total_inflow(
        self, tmp_path: Path
    ) -> None:
        case_dir = _write_lagged_case(tmp_path, past_outflows=False)
        stages = json.loads((case_dir / "stages.json").read_text(encoding="utf-8"))
        for stage in stages["stages"]:
            stage["blocks"] = [{"id": 0, "hours": 100.0}, {"id": 1, "hours": 300.0}]
        _write_json(case_dir / "stages.json", stages)
        rows = [
            {"stage_id": stage, "block_id": block, "hydro_id": hydro, "flow": flow}
            for stage in (0, 1)
            for hydro in (0, 1)
            for block, flow in ((None, None), (0, 20.0), (1, 28.0))
        ]
        zeros = [0.0 if row["block_id"] is not None else None for row in rows]
        for scenario_id in (0, 1):
            _write_partition(
                case_dir,
                "hydros",
                scenario_id,
                {
                    "stage_id": pa.array([r["stage_id"] for r in rows], pa.int32()),
                    "block_id": pa.array([r["block_id"] for r in rows], pa.int32()),
                    "hydro_id": pa.array([r["hydro_id"] for r in rows], pa.int32()),
                    "inflow_m3s": pa.array([r["flow"] for r in rows], pa.float64()),
                    "incremental_inflow_m3s": pa.array(
                        [r["flow"] for r in rows], pa.float64()
                    ),
                    "inflow_nonnegativity_slack_m3s": pa.array(zeros, pa.float64()),
                    "diverted_inflow_m3s": pa.array(zeros, pa.float64()),
                    "outflow_m3s": pa.array(zeros, pa.float64()),
                },
            )

        data = DashboardData.load(case_dir)

        totals = _total_inflows(data.simulation.hydros_lf)
        assert [totals[(0, stage, 0)] for stage in (0, 1)] == pytest.approx([26.0] * 2)

    def test_a_stage_without_an_end_date_leaves_the_plants_below_a_travel_time_null_and_warns(
        self, tmp_path: Path
    ) -> None:
        case_dir = _write_lagged_case(tmp_path, last_end_date=False)

        with dx.collect() as found:
            data = DashboardData.load(case_dir)

        totals = _total_inflows(data.simulation.hydros_lf)
        assert {key: value for key, value in totals.items() if key[2] == 1} == {
            (0, 0, 1): None,
            (0, 1, 1): None,
            (1, 0, 1): None,
            (1, 1, 1): None,
        }
        assert totals[(0, 0, 0)] == pytest.approx(100.0)
        assert totals[(1, 1, 0)] == pytest.approx(200.0)
        unreadable = [d for d in found if d.code == "report-file-unreadable"]
        assert [d.title for d in unreadable] == ["stages.json could not be read"]
        assert (
            "shows no total inflow for a plant below a travel time"
            in unreadable[0].summary
        )

    def test_a_stage_before_the_study_needs_no_dates_for_the_plants_below_a_travel_time(
        self, tmp_path: Path
    ) -> None:
        case_dir = _write_lagged_case(tmp_path)
        stages = json.loads((case_dir / "stages.json").read_text(encoding="utf-8"))
        stages["stages"].insert(0, {"id": -1, "blocks": [{"id": 0, "hours": 24.0}]})
        _write_json(case_dir / "stages.json", stages)

        with dx.collect() as found:
            data = DashboardData.load(case_dir)

        totals = _total_inflows(data.simulation.hydros_lf)
        assert totals[(0, 0, 1)] == pytest.approx(60.0)
        assert [d for d in found if d.code == "report-file-unreadable"] == []

    def test_a_row_of_a_stage_without_block_hours_keeps_a_null_total_inflow(
        self, tmp_path: Path
    ) -> None:
        case_dir = _write_lagged_case(tmp_path)
        rows = pl.scan_parquet(
            str(case_dir / "output" / "simulation" / "hydros" / "**" / "*.parquet"),
            hive_partitioning=True,
        )
        undated = rows.filter(pl.col("stage_id") == 1).with_columns(
            stage_id=pl.lit(7, pl.Int32)
        )

        result = _with_total_inflow(
            pl.concat([rows, undated]),
            load_hydro_flow_inputs(case_dir, rows, load_temporal_context(case_dir)),
        )

        totals = _total_inflows(result)
        assert len(totals) == 12
        assert totals[(0, 7, 0)] is None
        assert totals[(1, 7, 1)] is None
        assert totals[(0, 0, 1)] == pytest.approx(60.0)

    def test_an_absent_boundary_conditions_file_is_a_note_only_with_a_travel_time(
        self, tmp_path: Path
    ) -> None:
        with dx.collect() as found:
            DashboardData.load(_build_full_case(tmp_path, tree=False))
        assert [d for d in found if "boundary_conditions" in d.title] == []

        with dx.collect() as found:
            data = DashboardData.load(_write_lagged_case(tmp_path, past_outflows=False))

        notes = [d for d in found if "boundary_conditions" in d.title]
        assert [(d.code, d.title) for d in notes] == [
            ("report-file-missing", "boundary_conditions.json not found")
        ]
        totals = _total_inflows(data.simulation.hydros_lf)
        assert totals[(0, 0, 1)] == pytest.approx(10.0)


def _write_hydro_bounds(case_dir: Path, rows: Sequence[tuple[int, int, float]]) -> None:
    """The stage-level withdrawal targets of ``constraints/hydro_bounds.parquet``,
    as (hydro, stage, target m³/s)."""
    (case_dir / "constraints").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "hydro_id": pa.array([r[0] for r in rows], type=pa.int32()),
                "stage_id": pa.array([r[1] for r in rows], type=pa.int32()),
                "block_id": pa.array([None] * len(rows), type=pa.int32()),
                "water_withdrawal_m3s": pa.array(
                    [r[2] for r in rows], type=pa.float64()
                ),
            }
        ),
        case_dir / "constraints" / "hydro_bounds.parquet",
    )


def _write_withdrawal_case(tmp_path: Path, plant_0: Mapping[str, Any]) -> Path:
    """Plants 0 -> 1 over stages 0 and 1, withdrawing 2.0 and 3.0 m³/s at both;
    *plant_0* adds the keys of ``hydros.json`` that make plant 0 pre-filling."""
    case_dir = tmp_path / "withdrawal_case"
    _write_json(
        case_dir / "system" / "hydros.json",
        {
            "hydros": [
                hydro_with_group(0, 0, downstream_id=1, **plant_0),
                hydro_with_group(1, 0),
            ]
        },
    )
    _write_hydro_bounds(case_dir, [(0, 0, 2.0), (1, 0, 3.0), (0, 1, 2.0), (1, 1, 3.0)])
    return case_dir


_WITHDRAWAL_ROW_KEYS = {
    "scenario_id": [0] * 4,
    "stage_id": [0, 0, 1, 1],
    "block_id": [0] * 4,
    "hydro_id": [0, 1, 0, 1],
}
# Plant 1 could not withdraw 0.25 m³/s at stage 0 and withdrew 0.5 m³/s too much.
_WITHDRAWAL_SLACKS = {
    "water_withdrawal_violation_pos_m3s": [0.0, 0.5, 0.0, 0.0],
    "water_withdrawal_violation_neg_m3s": [0.0, 0.25, 0.0, 0.0],
}


def _withdrawal_rows(**columns: list[float]) -> pl.LazyFrame:
    return pl.LazyFrame(
        {**_WITHDRAWAL_ROW_KEYS, **columns},
        schema_overrides={key: pl.Int32 for key in _WITHDRAWAL_ROW_KEYS},
    )


def _withdrawals(frame: pl.LazyFrame) -> dict[tuple[int, int], float | None]:
    rows = frame.select("stage_id", "hydro_id", "withdrawal_m3s").collect().rows()
    return {(stage, hydro): value for stage, hydro, value in rows}


def _realized_withdrawal(case_dir: Path, rows: pl.LazyFrame) -> pl.LazyFrame:
    plants = read_novomodelo_hydros(case_dir / "output")
    targets = _effective_withdrawal_targets(case_dir, plants, rows.collect_schema())
    return _with_realized_withdrawal(rows, targets)


class TestRealizedWithdrawal:
    @pytest.mark.parametrize(
        ("plant_0", "expected"),
        [
            pytest.param(
                {"filling": {"start_stage_id": 1}},
                {(0, 0): 0.0, (1, 0): 2.0, (0, 1): 5.25, (1, 1): 3.0},
                id="newave-filling-start",
            ),
            pytest.param(
                {"entry_stage_id": 5},
                {(0, 0): 0.0, (1, 0): 0.0, (0, 1): 5.25, (1, 1): 5.0},
                id="decomp-entry-past-the-horizon",
            ),
        ],
    )
    def test_the_realized_withdrawal_counts_the_routed_targets(
        self,
        tmp_path: Path,
        plant_0: dict[str, Any],
        expected: dict[tuple[int, int], float],
    ) -> None:
        case_dir = _write_withdrawal_case(tmp_path, plant_0)

        result = _realized_withdrawal(case_dir, _withdrawal_rows(**_WITHDRAWAL_SLACKS))

        assert isinstance(result, pl.LazyFrame)
        assert _withdrawals(result) == expected

    def test_the_evaporation_stays_the_scheduled_one(self, tmp_path: Path) -> None:
        case_dir = _write_withdrawal_case(tmp_path, {})
        rows = _withdrawal_rows(
            **_WITHDRAWAL_SLACKS,
            evaporation_m3s=[1.0] * 4,
            evaporation_violation_pos_m3s=[0.3] * 4,
            evaporation_violation_neg_m3s=[0.1] * 4,
        )

        result = _realized_withdrawal(case_dir, rows).collect()

        assert "withdrawal_m3s" in result.columns
        assert result["evaporation_m3s"].to_list() == [1.0] * 4

    def test_a_case_without_the_withdrawal_slacks_gets_no_column(
        self, tmp_path: Path
    ) -> None:
        case_dir = _write_withdrawal_case(tmp_path, {})
        rows = _withdrawal_rows(
            water_withdrawal_violation_pos_m3s=_WITHDRAWAL_SLACKS[
                "water_withdrawal_violation_pos_m3s"
            ]
        )

        result = _realized_withdrawal(case_dir, rows)

        assert "withdrawal_m3s" not in result.collect_schema().names()

    def test_dashboard_data_attaches_the_realized_withdrawal_of_each_plant(
        self, tmp_path: Path
    ) -> None:
        case_dir = _build_full_case(tmp_path, tree=False)
        _write_hydro_bounds(case_dir, [(0, 0, 4.0), (0, 1, 5.0)])

        data = DashboardData.load(case_dir)

        rows = (
            data.simulation.hydros_lf.select(
                "scenario_id", "stage_id", "withdrawal_m3s"
            )
            .collect()
            .rows()
        )
        assert sorted(rows) == [(0, 0, 4.0), (0, 1, 5.0), (1, 0, 4.0), (1, 1, 5.0)]


def test_the_realized_withdrawal_is_equal_in_both_layouts(tmp_path: Path) -> None:
    case_dir = _write_withdrawal_case(tmp_path, {})
    old = [
        {
            "scenario_id": 0,
            "stage_id": 0,
            "hydro_id": hydro,
            "block_id": block,
            "water_withdrawal_violation_pos_m3s": 0.0,
            "water_withdrawal_violation_neg_m3s": 0.5 if hydro == 0 else 0.0,
        }
        for hydro in (0, 1)
        for block in (0, 1)
    ]
    keys = {
        key: pl.Int32 for key in ("scenario_id", "stage_id", "hydro_id", "block_id")
    }
    layouts = {
        "old": pl.LazyFrame(old, schema_overrides=keys),
        "new": pl.LazyFrame(
            to_stage_row_layout(old, "parallel"),
            schema_overrides=keys,
            infer_schema_length=None,
        ),
    }

    realized = {
        name: _realized_withdrawal(case_dir, rows) for name, rows in layouts.items()
    }

    per_stage = {
        name: stage_level_rows(rows, "hydro_id", ["withdrawal_m3s"]).collect()
        for name, rows in realized.items()
    }
    assert per_stage["old"]["withdrawal_m3s"].to_list() == [1.5, 3.0]
    assert per_stage["new"].equals(per_stage["old"])
    on_blocks = realized["new"].filter(pl.col("block_id").is_not_null()).collect()
    assert on_blocks["withdrawal_m3s"].null_count() == on_blocks.height


class TestScenarioWeights:
    """A run that enumerates its leaf paths weighs each scenario by its
    probability; a sampled run weighs them the same."""

    def test_enumerated_run_loads_each_scenario_probability(
        self, tmp_path: Path
    ) -> None:
        data = DashboardData.load(_build_full_case(tmp_path, tree=True))

        probabilities = data.scenario_weights.probabilities
        assert probabilities is not None
        assert dict(probabilities.iter_rows()) == dict(enumerate(_TREE_PROBABILITIES))

    def test_sampled_run_weighs_scenarios_the_same(self, tmp_path: Path) -> None:
        data = DashboardData.load(_build_full_case(tmp_path, tree=False))

        assert data.scenario_weights.uniform

    def test_expected_generation_uses_the_probabilities(self, tmp_path: Path) -> None:
        from novomodelo_bridge.dashboard.tabs.overview import _compute_gen_gwh

        data = DashboardData.load(_build_full_case(tmp_path, tree=True))

        # 180 GWh in scenario 0 and 360 GWh in scenario 1; uniform gives 270.
        assert _compute_gen_gwh(data.hydros_lf, data.scenario_weights) == pytest.approx(
            0.25 * 180.0 + 0.75 * 360.0
        )

    def test_dashboard_exits_1_when_only_some_scenarios_have_a_probability(
        self, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.cli import app

        case_dir = _build_full_case(tmp_path, tree=True)
        _write_scenario_summary(case_dir, [0.5, None])

        result = CliRunner().invoke(
            app,
            [
                "dashboard",
                str(case_dir),
                "--output",
                str(tmp_path / "dashboard.html"),
                "--json",
            ],
        )

        assert result.exit_code == 1, result.output
        document = json.loads(result.stdout)
        assert document["status"] == "error"
        assert "1 of 2 scenarios have no probability" in json.dumps(document)


# ---------------------------------------------------------------------------
# DashboardData sub-struct hold + flat-field shim consistency
# ---------------------------------------------------------------------------


def _build_training_only_case(tmp_path: Path) -> Path:
    """``stages.json`` and ``output/training/convergence.parquet`` and nothing
    else -- every other loader degrades to an empty structure on a missing
    optional file, so this reproduces a training-only case without a
    ``output/simulation/`` tree at all.
    """
    case = tmp_path / "training_only_case"
    case.mkdir()

    _write_json(
        case / "stages.json",
        {
            "stages": [
                {"id": 0, "blocks": [{"id": 0, "hours": 730.0}]},
                {"id": 1, "blocks": [{"id": 0, "hours": 730.0}]},
                {"id": 2, "blocks": [{"id": 0, "hours": 730.0}]},
            ]
        },
    )

    conv_dir = case / "output" / "training"
    conv_dir.mkdir(parents=True)
    conv_table = pa.table(
        {
            "iteration": pa.array([1], type=pa.int32()),
            "lower_bound": pa.array([1.0e9], type=pa.float64()),
            "upper_bound": pa.array([1.2e9], type=pa.float64()),
            "upper_bound_std": pa.array([1.0e7], type=pa.float64()),
            "gap_percent": pa.array([16.7], type=pa.float64()),
            "cuts_added": pa.array([10], type=pa.int32()),
            "cuts_removed": pa.array([0], type=pa.int32()),
            "cuts_active": pa.array([10], type=pa.int64()),
            "time_forward_ms": pa.array([100], type=pa.int64()),
            "time_backward_ms": pa.array([200], type=pa.int64()),
            "time_total_ms": pa.array([300], type=pa.int64()),
            "forward_passes": pa.array([5], type=pa.int32()),
            "lp_solves": pa.array([50], type=pa.int64()),
        }
    )
    pq.write_table(conv_table, conv_dir / "convergence.parquet")
    return case


_SIMULATION_METADATA = {
    "software_version": "9.9.9",
    "started_at": "2026-01-02T03:04:05Z",
    "duration_seconds": 5.9,
    "scenarios": {"total": 2, "completed": 2, "failed": 0},
}


def _build_simulation_only_case(tmp_path: Path) -> Path:
    """The full case as novomodelo leaves it when training is disabled and the
    policy is loaded from a stored checkpoint: no ``convergence.parquet``,
    and the run's metadata under ``output/simulation/`` only."""
    case = _build_full_case(tmp_path, tree=False)
    (case / "output" / "training" / "convergence.parquet").unlink()
    _write_json(case / "output" / "simulation" / "metadata.json", _SIMULATION_METADATA)
    return case


def _add_oversized_solver_sim(case_dir: Path, *, n_rows: int, completed: int) -> None:
    """Write a ``solver/iterations.parquet`` with *n_rows* rows plus a
    ``metadata.json`` recording fewer *completed* scenarios, so
    ``DashboardData.load`` must head-filter ``solver_sim`` down to
    *completed* rows (*n_rows* > *completed* is the caller's job to ensure).
    """
    solver_dir = case_dir / "output" / "simulation" / "solver"
    solver_dir.mkdir(parents=True, exist_ok=True)
    solver_table = pa.table(
        {
            "iteration": pa.array(list(range(1, n_rows + 1)), type=pa.int32()),
            "solve_time_ms": pa.array([10.0] * n_rows, type=pa.float64()),
            "lp_solves": pa.array([1] * n_rows, type=pa.int64()),
        }
    )
    pq.write_table(solver_table, solver_dir / "iterations.parquet")
    _write_json(
        case_dir / "output" / "simulation" / "metadata.json",
        {"scenarios": {"total": n_rows, "completed": completed, "failed": 0}},
    )


_RANGE_SCENARIOS = (0, 1, 2, 3)


def _write_range_case(tmp_path: Path) -> Path:
    """:func:`_write_lagged_case` over four scenarios whose flows all differ, with
    a third plant below plant 1, pre-filling at stage 0, a station pumping from
    plant 1 to plant 2, and the withdrawal targets and slacks."""
    case_dir = _write_lagged_case(tmp_path)
    _write_json(
        case_dir / "system" / "hydros.json",
        {
            "hydros": [
                hydro_with_group(0, 0, downstream_id=1, travel_time_hours=360),
                hydro_with_group(1, 0, downstream_id=2, filling={"start_stage_id": 1}),
                hydro_with_group(2, 0),
            ]
        },
    )
    _write_json(
        case_dir / "system" / "pumping_stations.json",
        {
            "pumping_stations": [
                {"id": 0, "source_hydro_id": 1, "destination_hydro_id": 2}
            ]
        },
    )
    _write_hydro_bounds(
        case_dir,
        [(hydro, stage, 2.0 + hydro) for hydro in (0, 1, 2) for stage in (0, 1)],
    )
    keys = {
        "stage_id": pa.array([0, 0, 0, 1, 1, 1], type=pa.int32()),
        "block_id": pa.array([0] * 6, type=pa.int32()),
        "hydro_id": pa.array([0, 1, 2] * 2, type=pa.int32()),
    }
    for scenario_id in _RANGE_SCENARIOS:
        flow = pa.array(
            [10.0 * (scenario_id + 1) + row for row in range(6)], type=pa.float64()
        )
        _write_partition(
            case_dir,
            "hydros",
            scenario_id,
            {
                **keys,
                "incremental_inflow_m3s": flow,
                "inflow_nonnegativity_slack_m3s": pa.array([0.5] * 6),
                "diverted_inflow_m3s": pa.array([0.0] * 6),
                "outflow_m3s": flow,
                "water_withdrawal_violation_pos_m3s": pa.array([0.0] * 6),
                "water_withdrawal_violation_neg_m3s": pa.array([0.25] * 6),
            },
        )
        _write_partition(
            case_dir,
            "pumping_stations",
            scenario_id,
            {
                "stage_id": pa.array([0, 1], type=pa.int32()),
                "block_id": pa.array([0, 0], type=pa.int32()),
                "pumping_station_id": pa.array([0, 0], type=pa.int32()),
                "pumped_flow_m3s": pa.array([1.0 + scenario_id, 2.0 + scenario_id]),
            },
        )
    return case_dir


def _derived_flows(
    case_dir: Path, data: DashboardData, scenarios: ScenarioRange
) -> pl.DataFrame:
    return (
        with_derived_hydro_flows(
            scan_entity(case_dir, "hydros", scenarios=scenarios),
            scan_entity(case_dir, "pumping_stations", scenarios=scenarios),
            data.hydro_flow_inputs,
        )
        .collect(engine="streaming")
        .sort("scenario_id", "stage_id", "block_id", "hydro_id")
    )


_RANGES = [
    ((None, None), [0, 1, 2, 3]),
    ((None, 1), [0]),
    ((1, 3), [1, 2]),
    ((3, None), [3]),
]


class TestScenarioRange:
    @pytest.mark.parametrize(("scenarios", "expected"), _RANGES)
    def test_a_scan_holds_the_scenarios_from_the_first_bound_up_to_the_second(
        self, tmp_path: Path, scenarios: ScenarioRange, expected: list[int]
    ) -> None:
        lf = scan_entity(_write_range_case(tmp_path), "hydros", scenarios=scenarios)

        ids = lf.select(pl.col("scenario_id").unique()).collect()["scenario_id"]
        assert sorted(ids) == expected

    def test_an_entity_without_output_is_an_empty_frame_over_any_range(
        self, tmp_path: Path
    ) -> None:
        lf = scan_entity(_write_range_case(tmp_path), "thermals", scenarios=(1, 3))

        assert lf.collect().is_empty()

    @pytest.mark.parametrize(("scenarios", "expected"), _RANGES)
    def test_the_derived_flows_of_a_range_equal_the_whole_case_over_it(
        self, tmp_path: Path, scenarios: ScenarioRange, expected: list[int]
    ) -> None:
        case_dir = _write_range_case(tmp_path)
        data = DashboardData.load(case_dir)

        batch = _derived_flows(case_dir, data, scenarios)

        whole = data.hydros_lf.collect().sort(
            "scenario_id", "stage_id", "block_id", "hydro_id"
        )
        in_range = whole.filter(pl.col("scenario_id").is_in(expected))
        assert {
            "pumped_out_m3s",
            "pumped_in_m3s",
            "total_inflow_m3s",
            "withdrawal_m3s",
        } <= set(batch.columns)
        assert_frame_equal(batch, in_range, rel_tol=1e-9, abs_tol=1e-9)

    def test_the_derived_flows_of_a_range_read_no_other_partition_and_no_case_file(
        self, tmp_path: Path
    ) -> None:
        case_dir = _write_range_case(tmp_path)
        data = DashboardData.load(case_dir)
        expected = _derived_flows(case_dir, data, (1, 3))
        # polars takes the schema from the first partition, so that one stays whole.
        for entity in ("hydros", "pumping_stations"):
            _partition(case_dir, entity, 3).write_bytes(b"not parquet")
        for path in (*case_dir.glob("*.json"), *case_dir.glob("system/*.json")):
            path.unlink()
        (case_dir / "constraints" / "hydro_bounds.parquet").unlink()

        with dx.collect() as found:
            batch = _derived_flows(case_dir, data, (1, 3))

        assert_frame_equal(batch, expected, rel_tol=1e-9, abs_tol=1e-9)
        assert found == []


class TestDashboardDataHoldsSubstructs:
    """``DashboardData`` holds the eight loader sub-structs verbatim and
    exposes the historical flat field surface via read-only shims."""

    def test_holds_eight_substructs(self) -> None:
        fields = {f.name for f in dataclasses.fields(DashboardData)}
        assert {
            "temporal",
            "entities",
            "simulation",
            "scenario",
            "performance",
            "stochastic",
            "metadata",
            "gc",
        } <= fields

    def test_shim_identity_matches_substruct_field(self, tmp_path: Path) -> None:
        case_dir = _build_full_case(tmp_path, tree=False)

        data = DashboardData.load(case_dir)

        assert data.stage_hours is data.temporal.stage_hours
        assert data.hydro_meta is data.entities.hydro_meta
        assert data.hydros_lf is data.simulation.hydros_lf
        assert data.noise_openings is data.stochastic.noise_openings

    def test_solver_sim_head_filter_has_one_source_of_truth(
        self, tmp_path: Path
    ) -> None:
        case_dir = _build_full_case(tmp_path, tree=False)
        _add_oversized_solver_sim(case_dir, n_rows=5, completed=2)

        data = DashboardData.load(case_dir)

        assert data.solver_sim is data.performance.solver_sim
        assert len(data.solver_sim) == 2

    def test_derived_fields_on_simulation_case(self, tmp_path: Path) -> None:
        case_dir = _build_full_case(tmp_path, tree=False)

        data = DashboardData.load(case_dir)

        assert data.training_available is True
        assert data.simulation_available is True
        assert data.n_scenarios == 2
        assert data.n_stages == 2
        assert data.case_name == case_dir.resolve().name

    def test_derived_fields_on_training_only_case(self, tmp_path: Path) -> None:
        case_dir = _build_training_only_case(tmp_path)

        data = DashboardData.load(case_dir)

        assert data.training_available is True
        assert data.simulation_available is False
        assert data.n_scenarios == 0
        assert data.n_stages == 3
        assert data.case_name == case_dir.resolve().name

    def test_empty_simulation_skeleton_loads_as_training_only(
        self, tmp_path: Path
    ) -> None:
        """novomodelo creates the ``output/simulation/`` tree even when the
        simulation is disabled."""
        case_dir = _build_training_only_case(tmp_path)
        sim_dir = case_dir / "output" / "simulation"
        for entity in (*_SIMULATION_ENTITIES, "violations/generic"):
            (sim_dir / entity).mkdir(parents=True)

        data = DashboardData.load(case_dir)

        assert data.simulation_available is False
        assert data.simulation.costs.empty
        assert data.simulation.gc_violations.empty


class TestSimulationOnlyCase:
    def test_loads_without_convergence(self, tmp_path: Path) -> None:
        case_dir = _build_simulation_only_case(tmp_path)

        data = DashboardData.load(case_dir)

        assert data.training_available is False
        assert data.simulation_available is True
        assert data.conv.empty
        assert data.n_scenarios == 2

    def test_run_metadata_falls_back_to_the_simulation_phase(
        self, tmp_path: Path
    ) -> None:
        case_dir = _build_simulation_only_case(tmp_path)

        data = DashboardData.load(case_dir)

        assert data.training_metadata == {}
        assert data.run_metadata == _SIMULATION_METADATA

    def test_run_metadata_prefers_the_training_phase(self, tmp_path: Path) -> None:
        case_dir = _build_full_case(tmp_path, tree=False)
        training_metadata = {"software_version": "1.2.3", "duration_seconds": 60.0}
        _write_json(
            case_dir / "output" / "training" / "metadata.json", training_metadata
        )
        _write_json(
            case_dir / "output" / "simulation" / "metadata.json", _SIMULATION_METADATA
        )

        data = DashboardData.load(case_dir)

        assert data.run_metadata == training_metadata

    def test_dashboard_command_builds_without_a_training_tab(
        self, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.cli import app

        case_dir = _build_simulation_only_case(tmp_path)
        output_path = tmp_path / "dashboard.html"

        result = CliRunner().invoke(
            app, ["dashboard", str(case_dir), "--output", str(output_path), "--json"]
        )

        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["status"] == "ok"
        html = output_path.read_text(encoding="utf-8")
        assert "showTab('tab-overview', this)" in html
        assert "showTab('tab-performance', this)" in html
        assert "showTab('tab-training', this)" not in html
        assert "Overview failed to render" not in html
        assert "Performance failed to render" not in html
        assert "9.9.9" in html


# ---------------------------------------------------------------------------
# Partial output/stochastic/ (present dir, one sibling file missing) degrade
# ---------------------------------------------------------------------------


def _add_partial_stochastic_dir(case_dir: Path) -> None:
    """Write ``output/stochastic/`` with every file present except
    ``inflow_ar_coefficients.parquet`` -- the no-PAR/DECOMP-shaped fit."""
    stochastic_dir = case_dir / "output" / "stochastic"
    stochastic_dir.mkdir(parents=True, exist_ok=True)

    seasonal_stats_table = pa.table(
        {
            "hydro_id": pa.array([0, 0], type=pa.int32()),
            "stage_id": pa.array([0, 1], type=pa.int32()),
            "mean_m3s": pa.array([500.0, 480.0], type=pa.float64()),
            "std_m3s": pa.array([50.0, 45.0], type=pa.float64()),
        }
    )
    pq.write_table(
        seasonal_stats_table, stochastic_dir / "inflow_seasonal_stats.parquet"
    )

    noise_table = pa.table(
        {
            "stage_id": pa.array([0, 0, 1, 1], type=pa.int32()),
            "value": pa.array([0.1, -0.2, 0.05, -0.1], type=pa.float64()),
        }
    )
    pq.write_table(noise_table, stochastic_dir / "noise_openings.parquet")

    _write_json(
        stochastic_dir / "fitting_report.json",
        {"hydros": {"0": {"selected_order": 1}}},
    )


class TestLoadStochasticDataPartialDirectory:
    """The four stochastic-loader reads degrade per-file like ``correlation.json``
    instead of raising ``FileNotFoundError`` when one sibling is absent."""

    def test_absent_ar_coefficients_degrades_without_raising(
        self, tmp_path: Path
    ) -> None:
        case_dir = _build_full_case(tmp_path, tree=False)
        _add_partial_stochastic_dir(case_dir)

        with dx.collect() as collected:
            data = DashboardData.load(case_dir)

        assert data.stochastic.fitted_inflow is not None
        assert data.stochastic.fitted_inflow.ar_coefficients is None
        assert data.stochastic_available is True
        stochastic_notes = [
            (d.code, d.severity, d.title)
            for d in collected
            if d.title.startswith("output/stochastic/")
        ]
        assert stochastic_notes == [
            (
                "report-file-missing",
                dx.Severity.INFO,
                "output/stochastic/inflow_ar_coefficients.parquet not found",
            ),
            (
                "report-file-missing",
                dx.Severity.INFO,
                "output/stochastic/correlation.json not found",
            ),
        ]

    def test_stochastic_tab_renders_on_partial_directory(self, tmp_path: Path) -> None:
        from novomodelo_bridge.dashboard.tabs import stochastic

        case_dir = _build_full_case(tmp_path, tree=False)
        _add_partial_stochastic_dir(case_dir)

        data = DashboardData.load(case_dir)
        html = stochastic.render(data)

        assert isinstance(html, str)
        assert html


def _fitted_correlation(matrix: list[list[float]]) -> dict[str, Any]:
    entities = [{"type": "inflow", "id": 0}, {"type": "inflow", "id": 1}]
    group = {"name": "all", "entities": entities, "matrix": matrix}
    return {
        "method": "cholesky",
        "profiles": {"default": {"correlation_groups": [group]}},
        "schedule": [],
    }


_FITTED_CORRELATION = _fitted_correlation([[1.0, 0.4], [0.4, 1.0]])


def _write_fitted_inflow_files(case_dir: Path) -> Path:
    stochastic_dir = case_dir / "output" / "stochastic"
    stochastic_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "hydro_id": [0, 0],
            "stage_id": [0, 1],
            "mean_m3s": [500.0, 480.0],
            "std_m3s": [50.0, 45.0],
        }
    ).write_parquet(stochastic_dir / "inflow_seasonal_stats.parquet")
    pl.DataFrame(
        {
            "hydro_id": [0, 0],
            "stage_id": [0, 1],
            "lag": [1, 1],
            "coefficient": [0.6, 0.5],
        }
    ).write_parquet(stochastic_dir / "inflow_ar_coefficients.parquet")
    pl.DataFrame(
        {
            "hydro_id": [0, 0],
            "stage_id": [0, 1],
            "annual_coefficient": [0.1, 0.2],
            "annual_mean_m3s": [900.0, 910.0],
            "annual_std_m3s": [90.0, 95.0],
        }
    ).write_parquet(stochastic_dir / "inflow_annual_component.parquet")
    _write_json(stochastic_dir / "correlation.json", _FITTED_CORRELATION)
    return stochastic_dir


def _spoil_fitted_inflow_files(stochastic_dir: Path) -> None:
    stats_path = stochastic_dir / "inflow_seasonal_stats.parquet"
    pl.read_parquet(stats_path).drop("std_m3s").write_parquet(stats_path)
    (stochastic_dir / "inflow_ar_coefficients.parquet").write_bytes(b"not parquet")
    _write_json(
        stochastic_dir / "correlation.json", _fitted_correlation([[1.0] * 3] * 3)
    )


class TestLoadStochasticDataFittedInflow:
    """The loader reads the fitted inflow files once, through the reader, and
    is the only emitter of what the reader finds unusable."""

    def test_fitted_inflow_unusable_files_warn_once_each_and_degrade(
        self, tmp_path: Path
    ) -> None:
        stochastic_dir = _write_fitted_inflow_files(tmp_path)
        _spoil_fitted_inflow_files(stochastic_dir)

        with dx.collect() as found:
            data = load_stochastic_data(tmp_path)

        unreadable = [d for d in found if d.code == "report-file-unreadable"]
        assert [(d.title, d.severity) for d in unreadable] == [
            (f"output/stochastic/{name} could not be read", dx.Severity.WARNING)
            for name in (
                "inflow_seasonal_stats.parquet",
                "inflow_ar_coefficients.parquet",
                "correlation.json",
            )
        ]
        assert [d.summary.split(", so ")[1] for d in unreadable] == [
            "the dashboard's Stochastic Model tab leaves out the fitted inflow "
            "statistics.",
            "the dashboard's Stochastic Model tab leaves out the fitted "
            "autoregressive coefficients.",
            "the dashboard's Stochastic Model tab leaves out the inflow correlation.",
        ]
        assert "Reason: no std_m3s column" in unreadable[0].notes
        assert data.fitted_inflow is not None
        assert data.fitted_inflow.ar_coefficients is None
        assert data.fitted_inflow.seasonal_stats is None
        assert data.fitted_inflow.correlation is None
        assert len(data.fitted_inflow.problems) == 3
        assert data.fitted_inflow.annual_component is not None

    def test_fitted_inflow_unusable_annual_component_warns_with_its_own_effect(
        self, tmp_path: Path
    ) -> None:
        stochastic_dir = _write_fitted_inflow_files(tmp_path)
        (stochastic_dir / "inflow_annual_component.parquet").write_bytes(b"x")

        with dx.collect() as found:
            data = load_stochastic_data(tmp_path)

        unreadable = [d for d in found if d.code == "report-file-unreadable"]
        assert [d.title for d in unreadable] == [
            "output/stochastic/inflow_annual_component.parquet could not be read"
        ]
        assert unreadable[0].summary.endswith(
            "leaves out the fitted annual inflow component."
        )
        assert data.fitted_inflow is not None
        assert data.fitted_inflow.annual_component is None
        assert data.fitted_inflow.seasonal_stats is not None

    def test_fitted_inflow_absent_annual_component_has_no_note(
        self, tmp_path: Path
    ) -> None:
        stochastic_dir = _write_fitted_inflow_files(tmp_path)
        (stochastic_dir / "inflow_annual_component.parquet").unlink()

        with dx.collect() as found:
            data = load_stochastic_data(tmp_path)

        assert not [
            d
            for d in found
            if "inflow_annual_component" in " ".join([d.title, d.summary, *d.notes])
        ]
        assert data.fitted_inflow is not None
        assert data.fitted_inflow.annual_component is None

    @pytest.mark.parametrize(
        "name",
        [
            "inflow_seasonal_stats.parquet",
            "inflow_ar_coefficients.parquet",
            "correlation.json",
        ],
    )
    def test_fitted_inflow_absent_file_keeps_its_missing_note(
        self, tmp_path: Path, name: str
    ) -> None:
        stochastic_dir = _write_fitted_inflow_files(tmp_path)
        (stochastic_dir / name).unlink()

        with dx.collect() as found:
            load_stochastic_data(tmp_path)

        assert [
            (d.code, d.severity, d.title)
            for d in found
            if f"output/stochastic/{name}" in d.title
        ] == [
            (
                "report-file-missing",
                dx.Severity.INFO,
                f"output/stochastic/{name} not found",
            )
        ]

    def test_fitted_inflow_frames_feed_the_fields_without_a_second_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_fitted_inflow_files(tmp_path)

        def fail(*args: object, **kwargs: object) -> None:
            raise AssertionError("pyarrow read a fitted inflow file")

        monkeypatch.setattr(pq, "read_table", fail)

        with dx.collect() as found:
            data = load_stochastic_data(tmp_path)

        fitted = data.fitted_inflow
        assert fitted is not None
        assert fitted.seasonal_stats is not None
        assert fitted.ar_coefficients is not None
        assert fitted.ar_coefficients["coefficient"].to_list() == [0.6, 0.5]
        assert fitted.correlation == _FITTED_CORRELATION
        assert fitted.problems == ()
        assert not [d for d in found if d.code == "report-file-unreadable"]

    def test_fitted_inflow_is_none_without_a_stochastic_directory(
        self, tmp_path: Path
    ) -> None:
        with dx.collect() as found:
            data = load_stochastic_data(tmp_path)

        assert data.available is False
        assert data.fitted_inflow is None
        assert list(found) == []


class TestDashboardBuildsWithoutNovomodelo:
    @pytest.mark.parametrize("tree", [False, True])
    def test_a_case_with_an_unreadable_policy_builds_without_importing_novomodelo(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree: bool
    ) -> None:
        from novomodelo_bridge.cli import app

        case_dir = _build_full_case(tmp_path, tree=tree)
        policy = case_dir / "output" / "policy"
        policy.mkdir(parents=True, exist_ok=True)
        (policy / "manifest.bin").write_bytes(b"not a policy checkpoint")
        output_path = case_dir / "d.html"
        imported: list[str] = []
        real_import = builtins.__import__

        def _recording_import(
            name: str,
            globals: Mapping[str, object] | None = None,
            locals: Mapping[str, object] | None = None,
            fromlist: Sequence[str] = (),
            level: int = 0,
        ) -> ModuleType:
            if level == 0 and (name == "novomodelo" or name.startswith("novomodelo.")):
                imported.append(name)
                raise ModuleNotFoundError(name)
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", _recording_import)
        monkeypatch.setitem(sys.modules, "novomodelo", None)
        result = CliRunner().invoke(
            app, ["dashboard", str(case_dir), "--json", "-o", str(output_path)]
        )

        assert imported == []
        assert result.exit_code == 0, result.output
        document = json.loads(result.stdout)
        assert document["status"] == "ok"
        assert "dashboard-tab-failed" not in [
            d["code"] for d in document["diagnostics"]
        ]
        assert "output/policy could not be read" not in [
            d["title"] for d in document["diagnostics"]
        ]
        assert output_path.is_file()


class TestCutSelectionPerStage:
    """novomodelo writes one ``cut_selection/iterations.parquet`` row per row pool;
    the dashboard sums the pools of a stage into one row."""

    @staticmethod
    def _frame() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "iteration": [3, 3, 3],
                "pool_id": [0, 1, 2],
                "stage_id": [1, 1, 2],
                "node_id": [4, 5, None],
                "cuts_in_pool": [10, 6, 8],
                "cuts_active_after": [7, 5, 8],
                "cuts_deactivated": [None, None, 2],
            }
        )

    def test_pools_of_a_stage_are_summed(self) -> None:
        result = _cut_selection_per_stage(self._frame())
        assert result["stage_id"].tolist() == [1, 2]
        assert result["cuts_in_pool"].tolist() == [16, 8]
        assert result["cuts_active_after"].tolist() == [12, 8]
        assert "pool_id" not in result.columns
        assert "node_id" not in result.columns

    def test_a_column_null_in_every_pool_stays_null(self) -> None:
        result = _cut_selection_per_stage(self._frame())
        assert pd.isna(result["cuts_deactivated"].iloc[0])
        assert result["cuts_deactivated"].iloc[1] == 2

    def test_an_empty_frame_is_returned_unchanged(self) -> None:
        frame = pd.DataFrame()
        assert _cut_selection_per_stage(frame) is frame


def test_the_generic_constraint_bounds_leave_out_a_conditional_rows_limits() -> None:
    echo = generic_constraint_echo(
        [
            (0, "RE_1", 0, None, "hydro_storage(id=0)", 1.0, None, 100.0),
            (1, "RE_2", 0, None, "hydro_storage(id=1)", 1.0, None, 90.0),
        ],
        flags={1: (False, False, True)},
    )
    resolved = resolve_generic_constraints(
        [{"id": 0, "name": "RE_1"}, {"id": 1, "name": "RE_2"}], echo, {}
    )

    bounds = GenericConstraintData(resolved).bounds

    assert bounds["constraint_id"].tolist() == [0, 1]
    assert bounds["bound_upper"].isna().tolist() == [False, True]
