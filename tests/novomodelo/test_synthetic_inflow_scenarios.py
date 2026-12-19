"""Tests for :func:`read_synthetic_inflow_scenarios`, the inflow scenario set
read from the ``simulation/hydros`` partitions of a run."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet
from novomodelo_bridge.novomodelo.inflow_scenarios import (
    read_synthetic_inflow_scenarios,
)
from novomodelo_bridge.novomodelo.readers import (
    NovomodeloReadError,
    read_novomodelo_stage_seasons,
)
from novomodelo_bridge.novomodelo.scenario_weights import UNIFORM, ScenarioWeights
from tests.novomodelo_output_builders import (
    to_stage_row_layout,
    write_sim_entity_partition,
)

SCENARIOS = (0, 1, 2)
HYDROS = (3, 7)
FIRST_BLOCK_BIAS = 1000.0


def _stage(stage_id: int, season_id: int, *block_hours: float) -> dict[str, object]:
    return {
        "id": stage_id,
        "season_id": season_id,
        "blocks": [{"id": b, "hours": h} for b, h in enumerate(block_hours)],
    }


def _write_stages(tmp_path: Path, stages: list[dict[str, object]]) -> None:
    (tmp_path / "stages.json").write_text(
        json.dumps({"stages": stages}), encoding="utf-8"
    )


def _row(
    stage: int,
    block: int | None,
    hydro: int,
    inflow: float | None,
    slack: float = 0.0,
) -> dict[str, object]:
    return {
        "stage_id": stage,
        "block_id": block,
        "hydro_id": hydro,
        "turbined_m3s": 1.0,
        "incremental_inflow_m3s": inflow,
        "inflow_nonnegativity_slack_m3s": slack,
    }


def _inflow(scenario: int, stage: int, hydro: int) -> float:
    return 100.0 * scenario + 10.0 * stage + hydro


def _write_scenarios(
    tmp_path: Path,
    scenarios: Iterable[int],
    rows: Callable[[int], list[dict[str, object]]],
) -> None:
    for scenario in scenarios:
        write_sim_entity_partition(
            tmp_path / "output", "hydros", scenario, rows(scenario)
        )


def _two_block_rows(scenario: int, stages: Iterable[int]) -> list[dict[str, object]]:
    """Every block holds the stage inflow, the second one shifted by a bias."""
    return [
        _row(
            stage,
            block,
            hydro,
            _inflow(scenario, stage, hydro) + FIRST_BLOCK_BIAS * block,
        )
        for stage in stages
        for block in (0, 1)
        for hydro in HYDROS
    ]


def _monthly_run(tmp_path: Path) -> None:
    _write_stages(tmp_path, [_stage(s, s, 300, 444) for s in range(4)])
    _write_scenarios(tmp_path, SCENARIOS, lambda sc: _two_block_rows(sc, range(4)))


def _read(
    tmp_path: Path, weights: ScenarioWeights = UNIFORM
) -> InflowScenarioSet | None:
    seasons = read_novomodelo_stage_seasons(tmp_path / "output")
    assert seasons is not None
    return read_synthetic_inflow_scenarios(tmp_path / "output", seasons, weights)


def _read_set(tmp_path: Path, weights: ScenarioWeights = UNIFORM) -> InflowScenarioSet:
    scenarios = _read(tmp_path, weights)
    assert scenarios is not None
    return scenarios


def test_cube_holds_the_first_block_inflow_of_each_scenario_stage_and_plant(
    tmp_path: Path,
) -> None:
    _monthly_run(tmp_path)

    scenarios = _read_set(tmp_path)

    expected = np.array(
        [[[_inflow(sc, st, h) for h in HYDROS] for st in range(4)] for sc in SCENARIOS]
    )
    assert scenarios.values.shape == (3, 4, 2)
    np.testing.assert_allclose(scenarios.values, expected, rtol=1e-12)
    assert scenarios.origin == "simulation"
    assert scenarios.compare_start.tolist() == [0, 0]
    assert scenarios.season_ids.tolist() == [0, 1, 2, 3]
    assert scenarios.entity_ids.tolist() == list(HYDROS)
    assert scenarios.cycle_length == 4
    assert scenarios.weights.dtype == np.float64
    assert scenarios.entity_ids.dtype == np.int64


def test_a_stage_row_file_reads_as_the_same_set_as_the_block_rows_it_came_from(
    tmp_path: Path,
) -> None:
    for case in ("before", "after"):
        (tmp_path / case).mkdir()
        _write_stages(tmp_path / case, [_stage(s, s, 300, 444) for s in range(4)])
    _write_scenarios(
        tmp_path / "before",
        SCENARIOS,
        lambda sc: _two_block_rows(sc, range(4)),
    )
    _write_scenarios(
        tmp_path / "after",
        SCENARIOS,
        lambda sc: to_stage_row_layout(_two_block_rows(sc, range(4)), "parallel"),
    )

    before, after = _read_set(tmp_path / "before"), _read_set(tmp_path / "after")

    np.testing.assert_array_equal(after.values, before.values)
    assert after.values.shape == (3, 4, 2)
    assert not np.isnan(after.values).any()


def test_axes_follow_ascending_ids_whatever_the_partition_and_row_order(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(s, s, 744) for s in range(2)])
    _write_scenarios(
        tmp_path,
        (9, 2, 5),
        lambda sc: [
            _row(stage, 0, hydro, _inflow(sc, stage, hydro))
            for stage in (1, 0)
            for hydro in (7, 3)
        ],
    )

    scenarios = _read_set(tmp_path)

    assert scenarios.entity_ids.tolist() == [3, 7]
    np.testing.assert_allclose(
        scenarios.values[:, 1, :],
        [[_inflow(sc, 1, h) for h in (3, 7)] for sc in (2, 5, 9)],
        rtol=1e-12,
    )


def test_consecutive_stages_of_one_season_make_one_occurrence_weighted_by_hours(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(0, 6, 120, 120), _stage(1, 6, 252, 252)])
    _write_scenarios(
        tmp_path,
        [0],
        lambda _: [
            _row(0, 0, 1, 10.0),
            _row(0, 1, 1, 999.0),
            _row(1, 0, 1, 40.0),
            _row(1, 1, 1, 999.0),
        ],
    )

    scenarios = _read_set(tmp_path)

    assert scenarios.values.shape == (1, 1, 1)
    assert scenarios.values[0, 0, 0] == pytest.approx(
        (240 * 10.0 + 504 * 40.0) / 744, abs=1e-12
    )
    assert scenarios.season_ids.tolist() == [6]


def test_a_season_that_returns_after_another_starts_a_new_occurrence(
    tmp_path: Path,
) -> None:
    _write_stages(
        tmp_path,
        [_stage(0, 0, 100), _stage(1, 0, 300), _stage(2, 1, 744), _stage(3, 0, 744)],
    )
    _write_scenarios(
        tmp_path,
        [0],
        lambda _: [_row(s, 0, 1, v) for s, v in enumerate((10.0, 50.0, 7.0, 8.0))],
    )

    scenarios = _read_set(tmp_path)

    assert scenarios.season_ids.tolist() == [0, 1, 0]
    np.testing.assert_allclose(
        scenarios.values[0, :, 0], [(100 * 10 + 300 * 50) / 400, 7.0, 8.0], rtol=1e-12
    )


def test_an_unknown_stage_duration_weighs_every_stage_of_its_occurrence_equally(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(0, 6), _stage(1, 6, 504)])
    _write_scenarios(
        tmp_path, [0], lambda _: [_row(0, 0, 1, 10.0), _row(1, 0, 1, 40.0)]
    )

    scenarios = _read_set(tmp_path)

    assert scenarios.values[0, 0, 0] == pytest.approx(25.0, abs=1e-12)


def test_stages_outside_stages_json_are_left_out_and_unsimulated_ones_stay_nan(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(s, s, 744) for s in range(3)])
    _write_scenarios(
        tmp_path,
        [0],
        lambda _: [_row(s, 0, 1, 10.0 + s) for s in (0, 1, 5)],
    )

    scenarios = _read_set(tmp_path)

    assert scenarios.values.shape == (1, 3, 1)
    np.testing.assert_allclose(scenarios.values[0, :2, 0], [10.0, 11.0], rtol=1e-12)
    assert math.isnan(scenarios.values[0, 2, 0])


def test_enumerated_probabilities_become_the_weights_in_scenario_id_order(
    tmp_path: Path,
) -> None:
    _monthly_run(tmp_path)

    scenarios = _read_set(
        tmp_path, ScenarioWeights.from_probabilities([2, 0, 1], [0.5, 0.2, 0.3])
    )

    np.testing.assert_allclose(scenarios.weights, [0.2, 0.3, 0.5], atol=1e-15)


def test_sampled_simulation_weighs_every_scenario_the_same(tmp_path: Path) -> None:
    _monthly_run(tmp_path)

    scenarios = _read_set(tmp_path, ScenarioWeights())

    np.testing.assert_allclose(scenarios.weights, [1 / 3] * 3, atol=1e-15)


def test_a_probability_without_simulated_rows_is_left_out(tmp_path: Path) -> None:
    _monthly_run(tmp_path)

    scenarios = _read_set(
        tmp_path,
        ScenarioWeights.from_probabilities([0, 1, 2, 3], [0.1, 0.1, 0.1, 0.7]),
    )

    np.testing.assert_allclose(scenarios.weights, [1 / 3] * 3, atol=1e-15)


def test_a_simulated_scenario_without_a_probability_is_refused(
    tmp_path: Path,
) -> None:
    _monthly_run(tmp_path)

    with pytest.raises(NovomodeloReadError, match=r"scenario_id 2 has no probability"):
        _read(tmp_path, ScenarioWeights.from_probabilities([0, 1], [0.5, 0.5]))


def test_inflow_is_the_raw_value_before_the_non_negativity_slack(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(0, 0, 744)])
    _write_scenarios(tmp_path, [0], lambda _: [_row(0, 0, 1, -5.0, slack=5.0)])

    assert _read_set(tmp_path).values[0, 0, 0] == -5.0


def test_a_run_without_simulated_hydros_reads_as_none(tmp_path: Path) -> None:
    _write_stages(tmp_path, [_stage(0, 0, 744)])
    (tmp_path / "output" / "simulation").mkdir(parents=True)

    assert _read(tmp_path) is None


def test_a_plant_outside_its_stages_and_a_null_inflow_are_nan(tmp_path: Path) -> None:
    _write_stages(tmp_path, [_stage(s, s, 744) for s in range(4)])

    def rows(scenario: int) -> list[dict[str, object]]:
        plant_one = [
            _row(s, 0, 1, None if s == 3 else _inflow(scenario, s, 1)) for s in range(4)
        ]
        plant_two = [_row(s, 0, 2, _inflow(scenario, s, 2)) for s in (2, 3)]
        return plant_one + plant_two

    _write_scenarios(tmp_path, SCENARIOS, rows)

    values = _read_set(tmp_path).values

    expected_nan = np.zeros(values.shape, dtype=bool)
    expected_nan[:, 0:2, 1] = True
    expected_nan[:, 3, 0] = True
    np.testing.assert_array_equal(np.isnan(values), expected_nan)


def test_a_null_inflow_in_one_stage_of_an_occurrence_makes_it_nan(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(0, 6, 240), _stage(1, 6, 504)])
    _write_scenarios(
        tmp_path, [0], lambda _: [_row(0, 0, 1, 10.0), _row(1, 0, 1, None)]
    )

    assert math.isnan(_read_set(tmp_path).values[0, 0, 0])


def test_a_stage_missing_from_an_occurrence_makes_it_nan_not_the_mean_of_the_rest(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(0, 6, 240), _stage(1, 6, 504)])
    _write_scenarios(
        tmp_path, [0], lambda _: [_row(0, 0, 1, 10.0), _row(1, 0, 2, 40.0)]
    )

    values = _read_set(tmp_path).values

    assert math.isnan(values[0, 0, 0])
    assert math.isnan(values[0, 0, 1])


def test_rows_without_a_block_id_are_read_with_the_first_block(tmp_path: Path) -> None:
    _write_stages(tmp_path, [_stage(0, 0, 744), _stage(1, 1, 744)])
    _write_scenarios(
        tmp_path,
        [0],
        lambda _: [
            _row(0, None, 1, 10.0),
            _row(1, 0, 1, 20.0),
            _row(1, 1, 1, 999.0),
        ],
    )

    np.testing.assert_allclose(
        _read_set(tmp_path).values[0, :, 0], [10.0, 20.0], rtol=1e-12
    )


def test_a_repeated_row_of_the_first_block_is_refused_with_its_key(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(s, s, 744) for s in range(3)])
    _write_scenarios(
        tmp_path,
        [0, 1],
        lambda sc: (
            [_row(s, 0, h, 1.0) for s in range(3) for h in (6, 7)]
            + ([_row(2, 0, 7, 2.0)] if sc == 1 else [])
        ),
    )

    with pytest.raises(
        NovomodeloReadError, match=r"scenario_id 1, stage_id 2, hydro_id 7"
    ) as error:
        _read(tmp_path)
    assert str(Path("simulation") / "hydros") in str(error.value)


def test_the_first_repeated_key_in_scenario_occurrence_plant_order_is_reported(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(s, s, 744) for s in range(3)])

    def rows(scenario: int) -> list[dict[str, object]]:
        grid = [_row(s, 0, h, 1.0) for s in range(3) for h in (3, 7)]
        return grid + [_row(2, 0, 3, 2.0), _row(0, 0, 7, 2.0)]

    _write_scenarios(tmp_path, [1, 0], rows)

    with pytest.raises(
        NovomodeloReadError, match=r"scenario_id 0, stage_id 0, hydro_id 7"
    ):
        _read(tmp_path)


def test_a_repeated_row_names_the_stage_inside_a_multi_stage_occurrence(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(0, 6, 240), _stage(1, 6, 504)])
    _write_scenarios(
        tmp_path,
        [0],
        lambda _: [_row(0, 0, 1, 10.0), _row(1, 0, 1, 40.0), _row(1, 0, 1, 41.0)],
    )

    with pytest.raises(NovomodeloReadError, match=r"stage_id 1, hydro_id 1"):
        _read(tmp_path)


@pytest.mark.parametrize(
    "inflows",
    [
        pytest.param([math.inf, 1.0], id="positive"),
        pytest.param([-math.inf, 1.0], id="negative"),
        pytest.param([math.inf, -math.inf], id="cancelling"),
    ],
)
def test_an_infinite_inflow_is_refused_even_where_the_mean_would_not_show_it(
    tmp_path: Path, inflows: list[float]
) -> None:
    _write_stages(tmp_path, [_stage(0, 6, 240), _stage(1, 6, 504)])
    _write_scenarios(
        tmp_path,
        [4],
        lambda _: [_row(s, 0, 7, v) for s, v in enumerate(inflows)],
    )

    with pytest.raises(
        NovomodeloReadError, match=r"infinite.*scenario_id 4, hydro_id 7"
    ):
        _read(tmp_path)


def test_simulated_rows_none_of_which_belong_to_a_stage_of_stages_json_are_refused(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(0, 0, 744)])
    _write_scenarios(tmp_path, [0], lambda _: [_row(5, 0, 1, 1.0)])

    with pytest.raises(NovomodeloReadError, match=r"no row for a stage"):
        _read(tmp_path)


def test_an_unreadable_partition_raises_the_scan_error(tmp_path: Path) -> None:
    _write_stages(tmp_path, [_stage(0, 0, 744)])
    partition = tmp_path / "output" / "simulation" / "hydros" / "scenario_id=0000"
    partition.mkdir(parents=True)
    (partition / "data.parquet").write_bytes(b"not a parquet file")

    with pytest.raises(NovomodeloReadError, match=r"Failed to scan parquets"):
        _read(tmp_path)


def test_a_partition_lacking_the_inflow_column_raises_the_read_error(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(0, 0, 744)])
    rows = [_row(0, 0, hydro, 1.0) for hydro in HYDROS]
    for row in rows:
        del row["incremental_inflow_m3s"]
    _write_scenarios(tmp_path, (0,), lambda _: rows)

    with pytest.raises(
        NovomodeloReadError, match=r"Failed to read .*simulation.hydros"
    ) as caught:
        _read(tmp_path)

    assert isinstance(caught.value.__cause__, pl.exceptions.ColumnNotFoundError)


def test_one_collect_reads_only_the_projected_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _monthly_run(tmp_path)
    plans: list[pl.LazyFrame] = []
    collect = pl.LazyFrame.collect

    def counting(self: pl.LazyFrame, **kwargs: Any) -> pl.DataFrame:
        plans.append(self)
        return collect(self, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", counting)

    _read_set(tmp_path)

    assert len(plans) == 1
    plan = plans[0].explain()
    assert "PROJECT 5/7 COLUMNS" in plan
    assert 'col("block_id") == 0' in plan.split("SELECTION:")[1]
    for column in ("turbined_m3s", "inflow_nonnegativity_slack_m3s"):
        assert column not in plan
