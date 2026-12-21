"""Tests for the batched scenario reduction (tier-1, in-memory frames)."""

from __future__ import annotations

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from novomodelo_bridge.dashboard import scenario_batches
from novomodelo_bridge.dashboard.data import ScenarioRange
from novomodelo_bridge.dashboard.scenario_batches import (
    plan_scenario_batches,
    reduce_in_scenario_batches,
)
from novomodelo_bridge.novomodelo.scenario_weights import UNIFORM
from tests.dashboard.conftest import TiedScenarios, tied_scenarios

_SCENARIO_IDS = range(7)
_QUANTILES = (0.1, 0.5, 0.75, 0.9)


def _scenario_means(
    case: TiedScenarios, scenarios: ScenarioRange = (None, None), *, step: int = 1
) -> pl.LazyFrame:
    """Each scenario's block-hours means over *scenarios*; *step* -1 adds its
    blocks in reverse."""
    start, stop = scenarios
    rows = case.rows.filter(
        pl.col("scenario_id") >= (0 if start is None else start),
        pl.col("scenario_id") < (len(_SCENARIO_IDS) if stop is None else stop),
    )
    # cum_sum().last() adds the blocks in row order. sum() promises no order, and
    # the streaming engine changes it from one collect to the next.
    return (
        rows[::step]
        .join(case.block_hours, on=["stage_id", "block_id"], maintain_order="left")
        .group_by("scenario_id", "stage_id", "hydro_id")
        .agg(
            (pl.col("turbined_m3s") * pl.col("_bh")).cum_sum().last()
            / pl.col("_bh").sum()
        )
        .lazy()
    )


def _bands(case: TiedScenarios, means: pl.LazyFrame, *, uniform: bool) -> pl.DataFrame:
    weights = UNIFORM if uniform else case.weights
    return (
        weights.attach(means)
        .group_by("stage_id", "hydro_id")
        .agg(weights.quantile("turbined_m3s", q).alias(f"q{q}") for q in _QUANTILES)
        .sort("stage_id", "hydro_id")
        .collect()
    )


class TestPlanScenarioBatches:
    @pytest.mark.parametrize(
        ("scenario_ids", "batch_size", "expected"),
        [
            pytest.param(range(6), 3, [(None, 3), (3, None)], id="whole-batches"),
            pytest.param(
                range(7), 3, [(None, 3), (3, 6), (6, None)], id="a-remainder-batch"
            ),
            pytest.param(
                [9, 4, 4, 2, 7], 2, [(None, 7), (7, None)], id="unsorted-gaps"
            ),
            pytest.param(range(7), 7, [(None, None)], id="size-at-the-count"),
            pytest.param(range(7), 50, [(None, None)], id="size-above-the-count"),
            pytest.param([], 3, [(None, None)], id="no-scenario"),
        ],
    )
    def test_the_ranges_cover_every_scenario_once(
        self,
        scenario_ids: range | list[int],
        batch_size: int,
        expected: list[ScenarioRange],
    ) -> None:
        assert plan_scenario_batches(scenario_ids, batch_size) == expected


class TestReduceInScenarioBatches:
    @pytest.mark.parametrize("batch_size", [2, 3])
    @pytest.mark.parametrize("uniform", [True, False], ids=["uniform", "weighted"])
    def test_the_batched_reduction_gives_the_unbatched_bands(
        self, uniform: bool, batch_size: int
    ) -> None:
        case = tied_scenarios()

        batched = reduce_in_scenario_batches(
            lambda scenarios: _scenario_means(case, scenarios),
            _SCENARIO_IDS,
            rows_per_scenario=12,
            batch_size=batch_size,
        )

        whole = _scenario_means(case)
        keys = ["scenario_id", "stage_id", "hydro_id"]
        assert_frame_equal(
            batched.collect().sort(keys), whole.collect().sort(keys), check_exact=True
        )
        assert_frame_equal(
            _bands(case, batched, uniform=uniform),
            _bands(case, whole, uniform=uniform),
            rel_tol=1e-9,
            abs_tol=1e-9,
        )

    def test_a_batch_that_sums_its_blocks_in_reverse_gives_the_same_weighted_bands(
        self,
    ) -> None:
        case = tied_scenarios()

        reordered = reduce_in_scenario_batches(
            lambda scenarios: _scenario_means(case, scenarios, step=-1),
            _SCENARIO_IDS,
            rows_per_scenario=12,
            batch_size=3,
        )

        whole = _scenario_means(case)
        keys = ["scenario_id", "stage_id", "hydro_id"]
        assert not reordered.collect().sort(keys).equals(whole.collect().sort(keys))
        assert_frame_equal(
            _bands(case, reordered, uniform=False),
            _bands(case, whole, uniform=False),
            rel_tol=1e-9,
            abs_tol=1e-9,
        )

    @pytest.mark.parametrize(
        ("row_budget", "expected"),
        [(24, 4), (35, 4), (36, 3), (11, 7), (1000, 1)],
    )
    def test_the_row_budget_set_at_the_call_sizes_the_batches(
        self, monkeypatch: pytest.MonkeyPatch, row_budget: int, expected: int
    ) -> None:
        case = tied_scenarios()
        ranges: list[ScenarioRange] = []

        def reduce_range(scenarios: ScenarioRange) -> pl.LazyFrame:
            ranges.append(scenarios)
            return _scenario_means(case, scenarios)

        monkeypatch.setattr(scenario_batches, "ROW_BUDGET", row_budget)
        reduce_in_scenario_batches(reduce_range, _SCENARIO_IDS, rows_per_scenario=12)

        assert len(ranges) == expected

    def test_no_scenario_gives_the_empty_reduction_with_its_schema(self) -> None:
        case = tied_scenarios()

        reduced = reduce_in_scenario_batches(
            lambda scenarios: _scenario_means(case, scenarios).limit(0),
            [],
            rows_per_scenario=0,
        )

        assert reduced.collect_schema() == _scenario_means(case).collect_schema()
        assert reduced.collect().is_empty()
