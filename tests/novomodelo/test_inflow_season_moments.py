"""Tests for :func:`season_moment_rows`, the weighted season-moment kernel.

Every moment divides by the weight sum, never by N-1. The kernel reads only
the compared occurrences of each entity, from its own ``compare_start``,
renormalises the trajectory weights over the valid cells of each (season,
entity) group, and reports a group it cannot summarise as a null with its
reason.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from novomodelo_bridge.novomodelo.inflow_indicators import season_moment_rows
from novomodelo_bridge.novomodelo.inflow_indicators_schema import KERNEL_SCHEMA
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet
from tests.inflow_quality_oracle import weighted_moments_reference

MOMENTS = ("mean", "std", "skewness", "negative_fraction")


def _set(
    values: npt.ArrayLike,
    *,
    weights: npt.ArrayLike | None = None,
    season_ids: npt.ArrayLike | None = None,
    cycle_length: int = 1,
    compare_start: int | npt.ArrayLike = 0,
) -> InflowScenarioSet:
    cube = np.asarray(values, dtype=np.float64)
    return InflowScenarioSet.build(
        "simulation",
        cube,
        np.zeros(cube.shape[1], dtype=np.int64) if season_ids is None else season_ids,
        np.arange(cube.shape[2]) + 1,
        cycle_length,
        weights,
        compare_start,
    )


def _row(
    frame: pl.DataFrame, indicator: str, *, entity_id: int = 1, season_id: int = 0
) -> dict[str, object]:
    rows = frame.filter(
        (pl.col("indicator") == indicator)
        & (pl.col("entity_id") == entity_id)
        & (pl.col("season_id") == season_id)
    )
    assert rows.height == 1
    return rows.row(0, named=True)


def _random_set(rng: np.random.Generator, *, compare_start: int) -> InflowScenarioSet:
    n_trajectories = int(rng.integers(2, 51))
    n_occurrences = 12 * int(rng.integers(1, 4))
    values = rng.normal(100.0, 40.0, size=(n_trajectories, n_occurrences, 3))
    values[rng.random(values.shape) < rng.choice([0.0, 0.15, 0.5])] = np.nan
    return InflowScenarioSet.build(
        "simulation",
        values,
        np.arange(n_occurrences) % 12,
        [10, 20, 30],
        12,
        rng.uniform(0.05, 1.0, size=n_trajectories),
        compare_start,
    )


def test_three_branch_tree_mean_is_the_weighted_sum() -> None:
    inflow = _set([[[10.0]], [[20.0]], [[40.0]]], weights=[0.2, 0.3, 0.5])

    frame = season_moment_rows(inflow)

    assert _row(frame, "mean")["value"] == pytest.approx(28.0, abs=1e-12)
    assert _row(frame, "std")["value"] == pytest.approx(math.sqrt(156.0), abs=1e-12)


def test_kernel_matches_the_reference_on_random_sets() -> None:
    rng = np.random.default_rng(20261209)
    reasons: set[str] = set()
    for _ in range(200):
        compare_start = int(rng.integers(0, 13))
        inflow = _random_set(rng, compare_start=compare_start)
        rows = {
            (r["indicator"], r["entity_id"], r["season_id"]): r
            for r in season_moment_rows(inflow).iter_rows(named=True)
        }
        for e, entity_id in enumerate(inflow.entity_ids.tolist()):
            for season in range(12):
                x: list[float] = []
                w: list[float] = []
                for c in range(inflow.values.shape[0]):
                    for t in range(compare_start, inflow.values.shape[1]):
                        if inflow.season_ids[t] == season:
                            x.append(inflow.values[c, t, e])
                            w.append(inflow.weights[c])
                reference = weighted_moments_reference(np.array(x), np.array(w))
                for indicator, expected in zip(MOMENTS, reference, strict=True):
                    row = rows[indicator, entity_id, season]
                    assert row["sample_size"] == int(np.sum(~np.isnan(x)))
                    if math.isnan(expected):
                        reason = (
                            "insufficient_sample"
                            if math.isnan(reference[0])
                            else "zero_variance"
                        )
                        reasons.add(reason)
                        assert row["value"] is None
                        assert row["null_reason"] == reason
                    else:
                        assert row["null_reason"] is None
                        assert row["value"] == pytest.approx(
                            expected, rel=0, abs=1e-12 * max(1.0, abs(expected))
                        )
    assert reasons == {"insufficient_sample", "zero_variance"}


def test_constant_series_has_zero_std_and_no_skewness() -> None:
    inflow = _set(np.full((4, 2, 1), 5.0), weights=[1, 1, 1, 1])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = season_moment_rows(inflow)

    assert _row(frame, "std")["value"] == 0.0
    skewness = _row(frame, "skewness")
    assert skewness["value"] is None
    assert skewness["null_reason"] == "zero_variance"
    assert _row(frame, "mean")["value"] == 5.0
    assert _row(frame, "negative_fraction")["value"] == 0.0


def test_season_with_no_observation_is_null_for_all_four_moments() -> None:
    values = np.array([[[1.0], [np.nan]], [[3.0], [np.nan]]])
    inflow = _set(values, season_ids=[0, 1], cycle_length=3)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = season_moment_rows(inflow)

    for season in (1, 2):
        for indicator in MOMENTS:
            row = _row(frame, indicator, season_id=season)
            assert row["value"] is None
            assert row["null_reason"] == "insufficient_sample"
            assert row["sample_size"] == 0
    assert _row(frame, "mean", season_id=0)["value"] == 2.0


def test_valid_cells_without_weight_are_an_insufficient_sample() -> None:
    inflow = _set([[[5.0]], [[np.nan]]], weights=[0.0, 1.0])

    frame = season_moment_rows(inflow)

    for indicator in MOMENTS:
        row = _row(frame, indicator)
        assert row["value"] is None
        assert row["null_reason"] == "insufficient_sample"
        assert row["sample_size"] == 1


def test_negative_fraction_and_skewness_of_a_known_sample() -> None:
    inflow = _set([[[-1.0]], [[0.0]], [[2.0]], [[5.0]]])

    frame = season_moment_rows(inflow)

    assert _row(frame, "negative_fraction")["value"] == 0.25
    assert _row(frame, "skewness")["value"] == pytest.approx(6.0 / 5.25**1.5, abs=1e-12)


def test_occurrences_before_compare_start_are_context_only() -> None:
    inflow = _set(
        [[[1000.0], [10.0]], [[1000.0], [30.0]]],
        weights=[0.5, 0.5],
        season_ids=[0, 0],
        compare_start=1,
    )

    frame = season_moment_rows(inflow)

    assert _row(frame, "mean")["value"] == pytest.approx(20.0, abs=1e-12)
    assert _row(frame, "mean")["sample_size"] == 2


def test_missing_cell_leaves_the_weight_denominator() -> None:
    inflow = _set([[[10.0]], [[np.nan]], [[40.0]]], weights=[0.2, 0.3, 0.5])

    frame = season_moment_rows(inflow)

    assert _row(frame, "mean")["value"] == pytest.approx(
        (0.2 * 10.0 + 0.5 * 40.0) / 0.7, abs=1e-12
    )
    assert _row(frame, "mean")["sample_size"] == 2


def test_rows_run_by_indicator_then_entity_then_season() -> None:
    inflow = _random_set(np.random.default_rng(7), compare_start=3)

    frame = season_moment_rows(inflow)

    assert frame.schema == KERNEL_SCHEMA
    assert frame.select("indicator", "entity_id", "season_id").rows() == [
        (indicator, entity_id, season)
        for indicator in MOMENTS
        for entity_id in (10, 20, 30)
        for season in range(12)
    ]
    assert frame["peer_entity_id"].null_count() == frame.height
    assert frame["lag"].null_count() == frame.height
    assert frame["value"].drop_nulls().is_finite().all()


def test_context_values_change_no_row() -> None:
    inflow = _random_set(np.random.default_rng(11), compare_start=5)
    altered = np.array(inflow.values)
    altered[:, :5, :] = 1e9

    changed = InflowScenarioSet.build(
        "simulation",
        altered,
        inflow.season_ids,
        inflow.entity_ids,
        inflow.cycle_length,
        inflow.weights,
        inflow.compare_start,
    )

    assert season_moment_rows(changed).equals(season_moment_rows(inflow))


def _own_start_reference(
    inflow: InflowScenarioSet, entity: int, season: int
) -> tuple[tuple[float, float, float, float], int]:
    start = int(inflow.compare_start[entity])
    at = inflow.season_ids[start:] == season
    cells = inflow.values[:, start:, entity][:, at]
    reference = weighted_moments_reference(
        cells.ravel(), np.repeat(inflow.weights, cells.shape[1])
    )
    return reference, cells.size


def _monthly_set(
    rng: np.random.Generator, compare_start: npt.ArrayLike
) -> InflowScenarioSet:
    n_entities = len(np.atleast_1d(compare_start))
    return _set(
        rng.normal(100.0, 40.0, size=(5, 36, n_entities)),
        weights=[0.25, 0.25, 0.125, 0.125, 0.25],
        season_ids=np.arange(36) % 12,
        cycle_length=12,
        compare_start=compare_start,
    )


def _assert_each_entity_matches_its_own_start(inflow: InflowScenarioSet) -> None:
    frame = season_moment_rows(inflow)
    for entity, entity_id in enumerate(inflow.entity_ids.tolist()):
        for season in range(12):
            reference, size = _own_start_reference(inflow, entity, season)
            for indicator, expected in zip(MOMENTS, reference, strict=True):
                row = _row(frame, indicator, entity_id=entity_id, season_id=season)
                assert row["sample_size"] == size
                assert row["null_reason"] is None
                assert row["value"] == pytest.approx(expected, rel=0, abs=1e-9)


def test_each_entity_is_compared_from_its_own_start() -> None:
    inflow = _monthly_set(np.random.default_rng(31), [0, 12])

    frame = season_moment_rows(inflow)

    assert _row(frame, "mean", entity_id=1)["sample_size"] == 15
    assert _row(frame, "mean", entity_id=2)["sample_size"] == 10
    _assert_each_entity_matches_its_own_start(inflow)


def test_rows_follow_each_entity_when_the_starts_interleave() -> None:
    inflow = _monthly_set(np.random.default_rng(37), [12, 0, 24, 12])

    _assert_each_entity_matches_its_own_start(inflow)


def test_an_entity_without_compared_occurrences_is_an_insufficient_sample() -> None:
    inflow = _monthly_set(np.random.default_rng(41), [0, 36])

    frame = season_moment_rows(inflow)

    empty = frame.filter(pl.col("entity_id") == 2)
    assert empty.height == len(MOMENTS) * 12
    assert empty["value"].null_count() == empty.height
    assert empty["null_reason"].unique().to_list() == ["insufficient_sample"]
    assert empty["sample_size"].unique().to_list() == [0]
    assert frame.filter(pl.col("entity_id") == 1).equals(
        season_moment_rows(inflow.select_entities([1]))
    )
