"""Tests for :func:`correlation_rows`, the weighted spatial-correlation kernel.

A cell is a (trajectory, occurrence) of a season at ``t`` from the pair's start,
the later of its two entities' ``compare_start``, where both entities of the
pair are present; mean and std of each entity are taken over the cells of its
pair. ``tests.inflow_quality_oracle.weighted_pearson_reference``
is the independent loop implementation the kernel is held to.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from novomodelo_bridge.novomodelo.inflow_indicators import correlation_rows
from novomodelo_bridge.novomodelo.inflow_indicators_schema import KERNEL_SCHEMA
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet
from tests.inflow_quality_oracle import weighted_pearson_reference

SEED = 20261209
SPATIAL = "spatial_correlation"
CORRELATION = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.5], [0.3, 0.5, 1.0]])
CONTEXT_CORRELATION = np.array([[1.0, -0.9, -0.9], [-0.9, 1.0, 0.7], [-0.9, 0.7, 1.0]])


def _build(
    values: npt.ArrayLike,
    *,
    cycle_length: int = 12,
    weights: npt.ArrayLike | None = None,
    compare_start: int | npt.ArrayLike = 0,
    entity_ids: npt.ArrayLike | None = None,
) -> InflowScenarioSet:
    cube = np.asarray(values, dtype=np.float64)
    return InflowScenarioSet.build(
        "simulation",
        cube,
        np.arange(cube.shape[1]) % cycle_length,
        np.arange(cube.shape[2]) + 1 if entity_ids is None else entity_ids,
        cycle_length,
        weights,
        compare_start,
    )


def _normal(
    rng: np.random.Generator, correlation: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    return rng.multivariate_normal(np.full(3, 100.0), 900.0 * correlation, size=shape)


def _row(
    frame: pl.DataFrame, *, season_id: int, entity_id: int, peer_entity_id: int
) -> dict[str, object]:
    rows = frame.filter(
        (pl.col("season_id") == season_id)
        & (pl.col("entity_id") == entity_id)
        & (pl.col("peer_entity_id") == peer_entity_id)
    )
    assert rows.height == 1
    return rows.row(0, named=True)


def _reference(
    inflow: InflowScenarioSet, season: int, i: int, j: int
) -> tuple[float, int]:
    """The reference correlation and the cell count of one (season, pair), from loops."""
    cells = [
        (
            float(inflow.values[c, t, i]),
            float(inflow.values[c, t, j]),
            float(inflow.weights[c]),
        )
        for c in range(inflow.values.shape[0])
        for t in range(int(inflow.compare_start[[i, j]].max()), inflow.values.shape[1])
        if inflow.season_ids[t] == season
    ]
    present = sum(not (math.isnan(a) or math.isnan(b)) for a, b, _ in cells)
    return weighted_pearson_reference(
        np.array([a for a, _, _ in cells]),
        np.array([b for _, b, _ in cells]),
        np.array([w for _, _, w in cells]),
    ), present


def _assert_matches_reference(
    inflow: InflowScenarioSet, indicator: str = SPATIAL
) -> set[object]:
    """Every row equals the reference; returns the null reasons seen, ``None`` for a value."""
    frame = correlation_rows(inflow, indicator)
    ids = inflow.entity_ids.tolist()
    n = len(ids)
    assert frame.height == inflow.cycle_length * n * (n - 1) // 2
    rows = {
        (r["season_id"], r["entity_id"], r["peer_entity_id"]): r
        for r in frame.iter_rows(named=True)
    }
    assert len(rows) == frame.height
    reasons: set[object] = set()
    for season in range(inflow.cycle_length):
        for i, j in itertools.combinations(range(n), 2):
            expected, cells = _reference(inflow, season, i, j)
            row = rows[season, ids[i], ids[j]]
            assert row["indicator"] == indicator
            assert row["sample_size"] == cells
            reasons.add(row["null_reason"])
            if math.isnan(expected):
                assert row["value"] is None
                assert row["null_reason"] is not None
            else:
                assert row["null_reason"] is None
                assert row["value"] == pytest.approx(expected, rel=0, abs=1e-12)
    return reasons


def test_kernel_matches_the_reference_on_a_multivariate_normal_sample() -> None:
    rng = np.random.default_rng(SEED)
    inflow = _build(_normal(rng, CORRELATION, (2000, 12)))

    reasons = _assert_matches_reference(inflow)

    assert reasons == {None}
    frame = correlation_rows(inflow, SPATIAL)
    assert frame.height == 36
    assert frame["sample_size"].to_list() == [2000] * 36
    assert frame["value"].mean() == pytest.approx(
        (0.6 + 0.3 + 0.5) / 3, rel=0, abs=0.02
    )


def test_three_weighted_trajectories_match_the_hand_computation() -> None:
    values = np.array([[[1.0, 2.0]], [[2.0, 1.0]], [[3.0, 3.0]]])
    inflow = _build(values, cycle_length=1, weights=[0.2, 0.3, 0.5])

    frame = correlation_rows(inflow, SPATIAL)

    assert frame.height == 1
    row = frame.row(0, named=True)
    assert row["sample_size"] == 3
    assert row["null_reason"] is None
    assert row["value"] == pytest.approx(
        0.44 / math.sqrt(0.61 * 0.76), rel=0, abs=1e-12
    )


def test_constant_entity_is_zero_variance_in_every_pair_that_includes_it() -> None:
    values = np.random.default_rng(SEED).normal(100.0, 40.0, size=(30, 2, 3))
    values[:, :, 1] = 5.0
    values[0, 0, 2] = np.nan
    inflow = _build(values, cycle_length=2)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = correlation_rows(inflow, SPATIAL)

    assert frame.height == 6
    for row in frame.iter_rows(named=True):
        if 2 in (row["entity_id"], row["peer_entity_id"]):
            assert row["value"] is None
            assert row["null_reason"] == "zero_variance"
        else:
            assert row["null_reason"] is None
            assert row["value"] is not None
    assert _row(frame, season_id=0, entity_id=2, peer_entity_id=3)["sample_size"] == 29
    assert _row(frame, season_id=1, entity_id=2, peer_entity_id=3)["sample_size"] == 30


def test_pair_with_fewer_than_three_cells_is_insufficient_sample() -> None:
    nan = np.nan
    values = np.array(
        [
            [[1.0, 2.0, nan]],
            [[2.0, 1.0, nan]],
            [[3.0, nan, nan]],
            [[4.0, nan, nan]],
            [[5.0, nan, nan]],
        ]
    )
    inflow = _build(values, cycle_length=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = correlation_rows(inflow, SPATIAL)

    two = _row(frame, season_id=0, entity_id=1, peer_entity_id=2)
    assert two["sample_size"] == 2
    assert two["value"] is None
    assert two["null_reason"] == "insufficient_sample"
    for entity_id in (1, 2):
        empty = _row(frame, season_id=0, entity_id=entity_id, peer_entity_id=3)
        assert empty["sample_size"] == 0
        assert empty["value"] is None
        assert empty["null_reason"] == "insufficient_sample"


def test_zero_variance_outranks_a_pair_of_fewer_than_three_cells() -> None:
    nan = np.nan
    values = np.array([[[5.0, 1.0]], [[5.0, 2.0]], [[5.0, nan]], [[5.0, nan]]])

    frame = correlation_rows(_build(values, cycle_length=1), SPATIAL)

    row = frame.row(0, named=True)
    assert row["sample_size"] == 2
    assert row["value"] is None
    assert row["null_reason"] == "zero_variance"


@pytest.mark.parametrize("indicator", ["mean", "autocorrelation", ""])
def test_indicator_other_than_a_correlation_is_refused(indicator: str) -> None:
    inflow = _build(np.ones((2, 12, 2)))

    with pytest.raises(ValueError, match="spatial_correlation"):
        correlation_rows(inflow, indicator)


def test_bus_correlation_is_written_under_its_own_indicator() -> None:
    values = np.random.default_rng(SEED).normal(100.0, 40.0, size=(10, 12, 2))

    frame = correlation_rows(_build(values), "bus_correlation")

    assert set(frame["indicator"]) == {"bus_correlation"}


def test_occurrences_before_compare_start_do_not_enter_the_correlation() -> None:
    rng = np.random.default_rng(SEED)
    values = np.concatenate(
        [
            _normal(rng, CONTEXT_CORRELATION, (2000, 12)),
            _normal(rng, CORRELATION, (2000, 12)),
        ],
        axis=1,
    )
    inflow = _build(values, compare_start=12)

    reasons = _assert_matches_reference(inflow)

    assert reasons == {None}
    frame = correlation_rows(inflow, SPATIAL)
    assert frame["sample_size"].to_list() == [2000] * 36
    assert min(frame["value"].to_list()) > 0.0
    with_context = correlation_rows(inflow.with_compare_start(0), SPATIAL)
    assert min(with_context["value"].to_list()) < 0.0


def test_a_missing_cell_leaves_the_pair_without_its_trajectory() -> None:
    rng = np.random.default_rng(SEED)
    values = np.concatenate(
        [
            _normal(rng, CONTEXT_CORRELATION, (2000, 12)),
            _normal(rng, CORRELATION, (2000, 12)),
        ],
        axis=1,
    )
    values[3, 5, 0] = np.nan
    values[7, 12 + 5, 0] = np.nan
    inflow = _build(values, compare_start=12)

    frame = correlation_rows(inflow, SPATIAL)

    _assert_matches_reference(inflow)
    sizes = {
        (r["season_id"], r["entity_id"], r["peer_entity_id"]): r["sample_size"]
        for r in frame.iter_rows(named=True)
    }
    assert sizes[5, 1, 2] == 1999
    assert sizes[5, 1, 3] == 1999
    assert sizes[5, 2, 3] == 2000
    assert {size for key, size in sizes.items() if key[0] != 5} == {2000}
    kept = np.delete(np.arange(2000), 7)
    expected = weighted_pearson_reference(
        values[kept, 12 + 5, 0], values[kept, 12 + 5, 1], inflow.weights[kept]
    )
    row = _row(frame, season_id=5, entity_id=1, peer_entity_id=2)
    assert row["value"] == pytest.approx(expected, rel=0, abs=1e-12)


def test_kernel_matches_the_reference_on_random_sets_with_gaps() -> None:
    rng = np.random.default_rng(SEED)
    reasons: set[object] = set()
    for _ in range(60):
        n_trajectories = int(rng.integers(1, 31))
        n_occurrences = int(rng.integers(24, 61))
        values = rng.normal(100.0, 40.0, size=(n_trajectories, n_occurrences, 3))
        values[:, 3::12, 0] = 5.0
        values[rng.random(values.shape) < rng.choice([0.0, 0.1, 0.4])] = np.nan
        weights = rng.uniform(0.05, 1.0, size=n_trajectories)
        weights *= rng.random(n_trajectories) > 0.2
        weights[0] = 1.0
        inflow = _build(values, weights=weights, compare_start=int(rng.integers(0, 25)))
        reasons |= _assert_matches_reference(inflow)
    assert reasons == {None, "zero_variance", "insufficient_sample"}


def test_rows_run_by_season_then_pair_in_entity_order() -> None:
    values = np.random.default_rng(SEED).normal(100.0, 40.0, size=(6, 24, 4))
    inflow = _build(
        values, cycle_length=3, entity_ids=[10, 20, 30, 40], compare_start=4
    )

    frame = correlation_rows(inflow, "bus_correlation")

    assert frame.schema == KERNEL_SCHEMA
    assert frame.select(
        "indicator", "season_id", "entity_id", "peer_entity_id"
    ).rows() == [
        ("bus_correlation", season, first, second)
        for season in range(3)
        for first, second in itertools.combinations((10, 20, 30, 40), 2)
    ]
    assert frame["lag"].null_count() == frame.height


@pytest.mark.parametrize("n_entities", [0, 1])
def test_fewer_than_two_entities_have_no_rows(n_entities: int) -> None:
    frame = correlation_rows(_build(np.ones((2, 24, n_entities))), SPATIAL)

    assert frame.height == 0
    assert frame.schema == KERNEL_SCHEMA


def test_each_pair_starts_at_its_later_entity() -> None:
    rng = np.random.default_rng(SEED)
    n_trajectories = 40
    inflow = _build(
        rng.normal(100.0, 40.0, size=(n_trajectories, 36, 3)),
        weights=rng.uniform(0.1, 1.0, size=n_trajectories),
        compare_start=[0, 12, 24],
    )

    frame = correlation_rows(inflow, SPATIAL)

    _assert_matches_reference(inflow)
    pairs = {(0, 1): (12, 2), (0, 2): (24, 1), (1, 2): (24, 1)}
    for (i, j), (start, per_trajectory) in pairs.items():
        at = inflow.season_ids[start:] == 0
        own = inflow.values[:, start:, i][:, at]
        peer = inflow.values[:, start:, j][:, at]
        row = _row(frame, season_id=0, entity_id=i + 1, peer_entity_id=j + 1)
        assert row["sample_size"] == n_trajectories * per_trajectory
        assert row["value"] == pytest.approx(
            weighted_pearson_reference(
                own.ravel(), peer.ravel(), np.repeat(inflow.weights, own.shape[1])
            ),
            rel=0,
            abs=1e-12,
        )


@pytest.mark.parametrize("starts", [[0, 24, 12], [24, 0, 12], [12, 24, 0], [24, 12, 0]])
def test_a_pair_starts_at_its_later_entity_whatever_the_entity_order(
    starts: list[int],
) -> None:
    rng = np.random.default_rng(SEED)
    n_trajectories = 40
    inflow = _build(
        rng.normal(100.0, 40.0, size=(n_trajectories, 36, 3)),
        weights=rng.uniform(0.1, 1.0, size=n_trajectories),
        compare_start=starts,
    )

    assert _assert_matches_reference(inflow) == {None}


def test_kernel_matches_the_reference_on_random_sets_with_per_entity_starts() -> None:
    rng = np.random.default_rng(SEED)
    reasons: set[object] = set()
    for _ in range(60):
        n_trajectories = int(rng.integers(1, 31))
        n_occurrences = int(rng.integers(24, 61))
        values = rng.normal(100.0, 40.0, size=(n_trajectories, n_occurrences, 4))
        values[:, 3::12, 0] = 5.0
        values[rng.random(values.shape) < rng.choice([0.0, 0.1, 0.4])] = np.nan
        weights = rng.uniform(0.05, 1.0, size=n_trajectories)
        weights *= rng.random(n_trajectories) > 0.2
        weights[0] = 1.0
        starts = rng.integers(0, n_occurrences + 1, size=4)
        reasons |= _assert_matches_reference(
            _build(values, weights=weights, compare_start=starts)
        )
    assert reasons == {None, "zero_variance", "insufficient_sample"}


def test_equal_starts_keep_the_single_covariance() -> None:
    values = np.random.default_rng(SEED).normal(100.0, 40.0, size=(20, 36, 3))

    shifted = correlation_rows(_build(values, compare_start=12), SPATIAL)

    assert shifted.equals(correlation_rows(_build(values[:, 12:]), SPATIAL))


def test_a_pair_without_compared_cells_is_an_insufficient_sample() -> None:
    values = np.random.default_rng(SEED).normal(100.0, 40.0, size=(10, 36, 2))

    frame = correlation_rows(_build(values, compare_start=[0, 36]), SPATIAL)

    assert frame.height == 12
    assert frame["value"].null_count() == 12
    assert frame["null_reason"].unique().to_list() == ["insufficient_sample"]
    assert frame["sample_size"].unique().to_list() == [0]


@pytest.mark.parametrize("starts", [[0, 12, 12], [0, 0, 12]])
def test_a_nan_before_a_pair_start_does_not_reach_the_pair(starts: list[int]) -> None:
    values = np.random.default_rng(SEED).normal(100.0, 40.0, size=(30, 36, 3))
    gapped = values.copy()
    gapped[3, 5, 0] = np.nan

    inflow = _build(gapped, compare_start=starts)

    frame = correlation_rows(inflow, SPATIAL)

    _assert_matches_reference(inflow)
    complete = correlation_rows(_build(values, compare_start=starts), SPATIAL)
    for i, j in itertools.combinations(range(3), 2):
        if max(starts[i], starts[j]) > 5:
            for season in range(12):
                key = {"season_id": season, "entity_id": i + 1, "peer_entity_id": j + 1}
                assert _row(frame, **key) == _row(complete, **key)
