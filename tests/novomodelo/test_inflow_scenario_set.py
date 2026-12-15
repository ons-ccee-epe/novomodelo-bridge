"""Tests for :class:`InflowScenarioSet`, the cube every inflow indicator reads.

The set validates and freezes what a reader hands it, keeps the context
occurrences that precede ``compare_start``, and exposes the one rule that
renormalises trajectory weights over the valid cells of a group.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from novomodelo_bridge.novomodelo.inflow_dry_spells import sliding_windows
from novomodelo_bridge.novomodelo.inflow_indicators import (
    aggregate_entities,
    system_groups,
)
from novomodelo_bridge.novomodelo.inflow_scenario_set import (
    InflowScenarioSet,
    normalized_weights,
)


def _cube(
    n_trajectories: int = 3, n_occurrences: int = 4, n_entities: int = 2
) -> np.ndarray:
    return np.arange(
        n_trajectories * n_occurrences * n_entities, dtype=np.float64
    ).reshape(n_trajectories, n_occurrences, n_entities)


def _build(
    *,
    values: npt.ArrayLike | None = None,
    origin: str = "simulation",
    season_ids: npt.ArrayLike | None = None,
    entity_ids: npt.ArrayLike | None = None,
    cycle_length: int = 12,
    weights: npt.ArrayLike | None = None,
    compare_start: int | npt.ArrayLike = 0,
) -> InflowScenarioSet:
    cube = _cube() if values is None else values
    _, n_occurrences, n_entities = np.shape(cube)
    return InflowScenarioSet.build(
        origin,
        cube,
        np.arange(n_occurrences) % 12 if season_ids is None else season_ids,
        np.arange(n_entities) + 1 if entity_ids is None else entity_ids,
        cycle_length,
        weights,
        compare_start,
    )


def test_weights_are_kept_when_they_already_sum_to_one() -> None:
    inflow = _build(weights=[0.2, 0.3, 0.5])

    np.testing.assert_allclose(inflow.weights, [0.2, 0.3, 0.5], rtol=0, atol=1e-15)
    assert inflow.compare_start.tolist() == [0, 0]
    assert inflow.values.flags.writeable is False


def test_weights_default_to_uniform() -> None:
    inflow = _build()

    np.testing.assert_allclose(inflow.weights, [1 / 3] * 3, rtol=0, atol=1e-15)


def test_weights_are_normalised_to_sum_one() -> None:
    inflow = _build(values=_cube(2), weights=[2.0, 6.0])

    np.testing.assert_allclose(inflow.weights, [0.25, 0.75], rtol=0, atol=1e-15)


def test_arrays_have_the_documented_dtypes() -> None:
    inflow = _build(values=_cube().astype(np.float32), weights=[1, 1, 2])

    assert inflow.values.dtype == np.float64
    assert inflow.weights.dtype == np.float64
    assert inflow.season_ids.dtype == np.int64
    assert inflow.entity_ids.dtype == np.int64


def test_every_array_is_a_read_only_copy_of_the_callers_input() -> None:
    values = _cube()
    season_ids = np.arange(4)
    entity_ids = np.array([1, 2])
    weights = np.array([0.2, 0.3, 0.5])

    inflow = _build(
        values=values, season_ids=season_ids, entity_ids=entity_ids, weights=weights
    )

    for array in (
        inflow.values,
        inflow.season_ids,
        inflow.entity_ids,
        inflow.weights,
    ):
        assert array.flags.writeable is False
    assert values.flags.writeable is True
    assert season_ids.flags.writeable is True
    assert entity_ids.flags.writeable is True
    assert weights.flags.writeable is True
    values[0, 0, 0] = -1.0
    assert inflow.values[0, 0, 0] == 0.0


def test_missing_cells_are_accepted() -> None:
    values = _cube()
    values[1, 2, 0] = np.nan

    inflow = _build(values=values)

    assert np.isnan(inflow.values[1, 2, 0])


@pytest.mark.parametrize(
    ("weights", "field"),
    [
        ([1.0, -1.0, 1.0], "weights"),
        ([0.0, 0.0, 0.0], "weights"),
        ([1.0, np.nan, 1.0], "weights"),
        ([1.0, np.inf, 1.0], "weights"),
        ([1.0, 1.0], "weights"),
    ],
)
def test_build_refuses_weights_that_are_not_a_distribution(
    weights: list[float], field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        _build(weights=weights)


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_build_refuses_infinite_values(bad: float) -> None:
    values = _cube()
    values[0, 0, 0] = bad

    with pytest.raises(ValueError, match="values"):
        _build(values=values)


def test_build_refuses_values_that_are_not_a_cube() -> None:
    with pytest.raises(ValueError, match="values must have shape"):
        InflowScenarioSet.build("simulation", np.zeros((3, 4)), [0, 1, 2], [1], 12)


def test_build_refuses_an_empty_trajectory_axis() -> None:
    with pytest.raises(ValueError, match="weights"):
        _build(values=np.zeros((0, 4, 2)))


def test_build_refuses_entity_ids_that_do_not_increase_strictly() -> None:
    for entity_ids in ([3, 1], [1, 1]):
        with pytest.raises(ValueError, match="entity_ids"):
            _build(entity_ids=entity_ids)


def test_build_refuses_entity_ids_that_do_not_match_the_cube() -> None:
    with pytest.raises(ValueError, match="entity_ids"):
        _build(entity_ids=[1, 2, 3])


@pytest.mark.parametrize("season_ids", [[0, 1, 2, 12], [0, 1, 2, -1]])
def test_build_refuses_season_ids_outside_the_cycle(season_ids: list[int]) -> None:
    with pytest.raises(ValueError, match="season_ids"):
        _build(season_ids=season_ids)


def test_build_refuses_season_ids_that_do_not_match_the_cube() -> None:
    with pytest.raises(ValueError, match="season_ids"):
        _build(season_ids=[0, 1, 2])


def test_build_refuses_a_cycle_shorter_than_one_season() -> None:
    with pytest.raises(ValueError, match="cycle_length"):
        _build(season_ids=[], values=np.zeros((3, 0, 2)), cycle_length=0)


def test_build_refuses_an_empty_origin() -> None:
    with pytest.raises(ValueError, match="origin"):
        _build(origin="")


@pytest.mark.parametrize("compare_start", [5, -1])
def test_build_refuses_a_compare_start_outside_the_occurrences(
    compare_start: int,
) -> None:
    with pytest.raises(ValueError, match="compare_start"):
        _build(compare_start=compare_start)


def test_compare_start_may_equal_the_number_of_occurrences() -> None:
    inflow = _build(compare_start=4)

    assert inflow.compare_start.tolist() == [4, 4]


def test_with_compare_start_keeps_every_occurrence_as_context() -> None:
    inflow = _build(values=_cube(3, 5, 2), weights=[0.2, 0.3, 0.5])

    marked = inflow.with_compare_start(2)

    assert marked.values.shape[1] == 5
    np.testing.assert_array_equal(marked.values, inflow.values)
    np.testing.assert_array_equal(marked.season_ids, inflow.season_ids)
    np.testing.assert_array_equal(marked.entity_ids, inflow.entity_ids)
    np.testing.assert_array_equal(marked.weights, inflow.weights)
    assert marked.origin == inflow.origin
    assert marked.cycle_length == inflow.cycle_length
    assert marked.compare_start.tolist() == [2, 2]


def test_with_compare_start_zero_restores_the_whole_set() -> None:
    inflow = _build(values=_cube(3, 5, 2))

    restored = inflow.with_compare_start(3).with_compare_start(0)

    assert restored.compare_start.tolist() == [0, 0]
    np.testing.assert_array_equal(restored.values, inflow.values)


def test_with_compare_start_past_the_occurrences_leaves_only_context() -> None:
    inflow = _build(values=_cube(3, 5, 2))

    marked = inflow.with_compare_start(5)

    assert marked.compare_start.tolist() == [5, 5]
    assert marked.values.shape[1] == 5


def test_with_compare_start_refuses_a_start_outside_the_occurrences() -> None:
    inflow = _build(values=_cube(3, 5, 2))

    for start in (6, -1):
        with pytest.raises(ValueError, match="compare_start"):
            inflow.with_compare_start(start)


def test_an_int_start_becomes_one_start_per_entity() -> None:
    inflow = _build(values=_cube(2, 36, 3), compare_start=12)

    assert inflow.compare_start.tolist() == [12, 12, 12]
    assert inflow.compare_start.dtype == np.int64
    assert inflow.compare_start.flags.writeable is False


def test_a_new_start_shares_the_cube() -> None:
    original = _build(values=_cube(2, 36, 3), weights=[0.4, 0.6])

    result = original.with_compare_start([0, 12, 36])

    assert result.compare_start.tolist() == [0, 12, 36]
    assert result.compare_start.flags.writeable is False
    assert result.values is original.values
    assert result.season_ids is original.season_ids
    assert result.entity_ids is original.entity_ids
    assert result.weights is original.weights
    assert original.compare_start.tolist() == [0, 0, 0]


@pytest.mark.parametrize(
    "start",
    [
        pytest.param([0, 12], id="wrong-shape"),
        pytest.param(37, id="past-the-occurrences"),
        pytest.param(-1, id="negative"),
        pytest.param([0, 12.0, 24], id="float"),
        pytest.param([[0, 12, 24]], id="two-dimensional"),
    ],
)
def test_a_start_outside_the_occurrences_is_refused(start: npt.ArrayLike) -> None:
    inflow = _build(values=_cube(2, 36, 3))

    with pytest.raises(ValueError, match="compare_start"):
        _build(values=_cube(2, 36, 3), compare_start=start)
    with pytest.raises(ValueError, match="compare_start"):
        inflow.with_compare_start(start)


def test_a_start_is_a_copy_of_the_callers_array() -> None:
    start = np.array([0, 12, 24])

    inflow = _build(values=_cube(2, 36, 3), compare_start=start)

    assert start.flags.writeable is True
    start[0] = 5
    assert inflow.compare_start.tolist() == [0, 12, 24]


def test_selecting_entities_keeps_their_starts() -> None:
    inflow = _build(
        values=_cube(2, 36, 3), entity_ids=[1, 2, 3], compare_start=[0, 12, 24]
    )

    selected = inflow.select_entities([3, 1])

    assert selected.entity_ids.tolist() == [1, 3]
    assert selected.compare_start.tolist() == [0, 24]
    assert selected.compare_start.flags.writeable is False


def test_unequal_starts_are_refused_where_one_start_is_read() -> None:
    inflow = _build(values=_cube(1, 36, 2), compare_start=[0, 12])

    with pytest.raises(ValueError, match="per entity"):
        aggregate_entities(inflow, system_groups(inflow.entity_ids.tolist()))
    with pytest.raises(ValueError, match="one trajectory with compare_start 0"):
        sliding_windows(inflow, 24, 12, 0)


def test_a_set_without_entities_has_no_start_to_disagree() -> None:
    inflow = _build(values=_cube(2, 5, 3)).select_entities([])

    assert inflow.compare_start.shape == (0,)
    assert aggregate_entities(inflow, {}).compare_start.shape == (0,)


def test_select_entities_keeps_compare_start_and_returns_ids_in_ascending_order() -> (
    None
):
    inflow = _build(
        values=_cube(3, 5, 3), entity_ids=[4, 7, 9], weights=[0.2, 0.3, 0.5]
    ).with_compare_start(2)

    only_seven = inflow.select_entities([7])

    np.testing.assert_array_equal(only_seven.entity_ids, [7])
    np.testing.assert_array_equal(only_seven.values[..., 0], inflow.values[..., 1])
    assert only_seven.compare_start.tolist() == [2]
    np.testing.assert_array_equal(only_seven.weights, inflow.weights)

    reordered = inflow.select_entities([9, 4])
    np.testing.assert_array_equal(reordered.entity_ids, [4, 9])
    np.testing.assert_array_equal(reordered.values[..., 0], inflow.values[..., 0])
    np.testing.assert_array_equal(reordered.values[..., 1], inflow.values[..., 2])


def test_select_entities_refuses_an_id_the_set_does_not_hold() -> None:
    inflow = _build(entity_ids=[4, 7])

    with pytest.raises(ValueError, match="entity_ids"):
        inflow.select_entities([5])


def test_normalized_weights_renormalise_over_the_valid_cells() -> None:
    weights = np.array([0.2, 0.3, 0.5])
    valid = np.array([[True, False], [True, True], [False, False]])

    result = normalized_weights(weights, valid)

    np.testing.assert_allclose(
        result, [[0.25, 0.0], [0.375, 0.375], [0.0, 0.0]], rtol=0, atol=1e-15
    )
    assert result.dtype == np.float64
    assert result.sum() == pytest.approx(1.0, abs=1e-15)


def test_normalized_weights_are_zero_when_no_cell_is_valid() -> None:
    result = normalized_weights(np.array([0.2, 0.8]), np.zeros((2, 3), dtype=bool))

    np.testing.assert_array_equal(result, np.zeros((2, 3)))


def test_normalized_weights_are_zero_when_the_valid_cells_carry_no_weight() -> None:
    valid = np.array([[False], [True]])

    result = normalized_weights(np.array([1.0, 0.0]), valid)

    np.testing.assert_array_equal(result, np.zeros((2, 1)))


def test_normalized_weights_refuse_shapes_that_do_not_match() -> None:
    with pytest.raises(ValueError, match="valid"):
        normalized_weights(np.array([0.5, 0.5]), np.ones((3, 2), dtype=bool))
    with pytest.raises(ValueError, match="valid"):
        normalized_weights(np.array([0.5, 0.5]), np.ones(2, dtype=bool))
