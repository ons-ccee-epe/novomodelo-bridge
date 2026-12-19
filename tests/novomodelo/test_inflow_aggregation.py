"""Tests for :func:`aggregate_entities`, which sums plant series into one.

The sum is taken on values, per trajectory and occurrence, before any
statistic: the std of a sum of correlated plants is not the root of the sum of
their variances. A cell with a missing member is missing in the sum.
"""

from __future__ import annotations

import numpy as np
import pytest

from novomodelo_bridge.novomodelo.inflow_indicator_table import SYSTEM_GROUP_ID
from novomodelo_bridge.novomodelo.inflow_indicators import (
    aggregate_entities,
    season_moment_rows,
    system_groups,
)
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet
from tests.inflow_builders import scenario_set

SEED = 20261209


def _plants(
    values: np.ndarray,
    entity_ids: list[int],
    *,
    weights: np.ndarray | None = None,
    compare_start: int = 0,
) -> InflowScenarioSet:
    return scenario_set(
        values, entity_ids=entity_ids, weights=weights, compare_start=compare_start
    )


def _random_cube(n_entities: int, *, n_occurrences: int = 24) -> np.ndarray:
    return np.random.default_rng(SEED).normal(
        100.0, 30.0, size=(5, n_occurrences, n_entities)
    )


def _std_by_season(entity_id: int, scenarios: InflowScenarioSet) -> np.ndarray:
    rows = season_moment_rows(scenarios)
    return (
        rows.filter((rows["indicator"] == "std") & (rows["entity_id"] == entity_id))
        .sort("season_id")["value"]
        .to_numpy()
    )


def test_perfectly_correlated_plants_add_their_stds() -> None:
    rng = np.random.default_rng(SEED)
    first = rng.normal(100.0, 30.0, size=(500, 24, 1))
    plants = _plants(np.concatenate([first, 2.0 * first + 3.0], axis=2), [1, 2])

    bus = aggregate_entities(plants, {1: 10, 2: 10})

    np.testing.assert_allclose(
        _std_by_season(10, bus),
        _std_by_season(1, plants) + _std_by_season(2, plants),
        rtol=0,
        atol=1e-10,
    )


def test_plants_map_to_their_bus_and_unmapped_plants_are_left_out() -> None:
    cube = _random_cube(4)
    plants = _plants(cube, [1, 2, 3, 4])

    bus = aggregate_entities(plants, {1: 10, 2: 20, 3: 10})

    assert bus.entity_ids.tolist() == [10, 20]
    np.testing.assert_array_equal(bus.values[:, :, 0], cube[:, :, 0] + cube[:, :, 2])
    np.testing.assert_array_equal(bus.values[:, :, 1], cube[:, :, 1])


def test_group_ids_come_out_ascending_whatever_the_plant_order() -> None:
    cube = _random_cube(2)

    bus = aggregate_entities(_plants(cube, [1, 2]), {1: 20, 2: 10})

    assert bus.entity_ids.tolist() == [10, 20]
    np.testing.assert_array_equal(bus.values[:, :, 0], cube[:, :, 1])
    np.testing.assert_array_equal(bus.values[:, :, 1], cube[:, :, 0])


def test_system_groups_sum_every_plant_into_one_series() -> None:
    cube = _random_cube(4)
    plants = _plants(cube, [1, 2, 3, 4])

    system = aggregate_entities(plants, system_groups([1, 2, 3, 4]))

    assert system.entity_ids.tolist() == [SYSTEM_GROUP_ID] == [0]
    np.testing.assert_allclose(
        system.values[:, :, 0], cube.sum(axis=2), rtol=0, atol=1e-12
    )


def test_system_groups_put_every_entity_in_group_zero() -> None:
    assert system_groups(iter([4, 2, 9])) == {4: 0, 2: 0, 9: 0}


def test_a_missing_member_cell_makes_the_group_cell_missing() -> None:
    cube = _random_cube(3)
    cube[2, 7, 2] = np.nan
    plants = _plants(cube, [1, 2, 3])

    bus = aggregate_entities(plants, {1: 10, 2: 20, 3: 10})

    assert np.isnan(bus.values[2, 7, 0])
    assert np.isfinite(np.delete(bus.values[:, :, 0].ravel(), 2 * 24 + 7)).all()
    assert np.isfinite(bus.values[:, :, 1]).all()


def test_a_missing_cell_reaches_the_system_series_too() -> None:
    cube = _random_cube(3)
    cube[0, 0, 1] = np.nan

    system = aggregate_entities(_plants(cube, [1, 2, 3]), system_groups([1, 2, 3]))

    assert np.isnan(system.values[0, 0, 0])
    assert np.isfinite(system.values[1:, :, 0]).all()


@pytest.mark.parametrize("grouping", ["bus", "system"])
def test_aggregate_keeps_compare_start_and_the_rest_of_the_set(grouping: str) -> None:
    weights = np.array([0.1, 0.2, 0.3, 0.1, 0.3])
    plants = _plants(_random_cube(2), [1, 2], weights=weights, compare_start=12)
    groups = {1: 10, 2: 10} if grouping == "bus" else system_groups([1, 2])

    aggregate = aggregate_entities(plants, groups)

    assert aggregate.compare_start.tolist() == [12]
    assert aggregate.values.shape[1] == 24
    assert aggregate.origin == plants.origin
    assert aggregate.cycle_length == plants.cycle_length
    np.testing.assert_array_equal(aggregate.season_ids, plants.season_ids)
    np.testing.assert_allclose(aggregate.weights, plants.weights, rtol=0, atol=1e-15)


def test_the_group_starts_come_from_the_caller() -> None:
    cube = _random_cube(2, n_occurrences=48)
    plants = _plants(cube, [1, 2]).with_compare_start([12, 24])

    bus = aggregate_entities(plants, {1: 10, 2: 10}, {10: 36, 99: 0})

    assert bus.compare_start.tolist() == [36]
    np.testing.assert_array_equal(bus.values[:, :, 0], cube.sum(axis=2))


def test_a_missing_group_start_is_refused() -> None:
    plants = _plants(_random_cube(2), [1, 2])

    with pytest.raises(ValueError, match=r"group.*\[20\]"):
        aggregate_entities(plants, {1: 10, 2: 20}, {10: 12})


def test_unequal_plant_starts_are_refused_without_the_group_starts() -> None:
    plants = _plants(_random_cube(2), [1, 2]).with_compare_start([0, 12])

    with pytest.raises(ValueError, match="per entity"):
        aggregate_entities(plants, system_groups([1, 2]))


def test_a_set_without_entities_aggregates_to_a_set_without_starts() -> None:
    plants = _plants(_random_cube(3), [1, 2, 3]).select_entities([])

    assert aggregate_entities(plants, {}).compare_start.shape == (0,)


def test_aggregate_leaves_the_original_set_unchanged_and_is_read_only() -> None:
    cube = _random_cube(2)
    plants = _plants(cube, [1, 2])

    bus = aggregate_entities(plants, {1: 10, 2: 10})

    np.testing.assert_array_equal(plants.values, cube)
    assert plants.entity_ids.tolist() == [1, 2]
    assert bus.values.flags.writeable is False


def test_a_group_with_no_plant_in_the_set_does_not_appear() -> None:
    plants = _plants(_random_cube(2), [1, 2])

    bus = aggregate_entities(plants, {1: 10, 2: 10, 99: 30})

    assert bus.entity_ids.tolist() == [10]


@pytest.mark.parametrize("groups", [{}, {98: 10, 99: 20}])
def test_empty_or_disjoint_groups_give_a_set_with_no_entities(
    groups: dict[int, int],
) -> None:
    plants = _plants(_random_cube(2), [1, 2])

    aggregate = aggregate_entities(plants, groups)

    assert aggregate.values.shape == (5, 24, 0)
    assert aggregate.entity_ids.tolist() == []
    assert season_moment_rows(aggregate).height == 0


def test_aggregate_does_not_hide_a_hole_by_summing_the_rest() -> None:
    cube = _random_cube(2)
    cube[:, 5, 1] = np.nan
    plants = _plants(cube, [1, 2])

    bus = aggregate_entities(plants, {1: 10, 2: 10})

    rows = season_moment_rows(bus)
    season_five = rows.filter((rows["indicator"] == "mean") & (rows["season_id"] == 5))
    assert np.isnan(bus.values[:, 5, 0]).all()
    assert season_five["sample_size"].to_list() == [5]
