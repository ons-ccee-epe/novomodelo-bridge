"""Unit tests for the geometry rules both conversion tracks share."""

from __future__ import annotations

import pytest

from novomodelo_bridge.core.hydro_geometry import (
    cover_storage_range,
    declared_storage_ranges,
)


def test_declared_storage_ranges_reads_each_reservoir_range() -> None:
    hydros = [
        {"id": 3, "reservoir": {"min_storage_hm3": 0, "max_storage_hm3": 232.54}},
        {"id": 7, "reservoir": {"min_storage_hm3": 10.5, "max_storage_hm3": 90}},
    ]

    ranges = declared_storage_ranges(hydros)

    assert ranges == {3: (0.0, 232.54), 7: (10.5, 90.0)}
    assert all(isinstance(bound, float) for pair in ranges.values() for bound in pair)


def test_declared_storage_ranges_lets_a_missing_reservoir_raise() -> None:
    with pytest.raises(KeyError, match="reservoir"):
        declared_storage_ranges([{"id": 3}])


def test_cover_adds_a_flat_row_at_a_declared_minimum_below_the_curve() -> None:
    volumes, heights, areas = cover_storage_range(
        [100.0, 200.0], [310.0, 320.0], [5.0, 6.0], (40.0, 200.0)
    )

    assert volumes == [40.0, 100.0, 200.0]
    assert heights == [310.0, 310.0, 320.0]
    assert areas == [5.0, 5.0, 6.0]


def test_cover_adds_a_flat_row_at_a_declared_maximum_above_the_curve() -> None:
    volumes, heights, areas = cover_storage_range(
        [100.0, 200.0], [310.0, 320.0], [5.0, 6.0], (100.0, 260.0)
    )

    assert volumes == [100.0, 200.0, 260.0]
    assert heights == [310.0, 320.0, 320.0]
    assert areas == [5.0, 6.0, 6.0]


def test_cover_turns_a_single_point_into_a_flat_segment() -> None:
    assert cover_storage_range([232.54], [500.0], [10.0], (0.0, 232.54)) == (
        [0.0, 232.54],
        [500.0, 500.0],
        [10.0, 10.0],
    )
    assert cover_storage_range([232.54], [500.0], [10.0], (0.0, 300.0)) == (
        [0.0, 232.54, 300.0],
        [500.0, 500.0, 500.0],
        [10.0, 10.0, 10.0],
    )


def test_cover_leaves_a_curve_that_covers_the_range_unchanged() -> None:
    volumes, heights, areas = [100.0, 200.0], [310.0, 320.0], [5.0, 6.0]

    assert cover_storage_range(volumes, heights, areas, (100.0, 200.0)) == (
        volumes,
        heights,
        areas,
    )
    assert cover_storage_range(volumes, heights, areas, (150.0, 180.0)) == (
        volumes,
        heights,
        areas,
    )
    within_tolerance = (100.0 * (1 - 1e-12), 200.0 * (1 + 1e-12))
    assert cover_storage_range(volumes, heights, areas, within_tolerance) == (
        volumes,
        heights,
        areas,
    )


def test_cover_never_changes_its_inputs() -> None:
    volumes, heights, areas = [100.0], [310.0], [5.0]

    cover_storage_range(volumes, heights, areas, (0.0, 200.0))

    assert (volumes, heights, areas) == ([100.0], [310.0], [5.0])
