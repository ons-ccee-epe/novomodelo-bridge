"""Unit tests for the geometry rules both conversion tracks share."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import pytest

from novomodelo_bridge.core.hydro_geometry import (
    AREA_PLATEAU_HM3,
    BREAKPOINT_DEDUP_HM3,
    VHA_CURVE_POINTS,
    cover_storage_range,
    declared_storage_ranges,
    invert_forebay_cota,
    sample_vha_curve,
)
from novomodelo_bridge.core.productivity import evaluate_cota

_VC = (300.0, 0.02, -5e-6, 0.0, 0.0)
_CA = (0.0, 0.0, 1e-3, 0.0, 0.0)
# A 10 hm³ grid step at VHA_CURVE_POINTS.
_VMIN, _VMAX = 0.0, 990.0


def _curve(
    extra_volumes: Sequence[float] = (), plateau_volumes: Sequence[float] = ()
) -> tuple[list[float], list[float], list[float]]:
    return sample_vha_curve(
        _VC,
        _CA,
        _VMIN,
        _VMAX,
        extra_volumes=extra_volumes,
        plateau_volumes=plateau_volumes,
    )


def _area_at(volume: float) -> float:
    return evaluate_cota(_CA, evaluate_cota(_VC, volume))


def _strictly_increasing(values: Sequence[float]) -> bool:
    return all(a < b for a, b in zip(values, values[1:], strict=False))


def _enclosing_interval(volumes: Sequence[float], v: float) -> tuple[int, int]:
    """The rows ``(l, r)`` novomodelo's ``evaporation.rs::area_derivative``
    reads at *v*: the edge interval outside the table, else the binary search
    that keeps ``volumes[l] <= v``. The contract the area plateau is built on."""
    if v <= volumes[0]:
        return 0, 1
    if v >= volumes[-1]:
        return len(volumes) - 2, len(volumes) - 1
    lo, hi = 0, len(volumes) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if volumes[mid] <= v:
            lo = mid
        else:
            hi = mid
    return lo, hi


def _mirrored_area(volumes: Sequence[float], areas: Sequence[float], v: float) -> float:
    """novomodelo's ``evaporation.rs::interpolate_area``."""
    if v <= volumes[0]:
        return areas[0]
    if v >= volumes[-1]:
        return areas[-1]
    lo, hi = _enclosing_interval(volumes, v)
    slope = (areas[hi] - areas[lo]) / (volumes[hi] - volumes[lo])
    return areas[lo] + slope * (v - volumes[lo])


def _mirrored_area_slope(
    volumes: Sequence[float], areas: Sequence[float], v: float
) -> float:
    """novomodelo's ``evaporation.rs::area_derivative``."""
    lo, hi = _enclosing_interval(volumes, v)
    return (areas[hi] - areas[lo]) / (volumes[hi] - volumes[lo])


def _mirrored_forebay_height(
    volumes: Sequence[float], heights: Sequence[float], v: float
) -> float:
    """novomodelo's ``geometry.rs::ForebayTable::height``."""
    v = min(max(v, volumes[0]), volumes[-1])
    lo, hi = _enclosing_interval(volumes, v)
    slope = (heights[hi] - heights[lo]) / (volumes[hi] - volumes[lo])
    return heights[lo] + slope * (v - volumes[lo])


def test_vha_curve_constants() -> None:
    assert VHA_CURVE_POINTS == 100
    assert BREAKPOINT_DEDUP_HM3 == pytest.approx(0.1)
    assert AREA_PLATEAU_HM3 == pytest.approx(0.2)


def test_curve_without_extras_is_the_uniform_grid() -> None:
    volumes, heights, areas = _curve()

    assert volumes == pytest.approx([10.0 * i for i in range(VHA_CURVE_POINTS)])
    assert heights == pytest.approx([evaluate_cota(_VC, v) for v in volumes])
    assert areas == pytest.approx([evaluate_cota(_CA, h) for h in heights])


@pytest.mark.parametrize("vmax", [500.0, 400.0])
def test_a_range_without_width_samples_its_minimum_once(vmax: float) -> None:
    volumes, heights, areas = sample_vha_curve(_VC, _CA, 500.0, vmax)

    assert volumes == pytest.approx([500.0])
    assert heights == pytest.approx([evaluate_cota(_VC, 500.0)])
    assert len(areas) == 1
    with_extras = sample_vha_curve(_VC, _CA, 500.0, vmax, extra_volumes=[450.0, 700.0])
    assert with_extras[0] == pytest.approx([500.0])


def test_curve_heights_and_areas_never_go_negative() -> None:
    _, heights, areas = sample_vha_curve(
        (-10.0, 0.02, 0.0, 0.0, 0.0), (-5.0, 0.0, 0.0, 0.0, 0.0), 0.0, 990.0
    )

    assert min(heights) == pytest.approx(0.0)
    assert areas == pytest.approx([0.0] * VHA_CURVE_POINTS)


def test_curve_rejects_fewer_than_one_point() -> None:
    with pytest.raises(ValueError, match="n_points"):
        sample_vha_curve(_VC, _CA, _VMIN, _VMAX, n_points=0)


def test_an_extra_volume_away_from_the_grid_becomes_a_breakpoint() -> None:
    v_star = 505.0

    volumes, heights, _ = _curve(extra_volumes=[v_star])

    matches = [i for i, v in enumerate(volumes) if v == pytest.approx(v_star, abs=1e-9)]
    assert len(matches) == 1
    assert _strictly_increasing(volumes)
    assert heights[matches[0]] == pytest.approx(evaluate_cota(_VC, v_star), abs=0.01)


def test_extra_volumes_near_a_sampled_volume_are_dropped() -> None:
    uniform, _, _ = _curve()

    volumes, _, _ = _curve(extra_volumes=[500.05, 499.95, -3.0, 1200.0])

    assert len(volumes) == len(uniform)


def test_extra_volumes_near_each_other_keep_the_lowest() -> None:
    volumes, _, _ = _curve(extra_volumes=[505.05, 505.0])

    assert len(volumes) == VHA_CURVE_POINTS + 1
    assert [v for v in volumes if 500.0 < v < 510.0] == pytest.approx([505.0])


def test_areas_follow_the_heights_except_at_plateau_twins() -> None:
    plateaus = [303.7, 700.0]
    twins = [p + AREA_PLATEAU_HM3 for p in plateaus]

    volumes, heights, areas = _curve(extra_volumes=[505.0], plateau_volumes=plateaus)

    for volume, height, area in zip(volumes, heights, areas, strict=True):
        if volume not in twins:
            assert area == pytest.approx(evaluate_cota(_CA, height), abs=0.1)
    assert all(a <= b for a, b in zip(areas, areas[1:], strict=False))


def test_an_interior_plateau_holds_its_area_with_zero_slope() -> None:
    p = 503.7

    volumes, _, areas = _curve(plateau_volumes=[p])

    assert p in volumes
    assert p + AREA_PLATEAU_HM3 in volumes
    for volume in (p, p + AREA_PLATEAU_HM3):
        assert areas[volumes.index(volume)] == pytest.approx(_area_at(p), abs=0.1)
    assert _strictly_increasing(volumes)
    assert _mirrored_area_slope(volumes, areas, p) == pytest.approx(0.0)
    assert _mirrored_area(volumes, areas, p) == pytest.approx(_area_at(p), abs=0.1)


def test_a_plateau_replaces_the_sampled_volumes_it_covers() -> None:
    p = 499.95

    volumes, _, _ = _curve(plateau_volumes=[p])

    assert [
        v
        for v in volumes
        if p - BREAKPOINT_DEDUP_HM3 < v < p + AREA_PLATEAU_HM3 + BREAKPOINT_DEDUP_HM3
    ] == [p, p + AREA_PLATEAU_HM3]
    assert [v for v in volumes if 480.0 < v < 520.0] == pytest.approx(
        [490.0, p, p + AREA_PLATEAU_HM3, 510.0]
    )


@pytest.mark.parametrize(
    ("requested", "plateau"),
    [(_VMIN, _VMIN), (_VMAX, _VMAX), (-5.0, _VMIN), (1200.0, _VMAX)],
)
def test_a_plateau_at_either_end_of_the_range_has_zero_slope(
    requested: float, plateau: float
) -> None:
    volumes, _, areas = _curve(plateau_volumes=[requested])

    assert plateau in volumes
    assert plateau + AREA_PLATEAU_HM3 in volumes
    assert _strictly_increasing(volumes)
    assert _mirrored_area_slope(volumes, areas, plateau) == pytest.approx(0.0)


def test_plateaus_closer_than_the_plateau_width_share_one() -> None:
    p = 503.7

    volumes, _, areas = _curve(plateau_volumes=[p + 0.1, p])

    assert [v for v in volumes if p - 1.0 < v < p + 1.0] == [p, p + AREA_PLATEAU_HM3]
    for v in (p, p + 0.1):
        assert _mirrored_area_slope(volumes, areas, v) == pytest.approx(0.0)


@pytest.mark.parametrize("plateaus", [[500.0, 500.2], [500.0, 500.2, 500.4]])
def test_a_plateau_on_an_earlier_plateau_row_extends_it_at_the_same_area(
    plateaus: list[float],
) -> None:
    volumes, _, areas = _curve(plateau_volumes=plateaus)

    assert [v for v in volumes if 499.0 < v < 501.0] == [
        *plateaus,
        plateaus[-1] + AREA_PLATEAU_HM3,
    ]
    assert _strictly_increasing(volumes)
    assert all(a <= b for a, b in zip(areas, areas[1:], strict=False))
    for p in plateaus:
        assert _mirrored_area_slope(volumes, areas, p) == pytest.approx(0.0)
        assert _mirrored_area(volumes, areas, p) == pytest.approx(_area_at(plateaus[0]))


def test_every_requested_plateau_has_zero_slope() -> None:
    rng = random.Random(20261218)
    for _ in range(2000):
        center = rng.choice([_VMIN, _VMAX, rng.uniform(_VMIN, _VMAX)])
        plateaus: list[float] = []
        for _ in range(rng.randint(1, 8)):
            draw = rng.random()
            if plateaus and draw < 0.4:
                plateaus.append(rng.choice(plateaus) + AREA_PLATEAU_HM3)
            elif draw < 0.7:
                plateaus.append(round(center + rng.uniform(-1.0, 1.0), 1))
            else:
                plateaus.append(center + rng.uniform(-1.0, 1.0))

        volumes, _, areas = _curve(plateau_volumes=plateaus)

        assert _strictly_increasing(volumes), plateaus
        assert all(a <= b for a, b in zip(areas, areas[1:], strict=False)), plateaus
        for p in plateaus:
            clamped = min(max(p, _VMIN), _VMAX)
            assert _mirrored_area_slope(volumes, areas, clamped) == pytest.approx(
                0.0
            ), plateaus


def test_inverting_a_breakpoint_cota_returns_its_volume() -> None:
    volumes, heights, _ = _curve(extra_volumes=[505.0])

    for volume, height in zip(volumes, heights, strict=True):
        assert invert_forebay_cota(volumes, heights, height) == pytest.approx(
            volume, abs=1e-9
        )


def test_inverting_a_cota_between_breakpoints_reads_it_back() -> None:
    volumes, heights, _ = _curve()

    for k in range(len(volumes) - 1):
        cota = (heights[k] + heights[k + 1]) / 2
        volume = invert_forebay_cota(volumes, heights, cota)

        assert volumes[k] < volume < volumes[k + 1]
        assert _mirrored_forebay_height(volumes, heights, volume) == pytest.approx(
            cota, abs=0.01
        )


def test_a_cota_outside_the_curve_clamps_to_its_end_volume() -> None:
    volumes, heights, _ = _curve()

    assert invert_forebay_cota(volumes, heights, heights[0] - 1.0) == pytest.approx(
        volumes[0]
    )
    assert invert_forebay_cota(volumes, heights, heights[-1] + 1.0) == pytest.approx(
        volumes[-1]
    )


@pytest.mark.parametrize(
    ("heights", "cota", "volume"),
    [
        ([300.0, 300.0, 305.0, 310.0], 300.0, 0.0),
        ([300.0, 305.0, 305.0, 310.0], 305.0, 10.0),
        ([300.0, 305.0, 310.0, 310.0], 310.0, 20.0),
    ],
)
def test_a_cota_held_over_several_rows_inverts_to_the_first(
    heights: list[float], cota: float, volume: float
) -> None:
    assert invert_forebay_cota([0.0, 10.0, 20.0, 30.0], heights, cota) == pytest.approx(
        volume
    )


@pytest.mark.parametrize("cota", [400.0, 500.0, 600.0])
def test_a_one_row_curve_inverts_to_its_volume(cota: float) -> None:
    assert invert_forebay_cota([232.54], [500.0], cota) == pytest.approx(232.54)


def test_inverting_an_empty_curve_names_the_volumes() -> None:
    with pytest.raises(ValueError, match="volumes"):
        invert_forebay_cota([], [], 300.0)


@pytest.mark.parametrize("heights", [[], [300.0, 310.0], [300.0, 305.0, 310.0, 315.0]])
def test_inverting_heights_not_parallel_to_the_volumes_names_the_heights(
    heights: list[float],
) -> None:
    with pytest.raises(ValueError, match="heights"):
        invert_forebay_cota([0.0, 10.0, 20.0], heights, 305.0)


def test_inverting_a_nan_cota_names_the_cota() -> None:
    volumes, heights, _ = _curve()

    with pytest.raises(ValueError, match="cota_m"):
        invert_forebay_cota(volumes, heights, math.nan)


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
