"""Unit tests for the geometry rules both conversion tracks share."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import cast

import pytest

from novomodelo_bridge.core.hydro_geometry import (
    AREA_PLATEAU_HM3,
    BREAKPOINT_DEDUP_HM3,
    EXTENSION_SEARCH_RANGES,
    VHA_CURVE_POINTS,
    CotaUnreachableError,
    cover_storage_range,
    declared_storage_ranges,
    invert_cota_polynomial,
    order_breaks,
    sample_vha_curve,
)
from novomodelo_bridge.core.productivity import evaluate_cota
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.novomodelo.case_writer import DEFAULT_FLOAT_DIGITS, round_floats

_VC = (300.0, 0.02, -5e-6, 0.0, 0.0)
_LINEAR_VC = (300.0, 0.02, 0.0, 0.0, 0.0)
_CA = (0.0, 0.0, 1e-3, 0.0, 0.0)
# A 10 hm³ grid step at VHA_CURVE_POINTS.
_VMIN, _VMAX = 0.0, 990.0


def _curve(
    stage_points: Sequence[tuple[float, float]] = (),
    plateau_volumes: Sequence[float] = (),
) -> tuple[list[float], list[float], list[float]]:
    return sample_vha_curve(
        _VC,
        _CA,
        _VMIN,
        _VMAX,
        stage_points=stage_points,
        plateau_volumes=plateau_volumes,
    )


def _on_polynomial(volume: float) -> tuple[float, float]:
    return volume, evaluate_cota(_VC, volume)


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
    assert EXTENSION_SEARCH_RANGES == 10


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
    with_points, _, _ = sample_vha_curve(
        _VC,
        _CA,
        500.0,
        vmax,
        stage_points=[_on_polynomial(450.0), _on_polynomial(700.0)],
    )
    assert with_points == [450.0, 500.0, 700.0]


def test_curve_heights_and_areas_never_go_negative() -> None:
    _, heights, areas = sample_vha_curve(
        (-10.0, 0.02, 0.0, 0.0, 0.0), (-5.0, 0.0, 0.0, 0.0, 0.0), 0.0, 990.0
    )

    assert min(heights) == pytest.approx(0.0)
    assert areas == pytest.approx([0.0] * VHA_CURVE_POINTS)


def test_curve_rejects_fewer_than_one_point() -> None:
    with pytest.raises(ValueError, match="n_points"):
        sample_vha_curve(_VC, _CA, _VMIN, _VMAX, n_points=0)


def test_a_repeated_stage_point_off_the_polynomial_is_one_exact_row() -> None:
    point = (505.0, 308.83)

    volumes, heights, _ = _curve(stage_points=[point, point])

    assert len(volumes) == VHA_CURVE_POINTS + 1
    assert _strictly_increasing(volumes)
    assert heights[volumes.index(505.0)] == 308.83


@pytest.mark.parametrize("point_volume", [500.05, 499.95])
def test_a_sample_near_a_stage_point_gives_way_to_it(point_volume: float) -> None:
    volumes, _, _ = _curve(stage_points=[_on_polynomial(point_volume)])

    assert point_volume in volumes
    assert 500.0 not in volumes
    assert len(volumes) == VHA_CURVE_POINTS


def test_stage_points_near_each_other_both_stay() -> None:
    volumes, _, _ = _curve(stage_points=[_on_polynomial(505.05), _on_polynomial(505.0)])

    assert len(volumes) == VHA_CURVE_POINTS + 2
    assert [v for v in volumes if 500.0 < v < 510.0] == [505.0, 505.05]


def test_two_stage_points_at_one_volume_and_two_cotas_are_refused() -> None:
    with pytest.raises(ValueError, match=r"505\.0 hm³.*308\.8 m and 308\.9 m"):
        _curve(stage_points=[(505.0, 308.8), (505.0, 308.9)])


def test_stage_points_are_exact_rows_inside_and_outside_the_range() -> None:
    step = 200 / 99
    below = [400 - k * step for k in range(1, 100) if 400 - k * step > 350.0]

    volumes, heights, _ = sample_vha_curve(
        _LINEAR_VC,
        _CA,
        400.0,
        600.0,
        stage_points=[(350.0, 307.0), (498.95, 309.979)],
    )

    rows = list(zip(volumes, heights, strict=True))
    assert (350.0, 307.0) in rows
    assert (498.95, 309.979) in rows
    assert [v for v in volumes if v < 400.0] == sorted([350.0, *below])
    assert 400 + 49 * step not in volumes


def test_the_curve_extends_above_the_range_to_the_farthest_stage_point() -> None:
    step = 200 / 99
    above = [600 + k * step for k in range(1, 25)]

    volumes, heights, _ = sample_vha_curve(
        _LINEAR_VC,
        _CA,
        400.0,
        600.0,
        stage_points=[(650.0, 313.0), (620.0, 312.4)],
    )

    assert above[-1] < 650.0 < 600 + 25 * step
    assert [v for v in volumes if v > 600.0] == sorted([*above, 620.0, 650.0])
    assert heights[-1] == 313.0


def test_the_extension_below_the_range_stops_above_volume_zero() -> None:
    volumes, _, _ = sample_vha_curve(
        _LINEAR_VC, _CA, 400.0, 600.0, stage_points=[(-50.0, 299.0)]
    )

    assert volumes[0] == -50.0
    assert volumes[1] == pytest.approx(200 / 99)


def test_a_sample_out_of_order_with_a_stage_point_is_dropped() -> None:
    sample = 400 + 50 * (200 / 99)

    curve = sample_vha_curve(
        _LINEAR_VC, _CA, 400.0, 600.0, stage_points=[(500.0, 310.03)]
    )

    volumes, heights, _ = curve
    assert evaluate_cota(_LINEAR_VC, sample) < 310.03
    assert sample not in volumes
    assert (500.0, 310.03) in zip(volumes, heights, strict=True)
    assert order_breaks(*curve) == []


def test_areas_follow_the_heights_except_at_plateau_twins() -> None:
    plateaus = [303.7, 700.0]
    twins = [p + AREA_PLATEAU_HM3 for p in plateaus]

    volumes, heights, areas = _curve(
        stage_points=[_on_polynomial(505.0)], plateau_volumes=plateaus
    )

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


@pytest.mark.parametrize("p", [_VMIN, _VMAX, _VMIN - 5.0, _VMAX + 210.0])
def test_a_plateau_at_or_past_either_end_of_the_range_has_zero_slope(
    p: float,
) -> None:
    volumes, _, areas = _curve(plateau_volumes=[p])

    assert p in volumes
    assert p + AREA_PLATEAU_HM3 in volumes
    assert _strictly_increasing(volumes)
    assert _mirrored_area_slope(volumes, areas, p) == pytest.approx(0.0)


def test_a_plateau_below_every_cota_row_reads_the_first_row_cota() -> None:
    p = _VMIN - 5.0

    volumes, heights, areas = _curve(plateau_volumes=[p])

    assert volumes[:3] == [p, p + AREA_PLATEAU_HM3, _VMIN]
    assert heights[:3] == [evaluate_cota(_VC, _VMIN)] * 3
    assert areas[0] == areas[1] == areas[2]


@pytest.mark.parametrize(
    ("stage_points", "twin_cota"),
    [
        ((), evaluate_cota(_VC, _VMAX + AREA_PLATEAU_HM3)),
        (((_VMAX, 315.0),), 315.0),
    ],
    ids=["polynomial", "last-row"],
)
def test_a_plateau_twin_past_the_last_cota_row_reads_the_higher_of_both(
    stage_points: tuple[tuple[float, float], ...], twin_cota: float
) -> None:
    volumes, heights, areas = _curve(stage_points=stage_points, plateau_volumes=[_VMAX])

    assert volumes[-2:] == [_VMAX, _VMAX + AREA_PLATEAU_HM3]
    assert heights[-1] == twin_cota
    assert areas[-1] == areas[-2]


def test_a_plateau_on_a_stage_point_starts_at_that_row() -> None:
    volumes, heights, areas = _curve(
        stage_points=[(505.0, 308.83)], plateau_volumes=[505.0]
    )

    i = volumes.index(505.0)
    assert heights[i] == 308.83
    assert volumes[i + 1] == 505.0 + AREA_PLATEAU_HM3
    assert areas[i] == areas[i + 1] == pytest.approx(evaluate_cota(_CA, 308.83))
    assert _mirrored_area_slope(volumes, areas, 505.0) == 0.0


def test_a_plateau_keeps_the_stage_point_inside_its_span() -> None:
    twin = 500.0 + AREA_PLATEAU_HM3

    volumes, heights, areas = sample_vha_curve(
        _LINEAR_VC,
        _CA,
        400.0,
        600.0,
        stage_points=[(500.05, 310.001)],
        plateau_volumes=[500.0],
    )

    rows = [volumes.index(v) for v in (500.0, 500.05, twin)]
    assert rows == [rows[0], rows[0] + 1, rows[0] + 2]
    assert len({areas[i] for i in rows}) == 1
    assert heights[rows[1]] == 310.001
    assert _mirrored_area_slope(volumes, areas, 500.0) == 0.0


@pytest.mark.parametrize(
    "offset_hm3",
    [-4e-12, 4e-12, -0.05, AREA_PLATEAU_HM3 + 0.05],
    ids=["just-below", "just-above", "within-dedup-below", "within-dedup-past-twin"],
)
def test_a_stage_point_beside_a_plateau_takes_its_area(offset_hm3: float) -> None:
    p = 505.0
    stage_volume, stage_cota = _on_polynomial(p + offset_hm3)

    volumes, heights, areas = _curve(
        stage_points=[(stage_volume, stage_cota)], plateau_volumes=[p]
    )

    assert heights[volumes.index(stage_volume)] == stage_cota
    assert areas[volumes.index(stage_volume)] == areas[volumes.index(p)]
    assert order_breaks(volumes, heights, areas) == []
    assert _mirrored_area_slope(volumes, areas, p) == 0.0


def test_a_stage_point_past_the_dedup_distance_keeps_its_own_area() -> None:
    p = 505.0
    stage_volume, stage_cota = _on_polynomial(p - 0.15)

    volumes, _, areas = _curve(
        stage_points=[(stage_volume, stage_cota)], plateau_volumes=[p]
    )

    own_area = areas[volumes.index(stage_volume)]
    assert own_area == pytest.approx(evaluate_cota(_CA, stage_cota))
    assert own_area < areas[volumes.index(p)]


def test_a_plateau_rounded_above_its_stage_volume_keeps_the_areas_in_order(
    decomp_mini_case: DecompCase,
) -> None:
    """BELO MONTE's 96.89 m volume rounds up to the plateau start the case
    writer gives it, where the cota-area polynomial reads an area 6e-11 km²
    below the stage point's own."""
    belo_monte = decomp_mini_case.hidr.loc[288]
    vc_coeffs = [float(belo_monte[f"a{i}_volume_cota"]) for i in range(5)]
    ca_coeffs = [float(belo_monte[f"a{i}_cota_area"]) for i in range(5)]
    vmin = float(belo_monte["volume_minimo"])
    vmax = float(belo_monte["volume_maximo"])
    volume = invert_cota_polynomial(vc_coeffs, 96.89, vmin, vmax)
    p = cast("float", round_floats(volume, DEFAULT_FLOAT_DIGITS))
    assert p > volume

    volumes, heights, areas = sample_vha_curve(
        vc_coeffs,
        ca_coeffs,
        vmin,
        vmax,
        stage_points=[(volume, 96.89)],
        plateau_volumes=[p],
    )

    assert order_breaks(volumes, heights, areas) == []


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
            assert _mirrored_area_slope(volumes, areas, p) == pytest.approx(0.0), (
                plateaus
            )


def test_order_breaks_lists_each_row_below_its_predecessor() -> None:
    assert order_breaks([1, 2, 3, 4], [10, 9, 11, 11], [5, 5, 4, 6]) == [1, 2]


def test_order_breaks_lists_a_row_that_repeats_its_predecessor_volume() -> None:
    assert order_breaks([1.0, 2.0, 2.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) == [2]


def test_order_breaks_refuses_sequences_of_different_lengths() -> None:
    with pytest.raises(ValueError, match="1, 2 and 2 rows"):
        order_breaks([1.0], [1.0, 2.0], [1.0, 2.0])


def test_a_cota_inside_the_range_inverts_on_the_polynomial() -> None:
    volume = invert_cota_polynomial(_LINEAR_VC, 310.0, 400.0, 600.0)

    assert volume == pytest.approx(500.0, abs=1e-6)


@pytest.mark.parametrize(("cota", "volume"), [(307.0, 350.0), (313.0, 650.0)])
def test_a_cota_past_either_end_inverts_on_the_prolonged_polynomial(
    cota: float, volume: float
) -> None:
    assert invert_cota_polynomial(_LINEAR_VC, cota, 400.0, 600.0) == pytest.approx(
        volume, abs=1e-6
    )


def test_a_cadastro_polynomial_reaches_a_cota_below_its_minimum_volume(
    decomp_mini_case: DecompCase,
) -> None:
    jirau = decomp_mini_case.hidr.loc[285]
    vc_coeffs = [float(jirau[f"a{i}_volume_cota"]) for i in range(5)]
    vmin, vmax = float(jirau["volume_minimo"]), float(jirau["volume_maximo"])

    volume = invert_cota_polynomial(vc_coeffs, 82.50, vmin, vmax)

    assert 1230.0 < volume < vmin
    assert evaluate_cota(vc_coeffs, volume) == pytest.approx(82.50, abs=1e-9)


def test_a_cota_the_polynomial_never_reaches_names_where_it_stopped() -> None:
    peaking_at_625_hm3 = (300.0, 0.02, -1.6e-5, 0.0, 0.0)

    with pytest.raises(CotaUnreachableError) as excinfo:
        invert_cota_polynomial(peaking_at_625_hm3, 320.0, 400.0, 600.0)

    assert excinfo.value.side == "above"
    assert 600.0 < excinfo.value.stopped_at_hm3 <= 630.0


def test_a_cota_below_the_polynomial_at_zero_volume_is_unreachable() -> None:
    with pytest.raises(CotaUnreachableError) as excinfo:
        invert_cota_polynomial(_LINEAR_VC, 299.0, 400.0, 600.0)

    assert excinfo.value.side == "below"
    assert excinfo.value.stopped_at_hm3 == 0.0
    assert "below" in str(excinfo.value)
    assert "299.0 m" in str(excinfo.value)


@pytest.mark.parametrize(
    ("cota", "side", "stopped_at"),
    [
        (350.0, "below", 5000.0 - EXTENSION_SEARCH_RANGES * 100.0),
        (450.0, "above", 5100.0 + EXTENSION_SEARCH_RANGES * 100.0),
    ],
)
def test_a_cota_past_the_search_limit_is_unreachable(
    cota: float, side: str, stopped_at: float
) -> None:
    with pytest.raises(CotaUnreachableError) as excinfo:
        invert_cota_polynomial(_LINEAR_VC, cota, 5000.0, 5100.0)

    assert excinfo.value.side == side
    assert excinfo.value.stopped_at_hm3 == pytest.approx(stopped_at)


@pytest.mark.parametrize("cota", [math.nan, math.inf, -math.inf])
def test_inverting_the_polynomial_at_a_non_finite_cota_names_the_cota(
    cota: float,
) -> None:
    with pytest.raises(ValueError, match="cota_m") as excinfo:
        invert_cota_polynomial(_LINEAR_VC, cota, 400.0, 600.0)

    assert excinfo.type is ValueError


@pytest.mark.parametrize("vmax", [400.0, 300.0])
def test_inverting_the_polynomial_over_a_range_without_width_names_the_range(
    vmax: float,
) -> None:
    with pytest.raises(ValueError, match="not below vmax") as excinfo:
        invert_cota_polynomial(_LINEAR_VC, 305.0, 400.0, vmax)

    assert excinfo.type is ValueError


def test_inverting_a_polynomial_falling_over_the_range_names_its_end_cotas() -> None:
    falling = (316.0, -0.02, 0.0, 0.0, 0.0)

    with pytest.raises(ValueError, match="reads .* m at vmin") as excinfo:
        invert_cota_polynomial(falling, 310.0, 400.0, 600.0)

    assert excinfo.type is ValueError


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
