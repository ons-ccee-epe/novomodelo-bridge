"""The hydro-geometry rules both conversion tracks share."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from novomodelo_bridge.core.productivity import evaluate_cota
from novomodelo_bridge.core.tolerances import relative_tolerance

VHA_CURVE_POINTS: int = 100
BREAKPOINT_DEDUP_HM3: float = 0.1
AREA_PLATEAU_HM3: float = 0.2


def sample_vha_curve(
    vc_coeffs: Sequence[float],
    ca_coeffs: Sequence[float],
    vmin: float,
    vmax: float,
    n_points: int = VHA_CURVE_POINTS,
    extra_volumes: Sequence[float] = (),
    plateau_volumes: Sequence[float] = (),
) -> tuple[list[float], list[float], list[float]]:
    """One plant's VHA curve as parallel ``(volumes, heights, areas)`` lists in
    hm³, m and km², strictly increasing in volume.

    The rows are *n_points* uniform volumes over ``[vmin, vmax]`` (the single
    volume *vmin* when ``vmax <= vmin``), then each of *extra_volumes* that is
    not within :data:`BREAKPOINT_DEDUP_HM3` of a volume already sampled. Each of
    *plateau_volumes* ``p`` above the last row of the previous plateau starts a
    plateau of ``p`` and the twin ``p + AREA_PLATEAU_HM3``, both at the area at
    ``p``. A ``p`` exactly on the previous plateau's last row extends that
    plateau with one more row ``p + AREA_PLATEAU_HM3`` at its area, and any
    other ``p`` inside it is skipped. A plateau replaces every other row within
    :data:`BREAKPOINT_DEDUP_HM3` of its span, and its last row may pass *vmax*.
    Extra and plateau volumes are clamped to the range and taken in increasing
    order. Heights and areas are clamped to ``>= 0``.

    The plateau rows sit above ``p``, never below: novomodelo's
    ``evaporation.rs::area_derivative`` reads the interval whose lower row is
    the last at or below the query volume, so only a row above ``p`` at the
    same area gives a zero area slope at ``p``.

    Raises:
        ValueError: *n_points* is below 1.
    """
    if n_points < 1:
        raise ValueError(f"n_points must be at least 1, got {n_points}")
    vtop = max(vmin, vmax)
    if vmax <= vmin or n_points == 1:
        volumes = [vmin]
    else:
        step = (vmax - vmin) / (n_points - 1)
        volumes = [vmin + step * i for i in range(n_points)]

    for extra in sorted(min(max(v, vmin), vtop) for v in extra_volumes):
        if all(abs(extra - v) > BREAKPOINT_DEDUP_HM3 for v in volumes):
            volumes.append(extra)

    plateaus: list[list[float]] = []
    for p in sorted(min(max(v, vmin), vtop) for v in plateau_volumes):
        if not plateaus or p > plateaus[-1][-1]:
            plateaus.append([p, p + AREA_PLATEAU_HM3])
        elif p == plateaus[-1][-1]:
            plateaus[-1].append(p + AREA_PLATEAU_HM3)

    rows = [
        (v, v)
        for v in volumes
        if not any(
            plateau[0] - BREAKPOINT_DEDUP_HM3 < v < plateau[-1] + BREAKPOINT_DEDUP_HM3
            for plateau in plateaus
        )
    ]
    rows += [(v, plateau[0]) for plateau in plateaus for v in plateau]
    rows.sort()

    def height(volume: float) -> float:
        return max(evaluate_cota(vc_coeffs, volume), 0.0)

    return (
        [volume for volume, _ in rows],
        [height(volume) for volume, _ in rows],
        [max(evaluate_cota(ca_coeffs, height(area_at)), 0.0) for _, area_at in rows],
    )


def invert_forebay_cota(
    volumes: Sequence[float], heights: Sequence[float], cota_m: float
) -> float:
    """The volume in hm³ at which the piecewise-linear curve of *heights* (m,
    non-decreasing) over *volumes* reaches *cota_m*.

    The exact inverse of novomodelo's ``geometry.rs::ForebayTable::height`` on
    the same rows, not a root of the cota polynomial, which would land where
    novomodelo reads a different height. A cota outside
    ``[heights[0], heights[-1]]`` clamps to the end volume, and a cota held
    over several rows returns the first of them.

    Raises:
        ValueError: *volumes* is empty, *heights* is not parallel to it, or
            *cota_m* is NaN.
    """
    if not volumes:
        raise ValueError("volumes is empty: a forebay curve needs at least one row")
    if len(heights) != len(volumes):
        raise ValueError(
            f"heights has {len(heights)} rows but volumes has {len(volumes)}: "
            "a forebay curve needs one height per volume"
        )
    if math.isnan(cota_m):
        raise ValueError("cota_m is NaN: no volume reaches it")
    if cota_m <= heights[0]:
        return volumes[0]
    if cota_m > heights[-1]:
        return volumes[-1]
    upper = next(i for i in range(1, len(heights)) if heights[i] >= cota_m)
    lower = upper - 1
    shortfall = (heights[upper] - cota_m) / (heights[upper] - heights[lower])
    return volumes[upper] - shortfall * (volumes[upper] - volumes[lower])


def declared_storage_ranges(
    hydros: Sequence[Mapping[str, Any]],
) -> dict[int, tuple[float, float]]:
    """Each ``hydros.json`` entry's ``id`` mapped to the ``(min, max)`` storage in
    hm³ its ``reservoir`` declares. An entry without a ``reservoir`` raises
    ``KeyError``."""
    return {
        hydro["id"]: (
            float(hydro["reservoir"]["min_storage_hm3"]),
            float(hydro["reservoir"]["max_storage_hm3"]),
        )
        for hydro in hydros
    }


def cover_storage_range(
    volumes: Sequence[float],
    heights: Sequence[float],
    areas: Sequence[float],
    declared: tuple[float, float],
) -> tuple[list[float], list[float], list[float]]:
    """One plant's sampled curve, in increasing volume, extended to span the
    *declared* storage range novomodelo validates the geometry against.

    Each end the curve stops short of, past novomodelo's relative tolerance,
    gains one row at the declared volume with the height and area of the nearest
    sampled row, so no height or area novomodelo reads inside the curve changes.
    A curve that already covers the range is returned unchanged, and no row is
    ever removed.
    """
    low, high = declared
    out_volumes, out_heights, out_areas = list(volumes), list(heights), list(areas)
    if low < volumes[0] - relative_tolerance(volumes[0]):
        out_volumes.insert(0, low)
        out_heights.insert(0, heights[0])
        out_areas.insert(0, areas[0])
    if high > volumes[-1] + relative_tolerance(volumes[-1]):
        out_volumes.append(high)
        out_heights.append(heights[-1])
        out_areas.append(areas[-1])
    return out_volumes, out_heights, out_areas
