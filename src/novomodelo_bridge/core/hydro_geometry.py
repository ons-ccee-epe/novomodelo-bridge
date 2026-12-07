"""The hydro-geometry rules both conversion tracks share."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from novomodelo_bridge.core.tolerances import relative_tolerance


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
