"""The hydro-geometry rules both conversion tracks share."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import accumulate, count, pairwise, takewhile
from typing import Any, Literal, NamedTuple

import numpy as np

from novomodelo_bridge.core.diagnostics import Diagnostic, DiagnosticTable, Severity
from novomodelo_bridge.core.productivity import evaluate_cota
from novomodelo_bridge.core.tolerances import relative_tolerance

VHA_CURVE_POINTS: int = 100
BREAKPOINT_DEDUP_HM3: float = 0.1
AREA_PLATEAU_HM3: float = 0.2
#: How far past an end of the physical range, in widths of that range, a cota
#: is sought on the prolonged polynomial.
EXTENSION_SEARCH_RANGES: int = 10


def extension_reach(vmin: float, vmax: float) -> tuple[float, float]:
    """The ``(floor, ceiling)`` volumes in hm³ out to which a polynomial is
    prolonged past ``[vmin, vmax]``: :data:`EXTENSION_SEARCH_RANGES` range
    widths each way, never below volume 0."""
    reach = EXTENSION_SEARCH_RANGES * (vmax - vmin)
    return max(vmin - reach, 0.0), vmax + reach


class CotaUnreachableError(ValueError):
    """The cota polynomial, prolonged past the *side* end of its physical range,
    never reaches the cota sought; *stopped_at_hm3* is the last volume examined."""

    def __init__(
        self, side: Literal["below", "above"], cota_m: float, stopped_at_hm3: float
    ) -> None:
        super().__init__(
            f"the cota polynomial prolonged {side} its physical range never "
            f"reaches {cota_m} m: the search stopped at {stopped_at_hm3} hm³"
        )
        self.side = side
        self.stopped_at_hm3 = stopped_at_hm3


def sample_vha_curve(
    vc_coeffs: Sequence[float],
    ca_coeffs: Sequence[float],
    vmin: float,
    vmax: float,
    n_points: int = VHA_CURVE_POINTS,
    stage_points: Sequence[tuple[float, float]] = (),
    plateau_volumes: Sequence[float] = (),
) -> tuple[list[float], list[float], list[float]]:
    """One plant's VHA curve as parallel ``(volumes, heights, areas)`` lists in
    hm³, m and km², strictly increasing in volume. The curve is built, never
    checked: :func:`order_breaks` finds the rows whose height or area falls.

    The cota rows are the polynomial at *n_points* uniform volumes over
    ``[vmin, vmax]`` (the single volume *vmin* when ``vmax <= vmin``), at the
    same step past each end of the range while strictly short of the farthest
    of *stage_points* on that side and above volume 0, and each ``(volume hm³,
    cota m)`` of *stage_points* as an exact row at any volume. A stage point is
    never dropped: a sample within :data:`BREAKPOINT_DEDUP_HM3` of it, or out of
    cota order with it, is.

    Each of *plateau_volumes* ``p`` above the last row of the previous plateau
    starts a plateau of ``p`` and the twin ``p + AREA_PLATEAU_HM3``. A ``p``
    exactly on the previous plateau's last row extends that plateau with one
    more row ``p + AREA_PLATEAU_HM3``, and any other ``p`` inside it is skipped.
    A plateau row on a stage point is that row; any other reads the cota rows
    linearly, held flat below the first, and above the last at the higher of
    the polynomial and the last row. A plateau drops every sample within
    :data:`BREAKPOINT_DEDUP_HM3` of its span, and every row in its closed span,
    and every stage point within :data:`BREAKPOINT_DEDUP_HM3` of it, takes the
    area at ``p``: a ``p`` the case writer rounded lies a rounding error off its
    month's stage point, whose own area the cota-area polynomial can put above
    the plateau's. Sample heights and areas are clamped to ``>= 0``.

    The plateau rows sit above ``p``, never below: novomodelo's
    ``evaporation.rs::area_derivative`` reads the interval whose lower row is
    the last at or below the query volume, so only a row above ``p`` at the
    same area gives a zero area slope at ``p``.

    Raises:
        ValueError: *n_points* is below 1, or two stage points share a volume
            at different cotas.
    """
    if n_points < 1:
        raise ValueError(f"n_points must be at least 1, got {n_points}")
    points: dict[float, float] = {}
    for volume, cota in stage_points:
        if points.setdefault(volume, cota) != cota:
            raise ValueError(
                f"two stage points at {volume} hm³ read different cotas: "
                f"{points[volume]} m and {cota} m"
            )

    if vmax <= vmin or n_points == 1:
        samples = [vmin]
    else:
        step = (vmax - vmin) / (n_points - 1)
        floor = max(min(points, default=vmin), 0.0)
        ceiling = max(points, default=vmax)
        samples = [
            *(vmin + step * i for i in range(n_points)),
            *takewhile(lambda v: v > floor, (vmin - step * k for k in count(1))),
            *takewhile(lambda v: v < ceiling, (vmax + step * k for k in count(1))),
        ]

    cota_rows = dict(points)
    for volume in samples:
        cota = max(evaluate_cota(vc_coeffs, volume), 0.0)
        if not any(
            abs(volume - point_volume) < BREAKPOINT_DEDUP_HM3
            or (volume < point_volume and cota > point_cota)
            or (volume > point_volume and cota < point_cota)
            for point_volume, point_cota in points.items()
        ):
            cota_rows[volume] = cota
    cota_volumes = sorted(cota_rows)
    cota_heights = [cota_rows[volume] for volume in cota_volumes]

    plateaus: list[list[float]] = []
    for p in sorted(plateau_volumes):
        if not plateaus or p > plateaus[-1][-1]:
            plateaus.append([p, p + AREA_PLATEAU_HM3])
        elif p == plateaus[-1][-1]:
            plateaus[-1].append(p + AREA_PLATEAU_HM3)

    rows = {
        volume: cota
        for volume, cota in cota_rows.items()
        if volume in points
        or not any(
            span[0] - BREAKPOINT_DEDUP_HM3 < volume < span[-1] + BREAKPOINT_DEDUP_HM3
            for span in plateaus
        )
    }
    for span in plateaus:
        for volume in span:
            if volume in points:
                continue
            if volume > cota_volumes[-1]:
                rows[volume] = max(evaluate_cota(vc_coeffs, volume), cota_heights[-1])
            else:
                rows[volume] = float(np.interp(volume, cota_volumes, cota_heights))

    def area_cota(volume: float) -> float:
        span = next((s for s in plateaus if s[0] <= volume <= s[-1]), None)
        if span is None and volume in points:
            span = next(
                (
                    s
                    for s in plateaus
                    if s[0] - BREAKPOINT_DEDUP_HM3
                    < volume
                    < s[-1] + BREAKPOINT_DEDUP_HM3
                ),
                None,
            )
        return rows[volume] if span is None else rows[span[0]]

    volumes = sorted(rows)
    area_cotas = [area_cota(volume) for volume in volumes]
    return (
        volumes,
        [rows[volume] for volume in volumes],
        [max(evaluate_cota(ca_coeffs, cota), 0.0) for cota in area_cotas],
    )


def order_breaks(
    volumes: Sequence[float], heights: Sequence[float], areas: Sequence[float]
) -> list[int]:
    """The rows ``i >= 1`` of a VHA curve whose volume does not rise above row
    ``i - 1``'s, or whose height or area falls below it.

    Raises:
        ValueError: the three sequences differ in length.
    """
    if not len(volumes) == len(heights) == len(areas):
        raise ValueError(
            f"volumes, heights and areas have {len(volumes)}, {len(heights)} and "
            f"{len(areas)} rows: a VHA curve needs one height and one area per volume"
        )
    return [
        i
        for i in range(1, len(volumes))
        if volumes[i] <= volumes[i - 1]
        or heights[i] < heights[i - 1]
        or areas[i] < areas[i - 1]
    ]


class AreaDip(NamedTuple):
    """The rows of a VHA curve whose area :func:`hold_area_dips` raised: their
    first and last volume in hm³ and the largest raise in km²."""

    first_volume_hm3: float
    last_volume_hm3: float
    max_raise_km2: float


def hold_area_dips(
    volumes: Sequence[float], areas: Sequence[float]
) -> tuple[list[float], AreaDip | None]:
    """*areas* with each one below an earlier area raised to it, and the
    :class:`AreaDip` raised. A curve whose area never falls past novomodelo's
    relative tolerance is returned unchanged, with ``None``."""
    if not any(
        area < previous - relative_tolerance(previous)
        for previous, area in pairwise(areas)
    ):
        return list(areas), None
    # TRACKED NOVOMODELO-GAP (C59): novomodelo refuses a geometry whose area
    # falls as the volume rises, which a cota-area polynomial can do near an
    # end of its range; the hydro-geometry-area-flattened warning lists the plants.
    held = list(accumulate(areas, max))
    raised = [i for i, area in enumerate(areas) if held[i] > area]
    return held, AreaDip(
        volumes[raised[0]],
        volumes[raised[-1]],
        max(held[i] - areas[i] for i in raised),
    )


def area_dips_diagnostic(dips: Sequence[tuple[int, str, AreaDip]]) -> Diagnostic:
    """WARNING listing the ``(code, name, dip)`` plants of :func:`hold_area_dips`."""
    return Diagnostic(
        code="hydro-geometry-area-flattened",
        severity=Severity.WARNING,
        category="Hydro geometry",
        title=f"Reservoir area held flat where it falls ({len(dips)})",
        summary=(
            "The level-to-area polynomial of the listed plants gives a smaller "
            "area at a larger volume over part of the storage range. Novomodelo "
            "does not accept that, so system/hydro_geometry.parquet holds the "
            "area at the largest value below that volume, and the plants' "
            "evaporation there is computed on a larger area than in the source "
            "model."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "Raised from (hm³)",
                "Raised to (hm³)",
                "Max area change (km²)",
            ],
            rows=[
                [
                    code,
                    name,
                    round(dip.first_volume_hm3, 2),
                    round(dip.last_volume_hm3, 2),
                    float(f"{dip.max_raise_km2:.3g}"),
                ]
                for code, name, dip in dips
            ],
            justify=["right", "left", "right", "right", "right"],
        ),
    )


def invert_cota_polynomial(
    vc_coeffs: Sequence[float], cota_m: float, vmin: float, vmax: float
) -> float:
    """The volume in hm³ at which the volume→cota polynomial *vc_coeffs* reads
    *cota_m* m, to within 1e-9 m.

    A cota between the polynomial's cotas at *vmin* and *vmax* inverts inside
    that range. A cota past either end inverts on the polynomial prolonged past
    that end: the search steps away from it on the :data:`VHA_CURVE_POINTS` grid
    for as long as the cota moves strictly toward *cota_m*, never below volume
    0 and at most :data:`EXTENSION_SEARCH_RANGES` range widths out.

    Raises:
        CotaUnreachableError: the prolonged polynomial stops moving toward
            *cota_m*, or reaches volume 0 or the search limit first.
        ValueError: *cota_m* is not finite, *vmin* is not below *vmax*, or the
            polynomial reads a higher cota at *vmin* than at *vmax*.
    """
    if not math.isfinite(cota_m):
        raise ValueError(f"cota_m is {cota_m}: no volume reaches it")
    if not vmin < vmax:
        raise ValueError(f"vmin ({vmin} hm³) is not below vmax ({vmax} hm³)")
    h_lo = evaluate_cota(vc_coeffs, vmin)
    h_hi = evaluate_cota(vc_coeffs, vmax)
    if not h_lo <= h_hi:
        raise ValueError(
            f"the cota polynomial reads {h_lo} m at vmin ({vmin} hm³), above its "
            f"{h_hi} m at vmax ({vmax} hm³)"
        )
    if cota_m < h_lo:
        lower, upper = _bracket_past_end(vc_coeffs, cota_m, vmin, vmax, "below")
    elif cota_m > h_hi:
        lower, upper = _bracket_past_end(vc_coeffs, cota_m, vmin, vmax, "above")
    else:
        lower, upper = vmin, vmax
    return _bisect_cota(vc_coeffs, cota_m, lower, upper)


def _bracket_past_end(
    vc_coeffs: Sequence[float],
    cota_m: float,
    vmin: float,
    vmax: float,
    side: Literal["below", "above"],
) -> tuple[float, float]:
    """The search step past the *side* end of ``[vmin, vmax]`` over which the
    prolonged polynomial crosses *cota_m*, as ``(lower, upper)`` volumes."""
    below = side == "below"
    start, sign = (vmin, -1.0) if below else (vmax, 1.0)
    floor, ceiling = extension_reach(vmin, vmax)
    boundary = floor if below else ceiling
    step = (vmax - vmin) / (VHA_CURVE_POINTS - 1)
    volume, cota = start, evaluate_cota(vc_coeffs, start)
    k = 0
    while volume != boundary:
        k += 1
        next_volume = (
            max(start - k * step, floor) if below else min(start + k * step, ceiling)
        )
        next_cota = evaluate_cota(vc_coeffs, next_volume)
        if sign * (next_cota - cota) <= 0.0:
            raise CotaUnreachableError(side, cota_m, next_volume)
        if sign * (next_cota - cota_m) >= 0.0:
            return min(volume, next_volume), max(volume, next_volume)
        volume, cota = next_volume, next_cota
    raise CotaUnreachableError(side, cota_m, volume)


def _bisect_cota(
    vc_coeffs: Sequence[float], cota_m: float, lower: float, upper: float
) -> float:
    """The volume in ``[lower, upper]`` at which *vc_coeffs* reads *cota_m*,
    given a cota at or below *cota_m* at *lower* and at or above it at *upper*."""
    for _ in range(100):
        middle = 0.5 * (lower + upper)
        if evaluate_cota(vc_coeffs, middle) < cota_m:
            lower = middle
        else:
            upper = middle
    return 0.5 * (lower + upper)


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
