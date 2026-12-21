"""Each stage's operating volume and forebay cota of a plant whose ``AC``
registers set its level.

The ``AC VOLMIN = VOLMAX`` level in force at a stage sets its volume and the
``AC COTVOL`` cota its forebay cota; a stage with only one of them takes the
other from the base cadastro polynomial, prolonged past the physical storage
range. Findings are :class:`StageVolume` fields, never emitted: the caller that
sees every plant emits them. :func:`monthly_reference_volumes` folds the stage
volumes into the plant's monthly evaporation reference volumes, and
:func:`declared_storage_range` widens the plant's declared storage range out to
them.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, cast

from novomodelo_bridge.core.diagnostics import format_stage_ranges
from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.core.hydro_geometry import (
    BREAKPOINT_DEDUP_HM3,
    EXTENSION_SEARCH_RANGES,
    VHA_CURVE_POINTS,
    CotaUnreachableError,
    invert_cota_polynomial,
    order_breaks,
    sample_vha_curve,
)
from novomodelo_bridge.core.productivity import evaluate_cota
from novomodelo_bridge.core.tolerances import relative_tolerance
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    _ac_cotvol_cota,
    _ac_level_hm3,
    effective_storage_range,
    is_reservoir,
    storage_envelope,
)
from novomodelo_bridge.novomodelo.case_writer import round_floats

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from novomodelo_bridge.decomp.converters.cadastro.effective import (
        EffectiveCadastro,
    )
    from novomodelo_bridge.decomp.temporal import OperativeStage

#: Gap in m within which two cotas name the same forebay level.
COTA_TOLERANCE_M: float = 0.01

_SIDE_WORDS: dict[Literal["below", "above"], str] = {
    "below": "below its minimum",
    "above": "above its maximum",
}
_REGISTER_RULES: dict[str, frozenset[str]] = {
    "AC COTVOL": frozenset({"cotvol-level", "cotvol"}),
    "AC VOLMIN/VOLMAX": frozenset({"cotvol-level", "level"}),
}


@dataclass(frozen=True)
class StageVolume:
    """One stage's volume and forebay cota, resolved by the ``AC`` registers
    in force there, which *rule* names:

    - ``"cotvol-level"``: ``AC COTVOL`` and ``AC VOLMIN = VOLMAX``; the level
      is the volume and the ``COTVOL`` cota the forebay cota.
    - ``"cotvol"``: ``AC COTVOL`` alone; the volume is where the base
      polynomial reaches the ``COTVOL`` cota.
    - ``"level"``: ``AC VOLMIN = VOLMAX`` alone; the forebay cota is the base
      polynomial's at the level.
    - ``"reference"``: neither, on a run-of-river plant; the volume is the
      stage's :func:`effective_storage_range` floor and the forebay cota the
      base polynomial's there.

    ``fitting_volume_hm3`` and ``reference_volume_hm3`` are the same volume.
    ``cotvol_cota_m`` is the ``COTVOL`` cota, ``None`` without one.
    ``extended_side`` names the side of the physical storage range the volume
    lies past, ``None`` inside it. ``conference_delta_m``, set on a
    ``"cotvol-level"`` stage only, is the base polynomial's cota at the level
    minus ``cotvol_cota_m``. ``ac_point_out_of_order`` is ``True`` on a
    ``"cotvol-level"`` stage whose ``AC`` point :func:`plant_stage_volumes`
    refused: the stage holds the ``"cotvol"`` volume at its ``COTVOL`` cota,
    keeping its *rule* and ``conference_delta_m``.
    """

    rule: Literal["cotvol-level", "cotvol", "level", "reference"]
    fitting_volume_hm3: float
    reference_volume_hm3: float
    forebay_cota_m: float
    cotvol_cota_m: float | None
    extended_side: Literal["below", "above"] | None
    conference_delta_m: float | None
    ac_point_out_of_order: bool


def _check_finite_cotvol_cota(cotvol_cota_m: float) -> None:
    if not math.isfinite(cotvol_cota_m):
        raise ValueError(
            f"the AC COTVOL cota is {cotvol_cota_m} m: no storage volume reaches it"
        )


def _extended_side(
    volume_hm3: float, vmin: float, vmax: float
) -> Literal["below", "above"] | None:
    if volume_hm3 < vmin - relative_tolerance(vmin):
        return "below"
    if volume_hm3 > vmax + relative_tolerance(vmax):
        return "above"
    return None


def _check_level_in_reach(
    effective: EffectiveCadastro,
    code: int,
    stage: int,
    level_hm3: float,
    vmin: float,
    vmax: float,
) -> None:
    """Refuse an ``AC VOLMIN = VOLMAX`` level past the stretch
    :func:`invert_cota_polynomial` prolongs the polynomial over, so every rule
    shares its limit."""
    if not math.isfinite(level_hm3):
        raise ValueError(
            f"the AC VOLMIN/VOLMAX level is {level_hm3} hm³: no storage volume holds it"
        )
    reach = EXTENSION_SEARCH_RANGES * (vmax - vmin)
    floor, ceiling = max(vmin - reach, 0.0), vmax + reach
    side = _extended_side(level_hm3, floor, ceiling)
    if side is None:
        return
    raise FieldParseError(
        f"hidr.dat: the volume-cota polynomial of plant {code} "
        f"({effective.plant_names()[code]}) is prolonged {_SIDE_WORDS[side]} "
        f"volume as far as {round(floor if side == 'below' else ceiling, 3)} "
        f"hm³; the AC VOLMIN/VOLMAX level {round(level_hm3, 3)} hm³ of stage "
        f"{stage} lies beyond it.",
        path="hidr.dat",
        field="volume-cota polynomial",
    )


def resolve_stage_volume(
    cotvol_cota_m: float,
    vc_coeffs: Sequence[float],
    vmin: float,
    vmax: float,
) -> StageVolume:
    """The ``"cotvol"`` :class:`StageVolume` at *cotvol_cota_m* on the
    volume→cota polynomial *vc_coeffs*, by :func:`invert_cota_polynomial` over
    the physical storage range ``[vmin, vmax]`` (hm³). A cota past an end of
    the range by at most :data:`COTA_TOLERANCE_M` takes that end's volume.

    Raises:
        CotaUnreachableError: the polynomial prolonged past the range never
            reaches *cotvol_cota_m*.
        ValueError: *cotvol_cota_m* is not finite, or the polynomial cannot be
            inverted over ``[vmin, vmax]``.
    """
    _check_finite_cotvol_cota(cotvol_cota_m)
    cota_at_vmin = evaluate_cota(vc_coeffs, vmin)
    cota_at_vmax = evaluate_cota(vc_coeffs, vmax)
    if cota_at_vmin - COTA_TOLERANCE_M <= cotvol_cota_m < cota_at_vmin:
        volume = vmin
    elif cota_at_vmax < cotvol_cota_m <= cota_at_vmax + COTA_TOLERANCE_M:
        volume = vmax
    else:
        volume = invert_cota_polynomial(vc_coeffs, cotvol_cota_m, vmin, vmax)
    return StageVolume(
        rule="cotvol",
        fitting_volume_hm3=volume,
        reference_volume_hm3=volume,
        forebay_cota_m=cotvol_cota_m,
        cotvol_cota_m=cotvol_cota_m,
        extended_side=_extended_side(volume, vmin, vmax),
        conference_delta_m=None,
        ac_point_out_of_order=False,
    )


@contextmanager
def _stage_resolution_errors(
    effective: EffectiveCadastro, code: int, stage: int, cotvol_cota_m: float
) -> Generator[None]:
    try:
        yield
    except CotaUnreachableError as exc:
        raise FieldParseError(
            f"hidr.dat: the volume-cota polynomial of plant {code} "
            f"({effective.plant_names()[code]}) does not reach the AC COTVOL "
            f"level {round(cotvol_cota_m, 3)} m of stage {stage}; prolonged "
            f"{_SIDE_WORDS[exc.side]} volume it stops at "
            f"{round(exc.stopped_at_hm3, 3)} hm³.",
            path="hidr.dat",
            field="volume-cota polynomial",
        ) from exc
    except ValueError as exc:
        raise ValueError(f"plant {code}, stage {stage}: {exc}") from exc


def _ac_point_refused(
    stage_volume: StageVolume,
    accepted: Sequence[tuple[float, float]],
    vc_coeffs: Sequence[float],
    ca_coeffs: Sequence[float],
    vmin: float,
    vmax: float,
) -> bool:
    volume, cota = stage_volume.fitting_volume_hm3, stage_volume.forebay_cota_m
    if any(v == volume and c != cota for v, c in accepted):
        return True
    volumes, heights, areas = sample_vha_curve(
        vc_coeffs,
        ca_coeffs,
        vmin,
        vmax,
        VHA_CURVE_POINTS,
        stage_points=[*accepted, (volume, cota)],
    )
    row = volumes.index(volume)
    if {row, row + 1} & set(order_breaks(volumes, heights, areas)):
        return True
    delta = stage_volume.conference_delta_m
    if delta is not None and abs(delta) <= COTA_TOLERANCE_M:
        return False
    # The polynomial's own point at the volume carries the reference table as
    # far past the range as the AC point does, so a sample the AC point drops
    # there also counts as lost.
    reference_points = (
        accepted
        if any(v == volume for v, _ in accepted)
        else [*accepted, (volume, max(evaluate_cota(vc_coeffs, volume), 0.0))]
    )
    reference_volumes, _, _ = sample_vha_curve(
        vc_coeffs,
        ca_coeffs,
        vmin,
        vmax,
        VHA_CURVE_POINTS,
        stage_points=reference_points,
    )
    return any(
        abs(lost - volume) > BREAKPOINT_DEDUP_HM3
        for lost in set(reference_volumes).difference(volumes)
    )


def _check_one_cota_per_volume(
    code: int, kept: Sequence[tuple[int, float, float]]
) -> None:
    """Refuse two of the ``(stage, volume hm³, cota m)`` points *kept*, in
    keeping order, at one volume and different cotas: :func:`sample_vha_curve`
    holds one row per volume."""
    first: dict[float, tuple[int, float]] = {}
    for stage, volume, cota in kept:
        first_stage, first_cota = first.setdefault(volume, (stage, cota))
        if first_cota != cota:
            raise ValueError(
                f"plant {code}, stage {stage}: its stage point at {volume} hm³ "
                f"reads {cota} m and stage {first_stage}'s {first_cota} m"
            )


def _check_extended_stretches(
    effective: EffectiveCadastro,
    code: int,
    stage_volumes: Sequence[StageVolume | None],
    vc_coeffs: Sequence[float],
    ca_coeffs: Sequence[float],
    vmin: float,
    vmax: float,
) -> None:
    """Refuse a base polynomial whose cota or area stops rising between an end
    of ``[vmin, vmax]`` and the farthest stage volume past it, read on the
    polynomials alone: :func:`sample_vha_curve` drops every sample out of cota
    order with a stage point, so a table holding the points hides the fall."""
    for side, side_words in _SIDE_WORDS.items():
        past = {
            stage: s
            for stage, s in enumerate(stage_volumes)
            if s is not None and s.extended_side == side
        }
        if not past:
            continue
        below = side == "below"
        farthest = (min if below else max)(s.fitting_volume_hm3 for s in past.values())
        volumes, heights, areas = sample_vha_curve(
            vc_coeffs,
            ca_coeffs,
            farthest if below else vmax,
            vmin if below else farthest,
            VHA_CURVE_POINTS,
        )
        breaks = order_breaks(volumes, heights, areas)
        if not breaks:
            continue
        row = breaks[-1] if below else breaks[0]
        stops_at = volumes[row - 1]
        field = (
            "volume-cota polynomial"
            if heights[row] < heights[row - 1]
            else "cota-area polynomial"
        )
        beyond = [
            stage
            for stage, s in past.items()
            if (
                s.fitting_volume_hm3 <= stops_at
                if below
                else s.fitting_volume_hm3 > stops_at
            )
        ]
        rules = {past[stage].rule for stage in beyond}
        registers = " and ".join(
            register
            for register, register_rules in _REGISTER_RULES.items()
            if rules & register_rules
        )
        raise FieldParseError(
            f"hidr.dat: the {field} of plant {code} "
            f"({effective.plant_names()[code]}) stops rising at "
            f"{round(stops_at, 3)} hm³, {side_words} volume; the "
            f"{registers or 'reference'} level of "
            f"stage{'s' if len(beyond) > 1 else ''} {format_stage_ranges(beyond)} "
            "lies beyond it.",
            path="hidr.dat",
            field=field,
        )


def plant_stage_volumes(
    effective: EffectiveCadastro, code: int
) -> tuple[StageVolume | None, ...]:
    """Plant *code*'s :class:`StageVolume` at each stage, on its base cadastro
    volume→cota polynomial over its base storage range; ``None`` at a stage of
    a reservoir (:func:`is_reservoir`) with neither register in force, as
    :func:`_ac_cotvol_cota` and :func:`_ac_level_hm3` read them.

    Each ``"cotvol-level"`` stage, in stage order, offers its ``AC`` point to
    the :func:`sample_vha_curve` table (base ``a*_cota_area`` areas) of the
    points kept so far: every other stage's, then each earlier
    ``"cotvol-level"`` stage's.
    The point is refused when a kept point shares its volume at another cota,
    when :func:`order_breaks` flags its row or the next, or, if it lies more
    than :data:`COTA_TOLERANCE_M` off the polynomial, when it drops a sample
    farther than :data:`BREAKPOINT_DEDUP_HM3` from it; a point within the
    tolerance may drop one, since the ``COTVOL`` cota has two decimals.

    Past each end of the range, out to the farthest stage volume there, the
    base volume→cota and cota→area polynomials must keep rising; inside the
    range they are not examined.

    Raises:
        FieldParseError: the base polynomial, prolonged past the storage range,
            never reaches the cota of a ``"cotvol"`` stage or of a refused
            ``AC`` point; an ``AC VOLMIN = VOLMAX`` level lies below volume 0
            or more than :data:`EXTENSION_SEARCH_RANGES` range widths past the
            range; or the cota or the area stops rising past the range.
        ValueError: the base ``volume_minimo`` exceeds ``volume_maximo``, a
            stage's ``COTVOL`` cota or ``AC VOLMIN = VOLMAX`` level is not
            finite, or two kept stage points share a volume at different cotas.
    """
    base = effective.base.loc[code]
    vmin = float(base["volume_minimo"])
    vmax = float(base["volume_maximo"])
    if not vmin <= vmax:
        raise ValueError(
            f"plant {code}: the cadastro volume_minimo ({vmin} hm³) exceeds "
            f"volume_maximo ({vmax} hm³)"
        )
    base_poly = tuple(float(base[f"a{i}_volume_cota"]) for i in range(5))
    volume_minimo = effective.stage_varying.get((code, "volume_minimo"))
    volume_maximo = effective.stage_varying.get((code, "volume_maximo"))

    stage_volumes: list[StageVolume | None] = []
    for stage in range(effective.n_stages):
        polynomial = effective.cota_polynomial(code, stage)
        cotvol_cota = _ac_cotvol_cota(base_poly, polynomial)
        level = _ac_level_hm3(volume_minimo, volume_maximo, stage)
        with _stage_resolution_errors(effective, code, stage, polynomial[0]):
            if level is not None:
                _check_level_in_reach(effective, code, stage, level, vmin, vmax)
            if cotvol_cota is not None and level is not None:
                _check_finite_cotvol_cota(cotvol_cota)
                stage_volume = StageVolume(
                    rule="cotvol-level",
                    fitting_volume_hm3=level,
                    reference_volume_hm3=level,
                    forebay_cota_m=cotvol_cota,
                    cotvol_cota_m=cotvol_cota,
                    extended_side=_extended_side(level, vmin, vmax),
                    conference_delta_m=(
                        max(evaluate_cota(base_poly, level), 0.0) - cotvol_cota
                    ),
                    ac_point_out_of_order=False,
                )
            elif cotvol_cota is not None:
                stage_volume = resolve_stage_volume(cotvol_cota, base_poly, vmin, vmax)
            elif level is None and is_reservoir(effective, code):
                stage_volume = None
            else:
                volume = (
                    level
                    if level is not None
                    else effective_storage_range(effective, code, stage)[0]
                )
                stage_volume = StageVolume(
                    rule="level" if level is not None else "reference",
                    fitting_volume_hm3=volume,
                    reference_volume_hm3=volume,
                    forebay_cota_m=max(evaluate_cota(base_poly, volume), 0.0),
                    cotvol_cota_m=None,
                    extended_side=_extended_side(volume, vmin, vmax),
                    conference_delta_m=None,
                    ac_point_out_of_order=False,
                )
        stage_volumes.append(stage_volume)

    kept = [
        (stage, s.fitting_volume_hm3, s.forebay_cota_m)
        for stage, s in enumerate(stage_volumes)
        if s is not None and s.rule != "cotvol-level"
    ]
    _check_one_cota_per_volume(code, kept)
    ca_base = tuple(float(base[f"a{i}_cota_area"]) for i in range(5))
    for stage, stage_volume in enumerate(stage_volumes):
        if stage_volume is None or stage_volume.rule != "cotvol-level":
            continue
        accepted = [(volume, cota) for _, volume, cota in kept]
        if _ac_point_refused(stage_volume, accepted, base_poly, ca_base, vmin, vmax):
            cotvol_cota = stage_volume.forebay_cota_m
            with _stage_resolution_errors(effective, code, stage, cotvol_cota):
                fallback = resolve_stage_volume(cotvol_cota, base_poly, vmin, vmax)
            stage_volume = replace(
                stage_volume,
                fitting_volume_hm3=fallback.fitting_volume_hm3,
                reference_volume_hm3=fallback.reference_volume_hm3,
                extended_side=fallback.extended_side,
                ac_point_out_of_order=True,
            )
            stage_volumes[stage] = stage_volume
        kept.append(
            (stage, stage_volume.fitting_volume_hm3, stage_volume.forebay_cota_m)
        )
        _check_one_cota_per_volume(code, kept)
    _check_extended_stretches(
        effective, code, stage_volumes, base_poly, ca_base, vmin, vmax
    )
    return tuple(stage_volumes)


def monthly_reference_volumes(
    stage_volumes: Sequence[StageVolume | None],
    calendar: Sequence[OperativeStage],
    *,
    float_digits: int | None,
) -> dict[int, float]:
    """``{calendar month: evaporation reference volume (hm³)}``: the mean of
    the ``reference_volume_hm3`` of the stages that start in the month,
    weighted by stage hours, since novomodelo reads a stage's evaporation from
    the month of its start date. A ``None`` stage counts in neither, so a
    month no other stage starts in is absent. The mean is held within those
    stages' volumes: in floats the mean of equal volumes can fall an ulp
    outside them, and past the range ``hydros.json`` declares novomodelo
    refuses the volume.

    Each volume is rounded once, by :func:`round_floats` at *float_digits* as
    the case writer rounds JSON floats (``None``: unrounded), so the
    ``hydros.json`` value and a parquet row written from this same float stay
    equal after the JSON is written.

    Raises:
        ValueError: *stage_volumes* and *calendar* differ in length, or the
            stages starting in a month last zero hours.
    """
    if len(stage_volumes) != len(calendar):
        raise ValueError(
            f"{len(stage_volumes)} stage volumes for a calendar of "
            f"{len(calendar)} stages"
        )
    hours: dict[int, float] = {}
    weighted: dict[int, float] = {}
    spans: dict[int, tuple[float, float]] = {}
    for volume, stage in zip(stage_volumes, calendar, strict=True):
        if volume is None:
            continue
        month = stage.start_date.month
        reference = volume.reference_volume_hm3
        hours[month] = hours.get(month, 0.0) + stage.total_hours
        weighted[month] = weighted.get(month, 0.0) + stage.total_hours * reference
        low, high = spans.get(month, (reference, reference))
        spans[month] = (min(low, reference), max(high, reference))
    monthly: dict[int, float] = {}
    for month, total_hours in hours.items():
        if total_hours == 0.0:
            raise ValueError(f"the stages starting in month {month} last zero hours")
        low, high = spans[month]
        monthly[month] = min(max(weighted[month] / total_hours, low), high)
    if float_digits is None:
        return monthly
    return cast("dict[int, float]", round_floats(monthly, float_digits))


def declared_storage_range(
    effective: EffectiveCadastro, code: int
) -> tuple[float, float]:
    """The ``(min, max)`` storage range (hm³) plant *code*'s ``hydros.json``
    ``reservoir`` block declares.

    A plant outside :attr:`EffectiveCadastro.stage_level_codes` declares its
    :func:`storage_envelope`. A selected plant declares, widened out to every
    :func:`plant_stage_volumes` volume, its base ``(volume_minimo,
    volume_maximo)`` range when run-of-river, or its :func:`storage_envelope`
    when a reservoir (:func:`is_reservoir`): not the base range, whose
    useful volume the source model does not count while the reservoir is held
    at a level.

    Raises:
        FieldParseError: as :func:`plant_stage_volumes`.
        ValueError: the base ``volume_minimo`` of a selected plant exceeds
            ``volume_maximo``, or as :func:`plant_stage_volumes`.
    """
    if code not in effective.stage_level_codes:
        return storage_envelope(effective, code)
    base = effective.base.loc[code]
    vmin = float(base["volume_minimo"])
    vmax = float(base["volume_maximo"])
    if not vmin <= vmax:
        raise ValueError(
            f"plant {code} ({effective.plant_names()[code]}): the cadastro "
            f"volume_minimo ({vmin} hm³) exceeds volume_maximo ({vmax} hm³)"
        )
    low, high = (
        storage_envelope(effective, code)
        if is_reservoir(effective, code)
        else (vmin, vmax)
    )
    volumes = [
        s.fitting_volume_hm3
        for s in plant_stage_volumes(effective, code)
        if s is not None
    ]
    return (min((low, *volumes)), max((high, *volumes)))
