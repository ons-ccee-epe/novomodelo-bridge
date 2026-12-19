"""Each stage's operating volume of a plant whose ``AC COTVOL`` sets its forebay level.

The volume is where the base cadastro curve reaches the stage's ``COTVOL`` cota,
with or without ``AC VOLMIN``/``VOLMAX``, which only feed a conference. Findings
are :class:`StageVolume` fields, never emitted: the caller that sees every plant
emits them. :func:`monthly_reference_volumes` folds the stage volumes into the
plant's monthly evaporation reference volumes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from novomodelo_bridge.core.hydro_geometry import (
    VHA_CURVE_POINTS,
    invert_forebay_cota,
    sample_vha_curve,
)
from novomodelo_bridge.core.productivity import evaluate_cota
from novomodelo_bridge.core.tolerances import floats_differ
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    effective_storage_range,
)
from novomodelo_bridge.novomodelo.case_writer import round_floats

if TYPE_CHECKING:
    from collections.abc import Sequence

    from novomodelo_bridge.decomp.converters.cadastro.effective import (
        EffectiveCadastro,
    )
    from novomodelo_bridge.decomp.temporal import OperativeStage

#: Gap in m within which two cotas name the same forebay level.
COTA_TOLERANCE_M: float = 0.01


@dataclass(frozen=True)
class StageVolume:
    """One stage's volume at its ``AC COTVOL`` cota on the base cadastro curve.

    ``fitting_volume_hm3`` and ``reference_volume_hm3`` are the same volume,
    where the curve reaches ``cotvol_cota_m``, and ``forebay_cota_m`` is the
    curve's height there. ``clamped_side`` names the end of the curve the cota
    lies past by more than :data:`COTA_TOLERANCE_M`, whose end volume the stage
    then takes. ``conference_delta_m`` is the cota of the single level ``AC
    VOLMIN = VOLMAX`` declares minus ``cotvol_cota_m``, ``None`` for a stage
    without one.
    """

    fitting_volume_hm3: float
    reference_volume_hm3: float
    forebay_cota_m: float
    cotvol_cota_m: float
    clamped_side: Literal["below", "above"] | None
    conference_delta_m: float | None


def resolve_stage_volume(
    cotvol_cota_m: float,
    volumes: Sequence[float],
    heights: Sequence[float],
    *,
    ac_cota_m: float | None = None,
) -> StageVolume:
    """The :class:`StageVolume` at *cotvol_cota_m* on the curve of *heights* (m)
    over *volumes* (hm³), inverted by :func:`invert_forebay_cota`.

    *ac_cota_m* is the cota of the stage's ``AC VOLMIN = VOLMAX`` level, which
    the caller evaluates on the unclamped polynomial, never on *heights*: the
    curve clamps a level outside its volumes and would report a false gap. It
    sets ``conference_delta_m`` only and never moves the volume.

    Raises:
        ValueError: *cotvol_cota_m* is not finite.
    """
    if not math.isfinite(cotvol_cota_m):
        raise ValueError(
            f"the AC COTVOL cota is {cotvol_cota_m} m: no storage volume reaches it"
        )
    fitting_volume = invert_forebay_cota(volumes, heights, cotvol_cota_m)
    clamped_side: Literal["below", "above"] | None = None
    if cotvol_cota_m < heights[0] - COTA_TOLERANCE_M:
        clamped_side = "below"
    elif cotvol_cota_m > heights[-1] + COTA_TOLERANCE_M:
        clamped_side = "above"
    return StageVolume(
        fitting_volume_hm3=fitting_volume,
        reference_volume_hm3=fitting_volume,
        forebay_cota_m=float(np.interp(fitting_volume, volumes, heights)),
        cotvol_cota_m=cotvol_cota_m,
        clamped_side=clamped_side,
        conference_delta_m=None if ac_cota_m is None else ac_cota_m - cotvol_cota_m,
    )


def plant_stage_volumes(
    effective: EffectiveCadastro, code: int
) -> tuple[StageVolume, ...]:
    """Plant *code*'s :class:`StageVolume` at each stage, on its base cadastro
    curve sampled at :data:`VHA_CURVE_POINTS` as the written geometry is: on
    another grid the volume would read back at another cota.

    The cota is the effective polynomial's at the stage's
    :func:`effective_storage_range` floor, the base polynomial's in a stage
    without an ``AC COTVOL`` in force. The ``AC VOLMIN``/``VOLMAX`` level is
    checked only where the plant carries both registers and they agree at the
    stage.

    Raises:
        ValueError: the base ``volume_minimo`` exceeds ``volume_maximo``, or a
            stage's ``COTVOL`` cota is not finite.
    """
    base = effective.base.loc[code]
    vmin = float(base["volume_minimo"])
    vmax = float(base["volume_maximo"])
    if not vmin <= vmax:
        raise ValueError(
            f"plant {code}: the cadastro volume_minimo ({vmin} hm³) exceeds "
            f"volume_maximo ({vmax} hm³)"
        )
    vc_base = [float(base[f"a{i}_volume_cota"]) for i in range(5)]
    ca_base = [float(base[f"a{i}_cota_area"]) for i in range(5)]
    volumes, heights, _ = sample_vha_curve(
        vc_base, ca_base, vmin, vmax, VHA_CURVE_POINTS
    )
    ac_declares_level = all(
        effective.is_stage_varying(code, param)
        for param in ("volume_minimo", "volume_maximo")
    )

    stage_volumes: list[StageVolume] = []
    for stage in range(effective.n_stages):
        cotvol_cota = evaluate_cota(
            effective.cota_polynomial(code, stage),
            effective_storage_range(effective, code, stage)[0],
        )
        level = effective.value(code, "volume_minimo", stage)
        ac_cota = (
            max(evaluate_cota(vc_base, level), 0.0)
            if ac_declares_level
            and not floats_differ(effective.value(code, "volume_maximo", stage), level)
            else None
        )
        try:
            stage_volumes.append(
                resolve_stage_volume(cotvol_cota, volumes, heights, ac_cota_m=ac_cota)
            )
        except ValueError as exc:
            raise ValueError(f"plant {code}, stage {stage}: {exc}") from exc
    return tuple(stage_volumes)


def monthly_reference_volumes(
    stage_volumes: Sequence[StageVolume],
    calendar: Sequence[OperativeStage],
    *,
    float_digits: int | None,
) -> dict[int, float]:
    """``{calendar month: evaporation reference volume (hm³)}``: the mean of
    the ``reference_volume_hm3`` of the stages that start in the month,
    weighted by stage hours, since novomodelo reads a stage's evaporation from
    the month of its start date. A month no stage starts in is absent.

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
    for volume, stage in zip(stage_volumes, calendar, strict=True):
        month = stage.start_date.month
        hours[month] = hours.get(month, 0.0) + stage.total_hours
        weighted[month] = (
            weighted.get(month, 0.0) + stage.total_hours * volume.reference_volume_hm3
        )
    monthly: dict[int, float] = {}
    for month, total_hours in hours.items():
        if total_hours == 0.0:
            raise ValueError(f"the stages starting in month {month} last zero hours")
        monthly[month] = weighted[month] / total_hours
    if float_digits is None:
        return monthly
    return cast("dict[int, float]", round_floats(monthly, float_digits))
