"""Round trip of each stage's forebay cota through the VHA table written for a
plant whose ``AC`` registers set its level.

``plant_stage_volumes`` resolves a synthetic plant over four stages in two
months, ``monthly_reference_volumes`` folds the stages into each month's
evaporation reference volume as the case writer rounds it, and
``convert_hydro_geometry`` writes the table from the stage points and those
area plateaus, as ``hydro_geometry.parquet`` holds it. ``np.interp`` over the table
is novomodelo's piecewise-linear ``ForebayTable::height`` read. Pinned, on each
side of the physical storage range: every stage point is an exact row that
reads back its cota, its ``COTVOL`` cota within ``COTA_TOLERANCE_M``; no row
breaks the order of volume, cota or area; the row after each monthly volume
holds its area. The base polynomial ``300 + 0.02·V`` m over [400, 600] hm³
puts every point in closed form. Tier-1: no deck, no ``novomodelo``.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest

from novomodelo_bridge.core.hydro_geometry import (
    AREA_PLATEAU_HM3,
    order_breaks,
    sample_vha_curve,
)
from novomodelo_bridge.decomp.converters.cadastro import (
    COTA_TOLERANCE_M,
    EffectiveCadastro,
    StageVolume,
    monthly_reference_volumes,
    plant_stage_volumes,
)
from novomodelo_bridge.decomp.converters.fpha import convert_hydro_geometry
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.temporal import OperativeStage
from novomodelo_bridge.novomodelo.case_writer import DEFAULT_FLOAT_DIGITS, round_floats

if TYPE_CHECKING:
    from collections.abc import Sequence

_CODE = 7
_ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(_CODE,))
_VC = (300.0, 0.02, 0.0, 0.0, 0.0)
#: Area (km²) equal to the cota (m), rising with it.
_CA = (0.0, 1.0, 0.0, 0.0, 0.0)
_VMIN, _VMAX = 400.0, 600.0
#: Where ``_VC`` reads 309 m.
_REFERENCE_HM3 = 450.0
#: Stages 0 and 1 start in March, 2 and 3 in April.
_CALENDAR = [
    OperativeStage(
        index=index,
        start_date=start,
        end_date=start + timedelta(weeks=1),
        season_id=start.month - 1,
        block_hours=(168.0,),
    )
    for index, start in enumerate(
        date(2026, 3, 18) + timedelta(weeks=week) for week in range(4)
    )
]
#: A ``(volume hm³, cota m)`` point of ``_VC`` on each side of the range.
_SIDE_POINTS = {
    "below": (350.0, 307.0),
    "inside": (550.0, 311.0),
    "above": (650.0, 313.0),
}
_ROUNDING_M = 1e-9
_ROUNDING_HM3 = 1e-6
_ROUNDING_KM2 = 1e-9

_CASES = [
    *(
        (rule, tipo, side)
        for rule in ("cotvol-level", "cotvol", "level")
        for tipo in ("D", "M")
        for side in _SIDE_POINTS
    ),
    ("reference", "D", "inside"),
    ("level", "S", "above"),
]


def _written_curve(
    cotvol_m: Sequence[float | None],
    level_hm3: Sequence[float | None],
    tipo_regulacao: str,
) -> tuple[
    tuple[StageVolume | None, ...],
    dict[int, float],
    list[float],
    list[float],
    list[float],
]:
    """Plant ``_CODE``'s stage volumes, monthly reference volumes and written
    ``(volumes, heights, areas)`` table, stage ``s`` carrying the ``AC COTVOL``
    cota ``cotvol_m[s]`` and the ``AC VOLMIN = VOLMAX`` level ``level_hm3[s]``,
    ``None`` for no register."""
    row: dict[str, object] = {
        "nome_usina": "PLANT",
        "tipo_regulacao": tipo_regulacao,
        "volume_minimo": _VMIN,
        "volume_maximo": _VMAX,
        "volume_referencia": _REFERENCE_HM3,
    }
    for i in range(5):
        row[f"a{i}_volume_cota"] = _VC[i]
        row[f"a{i}_cota_area"] = _CA[i]
    base = pd.DataFrame({_CODE: row}).T
    base.index.name = "codigo_usina"
    stage_varying = (
        {
            (_CODE, "volume_minimo"): tuple(
                _VMIN if level is None else level for level in level_hm3
            ),
            (_CODE, "volume_maximo"): tuple(
                _VMAX if level is None else level for level in level_hm3
            ),
        }
        if any(level is not None for level in level_hm3)
        else {}
    )
    effective = EffectiveCadastro(
        base=base,
        n_stages=len(_CALENDAR),
        stage_varying=stage_varying,
        cota_polynomials={
            _CODE: tuple(
                _VC if cota is None else (cota, 0.0, 0.0, 0.0, 0.0) for cota in cotvol_m
            )
        },
        stage_level_codes=frozenset({_CODE}),
    )

    stage_volumes = plant_stage_volumes(effective, _CODE)
    monthly = cast(
        "dict[int, float]",
        round_floats(
            monthly_reference_volumes(stage_volumes, _CALENDAR), DEFAULT_FLOAT_DIGITS
        ),
    )
    table = convert_hydro_geometry(
        effective,
        _ID_MAP,
        stage_volumes={_CODE: stage_volumes},
        evaporation_volumes={_CODE: monthly},
    ).to_pandas()
    return (
        stage_volumes,
        monthly,
        table["volume_hm3"].tolist(),
        table["height_m"].tolist(),
        table["area_km2"].tolist(),
    )


def _assert_reads_back(
    stage_volumes: Sequence[StageVolume | None],
    monthly: dict[int, float],
    volumes: list[float],
    heights: list[float],
    areas: list[float],
) -> None:
    for stage in stage_volumes:
        if stage is None:
            continue
        row = volumes.index(stage.volume_hm3)
        assert heights[row] == stage.forebay_cota_m
        read_m = np.interp(stage.volume_hm3, volumes, heights)
        assert read_m == pytest.approx(stage.forebay_cota_m, abs=_ROUNDING_M)
        if stage.cotvol_cota_m is not None:
            assert read_m == pytest.approx(stage.cotvol_cota_m, abs=COTA_TOLERANCE_M)
    assert order_breaks(volumes, heights, areas) == []
    for p in monthly.values():
        row = volumes.index(p)
        assert areas[row + 1] == pytest.approx(areas[row], abs=_ROUNDING_KM2)


@pytest.mark.parametrize(
    ("rule", "tipo", "side"),
    _CASES,
    ids=[f"{rule}-{tipo}-{side}" for rule, tipo, side in _CASES],
)
def test_each_stage_cota_reads_back_from_the_written_table(
    rule: str, tipo: str, side: str
) -> None:
    """Stages 0 and 1 carry no register and stages 2 and 3 the *rule*'s at
    the *side* point."""
    volume, cota = _SIDE_POINTS[side]
    cotvol_m = cota if rule in ("cotvol-level", "cotvol") else None
    level_hm3 = volume if rule in ("cotvol-level", "level") else None

    stage_volumes, monthly, volumes, heights, areas = _written_curve(
        [None, None, cotvol_m, cotvol_m], [None, None, level_hm3, level_hm3], tipo
    )

    unruled = "reference" if tipo == "D" else None
    assert [None if s is None else s.rule for s in stage_volumes] == [
        unruled,
        unruled,
        rule,
        rule,
    ]
    for stage in stage_volumes[2:]:
        assert stage is not None
        assert stage.extended_side == (None if side == "inside" else side)
        assert stage.cotvol_cota_m == cotvol_m
    _assert_reads_back(stage_volumes, monthly, volumes, heights, areas)


def test_a_stage_point_inside_a_plateau_span_reads_back() -> None:
    stage_volumes, monthly, volumes, heights, areas = _written_curve(
        [None] * 4, [500.0, 500.1, None, None], "M"
    )

    assert monthly == {3: pytest.approx(500.05, abs=_ROUNDING_HM3)}
    assert monthly[3] < 500.1 < monthly[3] + AREA_PLATEAU_HM3
    _assert_reads_back(stage_volumes, monthly, volumes, heights, areas)


def test_a_level_that_changes_reads_back_at_each_stage() -> None:
    stage_volumes, monthly, volumes, heights, areas = _written_curve(
        [None] * 4, [450.0, 650.0, 650.0, 650.0], "M"
    )

    assert [None if s is None else s.volume_hm3 for s in stage_volumes] == [
        450.0,
        650.0,
        650.0,
        650.0,
    ]
    _assert_reads_back(stage_volumes, monthly, volumes, heights, areas)


def test_a_coherent_ac_point_reads_back_next_to_a_sample() -> None:
    """310.022 m lies 0.004 m above ``_VC`` at 500.9 hm³."""
    sampled, _, _ = sample_vha_curve(_VC, _CA, _VMIN, _VMAX)
    assert min(abs(volume - 500.9) for volume in sampled) < 1.0

    stage_volumes, monthly, volumes, heights, areas = _written_curve(
        [310.022, None, None, None], [500.9, None, None, None], "D"
    )

    stage = stage_volumes[0]
    assert stage is not None
    assert stage.ac_point_out_of_order is False
    assert stage.volume_hm3 == 500.9
    assert stage.conference_delta_m == pytest.approx(-0.004, abs=_ROUNDING_M)
    _assert_reads_back(stage_volumes, monthly, volumes, heights, areas)


def test_a_fallen_back_ac_point_reads_back_at_the_polynomial_volume() -> None:
    """``_VC`` reaches the 310.5 m ``COTVOL`` cota at 525 hm³, not at the
    500 hm³ ``AC`` level."""
    stage_volumes, monthly, volumes, heights, areas = _written_curve(
        [310.5, None, None, None], [500.0, None, None, None], "D"
    )

    stage = stage_volumes[0]
    assert stage is not None
    assert stage.ac_point_out_of_order is True
    assert stage.volume_hm3 == pytest.approx(525.0, abs=_ROUNDING_HM3)
    assert 500.0 not in volumes
    _assert_reads_back(stage_volumes, monthly, volumes, heights, areas)
