"""Tests for each stage's volume and forebay cota by the ``AC COTVOL`` and
``AC VOLMIN = VOLMAX`` registers in force at the stage.

Pins ``resolve_stage_volume``, ``plant_stage_volumes`` and
``declared_storage_range`` on hand-built polynomials, linear where every
expected volume is closed-form, and ``monthly_reference_volumes`` on hand-built
calendars. Tier-1: no deck, no ``novomodelo``.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.core.hydro_geometry import (
    BREAKPOINT_DEDUP_HM3,
    CotaUnreachableError,
    sample_vha_curve,
)
from novomodelo_bridge.core.productivity import evaluate_cota
from novomodelo_bridge.decomp.converters.cadastro import (
    EffectiveCadastro,
    StageVolume,
    declared_storage_range,
    monthly_reference_volumes,
    plant_stage_volumes,
    resolve_stage_volume,
    storage_envelope,
)
from novomodelo_bridge.decomp.temporal import OperativeStage
from novomodelo_bridge.novomodelo.case_writer import DEFAULT_FLOAT_DIGITS, round_floats

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_CODE = 7
# 80 m at 0 hm³, rising 1 m per 100 hm³.
_LINEAR_VC = (80.0, 0.01, 0.0, 0.0, 0.0)
# 308 m at 400 hm³ and 312 m at 600 hm³, rising 1 m per 50 hm³.
_STEEP_VC = (300.0, 0.02, 0.0, 0.0, 0.0)
_VMIN, _VMAX = 400.0, 600.0
# 305.44 m at 400 hm³ and 306.24 m at 600 hm³, peaking at 306.25 m at 625 hm³
# and falling to 300 m at 0 hm³.
_PEAKED_VC = (300.0, 0.02, -1.6e-5, 0.0, 0.0)


def _constant(cota_m: float) -> tuple[float, ...]:
    return (cota_m, 0.0, 0.0, 0.0, 0.0)


def _effective(
    cota_polynomials: Sequence[tuple[float, ...]],
    *,
    vc: Sequence[float] = _LINEAR_VC,
    ca: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0),
    vmin: float = 100.0,
    vmax: float = 1200.0,
    stage_varying: Mapping[tuple[int, str], tuple[float, ...]] | None = None,
    reference_hm3: float | None = None,
    tipo_regulacao: str = "D",
    stage_level: bool = False,
) -> EffectiveCadastro:
    """One plant, run-of-river by default, its reference volume
    *reference_hm3* or mid-range, one effective cota polynomial per stage, in
    ``stage_level_codes`` iff *stage_level*."""
    row: dict[str, object] = {
        "nome_usina": "PLANT",
        "tipo_regulacao": tipo_regulacao,
        "volume_minimo": vmin,
        "volume_maximo": vmax,
        "volume_referencia": (
            (vmin + vmax) / 2 if reference_hm3 is None else reference_hm3
        ),
    }
    for i in range(5):
        row[f"a{i}_volume_cota"] = vc[i]
        row[f"a{i}_cota_area"] = ca[i]
    base = pd.DataFrame({_CODE: row}).T
    base.index.name = "codigo_usina"
    return EffectiveCadastro(
        base=base,
        n_stages=len(cota_polynomials),
        stage_varying=dict(stage_varying or {}),
        cota_polynomials={_CODE: tuple(cota_polynomials)},
        stage_level_codes=frozenset({_CODE}) if stage_level else frozenset(),
    )


def _resolved(effective: EffectiveCadastro) -> list[StageVolume]:
    """``plant_stage_volumes`` of a plant with a :class:`StageVolume` at every
    stage."""
    stages = plant_stage_volumes(effective, _CODE)
    resolved = [stage for stage in stages if stage is not None]
    assert len(resolved) == len(stages)
    return resolved


def test_a_cota_inside_the_range_resolves_on_the_polynomial() -> None:
    stage = resolve_stage_volume(310.0, _STEEP_VC, _VMIN, _VMAX)
    assert stage.rule == "cotvol"
    assert stage.extended_side is None
    assert stage.fitting_volume_hm3 == pytest.approx(500.0, abs=1e-6)
    assert stage.reference_volume_hm3 == stage.fitting_volume_hm3
    assert stage.forebay_cota_m == stage.cotvol_cota_m == 310.0
    assert stage.conference_delta_m is None


def test_a_cota_below_the_range_resolves_on_the_prolonged_polynomial() -> None:
    stage = resolve_stage_volume(307.0, _STEEP_VC, _VMIN, _VMAX)
    assert stage.fitting_volume_hm3 == pytest.approx(350.0, abs=1e-6)
    assert stage.forebay_cota_m == 307.0
    assert stage.extended_side == "below"

    at_end = resolve_stage_volume(307.995, _STEEP_VC, _VMIN, _VMAX)
    assert at_end.fitting_volume_hm3 == 400.0
    assert at_end.forebay_cota_m == 307.995
    assert at_end.extended_side is None


def test_a_cota_above_the_range_resolves_on_the_prolonged_polynomial() -> None:
    stage = resolve_stage_volume(313.0, _STEEP_VC, _VMIN, _VMAX)
    assert stage.fitting_volume_hm3 == pytest.approx(650.0, abs=1e-6)
    assert stage.forebay_cota_m == 313.0
    assert stage.extended_side == "above"

    at_end = resolve_stage_volume(312.005, _STEEP_VC, _VMIN, _VMAX)
    assert at_end.fitting_volume_hm3 == 600.0
    assert at_end.forebay_cota_m == 312.005
    assert at_end.extended_side is None


@pytest.mark.parametrize(
    ("cotvol_m", "side"), [(290.0, "below"), (320.0, "above")], ids=["below", "above"]
)
def test_a_cota_the_prolonged_polynomial_never_reaches_is_refused(
    cotvol_m: float, side: str
) -> None:
    with pytest.raises(CotaUnreachableError) as caught:
        resolve_stage_volume(cotvol_m, _PEAKED_VC, _VMIN, _VMAX)
    assert caught.value.side == side


@pytest.mark.parametrize("cotvol_m", [math.nan, math.inf, -math.inf])
def test_a_non_finite_cota_is_refused(cotvol_m: float) -> None:
    with pytest.raises(ValueError, match="AC COTVOL cota"):
        resolve_stage_volume(cotvol_m, _STEEP_VC, _VMIN, _VMAX)


def test_an_ac_level_below_the_range_agrees_with_a_cotvol_below_it() -> None:
    slope = (95.50 - 95.319) / (1770.93 - 1715.01)
    effective = _effective(
        [_constant(95.32)],
        vc=(95.319 - slope * 1715.01, slope, 0.0, 0.0, 0.0),
        vmin=1770.93,
        vmax=2500.0,
        stage_varying={
            (_CODE, "volume_minimo"): (1715.01,),
            (_CODE, "volume_maximo"): (1715.01,),
        },
    )
    (stage,) = _resolved(effective)
    assert stage.rule == "cotvol-level"
    assert stage.fitting_volume_hm3 == 1715.01
    assert stage.forebay_cota_m == 95.32
    assert stage.extended_side == "below"
    assert stage.conference_delta_m is not None
    assert abs(stage.conference_delta_m) <= 0.01


def test_a_cotvol_with_a_single_ac_level_takes_the_ac_point() -> None:
    effective = _effective(
        [_constant(307.0)],
        vc=_STEEP_VC,
        vmin=_VMIN,
        vmax=_VMAX,
        stage_varying={
            (_CODE, "volume_minimo"): (350.0,),
            (_CODE, "volume_maximo"): (350.0,),
        },
    )
    (stage,) = _resolved(effective)
    assert stage.rule == "cotvol-level"
    assert stage.fitting_volume_hm3 == 350.0
    assert stage.reference_volume_hm3 == 350.0
    assert stage.forebay_cota_m == 307.0
    assert stage.cotvol_cota_m == 307.0
    assert stage.extended_side == "below"
    assert stage.conference_delta_m == pytest.approx(0.0, abs=1e-9)


def test_a_single_ac_level_alone_reads_the_base_polynomial() -> None:
    effective = _effective(
        [_STEEP_VC],
        vc=_STEEP_VC,
        vmin=_VMIN,
        vmax=_VMAX,
        stage_varying={
            (_CODE, "volume_minimo"): (650.0,),
            (_CODE, "volume_maximo"): (650.0,),
        },
    )
    (stage,) = _resolved(effective)
    assert stage.rule == "level"
    assert stage.fitting_volume_hm3 == 650.0
    assert stage.forebay_cota_m == pytest.approx(313.0)
    assert stage.cotvol_cota_m is None
    assert stage.extended_side == "above"
    assert stage.conference_delta_m is None


def test_an_operating_range_or_a_replaced_curve_is_not_a_level() -> None:
    effective = _effective(
        [(290.0, 0.03, 0.0, 0.0, 0.0)] * 2,
        stage_varying={
            (_CODE, "volume_minimo"): (100.0, 100.0),
            (_CODE, "volume_maximo"): (1200.0, 1200.0),
        },
    )
    stages = _resolved(effective)
    assert [stage.rule for stage in stages] == ["reference", "reference"]
    assert [stage.cotvol_cota_m for stage in stages] == [None, None]
    assert [stage.conference_delta_m for stage in stages] == [None, None]
    assert [stage.fitting_volume_hm3 for stage in stages] == [650.0, 650.0]
    assert [stage.forebay_cota_m for stage in stages] == pytest.approx([86.5, 86.5])


def test_stages_before_a_cotvol_from_stage_2_take_the_floor_or_the_level() -> None:
    effective = _effective(
        [_LINEAR_VC, _LINEAR_VC, _constant(90.0), _constant(91.0)],
        stage_varying={
            (_CODE, "volume_minimo"): (100.0, 800.0, 100.0, 1050.0),
            (_CODE, "volume_maximo"): (1200.0, 800.0, 1200.0, 1050.0),
        },
    )
    stages = _resolved(effective)
    assert [stage.rule for stage in stages] == [
        "reference",
        "level",
        "cotvol",
        "cotvol-level",
    ]
    assert [stage.fitting_volume_hm3 for stage in stages] == pytest.approx(
        [650.0, 800.0, 1000.0, 1100.0], abs=1e-6
    )
    assert [stage.forebay_cota_m for stage in stages] == pytest.approx(
        [86.5, 88.0, 90.0, 91.0], abs=1e-9
    )
    assert [stage.cotvol_cota_m for stage in stages] == [None, None, 90.0, 91.0]
    assert [stage.conference_delta_m for stage in stages] == [
        None,
        None,
        None,
        pytest.approx(90.5 - 91.0, abs=1e-9),
    ]
    assert [stage.ac_point_out_of_order for stage in stages] == [
        False,
        False,
        False,
        True,
    ]


def test_a_reservoir_stage_without_a_rule_has_no_stage_volume() -> None:
    cotvol_from_stage_2 = [_LINEAR_VC, _LINEAR_VC, _constant(90.0), _constant(91.0)]

    reservoir = plant_stage_volumes(
        _effective(cotvol_from_stage_2, tipo_regulacao="M"), _CODE
    )
    run_of_river = plant_stage_volumes(_effective(cotvol_from_stage_2), _CODE)

    assert [None if stage is None else stage.rule for stage in reservoir] == [
        None,
        None,
        "cotvol",
        "cotvol",
    ]
    assert [None if stage is None else stage.rule for stage in run_of_river] == [
        "reference",
        "reference",
        "cotvol",
        "cotvol",
    ]
    assert reservoir[2:] == run_of_river[2:]


#: A volume (hm³) on each side of the 400-600 hm³ range, where ``_STEEP_VC``
#: reads ``300 + 0.02·V`` m.
_SIDE_VOLUMES = {"below": 350.0, "inside": 500.0, "above": 650.0}


def _single_rule_effective(rule: str, volume_hm3: float) -> EffectiveCadastro:
    """A plant on ``_STEEP_VC`` over [400, 600] hm³ whose one stage resolves by
    *rule* at *volume_hm3*, its ``COTVOL`` cota, if any, the polynomial's
    there."""
    with_cotvol = rule in ("cotvol-level", "cotvol")
    level = (volume_hm3,)
    return _effective(
        [_constant(evaluate_cota(_STEEP_VC, volume_hm3)) if with_cotvol else _STEEP_VC],
        vc=_STEEP_VC,
        vmin=_VMIN,
        vmax=_VMAX,
        stage_varying=(
            {(_CODE, "volume_minimo"): level, (_CODE, "volume_maximo"): level}
            if rule in ("cotvol-level", "level")
            else None
        ),
        reference_hm3=volume_hm3,
    )


@pytest.mark.parametrize("side", list(_SIDE_VOLUMES))
@pytest.mark.parametrize("rule", ["cotvol-level", "cotvol", "level", "reference"])
def test_each_rule_reads_its_point_on_the_polynomial_past_either_end_of_the_range(
    rule: str, side: str
) -> None:
    volume = _SIDE_VOLUMES[side]
    cota = evaluate_cota(_STEEP_VC, volume)

    (stage,) = _resolved(_single_rule_effective(rule, volume))

    assert stage.rule == rule
    assert stage.fitting_volume_hm3 == pytest.approx(volume, abs=1e-6)
    assert stage.reference_volume_hm3 == stage.fitting_volume_hm3
    assert stage.forebay_cota_m == pytest.approx(cota, abs=1e-9)
    assert stage.extended_side == (None if side == "inside" else side)
    assert stage.cotvol_cota_m == (cota if rule in ("cotvol-level", "cotvol") else None)
    assert stage.conference_delta_m == (
        pytest.approx(0.0, abs=1e-9) if rule == "cotvol-level" else None
    )
    assert stage.ac_point_out_of_order is False


@pytest.mark.parametrize(
    "stage_varying",
    [
        {(_CODE, "volume_minimo"): (1200.0,)},
        {(_CODE, "volume_minimo"): (500.0,), (_CODE, "volume_maximo"): (900.0,)},
    ],
    ids=["volmin-alone-at-the-base-maximum", "volmin-below-volmax"],
)
def test_without_a_single_ac_level_the_conference_is_empty(
    stage_varying: Mapping[tuple[int, str], tuple[float, ...]],
) -> None:
    effective = _effective([_constant(90.0)], stage_varying=stage_varying)
    (stage,) = _resolved(effective)
    assert stage.rule == "cotvol"
    assert stage.conference_delta_m is None


@pytest.mark.parametrize(
    ("cotvol_m", "side"),
    [(320.0, "above its maximum"), (290.0, "below its minimum")],
    ids=["above", "below"],
)
def test_an_unreachable_cotvol_names_the_file_the_plant_and_the_stage(
    cotvol_m: float, side: str
) -> None:
    effective = _effective(
        [_constant(306.0), _constant(cotvol_m)],
        vc=_PEAKED_VC,
        vmin=_VMIN,
        vmax=_VMAX,
    )
    with pytest.raises(FieldParseError) as caught:
        plant_stage_volumes(effective, _CODE)
    assert (caught.value.path, caught.value.field) == (
        "hidr.dat",
        "volume-cota polynomial",
    )
    message = str(caught.value)
    assert message.startswith(f"hidr.dat: the volume-cota polynomial of plant {_CODE} ")
    assert f"AC COTVOL level {cotvol_m} m of stage 1;" in message
    assert f"prolonged {side} volume it stops at" in message


@pytest.mark.parametrize(
    "stage_varying",
    [
        {},
        {
            (_CODE, "volume_minimo"): (500.0, 500.0),
            (_CODE, "volume_maximo"): (500.0, 500.0),
        },
    ],
    ids=["cotvol", "cotvol-level"],
)
def test_a_non_finite_cotvol_names_the_plant_and_its_stage(
    stage_varying: Mapping[tuple[int, str], tuple[float, ...]],
) -> None:
    effective = _effective(
        [_constant(90.0), _constant(math.nan)], stage_varying=stage_varying
    )
    with pytest.raises(ValueError, match=rf"plant {_CODE}, stage 1: .*AC COTVOL"):
        plant_stage_volumes(effective, _CODE)


def test_a_cadastro_minimum_above_the_maximum_names_the_plant() -> None:
    effective = _effective([_constant(90.0)], vmin=1200.0, vmax=100.0)
    with pytest.raises(ValueError, match=rf"plant {_CODE}: .*volume_minimo"):
        plant_stage_volumes(effective, _CODE)


#: Area (km²) equal to the cota (m), rising with it.
_RISING_CA = (0.0, 1.0, 0.0, 0.0, 0.0)
#: ``10.24·(h − 310)²`` km²: falling up to 310 m, where ``_STEEP_VC`` reaches
#: 500 hm³, and rising past it.
_DIPPING_CA = (984064.0, -6348.8, 10.24, 0.0, 0.0)


def _ac_points(
    cotvol_m: Sequence[float],
    level_hm3: Sequence[float],
    *,
    ca: Sequence[float] = _RISING_CA,
) -> list[StageVolume]:
    """The stages of a plant on ``_STEEP_VC`` over [400, 600] hm³ whose stage
    ``s`` has the ``AC COTVOL`` cota ``cotvol_m[s]`` and the ``AC VOLMIN =
    VOLMAX`` level ``level_hm3[s]``."""
    return _resolved(
        _effective(
            [_constant(cota) for cota in cotvol_m],
            vc=_STEEP_VC,
            ca=ca,
            vmin=_VMIN,
            vmax=_VMAX,
            stage_varying={
                (_CODE, "volume_minimo"): tuple(level_hm3),
                (_CODE, "volume_maximo"): tuple(level_hm3),
            },
        )
    )


@pytest.mark.parametrize("cotvol_m", [310.004, 309.996], ids=["above", "below"])
def test_a_coherent_ac_point_is_kept(cotvol_m: float) -> None:
    (stage,) = _ac_points([cotvol_m], [500.0])
    assert stage.fitting_volume_hm3 == 500.0
    assert stage.forebay_cota_m == cotvol_m
    assert stage.ac_point_out_of_order is False


def test_an_incoherent_ac_point_that_breaks_the_order_falls_back_to_the_polynomial() -> (
    None
):
    (stage,) = _ac_points([310.5], [500.0])
    assert stage.ac_point_out_of_order is True
    assert stage.fitting_volume_hm3 == pytest.approx(525.0, abs=1e-6)
    assert stage.reference_volume_hm3 == stage.fitting_volume_hm3
    assert stage.forebay_cota_m == 310.5
    assert stage.extended_side is None
    assert stage.rule == "cotvol-level"
    assert stage.conference_delta_m == pytest.approx(-0.5)


def test_an_incoherent_ac_point_in_order_is_kept() -> None:
    (stage,) = _ac_points([310.012], [500.0])
    assert stage.ac_point_out_of_order is False
    assert stage.fitting_volume_hm3 == 500.0
    assert stage.forebay_cota_m == 310.012
    assert stage.conference_delta_m is not None
    assert abs(stage.conference_delta_m) > 0.01


def test_a_second_ac_point_at_the_same_volume_falls_back() -> None:
    first, second = _ac_points([310.0, 310.008], [500.0, 500.0])
    assert first.ac_point_out_of_order is False
    assert second.ac_point_out_of_order is True
    assert second.fitting_volume_hm3 == pytest.approx(500.4, abs=1e-6)


def test_an_order_break_away_from_the_ac_point_does_not_reject_it() -> None:
    (stage,) = _ac_points([313.0], [650.0], ca=_DIPPING_CA)
    assert stage.ac_point_out_of_order is False
    assert stage.fitting_volume_hm3 == 650.0


@pytest.mark.parametrize(
    ("kept_level_hm3", "cotvol_m", "fallback_hm3"),
    [(500.2, 310.008, 500.4), (499.8, 309.992, 499.6)],
    ids=["next-row", "own-row"],
)
def test_a_coherent_ac_point_out_of_order_with_a_kept_point_falls_back(
    kept_level_hm3: float, cotvol_m: float, fallback_hm3: float
) -> None:
    """Stage 0's ``"level"`` point, 0.2 hm³ from stage 1's ``AC`` point at
    500 hm³, reads a cota on the wrong side of it: the row after the ``AC``
    point falls when the level lies above it, its own row when below."""
    effective = _effective(
        [_STEEP_VC, _constant(cotvol_m)],
        vc=_STEEP_VC,
        ca=_RISING_CA,
        vmin=_VMIN,
        vmax=_VMAX,
        stage_varying={
            (_CODE, "volume_minimo"): (kept_level_hm3, 500.0),
            (_CODE, "volume_maximo"): (kept_level_hm3, 500.0),
        },
    )
    level, ac_point = _resolved(effective)
    assert level.rule == "level"
    assert ac_point.conference_delta_m is not None
    assert abs(ac_point.conference_delta_m) <= 0.01
    assert ac_point.ac_point_out_of_order is True
    assert ac_point.fitting_volume_hm3 == pytest.approx(fallback_hm3, abs=1e-6)


def test_a_coherent_ac_point_that_drops_a_sample_is_kept() -> None:
    sampled, _, _ = sample_vha_curve(_STEEP_VC, _RISING_CA, _VMIN, _VMAX)
    with_point, _, _ = sample_vha_curve(
        _STEEP_VC, _RISING_CA, _VMIN, _VMAX, stage_points=[(500.8, 310.024)]
    )
    assert any(
        abs(volume - 500.8) > BREAKPOINT_DEDUP_HM3
        for volume in set(sampled).difference(with_point)
    )

    (stage,) = _ac_points([310.024], [500.8])

    assert stage.conference_delta_m is not None
    assert abs(stage.conference_delta_m) <= 0.01
    assert stage.ac_point_out_of_order is False
    assert stage.fitting_volume_hm3 == 500.8
    assert stage.forebay_cota_m == 310.024


def test_an_incoherent_ac_point_repeated_across_stages_is_kept() -> None:
    stages = _ac_points([310.012, 310.012], [500.0, 500.0])
    assert [stage.ac_point_out_of_order for stage in stages] == [False, False]
    assert [stage.fitting_volume_hm3 for stage in stages] == [500.0, 500.0]
    assert [stage.forebay_cota_m for stage in stages] == [310.012, 310.012]


def test_a_coherent_ac_point_where_the_area_falls_falls_back_to_the_polynomial() -> (
    None
):
    (stage,) = _ac_points([309.004], [450.0], ca=_DIPPING_CA)
    assert stage.ac_point_out_of_order is True
    assert stage.fitting_volume_hm3 == pytest.approx(450.2, abs=1e-6)
    assert stage.forebay_cota_m == 309.004
    assert stage.conference_delta_m == pytest.approx(-0.004)


@pytest.mark.parametrize(
    ("cotvol_m", "level_hm3", "fallback_hm3", "side"),
    [(307.5, 350.0, 375.0, "below"), (312.5, 650.0, 625.0, "above")],
    ids=["below", "above"],
)
def test_an_incoherent_ac_point_past_the_range_falls_back_on_the_prolonged_polynomial(
    cotvol_m: float, level_hm3: float, fallback_hm3: float, side: str
) -> None:
    (stage,) = _ac_points([cotvol_m], [level_hm3])
    assert stage.ac_point_out_of_order is True
    assert stage.rule == "cotvol-level"
    assert stage.fitting_volume_hm3 == pytest.approx(fallback_hm3, abs=1e-6)
    assert stage.reference_volume_hm3 == stage.fitting_volume_hm3
    assert stage.forebay_cota_m == cotvol_m
    assert stage.extended_side == side
    assert stage.conference_delta_m == pytest.approx(
        evaluate_cota(_STEEP_VC, level_hm3) - cotvol_m
    )


def test_a_refused_ac_point_the_polynomial_never_reaches_names_its_stage() -> None:
    effective = _effective(
        [_constant(306.3)],
        vc=_PEAKED_VC,
        vmin=_VMIN,
        vmax=_VMAX,
        stage_varying={
            (_CODE, "volume_minimo"): (500.0,),
            (_CODE, "volume_maximo"): (500.0,),
        },
    )
    with pytest.raises(FieldParseError) as caught:
        plant_stage_volumes(effective, _CODE)
    assert (caught.value.path, caught.value.field) == (
        "hidr.dat",
        "volume-cota polynomial",
    )
    assert (
        "AC COTVOL level 306.3 m of stage 0; prolonged above its maximum volume"
        in str(caught.value)
    )


#: ``1000 − 3·h`` km²: falling as the cota rises.
_FALLING_CA = (1000.0, -3.0, 0.0, 0.0, 0.0)


def test_a_level_past_where_the_polynomial_stops_rising_is_refused() -> None:
    effective = _effective(
        [_PEAKED_VC] * 3,
        vc=_PEAKED_VC,
        vmin=_VMIN,
        vmax=_VMAX,
        stage_varying={
            (_CODE, "volume_minimo"): (_VMIN, 700.0, 700.0),
            (_CODE, "volume_maximo"): (_VMAX, 700.0, 700.0),
        },
        tipo_regulacao="M",
    )
    with pytest.raises(FieldParseError) as caught:
        plant_stage_volumes(effective, _CODE)
    assert (caught.value.path, caught.value.field) == (
        "hidr.dat",
        "volume-cota polynomial",
    )
    assert str(caught.value) == (
        f"hidr.dat: the volume-cota polynomial of plant {_CODE} (PLANT) stops "
        "rising at 625.253 hm³, above its maximum volume; the AC VOLMIN/VOLMAX "
        "level of stages 1-2 lies beyond it."
    )


def test_an_ac_point_past_where_the_polynomial_stops_rising_is_refused() -> None:
    cotvol_m = evaluate_cota(_PEAKED_VC, 700.0)
    effective = _effective(
        [_constant(cotvol_m)],
        vc=_PEAKED_VC,
        vmin=_VMIN,
        vmax=_VMAX,
        stage_varying={
            (_CODE, "volume_minimo"): (700.0,),
            (_CODE, "volume_maximo"): (700.0,),
        },
    )
    with pytest.raises(FieldParseError) as caught:
        plant_stage_volumes(effective, _CODE)
    assert caught.value.field == "volume-cota polynomial"
    assert str(caught.value).endswith(
        "above its maximum volume; the AC COTVOL and AC VOLMIN/VOLMAX level of "
        "stage 0 lies beyond it."
    )


@pytest.mark.parametrize(
    ("cotvol_m", "side"),
    [(307.0, "below its minimum"), (313.0, "above its maximum")],
    ids=["below", "above"],
)
def test_an_area_that_falls_on_the_extended_stretch_is_refused(
    cotvol_m: float, side: str
) -> None:
    effective = _effective(
        [_constant(cotvol_m)], vc=_STEEP_VC, ca=_FALLING_CA, vmin=_VMIN, vmax=_VMAX
    )
    with pytest.raises(FieldParseError) as caught:
        plant_stage_volumes(effective, _CODE)
    assert (caught.value.path, caught.value.field) == (
        "hidr.dat",
        "cota-area polynomial",
    )
    message = str(caught.value)
    assert message.startswith(f"hidr.dat: the cota-area polynomial of plant {_CODE} ")
    assert f"{side} volume; the AC COTVOL level of stage 0 lies beyond it." in message


def test_an_order_break_inside_the_range_is_not_examined() -> None:
    effective = _effective(
        [_constant(310.0)], vc=_STEEP_VC, ca=_FALLING_CA, vmin=_VMIN, vmax=_VMAX
    )
    (stage,) = _resolved(effective)
    assert stage.rule == "cotvol"
    assert stage.fitting_volume_hm3 == pytest.approx(500.0, abs=1e-6)
    assert stage.extended_side is None


@pytest.mark.parametrize("level_hm3", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    "cota_polynomial", [_LINEAR_VC, _constant(90.0)], ids=["level", "cotvol-level"]
)
def test_a_non_finite_level_names_the_plant_and_its_stage(
    level_hm3: float, cota_polynomial: tuple[float, ...]
) -> None:
    effective = _effective(
        [cota_polynomial] * 2,
        stage_varying={
            (_CODE, "volume_minimo"): (500.0, level_hm3),
            (_CODE, "volume_maximo"): (500.0, level_hm3),
        },
    )
    with pytest.raises(
        ValueError, match=rf"plant {_CODE}, stage 1: the AC VOLMIN/VOLMAX level is"
    ):
        plant_stage_volumes(effective, _CODE)


@pytest.mark.parametrize(
    ("level_hm3", "reach"),
    [
        (2601.0, "above its maximum volume as far as 2600.0 hm³"),
        (-1.0, "below its minimum volume as far as 0.0 hm³"),
    ],
    ids=["past-ten-range-widths", "below-volume-0"],
)
def test_a_level_past_the_search_limit_is_refused(level_hm3: float, reach: str) -> None:
    with pytest.raises(FieldParseError) as caught:
        plant_stage_volumes(_single_rule_effective("level", level_hm3), _CODE)
    assert (caught.value.path, caught.value.field) == (
        "hidr.dat",
        "volume-cota polynomial",
    )
    assert str(caught.value) == (
        f"hidr.dat: the volume-cota polynomial of plant {_CODE} (PLANT) is "
        f"prolonged {reach}; the AC VOLMIN/VOLMAX level {level_hm3} hm³ of "
        "stage 0 lies beyond it."
    )


def test_a_level_at_the_search_limit_resolves() -> None:
    (stage,) = _resolved(_single_rule_effective("level", 2600.0))
    assert stage.rule == "level"
    assert stage.fitting_volume_hm3 == 2600.0
    assert stage.extended_side == "above"


def test_a_level_off_a_zero_width_range_is_beyond_the_prolonged_stretch() -> None:
    """The stage-level selection requires ``volume_minimo < volume_maximo``,
    so no converted plant reaches this."""
    effective = _effective(
        [_STEEP_VC],
        vc=_STEEP_VC,
        vmin=500.0,
        vmax=500.0,
        stage_varying={
            (_CODE, "volume_minimo"): (510.0,),
            (_CODE, "volume_maximo"): (510.0,),
        },
    )
    with pytest.raises(FieldParseError) as caught:
        plant_stage_volumes(effective, _CODE)
    assert str(caught.value) == (
        f"hidr.dat: the volume-cota polynomial of plant {_CODE} (PLANT) is "
        "prolonged above its maximum volume as far as 500.0 hm³; the AC "
        "VOLMIN/VOLMAX level 510.0 hm³ of stage 0 lies beyond it."
    )


@pytest.mark.parametrize(
    "stage_varying",
    [
        {},
        {
            (_CODE, "volume_minimo"): (_VMIN, 500.0),
            (_CODE, "volume_maximo"): (_VMAX, 500.0),
        },
    ],
    ids=["two-cotvol-stages", "a-refused-ac-point"],
)
def test_two_stage_points_at_one_volume_name_the_plant_and_the_stage(
    stage_varying: Mapping[tuple[int, str], tuple[float, ...]],
) -> None:
    """Both ``COTVOL`` cotas lie within ``COTA_TOLERANCE_M`` below the 308 m
    the polynomial reads at the 400 hm³ minimum, so both take that volume."""
    effective = _effective(
        [_constant(307.995), _constant(307.998)],
        vc=_STEEP_VC,
        vmin=_VMIN,
        vmax=_VMAX,
        stage_varying=stage_varying,
    )
    with pytest.raises(
        ValueError,
        match=(
            rf"^plant {_CODE}, stage 1: its stage point at 400.0 hm³ reads "
            r"307.998 m and stage 0's 307.995 m$"
        ),
    ):
        plant_stage_volumes(effective, _CODE)


def test_a_runofriver_plant_declares_its_range_out_to_its_stage_volumes() -> None:
    effective = _effective(
        [_constant(307.0)], vc=_STEEP_VC, vmin=_VMIN, vmax=_VMAX, stage_level=True
    )

    assert declared_storage_range(effective, _CODE) == pytest.approx((350.0, 600.0))


def test_a_runofriver_plant_declares_its_range_up_to_a_stage_volume_above_it() -> None:
    effective = _effective(
        [_constant(313.0)], vc=_STEEP_VC, vmin=_VMIN, vmax=_VMAX, stage_level=True
    )

    assert declared_storage_range(effective, _CODE) == pytest.approx((400.0, 650.0))


@pytest.mark.parametrize(
    ("levels_hm3", "declared"),
    [((650.0, 650.0), (650.0, 650.0)), ((450.0, 520.0), (450.0, 520.0))],
    ids=["constant", "changing"],
)
def test_a_reservoir_held_at_one_level_declares_that_level(
    levels_hm3: tuple[float, float], declared: tuple[float, float]
) -> None:
    effective = _effective(
        [_STEEP_VC, _STEEP_VC],
        vc=_STEEP_VC,
        vmin=_VMIN,
        vmax=_VMAX,
        stage_varying={
            (_CODE, "volume_minimo"): levels_hm3,
            (_CODE, "volume_maximo"): levels_hm3,
        },
        tipo_regulacao="M",
        stage_level=True,
    )

    assert declared_storage_range(effective, _CODE) == declared


def test_a_reservoir_with_only_a_cotvol_keeps_its_operating_range_widened() -> None:
    effective = _effective(
        [_constant(307.0)],
        vc=_STEEP_VC,
        vmin=_VMIN,
        vmax=_VMAX,
        tipo_regulacao="M",
        stage_level=True,
    )

    assert declared_storage_range(effective, _CODE) == pytest.approx((350.0, 600.0))


def test_a_reservoir_stage_without_a_rule_keeps_its_operating_range() -> None:
    effective = _effective(
        [_STEEP_VC, _STEEP_VC],
        vc=_STEEP_VC,
        vmin=_VMIN,
        vmax=_VMAX,
        stage_varying={
            (_CODE, "volume_minimo"): (420.0, 650.0),
            (_CODE, "volume_maximo"): (580.0, 650.0),
        },
        tipo_regulacao="M",
        stage_level=True,
    )

    assert plant_stage_volumes(effective, _CODE)[0] is None
    assert declared_storage_range(effective, _CODE) == (420.0, 650.0)


@pytest.mark.parametrize("tipo_regulacao", ["D", "M"])
def test_a_plant_outside_the_selection_declares_its_storage_envelope(
    tipo_regulacao: str,
) -> None:
    effective = _effective(
        [_constant(307.0)],
        vc=_STEEP_VC,
        vmin=_VMIN,
        vmax=_VMAX,
        tipo_regulacao=tipo_regulacao,
    )

    assert declared_storage_range(effective, _CODE) == storage_envelope(
        effective, _CODE
    )
    assert declared_storage_range(effective, _CODE) == (
        (500.0, 500.0) if tipo_regulacao == "D" else (_VMIN, _VMAX)
    )


@pytest.mark.parametrize("tipo_regulacao", ["D", "M"])
def test_a_selected_plant_with_its_cadastro_minimum_above_the_maximum_is_named(
    tipo_regulacao: str,
) -> None:
    effective = _effective(
        [_constant(90.0)],
        vmin=1200.0,
        vmax=100.0,
        tipo_regulacao=tipo_regulacao,
        stage_level=True,
    )

    with pytest.raises(ValueError, match=rf"^plant {_CODE} \(PLANT\): .*volume_minimo"):
        declared_storage_range(effective, _CODE)


def _stage_volume(volume_hm3: float) -> StageVolume:
    return StageVolume(
        rule="reference",
        fitting_volume_hm3=volume_hm3,
        reference_volume_hm3=volume_hm3,
        forebay_cota_m=0.0,
        cotvol_cota_m=None,
        extended_side=None,
        conference_delta_m=None,
        ac_point_out_of_order=False,
    )


def _stages(start: date, *hours: float) -> list[OperativeStage]:
    """Back-to-back stages from *start*, one per entry of *hours*."""
    stages: list[OperativeStage] = []
    for index, stage_hours in enumerate(hours):
        end = start + timedelta(hours=stage_hours)
        stages.append(
            OperativeStage(
                index=index,
                start_date=start,
                end_date=end,
                season_id=start.month - 1,
                block_hours=(stage_hours,),
            )
        )
        start = end
    return stages


def test_the_stages_starting_in_a_month_weigh_by_their_hours() -> None:
    monthly = monthly_reference_volumes(
        [_stage_volume(100.0), _stage_volume(200.0)],
        _stages(date(2026, 3, 1), 168.0, 552.0),
        float_digits=None,
    )
    assert monthly == {3: pytest.approx((168 * 100 + 552 * 200) / 720, abs=0.1)}


def test_a_stage_counts_only_in_the_month_it_starts_in() -> None:
    monthly = monthly_reference_volumes(
        [_stage_volume(100.0), _stage_volume(200.0)],
        _stages(date(2026, 10, 31), 168.0, 552.0),
        float_digits=None,
    )
    assert monthly == {
        10: pytest.approx(100.0, abs=0.1),
        11: pytest.approx(200.0, abs=0.1),
    }


def test_a_month_no_stage_starts_in_is_absent() -> None:
    monthly = monthly_reference_volumes(
        [_stage_volume(100.0), _stage_volume(200.0)],
        _stages(date(2026, 2, 21), 168.0, 168.0),
        float_digits=None,
    )
    assert set(monthly) == {2}
    assert 1 not in monthly


def test_stages_without_a_rule_leave_their_month_out() -> None:
    monthly = monthly_reference_volumes(
        [None, None, _stage_volume(500.0), _stage_volume(500.0)],
        _stages(date(2026, 3, 18), 168.0, 168.0, 168.0, 168.0),
        float_digits=None,
    )
    assert monthly == {4: 500.0}


def test_a_stage_without_a_rule_takes_no_hours_from_its_month() -> None:
    monthly = monthly_reference_volumes(
        [None, _stage_volume(200.0)],
        _stages(date(2026, 3, 1), 168.0, 552.0),
        float_digits=None,
    )
    assert monthly == {3: 200.0}


@pytest.mark.parametrize("digits", [None, 17, DEFAULT_FLOAT_DIGITS])
@pytest.mark.parametrize("volume_hm3", [95.37, 214.08, 2244.02, 2236.88])
def test_a_month_whose_stages_share_one_volume_reads_that_volume_exactly(
    volume_hm3: float, digits: int | None
) -> None:
    """Three 168 h March stages at 95.37 hm³, the mini deck's P. ESTRELA level,
    average to 95.36999999999999 in floats, below the 95.37 hm³ minimum its
    ``hydros.json`` entry declares."""
    monthly = monthly_reference_volumes(
        [_stage_volume(volume_hm3)] * 3,
        _stages(date(2026, 3, 14), 168.0, 168.0, 168.0),
        float_digits=digits,
    )
    assert monthly == {3: volume_hm3}


@pytest.mark.parametrize("digits", [4, DEFAULT_FLOAT_DIGITS])
def test_each_monthly_volume_is_rounded_as_the_case_json_is(digits: int) -> None:
    """The rounded volume is what the JSON writer writes back unchanged."""
    volumes = [_stage_volume(2244.0168996712086), _stage_volume(2236.8778056506017)]
    calendar = _stages(date(2026, 3, 14), 168.0, 168.0)
    unrounded = monthly_reference_volumes(volumes, calendar, float_digits=None)

    monthly = monthly_reference_volumes(volumes, calendar, float_digits=digits)

    assert monthly == {3: round_floats(unrounded[3], digits)}
    assert round_floats(monthly, digits) == monthly


@pytest.mark.parametrize(
    ("volumes", "hours", "message"),
    [
        ([100.0], (168.0, 168.0), "1 stage volumes for a calendar of 2 stages"),
        ([100.0, 200.0], (0.0, 0.0), "month 3 last zero hours"),
    ],
    ids=["length-mismatch", "zero-hours"],
)
def test_an_inconsistent_calendar_is_refused(
    volumes: list[float], hours: tuple[float, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        monthly_reference_volumes(
            [_stage_volume(v) for v in volumes],
            _stages(date(2026, 3, 1), *hours),
            float_digits=None,
        )
