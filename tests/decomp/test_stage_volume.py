"""Tests for each stage's volume at its ``AC COTVOL`` cota on the base cadastro curve.

Pins ``resolve_stage_volume`` on hand-built curves and ``plant_stage_volumes``
on a hand-built ``EffectiveCadastro`` whose base polynomial is linear, so the
sampled curve is exact and every expected volume is closed-form. Tier-1: no
deck, no ``novomodelo``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from novomodelo_bridge.decomp.converters.cadastro import (
    EffectiveCadastro,
    plant_stage_volumes,
    resolve_stage_volume,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_CODE = 7
# 80 m at 0 hm³, rising 1 m per 100 hm³.
_LINEAR_VC = (80.0, 0.01, 0.0, 0.0, 0.0)


def _curve(bottom_m: float) -> tuple[list[float], list[float]]:
    """Three rows from 100 to 300 hm³, rising 1 m per 100 hm³ from *bottom_m*."""
    return [100.0, 200.0, 300.0], [bottom_m, bottom_m + 1.0, bottom_m + 2.0]


def _constant(cota_m: float) -> tuple[float, ...]:
    return (cota_m, 0.0, 0.0, 0.0, 0.0)


def _effective(
    cota_polynomials: Sequence[tuple[float, ...]],
    *,
    vc: Sequence[float] = _LINEAR_VC,
    vmin: float = 100.0,
    vmax: float = 1200.0,
    stage_varying: Mapping[tuple[int, str], tuple[float, ...]] | None = None,
) -> EffectiveCadastro:
    """One run-of-river plant, its reference volume mid-range, one effective
    cota polynomial per stage."""
    row: dict[str, object] = {
        "tipo_regulacao": "D",
        "volume_minimo": vmin,
        "volume_maximo": vmax,
        "volume_referencia": (vmin + vmax) / 2,
    }
    for i in range(5):
        row[f"a{i}_volume_cota"] = vc[i]
        row[f"a{i}_cota_area"] = 0.0
    base = pd.DataFrame({_CODE: row}).T
    base.index.name = "codigo_usina"
    return EffectiveCadastro(
        base=base,
        n_stages=len(cota_polynomials),
        stage_varying=dict(stage_varying or {}),
        cota_polynomials={_CODE: tuple(cota_polynomials)},
    )


def test_an_interior_cota_resolves_unclamped_on_the_curve() -> None:
    volumes, heights = _curve(85.0)
    stage = resolve_stage_volume(85.90, volumes, heights)
    assert stage.clamped_side is None
    assert stage.fitting_volume_hm3 == pytest.approx(190.0)
    assert stage.forebay_cota_m == pytest.approx(85.90, abs=0.01)
    assert stage.reference_volume_hm3 == stage.fitting_volume_hm3
    assert stage.cotvol_cota_m == 85.90
    assert stage.conference_delta_m is None


@pytest.mark.parametrize(
    ("bottom_m", "cotvol_m"),
    [(95.50, 95.32), (82.575, 82.50)],
    ids=["0.18-m-below", "0.075-m-below"],
)
def test_a_cota_below_the_curve_clamps_to_its_first_volume(
    bottom_m: float, cotvol_m: float
) -> None:
    volumes, heights = _curve(bottom_m)
    stage = resolve_stage_volume(cotvol_m, volumes, heights)
    assert stage.clamped_side == "below"
    assert stage.fitting_volume_hm3 == pytest.approx(volumes[0], abs=1e-9)
    assert stage.forebay_cota_m == pytest.approx(bottom_m, abs=0.01)


def test_a_cota_above_the_curve_clamps_to_its_last_volume() -> None:
    volumes, heights = _curve(85.0)
    stage = resolve_stage_volume(87.5, volumes, heights)
    assert stage.clamped_side == "above"
    assert stage.fitting_volume_hm3 == pytest.approx(volumes[-1], abs=1e-9)
    assert stage.forebay_cota_m == pytest.approx(heights[-1], abs=0.01)


@pytest.mark.parametrize(
    ("cotvol_m", "end_volume"),
    [(84.995, 100.0), (87.005, 300.0)],
    ids=["below", "above"],
)
def test_a_cota_within_the_tolerance_past_an_end_is_not_clamped(
    cotvol_m: float, end_volume: float
) -> None:
    volumes, heights = _curve(85.0)
    stage = resolve_stage_volume(cotvol_m, volumes, heights)
    assert stage.clamped_side is None
    assert stage.fitting_volume_hm3 == pytest.approx(end_volume, abs=1e-9)
    assert stage.forebay_cota_m == pytest.approx(cotvol_m, abs=0.01)


def test_the_ac_level_sets_the_conference_delta_without_moving_the_volume() -> None:
    volumes, heights = _curve(85.0)
    unchecked = resolve_stage_volume(85.90, volumes, heights)
    checked = resolve_stage_volume(85.90, volumes, heights, ac_cota_m=85.95)
    assert checked.conference_delta_m == pytest.approx(0.05, abs=1e-6)
    assert checked.fitting_volume_hm3 == unchecked.fitting_volume_hm3


@pytest.mark.parametrize("cotvol_m", [math.nan, math.inf, -math.inf])
def test_a_non_finite_cota_is_refused(cotvol_m: float) -> None:
    volumes, heights = _curve(85.0)
    with pytest.raises(ValueError, match="AC COTVOL cota"):
        resolve_stage_volume(cotvol_m, volumes, heights)


def test_the_ac_level_is_checked_on_the_unclamped_base_polynomial() -> None:
    """A level below the cadastro minimum agrees with a ``COTVOL`` below the
    curve; the curve's own height there, the minimum's, would not."""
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
    (stage,) = plant_stage_volumes(effective, _CODE)
    assert stage.clamped_side == "below"
    assert stage.conference_delta_m is not None
    assert abs(stage.conference_delta_m) <= 0.01


def test_each_stage_resolves_its_own_cotvol_and_checks_only_a_declared_level() -> None:
    effective = _effective(
        [_constant(90.0), _constant(91.0)],
        stage_varying={
            (_CODE, "volume_minimo"): (100.0, 1050.0),
            (_CODE, "volume_maximo"): (1200.0, 1050.0),
        },
    )
    first, second = plant_stage_volumes(effective, _CODE)
    assert [first.cotvol_cota_m, second.cotvol_cota_m] == [90.0, 91.0]
    assert first.fitting_volume_hm3 == pytest.approx(1000.0, abs=1e-6)
    assert second.fitting_volume_hm3 == pytest.approx(1100.0, abs=1e-6)
    assert first.conference_delta_m is None
    assert second.conference_delta_m == pytest.approx(90.5 - 91.0, abs=1e-6)


def test_a_stage_without_a_cotvol_resolves_at_its_storage_floor() -> None:
    effective = _effective([_LINEAR_VC, _constant(90.0)])
    before, _ = plant_stage_volumes(effective, _CODE)
    assert before.fitting_volume_hm3 == pytest.approx(650.0, abs=1e-6)
    assert before.clamped_side is None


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
    (stage,) = plant_stage_volumes(effective, _CODE)
    assert stage.conference_delta_m is None


def test_a_non_finite_cotvol_names_the_plant_and_its_stage() -> None:
    effective = _effective([_constant(90.0), _constant(math.nan)])
    with pytest.raises(ValueError, match=rf"plant {_CODE}, stage 1: .*AC COTVOL"):
        plant_stage_volumes(effective, _CODE)


def test_a_cadastro_minimum_above_the_maximum_names_the_plant() -> None:
    effective = _effective([_constant(90.0)], vmin=1200.0, vmax=100.0)
    with pytest.raises(ValueError, match=rf"plant {_CODE}: .*volume_minimo"):
        plant_stage_volumes(effective, _CODE)
