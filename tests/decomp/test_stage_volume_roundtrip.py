"""Round trip of each stage's ``AC COTVOL`` cota through its volume on the
sampled forebay curve.

The values are synthetic and hand-computed. The base polynomial is the concave
``h(V) = 79.9 + 0.0022·V − 1e-7·V²`` (m, V in hm³), sampled at
:data:`VHA_CURVE_POINTS` rows 50 hm³ apart over [1000, 5950] hm³, so row k sits
at ``1000 + 50k`` hm³ and ``82 + 0.1k − 0.00025k²`` m. Each expected volume is
the linear interpolation between the two rows bracketing its cota: 83.10 m lies
between row 11 (83.06975 m) and row 12 (83.164 m), at
``1550 + 50·0.03025/0.09425 ≈ 1566.05`` hm³. Tier-1: no deck, no ``novomodelo``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from novomodelo_bridge.core.hydro_geometry import sample_vha_curve
from novomodelo_bridge.core.productivity import evaluate_cota
from novomodelo_bridge.decomp.converters.cadastro import resolve_stage_volume

if TYPE_CHECKING:
    from collections.abc import Sequence

_VC = (79.9, 0.0022, -1e-7, 0.0, 0.0)
_VMIN, _VMAX = 1000.0, 5950.0
_COTVOL_VOLUMES = [
    (83.10, 1566.05),
    (84.50, 2339.77),
    (85.90, 3189.78),
    (87.30, 4144.36),
    (88.70, 5255.46),
]
_EACH_COTA = pytest.mark.parametrize(
    ("cota_m", "volume_hm3"),
    _COTVOL_VOLUMES,
    ids=[f"{cota:.2f}-m" for cota, _ in _COTVOL_VOLUMES],
)


def _curve(extra_volumes: Sequence[float] = ()) -> tuple[list[float], list[float]]:
    volumes, heights, _ = sample_vha_curve(
        _VC, (0.0,) * 5, _VMIN, _VMAX, extra_volumes=extra_volumes
    )
    return volumes, heights


@_EACH_COTA
def test_each_cota_reads_back_from_its_volume_on_the_sampled_curve(
    cota_m: float, volume_hm3: float
) -> None:
    volumes, heights = _curve()

    stage = resolve_stage_volume(cota_m, volumes, heights)

    assert stage.clamped_side is None
    assert stage.fitting_volume_hm3 == pytest.approx(volume_hm3, abs=0.1)
    assert np.interp(stage.fitting_volume_hm3, volumes, heights) == pytest.approx(
        cota_m, abs=0.01
    )


@pytest.mark.parametrize(
    ("cota_m", "side", "end_row"),
    [(81.80, "below", 0), (89.65, "above", -1)],
    ids=["below", "above"],
)
def test_a_cota_past_an_end_of_the_curve_takes_that_end_volume(
    cota_m: float, side: str, end_row: int
) -> None:
    volumes, heights = _curve()

    stage = resolve_stage_volume(cota_m, volumes, heights)

    assert stage.clamped_side == side
    assert stage.fitting_volume_hm3 == pytest.approx(volumes[end_row], abs=1e-9)


@_EACH_COTA
def test_a_coherent_ac_level_agrees_with_the_cota_without_moving_the_volume(
    cota_m: float, volume_hm3: float
) -> None:
    volumes, heights = _curve()

    unchecked = resolve_stage_volume(cota_m, volumes, heights)
    checked = resolve_stage_volume(
        cota_m, volumes, heights, ac_cota_m=evaluate_cota(_VC, volume_hm3)
    )

    assert checked.fitting_volume_hm3 == pytest.approx(
        unchecked.fitting_volume_hm3, abs=1e-9
    )
    assert checked.conference_delta_m is not None
    assert abs(checked.conference_delta_m) <= 0.01


def test_an_ac_level_below_the_curve_agrees_with_a_cota_clamped_below() -> None:
    """900 hm³ is 81.799 m on the unclamped polynomial but 82 m on the curve."""
    volumes, heights = _curve()

    stage = resolve_stage_volume(
        81.80, volumes, heights, ac_cota_m=evaluate_cota(_VC, 900.0)
    )

    assert stage.clamped_side == "below"
    assert stage.conference_delta_m is not None
    assert abs(stage.conference_delta_m) <= 0.01
    assert abs(np.interp(900.0, volumes, heights) - 81.80) > 0.01


@_EACH_COTA
def test_each_cota_reads_back_on_the_curve_with_the_stage_volumes_as_breakpoints(
    cota_m: float, volume_hm3: float
) -> None:
    volumes, heights = _curve()
    stage_volumes = [
        resolve_stage_volume(cota, volumes, heights).fitting_volume_hm3
        for cota, _ in _COTVOL_VOLUMES
    ]
    augmented_volumes, augmented_heights = _curve(extra_volumes=stage_volumes)

    reread = resolve_stage_volume(cota_m, augmented_volumes, augmented_heights)

    assert np.interp(
        reread.fitting_volume_hm3, augmented_volumes, augmented_heights
    ) == pytest.approx(cota_m, abs=0.01)
    (row,) = [
        i
        for i, volume in enumerate(augmented_volumes)
        if volume == pytest.approx(volume_hm3, abs=0.1)
    ]
    assert augmented_heights[row] == pytest.approx(cota_m, abs=0.01)
