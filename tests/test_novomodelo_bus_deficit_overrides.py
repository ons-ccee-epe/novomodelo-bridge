"""Tests for the vendored bus-deficit override case.

``tests/fixtures/novomodelo_bus_deficit_overrides`` is novomodelo's
``d63-stage-varying-deficit`` deterministic example migrated to the 0.24 load
format by novomodelo's ``scripts/migrate_load_entity.py``; the generator itself
is not vendored. The closed-form deficit costs asserted here come from that
example's oracle, restated as constants.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from tests.conftest import (
    requires_novomodelo_python,
    solve_stage_deficit_costs,
)

_FIXTURE = Path(__file__).parent / "fixtures" / "novomodelo_bus_deficit_overrides"

_BLOCK_HOURS_BY_STAGE = ((730.0,), (240.0, 490.0))
_DEFICIT_MW = 20.0
_FIRST_SEGMENT_COST_PER_MWH = 500.0
_SECOND_SEGMENT_COST_PER_MWH = 5000.0
_DEPTHS_MW_WITH_FILE = ((10.0,), (18.0, 0.0))
_DEPTHS_MW_WITHOUT_FILE = ((10.0,), (10.0, 10.0))


def _closed_form_deficit_costs(depths_mw: Sequence[Sequence[float]]) -> list[float]:
    return [
        sum(
            hours
            * (
                _FIRST_SEGMENT_COST_PER_MWH * depth
                + _SECOND_SEGMENT_COST_PER_MWH * (_DEFICIT_MW - depth)
            )
            for hours, depth in zip(stage_hours, stage_depths, strict=True)
        )
        for stage_hours, stage_depths in zip(
            _BLOCK_HOURS_BY_STAGE, depths_mw, strict=True
        )
    ]


@requires_novomodelo_python
def test_the_stage_varying_deficit_case_validates(tmp_path: Path) -> None:
    import novomodelo.io

    copy = tmp_path / "case"
    shutil.copytree(_FIXTURE, copy)

    result = novomodelo.io.validate(str(copy))

    assert result["valid"] is True
    assert result["errors"] == []
    assert result["warnings"] == []


def test_the_closed_form_gives_the_example_oracle() -> None:
    assert _closed_form_deficit_costs(_DEPTHS_MW_WITH_FILE) == [
        40_150_000.0,
        53_560_000.0,
    ]
    assert _closed_form_deficit_costs(_DEPTHS_MW_WITHOUT_FILE) == [
        40_150_000.0,
        40_150_000.0,
    ]


@requires_novomodelo_python
def test_without_its_deficit_file_the_case_costs_the_bus_curve(tmp_path: Path) -> None:
    case = tmp_path / "case"
    shutil.copytree(_FIXTURE, case)
    (case / "constraints" / "penalty_overrides_bus_deficit.parquet").unlink()

    costs = solve_stage_deficit_costs(case, tmp_path / "out")

    assert [costs[key] for key in sorted(costs)] == pytest.approx(
        _closed_form_deficit_costs(_DEPTHS_MW_WITHOUT_FILE), rel=1e-6
    )


@requires_novomodelo_python
def test_with_its_deficit_file_the_case_costs_the_stage_and_block_depths(
    tmp_path: Path,
) -> None:
    case = tmp_path / "case"
    shutil.copytree(_FIXTURE, case)

    costs = solve_stage_deficit_costs(case, tmp_path / "out")

    assert [costs[key] for key in sorted(costs)] == pytest.approx(
        _closed_form_deficit_costs(_DEPTHS_MW_WITH_FILE), rel=1e-6
    )
