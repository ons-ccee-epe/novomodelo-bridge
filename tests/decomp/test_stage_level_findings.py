"""Tests for the findings on the converted plants whose ``AC`` sets their level.

Pins ``stage_level_findings`` on the DECOMP mini deck's ``EffectiveCadastro``,
as read, where it lists only the levels the plants are held at, and edited
with ``dataclasses.replace`` so a ``COTVOL`` level falls below the
``hidr.dat`` storage range, an ``AC VOLMIN = VOLMAX`` level moves away from
it, or a plant's ``hidr.dat`` storage range keeps its ``COTVOL`` from being
followed;
on a deck copy whose ``dadger.rv2`` carries one edit per finding; and the
convert discovery phase emitting them for that copy.
Tier-1: no ``novomodelo``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.productivity import evaluate_cota
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.converters.cadastro import (
    EffectiveCadastro,
    build_effective_cadastro,
    stage_level_findings,
)
from novomodelo_bridge.decomp.converters.cadastro.findings import (
    cotvol_not_followed_diagnostic,
)
from novomodelo_bridge.decomp.pipeline import _discover
from tests.conftest import write_dated_cotvol_findings_copy
from tests.newave.conftest import assert_no_repo_internal_leaks

if TYPE_CHECKING:
    from pathlib import Path

_ITUTINGA = 2
_ESTREITO = 8
_PORTO_ESTRELA = 135
_JIRAU = 285
_SANTO_ANTONIO = 287
_BELO_MONTE = 288
_CACU = 311
_PIMENTAL = 314
_LEVEL_CONFERENCE = "decomp-ac-cotvol-level-conference"
_NOT_FOLLOWED = "decomp-ac-cotvol-not-followed"
_FIXED_LEVEL = "decomp-ac-cotvol-fixed-level"
_HELD_LEVELS = "decomp-ac-cotvol-held-levels"
_DEGENERATE_RANGE = "hidr.dat minimum volume not below its maximum"


def _effective_cadastro(case: DecompCase) -> EffectiveCadastro:
    effective, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)
    return effective


@pytest.fixture(scope="module")
def mini_effective(decomp_mini_case: DecompCase) -> EffectiveCadastro:
    return _effective_cadastro(decomp_mini_case)


@pytest.fixture(scope="module")
def hydro_codes(decomp_mini_case: DecompCase) -> tuple[int, ...]:
    return tuple(decomp_mini_case.id_map.hydro_codes)


@pytest.fixture(scope="module")
def edited_case(tmp_path_factory: pytest.TempPathFactory) -> DecompCase:
    deck = write_dated_cotvol_findings_copy(tmp_path_factory.mktemp("edited") / "deck")
    return DecompCase.from_directory(deck)


@pytest.fixture(scope="module")
def edited_findings(edited_case: DecompCase) -> list[dx.Diagnostic]:
    return stage_level_findings(
        _effective_cadastro(edited_case), edited_case.id_map.hydro_codes
    )


def _finding(findings: list[dx.Diagnostic], code: str) -> dx.Diagnostic:
    (finding,) = (finding for finding in findings if finding.code == code)
    return finding


def _with_cotvol_level(
    effective: EffectiveCadastro, code: int, stage: int, cota_m: float
) -> EffectiveCadastro:
    """*effective* with plant *code*'s ``COTVOL`` level at *stage* set to
    *cota_m*, a constant polynomial."""
    polynomials = list(effective.cota_polynomials[code])
    polynomials[stage] = (cota_m, 0.0, 0.0, 0.0, 0.0)
    return dataclasses.replace(
        effective,
        cota_polynomials={**effective.cota_polynomials, code: tuple(polynomials)},
    )


def _with_excluded_levels(
    effective: EffectiveCadastro, code: int, cause: str, levels_m: tuple[float, ...]
) -> EffectiveCadastro:
    """*effective* with plant *code* alone excluded for *cause* and its
    ``COTVOL`` level at *levels_m*, one constant polynomial per stage."""
    return dataclasses.replace(
        effective,
        stage_level_excluded={code: cause},
        cota_polynomials={
            **effective.cota_polynomials,
            code: tuple((level, 0.0, 0.0, 0.0, 0.0) for level in levels_m),
        },
    )


def _with_volmin_volmax(
    effective: EffectiveCadastro, code: int, levels_hm3: tuple[float, ...]
) -> EffectiveCadastro:
    """*effective* with plant *code*'s ``AC VOLMIN`` and ``VOLMAX`` both at
    *levels_hm3*, one per stage."""
    return dataclasses.replace(
        effective,
        stage_varying={
            **effective.stage_varying,
            (code, "volume_minimo"): levels_hm3,
            (code, "volume_maximo"): levels_hm3,
        },
    )


def test_a_cotvol_level_below_the_range_is_only_a_held_level(
    mini_effective: EffectiveCadastro, hydro_codes: tuple[int, ...]
) -> None:
    effective = _with_cotvol_level(mini_effective, _JIRAU, 3, 82.5)

    (finding,) = stage_level_findings(effective, hydro_codes)

    assert finding.code == _HELD_LEVELS
    assert finding.table is not None
    assert [list(row) for row in finding.table.rows if row[0] == _JIRAU] == [
        [_JIRAU, "JIRAU", 90.0, 2738.974, "0-2"],
        [_JIRAU, "JIRAU", 82.5, 1239.916, "3"],
    ]


def test_a_volmin_volmax_level_apart_from_cotvol_is_an_info_row(
    mini_effective: EffectiveCadastro, hydro_codes: tuple[int, ...]
) -> None:
    effective = _with_volmin_volmax(
        mini_effective, _BELO_MONTE, (2260.0, 2260.0, 2236.88, 2236.88)
    )

    finding = _finding(stage_level_findings(effective, hydro_codes), _LEVEL_CONFERENCE)

    assert finding.severity is dx.Severity.INFO
    assert finding.table is not None
    assert finding.table.columns == ["Code", "Name", "Max gap (m)", "Stages"]
    ((code, _, max_gap, stages),) = finding.table.rows
    assert code == _BELO_MONTE
    assert max_gap == pytest.approx(0.045, abs=0.001)
    assert stages == "0-1"
    assert finding.table.caption == "Stage ids are 0-based."


def test_the_conference_comes_before_the_held_levels_and_names_nothing_internal(
    mini_effective: EffectiveCadastro, hydro_codes: tuple[int, ...]
) -> None:
    effective = _with_volmin_volmax(
        _with_cotvol_level(mini_effective, _JIRAU, 3, 82.5),
        _BELO_MONTE,
        (2260.0, 2260.0, 2236.88, 2236.88),
    )

    findings = stage_level_findings(effective, hydro_codes)

    assert [finding.code for finding in findings] == [_LEVEL_CONFERENCE, _HELD_LEVELS]
    assert_no_repo_internal_leaks(findings)


def test_the_unedited_mini_deck_lists_each_level_its_plants_are_held_at(
    mini_effective: EffectiveCadastro, hydro_codes: tuple[int, ...]
) -> None:
    (finding,) = stage_level_findings(mini_effective, hydro_codes)

    assert finding.code == _HELD_LEVELS
    assert finding.severity is dx.Severity.INFO
    assert finding.title == "Plants held at their dated AC COTVOL level (8)"
    assert finding.table is not None
    assert [list(row) for row in finding.table.rows] == [
        [_PORTO_ESTRELA, "P. ESTRELA", 256.72, 95.37, "0-3"],
        [_JIRAU, "JIRAU", 90.0, 2738.974, "0-3"],
        [_SANTO_ANTONIO, "STO ANTONIO", 71.3, 2282.8, "0-3"],
        [_BELO_MONTE, "BELO MONTE", 96.91, 2244.02, "0-1"],
        [_BELO_MONTE, "BELO MONTE", 96.89, 2236.88, "2-3"],
        [_CACU, "CACU", 476.18, 214.08, "0-3"],
        [_PIMENTAL, "PIMENTAL", 96.91, 2244.02, "0-1"],
        [_PIMENTAL, "PIMENTAL", 96.89, 2236.88, "2-3"],
    ]
    assert finding.table.caption == "Stage ids are 0-based."
    assert finding.remediation is None
    assert_no_repo_internal_leaks([finding])


def test_a_stage_with_only_an_ac_level_is_held_at_the_base_cota_of_that_level(
    mini_effective: EffectiveCadastro, hydro_codes: tuple[int, ...]
) -> None:
    base = mini_effective.base.loc[_BELO_MONTE]
    base_poly = tuple(float(base[f"a{i}_volume_cota"]) for i in range(5))
    first_two = mini_effective.cota_polynomials[_BELO_MONTE][:2]
    effective = dataclasses.replace(
        mini_effective,
        cota_polynomials={
            **mini_effective.cota_polynomials,
            _BELO_MONTE: (*first_two, base_poly, base_poly),
        },
    )

    (finding,) = stage_level_findings(effective, hydro_codes)

    assert finding.table is not None
    assert [list(row) for row in finding.table.rows if row[0] == _BELO_MONTE] == [
        [_BELO_MONTE, "BELO MONTE", 96.91, 2244.02, "0-1"],
        [
            _BELO_MONTE,
            "BELO MONTE",
            round(evaluate_cota(base_poly, 2236.88), 3),
            2236.88,
            "2-3",
        ],
    ]


def test_a_reservoir_stage_without_a_rule_is_in_no_row(
    mini_effective: EffectiveCadastro, hydro_codes: tuple[int, ...]
) -> None:
    base = mini_effective.base.copy()
    base.loc[_JIRAU, "tipo_regulacao"] = "M"
    base_poly = tuple(float(base.loc[_JIRAU, f"a{i}_volume_cota"]) for i in range(5))
    effective = dataclasses.replace(
        mini_effective,
        base=base,
        cota_polynomials={
            **mini_effective.cota_polynomials,
            _JIRAU: (
                base_poly,
                base_poly,
                *mini_effective.cota_polynomials[_JIRAU][2:],
            ),
        },
    )

    (finding,) = stage_level_findings(effective, hydro_codes)

    assert finding.table is not None
    assert [list(row) for row in finding.table.rows if row[0] == _JIRAU] == [
        [_JIRAU, "JIRAU", 90.0, 2738.974, "2-3"]
    ]


def test_the_held_levels_notes_say_the_move_between_levels_is_not_checked(
    mini_effective: EffectiveCadastro, hydro_codes: tuple[int, ...]
) -> None:
    (finding,) = stage_level_findings(mini_effective, hydro_codes)

    assert len(finding.notes) == 3
    assert (
        "does not check that the reservoir can move from one level to the next"
        in finding.notes[0]
    )


def test_no_converted_plant_means_no_stage_level_finding(
    mini_effective: EffectiveCadastro,
) -> None:
    assert stage_level_findings(mini_effective, hydro_codes=()) == []


def test_a_plant_not_converted_is_not_evaluated(
    mini_effective: EffectiveCadastro, hydro_codes: tuple[int, ...]
) -> None:
    effective = _with_cotvol_level(mini_effective, _JIRAU, 3, 82.5)
    without_jirau = tuple(code for code in hydro_codes if code != _JIRAU)

    (finding,) = stage_level_findings(effective, without_jirau)

    assert finding.code == _HELD_LEVELS
    assert finding.table is not None
    assert _JIRAU not in {row[0] for row in finding.table.rows}


def test_a_dated_cotvol_level_that_changes_but_is_not_followed_is_a_warning_row(
    edited_findings: list[dx.Diagnostic],
) -> None:
    finding = _finding(edited_findings, _NOT_FOLLOWED)

    assert finding.severity is dx.Severity.WARNING
    assert finding.title.endswith("(1)")
    assert finding.table is not None
    assert [list(row) for row in finding.table.rows] == [
        [_ITUTINGA, "ITUTINGA", _DEGENERATE_RANGE, "2-3"]
    ]
    assert finding.table.caption == "Stage ids are 0-based."


def test_a_dated_cotvol_with_one_level_on_every_stage_is_an_info_row(
    edited_findings: list[dx.Diagnostic],
) -> None:
    finding = _finding(edited_findings, _FIXED_LEVEL)

    assert finding.severity is dx.Severity.INFO
    assert finding.table is not None
    assert [list(row) for row in finding.table.rows] == [
        [_ESTREITO, "ESTREITO", _DEGENERATE_RANGE]
    ]
    assert finding.remediation is None


def test_every_stage_level_finding_comes_in_a_fixed_order_naming_nothing_internal(
    edited_findings: list[dx.Diagnostic],
) -> None:
    assert [finding.code for finding in edited_findings] == [
        _LEVEL_CONFERENCE,
        _NOT_FOLLOWED,
        _FIXED_LEVEL,
        _HELD_LEVELS,
    ]
    assert_no_repo_internal_leaks(edited_findings)


def test_an_excluded_plant_lists_its_cause_only_when_converted(
    mini_effective: EffectiveCadastro, hydro_codes: tuple[int, ...]
) -> None:
    effective = _with_excluded_levels(
        mini_effective,
        _ITUTINGA,
        "missing reference volume",
        (885.0, 885.0, 886.0, 886.0),
    )

    assert cotvol_not_followed_diagnostic(effective, hydro_codes=()) is None
    finding = cotvol_not_followed_diagnostic(effective, hydro_codes)
    assert finding is not None
    assert finding.table is not None
    ((code, _, cause, stages),) = finding.table.rows
    assert (code, cause, stages) == (_ITUTINGA, "no hidr.dat reference volume", "2-3")


def test_an_exclusion_cause_without_user_text_raises(
    mini_effective: EffectiveCadastro, hydro_codes: tuple[int, ...]
) -> None:
    effective = _with_excluded_levels(
        mini_effective, _ITUTINGA, "unknown cause", (885.0, 885.0, 886.0, 886.0)
    )

    with pytest.raises(KeyError, match="unknown cause"):
        cotvol_not_followed_diagnostic(effective, hydro_codes)


def test_discovering_a_deck_emits_every_stage_level_finding(tmp_path: Path) -> None:
    deck = write_dated_cotvol_findings_copy(tmp_path / "deck")

    with dx.collect() as collected:
        _discover(deck, boundary_fcf=False)

    codes = {diagnostic.code for diagnostic in collected}
    assert {
        _LEVEL_CONFERENCE,
        _NOT_FOLLOWED,
        _FIXED_LEVEL,
        _HELD_LEVELS,
    } <= codes
    assert_no_repo_internal_leaks(collected)
