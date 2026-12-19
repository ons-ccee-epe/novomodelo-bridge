"""Tests for the WARNING listing the plants that start below a spillway or
diversion sill the case does not model, and for the ``RT`` reader behind it.

Pins ``sill_exposure_diagnostic`` on the DECOMP mini deck's
``EffectiveCadastro`` and converted initial storage, as read and edited with
``dataclasses.replace`` so a sill moves between stages or a diversion sill
rises above the initial storage; ``retired_sills`` on a stub of the
``dadger``'s ``RT`` registers; and the convert discovery phase emitting the
finding for a copy of the deck.
Tier-1: no ``novomodelo``.
"""

from __future__ import annotations

import dataclasses
import shutil
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.decomp.converters.cadastro import (
    EffectiveCadastro,
    build_effective_cadastro,
    retired_sills,
    sill_exposure_diagnostic,
)
from novomodelo_bridge.decomp.converters.hydro import converted_initial_volumes
from novomodelo_bridge.decomp.pipeline import _discover
from tests.newave.conftest import assert_no_repo_internal_leaks

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from pathlib import Path

    from novomodelo_bridge.decomp.case import DecompCase

_CODE = "decomp-spill-sill-not-modeled"
_TRES_IRMAOS = 43
_GB_MUNHOZ = 74
_PARAIBUNA = 121
_ITAPEBI = 154
_MINI_DECK_ROWS = [
    [_GB_MUNHOZ, "G.B. MUNHOZ", "spillway", 3898.0, 2784.47, "0-3"],
    [120, "JAGUARI", "spillway", 1236.0, 883.91, "0-3"],
    [_PARAIBUNA, "PARAIBUNA", "spillway", 4732.0, 3501.25, "0-3"],
    [276, "RONDON II", "spillway", 476.29, 466.85, "0-3"],
]


class _RtStub:
    def __init__(self, frame: object) -> None:
        self._frame = frame

    def rt(self, *, df: bool) -> object:
        assert df
        return self._frame


@pytest.fixture(scope="module")
def mini_effective(decomp_mini_case: DecompCase) -> EffectiveCadastro:
    effective, _ = build_effective_cadastro(
        decomp_mini_case.dadger, decomp_mini_case.hidr, decomp_mini_case.calendar
    )
    return effective


@pytest.fixture(scope="module")
def initial_volumes(
    decomp_mini_case: DecompCase, mini_effective: EffectiveCadastro
) -> dict[int, float]:
    return converted_initial_volumes(decomp_mini_case, effective=mini_effective)


@pytest.fixture(scope="module")
def operated_codes(decomp_mini_case: DecompCase) -> tuple[int, ...]:
    return decomp_mini_case.id_map.operated_hydro_codes


def _with_sill(
    effective: EffectiveCadastro, code: int, column: str, volumes: tuple[float, ...]
) -> EffectiveCadastro:
    """*effective* with plant *code*'s *column* at *volumes* hm³, one per stage."""
    return dataclasses.replace(
        effective,
        stage_varying={**effective.stage_varying, (code, column): volumes},
    )


def _rows(
    effective: EffectiveCadastro,
    initial_volumes: Mapping[int, float],
    operated_codes: Collection[int],
    retired: Collection[str] = frozenset(),
) -> list[list[object]]:
    finding = sill_exposure_diagnostic(
        effective, initial_volumes, operated_codes=operated_codes, retired=retired
    )
    assert finding is not None
    assert finding.table is not None
    return [list(row) for row in finding.table.rows]


def test_the_unedited_mini_deck_lists_the_plants_starting_below_their_spillway_sill(
    decomp_mini_case: DecompCase,
    mini_effective: EffectiveCadastro,
    initial_volumes: dict[int, float],
    operated_codes: tuple[int, ...],
) -> None:
    finding = sill_exposure_diagnostic(
        mini_effective,
        initial_volumes,
        operated_codes=operated_codes,
        retired=retired_sills(decomp_mini_case.dadger),
    )

    assert finding is not None
    assert finding.code == _CODE
    assert finding.severity is dx.Severity.WARNING
    assert finding.title == "Initial storage below a spillway or diversion sill (4)"
    assert finding.table is not None
    assert finding.table.columns == [
        "Code",
        "Name",
        "Sill",
        "Sill volume (hm³)",
        "Initial storage (hm³)",
        "Stages",
    ]
    assert [list(row) for row in finding.table.rows] == _MINI_DECK_ROWS
    assert finding.table.caption == "Stage ids are 0-based."
    assert len(finding.notes) == 2
    assert finding.remediation is None
    assert_no_repo_internal_leaks([finding])


def test_rt_crista_removes_every_spillway_row(
    mini_effective: EffectiveCadastro,
    initial_volumes: dict[int, float],
    operated_codes: tuple[int, ...],
) -> None:
    finding = sill_exposure_diagnostic(
        mini_effective,
        initial_volumes,
        operated_codes=operated_codes,
        retired=frozenset({"CRISTA"}),
    )

    assert finding is None


def test_rt_desvio_keeps_the_spillway_rows_and_says_why_no_diversion_row_is_listed(
    mini_effective: EffectiveCadastro,
    initial_volumes: dict[int, float],
    operated_codes: tuple[int, ...],
) -> None:
    finding = sill_exposure_diagnostic(
        mini_effective,
        initial_volumes,
        operated_codes=operated_codes,
        retired=frozenset({"DESVIO"}),
    )

    assert finding is not None
    assert finding.table is not None
    assert [list(row) for row in finding.table.rows] == _MINI_DECK_ROWS
    assert finding.notes[-1] == (
        "The deck's RT DESVIO register removes the diversion sill, so no "
        "diversion row is listed."
    )


def test_an_unknown_rt_mnemonic_removes_no_sill(
    mini_effective: EffectiveCadastro,
    initial_volumes: dict[int, float],
    operated_codes: tuple[int, ...],
) -> None:
    finding = sill_exposure_diagnostic(
        mini_effective,
        initial_volumes,
        operated_codes=operated_codes,
        retired=frozenset({"OUTRA"}),
    )

    assert finding is not None
    assert finding.table is not None
    assert [list(row) for row in finding.table.rows] == _MINI_DECK_ROWS
    assert len(finding.notes) == 2


def test_retired_sills_reads_each_rt_mnemonic_trimmed_and_upper_cased() -> None:
    stub = _RtStub(pd.DataFrame({"restricao": [" crista", "DESVIO"]}))

    assert retired_sills(stub) == frozenset({"CRISTA", "DESVIO"})


@pytest.mark.parametrize("frame", [pd.DataFrame(), None])
def test_a_deck_without_rt_retires_no_sill(frame: object) -> None:
    assert retired_sills(_RtStub(frame)) == frozenset()


def test_the_mini_deck_retires_no_sill(decomp_mini_case: DecompCase) -> None:
    assert retired_sills(decomp_mini_case.dadger) == frozenset()


def test_a_plant_dropped_from_the_operated_codes_is_not_listed(
    mini_effective: EffectiveCadastro,
    initial_volumes: dict[int, float],
    operated_codes: tuple[int, ...],
) -> None:
    without_paraibuna = tuple(code for code in operated_codes if code != _PARAIBUNA)

    rows = _rows(mini_effective, initial_volumes, without_paraibuna)

    assert [row for row in _MINI_DECK_ROWS if row[0] != _PARAIBUNA] == rows


def test_a_run_of_river_plant_below_its_sill_is_not_listed(
    mini_effective: EffectiveCadastro,
    initial_volumes: dict[int, float],
    operated_codes: tuple[int, ...],
) -> None:
    base = mini_effective.base.loc[_ITAPEBI]
    assert str(base["tipo_regulacao"]).strip() == "D"
    assert base["volume_minimo"] < base["volume_maximo"]
    assert initial_volumes[_ITAPEBI] < base["volume_vertedouro"]
    assert _ITAPEBI in operated_codes

    rows = _rows(mini_effective, initial_volumes, operated_codes)

    assert _ITAPEBI not in {row[0] for row in rows}


def test_a_plant_starting_at_its_sill_within_float_noise_is_not_listed(
    mini_effective: EffectiveCadastro,
    initial_volumes: dict[int, float],
    operated_codes: tuple[int, ...],
) -> None:
    at_sill = {**initial_volumes, _GB_MUNHOZ: 3898.0 * (1 - 1e-12)}

    rows = _rows(mini_effective, at_sill, operated_codes)

    assert _GB_MUNHOZ not in {row[0] for row in rows}


def test_a_sill_that_changes_between_stages_is_one_row_per_volume(
    mini_effective: EffectiveCadastro,
    initial_volumes: dict[int, float],
    operated_codes: tuple[int, ...],
) -> None:
    effective = _with_sill(
        mini_effective,
        _GB_MUNHOZ,
        "volume_vertedouro",
        (3898.0, 3898.0, 4000.0, 4000.0),
    )

    rows = _rows(effective, initial_volumes, operated_codes)

    assert [row for row in rows if row[0] == _GB_MUNHOZ] == [
        [_GB_MUNHOZ, "G.B. MUNHOZ", "spillway", 3898.0, 2784.47, "0-1"],
        [_GB_MUNHOZ, "G.B. MUNHOZ", "spillway", 4000.0, 2784.47, "2-3"],
    ]


def test_a_diversion_sill_above_the_initial_storage_is_a_diversion_row(
    mini_effective: EffectiveCadastro,
    initial_volumes: dict[int, float],
    operated_codes: tuple[int, ...],
) -> None:
    effective = _with_sill(
        mini_effective,
        _TRES_IRMAOS,
        "volume_desvio",
        (9923.0, 9923.0, 13000.0, 13000.0),
    )

    rows = _rows(effective, initial_volumes, operated_codes)

    assert [row for row in rows if row[0] == _TRES_IRMAOS] == [
        [_TRES_IRMAOS, "TRES IRMAOS", "diversion", 13000.0, 12848.79, "2-3"]
    ]


def test_rt_desvio_removes_the_diversion_row(
    mini_effective: EffectiveCadastro,
    initial_volumes: dict[int, float],
    operated_codes: tuple[int, ...],
) -> None:
    effective = _with_sill(
        mini_effective,
        _TRES_IRMAOS,
        "volume_desvio",
        (9923.0, 9923.0, 13000.0, 13000.0),
    )

    rows = _rows(effective, initial_volumes, operated_codes, frozenset({"DESVIO"}))

    assert rows == _MINI_DECK_ROWS


def test_a_diversion_sill_without_a_diversion_channel_is_not_listed(
    mini_effective: EffectiveCadastro,
    initial_volumes: dict[int, float],
    operated_codes: tuple[int, ...],
) -> None:
    assert mini_effective.diversion(_PARAIBUNA, 0) is None
    effective = _with_sill(
        mini_effective, _PARAIBUNA, "volume_desvio", (4000.0, 4000.0, 4000.0, 4000.0)
    )

    rows = _rows(effective, initial_volumes, operated_codes)

    assert rows == _MINI_DECK_ROWS


def test_discovering_the_mini_deck_emits_the_sill_finding(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck = shutil.copytree(decomp_mini_deck, tmp_path / "deck")

    with dx.collect() as collected:
        _discover(deck, boundary_fcf=False)

    (finding,) = (diagnostic for diagnostic in collected if diagnostic.code == _CODE)
    assert finding.table is not None
    assert [row[0] for row in finding.table.rows] == [74, 120, 121, 276]
    assert_no_repo_internal_leaks(collected)
