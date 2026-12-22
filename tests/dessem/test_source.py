"""Tests for dessem/exporters/fcf/source.py, on the committed DECOMP mini-deck."""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from novomodelo_bridge.core.case_identity import EntityNames, pair_by_name
from novomodelo_bridge.core.errors import (
    CorteshMissingError,
    FieldParseError,
    SourceFileError,
)
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.dessem.exporters.fcf.core.inputs_reader import read_case_inputs
from novomodelo_bridge.dessem.exporters.fcf.core.mapper import SourceGnlThermal
from novomodelo_bridge.dessem.exporters.fcf.core.travel_time import travel_time_plants
from novomodelo_bridge.dessem.exporters.fcf.source import read_source_deck
from tests.decomp.test_anticipated import _GlReg, _StubDadgnl, _tg_row
from tests.dessem.conftest import declaring_gnl_plants


def test_revision_comes_from_caso_dat(decomp_mini_deck: Path) -> None:
    deck = read_source_deck(decomp_mini_deck)

    assert (
        deck.revision
        == (decomp_mini_deck / "caso.dat").read_text(encoding="utf-8").split()[0]
    )


def test_hydros_are_keyed_by_plant_code_in_ascending_code_order(
    decomp_mini_deck: Path,
) -> None:
    deck = read_source_deck(decomp_mini_deck)

    assert all(hydro_id == plant.code for hydro_id, plant in deck.hydros.items())
    assert list(deck.hydros) == sorted(deck.hydros)


def test_deck_matches_the_case_convert_writes_from_it(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    from novomodelo_bridge.decomp.pipeline import convert_decomp_case

    case_dir = tmp_path / "case"
    convert_decomp_case(decomp_mini_deck, case_dir, force=True)

    inputs = read_case_inputs(case_dir)
    deck = read_source_deck(decomp_mini_deck)

    ids = pair_by_name(
        deck.names,
        EntityNames(
            hydros={hydro.id: hydro.name for hydro in inputs.hydros},
            buses={bus.id: bus.name for bus in inputs.buses},
        ),
    )

    assert all(deck_id == case_id for deck_id, case_id in ids.hydros.items())
    assert all(deck_id == case_id for deck_id, case_id in ids.buses.items())
    assert ids.buses.keys() == {bus.id for bus in inputs.buses}


def test_travel_time_plants_of_the_converted_case_follow_the_vi_records(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    from novomodelo_bridge.decomp.pipeline import convert_decomp_case

    case_dir = tmp_path / "case"
    convert_decomp_case(decomp_mini_deck, case_dir, force=True)
    inputs = read_case_inputs(case_dir)
    deck = read_source_deck(decomp_mini_deck)

    plants = travel_time_plants(
        inputs.hydros, deck.hydros, deck.travel_time_codes, inputs.stages
    )

    assert deck.travel_time_codes == (156, 162)
    assert [(plant.code, plant.hours) for plant in plants] == [(156, 360), (162, 360)]


def test_travel_time_codes_keep_the_deck_order_over_ascending_code(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck_dir = tmp_path / "deck"
    shutil.copytree(decomp_mini_deck, deck_dir)
    dadger = next(deck_dir.glob("dadger.*"))
    lines = dadger.read_text(encoding="latin-1").splitlines(keepends=True)
    first, second = (
        index for index, line in enumerate(lines) if line.startswith("VI ")
    )
    lines[first], lines[second] = lines[second], lines[first]
    dadger.write_text("".join(lines), encoding="latin-1")

    assert read_source_deck(deck_dir).travel_time_codes == (162, 156)


def test_dormant_codes_are_the_decks_nw_plants(decomp_mini_deck: Path) -> None:
    assert read_source_deck(decomp_mini_deck).dormant_codes == (260,)


def test_deck_without_uh_records_has_no_dormant_codes(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck_dir = tmp_path / "deck"
    shutil.copytree(decomp_mini_deck, deck_dir)
    dadger = next(deck_dir.glob("dadger.*"))
    lines = dadger.read_text(encoding="latin-1").splitlines(keepends=True)
    dadger.write_text(
        "".join(line for line in lines if not line.startswith("UH ")),
        encoding="latin-1",
    )

    assert read_source_deck(deck_dir).dormant_codes == ()


def test_reservoir_minimum_volumes_follow_the_dated_ac_volmin_records(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck_dir = tmp_path / "deck"
    shutil.copytree(decomp_mini_deck, deck_dir)
    dadger = next(deck_dir.glob("dadger.*"))
    lines = dadger.read_text(encoding="latin-1").splitlines(keepends=True)
    third_week = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("AC  288  VOLMIN") and "MAR  3 2026" in line
    )
    lines.insert(
        third_week + 1,
        lines[third_week].replace("AC  288", "AC    1").replace("2236.88", " 100.00"),
    )
    dadger.write_text("".join(lines), encoding="latin-1")

    deck = read_source_deck(deck_dir)

    assert deck.hydros[1].code == 1
    assert deck.reservoir_min_storage_hm3[1] == (120.0, 120.0, 100.0, 100.0)


def test_only_reservoirs_carry_minimum_volumes_of_every_stage(
    decomp_mini_deck: Path,
) -> None:
    deck = read_source_deck(decomp_mini_deck)
    regulation = DecompCase.from_directory(decomp_mini_deck).hidr["tipo_regulacao"]

    reservoir_ids = {
        hydro_id
        for hydro_id, plant in deck.hydros.items()
        if str(regulation[plant.code]).strip() in ("M", "S")
    }
    assert reservoir_ids
    assert reservoir_ids < deck.hydros.keys()
    assert deck.reservoir_min_storage_hm3.keys() == reservoir_ids
    assert {len(stages) for stages in deck.reservoir_min_storage_hm3.values()} == {4}


def test_the_smallest_stage_minimum_is_the_one_convert_writes_to_hydros_json(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    from novomodelo_bridge.decomp.pipeline import convert_decomp_case

    case_dir = tmp_path / "case"
    convert_decomp_case(decomp_mini_deck, case_dir, force=True)
    deck = read_source_deck(decomp_mini_deck)

    written = {
        hydro.id: hydro.min_storage_hm3 for hydro in read_case_inputs(case_dir).hydros
    }

    assert deck.reservoir_min_storage_hm3
    for hydro_id, stages in deck.reservoir_min_storage_hm3.items():
        assert min(stages) == pytest.approx(written[hydro_id], rel=1e-12)


def test_deck_without_gnl_dispatch_has_no_gnl_plants(decomp_mini_deck: Path) -> None:
    assert read_source_deck(decomp_mini_deck).gnl_thermals == ()


#: The August 2026 patamar shares of the June 2026 deck's cortesh.dat.
_CORTESH_FRACTIONS = {(2026, 8): (0.0847, 0.3763, 0.539)}

_PATAMAR_FRACTIONS_AT = "novomodelo_bridge.decomp.fcf.cortes.patamar_fractions_at"


def _deck_with_cortesh(decomp_mini_deck: Path, tmp_path: Path, content: bytes) -> Path:
    deck_dir = tmp_path / "deck"
    shutil.copytree(decomp_mini_deck, deck_dir)
    (deck_dir / "cortesh.dat").write_bytes(content)
    return deck_dir


def test_gnl_plants_carry_their_nl_lag_in_code_order(decomp_mini_deck: Path) -> None:
    with (
        declaring_gnl_plants(),
        patch(_PATAMAR_FRACTIONS_AT, return_value=_CORTESH_FRACTIONS),
    ):
        deck = read_source_deck(decomp_mini_deck)

    assert deck.gnl_thermals == (
        SourceGnlThermal(code=86, name="SANTA CRUZ", lag_months=2),
        SourceGnlThermal(code=224, name="PSERGIPE I", lag_months=None),
    )


def test_a_gnl_deck_carries_the_patamar_shares_of_the_cortesh_its_fc_record_names(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck_dir = _deck_with_cortesh(decomp_mini_deck, tmp_path, b"")

    with (
        declaring_gnl_plants(),
        patch(_PATAMAR_FRACTIONS_AT, return_value=_CORTESH_FRACTIONS) as read,
    ):
        deck = read_source_deck(deck_dir)

    assert deck.patamar_fractions == _CORTESH_FRACTIONS
    read.assert_called_once_with((deck_dir / "cortesh.dat").resolve())


def test_a_gnl_deck_without_cortesh_is_refused(decomp_mini_deck: Path) -> None:
    with (
        declaring_gnl_plants(),
        pytest.raises(
            CorteshMissingError, match="has GNL plants but no cortesh.dat"
        ) as refused,
    ):
        read_source_deck(decomp_mini_deck)

    assert refused.value.field == "FC NEWV21"
    assert isinstance(refused.value, SourceFileError)
    assert "Put cortesh.dat" not in str(refused.value)


def test_an_unreadable_cortesh_of_a_gnl_deck_is_a_field_parse_error(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck_dir = _deck_with_cortesh(decomp_mini_deck, tmp_path, b"not a cut header")

    with (
        declaring_gnl_plants(),
        pytest.raises(FieldParseError, match="cortesh.dat cannot be read"),
    ):
        read_source_deck(deck_dir)


def test_a_deck_without_gnl_plants_never_reads_its_cortesh(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck_dir = _deck_with_cortesh(decomp_mini_deck, tmp_path, b"not a cut header")

    deck = read_source_deck(deck_dir)

    assert deck.gnl_thermals == ()
    assert deck.patamar_fractions == {}


def test_gl_record_on_an_undeclared_plant_is_a_field_parse_error(
    decomp_mini_deck: Path,
) -> None:
    dadgnl = _StubDadgnl(
        [_GlReg(999, 1, "14032026", [168.0], [100.0])],
        [_tg_row(86, "SANTA CRUZ")],
        [],
    )
    with (
        patch.object(DecompCase, "dadgnl", new=dadgnl),
        pytest.raises(FieldParseError, match="GL record for plant 999"),
    ):
        read_source_deck(decomp_mini_deck)


def test_directory_without_caso_dat_raises(tmp_path: Path) -> None:
    with pytest.raises(SourceFileError, match="caso.dat"):
        read_source_deck(tmp_path)
