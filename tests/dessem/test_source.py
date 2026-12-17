"""Tests for dessem/exporters/fcf/source.py, on the committed DECOMP mini-deck."""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from novomodelo_bridge.core.errors import FieldParseError, SourceFileError
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.case_identity import match_case_hydros
from novomodelo_bridge.decomp.converters.anticipated import (
    GnlCommitmentModel,
    GnlThermal,
)
from novomodelo_bridge.dessem.exporters.fcf.core.inputs_reader import read_case_inputs
from novomodelo_bridge.dessem.exporters.fcf.core.mapper import SourceGnlThermal
from novomodelo_bridge.dessem.exporters.fcf.core.travel_time import travel_time_plants
from novomodelo_bridge.dessem.exporters.fcf.source import SourceDeck, read_source_deck
from tests.decomp.test_anticipated import _GlReg, _StubDadgnl, _tg_row


def test_revision_comes_from_caso_dat(decomp_mini_deck: Path) -> None:
    deck = read_source_deck(decomp_mini_deck)

    assert (
        deck.revision
        == (decomp_mini_deck / "caso.dat").read_text(encoding="utf-8").split()[0]
    )


def test_bus_codes_follow_the_sb_records(decomp_mini_deck: Path) -> None:
    assert read_source_deck(decomp_mini_deck).bus_codes == (1, 2, 3, 4, 11)


def test_bus_names_are_stripped(decomp_mini_deck: Path) -> None:
    assert read_source_deck(decomp_mini_deck).bus_names == ("SE", "S", "NE", "N", "FC")


def test_bus_fields_default_to_empty(tmp_path: Path) -> None:
    deck = SourceDeck(directory=tmp_path, revision="rv0", hydros={}, gnl_thermals=())

    assert deck.bus_codes == ()
    assert deck.bus_names == ()


def test_hydros_are_keyed_by_dense_id_in_ascending_code_order(
    decomp_mini_deck: Path,
) -> None:
    deck = read_source_deck(decomp_mini_deck)

    assert list(deck.hydros) == list(range(len(deck.hydros)))
    codes = [plant.code for plant in deck.hydros.values()]
    assert codes == sorted(codes)


def test_deck_matches_the_case_convert_writes_from_it(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    from novomodelo_bridge.decomp.pipeline import convert_decomp_case

    case_dir = tmp_path / "case"
    convert_decomp_case(decomp_mini_deck, case_dir, force=True)

    match_case_hydros(
        {hydro.id: hydro.name for hydro in read_case_inputs(case_dir).hydros},
        read_source_deck(decomp_mini_deck).hydros,
    )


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

    assert deck.hydros[0].code == 1
    assert deck.reservoir_min_storage_hm3[0] == (120.0, 120.0, 100.0, 100.0)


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


def test_gnl_plants_carry_their_nl_lag_in_code_order(decomp_mini_deck: Path) -> None:
    model = GnlCommitmentModel(
        thermals=(
            GnlThermal(code=86, name="SANTA CRUZ", submarket_code=1),
            GnlThermal(code=224, name="PSERGIPE I", submarket_code=3),
        ),
        commitments={},
        weeks_per_month={},
        nl_lag_months={86: 2},
        tg=pd.DataFrame(),
    )
    with (
        patch.object(DecompCase, "dadgnl", new=object()),
        patch(
            "novomodelo_bridge.decomp.converters.anticipated.read_gnl_model",
            return_value=model,
        ),
    ):
        deck = read_source_deck(decomp_mini_deck)

    assert deck.gnl_thermals == (
        SourceGnlThermal(code=86, name="SANTA CRUZ", lag_months=2),
        SourceGnlThermal(code=224, name="PSERGIPE I", lag_months=None),
    )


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
