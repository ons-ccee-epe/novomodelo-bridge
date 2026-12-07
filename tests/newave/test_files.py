"""Tests for ``NewaveFiles`` discovery: required-file failures as typed errors,
and LIBS files taken only from the records ``indices.csv`` declares.

The discovery chain (``caso.dat`` → ``Arquivos`` → required files) now raises
:class:`~novomodelo_bridge.core.errors.SourceFileError` (a :class:`FileNotFoundError`
subclass) carrying ``path``/``field`` location detail, instead of a bare
``FileNotFoundError``. These tests pin the type, the instance-check that keeps
``except FileNotFoundError`` handlers working, and the location attributes.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
from inewave.libs.restricoes import Restricoes

from novomodelo_bridge.core.errors import SourceFileError
from novomodelo_bridge.core.libs_index import (
    HIDRELETRICA_CURVAJUSANTE,
    HIDRELETRICA_FPHA_REDUCAO_CORTES,
    RESTRICAO_VAZAO,
    RESTRICAO_VAZAO_LIMITES_LPP,
)
from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.files import (
    NewaveFiles,
    _resolve_required,
    unindexed_libs_diagnostic,
)
from tests.conftest import make_nw_files


def test_missing_caso_raises_source_file_error(tmp_path: Path) -> None:
    with pytest.raises(SourceFileError) as exc_info:
        NewaveFiles.from_directory(tmp_path)
    assert isinstance(exc_info.value, FileNotFoundError)


def test_source_file_error_carries_path_and_field(tmp_path: Path) -> None:
    with pytest.raises(SourceFileError) as exc_info:
        NewaveFiles.from_directory(tmp_path)
    exc = exc_info.value
    assert exc.path == str(tmp_path)
    assert exc.field == "caso.dat"


def test_resolve_required_missing_carries_path_and_field(tmp_path: Path) -> None:
    with pytest.raises(SourceFileError) as exc_info:
        _resolve_required(tmp_path, "hidr.dat")
    exc = exc_info.value
    assert isinstance(exc, FileNotFoundError)
    assert exc.path == str(tmp_path)
    assert exc.field == "hidr.dat"


def test_missing_caso_message_is_preserved(tmp_path: Path) -> None:
    with pytest.raises(
        SourceFileError, match=f"caso.dat not found in {re.escape(str(tmp_path))}"
    ):
        NewaveFiles.from_directory(tmp_path)


def test_fixed_column_files_leave_out_binary_delimited_and_absent_inputs(
    tmp_path: Path,
) -> None:
    files = make_nw_files(
        tmp_path,
        cvar=tmp_path / "cvar.dat",
        libs_index=tmp_path / "indices.csv",
        polinjus=tmp_path / "polinjus.csv",
        tratamento_fpha=tmp_path / "tratamento-fpha.csv",
        restricao_eletrica=tmp_path / "restricao-eletrica.csv",
        restricao_vazao=tmp_path / "restricao-vazao.csv",
        restricao_vazao_limites_lpp=tmp_path / "restricao-vazao-limites-lpp.csv",
    )

    names = {path.name for path in files.fixed_column_files}

    assert names == {
        "dger.dat",
        "confhd.dat",
        "conft.dat",
        "sistema.dat",
        "clast.dat",
        "term.dat",
        "ree.dat",
        "patamar.dat",
        "cvar.dat",
    }


# ---------------------------------------------------------------------------
# LIBS files: declared by indices.csv, never found by name
# ---------------------------------------------------------------------------

_MINI_DECK = Path(__file__).parents[1] / "decks" / "newave_mini"


def _mini_deck(tmp_path: Path, index: str | None, *files: str) -> Path:
    """A copy of the committed mini deck whose ``indices.csv`` is *index*
    (absent when ``None``), plus empty *files*."""
    deck = tmp_path / "deck"
    shutil.copytree(_MINI_DECK, deck, ignore=shutil.ignore_patterns("indices.csv"))
    if index is not None:
        (deck / "indices.csv").write_text(index, encoding="utf-8")
    for name in files:
        (deck / name).write_text("", encoding="utf-8")
    return deck


def test_libs_files_come_from_the_records_indices_csv_lists(tmp_path: Path) -> None:
    deck = _mini_deck(
        tmp_path,
        "HIDRELETRICA-CADASTRO-RESERVATORIO-CURVAJUSANTE ; ; polinjus.csv\n"
        "RESTRICAO-ELETRICA-ESPECIAL; ; restricao-eletrica.csv\n",
        "restricao-eletrica.csv",
    )

    files = NewaveFiles.from_directory(deck)

    assert files.libs_index == deck / "indices.csv"
    assert files.polinjus == deck / "polinjus.csv"
    assert files.restricao_eletrica == deck / "restricao-eletrica.csv"
    assert files.tratamento_fpha is None
    assert unindexed_libs_diagnostic(files) is None


def test_commented_out_treatment_record_leaves_its_file_unread_and_reported(
    tmp_path: Path,
) -> None:
    deck = _mini_deck(
        tmp_path,
        "HIDRELETRICA-CADASTRO-RESERVATORIO-CURVAJUSANTE ; ; polinjus.csv\n"
        "&HIDRELETRICA-FPHA-METODO-REDUCAO-CORTES; ; tratamento-fpha.csv\n",
        "tratamento-fpha.csv",
    )

    files = NewaveFiles.from_directory(deck)

    assert files.tratamento_fpha is None
    diagnostic = unindexed_libs_diagnostic(files)
    assert diagnostic is not None and diagnostic.table is not None
    assert diagnostic.table.rows == [
        ["tratamento-fpha.csv", HIDRELETRICA_FPHA_REDUCAO_CORTES]
    ]


def test_without_indices_csv_the_deck_has_no_libs_files(tmp_path: Path) -> None:
    files = NewaveFiles.from_directory(_mini_deck(tmp_path, None))

    assert files.libs_index is None
    assert files.polinjus is None
    diagnostic = unindexed_libs_diagnostic(files)
    assert diagnostic is not None and diagnostic.table is not None
    assert diagnostic.table.rows == [["polinjus.csv", HIDRELETRICA_CURVAJUSANTE]]


def test_micropenalidades_is_located_by_its_fixed_name_in_any_case(
    tmp_path: Path,
) -> None:
    deck = _mini_deck(tmp_path, None, "MICROPENALIDADES.DAT")

    files = NewaveFiles.from_directory(deck)

    assert files.micropenalidades == deck / "MICROPENALIDADES.DAT"
    assert deck / "MICROPENALIDADES.DAT" in files.fixed_column_files


def test_micropenalidades_is_none_when_the_deck_lacks_the_file(tmp_path: Path) -> None:
    files = NewaveFiles.from_directory(_mini_deck(tmp_path, None))

    assert files.micropenalidades is None
    assert all(
        p.name.lower() != "micropenalidades.dat" for p in files.fixed_column_files
    )


def test_a_listed_libs_file_missing_from_the_deck_is_an_error(tmp_path: Path) -> None:
    deck = _mini_deck(
        tmp_path, "RESTRICAO-ELETRICA-ESPECIAL; ; restricao-eletrica.csv\n"
    )

    with pytest.raises(SourceFileError) as err:
        NewaveFiles.from_directory(deck)
    assert err.value.field == "RESTRICAO-ELETRICA-ESPECIAL"


# ---------------------------------------------------------------------------
# Hydraulic flow constraints (RHQ): restricao-vazao.csv
# ---------------------------------------------------------------------------

_MINI_INDEX = (_MINI_DECK / "indices.csv").read_text(encoding="utf-8").rstrip("\n")

_RESTRICAO_VAZAO = (
    "&RHQ; cod_rest; formula\n"
    "RHQ ;        1;   qdef(103) + qdef(95)\n"
    "&RHQ-HORIZ-PER; cod_rest; PerIni; PerFin\n"
    "RHQ-HORIZ-PER ;        1;2026/01;2031/12\n"
    "&RHQ-LIM-FORM-PER-PAT; cod_rest;  PerIni;  PerFin;   Pat;    LimInf;  LimSup\n"
    "RHQ-LIM-FORM-PER-PAT ;        1; 2026/01; 2031/12;     1;    125.00;   1.1e30\n"
)


def test_restricao_vazao_is_located_by_the_index_and_read_through_inewave(
    tmp_path: Path,
) -> None:
    deck = _mini_deck(
        tmp_path, f"{_MINI_INDEX}\n{RESTRICAO_VAZAO} ; ; restricao-vazao.csv\n"
    )
    (deck / "restricao-vazao.csv").write_text(_RESTRICAO_VAZAO, encoding="utf-8")

    files = NewaveFiles.from_directory(deck)
    case = NewaveCase(files)

    assert files.restricao_vazao == deck / "restricao-vazao.csv"
    assert case.restricao_vazao is not None
    rhq = case.restricao_vazao.rhq(df=True)
    assert rhq["codigo_restricao"].tolist() == [1]
    assert [formula.strip() for formula in rhq["formula"]] == ["qdef(103) + qdef(95)"]
    assert unindexed_libs_diagnostic(files) is None


def test_restricao_vazao_files_are_none_when_the_index_lists_neither(
    tmp_path: Path,
) -> None:
    deck = _mini_deck(tmp_path, _MINI_INDEX + "\n")

    files = NewaveFiles.from_directory(deck)
    case = NewaveCase(files)

    assert files.restricao_vazao is None
    assert case.restricao_vazao is None
    assert files.restricao_vazao_limites_lpp is None
    assert case.restricao_vazao_limites_lpp is None


def test_restricao_vazao_limites_lpp_is_located_by_its_own_key(tmp_path: Path) -> None:
    deck = _mini_deck(
        tmp_path,
        f"{_MINI_INDEX}\n{RESTRICAO_VAZAO_LIMITES_LPP} ; ; restricao-vazao-limites-lpp.csv\n",
    )
    (deck / "restricao-vazao-limites-lpp.csv").write_text(
        "&RHQ-LS-LPP-VOLI; cod_rest; indice_reta; coef_angular; coef_linear\n"
        "RHQ-LS-LPP-VOLI ; 1; 1; 0.5; 10.0\n",
        encoding="utf-8",
    )

    files = NewaveFiles.from_directory(deck)
    case = NewaveCase(files)

    assert files.restricao_vazao is None
    assert files.restricao_vazao_limites_lpp == deck / "restricao-vazao-limites-lpp.csv"
    assert isinstance(case.restricao_vazao_limites_lpp, Restricoes)
    assert case.restricao_vazao_limites_lpp.rhq_ls_lpp_voli(df=True)[
        "codigo_restricao"
    ].tolist() == [1]


def test_a_restricao_vazao_file_the_index_does_not_list_is_reported(
    tmp_path: Path,
) -> None:
    deck = _mini_deck(tmp_path, _MINI_INDEX + "\n", "restricao-vazao.csv")

    files = NewaveFiles.from_directory(deck)

    assert files.restricao_vazao is None
    diagnostic = unindexed_libs_diagnostic(files)
    assert diagnostic is not None and diagnostic.table is not None
    assert diagnostic.table.rows == [["restricao-vazao.csv", RESTRICAO_VAZAO]]


def test_a_listed_restricao_vazao_missing_from_the_deck_is_an_error(
    tmp_path: Path,
) -> None:
    deck = _mini_deck(
        tmp_path, f"{_MINI_INDEX}\n{RESTRICAO_VAZAO} ; ; restricao-vazao.csv\n"
    )

    with pytest.raises(SourceFileError) as err:
        NewaveFiles.from_directory(deck)
    assert err.value.field == RESTRICAO_VAZAO


# ---------------------------------------------------------------------------
# Pumping station LIBS file discovery
# ---------------------------------------------------------------------------


def test_pumping_files_resolved_from_indices(tmp_path: Path) -> None:
    """indices.csv listing pumping keys resolves both fields."""
    from novomodelo_bridge.core.libs_index import (
        ESTACAO_BOMBEAMENTO,
        ESTACAO_BOMBEAMENTO_SUBMERCADO,
    )

    deck = _mini_deck(
        tmp_path,
        f"{ESTACAO_BOMBEAMENTO} ; ; estacao-bombeamento.csv\n"
        f"{ESTACAO_BOMBEAMENTO_SUBMERCADO} ; ; estacao-bombeamento-submercado.csv\n",
        "estacao-bombeamento.csv",
        "estacao-bombeamento-submercado.csv",
    )

    files = NewaveFiles.from_directory(deck)

    assert files.estacao_bombeamento == deck / "estacao-bombeamento.csv"
    assert (
        files.estacao_bombeamento_submercado
        == deck / "estacao-bombeamento-submercado.csv"
    )


def test_pumping_files_none_when_not_in_index(tmp_path: Path) -> None:
    """Pumping files not in indices.csv are None, not discovered by name."""
    deck = _mini_deck(
        tmp_path,
        "",  # Empty indices.csv — no records listed
        "estacao-bombeamento.csv",  # File present but not indexed
    )

    files = NewaveFiles.from_directory(deck)

    assert files.estacao_bombeamento is None
    assert files.estacao_bombeamento_submercado is None


def test_pumping_files_unindexed_note(tmp_path: Path) -> None:
    """Unlisted pumping file produces the libs-unindexed-file note."""
    deck = _mini_deck(
        tmp_path,
        "",  # Empty indices.csv
        "estacao-bombeamento.csv",  # Present but not listed
    )

    files = NewaveFiles.from_directory(deck)
    diagnostic = unindexed_libs_diagnostic(files)

    assert diagnostic is not None
    assert diagnostic.table is not None
    # Should report the pumping file as unindexed
    file_names = [row[0] for row in diagnostic.table.rows]
    assert "estacao-bombeamento.csv" in file_names
