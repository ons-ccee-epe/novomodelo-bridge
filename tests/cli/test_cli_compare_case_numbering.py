"""``compare newave`` and ``compare decomp`` read a case converted before ids
took the deck's codes as they read one converted after.

Each test builds the same solved case twice from the mini deck's names: once
numbered by deck code, once by position in ascending code order (the
transhipment bus last), with every simulated value tied to the entity's
position, not its id. The command runs on both, with nothing of the
comparison patched but the source model's result tables, and the reports
must agree entity by entity.
"""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, Any, NamedTuple

import polars as pl
import pytest
from typer.testing import CliRunner

from novomodelo_bridge.cli import app
from novomodelo_bridge.comparators.newave.alignment import (
    deck_entity_names as newave_deck_names,
)
from novomodelo_bridge.core.case_identity import EntityNames
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.case_identity import (
    deck_entity_names as decomp_deck_names,
)
from novomodelo_bridge.newave.case import NewaveCase
from tests.conftest import NEWAVE_MINI_DECK, finished_run_copy
from tests.novomodelo_output_builders import SolvedCaseSpec, build_solved_case

if TYPE_CHECKING:
    from pathlib import Path

_DECOMP_MINI_DECK = NEWAVE_MINI_DECK.parent / "decomp_mini"

#: The families whose ids differ between the two numberings; a line keeps its
#: position in both.
_FAMILIES = ("hydro", "thermal", "bus")


class _Run(NamedTuple):
    code: int
    envelope: dict[str, Any]
    comparison: pl.DataFrame
    summary: pl.DataFrame


class _Numbering(NamedTuple):
    """The deck code of each position, family by family."""

    hydro: tuple[int, ...]
    thermal: tuple[int, ...]
    bus: tuple[int, ...]


def _spec(
    names: EntityNames,
    numbering: _Numbering,
    lines: tuple[tuple[str, str, str], ...],
    *,
    by_code: bool,
    stages: int,
    start_month: str,
) -> SolvedCaseSpec:
    return SolvedCaseSpec(
        hydros=tuple(names.hydros[code] for code in numbering.hydro),
        thermals=tuple(names.thermals[code] for code in numbering.thermal),
        buses=tuple(names.buses[code] for code in numbering.bus),
        lines=lines,
        hydro_ids=numbering.hydro if by_code else None,
        thermal_ids=numbering.thermal if by_code else None,
        bus_ids=numbering.bus if by_code else None,
        stages=stages,
        scenarios=1,
        start_month=start_month,
    )


def _compare(command: str, deck: Path, output: Path) -> _Run:
    out_dir = output.parent / "artifacts"
    result = CliRunner().invoke(
        app,
        [
            "compare",
            command,
            str(deck),
            str(output),
            "--json",
            "--out-dir",
            str(out_dir),
        ],
    )
    return _Run(
        result.exit_code,
        json.loads(result.stdout),
        pl.read_parquet(out_dir / "comparison.parquet"),
        pl.read_parquet(out_dir / "summary.parquet"),
    )


def _with_deck_codes(comparison: pl.DataFrame, numbering: _Numbering) -> pl.DataFrame:
    """*comparison* of the case numbered by position, its ids turned into the
    deck codes the case numbered by code gives the same entities."""
    by_position = {
        family: dict(enumerate(getattr(numbering, family))) for family in _FAMILIES
    }
    return comparison.with_columns(
        pl.struct("entity_type", "entity_id")
        .map_elements(
            lambda row: by_position.get(row["entity_type"], {}).get(
                row["entity_id"], row["entity_id"]
            ),
            return_dtype=comparison.schema["entity_id"],
        )
        .alias("entity_id")
    )


def _paired_rows(comparison: pl.DataFrame) -> set[tuple[str, str]]:
    """The entities the report holds a source-model value for, which both
    tracks' reports label ``newave``."""
    sources = comparison.filter(pl.col("source") == "newave")
    return set(sources.select("entity_type", "entity_name").unique().iter_rows())


def _assert_same_report(
    by_code: _Run, by_position: _Run, numbering: _Numbering
) -> None:
    assert (by_code.code, by_position.code) == (0, 0)
    assert [(d["code"], d["summary"]) for d in by_position.envelope["diagnostics"]] == [
        (d["code"], d["summary"]) for d in by_code.envelope["diagnostics"]
    ]
    assert by_position.summary.equals(by_code.summary)
    assert not by_code.summary.is_empty()
    assert by_position.comparison.height == by_code.comparison.height
    assert _sorted(_with_deck_codes(by_position.comparison, numbering)).equals(
        _sorted(by_code.comparison)
    )


def _sorted(comparison: pl.DataFrame) -> pl.DataFrame:
    """*comparison* in one row order whatever the ids: a report lists its
    entities by id, and the transhipment bus sorts apart in the two numberings."""
    return comparison.sort(comparison.columns, nulls_last=True)


# --- compare newave -----------------------------------------------------------

_NEWAVE_LINES = ((1, 2), (1, 3), (1, 4), (1, 11), (3, 11), (4, 11))


def _write_newave_results(deck: Path) -> None:
    """MEDIAS tables for a few plants and subsystems of the mini deck, and the
    SUDESTE to SUL interchange, from the study's first month (August)."""
    header = "{0},VAR,       8,       9,      10\n"
    (deck / "MEDIAS-USIH.CSV").write_text(
        header.format("USIH_ext")
        + "".join(
            f"{code:8d},{var},{base:8.1f},{base + 1:8.1f},{base + 2:8.1f}\n"
            for code, generation in ((6, 300.0), (66, 9000.0), (275, 6000.0))
            for var, base in (("GHIDUH", generation), ("VARMUH", generation / 10))
        ),
        encoding="utf-8",
    )
    (deck / "MEDIAS-USIT.CSV").write_text(
        header.format("USIT_ext")
        + "".join(
            f"{code:8d},GTERMTOT,{mw:8.1f},{mw:8.1f},{mw:8.1f}\n"
            for code, mw in ((1, 600.0), (86, 200.0))
        ),
        encoding="utf-8",
    )
    (deck / "MEDIAS-MERC.CSV").write_text(
        header.format("SBM_ext")
        + "".join(
            f"{code:8d},CMO,{cmo:8.1f},{cmo + 1:8.1f},{cmo + 2:8.1f}\n"
            for code, cmo in ((1, 150.0), (2, 140.0), (3, 130.0), (4, 120.0))
        ),
        encoding="utf-8",
    )
    interchange = (
        NEWAVE_MINI_DECK.parent.parent / "fixtures" / "newave_results" / "int001002.out"
    )
    (deck / "int001002.out").write_text(
        interchange.read_text(encoding="utf-8").replace("ANO: 2021", "ANO: 2026"),
        encoding="utf-8",
    )


class _Comparison(NamedTuple):
    by_code: _Run
    by_position: _Run
    numbering: _Numbering


@pytest.fixture(scope="module")
def newave_runs(tmp_path_factory: pytest.TempPathFactory) -> _Comparison:
    root = tmp_path_factory.mktemp("newave_numbering")
    deck = root / "deck"
    shutil.copytree(NEWAVE_MINI_DECK, deck)
    _write_newave_results(deck)
    case = NewaveCase.from_directory(NEWAVE_MINI_DECK)
    names = newave_deck_names(case, case.id_map)
    numbering = _Numbering(
        hydro=tuple(sorted(names.hydros)),
        thermal=tuple(sorted(names.thermals)),
        bus=tuple(sorted(names.buses)),
    )
    lines = tuple(
        (f"{a}_{b}", names.buses[a], names.buses[b]) for a, b in _NEWAVE_LINES
    )
    runs = {}
    for label, by_code in (("by_code", True), ("by_position", False)):
        output = build_solved_case(
            root / label,
            _spec(
                names,
                numbering,
                lines,
                by_code=by_code,
                stages=NewaveCase.from_directory(deck).horizon.total_stages,
                start_month="2026-08",
            ),
        )
        runs[label] = _compare("newave", deck, output)
    return _Comparison(runs["by_code"], runs["by_position"], numbering)


def test_compare_newave_reads_a_case_numbered_by_position_as_one_numbered_by_code(
    newave_runs: _Comparison,
) -> None:
    _assert_same_report(
        newave_runs.by_code, newave_runs.by_position, newave_runs.numbering
    )


def test_compare_newave_pairs_plants_subsystems_and_lines_by_name(
    newave_runs: _Comparison,
) -> None:
    assert _paired_rows(newave_runs.by_position.comparison) >= {
        ("hydro", "FURNAS"),
        ("hydro", "ITAIPU"),
        ("hydro", "TUCURUI"),
        ("thermal", "ANGRA 1"),
        ("thermal", "ST.CRUZ NOVA"),
        ("bus", "SUDESTE"),
        ("bus", "NORTE"),
        ("line", "1_2"),
    }


# --- compare decomp -----------------------------------------------------------

_DECOMP_LINES = (
    ("SE-NE", "SE", "NE"),
    ("SE-IV", "SE", "IV"),
    ("SE-FC", "SE", "FC"),
    ("NE-FC", "NE", "FC"),
    ("N-SE", "N", "SE"),
    ("N-FC", "N", "FC"),
    ("IV-S", "IV", "S"),
)
_DECOMP_STAGES = 4


def _stage_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """One stage-aggregate row (``patamar`` null) per row and stage."""
    return pl.DataFrame(
        [
            {"estagio": stage, "no": 1, "cenario": 1, "patamar": None, **row}
            for stage in range(1, _DECOMP_STAGES + 1)
            for row in rows
        ]
    )


def _decomp_results() -> dict[str, pl.DataFrame]:
    hydro = {
        "vazao_defluente_m3s": 0.0,
        "vazao_desviada_m3s": 0.0,
        "vazao_vertida_m3s": 10.0,
    }
    return {
        "read_dec_oper_usih": _stage_frame(
            [
                {
                    **hydro,
                    "codigo_usina": code,
                    "geracao_MW": mw,
                    "vazao_turbinada_m3s": mw * 2,
                    "volume_util_final_hm3": mw * 3,
                }
                for code, mw in ((6, 500.0), (66, 9000.0), (275, 6000.0))
            ]
        ),
        "read_dec_oper_usit": _stage_frame(
            [
                {"codigo_usina": code, "geracao_MW": mw}
                for code, mw in ((1, 640.0), (13, 1350.0))
            ]
        ),
        "read_dec_oper_sist": _stage_frame(
            [
                {"codigo_submercado": code, "deficit_MW": 0.0, "cmo": cmo}
                for code, cmo in ((1, 150.0), (2, 140.0), (3, 130.0), (4, 120.0))
            ]
        ),
        "read_dec_oper_interc": _stage_frame(
            [
                {
                    "codigo_submercado_de": de,
                    "nome_submercado_de": de_name,
                    "codigo_submercado_para": para,
                    "nome_submercado_para": para_name,
                    "intercambio_origem_MW": mw,
                    "perdas_MW": 0.0,
                }
                for de, de_name, para, para_name, mw in (
                    (1, "SE", 3, "NE", 700.0),
                    (4, "N", 1, "SE", 900.0),
                    (1, "SE", None, "IV", 400.0),
                )
            ]
        ),
    }


@pytest.fixture(scope="module")
def decomp_runs(tmp_path_factory: pytest.TempPathFactory) -> _Comparison:
    root = tmp_path_factory.mktemp("decomp_numbering")
    deck = finished_run_copy(_DECOMP_MINI_DECK, root / "deck", "decomp")
    names = decomp_deck_names(DecompCase.from_directory(deck))
    numbering = _Numbering(
        hydro=tuple(sorted(names.hydros)),
        thermal=tuple(sorted(names.thermals)),
        bus=(*sorted(set(names.buses) - {6}), 6),
    )
    runs = {}
    with pytest.MonkeyPatch.context() as monkeypatch:
        for reader, frame in _decomp_results().items():
            monkeypatch.setattr(
                f"novomodelo_bridge.comparators.decomp.results.{reader}",
                lambda *_args, _frame=frame, **_kwargs: _frame,
            )
        for label, by_code in (("by_code", True), ("by_position", False)):
            output = build_solved_case(
                root / label,
                _spec(
                    names,
                    numbering,
                    _DECOMP_LINES,
                    by_code=by_code,
                    stages=_DECOMP_STAGES,
                    start_month="2026-08",
                ),
            )
            runs[label] = _compare("decomp", deck, output)
    return _Comparison(runs["by_code"], runs["by_position"], numbering)


def test_compare_decomp_reads_a_case_numbered_by_position_as_one_numbered_by_code(
    decomp_runs: _Comparison,
) -> None:
    _assert_same_report(
        decomp_runs.by_code, decomp_runs.by_position, decomp_runs.numbering
    )


def test_compare_decomp_pairs_plants_subsystems_and_lines_by_name(
    decomp_runs: _Comparison,
) -> None:
    assert _paired_rows(decomp_runs.by_position.comparison) >= {
        ("hydro", "FURNAS"),
        ("hydro", "ITAIPU"),
        ("hydro", "TUCURUI"),
        ("thermal", "ANGRA 1"),
        ("thermal", "ANGRA 2"),
        ("bus", "SE"),
        ("bus", "N"),
        ("line", "SE-NE"),
        ("line", "N-SE"),
        ("line", "SE-IV"),
    }
