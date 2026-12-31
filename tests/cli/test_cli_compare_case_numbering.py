"""``compare newave`` and ``compare decomp`` refuse a case converted before ids
took the deck's codes, and read one converted after.

Each module fixture builds the same solved case twice from the mini deck's
names: once numbered by deck code, once by position in ascending code order (the
transhipment bus last). The command runs on both, with nothing of the
comparison patched but the source model's result tables. Both commands also run
on a case whose entities differ from the deck's.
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
from novomodelo_bridge.comparators.newave.readers import read_newave_net_load
from novomodelo_bridge.core.case_identity import EntityNames
from novomodelo_bridge.core.units import MEAN_MONTH_HOURS
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.case_identity import (
    deck_entity_names as decomp_deck_names,
)
from novomodelo_bridge.newave.case import NewaveCase
from tests._asymmetric_case import (
    AsymmetricScenario,
    asymmetric_scenario,
    solved_case_spec,
)
from tests.comparators.conftest import _extract_tab_content
from tests.conftest import NEWAVE_MINI_DECK, finished_run_copy, plotly_payloads
from tests.novomodelo_output_builders import SolvedCaseSpec, build_solved_case

if TYPE_CHECKING:
    from pathlib import Path

_DECOMP_MINI_DECK = NEWAVE_MINI_DECK.parent / "decomp_mini"


class _Run(NamedTuple):
    code: int
    envelope: dict[str, Any]
    comparison: Path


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
        id_offset=0,
        stages=stages,
        scenarios=1,
        start_month=start_month,
    )


def _compare(command: str, deck: Path, output: Path, *options: str) -> _Run:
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
            *options,
        ],
    )
    return _Run(
        result.exit_code,
        json.loads(result.stdout),
        out_dir / "comparison.parquet",
    )


def _paired_rows(comparison: Path) -> set[tuple[str, str]]:
    """The entities the report holds a source-model value for, which both
    tracks' reports label ``newave``."""
    sources = pl.read_parquet(comparison).filter(pl.col("source") == "newave")
    return set(sources.select("entity_type", "entity_name").unique().iter_rows())


def _assert_refused(run: _Run) -> None:
    assert run.code == 2
    assert run.envelope["status"] == "error"
    codes = [d["code"] for d in run.envelope["diagnostics"]]
    assert "case-numbered-by-position" in codes
    assert not run.comparison.exists()


def _tab(run: _Run, tab: str) -> str:
    report = run.comparison.with_name("report.html")
    return _extract_tab_content(report.read_text(encoding="utf-8"), tab)


def _chart(html: str, title: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return next(
        (traces, layout)
        for traces, layout in plotly_payloads(html)
        if layout.get("title", {}).get("text") == title
    )


def _first_stage(html: str, title: str) -> dict[str, float]:
    """The first-stage value of each line of the chart *title*."""
    traces, _ = _chart(html, title)
    return {trace["name"]: trace["y"][0] for trace in traces if "fill" not in trace}


def _panel(html: str, title: str, panel: str) -> dict[str, list[float]]:
    """The values of each line of one panel of the faceted chart *title*."""
    traces, layout = _chart(html, title)
    axis = next(
        key.removeprefix("yaxis")
        for key, value in layout.items()
        if key.startswith("yaxis") and value["title"]["text"] == panel
    )
    return {
        trace["name"]: trace["y"]
        for trace in traces
        if trace["xaxis"] == f"x{axis}" and "fill" not in trace
    }


def _plant_data(html: str, prefix: str) -> dict[str, dict[str, Any]]:
    marker = f"var {prefix}Data = "
    data, _ = json.JSONDecoder().raw_decode(html[html.index(marker) + len(marker) :])
    return data


def _sources(comparison: Path, entity_type: str, name: str) -> list[str]:
    frame = pl.read_parquet(comparison).filter(
        (pl.col("entity_type") == entity_type) & (pl.col("entity_name") == name)
    )
    return sorted(frame["source"].unique())


def _solved_total(base: float, entities: int) -> float:
    """The first-stage sum over a solved case's entities, whose value at position
    ``p`` is ``base * (1 + p)``."""
    return base * entities * (entities + 1) / 2


@pytest.mark.parametrize("command", ["newave", "decomp"])
def test_a_line_id_the_case_repeats_is_an_error_envelope(
    command: str, tmp_path: Path
) -> None:
    if command == "newave":
        deck = finished_run_copy(NEWAVE_MINI_DECK, tmp_path / "deck", "newave")
        names = newave_deck_names(NewaveCase.from_directory(deck))
        lines = tuple(
            (f"{a}_{b}", names.buses[a], names.buses[b]) for a, b in _NEWAVE_LINES
        )
    else:
        deck = finished_run_copy(_DECOMP_MINI_DECK, tmp_path / "deck", "decomp")
        names = decomp_deck_names(DecompCase.from_directory(deck))
        lines = _DECOMP_LINES
    numbering = _Numbering(
        hydro=tuple(sorted(names.hydros)),
        thermal=tuple(sorted(names.thermals)),
        bus=tuple(sorted(names.buses)),
    )
    output = build_solved_case(
        tmp_path / "case",
        _spec(names, numbering, lines, by_code=True, stages=4, start_month="2026-08"),
    )
    path = output.parent / "system" / "lines.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["lines"].append(document["lines"][0])
    path.write_text(json.dumps(document), encoding="utf-8")

    run = _compare(command, deck, output)

    assert run.code == 2
    assert run.envelope["status"] == "error"
    assert "appears twice" in run.envelope["diagnostics"][-1]["summary"]


# --- compare newave -----------------------------------------------------------

_NEWAVE_LINES = ((1, 2), (1, 3), (1, 4), (1, 11), (3, 11), (4, 11))


_NEWAVE_HYDROS = ((6, 300.0), (66, 9000.0), (275, 6000.0))


def _write_newave_results(
    deck: Path, hydros: tuple[tuple[int, float], ...] = _NEWAVE_HYDROS
) -> None:
    """MEDIAS tables for a few plants and subsystems of the mini deck, and the
    SUDESTE to SUL interchange, from the study's first month (August).

    *hydros* holds ``(plant code, generation in MWmed)``.
    """
    header = "{0},VAR,       8,       9,      10\n"
    (deck / "MEDIAS-USIH.CSV").write_text(
        header.format("USIH_ext")
        + "".join(
            f"{code:8d},{var},{base:8.1f},{base + 1:8.1f},{base + 2:8.1f}\n"
            for code, generation in hydros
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


@pytest.fixture(scope="module")
def newave_runs(tmp_path_factory: pytest.TempPathFactory) -> _Comparison:
    root = tmp_path_factory.mktemp("newave_numbering")
    deck = root / "deck"
    shutil.copytree(NEWAVE_MINI_DECK, deck)
    _write_newave_results(deck)
    case = NewaveCase.from_directory(NEWAVE_MINI_DECK)
    names = newave_deck_names(case)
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
    return _Comparison(runs["by_code"], runs["by_position"])


def test_compare_newave_refuses_a_case_numbered_by_position(
    newave_runs: _Comparison,
) -> None:
    _assert_refused(newave_runs.by_position)


def test_compare_newave_compares_a_case_numbered_by_code(
    newave_runs: _Comparison,
) -> None:
    assert newave_runs.by_code.code == 0
    assert _paired_rows(newave_runs.by_code.comparison) >= {
        ("hydro", "FURNAS"),
        ("hydro", "ITAIPU"),
        ("hydro", "TUCURUI"),
        ("thermal", "ANGRA 1"),
        ("thermal", "ST.CRUZ NOVA"),
        ("bus", "SUDESTE"),
        ("bus", "NORTE"),
        ("line", "1_2"),
    }


# --- compare newave, sides that differ ----------------------------------------

_KINDS = {"hydros": "hydro", "thermals": "thermal", "buses": "bus"}


class _Asymmetric(NamedTuple):
    scenario: AsymmetricScenario
    run: _Run


@pytest.fixture(scope="module")
def newave_asymmetric(tmp_path_factory: pytest.TempPathFactory) -> _Asymmetric:
    root = tmp_path_factory.mktemp("newave_asymmetric")
    case = NewaveCase.from_directory(NEWAVE_MINI_DECK)
    scenario = asymmetric_scenario(newave_deck_names(case))
    removed = min(scenario.only_in_reference["hydros"])
    renamed = min(scenario.renamed["hydros"])
    deck = root / "deck"
    shutil.copytree(NEWAVE_MINI_DECK, deck)
    _write_newave_results(deck, ((removed, 500.0), (renamed, 100.0), *_NEWAVE_HYDROS))
    output = build_solved_case(
        root / "case",
        solved_case_spec(
            scenario.compared,
            tuple((f"{a}_{b}", a, b) for a, b in _NEWAVE_LINES),
            stages=NewaveCase.from_directory(deck).horizon.total_stages,
            scenarios=1,
            start_month="2026-08",
        ),
    )
    run = _compare("newave", deck, output, "--format", "html,parquet")
    return _Asymmetric(scenario, run)


def _table_rows(run: _Run, code: str) -> list[list[Any]]:
    [diagnostic] = [d for d in run.envelope["diagnostics"] if d["code"] == code]
    return diagnostic["table"]["rows"]


def test_compare_newave_lists_the_entities_only_one_side_has(
    newave_asymmetric: _Asymmetric,
) -> None:
    scenario, run = newave_asymmetric
    assert run.code == 0

    rows = _table_rows(run, "entity-one-sided")

    assert {(row[0], row[2], row[3]) for row in rows if row[2] != "line"} == {
        (code, kind, side)
        for side, codes in (
            ("NEWAVE", scenario.only_in_reference),
            ("Novomodelo", scenario.only_in_compared),
        )
        for family, kind in _KINDS.items()
        for code in codes[family]
    }
    assert {(row[1], row[3]) for row in rows if row[2] == "line"} == {
        (name, "NEWAVE") for name in ("1_2", "1_3", "1_4", "1_11")
    }


def test_compare_newave_pairs_by_code_under_the_decks_names(
    newave_asymmetric: _Asymmetric,
) -> None:
    scenario, run = newave_asymmetric

    renamed = _table_rows(run, "entity-renamed")

    assert {(row[0], row[2]) for row in renamed} == {
        (code, kind)
        for family, kind in _KINDS.items()
        for code in scenario.renamed[family]
    }
    removed = scenario.reference.hydros[min(scenario.only_in_reference["hydros"])]
    sources = pl.read_parquet(run.comparison).filter(
        (pl.col("entity_type") == "hydro") & (pl.col("entity_name") == removed)
    )["source"]
    assert sources.unique().to_list() == ["newave"]


def test_compare_newave_gives_energy_balance_panels_to_paired_submarkets_only(
    newave_asymmetric: _Asymmetric,
) -> None:
    report = newave_asymmetric.run.comparison.with_name("report.html")
    tab = _extract_tab_content(report.read_text(encoding="utf-8"), "tab-balance")

    titles = {
        axis["title"]["text"]
        for _, layout in plotly_payloads(tab)
        for key, axis in layout.items()
        if key.startswith("yaxis") and "title" in axis
    }

    # SUDESTE is out of the case and SUL has another code there; NORDESTE is
    # only renamed.
    assert titles & {"SUDESTE", "SUL", "NORDESTE", "NORTE"} == {"NORDESTE", "NORTE"}
    assert "NORDESTE RENAMED" not in titles


def test_compare_newave_sums_every_plant_of_each_side(
    newave_asymmetric: _Asymmetric,
) -> None:
    scenario, run = newave_asymmetric

    hydro = _first_stage(_tab(run, "tab-hydro"), "Hydro Generation (MW)")
    thermal = _first_stage(_tab(run, "tab-thermal"), "Thermal Generation")

    # The deck's sums hold the plant only NEWAVE has; the case's, its own.
    assert hydro["NEWAVE"] == 500.0 + 100.0 + 300.0 + 9000.0 + 6000.0
    assert thermal["NEWAVE"] == 600.0 + 200.0
    assert hydro["Novomodelo Mean"] == _solved_total(
        400.0, len(scenario.compared.hydros)
    )
    assert thermal["Novomodelo Mean"] == _solved_total(
        150.0, len(scenario.compared.thermals)
    )


@pytest.mark.parametrize(
    ("family", "prefix"), [("hydros", "hydro"), ("thermals", "thermal")]
)
def test_compare_newave_charts_the_lone_plants_of_each_side(
    newave_asymmetric: _Asymmetric, family: str, prefix: str
) -> None:
    scenario, run = newave_asymmetric
    tab = _tab(run, f"tab-{prefix}-detail")
    data = _plant_data(tab, prefix)

    for side, codes, names, series in (
        ("reference", scenario.only_in_reference, scenario.reference, "nw"),
        ("compared", scenario.only_in_compared, scenario.compared, "cb"),
    ):
        code = min(codes[family])
        key = f"{code}_{getattr(names, family)[code]}"
        assert f'data-plant="{key}"' in tab
        assert data[key]["side"] == side
        assert data[key][f"generation_mw_{series}"]


def test_compare_newave_exports_both_sources_of_a_pair_and_one_of_a_lone_plant(
    newave_asymmetric: _Asymmetric,
) -> None:
    scenario, run = newave_asymmetric
    for family, kind in (("hydros", "hydro"), ("thermals", "thermal")):
        added = min(scenario.only_in_compared[family])
        name = getattr(scenario.compared, family)[added]
        assert _sources(run.comparison, kind, name) == ["novomodelo"]

    renamed = min(scenario.renamed["hydros"])
    both = ["newave", "novomodelo"]
    assert _sources(run.comparison, "hydro", scenario.reference.hydros[renamed]) == both
    assert _sources(run.comparison, "hydro", scenario.compared.hydros[renamed]) == []


def test_compare_newave_draws_a_renamed_submarket_from_both_sides(
    newave_asymmetric: _Asymmetric,
) -> None:
    scenario, run = newave_asymmetric
    balance = _tab(run, "tab-balance")

    load = _panel(balance, "Net Load (MW)", "NORDESTE")
    generation = _panel(balance, "Hydro Generation (MW)", "NORDESTE")

    # The deck's submarket 3 beside the case's bus 3, which holds every hydro.
    deck = NewaveCase.from_directory(NEWAVE_MINI_DECK)
    deck_load = read_newave_net_load(deck.files).filter(pl.col("newave_code") == 3)
    assert load["NEWAVE"] == pytest.approx(deck_load.sort("stage")["value"].to_list())
    assert generation["Novomodelo Median"][0] == _solved_total(
        400.0, len(scenario.compared.hydros)
    )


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
_DECOMP_HYDROS = ((6, 500.0), (66, 9000.0), (275, 6000.0))
_DECOMP_THERMALS = ((1, 640.0), (13, 1350.0))
_DECOMP_CORRIDORS = (
    (1, "SE", 3, "NE", 700.0),
    (4, "N", 1, "SE", 900.0),
    (1, "SE", None, "IV", 400.0),
)


def _stage_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """One stage-aggregate row (``patamar`` null) per row and stage."""
    return pl.DataFrame(
        [
            {"estagio": stage, "no": 1, "cenario": 1, "patamar": None, **row}
            for stage in range(1, _DECOMP_STAGES + 1)
            for row in rows
        ]
    )


def _decomp_results(
    hydros: tuple[tuple[int, float], ...] = _DECOMP_HYDROS,
    thermals: tuple[tuple[int, float], ...] = _DECOMP_THERMALS,
    corridors: tuple[tuple[Any, ...], ...] = _DECOMP_CORRIDORS,
) -> dict[str, pl.DataFrame]:
    """DECOMP result tables: ``(plant code, generation in MWmed)`` per plant and
    ``(from code, from name, to code, to name, MWmed)`` per corridor."""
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
                for code, mw in hydros
            ]
        ),
        "read_dec_oper_usit": _stage_frame(
            [{"codigo_usina": code, "geracao_MW": mw} for code, mw in thermals]
        ),
        "read_dec_oper_sist": _stage_frame(
            [
                {
                    "codigo_submercado": code,
                    "deficit_MW": 0.0,
                    "cmo": cmo,
                    "earm_final_MWmes": 1000.0 * code,
                    "ena_MWmes": 100.0 * code,
                }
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
                for de, de_name, para, para_name, mw in corridors
            ]
        ),
    }


def _patch_decomp_readers(
    monkeypatch: pytest.MonkeyPatch, results: dict[str, pl.DataFrame]
) -> None:
    for reader, frame in results.items():
        monkeypatch.setattr(
            f"novomodelo_bridge.comparators.decomp.results.{reader}",
            lambda *_args, _frame=frame, **_kwargs: _frame,
        )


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
        _patch_decomp_readers(monkeypatch, _decomp_results())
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
    return _Comparison(runs["by_code"], runs["by_position"])


def test_compare_decomp_refuses_a_case_numbered_by_position(
    decomp_runs: _Comparison,
) -> None:
    _assert_refused(decomp_runs.by_position)


def test_compare_decomp_compares_a_case_numbered_by_code(
    decomp_runs: _Comparison,
) -> None:
    assert decomp_runs.by_code.code == 0
    assert _paired_rows(decomp_runs.by_code.comparison) >= {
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


# --- compare decomp, sides that differ ----------------------------------------

#: CAMARGOS, FUNIL-GRANDE and SOBRADINHO (on NE) beside the paired plants; the
#: asymmetric scenario removes CAMARGOS and renames FUNIL-GRANDE. ESTRELA (260)
#: is marked ``NW``: DECOMP does not operate it, but its result table lists it.
_DECOMP_SKEWED_HYDROS = (
    (1, 100.0),
    (4, 200.0),
    (169, 800.0),
    (260, 70.0),
    *_DECOMP_HYDROS,
)
#: ANGRA 1, CUIABA CC and T.BAHIA (on NE) beside ANGRA 2.
_DECOMP_SKEWED_THERMALS = ((12, 30.0), (43, 40.0), *_DECOMP_THERMALS)
_DECOMP_SKEWED_CORRIDORS = (
    *_DECOMP_CORRIDORS,
    (3, "NE", 11, "FC", 250.0),
    (4, "N", 11, "FC", 350.0),
)


@pytest.fixture(scope="module")
def decomp_asymmetric(tmp_path_factory: pytest.TempPathFactory) -> _Asymmetric:
    root = tmp_path_factory.mktemp("decomp_asymmetric")
    deck = finished_run_copy(_DECOMP_MINI_DECK, root / "deck", "decomp")
    names = decomp_deck_names(DecompCase.from_directory(deck))
    codes = {name: code for code, name in names.buses.items()}
    scenario = asymmetric_scenario(names)
    output = build_solved_case(
        root / "case",
        solved_case_spec(
            scenario.compared,
            tuple(
                (name, codes[a], codes[b])
                for name, a, b in (*_DECOMP_LINES, ("NE-N", "NE", "N"))
            ),
            stages=_DECOMP_STAGES,
            scenarios=1,
            start_month="2026-08",
        ),
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        _patch_decomp_readers(
            monkeypatch,
            _decomp_results(
                _DECOMP_SKEWED_HYDROS,
                _DECOMP_SKEWED_THERMALS,
                _DECOMP_SKEWED_CORRIDORS,
            ),
        )
        run = _compare("decomp", deck, output, "--format", "html,parquet")
    return _Asymmetric(scenario, run)


def test_compare_decomp_lists_the_entities_only_one_side_has(
    decomp_asymmetric: _Asymmetric,
) -> None:
    scenario, run = decomp_asymmetric
    assert run.code == 0

    rows = _table_rows(run, "entity-one-sided")

    assert {(row[0], row[2], row[3]) for row in rows if row[2] != "line"} == {
        (code, kind, side)
        for side, codes in (
            ("DECOMP", scenario.only_in_reference),
            ("Novomodelo", scenario.only_in_compared),
        )
        for family, kind in _KINDS.items()
        for code in codes[family]
    }
    assert {(row[1], row[3]) for row in rows if row[2] == "line"} == {
        *((name, "DECOMP") for name in ("SE-NE", "SE-IV", "SE-FC", "N-SE", "IV-S")),
        ("NE-N", "Novomodelo"),
    }


def test_compare_decomp_pairs_by_code_under_the_decks_names(
    decomp_asymmetric: _Asymmetric,
) -> None:
    scenario, run = decomp_asymmetric

    renamed = _table_rows(run, "entity-renamed")

    assert {(row[0], row[2]) for row in renamed} == {
        (code, kind)
        for family, kind in _KINDS.items()
        for code in scenario.renamed[family]
    }
    removed = scenario.reference.hydros[min(scenario.only_in_reference["hydros"])]
    assert _sources(run.comparison, "hydro", removed) == ["newave"]
    assert _sources(run.comparison, "bus", "NE") == ["newave", "novomodelo"]
    assert _sources(run.comparison, "bus", "NE RENAMED") == []


def test_compare_decomp_gives_no_panel_to_a_renumbered_bus(
    decomp_asymmetric: _Asymmetric,
) -> None:
    run = decomp_asymmetric.run

    def panels(tab: str, title: str) -> list[str]:
        _, layout = _chart(_tab(run, tab), title)
        return [
            axis["title"]["text"]
            for key, axis in layout.items()
            if key.startswith("yaxis")
        ]

    # SE is out of the case, S has another code there, NE is only renamed.
    assert panels("tab-balance", "Hydro Generation (MW)") == ["NE", "N"]
    assert panels("tab-hydro", "Hydro Generation by Bus (MW)") == ["NE"]
    assert panels("tab-system", "CMO by Bus") == ["SE (only in DECOMP)", "NE", "N"]


def test_compare_decomp_sums_every_plant_of_each_side(
    decomp_asymmetric: _Asymmetric,
) -> None:
    scenario, run = decomp_asymmetric

    hydro = _first_stage(_tab(run, "tab-hydro"), "Hydro Generation (MW)")
    thermal = _first_stage(_tab(run, "tab-thermal"), "Thermal Generation")

    assert hydro["DECOMP"] == sum(mw for _, mw in _DECOMP_SKEWED_HYDROS)
    assert _sources(run.comparison, "hydro", "ESTRELA") == []
    assert thermal["DECOMP"] == sum(mw for _, mw in _DECOMP_SKEWED_THERMALS)
    assert hydro["Novomodelo Mean"] == _solved_total(
        400.0, len(scenario.compared.hydros)
    )
    assert thermal["Novomodelo Mean"] == _solved_total(
        150.0, len(scenario.compared.thermals)
    )


@pytest.mark.parametrize(
    ("tab", "title"),
    [
        ("tab-hydro", "Total Storage (hm\u00b3)"),
        ("tab-hydro", "Hydro Generation (MW)"),
        ("tab-hydro", "Total Turbined (m\u00b3/s)"),
        ("tab-hydro", "Hydro Generation by Bus (MW)"),
        ("tab-thermal", "Thermal Generation"),
    ],
)
def test_compare_decomp_bands_and_means_sum_the_same_plants(
    decomp_asymmetric: _Asymmetric, tab: str, title: str
) -> None:
    """The case has one scenario, so a band is its mean."""
    _, run = decomp_asymmetric

    traces, _ = _chart(_tab(run, tab), title)
    means = {
        t["xaxis"] if "xaxis" in t else None: t["y"][0]
        for t in traces
        if t["name"] == "Novomodelo Mean"
    }
    bands = {
        t["xaxis"] if "xaxis" in t else None: t["y"][0] for t in traces if "fill" in t
    }

    assert bands
    assert bands == {axis: means[axis] for axis in bands}


@pytest.mark.parametrize(
    ("family", "prefix"), [("hydros", "hydro"), ("thermals", "thermal")]
)
def test_compare_decomp_charts_the_lone_plants_of_each_side(
    decomp_asymmetric: _Asymmetric, family: str, prefix: str
) -> None:
    scenario, run = decomp_asymmetric
    tab = _tab(run, f"tab-{prefix}-detail")
    data = _plant_data(tab, prefix)

    for side, codes, names, series in (
        ("reference", scenario.only_in_reference, scenario.reference, "nw"),
        ("compared", scenario.only_in_compared, scenario.compared, "cb"),
    ):
        code = min(codes[family])
        key = f"{code}_{getattr(names, family)[code]}"
        assert f'data-plant="{key}"' in tab
        assert data[key]["side"] == side
        assert data[key][f"generation_mw_{series}"]


def test_compare_decomp_exports_the_lines_and_buses_of_one_side(
    decomp_asymmetric: _Asymmetric,
) -> None:
    scenario, run = decomp_asymmetric
    removed = scenario.reference.buses[min(scenario.only_in_reference["buses"])]
    added = scenario.compared.buses[min(scenario.only_in_compared["buses"])]

    assert _sources(run.comparison, "line", "SE-NE") == ["newave"]
    assert _sources(run.comparison, "line", "NE-N") == ["novomodelo"]
    assert _sources(run.comparison, "bus", removed) == ["newave"]
    assert _sources(run.comparison, "bus", added) == ["novomodelo"]


def test_compare_decomp_system_energy_counts_every_plant_of_each_side(
    decomp_asymmetric: _Asymmetric,
) -> None:
    scenario, run = decomp_asymmetric
    balance = _tab(run, "tab-balance")

    stored = _first_stage(balance, "System Stored Energy (EARM)")
    inflow = _first_stage(balance, "System Natural Inflow Energy (ENA)")

    # The case's sums hold every plant, ESTRELA included: DECOMP's submarket
    # table gives its water to the plant below it.
    plants = len(scenario.compared.hydros)
    assert stored["Novomodelo Mean"] == _solved_total(3.1e6, plants)
    assert inflow["Novomodelo Mean"] == _solved_total(50.0, plants)
    deck = DecompCase.from_directory(_DECOMP_MINI_DECK)
    hours = deck.calendar[0].total_hours
    assert stored["DECOMP SIN"] == pytest.approx(10_000.0 * MEAN_MONTH_HOURS)
    assert inflow["DECOMP SIN"] == pytest.approx(1000.0 * MEAN_MONTH_HOURS / hours)


def test_compare_decomp_reports_the_rows_the_case_leaves_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deck = finished_run_copy(_DECOMP_MINI_DECK, tmp_path / "deck", "decomp")
    names = decomp_deck_names(DecompCase.from_directory(deck))
    output = build_solved_case(
        tmp_path / "case",
        solved_case_spec(names, (), stages=_DECOMP_STAGES, start_month="2026-08"),
    )
    # A UH row with no initial volume: DECOMP keeps BOCAINA (22) for the
    # coupling with NEWAVE only.
    dadger = deck / "dadger.rv2"
    lines = dadger.read_bytes().split(b"\n")
    first = next(i for i, line in enumerate(lines) if line.startswith(b"UH    1 "))
    end = b"\r" if lines[first].endswith(b"\r") else b""
    lines.insert(first + 1, b"UH   22  10" + end)
    dadger.write_bytes(b"\n".join(lines))
    _patch_decomp_readers(monkeypatch, _decomp_results())

    run = _compare("decomp", deck, output)

    assert run.code == 0
    assert [row[:2] for row in _table_rows(run, "plants-not-converted")] == [
        [22, "BOCAINA"]
    ]
    assert run.envelope["summary"]["unmapped"] == [22]


def test_compare_decomp_exports_both_sources_of_a_pair_and_one_of_a_lone_plant(
    decomp_asymmetric: _Asymmetric,
) -> None:
    scenario, run = decomp_asymmetric
    for family, kind in (("hydros", "hydro"), ("thermals", "thermal")):
        added = min(scenario.only_in_compared[family])
        name = getattr(scenario.compared, family)[added]
        assert _sources(run.comparison, kind, name) == ["novomodelo"]

        renamed = min(scenario.renamed[family])
        deck_name = getattr(scenario.reference, family)[renamed]
        case_name = getattr(scenario.compared, family)[renamed]
        assert _sources(run.comparison, kind, deck_name) == ["newave", "novomodelo"]
        assert _sources(run.comparison, kind, case_name) == []


def test_compare_decomp_draws_a_renamed_bus_from_both_sides(
    decomp_asymmetric: _Asymmetric,
) -> None:
    scenario, run = decomp_asymmetric

    by_bus = _panel(_tab(run, "tab-hydro"), "Hydro Generation by Bus (MW)", "NE")

    # The case's bus 3 holds every hydro; CAMARGOS stays on SE, out of the case.
    lone = min(scenario.only_in_reference["hydros"])
    assert by_bus["DECOMP"][0] == sum(
        mw for code, mw in _DECOMP_SKEWED_HYDROS if code != lone
    )
    assert by_bus["Novomodelo Mean"][0] == _solved_total(
        400.0, len(scenario.compared.hydros)
    )
