"""Tests for the summary and the dormant-entries table a shortened study reports.

Tier-1 for the stand-in cases; the conversions run the mini deck, and its
overlay of dated ``exph.dat`` and ``expt.dat`` entries, without novomodelo.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from inewave.newave import Dger

from novomodelo_bridge.core.conversion import ConversionReport
from novomodelo_bridge.core.diagnostics import Diagnostic, Severity, collect
from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.horizon import (
    POST_STUDY_YEAR,
    StudyHorizon,
    study_horizon,
)
from novomodelo_bridge.newave.pipeline import convert_newave_case
from novomodelo_bridge.newave.switches import DgerSwitches
from novomodelo_bridge.newave.transition_census import (
    shortened_horizon_diagnostic,
    transition_diagnostics,
)
from tests.conftest import make_case, make_nw_files, modif_mock, write_dormant_overlay

MINI_DECK = Path(__file__).parents[1] / "decks" / "newave_mini"

STUDY_SUMMARY = (
    "The study ends in 2029-07 instead of 2030-12, as --study-months 36 asks, "
    "and the post-study years start in 2029-08. The case leaves out the deck's "
    "last 17 study months and ignores its POS records: each post-study month "
    "takes its values from the same month of the last 12 study months, or "
    "holds those of 2029-07. The policy and the results differ from the NEWAVE "
    "run of this deck in every stage, most of all from 2029-08 on."
)
MINI_DECK_SUMMARY = (
    f"{STUDY_SUMMARY} Changes dated from 2029-08 on that the case leaves out: "
    "11 in clast.dat."
)

DORMANT_CODE = "study-horizon-dormant-entries"
DORMANT_SUMMARY = (
    "From 2029-08 on the deck brings the listed entries into operation, but "
    "--study-months 36 ends the study before then, so the case never operates "
    "them: new plants and fillings stay out of operation to the end of the "
    "horizon, and the listed exph.dat machines, POTEF capacity, non-simulated "
    "generation and interchanges stay at zero. The NEWAVE run operates them "
    "from the month listed, so its results differ. Dated changes to entries "
    "that already operate are only counted in the study summary."
)
TRANSITION = pd.Timestamp("2029-08-01")

# A change before the transition, two at one month for one entity, one for a
# second entity and one in the post-study year: two changes are dated from the
# transition on.
DATED = [
    (1, 2029, 7),
    (1, 2029, 8),
    (1, 2029, 8),
    (2, 2030, 1),
    (2, POST_STUDY_YEAR, 1),
]


def _dormant(diagnostics: Iterable[Diagnostic]) -> list[Diagnostic]:
    return [d for d in diagnostics if d.code == DORMANT_CODE]


def _rows(diagnostic: Diagnostic) -> list[list[object]]:
    assert diagnostic.table is not None
    return [list(row) for row in diagnostic.table.rows]


def _horizon(study_months: int | None) -> StudyHorizon:
    dger = Dger.read(str(MINI_DECK / "dger.dat"))
    return study_horizon(dger, study_months=study_months)


def _dates() -> list[datetime]:
    return [datetime(year, month, 1) for _, year, month in DATED]


def _dated_frame(entity: str, start: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            entity: [code for code, _, _ in DATED],
            start: _dates(),
            "valor": range(len(DATED)),
        }
    )


def _dated_reader(table: str, entity: str, start: str) -> SimpleNamespace:
    return SimpleNamespace(**{table: _dated_frame(entity, start)})


def _exph_reader() -> SimpleNamespace:
    """Filling rows carry their date in one column, unit rows in the other."""
    dates = _dates()
    filling = [date if row < 3 else None for row, date in enumerate(dates)]
    unit = [None if row < 3 else date for row, date in enumerate(dates)]
    return SimpleNamespace(
        expansoes=pd.DataFrame(
            {
                "codigo_usina": [code for code, _, _ in DATED],
                "data_inicio_enchimento": filling,
                "data_entrada_operacao": unit,
            }
        )
    )


def _re_dat_reader() -> SimpleNamespace:
    return SimpleNamespace(
        restricoes=pd.DataFrame(
            {
                "conjunto": [code for code, _, _ in DATED],
                "ano_inicio": [year for _, year, _ in DATED],
                "mes_inicio": [month for _, _, month in DATED],
            }
        )
    )


def _electric_reader() -> SimpleNamespace:
    frame = _dated_frame("codigo_restricao", "data_inicio")
    return SimpleNamespace(re_lim_form_per=lambda df: frame)


def _pumping_reader() -> SimpleNamespace:
    frame = _dated_frame("codigo_estacao", "data_inicio")
    return SimpleNamespace(estacao_bombeamento_limites_periodo_patamar=lambda df: frame)


def _record(type_name: str, start: datetime | None) -> MagicMock:
    record = MagicMock()
    type(record).__name__ = type_name
    record.data_inicio = start
    return record


def _modif_reader() -> MagicMock:
    return modif_mock(
        (
            1,
            [
                _record("VMINT", datetime(2029, 7, 1)),
                _record("VMINT", datetime(2029, 8, 1)),
                _record("VAZMINT", datetime(2029, 8, 1)),
                _record("NUMCNJ", datetime(2031, 1, 1)),
            ],
        ),
        (2, [_record("VMINT", datetime(2030, 1, 1)), _record("VAZMINT", None)]),
        (3, [_record("VMINT", datetime(2030, 6, 1))]),
    )


# file name -> (NewaveFiles field, stand-in reader, dger.dat field of its switch)
INPUTS: dict[str, tuple[str, Callable[[], object], str | None]] = {
    "expt.dat": (
        "expt",
        lambda: _dated_reader("expansoes", "codigo_usina", "data_inicio"),
        None,
    ),
    "manutt.dat": (
        "manutt",
        lambda: _dated_reader("manutencoes", "codigo_usina", "data_inicio"),
        None,
    ),
    "exph.dat": ("exph", _exph_reader, None),
    "modif.dat": ("modif", _modif_reader, None),
    "clast.dat": (
        "clast",
        lambda: _dated_reader("modificacoes", "codigo_usina", "data_inicio"),
        None,
    ),
    "ghmin.dat": (
        "ghmin",
        lambda: _dated_reader("geracoes", "codigo_usina", "data"),
        "considera_ghmin",
    ),
    "re.dat": ("re_dat", _re_dat_reader, "restricoes_eletricas"),
    "agrint.dat": (
        "agrint",
        lambda: _dated_reader("limites_agrupamentos", "agrupamento", "data_inicio"),
        "agrupamento_livre",
    ),
    "restricao-eletrica.csv": (
        "restricao_eletrica",
        _electric_reader,
        "restricoes_eletricas_especiais",
    ),
    "estacao-bombeamento.csv": (
        "estacao_bombeamento",
        _pumping_reader,
        "estacoes_bombeamento",
    ),
}


def _no_changes() -> SimpleNamespace:
    return SimpleNamespace(
        modificacoes=_dated_frame("codigo_usina", "data_inicio").iloc[:0]
    )


def _case(
    tmp_path: Path, readers: dict[str, object], *, switch_on: bool = True
) -> NewaveCase:
    """A case at 36 study months holding *readers*, each at its deck file's path.

    The switches read as on unless *switch_on* is false, which turns every
    switch of `INPUTS` off.
    """
    paths = {
        field: tmp_path / name
        for name, (field, _, _) in INPUTS.items()
        if field in readers
    }
    switch_fields = {switch for _, _, switch in INPUTS.values() if switch}
    dger = SimpleNamespace(**{field: int(switch_on) for field in switch_fields})
    hydro_plants = SimpleNamespace(usinas=pd.DataFrame({"codigo_usina": [1, 2]}))
    return make_case(
        make_nw_files(tmp_path, **paths),
        horizon=_horizon(36),
        switches=DgerSwitches.from_dger(cast("Dger", dger)),
        confhd=hydro_plants,
        **{"clast": _no_changes(), **readers},
    )


@pytest.mark.parametrize("study_months", [None, 53], ids=["none", "53"])
def test_no_summary_without_a_shortened_horizon(study_months: int | None) -> None:
    bare = cast("NewaveCase", SimpleNamespace(horizon=_horizon(study_months)))

    assert transition_diagnostics(bare) == []


@pytest.mark.parametrize("file_name", INPUTS)
def test_counts_the_changes_dated_from_the_transition(
    tmp_path: Path, file_name: str
) -> None:
    field, reader, _ = INPUTS[file_name]
    case = _case(tmp_path, {field: reader()})

    [diagnostic] = transition_diagnostics(case)

    assert diagnostic.summary.endswith(
        f" Changes dated from 2029-08 on that the case leaves out: 2 in {file_name}."
    )


@pytest.mark.parametrize(
    "file_name", [name for name, (_, _, switch) in INPUTS.items() if switch]
)
def test_skips_a_file_its_switch_turns_off(tmp_path: Path, file_name: str) -> None:
    field, reader, _ = INPUTS[file_name]
    case = _case(tmp_path, {field: reader()}, switch_on=False)

    [diagnostic] = transition_diagnostics(case)

    assert file_name not in diagnostic.summary
    assert "Changes dated from" not in diagnostic.summary


def test_an_unreadable_file_is_left_out_silently(tmp_path: Path) -> None:
    class Unreadable:
        @property
        def expansoes(self) -> pd.DataFrame:
            raise ValueError("expt.dat has a malformed record")

    readable = {
        INPUTS[name][0]: INPUTS[name][1]() for name in ("manutt.dat", "clast.dat")
    }
    case = _case(tmp_path, {"expt": Unreadable(), **readable})

    with collect() as found:
        [diagnostic] = transition_diagnostics(case)

    assert "expt.dat" not in diagnostic.summary
    assert diagnostic.summary.endswith("leaves out: 2 in manutt.dat, 2 in clast.dat.")
    assert found == []


def test_a_frame_without_the_expected_column_is_left_out_silently(
    tmp_path: Path,
) -> None:
    lacking = SimpleNamespace(expansoes=pd.DataFrame({"codigo_usina": [1]}))
    case = _case(tmp_path, {"expt": lacking})

    with collect() as found:
        [diagnostic] = transition_diagnostics(case)

    assert "expt.dat" not in diagnostic.summary
    assert found == []


def test_summary_without_counts_has_no_dated_changes_sentence() -> None:
    assert shortened_horizon_diagnostic(_horizon(36), None).summary == STUDY_SUMMARY


def test_shortened_mini_deck_reports_the_summary_once(
    newave_mini_deck: Path, tmp_path: Path
) -> None:
    report = convert_newave_case(newave_mini_deck, tmp_path / "case", study_months=36)

    assert not _dormant(report.diagnostics)

    [found] = [d for d in report.diagnostics if d.code == "study-horizon-shortened"]

    assert found.severity is Severity.INFO
    assert found.category == "Study horizon"
    assert found.title == "Study shortened to 36 of the deck's 53 months"
    assert found.table is None
    assert found.remediation is None
    assert found.summary == MINI_DECK_SUMMARY


def test_unreadable_expt_is_reported_once_on_a_shortened_study(
    newave_mini_deck: Path, tmp_path: Path
) -> None:
    deck = tmp_path / "deck"
    shutil.copytree(newave_mini_deck, deck)
    (deck / "expt.dat").write_text("EXPT\n XXX\n", encoding="utf-8")

    with patch(
        "novomodelo_bridge.newave.case.Expt.read",
        side_effect=ValueError("expt.dat has a malformed record"),
    ) as read:
        plain = convert_newave_case(deck, tmp_path / "plain")
        plain_reads = read.call_count
        shortened = convert_newave_case(deck, tmp_path / "shortened", study_months=36)
        shortened_reads = read.call_count - plain_reads

    for report in (plain, shortened):
        unreadable = [d for d in report.diagnostics if d.code == "expt-unreadable"]
        assert [d.severity for d in unreadable] == [Severity.WARNING]
    assert not [d for d in plain.diagnostics if d.code == "study-horizon-shortened"]
    [summary] = [
        d.summary for d in shortened.diagnostics if d.code == "study-horizon-shortened"
    ]
    assert "expt.dat" not in summary
    assert shortened_reads == plain_reads + 1


@pytest.fixture(scope="module")
def overlay_report(tmp_path_factory: pytest.TempPathFactory) -> ConversionReport:
    root = tmp_path_factory.mktemp("overlay")
    deck = write_dormant_overlay(root / "deck")
    return convert_newave_case(deck, root / "case", study_months=36)


def test_overlay_lists_the_dormant_entries(overlay_report: ConversionReport) -> None:
    [found] = _dormant(overlay_report.diagnostics)

    assert found.severity is Severity.INFO
    assert found.category == "Study horizon"
    assert (
        found.title == "Deck entries left out of operation by the shortened study (4)"
    )
    assert found.summary == DORMANT_SUMMARY
    assert found.remediation is None
    assert found.table is not None
    assert found.table.columns == ["Code", "Name", "Entry", "Operates from"]
    assert found.table.justify == ["right", "left", "left", "left"]
    assert found.table.caption is None
    assert _rows(found) == [
        ["96", "FOZ DO PRATA", "Filling in progress", "2029-12"],
        ["491", "CAMPO GRANDE", "POTEF capacity", "2030-01"],
        ["9", "JAGUARA", "1 exph.dat machine", "2030-03"],
        ["260", "ESTRELA", "Filling not started", "2030-07"],
    ]


def test_overlay_counts_the_dated_expansion_changes(
    overlay_report: ConversionReport,
) -> None:
    [found] = [
        d for d in overlay_report.diagnostics if d.code == "study-horizon-shortened"
    ]

    assert found.summary.endswith(
        " Changes dated from 2029-08 on that the case leaves out: "
        "2 in expt.dat, 4 in exph.dat, 11 in clast.dat."
    )


def test_a_post_study_dated_potef_is_not_listed(tmp_path: Path) -> None:
    deck = write_dormant_overlay(tmp_path / "deck")
    expt = deck / "expt.dat"
    text = expt.read_text(encoding="utf-8")
    expt.write_text(text.replace("2030", str(POST_STUDY_YEAR)), encoding="utf-8")
    case = NewaveCase.from_directory(deck, study_months=36)

    [_, found] = transition_diagnostics(case)

    assert found.title.endswith(" (3)")
    assert "POTEF capacity" not in [row[2] for row in _rows(found)]


def test_a_filling_of_no_months_lists_a_new_plant(tmp_path: Path) -> None:
    deck = write_dormant_overlay(tmp_path / "deck")
    exph = deck / "exph.dat"
    text = exph.read_text(encoding="utf-8")
    exph.write_text(
        text.replace("03/2030       4", "03/2030       0"), encoding="utf-8"
    )
    case = NewaveCase.from_directory(deck, study_months=36)

    [_, found] = transition_diagnostics(case)

    assert ["260", "ESTRELA", "New plant", "2030-03"] in _rows(found)


def test_a_machine_dated_before_the_transition_does_not_set_the_month(
    tmp_path: Path,
) -> None:
    deck = write_dormant_overlay(tmp_path / "deck")
    exph = deck / "exph.dat"
    lines = exph.read_text(encoding="utf-8").splitlines()
    at = next(i for i, line in enumerate(lines) if "JAGUARA" in line)
    lines.insert(at, lines[at].replace("03/2030", "03/2028"))
    exph.write_text("\n".join(lines) + "\n", encoding="utf-8")
    case = NewaveCase.from_directory(deck, study_months=36)

    [_, found] = transition_diagnostics(case)

    assert ["9", "JAGUARA", "1 exph.dat machine", "2030-03"] in _rows(found)


def test_a_potef_of_zero_before_the_transition_does_not_count_as_operating(
    tmp_path: Path,
) -> None:
    deck = write_dormant_overlay(tmp_path / "deck")
    expt = deck / "expt.dat"
    lines = expt.read_text(encoding="utf-8").splitlines()
    potef = next(line for line in lines if "POTEF" in line)
    earlier = potef.replace("01 2030", "01 2028").replace("200.00", "  0.00")
    expt.write_text("\n".join([*lines, earlier]) + "\n", encoding="utf-8")
    case = NewaveCase.from_directory(deck, study_months=36)

    [_, found] = transition_diagnostics(case)

    assert ["491", "CAMPO GRANDE", "POTEF capacity", "2030-01"] in _rows(found)


def test_a_potef_started_before_the_transition_is_not_listed(tmp_path: Path) -> None:
    deck = write_dormant_overlay(tmp_path / "deck")
    expt = deck / "expt.dat"
    lines = expt.read_text(encoding="utf-8").splitlines()
    potef = next(line for line in lines if "POTEF" in line)
    earlier = potef.replace("01 2030", "01 2028")
    expt.write_text("\n".join([*lines, earlier]) + "\n", encoding="utf-8")
    case = NewaveCase.from_directory(deck, study_months=36)

    [_, found] = transition_diagnostics(case)

    assert found.title.endswith(" (3)")
    assert "POTEF capacity" not in [row[2] for row in _rows(found)]


def _ramp(*, positive_before: bool) -> pd.DataFrame:
    """Zero on every month of the deck's data before the transition and positive
    from it on, with one positive month before it when *positive_before*."""
    months = pd.date_range("2026-01-01", "2030-12-01", freq="MS")
    early = pd.Timestamp("2027-03-01")
    values = [
        100.0 if month >= TRANSITION or (positive_before and month == early) else 0.0
        for month in months
    ]
    return pd.DataFrame({"data": months, "valor": values})


def _new_block(*, positive_before: bool) -> pd.DataFrame:
    return _ramp(positive_before=positive_before).assign(
        codigo_submercado=1, indice_bloco=9, fonte="PCH"
    )


def _new_pair(*, positive_before: bool) -> pd.DataFrame:
    return pd.concat(
        [
            _ramp(positive_before=positive_before).assign(
                submercado_de=2, submercado_para=3, sentido=sentido, flag=0
            )
            for sentido in (0, 1)
        ]
    )


def _with_rows(
    newave_mini_deck: Path,
    *,
    ncs: pd.DataFrame | None = None,
    limits: pd.DataFrame | None = None,
) -> NewaveCase:
    """The mini deck at 36 study months whose ``sistema`` also holds *ncs* and
    *limits*."""
    case = NewaveCase.from_directory(newave_mini_deck, study_months=36)
    sistema = case.sistema
    real_ncs = sistema.geracao_usinas_nao_simuladas
    real_limits = sistema.limites_intercambio
    assert real_ncs is not None
    assert real_limits is not None
    case.__dict__["sistema"] = SimpleNamespace(
        custo_deficit=sistema.custo_deficit,
        geracao_usinas_nao_simuladas=(
            real_ncs if ncs is None else pd.concat([real_ncs, ncs], ignore_index=True)
        ),
        limites_intercambio=(
            real_limits
            if limits is None
            else pd.concat([real_limits, limits], ignore_index=True)
        ),
    )
    return case


def test_lists_a_non_simulated_generation_block_new_after_the_transition(
    newave_mini_deck: Path,
) -> None:
    case = _with_rows(newave_mini_deck, ncs=_new_block(positive_before=False))

    shortened, found = transition_diagnostics(case)

    assert shortened.code == "study-horizon-shortened"
    assert found.code == DORMANT_CODE
    assert found.title.endswith(" (1)")
    assert _rows(found) == [
        ["1", "SUDESTE", "Non-simulated generation, block 9", "2029-08"]
    ]


def test_lists_an_interchange_new_after_the_transition(
    newave_mini_deck: Path,
) -> None:
    case = _with_rows(newave_mini_deck, limits=_new_pair(positive_before=False))

    shortened, found = transition_diagnostics(case)

    assert shortened.code == "study-horizon-shortened"
    assert found.code == DORMANT_CODE
    assert found.title.endswith(" (1)")
    assert _rows(found) == [["2-3", "SUL-NORDESTE", "New interchange", "2029-08"]]


@pytest.mark.parametrize("kind", ["ncs", "interchange"])
def test_a_limit_positive_before_the_transition_is_not_listed(
    newave_mini_deck: Path, kind: str
) -> None:
    case = _with_rows(
        newave_mini_deck,
        ncs=_new_block(positive_before=True) if kind == "ncs" else None,
        limits=_new_pair(positive_before=True) if kind == "interchange" else None,
    )

    assert not _dormant(transition_diagnostics(case))


def test_unreadable_expt_lists_no_potef_entry(tmp_path: Path) -> None:
    deck = write_dormant_overlay(tmp_path / "deck")

    with patch(
        "novomodelo_bridge.newave.case.Expt.read",
        side_effect=ValueError("expt.dat has a malformed record"),
    ):
        report = convert_newave_case(deck, tmp_path / "case", study_months=36)

    unreadable = [d for d in report.diagnostics if d.code == "expt-unreadable"]
    assert [d.severity for d in unreadable] == [Severity.WARNING]
    [found] = _dormant(report.diagnostics)
    assert found.title.endswith(" (3)")
    assert [row[0] for row in _rows(found)] == ["96", "9", "260"]
    assert "POTEF capacity" not in [row[2] for row in _rows(found)]
    [summary] = [
        d.summary for d in report.diagnostics if d.code == "study-horizon-shortened"
    ]
    assert "expt.dat" not in summary
