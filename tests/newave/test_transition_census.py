"""Tests for the summary and the dormant-entries table a shortened study reports.

Tier-1 for the stand-in cases; the conversions run the mini deck, and its
overlay of dated ``exph.dat`` and ``expt.dat`` entries, without novomodelo.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Collection, Iterable, Sequence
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
    horizon_summaries,
    post_study_changed_diagnostic,
    shortened_horizon_diagnostic,
    transition_diagnostics,
)
from tests.conftest import (
    make_case,
    make_nw_files,
    modif_mock,
    write_cut_months_overlay,
    write_dormant_overlay,
)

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

POST_STUDY_CODE = "study-horizon-post-study-changed"
POST_STUDY_SUMMARIES = {
    0: (
        "The case ends in 2030-12 instead of 2035-12, as --post-study-months 0 "
        "asks: it has 0 post-study months where the deck has 60. With no "
        "post-study, stored water has no value at the case's end, so the case "
        "draws the reservoirs down in the last study months. The policy and the "
        "results differ from the NEWAVE run of this deck in every stage, most of "
        "all in the last study years."
    ),
    24: (
        "The case ends in 2032-12 instead of 2035-12, as --post-study-months 24 "
        "asks: it has 24 post-study months where the deck has 60. The policy and "
        "the results differ from the NEWAVE run of this deck in every stage, "
        "most of all in the last study years."
    ),
    18: (
        "The case ends in 2032-06 instead of 2035-12, as --post-study-months 18 "
        "asks: it has 18 post-study months where the deck has 60. The policy and "
        "the results differ from the NEWAVE run of this deck in every stage, "
        "most of all in the last study years."
    ),
    120: (
        "The case ends in 2040-12 instead of 2035-12, as --post-study-months 120 "
        "asks: it has 120 post-study months where the deck has 60. The added "
        "months repeat the post-study values month by month, and nothing the deck "
        "dates from 2036-01 on enters the case. The policy and the results "
        "differ from the NEWAVE run of this deck in every stage, most of all in "
        "the last study years."
    ),
    66: (
        "The case ends in 2036-06 instead of 2035-12, as --post-study-months 66 "
        "asks: it has 66 post-study months where the deck has 60. The added "
        "months repeat the post-study values month by month, and nothing the deck "
        "dates from 2036-01 on enters the case. The policy and the results "
        "differ from the NEWAVE run of this deck in every stage, most of all in "
        "the last study years."
    ),
}
CUT_DORMANT_SUMMARY = (
    "From 2032-01 on the deck brings the listed entries into operation, but "
    "--post-study-months 12 ends the case before then, so the case never "
    "operates them: new plants and fillings stay out of operation to the end of "
    "the horizon, and the listed exph.dat machines, POTEF capacity, "
    "non-simulated generation and interchanges stay at zero. The NEWAVE run "
    "operates them from the month listed, so its results differ. Dated changes "
    "to entries that already operate are only counted in the post-study summary."
)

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

# Stages 76, 77, 77, 112, 113 and the post-study year: the deck's last stage is 112.
CUT_DATED = [
    (1, 2032, 12),
    (1, 2033, 1),
    (1, 2033, 1),
    (2, 2035, 12),
    (2, 2036, 1),
    (2, POST_STUDY_YEAR, 1),
]


def _dormant(diagnostics: Iterable[Diagnostic]) -> list[Diagnostic]:
    return [d for d in diagnostics if d.code == DORMANT_CODE]


def _rows(diagnostic: Diagnostic) -> list[list[object]]:
    assert diagnostic.table is not None
    return [list(row) for row in diagnostic.table.rows]


def _horizon(
    study_months: int | None, post_study_months: int | None = None
) -> StudyHorizon:
    dger = Dger.read(str(MINI_DECK / "dger.dat"))
    return study_horizon(
        dger, study_months=study_months, post_study_months=post_study_months
    )


def _dates(rows: Sequence[tuple[int, int, int]] = DATED) -> list[datetime]:
    return [datetime(year, month, 1) for _, year, month in rows]


def _dated_frame(
    entity: str, start: str, *, rows: Sequence[tuple[int, int, int]] = DATED
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            entity: [code for code, _, _ in rows],
            start: _dates(rows),
            "valor": range(len(rows)),
        }
    )


def _dated_reader(
    table: str, entity: str, start: str, *, rows: Sequence[tuple[int, int, int]] = DATED
) -> SimpleNamespace:
    return SimpleNamespace(**{table: _dated_frame(entity, start, rows=rows)})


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
    tmp_path: Path,
    readers: dict[str, object],
    *,
    switch_on: bool = True,
    horizon: StudyHorizon | None = None,
    modified: Collection[int] = (1, 2),
) -> NewaveCase:
    """A case holding *readers*, each at its deck file's path, at *horizon* or
    else at 36 study months.

    The switches read as on unless *switch_on* is false, which turns every
    switch of `INPUTS` off. Plants 1 and 2 carry MODIF 1 in confhd.dat when
    they are in *modified*.
    """
    paths = {
        field: tmp_path / name
        for name, (field, _, _) in INPUTS.items()
        if field in readers
    }
    switch_fields = {switch for _, _, switch in INPUTS.values() if switch}
    dger = SimpleNamespace(**{field: int(switch_on) for field in switch_fields})
    hydro_plants = SimpleNamespace(
        usinas=pd.DataFrame(
            {
                "codigo_usina": [1, 2],
                "nome_usina": ["USINA_A", "USINA_B"],
                "usina_modificada": [int(code in modified) for code in (1, 2)],
            }
        )
    )
    return make_case(
        make_nw_files(tmp_path, **paths),
        horizon=_horizon(36) if horizon is None else horizon,
        switches=DgerSwitches.from_dger(cast("Dger", dger)),
        confhd=hydro_plants,
        **{"clast": _no_changes(), **readers},
    )


@pytest.mark.parametrize("study_months", [None, 53], ids=["none", "53"])
def test_no_summary_without_a_shortened_horizon(study_months: int | None) -> None:
    bare = cast("NewaveCase", SimpleNamespace(horizon=_horizon(study_months)))

    assert transition_diagnostics(bare) == []


@pytest.mark.parametrize(
    ("study_months", "post_study_months"),
    [pytest.param(None, 60, id="q-equal"), pytest.param(53, 60, id="both-equal")],
)
def test_no_summary_at_the_decks_post_study_months(
    study_months: int | None, post_study_months: int
) -> None:
    bare = cast(
        "NewaveCase",
        SimpleNamespace(horizon=_horizon(study_months, post_study_months)),
    )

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


def test_counts_no_change_of_a_plant_without_the_modif_flag(tmp_path: Path) -> None:
    case = _case(tmp_path, {"modif": _modif_reader()}, modified=(2,))

    with collect() as found:
        [diagnostic] = transition_diagnostics(case)

    assert diagnostic.summary.endswith("leaves out: 1 in modif.dat.")
    assert found == []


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


def test_a_filling_fictitious_plant_is_not_listed(tmp_path: Path) -> None:
    exph = SimpleNamespace(
        expansoes=pd.DataFrame(
            {
                "codigo_usina": [1, 2],
                "data_inicio_enchimento": [datetime(2030, 3, 1)] * 2,
                "duracao_enchimento": [4, 4],
                "data_entrada_operacao": [pd.NaT, pd.NaT],
                "conjunto_maquina_entrada": [None, None],
            }
        )
    )
    case = _case(tmp_path, {"exph": exph})
    assert case.confhd.usinas is not None
    case.confhd.usinas["usina_existente"] = "NE"
    case.__dict__["fictitious_codes"] = frozenset({2})

    [dormant] = _dormant(transition_diagnostics(case))

    assert [row[0] for row in _rows(dormant)] == ["1"]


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


@pytest.mark.parametrize(
    ("post_study_months", "title"),
    [
        pytest.param(
            0, "Post-study changed to 0 months from the deck's 60", id="q-zero"
        ),
        pytest.param(
            24, "Post-study changed to 24 months from the deck's 60", id="q-cut"
        ),
        pytest.param(
            18,
            "Post-study changed to 18 months from the deck's 60",
            id="q-cut-part-year",
        ),
        pytest.param(
            120, "Post-study changed to 120 months from the deck's 60", id="q-added"
        ),
        pytest.param(
            66,
            "Post-study changed to 66 months from the deck's 60",
            id="q-added-part-year",
        ),
    ],
)
def test_post_study_summary_states_both_lengths(
    post_study_months: int, title: str
) -> None:
    found = post_study_changed_diagnostic(_horizon(None, post_study_months), None)

    assert found.code == POST_STUDY_CODE
    assert found.severity is Severity.INFO
    assert found.category == "Study horizon"
    assert found.title == title
    assert found.summary == POST_STUDY_SUMMARIES[post_study_months]
    assert found.table is None
    assert found.remediation is None


@pytest.mark.parametrize(
    ("study_months", "post_study_months", "codes", "last_starts"),
    [
        pytest.param(
            36,
            None,
            ["study-horizon-shortened"],
            "The study ends in 2029-07 instead of 2030-12",
            id="n-only",
        ),
        pytest.param(
            None,
            24,
            [POST_STUDY_CODE],
            "The case ends in 2032-12 instead of 2035-12",
            id="q-only",
        ),
        pytest.param(
            36,
            24,
            ["study-horizon-shortened", POST_STUDY_CODE],
            "The case ends in 2031-07 instead of 2035-12",
            id="both",
        ),
    ],
)
def test_horizon_summaries_follow_the_options(
    study_months: int | None,
    post_study_months: int | None,
    codes: list[str],
    last_starts: str,
) -> None:
    found = horizon_summaries(_horizon(study_months, post_study_months), None)

    assert [d.code for d in found] == codes
    assert found[-1].summary.startswith(last_starts)


def test_counts_go_to_the_shortened_summary_when_both_options_are_given() -> None:
    shortened, post_study = horizon_summaries(_horizon(36, 24), {"expt.dat": 3})

    assert shortened.summary.endswith(
        " Changes dated from 2029-08 on that the case leaves out: 3 in expt.dat."
    )
    assert "Changes dated" not in post_study.summary


def test_counts_go_to_the_post_study_summary_on_a_full_study() -> None:
    [found] = horizon_summaries(_horizon(None, 24), {"expt.dat": 3})

    assert found.summary.endswith(
        " Changes dated from 2033-01 on that the case leaves out: 3 in expt.dat."
    )


@pytest.mark.parametrize(
    ("study_months", "post_study_months", "ending"),
    [
        pytest.param(
            None,
            24,
            " Changes dated from 2033-01 on that the case leaves out: 2 in expt.dat.",
            id="cut-months",
        ),
        pytest.param(
            None,
            18,
            " Changes dated from 2032-07 on that the case leaves out: 3 in expt.dat.",
            id="cut-part-year",
        ),
        pytest.param(
            36,
            None,
            " Changes dated from 2029-08 on that the case leaves out: 3 in expt.dat.",
            id="shortened",
        ),
    ],
)
def test_counts_only_the_changes_the_case_leaves_out(
    tmp_path: Path, study_months: int | None, post_study_months: int | None, ending: str
) -> None:
    reader = _dated_reader("expansoes", "codigo_usina", "data_inicio", rows=CUT_DATED)
    case = _case(
        tmp_path,
        {"expt": reader},
        horizon=_horizon(study_months, post_study_months),
    )

    [diagnostic] = transition_diagnostics(case)

    assert diagnostic.summary.endswith(ending)


@pytest.mark.parametrize(
    "post_study_months",
    [pytest.param(120, id="added-months"), pytest.param(66, id="added-part-year")],
)
def test_added_months_read_no_dated_file(post_study_months: int) -> None:
    bare = cast(
        "NewaveCase", SimpleNamespace(horizon=_horizon(None, post_study_months))
    )

    assert [d.code for d in transition_diagnostics(bare)] == [POST_STUDY_CODE]


def test_cut_months_overlay_lists_the_left_out_entries(tmp_path: Path) -> None:
    deck = write_cut_months_overlay(tmp_path / "deck")
    case = NewaveCase.from_directory(deck, post_study_months=12)

    summary, found = transition_diagnostics(case)

    assert summary.summary == (
        "The case ends in 2031-12 instead of 2035-12, as --post-study-months 12 "
        "asks: it has 12 post-study months where the deck has 60. The policy and "
        "the results differ from the NEWAVE run of this deck in every stage, "
        "most of all in the last study years. Changes dated from 2032-01 on "
        "that the case leaves out: 2 in expt.dat, 4 in exph.dat."
    )
    assert found.code == DORMANT_CODE
    assert found.severity is Severity.INFO
    assert (
        found.title
        == "Deck entries left out of operation by the shorter post-study (4)"
    )
    assert found.summary == CUT_DORMANT_SUMMARY
    assert found.remediation is None
    assert _rows(found) == [
        ["491", "CAMPO GRANDE", "POTEF capacity", "2032-01"],
        ["9", "JAGUARA", "1 exph.dat machine", "2032-03"],
        ["96", "FOZ DO PRATA", "Filling in progress", "2032-04"],
        ["260", "ESTRELA", "Filling not started", "2032-07"],
    ]


def test_post_study_mini_deck_reports_the_summary_once(
    newave_mini_deck: Path, tmp_path: Path
) -> None:
    report = convert_newave_case(
        newave_mini_deck, tmp_path / "case", post_study_months=24
    )

    assert not _dormant(report.diagnostics)
    assert not [d for d in report.diagnostics if d.code == "study-horizon-shortened"]

    [found] = [d for d in report.diagnostics if d.code == POST_STUDY_CODE]

    assert found.severity is Severity.INFO
    assert found.category == "Study horizon"
    assert found.title == "Post-study changed to 24 months from the deck's 60"
    assert found.table is None
    assert found.remediation is None
    assert found.summary == POST_STUDY_SUMMARIES[24]
