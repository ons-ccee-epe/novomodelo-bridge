"""Tests for the summary a shortened study reports in one INFO diagnostic.

Tier-1 for the stand-in cases; the two conversions run the mini deck without
novomodelo.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from inewave.newave import Dger

from novomodelo_bridge.core.diagnostics import Severity, collect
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
from tests.conftest import make_case, make_nw_files, modif_mock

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
