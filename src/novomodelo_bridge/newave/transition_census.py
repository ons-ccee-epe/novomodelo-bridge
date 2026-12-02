"""The summary a shortened study reports in one INFO diagnostic, with the dated
changes each input file loses to the shortening."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING

import pandas as pd

from novomodelo_bridge.core.diagnostics import Diagnostic, Severity, counted
from novomodelo_bridge.core.pandas_utils import as_frame
from novomodelo_bridge.newave.converters.hydro.overrides import TEMPORAL_OVERRIDE_TYPES
from novomodelo_bridge.newave.horizon import POST_STUDY_YEAR, StudyHorizon

if TYPE_CHECKING:
    from pathlib import Path

    from novomodelo_bridge.newave.case import NewaveCase

type _Start = tuple[object, int, int]
"""A change's entity, year and month."""


def _read[T](read: Callable[[], T]) -> T | None:
    # A file the census cannot read is its converter's to report.
    try:
        return read()
    except Exception:
        return None


def _dated(table: object, entity: str, *columns: str) -> list[_Start] | None:
    """Each row's entity and the first date among *columns* it has; a row with
    no date is left out. ``None`` when *table* is not a frame."""
    frame = as_frame(table)
    if frame is None:
        return None
    starts: list[_Start] = []
    for code, *dates in frame[[entity, *columns]].itertuples(index=False):
        date = next((d for d in dates if not pd.isna(d)), None)
        if date is not None and not pd.isna(code):
            starts.append((code, date.year, date.month))
    return starts


def _re_dat_starts(table: object) -> list[_Start] | None:
    frame = as_frame(table)
    if frame is None:
        return None
    dated = frame[["conjunto", "ano_inicio", "mes_inicio"]].dropna()
    return [
        (code, int(year), int(month))
        for code, year, month in dated.itertuples(index=False)
    ]


def _modif_starts(case: NewaveCase) -> list[_Start] | None:
    modif = case.modif
    if modif is None:
        return None
    usinas = as_frame(modif.usina(df=True))
    if usinas is None:
        return None
    declared = {int(code) for code in case.hydro_plants["codigo_usina"]}
    starts: list[_Start] = []
    for code in {int(code) for code in usinas["codigo"].dropna()} & declared:
        for record in modif.modificacoes_usina(code) or []:
            start = getattr(record, "data_inicio", None)
            if type(record).__name__ in TEMPORAL_OVERRIDE_TYPES and start is not None:
                starts.append((code, start.year, start.month))
    return starts


def _electric_starts(case: NewaveCase) -> list[_Start] | None:
    restricoes = case.restricao_eletrica
    if restricoes is None:
        return None
    return _dated(
        restricoes.re_lim_form_per(df=True), "codigo_restricao", "data_inicio"
    )


def _after_transition(horizon: StudyHorizon, starts: Iterable[_Start]) -> int:
    return len(
        {
            (entity, year, month)
            for entity, year, month in starts
            if year != POST_STUDY_YEAR
            and horizon.after_transition(horizon.stage_of(year, month))
        }
    )


def _counts(case: NewaveCase, horizon: StudyHorizon) -> dict[str, int]:
    """The changes dated from the transition on in each dated input file the
    conversion reads, by file name; a file the census cannot read is left out."""
    files = case.files
    counts: dict[str, int] = {}

    def count(
        path: Path | None,
        read: Callable[[], list[_Start] | None],
        on: Callable[[], bool] = lambda: True,
    ) -> None:
        if path is None or not on():
            return
        starts = _read(read)
        if starts is not None:
            counts[path.name.lower()] = _after_transition(horizon, starts)

    count(
        files.expt,
        lambda: _dated(
            getattr(case.expt, "expansoes", None), "codigo_usina", "data_inicio"
        ),
    )
    count(
        files.manutt,
        lambda: _dated(
            getattr(case.manutt, "manutencoes", None), "codigo_usina", "data_inicio"
        ),
    )
    count(
        files.exph,
        lambda: _dated(
            getattr(case.exph, "expansoes", None),
            "codigo_usina",
            "data_inicio_enchimento",
            "data_entrada_operacao",
        ),
    )
    count(files.modif, lambda: _modif_starts(case))
    count(
        files.clast,
        lambda: _dated(
            getattr(case.clast, "modificacoes", None), "codigo_usina", "data_inicio"
        ),
    )
    count(
        files.ghmin,
        lambda: _dated(getattr(case.ghmin, "geracoes", None), "codigo_usina", "data"),
        lambda: case.switches.ghmin.on,
    )
    count(
        files.re_dat,
        lambda: _re_dat_starts(getattr(case.re_dat, "restricoes", None)),
        lambda: case.switches.re_dat.on,
    )
    count(
        files.agrint,
        lambda: _dated(
            getattr(case.agrint, "limites_agrupamentos", None),
            "agrupamento",
            "data_inicio",
        ),
        lambda: case.switches.agrint.on,
    )
    count(
        files.restricao_eletrica,
        lambda: _electric_starts(case),
        lambda: case.switches.restricao_eletrica.on,
    )
    return counts


def _year_month(horizon: StudyHorizon, stage_id: int) -> str:
    year, month = horizon.year_month(stage_id)
    return f"{year:04d}-{month:02d}"


def shortened_horizon_diagnostic(
    horizon: StudyHorizon, counts: Mapping[str, int] | None
) -> Diagnostic:
    """The INFO diagnostic for a study cut below the deck's study months.

    *counts* gives, by file name, the changes dated from the transition on that
    the case leaves out; the summary lists the positive ones, and none when
    *counts* is ``None``.
    """
    study, deck = horizon.study_months, horizon.deck_study_months
    end = _year_month(horizon, study - 1)
    transition = _year_month(horizon, study)
    summary = (
        f"The study ends in {end} instead of {_year_month(horizon, deck - 1)}, "
        f"as --study-months {study} asks, and the post-study years start in "
        f"{transition}. The case leaves out the deck's last "
        f"{counted(deck - study, 'study month')} and ignores its POS records: "
        "each post-study month takes its values from the same month of the last "
        f"12 study months, or holds those of {end}. The policy and the results "
        "differ from the NEWAVE run of this deck in every stage, most of all "
        f"from {transition} on."
    )
    lost = [f"{n} in {name}" for name, n in (counts or {}).items() if n > 0]
    if lost:
        summary += (
            f" Changes dated from {transition} on that the case leaves out: "
            f"{', '.join(lost)}."
        )
    return Diagnostic(
        code="study-horizon-shortened",
        severity=Severity.INFO,
        category="Study horizon",
        title=f"Study shortened to {study} of the deck's {deck} months",
        summary=summary,
    )


def transition_diagnostics(case: NewaveCase) -> list[Diagnostic]:
    """The summary of a study shortened by ``--study-months``, with the dated
    changes each input file loses; none when the study is not shortened, and
    then nothing else of *case* is read."""
    horizon = case.horizon
    if not horizon.is_shortened:
        return []
    return [shortened_horizon_diagnostic(horizon, _counts(case, horizon))]
