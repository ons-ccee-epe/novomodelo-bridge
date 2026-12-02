"""The INFO diagnostics a horizon that differs from the deck's reports: one
summary per option, with the dated changes each input file loses, and the table
of the entries the deck brings into operation in the stages the case leaves
out."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from itertools import chain
from operator import itemgetter
from typing import TYPE_CHECKING

import pandas as pd

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    counted,
)
from novomodelo_bridge.core.pandas_utils import as_frame, require_frame
from novomodelo_bridge.newave.converters.hydro.overrides import TEMPORAL_OVERRIDE_TYPES
from novomodelo_bridge.newave.filling import exph_machine_stages, filling_schedule
from novomodelo_bridge.newave.horizon import POST_STUDY_YEAR, StudyHorizon
from novomodelo_bridge.newave.plants import filling_hydro_codes

if TYPE_CHECKING:
    from pathlib import Path

    from novomodelo_bridge.newave.case import NewaveCase

type _Start = tuple[object, int, int]
"""A change's entity, year and month."""

type _Dormant = tuple[int, str, str, str]
"""A dormant entry's stage of entry into operation, code, name and kind of entry."""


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


def _pumping_starts(case: NewaveCase) -> list[_Start] | None:
    reader = case.estacao_bombeamento
    if reader is None:
        return None
    return _dated(
        reader.estacao_bombeamento_limites_periodo_patamar(df=True),
        "codigo_estacao",
        "data_inicio",
    )


def _left_out(horizon: StudyHorizon, starts: Iterable[_Start]) -> int:
    return len(
        {
            (entity, year, month)
            for entity, year, month in starts
            if year != POST_STUDY_YEAR
            and horizon.left_out(horizon.stage_of(year, month))
        }
    )


def _expansions(path: Path | None, reader: Callable[[], object]) -> pd.DataFrame | None:
    if path is None:
        return None
    return _read(lambda: as_frame(getattr(reader(), "expansoes", None)))


def _counts(
    case: NewaveCase,
    horizon: StudyHorizon,
    expt: pd.DataFrame | None,
    exph: pd.DataFrame | None,
) -> dict[str, int]:
    """The changes dated in the deck stages the case leaves out in each dated input
    file the conversion reads, by file name; a file the census cannot read is left
    out. *expt* and *exph* are the frames of ``expt.dat`` and ``exph.dat`` the census
    has already read."""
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
            counts[path.name.lower()] = _left_out(horizon, starts)

    count(files.expt, lambda: _dated(expt, "codigo_usina", "data_inicio"))
    count(
        files.manutt,
        lambda: _dated(
            getattr(case.manutt, "manutencoes", None), "codigo_usina", "data_inicio"
        ),
    )
    count(
        files.exph,
        lambda: _dated(
            exph,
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
    count(
        files.estacao_bombeamento,
        lambda: _pumping_starts(case),
        lambda: case.switches.bombeamento.on,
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


def post_study_changed_diagnostic(
    horizon: StudyHorizon, counts: Mapping[str, int] | None
) -> Diagnostic:
    """The INFO diagnostic for a post-study of other months than the deck's.

    *counts* gives, by file name, the changes dated from the cutoff on that the
    case leaves out; the summary lists the positive ones, and none when *counts*
    is ``None``.
    """
    months, deck = horizon.pos_months, horizon.deck_pos_months
    end = _year_month(horizon, horizon.total_stages - 1)
    deck_end = _year_month(horizon, horizon.deck_total_stages - 1)
    summary = (
        f"The case ends in {end} instead of {deck_end}, as --post-study-months "
        f"{months} asks: it has {counted(months, 'post-study month')} where the "
        f"deck has {deck}."
    )
    if months == 0:
        summary += (
            " With no post-study, stored water has no value at the case's end, "
            "so the case draws the reservoirs down in the last study months."
        )
    elif months > deck:
        summary += (
            " The added months repeat the post-study values month by month, and "
            "nothing the deck dates from "
            f"{_year_month(horizon, horizon.deck_total_stages)} on enters the case."
        )
    summary += (
        " The policy and the results differ from the NEWAVE run of this deck in "
        "every stage, most of all in the last study years."
    )
    lost = [f"{n} in {name}" for name, n in (counts or {}).items() if n > 0]
    if lost:
        summary += (
            f" Changes dated from {_year_month(horizon, horizon.cutoff_stage)} on "
            f"that the case leaves out: {', '.join(lost)}."
        )
    return Diagnostic(
        code="study-horizon-post-study-changed",
        severity=Severity.INFO,
        category="Study horizon",
        title=f"Post-study changed to {counted(months, 'month')} from the deck's {deck}",
        summary=summary,
    )


def horizon_summaries(
    horizon: StudyHorizon, counts: Mapping[str, int] | None
) -> list[Diagnostic]:
    """The summary of each option that resizes *horizon*, the shortened study's
    first. *counts* goes to the shortened summary when there is one, else to the
    post-study summary, so a count appears once."""
    summaries: list[Diagnostic] = []
    if horizon.is_shortened:
        summaries.append(shortened_horizon_diagnostic(horizon, counts))
    if horizon.post_study_changed:
        summaries.append(
            post_study_changed_diagnostic(
                horizon, None if horizon.is_shortened else counts
            )
        )
    return summaries


def _names(frame: pd.DataFrame, code: str, name: str) -> dict[int, str]:
    return {int(c): str(n).strip() for c, n in zip(frame[code], frame[name])}


def _submarket_names(case: NewaveCase) -> dict[int, str]:
    deficit = require_frame(
        case.sistema.custo_deficit, "submarket table in sistema.dat"
    )
    return _names(deficit, "codigo_submercado", "nome_submercado")


def _stages_by_code(
    horizon: StudyHorizon, frame: pd.DataFrame, date: str
) -> dict[int, list[int]]:
    """The stages of each plant's *date* column; a year-9999 date is left out."""
    stages: dict[int, list[int]] = {}
    for code, when in zip(frame["codigo_usina"], frame[date]):
        if not pd.isna(when) and when.year != POST_STUDY_YEAR:
            stage = horizon.stage_of(when.year, when.month)
            stages.setdefault(int(code), []).append(stage)
    return stages


def _first_left_out(horizon: StudyHorizon, stages: Iterable[int]) -> int | None:
    """The first of *stages* when it is in the deck stages the case leaves out: an
    entry with an earlier stage already operates."""
    first = min(stages, default=None)
    return first if first is not None and horizon.left_out(first) else None


def _new_groups(
    horizon: StudyHorizon, table: object, keys: tuple[str, str]
) -> dict[tuple[int, int], int]:
    """The first stage each group of *table* is positive, for a group positive
    only in the deck stages the case leaves out. *table* holds the ``data`` and
    ``valor`` of each row beside its *keys*."""
    frame = as_frame(table)
    if frame is None:
        return {}
    positive: dict[tuple[int, int], list[int]] = {}
    for one, other, when, value in frame[[*keys, "data", "valor"]].itertuples(
        index=False
    ):
        if value > 0:
            stage = horizon.stage_of(when.year, when.month)
            if 0 <= stage < horizon.deck_total_stages:
                positive.setdefault((int(one), int(other)), []).append(stage)
    first = {
        group: _first_left_out(horizon, stages) for group, stages in positive.items()
    }
    return {group: stage for group, stage in first.items() if stage is not None}


def _hydro_rows(
    case: NewaveCase, horizon: StudyHorizon, exph: pd.DataFrame | None
) -> list[_Dormant]:
    """The filling plants whose entry into operation is dated in the deck stages
    the case leaves out."""
    if exph is None:
        return []
    hydro = case.hydro_plants
    names = _names(hydro, "codigo_usina", "nome_usina")
    rows: list[_Dormant] = []
    for code in sorted(filling_hydro_codes(hydro, exph)):
        filling = exph.loc[
            (exph["codigo_usina"] == code) & exph["data_inicio_enchimento"].notna()
        ].iloc[0]
        start = filling["data_inicio_enchimento"]
        start_stage, entry_stage = filling_schedule(
            start.year,
            start.month,
            int(filling["duracao_enchimento"]),
            horizon.start_year,
            horizon.start_month,
        )
        if not horizon.left_out(entry_stage):
            continue
        if start_stage == entry_stage:
            entry = "New plant"
        elif horizon.left_out(start_stage):
            entry = "Filling not started"
        else:
            entry = "Filling in progress"
        rows.append((entry_stage, str(code), names[code], entry))
    return rows


def _machine_rows(
    case: NewaveCase,
    horizon: StudyHorizon,
    exph: pd.DataFrame | None,
    listed: set[str],
) -> list[_Dormant]:
    """The plants of *exph* that lose machines to the stages the case leaves out and
    are not among the *listed* codes."""
    if exph is None:
        return []
    names = _names(case.hydro_plants, "codigo_usina", "nome_usina")
    rows: list[_Dormant] = []
    stages = _stages_by_code(horizon, exph, "data_entrada_operacao")
    for code, entered in sorted(stages.items()):
        dropped = sum(
            horizon.left_out(stage)
            for _, stage in exph_machine_stages(exph, code, horizon)
        )
        later = [stage for stage in entered if horizon.left_out(stage)]
        if dropped and later and str(code) not in listed:
            entry = counted(dropped, "exph.dat machine")
            rows.append((min(later), str(code), names.get(code, ""), entry))
    return rows


def _potef_rows(
    case: NewaveCase, horizon: StudyHorizon, expt: pd.DataFrame | None
) -> list[_Dormant]:
    """The EE and NE thermals whose POTEF capacity starts only in the deck stages
    the case leaves out."""
    if expt is None:
        return []
    thermal = case.thermal_plants
    names = _names(thermal, "codigo_usina", "nome_usina")
    nullified = {
        int(code)
        for code, status in zip(thermal["codigo_usina"], thermal["usina_existente"])
        if str(status).strip() in ("EE", "NE")
    }
    potef = expt[(expt["tipo"] == "POTEF") & (expt["modificacao"] > 0)]
    stages = _stages_by_code(horizon, potef, "data_inicio")
    rows: list[_Dormant] = []
    for code in sorted(nullified & stages.keys()):
        first = _first_left_out(horizon, stages[code])
        if first is not None:
            rows.append((first, str(code), names[code], "POTEF capacity"))
    return rows


def _non_simulated_rows(case: NewaveCase, horizon: StudyHorizon) -> list[_Dormant]:
    names = _submarket_names(case)
    new = _new_groups(
        horizon,
        case.sistema.geracao_usinas_nao_simuladas,
        ("codigo_submercado", "indice_bloco"),
    )
    return [
        (
            stage,
            str(submarket),
            names.get(submarket, ""),
            f"Non-simulated generation, block {block}",
        )
        for (submarket, block), stage in sorted(new.items())
    ]


def _interchange_rows(case: NewaveCase, horizon: StudyHorizon) -> list[_Dormant]:
    names = _submarket_names(case)
    new = _new_groups(
        horizon, case.interchange_limits, ("submercado_de", "submercado_para")
    )
    return [
        (
            stage,
            f"{origin}-{target}",
            f"{names.get(origin, '')}-{names.get(target, '')}",
            "New interchange",
        )
        for (origin, target), stage in sorted(new.items())
    ]


def _dormant_rows(
    case: NewaveCase,
    horizon: StudyHorizon,
    expt: pd.DataFrame | None,
    exph: pd.DataFrame | None,
) -> list[_Dormant]:
    """The entries the deck brings in during the stages the case leaves out, by stage
    of entry into operation, then by kind, then by code; a kind the census cannot
    read has none."""
    hydro = _read(lambda: _hydro_rows(case, horizon, exph)) or []
    listed = {code for _, code, _, _ in hydro}
    kinds = [
        hydro,
        _read(lambda: _machine_rows(case, horizon, exph, listed)) or [],
        _read(lambda: _potef_rows(case, horizon, expt)) or [],
        _read(lambda: _non_simulated_rows(case, horizon)) or [],
        _read(lambda: _interchange_rows(case, horizon)) or [],
    ]
    return sorted(chain.from_iterable(kinds), key=itemgetter(0))


def _dormant_entries_diagnostic(
    horizon: StudyHorizon, rows: list[_Dormant]
) -> Diagnostic:
    if horizon.is_shortened:
        option = f"--study-months {horizon.study_months} ends the study"
        counted_in = "study"
    else:
        option = f"--post-study-months {horizon.pos_months} ends the case"
        counted_in = "post-study"
    summary = (
        f"From {_year_month(horizon, horizon.cutoff_stage)} on the deck brings the "
        f"listed entries into operation, but {option} before then, so the case "
        "never operates them: new plants and fillings stay out of operation to "
        "the end of the horizon, and the listed exph.dat machines, POTEF "
        "capacity, non-simulated generation and interchanges stay at zero. The "
        "NEWAVE run operates them from the month listed, so its results differ. "
        "Dated changes to entries that already operate are only counted in the "
        f"{counted_in} summary."
    )
    return Diagnostic(
        code="study-horizon-dormant-entries",
        severity=Severity.INFO,
        category="Study horizon",
        title=(
            f"Deck entries left out of operation by the shortened study ({len(rows)})"
            if horizon.is_shortened
            else f"Deck entries left out of operation by the shorter post-study ({len(rows)})"
        ),
        summary=summary,
        table=DiagnosticTable(
            columns=["Code", "Name", "Entry", "Operates from"],
            rows=[
                [code, name, entry, _year_month(horizon, stage)]
                for stage, code, name, entry in rows
            ],
            justify=["right", "left", "left", "left"],
        ),
    )


def transition_diagnostics(case: NewaveCase) -> list[Diagnostic]:
    """The summaries of a horizon resized by ``--study-months`` or
    ``--post-study-months``, with the dated changes each input file loses to the
    deck stages the case leaves out, then one table of the entries the deck
    brings into operation in them when it has any. None when the horizon is the
    deck's; no dated file is read when the case leaves out no deck stage.
    """
    horizon = case.horizon
    if not horizon.differs_from_deck:
        return []
    if not horizon.leaves_out_deck_stages:
        return horizon_summaries(horizon, None)
    files = case.files
    expt = _expansions(files.expt, lambda: case.expt)
    exph = _expansions(files.exph, lambda: case.exph)
    diagnostics = horizon_summaries(horizon, _counts(case, horizon, expt, exph))
    rows = _dormant_rows(case, horizon, expt, exph)
    if rows:
        diagnostics.append(_dormant_entries_diagnostic(horizon, rows))
    return diagnostics
