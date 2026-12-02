"""Temporal data converter: maps the source model study horizon configuration to Novomodelo
JSON.

Converts ``dger.dat`` and ``patamar.dat`` into the ``stages.json`` and
``config.json`` formats expected by the Novomodelo solver.
"""

from __future__ import annotations

import calendar
import logging
import math
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, NamedTuple

import pandas as pd
from inewave.newave import Dger

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    counted,
    emit,
)
from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.core.penalties import (
    INFLOW_NON_NEGATIVITY_METHOD,
    INFLOW_RESIDUAL_DISTRIBUTION,
)
from novomodelo_bridge.core.run_config import SIMULATION_CUT_SET
from novomodelo_bridge.core.season_calendar import (
    block_names,
    monthly_season_definitions,
)
from novomodelo_bridge.newave.case import NewaveCase, hydro_plant_table
from novomodelo_bridge.newave.horizon import (
    POST_STUDY_YEAR,
    stage_dates_for,
    study_start,
)
from novomodelo_bridge.newave.id_map import NewaveIdMap
from novomodelo_bridge.novomodelo import schemas as novomodelo_schemas

if TYPE_CHECKING:
    import pyarrow as pa

logger = logging.getLogger(__name__)


def _month_start_date(year: int, month: int) -> date:
    """Return the first day of the given calendar month."""
    return date(year, month, 1)


def _month_end_date(year: int, month: int) -> date:
    """Return the first day of the *following* month (exclusive end date)."""
    if month == 12:
        return date(year + 1, 1, 1)
    return date(year, month + 1, 1)


def _month_hours(year: int, month: int) -> float:
    """Total number of hours in the given calendar month."""
    days_in_month = calendar.monthrange(year, month)[1]
    return float(days_in_month * 24)


def block_fractions(case: NewaveCase) -> list[tuple[float, ...]]:
    """Each stage's block durations as fractions of its month, study and
    post-study stages in order.

    ``patamar.dat`` lists the study years; a later year repeats the last listed
    year, and a block with no duration takes an equal share, with a warning. On a
    resized horizon the rows dated at or after the cutoff are left out. A shortened
    study also leaves out the year-9999 post-study rows, and its post-study stages
    repeat the stage :meth:`StudyHorizon.post_study_source_stage` names.
    """
    horizon = case.horizon
    df_pat = case.patamar.duracao_mensal_patamares
    num_patamares: int = case.patamar.numero_patamares or 1
    lookup: dict[tuple[int, int, int], float] = {}
    last_year: int | None = None
    if df_pat is not None and not df_pat.empty:
        for _, row in df_pat.iterrows():
            cal_year = int(row["data"].year)
            cal_month = int(row["data"].month)
            # Year-9999 rows survive a post-study length change; only a shortened
            # study ignores them.
            if horizon.after_cutoff(horizon.stage_of(cal_year, cal_month)) and (
                cal_year != POST_STUDY_YEAR or horizon.is_shortened
            ):
                continue
            lookup[(cal_year, cal_month, int(row["patamar"]))] = float(row["valor"])
            if last_year is None or cal_year > last_year:
                last_year = cal_year

    fractions: list[tuple[float, ...]] = []
    missing: list[list[object]] = []
    for stage_id, stage_date in enumerate(stage_dates_for(horizon)):
        if horizon.after_transition(stage_id):
            source = horizon.post_study_source_stage(stage_id, seasonalize=True)
            assert source is not None  # None only below the 12-stage study-months floor
            fractions.append(fractions[source])
            continue
        year, month = stage_date.year, stage_date.month
        stage: list[float] = []
        for pat_idx in range(1, num_patamares + 1):
            fraction = lookup.get((year, month, pat_idx))
            if fraction is None and last_year is not None:
                fraction = lookup.get((last_year, month, pat_idx))
            if fraction is None:
                fraction = 1.0 / num_patamares
                missing.append(
                    [stage_id, f"{year}-{month:02d}", pat_idx - 1, round(fraction, 4)]
                )
            stage.append(fraction)
        fractions.append(tuple(stage))
    if missing:
        emit(
            Diagnostic(
                code="patamar-duration-missing",
                severity=Severity.WARNING,
                category="Load blocks",
                title=f"Load blocks without a duration ({len(missing)})",
                summary=(
                    "patamar.dat gives no duration for the listed load blocks, "
                    "so the case gives each an equal share of its month, and "
                    "the hours that weight their load and generation differ "
                    "from NEWAVE's."
                ),
                table=DiagnosticTable(
                    columns=["Stage", "Month", "Block", "Share used"],
                    rows=missing,
                    caption="Stage and block ids are 0-based.",
                ),
                remediation=(
                    "Give each listed month and block its duration in patamar.dat."
                ),
            ),
            logger=logger,
        )
    return fractions


def _cvar_percent_overrides(
    df: pd.DataFrame | None, fallback: float
) -> dict[tuple[int, int], float]:
    """``{(year, month): fraction}`` for the study rows of a ``cvar.dat`` table.

    A zero percentage falls back to *fallback*, the ``valores_constantes`` value.
    """
    overrides: dict[tuple[int, int], float] = {}
    if df is not None and not df.empty:
        for _, row in df.iterrows():
            y = int(row["data"].year)
            m = int(row["data"].month)
            if y < 9000:  # skip post-study sentinel rows (year 9999)
                val = float(row["valor"])
                overrides[(y, m)] = val / 100.0 if val != 0.0 else fallback
    return overrides


@dataclass(frozen=True)
class _RiskMeasurePolicy:
    """The ``dger.cvar`` mode and the ``cvar.dat`` values it selects."""

    deterministic: bool
    dger_cvar: int
    constant: dict | None = None
    const_alpha: float = 0.0
    const_lambda: float = 0.0
    alpha_override: dict[tuple[int, int], float] = field(default_factory=dict)
    lambda_override: dict[tuple[int, int], float] = field(default_factory=dict)

    def log_mode(self) -> None:
        """Announce the chosen mode, so the conversion log shows the
        cvar/expectation switch without inspecting ``stages.json``."""
        if self.deterministic:
            logger.info(
                "Risk measure: forcing 'expectation' on every stage "
                "(deterministic mode active — single inflow path, no CVaR tail)."
            )
        elif self.dger_cvar == 0:
            logger.info("Risk measure: 'expectation' on every stage (dger.cvar=0).")
        elif self.dger_cvar == 1 and self.constant is not None:
            cvar_p = self.constant["cvar"]
            logger.info(
                "Risk measure: constant CVaR(alpha=%.4f, lambda=%.4f) on every "
                "stage (dger.cvar=1, cvar.dat::valores_constantes).",
                cvar_p["alpha"],
                cvar_p["lambda"],
            )
        elif self.dger_cvar == 2:
            logger.info(
                "Risk measure: per-stage CVaR with constant fallback "
                "alpha=%.4f, lambda=%.4f (dger.cvar=2, "
                "cvar.dat::alfa_variavel + lambda_variavel).",
                self.const_alpha,
                self.const_lambda,
            )

    def for_month(self, year: int, month: int) -> str | dict:
        """The ``risk_measure`` of the stage in calendar *year*/*month*.

        Deterministic mode overrides all: a single inflow path has no tail for
        CVaR to penalise, so expectation is correct.
        """
        if self.deterministic or self.dger_cvar == 0:
            return "expectation"
        if self.dger_cvar == 1 and self.constant is not None:
            return self.constant
        if self.dger_cvar == 2:
            a = self.alpha_override.get((year, month), self.const_alpha)
            lbd = self.lambda_override.get((year, month), self.const_lambda)
            return {"cvar": {"alpha": a, "lambda": lbd}}
        # Defensive: should only fire if dger.cvar ∈ {1, 2} but cvar.dat
        # was missing (``_resolve_risk_measure_policy`` downgrades to
        # dger_cvar=0 and warns, so we shouldn't reach here in practice).
        return "expectation"


def _resolve_risk_measure_policy(
    case: NewaveCase, dger: Dger, deterministic: bool
) -> _RiskMeasurePolicy:
    """Read the CVaR configuration from ``dger.dat`` and ``cvar.dat``.

    ``dger.cvar`` 0 (or None) selects expectation, 1 one constant CVaR from
    ``cvar.dat::valores_constantes`` on every stage, 2 a per-stage CVaR from
    ``cvar.dat::alfa_variavel``/``lambda_variavel`` falling back to the
    constant values.
    """
    _raw_cvar = getattr(dger, "cvar", None)
    dger_cvar: int = int(_raw_cvar) if isinstance(_raw_cvar, int) else 0

    if dger_cvar in (1, 2) and case.cvar is not None:
        cvar_file = case.cvar
        const_values: list[float] = cvar_file.valores_constantes or [0.0, 0.0]
        const_alpha = const_values[0] / 100.0
        const_lambda = const_values[1] / 100.0
        if dger_cvar == 1:
            return _RiskMeasurePolicy(
                deterministic,
                dger_cvar,
                constant={"cvar": {"alpha": const_alpha, "lambda": const_lambda}},
                const_alpha=const_alpha,
                const_lambda=const_lambda,
            )
        df_alpha = cvar_file.alfa_variavel
        df_lambda = cvar_file.lambda_variavel
        return _RiskMeasurePolicy(
            deterministic,
            dger_cvar,
            const_alpha=const_alpha,
            const_lambda=const_lambda,
            alpha_override=_cvar_percent_overrides(df_alpha, const_alpha),
            lambda_override=_cvar_percent_overrides(df_lambda, const_lambda),
        )
    if dger_cvar in (1, 2) and case.cvar is None:
        emit(
            Diagnostic(
                code="cvar-file-absent",
                severity=Severity.WARNING,
                category="Risk",
                title="CVaR switched on without cvar.dat",
                summary=(
                    "dger.dat switches CVaR on, but the deck has no cvar.dat "
                    "giving its α and λ, so the case is risk-neutral on every "
                    "stage and its policy differs from NEWAVE's."
                ),
                remediation="Add cvar.dat to the deck, or switch CVaR off in dger.dat.",
            ),
            logger=logger,
        )
        return _RiskMeasurePolicy(deterministic, 0)
    return _RiskMeasurePolicy(deterministic, dger_cvar)


def _study_stage(
    stage_id: int,
    year: int,
    month: int,
    fractions: tuple[float, ...],
    names: list[str],
    *,
    num_openings: int,
    risk_measure: str | dict,
    deterministic: bool,
) -> dict:
    """The ``stages.json`` entry of study or post-study stage *stage_id*."""
    total_hours = _month_hours(year, month)
    blocks = [
        {"id": block, "name": names[block], "hours": fraction * total_hours}
        for block, fraction in enumerate(fractions)
    ]
    stage_entry: dict = {
        "id": stage_id,
        "start_date": _month_start_date(year, month).isoformat(),
        "end_date": _month_end_date(year, month).isoformat(),
        "season_id": month - 1,  # 0-based: Jan=0, ..., Dec=11
        "blocks": blocks,
        "num_openings": num_openings,
        "risk_measure": risk_measure,
        "state_variables": {
            "storage": True,
            # Inflow lags add no information in deterministic mode — every
            # stage already sees a single fixed historical residual — so
            # drop them to keep the LP smaller.
            "inflow_lags": not deterministic,
        },
    }
    if deterministic:
        # The source model's deterministic mode: each stage samples its inflow
        # residual directly from the (single) historical scenario instead of drawing
        # from the synthetic PAR(p) distribution.
        stage_entry["sampling_method"] = "historical_residuals"
    return stage_entry


def _pre_study_stages(
    start_year: int, start_month: int, num_anos_pre: int
) -> list[dict]:
    """The pre-study stages (ids ``-N .. -1``) of the *num_anos_pre* years before
    the study start."""
    pre_study_stages: list[dict] = []
    if num_anos_pre > 0:
        num_pre_months = num_anos_pre * 12
        pre_year = start_year
        pre_month = start_month
        # Walk backwards num_pre_months months from the study start.
        pre_dates: list[tuple[int, int]] = []
        for _ in range(num_pre_months):
            pre_month -= 1
            if pre_month < 1:
                pre_month = 12
                pre_year -= 1
            pre_dates.append((pre_year, pre_month))

        # pre_dates is in reverse order; reverse it so IDs go -N..-1.
        pre_dates.reverse()

        for offset, (py, pm) in enumerate(pre_dates):
            pre_id = -(num_pre_months - offset)
            pre_study_stages.append(
                {
                    "id": pre_id,
                    "start_date": _month_start_date(py, pm).isoformat(),
                    "end_date": _month_end_date(py, pm).isoformat(),
                    "season_id": pm - 1,  # 0-based calendar month index
                }
            )
    return pre_study_stages


def convert_stages(case: NewaveCase, id_map: NewaveIdMap) -> dict:
    """Convert the source model temporal configuration to a Novomodelo ``stages.json`` dict.

    Reads ``dger.dat`` and ``patamar.dat`` from *case* and produces a
    dict that conforms to ``stages.schema.json``. On a shortened horizon a
    post-study stage takes its risk measure from the stage it repeats.

    Parameters
    ----------
    case:
        Parsed the source model case.
    id_map:
        Entity ID map (not used for temporal conversion, accepted for API
        consistency with the other converters).

    Returns
    -------
    dict
        JSON-serializable dict conforming to ``stages.schema.json``.

    Raises
    ------
    ValueError
        If ``num_anos_estudo`` is 0 or None.
    """
    dger = case.dger
    patamar = case.patamar
    deterministic = _is_deterministic_mode(case, dger)

    num_anos = dger.num_anos_estudo
    if not num_anos:
        raise ValueError("NEWAVE case has zero study years")

    start_year, start_month = study_start(dger)
    num_scenarios: int = dger.num_aberturas or 1
    taxa = dger.taxa_de_desconto or 0.0
    annual_discount_rate = float(taxa) / 100.0

    risk_policy = _resolve_risk_measure_policy(case, dger, deterministic)
    risk_policy.log_mode()

    fractions = block_fractions(case)
    names = block_names(patamar.numero_patamares or 1)

    stages: list[dict] = []
    transitions: list[dict] = []

    horizon = case.horizon
    total_months = horizon.total_stages

    year = start_year
    month = start_month
    for stage_id in range(total_months):
        risk_date = (year, month)
        if horizon.after_transition(stage_id):
            source = horizon.post_study_source_stage(stage_id, seasonalize=True)
            assert source is not None  # None only below the 12-stage study-months floor
            risk_date = horizon.year_month(source)
        stages.append(
            _study_stage(
                stage_id,
                year,
                month,
                fractions[stage_id],
                names,
                num_openings=num_scenarios,
                risk_measure=risk_policy.for_month(*risk_date),
                deterministic=deterministic,
            )
        )

        if stage_id < total_months - 1:
            transitions.append(
                {
                    "source_id": stage_id,
                    "target_id": stage_id + 1,
                    "probability": 1.0,
                }
            )

        month += 1
        if month > 12:
            month = 1
            year += 1

    pre_study_stages = _pre_study_stages(
        start_year, start_month, dger.num_anos_pre_estudo or 0
    )

    policy_graph: dict = {
        "type": "finite_horizon",
        "annual_discount_rate": annual_discount_rate,
        "transitions": transitions,
    }

    season_definitions: dict = monthly_season_definitions()

    result: dict = {
        "$schema": novomodelo_schemas.schema_url_for("stages.json"),
        "season_definitions": season_definitions,
        "policy_graph": policy_graph,
        "stages": stages,
    }
    if pre_study_stages:
        result["pre_study_stages"] = pre_study_stages

    return result


def _is_deterministic_mode(
    case: NewaveCase,
    dger: Dger,
) -> bool:
    """True when the source model's hidden 'deterministic mode' is active.

    Triggered by the combination of:

    - ``dger.num_forwards == 1`` (one forward pass)
    - ``dger.num_aberturas == 1`` (one backward opening)
    - ``dger.tipo_simulacao_final == 2`` (historical final simulation)
    - ``shist.varredura == 0`` (explicit historical years)
    - ``shist.anos_inicio_simulacoes`` has exactly one entry

    When all five hold, the source model drops the stochastic machinery: training
    and simulation both replay the same single historical scenario and each stage
    samples residuals directly off the history instead of drawing from a synthetic
    distribution.  Mirror the same configuration here so the converted novomodelo case
    reproduces the source model's behavior.
    """
    if (dger.num_forwards or 0) != 1:
        return False
    if (dger.num_aberturas or 0) != 1:
        return False
    if dger.tipo_simulacao_final != 2:
        return False
    shist = case.shist
    if shist is None:
        return False
    if shist.varredura != 0:
        return False
    years = shist.anos_inicio_simulacoes
    return bool(years) and len(years) == 1


def _historical_years_from_shist(
    case: NewaveCase,
    dger: Dger,
) -> list[int] | dict[str, int]:
    """Build novomodelo's ``historical_years`` from ``shist.dat``.

    The source model's ``shist.dat`` controls which historical years drive the final
    simulation when ``dger.tipo_simulacao_final == 2``:

    - ``shist.varredura == 0`` — explicit list in ``anos_inicio_simulacoes``;
      emit as an array.
    - ``shist.varredura == 1`` — range starting at ``ano_inicio_varredura``;
      the end is the most recent historical year for which a scenario still
      has enough forward data to cover the converted horizon, whose span is
      its ``calendar_years``.  Computed as ``ano_inicio_estudo − 1 −
      calendar_years + 1 = ano_inicio_estudo − calendar_years``: the last
      historical year is taken to be ``ano_inicio_estudo − 1`` and the
      scenario must fit inside it.

    When ``shist.dat`` is absent, fall back to the default of
    ``{from: ano_inicial_historico + 1, to: ano_inicio_estudo - 1}`` so the
    output remains valid even for cases that ship without an Shist file.
    """
    ano_inicio: int = int(dger.ano_inicio_estudo or 2020)

    shist = case.shist
    if shist is None:
        ano_ini_hist: int = int(dger.ano_inicial_historico or 1931)
        logger.debug(
            "shist.dat not found; historical years default to %d-%d "
            "(ano_inicial_historico + 1 to ano_inicio_estudo - 1).",
            ano_ini_hist + 1,
            ano_inicio - 1,
        )
        return {"from": ano_ini_hist + 1, "to": ano_inicio - 1}

    if shist.varredura == 0:
        years_raw = shist.anos_inicio_simulacoes
        if not years_raw:
            emit(
                Diagnostic(
                    code="shist-start-years-empty",
                    severity=Severity.WARNING,
                    category="Inflow scenarios",
                    title="Historical simulation without start years",
                    summary=(
                        "shist.dat selects a list of start years for the "
                        "historical simulation but lists none, so the case "
                        f"simulates the one sequence starting in {ano_inicio - 1}, "
                        "and its simulated statistics differ from NEWAVE's."
                    ),
                    remediation=(
                        "List the start years in shist.dat, or select a range "
                        "of years instead."
                    ),
                ),
                logger=logger,
            )
            return [ano_inicio - 1]
        return [int(y) for y in years_raw]

    horizon = case.horizon
    range_from = int(shist.ano_inicio_varredura or (dger.ano_inicial_historico or 1931))
    range_to = ano_inicio - horizon.calendar_years
    if range_to < range_from:
        emit(
            Diagnostic(
                code="shist-range-collapsed",
                severity=Severity.WARNING,
                category="Inflow scenarios",
                title="Historical simulation range starts too late",
                summary=(
                    f"shist.dat starts the historical range in {range_from}, but "
                    f"a {horizon.calendar_years}-year sequence must end before the study "
                    f"starts, so the latest start year is {range_to}. The case "
                    f"simulates the one sequence starting in {range_from}, and "
                    "its simulated statistics differ from NEWAVE's."
                ),
                remediation=f"Start the shist.dat range in {range_to} or earlier.",
            ),
            logger=logger,
        )
        range_to = range_from
    return {"from": range_from, "to": range_to}


def _count_historical_years(
    historical_years: list[int] | dict[str, int],
) -> int:
    """Return how many distinct start-years are covered by a historical_years spec —
    equivalently the number of simulation scenarios the source model will run."""
    if isinstance(historical_years, list):
        return len(historical_years)
    # Range form: {"from": int, "to": int} — inclusive both ends.
    return max(0, int(historical_years["to"]) - int(historical_years["from"]) + 1)


def _order_selection(consideracao_anual: int | None) -> str | None:
    """Map ``consideracao_media_anual_afluencias`` (dger.dat line 83) to
    ``estimation.order_selection``.

    0 → classical PAR(p), maps to Novomodelo "pacf"; 1, 2, 3 → PAR(p)-A variants;
    Novomodelo implements the exact PDDE form (the source model option 3) under
    "pacf_annual".
    """
    if consideracao_anual is None:
        return None
    if consideracao_anual == 0:
        return "pacf"
    if consideracao_anual not in (1, 2, 3):
        emit(
            Diagnostic(
                code="par-annual-option-unknown",
                severity=Severity.WARNING,
                category="Inflow scenarios",
                title="Unknown annual-mean option of the inflow model",
                summary=(
                    "dger.dat sets the option for the annual mean in the inflow "
                    f"model to {consideracao_anual}, which NEWAVE does not "
                    "define, so the case fits the PAR(p)-A model of option 3."
                ),
                remediation="Set the annual-mean option of dger.dat to 0, 1, 2 or 3.",
            ),
            logger=logger,
        )
    elif consideracao_anual in (1, 2):
        emit(
            Diagnostic(
                code="par-annual-variant-approximated",
                severity=Severity.WARNING,
                category="Inflow scenarios",
                title="PAR(p)-A variant fitted as option 3",
                summary=(
                    f"dger.dat selects PAR(p)-A option {consideracao_anual}, "
                    "but Novomodelo fits only option 3, the exact PAR(p)-A, so "
                    "the inflow model and its scenarios differ from NEWAVE's."
                ),
            ),
            logger=logger,
        )
    return "pacf_annual"


class _RunMode(NamedTuple):
    """The training/simulation switches ``dger.dat`` selects."""

    training_enabled: bool
    simulation_enabled: bool
    tipo_simulacao_final: int
    considera_reamostragem: int
    deterministic: bool

    @property
    def historical_simulation(self) -> bool:
        return self.simulation_enabled and self.tipo_simulacao_final == 2


def _run_mode(case: NewaveCase, dger: Dger) -> _RunMode:
    """Decode ``tipo_execucao``/``tipo_simulacao_final``/``considera_reamostragem``
    and the deterministic mode."""
    tipo_execucao: int = dger.tipo_execucao if dger.tipo_execucao is not None else 1
    tipo_simulacao_final: int = (
        dger.tipo_simulacao_final if dger.tipo_simulacao_final is not None else 1
    )
    considera_reamostragem: int = (
        dger.considera_reamostragem_cenarios
        if dger.considera_reamostragem_cenarios is not None
        else 0
    )

    # tipo_execucao: 0 = simulation only, 1 = training (+ simulation).
    training_enabled: bool = tipo_execucao == 1

    # tipo_simulacao_final: 0 = disabled, 1 = out_of_sample, 2 = historical.
    # When tipo_execucao == 0 (simulation-only mode), simulation is always on.
    if tipo_execucao == 0:
        simulation_enabled = True
    else:
        simulation_enabled = tipo_simulacao_final != 0

    return _RunMode(
        training_enabled=training_enabled,
        simulation_enabled=simulation_enabled,
        tipo_simulacao_final=tipo_simulacao_final,
        considera_reamostragem=considera_reamostragem,
        deterministic=_is_deterministic_mode(case, dger),
    )


def _cut_selection(dger: Dger) -> dict:
    """Build ``training.cut_selection`` from the deck's cut-selection flags."""
    # The source model's cut-selection knobs are independent for the
    # forward and backward passes (`selecao_de_cortes_forward` /
    # `selecao_de_cortes_backward`); novomodelo's training pipeline applies a single toggle
    # to both passes.  Mirror the union: cut selection is enabled if the source model
    # turned it on for at least one direction, and only disabled when both flags are 0.
    forward_sel: int = dger.selecao_de_cortes_forward or 0
    backward_sel: int = dger.selecao_de_cortes_backward or 0
    cut_selection_enabled: bool = (forward_sel == 1) or (backward_sel == 1)

    # novomodelo's `training.cut_selection` keeps the always-on knobs at the top level plus a
    # tagged `selection` object that names the method and carries only that method's
    # parameters; omitting `selection` disables row selection. The source model's
    # selection is mapped to novomodelo's Level-1 selection (`level1`), checked every
    # iteration over the trial states of the last two iterations — the window the
    # earlier `lml1` mapping scored. Scoring every state of the run keeps several
    # times more cuts active and slows every LP; `selcor.dat` is not read.
    cut_selection: dict = {"row_activity_tolerance": 1e-6}
    if cut_selection_enabled:
        cut_selection["selection"] = {
            "method": "level1",
            "check_frequency": 1,
            "lookback_iterations": 2,
        }
    if dger.janela_de_cortes == 1:
        emit(
            Diagnostic(
                code="cut-window-not-converted",
                severity=Severity.WARNING,
                category="Training",
                title="Cut window not converted",
                summary=(
                    "dger.dat turns on the cut window, which discards the cuts "
                    "not used in the most recent iterations. Novomodelo keeps "
                    "every cut, the exact policy the window approximates, so "
                    "the two models' policies can differ."
                ),
            ),
            logger=logger,
        )
    return cut_selection


def _training_section(
    case: NewaveCase, dger: Dger, cut_selection: dict, mode: _RunMode
) -> dict:
    """Build ``config.json``'s ``training`` section."""
    forward_passes: int = dger.num_forwards or 1
    max_iterations: int = dger.num_max_iteracoes or 200
    num_openings: int = dger.num_aberturas or 1

    # Opt into ``by_node`` so each backward work unit is a (trial point, opening
    # block) pair rather than a whole trial point, with at most five blocks per
    # trial point: more, smaller units than novomodelo's default of two keep more
    # workers busy in the backward pass of a many-worker run.
    parallelism: dict = {
        "backward_scheduler": {
            "method": "by_node",
            "block_size": math.ceil(num_openings / 5),
        }
    }

    training_section: dict = {
        "selection": {"method": "sampled", "forward_passes": forward_passes},
        "stopping_rules": [
            {"type": "iteration_limit", "limit": max_iterations},
        ],
        "cut_selection": cut_selection,
        "parallelism": parallelism,
    }
    if not mode.training_enabled:
        training_section["enabled"] = False
    if mode.training_enabled and mode.considera_reamostragem == 1:
        training_section["scenario_source"] = {
            "seed": 42,
            "inflow": {"scheme": "out_of_sample"},
        }

    # Deterministic mode: training reuses the simulation's historical pool
    # (single year), so set the training scenario_source to mirror it.
    if mode.training_enabled and mode.deterministic:
        training_section["scenario_source"] = {
            "seed": 42,
            "inflow": {"scheme": "historical"},
            "historical_years": _historical_years_from_shist(case, dger),
        }
    return training_section


def _simulation_section(case: NewaveCase, dger: Dger, mode: _RunMode) -> dict:
    """Build ``config.json``'s ``simulation`` section.

    Priority: tipo_simulacao_final=2 forces "historical"; otherwise
    considera_reamostragem determines the scheme (1=out_of_sample, 0=in_sample).
    """
    num_series: int = dger.num_series_sinteticas or 200
    simulation_section: dict = {
        "enabled": mode.simulation_enabled,
        "selection": {"method": "sampled", "num_scenarios": num_series},
        "cut_set": SIMULATION_CUT_SET,
    }
    if mode.simulation_enabled:
        if mode.historical_simulation:
            inflow_scheme = "historical"
        elif mode.considera_reamostragem == 1:
            inflow_scheme = "out_of_sample"
        else:
            inflow_scheme = "in_sample"
        sim_source: dict = {"seed": 42, "inflow": {"scheme": inflow_scheme}}
        if inflow_scheme == "historical":
            historical_years = _historical_years_from_shist(case, dger)
            sim_source["historical_years"] = historical_years
            # In historical mode each scenario is one (start-year, member) tuple; the
            # number of scenarios is fully determined by the size of the historical
            # pool.  Override num_series_sinteticas so the novomodelo case doesn't request
            # more scenarios than the source model generates.
            simulation_section["selection"]["num_scenarios"] = _count_historical_years(
                historical_years
            )
        simulation_section["scenario_source"] = sim_source
    return simulation_section


def _inflow_residual(mode: _RunMode) -> dict | None:
    """Build ``config.json``'s ``modeling.inflow_residual``, or ``None`` to keep
    novomodelo's normal default.

    A deck that draws no inflow noise keeps the default silently: a
    deterministic one, or a simulation-only run on the historical series. A
    training run followed by a final simulation on the historical series keeps
    it with a warning.
    """
    if mode.deterministic:
        return None
    # TRACKED NOVOMODELO-GAP (C45): novomodelo refuses lognormal_3p with a
    # historical simulation inflow scheme.
    if mode.historical_simulation:
        if not mode.training_enabled:
            return None
        emit(
            Diagnostic(
                code="par-residual-lognormal-unavailable",
                severity=Severity.WARNING,
                category="Inflow scenarios",
                title="Normal inflow noise kept: final simulation on the historical series",
                summary=(
                    "dger.dat trains the policy and then selects a final "
                    "simulation on the historical series. Novomodelo does not "
                    "combine it with the three-parameter lognormal inflow noise "
                    "NEWAVE draws in training, so config.json keeps the normal "
                    "noise and the results differ from NEWAVE's."
                ),
            ),
            logger=logger,
        )
        return None
    return {"distribution": INFLOW_RESIDUAL_DISTRIBUTION}


def _estimation_section(
    dger: Dger, order_selection: str | None, deterministic: bool
) -> dict:
    """Build ``config.json``'s ``estimation`` section."""
    max_order: int = dger.ordem_maxima_parp or 6

    # Deterministic-mode workaround: force max_order = 0 so the LP carries
    # no inflow-lag state.  Novomodelo's SDDP exhibits a negative-gap regression
    # when ``max_par_order > 0`` is combined with the sparse cut mask (see
    # the per-hydro lag exclusion in ``StageIndexer::set_nonzero_mask``);
    # disabling lags is the only safe knob from the bridge side until the
    # novomodelo-side fix lands.  Lag state has no informational value in a
    # deterministic case — every stage already sees a single fixed inflow
    # path — so this is a no-op for correctness on this run mode.
    if deterministic and max_order > 0:
        logger.info(
            "Deterministic mode: forcing estimation.max_order from %d to 0 "
            "to avoid novomodelo SDDP negative-gap regression triggered by the "
            "sparse cut mask when inflow-lag state is present.",
            max_order,
        )
        max_order = 0
        order_selection = "pacf"

    estimation: dict = {"max_order": max_order}
    if order_selection is not None:
        estimation["order_selection"] = order_selection
    return estimation


#: The two ``confhd.dat`` columns that bound a plant's fit, as the manual names them.
_FIT_WINDOW_FIELD = "INIC.HIST/FIM HIST"

#: Plants named per window when a refusal lists the plants outside the main window.
_MAX_NAMED_PLANTS = 10


def convert_history_years(
    case: NewaveCase, id_map: NewaveIdMap, inflow_history: pa.Table
) -> dict[str, int] | None:
    """Build ``estimation.history_years`` from ``confhd.dat``'s fit window.

    The source model fits each plant's inflow model on the years from its
    INIC.HIST to its FIM HIST; the case holds one window for every plant.
    Returns ``None``, with a warning, when a converted plant leaves either year
    blank: the source model then reads ``postos.dat``, which the conversion
    does not, so the case fits on every year of *inflow_history*.

    Raises
    ------
    UnsupportedSourceError
        The converted plants give different windows.
    FieldParseError
        The window ends before it starts, or reaches outside the full years of
        *inflow_history*.
    """
    if inflow_history.num_rows == 0:
        return None
    dates = inflow_history.column("start_date").unique().to_pylist()
    years = {d.year for d in dates}
    first, last = min(years), max(years)
    # The history stops at the month before the study start.
    last_full = (
        last if any(d.year == last and d.month == 12 for d in dates) else last - 1
    )

    plants = hydro_plant_table(case.confhd)
    plants = plants[plants["codigo_usina"].isin(id_map.all_hydro_codes)]
    blank = plants["ano_inicio_historico"].isna() | plants["ano_fim_historico"].isna()
    if blank.any():
        emit(_blank_fit_window_diagnostic(plants[blank], first, last), logger=logger)
        return None

    windows: dict[tuple[int, int], list[str]] = {}
    for name, start, end in zip(
        plants["nome_usina"],
        plants["ano_inicio_historico"],
        plants["ano_fim_historico"],
        strict=True,
    ):
        windows.setdefault((int(start), int(end)), []).append(str(name).strip())
    if len(windows) > 1:
        # TRACKED NOVOMODELO-GAP (C40): the source model fits each plant on its
        # own window, novomodelo fits every plant on one. Remove when novomodelo
        # accepts a window per plant.
        raise UnsupportedSourceError(
            "confhd.dat gives the converted plants different fit windows: "
            f"{_describe_windows(windows)}. The case fits the inflow model on "
            "one window for every plant, so give them all the same INIC.HIST "
            "and FIM HIST.",
            path="confhd.dat",
            field=_FIT_WINDOW_FIELD,
        )

    [(start, end)] = windows
    if start > end:
        raise FieldParseError(
            f"confhd.dat fits the inflow model on {start}-{end}, a window that "
            "ends before it starts.",
            path="confhd.dat",
            field=_FIT_WINDOW_FIELD,
        )
    if start < first or end > last_full:
        raise FieldParseError(
            f"confhd.dat fits the inflow model on {start}-{end}, but the inflow "
            "history in vazoes.dat before the study start covers the full years "
            f"{first}-{last_full}, so the case cannot fit on those years.",
            path="confhd.dat",
            field=_FIT_WINDOW_FIELD,
        )
    return {"from": start, "to": end}


def _describe_windows(windows: dict[tuple[int, int], list[str]]) -> str:
    """Each window with its plants, the most common one by count only."""
    ordered = sorted(windows.items(), key=lambda item: (-len(item[1]), item[0]))
    (start, end), names = ordered[0]
    parts = [f"{start}-{end} for {counted(len(names), 'plant')}"]
    for (start, end), names in ordered[1:]:
        shown = ", ".join(names[:_MAX_NAMED_PLANTS])
        if len(names) > _MAX_NAMED_PLANTS:
            shown += f" and {len(names) - _MAX_NAMED_PLANTS} more"
        parts.append(f"{start}-{end} for {shown}")
    return "; ".join(parts)


def _blank_fit_window_diagnostic(
    plants: pd.DataFrame, first: int, last: int
) -> Diagnostic:
    """The warning for converted plants with a blank INIC.HIST or FIM HIST."""

    def year(value: object) -> str:
        return "" if pd.isna(value) else f"{value:.0f}"

    rows = [
        [int(code), str(name).strip(), year(start), year(end)]
        for code, name, start, end in zip(
            plants["codigo_usina"],
            plants["nome_usina"],
            plants["ano_inicio_historico"],
            plants["ano_fim_historico"],
            strict=True,
        )
    ]
    return Diagnostic(
        code="hydro-fit-window-blank",
        severity=Severity.WARNING,
        category="Inflow scenarios",
        title=f"Inflow model fitted on every year: confhd.dat window blank ({len(rows)})",
        summary=(
            "confhd.dat leaves INIC.HIST or FIM HIST blank for the listed "
            "plants, so NEWAVE takes their years from postos.dat, which the "
            "conversion does not read. The case fits the inflow model on every "
            f"year of the history, {first}-{last}, so its inflow scenarios can "
            "differ from NEWAVE's."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "INIC.HIST", "FIM HIST"], rows=rows
        ),
        remediation=(
            "Fill INIC.HIST and FIM HIST in confhd.dat with the years postos.dat "
            "gives these plants."
        ),
    )


def convert_config(case: NewaveCase) -> dict:
    """Convert the source model training parameters to a Novomodelo ``config.json`` dict.

    Reads ``dger.dat`` from *case* and produces a dict that conforms
    to ``config.schema.json``.

    Parameters
    ----------
    case:
        Parsed the source model case.

    Returns
    -------
    dict
        JSON-serializable dict conforming to ``config.schema.json``.
    """
    dger = case.dger
    order_selection = _order_selection(dger.consideracao_media_anual_afluencias)

    # impressao_estados_geracao_cortes (dger.dat line 90): when 0, the source model
    # writes the visited cut-generation states (the per-stage cortese*.dat files).
    # Mirror that on the Novomodelo side via `exports.states` so the two models' visited
    # forward-pass trial points can be compared.  A None or non-zero value leaves the
    # Novomodelo default (states export off).
    export_states: bool = dger.impressao_estados_geracao_cortes == 0

    cut_selection = _cut_selection(dger)
    mode = _run_mode(case, dger)
    training_section = _training_section(case, dger, cut_selection, mode)
    simulation_section = _simulation_section(case, dger, mode)
    estimation = _estimation_section(dger, order_selection, mode.deterministic)
    inflow_residual = _inflow_residual(mode)

    config: dict = {
        "$schema": novomodelo_schemas.schema_url_for("config.json"),
        "estimation": estimation,
        "training": training_section,
        "modeling": {
            "inflow_non_negativity": {"method": INFLOW_NON_NEGATIVITY_METHOD},
        },
        "exports": {
            "states": export_states,
            "stochastic": True,
        },
        "simulation": simulation_section,
    }
    if inflow_residual is not None:
        config["modeling"]["inflow_residual"] = inflow_residual

    return config
