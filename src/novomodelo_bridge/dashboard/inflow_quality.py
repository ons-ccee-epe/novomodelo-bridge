"""The inflow quality data of a dashboard build.

:func:`load_inflow_quality` composes the readers and kernels of ``novomodelo/``
once per build into the indicator table of the historical, synthetic and model
sides and the settings it was computed under. The Stochastic Model tab, its
charts and the indicators file read the result from
``DashboardData.inflow_quality`` and compute nothing of their own.

An optional input that cannot be read costs the side it feeds, with one
``report-file-unreadable`` warning, and never the build. One absent by design,
such as the history of a DECOMP case, is no finding. What the table leaves
blank or out of the bus and SIN series is reported as one INFO diagnostic per
kind of finding.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import polars as pl

import novomodelo_bridge
from novomodelo_bridge.core.diagnostics import (
    emit,
    report_file_unreadable_diagnostic,
)
from novomodelo_bridge.dashboard.inflow_findings import inflow_findings
from novomodelo_bridge.novomodelo.inflow_burn_in import (
    BurnIn,
    EntityStarts,
    choose_burn_in,
    entity_starts,
)
from novomodelo_bridge.novomodelo.inflow_dry_spells import DRY_SPELL_THRESHOLD_FACTOR
from novomodelo_bridge.novomodelo.inflow_indicator_table import (
    IndicatorContext,
    IndicatorSource,
    indicator_table,
)
from novomodelo_bridge.novomodelo.inflow_indicators import sample_side_rows
from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INFLOW_INDICATORS_SCHEMA,
    ORIGINS_BY_SIDE,
    SCHEMA_VERSION,
    validate_indicator_table,
)
from novomodelo_bridge.novomodelo.inflow_model_moments import (
    FittedInflowModel,
    ImpliedResponse,
    fitted_inflow_model,
    has_plant_with_response,
    implied_response,
    model_side_rows,
)
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet
from novomodelo_bridge.novomodelo.inflow_scenarios import (
    occurrence_seasons,
    read_historical_inflow_scenarios,
    read_seeded_inflow_lags,
    read_synthetic_inflow_scenarios,
)
from novomodelo_bridge.novomodelo.inflow_settings import (
    InflowScenarioSettings,
    inflow_scenario_settings,
)
from novomodelo_bridge.novomodelo.readers import (
    NovomodeloReadError,
    StageSeasons,
    novomodelo_software_version,
    read_novomodelo_stage_seasons,
)
from novomodelo_bridge.novomodelo.scenario_weights import ScenarioWeights

if TYPE_CHECKING:
    from novomodelo_bridge.dashboard.data import (
        EntityMetadata,
        OutputMetadata,
        StochasticData,
        TemporalContext,
    )

logger = logging.getLogger(__name__)

_MAX_LAG = 12
_MONTHS = tuple(range(1, 13))
_Fit = tuple[FittedInflowModel, ImpliedResponse]


@dataclasses.dataclass(frozen=True)
class InflowQualityData:
    """The inflow indicator table and what it was computed under.

    ``table`` is the complete grid of the indicator schema. ``header`` holds
    the JSON-ready settings of the computation, a key null when its value does
    not apply or is unknown; ``history_years`` counts the cycles of the
    historical sample and ``history_window`` is the first and last year it
    observed.
    """

    table: pl.DataFrame
    header: Mapping[str, object]


def load_inflow_quality(
    case_dir: Path,
    temporal: TemporalContext,
    entities: EntityMetadata,
    stochastic: StochasticData,
    metadata: OutputMetadata,
    weights: ScenarioWeights,
) -> InflowQualityData:
    """The :class:`InflowQualityData` of the case in *case_dir*, read once.

    Every side is computed under any inflow scenario scheme; the header says
    whether comparing them is valid. A ``stages.json`` without seasons gives a
    table of no rows. Each kind of finding about the table is emitted once as
    an INFO diagnostic.

    Raises:
        IndicatorTableError: when the assembled table breaks the schema, an
            internal error that stops the command.
    """
    output = case_dir / "output"
    settings, declared = _settings(case_dir, temporal.config)
    seasons = read_novomodelo_stage_seasons(output)
    if seasons is None:
        header = _header(
            metadata, settings, declared, None, None, None, None, None, None, None
        )
        return InflowQualityData(pl.DataFrame(schema=INFLOW_INDICATORS_SCHEMA), header)

    season_of_occurrence = occurrence_seasons(seasons)
    synthetic, synthetic_reason = _synthetic(case_dir, seasons, weights)
    historical = _historical(case_dir, seasons, settings.history_years)
    history = historical.scenarios
    fit, model_reason = _fitted(stochastic, seasons)
    chosen = _burn_in(
        case_dir,
        fit,
        synthetic,
        season_of_occurrence,
        seasons.cycle_length,
        settings.comparison_valid,
    )
    burn_in = chosen.burn_in
    synthetic_read = synthetic is not None
    first_season, horizon = season_of_occurrence[0], len(season_of_occurrence)
    compared = horizon - burn_in.occurrences
    if burn_in.scope == "global" and synthetic is not None and compared <= 0:
        synthetic, synthetic_reason = None, "burn_in_exceeds_horizon"
    aggregate_ids = _aggregate_ids(synthetic, history, fit)
    per_entity = None
    if burn_in.scope == "entity":
        # Every per-entity rule judges a fitted model against a synthetic set.
        assert fit is not None and synthetic is not None
        assert burn_in.tolerances is not None
        per_entity = entity_starts(
            *fit,
            synthetic.entity_ids.tolist(),
            aggregate_ids,
            entities.hydro_bus_map,
            chosen.lags,
            first_season,
            horizon,
            burn_in.tolerances,
        )
    if synthetic is not None:
        synthetic = synthetic.with_compare_start(
            burn_in.occurrences
            if per_entity is None
            else [per_entity.starts["hydro"][h] for h in synthetic.entity_ids.tolist()]
        )
    max_lag = min(_MAX_LAG, seasons.cycle_length)
    if per_entity is not None:
        max_lag = per_entity.max_lag(max_lag, horizon)
    elif synthetic is not None:
        max_lag = min(max_lag, compared - 1)
    context = IndicatorContext(
        hydro_names={
            hydro_id: name
            for (entity, hydro_id), name in entities.names.items()
            if entity == "hydros"
        },
        bus_names=entities.bus_names,
        season_labels=seasons.labels,
        hydro_bus=entities.hydro_bus_map,
        aggregate_ids=aggregate_ids,
        max_lag=max_lag,
        dry_spell_window=compared if compared > 0 else None,
        dry_spell_start_season=season_of_occurrence[
            0 if per_entity is not None else min(burn_in.occurrences, horizon - 1)
        ],
        dry_spell_entity_windows={}
        if per_entity is None
        else per_entity.windows(horizon),
    )
    table = indicator_table(
        [
            _source(
                "historical",
                None
                if history is None
                else sample_side_rows(history, "historical", context, history),
                historical.reason,
            ),
            _source(
                "synthetic",
                None
                if synthetic is None
                else sample_side_rows(
                    synthetic,
                    "synthetic",
                    context,
                    history,
                    None
                    if per_entity is None
                    else {
                        "bus": per_entity.starts["bus"],
                        "system": per_entity.starts["system"],
                    },
                ),
                synthetic_reason,
            ),
            _source(
                "model",
                None
                if fit is None
                else model_side_rows(
                    *fit, distribution=settings.residual_distribution, context=context
                ),
                model_reason,
            ),
        ]
    )
    table = _mark_burn_in(
        table, burn_in.occurrences if synthetic_read else None, per_entity
    )
    table = _blank_entities_without_a_cycle(table, per_entity, horizon)
    validate_indicator_table(table)
    for finding in inflow_findings(
        settings,
        context,
        table,
        synthetic,
        synthetic_reason,
        burn_in.occurrences,
        per_entity,
        horizon,
        historical.partial_months,
    ):
        emit(finding, logger=logger)
    return InflowQualityData(
        table,
        _header(
            metadata,
            settings,
            declared,
            seasons,
            weights,
            historical,
            burn_in,
            context,
            per_entity,
            horizon,
        ),
    )


def _warn(case_dir: Path, relative: str, effect: str, reason: Exception) -> None:
    emit(
        report_file_unreadable_diagnostic(
            relative, case_dir / relative, effect, reason
        ),
        logger=logger,
    )


def _leaves_out(side: str) -> str:
    return (
        f"the Stochastic Model tab and the indicators file leave out the {side} side."
    )


def _settings(
    case_dir: Path, config: Mapping[str, object]
) -> tuple[InflowScenarioSettings, bool]:
    """The inflow scenario settings of *config* and whether it declares any.

    An empty config gives the defaults and ``False``; so does one with a value
    outside the vocabularies, with a warning.
    """
    if config:
        try:
            return inflow_scenario_settings(config), True
        except ValueError as exc:
            _warn(
                case_dir,
                "config.json",
                "the Stochastic Model tab and the indicators file take the default "
                "inflow scenario settings.",
                exc,
            )
    return inflow_scenario_settings({}), False


def _synthetic(
    case_dir: Path, seasons: StageSeasons, weights: ScenarioWeights
) -> tuple[InflowScenarioSet | None, str | None]:
    """The synthetic scenario set, or why there is none."""
    try:
        scenarios = read_synthetic_inflow_scenarios(
            case_dir / "output", seasons, weights
        )
    except NovomodeloReadError as exc:
        _warn(case_dir, "output/simulation/hydros", _leaves_out("synthetic"), exc)
        return None, "input_unreadable"
    return (scenarios, None) if scenarios is not None else (None, "insufficient_sample")


def _is_monthly(seasons: StageSeasons) -> bool:
    return (
        seasons.cycle_type == "monthly"
        and seasons.cycle_length == len(_MONTHS)
        and sorted(seasons.month_start.values()) == list(_MONTHS)
    )


class _Historical(NamedTuple):
    """The historical scenario set, the plants' discarded months, the first and
    last year observed and the reason the set is missing, if it is."""

    scenarios: InflowScenarioSet | None
    partial_months: dict[int, int]
    years: tuple[int, int] | None
    reason: str | None


def _historical(
    case_dir: Path, seasons: StageSeasons, window: tuple[int, int] | None
) -> _Historical:
    """The :class:`_Historical` of the case's inflow history."""
    if not _is_monthly(seasons):
        return _Historical(None, {}, None, "unsupported_cycle")
    try:
        sample = read_historical_inflow_scenarios(case_dir / "output", seasons, window)
    except NovomodeloReadError as exc:
        _warn(
            case_dir,
            "scenarios/inflow_history.parquet",
            _leaves_out("historical"),
            exc,
        )
        return _Historical(None, {}, None, "input_unreadable")
    if sample is None:
        return _Historical(None, {}, None, "no_history")
    partial_months = dict(sample.partial_months)
    if sample.scenarios.values.shape[1] == 0:
        return _Historical(None, partial_months, None, "insufficient_sample")
    return _Historical(sample.scenarios, partial_months, sample.years, None)


def _fitted(
    stochastic: StochasticData, seasons: StageSeasons
) -> tuple[_Fit | None, str | None]:
    """The fitted model with its implied response, or why there is none.

    A file of ``output/stochastic/`` that cannot be read was already warned
    about by the loader of that directory.
    """
    inputs = stochastic.fitted_inflow
    if inputs is None:
        return None, "no_stochastic_export"
    if inputs.problems:
        return None, "input_unreadable"
    model = fitted_inflow_model(inputs, seasons)
    if model is None:
        return None, "no_stochastic_export"
    return (model, implied_response(model)), None


def _seeded_lags(case_dir: Path) -> pl.DataFrame | None:
    try:
        return read_seeded_inflow_lags(case_dir / "output")
    except NovomodeloReadError as exc:
        _warn(
            case_dir,
            "output/simulation/inflow_lags",
            "the burn-in falls back to the amplitude rule.",
            exc,
        )
        return None


class _BurnInChoice(NamedTuple):
    """The burn-in and the seeded lags it was judged from, ``None`` when the
    rule read none."""

    burn_in: BurnIn
    lags: pl.DataFrame | None


def _burn_in(
    case_dir: Path,
    fit: _Fit | None,
    synthetic: InflowScenarioSet | None,
    season_of_occurrence: list[int],
    cycle_length: int,
    comparison_valid: bool,
) -> _BurnInChoice:
    """The warm-up of the synthetic side and the seeded lags it was judged from.

    A model with no plant that has a response says nothing about the initial
    state, so it gives no warm-up of 0, and neither does a model with no
    synthetic set to size the tolerances from: both take the rule without a model.
    """
    first_season, horizon = season_of_occurrence[0], len(season_of_occurrence)
    if comparison_valid and fit is not None and synthetic is not None:
        model, response = fit
        if has_plant_with_response(response):
            lags = _seeded_lags(case_dir)
            burn_in = choose_burn_in(
                model,
                response,
                lags,
                first_season,
                horizon,
                cycle_length,
                1.0 / float(np.square(synthetic.weights).sum()),
                comparison_valid,
            )
            return _BurnInChoice(burn_in, lags)
    burn_in = choose_burn_in(
        None,
        None,
        None,
        first_season,
        horizon,
        cycle_length,
        math.nan,
        comparison_valid,
    )
    return _BurnInChoice(burn_in, None)


def _aggregate_ids(
    synthetic: InflowScenarioSet | None,
    history: InflowScenarioSet | None,
    fit: _Fit | None,
) -> frozenset[int]:
    """The plants of the bus and system series: those every sample set holds, or
    the plants of the model when there is no sample set."""
    sets = [scenarios for scenarios in (synthetic, history) if scenarios is not None]
    if not sets:
        return frozenset() if fit is None else frozenset(fit[0].hydro_ids.tolist())
    return frozenset.intersection(
        *(frozenset(scenarios.entity_ids.tolist()) for scenarios in sets)
    )


def _source(
    side: str, rows: pl.DataFrame | None, absent_reason: str | None
) -> IndicatorSource:
    return IndicatorSource(
        side,
        ORIGINS_BY_SIDE[side][0],
        rows,
        None if rows is not None else absent_reason,
    )


def _mark_burn_in(
    table: pl.DataFrame, occurrences: int | None, per_entity: EntityStarts | None
) -> pl.DataFrame:
    """*table* with ``burn_in_occurrences`` set on its synthetic rows.

    Under a per-entity rule a row takes the burn-in of its entity and a pair row
    the later of its two, and an entity the synthetic set lacks stays null.
    Otherwise every row takes *occurrences*, none when it is ``None`` because
    the synthetic set was not read.
    """
    if per_entity is None:
        if occurrences is None:
            return table
        return table.with_columns(
            pl.when(pl.col("side") == "synthetic")
            .then(pl.lit(occurrences, dtype=pl.Int32))
            .alias("burn_in_occurrences")
        )
    burn_ins = pl.DataFrame(
        [
            (level, None if level == "system" else entity, k)
            for level, by_entity in per_entity.occurrences.items()
            for entity, k in by_entity.items()
        ],
        schema={"entity_type": pl.String, "entity_id": pl.Int32, "k": pl.Int32},
        orient="row",
    )
    return (
        table.join(
            burn_ins.rename({"k": "own"}),
            on=["entity_type", "entity_id"],
            how="left",
            nulls_equal=True,
            maintain_order="left",
        )
        .join(
            burn_ins.rename({"entity_id": "peer_entity_id", "k": "peer"}),
            on=["entity_type", "peer_entity_id"],
            how="left",
            nulls_equal=True,
            maintain_order="left",
        )
        .with_columns(
            pl.when(pl.col("side") == "synthetic")
            .then(
                pl.when(pl.col("peer_entity_id").is_null())
                .then(pl.col("own"))
                .when(pl.col("own").is_not_null() & pl.col("peer").is_not_null())
                .then(pl.max_horizontal("own", "peer"))
            )
            .alias("burn_in_occurrences")
        )
        .select(list(INFLOW_INDICATORS_SCHEMA))
    )


def _blank_entities_without_a_cycle(
    table: pl.DataFrame, per_entity: EntityStarts | None, horizon: int
) -> pl.DataFrame:
    """*table* with the synthetic rows of each entity left with less than one
    cycle, and of each pair that holds one, null as ``burn_in_exceeds_horizon``.

    ``burn_in_occurrences`` and the other sides are left as they are, and so is
    a table under a global rule.
    """
    if per_entity is None:
        return table
    blank = pl.DataFrame(
        [
            (level, None if level == "system" else entity, True)
            for level, ids in per_entity.blank(horizon).items()
            for entity in ids
        ],
        schema={"entity_type": pl.String, "entity_id": pl.Int32, "blank": pl.Boolean},
        orient="row",
    )
    blanked = (pl.col("side") == "synthetic") & pl.any_horizontal("own", "peer")
    return (
        table.join(
            blank.rename({"blank": "own"}),
            on=["entity_type", "entity_id"],
            how="left",
            nulls_equal=True,
            maintain_order="left",
        )
        .join(
            blank.rename({"entity_id": "peer_entity_id", "blank": "peer"}),
            on=["entity_type", "peer_entity_id"],
            how="left",
            maintain_order="left",
        )
        .with_columns(
            pl.when(blanked).then(None).otherwise(pl.col("value")).alias("value"),
            pl.when(blanked)
            .then(None)
            .otherwise(pl.col("sample_size"))
            .alias("sample_size"),
            pl.when(blanked)
            .then(pl.lit("burn_in_exceeds_horizon"))
            .otherwise(pl.col("null_reason"))
            .alias("null_reason"),
        )
        .select(list(INFLOW_INDICATORS_SCHEMA))
    )


def _header(
    metadata: OutputMetadata,
    settings: InflowScenarioSettings,
    declared: bool,
    seasons: StageSeasons | None,
    weights: ScenarioWeights | None,
    historical: _Historical | None,
    burn_in: BurnIn | None,
    context: IndicatorContext | None,
    per_entity: EntityStarts | None,
    horizon: int | None,
) -> dict[str, object]:
    tolerances = None if burn_in is None else burn_in.tolerances
    scenarios = None if historical is None else historical.scenarios
    years = None if historical is None else historical.years
    has_historical_window = context is not None and (
        context.dry_spell_window is not None
        if per_entity is None
        else any(
            window is not None
            for by_entity in context.dry_spell_entity_windows.values()
            for window in by_entity.values()
        )
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "bridge_version": novomodelo_bridge.__version__,
        "novomodelo_version": novomodelo_software_version(metadata.training),
        "cycle_type": None if seasons is None else seasons.cycle_type,
        "residual_distribution": settings.residual_distribution if declared else None,
        "scenario_scheme": settings.scheme if declared else None,
        "scenario_selection": settings.selection if declared else None,
        "comparison_valid": settings.comparison_valid,
        "weighting": (
            None if weights is None else "uniform" if weights.uniform else "probability"
        ),
        "history_years": (
            None
            if scenarios is None
            else scenarios.values.shape[1] // scenarios.cycle_length
        ),
        "history_window": None if years is None else list(years),
        "horizon_occurrences": horizon,
        "burn_in_scope": None if burn_in is None else burn_in.scope,
        "burn_in_occurrences": (
            None if burn_in is None or per_entity is not None else burn_in.occurrences
        ),
        "burn_in_rule": None if burn_in is None else burn_in.rule,
        **_entity_burn_in_summary(per_entity, horizon),
        "burn_in_amplitude_tolerance": (
            None if tolerances is None else tolerances.amplitude
        ),
        "burn_in_mean_tolerance": None if tolerances is None else tolerances.mean,
        "burn_in_variance_tolerance": (
            None if tolerances is None else tolerances.variance
        ),
        "max_lag": None if context is None else context.max_lag,
        "skewness_estimator": "g1",
        "moment_divisor": "N",
        "dry_spell_threshold": "historical_season_mean",
        "dry_spell_threshold_factor": DRY_SPELL_THRESHOLD_FACTOR,
        "dry_spell_window_occurrences": (
            None
            if context is None or per_entity is not None
            else context.dry_spell_window
        ),
        "dry_spell_window_step_occurrences": (
            None
            if not has_historical_window or seasons is None
            else seasons.cycle_length
        ),
    }


def _entity_burn_in_summary(
    per_entity: EntityStarts | None, horizon: int | None
) -> dict[str, int | float | None]:
    """The spread of the burn-in over every plant of the synthetic set, bus and
    the SIN, and how many are left with less than one cycle to compare; null
    under a global rule."""
    if per_entity is None or horizon is None:
        occurrences, without_window = None, None
    else:
        occurrences = [
            k
            for by_entity in per_entity.occurrences.values()
            for k in by_entity.values()
        ]
        without_window = sum(map(len, per_entity.blank(horizon).values()))
    return {
        "burn_in_entity_min_occurrences": (
            None if occurrences is None else int(min(occurrences))
        ),
        "burn_in_entity_median_occurrences": (
            None if occurrences is None else float(np.median(occurrences))
        ),
        "burn_in_entity_max_occurrences": (
            None if occurrences is None else int(max(occurrences))
        ),
        "burn_in_entities_without_window": without_window,
    }
