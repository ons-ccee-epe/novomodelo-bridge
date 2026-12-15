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
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import polars as pl

import novomodelo_bridge
from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    counted,
    emit,
    report_file_unreadable_diagnostic,
)
from novomodelo_bridge.novomodelo.inflow_dry_spells import DrySpellSettings
from novomodelo_bridge.novomodelo.inflow_indicators import (
    SYSTEM_GROUP_ID,
    IndicatorContext,
    IndicatorSource,
    indicator_table,
    sample_side_rows,
)
from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INFLOW_INDICATORS_SCHEMA,
    ORIGINS_BY_SIDE,
    SCHEMA_VERSION,
    SIDES,
    validate_indicator_table,
)
from novomodelo_bridge.novomodelo.inflow_model_moments import (
    BurnIn,
    FittedInflowModel,
    ImpliedResponse,
    choose_burn_in,
    fitted_inflow_model,
    group_burn_in_occurrences,
    has_plant_with_response,
    implied_response,
    model_side_rows,
    plant_burn_in_occurrences,
)
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet
from novomodelo_bridge.novomodelo.inflow_scenarios import (
    InflowScenarioSettings,
    inflow_scenario_settings,
    occurrence_seasons,
    read_historical_inflow_scenarios,
    read_seeded_inflow_lags,
    read_synthetic_inflow_scenarios,
)
from novomodelo_bridge.novomodelo.readers import (
    NovomodeloReadError,
    StageSeasons,
    novomodelo_software_version,
    read_novomodelo_scenario_weights,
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
# The key order is the order of the indicator list and of the burn-in rows.
ENTITY_LEVEL_LABELS: Mapping[str, str] = MappingProxyType(
    {"system": "SIN", "bus": "Bus", "hydro": "Plant"}
)
_CATEGORY = "Inflow scenario quality"
_MODEL_BLANK_REASONS = {
    "nonperiodic_inputs": "values differ within a season",
    "model_not_stationary": "model not stationary",
    "noise_variance_inflated": "noise variance above 1",
}


@dataclasses.dataclass(frozen=True)
class InflowQualityData:
    """The inflow indicator table and what it was computed under.

    ``table`` is the complete grid of the indicator schema. ``header`` holds
    the JSON-ready settings of the computation, a key null when its value does
    not apply or is unknown; ``history_years`` counts the cycles of the
    historical sample and ``history_window`` is the first and last year it
    observed. ``partial_months`` maps a plant to the months of its
    history discarded for covering only part of the month. ``findings`` are
    the diagnostics emitted while assembling the table, in the order emitted.
    """

    table: pl.DataFrame
    header: Mapping[str, object]
    partial_months: Mapping[int, int]
    findings: tuple[Diagnostic, ...] = ()


def load_inflow_quality(
    case_dir: Path,
    temporal: TemporalContext,
    entities: EntityMetadata,
    stochastic: StochasticData,
    metadata: OutputMetadata,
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
        return InflowQualityData(
            pl.DataFrame(schema=INFLOW_INDICATORS_SCHEMA), header, {}
        )

    season_of_occurrence = occurrence_seasons(seasons)
    weights = _scenario_weights(case_dir)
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
    per_entity = (
        _entity_starts(
            chosen,
            fit,
            synthetic,
            aggregate_ids,
            entities.hydro_bus_map,
            first_season,
            horizon,
        )
        if burn_in.scope == "entity"
        else None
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
        dry_spell_settings=DrySpellSettings(),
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
    findings = _report_findings(
        settings,
        context,
        table,
        synthetic,
        synthetic_reason,
        burn_in.occurrences,
        per_entity,
        horizon,
        historical.partial_months,
    )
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
        historical.partial_months,
        findings,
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


def _scenario_weights(case_dir: Path) -> ScenarioWeights | None:
    try:
        return read_novomodelo_scenario_weights(case_dir / "output")
    except NovomodeloReadError as exc:
        _warn(
            case_dir,
            "output/simulation/scenario_summary.parquet",
            _leaves_out("synthetic"),
            exc,
        )
        return None


def _synthetic(
    case_dir: Path, seasons: StageSeasons, weights: ScenarioWeights | None
) -> tuple[InflowScenarioSet | None, str | None]:
    """The synthetic scenario set, or why there is none."""
    if weights is None:
        return None, "input_unreadable"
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


class _EntityStarts(NamedTuple):
    """The burn-in of each plant, bus and the SIN of the synthetic set under a
    per-entity rule, by level (``hydro``, ``bus``, ``system``) and entity id."""

    #: Occurrences the rule gives, possibly beyond the horizon.
    occurrences: dict[str, dict[int, int]]
    #: The compare start the kernels take: the occurrences, or the horizon for
    #: an entity left with less than one cycle.
    starts: dict[str, dict[int, int]]

    def windows(self, horizon: int) -> dict[str, dict[int, int | None]]:
        """The historical dry-spell window of each entity: the occurrences its
        synthetic side keeps, ``None`` when there are none."""
        return {
            level: {
                entity: horizon - k if k < horizon else None
                for entity, k in by_entity.items()
            }
            for level, by_entity in self.occurrences.items()
        }

    def blank(self, horizon: int) -> dict[str, frozenset[int]]:
        """The ids of each level left with less than one cycle to compare."""
        return {
            level: frozenset(
                entity for entity, start in by_entity.items() if start >= horizon
            )
            for level, by_entity in self.starts.items()
        }

    def max_lag(self, cap: int, horizon: int) -> int:
        """The deepest lag worth computing: *cap*, limited by the compared
        occurrences of the entity that starts first among those with a one-cycle
        window."""
        blank = self.blank(horizon)
        windowed = [
            start
            for level, by_entity in self.starts.items()
            for entity, start in by_entity.items()
            if entity not in blank[level]
        ]
        return min(cap, horizon - min(windowed) - 1) if windowed else cap


def _entity_starts(
    chosen: _BurnInChoice,
    fit: _Fit | None,
    synthetic: InflowScenarioSet | None,
    aggregate_ids: frozenset[int],
    hydro_bus: Mapping[int, int],
    first_season: int,
    horizon: int,
) -> _EntityStarts:
    """The :class:`_EntityStarts` of the synthetic set under a per-entity rule.

    The bus and SIN groups hold the *aggregate_ids* plants, as the series do.
    """
    tolerances = chosen.burn_in.tolerances
    # Every per-entity rule judges a fitted model against a synthetic set.
    assert fit is not None and synthetic is not None and tolerances is not None
    model, response = fit
    plants = synthetic.entity_ids.tolist()
    buses: dict[int, list[int]] = {}
    for hydro_id in sorted(aggregate_ids):
        if hydro_id in hydro_bus:
            buses.setdefault(hydro_bus[hydro_id], []).append(hydro_id)
    system = {SYSTEM_GROUP_ID: sorted(aggregate_ids)} if aggregate_ids else {}
    lags = chosen.lags
    plant_burn_ins = plant_burn_in_occurrences(
        model, response, plants, lags, first_season, horizon, tolerances
    )
    occurrences = {
        "hydro": dict(zip(plants, plant_burn_ins.tolist(), strict=True)),
        "bus": group_burn_in_occurrences(
            model, response, buses, lags, first_season, horizon, tolerances
        ),
        "system": (
            group_burn_in_occurrences(
                model, response, system, lags, first_season, horizon, tolerances
            )
            if system
            else {}
        ),
    }
    return _EntityStarts(
        occurrences,
        {
            level: {
                entity: k if horizon - k >= model.cycle_length else horizon
                for entity, k in by_entity.items()
            }
            for level, by_entity in occurrences.items()
        },
    )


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
    table: pl.DataFrame, occurrences: int | None, per_entity: _EntityStarts | None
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
        marked = table.with_columns(
            pl.when(pl.col("side") == "synthetic")
            .then(pl.lit(occurrences, dtype=pl.Int32))
            .alias("burn_in_occurrences")
        )
    else:
        burn_ins = pl.DataFrame(
            [
                (level, None if level == "system" else entity, k)
                for level, by_entity in per_entity.occurrences.items()
                for entity, k in by_entity.items()
            ],
            schema={"entity_type": pl.String, "entity_id": pl.Int32, "k": pl.Int32},
            orient="row",
        )
        marked = (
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
    return marked


def _blank_entities_without_a_cycle(
    table: pl.DataFrame, per_entity: _EntityStarts | None, horizon: int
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
    per_entity: _EntityStarts | None,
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
        "burn_in_amplitude_occurrences": (
            None if burn_in is None else burn_in.amplitude_occurrences
        ),
        "burn_in_conditional_mean_occurrences": (
            None if burn_in is None else burn_in.conditional_mean_occurrences
        ),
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
        "dry_spell_threshold_factor": DrySpellSettings().threshold_factor,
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
    per_entity: _EntityStarts | None, horizon: int | None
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


def _report_findings(
    settings: InflowScenarioSettings,
    context: IndicatorContext,
    table: pl.DataFrame,
    synthetic: InflowScenarioSet | None,
    synthetic_reason: str | None,
    burn_in_occurrences: int,
    per_entity: _EntityStarts | None,
    horizon: int,
    partial_months: Mapping[int, int],
) -> tuple[Diagnostic, ...]:
    names = context.hydro_names
    findings = tuple(
        finding
        for finding in (
            _comparison_invalid(settings),
            _burn_in_leaves_blank(
                synthetic_reason, burn_in_occurrences, per_entity, horizon, context
            ),
            _model_moments_unavailable(table, names),
            _zero_variance(table, names),
            _history_plant_missing(synthetic, context.aggregate_ids, names),
            _history_partial_months(partial_months, names),
        )
        if finding is not None
    )
    for finding in findings:
        emit(finding, logger=logger)
    return findings


def _plant_row(names: Mapping[int, str], hydro_id: int, *cells: object) -> list[object]:
    return [hydro_id, names.get(hydro_id, str(hydro_id)), *cells]


def _comparison_invalid(settings: InflowScenarioSettings) -> Diagnostic | None:
    if settings.comparison_valid:
        return None
    return Diagnostic(
        code="inflow-scenario-comparison-invalid",
        severity=Severity.INFO,
        category=_CATEGORY,
        title="Simulated inflows not drawn from the fitted model",
        summary=(
            f"The simulation uses the {settings.scheme} inflow scheme, so the "
            "dashboard's comparison of the simulated inflows with the inflow "
            "history and the fitted model does not measure the model."
        ),
    )


def _blank_entity_rows(
    per_entity: _EntityStarts, horizon: int, context: IndicatorContext
) -> list[list[object]]:
    blank = per_entity.blank(horizon)
    rows: list[list[object]] = []
    for level, label in ENTITY_LEVEL_LABELS.items():
        for entity, burn_in in sorted(per_entity.occurrences[level].items()):
            if entity not in blank[level]:
                continue
            if level == "system":
                rows.append([label, "", "", burn_in])
            else:
                names = context.bus_names if level == "bus" else context.hydro_names
                rows.append([label, entity, names.get(entity, str(entity)), burn_in])
    return rows


def _burn_in_leaves_blank(
    synthetic_reason: str | None,
    burn_in_occurrences: int,
    per_entity: _EntityStarts | None,
    horizon: int,
    context: IndicatorContext,
) -> Diagnostic | None:
    if per_entity is not None:
        rows = _blank_entity_rows(per_entity, horizon, context)
        if not rows:
            return None
        return Diagnostic(
            code="inflow-burn-in-exceeds-horizon",
            severity=Severity.INFO,
            category=_CATEGORY,
            title=(
                "Simulated inflows left blank: burn-in leaves less than one cycle "
                f"({len(rows)})"
            ),
            summary=(
                "The burn-in of each listed series leaves less than one cycle of "
                f"a simulation of {counted(horizon, 'season occurrence')}, so the "
                "Stochastic Model tab and the indicators file leave its simulated "
                "statistics blank. The other series, the history and the fitted "
                "model keep theirs."
            ),
            table=DiagnosticTable(
                columns=["Level", "ID", "Name", "Burn-in (occurrences)"],
                rows=rows,
                justify=["left", "right", "left", "right"],
            ),
        )
    if synthetic_reason != "burn_in_exceeds_horizon":
        return None
    return Diagnostic(
        code="inflow-burn-in-exceeds-horizon",
        severity=Severity.INFO,
        category=_CATEGORY,
        title="Simulated inflows not compared: burn-in covers the horizon",
        summary=(
            "The burn-in leaves out the first "
            f"{counted(burn_in_occurrences, 'season occurrence')} of a "
            f"simulation of {counted(horizon, 'season occurrence')}, so no "
            "simulated scenario is left to compare. The Stochastic Model tab "
            "and the indicators file leave the simulated side blank and keep "
            "the statistics of the history and of the fitted model where the "
            "case has them."
        ),
    )


def _model_moments_unavailable(
    table: pl.DataFrame, names: Mapping[int, str]
) -> Diagnostic | None:
    blank = (
        table.filter(
            (pl.col("side") == "model")
            & (pl.col("entity_type") == "hydro")
            & (pl.col("indicator") == "mean")
            & pl.col("null_reason").is_in(list(_MODEL_BLANK_REASONS))
        )
        .unique("entity_id")
        .sort("entity_id")
    )
    rows = [
        _plant_row(names, hydro_id, _MODEL_BLANK_REASONS[reason])
        for hydro_id, reason in blank.select("entity_id", "null_reason").iter_rows()
    ]
    if not rows:
        return None
    return Diagnostic(
        code="inflow-model-moments-unavailable",
        severity=Severity.INFO,
        category=_CATEGORY,
        title=f"Fitted-model inflow statistics left blank ({len(rows)})",
        summary=(
            "The dashboard leaves blank the fitted-model inflow statistics of the "
            "listed plants, for the reason shown. For a plant whose values differ "
            "within a season or whose model is not stationary, every statistic is "
            "blank, for the plant and for the buses and the SIN that include it. "
            "For a plant whose noise variance is above 1, its mean is blank, and "
            "so are the standard deviation, autocorrelation, negative share and "
            "correlations of the plant and of the buses and the SIN that include "
            "it. The historical and simulated statistics are not affected."
        ),
        table=DiagnosticTable(
            columns=["Hydro ID", "Name", "Reason"],
            rows=rows,
            justify=["right", "left", "left"],
        ),
    )


def _zero_variance(table: pl.DataFrame, names: Mapping[int, str]) -> Diagnostic | None:
    # The skewness of a series is null with zero_variance only when that series
    # is constant; a correlation is also null when just the other plant is.
    constant = table.filter(
        (pl.col("indicator") == "skewness")
        & (pl.col("entity_type") == "hydro")
        & (pl.col("null_reason") == "zero_variance")
    )
    plants = (
        constant.sort("entity_id", "season_id")
        .group_by("entity_id", maintain_order=True)
        .agg(
            pl.col("season_label").unique(maintain_order=True),
            pl.col("side").unique(),
        )
    )
    rows = [
        _plant_row(
            names,
            hydro_id,
            ", ".join(seasons),
            ", ".join(side.capitalize() for side in SIDES if side in sides),
        )
        for hydro_id, seasons, sides in plants.iter_rows()
    ]
    if not rows:
        return None
    return Diagnostic(
        code="inflow-zero-variance",
        severity=Severity.INFO,
        category=_CATEGORY,
        title=f"Inflow statistics undefined for constant series ({len(rows)})",
        summary=(
            "The listed plants have a constant inflow, with a standard deviation "
            "of zero, in some of the listed seasons on some of the listed sides, "
            "so the dashboard leaves blank the skewness, autocorrelations and "
            "correlations that divide by it."
        ),
        table=DiagnosticTable(
            columns=["Hydro ID", "Name", "Season", "Side"],
            rows=rows,
            justify=["right", "left", "left", "left"],
        ),
    )


def _history_plant_missing(
    synthetic: InflowScenarioSet | None,
    aggregate_ids: frozenset[int],
    names: Mapping[int, str],
) -> Diagnostic | None:
    if synthetic is None:
        return None
    rows = [
        _plant_row(names, hydro_id)
        for hydro_id in sorted(set(synthetic.entity_ids.tolist()) - aggregate_ids)
    ]
    if not rows:
        return None
    return Diagnostic(
        code="inflow-history-plant-missing",
        severity=Severity.INFO,
        category=_CATEGORY,
        title=f"Plants missing from the inflow history ({len(rows)})",
        summary=(
            "The listed plants are in the simulation but not in the inflow "
            "history, so the dashboard leaves them out of the bus and SIN series "
            "of the historical, simulated and fitted-model statistics."
        ),
        table=DiagnosticTable(
            columns=["Hydro ID", "Name"], rows=rows, justify=["right", "left"]
        ),
    )


def _history_partial_months(
    partial_months: Mapping[int, int], names: Mapping[int, str]
) -> Diagnostic | None:
    rows = [
        _plant_row(names, hydro_id, skipped)
        for hydro_id, skipped in sorted(partial_months.items())
    ]
    if not rows:
        return None
    return Diagnostic(
        code="inflow-history-partial-months",
        severity=Severity.INFO,
        category=_CATEGORY,
        title=f"Inflow history months left out ({len(rows)})",
        summary=(
            "Months the inflow history does not cover in full are left out of the "
            "historical statistics of the plants listed, as the fitted model "
            "leaves them out. The count covers the history years the statistics "
            "use."
        ),
        table=DiagnosticTable(
            columns=["Hydro ID", "Name", "Months skipped"],
            rows=rows,
            justify=["right", "left", "right"],
        ),
    )
