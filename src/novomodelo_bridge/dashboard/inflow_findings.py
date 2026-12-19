"""The findings about the inflow indicator table, as diagnostics."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import polars as pl

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    counted,
)
from novomodelo_bridge.novomodelo.inflow_burn_in import EntityStarts
from novomodelo_bridge.novomodelo.inflow_indicator_table import IndicatorContext
from novomodelo_bridge.novomodelo.inflow_indicators_schema import SIDES
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet
from novomodelo_bridge.novomodelo.inflow_settings import InflowScenarioSettings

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


def inflow_findings(
    settings: InflowScenarioSettings,
    context: IndicatorContext,
    table: pl.DataFrame,
    synthetic: InflowScenarioSet | None,
    synthetic_reason: str | None,
    burn_in_occurrences: int,
    per_entity: EntityStarts | None,
    horizon: int,
    partial_months: Mapping[int, int],
) -> list[Diagnostic]:
    """What *table* leaves blank or out of the bus and SIN series, one INFO
    diagnostic per kind of finding."""
    names = context.hydro_names
    findings = (
        _comparison_invalid(settings),
        _burn_in_leaves_blank(
            synthetic_reason, burn_in_occurrences, per_entity, horizon, context
        ),
        _model_moments_unavailable(table, names),
        _zero_variance(table, names),
        _history_plant_missing(synthetic, context.aggregate_ids, names),
        _history_partial_months(partial_months, names),
    )
    return [finding for finding in findings if finding is not None]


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
    per_entity: EntityStarts, horizon: int, context: IndicatorContext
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
    per_entity: EntityStarts | None,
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
