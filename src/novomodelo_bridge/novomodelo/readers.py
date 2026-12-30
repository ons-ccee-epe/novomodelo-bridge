"""Novomodelo simulation output readers for results comparison.

Reads Novomodelo simulation parquets using Polars lazy scanning and streaming aggregation to
compute scenario means matching the source model MEDIAS aggregation level.  Also reads
convergence data and hydro metadata.

Reader-failure contract: an absent OPTIONAL input yields a typed-empty
frame plus a ``report-file-missing`` note, or nothing when novomodelo or the
conversion writes that file only for a case with the entity it holds; a
present file without the columns a reader needs yields a typed-empty frame
plus a ``report-file-unreadable`` warning; a present-but-unreadable file, or an absent
REQUIRED input, raises a typed error (``NovomodeloReadError``, ``ValueError``,
or ``FileNotFoundError``) — never a silent empty, since an empty frame
from real-but-broken data fabricates a false zero-vs-zero match
(``.claude/rules/comments.md`` §4; reads route through this module per
``.claude/rules/bridge.md`` §5). This module and ``decomp_readers`` both
raise on present-but-corrupt data and differ only in which inputs they
treat as required — the source model's ``newave_readers`` instead
degrades every present-but-unparseable input to a typed-empty frame, a
genuine behaviour difference (see that module's docstring). Every
partition and system JSON this module reads is an optional input to the
degrading readers; the strict readers
:func:`read_novomodelo_required_entities` and
:func:`read_novomodelo_required_generic_constraints` instead raise
``SourceFileError`` for an absent file and ``FieldParseError`` for a
malformed one, and emit no diagnostic. A
present-but-unparseable system JSON that lists entities (lines, hydro
plants, thermal plants, non-controllable sources, buses), the case's
``constraints/generic_constraints.json``, or the run's training
``metadata.json`` degrades to an empty result with a
``report-file-unreadable`` warning whose effect is the same from every reader
of the file, since the report can go on without them; each of those entity
lists has one loader, built on :func:`_read_entity_list` under a public
``read_novomodelo_<file>`` name, that every degrading reader goes through.
The thermal and non-controllable-source bus maps of
:func:`read_novomodelo_bus_aggregates`, and every other present-but-corrupt
parquet or JSON, raise. :func:`read_novomodelo_fitted_inflow_inputs` instead
hands each present-but-unusable ``output/stochastic/`` file back as data and
emits nothing, so its caller reports it once.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from novomodelo_bridge.core.case_identity import (
    EntityNames,
    match_output_hydros,
    refuse_positional_case,
)
from novomodelo_bridge.core.coupling_auxiliary import (
    COUPLING_AUXILIARY_ID_OFFSET,
    is_coupling_auxiliary,
)
from novomodelo_bridge.core.diagnostics import (
    REPORT_FILES_CATEGORY,
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
    exception_reason,
    report_file_missing_diagnostic,
    report_file_unreadable_diagnostic,
)
from novomodelo_bridge.core.errors import (
    FieldParseError,
    NovomodeloOutputError,
    NovomodeloPartitionMissingError,
    SourceFileError,
)
from novomodelo_bridge.core.hydro_geometry import declared_storage_ranges
from novomodelo_bridge.core.pandas_utils import as_int
from novomodelo_bridge.core.tolerances import BIG_M, floats_differ
from novomodelo_bridge.novomodelo.case_io import (
    case_dir_for,
    read_conversion_bridge_version,
    resolve_hydro_productivities,
)
from novomodelo_bridge.novomodelo.constraint_expr import (
    BLOCK_HOURS_SCHEMA,
    GenericConstraintEcho,
    ResolvedGenericConstraints,
    resolve_generic_constraints,
    undrawn_bound_rows,
)
from novomodelo_bridge.novomodelo.cost_categories import (
    NOVOMODELO_COST_COMPONENT_COLUMNS,
)
from novomodelo_bridge.novomodelo.hydro_derived import with_pumped_flows
from novomodelo_bridge.novomodelo.row_layout import (
    stage_level_rows,
    with_stage_values,
)
from novomodelo_bridge.novomodelo.scenario_weights import UNIFORM, ScenarioWeights

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator

_LOG = logging.getLogger(__name__)

#: What a report leaves out without each file, completing ``"<file> was not
#: found, so ..."`` and ``"<file> could not be read, so ..."``; every reader
#: of the file passes the same one, so its finding is reported once.
_HYDROS_EFFECT = (
    "the report shows the hydro plants without their names and cadastro data, "
    "leaves out the results it matches, places or classifies by plant, and "
    "counts each plant's minimum storage as zero in the generic constraints' "
    "bounds."
)
_THERMALS_EFFECT = (
    "the report shows the thermal plants without their names and leaves out "
    "the results it matches or places by plant."
)
_NON_CONTROLLABLE_SOURCES_EFFECT = (
    "the report shows the non-controllable sources without their names and "
    "leaves their generation out of the generation by bus."
)
_BUSES_EFFECT = "the report shows the buses without their names."


class NovomodeloReadError(NovomodeloOutputError):
    """A Novomodelo output file/dir existed but could not be read or parsed.

    Raised when a reader fails while reading an *already-confirmed-present*
    Novomodelo output (parquet/dir/JSON) that feeds the bounds/results comparison.
    A genuinely **absent** optional output must still yield an empty frame
    (never this error) — only a real read/schema/dtype failure on existing
    data raises, so the comparison engine never silently treats unreadable
    output as "no divergence".
    """


def _stages_files(novomodelo_output_dir: Path) -> list[Path]:
    """The existing ``stages.json`` files, the case directory's before the
    output directory's."""
    candidates = [
        case_dir_for(novomodelo_output_dir) / "stages.json",
        novomodelo_output_dir / "stages.json",
    ]
    return [p for p in candidates if p.exists()]


def _stages_documents(novomodelo_output_dir: Path) -> Iterator[dict]:
    """Each readable ``stages.json`` JSON object, the case directory's before
    the output directory's."""
    for p in _stages_files(novomodelo_output_dir):
        try:
            with p.open(encoding="utf-8") as f:
                parsed = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(parsed, dict):
            yield parsed


def _parsed_stages(novomodelo_output_dir: Path) -> Iterator[list[dict]]:
    """Each readable ``stages.json`` ``"stages"`` list, the case directory's
    before the output directory's."""
    for document in _stages_documents(novomodelo_output_dir):
        yield document.get("stages", [])


def _load_block_hours(novomodelo_output_dir: Path) -> pl.DataFrame | None:
    """Load block hours from stages.json as a Polars DataFrame.

    Returns DataFrame with columns ``stage_id``, ``block_id``, ``hours``
    or None if stages.json cannot be found or parsed.
    """
    for stages in _parsed_stages(novomodelo_output_dir):
        try:
            rows = [
                {
                    "stage_id": stage["id"],
                    "block_id": block["id"],
                    "hours": block["hours"],
                }
                for stage in stages
                for block in stage.get("blocks", [])
            ]
            if rows:
                return pl.DataFrame(rows).cast(BLOCK_HOURS_SCHEMA)
        except Exception:
            continue
    return None


@dataclass(frozen=True)
class StageSeasons:
    """The season of each study stage of ``stages.json`` and the season cycle.

    Season and stage ids are 0-based. ``cycle_type`` is ``None`` exactly when
    ``stages.json`` declares no ``season_definitions``; ``labels`` then names
    each season seen by its id. ``month_start`` is the 1-based calendar month,
    for the seasons that declare one. ``stage_hours`` sums each stage's block
    hours, and leaves out a stage without blocks.
    """

    cycle_type: str | None
    labels: dict[int, str]
    month_start: dict[int, int]
    stage_season: dict[int, int]
    stage_hours: dict[int, float]

    @property
    def cycle_length(self) -> int:
        """The seasons the cycle declares, else one past the highest season seen."""
        if self.cycle_type is not None:
            return len(self.labels)
        return max(self.stage_season.values()) + 1

    def stages_by_season(self) -> dict[int, list[int]]:
        """``{season_id: [stage_id, ...]}``, the stages in ``stages.json`` order."""
        by_season: dict[int, list[int]] = {}
        for stage_id, season_id in self.stage_season.items():
            by_season.setdefault(season_id, []).append(stage_id)
        return by_season


def read_novomodelo_stage_seasons(novomodelo_output_dir: Path) -> StageSeasons | None:
    """The :class:`StageSeasons` of the first readable ``stages.json`` with a
    stage that has a ``season_id``, the case directory's before the output
    directory's.

    ``None`` means no such file. Test ``is None``, never truthiness.
    """
    for document in _stages_documents(novomodelo_output_dir):
        stages = document.get("stages", [])
        stage_season = {
            int(stage["id"]): int(stage["season_id"])
            for stage in stages
            if stage.get("season_id") is not None
        }
        if not stage_season:
            continue
        definitions = document.get("season_definitions")
        if isinstance(definitions, dict):
            cycle_type = definitions.get("cycle_type")
            declared = definitions.get("seasons", [])
            labels = {
                int(season["id"]): season.get("label", str(season["id"]))
                for season in declared
            }
            month_start = {
                int(season["id"]): int(season["month_start"])
                for season in declared
                if season.get("month_start") is not None
            }
        else:
            cycle_type = None
            labels = {
                season_id: str(season_id)
                for season_id in sorted(set(stage_season.values()))
            }
            month_start = {}
        return StageSeasons(
            cycle_type=cycle_type,
            labels=labels,
            month_start=month_start,
            stage_season=stage_season,
            stage_hours={
                int(stage["id"]): float(
                    sum(block["hours"] for block in stage["blocks"])
                )
                for stage in stages
                if stage.get("blocks")
            },
        )
    return None


_SEASONAL_STATS_FILE = "inflow_seasonal_stats.parquet"
_AR_COEFFICIENTS_FILE = "inflow_ar_coefficients.parquet"
_ANNUAL_COMPONENT_FILE = "inflow_annual_component.parquet"
_CORRELATION_FILE = "correlation.json"
_INFLOW_KEY_COLUMNS = ("hydro_id", "stage_id", "lag")


@dataclass(frozen=True)
class FittedInflowInputs:
    """The fitted inflow model novomodelo writes to ``output/stochastic/``.

    A field is ``None`` when its file is absent, or present but unusable;
    ``problems`` holds one ``(file name, reason)`` per unusable file, and the
    caller that sees them emits the diagnostic. ``annual_component`` is an
    empty frame, not ``None``, for a model without an annual component.
    ``stage_id`` is 0-based; the keys are ``Int64``.
    """

    seasonal_stats: pl.DataFrame | None
    ar_coefficients: pl.DataFrame | None
    annual_component: pl.DataFrame | None
    correlation: dict | None
    problems: tuple[tuple[str, str], ...]


def _read_inflow_parquet(
    path: Path, columns: tuple[str, ...]
) -> tuple[pl.DataFrame | None, str | None]:
    """*columns* of *path*, and why the file cannot give them; both ``None``
    when it is absent."""
    if not path.exists():
        return None, None
    try:
        present = pl.read_parquet_schema(path)
        missing = [column for column in columns if column not in present]
        if missing:
            return None, f"no {missing[0]} column"
        frame = pl.read_parquet(path, columns=list(columns)).cast(
            {key: pl.Int64 for key in _INFLOW_KEY_COLUMNS if key in columns}
        )
    except (pl.exceptions.PolarsError, OSError) as exc:
        return None, exception_reason(exc)
    return frame, None


def _correlation_group_problem(profile: str, index: int, group: object) -> str | None:
    where = f"group {index} of profile {profile}"
    if not isinstance(group, dict):
        return f"{where} is not an object"
    entities, matrix = group.get("entities"), group.get("matrix")
    if not isinstance(entities, list) or not all(
        isinstance(entity, dict) and "type" in entity and type(entity.get("id")) is int
        for entity in entities
    ):
        return f"{where} has no entities with a type and an integer id"
    if not isinstance(matrix, list) or not all(isinstance(row, list) for row in matrix):
        return f"{where} has no matrix of rows"
    if len({len(row) for row in matrix}) > 1:
        return f"{where} has a matrix with rows of different lengths"
    columns = len(matrix[0]) if matrix else 0
    if len(matrix) != len(entities) or columns != len(entities):
        return (
            f"{where} has a {len(matrix)}x{columns} matrix for {len(entities)} entities"
        )
    if not all(
        isinstance(value, int | float) and not isinstance(value, bool)
        for row in matrix
        for value in row
    ):
        return f"{where} has a matrix value that is not a number"
    return None


def correlation_file_problem(data: object) -> str | None:
    """Why *data*, a parsed ``correlation.json``, cannot be used: what it lacks,
    or ``None`` when it has the shape :func:`fitted_inflow_model` reads."""
    if not isinstance(data, dict):
        return "no JSON object"
    profiles = data.get("profiles")
    if not isinstance(profiles, dict):
        return "no correlation profiles"
    for name, profile in profiles.items():
        groups = (
            profile.get("correlation_groups") if isinstance(profile, dict) else None
        )
        if not isinstance(groups, list):
            return f"profile {name} has no list of correlation groups"
        for index, group in enumerate(groups):
            if problem := _correlation_group_problem(name, index, group):
                return problem
    schedule = data.get("schedule", [])
    if not isinstance(schedule, list):
        return "no schedule list"
    for index, entry in enumerate(schedule):
        if not (
            isinstance(entry, dict)
            and type(entry.get("stage_id")) is int
            and isinstance(entry.get("profile_name"), str)
        ):
            return f"schedule entry {index} has no integer stage_id and string profile_name"
    if "default" not in profiles and len(profiles) != 1:
        return f"{len(profiles)} correlation profiles and none is named default"
    return None


def _read_correlation_json(path: Path) -> tuple[dict | None, str | None]:
    """*path*'s correlation document, and why the file cannot give one; both
    ``None`` when it is absent."""
    if not path.exists():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, exception_reason(exc)
    problem = correlation_file_problem(data)
    return (None, problem) if problem else (data, None)


def read_novomodelo_fitted_inflow_inputs(
    novomodelo_output_dir: Path,
) -> FittedInflowInputs | None:
    """The :class:`FittedInflowInputs` of ``output/stochastic/``, each file
    read on its own.

    ``None`` means no ``output/stochastic/`` directory. Test ``is None``,
    never truthiness. Emits no diagnostic.
    """
    stochastic_dir = novomodelo_output_dir / "stochastic"
    if not stochastic_dir.exists():
        return None
    seasonal_stats, stats_reason = _read_inflow_parquet(
        stochastic_dir / _SEASONAL_STATS_FILE,
        ("hydro_id", "stage_id", "mean_m3s", "std_m3s"),
    )
    ar_coefficients, ar_reason = _read_inflow_parquet(
        stochastic_dir / _AR_COEFFICIENTS_FILE,
        ("hydro_id", "stage_id", "lag", "coefficient"),
    )
    annual_component, annual_reason = _read_inflow_parquet(
        stochastic_dir / _ANNUAL_COMPONENT_FILE,
        (
            "hydro_id",
            "stage_id",
            "annual_coefficient",
            "annual_std_m3s",
        ),
    )
    correlation, correlation_reason = _read_correlation_json(
        stochastic_dir / _CORRELATION_FILE
    )
    reasons = (
        (_SEASONAL_STATS_FILE, stats_reason),
        (_AR_COEFFICIENTS_FILE, ar_reason),
        (_ANNUAL_COMPONENT_FILE, annual_reason),
        (_CORRELATION_FILE, correlation_reason),
    )
    return FittedInflowInputs(
        seasonal_stats=seasonal_stats,
        ar_coefficients=ar_coefficients,
        annual_component=annual_component,
        correlation=correlation,
        problems=tuple((name, reason) for name, reason in reasons if reason),
    )


def _scenario_stage_means(
    lf: pl.LazyFrame,
    id_col: str,
    flow_cols: list[str],
    stage_cols: list[str],
    block_hours: pl.DataFrame | None,
    weights: ScenarioWeights,
    *,
    summed_cols: Sequence[str] = (),
) -> pl.LazyFrame:
    """The expected stage value of each column per ``entity_id``/``stage_id``:
    each scenario's :func:`_weighted_scenario_values`, averaged with *weights*."""
    per_scenario = weights.attach(
        _weighted_scenario_values(
            lf, id_col, flow_cols, stage_cols, block_hours, summed_cols=summed_cols
        )
    )
    return per_scenario.group_by("entity_id", "stage_id").agg(
        [weights.mean(c) for c in [*flow_cols, *stage_cols, *summed_cols]]
    )


def read_novomodelo_scenario_weights(novomodelo_output_dir: Path) -> ScenarioWeights:
    """Each simulation scenario's probability, from ``scenario_summary.parquet``.

    novomodelo leaves ``probability`` null when it samples the scenarios,
    which then weigh the same, and sets it on every scenario when it
    enumerates the leaf paths of the policy graph. A run without the file
    (training only) weighs its scenarios the same.

    Raises:
        NovomodeloReadError: The file is unreadable, or only some scenarios
            carry a probability.
    """
    simulation_dir = novomodelo_output_dir / "simulation"
    path = simulation_dir / "scenario_summary.parquet"
    if not path.is_file():
        if simulation_dir.is_dir():
            emit(
                Diagnostic(
                    code="scenario-probabilities-missing",
                    severity=Severity.WARNING,
                    category=REPORT_FILES_CATEGORY,
                    title="Simulation scenarios averaged with equal weights",
                    summary=(
                        "The run output has no "
                        "simulation/scenario_summary.parquet, so the report "
                        "averages the simulation scenarios with equal weights. "
                        "A run that enumerated the policy graph's scenarios "
                        "weighs each by its probability, and its expected "
                        "values differ from the report's."
                    ),
                    notes=[f"Path: {path}"],
                ),
                logger=_LOG,
            )
        return UNIFORM
    try:
        summary = pl.read_parquet(path, columns=["scenario_id", "probability"])
    except Exception as exc:
        raise NovomodeloReadError(f"Failed to read {path}") from exc
    missing = summary["probability"].null_count()
    if missing == summary.height:
        return UNIFORM
    if missing:
        raise NovomodeloReadError(
            f"{path}: {missing} of {summary.height} scenarios have no probability"
        )
    return ScenarioWeights.from_probabilities(
        summary["scenario_id"].to_list(), summary["probability"].to_list()
    )


@dataclass(frozen=True)
class SimulationRun:
    """What ``output/simulation/`` says about the simulation that wrote it.

    ``status`` and ``failed_scenarios`` come from ``metadata.json``, and
    ``scenario_ids``, ascending, from ``scenario_summary.parquet``. Without
    its file each holds ``None``, ``0`` and ``None``. Whether the run is
    complete is the caller's judgment.

    A ``metadata.json`` without ``scenarios.failed`` gives 0 failed scenarios:
    from novomodelo 0.24.0 a failed scenario fails the run, which then writes no
    ``metadata.json``.
    """

    status: str | None
    failed_scenarios: int
    scenario_ids: tuple[int, ...] | None


def _read_simulation_metadata(path: Path) -> tuple[str, int]:
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        raise NovomodeloReadError(f"Failed to read {path}") from exc
    status = data.get("status") if isinstance(data, dict) else None
    scenarios = data.get("scenarios") if isinstance(data, dict) else None
    failed = scenarios.get("failed", 0) if isinstance(scenarios, dict) else None
    if (
        not isinstance(status, str)
        or not isinstance(failed, int)
        or isinstance(failed, bool)
    ):
        raise NovomodeloReadError(
            f'{path}: expected a text "status" and a "scenarios" object whose'
            ' "failed", when present, is an integer'
        )
    return status, failed


def _read_simulation_scenario_ids(path: Path) -> tuple[int, ...]:
    try:
        ids = pl.read_parquet(path, columns=["scenario_id"])["scenario_id"].cast(
            pl.Int64
        )
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise NovomodeloReadError(f"Failed to read {path}") from exc
    if ids.null_count():
        raise NovomodeloReadError(
            f"{path}: {ids.null_count()} of {ids.len()} scenarios have no scenario_id"
        )
    return tuple(sorted(ids.to_list()))


def read_novomodelo_simulation_run(novomodelo_output_dir: Path) -> SimulationRun | None:
    """The :class:`SimulationRun` of ``output/simulation/``; ``None`` when that
    directory is absent.

    Emits no diagnostic: a file the directory lacks is the caller's finding.

    Raises:
        NovomodeloReadError: A present ``metadata.json`` is not a JSON object
            with a text ``status`` and a ``scenarios`` object whose ``failed``,
            when present, is an integer, or a present
            ``scenario_summary.parquet`` has no readable ``scenario_id`` column.
    """
    simulation_dir = novomodelo_output_dir / "simulation"
    if not simulation_dir.is_dir():
        return None
    status, failed = None, 0
    metadata_path = simulation_dir / "metadata.json"
    if metadata_path.exists():
        status, failed = _read_simulation_metadata(metadata_path)
    scenario_ids = None
    summary_path = simulation_dir / "scenario_summary.parquet"
    if summary_path.exists():
        scenario_ids = _read_simulation_scenario_ids(summary_path)
    return SimulationRun(status, failed, scenario_ids)


def read_novomodelo_block_hours(novomodelo_output_dir: Path) -> pl.DataFrame:
    """``stage_id``/``block_id``/``hours`` from ``stages.json`` (empty when absent)."""
    block_hours = _load_block_hours(novomodelo_output_dir)
    if block_hours is None:
        return pl.DataFrame(schema=BLOCK_HOURS_SCHEMA)
    return block_hours


def read_novomodelo_stage_risk_aversion(
    novomodelo_output_dir: Path,
) -> dict[int, float] | None:
    """``{stage id: weight on the CVaR tail term}`` from ``stages.json``; 0.0 is
    risk-neutral.

    Reads the first non-empty stage list :func:`_parsed_stages` yields. A stage
    weighs 0.0 for the string ``expectation`` (ASCII case-insensitive, as the
    solver reads it) or for no ``risk_measure``, and its ``lambda`` for a CVaR
    object.

    ``{}`` means no ``stages.json`` was found, taken as risk-neutral. ``None``
    means the measure is unknown, with a ``report-file-unreadable`` warning: a
    ``stages.json`` is present but yields no stage list, or a stage has no
    integer ``id`` or a measure the solver would not read as expectation or CVaR.
    Test ``is None``, never truthiness.
    """
    files = _stages_files(novomodelo_output_dir)
    if not files:
        return {}
    reason = "no list of stages"
    for stages in _parsed_stages(novomodelo_output_dir):
        if isinstance(stages, list) and stages:
            weighted = [_stage_risk_weight(stage) for stage in stages]
            known = [pair for pair in weighted if pair is not None]
            if len(known) == len(weighted):
                return dict(known)
            reason = "a stage without a risk measure the report can read"
            break
    emit(
        report_file_unreadable_diagnostic(
            "stages.json",
            files[0],
            "the report cannot tell whether the run is risk-averse and does not "
            "judge its upper bound.",
            reason,
        ),
        logger=_LOG,
    )
    return None


@dataclass(frozen=True)
class StageCount:
    """The stage count of a case's ``stages.json`` and where its stage 0 starts."""

    count: int  # stages with a non-negative id, post-study included
    first_start: date | None
    directory: Path


_STAGE_COUNT_EFFECT = "the comparison takes the deck's study and post-study months."


def read_novomodelo_stage_count(novomodelo_output_dir: Path) -> StageCount | None:
    """The :class:`StageCount` of the first ``stages.json`` found, the case
    directory's before the output directory's.

    ``None`` means no ``stages.json`` was found, or one was found and could
    not be used, with a ``report-file-unreadable`` warning. A broken file never
    falls back to the other location, so ``directory`` is the one whose file
    was read. Test ``is None``, never truthiness.
    """
    files = _stages_files(novomodelo_output_dir)
    if not files:
        return None
    path = files[0]
    try:
        with path.open(encoding="utf-8") as f:
            parsed = json.load(f)
    except (OSError, ValueError) as exc:
        reason = exception_reason(exc)
    else:
        if not isinstance(parsed, dict):
            reason = "not a JSON object"
        elif not (isinstance(stages := parsed.get("stages"), list) and stages):
            reason = "no list of stages"
        elif not all(isinstance(s, dict) and type(s.get("id")) is int for s in stages):
            reason = "a stage without an integer id"
        else:
            start = next((s.get("start_date") for s in stages if s["id"] == 0), None)
            first_start = None
            if isinstance(start, str):
                with suppress(ValueError):
                    first_start = date.fromisoformat(start)
            return StageCount(
                count=sum(1 for s in stages if s["id"] >= 0),
                first_start=first_start,
                directory=path.parent,
            )
    emit(
        report_file_unreadable_diagnostic(
            "stages.json", path, _STAGE_COUNT_EFFECT, reason
        ),
        logger=_LOG,
    )
    return None


def _stage_risk_weight(stage: object) -> tuple[int, float] | None:
    """``(id, weight)`` of one ``stages.json`` stage, ``None`` when it has no
    integer ``id`` or a ``risk_measure`` other than ``expectation`` or a CVaR
    object with a numeric ``lambda``."""
    if not isinstance(stage, dict) or type(stage.get("id")) is not int:
        return None
    measure = stage.get("risk_measure", "expectation")
    if isinstance(measure, str):
        # Mirrors the solver's eq_ignore_ascii_case: strip() would read as
        # expectation the " expectation" the solver rejects.
        if measure.isascii() and measure.lower() == "expectation":
            return stage["id"], 0.0
        return None
    cvar = measure.get("cvar") if isinstance(measure, dict) else None
    weight = cvar.get("lambda") if isinstance(cvar, dict) else None
    if isinstance(weight, (int, float)) and not isinstance(weight, bool):
        return stage["id"], float(weight)
    return None


#: novomodelo's resolved generic-constraint echo, relative to the ``output/``
#: directory: the LP rows with their bounds, then the terms of each row.
_GENERIC_CONSTRAINT_ECHO = (
    Path("generic_constraints") / "rows.parquet",
    Path("generic_constraints") / "terms.parquet",
)


def read_novomodelo_generic_constraint_echo(
    novomodelo_output_dir: Path,
) -> GenericConstraintEcho | None:
    """Read novomodelo's resolved generic-constraint echo, or ``None`` when a
    file is absent."""
    paths = [novomodelo_output_dir / relative for relative in _GENERIC_CONSTRAINT_ECHO]
    for relative, path in zip(_GENERIC_CONSTRAINT_ECHO, paths, strict=True):
        if not path.exists():
            emit(
                report_file_missing_diagnostic(
                    f"output/{relative.as_posix()}",
                    path,
                    "the report leaves out the terms, bounds and values of the "
                    "generic constraints.",
                ),
                logger=_LOG,
            )
            return None
    rows, terms = (_read_echo_file(path) for path in paths)
    return GenericConstraintEcho(rows, terms)


def _read_echo_file(path: Path) -> pl.DataFrame:
    try:
        return pl.read_parquet(path)
    except Exception as exc:
        raise NovomodeloReadError(f"Failed to read {path}") from exc


def _undrawn_bounds_diagnostic(
    undrawn: pl.DataFrame, constraints: list[dict]
) -> Diagnostic:
    """INFO listing the generic constraints whose limits the report does not draw."""
    names = {c.get("id"): c.get("name", "") for c in constraints}
    rows = [
        [
            cid,
            names.get(cid, ""),
            ", ".join(
                reason
                for reason, flagged in (
                    ("activation condition", conditional),
                    ("lower bound per solve", lower),
                    ("upper bound per solve", upper),
                )
                if flagged
            ).capitalize(),
        ]
        for cid, lower, upper, conditional in undrawn.iter_rows()
    ]
    return Diagnostic(
        code="generic-constraint-limit-not-drawn",
        severity=Severity.INFO,
        category=REPORT_FILES_CATEGORY,
        title=f"Generic constraint limits not drawn ({len(rows)})",
        summary=(
            "The run evaluates a bound of the listed generic constraints in each "
            "solve, or holds them only where their activation condition does, so "
            "the report shows no fixed limit for those rows. Their left-hand side "
            "is shown."
        ),
        table=DiagnosticTable(columns=["Constraint ID", "Name", "Reason"], rows=rows),
    )


def read_novomodelo_generic_constraints(novomodelo_case_dir: Path) -> list[dict]:
    """``constraints/generic_constraints.json``'s constraints, by
    :func:`_read_entity_list`'s contract; an absent file is a case without
    generic constraints.

    The objects are sense-free (no ``sense`` key): a label's direction comes
    from the bounds' endpoints (see
    :func:`novomodelo_bridge.core.generic_constraint_format.shape_from_bounds`).
    """
    path = novomodelo_case_dir / "constraints" / "generic_constraints.json"
    if not path.exists():
        return []
    return _read_entity_list(
        path,
        "constraints/generic_constraints.json",
        "the report leaves out the generic constraints.",
        key="constraints",
        entity=("constraint", "constraints"),
    )


def read_novomodelo_resolved_generic_constraints(
    novomodelo_case_dir: Path, novomodelo_output_dir: Path
) -> ResolvedGenericConstraints:
    """The case's generic constraints with the coefficients and bounds novomodelo built.

    See :func:`novomodelo_bridge.novomodelo.constraint_expr.resolve_generic_constraints`;
    terms and bounds are empty when the run wrote no
    ``generic_constraints/rows.parquet`` and ``terms.parquet``, which are read
    only when the case has generic constraints. Emits one INFO listing the
    constraints with a row whose limit the report does not draw (see
    :func:`novomodelo_bridge.novomodelo.constraint_expr.fixed_bounds`).
    """
    min_storage = {
        hid: meta["min_storage_hm3"]
        for hid, meta in read_novomodelo_hydro_metadata(novomodelo_output_dir).items()
    }
    constraints = read_novomodelo_generic_constraints(novomodelo_case_dir)
    resolved = resolve_generic_constraints(
        constraints,
        read_novomodelo_generic_constraint_echo(novomodelo_output_dir)
        if constraints
        else None,
        min_storage,
    )
    undrawn = undrawn_bound_rows(resolved.bounds)
    if not undrawn.is_empty():
        emit(_undrawn_bounds_diagnostic(undrawn, constraints), logger=_LOG)
    return resolved


def scan_simulation_entity(
    novomodelo_output_dir: Path,
    entity: str,
) -> pl.LazyFrame | None:
    """Scan hive-partitioned simulation parquets for *entity*.

    Returns a LazyFrame or None if the directory does not exist or holds no
    parquet file, which is no finding: novomodelo writes no partition for an
    entity type the case lacks, and no simulation directory for a run without
    that phase. Rows of coupling auxiliary plants are left out
    (:func:`without_coupling_auxiliaries`).

    Parameters
    ----------
    novomodelo_output_dir:
        Path to the Novomodelo ``output/`` directory.
    entity:
        Entity subdirectory name (e.g., ``"hydros"``, ``"thermals"``,
        ``"buses"``).
    """
    sim_dir = novomodelo_output_dir / "simulation" / entity
    if not sim_dir.is_dir() or not any(sim_dir.rglob("*.parquet")):
        _LOG.debug("simulation directory not found: %s", sim_dir)
        return None

    pattern = sim_dir / "**/*.parquet"
    try:
        lf = pl.scan_parquet(pattern, hive_partitioning=True)
        # ``scan_parquet`` is lazy and will not surface a malformed/corrupt
        # file until the schema or data is actually touched.  Probe the
        # schema eagerly so a present-but-unreadable parquet raises here —
        # the single choke point every simulation reader shares — instead of
        # leaking a raw polars error past each reader's narrower try/except.
        lf.collect_schema()
    except Exception as exc:
        raise NovomodeloReadError(f"Failed to scan parquets in {sim_dir}") from exc

    return without_coupling_auxiliaries(lf)


def without_coupling_auxiliaries(lf: pl.LazyFrame) -> pl.LazyFrame:
    """*lf* without the rows of the coupling auxiliary plants a converted DECOMP
    case carries, which no deck holds; a frame without ``hydro_id`` is *lf*."""
    if "hydro_id" not in lf.collect_schema():
        return lf
    return lf.filter(pl.col("hydro_id") < COUPLING_AUXILIARY_ID_OFFSET)


def read_novomodelo_output_hydro_ids(novomodelo_output_dir: Path) -> frozenset[int]:
    """:func:`read_novomodelo_output_ids` of the run's hydro results."""
    return read_novomodelo_output_ids(novomodelo_output_dir, "hydros", "hydro_id")


def read_novomodelo_output_ids(
    novomodelo_output_dir: Path, entity: str, id_column: str
) -> frozenset[int]:
    """The ids in *id_column* of the run's ``simulation/<entity>/`` partition,
    coupling auxiliary plants left out; empty for a run that wrote no results
    of *entity*, such as one stopped before its first scenario, whose directory
    novomodelo creates empty (as ``probe_simulation_entity`` treats it).

    Reads the *id_column* column alone.

    Raises:
        NovomodeloReadError: the partition is present but cannot be read.
    """
    sim_dir = novomodelo_output_dir / "simulation" / entity
    if next(sim_dir.rglob("*.parquet"), None) is None:
        return frozenset()
    lf = scan_simulation_entity(novomodelo_output_dir, entity)
    if lf is None or id_column not in lf.collect_schema():
        return frozenset()
    try:
        ids = lf.select(id_column).unique().collect(engine="streaming")
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise NovomodeloReadError(f"Failed to read parquets in {sim_dir}") from exc
    return frozenset(int(entity_id) for entity_id in ids[id_column])


def refuse_case_numbered_by_position(
    novomodelo_output_dir: Path,
    case_hydro_ids: Iterable[int] | None = None,
    *,
    output: str = "the run output",
) -> None:
    """Refuse a run output whose case numbers its plants by position
    (:func:`~novomodelo_bridge.core.case_identity.refuse_positional_case`).

    The version comes from the conversion manifest of the case directory, then
    of the output directory. *case_hydro_ids* defaults to the plants of the
    case's ``system/hydros.json`` (:func:`read_novomodelo_hydros`); when there is
    none, the ids of the run's hydro results stand for them.

    Raises:
        CaseNumberedByPositionError: the case was converted before 0.24.0.
        NovomodeloReadError: the run's hydro results are needed, are present and
            cannot be read.
    """
    if case_hydro_ids is None:
        case_hydro_ids = [
            hydro["id"] for hydro in read_novomodelo_hydros(novomodelo_output_dir)
        ]
    hydro_ids = list(case_hydro_ids) or read_novomodelo_output_hydro_ids(
        novomodelo_output_dir
    )
    version = read_conversion_bridge_version(case_dir_for(novomodelo_output_dir))
    if version is None:
        version = read_conversion_bridge_version(novomodelo_output_dir)
    refuse_positional_case(version, hydro_ids, output=output)


def refuse_stale_run_output(
    novomodelo_output_dir: Path,
    case_hydro_ids: Iterable[int] | None = None,
    *,
    deck_hydro_ids: Callable[[], Iterable[int]] | None = None,
    output: str = "the run output",
) -> None:
    """Refuse a run output that holds a hydro id its case does not hold.

    *case_hydro_ids* defaults to the plants of the case's ``system/hydros.json``
    (:func:`read_novomodelo_hydros`). A case without a plant has no ids to hold
    the run to, so the check passes, unless *deck_hydro_ids* is given: it then
    gives the ids that stand in for the case's, and is called only when the run
    output holds a hydro. *output* names the run output in the message, as in
    :func:`~novomodelo_bridge.core.case_identity.match_output_hydros`.

    Raises:
        StaleRunOutputError: the run output holds a hydro id the case lacks.
        NovomodeloReadError: the run's hydro results are present but cannot be
            read.
    """
    if case_hydro_ids is None:
        case_hydro_ids = [
            hydro["id"] for hydro in read_novomodelo_hydros(novomodelo_output_dir)
        ]
    case_ids = frozenset(case_hydro_ids)
    if case_ids:
        match_output_hydros(
            case_ids,
            read_novomodelo_output_hydro_ids(novomodelo_output_dir),
            output=output,
        )
    elif deck_hydro_ids is not None:
        output_ids = read_novomodelo_output_hydro_ids(novomodelo_output_dir)
        if output_ids:
            match_output_hydros(deck_hydro_ids(), output_ids, output=output)


# The seven physical columns novomodelo's writer puts in each
# ``hydro_bus_generation`` data.parquet, plus ``scenario_id`` which
# ``hive_partitioning=True`` derives from the ``scenario_id=NNNN`` partition
# directory name rather than storing it in the file itself. Shared by the
# present-but-empty fallback frame and the docstring below.
_HYDRO_BUS_GENERATION_SCHEMA: dict[str, type[pl.DataType]] = {
    "stage_id": pl.Int32,
    "block_id": pl.Int32,
    "hydro_id": pl.Int32,
    "bus_id": pl.Int32,
    "turbined_m3s": pl.Float64,
    "generation_mw": pl.Float64,
    "generation_mwh": pl.Float64,
    "scenario_id": pl.Int64,
}


def read_novomodelo_hydro_bus_generation(novomodelo_output_dir: Path) -> pl.LazyFrame:
    """Scan novomodelo's ``simulation/hydro_bus_generation/`` partition.

    Partition layout: ``simulation/hydro_bus_generation/scenario_id=NNNN/data.parquet``.
    Returns a LazyFrame with the seven physical columns novomodelo writes —
    ``stage_id``, ``block_id`` (nullable: a stage-level row has no single
    representative block), ``hydro_id``, ``bus_id``, ``turbined_m3s``,
    ``generation_mw``, ``generation_mwh`` — plus ``scenario_id``, which
    ``hive_partitioning=True`` derives from the partition directory rather
    than the file contents. ``scenario_id`` is kept (unlike the aggregated
    ``read_novomodelo_*_means`` readers in this module) because this reader does
    no aggregation of its own: per-scenario grouping/weighting is left to the
    caller.

    ``generation_mwh`` is **already hours-weighted energy** — novomodelo applies
    the ``× blocks[].hours`` weighting on the writer side. Use it directly
    for energy aggregates (e.g. ``.sum()`` per bus/stage); do **not**
    multiply it by ``stages.json`` ``blocks[].hours`` again, or the weighting
    is applied twice. This is the one deliberate exception to this module's
    standing rule of weighting every per-block parquet column by block
    hours — weight ``generation_mw`` by hours only where a genuine power
    figure (not an energy total) is required.

    Absence vs. present-but-empty
    -------------------------------------------------
    Unlike every other reader in this module, this one does **not** treat a
    missing partition as "nothing to report": the compare layer reads this
    partition with no fallback, so absence means the run did not write it,
    not that there is no hydro-bus generation.

    Raises
    ------
    NovomodeloPartitionMissingError
        If ``simulation/hydro_bus_generation/`` does not exist under
        *novomodelo_output_dir*. The message names the missing directory and
        tells the caller to re-run novomodelo rather than trust an empty result.

    A directory that exists but holds no scenario parquet files is a
    different, legitimate state — real, if odd — and is propagated as an
    empty LazyFrame matching the schema above, with a ``Diagnostic``
    recorded, instead of being conflated with absence or raised as a
    :class:`NovomodeloReadError`.
    """
    sim_dir = novomodelo_output_dir / "simulation" / "hydro_bus_generation"
    if not sim_dir.is_dir():
        raise NovomodeloPartitionMissingError(
            f"Novomodelo output partition not found: {sim_dir}. The run did "
            "not write the hydro_bus_generation partition the comparison reads.",
            path=str(sim_dir),
        )

    if next(sim_dir.rglob("*.parquet"), None) is None:
        emit(
            Diagnostic(
                code="hydro-bus-generation-partition-empty",
                severity=Severity.WARNING,
                category="Compare data",
                title="Hydro generation per bus missing from the run output",
                summary=(
                    "The run output's simulation/hydro_bus_generation "
                    "directory has no scenario files, so the generation of "
                    "each hydro plant per bus reads as empty."
                ),
                notes=[f"Directory: {sim_dir}"],
            ),
            logger=_LOG,
        )
        return pl.LazyFrame(schema=_HYDRO_BUS_GENERATION_SCHEMA)

    lf = scan_simulation_entity(novomodelo_output_dir, "hydro_bus_generation")
    if lf is None:
        # sim_dir.is_dir() was already confirmed above, so this is
        # unreachable in practice; kept only to stay type-safe against
        # scan_simulation_entity's ``LazyFrame | None`` return.
        return pl.LazyFrame(schema=_HYDRO_BUS_GENERATION_SCHEMA)

    return lf.select(
        pl.col("stage_id").cast(pl.Int32),
        pl.col("block_id").cast(pl.Int32),
        pl.col("hydro_id").cast(pl.Int32),
        pl.col("bus_id").cast(pl.Int32),
        pl.col("turbined_m3s").cast(pl.Float64),
        pl.col("generation_mw").cast(pl.Float64),
        pl.col("generation_mwh").cast(pl.Float64),
        pl.col("scenario_id").cast(pl.Int64),
    )


def _attach_pumped_flows(
    novomodelo_output_dir: Path, hydros: pl.LazyFrame
) -> pl.LazyFrame:
    """*hydros* with the pumped flows of the case's stations, as the dashboard
    attaches them (:func:`with_pumped_flows`), null on a stage row, which holds
    no block value; *hydros* as it is for a run without the
    ``pumping_stations`` partition or without a station.

    The stations file is read even without the partition, so an unusable one is
    reported either way.
    """
    stations = read_novomodelo_pumping_stations(novomodelo_output_dir)
    pumping = scan_simulation_entity(novomodelo_output_dir, "pumping_stations")
    if pumping is None:
        return hydros
    return with_pumped_flows(hydros, pumping, stations)


def read_novomodelo_hydro_means(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Read Novomodelo hydro simulation means per (entity_id, stage_id).

    Scans ``output/simulation/hydros/`` with Polars streaming and computes
    block-hours-weighted scenario means for flow variables (generation,
    turbined, spillage, evaporation, outflow, diverted flows, minimum slacks,
    pumped flows) and plain scenario means for stage-level variables (storage,
    incremental inflow, water value, energy, equivalent productivity).

    Returns DataFrame with columns: ``entity_id``, ``stage_id``,
    ``storage_final_hm3``, ``generation_mw``, ``turbined_m3s``,
    ``spillage_m3s``, ``water_value_per_hm3``,
    ``stored_energy_initial_mwh``, ``stored_energy_final_mwh``,
    ``incremental_inflow_energy_mw``, ``evaporation_m3s``,
    ``outflow_m3s``, ``incremental_inflow_m3s``,
    ``evaporation_violation_pos_m3s``, ``evaporation_violation_neg_m3s``,
    ``water_withdrawal_violation_pos_m3s``,
    ``water_withdrawal_violation_neg_m3s``,
    ``inflow_nonnegativity_slack_m3s``, ``diverted_outflow_m3s``,
    ``diverted_inflow_m3s``, ``turbined_slack_m3s``,
    ``outflow_slack_below_m3s``, ``pumped_out_m3s``, ``pumped_in_m3s`` and
    ``equivalent_productivity_mw_per_m3s``. A column the run lacks is null; the
    pumped flows are null for a case without stations.

    The total inflow is not a column of the means: see
    :func:`read_novomodelo_hydro_total_flows`.

    The water value of a stage is the value of its stage row when it has one,
    otherwise the mean over its blocks weighted by their hours, which is the
    single value of a parallel stage of a file older than 0.24.0 and the mean of
    the block values of a chronological stage in every file.
    """
    empty = pl.DataFrame(
        schema={
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            "storage_final_hm3": pl.Float64,
            "generation_mw": pl.Float64,
            "turbined_m3s": pl.Float64,
            "spillage_m3s": pl.Float64,
            "water_value_per_hm3": pl.Float64,
            "stored_energy_initial_mwh": pl.Float64,
            "stored_energy_final_mwh": pl.Float64,
            "incremental_inflow_energy_mw": pl.Float64,
            "evaporation_m3s": pl.Float64,
            "outflow_m3s": pl.Float64,
            "incremental_inflow_m3s": pl.Float64,
            "evaporation_violation_pos_m3s": pl.Float64,
            "evaporation_violation_neg_m3s": pl.Float64,
            "water_withdrawal_violation_pos_m3s": pl.Float64,
            "water_withdrawal_violation_neg_m3s": pl.Float64,
            "inflow_nonnegativity_slack_m3s": pl.Float64,
            "diverted_outflow_m3s": pl.Float64,
            "diverted_inflow_m3s": pl.Float64,
            "turbined_slack_m3s": pl.Float64,
            "outflow_slack_below_m3s": pl.Float64,
            "pumped_out_m3s": pl.Float64,
            "pumped_in_m3s": pl.Float64,
            "equivalent_productivity_mw_per_m3s": pl.Float64,
        }
    )

    lf = scan_simulation_entity(novomodelo_output_dir, "hydros")
    if lf is None:
        return empty
    lf = _attach_pumped_flows(novomodelo_output_dir, lf)

    flow_cols = [
        "generation_mw",
        "turbined_m3s",
        "spillage_m3s",
        "evaporation_m3s",
        "outflow_m3s",
        "evaporation_violation_pos_m3s",
        "evaporation_violation_neg_m3s",
        "water_withdrawal_violation_pos_m3s",
        "water_withdrawal_violation_neg_m3s",
        "inflow_nonnegativity_slack_m3s",
        "diverted_outflow_m3s",
        "diverted_inflow_m3s",
        "turbined_slack_m3s",
        "outflow_slack_below_m3s",
        "pumped_out_m3s",
        "pumped_in_m3s",
    ]
    stage_cols = [
        "storage_final_hm3",
        "incremental_inflow_m3s",
        "water_value_per_hm3",
        "stored_energy_initial_mwh",
        "stored_energy_final_mwh",
        "incremental_inflow_energy_mw",
        "equivalent_productivity_mw_per_m3s",
    ]

    available = set(lf.collect_schema().names())

    avail_flow = [c for c in flow_cols if c in available]
    avail_stage = [c for c in stage_cols if c in available]

    if not avail_flow and not avail_stage:
        emit(
            report_file_unreadable_diagnostic(
                "output/simulation/hydros",
                novomodelo_output_dir / "simulation" / "hydros",
                "the report leaves out the hydro plants' simulated operation.",
                "none of the columns the report reads",
            ),
            logger=_LOG,
        )
        return empty

    block_hours = _load_block_hours(novomodelo_output_dir)
    weights = read_novomodelo_scenario_weights(novomodelo_output_dir)

    try:
        result = (
            _scenario_stage_means(
                lf, "hydro_id", avail_flow, avail_stage, block_hours, weights
            )
            .sort("entity_id", "stage_id")
            .collect(engine="streaming")
        )
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to aggregate hydro simulation data: "
            f"{novomodelo_output_dir / 'simulation' / 'hydros'}"
        ) from exc

    for col in flow_cols + stage_cols:
        if col not in result.columns:
            result = result.with_columns(pl.lit(None).cast(pl.Float64).alias(col))

    return result


#: Per-block hydro columns :func:`read_novomodelo_hydro_block_operation` returns.
_HYDRO_BLOCK_COLUMNS = pl.Schema(
    {
        "scenario_id": pl.Int64,
        "stage_id": pl.Int64,
        "block_id": pl.Int64,
        "hydro_id": pl.Int64,
        "hours": pl.Float64,
        "turbined_m3s": pl.Float64,
        "spillage_m3s": pl.Float64,
        "outflow_m3s": pl.Float64,
        "incremental_inflow_m3s": pl.Float64,
        "inflow_nonnegativity_slack_m3s": pl.Float64,
        "storage_initial_hm3": pl.Float64,
        "storage_final_hm3": pl.Float64,
        "generation_mw": pl.Float64,
        "water_value_per_hm3": pl.Float64,
        "accumulated_productivity_mw_per_m3s": pl.Float64,
    }
)

_HYDRO_STAGE_VALUES = [
    "incremental_inflow_m3s",
    "inflow_nonnegativity_slack_m3s",
    "storage_initial_hm3",
    "storage_final_hm3",
    "water_value_per_hm3",
    "accumulated_productivity_mw_per_m3s",
]


def read_novomodelo_hydro_block_operation(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Novomodelo's simulated hydro operation per (scenario, stage, block, hydro).

    The ``simulation/hydros`` rows unaggregated, with each block's ``hours``
    from ``stages.json``. Empty (typed) when the run has no hydro simulation
    output or no block hours.
    """
    empty = pl.DataFrame(schema=_HYDRO_BLOCK_COLUMNS)
    lf = scan_simulation_entity(novomodelo_output_dir, "hydros")
    block_hours = _load_block_hours(novomodelo_output_dir)
    if lf is None or block_hours is None:
        return empty
    columns = [c for c in _HYDRO_BLOCK_COLUMNS if c != "hours"]
    try:
        frame = (
            lf.select(columns)
            .pipe(with_stage_values, "hydro_id", _HYDRO_STAGE_VALUES)
            .join(
                block_hours.lazy(), on=["stage_id", "block_id"], maintain_order="left"
            )
            .collect()
        )
    except Exception as exc:
        raise NovomodeloReadError(
            f"Failed to read the hydro simulation rows in {novomodelo_output_dir}"
        ) from exc
    return frame.select(list(_HYDRO_BLOCK_COLUMNS)).cast(_HYDRO_BLOCK_COLUMNS)


def inflow_non_negativity_method(config: Mapping[str, object]) -> str:
    """``modeling.inflow_non_negativity.method`` of a parsed ``config.json``.

    A config without the key has novomodelo's default, ``"truncation_with_penalty"``.

    Raises:
        ValueError: A section on the way to the key is not an object, or the
            method is not a string.
    """
    modeling = config.get("modeling", {})
    section = (
        modeling.get("inflow_non_negativity", {})
        if isinstance(modeling, Mapping)
        else None
    )
    if not isinstance(section, Mapping):
        raise ValueError("modeling.inflow_non_negativity is not a JSON object")
    method = section.get("method", "truncation_with_penalty")
    if not isinstance(method, str):
        raise ValueError("modeling.inflow_non_negativity.method is not a string")
    return method


def read_novomodelo_inflow_non_negativity_method(
    novomodelo_output_dir: Path,
) -> str | None:
    """``modeling.inflow_non_negativity.method`` of the run's ``config.json``.

    The file is the case directory's, else the output directory's. ``None``
    when neither exists. A config without the key has novomodelo's default,
    ``"truncation_with_penalty"``.

    Raises:
        NovomodeloReadError: The file is not a JSON object, or its
            ``modeling.inflow_non_negativity.method`` is not a string.
    """
    for directory in (case_dir_for(novomodelo_output_dir), novomodelo_output_dir):
        path = directory / "config.json"
        if not path.exists():
            continue
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise NovomodeloReadError(f"Failed to read {path}") from exc
        if not isinstance(config, Mapping):
            raise NovomodeloReadError(
                f"{path} is not a JSON object with a modeling section"
            )
        try:
            return inflow_non_negativity_method(config)
        except ValueError as exc:
            raise NovomodeloReadError(f"{path}: {exc}") from exc
    return None


#: What a report loses when the past outflows cannot be read, the same from
#: every finding of ``boundary_conditions.json`` so it is reported once.
_PAST_DEFLUENCES_EFFECT = (
    "the total inflow of a plant below a travel time counts no water released "
    "before the study."
)


def _past_window(window: object) -> dict[str, object] | None:
    """One past outflow window with ISO dates and a float ``value_m3s``, or
    ``None`` when it lacks a date or a numeric value."""
    if not isinstance(window, dict):
        return None
    try:
        start = date.fromisoformat(window["start_date"])
        end = date.fromisoformat(window["end_date"])
    except (KeyError, TypeError, ValueError):
        return None
    value = window.get("value_m3s")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return {
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "value_m3s": float(value),
    }


def _past_windows_by_plant(
    data: object,
) -> dict[int, list[dict[str, object]]] | str:
    """The windows of each plant of a parsed ``boundary_conditions.json``, or
    what is wrong with it. A plant without windows is left out."""
    hydros = data.get("hydros", []) if isinstance(data, dict) else None
    if not isinstance(hydros, list):
        return "no list of hydro plants"
    if not all(isinstance(h, dict) and type(h.get("hydro_id")) is int for h in hydros):
        return "a hydro plant without an id"
    by_plant: dict[int, list[dict[str, object]]] = {}
    for hydro in hydros:
        raw_windows = hydro.get("past_defluences", [])
        if not isinstance(raw_windows, list):
            return "past outflows that are not a list of windows"
        windows: list[dict[str, object]] = []
        for raw_window in raw_windows:
            window = _past_window(raw_window)
            if window is None:
                return "a past outflow window without its dates or value"
            windows.append(window)
        if windows:
            by_plant[hydro["hydro_id"]] = windows
    return by_plant


def read_novomodelo_past_defluences(
    novomodelo_output_dir: Path, *, absence_is_finding: bool
) -> dict[int, list[dict[str, object]]]:
    """The water each plant released before the study, from the run's
    ``boundary_conditions.json``.

    Returns each releasing plant's ``past_defluences`` windows keyed by its
    ``hydro_id`` (the plant that released the water, not the one receiving it):
    ``start_date`` and ``end_date`` as ISO strings, ``value_m3s`` in m³/s as a
    float. A plant without windows is left out. The file is the case
    directory's, else the output directory's.

    Never raises: an absent file is ``{}``, with a ``report-file-missing`` note
    when *absence_is_finding*; a file that does not parse, or holds a plant
    without an integer ``hydro_id`` or a window without its dates or value, is
    ``{}`` with one ``report-file-unreadable`` warning.
    """
    name = "boundary_conditions.json"
    case_dir = case_dir_for(novomodelo_output_dir)
    for directory in (case_dir, novomodelo_output_dir):
        path = directory / name
        if path.exists():
            break
    else:
        if absence_is_finding:
            emit(
                report_file_missing_diagnostic(
                    name, case_dir / name, _PAST_DEFLUENCES_EFFECT
                ),
                logger=_LOG,
            )
        else:
            _LOG.debug("no %s near %s", name, novomodelo_output_dir)
        return {}
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        reason: Exception | str = exc
    else:
        found = _past_windows_by_plant(data)
        if isinstance(found, dict):
            return found
        reason = found
    emit(
        report_file_unreadable_diagnostic(name, path, _PAST_DEFLUENCES_EFFECT, reason),
        logger=_LOG,
    )
    return {}


def read_novomodelo_bus_block_prices(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Novomodelo's spot price per (scenario, stage, block, bus); empty when absent."""
    schema = pl.Schema(
        {
            "scenario_id": pl.Int64,
            "stage_id": pl.Int64,
            "block_id": pl.Int64,
            "bus_id": pl.Int64,
            "spot_price": pl.Float64,
        }
    )
    lf = scan_simulation_entity(novomodelo_output_dir, "buses")
    if lf is None:
        return pl.DataFrame(schema=schema)
    try:
        return lf.select(list(schema)).collect().cast(schema)
    except Exception as exc:
        raise NovomodeloReadError(
            f"Failed to read the bus simulation rows in {novomodelo_output_dir}"
        ) from exc


def read_novomodelo_thermal_block_generation(
    novomodelo_output_dir: Path,
) -> pl.DataFrame:
    """Novomodelo's MW per (scenario, stage, block, anticipated thermal); empty when absent."""
    schema = pl.Schema(
        {
            "scenario_id": pl.Int64,
            "stage_id": pl.Int64,
            "block_id": pl.Int64,
            "thermal_id": pl.Int64,
            "generation_mw": pl.Float64,
        }
    )
    lf = scan_simulation_entity(novomodelo_output_dir, "thermals")
    if lf is None:
        return pl.DataFrame(schema=schema)
    sim_dir = novomodelo_output_dir / "simulation" / "thermals"
    present = lf.collect_schema().names()
    missing = [c for c in (*schema, "is_anticipated") if c not in present]
    if missing:
        raise NovomodeloReadError(
            f"The thermal simulation rows in {sim_dir} lack {', '.join(missing)}"
        )
    try:
        return (
            lf.filter(pl.col("is_anticipated") & pl.col("block_id").is_not_null())
            .select(list(schema))
            .collect()
            .cast(schema)
        )
    except Exception as exc:
        raise NovomodeloReadError(
            f"Failed to read the thermal simulation rows in {sim_dir}"
        ) from exc


def read_novomodelo_anticipated_lanes(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Novomodelo's anticipated-thermal decisions for deliveries after the study,
    in MW per (scenario, deciding stage, thermal, delivery); empty when absent.

    The delivery end date is exclusive.
    """
    schema = pl.Schema(
        {
            "scenario_id": pl.Int64,
            "stage_id": pl.Int64,
            "thermal_id": pl.Int64,
            "delivery_start_date": pl.Date,
            "delivery_end_date": pl.Date,
            "deposited_decision_mw": pl.Float64,
        }
    )
    lf = scan_simulation_entity(novomodelo_output_dir, "anticipated_lanes")
    if lf is None:
        return pl.DataFrame(schema=schema)
    sim_dir = novomodelo_output_dir / "simulation" / "anticipated_lanes"
    missing = [c for c in schema if c not in lf.collect_schema().names()]
    if missing:
        raise NovomodeloReadError(
            f"The anticipated lane rows in {sim_dir} lack {', '.join(missing)}"
        )
    try:
        return lf.select(list(schema)).collect().cast(schema)
    except Exception as exc:
        raise NovomodeloReadError(
            f"Failed to read the anticipated lane rows in {sim_dir}"
        ) from exc


def _written_total_inflow(
    novomodelo_output_dir: Path, hydros_lf: pl.LazyFrame
) -> pl.DataFrame:
    try:
        return (
            _scenario_stage_means(
                hydros_lf,
                "hydro_id",
                ["total_inflow_m3s"],
                [],
                _load_block_hours(novomodelo_output_dir),
                read_novomodelo_scenario_weights(novomodelo_output_dir),
            )
            .select(
                pl.col("entity_id").cast(pl.Int64),
                pl.col("stage_id").cast(pl.Int64),
                pl.col("total_inflow_m3s").cast(pl.Float64),
            )
            .drop_nulls("total_inflow_m3s")
            .sort("entity_id", "stage_id")
            .collect(engine="streaming")
        )
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to aggregate hydro simulation data: "
            f"{novomodelo_output_dir / 'simulation' / 'hydros'}"
        ) from exc


def read_novomodelo_hydro_total_flows(
    novomodelo_output_dir: Path,
    novomodelo_hydro_means: pl.DataFrame,
) -> pl.DataFrame:
    """Compute per-(entity_id, stage_id) the source-model-equivalent total inflow.

    ``QAFLUH`` in the source model is the *total* inflow arriving at a hydro
    plant. It has two sources, chosen by the columns of ``simulation/hydros``.

    A file with a ``total_inflow_m3s`` column (novomodelo 0.24.0 and later)
    writes the total as the LP sums it, and the result is that column's mean
    over the blocks weighted by their hours, then over the scenarios. Any other
    file is older than 0.24.0: the result is the local incremental inflow plus
    the outflow (turbined + spilled) of every immediate upstream plant, summed
    via the ``downstream_id`` topology of ``system/hydros.json``. That sum has
    no term for diversions, travel time, truncation slack or pre-filling plants.

    The total *outflow* is already in the Novomodelo simulation parquet
    (``outflow_m3s``) and is exposed by :func:`read_novomodelo_hydro_means`.

    Parameters
    ----------
    novomodelo_output_dir:
        Path to ``<case_dir>/output``.
    novomodelo_hydro_means:
        Output of :func:`read_novomodelo_hydro_means` containing
        ``entity_id``, ``stage_id``, ``incremental_inflow_m3s`` and
        ``outflow_m3s``, which the derived total of an older file needs. A file
        with ``total_inflow_m3s`` is read from the simulation output itself.

    Returns
    -------
    pl.DataFrame
        Columns ``entity_id``, ``stage_id``, ``total_inflow_m3s``.
        Empty when :func:`read_novomodelo_hydros` yields no plant, or, with a
        ``report-file-unreadable`` warning, when the simulation output lacks
        either component column.
    """
    empty = pl.DataFrame(
        schema={
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            "total_inflow_m3s": pl.Float64,
        }
    )
    if novomodelo_hydro_means.is_empty():
        return empty
    hydros_lf = scan_simulation_entity(novomodelo_output_dir, "hydros")
    if hydros_lf is not None and "total_inflow_m3s" in hydros_lf.collect_schema():
        return _written_total_inflow(novomodelo_output_dir, hydros_lf)
    required = {"entity_id", "stage_id", "incremental_inflow_m3s", "outflow_m3s"}
    if not required.issubset(novomodelo_hydro_means.columns):
        emit(
            report_file_unreadable_diagnostic(
                "output/simulation/hydros",
                novomodelo_output_dir / "simulation" / "hydros",
                "the report leaves out the hydro plants' total inflow.",
                _missing_columns(required, novomodelo_hydro_means.columns),
            ),
            logger=_LOG,
        )
        return empty

    hydros = read_novomodelo_hydros(novomodelo_output_dir)
    if not hydros:
        return empty

    # parents[child_id] = list of hydro_ids whose downstream_id == child_id.
    parents: dict[int, list[int]] = {}
    for h in hydros:
        ds = h.get("downstream_id")
        if ds is None:
            continue
        parents.setdefault(int(ds), []).append(int(h["id"]))

    # Per-(entity_id, stage_id) outflow lookup for the upstream sum.
    means = novomodelo_hydro_means.select(
        pl.col("entity_id").cast(pl.Int64),
        pl.col("stage_id").cast(pl.Int64),
        pl.col("incremental_inflow_m3s").cast(pl.Float64),
        pl.col("outflow_m3s").cast(pl.Float64),
    )
    outflow_lookup: dict[tuple[int, int], float] = {}
    for row in means.iter_rows(named=True):
        if row["outflow_m3s"] is None:
            continue
        outflow_lookup[(int(row["entity_id"]), int(row["stage_id"]))] = float(
            row["outflow_m3s"]
        )

    rows: list[dict[str, float | int]] = []
    for row in means.iter_rows(named=True):
        eid = int(row["entity_id"])
        sid = int(row["stage_id"])
        incr = row["incremental_inflow_m3s"]
        if incr is None:
            continue
        upstream_sum = 0.0
        for pid in parents.get(eid, []):
            upstream_sum += outflow_lookup.get((pid, sid), 0.0)
        rows.append(
            {
                "entity_id": eid,
                "stage_id": sid,
                "total_inflow_m3s": float(incr) + upstream_sum,
            }
        )
    if not rows:
        return empty
    return pl.DataFrame(rows).cast(
        {"entity_id": pl.Int64, "stage_id": pl.Int64, "total_inflow_m3s": pl.Float64}
    )


def _load_hydro_reservoir_flag(novomodelo_output_dir: Path) -> dict[int, bool]:
    """Return ``{hydro_id: max_storage_hm3 > 0}`` from system/hydros.json.

    The discriminator mirrors the dashboard convention (reservoir = any
    plant with positive max storage; run-of-river otherwise).
    """
    return {
        h["id"]: h["reservoir"]["max_storage_hm3"] > 0
        for h in read_novomodelo_hydros(novomodelo_output_dir)
    }


def read_novomodelo_spillage_energy(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Compute system spillage in MWmes (stage-average MW).

    For each (scenario, stage, block) and each hydro the per-row energy
    contribution is ``spillage_m3s × equivalent_productivity_mw_per_m3s``
    (MW). The system aggregation is:

    1. Sum across hydros within each (scenario, stage, block, category)
       to get the system MW per block per category.
    2. Block-hours-weighted average over blocks → stage-mean MW.
    3. Mean across scenarios.

    The reservoir / run-of-river split uses ``max_storage_hm3 > 0`` from
    ``system/hydros.json`` (matches the dashboard rule).

    Returns columns ``stage_id``, ``total_mw``, ``reservoir_mw``,
    ``rorov_mw``. Empty when required columns or system data are
    missing.
    """
    empty = pl.DataFrame(
        schema={
            "stage_id": pl.Int64,
            "total_mw": pl.Float64,
            "reservoir_mw": pl.Float64,
            "rorov_mw": pl.Float64,
        }
    )
    lf = scan_simulation_entity(novomodelo_output_dir, "hydros")
    if lf is None:
        return empty

    available = set(lf.collect_schema().names())
    required = {
        "spillage_m3s",
        "equivalent_productivity_mw_per_m3s",
        "hydro_id",
        "stage_id",
        "block_id",
        "scenario_id",
    }
    if not required.issubset(available):
        return empty

    is_reservoir = _load_hydro_reservoir_flag(novomodelo_output_dir)
    if not is_reservoir:
        return empty

    weights = read_novomodelo_scenario_weights(novomodelo_output_dir)
    block_hours = _load_block_hours(novomodelo_output_dir)
    if block_hours is None:
        return empty

    flag_df = pl.DataFrame(
        {
            "hydro_id": list(is_reservoir.keys()),
            "category": ["reservoir" if v else "rorov" for v in is_reservoir.values()],
        }
    )

    try:
        per_stage = (
            lf.pipe(
                with_stage_values, "hydro_id", ["equivalent_productivity_mw_per_m3s"]
            )
            .with_columns(
                (
                    pl.col("spillage_m3s")
                    * pl.col("equivalent_productivity_mw_per_m3s")
                ).alias("spill_mw")
            )
            .join(flag_df.lazy(), on="hydro_id")
            .group_by(["scenario_id", "stage_id", "block_id", "category"])
            .agg(pl.col("spill_mw").sum())
            .join(block_hours.lazy(), on=["stage_id", "block_id"])
            .group_by(["scenario_id", "stage_id", "category"])
            .agg(
                (
                    (pl.col("spill_mw") * pl.col("hours")).sum() / pl.col("hours").sum()
                ).alias("mw_mean")
            )
            .pipe(weights.attach)
            .group_by(["stage_id", "category"])
            .agg(weights.mean("mw_mean"))
            .collect(engine="streaming")
        )
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to aggregate Novomodelo spillage-energy: "
            f"{novomodelo_output_dir / 'simulation' / 'hydros'}"
        ) from exc

    if per_stage.is_empty():
        return empty

    df = per_stage.pivot(index="stage_id", on="category", values="mw_mean")
    if "reservoir" not in df.columns:
        df = df.with_columns(pl.lit(0.0).alias("reservoir"))
    if "rorov" not in df.columns:
        df = df.with_columns(pl.lit(0.0).alias("rorov"))
    df = df.with_columns(
        pl.col("reservoir").fill_null(0.0),
        pl.col("rorov").fill_null(0.0),
    )
    df = df.with_columns(
        (pl.col("reservoir") + pl.col("rorov")).alias("total_mw"),
    ).rename({"reservoir": "reservoir_mw", "rorov": "rorov_mw"})
    return df.select(
        pl.col("stage_id").cast(pl.Int64),
        pl.col("total_mw").cast(pl.Float64),
        pl.col("reservoir_mw").cast(pl.Float64),
        pl.col("rorov_mw").cast(pl.Float64),
    ).sort("stage_id")


_ITERATION_TIMING_SCHEMA = pl.Schema(
    {
        "iteration": pl.Int64,
        "time_forward_ms": pl.Float64,
        "time_backward_ms": pl.Float64,
        "time_total_ms": pl.Float64,
    }
)


def read_novomodelo_iteration_timing(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Return per-iteration wall-clock from ``training/convergence.parquet``.

    Columns: ``iteration`` (Int64), ``time_forward_ms``,
    ``time_backward_ms``, ``time_total_ms`` (Float64); empty DataFrame when the
    parquet is absent. Separate from :func:`read_novomodelo_convergence` which
    only surfaces the bound columns the source model pmo.dat can be compared
    against.
    """
    empty = pl.DataFrame(schema=_ITERATION_TIMING_SCHEMA)
    conv_path = novomodelo_output_dir / "training" / "convergence.parquet"
    if not conv_path.exists():
        return empty
    try:
        return (
            pl.read_parquet(conv_path)
            .select(_ITERATION_TIMING_SCHEMA.names())
            .sort("iteration")
            .cast(_ITERATION_TIMING_SCHEMA)
        )
    except Exception as exc:
        emit(
            report_file_unreadable_diagnostic(
                "output/training/convergence.parquet",
                conv_path,
                "the report leaves out the time each training iteration took.",
                exc,
            ),
            logger=_LOG,
        )
        return empty


def read_novomodelo_training_duration(novomodelo_output_dir: Path) -> float:
    """Return total training duration in seconds.

    Sourced from ``training/metadata.json:duration_seconds``. Returns
    ``0.0`` when the metadata file is missing or malformed.
    """
    metadata = read_novomodelo_training_metadata(novomodelo_output_dir)
    return float(metadata.get("duration_seconds", 0.0) or 0.0)


def read_novomodelo_training_metadata(novomodelo_output_dir: Path) -> dict:
    """Read ``output/training/metadata.json`` under one unified path rule.

    Tries ``case_dir_for(novomodelo_output_dir) / "output" / "training"``,
    falling back to ``novomodelo_output_dir`` then ``novomodelo_output_dir.parent``
    (each with a ``training/metadata.json`` suffix) -- the one candidate
    search every caller shares.
    Returns ``{}`` on an absent file, unparseable JSON, or a non-dict
    payload.
    """
    case_dir = case_dir_for(novomodelo_output_dir)
    metadata_path = case_dir / "output" / "training" / "metadata.json"
    if not metadata_path.exists():
        for candidate in (novomodelo_output_dir, novomodelo_output_dir.parent):
            p = candidate / "training" / "metadata.json"
            if p.exists():
                metadata_path = p
                break

    if not metadata_path.exists():
        return {}

    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        emit(
            report_file_unreadable_diagnostic(
                "output/training/metadata.json",
                metadata_path,
                "the report leaves out the training time and the novomodelo "
                "version and settings the run recorded.",
                exc,
            ),
            logger=_LOG,
        )
        return {}

    return data if isinstance(data, dict) else {}


def novomodelo_software_version(training_metadata: dict) -> str | None:
    """Return the Novomodelo version a ``training/metadata.json`` dict records.

    Reads ``software_version``; returns ``None`` when it holds no string.
    """
    value = training_metadata.get("software_version")
    return value if isinstance(value, str) else None


def read_novomodelo_line_means(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Read Novomodelo line simulation means per (line_id, stage_id).

    Computes block-hours-weighted scenario means for ``net_flow_mw``.
    Returns columns ``entity_id``, ``stage_id``, ``net_flow_mw``.
    """
    empty = pl.DataFrame(
        schema={
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            "net_flow_mw": pl.Float64,
        }
    )
    lf = scan_simulation_entity(novomodelo_output_dir, "exchanges")
    if lf is None:
        return empty
    available = set(lf.collect_schema().names())
    if "net_flow_mw" not in available:
        return empty
    block_hours = _load_block_hours(novomodelo_output_dir)
    weights = read_novomodelo_scenario_weights(novomodelo_output_dir)
    try:
        result = (
            _scenario_stage_means(
                lf, "line_id", ["net_flow_mw"], [], block_hours, weights
            )
            .sort("entity_id", "stage_id")
            .collect(engine="streaming")
        )
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to aggregate exchange simulation data: "
            f"{novomodelo_output_dir / 'simulation' / 'exchanges'}"
        ) from exc
    return result


def _bus_net_import_per_scenario(novomodelo_output_dir: Path) -> pl.LazyFrame | None:
    """Each load bus's net import per scenario and stage: the flow of its lines
    into it less the flow out, or ``None`` without lines or flows.

    A line's ``net_flow_mw`` runs from ``source_bus_id`` to ``target_bus_id``
    in ``system/lines.json``. A bus without load
    (:func:`read_novomodelo_load_bus_ids`), a fictitious or transshipment bus,
    has no row: the source models report no market there.
    """
    lines = read_novomodelo_lines(novomodelo_output_dir)
    lf = scan_simulation_entity(novomodelo_output_dir, "exchanges")
    if not lines or lf is None:
        return None
    available = set(lf.collect_schema().names())
    if "net_flow_mw" not in available:
        return None
    ends = pl.LazyFrame(
        {
            "entity_id": [int(line["id"]) for line in lines],
            "source_bus_id": [int(line["source_bus_id"]) for line in lines],
            "target_bus_id": [int(line["target_bus_id"]) for line in lines],
        },
        schema={
            "entity_id": pl.Int64,
            "source_bus_id": pl.Int64,
            "target_bus_id": pl.Int64,
        },
    )
    flows = _weighted_scenario_values(
        lf, "line_id", ["net_flow_mw"], [], _load_block_hours(novomodelo_output_dir)
    ).join(ends, on="entity_id", how="inner")
    inflow = flows.select(
        "scenario_id",
        pl.col("target_bus_id").alias("entity_id"),
        "stage_id",
        pl.col("net_flow_mw").alias("net_import_mw"),
    )
    outflow = flows.select(
        "scenario_id",
        pl.col("source_bus_id").alias("entity_id"),
        "stage_id",
        (-pl.col("net_flow_mw")).alias("net_import_mw"),
    )
    load_bus_ids = sorted(read_novomodelo_load_bus_ids(novomodelo_output_dir))
    return (
        pl.concat([inflow, outflow])
        .filter(pl.col("entity_id").is_in(load_bus_ids))
        .group_by("scenario_id", "entity_id", "stage_id")
        .agg(pl.col("net_import_mw").sum())
    )


def read_novomodelo_bus_net_import(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Each load bus's net import per (entity_id, stage_id), weighted like
    :func:`read_novomodelo_line_means`; see
    :func:`_bus_net_import_per_scenario`.

    Returns columns ``entity_id``, ``stage_id``, ``net_import_mw``.
    """
    empty = pl.DataFrame(
        schema={
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            "net_import_mw": pl.Float64,
        }
    )
    per_scenario = _bus_net_import_per_scenario(novomodelo_output_dir)
    if per_scenario is None:
        return empty
    weights = read_novomodelo_scenario_weights(novomodelo_output_dir)
    try:
        return (
            weights.attach(per_scenario)
            .group_by("entity_id", "stage_id")
            .agg(weights.mean("net_import_mw"))
            .sort("entity_id", "stage_id")
            .collect(engine="streaming")
            .cast(empty.schema)
        )
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to aggregate the buses' net import: "
            f"{novomodelo_output_dir / 'simulation' / 'exchanges'}"
        ) from exc


def read_novomodelo_line_percentiles(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Read Novomodelo line p10/p50/p90 per (entity_id, stage_id).

    Returns columns ``entity_id``, ``stage_id``, ``net_flow_mw_p10``,
    ``net_flow_mw_p50``, ``net_flow_mw_p90``.
    """
    lf = scan_simulation_entity(novomodelo_output_dir, "exchanges")
    if lf is None:
        return pl.DataFrame()
    available = set(lf.collect_schema().names())
    if "net_flow_mw" not in available:
        return pl.DataFrame()
    block_hours = _load_block_hours(novomodelo_output_dir)
    weights = read_novomodelo_scenario_weights(novomodelo_output_dir)
    try:
        per_sc = _weighted_scenario_values(
            lf, "line_id", ["net_flow_mw"], [], block_hours
        )
        return _compute_percentiles(per_sc, ["net_flow_mw"], weights)
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to compute line percentiles: "
            f"{novomodelo_output_dir / 'simulation' / 'exchanges'}"
        ) from exc


def read_novomodelo_hydro_withdrawal(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Return per-(hydro_id, stage_id) input water-withdrawal target.

    Novomodelo does not emit realized water withdrawal as a per-stage simulation result;
    instead the target lives in ``constraints/hydro_bounds.parquet`` as
    ``water_withdrawal_m3s`` (one value per hydro-stage). Comparison against the source
    model ``VRETIRUH`` therefore matches the *input* target — discrepancies beyond the
    post-study horizon are expected
    (see ``newave.converters.hydro.convert_water_withdrawal``).

    Returns columns: ``entity_id``, ``stage_id``, ``withdrawal_m3s``.
    Empty frame if the parquet is missing or lacks the column, as it does for
    a case without withdrawal.
    """
    empty = pl.DataFrame(
        schema={
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            "withdrawal_m3s": pl.Float64,
        }
    )
    case_dir = case_dir_for(novomodelo_output_dir)
    bounds_path = case_dir / "constraints" / "hydro_bounds.parquet"
    if not bounds_path.exists():
        return empty
    try:
        df = pl.read_parquet(bounds_path)
    except Exception as exc:
        raise NovomodeloReadError(
            f"Failed to read hydro_bounds.parquet: {bounds_path}"
        ) from exc
    if "water_withdrawal_m3s" not in df.columns:
        return empty
    # The target is a stage value; per-block rows carry none.
    if "block_id" in df.columns:
        df = df.filter(pl.col("block_id").is_null())
    return df.select(
        pl.col("hydro_id").cast(pl.Int64).alias("entity_id"),
        pl.col("stage_id").cast(pl.Int64),
        pl.col("water_withdrawal_m3s").cast(pl.Float64).alias("withdrawal_m3s"),
    ).sort("entity_id", "stage_id")


def read_novomodelo_hydro_per_stage_bounds(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Per-(hydro_id, stage_id) operational bounds from
    ``constraints/hydro_bounds.parquet``.

    Surfaces these bound columns: ``min_storage_hm3``, ``max_storage_hm3``,
    ``min_turbined_m3s``, ``max_turbined_m3s``, ``min_outflow_m3s``,
    ``min_generation_mw``.  Columns absent from the parquet are
    silently dropped from the result; callers should treat missing
    columns as "no per-stage override — use the static value from
    ``hydros.json``".

    Output columns: ``entity_id`` (Int64), ``stage_id`` (Int64),
    plus any of the bound columns that exist in the parquet, all
    cast to ``Float64``.  Returns an empty frame when the parquet
    is missing.
    """
    case_dir = case_dir_for(novomodelo_output_dir)
    bounds_path = case_dir / "constraints" / "hydro_bounds.parquet"
    bound_cols = [
        "min_storage_hm3",
        "max_storage_hm3",
        "min_turbined_m3s",
        "max_turbined_m3s",
        "min_outflow_m3s",
        "min_generation_mw",
    ]
    empty_schema: dict[str, type[pl.DataType]] = {
        "entity_id": pl.Int64,
        "stage_id": pl.Int64,
    }
    for c in bound_cols:
        empty_schema[c] = pl.Float64
    if not bounds_path.exists():
        return pl.DataFrame(schema=empty_schema)
    try:
        df = pl.read_parquet(bounds_path)
    except Exception as exc:
        raise NovomodeloReadError(
            f"Failed to read hydro_bounds.parquet: {bounds_path}"
        ) from exc
    available = [c for c in bound_cols if c in df.columns]
    if not available:
        return pl.DataFrame(schema=empty_schema)
    select_exprs: list[pl.Expr] = [
        pl.col("hydro_id").cast(pl.Int64).alias("entity_id"),
        pl.col("stage_id").cast(pl.Int64),
    ]
    select_exprs.extend(pl.col(c).cast(pl.Float64) for c in available)
    return df.select(select_exprs).sort("entity_id", "stage_id")


def stage_storage_floors(
    storage_ranges: Mapping[int, tuple[float, float]],
    storage_bounds: pl.DataFrame,
    stage_ids: Collection[int],
) -> dict[int, dict[int, float]]:
    """The useful-storage floor (hm³) of each stage of every plant whose
    storage the case pins on every stage of the study, as
    ``{hydro_id: {stage_id: floor}}``.

    A plant qualifies when its entity range in *storage_ranges*
    (``{hydro_id: (min_storage_hm3, max_storage_hm3)}``) is not degenerate and
    each stage of *stage_ids* has a row in *storage_bounds* (a
    :func:`read_novomodelo_hydro_per_stage_bounds` frame) with both storage
    sides set and equal within :func:`floats_differ`. Each stage's floor is
    the minimum of its own row, so the pinned volume may change between
    stages. The per-block rows, which carry no storage, and the rows of stages
    outside *stage_ids* count for nothing. A plant left out measures from its
    entity minimum on every stage.

    A plant pinned on only part of the study is left out: an ``HV`` whose
    bounds are equal on some stages pins the storage there, yet DECOMP
    measures that plant's useful storage from its minimum.

    The criterion reads only the case, so it holds for any track. On the
    DECOMP track it picks up the plants whose ``AC`` holds their storage on
    every stage
    (:func:`~novomodelo_bridge.decomp.converters.bounds.convert_storage_bounds`),
    where the entity minimum as floor would count useful storage the source
    model does not. A plant the ``AC`` holds on only part of the study
    measures from its entity minimum, as in the ``HE``/``RHE`` stored-energy
    shares of :mod:`~novomodelo_bridge.decomp.converters.rhe_shares`.
    """
    storage_columns = ["min_storage_hm3", "max_storage_hm3"]
    if not stage_ids or not set(storage_columns) <= set(storage_bounds.columns):
        return {}
    wide_range_ids = [
        hydro_id
        for hydro_id, (lo, hi) in storage_ranges.items()
        if lo < hi and floats_differ(hi, lo)
    ]
    storage_rows = storage_bounds.filter(
        pl.col("entity_id").is_in(wide_range_ids),
        pl.col("stage_id").is_in(list(stage_ids)),
        pl.all_horizontal(pl.col(storage_columns).is_not_null()),
    ).select("entity_id", "stage_id", *storage_columns)
    pinned: dict[int, dict[int, float]] = {}
    for hydro_id, stage_id, floor, ceiling in storage_rows.iter_rows():
        if not floats_differ(floor, ceiling):
            pinned.setdefault(hydro_id, {})[stage_id] = floor
    study = set(stage_ids)
    return {
        hydro_id: floors
        for hydro_id, floors in pinned.items()
        if floors.keys() == study
    }


def read_novomodelo_stage_storage_floors(
    novomodelo_output_dir: Path,
) -> dict[int, dict[int, float]]:
    """:func:`stage_storage_floors` of the case, from
    :func:`read_novomodelo_hydros`, :func:`read_novomodelo_hydro_per_stage_bounds`
    and the non-negative stage ids of the first readable ``stages.json``.

    A ``stages.json`` whose ``"stages"`` is not a list counts as unreadable.
    Without a readable one no plant has a floor, and nothing is noted; an
    unreadable ``hydro_bounds.parquet`` raises ``NovomodeloReadError``.
    """
    stages = next(
        (s for s in _parsed_stages(novomodelo_output_dir) if isinstance(s, list)), []
    )
    return stage_storage_floors(
        declared_storage_ranges(read_novomodelo_hydros(novomodelo_output_dir)),
        read_novomodelo_hydro_per_stage_bounds(novomodelo_output_dir),
        {
            s["id"]
            for s in stages
            if isinstance(s, dict) and type(s.get("id")) is int and s["id"] >= 0
        },
    )


#: The columns the converter's ``constraints/line_bounds.parquet`` carries
#: (``decomp/converters/network.py::convert_lines``'s and
#: ``newave/converters/network.py::convert_line_bounds``'s shared
#: ``_LINE_BOUNDS_SCHEMA``): one stage-level
#: base row per (line, stage) with ``block_id`` null, plus per-block
#: absolute-MW override rows.
_LINE_BOUNDS_SCHEMA: dict[str, type[pl.DataType]] = {
    "line_id": pl.Int32,
    "stage_id": pl.Int32,
    "block_id": pl.Int32,
    "direct_mw": pl.Float64,
    "reverse_mw": pl.Float64,
}


def read_novomodelo_line_bounds(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Read the raw ``constraints/line_bounds.parquet`` frame.

    Returns every row verbatim (including per-block override rows), with
    the converter's own columns: ``line_id``, ``stage_id``, ``block_id``
    (nullable -- ``None`` on the stage-level base row), ``direct_mw``,
    ``reverse_mw``. Absent parquet -> typed-empty frame + a
    ``report-file-missing`` note; present-but-corrupt -> :class:`NovomodeloReadError`. Callers own their own
    ``block_id``-null filtering and any dict/lookup construction (kept in
    the ANALYZE layer).
    """
    empty = pl.DataFrame(schema=_LINE_BOUNDS_SCHEMA)
    case_dir = case_dir_for(novomodelo_output_dir)
    path = case_dir / "constraints" / "line_bounds.parquet"
    if not path.exists():
        emit(
            report_file_missing_diagnostic(
                "constraints/line_bounds.parquet",
                path,
                "the report shows the lines without their limits.",
            ),
            logger=_LOG,
        )
        return empty
    try:
        return pl.read_parquet(path)
    except Exception as exc:
        raise NovomodeloReadError(
            f"Failed to read line_bounds.parquet: {path}"
        ) from exc


_STAGE_LINE_BOUNDS_SCHEMA = pl.Schema(
    {
        "line_id": pl.Int32,
        "stage_id": pl.Int32,
        "direct_mw": pl.Float64,
        "reverse_mw": pl.Float64,
    }
)


def read_novomodelo_network_lines(
    novomodelo_output_dir: Path,
) -> tuple[pl.DataFrame, list[dict]]:
    """The Network tab's line capacity per (line, stage) and ``lines.json`` lines.

    The capacities are :func:`read_novomodelo_stage_line_bounds`'; the lines are
    :func:`read_novomodelo_lines`' list verbatim.
    """
    lines = read_novomodelo_lines(novomodelo_output_dir)
    return read_novomodelo_stage_line_bounds(novomodelo_output_dir, lines), lines


def read_novomodelo_stage_line_bounds(
    novomodelo_output_dir: Path, lines: Iterable[dict]
) -> pl.DataFrame:
    """Line capacity per (line, stage), comparable with the stage-mean flow.

    *lines* is ``lines.json``'s ``"lines"`` list as the caller read it.

    Each block's capacity is its override row, else the stage's base row
    (``block_id`` null), else the line's *lines* capacity; the stage
    value is their block-hours-weighted mean, the same weighting
    :func:`read_novomodelo_line_means` gives the flow. Never the base row
    alone: it holds the max over blocks, and a stage mean drawn against it, or
    against any single block, reads as a violation that no block has. A
    direction unbounded in any block stays unbounded for the stage. Without
    block hours, block 0 stands for the stage, as it does for the flow.

    Returns ``line_id``, ``stage_id``, ``direct_mw``, ``reverse_mw``; typed-empty
    when ``line_bounds.parquet`` is absent.
    """
    empty = pl.DataFrame(schema=_STAGE_LINE_BOUNDS_SCHEMA)
    raw = read_novomodelo_line_bounds(novomodelo_output_dir)
    if raw.is_empty():
        return empty
    raw = raw.cast({c: t for c, t in _LINE_BOUNDS_SCHEMA.items() if c in raw.columns})
    block_hours = _load_block_hours(novomodelo_output_dir)
    if block_hours is None:
        block_hours = (
            raw.select("stage_id")
            .unique()
            .with_columns(
                pl.lit(0, dtype=pl.Int32).alias("block_id"), pl.lit(1.0).alias("hours")
            )
        )
    static = pl.DataFrame(
        [
            {
                "line_id": int(line["id"]),
                "static_direct": float(
                    line.get("capacity", {}).get("direct_mw", math.inf)
                ),
                "static_reverse": float(
                    line.get("capacity", {}).get("reverse_mw", math.inf)
                ),
            }
            for line in lines
        ],
        schema={
            "line_id": pl.Int32,
            "static_direct": pl.Float64,
            "static_reverse": pl.Float64,
        },
    )
    base = raw.filter(pl.col("block_id").is_null()).select(
        "line_id",
        "stage_id",
        pl.col("direct_mw").alias("base_direct"),
        pl.col("reverse_mw").alias("base_reverse"),
    )
    override = raw.filter(pl.col("block_id").is_not_null())
    per_block = (
        raw.select("line_id", "stage_id")
        .unique()
        .join(block_hours, on="stage_id")
        .join(override, on=["line_id", "stage_id", "block_id"], how="left")
        .join(base, on=["line_id", "stage_id"], how="left")
        .join(static, on="line_id", how="left")
        .with_columns(
            pl.coalesce(
                "direct_mw", "base_direct", "static_direct", pl.lit(math.inf)
            ).alias("direct_mw"),
            pl.coalesce(
                "reverse_mw", "base_reverse", "static_reverse", pl.lit(math.inf)
            ).alias("reverse_mw"),
        )
    )

    def _stage_value(column: str) -> pl.Expr:
        unbounded = pl.col(column).abs() >= BIG_M
        weighted = (pl.col(column) * pl.col("hours")).sum() / pl.col("hours").sum()
        return (
            pl.when(unbounded.any())
            .then(pl.col(column).max())
            .otherwise(weighted)
            .alias(column)
        )

    return (
        per_block.group_by("line_id", "stage_id")
        .agg(_stage_value("direct_mw"), _stage_value("reverse_mw"))
        .select(list(_STAGE_LINE_BOUNDS_SCHEMA))
        .cast(_STAGE_LINE_BOUNDS_SCHEMA)
        .sort("line_id", "stage_id")
    )


#: Per-block thermal totals, in R$ and MWh, that a stage sums over its blocks.
_THERMAL_SUMMED_COLUMNS = ("generation_cost", "generation_mwh")


def read_novomodelo_thermal_means(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Read Novomodelo thermal simulation means per (entity_id, stage_id).

    Computes block-hours-weighted scenario means for generation_mw, and each
    stage's scenario mean of the dispatch cost and generation energy, summed
    over its blocks.

    Returns DataFrame with columns: ``entity_id``, ``stage_id``,
    ``generation_mw`` (MW), ``generation_cost`` (R$) and ``generation_mwh``
    (MWh); the last two are null when the run lacks them.
    """
    empty = pl.DataFrame(
        schema={
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            "generation_mw": pl.Float64,
            **dict.fromkeys(_THERMAL_SUMMED_COLUMNS, pl.Float64),
        }
    )

    lf = scan_simulation_entity(novomodelo_output_dir, "thermals")
    if lf is None:
        return empty

    available = set(lf.collect_schema().names())
    if "generation_mw" not in available:
        emit(
            report_file_unreadable_diagnostic(
                "output/simulation/thermals",
                novomodelo_output_dir / "simulation" / "thermals",
                "the report leaves out the thermal plants' simulated generation.",
                "no generation_mw column",
            ),
            logger=_LOG,
        )
        return empty

    block_hours = _load_block_hours(novomodelo_output_dir)
    weights = read_novomodelo_scenario_weights(novomodelo_output_dir)

    try:
        result = (
            _scenario_stage_means(
                lf,
                "thermal_id",
                ["generation_mw"],
                [],
                block_hours,
                weights,
                summed_cols=[c for c in _THERMAL_SUMMED_COLUMNS if c in available],
            )
            .sort("entity_id", "stage_id")
            .collect(engine="streaming")
        )
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to aggregate thermal simulation data: "
            f"{novomodelo_output_dir / 'simulation' / 'thermals'}"
        ) from exc

    for col in _THERMAL_SUMMED_COLUMNS:
        if col not in result.columns:
            result = result.with_columns(pl.lit(None).cast(pl.Float64).alias(col))

    return result


def read_novomodelo_bus_means(
    novomodelo_output_dir: Path, *, include_net_import: bool = True
) -> pl.DataFrame:
    """Read Novomodelo bus simulation means per (entity_id, stage_id).

    Computes block-hours-weighted scenario means for spot_price and
    deficit_mw, and joins :func:`read_novomodelo_bus_net_import`'s
    ``net_import_mw``, null on a bus without load.

    Returns DataFrame with columns: ``entity_id``, ``stage_id``,
    ``spot_price``, ``deficit_mw``, ``net_import_mw``.

    Without *include_net_import* ``system/lines.json`` is not read and
    ``net_import_mw`` is null on every bus, as for a case without lines.
    """
    empty = pl.DataFrame(
        schema={
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            "spot_price": pl.Float64,
            "deficit_mw": pl.Float64,
            "net_import_mw": pl.Float64,
        }
    )

    lf = scan_simulation_entity(novomodelo_output_dir, "buses")
    if lf is None:
        return empty

    available = set(lf.collect_schema().names())
    value_cols = [c for c in ("spot_price", "deficit_mw") if c in available]

    if not value_cols:
        emit(
            report_file_unreadable_diagnostic(
                "output/simulation/buses",
                novomodelo_output_dir / "simulation" / "buses",
                "the report leaves out the buses' simulated prices and deficits.",
                "none of the columns the report reads",
            ),
            logger=_LOG,
        )
        return empty

    block_hours = _load_block_hours(novomodelo_output_dir)
    weights = read_novomodelo_scenario_weights(novomodelo_output_dir)

    try:
        result = (
            _scenario_stage_means(lf, "bus_id", value_cols, [], block_hours, weights)
            .sort("entity_id", "stage_id")
            .collect(engine="streaming")
        )
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to aggregate bus simulation data: "
            f"{novomodelo_output_dir / 'simulation' / 'buses'}"
        ) from exc

    for col in ("spot_price", "deficit_mw"):
        if col not in result.columns:
            result = result.with_columns(pl.lit(None).cast(pl.Float64).alias(col))

    if not include_net_import:
        return result.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("net_import_mw")
        )
    return result.join(
        read_novomodelo_bus_net_import(novomodelo_output_dir),
        on=["entity_id", "stage_id"],
        how="left",
    )


def _weighted_scenario_values(
    lf: pl.LazyFrame,
    id_col: str,
    flow_cols: list[str],
    stage_cols: list[str],
    block_hours: pl.DataFrame | None,
    *,
    summed_cols: Sequence[str] = (),
) -> pl.LazyFrame:
    """Compute per-scenario values (one row per scenario+entity+stage).

    Returns LazyFrame with columns: scenario_id, entity_id, stage_id, and
    one column per variable in *flow_cols* + *stage_cols* + *summed_cols*.

    *flow_cols* and *stage_cols* resolve as :func:`stage_level_rows` does, which
    reads a file with and one without stage rows alike. *summed_cols* hold
    per-block totals (R$, MWh): the stage value is their sum over the rows of the
    stage, with or without block hours, never the hours-weighted mean that
    *flow_cols* take, which would understate it by the stage's hours.
    """
    keys = ["scenario_id", id_col, "stage_id"]
    values = stage_level_rows(lf, id_col, [*flow_cols, *stage_cols], block_hours)
    if summed_cols:
        totals = lf.group_by(keys).agg([pl.col(c).sum() for c in summed_cols])
        values = values.join(totals, on=keys)
    return values.rename({id_col: "entity_id"})


def _compute_percentiles(
    per_scenario: pl.LazyFrame,
    value_cols: list[str],
    weights: ScenarioWeights,
) -> pl.DataFrame:
    """Aggregate per-scenario values into p10/p50/p90 per (entity, stage).

    Returns DataFrame with columns: entity_id, stage_id, and for each var
    in *value_cols*: ``{var}_p10``, ``{var}_p50``, ``{var}_p90``.
    """
    aggs = [
        weights.quantile(c, q).alias(f"{c}_p{round(q * 100)}")
        for c in value_cols
        for q in (0.1, 0.5, 0.9)
    ]
    return (
        weights.attach(per_scenario)
        .group_by("entity_id", "stage_id")
        .agg(aggs)
        .sort("entity_id", "stage_id")
        .collect(engine="streaming")
    )


def read_novomodelo_hydro_percentiles(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Read Novomodelo hydro p10/p50/p90 per (entity_id, stage_id).

    Returns DataFrame with columns: entity_id, stage_id, and for each
    hydro variable: ``{var}_p10``, ``{var}_p50``, ``{var}_p90``.

    The water value of a stage follows the rule of
    :func:`read_novomodelo_hydro_means`: its stage row's value, otherwise the mean
    over its blocks weighted by their hours.
    """
    lf = scan_simulation_entity(novomodelo_output_dir, "hydros")
    if lf is None:
        return pl.DataFrame()
    lf = _attach_pumped_flows(novomodelo_output_dir, lf)

    flow_cols = [
        "generation_mw",
        "turbined_m3s",
        "spillage_m3s",
        "evaporation_m3s",
        "outflow_m3s",
        # Operational slacks — surfaced as novomodelo-only series on the
        # plant-detail tab.  Percentiles are needed so the band+P10/P90
        # tooltip works the same as for the rest of the flow variables;
        # without them only the Novomodelo Mean line is plotted and the
        # unified-x hover has nothing to lock onto.
        "water_withdrawal_violation_pos_m3s",
        "water_withdrawal_violation_neg_m3s",
        "inflow_nonnegativity_slack_m3s",
        "evaporation_violation_pos_m3s",
        "evaporation_violation_neg_m3s",
        "diverted_outflow_m3s",
        "diverted_inflow_m3s",
        "turbined_slack_m3s",
        "outflow_slack_below_m3s",
        "pumped_out_m3s",
        "pumped_in_m3s",
    ]
    stage_cols = [
        "storage_final_hm3",
        "incremental_inflow_m3s",
        "water_value_per_hm3",
        "stored_energy_initial_mwh",
        "stored_energy_final_mwh",
        "incremental_inflow_energy_mw",
        "equivalent_productivity_mw_per_m3s",
    ]
    available = set(lf.collect_schema().names())
    avail_flow = [c for c in flow_cols if c in available]
    avail_stage = [c for c in stage_cols if c in available]
    all_vars = avail_flow + avail_stage
    if not all_vars:
        return pl.DataFrame()

    block_hours = _load_block_hours(novomodelo_output_dir)
    weights = read_novomodelo_scenario_weights(novomodelo_output_dir)
    try:
        per_sc = _weighted_scenario_values(
            lf, "hydro_id", avail_flow, avail_stage, block_hours
        )
        return _compute_percentiles(per_sc, all_vars, weights)
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to compute hydro percentiles: "
            f"{novomodelo_output_dir / 'simulation' / 'hydros'}"
        ) from exc


def read_novomodelo_thermal_percentiles(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Read Novomodelo thermal p10/p50/p90 per (entity_id, stage_id).

    The dispatch cost and generation energy bands are left out for a run that
    lacks the column.
    """
    lf = scan_simulation_entity(novomodelo_output_dir, "thermals")
    if lf is None:
        return pl.DataFrame()

    available = set(lf.collect_schema().names())
    if "generation_mw" not in available:
        return pl.DataFrame()

    summed = [c for c in _THERMAL_SUMMED_COLUMNS if c in available]
    block_hours = _load_block_hours(novomodelo_output_dir)
    weights = read_novomodelo_scenario_weights(novomodelo_output_dir)
    try:
        per_sc = _weighted_scenario_values(
            lf, "thermal_id", ["generation_mw"], [], block_hours, summed_cols=summed
        )
        return _compute_percentiles(per_sc, ["generation_mw", *summed], weights)
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to compute thermal percentiles: "
            f"{novomodelo_output_dir / 'simulation' / 'thermals'}"
        ) from exc


def read_novomodelo_bus_percentiles(
    novomodelo_output_dir: Path, *, include_net_import: bool = True
) -> pl.DataFrame:
    """Read Novomodelo bus p10/p50/p90 per (entity_id, stage_id), the load
    buses' net import (:func:`_bus_net_import_per_scenario`) included.

    Without *include_net_import* ``system/lines.json`` is not read and the net
    import columns are left out, as for a case without lines."""
    lf = scan_simulation_entity(novomodelo_output_dir, "buses")
    if lf is None:
        return pl.DataFrame()

    available = set(lf.collect_schema().names())
    flow_cols = [c for c in ["spot_price", "deficit_mw"] if c in available]
    if not flow_cols:
        return pl.DataFrame()

    block_hours = _load_block_hours(novomodelo_output_dir)
    weights = read_novomodelo_scenario_weights(novomodelo_output_dir)
    try:
        per_sc = _weighted_scenario_values(lf, "bus_id", flow_cols, [], block_hours)
        percentiles = _compute_percentiles(per_sc, flow_cols, weights)
        if not include_net_import:
            return percentiles
        net_import = _bus_net_import_per_scenario(novomodelo_output_dir)
        if net_import is None:
            return percentiles
        return percentiles.join(
            _compute_percentiles(net_import, ["net_import_mw"], weights),
            on=["entity_id", "stage_id"],
            how="left",
        )
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to compute bus percentiles: "
            f"{novomodelo_output_dir / 'simulation' / 'buses'}"
        ) from exc


def _load_entity_bus_map(
    novomodelo_output_dir: Path,
    entity: str,
) -> dict[int, int]:
    """Load entity_id → bus_id mapping from system JSON.

    A missing system JSON is the deliberate "optional file" case and yields
    an empty map. A JSON that exists but cannot be parsed, or whose entries
    lack ``bus_id``, is a genuine read failure and raises
    :class:`NovomodeloReadError` rather than being silently converted to an empty
    map — that silent conversion is the defect this reader is not allowed
    to reintroduce.
    """
    path = _find_system_json(novomodelo_output_dir, f"{entity}.json")
    if path is None:
        return {}
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        return {int(e["id"]): int(e["bus_id"]) for e in data.get(entity, [])}
    except Exception as exc:
        raise NovomodeloReadError(
            f"Failed to read {entity} bus map from {path}"
        ) from exc


def _agg_bus_level_vars(
    bus_lf: pl.LazyFrame | None,
    block_hours: pl.DataFrame | None,
) -> tuple[pl.DataFrame, list[str]] | None:
    """Per-scenario load, deficit and excess by bus, with the variables present."""
    if bus_lf is None:
        return None

    avail = set(bus_lf.collect_schema().names())
    bus_avail = [c for c in ("load_mw", "deficit_mw", "excess_mw") if c in avail]
    if not bus_avail:
        return None

    if block_hours is not None:
        bh = block_hours.lazy()
        weighted_means = [
            ((pl.col(c) * pl.col("hours")).sum() / pl.col("hours").sum()).alias(c)
            for c in bus_avail
        ]
        bus_sc = (
            bus_lf.join(bh, on=["stage_id", "block_id"])
            .group_by(["scenario_id", "bus_id", "stage_id"])
            .agg(weighted_means)
            .collect(engine="streaming")
        )
    else:
        bus_sc = (
            bus_lf.filter(pl.col("block_id") == 0)
            .group_by(["scenario_id", "bus_id", "stage_id"])
            .agg([pl.col(c).mean() for c in bus_avail])
            .collect(engine="streaming")
        )
    return bus_sc, bus_avail


def _agg_entity_by_bus(
    lf: pl.LazyFrame | None,
    id_col: str,
    value_col: str,
    bus_map: dict[int, int],
    out_col: str,
    block_hours: pl.DataFrame | None,
) -> pl.DataFrame | None:
    """Aggregate an entity variable by bus with block-hours weighting."""
    if lf is None or not bus_map:
        return None

    available = set(lf.collect_schema().names())
    if value_col not in available:
        return None

    mapping = pl.DataFrame(
        {id_col: list(bus_map.keys()), "bus_id": list(bus_map.values())}
    )
    joined = lf.join(mapping.lazy(), on=id_col)

    bus_totals = joined.group_by(["scenario_id", "bus_id", "stage_id", "block_id"]).agg(
        pl.col(value_col).sum()
    )

    if block_hours is not None:
        bh = block_hours.lazy()
        per_sc = (
            bus_totals.join(bh, on=["stage_id", "block_id"])
            .group_by(["scenario_id", "bus_id", "stage_id"])
            .agg(
                (pl.col(value_col) * pl.col("hours")).sum().alias("_w"),
                pl.col("hours").sum().alias("_h"),
            )
            .with_columns((pl.col("_w") / pl.col("_h")).alias(out_col))
            .drop("_w", "_h")
        )
    else:
        per_sc = (
            bus_totals.filter(pl.col("block_id") == 0)
            .group_by(["scenario_id", "bus_id", "stage_id"])
            .agg(pl.col(value_col).sum().alias(out_col))
        )
    return per_sc.collect(engine="streaming")


def _agg_hydro_bus_generation(
    novomodelo_output_dir: Path,
    block_hours: pl.DataFrame | None,
) -> pl.DataFrame:
    """Aggregate hydro generation by bus from the ``hydro_bus_generation`` partition.

    The partition already carries ``bus_id`` per row, so — unlike
    thermal/NCS — no plant→bus map or join is needed here.

    When ``block_hours`` (``stages.json``) is available, ``generation_mwh``
    is already hours-weighted energy per block (novomodelo applies that
    weighting on the writer side), so summing it across ``hydro_id`` and
    ``block_id`` — including any null-``block_id`` stage-level row —
    gives the bus/stage/scenario total energy with NO re-weighting.
    Dividing that total by the stage's total hours converts it back into
    the same hours-weighted mean-MW figure the thermal/NCS branches
    compute, so ``hydro_gen_mw`` stays comparable to them.

    Without ``stages.json`` there is no stage-hours denominator to
    convert the energy total back to a power figure, so this branch
    mirrors every sibling aggregator in this module (``_agg_entity_by_bus``,
    :func:`read_novomodelo_hydro_means`, :func:`read_novomodelo_thermal_means`,
    :func:`read_novomodelo_bus_means`): take the ``block_id == 0`` row — novomodelo's
    per-block ``generation_mw`` is already a genuine MW figure, no
    weighting needed — and sum it across hydros per bus/stage/scenario.
    A null-``block_id`` stage-level row does not equal ``0`` and is
    excluded here, exactly as the sibling branches exclude every
    non-representative block. Summing ``generation_mwh`` instead (the
    bug this branch fixes) would silently relabel an energy total as a
    power figure, off by the block-hours factor.

    Absence of the partition is deliberately NOT caught here — a
    missing ``simulation/hydro_bus_generation/`` directory must surface
    :class:`NovomodeloPartitionMissingError` to the caller of
    :func:`read_novomodelo_bus_aggregates`, not degrade to zero hydro
    generation per bus (the regression this function exists to fix).
    """
    lf = read_novomodelo_hydro_bus_generation(novomodelo_output_dir)

    if block_hours is not None:
        energy = lf.group_by(["scenario_id", "bus_id", "stage_id"]).agg(
            pl.col("generation_mwh").sum().alias("_energy_mwh")
        )
        stage_hours = (
            block_hours.lazy()
            .group_by("stage_id")
            .agg(pl.col("hours").sum().alias("_hours"))
        )
        per_sc = (
            energy.join(stage_hours, on="stage_id")
            .with_columns(
                (pl.col("_energy_mwh") / pl.col("_hours")).alias("hydro_gen_mw")
            )
            .drop("_energy_mwh", "_hours")
        )
    else:
        per_sc = (
            lf.filter(pl.col("block_id") == 0)
            .group_by(["scenario_id", "bus_id", "stage_id"])
            .agg(pl.col("generation_mw").sum().alias("hydro_gen_mw"))
        )

    return per_sc.collect(engine="streaming")


def _join_bus_frames(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """Full-join the per-scenario bus frames on scenario, bus and stage."""
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.join(
            f,
            on=["scenario_id", "bus_id", "stage_id"],
            how="full",
            coalesce=True,
        )
    return merged


def _bus_scenario_percentiles(
    merged: pl.DataFrame, variables: list[str], weights: ScenarioWeights
) -> pl.DataFrame:
    """p10/p50/p90 across scenarios of each present *variables* column per bus/stage."""
    aggs = [
        weights.quantile(c, q).alias(f"{c}_p{round(q * 100)}")
        for c in variables
        if c in merged.columns
        for q in (0.1, 0.5, 0.9)
    ]
    if not aggs:
        return pl.DataFrame()

    return (
        weights.attach(merged)
        .group_by("bus_id", "stage_id")
        .agg(aggs)
        .sort("bus_id", "stage_id")
    )


def read_novomodelo_bus_aggregates(
    novomodelo_output_dir: Path,
) -> pl.DataFrame:
    """Compute per-bus aggregated simulation percentiles.

    Aggregates hydro generation, thermal generation, NCS generation,
    load, deficit, and excess by bus, then computes p10/p50/p90 across
    scenarios.

    Hydro generation is read from novomodelo's
    ``simulation/hydro_bus_generation/`` partition (see
    :func:`read_novomodelo_hydro_bus_generation`), which carries ``bus_id`` per
    row directly. ``system/hydros.json`` carries no plant-level ``bus_id``,
    so unlike thermal/NCS there is no plant→bus map
    for hydro; a missing partition is a real operational state (the run did not
    write it), not "no hydro generation", and propagates
    :class:`~novomodelo_bridge.core.errors.NovomodeloPartitionMissingError` to the caller
    rather than degrading to zero.

    Returns DataFrame with columns: bus_id, stage_id, and for each
    variable: ``{var}_p10``, ``{var}_p50``, ``{var}_p90``.
    """
    block_hours = _load_block_hours(novomodelo_output_dir)

    bus_lf = scan_simulation_entity(novomodelo_output_dir, "buses")

    thermal_bus_map = _load_entity_bus_map(novomodelo_output_dir, "thermals")
    thermal_lf = scan_simulation_entity(novomodelo_output_dir, "thermals")

    ncs_bus_map = _load_entity_bus_map(
        novomodelo_output_dir, "non_controllable_sources"
    )
    ncs_lf = scan_simulation_entity(novomodelo_output_dir, "non_controllables")

    frames: list[pl.DataFrame] = []
    all_vars: list[str] = []

    bus_level = _agg_bus_level_vars(bus_lf, block_hours)
    if bus_level is not None:
        bus_sc, bus_avail = bus_level
        frames.append(bus_sc)
        all_vars.extend(bus_avail)

    # Hydro generation: the partition already carries bus_id, so it is
    # aggregated directly rather than through the map/join loop below —
    # absence must raise, not silently drop out
    # of ``frames`` the way a ``None``-returning entity aggregation would.
    frames.append(_agg_hydro_bus_generation(novomodelo_output_dir, block_hours))
    all_vars.append("hydro_gen_mw")

    # Thermal / NCS entity aggregations (still map-and-join: those entities
    # keep a plant-level bus_id in their system JSON).
    for lf, id_col, val_col, bmap, out in [
        (
            thermal_lf,
            "thermal_id",
            "generation_mw",
            thermal_bus_map,
            "thermal_gen_mw",
        ),
        (
            ncs_lf,
            "non_controllable_id",
            "generation_mw",
            ncs_bus_map,
            "ncs_gen_mw",
        ),
    ]:
        result = _agg_entity_by_bus(lf, id_col, val_col, bmap, out, block_hours)
        if result is not None:
            frames.append(result)
            all_vars.append(out)

    merged = _join_bus_frames(frames)

    if "load_mw" in merged.columns and "ncs_gen_mw" in merged.columns:
        merged = merged.with_columns(
            (
                pl.col("load_mw").fill_null(0.0) - pl.col("ncs_gen_mw").fill_null(0.0)
            ).alias("net_load_mw")
        )
        all_vars.append("net_load_mw")

    weights = read_novomodelo_scenario_weights(novomodelo_output_dir)
    return _bus_scenario_percentiles(merged, all_vars, weights)


def read_novomodelo_cost_breakdown(
    novomodelo_output_dir: Path,
    max_stage_id: int | None = None,
) -> dict[str, float]:
    """Read cost breakdown from Novomodelo simulation costs entity.

    Returns ``{category: mean_total_R$}``, the expectation across scenarios,
    summed across all stages and blocks.  Zero-cost categories are excluded.

    Parameters
    ----------
    novomodelo_output_dir:
        Path to the Novomodelo ``output/`` directory.
    max_stage_id:
        If provided, only include stages with ``stage_id <= max_stage_id``. Used to make
        the cost breakdown comparable to the source model, which usually reports a
        shorter horizon than Novomodelo.
    """
    lf = scan_simulation_entity(novomodelo_output_dir, "costs")
    if lf is None:
        return {}

    # Sum every individual cost component (the canonical set, so no column is
    # silently dropped). The aggregate
    # roll-ups (hydro_violation_cost, total/immediate/future) are excluded.
    cost_cols = list(NOVOMODELO_COST_COMPONENT_COLUMNS)

    available = set(lf.collect_schema().names())
    cols = [c for c in cost_cols if c in available]
    if not cols:
        return {}

    has_discount = "discount_factor" in available

    if max_stage_id is not None and "stage_id" in available:
        lf = lf.filter(pl.col("stage_id") <= max_stage_id)

    try:
        # Discount costs to present value, then sum per scenario.
        if has_discount:
            disc_exprs = [
                (pl.col(c) * pl.col("discount_factor")).sum().alias(c) for c in cols
            ]
        else:
            disc_exprs = [pl.col(c).sum() for c in cols]

        weights = read_novomodelo_scenario_weights(novomodelo_output_dir)
        per_sc = weights.attach(lf.group_by("scenario_id").agg(disc_exprs))
        means = per_sc.select([weights.mean(c) for c in cols]).collect()
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to read Novomodelo cost breakdown: "
            f"{novomodelo_output_dir / 'simulation' / 'costs'}"
        ) from exc

    result: dict[str, float] = {}
    for c in cols:
        v = float(means[c][0] or 0)
        if abs(v) > 0.01:
            result[c] = v

    return result


def _anticipated_thermal_prices(
    novomodelo_output_dir: Path, thermal_ids: Iterable[int]
) -> pl.DataFrame:
    """``thermal_id``/``stage_id``/``price`` (R$/MWh, null for the plant's
    base cost) for the anticipated thermals: their stage rows of
    ``constraints/thermal_bounds.parquet``, the only rows novomodelo accepts
    for them."""
    schema = pl.Schema(
        {"thermal_id": pl.Int32, "stage_id": pl.Int32, "price": pl.Float64}
    )
    path = (
        case_dir_for(novomodelo_output_dir) / "constraints" / "thermal_bounds.parquet"
    )
    if not path.is_file():
        return pl.DataFrame(schema=schema)
    try:
        bounds = pl.read_parquet(path)
    except Exception as exc:
        raise NovomodeloReadError(f"Failed to read {path}") from exc
    if "cost_per_mwh" not in bounds.columns:
        return pl.DataFrame(schema=schema)
    return (
        bounds.filter(
            pl.col("block_id").is_null() & pl.col("thermal_id").is_in(list(thermal_ids))
        )
        .select("thermal_id", "stage_id", pl.col("cost_per_mwh").alias("price"))
        .cast(schema)
    )


def read_novomodelo_gnl_delivered_cost(novomodelo_output_dir: Path) -> float | None:
    """Expected present value, R$, of the anticipated (GNL) generation
    delivered over the horizon, priced at each plant's cost.

    novomodelo books an anticipated plant's fuel when the generation is
    committed and charges nothing on delivery, so its costs hold none of
    this; it is the counterpart of the source model's GNL fuel at delivery.
    The price of a stage is its ``thermal_bounds`` stage row, else the
    plant's ``cost_per_mwh``; the discount is the stage's
    ``discount_factor``. ``None`` when the run has no anticipated plant.
    """
    lf = scan_simulation_entity(novomodelo_output_dir, "thermals")
    if lf is None or "is_anticipated" not in lf.collect_schema().names():
        return None
    base = {
        int(t["id"]): float(t["cost_per_mwh"])
        for t in read_novomodelo_thermals(novomodelo_output_dir)
        if t.get("anticipated_config") is not None
    }
    if not base:
        return None
    prices = _anticipated_thermal_prices(novomodelo_output_dir, base)
    weights = read_novomodelo_scenario_weights(novomodelo_output_dir)
    costs = scan_simulation_entity(novomodelo_output_dir, "costs")
    try:
        valued = (
            lf.filter(pl.col("is_anticipated"))
            .group_by("scenario_id", "stage_id", "thermal_id")
            .agg(pl.col("generation_mwh").sum())
            .join(prices.lazy(), on=["thermal_id", "stage_id"], how="left")
            .with_columns(
                pl.coalesce(
                    "price",
                    pl.col("thermal_id").replace_strict(base, return_dtype=pl.Float64),
                )
            )
        )
        discount = pl.lit(1.0)
        if costs is not None and "discount_factor" in costs.collect_schema().names():
            factors = costs.group_by("scenario_id", "stage_id").agg(
                pl.col("discount_factor").first()
            )
            valued = valued.join(factors, on=["scenario_id", "stage_id"], how="left")
            discount = pl.col("discount_factor").fill_null(1.0)
        per_scenario = valued.group_by("scenario_id").agg(
            (pl.col("generation_mwh") * pl.col("price") * discount).sum().alias("gnl")
        )
        mean = weights.attach(per_scenario).select(weights.mean("gnl")).collect()
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to read Novomodelo anticipated thermal generation: "
            f"{novomodelo_output_dir / 'simulation' / 'thermals'}"
        ) from exc
    return float(mean["gnl"][0] or 0.0)


def read_novomodelo_stage_costs(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Read Novomodelo per-stage immediate/future/thermal cost (expected across scenarios).

    Returns a DataFrame with columns ``stage_id`` (Int64), ``immediate_cost`` (Float64,
    R$), ``future_cost`` (Float64, R$), ``thermal_cost`` (Float64, R$),
    ``anticipated_thermal_cost`` (Float64, R$) and the derived ``thermal_cost_total`` (=
    ``thermal_cost`` + ``anticipated_thermal_cost``). All are raw, *undiscounted* stage
    values — the counterparts of the source model's MEDIAS-SIN ``COPER`` /
    ``CUSTO_FUTURO`` / ``CTERM`` (after the 10⁶ R$ unit conversion on the source model
    side).

    ``anticipated_thermal_cost`` is the GNL forward-committed thermal fuel that Novomodelo
    books on the decision-stage commitment column (part of ``immediate_cost`` but
    excluded from ``thermal_cost``).
    ``thermal_cost_total`` is the whole thermal generation cost, GNL at commitment.

    Novomodelo's costs table is one row per ``(scenario_id, stage_id, block_id)``;
    we sum block-level immediate_cost / thermal_cost / anticipated_thermal_cost
    within each (scenario, stage) and keep the (scenario, stage) value of
    future_cost, then take the expectation across scenarios.  ``future_cost`` is identical
    across blocks of the same stage so a ``max`` (= any) collapse is safe.
    """
    _SUM_COLS = ("immediate_cost", "thermal_cost", "anticipated_thermal_cost")
    _ALL_COLS = (
        "immediate_cost",
        "future_cost",
        "thermal_cost",
        "anticipated_thermal_cost",
    )
    _OUT_COLS = (*_ALL_COLS, "thermal_cost_total")
    empty = pl.DataFrame(
        schema={"stage_id": pl.Int64, **{c: pl.Float64 for c in _OUT_COLS}}
    )

    lf = scan_simulation_entity(novomodelo_output_dir, "costs")
    if lf is None:
        return empty

    # future_cost is a per-stage quantity replicated across blocks; ``max``
    # collapses without double-counting.
    agg_exprs: list[pl.Expr] = [
        *(pl.col(c).sum().alias(c) for c in _SUM_COLS),
        pl.col("future_cost").max().alias("future_cost"),
    ]

    try:
        weights = read_novomodelo_scenario_weights(novomodelo_output_dir)
        per_sc = weights.attach(lf.group_by(["scenario_id", "stage_id"]).agg(agg_exprs))
        mean_cols = [weights.mean(c) for c in _ALL_COLS]
        df = per_sc.group_by("stage_id").agg(mean_cols).sort("stage_id").collect()
    except Exception as exc:
        raise NovomodeloReadError(
            "Failed to read Novomodelo per-stage costs: "
            f"{novomodelo_output_dir / 'simulation' / 'costs'}"
        ) from exc

    df = df.with_columns(
        (pl.col("thermal_cost") + pl.col("anticipated_thermal_cost")).alias(
            "thermal_cost_total"
        )
    )
    return df.select(["stage_id", *_OUT_COLS]).cast(
        {"stage_id": pl.Int64, **{c: pl.Float64 for c in _OUT_COLS}}
    )


_CONVERGENCE_SCHEMA: dict[str, type[pl.DataType]] = {
    "iteration": pl.Int64,
    "lower_bound": pl.Float64,
    "upper_bound": pl.Float64,
}


def read_novomodelo_convergence(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Read Novomodelo convergence data from training output.

    Returns DataFrame with columns: ``iteration`` (Int64),
    ``lower_bound`` (Float64), ``upper_bound`` (Float64), as
    ``training/convergence.parquet`` names them.
    """
    empty = pl.DataFrame(schema=_CONVERGENCE_SCHEMA)

    conv_path = novomodelo_output_dir / "training" / "convergence.parquet"
    if not conv_path.exists():
        if conv_path.parent.is_dir():
            emit(
                report_file_missing_diagnostic(
                    "output/training/convergence.parquet",
                    conv_path,
                    "the report leaves out the training convergence.",
                ),
                logger=_LOG,
            )
        return empty

    try:
        df = pl.read_parquet(conv_path)
    except Exception as exc:
        raise NovomodeloReadError(
            f"Failed to read convergence.parquet: {conv_path}"
        ) from exc

    missing = [c for c in _CONVERGENCE_SCHEMA if c not in df.columns]
    if missing:
        emit(
            report_file_unreadable_diagnostic(
                "output/training/convergence.parquet",
                conv_path,
                "the report leaves out the training convergence.",
                f"no {', '.join(missing)} column among {', '.join(df.columns)}",
            ),
            logger=_LOG,
        )
        return empty

    return df.select([pl.col(c).cast(t) for c, t in _CONVERGENCE_SCHEMA.items()])


def read_novomodelo_convergence_bounds(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Read the training bounds and the upper-bound kind, one row per iteration.

    Columns: ``iteration`` (Int64), ``lower_bound``, ``upper_bound``,
    ``upper_bound_std`` (Float64) and ``upper_bound_kind`` (Utf8), sorted by
    ``iteration``. Bounds are in R$; ``upper_bound_std`` is the sample standard
    deviation of a statistical upper bound and null under an exact one;
    ``upper_bound_kind`` is constant within one run.

    Columns are matched by exact name, so a file without them is reported, not
    guessed at. Empty frame when the file is absent or lacks ``iteration``,
    ``lower_bound``, ``upper_bound`` or ``upper_bound_kind``.
    """
    schema = pl.Schema(
        {
            "iteration": pl.Int64,
            "lower_bound": pl.Float64,
            "upper_bound": pl.Float64,
            "upper_bound_std": pl.Float64,
            "upper_bound_kind": pl.Utf8,
        }
    )
    empty = pl.DataFrame(schema=schema)
    effect = "the report leaves out the training convergence."

    conv_path = novomodelo_output_dir / "training" / "convergence.parquet"
    if not conv_path.exists():
        if conv_path.parent.is_dir():
            emit(
                report_file_missing_diagnostic(
                    "output/training/convergence.parquet", conv_path, effect
                ),
                logger=_LOG,
            )
        return empty

    try:
        df = pl.read_parquet(conv_path)
    except Exception as exc:
        raise NovomodeloReadError(
            f"Failed to read convergence.parquet: {conv_path}"
        ) from exc

    required = ("iteration", "lower_bound", "upper_bound", "upper_bound_kind")
    if not set(required) <= set(df.columns):
        emit(
            report_file_unreadable_diagnostic(
                "output/training/convergence.parquet",
                conv_path,
                effect,
                _missing_columns(required, df.columns),
            ),
            logger=_LOG,
        )
        return empty

    std = (
        pl.col("upper_bound_std")
        if "upper_bound_std" in df.columns
        else pl.lit(None).alias("upper_bound_std")
    )
    return (
        df.select("iteration", "lower_bound", "upper_bound", std, "upper_bound_kind")
        .cast(schema)
        .sort("iteration")
    )


def read_novomodelo_hydro_metadata(novomodelo_output_dir: Path) -> dict[int, dict]:
    """Read hydro metadata from ``system/hydros.json``.

    Productivity comes from :func:`resolve_hydro_productivities` and is
    surfaced as ``productivity_mw_per_m3s``.

    Returns ``{entity_id: {"name": str, "productivity_mw_per_m3s": float | None,
    "min_storage_hm3": float, ...}}``.

    This reader's job is plant *physics* (productivity, storage, outflow/
    generation bounds) — it does **not** carry a plant-level bus id:
    ``system/hydros.json`` has none, and the compare layer's plant->bus label
    comes from the ``simulation/hydro_bus_generation/`` partition via
    :func:`read_novomodelo_hydro_bus_labels`. Omitting the key (rather than
    setting it ``None``) makes a caller expecting it fail with ``KeyError``
    instead of silently degrading to an empty bus map.
    """
    hydros_path, hydros, _ = _read_hydros_json(novomodelo_output_dir)
    if hydros_path is None or not hydros:
        return {}

    # Shared with the dashboard so the two never report a different ρ for the
    # same plant.
    productivities = resolve_hydro_productivities(hydros_path.parent.parent, hydros)

    result: dict[int, dict] = {}
    for hydro in hydros:
        entity_id = hydro["id"]
        prod = productivities.get(entity_id)

        reservoir = hydro["reservoir"]
        outflow = hydro["outflow"]
        generation = hydro["generation"]

        result[entity_id] = {
            "name": hydro["name"],
            "productivity_mw_per_m3s": float(prod) if prod is not None else None,
            "min_storage_hm3": float(reservoir["min_storage_hm3"]),
            "max_storage_hm3": float(reservoir["max_storage_hm3"]),
            "min_outflow_m3s": float(outflow["min_outflow_m3s"]),
            # ``max_outflow_m3s`` is typically null in novomodelo cases — leave as
            # None so the dashboard can skip the dashed line.
            "max_outflow_m3s": (
                float(outflow["max_outflow_m3s"])
                if outflow.get("max_outflow_m3s") is not None
                else None
            ),
            "min_turbined_m3s": float(generation["min_turbined_m3s"]),
            "max_turbined_m3s": float(generation["max_turbined_m3s"]),
            "min_generation_mw": float(generation["min_generation_mw"]),
            "max_generation_mw": float(generation["max_generation_mw"]),
            # Deliberately no "bus_id" key: see the docstring above.
        }

    return result


def read_novomodelo_hydro_bus_labels(
    novomodelo_output_dir: Path,
) -> dict[int, frozenset[int]]:
    """Derive the plant -> bus *label* map from the ``hydro_bus_generation`` partition.

    ``read_novomodelo_hydro_metadata`` carries no plant-level ``bus_id``; this is
    the compare layer's source for the plant->bus label: it reads
    :func:`read_novomodelo_hydro_bus_generation` and collapses it to the distinct
    ``(hydro_id, bus_id)`` pairs.

    Returns ``{hydro_id: frozenset(bus_id, ...)}``. A plant with a single bus
    (every real deck today) maps to a one-element ``frozenset``; a plant
    genuinely present at more than one bus in the partition (only possible
    once multi-bus hydro support lands) keeps every one of its buses
    here — callers decide how to handle that ambiguity (see
    ``novomodelo_bridge.comparators.analyze._bus_name_lookups``), this reader does
    not silently pick one.

    Absence vs. present-but-empty mirrors :func:`read_novomodelo_hydro_bus_generation`
    exactly (this function adds no aggregation of its own, so it inherits that
    contract unchanged): a missing ``simulation/hydro_bus_generation/``
    directory raises :class:`~novomodelo_bridge.core.errors.NovomodeloPartitionMissingError`;
    a present-but-empty partition (already diagnosed by the underlying
    reader) yields an empty dict here.
    """
    lf = read_novomodelo_hydro_bus_generation(novomodelo_output_dir)
    pairs = lf.select("hydro_id", "bus_id").unique().collect(engine="streaming")

    result: dict[int, set[int]] = {}
    for row in pairs.iter_rows(named=True):
        result.setdefault(int(row["hydro_id"]), set()).add(int(row["bus_id"]))

    return {hid: frozenset(buses) for hid, buses in result.items()}


def read_novomodelo_load_bus_ids(novomodelo_output_dir: Path) -> frozenset[int]:
    """Return the buses with a positive mean load at one stage or more.

    A bus with zero load at every stage of
    ``scenarios/load_seasonal_stats.parquet`` is an accounting node, such as
    a transshipment bus, rather than a market. Absent file: empty set.
    """
    path = (
        case_dir_for(novomodelo_output_dir)
        / "scenarios"
        / "load_seasonal_stats.parquet"
    )
    if not path.exists():
        emit(
            report_file_missing_diagnostic(
                "scenarios/load_seasonal_stats.parquet",
                path,
                "the report cannot tell the market buses from the "
                "transshipment buses: it places no hydro plant that spans "
                "several buses and compares no bus's net import.",
            ),
            logger=_LOG,
        )
        return frozenset()
    try:
        stats = pl.read_parquet(path, columns=["bus_id", "mean_mw"])
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise NovomodeloReadError(
            f"Failed to read load_seasonal_stats.parquet: {path}"
        ) from exc
    loaded = stats.filter(pl.col("mean_mw") > 0)["bus_id"].unique()
    return frozenset(int(b) for b in loaded)


def hydro_home_bus(bus_ids: Iterable[int], load_bus_ids: frozenset[int]) -> int | None:
    """Return the one bus that a hydro plant's reservoir quantities count at.

    A plant split across buses, such as Itaipu's 60 Hz half on a
    transshipment bus, has its home at the only one of them with load.
    Returns ``None`` when no bus, or more than one, qualifies: picking one
    then would misattribute the reservoir, so callers leave the plant out
    of the per-bus views and say so.
    """
    distinct = set(bus_ids)
    if len(distinct) == 1:
        return next(iter(distinct))
    loaded = distinct & load_bus_ids
    return next(iter(loaded)) if len(loaded) == 1 else None


SPLIT_PLANT_COLUMNS = ["Hydro ID", "Name", "Buses", "Buses with load"]
SPLIT_PLANT_SUMMARY = (
    "The listed hydro plants have generating units at more than one bus, and "
    "none or several of those buses have load, so no one bus can stand for "
    "the whole plant."
)


def split_plant_row(
    hydro_id: int, name: str, bus_ids: Iterable[int], load_bus_ids: frozenset[int]
) -> list[object]:
    """The table row naming a plant :func:`hydro_home_bus` found no home for."""
    distinct = sorted(set(bus_ids))
    return [
        hydro_id,
        name,
        ", ".join(str(bus) for bus in distinct),
        sum(1 for bus in distinct if bus in load_bus_ids),
    ]


def read_novomodelo_productivity_detail(novomodelo_output_dir: Path) -> dict[int, dict]:
    """Read the per-hydro converted building blocks for the Productivity tab.

    Surfaces the productivity building blocks novomodelo-bridge wrote into
    ``system/hydros.json`` so the Building-Blocks table can show them next to
    the source model HIDR cadastro values: ``specific_productivity``
    (``specific_productivity_mw_per_m3s_per_m``), ``tailwater_m`` (constant
    ``tailrace.coefficients[0]``), ``losses_m`` (constant
    ``hydraulic_losses.value_m``), ``vmin_hm3`` / ``vmax_hm3``.

    Returns ``{hydro_id: {"name", "specific_productivity", "tailwater_m", "losses_m",
    "vmin_hm3", "vmax_hm3"}}``; per-field values are ``None`` when absent.  Returns an
    empty dict when :func:`read_novomodelo_hydros` yields no plant.  (The
    point/equivalent/accumulated productivities are *not* read from Novomodelo here — the
    Productivity-tab scatters validate the conversion against what novomodelo-bridge computes
    from the source model inputs, and the realized per-stage productivity comes from the
    simulation generation/turbined comparison rows.)
    """
    result: dict[int, dict] = {}
    for hydro in read_novomodelo_hydros(novomodelo_output_dir):
        hid = hydro["id"]

        tailrace = hydro.get("tailrace") or {}
        coeffs = tailrace.get("coefficients") or []
        tailwater_m = float(coeffs[0]) if coeffs else None

        losses = hydro.get("hydraulic_losses") or {}
        losses_m = (
            float(losses["value_m"])
            if losses.get("type") == "constant" and losses.get("value_m") is not None
            else None
        )

        reservoir = hydro["reservoir"]
        spec = hydro.get("specific_productivity_mw_per_m3s_per_m")

        result[hid] = {
            "name": hydro["name"],
            "specific_productivity": float(spec) if spec is not None else None,
            "tailwater_m": tailwater_m,
            "losses_m": losses_m,
            "vmin_hm3": float(reservoir["min_storage_hm3"]),
            "vmax_hm3": float(reservoir["max_storage_hm3"]),
        }

    return result


def _find_system_json(novomodelo_output_dir: Path, filename: str) -> Path | None:
    """Locate a system JSON file near the Novomodelo output directory."""
    case_dir = case_dir_for(novomodelo_output_dir)
    for candidate in [case_dir, novomodelo_output_dir, case_dir.parent]:
        p = candidate / "system" / filename
        if p.exists():
            return p
    return None


def _emit_system_json_missing(
    novomodelo_output_dir: Path, filename: str, effect: str
) -> None:
    """Note a ``system/`` JSON the conversion always writes as missing."""
    emit(
        report_file_missing_diagnostic(
            f"system/{filename}",
            case_dir_for(novomodelo_output_dir) / "system" / filename,
            effect,
        ),
        logger=_LOG,
    )


def _missing_columns(required: Iterable[str], present: Iterable[str]) -> str:
    """The reason a frame without some *required* column cannot be used."""
    missing = sorted(set(required) - set(present))
    if len(missing) == 1:
        return f"no {missing[0]} column"
    return f"no {', '.join(missing[:-1])} or {missing[-1]} columns"


def _read_entity_list(
    path: Path, label: str, effect: str, *, key: str, entity: tuple[str, str]
) -> list[dict]:
    """The entries under *key* of the JSON object at *path*, shown as *label*.

    A missing *key* is an empty list. A file that does not parse, holds no
    list under *key*, or has an entry without an integer ``id`` yields ``[]``
    with a ``report-file-unreadable`` warning naming *effect*; *entity* is the
    singular and plural noun of one entry, for the warning's reason.
    """
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        reason: Exception | str = exc
    else:
        singular, plural = entity
        entries = data.get(key, []) if isinstance(data, dict) else None
        if not isinstance(entries, list):
            reason = f"no list of {plural}"
        elif not all(isinstance(e, dict) and type(e.get("id")) is int for e in entries):
            reason = f"a {singular} without an id"
        else:
            return entries
    emit(report_file_unreadable_diagnostic(label, path, effect, reason), logger=_LOG)
    return []


def _read_system_list(
    novomodelo_output_dir: Path,
    filename: str,
    effect: str,
    *,
    entity: tuple[str, str],
    absence_is_finding: bool,
) -> tuple[Path | None, list[dict]]:
    """The entity list of ``system/<filename>``, under the key named for the
    file, and the path it was read from.

    Resolved by :func:`_find_system_json`, so every reader of the file reads
    the same one, and read by :func:`_read_entity_list`. An absent file
    yields ``[]``, with a ``report-file-missing`` note when
    *absence_is_finding*.
    """
    path = _find_system_json(novomodelo_output_dir, filename)
    if path is None:
        if absence_is_finding:
            _emit_system_json_missing(novomodelo_output_dir, filename, effect)
        else:
            _LOG.debug("no system/%s near %s", filename, novomodelo_output_dir)
        return None, []
    return path, _read_entity_list(
        path, f"system/{filename}", effect, key=path.stem, entity=entity
    )


#: What a report loses when ``lines.json`` cannot be read, the same from every
#: reader so the warning is reported once.
_LINES_UNREADABLE_EFFECT = (
    "the report treats the case as having no lines, so it shows no interchange "
    "between buses and no line on the Network tab."
)


def read_novomodelo_lines(novomodelo_output_dir: Path) -> list[dict]:
    """``system/lines.json``'s lines, by :func:`_read_system_list`'s contract.

    An absent file is a case without lines, so it is no finding.
    """
    return _read_system_list(
        novomodelo_output_dir,
        "lines.json",
        _LINES_UNREADABLE_EFFECT,
        entity=("line", "lines"),
        absence_is_finding=False,
    )[1]


def _read_hydros_json(
    novomodelo_output_dir: Path,
) -> tuple[Path | None, list[dict], int]:
    """``system/hydros.json``'s path, plants and coupling auxiliary count, by
    :func:`_read_system_list`'s contract; the conversion always writes the
    file, so its absence is noted.

    The coupling auxiliary plants (:func:`is_coupling_auxiliary`), which no deck
    holds, are left out of the plants and only counted.
    """
    path, hydros = _read_system_list(
        novomodelo_output_dir,
        "hydros.json",
        _HYDROS_EFFECT,
        entity=("hydro plant", "hydro plants"),
        absence_is_finding=True,
    )
    plants = [h for h in hydros if not is_coupling_auxiliary(h["id"])]
    return path, plants, len(hydros) - len(plants)


def read_novomodelo_hydros(novomodelo_output_dir: Path) -> list[dict]:
    """``system/hydros.json``'s hydro plants: the one way any report reads the
    file, so a missing or unreadable file is one finding with one effect."""
    return _read_hydros_json(novomodelo_output_dir)[1]


def read_novomodelo_case_names(novomodelo_output_dir: Path) -> EntityNames | None:
    """The names ``system/`` gives the case's hydro plants, thermal plants and
    buses, by id.

    ``None`` when ``hydros.json`` holds no plant, a run output without its
    case: ``thermals.json`` and ``buses.json`` are then left unread, so their
    absence is not noted.
    """
    hydros = read_novomodelo_hydros(novomodelo_output_dir)
    if not hydros:
        return None
    return EntityNames(
        hydros={hydro["id"]: str(hydro.get("name", "")) for hydro in hydros},
        thermals={
            thermal["id"]: str(thermal.get("name", ""))
            for thermal in read_novomodelo_thermals(novomodelo_output_dir)
        },
        buses={
            bus["id"]: str(bus.get("name", ""))
            for bus in read_novomodelo_buses(novomodelo_output_dir)
        },
    )


def read_novomodelo_coupling_auxiliary_count(novomodelo_output_dir: Path) -> int:
    """How many coupling auxiliary plants ``system/hydros.json`` holds beside
    the plants :func:`read_novomodelo_hydros` returns."""
    return _read_hydros_json(novomodelo_output_dir)[2]


def read_novomodelo_thermals(novomodelo_output_dir: Path) -> list[dict]:
    """``system/thermals.json``'s thermal plants, by :func:`_read_system_list`'s
    contract; an absent file is a case without thermal plants."""
    return _read_system_list(
        novomodelo_output_dir,
        "thermals.json",
        _THERMALS_EFFECT,
        entity=("thermal plant", "thermal plants"),
        absence_is_finding=False,
    )[1]


def read_novomodelo_non_controllable_sources(
    novomodelo_output_dir: Path,
) -> list[dict]:
    """``system/non_controllable_sources.json``'s sources, by
    :func:`_read_system_list`'s contract; an absent file is a case without
    them."""
    return _read_system_list(
        novomodelo_output_dir,
        "non_controllable_sources.json",
        _NON_CONTROLLABLE_SOURCES_EFFECT,
        entity=("non-controllable source", "non-controllable sources"),
        absence_is_finding=False,
    )[1]


_PUMPING_STATIONS_EFFECT = "the report shows no pumped flow at the plants."


def read_novomodelo_pumping_stations(novomodelo_output_dir: Path) -> list[dict]:
    """``system/pumping_stations.json``'s stations, by :func:`_read_system_list`'s
    contract; an absent file is a case without pumping.

    A station without an integer ``source_hydro_id`` or ``destination_hydro_id``
    makes the file unreadable: ``[]``, with a ``report-file-unreadable`` warning.
    """
    path, stations = _read_system_list(
        novomodelo_output_dir,
        "pumping_stations.json",
        _PUMPING_STATIONS_EFFECT,
        entity=("pumping station", "pumping stations"),
        absence_is_finding=False,
    )
    if path is not None and any(
        type(station.get(key)) is not int
        for station in stations
        for key in ("source_hydro_id", "destination_hydro_id")
    ):
        emit(
            report_file_unreadable_diagnostic(
                "system/pumping_stations.json",
                path,
                _PUMPING_STATIONS_EFFECT,
                "a pumping station without a source or destination plant",
            ),
            logger=_LOG,
        )
        return []
    return stations


#: What a report loses when ``penalties.json`` cannot give the default line
#: exchange cost, the same from every reader so the finding is one.
_EXCHANGE_COST_EFFECT = (
    "the report cannot tell which loops of lines tie on exchange cost, so it "
    "judges the flow of every line."
)


def read_novomodelo_default_exchange_cost(novomodelo_output_dir: Path) -> float | None:
    """``penalties.json``'s ``line.exchange_cost`` (R$/MWh): the exchange cost
    of every line without its own.

    ``None``, with a ``report-file-missing`` note when the file is absent or a
    ``report-file-unreadable`` warning when it does not parse or holds no
    such cost.
    """
    path = case_dir_for(novomodelo_output_dir) / "penalties.json"
    if not path.is_file():
        emit(
            report_file_missing_diagnostic(
                "penalties.json", path, _EXCHANGE_COST_EFFECT
            ),
            logger=_LOG,
        )
        return None
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        reason: Exception | str = exc
    else:
        line = data.get("line") if isinstance(data, dict) else None
        cost = line.get("exchange_cost") if isinstance(line, dict) else None
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            return float(cost)
        reason = "no line exchange cost"
    emit(
        report_file_unreadable_diagnostic(
            "penalties.json", path, _EXCHANGE_COST_EFFECT, reason
        ),
        logger=_LOG,
    )
    return None


def read_novomodelo_buses(novomodelo_output_dir: Path) -> list[dict]:
    """``system/buses.json``'s buses, by :func:`_read_system_list`'s contract;
    the conversion always writes the file, so its absence is noted."""
    return _read_system_list(
        novomodelo_output_dir,
        "buses.json",
        _BUSES_EFFECT,
        entity=("bus", "buses"),
        absence_is_finding=True,
    )[1]


def _strict_entity_list(path: Path, label: str, where: str, key: str) -> list[dict]:
    """The entries under *key* of the JSON object at *path*, each an object with an
    integer ``id`` and a non-empty string ``name``, in file order.

    *label* names the file in a parse failure and *where* in the other failures.

    Raises:
        FieldParseError: the file does not parse, holds no list under *key*, or has
            an entry without an integer ``id`` or a non-empty ``name``; ``field``
            is *key*, ``id`` or ``name``.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FieldParseError(
            f"{label} could not be parsed: {exception_reason(exc)}.",
            path=str(path),
            field=key,
        ) from exc
    entries = data.get(key) if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise FieldParseError(
            f"{where} holds no list of {key}.", path=str(path), field=key
        )
    for position, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or type(entry.get("id")) is not int:
            raise FieldParseError(
                f"Entry {position} of {where} has no integer id.",
                path=str(path),
                field="id",
            )
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise FieldParseError(
                f"Entry {position} of {where} has no name.",
                path=str(path),
                field="name",
            )
    return entries


def read_novomodelo_required_entities(
    novomodelo_output_dir: Path, filename: str
) -> list[dict]:
    """``system/<filename>``'s entries, each an object with an integer ``id`` and
    a non-empty string ``name``, in file order.

    Resolved by :func:`_find_system_json` and read under the key named for the
    file. Unlike the lenient ``read_novomodelo_<file>`` readers it never degrades
    to ``[]`` and emits no diagnostic; an empty list under the key is ``[]``.

    Raises:
        SourceFileError: the file is in none of the searched locations.
        FieldParseError: the file does not parse, holds no list under its key, or
            has an entry without an integer ``id`` or a non-empty ``name``;
            ``field`` is the key, ``id`` or ``name``.
    """
    path = _find_system_json(novomodelo_output_dir, filename)
    if path is None:
        raise SourceFileError(
            f"system/{filename} was not found for the Novomodelo output "
            f"{novomodelo_output_dir}.",
            path=str(case_dir_for(novomodelo_output_dir) / "system" / filename),
        )
    return _strict_entity_list(
        path,
        f"system/{filename}",
        f"system/{filename} in the Novomodelo output {novomodelo_output_dir}",
        path.stem,
    )


def read_novomodelo_required_generic_constraints(
    novomodelo_case_dir: Path,
) -> list[dict]:
    """``constraints/generic_constraints.json``'s constraints, each an object with
    an integer ``id`` and a non-empty string ``name``, in file order.

    Unlike the lenient :func:`read_novomodelo_generic_constraints` it never
    degrades to ``[]`` and emits no diagnostic; an empty list under the key is
    ``[]``.

    Raises:
        SourceFileError: the file is absent.
        FieldParseError: the file does not parse, holds no list under
            ``constraints``, or has an entry without an integer ``id`` or a
            non-empty ``name``; ``field`` is ``constraints``, ``id`` or ``name``.
    """
    path = novomodelo_case_dir / "constraints" / "generic_constraints.json"
    if not path.exists():
        raise SourceFileError(
            "constraints/generic_constraints.json was not found for the "
            f"Novomodelo case {novomodelo_case_dir}.",
            path=str(path),
        )
    return _strict_entity_list(
        path,
        "constraints/generic_constraints.json",
        "constraints/generic_constraints.json in the Novomodelo case "
        f"{novomodelo_case_dir}",
        "constraints",
    )


def read_novomodelo_thermal_metadata(novomodelo_output_dir: Path) -> dict[int, dict]:
    """``{thermal id: {"name": str}}`` from :func:`read_novomodelo_thermals`."""
    return {
        t["id"]: {"name": t["name"]}
        for t in read_novomodelo_thermals(novomodelo_output_dir)
    }


def read_novomodelo_bus_metadata(novomodelo_output_dir: Path) -> dict[int, dict]:
    """``{bus id: {"name": str, "has_load": bool}}`` from
    :func:`read_novomodelo_buses`, with ``has_load`` from
    :func:`read_novomodelo_load_bus_ids`."""
    buses = read_novomodelo_buses(novomodelo_output_dir)
    if not buses:
        return {}
    load_bus_ids = read_novomodelo_load_bus_ids(novomodelo_output_dir)
    return {
        b["id"]: {
            "name": b["name"],
            "has_load": b["id"] in load_bus_ids,
        }
        for b in buses
    }


#: Columns of :func:`read_novomodelo_fpha_fit_config`.
_FPHA_FIT_CONFIG_SCHEMA: dict[str, type[pl.DataType]] = {
    "hydro_id": pl.Int64,
    "stage_id": pl.Int64,
    "volume_min_hm3": pl.Float64,
    "volume_max_hm3": pl.Float64,
    "spillage_fit_max_m3s": pl.Float64,
    "turbined_fit_max_m3s": pl.Float64,
}


def _model_entries(
    model: dict, last_stage: int, season_stages: dict[int, list[int]]
) -> Iterator[tuple[dict, Iterable[int]]]:
    """Each stage range or season of a production model, with its stages."""
    for entry in model.get("stage_ranges", []):
        end = entry.get("end_stage_id")
        yield (
            entry,
            range(
                int(entry["start_stage_id"]),
                (last_stage if end is None else int(end)) + 1,
            ),
        )
    for entry in model.get("seasons", []):
        yield entry, season_stages.get(int(entry["season_id"]), [])


def read_novomodelo_fpha_fit_config(novomodelo_output_dir: Path) -> pl.DataFrame:
    """The computed-FPHA fit inputs per (hydro, stage), from
    ``system/hydro_production_models.json``.

    One row per stage of every ``fpha`` stage range or season: the
    ``fitting_window`` bounds, ``spillage_fit_max_m3s`` and
    ``turbined_fit_max_m3s``, null where the config leaves novomodelo's default. An
    open-ended range runs to the last stage of ``stages.json``, and a season
    covers the stages ``stages.json`` assigns it. Empty when either file is
    absent.
    """
    empty = pl.DataFrame(schema=_FPHA_FIT_CONFIG_SCHEMA)
    path = _find_system_json(novomodelo_output_dir, "hydro_production_models.json")
    block_hours = _load_block_hours(novomodelo_output_dir)
    if path is None or block_hours is None:
        return empty
    try:
        with path.open(encoding="utf-8") as f:
            models = json.load(f).get("production_models", [])
    except (OSError, json.JSONDecodeError) as exc:
        raise NovomodeloReadError(f"Failed to read {path}") from exc
    last_stage = as_int(block_hours["stage_id"].max())
    seasons = read_novomodelo_stage_seasons(novomodelo_output_dir)
    season_stages = seasons.stages_by_season() if seasons is not None else {}
    rows: list[dict[str, object]] = []
    for model in models:
        for entry, stage_ids in _model_entries(model, last_stage, season_stages):
            if entry.get("model") != "fpha":
                continue
            config = entry.get("fpha_config") or {}
            window = config.get("fitting_window") or {}
            rows.extend(
                {
                    "hydro_id": int(model["hydro_id"]),
                    "stage_id": stage_id,
                    "volume_min_hm3": window.get("volume_min_hm3"),
                    "volume_max_hm3": window.get("volume_max_hm3"),
                    "spillage_fit_max_m3s": config.get("spillage_fit_max_m3s"),
                    "turbined_fit_max_m3s": config.get("turbined_fit_max_m3s"),
                }
                for stage_id in stage_ids
            )
    if not rows:
        return empty
    return pl.DataFrame(rows, schema=_FPHA_FIT_CONFIG_SCHEMA)


def read_novomodelo_fpha_planes(novomodelo_output_dir: Path) -> pl.DataFrame | None:
    """Read Novomodelo's fitted production hyperplanes (``hydro_models``).

    Novomodelo fits, per hydro and per stage, the FPHA hyperplanes it consumes —
    ``GH <= kappa * gamma_0 + gamma_v * volume + gamma_q * turbined + gamma_s *
    spilled`` (``kappa`` scales the intercept only) — and exports them to
    ``hydro_models/fpha_hyperplanes.parquet`` after training. The ``gamma_v``
    coefficient multiplies *absolute* volume, the stage's average storage.

    Returns ``None`` when the parquet is absent (the case used constant
    productivity); that ``None`` gates the production-model comparison off. A
    present-but-unreadable parquet raises :class:`NovomodeloReadError`.
    """
    path = novomodelo_output_dir / "hydro_models" / "fpha_hyperplanes.parquet"
    if not path.exists():
        return None
    try:
        df = pl.read_parquet(path)
    except Exception as err:
        msg = f"Failed to read {path}"
        raise NovomodeloReadError(msg) from err
    return None if df.is_empty() else df
