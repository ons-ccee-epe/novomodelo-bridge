"""Result-comparison dataclasses and summary statistics shared across comparators."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import polars as pl

from novomodelo_bridge.comparators.code_alignment import (
    COMPARED,
    REFERENCE,
    CodedEntity,
    LineAlignment,
    Side,
    line_entity_ids,
)
from novomodelo_bridge.core.agreement import DEFAULT_TOLERANCE, Band, band, gap
from novomodelo_bridge.novomodelo.hydro_derived import MIN_TURBINED_M3S


@dataclass
class PercentileData:
    """Novomodelo simulation percentile statistics for the report.

    Each DataFrame has columns: entity_id, stage_id, and for each
    variable: ``{var}_p10``, ``{var}_p50``, ``{var}_p90``.
    """

    hydro: pl.DataFrame = field(default_factory=pl.DataFrame)
    thermal: pl.DataFrame = field(default_factory=pl.DataFrame)
    bus: pl.DataFrame = field(default_factory=pl.DataFrame)
    bus_aggregates: pl.DataFrame = field(default_factory=pl.DataFrame)
    nw_market: pl.DataFrame = field(default_factory=pl.DataFrame)
    nw_net_load: pl.DataFrame = field(default_factory=pl.DataFrame)
    nw_sin: pl.DataFrame = field(default_factory=pl.DataFrame)
    novomodelo_hydro_means: pl.DataFrame = field(default_factory=pl.DataFrame)
    novomodelo_thermal_means: pl.DataFrame = field(default_factory=pl.DataFrame)
    novomodelo_bus_meta: dict[int, dict] = field(default_factory=dict)
    novomodelo_hydro_meta: dict[int, dict] = field(default_factory=dict)
    nw_bus_names: dict[int, str] = field(default_factory=dict)
    nw_hydro_names: dict[int, str] = field(default_factory=dict)
    nw_convergence: pl.DataFrame = field(default_factory=pl.DataFrame)
    novomodelo_convergence: pl.DataFrame = field(default_factory=pl.DataFrame)
    nw_costs: dict[str, float] = field(default_factory=dict)
    novomodelo_costs: dict[str, float] = field(default_factory=dict)
    # GNL delivered in the study, R$ present value, under ``reference`` and
    # ``novomodelo``: outside both cost totals, which book GNL when committed.
    gnl_delivered: dict[str, float] = field(default_factory=dict)
    # Per-stage immediate/future cost on the Novomodelo side — mean across
    # scenarios, in R$.  Joined with MEDIAS-SIN's COPER/CUSTO_FUTURO
    # (after the 10⁶ R$ unit conversion) by the overview-tab chart.
    novomodelo_stage_costs: pl.DataFrame = field(default_factory=pl.DataFrame)
    nw_offset: int = 0
    nw_max_stage: int | None = None

    # --- line interchange --- Novomodelo per-(line_id, stage_id) p10/p50/p90 of
    # net_flow_mw across scenarios; bound table from constraints/line_bounds.parquet;
    # metadata list straight from system/lines.json["lines"]. The source model side:
    # mean interchange per (line_id, stage_0based) read from int*.out NWLISTOP files and
    # paired as ``code_alignment.LineAlignment`` says.
    line: pl.DataFrame = field(default_factory=pl.DataFrame)
    line_bounds: pl.DataFrame = field(default_factory=pl.DataFrame)
    line_meta: list[dict] = field(default_factory=list)
    nw_line_means: pl.DataFrame = field(default_factory=pl.DataFrame)

    # --- Plant bounds --- One row per (entity_id, stage_id) of
    # ``read_novomodelo_plant_bounds``; a null cell is a side the stage leaves
    # unbounded.
    novomodelo_hydro_bounds: pl.DataFrame = field(default_factory=pl.DataFrame)
    novomodelo_thermal_bounds: pl.DataFrame = field(default_factory=pl.DataFrame)

    # --- the source model hydro slacks (VIOL_POS/NEG_VRETIRUH and VIOL_POS/NEG_EVAP)
    # --- Per-(entity_id, stage_id) flow-domain values for the four the source model
    # hydro slack columns (water-withdrawal pos/neg and evaporation pos/neg), aligned to
    # Novomodelo IDs and stage 0-base.  Used by the plant-detail tab to overlay the source
    # model on Novomodelo-only withdrawal slack panels and by the Hydro Operation tab to
    # drive per-bus and SIN-total slack aggregates. Built by
    # :func:`_compute_nw_hydro_slacks`.
    nw_hydro_slacks: pl.DataFrame = field(default_factory=pl.DataFrame)

    # --- system spillage in MWmes ---
    # Per-stage stage-mean MW of system spillage ``spillage_m3s × ρ_eq``,
    # split into total / reservoir / run-of-river via the
    # ``max_storage_hm3 > 0`` discriminator.
    novomodelo_spillage_energy: pl.DataFrame = field(default_factory=pl.DataFrame)

    # --- Performance / wall-clock timings --- The source model per-iteration
    # ``backward_seconds`` / ``forward_seconds`` / ``total_seconds`` from
    # ``newave.tim``. The source model stage labels (e.g. ``"Tempo Total"``, ``"Calculo
    # da Politica"``) → seconds. Novomodelo total training duration in seconds from
    # ``output/training/metadata.json``.
    nw_tim_iterations: pl.DataFrame = field(default_factory=pl.DataFrame)
    nw_tim_stages: dict[str, float] = field(default_factory=dict)
    novomodelo_training_seconds: float = 0.0
    novomodelo_iteration_timing: pl.DataFrame = field(default_factory=pl.DataFrame)

    # --- Generic constraints (RE, AGRINT, VminOP) — LHS comparison --- Constraint
    # definitions (sense-free) and per-(stage, block) bound table (nullable
    # ``bound_lower``/``bound_upper`` endpoints) read straight from the converted
    # Novomodelo case. ``lhs_newave`` evaluates each constraint's LHS against the source
    # model outputs (MEDIAS-USIH GHIDUH + int*.out interchanges) at stage_0based
    # granularity; ``lhs_novomodelo`` does the same against Novomodelo simulation parquets,
    # collapsed to mean across scenarios and blocks.
    gc_constraints: list[dict] = field(default_factory=list)
    gc_bounds: pl.DataFrame = field(default_factory=pl.DataFrame)
    gc_lhs_newave: pl.DataFrame = field(default_factory=pl.DataFrame)
    gc_lhs_novomodelo: pl.DataFrame = field(default_factory=pl.DataFrame)

    # --- Productivity detail (Productivity tab) --- One row per aligned hydro carrying
    # the source model's head-dependent productivities (altura min/65/max, equivalent,
    # accumulated_earm) plus the HIDR cadastro building blocks (specific productivity,
    # tailwater = canal_fuga_medio, losses, vmin, vmax), alongside Novomodelo's point /
    # equivalent / accumulated productivities and building blocks.  Built by
    # :func:`novomodelo_bridge.comparators.analyze.build_productivity_detail`.
    productivity_detail: pl.DataFrame = field(default_factory=pl.DataFrame)

    # --- Production-function (FPHA) comparison (Productivity tab) --- The
    # per-(plant, stage) fidelity metrics plus the dense (V, Q) surfaces and
    # spillage slices both solvers' fitted hyperplanes evaluate to. ``None`` when
    # either side used constant productivity. Built by
    # :func:`novomodelo_bridge.comparators.analyze.build_fpha_comparison`.
    fpha_metrics: pl.DataFrame | None = None
    fpha_surface: pl.DataFrame | None = None
    fpha_spill: pl.DataFrame | None = None

    # --- Operating-point comparison (Productivity tab) --- The
    # realized-productivity split, each model's fit inputs and mean-point heads,
    # the GH-vs-Q slices, the per-stage tie share, and the hydro rows averaged
    # over the points that are not ties. Filled by
    # :func:`novomodelo_bridge.comparators.operating_points.operating_point_fields`.
    fpha_split: pl.DataFrame = field(default_factory=pl.DataFrame)
    fpha_fit_inputs: pl.DataFrame = field(default_factory=pl.DataFrame)
    fpha_slices: pl.DataFrame = field(default_factory=pl.DataFrame)
    tie_share: pl.DataFrame = field(default_factory=pl.DataFrame)
    hydro_masked: pl.DataFrame = field(default_factory=pl.DataFrame)


@dataclass(frozen=True)
class ResultComparison:
    """Single variable comparison result for results comparison."""

    entity_type: str  # "hydro", "thermal", "bus", "convergence", "productivity"
    entity_name: str
    newave_code: int
    novomodelo_id: int
    stage: int  # 0-indexed (Novomodelo convention)
    variable: str
    newave_value: float
    novomodelo_value: float
    abs_diff: float
    rel_diff: float | None  # None when newave_value == 0


@dataclass(frozen=True)
class SideValue:
    """A value only one side has: of an entity the other side lacks, or, for a
    paired entity, at a stage and variable the other side has no value for.

    ``entity_id`` is the entity's code, ``side`` is the side that has it, and
    ``bus`` is the code of its bus on that side, ``None`` where none applies.
    """

    entity_type: str
    entity_id: int
    entity_name: str
    stage: int  # 0-indexed (Novomodelo convention)
    variable: str
    side: Side
    value: float
    bus: int | None = None


def side_values(
    entity_type: str,
    entities: Sequence[CodedEntity],
    values: Mapping[tuple[int, int, str], float],
    side: Side,
) -> list[SideValue]:
    """The values *side* gives the entities only it has, from its
    ``{(code, stage, variable): value}``."""
    by_code = {entity.code: entity for entity in entities}
    return [
        SideValue(
            entity_type=entity_type,
            entity_id=code,
            entity_name=by_code[code].name or str(code),
            stage=stage,
            variable=variable,
            side=side,
            value=value,
            bus=by_code[code].bus,
        )
        for (code, stage, variable), value in sorted(values.items())
        if code in by_code
    ]


def line_side_values(
    lines: LineAlignment,
    reference: Mapping[tuple[int, int], float],
    compared: Mapping[tuple[int, int], float],
) -> list[SideValue]:
    """The net flow of the lines only one side has, from that side's
    ``{(line code, stage): flow}``, under the ids of
    :func:`~novomodelo_bridge.comparators.code_alignment.line_entity_ids`."""
    entity_ids = line_entity_ids(lines)
    flows_by_side = {REFERENCE: reference, COMPARED: compared}
    return [
        SideValue(
            entity_type="line",
            entity_id=entity_ids[line],
            entity_name=line.name,
            stage=stage,
            variable="net_flow_mw",
            side=side,
            value=value,
        )
        for line, side in lines.one_sided
        for (code, stage), value in sorted(flows_by_side[side].items())
        if code == line.code
    ]


def unmatched_values(
    entity_type: str,
    labels: Mapping[int, str],
    reference: Mapping[tuple[int, int, str], float],
    compared: Mapping[tuple[int, int, str], float],
) -> list[SideValue]:
    """The values of the paired entities (*labels*) that one side has and the
    other lacks: they join that side's aggregates and no comparison."""
    return [
        SideValue(
            entity_type=entity_type,
            entity_id=code,
            entity_name=labels[code],
            stage=stage,
            variable=variable,
            side=side,
            value=value,
        )
        for side, values, others in (
            (REFERENCE, reference, compared),
            (COMPARED, compared, reference),
        )
        for (code, stage, variable), value in sorted(values.items())
        if code in labels and (code, stage, variable) not in others
    ]


def realized_productivity(
    values: Mapping[tuple[int, int, str], float],
) -> dict[tuple[int, int, str], float]:
    """Generation over turbined flow, in MW per m³/s, per plant and stage that
    turbines more than ``MIN_TURBINED_M3S`` (below it the ratio is 0/0 noise)."""
    return {
        (code, stage, "productivity_mw_per_m3s"): generation / turbined
        for (code, stage, variable), turbined in values.items()
        if variable == "turbined_m3s"
        and turbined > MIN_TURBINED_M3S
        and (generation := values.get((code, stage, "generation_mw"))) is not None
    }


@dataclass
class ResultVariableStats:
    """Per-variable comparison statistics."""

    count: int = 0
    gap: float | None = None  # see novomodelo_bridge.core.agreement.gap
    band: Band = Band.FAR
    mean_abs_diff: float = 0.0
    max_abs_diff: float = 0.0
    mean_rel_diff: float = 0.0
    max_rel_diff: float = 0.0
    within_tol_rate: float = 0.0  # fraction in [0, 1] within --tolerance
    mean_smape: float = 0.0  # symmetric MAPE in [0, 2]
    max_smape: float = 0.0
    correlation: float | None = None  # None when undefined (constant series)


@dataclass
class ResultsSummary:
    """Aggregate results comparison statistics."""

    total: int = 0
    by_entity_type: dict[str, int] = field(default_factory=dict)
    #: Keyed by ``(entity_type, variable)``.
    by_variable: dict[tuple[str, str], ResultVariableStats] = field(
        default_factory=dict
    )


def result_diff(nw_value: float, novomodelo_value: float) -> tuple[float, float | None]:
    """The absolute and relative difference of one :class:`ResultComparison`
    pair; the relative one is ``None`` when the reference is zero."""
    abs_diff = abs(nw_value - novomodelo_value)
    rel_diff = abs_diff / abs(nw_value) if abs(nw_value) > 1e-10 else None
    return abs_diff, rel_diff


def smape(nw_value: float, novomodelo_value: float) -> float:
    """Symmetric mean absolute percentage error for one pair, in [0, 2].

    Robust to a near-zero reference (unlike ``|d| / |nw|``): returns 0 when
    both values are effectively zero (perfect agreement).
    """
    denom = (abs(nw_value) + abs(novomodelo_value)) / 2.0
    if denom <= 1e-12:
        return 0.0
    return abs(nw_value - novomodelo_value) / denom


def _within_tolerance(
    nw_value: float, novomodelo_value: float, tolerance: float
) -> bool:
    """True if Novomodelo is within ``tolerance`` (relative) of the source model reference.

    When the reference is ~0, counts as a match only if Novomodelo is also ~0 (both
    effectively zero); otherwise uses ``|nw - novomodelo| <= tolerance * |nw|``.
    The 1e-9 / 1e-6 floors are absolute and tuned for physical magnitudes
    (MW, m³/s, hm³); adjust if comparing very small-scale quantities.
    """
    denom = abs(nw_value)
    if denom <= 1e-9:
        return abs(novomodelo_value) <= 1e-6
    return abs(nw_value - novomodelo_value) <= tolerance * denom


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation coefficient; ``None`` when undefined.

    Returns ``None`` for fewer than two points or a constant (zero-variance)
    series, so callers can distinguish "uncomputable" from a genuine 0.0.
    """
    n = len(xs)
    if n < 2:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    denom = math.sqrt(var_x * var_y)
    if denom < 1e-15:
        return None
    return cov / denom


def build_results_summary(
    results: list[ResultComparison], tolerance: float = DEFAULT_TOLERANCE
) -> ResultsSummary:
    """Compute aggregate statistics per ``(entity_type, variable)``.

    ``tolerance`` is the relative tolerance of the within-tolerance match
    rate and the close band of the gap.
    """
    summary = ResultsSummary(total=len(results))

    # Group by entity type.
    for r in results:
        summary.by_entity_type[r.entity_type] = (
            summary.by_entity_type.get(r.entity_type, 0) + 1
        )

    var_groups: dict[tuple[str, str], list[ResultComparison]] = {}
    for r in results:
        var_groups.setdefault((r.entity_type, r.variable), []).append(r)

    for key, group in var_groups.items():
        stats = ResultVariableStats(count=len(group))
        stats.gap = gap((r.newave_value, r.novomodelo_value) for r in group)
        stats.band = band(stats.gap, tolerance)

        abs_diffs = [r.abs_diff for r in group]
        rel_diffs = [r.rel_diff for r in group if r.rel_diff is not None]

        stats.mean_abs_diff = sum(abs_diffs) / len(abs_diffs) if abs_diffs else 0.0
        stats.max_abs_diff = max(abs_diffs) if abs_diffs else 0.0
        stats.mean_rel_diff = sum(rel_diffs) / len(rel_diffs) if rel_diffs else 0.0
        stats.max_rel_diff = max(rel_diffs) if rel_diffs else 0.0

        # Bounded symmetric error (robust to near-zero references) and the
        # within-tolerance match rate.
        smapes = [smape(r.newave_value, r.novomodelo_value) for r in group]
        stats.mean_smape = sum(smapes) / len(smapes) if smapes else 0.0
        stats.max_smape = max(smapes) if smapes else 0.0
        n_within = sum(
            1
            for r in group
            if _within_tolerance(r.newave_value, r.novomodelo_value, tolerance)
        )
        stats.within_tol_rate = n_within / len(group) if group else 0.0

        # Pearson correlation (None when undefined, e.g. a constant series).
        nw_vals = [r.newave_value for r in group]
        cb_vals = [r.novomodelo_value for r in group]
        if len(nw_vals) > 1:
            stats.correlation = _pearson(nw_vals, cb_vals)

        summary.by_variable[key] = stats

    return summary
