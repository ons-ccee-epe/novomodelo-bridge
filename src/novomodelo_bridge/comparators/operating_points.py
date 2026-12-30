"""Both models compared at the per-block operating points each one reached.

The source model's planes, Novomodelo's planes and the plant's exact production
function are evaluated at both models' operating points, so the gap between
the two realized productivities splits into a part due to the fitted surfaces
and a part due to where each model operates
(:func:`~novomodelo_bridge.comparators.fpha.productivity_split`). Each track reads
its source model's points and production model into the shapes this module
takes (:mod:`novomodelo_bridge.comparators.decomp.operating_points`,
:mod:`novomodelo_bridge.comparators.newave.operating_points`).

A point frame holds one row per plant and :data:`POINT_KEYS`: ``code`` (the
source plant code), ``novomodelo_id``, ``weight`` (probability × hours), ``v_hm3``
(the storage the production function reads), ``q_m3s``, ``s_m3s``,
``outflow_m3s``, ``gh_mw`` and ``worthless``. Storage, flows and generation
are each model's own; the source model's FPHA storage is its stage mean, and
Novomodelo's is the mean of its initial and final storage.

Novomodelo's planes read the effective spill ``case_s_eff_m3s``
(:func:`with_case_lateral`): the plant's own spill scaled by its declared own
outflow factor, plus each declared influencer's turbined and spilled flow and
incremental inflow at the same point. A case without declarations reads the
own spill.

The exact production function is ``min(ρ_esp · Q · h_net, G_max)``
(:func:`head`). The forebay comes from the cota polynomial at the point's
storage. The tailrace is read at ``outflow_factor · (Q + S) + Q_lat + Q_gauge``,
with spill left out where it does not reach the tailrace, and
interpolated between families at the downstream plant's forebay at the same
operating point.

A point is a tie when the plant's energy or stored water is worth nothing in
either model: the source model's submarket CMO, the spot price at every bus
the plant feeds, or Novomodelo's water value in $/MWh rounds to zero at the source
models' two-decimal print resolution. Ties are left out of the split and of
the masked per-plant ranking, and the tie share is reported next to both.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import polars as pl

from novomodelo_bridge.comparators.code_alignment import COMPARED, REFERENCE
from novomodelo_bridge.comparators.fpha import (
    FPHA_METRICS_SCHEMA,
    FPHA_SPILL_SCHEMA,
    FPHA_SPLIT_SCHEMA,
    FPHA_SURFACE_SCHEMA,
    dense_grid,
    novomodelo_plane_arrays,
    one_sided_productivity_split,
    productivity_split,
)
from novomodelo_bridge.core.productivity import (
    apply_hydraulic_loss,
    evaluate_cota,
    hydraulic_generation_mw,
)
from novomodelo_bridge.core.tailrace import TailraceFamily, tailrace_level_m
from novomodelo_bridge.core.units import HM3_TO_MWH_PER_RHO
from novomodelo_bridge.novomodelo import readers as novomodelo_readers

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence
    from pathlib import Path
    from typing import Any

_LOG = logging.getLogger(__name__)

#: The source models print prices with two decimals.
ZERO_PRICE: float = 0.005

POINT_KEYS: tuple[str, ...] = ("stage", "scenario", "block")

_TURBINED_EPS: float = 1.0e-6

_SLICE_POINTS = 25

#: ``(split, fit_inputs, slices)``.
ProductivityFrames = tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]

#: The values of a mean operating point, weighted over every point.
_POINT_MEANS = ("v_hm3", "q_m3s", "s_m3s", "case_s_eff_m3s", "gh_mw")

#: Per-(plant, stage) fit inputs, and each model's mean operating point
#: (weighted over every point) with the head components there.
#: Novomodelo fits turbined flow up to the config's ``turbined_fit_max_m3s``, else
#: the plant's static limit (``novomodelo_q_max_m3s``); ``novomodelo_q_stage_max_m3s`` is
#: the stage's limit.
#: ``*_lateral_m3s`` is the flow reaching the tailrace besides the plant's own,
#: ``*_downstream_level_m`` the downstream forebay.
#: ``exact_check_max_mw`` is the largest gap between the exact production
#: function and the source model's own printed exact production at its printed
#: points; null when the run did not print it.
#: A plant only one model has leaves the other model's columns null.
FPHA_FIT_INPUTS_SCHEMA: dict[str, type[pl.DataType]] = {
    "novomodelo_id": pl.Int64,
    "plant_name": pl.Utf8,
    "stage": pl.Int64,
    "source_v_min_hm3": pl.Float64,
    "source_v_max_hm3": pl.Float64,
    "novomodelo_v_min_hm3": pl.Float64,
    "novomodelo_v_max_hm3": pl.Float64,
    "source_q_max_m3s": pl.Float64,
    "novomodelo_q_max_m3s": pl.Float64,
    "novomodelo_q_stage_max_m3s": pl.Float64,
    "novomodelo_spill_fit_max_m3s": pl.Float64,
    "source_grid": pl.Utf8,
    "n_planes_source": pl.Int64,
    "n_planes_novomodelo": pl.Int64,
    "source_gh_max_mw": pl.Float64,
    "exact_check_max_mw": pl.Float64,
    "source_v_hm3": pl.Float64,
    "novomodelo_v_hm3": pl.Float64,
    "source_q_m3s": pl.Float64,
    "novomodelo_q_m3s": pl.Float64,
    "source_s_m3s": pl.Float64,
    "novomodelo_s_m3s": pl.Float64,
    "source_gh_mw": pl.Float64,
    "novomodelo_gh_mw": pl.Float64,
    "source_lateral_m3s": pl.Float64,
    "novomodelo_lateral_m3s": pl.Float64,
    "source_downstream_level_m": pl.Float64,
    "novomodelo_downstream_level_m": pl.Float64,
    "source_forebay_m": pl.Float64,
    "novomodelo_forebay_m": pl.Float64,
    "source_tailrace_m": pl.Float64,
    "novomodelo_tailrace_m": pl.Float64,
    "source_loss_m": pl.Float64,
    "novomodelo_loss_m": pl.Float64,
    "source_net_head_m": pl.Float64,
    "novomodelo_net_head_m": pl.Float64,
    "source_rho_exact": pl.Float64,
    "novomodelo_rho_exact": pl.Float64,
}

#: GH along a turbined-flow sweep per (plant, stage). ``source_planes``,
#: ``novomodelo_planes`` and ``exact`` are taken at the source model's mean
#: storage, spill and lateral flow (``novomodelo_planes`` at the effective
#: spill); ``novomodelo_planes_own`` at Novomodelo's own mean storage and
#: effective spill. A plant only one model has holds that model's planes
#: curve alone (``source_planes`` or ``novomodelo_planes_own``).
FPHA_SLICE_SCHEMA: dict[str, type[pl.DataType]] = {
    "novomodelo_id": pl.Int64,
    "stage": pl.Int64,
    "curve": pl.Utf8,
    "q_m3s": pl.Float64,
    "gh_mw": pl.Float64,
}

#: Per-stage weight share of each model's points that are ties.
TIE_SHARE_SCHEMA: dict[str, type[pl.DataType]] = {
    "stage": pl.Int64,
    "source_tie_share": pl.Float64,
    "novomodelo_tie_share": pl.Float64,
}

#: :class:`~novomodelo_bridge.comparators.model.ResultComparison` fields, one row
#: per (plant, stage, variable), over the points that are not ties.
MASKED_HYDRO_SCHEMA: dict[str, type[pl.DataType]] = {
    "entity_type": pl.Utf8,
    "entity_name": pl.Utf8,
    "newave_code": pl.Int64,
    "novomodelo_id": pl.Int64,
    "stage": pl.Int64,
    "variable": pl.Utf8,
    "newave_value": pl.Float64,
    "novomodelo_value": pl.Float64,
    "abs_diff": pl.Float64,
    "rel_diff": pl.Float64,
}

#: The source model's planes per (plant, stage), each bounding ``GH <=
#: fator_correcao · (gamma_0 + gamma_v · (V − volume_floor) + gamma_q · Q +
#: gamma_s · S + gamma_lat · Q_lat)``.
PLANE_SCHEMA: dict[str, type[pl.DataType]] = {
    "gamma_0": pl.Float64,
    "gamma_v": pl.Float64,
    "gamma_q": pl.Float64,
    "gamma_s": pl.Float64,
    "gamma_lat": pl.Float64,
    "fator_correcao": pl.Float64,
}

#: One row per plant and influencer. A plant's ``Q_lat`` sums ``factor`` times
#: each influencer's turbined plus spilled flow at the same point and its
#: ``Q_gauge`` sums ``factor`` times each influencer's ``incremental_m3s`` there.
#: The ids are source plant codes in a source model's links and novomodelo ids
#: in a case's.
LINK_SCHEMA: dict[str, type[pl.DataType]] = {
    "plant": pl.Int64,
    "influencer": pl.Int64,
    "factor": pl.Float64,
}

#: The ``modeling.inflow_non_negativity.method`` values under which the LP
#: sees an incremental inflow plus its non-negativity slack.
TRUNCATING_METHODS = frozenset({"truncation", "truncation_with_penalty"})

_MASKED_FLOWS = {
    "generation_mw": "gh_mw",
    "turbined_m3s": "q_m3s",
    "spillage_m3s": "s_m3s",
    "outflow_m3s": "outflow_m3s",
}


@dataclass(frozen=True)
class OperatingPointComparison:
    """The frames the Productivity tab draws; each is empty when its inputs
    are missing."""

    split: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=FPHA_SPLIT_SCHEMA)
    )
    fit_inputs: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=FPHA_FIT_INPUTS_SCHEMA)
    )
    slices: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=FPHA_SLICE_SCHEMA)
    )
    metrics: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=FPHA_METRICS_SCHEMA)
    )
    surface: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=FPHA_SURFACE_SCHEMA)
    )
    spill: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=FPHA_SPILL_SCHEMA)
    )
    tie_share: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=TIE_SHARE_SCHEMA)
    )
    masked_hydro: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=MASKED_HYDRO_SCHEMA)
    )


@dataclass(frozen=True)
class Hydraulics:
    """A plant's tailrace inputs to the exact production function.

    ``volume_floor_hm3`` is the storage the source planes' volume coefficient
    is measured above.
    """

    families: tuple[TailraceFamily, ...]
    spill_in_tailrace: bool
    tipo_perda: int
    volume_floor_hm3: float
    outflow_factor: float = 1.0


@dataclass(frozen=True)
class StagePhysics:
    """A plant's head and generation inputs at one stage."""

    cota: tuple[float, ...]
    rho_esp: float
    losses: float
    max_generation_mw: float


@dataclass(frozen=True)
class Head:
    """The head components and exact generation at one operating point."""

    forebay_m: float
    tailrace_m: float
    net_head_m: float
    generation_mw: float


@dataclass(frozen=True)
class FitWindow:
    """The source model's fit window for a plant and stage."""

    v_min_hm3: float | None
    v_max_hm3: float | None
    q_max_m3s: float | None
    grid: str | None
    gh_max_mw: float | None


@dataclass(frozen=True)
class SourceProductionModel:
    """The source model's production model at the (plant, stage) pairs both
    models fitted.

    ``physics`` names the pairs; ``planes`` (:data:`PLANE_SCHEMA`) and
    ``downstream`` (the plant downstream, ``None`` for none) cover each, and
    ``hydraulics`` each pair's plant. ``cota`` returns any operated plant's
    cota polynomial at a stage, for the downstream plant's forebay. ``links``
    and ``gauge_links`` (:data:`LINK_SCHEMA`) give each plant's lateral and
    gauge flows; a ``gauge_links`` influencer is the plant whose points carry
    the ``incremental_m3s`` the gauge reads.
    """

    planes: Mapping[tuple[int, int], pl.DataFrame]
    windows: Mapping[tuple[int, int], FitWindow]
    hydraulics: Mapping[int, Hydraulics]
    physics: Mapping[tuple[int, int], StagePhysics]
    downstream: Mapping[tuple[int, int], int | None]
    cota: Callable[[int, int], Sequence[float]]
    links: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=LINK_SCHEMA)
    )
    gauge_links: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=LINK_SCHEMA)
    )


@dataclass(frozen=True)
class CaseTailraceFlows:
    """The tailrace flow declarations of the converted case, by novomodelo id.

    ``own_factor`` holds the ``own_outflow_factor`` of each declaring plant;
    ``outflow`` and ``incremental`` (:data:`LINK_SCHEMA`) hold one row per
    ``outflow_influences`` and ``incremental_inflow_influences`` entry.
    """

    own_factor: Mapping[int, float] = field(default_factory=dict)
    outflow: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=LINK_SCHEMA)
    )
    incremental: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=LINK_SCHEMA)
    )


def window_gh_max(
    windows: Mapping[tuple[int, int], FitWindow], code: int, stage: int
) -> float:
    """The generation cap of *code*'s fit window at *stage*, unbounded when
    the source model reports none."""
    window = windows.get((code, stage))
    if window is None or window.gh_max_mw is None:
        return math.inf
    return float(window.gh_max_mw)


class OperatingPointFields(TypedDict, total=False):
    """The :class:`~novomodelo_bridge.comparators.model.PercentileData` fields
    :func:`operating_point_fields` fills; the keys are absent without a comparison."""

    fpha_metrics: pl.DataFrame | None
    fpha_surface: pl.DataFrame | None
    fpha_spill: pl.DataFrame | None
    fpha_split: pl.DataFrame
    fpha_fit_inputs: pl.DataFrame
    fpha_slices: pl.DataFrame
    tie_share: pl.DataFrame
    hydro_masked: pl.DataFrame


def operating_point_fields(
    comparison: OperatingPointComparison | None,
) -> OperatingPointFields:
    """The :class:`~novomodelo_bridge.comparators.model.PercentileData` fields
    *comparison* fills; the FPHA surface frames are ``None`` when either model
    fitted no planes."""
    if comparison is None:
        return {}

    def _or_none(frame: pl.DataFrame) -> pl.DataFrame | None:
        return None if frame.is_empty() else frame

    return {
        "fpha_metrics": _or_none(comparison.metrics),
        "fpha_surface": _or_none(comparison.surface),
        "fpha_spill": _or_none(comparison.spill),
        "fpha_split": comparison.split,
        "fpha_fit_inputs": comparison.fit_inputs,
        "fpha_slices": comparison.slices,
        "tie_share": comparison.tie_share,
        "hydro_masked": comparison.masked_hydro,
    }


def weighted_mean(column: str) -> pl.Expr:
    """The ``weight``-weighted mean of *column*."""
    return (pl.col("weight") * pl.col(column)).sum() / pl.col("weight").sum()


def novomodelo_points(
    novomodelo_output_dir: Path, novomodelo_to_code: Mapping[int, int]
) -> pl.DataFrame:
    """Novomodelo's per-block operating points, every hydro *novomodelo_to_code* maps to
    a source plant code; empty without per-block hydro operation.

    ``incremental_m3s`` is the incremental inflow the LP saw: the simulated
    one plus its non-negativity slack under a truncating method, else the
    simulated one."""
    hydro = novomodelo_readers.read_novomodelo_hydro_block_operation(
        novomodelo_output_dir
    )
    if hydro.is_empty():
        return pl.DataFrame()
    incremental = pl.col("incremental_inflow_m3s").fill_null(0.0)
    method = novomodelo_readers.read_novomodelo_inflow_non_negativity_method(
        novomodelo_output_dir
    )
    if method in TRUNCATING_METHODS:
        incremental += pl.col("inflow_nonnegativity_slack_m3s").fill_null(0.0)
    points = hydro.select(
        pl.col("hydro_id")
        .replace_strict(dict(novomodelo_to_code), default=None, return_dtype=pl.Int64)
        .alias("code"),
        pl.col("hydro_id").alias("novomodelo_id"),
        pl.col("stage_id").alias("stage"),
        pl.col("scenario_id").alias("scenario"),
        pl.col("block_id").alias("block"),
        (pl.col("hours") / pl.col("scenario_id").n_unique().over("stage_id")).alias(
            "weight"
        ),
        ((pl.col("storage_initial_hm3") + pl.col("storage_final_hm3")) / 2.0).alias(
            "v_hm3"
        ),
        pl.col("turbined_m3s").fill_null(0.0).alias("q_m3s"),
        pl.col("spillage_m3s").fill_null(0.0).alias("s_m3s"),
        "outflow_m3s",
        pl.col("generation_mw").fill_null(0.0).alias("gh_mw"),
        incremental.alias("incremental_m3s"),
        pl.when(pl.col("accumulated_productivity_mw_per_m3s") > 0.0)
        .then(
            (
                pl.col("water_value_per_hm3")
                / (pl.col("accumulated_productivity_mw_per_m3s") * HM3_TO_MWH_PER_RHO)
            ).abs()
            < ZERO_PRICE
        )
        .otherwise(False)
        .fill_null(False)
        .alias("_water_worthless"),
    ).filter(pl.col("code").is_not_null())
    return points.join(
        _novomodelo_worthless_energy(novomodelo_output_dir),
        on=["novomodelo_id", *POINT_KEYS],
        how="left",
    ).select(
        pl.exclude("_water_worthless", "_energy_worthless"),
        (
            pl.col("_water_worthless") | pl.col("_energy_worthless").fill_null(False)
        ).alias("worthless"),
    )


def _novomodelo_worthless_energy(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Whether the spot price is zero at every bus a hydro feeds, per point."""
    prices = novomodelo_readers.read_novomodelo_bus_block_prices(novomodelo_output_dir)
    labels = novomodelo_readers.read_novomodelo_hydro_bus_labels(novomodelo_output_dir)
    buses = pl.DataFrame(
        [(hydro_id, bus) for hydro_id, ids in labels.items() for bus in ids],
        schema={"novomodelo_id": pl.Int64, "bus_id": pl.Int64},
        orient="row",
    )
    return (
        buses.join(
            prices.select(
                pl.col("scenario_id").alias("scenario"),
                pl.col("stage_id").alias("stage"),
                pl.col("block_id").alias("block"),
                "bus_id",
                (pl.col("spot_price").abs() < ZERO_PRICE).alias("_zero"),
            ),
            on="bus_id",
        )
        .group_by("novomodelo_id", *POINT_KEYS)
        .agg(pl.col("_zero").all().alias("_energy_worthless"))
    )


def _scenario_alignment(source: pl.DataFrame, novomodelo: pl.DataFrame) -> pl.DataFrame:
    """``(stage, scenario, source_scenario)``: each Novomodelo scenario's source node.

    A single-node stage takes every Novomodelo scenario, and a fan with as many
    scenarios as Novomodelo's pairs them in order. Any other stage is left out and
    logged; its points are flagged on each model's own prices only.
    """
    source_scenarios = dict(
        source.group_by("stage").agg(pl.col("scenario").unique().sort()).iter_rows()
    )
    novomodelo_scenarios = dict(
        novomodelo.group_by("stage").agg(pl.col("scenario").unique().sort()).iter_rows()
    )
    rows: list[tuple[int, int, int]] = []
    for stage, nodes in sorted(source_scenarios.items()):
        scenarios = novomodelo_scenarios.get(stage, [])
        if len(nodes) == 1:
            rows.extend((stage, s, nodes[0]) for s in scenarios)
        elif len(nodes) == len(scenarios):
            rows.extend((stage, s, n) for s, n in zip(scenarios, nodes, strict=True))
        else:
            _LOG.info(
                "Stage %d: %d source-model scenarios against %d Novomodelo scenarios; "
                "its tie points are flagged on each model's own prices.",
                stage + 1,
                len(nodes),
                len(scenarios),
            )
    return pl.DataFrame(
        rows,
        schema={"stage": pl.Int64, "scenario": pl.Int64, "source_scenario": pl.Int64},
        orient="row",
    )


def flag_ties(
    source: pl.DataFrame, novomodelo: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Add a ``tie`` column to both models' points.

    A Novomodelo point is a tie when it or its source node is worthless; a source
    point when it or any Novomodelo scenario aligned to it is.
    """
    plant_keys = ["novomodelo_id", *POINT_KEYS]
    joint = (
        novomodelo.select(*plant_keys, "worthless")
        .join(_scenario_alignment(source, novomodelo), on=["stage", "scenario"])
        .join(
            source.select(
                "novomodelo_id",
                "stage",
                pl.col("scenario").alias("source_scenario"),
                "block",
                pl.col("worthless").alias("_source_worthless"),
            ),
            on=["novomodelo_id", "stage", "source_scenario", "block"],
            how="left",
        )
        .with_columns(
            (pl.col("worthless") | pl.col("_source_worthless").fill_null(False)).alias(
                "tie"
            )
        )
    )
    novomodelo = novomodelo.join(
        joint.select(*plant_keys, "tie"), on=plant_keys, how="left"
    ).with_columns(pl.col("tie").fill_null(pl.col("worthless")))
    source_ties = joint.group_by(
        "novomodelo_id", "stage", pl.col("source_scenario").alias("scenario"), "block"
    ).agg(pl.col("tie").any().alias("_any"))
    source = (
        source.join(source_ties, on=plant_keys, how="left")
        .with_columns(
            (pl.col("worthless") | pl.col("_any").fill_null(False)).alias("tie")
        )
        .drop("_any")
    )
    return source, novomodelo


def _masked_means(points: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    return (
        points.filter(~pl.col("tie"))
        .group_by("novomodelo_id", "stage")
        .agg(pl.col("code").first(), *[weighted_mean(c).alias(c) for c in columns])
    )


def masked_hydro(
    source: pl.DataFrame, novomodelo: pl.DataFrame, names: Mapping[int, str]
) -> pl.DataFrame:
    """Per-(plant, stage) flows and productivity over the points that are not ties."""
    columns = list(_MASKED_FLOWS.values())
    joined = _masked_means(source, columns).join(
        _masked_means(novomodelo, columns).drop("code"),
        on=["novomodelo_id", "stage"],
        suffix="_novomodelo",
    )
    if joined.is_empty():
        return pl.DataFrame(schema=MASKED_HYDRO_SCHEMA)
    long = [
        joined.select(
            "novomodelo_id",
            "stage",
            "code",
            pl.lit(variable).alias("variable"),
            pl.col(column).alias("newave_value"),
            pl.col(f"{column}_novomodelo").alias("novomodelo_value"),
        )
        for variable, column in _MASKED_FLOWS.items()
    ]
    long.append(
        joined.filter(
            (pl.col("q_m3s") > _TURBINED_EPS)
            & (pl.col("q_m3s_novomodelo") > _TURBINED_EPS)
        ).select(
            "novomodelo_id",
            "stage",
            "code",
            pl.lit("productivity_mw_per_m3s").alias("variable"),
            (pl.col("gh_mw") / pl.col("q_m3s")).alias("newave_value"),
            (pl.col("gh_mw_novomodelo") / pl.col("q_m3s_novomodelo")).alias(
                "novomodelo_value"
            ),
        )
    )
    return (
        pl.concat(long)
        .drop_nulls(["newave_value", "novomodelo_value"])
        .with_columns(
            pl.lit("hydro").alias("entity_type"),
            pl.col("novomodelo_id")
            .replace_strict(dict(names), default="", return_dtype=pl.Utf8)
            .alias("entity_name"),
            pl.col("code").alias("newave_code"),
            (pl.col("newave_value") - pl.col("novomodelo_value"))
            .abs()
            .alias("abs_diff"),
        )
        .with_columns(
            pl.when(pl.col("newave_value").abs() > 1e-10)
            .then(pl.col("abs_diff") / pl.col("newave_value").abs())
            .otherwise(None)
            .alias("rel_diff")
        )
        .select(list(MASKED_HYDRO_SCHEMA))
        .cast(pl.Schema(MASKED_HYDRO_SCHEMA))
        .sort("novomodelo_id", "stage", "variable")
    )


def tie_share(source: pl.DataFrame, novomodelo: pl.DataFrame) -> pl.DataFrame:
    """Per-stage weight share of each model's points that are ties."""

    def _share(points: pl.DataFrame, alias: str) -> pl.DataFrame:
        return points.group_by("stage").agg(
            (
                pl.col("weight").filter(pl.col("tie")).sum() / pl.col("weight").sum()
            ).alias(alias)
        )

    return (
        _share(source, "source_tie_share")
        .join(
            _share(novomodelo, "novomodelo_tie_share"),
            on="stage",
            how="full",
            coalesce=True,
        )
        .select(list(TIE_SHARE_SCHEMA))
        .cast(pl.Schema(TIE_SHARE_SCHEMA))
        .sort("stage")
    )


# --- FPHA: both surfaces and the exact function at the operating points ---


def head(
    hydraulics: Hydraulics,
    physics: StagePhysics,
    *,
    v: float,
    q: float,
    s: float,
    lateral_m3s: float,
    gauge_m3s: float,
    downstream_level_m: float | None,
) -> Head:
    """The exact production function's head and generation at one point."""
    forebay = evaluate_cota(physics.cota, v)
    tail_flow = (
        hydraulics.outflow_factor * (q + (s if hydraulics.spill_in_tailrace else 0.0))
        + lateral_m3s
        + gauge_m3s
    )
    tailrace = tailrace_level_m(hydraulics.families, tail_flow, downstream_level_m)
    net = apply_hydraulic_loss(
        forebay - tailrace, hydraulics.tipo_perda, physics.losses
    )
    return Head(
        forebay_m=forebay,
        tailrace_m=tailrace,
        net_head_m=net,
        generation_mw=hydraulic_generation_mw(
            physics.rho_esp, q, net, physics.max_generation_mw
        ),
    )


def evaluate_points(points: pl.DataFrame, model: SourceProductionModel) -> pl.DataFrame:
    """*points* at the pairs *model* covers, with ``lateral_m3s``,
    ``gauge_m3s``, the downstream plant's storage and forebay at the same
    point, and ``exact_mw``.

    The other plants' rows stay in *points* only to supply the lateral flow,
    the gauge flow and the downstream storage.
    """
    downstream = pl.DataFrame(
        [
            (code, stage, model.downstream[(code, stage)])
            for code, stage in model.physics
        ],
        schema={"code": pl.Int64, "stage": pl.Int64, "downstream": pl.Int64},
        orient="row",
    )
    frame = _with_context(points, model.links, model.gauge_links, downstream)
    cota_cache: dict[tuple[int, int], tuple[float, ...]] = {}

    def _downstream_level(
        code: int | None, stage: int, v: float | None
    ) -> float | None:
        if code is None or v is None:
            return None
        key = (code, stage)
        if key not in cota_cache:
            cota_cache[key] = tuple(model.cota(code, stage))
        return evaluate_cota(cota_cache[key], v)

    levels: list[float | None] = []
    exact: list[float] = []
    for code, stage, v, q, s, lateral, gauge, down, down_v in frame.select(
        "code",
        "stage",
        "v_hm3",
        "q_m3s",
        "s_m3s",
        "lateral_m3s",
        "gauge_m3s",
        "downstream",
        "downstream_v_hm3",
    ).iter_rows():
        level = _downstream_level(down, stage, down_v)
        levels.append(level)
        exact.append(
            head(
                model.hydraulics[code],
                model.physics[(code, stage)],
                v=v,
                q=q,
                s=s,
                lateral_m3s=lateral,
                gauge_m3s=gauge,
                downstream_level_m=level,
            ).generation_mw
        )
    return frame.with_columns(
        pl.Series("downstream_level_m", levels, dtype=pl.Float64),
        pl.Series("exact_mw", exact, dtype=pl.Float64),
    )


def _influence_sum(
    links: pl.DataFrame,
    points: pl.DataFrame,
    value: pl.Expr,
    *,
    id_column: str,
    name: str,
) -> pl.DataFrame:
    """Per plant and :data:`POINT_KEYS`, ``name`` is ``Σ factor · value`` over the
    plant's *links*, *value* read at each influencer's point.

    *points* identify a plant by *id_column*, which also keys the result."""
    at_influencer = points.select(
        *POINT_KEYS, pl.col(id_column).alias("influencer"), value.alias("_value")
    )
    return (
        links.join(at_influencer, on="influencer")
        .group_by("plant", *POINT_KEYS)
        .agg((pl.col("factor") * pl.col("_value")).sum().alias(name))
        .rename({"plant": id_column})
    )


def _with_context(
    points: pl.DataFrame,
    links: pl.DataFrame,
    gauge_links: pl.DataFrame,
    downstream: pl.DataFrame,
) -> pl.DataFrame:
    """The FPHA plants' points, with the lateral flow, the gauge flow and the
    downstream plant's storage at the same point.

    The gauge flow reads ``incremental_m3s`` only when *gauge_links* has rows."""
    lateral = _influence_sum(
        links,
        points,
        pl.col("q_m3s") + pl.col("s_m3s"),
        id_column="code",
        name="lateral_m3s",
    )
    storage = points.select(
        *POINT_KEYS,
        pl.col("code").alias("downstream"),
        pl.col("v_hm3").alias("downstream_v_hm3"),
    )
    frame = (
        points.join(downstream, on=["code", "stage"])
        .join(lateral, on=["code", *POINT_KEYS], how="left")
        .join(storage, on=["downstream", *POINT_KEYS], how="left")
    )
    if gauge_links.is_empty():
        frame = frame.with_columns(pl.lit(0.0).alias("gauge_m3s"))
    else:
        gauge = _influence_sum(
            gauge_links,
            points,
            pl.col("incremental_m3s"),
            id_column="code",
            name="gauge_m3s",
        )
        frame = frame.join(gauge, on=["code", *POINT_KEYS], how="left")
    return frame.with_columns(
        pl.col("lateral_m3s").fill_null(0.0), pl.col("gauge_m3s").fill_null(0.0)
    )


def case_tailrace_flows(novomodelo_output_dir: Path) -> CaseTailraceFlows:
    """The ``tailrace_flow`` declarations in ``system/hydros.json``; a plant
    that omits or nulls ``own_outflow_factor`` has 1.0."""
    own: dict[int, float] = {}
    outflow: list[tuple[int, int, float]] = []
    incremental: list[tuple[int, int, float]] = []
    for hydro in novomodelo_readers.read_novomodelo_hydros(novomodelo_output_dir):
        declaration = hydro.get("tailrace_flow")
        if not declaration:
            continue
        plant = int(hydro["id"])
        own_factor = declaration.get("own_outflow_factor")
        own[plant] = 1.0 if own_factor is None else float(own_factor)
        for target, key in (
            (outflow, "outflow_influences"),
            (incremental, "incremental_inflow_influences"),
        ):
            target.extend(
                (plant, int(influence["hydro_id"]), float(influence["factor"]))
                for influence in declaration.get(key, ())
            )
    return CaseTailraceFlows(
        own,
        pl.DataFrame(outflow, schema=LINK_SCHEMA, orient="row"),
        pl.DataFrame(incremental, schema=LINK_SCHEMA, orient="row"),
    )


def with_case_lateral(points: pl.DataFrame, flows: CaseTailraceFlows) -> pl.DataFrame:
    """*points* with ``case_s_eff_m3s``, the spill Novomodelo's planes read:
    ``own_factor · s + Σ factor · (q + s) + Σ factor · incremental`` over the
    plant's declared influencers at the same :data:`POINT_KEYS`; an influencer
    without a point contributes 0.0. Without declarations it is ``s_m3s``.

    Apply it to the full point frame, before :func:`evaluate_points` drops the
    plants the production model does not cover; :func:`evaluate_both_models`
    does.

    Raises:
        ValueError: *points* lack ``incremental_m3s`` and *flows* declare an
            incremental-inflow influence on a plant they hold.
    """
    if (
        not flows.own_factor
        and flows.outflow.is_empty()
        and flows.incremental.is_empty()
    ):
        return points.with_columns(pl.col("s_m3s").alias("case_s_eff_m3s"))
    has_incremental = "incremental_m3s" in points.columns
    if not has_incremental:
        refused = sorted(
            set(flows.incremental.get_column("plant"))
            & set(points.get_column("novomodelo_id"))
        )
        if refused:
            raise ValueError(
                "Incremental-inflow influences are declared for novomodelo "
                f"plants {refused}, but their operating points carry no "
                "incremental_m3s."
            )

    keys = ["novomodelo_id", *POINT_KEYS]
    own = pl.DataFrame(
        {
            "novomodelo_id": list(flows.own_factor),
            "_own": list(flows.own_factor.values()),
        },
        schema={"novomodelo_id": pl.Int64, "_own": pl.Float64},
    )
    incremental = (
        pl.col("incremental_m3s") if has_incremental else pl.lit(None, dtype=pl.Float64)
    )
    return (
        points.join(own, on="novomodelo_id", how="left", maintain_order="left")
        .join(
            _influence_sum(
                flows.outflow,
                points,
                pl.col("q_m3s") + pl.col("s_m3s"),
                id_column="novomodelo_id",
                name="_outflow",
            ),
            on=keys,
            how="left",
            maintain_order="left",
        )
        .join(
            _influence_sum(
                flows.incremental,
                points,
                incremental,
                id_column="novomodelo_id",
                name="_incremental",
            ),
            on=keys,
            how="left",
            maintain_order="left",
        )
        .with_columns(
            (
                pl.col("_own").fill_null(1.0) * pl.col("s_m3s")
                + pl.col("_outflow").fill_null(0.0)
                + pl.col("_incremental").fill_null(0.0)
            ).alias("case_s_eff_m3s")
        )
        .drop("_own", "_outflow", "_incremental")
    )


def source_envelope(
    planes: pl.DataFrame,
    v_useful: np.ndarray,
    q: np.ndarray,
    s: np.ndarray,
    lateral: np.ndarray,
) -> np.ndarray:
    """The source model's lower envelope over *planes* (:data:`PLANE_SCHEMA`)
    at each point, *v_useful* measured above the plant's volume floor."""

    def _col(name: str) -> np.ndarray:
        return planes.get_column(name).to_numpy()[:, None]

    values = _col("fator_correcao") * (
        _col("gamma_0")
        + _col("gamma_v") * v_useful[None, :]
        + _col("gamma_q") * q[None, :]
        + _col("gamma_s") * s[None, :]
        + _col("gamma_lat") * lateral[None, :]
    )
    return values.min(axis=0)


def with_envelopes(
    points: pl.DataFrame,
    model: SourceProductionModel,
    novomodelo_planes: Mapping[tuple[int, int], pl.DataFrame],
) -> pl.DataFrame:
    """Both models' envelopes at the evaluated source points, which carry
    ``case_s_eff_m3s`` (:func:`with_case_lateral`), where Novomodelo's planes
    are read; *novomodelo_planes* is keyed by ``(novomodelo_id, stage)``."""
    parts: list[pl.DataFrame] = []
    for (code, novomodelo_id, stage), group in points.partition_by(
        ["code", "novomodelo_id", "stage"], as_dict=True
    ).items():
        novomodelo_mw = dense_grid(
            *novomodelo_plane_arrays(novomodelo_planes[(novomodelo_id, stage)]),
            group.get_column("v_hm3").to_numpy(),
            group.get_column("q_m3s").to_numpy(),
            group.get_column("case_s_eff_m3s").to_numpy(),
        )
        parts.append(
            group.with_columns(
                pl.Series(
                    "source_planes_mw",
                    _source_mw(group, model, code, stage),
                    dtype=pl.Float64,
                ),
                pl.Series("novomodelo_planes_mw", novomodelo_mw, dtype=pl.Float64),
            )
        )
    return pl.concat(parts)


def _source_mw(
    group: pl.DataFrame, model: SourceProductionModel, code: int, stage: int
) -> np.ndarray:
    """The source planes' generation at each of *group*'s evaluated points."""
    return source_envelope(
        model.planes[(code, stage)],
        group.get_column("v_hm3").to_numpy() - model.hydraulics[code].volume_floor_hm3,
        group.get_column("q_m3s").to_numpy(),
        group.get_column("s_m3s").to_numpy(),
        group.get_column("lateral_m3s").to_numpy(),
    )


def evaluate_source_model(
    points: pl.DataFrame, model: SourceProductionModel
) -> pl.DataFrame:
    """The source points of the pairs *model* covers, evaluated from the source
    model alone: ``exact_mw``, ``source_planes_mw`` and each worthless point a
    tie.

    The other plants' rows in *points* supply the lateral flow, the gauge flow
    and the downstream storage.
    """
    evaluated = evaluate_points(
        points.with_columns(
            pl.col("s_m3s").alias("case_s_eff_m3s"), pl.col("worthless").alias("tie")
        ),
        model,
    )
    parts = [
        group.with_columns(
            pl.Series(
                "source_planes_mw",
                _source_mw(group, model, code, stage),
                dtype=pl.Float64,
            )
        )
        for (code, stage), group in evaluated.partition_by(
            ["code", "stage"], as_dict=True
        ).items()
    ]
    if not parts:
        return evaluated.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("source_planes_mw")
        )
    return pl.concat(parts)


def evaluate_both_models(
    source: pl.DataFrame,
    novomodelo: pl.DataFrame,
    model: SourceProductionModel,
    novomodelo_planes: Mapping[tuple[int, int], pl.DataFrame],
    novomodelo_output_dir: Path,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``(source_eval, novomodelo_eval)``: both models' points evaluated at the
    pairs *model* covers, the case's declared lateral flow applied to each full
    point frame first (:func:`with_case_lateral`), and the source points
    carrying both models' envelopes (:func:`with_envelopes`).

    *novomodelo_planes* is keyed by ``(novomodelo_id, stage)``."""
    flows = case_tailrace_flows(novomodelo_output_dir)
    source_eval = with_envelopes(
        evaluate_points(with_case_lateral(source, flows), model),
        model,
        novomodelo_planes,
    )
    return source_eval, evaluate_points(with_case_lateral(novomodelo, flows), model)


def productivity_frames(
    source_eval: pl.DataFrame,
    novomodelo_eval: pl.DataFrame,
    model: SourceProductionModel,
    novomodelo_planes: Mapping[tuple[int, int], pl.DataFrame],
    novomodelo_output_dir: Path,
    exact_check: Mapping[tuple[int, int], float],
    names: Mapping[int, str],
) -> ProductivityFrames:
    """``(split, fit_inputs, slices)`` from the source points with their
    envelopes (:func:`with_envelopes`) and Novomodelo's evaluated points.

    *exact_check* maps ``(code, stage)`` to ``exact_check_max_mw``.
    """
    split = _named(productivity_split(source_eval, novomodelo_eval), names).select(
        list(FPHA_SPLIT_SCHEMA)
    )
    means = _mean_points(source_eval, "source", *_tailrace_means("source")).join(
        _mean_points(
            novomodelo_eval, "novomodelo", *_tailrace_means("novomodelo")
        ).drop("code"),
        on=["novomodelo_id", "stage"],
        how="left",
    )
    fit_inputs, slices = _fit_inputs_and_slices(
        means, model, novomodelo_planes, novomodelo_output_dir, exact_check, names
    )
    return split, fit_inputs, slices


def source_only_frames(
    source_eval: pl.DataFrame,
    model: SourceProductionModel,
    exact_check: Mapping[tuple[int, int], float],
    names: Mapping[int, str],
) -> ProductivityFrames:
    """The frames of the plants only the source model has, from their own
    evaluated points (:func:`evaluate_source_model`); ``names`` is keyed by the
    ids those points carry. The split rows have ``side`` ``"reference"``.
    """
    split = _named(one_sided_productivity_split(source_eval, REFERENCE), names)
    rows: list[dict[str, object]] = []
    curves: list[tuple[int, int, str, float, float]] = []
    means = _mean_points(source_eval, "source", *_tailrace_means("source"))
    for m in means.sort("novomodelo_id", "stage").iter_rows(named=True):
        code, novomodelo_id, stage = (
            int(m["code"]),
            int(m["novomodelo_id"]),
            int(m["stage"]),
        )
        hyd, phys = model.hydraulics[code], model.physics[(code, stage)]
        source_columns = _source_fit_columns(model, code, stage, exact_check)
        rows.append(
            {
                "novomodelo_id": novomodelo_id,
                "plant_name": names.get(novomodelo_id),
                "stage": stage,
                **source_columns,
                **_side_columns("source", m, _mean_head(hyd, phys, m, "source"), phys),
            }
        )
        q_axis = _q_axis(source_columns["source_q_max_m3s"], m["source_q_peak_m3s"])
        sweeps = {"source_planes": _source_sweep(model, code, stage, m, q_axis)}
        curves.extend(_curve_rows(novomodelo_id, stage, q_axis, sweeps))
    return split, *_fit_and_slice_frames(rows, curves)


def novomodelo_only_frames(
    points: pl.DataFrame,
    novomodelo_planes: Mapping[tuple[int, int], pl.DataFrame],
    novomodelo_output_dir: Path,
    names: Mapping[int, str],
) -> ProductivityFrames:
    """The frames of the plants only Novomodelo has, from their own points and
    planes; ``names`` is keyed by their novomodelo ids. The split rows have
    ``side`` ``"compared"``.

    *points* is the whole frame of :func:`novomodelo_points`, so that a declared
    influencer of another plant reaches the effective spill.
    """
    fitted = pl.DataFrame(
        list(novomodelo_planes),
        schema={"novomodelo_id": pl.Int64, "stage": pl.Int64},
        orient="row",
    )
    own = (
        with_case_lateral(points, case_tailrace_flows(novomodelo_output_dir))
        .filter(pl.col("novomodelo_id").is_in(list(names)))
        .join(fitted, on=["novomodelo_id", "stage"], how="semi")
        .with_columns(pl.col("worthless").alias("tie"))
    )
    split = _named(one_sided_productivity_split(own, COMPARED), names)
    fit_columns = _novomodelo_fit_columns(novomodelo_output_dir)
    rows: list[dict[str, object]] = []
    curves: list[tuple[int, int, str, float, float]] = []
    means = _mean_points(own, "novomodelo")
    for m in means.sort("novomodelo_id", "stage").iter_rows(named=True):
        novomodelo_id, stage = int(m["novomodelo_id"]), int(m["stage"])
        planes = novomodelo_planes[(novomodelo_id, stage)]
        fit = fit_columns(novomodelo_id, stage)
        rows.append(
            {
                "novomodelo_id": novomodelo_id,
                "plant_name": names.get(novomodelo_id),
                "stage": stage,
                **fit,
                "n_planes_novomodelo": planes.height,
                **_side_columns("novomodelo", m, None, None),
            }
        )
        q_axis = _q_axis(fit["novomodelo_q_max_m3s"], m["novomodelo_q_peak_m3s"])
        sweeps = {"novomodelo_planes_own": _own_sweep(planes, m, q_axis)}
        curves.extend(_curve_rows(novomodelo_id, stage, q_axis, sweeps))
    return split, *_fit_and_slice_frames(rows, curves)


def points_of(points: pl.DataFrame, codes: Collection[int]) -> pl.DataFrame:
    """*points* of the plants in *codes*; an empty point frame has no columns."""
    if points.is_empty():
        return points
    return points.filter(pl.col("code").is_in(list(codes)))


def joined_frames(*parts: ProductivityFrames) -> dict[str, pl.DataFrame]:
    """The split, fit-input and slice frames of *parts* in one, an empty part
    left out; only the split rows of a lone plant carry ``side``."""
    kept = [part for part in parts if not part[0].is_empty()]
    if not kept:
        return {}
    split, fit_inputs, slices = (
        pl.concat(frames, how="diagonal") for frames in zip(*kept, strict=True)
    )
    return {"split": split, "fit_inputs": fit_inputs, "slices": slices}


def _named(split: pl.DataFrame, names: Mapping[int, str]) -> pl.DataFrame:
    return split.with_columns(
        pl.col("novomodelo_id")
        .replace_strict(dict(names), default=None, return_dtype=pl.Utf8)
        .alias("plant_name")
    )


def _mean_points(points: pl.DataFrame, prefix: str, *extra: pl.Expr) -> pl.DataFrame:
    """Each (plant, stage)'s weighted mean operating point over every point,
    plus the *extra* aggregations."""
    return points.group_by("novomodelo_id", "stage").agg(
        pl.col("code").first(),
        *[weighted_mean(c).alias(f"{prefix}_{c}") for c in _POINT_MEANS],
        pl.col("q_m3s").max().alias(f"{prefix}_q_peak_m3s"),
        *extra,
    )


def _tailrace_means(prefix: str) -> tuple[pl.Expr, ...]:
    """The tailrace context of the mean operating point of evaluated points."""
    return (
        weighted_mean("lateral_m3s").alias(f"{prefix}_lateral_m3s"),
        weighted_mean("gauge_m3s").alias(f"{prefix}_gauge_m3s"),
        (
            (pl.col("weight") * pl.col("downstream_level_m")).sum()
            / pl.col("weight").filter(pl.col("downstream_level_m").is_not_null()).sum()
        ).alias(f"{prefix}_downstream_level_m"),
    )


def _downstream_level_of(means: Mapping[str, Any], prefix: str) -> float | None:
    level = means.get(f"{prefix}_downstream_level_m")
    return None if level is None or math.isnan(level) else level


def _mean_head(
    hydraulics: Hydraulics,
    physics: StagePhysics,
    means: Mapping[str, Any],
    prefix: str,
    q: float | None = None,
) -> Head:
    """The exact head and generation at *prefix*'s mean point, at *q* when given."""
    return head(
        hydraulics,
        physics,
        v=means[f"{prefix}_v_hm3"],
        q=means[f"{prefix}_q_m3s"] if q is None else q,
        s=means[f"{prefix}_s_m3s"],
        lateral_m3s=means[f"{prefix}_lateral_m3s"],
        gauge_m3s=means[f"{prefix}_gauge_m3s"],
        downstream_level_m=_downstream_level_of(means, prefix),
    )


def _side_columns(
    prefix: str,
    means: Mapping[str, Any],
    point_head: Head | None,
    physics: StagePhysics | None,
) -> dict[str, object]:
    """The fit-input columns of *prefix*'s mean operating point; the head
    components need *point_head* and *physics*."""
    columns: dict[str, object] = {
        f"{prefix}_{name}": means[f"{prefix}_{name}"]
        for name in ("v_hm3", "q_m3s", "s_m3s", "gh_mw")
    }
    lateral = means.get(f"{prefix}_lateral_m3s")
    columns[f"{prefix}_lateral_m3s"] = (
        None if lateral is None else lateral + means[f"{prefix}_gauge_m3s"]
    )
    columns[f"{prefix}_downstream_level_m"] = _downstream_level_of(means, prefix)
    if point_head is not None and physics is not None:
        columns |= {
            f"{prefix}_forebay_m": point_head.forebay_m,
            f"{prefix}_tailrace_m": point_head.tailrace_m,
            f"{prefix}_loss_m": point_head.forebay_m
            - point_head.tailrace_m
            - point_head.net_head_m,
            f"{prefix}_net_head_m": point_head.net_head_m,
            f"{prefix}_rho_exact": physics.rho_esp * point_head.net_head_m,
        }
    return columns


_NO_WINDOW = FitWindow(None, None, None, None, None)


def _source_fit_columns(
    model: SourceProductionModel,
    code: int,
    stage: int,
    exact_check: Mapping[tuple[int, int], float],
) -> dict[str, Any]:
    window = model.windows.get((code, stage), _NO_WINDOW)
    return {
        "source_v_min_hm3": window.v_min_hm3,
        "source_v_max_hm3": window.v_max_hm3,
        "source_q_max_m3s": window.q_max_m3s,
        "source_grid": window.grid,
        "n_planes_source": model.planes[(code, stage)].height,
        "source_gh_max_mw": window.gh_max_mw,
        "exact_check_max_mw": exact_check.get((code, stage)),
    }


def _novomodelo_fit_columns(
    novomodelo_output_dir: Path,
) -> Callable[[int, int], dict[str, Any]]:
    """``(novomodelo_id, stage)`` to Novomodelo's fit inputs there."""
    windows = {
        (int(r["hydro_id"]), int(r["stage_id"])): r
        for r in novomodelo_readers.read_novomodelo_fpha_fit_config(
            novomodelo_output_dir
        ).iter_rows(named=True)
    }
    static_q_max, stage_q_max = _novomodelo_turbined_limits(novomodelo_output_dir)

    def _columns(novomodelo_id: int, stage: int) -> dict[str, Any]:
        window = windows.get((novomodelo_id, stage), {})
        static_limit = static_q_max.get(novomodelo_id)
        fit_q_max = window.get("turbined_fit_max_m3s")
        return {
            "novomodelo_v_min_hm3": window.get("volume_min_hm3"),
            "novomodelo_v_max_hm3": window.get("volume_max_hm3"),
            "novomodelo_q_max_m3s": static_limit if fit_q_max is None else fit_q_max,
            "novomodelo_q_stage_max_m3s": stage_q_max.get(
                (novomodelo_id, stage), static_limit
            ),
            "novomodelo_spill_fit_max_m3s": window.get("spillage_fit_max_m3s"),
        }

    return _columns


def _q_axis(*limits: float | None) -> np.ndarray:
    """The slice chart's turbined-flow sweep, up to the largest of *limits*."""
    top = max(float(limit) for limit in limits if limit is not None)
    return np.linspace(0.0, top, _SLICE_POINTS)


def _source_sweep(
    model: SourceProductionModel,
    code: int,
    stage: int,
    means: Mapping[str, Any],
    q_axis: np.ndarray,
) -> np.ndarray:
    """The source planes along *q_axis* at the source's mean storage, spill and
    lateral flow."""
    return source_envelope(
        model.planes[(code, stage)],
        np.full_like(q_axis, means["source_v_hm3"])
        - model.hydraulics[code].volume_floor_hm3,
        q_axis,
        np.full_like(q_axis, means["source_s_m3s"]),
        np.full_like(q_axis, means["source_lateral_m3s"]),
    )


def _own_sweep(
    planes: pl.DataFrame, means: Mapping[str, Any], q_axis: np.ndarray
) -> np.ndarray:
    """Novomodelo's planes along *q_axis* at its own mean storage and effective
    spill."""
    return dense_grid(
        *novomodelo_plane_arrays(planes),
        np.full_like(q_axis, means["novomodelo_v_hm3"]),
        q_axis,
        np.full_like(q_axis, means["novomodelo_case_s_eff_m3s"]),
    )


def _curve_rows(
    novomodelo_id: int,
    stage: int,
    q_axis: np.ndarray,
    sweeps: Mapping[str, np.ndarray],
) -> list[tuple[int, int, str, float, float]]:
    return [
        (novomodelo_id, stage, curve, float(q), float(g))
        for curve, gh in sweeps.items()
        for q, g in zip(q_axis, gh, strict=True)
    ]


def _fit_and_slice_frames(
    rows: list[dict[str, object]], curves: list[tuple[int, int, str, float, float]]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    return (
        pl.DataFrame(rows, schema=FPHA_FIT_INPUTS_SCHEMA),
        pl.DataFrame(curves, schema=FPHA_SLICE_SCHEMA, orient="row"),
    )


def _fit_inputs_and_slices(
    means: pl.DataFrame,
    model: SourceProductionModel,
    novomodelo_planes_by_key: Mapping[tuple[int, int], pl.DataFrame],
    novomodelo_output_dir: Path,
    exact_check: Mapping[tuple[int, int], float],
    names: Mapping[int, str],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    fit_columns = _novomodelo_fit_columns(novomodelo_output_dir)
    rows: list[dict[str, object]] = []
    curves: list[tuple[int, int, str, float, float]] = []
    for m in means.sort("novomodelo_id", "stage").iter_rows(named=True):
        code, novomodelo_id, stage = (
            int(m["code"]),
            int(m["novomodelo_id"]),
            int(m["stage"]),
        )
        hyd, phys = model.hydraulics[code], model.physics[(code, stage)]
        novomodelo_planes = novomodelo_planes_by_key[(novomodelo_id, stage)]
        source_columns = _source_fit_columns(model, code, stage, exact_check)
        novomodelo_columns = fit_columns(novomodelo_id, stage)
        novomodelo_head = (
            None
            if m["novomodelo_v_hm3"] is None
            else _mean_head(hyd, phys, m, "novomodelo")
        )
        rows.append(
            {
                "novomodelo_id": novomodelo_id,
                "plant_name": names.get(novomodelo_id),
                "stage": stage,
                **source_columns,
                **novomodelo_columns,
                "n_planes_novomodelo": novomodelo_planes.height,
                **_side_columns("source", m, _mean_head(hyd, phys, m, "source"), phys),
                **_side_columns("novomodelo", m, novomodelo_head, phys),
            }
        )

        q_axis = _q_axis(
            source_columns["source_q_max_m3s"],
            novomodelo_columns["novomodelo_q_max_m3s"],
            m["source_q_peak_m3s"],
            m["novomodelo_q_peak_m3s"],
        )
        sweeps = {
            "source_planes": _source_sweep(model, code, stage, m, q_axis),
            "novomodelo_planes": dense_grid(
                *novomodelo_plane_arrays(novomodelo_planes),
                np.full_like(q_axis, m["source_v_hm3"]),
                q_axis,
                np.full_like(q_axis, m["source_case_s_eff_m3s"]),
            ),
            "exact": np.array(
                [
                    _mean_head(hyd, phys, m, "source", float(q)).generation_mw
                    for q in q_axis
                ]
            ),
        }
        if m["novomodelo_v_hm3"] is not None:
            sweeps["novomodelo_planes_own"] = _own_sweep(novomodelo_planes, m, q_axis)
        curves.extend(_curve_rows(novomodelo_id, stage, q_axis, sweeps))

    return _fit_and_slice_frames(rows, curves)


def _novomodelo_turbined_limits(
    novomodelo_output_dir: Path,
) -> tuple[dict[int, float], dict[tuple[int, int], float]]:
    """Novomodelo's turbined-flow limits: ``({hydro: static}, {(hydro, stage):
    per-stage bound})``, the per-stage bound overriding the static one."""
    static = {
        hydro_id: float(meta["max_turbined_m3s"])
        for hydro_id, meta in novomodelo_readers.read_novomodelo_hydro_metadata(
            novomodelo_output_dir
        ).items()
    }
    per_stage: dict[tuple[int, int], float] = {}
    bounds = novomodelo_readers.read_novomodelo_hydro_per_stage_bounds(
        novomodelo_output_dir
    )
    if "max_turbined_m3s" in bounds.columns:
        for hydro_id, stage, value in bounds.select(
            "entity_id", "stage_id", "max_turbined_m3s"
        ).iter_rows():
            if value is not None:
                per_stage[(int(hydro_id), int(stage))] = float(value)
    return static, per_stage
