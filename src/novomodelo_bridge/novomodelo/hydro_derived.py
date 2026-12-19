"""Hydro quantities derived from Novomodelo's simulated operation."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import date
from typing import overload

import polars as pl

from novomodelo_bridge.core.policy_dates import hours_between
from novomodelo_bridge.core.units import HM3_PER_M3S_HOUR
from novomodelo_bridge.novomodelo.row_layout import stage_level_rows

_LOG = logging.getLogger(__name__)

#: m³/s: at or below it generation and turbined flow are both about zero, so their
#: ratio is an undefined 0/0 and no productivity is derived.
MIN_TURBINED_M3S: float = 1.0e-6

#: The inflow non-negativity methods whose correction counts in the local inflow.
TRUNCATING_INFLOW_METHODS: frozenset[str] = frozenset(
    {"truncation", "truncation_with_penalty"}
)

_BLOCK_KEYS = ["scenario_id", "stage_id", "block_id"]
_TOTAL_INFLOW_SCHEMA = {
    "scenario_id": pl.Int32,
    "stage_id": pl.Int32,
    "hydro_id": pl.Int32,
    "total_inflow_m3s": pl.Float64,
}

# Realized flow, its positive slack, its negative slack; every column in m³/s.
_REALIZED_FLOWS = (
    (
        "evaporation_m3s",
        "evaporation_violation_pos_m3s",
        "evaporation_violation_neg_m3s",
    ),
    (
        "withdrawal_m3s",
        "water_withdrawal_violation_pos_m3s",
        "water_withdrawal_violation_neg_m3s",
    ),
)


@overload
def with_realized_slack_flows(frame: pl.DataFrame) -> pl.DataFrame: ...
@overload
def with_realized_slack_flows(frame: pl.LazyFrame) -> pl.LazyFrame: ...
def with_realized_slack_flows(
    frame: pl.DataFrame | pl.LazyFrame,
) -> pl.DataFrame | pl.LazyFrame:
    """*frame*, eager or lazy, with the evaporation and withdrawal slacks folded into
    their flows.

    The realized flow is the scheduled one plus the positive slack minus the
    negative one, the signs of the slacks in Novomodelo's water-balance row; a null
    flow or slack reads as 0. A flow is folded only when *frame* holds it and both
    of its slacks.
    """
    columns = set(frame.collect_schema().names())
    realized = [
        (
            pl.col(flow).fill_null(0.0)
            + pl.col(positive).fill_null(0.0)
            - pl.col(negative).fill_null(0.0)
        ).alias(flow)
        for flow, positive, negative in _REALIZED_FLOWS
        if {flow, positive, negative} <= columns
    ]
    return frame.with_columns(realized) if realized else frame


def with_pumped_flows(
    hydros_lf: pl.LazyFrame, pumping_lf: pl.LazyFrame, stations: list[dict]
) -> pl.LazyFrame:
    """*hydros_lf* with the pumped flow (m³/s) of each plant per scenario, stage
    and block: ``pumped_out_m3s`` summed over the stations it is the source of,
    ``pumped_in_m3s`` over those it is the destination of, 0.0 where it has none.
    A stage row (null ``block_id``) keeps both columns null.

    *hydros_lf* as it is, with no new column, when there is no station or
    either frame lacks the columns to join on.
    """
    hydro_schema = hydros_lf.collect_schema()
    pumping_schema = pumping_lf.collect_schema()
    if (
        not stations
        or not {*_BLOCK_KEYS, "hydro_id"} <= set(hydro_schema.names())
        or not {*_BLOCK_KEYS, "pumping_station_id", "pumped_flow_m3s"}
        <= set(pumping_schema.names())
    ):
        return hydros_lf
    station_frame = pl.LazyFrame(
        {
            "pumping_station_id": [s["id"] for s in stations],
            "source": [s["source_hydro_id"] for s in stations],
            "destination": [s["destination_hydro_id"] for s in stations],
        },
        schema={
            "pumping_station_id": pumping_schema["pumping_station_id"],
            "source": hydro_schema["hydro_id"],
            "destination": hydro_schema["hydro_id"],
        },
    )
    flows = pumping_lf.join(station_frame, on="pumping_station_id")
    attached = hydros_lf
    for plant, column in (
        ("source", "pumped_out_m3s"),
        ("destination", "pumped_in_m3s"),
    ):
        summed = flows.group_by(*_BLOCK_KEYS, pl.col(plant).alias("hydro_id")).agg(
            pl.col("pumped_flow_m3s").sum().alias(column)
        )
        attached = attached.join(summed, on=[*_BLOCK_KEYS, "hydro_id"], how="left")
    return attached.with_columns(
        pl.col("pumped_out_m3s", "pumped_in_m3s").fill_null(
            pl.when(pl.col("block_id").is_not_null()).then(0.0)
        )
    )


def has_travel_time(plant: Mapping[str, object]) -> bool:
    """Whether *plant* has a ``travel_time_hours`` above 0."""
    travel_time = plant.get("travel_time_hours")
    return isinstance(travel_time, int | float) and travel_time > 0


def _hours_span(origin: date, entry: Mapping[str, object]) -> tuple[float, float]:
    """The (start, end) of an entry's ``start_date``..``end_date``, in hours from *origin*."""
    return (
        hours_between(origin, date.fromisoformat(str(entry["start_date"]))),
        hours_between(origin, date.fromisoformat(str(entry["end_date"]))),
    )


def _overlap_hours(
    start: pl.Expr, end: pl.Expr, other_start: pl.Expr, other_end: pl.Expr
) -> pl.Expr:
    return (
        pl.min_horizontal(end, other_end) - pl.max_horizontal(start, other_start)
    ).clip(lower_bound=0.0)


def _is_prefilling(plant: Mapping[str, object], stage_id: int) -> bool:
    """Whether *plant* is ``PreFilling`` at *stage_id*, as novomodelo's ``filling_phase``.

    Keyed on the stage id. A plant with a ``filling`` block is pre-filling before
    its ``start_stage_id`` (absent reads 0) and never reads ``exit_stage_id``; one
    without is pre-filling before its ``entry_stage_id`` and from its
    ``exit_stage_id``.
    """
    filling = plant.get("filling")
    if isinstance(filling, Mapping):
        start = filling.get("start_stage_id")
        return isinstance(start, int) and stage_id < start
    entry = plant.get("entry_stage_id")
    exit_ = plant.get("exit_stage_id")
    return (isinstance(entry, int) and stage_id < entry) or (
        isinstance(exit_, int) and stage_id >= exit_
    )


def prefilling_targets(
    plants: Sequence[Mapping[str, object]], stage_ids: Sequence[int]
) -> pl.DataFrame:
    """Where each pre-filling plant's water goes, per stage.

    Novomodelo passes the flows of a pre-filling plant straight to the first plant
    below it that is not pre-filling at the stage.

    Args:
        plants: ``system/hydros.json`` entries.
        stage_ids: The stage ids to classify.

    Returns:
        One row per (stage, plant) that is pre-filling at that stage: ``stage_id``,
        ``hydro_id`` and ``target_id`` (Int32), ``target_id`` null when the
        ``downstream_id`` chain, which ends at an id not in *plants*, ends before
        an operating plant.
    """
    by_id = {plant["id"]: plant for plant in plants}
    rows: list[tuple[int, object, object]] = []
    for stage_id in stage_ids:
        for plant in plants:
            if not _is_prefilling(plant, stage_id):
                continue
            target = plant.get("downstream_id")
            while target in by_id and _is_prefilling(by_id[target], stage_id):
                target = by_id[target].get("downstream_id")
            rows.append((stage_id, plant["id"], target if target in by_id else None))
    return pl.DataFrame(
        rows,
        schema={"stage_id": pl.Int32, "hydro_id": pl.Int32, "target_id": pl.Int32},
        orient="row",
    )


def _local_flows(
    flows: pl.LazyFrame, columns: set[str], inflow_method: str
) -> pl.LazyFrame:
    counted = ["incremental_inflow_m3s"]
    if inflow_method in TRUNCATING_INFLOW_METHODS:
        counted.append("inflow_nonnegativity_slack_m3s")
    counted.append("diverted_inflow_m3s")
    local = pl.sum_horizontal(
        pl.col(name).fill_null(0.0) for name in counted if name in columns
    )
    return flows.select(
        pl.col(*_BLOCK_KEYS, "hydro_id").cast(pl.Int32),
        local.alias("local_inflow_m3s"),
        pl.col("outflow_m3s").fill_null(0.0),
    )


def _upstream_arrivals(
    rows: pl.LazyFrame, arcs: Sequence[tuple[object, object, bool]]
) -> pl.LazyFrame:
    arcs_frame = pl.LazyFrame(
        {
            "upstream_id": [up for up, _, _ in arcs],
            "hydro_id": [down for _, down, _ in arcs],
            "lagged": [lagged for _, _, lagged in arcs],
        },
        schema={"upstream_id": pl.Int32, "hydro_id": pl.Int32, "lagged": pl.Boolean},
    )
    return (
        rows.select(
            *_BLOCK_KEYS,
            pl.col("hydro_id").alias("upstream_id"),
            pl.col("outflow_m3s").alias("upstream_m3s"),
        )
        .join(arcs_frame, on="upstream_id")
        .group_by(*_BLOCK_KEYS, "hydro_id")
        .agg(
            pl.col("upstream_m3s").sum(),
            pl.col("upstream_m3s")
            .filter(~pl.col("lagged"))
            .sum()
            .alias("arriving_m3s"),
        )
    )


def _block_flows(
    rows: pl.LazyFrame, block_hours: pl.DataFrame, arriving: pl.LazyFrame
) -> pl.LazyFrame:
    hours = block_hours.lazy().select(
        pl.col("stage_id", "block_id").cast(pl.Int32), pl.col("hours").cast(pl.Float64)
    )
    return (
        rows.join(hours, on=["stage_id", "block_id"])
        .join(arriving, on=[*_BLOCK_KEYS, "hydro_id"], how="left")
        .with_columns(pl.col("upstream_m3s", "arriving_m3s").fill_null(0.0))
    )


def _prefilling_routed(
    flows: pl.LazyFrame,
    blocks: pl.LazyFrame,
    plants: Sequence[Mapping[str, object]],
) -> pl.LazyFrame:
    stage_ids = flows.select(pl.col("stage_id").unique()).collect().to_series()
    targets = (
        prefilling_targets(plants, stage_ids.to_list())
        .lazy()
        .drop_nulls("target_id")
        .select("stage_id", "hydro_id", pl.col("target_id").alias("target_hydro_id"))
    )
    return (
        blocks.join(targets, on=["stage_id", "hydro_id"])
        .group_by(*_BLOCK_KEYS, "target_hydro_id")
        .agg(
            (pl.col("local_inflow_m3s") + pl.col("upstream_m3s"))
            .sum()
            .alias("routed_m3s")
        )
        .rename({"target_hydro_id": "hydro_id"})
    )


def _stage_totals(blocks: pl.LazyFrame, routed: pl.LazyFrame) -> pl.LazyFrame:
    return (
        blocks.join(routed, on=[*_BLOCK_KEYS, "hydro_id"], how="left")
        .with_columns(
            (
                pl.col("local_inflow_m3s")
                + pl.col("arriving_m3s")
                + pl.col("routed_m3s").fill_null(0.0)
            ).alias("total_m3s")
        )
        .group_by("scenario_id", "stage_id", "hydro_id")
        .agg(
            (
                (pl.col("total_m3s") * pl.col("hours")).sum() / pl.col("hours").sum()
            ).alias("total_inflow_m3s"),
            pl.col("hours").sum().alias("stage_hours"),
        )
    )


def _released_hm3(
    blocks: pl.LazyFrame, shifted: pl.DataFrame, spans: pl.DataFrame
) -> pl.LazyFrame:
    released = blocks.group_by(
        "scenario_id",
        pl.col("stage_id").alias("release_stage_id"),
        pl.col("hydro_id").alias("upstream_id"),
    ).agg(
        ((pl.col("outflow_m3s") * pl.col("hours")).sum() / pl.col("hours").sum()).alias(
            "released_m3s"
        )
    )
    return (
        shifted.join(
            spans.rename(
                {
                    "stage_id": "release_stage_id",
                    "start_h": "release_start_h",
                    "end_h": "release_end_h",
                }
            ),
            how="cross",
        )
        .lazy()
        .join(released, on=["upstream_id", "release_stage_id"])
        .group_by("scenario_id", "stage_id", "hydro_id")
        .agg(
            (
                _overlap_hours(
                    pl.col("start_h"),
                    pl.col("end_h"),
                    pl.col("release_start_h"),
                    pl.col("release_end_h"),
                )
                * pl.col("released_m3s")
                * HM3_PER_M3S_HOUR
            )
            .sum()
            .alias("released_hm3")
        )
    )


def _past_release_hm3(
    shifted: pl.DataFrame,
    origin: date,
    past_defluences: Mapping[int, Sequence[Mapping[str, object]]],
) -> pl.LazyFrame:
    windows = pl.DataFrame(
        [
            (upstream_id, *_hours_span(origin, window), window["value_m3s"])
            for upstream_id, upstream_windows in past_defluences.items()
            for window in upstream_windows
        ],
        schema={
            "upstream_id": pl.Int32,
            "window_start_h": pl.Float64,
            "window_end_h": pl.Float64,
            "value_m3s": pl.Float64,
        },
        orient="row",
    )
    return (
        shifted.join(windows, on="upstream_id")
        .lazy()
        .group_by("stage_id", "hydro_id")
        .agg(
            (
                _overlap_hours(
                    pl.col("start_h"),
                    pl.col("end_h"),
                    pl.col("window_start_h"),
                    pl.col("window_end_h"),
                )
                * pl.col("value_m3s")
                * HM3_PER_M3S_HOUR
            )
            .sum()
            .alias("past_hm3")
        )
    )


def _with_travel_arrivals(
    totals: pl.LazyFrame,
    blocks: pl.LazyFrame,
    plants: Sequence[Mapping[str, object]],
    stages: Sequence[Mapping[str, object]],
    past_defluences: Mapping[int, Sequence[Mapping[str, object]]],
) -> pl.LazyFrame:
    origin = date.fromisoformat(str(stages[0]["start_date"]))
    spans = pl.DataFrame(
        [(stage["id"], *_hours_span(origin, stage)) for stage in stages],
        schema={"stage_id": pl.Int32, "start_h": pl.Float64, "end_h": pl.Float64},
        orient="row",
    )
    shifted = (
        pl.DataFrame(
            [
                (plant["id"], plant["downstream_id"], plant["travel_time_hours"])
                for plant in plants
                if plant.get("downstream_id") is not None and has_travel_time(plant)
            ],
            schema={
                "upstream_id": pl.Int32,
                "hydro_id": pl.Int32,
                "travel_hours": pl.Float64,
            },
            orient="row",
        )
        .join(spans, how="cross")
        .select(
            "upstream_id",
            "hydro_id",
            "stage_id",
            pl.col("start_h") - pl.col("travel_hours"),
            pl.col("end_h") - pl.col("travel_hours"),
        )
    )
    released_hm3 = _released_hm3(blocks, shifted, spans)
    past_hm3 = _past_release_hm3(shifted, origin, past_defluences)
    return (
        totals.join(
            released_hm3, on=["scenario_id", "stage_id", "hydro_id"], how="left"
        )
        .join(past_hm3, on=["stage_id", "hydro_id"], how="left")
        .with_columns(
            pl.col("total_inflow_m3s")
            + (
                pl.col("released_hm3").fill_null(0.0)
                + pl.col("past_hm3").fill_null(0.0)
            )
            / (pl.col("stage_hours") * HM3_PER_M3S_HOUR)
        )
        .drop("stage_hours", "released_hm3", "past_hm3")
    )


def written_total_inflow(
    flows: pl.LazyFrame, block_hours: pl.DataFrame
) -> pl.LazyFrame:
    """Each plant's total inflow per stage, in m³/s, as novomodelo writes it in
    ``inflow_m3s``: the mean over the blocks weighted by their hours.

    *flows* must have the stage row, which only files of 0.24.0 or later have; in
    older files ``inflow_m3s`` holds the incremental inflow (see
    :func:`plant_total_inflow`). *block_hours* is as in :func:`plant_total_inflow`.
    *flows* without ``inflow_m3s`` raise :class:`polars.exceptions.ColumnNotFoundError`.

    Returns:
        The columns and types of :func:`plant_total_inflow`.
    """
    return stage_level_rows(flows, "hydro_id", ["inflow_m3s"], block_hours).select(
        pl.col("scenario_id", "stage_id", "hydro_id").cast(pl.Int32),
        pl.col("inflow_m3s").cast(pl.Float64).alias("total_inflow_m3s"),
    )


def plant_total_inflow(
    flows: pl.LazyFrame,
    block_hours: pl.DataFrame,
    plants: Sequence[Mapping[str, object]],
    *,
    inflow_method: str,
    stages: Sequence[Mapping[str, object]] | None = None,
    past_defluences: Mapping[int, Sequence[Mapping[str, object]]] | None = None,
) -> pl.LazyFrame:
    """Each plant's total inflow per stage, in m³/s, derived from the simulated flows
    of a file older than 0.24.0, whose ``inflow_m3s`` holds the incremental inflow.
    A file with the stage row takes :func:`written_total_inflow`.

    Follows novomodelo's ``resolve_hydro_inflow``: the plant's incremental inflow,
    plus the non-negativity correction when *inflow_method* is in
    :data:`TRUNCATING_INFLOW_METHODS`, plus the diverted flow it receives, plus the
    outflow (turbined and spilled) of the plants whose ``downstream_id`` is this
    plant. A null or absent slack or diverted column reads 0. The value is the
    stage mean: the block totals, summed per block, weighted by their hours.

    *flows* are ``simulation/hydros`` rows; *block_hours* holds ``stage_id``,
    ``block_id`` and ``hours`` for every block of *flows*, and a row whose block
    it lacks drops out; *plants* are ``system/hydros.json`` entries. A plant that
    is pre-filling at a stage (see :func:`prefilling_targets`) passes its local
    inflow and the whole outflow of the plants above it, lagged or not, to the
    first plant below it that is not; that plant adds them to its own total, the
    pre-filling plant keeping its own. *flows* without ``incremental_inflow_m3s`` or
    ``outflow_m3s`` give an empty frame.

    A plant that receives the release of a plant with a travel time adds what
    arrives from it in the stage, given *stages* (``stages.json`` entries with ``id``,
    ``start_date`` and ``end_date``, end exclusive) and otherwise reads null. A stage's
    release is spread evenly over its dates and delayed by the travel time, so what
    arrives in a stage is what was released in its window shifted back by the travel
    time: each stage's release (its stage-mean ``outflow_m3s``, the same scenario's)
    prorated by the dates it overlaps with that window, plus the overlap of the
    windows of *past_defluences* (a releasing plant id to its windows, each with
    ``start_date``, ``end_date`` and ``value_m3s``) for the water released before
    the study; a plant without windows released nothing then. The volume converts
    to m³/s over the plant's stage hours. The in-transit output is not read: at the
    last stage novomodelo writes none and hands that release to the transit seed,
    so it would overstate the arrival there.

    Returns:
        One row per (scenario, stage, plant) of *flows*: ``scenario_id``,
        ``stage_id``, ``hydro_id`` (Int32) and ``total_inflow_m3s`` (Float64).
    """
    columns = set(flows.collect_schema().names())
    if not {"incremental_inflow_m3s", "outflow_m3s"} <= columns:
        return pl.LazyFrame(schema=_TOTAL_INFLOW_SCHEMA)
    _LOG.debug(
        "Deriving the total inflow of %d plants (inflow method %s).",
        len(plants),
        inflow_method,
    )

    rows = _local_flows(flows, columns, inflow_method)
    arcs = [
        (plant["id"], plant["downstream_id"], has_travel_time(plant))
        for plant in plants
        if plant.get("downstream_id") is not None
    ]
    blocks = _block_flows(rows, block_hours, _upstream_arrivals(rows, arcs))
    totals = _stage_totals(blocks, _prefilling_routed(flows, blocks, plants))
    if not stages:
        lagged_receivers = [down for _, down, lagged in arcs if lagged]
        return totals.with_columns(
            pl.when(pl.col("hydro_id").is_in(lagged_receivers))
            .then(pl.lit(None, dtype=pl.Float64))
            .otherwise(pl.col("total_inflow_m3s"))
            .alias("total_inflow_m3s")
        ).drop("stage_hours")
    return _with_travel_arrivals(totals, blocks, plants, stages, past_defluences or {})
