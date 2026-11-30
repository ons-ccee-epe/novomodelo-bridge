"""Per-bus deficit-depth override table and curve rule shared by both conversion
tracks."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum, auto

import pyarrow as pa

from novomodelo_bridge.core.bound_schemas import BUS_DEFICIT_OVERRIDE_SCHEMA


@dataclass(frozen=True)
class BusDeficitCurve:
    """One bus's deficit segments with every depth already in MW.

    ``costs`` holds one cost per segment in segment order; only its length
    decides whether the bus qualifies. ``depths_mw`` is indexed
    ``[stage][block][segment]`` and every entry is ``float | None`` at every
    position, so a track's per-segment null handling passes through unchanged.
    """

    bus_id: int
    costs: tuple[float, ...]
    depths_mw: tuple[tuple[tuple[float | None, ...], ...], ...]


def bus_deficit_override_table(
    curves: Iterable[BusDeficitCurve], blocks_per_stage: Sequence[int]
) -> pa.Table | None:
    """Build ``constraints/penalty_overrides_bus_deficit.parquet``.

    One row per (bus with 2 or more segments, stage, block, segment), already
    ordered by (bus_id, stage_id, block_id, segment_index). *blocks_per_stage*
    gives the block count of each emitted stage and may differ between stages.
    A ``depths_mw`` shorter than *blocks_per_stage* raises ``IndexError``.

    Returns ``None`` when no curve qualifies.
    """
    qualifying = sorted(
        (curve for curve in curves if len(curve.costs) >= 2),
        key=lambda curve: curve.bus_id,
    )
    if not qualifying:
        return None

    bus_ids: list[int] = []
    stage_ids: list[int] = []
    block_ids: list[int] = []
    segment_indices: list[int] = []
    depths: list[float | None] = []
    for curve in qualifying:
        for stage, block_count in enumerate(blocks_per_stage):
            for block in range(block_count):
                for segment in range(len(curve.costs)):
                    bus_ids.append(curve.bus_id)
                    stage_ids.append(stage)
                    block_ids.append(block)
                    segment_indices.append(segment)
                    depths.append(curve.depths_mw[stage][block][segment])

    return pa.table(
        {
            "bus_id": pa.array(bus_ids, type=pa.int32()),
            "stage_id": pa.array(stage_ids, type=pa.int32()),
            "block_id": pa.array(block_ids, type=pa.int32()),
            "segment_index": pa.array(segment_indices, type=pa.int32()),
            "depth_mw": pa.array(depths, type=pa.float64()),
        },
        schema=BUS_DEFICIT_OVERRIDE_SCHEMA,
    )


class DeficitCurveDefect(Enum):
    """The rule a deficit curve breaks, one member per rule."""

    COST_NOT_POSITIVE = auto()
    DEPTH_ON_LAST = auto()
    COST_NOT_INCREASING = auto()
    DEPTH_MISSING = auto()
    DEPTH_NOT_FINITE = auto()
    DEPTH_NEGATIVE = auto()


@dataclass(frozen=True)
class DeficitCurveViolation:
    """The first rule a curve breaks.

    ``segment`` is 0-based. ``value`` is the offending cost or depth, ``None``
    for a missing depth. ``previous`` is the previous segment's cost for
    ``COST_NOT_INCREASING`` and ``None`` for every other kind.
    """

    kind: DeficitCurveDefect
    segment: int
    value: float | None
    previous: float | None


def deficit_curve_violation(
    costs: Sequence[float], depths: Sequence[float | None]
) -> DeficitCurveViolation | None:
    """The first rule a deficit curve breaks, or ``None``.

    The order is novomodelo's (``deficit_curve.rs::check_deficit_curve``), which
    reports one defect per curve. A NaN or infinite cost is no defect there, so
    ``math.isfinite`` must not be applied to *costs*. *costs* and *depths* have
    the same length, at least one, in segment order.
    """
    last = len(costs) - 1
    for segment, cost in enumerate(costs):
        if cost <= 0.0:
            return DeficitCurveViolation(
                DeficitCurveDefect.COST_NOT_POSITIVE, segment, cost, None
            )
    if (last_depth := depths[last]) is not None:
        return DeficitCurveViolation(
            DeficitCurveDefect.DEPTH_ON_LAST, last, last_depth, None
        )
    for segment in range(1, len(costs)):
        if costs[segment] <= costs[segment - 1]:
            return DeficitCurveViolation(
                DeficitCurveDefect.COST_NOT_INCREASING,
                segment,
                costs[segment],
                costs[segment - 1],
            )
    for segment, depth in enumerate(depths[:last]):
        if depth is None:
            return DeficitCurveViolation(
                DeficitCurveDefect.DEPTH_MISSING, segment, None, None
            )
        if not math.isfinite(depth):
            return DeficitCurveViolation(
                DeficitCurveDefect.DEPTH_NOT_FINITE, segment, depth, None
            )
        if depth < 0.0:
            return DeficitCurveViolation(
                DeficitCurveDefect.DEPTH_NEGATIVE, segment, depth, None
            )
    return None
