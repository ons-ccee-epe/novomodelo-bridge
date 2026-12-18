"""Reductions of the simulation output computed one batch of scenarios at a time,
so that the rows scanned at once are a batch's and not the whole run's."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import pairwise

import polars as pl

from novomodelo_bridge.dashboard.data import ScenarioRange

#: Rows of one entity that a batch of scenarios may scan. Read at each call, so
#: never bind it as a parameter default.
ROW_BUDGET = 120_000


def plan_scenario_batches(
    scenario_ids: Iterable[int], batch_size: int
) -> list[ScenarioRange]:
    """Consecutive ranges with *batch_size* of *scenario_ids* in each but the last.

    The first is open below and the last open above, so a scenario that an entity
    holds and *scenario_ids* lacks still falls in exactly one of them. One range,
    open on both sides, when *scenario_ids* is empty.
    """
    first_ids = sorted(set(scenario_ids))[::batch_size]
    return list(pairwise([None, *first_ids[1:], None]))


def reduce_in_scenario_batches(
    reduce_range: Callable[[ScenarioRange], pl.LazyFrame],
    scenario_ids: Iterable[int],
    *,
    rows_per_scenario: int,
    batch_size: int | None = None,
) -> pl.LazyFrame:
    """The rows *reduce_range* gives over every scenario, collected batch by batch
    and held in memory.

    *reduce_range* reduces the scans of one range of scenarios and keeps
    ``scenario_id`` among its keys. A statistic across scenarios belongs on the
    returned frame: inside *reduce_range* it would be the batch's, not the case's.

    Args:
        rows_per_scenario: Rows one scenario has in the largest entity
            *reduce_range* scans (stages x blocks x plants).
        batch_size: Scenarios per batch, in place of the number
            :data:`ROW_BUDGET` allows.
    """
    if batch_size is None:
        batch_size = max(1, ROW_BUDGET // max(1, rows_per_scenario))
    return pl.concat(
        [
            reduce_range(scenarios).collect(engine="streaming")
            for scenarios in plan_scenario_batches(scenario_ids, batch_size)
        ]
    ).lazy()
