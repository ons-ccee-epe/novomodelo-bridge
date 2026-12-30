"""The baseline's percentile bands of a version comparison, on the candidate's ids.

A percentile frame holds one row per ``(entity_id, stage_id)`` and the columns
``<variable>_p10``, ``<variable>_p50`` and ``<variable>_p90``. The functions are
pure: they read no file and emit no Diagnostic.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import polars as pl

from novomodelo_bridge.comparators.version.alignment import AlignedPair

_NET_FLOW = "net_flow_mw"


def on_candidate_ids(frame: pl.DataFrame, pairs: Sequence[AlignedPair]) -> pl.DataFrame:
    """The paired entities' rows of a baseline *frame*, ``entity_id`` replaced by
    the candidate's id.

    An entity the candidate lacks has no id to be filed under, so its rows are
    dropped; the ``entity-one-sided`` finding names it.
    """
    if frame.is_empty():
        return frame
    candidate_ids = {pair.baseline_id: pair.candidate_id for pair in pairs}
    return frame.filter(pl.col("entity_id").is_in(list(candidate_ids))).with_columns(
        pl.col("entity_id").replace_strict(candidate_ids, return_dtype=pl.Int64)
    )


def in_candidate_direction(
    frame: pl.DataFrame, reversed_ids: Collection[int]
) -> pl.DataFrame:
    """A baseline line *frame* with the net flow of *reversed_ids* (baseline ids)
    read in the candidate's direction.

    Negating a flow exchanges its tails: the p10 of the reversed flow is the
    negated p90, not the negated p10.
    """
    if frame.is_empty() or not reversed_ids:
        return frame
    reversed_line = pl.col("entity_id").is_in(list(reversed_ids))
    negated_from = {"p10": "p90", "p50": "p50", "p90": "p10"}
    return frame.with_columns(
        pl.when(reversed_line)
        .then(-pl.col(f"{_NET_FLOW}_{source}"))
        .otherwise(pl.col(f"{_NET_FLOW}_{target}"))
        .alias(f"{_NET_FLOW}_{target}")
        for target, source in negated_from.items()
    )
