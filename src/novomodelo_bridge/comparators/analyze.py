"""Adapters mapping the comparison-engine output into the tidy dataset.

These are the ANALYZE-layer adapters. They turn the existing
``list[ResultComparison]`` + ``PercentileData`` value frames produced by
``results.py`` into the canonical tidy/long frame defined by
:data:`novomodelo_bridge.comparators.dataset.TIDY_SCHEMA`.

It runs BEHIND the existing report flow (strangler-fig): it calls no readers and
recomputes no diffs — it consumes the passed-in objects verbatim and never
mutates them. ``bus`` enrichment, constraint/convergence/productivity rows are
out of scope here and are added when their tabs migrate; this
adapter emits the sentinel ``bus = -1`` / ``block = -1`` for every row.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import polars as pl

from novomodelo_bridge.comparators.code_alignment import COMPARED, REFERENCE
from novomodelo_bridge.comparators.dataset import (
    SUMMARY_SCHEMA,
    TIDY_SCHEMA,
    ComparisonDataset,
    RenderInputs,
)
from novomodelo_bridge.comparators.fpha import (
    FPHA_GRID_SCHEMA,
    FPHA_METRICS_SCHEMA,
    FPHA_SPILL_SCHEMA,
    FPHA_SURFACE_SCHEMA,
    dense_grid,
    fit_grid_row,
    novomodelo_plane_arrays,
    novomodelo_source_planes,
)
from novomodelo_bridge.comparators.model import ResultComparison, build_results_summary
from novomodelo_bridge.core import agreement
from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
)
from novomodelo_bridge.novomodelo.readers import (
    SPLIT_PLANT_COLUMNS,
    SPLIT_PLANT_SUMMARY,
    hydro_home_bus,
    split_plant_row,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    import pandas as pd

    from novomodelo_bridge.comparators.code_alignment import Alignment, Side
    from novomodelo_bridge.comparators.fpha import PlantRange
    from novomodelo_bridge.comparators.model import PercentileData, SideValue

_LOG = logging.getLogger(__name__)

#: Sentinel for tidy integer columns that do not apply to results rows.
_SENTINEL: int = -1

#: Tidy ``source`` of a one-sided value; the reference side is ``newave`` on
#: every track.
_SIDE_SOURCE: dict[Side, str] = {REFERENCE: "newave", COMPARED: "novomodelo"}

#: Percentile column suffix -> tidy ``source`` literal.
_PCT_SUFFIX_TO_SOURCE: dict[str, str] = {
    "_p10": "p10",
    "_p50": "p50",
    "_p90": "p90",
}

#: Identifier columns expected on every percentile frame.
_PCT_ENTITY_COL: str = "entity_id"
_PCT_STAGE_COL: str = "stage_id"


class _FilterableFrame(Protocol):
    """The ``pl.DataFrame`` members :func:`plant_percentile_arrays` calls on the
    percentile frame."""

    def is_empty(self) -> bool: ...

    def filter(self, *predicates: pl.Expr) -> pl.DataFrame: ...


def tidy_from_results(results: Sequence[ResultComparison]) -> pl.DataFrame:
    """Map ``ResultComparison`` rows into tidy ``newave``/``novomodelo`` value rows.

    Each input row yields exactly two tidy rows: one ``source="newave"`` with
    ``value = r.newave_value`` and one ``source="novomodelo"`` with
    ``value = r.novomodelo_value``. Both carry ``entity_id = r.novomodelo_id``,
    ``entity_name = r.entity_name``, ``stage = r.stage``,
    ``variable = r.variable``, and the sentinels ``bus = -1`` / ``block = -1``.

    Args:
        results: The result comparisons to map; consumed verbatim.

    Returns:
        A frame conforming exactly (columns, order, dtypes) to
        :data:`TIDY_SCHEMA`, with ``2 * len(results)`` rows.
    """
    return _tidy_newave_novomodelo_pair(results)


def tidy_percentiles_from_percentile_data(pct: PercentileData) -> pl.DataFrame:
    """Map ``PercentileData`` percentile frames into tidy ``p10``/``p50``/``p90`` rows.

    Scans ``pct.hydro``, ``pct.thermal``, ``pct.bus`` and ``pct.line``. For each
    non-empty frame it detects ``{var}_p10``/``{var}_p50``/``{var}_p90`` column
    triplets and unpivots them into long rows, mapping the suffix to the tidy
    ``source`` (``p10``/``p50``/``p90``), ``entity_id`` from the frame's
    ``entity_id`` column, ``stage`` from ``stage_id``, ``variable`` from the
    stripped column stem, ``entity_name = ""``, ``bus = -1``, ``block = -1`` and
    ``entity_type`` per source frame.

    A frame missing the ``entity_id`` or ``stage_id`` column contributes no rows
    (it is logged at DEBUG and skipped — never raises). Empty frames are skipped.

    Args:
        pct: The percentile data; its frames are read but not mutated.

    Returns:
        A frame conforming exactly to :data:`TIDY_SCHEMA` (empty when no
        percentile triplet is found).
    """
    frames_by_type: list[tuple[str, pl.DataFrame]] = [
        ("hydro", pct.hydro),
        ("thermal", pct.thermal),
        ("bus", pct.bus),
        ("line", pct.line),
    ]

    parts: list[pl.DataFrame] = []
    for entity_type, frame in frames_by_type:
        part = _tidy_one_percentile_frame(entity_type, frame)
        if part is not None and part.height > 0:
            parts.append(part)

    if not parts:
        return pl.DataFrame(schema=TIDY_SCHEMA)

    return _conform(pl.concat(parts, how="vertical"))


def tidy_from_one_sided(one_sided: Sequence[SideValue]) -> pl.DataFrame:
    """One tidy row per value, under the ``source`` of the side that has it.

    ``bus`` takes the sentinel as the results rows do, not ``SideValue.bus``.
    """
    sentinel = [_SENTINEL] * len(one_sided)
    return _conform(
        pl.DataFrame(
            {
                "entity_type": [v.entity_type for v in one_sided],
                "entity_id": [v.entity_id for v in one_sided],
                "entity_name": [v.entity_name for v in one_sided],
                "bus": sentinel,
                "stage": [v.stage for v in one_sided],
                "block": sentinel,
                "variable": [v.variable for v in one_sided],
                "source": [_SIDE_SOURCE[v.side] for v in one_sided],
                "value": [v.value for v in one_sided],
            },
            schema=TIDY_SCHEMA,
        )
    )


def tidy_results_dataset(
    results: Sequence[ResultComparison],
    pct: PercentileData,
    one_sided: Sequence[SideValue] = (),
) -> pl.DataFrame:
    """Build the full tidy frame for the results subcommand.

    Vertically concatenates :func:`tidy_from_results`,
    :func:`tidy_percentiles_from_percentile_data` and
    :func:`tidy_from_one_sided` into a single frame conforming exactly to
    :data:`TIDY_SCHEMA`. The percentile rows of an entity whose variable
    *results* carry under one of
    :data:`~novomodelo_bridge.core.agreement.UNJUDGED_VARIANTS` take that
    variant too.

    Args:
        results: The result comparisons (``newave``/``novomodelo`` rows).
        pct: The percentile data (``p10``/``p50``/``p90`` rows).
        one_sided: The values of the entities only one side has.

    Returns:
        A frame conforming exactly to :data:`TIDY_SCHEMA`.
    """
    result_rows = tidy_from_results(results)
    pct_rows = tidy_percentiles_from_percentile_data(pct)
    for judged, variants in agreement.UNJUDGED_VARIANTS.items():
        for variant in variants:
            moved = sorted(
                {
                    (r.entity_type, r.novomodelo_id)
                    for r in results
                    if r.variable == variant
                }
            )
            if not moved:
                continue
            pct_rows = pct_rows.with_columns(
                pl.when(
                    (pl.col("variable") == judged)
                    & pl.struct("entity_type", "entity_id").is_in(
                        [{"entity_type": t, "entity_id": i} for t, i in moved]
                    )
                )
                .then(pl.lit(variant))
                .otherwise(pl.col("variable"))
                .alias("variable")
            )
    one_sided_rows = tidy_from_one_sided(one_sided)
    return _conform(pl.concat([result_rows, pct_rows, one_sided_rows], how="vertical"))


def summary_frame_from_results(
    results: Sequence[ResultComparison],
    tolerance: float,
    masked_hydro: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Project the existing summary into a ``SUMMARY_SCHEMA`` frame.

    Calls the canonical :func:`novomodelo_bridge.comparators.model.build_results_summary`
    and turns its ``by_variable`` mapping into one row per
    ``(entity_type, variable)``. The numbers are carried verbatim from that
    summary — no statistic is recomputed here, so console and HTML aggregates
    derive from the same analysis.

    Args:
        results: The result comparisons to summarize; consumed verbatim.
        tolerance: Relative tolerance forwarded to ``build_results_summary``
            for the within-tolerance match rate and the gap band.
        masked_hydro: The hydro rows averaged over the points that are not
            ties (:func:`with_masked_hydro_rows`). Each hydro variable they
            carry takes, as ``gap_excl_ties``, the gap of the same summary
            built with them in place of its rows.

    Returns:
        A frame conforming exactly (columns, order, dtypes) to
        :data:`SUMMARY_SCHEMA`. Empty ``results`` yields a 0-row frame.
    """
    if not results:
        return pl.DataFrame(schema=SUMMARY_SCHEMA)

    summary = build_results_summary(list(results), tolerance)
    excl_ties: dict[tuple[str, str], float | None] = {}
    if masked_hydro is not None and not masked_hydro.is_empty():
        covered = set(masked_hydro["variable"].unique().to_list())
        masked_summary = build_results_summary(
            with_masked_hydro_rows(results, masked_hydro), tolerance
        )
        excl_ties = {
            key: stats.gap
            for key, stats in masked_summary.by_variable.items()
            if key[0] == "hydro" and key[1] in covered
        }

    entity_types: list[str] = []
    variables: list[str] = []
    counts: list[int] = []
    gaps: list[float | None] = []
    gaps_excl_ties: list[float | None] = []
    bands: list[str] = []
    mean_abs_diff: list[float] = []
    max_abs_diff: list[float] = []
    mean_smape: list[float] = []
    max_smape: list[float] = []
    within_tol_rate: list[float] = []
    correlation: list[float | None] = []

    for (entity_type, variable), stats in summary.by_variable.items():
        entity_types.append(entity_type)
        variables.append(variable)
        counts.append(stats.count)
        gaps.append(stats.gap)
        gaps_excl_ties.append(excl_ties.get((entity_type, variable)))
        bands.append(stats.band.value)
        mean_abs_diff.append(stats.mean_abs_diff)
        max_abs_diff.append(stats.max_abs_diff)
        mean_smape.append(stats.mean_smape)
        max_smape.append(stats.max_smape)
        within_tol_rate.append(stats.within_tol_rate)
        correlation.append(stats.correlation)

    frame = pl.DataFrame(
        {
            "entity_type": entity_types,
            "variable": variables,
            "count": counts,
            "gap": gaps,
            "gap_excl_ties": gaps_excl_ties,
            "band": bands,
            "mean_abs_diff": mean_abs_diff,
            "max_abs_diff": max_abs_diff,
            "mean_smape": mean_smape,
            "max_smape": max_smape,
            "within_tol_rate": within_tol_rate,
            "correlation": correlation,
        },
        schema=SUMMARY_SCHEMA,
    )

    return _conform_summary(frame)


def top_divergences_from_results(
    results: Sequence[ResultComparison],
    n: int = 20,
) -> list[dict[str, object]]:
    """Return the ``n`` comparisons with the largest ``abs_diff`` as dicts.

    Sorted by descending ``abs_diff``, with ties broken by ``entity_name`` then
    ``variable`` so the order is deterministic. Each row is projected into an
    explicit dict literal (``ResultComparison`` is frozen, so attributes are read
    directly) carrying only the divergence-relevant fields.

    Args:
        results: The result comparisons to rank; consumed verbatim.
        n: The maximum number of rows to return.

    Returns:
        A list of at most ``n`` dicts, each with keys ``entity_type``,
        ``entity_name``, ``novomodelo_id``, ``stage``, ``variable``, ``newave_value``,
        ``novomodelo_value``, ``abs_diff``, ``rel_diff``. Empty ``results`` yields
        ``[]``.
    """
    if not results:
        return []

    ordered = sorted(
        results,
        key=lambda r: (-r.abs_diff, r.entity_name, r.variable),
    )

    return [
        {
            "entity_type": r.entity_type,
            "entity_name": r.entity_name,
            "novomodelo_id": r.novomodelo_id,
            "stage": r.stage,
            "variable": r.variable,
            "newave_value": r.newave_value,
            "novomodelo_value": r.novomodelo_value,
            "abs_diff": r.abs_diff,
            "rel_diff": r.rel_diff,
        }
        for r in ordered[:n]
    ]


def results_footer_counts(
    results: Sequence[ResultComparison],
) -> dict[str, object]:
    """Compute the results-summary footer counts as JSON-native metadata.

    Mirrors the footer of
    :func:`novomodelo_bridge.ui.compare_summary.print_results_summary_from_dataset`,
    which prints
    ``summary.total`` and the per-entity-type comparison counts. The counts are
    derived here inline (one increment per comparison row) so the console footer
    can be rendered from the dataset metadata without reaching back into
    ``results.py`` and without recomputing any statistic.

    Args:
        results: The result comparisons; consumed verbatim (one count each).

    Returns:
        A JSON-native dict with keys ``"total"`` (the comparison count) and
        ``"by_entity_type"`` (a ``dict[str, int]`` mapping ``entity_type`` to the
        number of comparisons of that type).
    """
    by_entity_type: dict[str, int] = {}
    for r in results:
        by_entity_type[r.entity_type] = by_entity_type.get(r.entity_type, 0) + 1

    return {
        "total": len(results),
        "by_entity_type": by_entity_type,
    }


def build_results_dataset(
    results: Sequence[ResultComparison],
    pct: PercentileData,
    tolerance: float,
    *,
    one_sided: Sequence[SideValue] = (),
    unmatched: Sequence[SideValue] = (),
) -> ComparisonDataset:
    """Assemble the full canonical dataset for the results subcommand.

    Combines the tidy frame from :func:`tidy_results_dataset`, the summary
    frame from :func:`summary_frame_from_results`, a ``metadata`` dict
    carrying provenance not read by the HTML report (top divergences, footer
    counts, hydro names), and the typed
    :class:`~novomodelo_bridge.comparators.dataset.RenderInputs` the report reads
    (the raw ``results`` list plus every non-tidy artifact drained from
    ``pct``). Both the NEWAVE track (this function) and the DECOMP track
    (``decomp.results.build_decomp_dataset``, which calls this function with
    its own populated ``pct``) construct ``render`` through this single
    shared path, so the two tracks can never drift apart on the render
    surface. Validates before returning.

    Args:
        results: The result comparisons (``newave``/``novomodelo`` rows + summary).
        pct: The percentile data (``p10``/``p50``/``p90`` rows + carry-over).
        tolerance: Relative tolerance forwarded to the summary builder.
        one_sided: The values of the entities only one side has. They reach the
            tidy frame and ``render``; the summary and ``metadata`` are computed
            from *results* alone.
        unmatched: The values of paired entities that one side lacks, and of
            the plants DECOMP does not operate. They reach ``render`` alone,
            where the aggregate charts add them to their side.

    Returns:
        A validated :class:`ComparisonDataset` whose ``metadata`` holds
        ``top_divergences`` and ``footer_counts`` (the ``total`` /
        ``by_entity_type`` needed to render the console footer
        byte-identically) plus ``nw_hydro_names`` and the ``tolerance`` the
        summary bands were judged with, and whose ``render`` holds
        every report-facing input (``nw_costs``, ``novomodelo_costs``,
        ``nw_bus_names`` among them).

    Raises:
        ValueError: If an ``(entity_type, id)`` is in both *results* and
            *one_sided*.
        SchemaError: If the assembled dataset fails :meth:`validate`.
    """
    paired = {(r.entity_type, r.novomodelo_id) for r in results}
    for value in one_sided:
        if (value.entity_type, value.entity_id) in paired:
            msg = (
                f"{value.entity_type} {value.entity_id} is both paired and on one side"
            )
            raise ValueError(msg)

    tidy = tidy_results_dataset(results, pct, one_sided)
    summary = summary_frame_from_results(results, tolerance, pct.hydro_masked)
    metadata: dict[str, object] = {
        "top_divergences": top_divergences_from_results(results),
        "footer_counts": results_footer_counts(results),
        "nw_hydro_names": pct.nw_hydro_names,
        "tolerance": tolerance,
    }
    render = RenderInputs(
        # Raw comparison rows, threaded for the chart functions that still
        # take ``list[ResultComparison]`` directly.
        results=list(results),
        one_sided=list(one_sided),
        unmatched=list(unmatched),
        nw_costs=pct.nw_costs,
        novomodelo_costs=pct.novomodelo_costs,
        gnl_delivered=pct.gnl_delivered,
        nw_bus_names=pct.nw_bus_names,
        # --- Overview/System/Energy-Balance/Network tab inputs ---
        nw_sin=pct.nw_sin,
        novomodelo_stage_costs=pct.novomodelo_stage_costs,
        nw_offset=pct.nw_offset,
        nw_convergence=pct.nw_convergence,
        novomodelo_convergence=pct.novomodelo_convergence,
        bus=pct.bus,
        nw_market=pct.nw_market,
        bus_aggregates=pct.bus_aggregates,
        novomodelo_bus_meta=pct.novomodelo_bus_meta,
        nw_net_load=pct.nw_net_load,
        novomodelo_hydro_means=pct.novomodelo_hydro_means,
        hydro=pct.hydro,
        line=pct.line,
        line_bounds=pct.line_bounds,
        line_meta=pct.line_meta,
        # --- Hydro Operation / Hydro Details tab inputs ---
        novomodelo_hydro_meta=pct.novomodelo_hydro_meta,
        nw_hydro_slacks=pct.nw_hydro_slacks,
        novomodelo_hydro_bounds=pct.novomodelo_hydro_bounds,
        # --- Thermal Operation / Thermal Details / Productivity ---
        thermal=pct.thermal,
        novomodelo_thermal_means=pct.novomodelo_thermal_means,
        novomodelo_thermal_bounds=pct.novomodelo_thermal_bounds,
        productivity_detail=pct.productivity_detail,
        # Per-(plant, stage) realized productivity, derived from the result rows
        # here in the analyze layer so the chart consumes a frame, not raw rows.
        productivity_per_stage=productivity_per_stage_frame(results),
        # --- Production-function (FPHA) comparison --- ``pct.fpha_metrics``/
        # ``fpha_surface``/``fpha_spill`` are ``None`` for constant-productivity
        # cases; ``RenderInputs`` has no ``None`` frame state, so a miss
        # coerces to the field's own empty-frame default.
        fpha_metrics=pct.fpha_metrics
        if pct.fpha_metrics is not None
        else pl.DataFrame(),
        fpha_surface=pct.fpha_surface
        if pct.fpha_surface is not None
        else pl.DataFrame(),
        fpha_spill=pct.fpha_spill if pct.fpha_spill is not None else pl.DataFrame(),
        fpha_split=pct.fpha_split,
        fpha_fit_inputs=pct.fpha_fit_inputs,
        fpha_slices=pct.fpha_slices,
        tie_share=pct.tie_share,
        hydro_masked=pct.hydro_masked,
        # --- Constraints / Performance tab inputs ---
        gc_constraints=pct.gc_constraints,
        gc_bounds=pct.gc_bounds,
        gc_lhs_newave=pct.gc_lhs_newave,
        gc_lhs_novomodelo=pct.gc_lhs_novomodelo,
        nw_max_stage=pct.nw_max_stage,
        nw_tim_iterations=pct.nw_tim_iterations,
        nw_tim_stages=pct.nw_tim_stages,
        novomodelo_training_seconds=pct.novomodelo_training_seconds,
        novomodelo_iteration_timing=pct.novomodelo_iteration_timing,
    )

    dataset = ComparisonDataset(
        tidy=tidy, summary=summary, metadata=metadata, render=render
    )
    dataset.validate()
    return dataset


def _conform_summary(frame: pl.DataFrame) -> pl.DataFrame:
    """Select and cast ``frame`` to exactly the :data:`SUMMARY_SCHEMA` contract.

    Mirrors :func:`_conform` for the summary frame: guarantees column presence,
    order, and dtypes (notably ``correlation`` as nullable ``Float64``) so the
    result passes :meth:`ComparisonDataset.validate`.

    Args:
        frame: A frame carrying (at least) the summary columns.

    Returns:
        The frame with exactly the :data:`SUMMARY_SCHEMA` columns in order and
        the schema dtypes.
    """
    return frame.select(list(SUMMARY_SCHEMA)).cast(
        {col: dtype() for col, dtype in SUMMARY_SCHEMA.items()}
    )


def aggregate_percentile_band(
    pct_df: pl.DataFrame | None,
    variable: str,
    stages: list[int],
) -> tuple[list[float | None], list[float | None]]:
    """Sum ``{variable}_p10``/``{variable}_p90`` per stage into aligned lists.

    Pure numeric core of ``charts._aggregate_percentile_traces``: it produces the
    two per-stage envelope lists (p10, p90) the chart draws as a band, but emits
    no traces. Percentiles are summed across every entity of the frame per
    ``stage_id``, then read back aligned to the explicit ``stages`` axis. A
    stage the frame has no row for yields ``None``, not zero.

    Args:
        pct_df: A per-entity percentile frame with ``entity_id``, ``stage_id``
            and ``{var}_p10``/``{var}_p90`` columns, or ``None``.
        variable: The variable stem whose ``_p10``/``_p90`` columns are summed.
        stages: The explicit, caller-sorted stage axis the lists align to.

    Returns:
        A ``(p10, p90)`` tuple of per-stage lists, each ``len(stages)``
        long. Returns ``([], [])`` when ``pct_df`` is ``None``/empty or either
        ``{variable}_p10``/``{variable}_p90`` column is absent.
    """
    if pct_df is None or pct_df.is_empty():
        return [], []

    p10_col = f"{variable}_p10"
    p90_col = f"{variable}_p90"
    if p10_col not in pct_df.columns or p90_col not in pct_df.columns:
        return [], []

    agg = pct_df.group_by("stage_id").agg(pl.col(p10_col).sum(), pl.col(p90_col).sum())
    lookup = {
        int(r["stage_id"]): (float(r[p10_col]), float(r[p90_col]))
        for r in agg.iter_rows(named=True)
    }

    p10, p90 = ([lookup[s][q] if s in lookup else None for s in stages] for q in (0, 1))
    return p10, p90


def per_stage_sum_from_results(
    results: Sequence[ResultComparison],
    entity_type: str,
    variable: str,
    one_sided: Sequence[SideValue] = (),
) -> tuple[dict[int, float], dict[int, float]]:
    """Sum every entity of each side per stage, for one entity type (and variable).

    A pair in ``results`` adds to both sides, a value in ``one_sided`` to the
    side that has it.

    Args:
        results: The comparison rows.
        entity_type: The ``entity_type`` to keep (e.g. ``"hydro"``,
            ``"thermal"``, ``"bus"``).
        variable: The ``variable`` to keep, or ``""`` to match every variable
            of the entity type.
        one_sided: The values of the entities only one side has.

    Returns:
        ``(nw_by_stage, cb_by_stage)``, the reference sums first. Empty when
        nothing matches.
    """
    nw_by_stage: dict[int, float] = {}
    cb_by_stage: dict[int, float] = {}
    for r in results:
        if r.entity_type == entity_type and variable in ("", r.variable):
            nw_by_stage[r.stage] = nw_by_stage.get(r.stage, 0.0) + r.newave_value
            cb_by_stage[r.stage] = cb_by_stage.get(r.stage, 0.0) + r.novomodelo_value

    by_side = {REFERENCE: nw_by_stage, COMPARED: cb_by_stage}
    for v in one_sided:
        if v.entity_type == entity_type and variable in ("", v.variable):
            sums = by_side[v.side]
            sums[v.stage] = sums.get(v.stage, 0.0) + v.value
    return nw_by_stage, cb_by_stage


def per_stage_sum_from_frame(
    df: pl.DataFrame | None,
    variable: str,
) -> dict[int, float]:
    """Sum ``variable`` across every entity per ``stage_id``.

    Pure numeric core of the frame-sourced aggregate charts: it collapses a
    per-``(entity_id, stage_id)`` frame into a per-stage SIN total. Returns an
    empty dict when the frame is missing/empty or the column is absent — never
    raises.

    Args:
        df: A per-entity frame with ``entity_id``, ``stage_id`` and the
            ``variable`` column, or ``None``.
        variable: The column to sum.

    Returns:
        A ``{stage_id: sum}`` dict (sorted by ``stage_id``). Empty when ``df``
        is ``None``/empty or ``variable`` is not a column of ``df``.
    """
    if df is None or df.is_empty() or variable not in df.columns:
        return {}
    agg = (
        df.group_by("stage_id").agg(pl.col(variable).sum().alias("v")).sort("stage_id")
    )
    return {int(r["stage_id"]): float(r["v"]) for r in agg.iter_rows(named=True)}


#: Fictitious bus names skipped by the per-bus roll-up (mirrors the charts package).
_FICTITIOUS_BUSES: frozenset[str] = frozenset({"NOFICT1", "NOFICT2", "NOFICT3"})


class _BusNameLookupCache:
    """Single-slot memo for :func:`_bus_name_lookups`, keyed by object identity.

    ``report_builder.py`` threads the SAME ``hydro_meta``/``bus_meta`` pair
    into up to 11 per-bus chart calls per comparison run (one per chart
    variable: 6 ``hydro_per_bus_chart`` + 5 ``hydro_slack_per_bus_chart``
    calls); each resolves every plant's bus via :func:`_bus_name_lookups`,
    which -- for an ambiguous or empty-map condition -- emits a
    :class:`~novomodelo_bridge.core.diagnostics.Diagnostic`. Compare has no diagnostics
    de-dup sink, so without this cache the identical warning logs ~11x for
    one condition.

    The cache key is the actual ``(hydro_meta, bus_meta)`` object pair, not
    just their ``id()``: holding a strong reference keeps the cached objects
    alive, so a stale ``id()`` can never alias a different, later-allocated
    dict -- Python cannot reuse the memory address of an object this cache
    still references. A later call with a genuinely different pair (a new
    comparison run) simply evicts the single slot and recomputes+re-emits,
    so the diagnostic still fires once per run, not once ever.
    """

    def __init__(self) -> None:
        self.meta: (
            tuple[dict[int, dict[str, object]], dict[int, dict[str, object]]] | None
        ) = None
        self.result: tuple[dict[int, str], dict[int, int]] | None = None


_lookup_cache = _BusNameLookupCache()


def _bus_name_lookups(
    hydro_meta: dict[int, dict[str, object]],
    bus_meta: dict[int, dict[str, object]],
) -> tuple[dict[int, str], dict[int, int]]:
    """Build the ``bus_id -> name`` and ``plant -> bus_id`` lookups.

    Shared helper for the per-bus roll-up. ``bus_id_to_name`` maps each bus id
    to ``bus_meta[bid]["name"]`` (fallback ``str(bid)``).

    ``hydro_to_bus`` maps each plant id to its home bus
    (``novomodelo_readers.hydro_home_bus``), from ``hydro_meta[hid]["bus_ids"]``
    -- the buses the ``simulation/hydro_bus_generation`` partition records the
    plant at, merged onto the plant-physics ``hydro_meta`` by the
    results-comparison orchestrator -- and the ``bus_meta[bid]["has_load"]``
    flags. A plant split across buses, such as Itaipu's 60 Hz half on the
    transshipment bus, has its home at the one bus with load, where the
    source model reports the whole plant.

    A plant with no recorded bus (``"bus_ids"`` absent or empty) is skipped.
    A split plant with no home (none or several of its buses have load) is
    neither collapsed onto an arbitrary bus nor added to each, which would
    drop one bus's share or double-count the plant. It is left out of
    ``hydro_to_bus`` with a :class:`~novomodelo_bridge.core.diagnostics.Diagnostic`
    naming it. If that leaves ``hydro_to_bus`` empty despite a non-empty
    ``hydro_meta``, a second diagnostic flags the map itself as unusable.

    Repeated calls with the identical ``(hydro_meta, bus_meta)`` object pair
    hit :data:`_lookup_cache` and do not re-emit (see that class's docstring).

    Args:
        hydro_meta: Per-plant metadata; read-only. The bus label, when
            present, lives under the ``"bus_ids"`` key as a set of bus ids.
        bus_meta: Per-bus metadata carrying ``name`` and ``has_load``;
            read-only.

    Returns:
        ``(bus_id_to_name, hydro_to_bus)``.
    """
    cached_meta = _lookup_cache.meta
    if (
        cached_meta is not None
        and cached_meta[0] is hydro_meta
        and cached_meta[1] is bus_meta
        and _lookup_cache.result is not None
    ):
        return _lookup_cache.result

    bus_id_to_name: dict[int, str] = {
        bid: cast("str", meta.get("name", str(bid))) for bid, meta in bus_meta.items()
    }

    load_bus_ids = frozenset(
        bid for bid, meta in bus_meta.items() if meta.get("has_load")
    )
    hydro_to_bus: dict[int, int] = {}
    split_rows: list[list[object]] = []
    for hid, meta in hydro_meta.items():
        raw_bus_ids = meta.get("bus_ids")
        if not raw_bus_ids:
            continue
        bus_ids = {int(b) for b in cast("Iterable[int]", raw_bus_ids)}
        home = hydro_home_bus(bus_ids, load_bus_ids)
        if home is None:
            name = cast("str", meta.get("name", str(hid)))
            split_rows.append(split_plant_row(hid, name, bus_ids, load_bus_ids))
            continue
        hydro_to_bus[hid] = home

    if split_rows:
        emit(
            Diagnostic(
                code="hydro-multi-bus-ambiguous",
                severity=Severity.WARNING,
                category="Compare data",
                title=f"Hydro plants spanning several buses ({len(split_rows)})",
                summary=(
                    f"{SPLIT_PLANT_SUMMARY} The comparison leaves them out of "
                    "the per-bus hydro charts."
                ),
                table=DiagnosticTable(
                    columns=SPLIT_PLANT_COLUMNS,
                    rows=split_rows,
                    justify=["right", "left", "left", "right"],
                ),
            ),
            logger=_LOG,
        )

    if hydro_meta and not hydro_to_bus:
        emit(
            Diagnostic(
                code="hydro-to-bus-map-empty",
                severity=Severity.WARNING,
                category="Compare data",
                title="No hydro plant mapped to a bus",
                summary=(
                    "No hydro plant of the case resolves to a single bus in "
                    "the run output's simulation/hydro_bus_generation files, "
                    "so the per-bus hydro charts are empty."
                ),
            ),
            logger=_LOG,
        )

    _lookup_cache.meta = (hydro_meta, bus_meta)
    _lookup_cache.result = (bus_id_to_name, hydro_to_bus)
    return bus_id_to_name, hydro_to_bus


def _renumbered_buses(
    bus_id_to_name: Mapping[int, str], one_sided: Sequence[SideValue]
) -> frozenset[int]:
    """The buses only one side has whose name another bus holds, such as a
    renumbered bus: they get no panel."""
    lone = {v.entity_id: v.entity_name for v in one_sided if v.entity_type == "bus"}
    names = {**lone, **bus_id_to_name}
    holders = Counter(name.upper() for name in names.values())
    return frozenset(code for code in lone if holders[names[code].upper()] > 1)


def per_bus_sums_from_results(
    results: Sequence[ResultComparison],
    variable: str,
    hydro_meta: dict[int, dict[str, object]],
    bus_meta: dict[int, dict[str, object]],
    one_sided: Sequence[SideValue] = (),
    unmatched: Sequence[SideValue] = (),
) -> dict[str, dict[str, object]]:
    """Roll hydro ``ResultComparison`` rows up to per-(bus, stage) sums.

    Pure numeric core of the per-bus accumulation in
    ``charts.hydro_per_bus_chart``. Rows are filtered to
    ``entity_type == "hydro"`` and ``variable``; each plant is mapped to its
    owning bus via ``hydro_meta[novomodelo_id]["bus_ids"]`` (see
    :func:`_bus_name_lookups` -- plants with no resolvable single bus,
    including genuinely multi-bus plants, are skipped and diagnosed there),
    the bus name is resolved via ``bus_meta[bus_id]["name"]`` (fallback
    ``str(bus_id)``) and upper-cased, and the fictitious buses ``NOFICT1/2/3``
    are dropped. Surviving rows accumulate ``newave_value`` / ``novomodelo_value``
    into their ``(bus, stage)`` bucket and add ``novomodelo_id`` to the bus's id
    set. A bus only one side has whose name another bus holds gets no entry
    (:func:`_renumbered_buses`).

    Args:
        results: The comparison rows; consumed verbatim (read-only).
        variable: The ``variable`` to keep.
        hydro_meta: Per-plant metadata; read-only. The bus label, when
            present, lives under the ``"bus_ids"`` key (see
            :func:`_bus_name_lookups`).
        bus_meta: Per-bus metadata carrying ``name`` and ``has_load``;
            read-only.
        one_sided: The values of the plants only one side has. Each adds to
            its own side at ``SideValue.bus``, not at a ``hydro_meta`` bus,
            which only the compared side has; one with no bus is left out. The
            values of the buses only one side has tell which get no entry.
        unmatched: The values of paired plants that one side lacks, and of the
            plants DECOMP does not operate. Each adds to its side at the plant's
            ``hydro_meta`` bus, as the pair's rows.

    Returns:
        A dict keyed by upper-cased ``bus_name``; each value is a dict with
        ``"nw"`` (``dict[int, float]``), ``"cb"`` (``dict[int, float]``) and
        ``"ids"`` (``set[int]``). A side with no value at a bus has an empty
        dict. Empty when no row maps to a non-fictitious bus.
    """
    bus_id_to_name, hydro_to_bus = _bus_name_lookups(hydro_meta, bus_meta)

    no_panel = _renumbered_buses(bus_id_to_name, one_sided)

    # (bus, plant, stage, side, value)
    rows = [
        (hydro_to_bus.get(r.novomodelo_id), r.novomodelo_id, r.stage, side, value)
        for r in results
        if r.entity_type == "hydro" and r.variable == variable
        for side, value in (
            (REFERENCE, r.newave_value),
            (COMPARED, r.novomodelo_value),
        )
    ]
    rows += [
        (v.bus, v.entity_id, v.stage, v.side, v.value)
        for v in one_sided
        if v.entity_type == "hydro" and v.variable == variable
    ]
    rows += [
        (hydro_to_bus.get(v.entity_id), v.entity_id, v.stage, v.side, v.value)
        for v in unmatched
        if v.entity_type == "hydro" and v.variable == variable
    ]

    per_side: dict[str, dict[str, dict[int, float]]] = {REFERENCE: {}, COMPARED: {}}
    per_bus_ids: dict[str, set[int]] = {}
    for bus_id, entity_id, stage, side, value in rows:
        if bus_id is None or bus_id in no_panel:
            continue
        bus_name = bus_id_to_name.get(bus_id, str(bus_id)).upper()
        if bus_name in _FICTITIOUS_BUSES:
            continue
        stage_sums = per_side[side].setdefault(bus_name, {})
        stage_sums[stage] = stage_sums.get(stage, 0.0) + value
        per_bus_ids.setdefault(bus_name, set()).add(entity_id)

    return {
        bus_name: {
            "nw": per_side[REFERENCE].get(bus_name, {}),
            "cb": per_side[COMPARED].get(bus_name, {}),
            "ids": ids,
        }
        for bus_name, ids in per_bus_ids.items()
    }


def per_bus_sums_from_frame(
    df: pl.DataFrame | None,
    variable: str,
    hydro_meta: dict[int, dict[str, object]],
    bus_meta: dict[int, dict[str, object]],
    one_sided: Sequence[SideValue] = (),
) -> dict[str, dict[str, object]]:
    """Roll a per-(entity_id, stage_id) frame up to per-(bus, stage) sums.

    Pure numeric core of the ``_per_bus_from_frame`` closure in
    ``charts.hydro_slack_per_bus_chart``. Used for the
    slack variables that are sourced from per-entity frames rather than
    ``ResultComparison`` rows. Each entity is mapped to its owning bus (same
    resolution / fictitious-skip as :func:`per_bus_sums_from_results`), and the
    ``variable`` value is summed per ``(bus, stage)``. Rows whose ``variable``
    value is ``None`` contribute nothing.

    Args:
        df: A per-entity frame with ``entity_id``, ``stage_id`` and the
            ``variable`` column, or ``None``.
        variable: The column to sum.
        hydro_meta: Per-plant metadata; read-only. The bus label, when
            present, lives under the ``"bus_ids"`` key (see
            :func:`_bus_name_lookups`).
        bus_meta: Per-bus metadata carrying ``name`` and ``has_load``;
            read-only.
        one_sided: The one-sided values of the side *df* holds, and those of
            the buses of either side. A plant's value with a bus replaces that
            plant's row of *df* for that stage, so a plant in both counts once,
            at ``SideValue.bus``. A bus only one side has whose name another
            bus holds gets no entry (:func:`_renumbered_buses`).

    Returns:
        A dict keyed by upper-cased ``bus_name``; each value is a dict with
        ``"sum"`` (``dict[int, float]`` per stage) and ``"ids"`` (``set[int]``).
        Empty when ``df`` is ``None``, ``variable`` is absent, or no row maps to
        a non-fictitious bus.
    """
    if df is None or variable not in df.columns:
        return {}
    own_bus = [
        v
        for v in one_sided
        if v.entity_type == "hydro" and v.variable == variable and v.bus is not None
    ]
    if df.is_empty() and not own_bus:
        return {}

    bus_id_to_name, hydro_to_bus = _bus_name_lookups(hydro_meta, bus_meta)
    no_panel = _renumbered_buses(bus_id_to_name, one_sided)

    replaced = {(v.entity_id, v.stage) for v in own_bus}
    rows = [
        (
            hydro_to_bus.get(int(row["entity_id"])),
            int(row["entity_id"]),
            int(row["stage_id"]),
            row[variable],
        )
        for row in df.iter_rows(named=True)
        if (int(row["entity_id"]), int(row["stage_id"])) not in replaced
    ]
    rows += [(v.bus, v.entity_id, v.stage, v.value) for v in own_bus]

    per_bus_sum: dict[str, dict[int, float]] = {}
    per_bus_ids: dict[str, set[int]] = {}
    for bus_id, eid, sid, val in rows:
        if bus_id is None or bus_id in no_panel:
            continue
        bus_name = bus_id_to_name.get(bus_id, str(bus_id)).upper()
        if bus_name in _FICTITIOUS_BUSES:
            continue
        if val is None:
            continue
        per_bus_sum.setdefault(bus_name, {})
        per_bus_sum[bus_name][sid] = per_bus_sum[bus_name].get(sid, 0.0) + float(val)
        per_bus_ids.setdefault(bus_name, set()).add(eid)

    return {
        bus_name: {"sum": stage_map, "ids": per_bus_ids.get(bus_name, set())}
        for bus_name, stage_map in per_bus_sum.items()
    }


def per_bus_band_from_pct(
    pct_df: pl.DataFrame | None,
    variable: str,
    per_bus_ids: dict[str, set[int]],
) -> dict[str, dict[int, tuple[float, float]]]:
    """Sum ``{variable}_p10``/``{variable}_p90`` per stage for each bus's plants.

    Pure numeric core of the per-bus percentile-band roll-up in
    ``charts.hydro_per_bus_chart`` and the parallel block
    in ``charts.hydro_slack_per_bus_chart``. For each
    ``bus_name -> ids`` it sums the percentile columns across ``ids`` per
    ``stage_id`` and returns the per-stage ``(p10, p90)`` tuples. Buses with an
    empty id set contribute no entry (mirroring the slack-chart ``if not ids``
    skip; the result-sourced caller never passes an empty set).

    Args:
        pct_df: A per-entity percentile frame with ``entity_id``, ``stage_id``
            and ``{var}_p10``/``{var}_p90`` columns, or ``None``.
        variable: The variable stem whose ``_p10``/``_p90`` columns are summed.
        per_bus_ids: Mapping of ``bus_name`` to the set of plant ``entity_id``
            owned by that bus.

    Returns:
        A dict keyed by ``bus_name``; each value maps ``stage_id`` to the summed
        ``(p10, p90)`` tuple. Empty when ``pct_df`` is ``None``/empty or either
        ``{variable}_p10``/``{variable}_p90`` column is absent.
    """
    if pct_df is None or pct_df.is_empty():
        return {}

    p10_col = f"{variable}_p10"
    p90_col = f"{variable}_p90"
    if not {p10_col, p90_col}.issubset(pct_df.columns):
        return {}

    per_bus_pct: dict[str, dict[int, tuple[float, float]]] = {}
    for bus_name, ids in per_bus_ids.items():
        if not ids:
            continue
        agg = (
            pct_df.filter(pl.col("entity_id").is_in(list(ids)))
            .group_by("stage_id")
            .agg(pl.col(p10_col).sum(), pl.col(p90_col).sum())
        )
        per_bus_pct[bus_name] = {
            int(r["stage_id"]): (float(r[p10_col]), float(r[p90_col]))
            for r in agg.iter_rows(named=True)
        }
    return per_bus_pct


def plant_percentile_arrays(
    pct_df: _FilterableFrame | None,
    var_stages: Sequence[tuple[str, str, list[int]]],
    plant_novomodelo_id: int,
) -> dict[str, list[float]]:
    """Extract one plant's per-stage ``{var}_p10``/``{var}_p90`` arrays.

    Pure numeric core of the inner extraction in
    ``charts._enrich_with_percentiles``. For the single
    plant ``plant_novomodelo_id`` it filters ``pct_df`` to that entity **once**, then
    for each ``(var_key, _, stages)`` triple whose ``{var}_p10``/``{var}_p90``
    columns are present, reads the rounded per-stage values aligned to that
    variable's own ``stages`` axis with ``round(float(... or 0), 2)``
    semantics (a stage absent from the plant's frame yields ``0.0``). Each
    variable carries its OWN stage axis, so the single per-plant filter is
    reused across every variable. Variables whose columns are absent — and every
    variable when the plant has no rows — contribute no entry. The in-place
    ``js_plants`` mutation stays in the detail-tab assemblers
    (``report_builder``); this function only computes the arrays.

    Args:
        pct_df: A per-entity percentile frame with ``entity_id``, ``stage_id``
            and ``{var}_p10``/``{var}_p90`` columns, or ``None``.
        var_stages: ``(var_key, label, stages)`` triples; only ``var_key`` and
            ``stages`` (the per-variable stage axis the arrays align to) are
            used.
        plant_novomodelo_id: The ``entity_id`` to extract.

    Returns:
        A dict mapping ``{var}_p10``/``{var}_p90`` to the rounded per-stage float
        lists for the plant. Empty when ``pct_df`` is ``None``/empty, the plant
        has no rows, or no requested variable's columns are present.
    """
    if pct_df is None or pct_df.is_empty():
        return {}

    sub = pct_df.filter(pl.col("entity_id") == plant_novomodelo_id).sort("stage_id")
    if sub.is_empty():
        return {}

    pct_map = {int(r["stage_id"]): r for r in sub.iter_rows(named=True)}
    arrays: dict[str, list[float]] = {}
    for var_key, _, stages in var_stages:
        p10_col = f"{var_key}_p10"
        p90_col = f"{var_key}_p90"
        if p10_col in sub.columns and p90_col in sub.columns:
            arrays[p10_col] = [
                round(float(pct_map.get(s, {}).get(p10_col, 0) or 0), 2) for s in stages
            ]
            arrays[p90_col] = [
                round(float(pct_map.get(s, {}).get(p90_col, 0) or 0), 2) for s in stages
            ]
    return arrays


def novomodelo_sum_and_newave_sin(
    novomodelo_hydro: pl.DataFrame,
    variable: str,
    nw_sin: pl.DataFrame | None,
    nw_variable: str | None,
    nw_factor: float,
    nw_offset: int,
) -> tuple[dict[int, float], dict[int, float]]:
    """Roll a Novomodelo per-hydro variable and a source-model-SIN long frame to per-stage
    totals.

    Pure numeric core of ``charts.novomodelo_aggregate_chart``. The
    Novomodelo side sums ``variable`` across every plant per
    ``stage_id`` — delegated to :func:`per_stage_sum_from_frame` so the
    grouping/sort semantics stay identical. The source model side folds the long
    ``nw_sin`` frame into a per-stage total: rows are filtered to
    ``variable.strip().upper() == nw_variable``, then each surviving row adds ``value *
    nw_factor`` into bucket ``stage - nw_offset``, skipping rows whose ``stage`` or
    ``value`` is ``None``. Never raises.

    Args:
        novomodelo_hydro: Per-hydro Novomodelo means with ``entity_id``, ``stage_id`` and
            the ``variable`` column.
        variable: The column to sum on the Novomodelo side.
        nw_sin: Long-format the source model SIN frame with ``stage``, ``variable`` and
            ``value`` columns, or ``None``.
        nw_variable: The (already upper-cased) variable to keep in ``nw_sin``, or
            ``None`` to skip the source model side entirely.
        nw_factor: Multiplicative factor applied to each source-model value (unit
            alignment).
        nw_offset: Subtracted from each source-model ``stage`` to align with the Novomodelo
            ``stage_id`` axis.

    Returns:
        ``(novomodelo_by_stage, nw_by_stage)``. ``novomodelo_by_stage`` is empty when
        ``novomodelo_hydro`` is empty or ``variable`` is absent; ``nw_by_stage`` is
        empty when ``nw_sin``/``nw_variable`` is missing or ``nw_sin`` is empty.
    """
    if novomodelo_hydro.is_empty() or variable not in novomodelo_hydro.columns:
        return {}, {}

    novomodelo_by_stage = per_stage_sum_from_frame(novomodelo_hydro, variable)

    nw_by_stage: dict[int, float] = {}
    if nw_sin is not None and nw_variable is not None and not nw_sin.is_empty():
        sin_df = nw_sin.filter(
            pl.col("variable").str.strip_chars().str.to_uppercase() == nw_variable
        )
        for r in sin_df.iter_rows(named=True):
            stage_raw = r.get("stage")
            val = r.get("value")
            if stage_raw is None or val is None:
                continue
            s = int(stage_raw) - nw_offset
            nw_by_stage[s] = nw_by_stage.get(s, 0.0) + float(val) * nw_factor

    return novomodelo_by_stage, nw_by_stage


def bus_groups_and_pct(
    results: Sequence[ResultComparison],
    variable: str,
    pct_df: pl.DataFrame | None,
) -> tuple[dict[str, list[ResultComparison]], dict[int, dict[int, dict[str, object]]]]:
    """Group ``bus`` rows by name and build the per-entity percentile lookup.

    Pure numeric core of ``charts.system_per_bus_chart``.
    Rows are filtered to ``entity_type == "bus"`` and ``variable`` or one of its
    :data:`~novomodelo_bridge.core.agreement.UNJUDGED_VARIANTS`, and bucketed by
    upper-cased ``entity_name`` (insertion order preserved). The percentile lookup
    maps ``entity_id -> {stage_id -> row}`` over ``pct_df`` when both the
    ``{var}_p10`` and ``{var}_p90`` columns are present; otherwise it is empty.
    Never raises.

    Args:
        results: The comparison rows; consumed verbatim (read-only).
        variable: The ``variable`` to keep.
        pct_df: A per-entity percentile frame with ``entity_id``, ``stage_id`` and
            ``{var}_p10``/``{var}_p90`` columns, or ``None``.

    Returns:
        ``(buses, pct_by_eid)`` where ``buses`` maps each upper-cased bus name to
        its list of rows (in input order) and ``pct_by_eid`` maps
        ``entity_id -> {stage_id -> percentile row}``. ``buses`` is empty when no
        ``bus`` row matches; ``pct_by_eid`` is empty when ``pct_df`` is
        ``None``/empty or the percentile columns are absent.
    """
    shown = {variable, *agreement.UNJUDGED_VARIANTS.get(variable, ())}
    bus_data = [r for r in results if r.entity_type == "bus" and r.variable in shown]

    buses: dict[str, list[ResultComparison]] = {}
    for r in bus_data:
        buses.setdefault(r.entity_name.upper(), []).append(r)

    pct_by_eid: dict[int, dict[int, dict[str, object]]] = {}
    p10_col = f"{variable}_p10"
    p90_col = f"{variable}_p90"
    if (
        pct_df is not None
        and not pct_df.is_empty()
        and p10_col in pct_df.columns
        and p90_col in pct_df.columns
    ):
        for row in pct_df.iter_rows(named=True):
            eid = int(row["entity_id"])
            sid = int(row["stage_id"])
            pct_by_eid.setdefault(eid, {})[sid] = row

    return buses, pct_by_eid


def spillage_lookups(
    results: Sequence[ResultComparison],
    novomodelo_spill_energy: pl.DataFrame,
) -> tuple[dict[str, dict[int, float]], dict[str, dict[int, float]]]:
    """Build the source model and Novomodelo per-variable, per-stage spillage lookups.

    Pure numeric core of ``charts.system_spillage_energy_chart``. The source
    model lookup is keyed by each
    ``system_spillage`` row's ``variable`` (e.g. ``VERTOT``/``VERTcont``/ ``VERTfio``)
    then ``stage`` to ``newave_value``. The Novomodelo lookup maps the ``novomodelo_spill_energy``
    frame's ``total_mw``/``reservoir_mw``/``rorov_mw`` columns per ``stage_id`` under
    the keys ``spill_energy_total_mw`` / ``spill_energy_reservoir_mw`` /
    ``spill_energy_rorov_mw``. Never raises.

    Args:
        results: The comparison rows; only ``entity_type == "system_spillage"``
            rows contribute. Consumed verbatim (read-only).
        novomodelo_spill_energy: A per-stage frame with ``stage_id``, ``total_mw``,
            ``reservoir_mw`` and ``rorov_mw`` columns (may be empty).

    Returns:
        ``(nw_lookup, cb_lookup)``. ``nw_lookup`` is empty when no
        ``system_spillage`` row is present; ``cb_lookup`` is empty when
        ``novomodelo_spill_energy`` is empty.
    """
    nw_rows = [r for r in results if r.entity_type == "system_spillage"]

    nw_lookup: dict[str, dict[int, float]] = {}
    for r in nw_rows:
        nw_lookup.setdefault(r.variable, {})[r.stage] = r.newave_value

    cb_lookup: dict[str, dict[int, float]] = {}
    if not novomodelo_spill_energy.is_empty():
        for row in novomodelo_spill_energy.iter_rows(named=True):
            sid = int(row["stage_id"])
            for lookup_key, column in (
                ("spill_energy_total_mw", "total_mw"),
                ("spill_energy_reservoir_mw", "reservoir_mw"),
                ("spill_energy_rorov_mw", "rorov_mw"),
            ):
                cb_lookup.setdefault(lookup_key, {})[sid] = float(row[column])

    return nw_lookup, cb_lookup


@dataclass(frozen=True)
class PlantGaps:
    """The gap of each plant on each variable, over stages.

    See :mod:`novomodelo_bridge.core.agreement` for the gap. A plant's
    reference counts as at least the mean plant's on that variable, so a
    plant whose reference is near zero is judged against a typical plant's
    size; ``None`` is left only for a variable whose reference is zero for
    every plant. A ``(name, code, variable)`` absent from :attr:`by_plant`
    has no compared point.
    """

    #: ``(entity_name, newave_code, variable)`` → gap.
    by_plant: dict[tuple[str, int, str], float | None]
    #: ``(entity_name, newave_code)``, largest gap on any variable first.
    plants: list[tuple[str, int]]
    #: ``variable`` → gap over every plant's points pooled.
    totals: dict[str, float | None]


def plant_gaps(
    results: Sequence[ResultComparison],
    entity_type: str,
    variables: Sequence[tuple[str, str]],
) -> PlantGaps:
    """Per-plant gaps of *entity_type* on each of *variables* (``(var_key,
    label)`` pairs, only ``var_key`` used).

    Plants are ordered by their largest gap across the operation variables
    of *variables* (a policy one, such as the water value, does not rank),
    an undefined gap first, then by name.
    """
    keys = {var_key for var_key, _ in variables}
    pairs: dict[tuple[str, int, str], list[tuple[float, float]]] = {}
    for r in results:
        if r.entity_type == entity_type and r.variable in keys:
            pairs.setdefault((r.entity_name, r.newave_code, r.variable), []).append(
                (r.newave_value, r.novomodelo_value)
            )
    plant_references: dict[str, list[float]] = {}
    for (_, _, variable), points in pairs.items():
        plant_references.setdefault(variable, []).append(
            sum(abs(reference) for reference, _ in points)
        )
    typical = {v: sum(refs) / len(refs) for v, refs in plant_references.items()}
    by_plant = {
        key: agreement.gap(points, floor=typical[key[2]])
        for key, points in pairs.items()
    }

    ranked = [v for v, _ in variables if not agreement.is_policy_row(entity_type, v)]

    def _worst(plant: tuple[str, int]) -> float:
        found = [by_plant[(*plant, v)] for v in ranked if (*plant, v) in by_plant]
        return max((math.inf if g is None else g for g in found), default=0.0)

    plants = sorted(
        {(name, code) for name, code, _ in by_plant},
        key=lambda plant: (-_worst(plant), plant[0]),
    )
    totals = {
        var_key: agreement.gap(
            point
            for (_, _, variable), points in pairs.items()
            if variable == var_key
            for point in points
        )
        for var_key, _ in variables
        if any(variable == var_key for _, _, variable in pairs)
    }
    return PlantGaps(by_plant=by_plant, plants=plants, totals=totals)


def with_masked_hydro_rows(
    results: Sequence[ResultComparison], masked: pl.DataFrame
) -> list[ResultComparison]:
    """*results* with each hydro variable *masked* carries taken from *masked*.

    *masked* holds :class:`ResultComparison`-shaped rows averaged over the
    points that are not ties. For every variable it carries, the hydro rows
    of that variable are replaced by its rows, so a (plant, stage) whose
    points are all ties drops out of that variable. Other rows pass through.
    """
    if masked.is_empty():
        return list(results)
    variables = set(masked["variable"].unique().to_list())
    kept = [
        r for r in results if r.entity_type != "hydro" or r.variable not in variables
    ]
    return kept + [ResultComparison(**row) for row in masked.iter_rows(named=True)]


def _tidy_one_percentile_frame(
    entity_type: str,
    frame: pl.DataFrame,
) -> pl.DataFrame | None:
    """Unpivot one percentile frame into tidy rows, or ``None`` if not usable.

    Args:
        entity_type: The tidy ``entity_type`` literal for every emitted row.
        frame: A ``PercentileData`` percentile frame.

    Returns:
        A :data:`TIDY_SCHEMA`-conforming frame, or ``None`` when the frame is
        empty, lacks the ``entity_id``/``stage_id`` identifier columns, or
        carries no ``{var}_p10/_p50/_p90`` triplet column.
    """
    if frame.is_empty():
        return None

    columns = set(frame.columns)
    if _PCT_ENTITY_COL not in columns or _PCT_STAGE_COL not in columns:
        _LOG.debug(
            "percentile frame %r missing identifier columns (have %s); skipping",
            entity_type,
            sorted(columns),
        )
        return None

    pct_columns = [
        col
        for col in frame.columns
        if any(col.endswith(suffix) for suffix in _PCT_SUFFIX_TO_SOURCE)
    ]
    if not pct_columns:
        _LOG.debug(
            "percentile frame %r has no p10/p50/p90 triplet columns; skipping",
            entity_type,
        )
        return None

    long = frame.select([_PCT_ENTITY_COL, _PCT_STAGE_COL, *pct_columns]).unpivot(
        on=pct_columns,
        index=[_PCT_ENTITY_COL, _PCT_STAGE_COL],
        variable_name="pct_column",
        value_name="value",
    )

    # Split each "{var}_pNN" column name into its variable stem and source.
    source_expr = pl.lit(None, dtype=pl.Utf8)
    variable_expr = pl.lit(None, dtype=pl.Utf8)
    for suffix, source in _PCT_SUFFIX_TO_SOURCE.items():
        is_suffix = pl.col("pct_column").str.ends_with(suffix)
        source_expr = pl.when(is_suffix).then(pl.lit(source)).otherwise(source_expr)
        variable_expr = (
            pl.when(is_suffix)
            .then(
                pl.col("pct_column").str.slice(
                    0, pl.col("pct_column").str.len_chars() - len(suffix)
                )
            )
            .otherwise(variable_expr)
        )

    tidy = long.select(
        pl.lit(entity_type).alias("entity_type"),
        pl.col(_PCT_ENTITY_COL).cast(pl.Int64).alias("entity_id"),
        pl.lit("").alias("entity_name"),
        pl.lit(_SENTINEL, dtype=pl.Int64).alias("bus"),
        pl.col(_PCT_STAGE_COL).cast(pl.Int64).alias("stage"),
        pl.lit(_SENTINEL, dtype=pl.Int64).alias("block"),
        variable_expr.alias("variable"),
        source_expr.alias("source"),
        pl.col("value").cast(pl.Float64).alias("value"),
    )

    return _conform(tidy)


def _tidy_newave_novomodelo_pair(
    results: Sequence[ResultComparison],
) -> pl.DataFrame:
    """Emit the two ``newave``/``novomodelo`` tidy rows per comparison.

    Used by :func:`tidy_from_results`. Returns a 0-row frame for empty input.
    """
    if not results:
        return pl.DataFrame(schema=TIDY_SCHEMA)

    n = len(results)
    sentinel = [_SENTINEL] * n
    shared = {
        "entity_type": [r.entity_type for r in results],
        "entity_id": [r.novomodelo_id for r in results],
        "entity_name": [r.entity_name for r in results],
        "bus": sentinel,
        "stage": [r.stage for r in results],
        "block": sentinel,
        "variable": [r.variable for r in results],
    }

    newave = pl.DataFrame(
        {
            **shared,
            "source": ["newave"] * n,
            "value": [r.newave_value for r in results],
        },
        schema=TIDY_SCHEMA,
    )
    novomodelo = pl.DataFrame(
        {
            **shared,
            "source": ["novomodelo"] * n,
            "value": [r.novomodelo_value for r in results],
        },
        schema=TIDY_SCHEMA,
    )

    return _conform(pl.concat([newave, novomodelo], how="vertical"))


def _conform(frame: pl.DataFrame) -> pl.DataFrame:
    """Select and cast ``frame`` to exactly the :data:`TIDY_SCHEMA` contract.

    Guarantees column presence, order, and dtypes regardless of inference,
    so the result passes :meth:`ComparisonDataset.validate`.

    Args:
        frame: A frame carrying (at least) the tidy columns.

    Returns:
        The frame with exactly the :data:`TIDY_SCHEMA` columns in order and the
        schema dtypes.
    """
    return frame.select(list(TIDY_SCHEMA)).cast(
        {col: dtype() for col, dtype in TIDY_SCHEMA.items()}
    )


# ---------------------------------------------------------------------------
# Production-function (FPHA) comparison
#
# The source model's fit and Novomodelo's fit use different plane counts and
# philosophies, so they are NOT comparable plane-by-plane; instead both
# envelopes (:func:`novomodelo_bridge.comparators.fpha.dense_grid`) are evaluated
# on a shared (V, Q) grid (at S = 0) and the resulting surfaces are compared.
# A separate spillage slice (GH vs S at the max corner) covers the S
# dimension the (V, Q) grid holds fixed.
# ---------------------------------------------------------------------------


def _plane_arrays(
    sub: pl.DataFrame, multiplier_col: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(gamma_0, gamma_v, gamma_q, gamma_s, multiplier)`` as arrays."""
    return (
        sub.get_column("gamma_0").to_numpy(),
        sub.get_column("gamma_v").to_numpy(),
        sub.get_column("gamma_q").to_numpy(),
        sub.get_column("gamma_s").to_numpy(),
        sub.get_column(multiplier_col).to_numpy(),
    )


def _partition_by_pair(
    frame: pl.DataFrame, a: str, b: str
) -> dict[tuple[int, int], pl.DataFrame]:
    """Split ``frame`` into one sub-frame per ``(a, b)`` integer key pair."""
    parts = frame.partition_by([a, b], as_dict=True)
    return {(int(k[0]), int(k[1])): v for k, v in parts.items()}


@dataclass(frozen=True)
class _FphaSample:
    """One source's envelope of one (plant, stage), sampled for the FPHA frames.

    ``v_hm3``/``q_m3s``/``gh_mw`` are ``(n_v, n_q)`` grids on the fitting nodes;
    ``spill_gh_mw`` follows the ``s_m3s`` sweep at the max V/Q corner.
    """

    novomodelo_id: int
    stage: int
    source: str
    n_v: int
    n_planes: int
    v_hm3: np.ndarray
    q_m3s: np.ndarray
    gh_mw: np.ndarray
    s_m3s: np.ndarray
    spill_gh_mw: np.ndarray


def _sample_fpha(
    novomodelo_id: int,
    stage: int,
    source: str,
    planes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    node: Mapping[str, float],
    *,
    volume_offset: float,
    spill_n: int,
) -> _FphaSample:
    """Evaluate one envelope on the grid row *node* and the spillage slice."""
    v_min = float(node["v_min_hm3"])
    v_max = float(node["v_max_hm3"])
    q_min = float(node["q_min_m3s"])
    q_max = float(node["q_max_m3s"])
    n_v = int(node["n_v"])

    # Sample at the fitting-grid nodes themselves (Npt_V x Npt_Q).
    if n_v <= 1 or v_max <= v_min:
        v_axis = np.array([v_min], dtype=float)
    else:
        v_axis = np.linspace(v_min, v_max, n_v)
    q_axis = np.linspace(q_min, q_max, max(int(node["n_q"]), 2))
    vv, qq = np.meshgrid(v_axis, q_axis, indexing="ij")
    gh = dense_grid(*planes, vv, qq, np.zeros_like(vv), volume_offset=volume_offset)

    # Spillage slice at the max V/Q corner: GH vs spill up to ~2x q_max.
    s_axis = (
        np.linspace(0.0, 2.0 * q_max, max(spill_n, 2))
        if q_max > 0.0
        else np.array([0.0], dtype=float)
    )
    spill_gh = dense_grid(
        *planes,
        np.full_like(s_axis, v_max),
        np.full_like(s_axis, q_max),
        s_axis,
        volume_offset=volume_offset,
    )
    return _FphaSample(
        novomodelo_id=novomodelo_id,
        stage=stage,
        source=source,
        n_v=n_v,
        n_planes=planes[0].size,
        v_hm3=vv,
        q_m3s=qq,
        gh_mw=gh,
        s_m3s=s_axis,
        spill_gh_mw=spill_gh,
    )


def _source_offset(node: Mapping[str, float]) -> float:
    return float(node.get("volume_offset_hm3", node["v_min_hm3"]))


def _fpha_metric_row(
    nw: _FphaSample, cb: _FphaSample, plant_name: str
) -> dict[str, object]:
    """One :data:`~novomodelo_bridge.comparators.fpha.FPHA_METRICS_SCHEMA` row."""
    # Fidelity metrics, normalized to the plant's max generation (the corner
    # value v_max/q_max, which the grid includes as its last point).
    gh_max_nw = float(nw.gh_mw[-1, -1])
    gh_max_cb = float(cb.gh_mw[-1, -1])
    diff = cb.gh_mw - nw.gh_mw
    denom = abs(gh_max_nw)
    scaled = denom > 1e-9
    return {
        "novomodelo_id": nw.novomodelo_id,
        "plant_name": plant_name,
        "stage": nw.stage,
        "n_planes_newave": nw.n_planes,
        "n_planes_novomodelo": cb.n_planes,
        "n_v": nw.n_v,
        "nmae": float(np.mean(np.abs(diff)) / denom) if scaled else None,
        "bias": float(np.mean(diff) / denom) if scaled else None,
        "max_abs_dev": float(np.max(np.abs(diff))),
        "gh_max_ratio": (gh_max_cb / gh_max_nw) if scaled else None,
    }


def _fpha_sample_frame(
    samples: Sequence[_FphaSample],
    names: Mapping[int, str],
    values: Mapping[str, Sequence[np.ndarray]],
    schema: Mapping[str, type[pl.DataType]],
    axes: Sequence[str],
) -> pl.DataFrame:
    """Stack one array of each sample per column of *values*, keyed and named."""
    sizes = [array.size for array in values["gh_mw"]]
    name_table = pl.DataFrame(
        {"novomodelo_id": list(names), "plant_name": list(names.values())},
        schema={"novomodelo_id": pl.Int64, "plant_name": pl.Utf8},
    )
    return (
        pl.DataFrame(
            {
                "novomodelo_id": np.repeat([s.novomodelo_id for s in samples], sizes),
                "stage": np.repeat([s.stage for s in samples], sizes),
                "source": np.repeat([s.source for s in samples], sizes),
                **{
                    column: np.concatenate([a.reshape(-1) for a in arrays])
                    for column, arrays in values.items()
                },
            }
        )
        .join(name_table, on="novomodelo_id", how="left")
        .select(list(schema))
        .cast({col: dtype() for col, dtype in schema.items()})
        .sort(["novomodelo_id", "stage", "source", *axes])
    )


def _fpha_frames(
    samples: Sequence[_FphaSample], names: Mapping[int, str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The surface and spill frames of *samples*, typed even without one."""
    if not samples:
        return (
            pl.DataFrame(schema=FPHA_SURFACE_SCHEMA),
            pl.DataFrame(schema=FPHA_SPILL_SCHEMA),
        )
    surface = _fpha_sample_frame(
        samples,
        names,
        {
            "v_hm3": [s.v_hm3 for s in samples],
            "q_m3s": [s.q_m3s for s in samples],
            "gh_mw": [s.gh_mw for s in samples],
        },
        FPHA_SURFACE_SCHEMA,
        ("v_hm3", "q_m3s"),
    )
    spill = _fpha_sample_frame(
        samples,
        names,
        {
            "s_m3s": [s.s_m3s for s in samples],
            "gh_mw": [s.spill_gh_mw for s in samples],
        },
        FPHA_SPILL_SCHEMA,
        ("s_m3s",),
    )
    return surface, spill


def one_sided_fpha_surfaces(
    planes: pl.DataFrame,
    grid: pl.DataFrame,
    names: Mapping[int, str],
    side: Side,
    *,
    spill_n: int = 15,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The surface and spill frames of the plants only *side* has, sampled from
    that side's planes alone.

    *planes* and *grid* are in the shape :func:`build_fpha_comparison` takes for
    the source model, ``periodo`` holding the report stage. Only the plants in
    *names* with a grid row are sampled.
    """
    source = "newave" if side == REFERENCE else "novomodelo"
    lone = planes.filter(pl.col("newave_code").is_in(list(names)))
    nodes = _partition_by_pair(grid, "newave_code", "periodo")
    samples: list[_FphaSample] = []
    for (code, stage), sub in _partition_by_pair(
        lone, "newave_code", "periodo"
    ).items():
        if (code, stage) not in nodes:
            continue
        node = nodes[code, stage].row(0, named=True)
        samples.append(
            _sample_fpha(
                code,
                stage,
                source,
                _plane_arrays(sub, "fator_correcao"),
                node,
                volume_offset=_source_offset(node),
                spill_n=spill_n,
            )
        )
    return _fpha_frames(samples, names)


def novomodelo_fpha_surfaces(
    planes: pl.DataFrame,
    ranges: Mapping[int, PlantRange],
    names: Mapping[int, str],
    side: Side,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """:func:`one_sided_fpha_surfaces` of a Novomodelo run's planes, each plant
    sampled over its own storage and turbined-flow range."""
    source_planes = novomodelo_source_planes(planes)
    rows = [
        row
        for code, stage in source_planes.select("newave_code", "periodo")
        .unique()
        .iter_rows()
        if code in ranges and (row := fit_grid_row(code, stage, ranges[code]))
    ]
    grid = pl.DataFrame(rows, schema=FPHA_GRID_SCHEMA)
    return one_sided_fpha_surfaces(source_planes, grid, names, side)


def build_fpha_comparison(
    nw_planes: pl.DataFrame | None,
    nw_grid: pl.DataFrame | None,
    cb_planes: pl.DataFrame | None,
    code_to_novomodelo: Mapping[int, int],
    names: Mapping[int, str],
    *,
    spill_n: int = 15,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Compare both solvers' fitted production functions on a shared grid.

    For every hydro fitted on BOTH sides, each (plant, stage) pair is evaluated at
    the source model's own ``(V, Q)`` fitting-grid nodes (``Npt_V × Npt_Q`` from
    ``fpha_eco``, at ``S = 0``); single-volume (run-of-river) plants collapse the
    ``V`` axis to one point, leaving a ``Q`` curve. Both envelopes are evaluated at
    the same nodes — the model's real resolution, not a synthetic densification.
    The source model's k-th period aligns to Novomodelo stage ``k``. The source
    planes' volume coefficient applies above the grid's ``volume_offset_hm3``
    when the grid carries that column, above ``v_min_hm3`` otherwise.

    Args:
        nw_planes: The source model's planes (from ``read_fpha_planes``), or
            ``None``.
        nw_grid: The source model's fitting grid (from ``read_fpha_grid``), or
            ``None`` — supplies the ``(V, Q)`` nodes and the useful-volume
            reference.
        cb_planes: Novomodelo's planes (from ``read_novomodelo_fpha_planes``), or ``None``.
        code_to_novomodelo: Source plant code to Novomodelo hydro id.
        names: Plant name by Novomodelo hydro id.
        spill_n: Sample count for the spillage slice (a synthetic ``S`` sweep,
            independent of the ``(V, Q)`` fitting grid).

    Returns:
        ``(metrics, surface, spill)`` frames conforming to
        :data:`novomodelo_bridge.comparators.fpha.FPHA_METRICS_SCHEMA`,
        :data:`~novomodelo_bridge.comparators.fpha.FPHA_SURFACE_SCHEMA`, and
        :data:`~novomodelo_bridge.comparators.fpha.FPHA_SPILL_SCHEMA`. All three
        are empty (but typed) when either side lacks fitted planes or no
        plant is fitted on both sides.
    """
    empty = (
        pl.DataFrame(schema=FPHA_METRICS_SCHEMA),
        pl.DataFrame(schema=FPHA_SURFACE_SCHEMA),
        pl.DataFrame(schema=FPHA_SPILL_SCHEMA),
    )
    if (
        nw_planes is None
        or nw_grid is None
        or cb_planes is None
        or nw_planes.is_empty()
        or nw_grid.is_empty()
        or cb_planes.is_empty()
    ):
        return empty

    periods = sorted({int(p) for p in nw_planes.get_column("periodo").to_list()})
    stage_of = {p: i for i, p in enumerate(periods)}

    nw_lookup = _partition_by_pair(nw_planes, "newave_code", "periodo")
    grid_lookup = _partition_by_pair(nw_grid, "newave_code", "periodo")
    cb_lookup = _partition_by_pair(cb_planes, "hydro_id", "stage_id")

    pairs: list[tuple[_FphaSample, _FphaSample]] = []
    for (code, periodo), nw_sub in nw_lookup.items():
        novomodelo_id = code_to_novomodelo.get(code)
        stage = stage_of.get(periodo)
        if novomodelo_id is None or stage is None:
            continue
        cb_sub = cb_lookup.get((novomodelo_id, stage))
        grid_row = grid_lookup.get((code, periodo))
        if cb_sub is None or grid_row is None:
            continue
        node = grid_row.row(0, named=True)
        nw_sample = _sample_fpha(
            novomodelo_id,
            stage,
            "newave",
            _plane_arrays(nw_sub, "fator_correcao"),
            node,
            volume_offset=_source_offset(node),
            spill_n=spill_n,
        )
        cb_sample = _sample_fpha(
            novomodelo_id,
            stage,
            "novomodelo",
            novomodelo_plane_arrays(cb_sub),
            node,
            volume_offset=0.0,
            spill_n=spill_n,
        )
        pairs.append((nw_sample, cb_sample))

    if not pairs:
        return empty

    surface, spill = _fpha_frames([s for pair in pairs for s in pair], names)
    metrics = pl.DataFrame(
        [
            _fpha_metric_row(
                nw, cb, names.get(nw.novomodelo_id, f"hydro_{nw.novomodelo_id}")
            )
            for nw, cb in pairs
        ],
        schema=FPHA_METRICS_SCHEMA,
    ).sort(["novomodelo_id", "stage"])
    return metrics, surface, spill


def one_sided_fpha_metrics(
    plane_counts: Mapping[tuple[int, int], int],
    names: Mapping[int, str],
    side: Side,
) -> pl.DataFrame:
    """:data:`~novomodelo_bridge.comparators.fpha.FPHA_METRICS_SCHEMA` rows, plus
    ``side``, for the plants only *side* has: nothing to measure them against,
    so only their plane counts are filled.

    Args:
        plane_counts: Fitted planes by ``(plant code, stage)`` on *side*.
        names: Plant name by code.
    """
    count = "n_planes_newave" if side == REFERENCE else "n_planes_novomodelo"
    return pl.DataFrame(
        [
            {
                "novomodelo_id": code,
                "plant_name": names[code],
                "stage": stage,
                count: planes,
                "side": side,
            }
            for (code, stage), planes in sorted(plane_counts.items())
        ],
        schema={**FPHA_METRICS_SCHEMA, "side": pl.Utf8},
    )


def one_sided_plant_metrics(
    plants: Alignment, reference_planes: pl.DataFrame, compared_planes: pl.DataFrame
) -> list[pl.DataFrame]:
    """The :func:`one_sided_fpha_metrics` rows of the plants only one side has.

    Each planes frame holds one ``(code, stage)`` row per plane its side fitted.
    """
    frames = []
    for side, lone, planes in (
        (REFERENCE, plants.only_in_reference, reference_planes),
        (COMPARED, plants.only_in_compared, compared_planes),
    ):
        names = {plant.code: plant.name for plant in lone}
        counts = {
            (int(code), int(stage)): int(count)
            for code, stage, count in planes.filter(pl.col("code").is_in(list(names)))
            .group_by("code", "stage")
            .len()
            .iter_rows()
        }
        frames.append(one_sided_fpha_metrics(counts, names, side))
    return frames


def fpha_metric_summary(metrics: pl.DataFrame) -> pl.DataFrame:
    """Aggregate per-(plant, stage) FPHA metrics into one row per plant.

    Pure numeric core of ``charts.fpha.fpha_metrics_table``: the mean and worst
    surface NMAE, the mean bias (all as % via ``* 100.0``), and the min/max
    GHmax ratio across stages, sorted worst-``worst_nmae``-first.

    Args:
        metrics: The per-(plant, stage) frame from :func:`build_fpha_comparison`
            (non-empty; the render function handles the empty case).

    Returns:
        One row per ``novomodelo_id`` with columns ``plant_name``, ``n_v``,
        ``planes_nw``, ``planes_cb``, ``mean_nmae``, ``worst_nmae``,
        ``mean_bias``, ``ghr_min``, ``ghr_max``, sorted by ``worst_nmae``
        descending (nulls last) then ``novomodelo_id``, and ``side`` when *metrics*
        has it.
    """
    side = [pl.col("side").first().alias("side")] if "side" in metrics.columns else []
    return (
        metrics.group_by("novomodelo_id")
        .agg(
            pl.col("plant_name").first().alias("plant_name"),
            pl.col("n_v").first().alias("n_v"),
            pl.col("n_planes_newave").max().alias("planes_nw"),
            pl.col("n_planes_novomodelo").max().alias("planes_cb"),
            (pl.col("nmae").mean() * 100.0).alias("mean_nmae"),
            (pl.col("nmae").max() * 100.0).alias("worst_nmae"),
            (pl.col("bias").mean() * 100.0).alias("mean_bias"),
            pl.col("gh_max_ratio").min().alias("ghr_min"),
            pl.col("gh_max_ratio").max().alias("ghr_max"),
            *side,
        )
        .sort("worst_nmae", "novomodelo_id", descending=[True, False], nulls_last=True)
    )


# ---------------------------------------------------------------------------
# Productivity (single-value-per-plant/stage) analysis
# ---------------------------------------------------------------------------

_PRODUCTIVITY_DETAIL_SCHEMA: dict[str, type[pl.DataType]] = {
    "plant_name": pl.Utf8,
    "newave_code": pl.Int64,
    "novomodelo_id": pl.Int64,
    # The source model pmo.dat head-dependent productivities (FPHA).
    "nw_altura_min": pl.Float64,
    "nw_altura_65": pl.Float64,
    "nw_altura_max": pl.Float64,
    "nw_equivalent": pl.Float64,
    "nw_accumulated_earm": pl.Float64,
    # The source model HIDR cadastro building blocks.
    "nw_specific_productivity": pl.Float64,
    "nw_tailwater_m": pl.Float64,
    "nw_losses_m": pl.Float64,
    "nw_vmin_hm3": pl.Float64,
    "nw_vmax_hm3": pl.Float64,
    # novomodelo-bridge side: the *static* productivities the converter computes from the
    # source model inputs (HIDR cadastro + cascade), so the scatters are a
    # conversion-fidelity check against the matching pmo column rather than a comparison
    # against the per-stage simulation output.
    "cb_point": pl.Float64,
    "cb_equivalent": pl.Float64,
    "cb_accumulated": pl.Float64,
    # novomodelo-bridge converted building blocks (from system/hydros.json).
    "cb_specific_productivity": pl.Float64,
    "cb_tailwater_m": pl.Float64,
    "cb_losses_m": pl.Float64,
    "cb_vmin_hm3": pl.Float64,
    "cb_vmax_hm3": pl.Float64,
    # The side of a plant only one side has; null for a pair.
    "side": pl.Utf8,
}


def build_productivity_detail(
    hydros: Alignment,
    nw_prod_detail: pl.DataFrame,
    nw_cadastro: pd.DataFrame,
    novomodelo_prod_detail: dict[int, dict],
    cb_accumulated: dict[int, float],
) -> pl.DataFrame:
    """Assemble the per-plant static productivity comparison frame.

    One row per hydro plant of *hydros*. The source model side carries the
    pmo.dat head-dependent productivities (matched by the deck's plant name) and
    the HIDR cadastro building blocks (matched by code). The novomodelo-bridge
    side carries the *static* productivities the converter computes from those
    same inputs — ``cb_point`` from :func:`compute_productivity`,
    ``cb_equivalent`` from :func:`stored_energy_productivity`,
    ``cb_accumulated`` from the cascade accumulated map — plus the building
    blocks written into ``system/hydros.json`` (``novomodelo_prod_detail``).
    Matching pmo and novomodelo-bridge columns should land on ``y = x``
    (validating the conversion), since both are derived from the same source
    model inputs.

    A plant only one side has fills that side's columns: the computed
    productivities are conversions of the deck's plant, so a plant only the case
    has keeps none of them.

    Returns an empty frame (with the full schema) when there are no hydros.
    """
    from novomodelo_bridge.core.productivity import (
        compute_productivity,
        stored_energy_productivity,
    )

    nw_by_name: dict[str, dict] = {}
    for row in nw_prod_detail.iter_rows(named=True):
        nw_by_name[str(row["plant_name"]).strip().upper()] = row

    def _cad_float(code: int, column: str) -> float | None:
        if code not in nw_cadastro.index or column not in nw_cadastro.columns:
            return None
        value = nw_cadastro.loc[code, column]
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        return f if f == f else None  # drop NaN

    def _nw_reservoir_bounds(code: int) -> tuple[float | None, float | None]:
        """The source model reservoir bounds as novomodelo-bridge models them.

        Daily-regulation ('D') plants are frozen at ``volume_referencia`` by the
        converter (they can't store across stages), so compare like-for-like
        against Novomodelo's reservoir rather than the dead-storage
        ``volume_minimo``/``volume_maximo``. Otherwise every run-of-river plant
        shows a spurious Vmin/Vmax delta in the building-blocks table.
        """
        if code in nw_cadastro.index and "tipo_regulacao" in nw_cadastro.columns:
            reg = str(nw_cadastro.loc[code, "tipo_regulacao"]).strip()
            if reg == "D":
                vref = _cad_float(code, "volume_referencia")
                if vref is not None:
                    return vref, vref
        return (
            _cad_float(code, "volume_minimo"),
            _cad_float(code, "volume_maximo"),
        )

    def _cb_static(code: int) -> tuple[float | None, float | None, float | None]:
        """novomodelo-bridge (point, equivalent, accumulated) computed from inputs."""
        if code not in nw_cadastro.index:
            return None, None, None
        hreg = nw_cadastro.loc[code]
        try:
            point = float(compute_productivity(hreg))
            equiv = float(stored_energy_productivity(hreg))
        except (KeyError, ValueError, TypeError):
            point = equiv = None
        acc = cb_accumulated.get(code)
        return point, equiv, (float(acc) if acc is not None else None)

    def _identity(code: int, name: str, side: Side | None) -> dict[str, object]:
        return {
            "plant_name": name,
            "newave_code": code,
            "novomodelo_id": code,
            "side": side,
        }

    def _nw_columns(code: int, name: str) -> dict[str, object]:
        nw_prod = nw_by_name.get(name.strip().upper(), {})
        nw_vmin, nw_vmax = _nw_reservoir_bounds(code)
        return {
            "nw_altura_min": nw_prod.get("altura_min"),
            "nw_altura_65": nw_prod.get("altura_65"),
            "nw_altura_max": nw_prod.get("altura_max"),
            "nw_equivalent": nw_prod.get("equivalent"),
            "nw_accumulated_earm": nw_prod.get("accumulated_earm"),
            "nw_specific_productivity": _cad_float(code, "produtibilidade_especifica"),
            "nw_tailwater_m": _cad_float(code, "canal_fuga_medio"),
            "nw_losses_m": _cad_float(code, "perdas"),
            "nw_vmin_hm3": nw_vmin,
            "nw_vmax_hm3": nw_vmax,
        }

    def _converted_columns(code: int) -> dict[str, object]:
        cb = novomodelo_prod_detail.get(code, {})
        return {
            "cb_specific_productivity": cb.get("specific_productivity"),
            "cb_tailwater_m": cb.get("tailwater_m"),
            "cb_losses_m": cb.get("losses_m"),
            "cb_vmin_hm3": cb.get("vmin_hm3"),
            "cb_vmax_hm3": cb.get("vmax_hm3"),
        }

    rows: list[dict] = []
    for pair in hydros.pairs:
        cb_point, cb_equiv, cb_acc = _cb_static(pair.code)
        rows.append(
            {
                **_identity(pair.code, pair.label, None),
                **_nw_columns(pair.code, pair.reference.name),
                "cb_point": cb_point,
                "cb_equivalent": cb_equiv,
                "cb_accumulated": cb_acc,
                **_converted_columns(pair.code),
            }
        )
    rows.extend(
        {
            **_identity(plant.code, plant.name, REFERENCE),
            **_nw_columns(plant.code, plant.name),
        }
        for plant in hydros.only_in_reference
    )
    rows.extend(
        {
            **_identity(plant.code, plant.name, COMPARED),
            **_converted_columns(plant.code),
        }
        for plant in hydros.only_in_compared
    )

    if not rows:
        return pl.DataFrame(schema=_PRODUCTIVITY_DETAIL_SCHEMA)
    return pl.DataFrame(rows, schema=_PRODUCTIVITY_DETAIL_SCHEMA)


#: Output schema of the per-(plant, stage) realized-productivity frame consumed by
#: the per-stage productivity chart.
_PRODUCTIVITY_PER_STAGE_SCHEMA: dict[str, type[pl.DataType]] = {
    "plant_name": pl.Utf8,
    "newave_code": pl.Int64,
    "novomodelo_id": pl.Int64,
    "stage": pl.Int64,
    "newave_value": pl.Float64,
    "novomodelo_value": pl.Float64,
}


def productivity_per_stage_frame(results: Sequence[ResultComparison]) -> pl.DataFrame:
    """Per-(plant, stage) realized productivity rows for the Productivity tab.

    Extracts the hydro ``productivity_mw_per_m3s`` comparisons (productivity is
    constant within a stage but varies across stages, tracking the reservoir head
    reached each stage) into a frame the per-stage chart renders directly — so the
    result-row filtering lives in the analyze layer, not the chart.

    Args:
        results: The result comparisons; only hydro ``productivity_mw_per_m3s``
            rows are kept.

    Returns:
        A frame conforming to :data:`_PRODUCTIVITY_PER_STAGE_SCHEMA`, one row per
        (plant, stage). Empty (but typed) when no such rows exist.
    """
    rows = [
        {
            "plant_name": r.entity_name,
            "newave_code": r.newave_code,
            "novomodelo_id": r.novomodelo_id,
            "stage": r.stage,
            "newave_value": r.newave_value,
            "novomodelo_value": r.novomodelo_value,
        }
        for r in results
        if r.entity_type == "hydro" and r.variable == "productivity_mw_per_m3s"
    ]
    if not rows:
        return pl.DataFrame(schema=_PRODUCTIVITY_PER_STAGE_SCHEMA)
    return pl.DataFrame(rows, schema=_PRODUCTIVITY_PER_STAGE_SCHEMA)


def productivity_scatter_errors(
    nw_vals: Sequence[float], cb_vals: Sequence[float]
) -> tuple[float, float]:
    """Mean/max relative error for a static productivity-fidelity scatter.

    Pure numeric core of ``charts.productivity.productivity_comparison_scatter``.
    Pairs ``nw_vals``/``cb_vals`` positionally and keeps
    ``abs(cb - nw) / abs(nw)`` only where ``abs(nw) > 1e-12`` (the source-model
    reference is otherwise too close to zero for a relative error to be
    meaningful).

    Args:
        nw_vals: The source-model reference values.
        cb_vals: The novomodelo-bridge values, aligned positionally with *nw_vals*.

    Returns:
        ``(mean_rel, max_rel)``; both ``0.0`` when no pair clears the
        ``1e-12`` guard (including empty input).
    """
    rel_errs = [
        abs(cb - nw) / abs(nw) for nw, cb in zip(nw_vals, cb_vals) if abs(nw) > 1e-12
    ]
    mean_rel = sum(rel_errs) / len(rel_errs) if rel_errs else 0.0
    max_rel = max(rel_errs) if rel_errs else 0.0
    return mean_rel, max_rel


# ---------------------------------------------------------------------------
# Cost breakdown (per-category Δ/Δ% + totals)
# ---------------------------------------------------------------------------


def cost_percent_deltas(
    categories: Sequence[tuple[str, float, float, str]],
) -> tuple[
    list[tuple[str, float, float, float, float | None, str]],
    float,
    float,
    float,
    float | None,
]:
    """Per-category Δ/Δ% rows (worst-``|Δ|``-first) plus the totals row.

    Pure numeric core of ``charts.costs.cost_breakdown_table``. *categories* is
    the ``(label, newave_sum, novomodelo_sum, color)`` list from
    ``charts.costs._resolve_cost_categories``. Each row's ``pct`` — and the
    totals row's ``total_pct`` — is ``None`` where the source-model
    denominator's magnitude is ``<= 0.01`` (division would be undefined).

    Args:
        categories: The resolved cost categories to diff.

    Returns:
        ``(rows, total_nw, total_cb, total_diff, total_pct)`` where each row is
        ``(label, nw_v, cb_v, diff, pct, color)``, sorted by descending
        ``abs(diff)``.
    """
    rows: list[tuple[str, float, float, float, float | None, str]] = []
    total_nw = 0.0
    total_cb = 0.0
    for label, nw_v, cb_v, color in categories:
        diff = cb_v - nw_v
        pct = (diff / nw_v * 100.0) if abs(nw_v) > 0.01 else None
        rows.append((label, nw_v, cb_v, diff, pct, color))
        total_nw += nw_v
        total_cb += cb_v
    rows.sort(key=lambda r: -abs(r[3]))

    total_diff = total_cb - total_nw
    total_pct = (total_diff / total_nw * 100.0) if abs(total_nw) > 0.01 else None

    return rows, total_nw, total_cb, total_diff, total_pct
