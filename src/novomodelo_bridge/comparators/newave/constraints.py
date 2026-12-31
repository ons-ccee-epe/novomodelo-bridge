"""Generic constraint LHS evaluation from the source model and Novomodelo simulation outputs.

Takes the converted case's generic constraints as novomodelo resolved them
(:class:`~novomodelo_bridge.novomodelo.constraint_expr.ResolvedGenericConstraints`: the
LP's own per-stage coefficients and bounds) and evaluates each constraint's LHS
using both:

- the source model outputs — ``MEDIAS-USIH.CSV`` (``GHIDUH``, ``VARMUH`` per plant
  per stage) and ``int*.out`` (per-line per-stage interchange).
- Novomodelo simulation outputs — per-(scenario, stage, block) values,
  collapsed to one value per (constraint, stage) by weighting blocks by
  their hours and averaging across scenarios.

The output is consumed by the compare-results report's Constraints tab, mirroring the
dashboard's per-constraint LHS-vs-Bound visualisation with a the source model overlay so
the user can see whether a binding constraint matches across the two solvers.
"""

from __future__ import annotations

import polars as pl

from novomodelo_bridge.comparators.code_alignment import Alignment, LineAlignment
from novomodelo_bridge.comparators.newave.results import newave_line_flows
from novomodelo_bridge.novomodelo.constraint_expr import (
    STORAGE_KINDS,
    USEFUL_VOLUME_KINDS,
    ResolvedGenericConstraints,
    unsupported_constraint_ids,
)

_LINE_KINDS = frozenset({"line_direct", "line_reverse", "line_exchange"})

#: The term kinds the source model's stage outputs can value.
_NEWAVE_KINDS = STORAGE_KINDS | _LINE_KINDS | frozenset({"hydro_generation"})


def _study_values(
    nw_hydro_df: pl.DataFrame, variable: str, nw_offset: int
) -> dict[tuple[int, int], float]:
    """One MEDIAS variable by ``(plant code, 0-based stage)``, pre-study left out."""
    if nw_hydro_df.is_empty():
        return {}
    values: dict[tuple[int, int], float] = {}
    for row in nw_hydro_df.filter(pl.col("variable") == variable).iter_rows(named=True):
        stage = int(row["stage"]) - nw_offset
        if stage >= 0:
            values[(int(row["newave_code"]), stage)] = float(row["value"])
    return values


def evaluate_lhs_newave(
    resolved: ResolvedGenericConstraints,
    nw_hydro_df: pl.DataFrame,
    nw_line_means: pl.DataFrame,
    hydros: Alignment,
    lines: LineAlignment,
    nw_offset: int,
) -> pl.DataFrame:
    """Evaluate each constraint's LHS from the source model simulation outputs.

    The constraint terms reference case entity ids. A hydro term reads the deck
    plant whose code is that id, and a line term reads the deck line paired with
    the case line, signed in the case line's direction. A term on a hydro or
    line the deck lacks is left out of the sum, which ``omits_terms`` marks: the
    case's own left-hand side still holds that term.

    The source model outputs are stage-level (block-collapsed) — MEDIAS values are
    monthly means and ``int*.out`` ``TOTAL`` rows already average over blocks weighted
    by their duration. The result therefore has one value per (constraint, stage_0based)
    pair.

    Each term is weighted by novomodelo's own coefficient for that stage, so a
    VminOP term carries the same integrated stored-energy productivity (MWh/hm³)
    on both sides. A useful-volume term reads ``VARMUH`` (useful stored volume)
    directly; an absolute-storage term adds back the plant's ``min_storage_hm3``.

    Parameters
    ----------
    resolved:
        The case's resolved generic constraints.
    nw_hydro_df:
        Output of :func:`novomodelo_bridge.comparators.newave.readers.read_medias_hydro`.
        Columns ``newave_code`` (Int64), ``stage`` (Int64, 1-based as in
        MEDIAS — Sep-start studies use 9 for the first stage),
        ``variable`` (Utf8), ``value`` (Float64).
    nw_line_means:
        Output of
        :func:`novomodelo_bridge.comparators.newave.readers.read_nwlistop_intercambio`.
        One row per directional pair × stage.
    hydros:
        The hydro plants of both sides; names the ones the deck lacks.
    lines:
        The lines of both sides.
    nw_offset:
        MEDIAS stage offset (e.g. 9 for a September-start study).  Used to convert the
        source model 1-based MEDIAS stages to Novomodelo 0-based.

    Returns
    -------
    polars.DataFrame
        Columns: ``constraint_id`` (Int32), ``stage_id`` (Int32, 0-based),
        ``lhs_value`` (Float64), ``omits_terms`` (Boolean).  One row per
        (constraint, stage) pair that has at least one term on a deck entity.  A
        stage missing the value of such a term produces no row (rather than a
        zero); this avoids misrepresenting "no source-model data" as "LHS = 0".
    """
    schema = {
        "constraint_id": pl.Int32,
        "stage_id": pl.Int32,
        "lhs_value": pl.Float64,
        "omits_terms": pl.Boolean,
    }
    skipped = unsupported_constraint_ids(resolved.terms, _NEWAVE_KINDS)
    terms = resolved.terms.filter(~pl.col("constraint_id").is_in(list(skipped)))
    if terms.is_empty():
        return pl.DataFrame(schema=schema)

    hydro_gen = _study_values(nw_hydro_df, "GHIDUH", nw_offset)
    hydro_storage = _study_values(nw_hydro_df, "VARMUH", nw_offset)

    pair_of = {pair.reference.code: pair for pair in lines.pairs}
    deck_flows = newave_line_flows(
        nw_line_means, [pair.reference for pair in lines.pairs], nw_offset
    )
    line_flow = {
        (pair_of[code].compared.code, stage): -value
        if pair_of[code].reversed
        else value
        for (code, stage), value in deck_flows.items()
    }

    lacking_hydros = {plant.code for plant in hydros.only_in_compared}
    paired_lines = {pair.compared.code for pair in lines.pairs}

    # --- Per-(constraint, stage) LHS evaluation ---
    # The source model outputs are stage-level, so a per-block row's terms are
    # read once per stage (the lowest row block carries the stage's coefficients).
    stage_terms = (
        terms.sort(["constraint_id", "stage_id", "block_id"], nulls_last=False)
        .unique(subset=["constraint_id", "stage_id", "term_index"], keep="first")
        .sort(["constraint_id", "stage_id", "term_index"])
    )
    rows: list[dict] = []
    for (cid, stage), group in stage_terms.group_by(
        ["constraint_id", "stage_id"], maintain_order=True
    ):
        contributions: list[float] = []
        for term in group.iter_rows(named=True):
            vtype = term["variable_kind"]
            eid = int(term["entity_id"])
            if vtype in _LINE_KINDS:
                if eid not in paired_lines:
                    continue
            elif eid in lacking_hydros:
                continue
            if vtype in USEFUL_VOLUME_KINDS:
                val = hydro_storage.get((eid, stage))
            elif vtype in ("hydro_storage", "hydro_storage_final"):
                useful = hydro_storage.get((eid, stage))
                val = (
                    useful + resolved.min_storage.get(eid, 0.0)
                    if useful is not None
                    else None
                )
            elif vtype == "hydro_generation":
                val = hydro_gen.get((eid, stage))
            elif vtype == "line_direct":
                # ``line_direct`` is the non-negative flow in the canonical
                # (src<tgt) direction. The source model int*.out gives a single
                # signed value per (stage, pair); we take its positive part as the
                # stage-mean approximation. Per-block decomposition would require
                # parsing the per-patamar rows separately.
                signed = line_flow.get((eid, stage))
                val = max(0.0, signed) if signed is not None else None
            elif vtype == "line_reverse":
                signed = line_flow.get((eid, stage))
                val = max(0.0, -signed) if signed is not None else None
            else:  # line_exchange (signed net flow)
                val = line_flow.get((eid, stage))
            if val is None:
                break
            contributions.append(float(term["coefficient"]) * val)
        else:
            if contributions:
                rows.append(
                    {
                        "constraint_id": cid,
                        "stage_id": stage,
                        "lhs_value": sum(contributions),
                        "omits_terms": len(contributions) < group.height,
                    }
                )

    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows).with_columns(
        pl.col("constraint_id").cast(pl.Int32),
        pl.col("stage_id").cast(pl.Int32),
        pl.col("lhs_value").cast(pl.Float64),
    )
