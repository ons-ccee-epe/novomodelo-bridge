"""Network conversion for DECOMP-like decks (``SB`` + ``CD`` → ``buses.json``,
``IA`` → ``lines.json`` and the line bounds).

Declared subsystems become buses. Each ``CD`` curve of a subsystem becomes one
deficit segment of its bus, in curve order, and every segment but the last
takes as its base depth the hours-weighted mean of its depth over every stage
and block of the calendar. A subsystem without a ``CD`` record and the
implicit transhipment node, a converter-created zero-load bus, get no segment
list and inherit the global curve.

Novomodelo takes one cost per deficit segment (gap C38), so a curve whose cost
varies across load blocks or stages is refused, as are ``CD`` limits that add
up to less than 100 % of a load block.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import pandas as pd
import pyarrow as pa

from novomodelo_bridge.core.bus_deficit import (
    BusDeficitCurve,
    DeficitCurveDefect,
    bus_deficit_override_table,
    deficit_curve_violation,
)
from novomodelo_bridge.core.diagnostics import counted
from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.core.pandas_utils import as_float, as_frame, as_int
from novomodelo_bridge.novomodelo import schemas as novomodelo_schemas

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from idecomp.decomp import Dadger

    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.id_map import DecompIdMap
    from novomodelo_bridge.decomp.temporal import OperativeStage

_COST_COLUMN = re.compile(r"^custo_(\d+)$")
_LIMIT_COLUMN = re.compile(r"^limite_superior_(\d+)$")
_FULL_DEPTH_PERCENT = 100.0
# One-decimal limits that add to 100 % in the file can sum a few ulps below it
# in binary; the tolerance is far under the file's 0.1 % resolution.
_LIMIT_SUM_TOLERANCE = 1e-9
_DADGER = "dadger.rvN"


def bus_deficit_costs(dadger: Dadger) -> dict[int, float]:
    """Extract one deficit cost per subsystem code from the ``CD`` records.

    Accepts only one curve per subsystem at 100 % depth, with one cost uniform
    across blocks and across every declared stage.

    Raises
    ------
    UnsupportedSourceError
        A subsystem's ``CD`` records fall outside that shape.
    """
    cd = as_frame(dadger.cd(df=True))
    if cd is None or cd.empty:
        return {}

    cost_columns = [c for c in cd.columns if _COST_COLUMN.match(c)]
    limit_columns = [c for c in cd.columns if _LIMIT_COLUMN.match(c)]

    costs: dict[int, float] = {}
    for code, group in cd.groupby("codigo_submercado"):
        code = as_int(code)
        curves = sorted(
            as_int(curve) for curve in group["codigo_curva"].dropna().unique()
        )
        if len(curves) > 1:
            listed = ", ".join(str(curve) for curve in curves)
            raise UnsupportedSourceError(
                f"dadger.rvN gives subsystem {code} "
                f"{counted(len(curves), 'CD deficit curve')} ({listed}). More "
                "than one deficit curve per subsystem is not converted yet, so "
                "give the subsystem a single CD curve.",
                path=_DADGER,
                field="CD codigo_curva",
            )
        values: set[float] = set()
        for _, row in group.iterrows():
            for column in cost_columns:
                value = row[column]
                if not pd.isna(value):
                    values.add(float(value))
            for column in limit_columns:
                limit = row[column]
                if not pd.isna(limit) and float(limit) != _FULL_DEPTH_PERCENT:
                    raise UnsupportedSourceError(
                        f"dadger.rvN limits the CD deficit curve of subsystem "
                        f"{code} to {float(limit):g} % of the load. A deficit "
                        "curve that does not cover the whole load is not "
                        "converted yet, so give every block of the curve a "
                        f"limit of {_FULL_DEPTH_PERCENT:g} %.",
                        path=_DADGER,
                        field="CD limite_superior",
                    )
        if not values:
            raise ValueError(f"subsystem {code}: the CD records give no deficit cost")
        if len(values) > 1:
            listed = ", ".join(f"{value:g}" for value in sorted(values))
            # TRACKED NOVOMODELO-GAP (C38): the source model prices the deficit
            # per stage and block, novomodelo takes one cost per bus deficit
            # segment. Remove when novomodelo accepts stage-varying deficit costs.
            raise UnsupportedSourceError(
                f"dadger.rvN gives subsystem {code} different CD deficit costs "
                f"across blocks and stages ({listed}). The case carries "
                "one deficit cost per subsystem, so give every block and stage "
                "of its CD curve the same cost.",
                path=_DADGER,
                field="CD custo",
            )
        costs[code] = values.pop()
    return costs


@dataclass(frozen=True)
class SubsystemDeficitCurve:
    """One ``CD`` subsystem's deficit curves, each curve one deficit step."""

    code: int
    costs: tuple[float, ...]
    """One cost per curve in R$/MWh, in ascending ``codigo_curva``."""
    limits: tuple[tuple[tuple[float | None, ...], ...], ...]
    """``limits[stage][block][curve]`` in percent of the load; the last curve's
    entry is ``None``, as it takes the load the others leave."""


@dataclass(frozen=True)
class DecompDeficitCurves:
    """The ``CD`` deficit curves, subsystems in ascending code, and ``max_cost``,
    the highest cost over every curve of every subsystem in R$/MWh."""

    subsystems: tuple[SubsystemDeficitCurve, ...]
    max_cost: float


def _record_in_effect(records: pd.DataFrame, stage_index: int) -> pd.Series:
    """The latest of a curve's *records* (sorted by ``estagio``) declared at or
    before the 0-based calendar stage."""
    return records[records["estagio"] <= stage_index + 1].iloc[-1]


def _curve_records(code: int, curve: int, records: pd.DataFrame) -> pd.DataFrame:
    """A curve's *records* sorted by ``estagio``, refused when the curve has no
    record at stage 1."""
    curve_records = records[records["codigo_curva"] == curve].sort_values(
        "estagio", kind="stable"
    )
    first = as_int(curve_records["estagio"].iloc[0])
    if first > 1:
        raise UnsupportedSourceError(
            f"dadger.rvN first declares CD deficit curve {curve} of subsystem "
            f"{code} at stage {first}. A deficit curve that starts after the "
            "first stage is not converted yet, so declare every CD curve of "
            "the subsystem at stage 1.",
            path=_DADGER,
            field="CD estagio",
        )
    return curve_records


def _check_stage_range(code: int, records: pd.DataFrame, stages: int) -> None:
    """Refuse a record on a stage outside the calendar's *stages*, whichever
    curve it belongs to."""
    outside = records[
        records["codigo_curva"].notna()
        & ((records["estagio"] < 1) | (records["estagio"] > stages))
    ]
    if not outside.empty:
        row = outside.iloc[0]
        raise FieldParseError(
            f"dadger.rvN gives CD deficit curve {as_int(row['codigo_curva'])} of "
            f"subsystem {code} a record at stage {as_int(row['estagio'])}, "
            f"outside the study's stages 1 to {stages}.",
            path=_DADGER,
            field="CD estagio",
        )


def _curve_pairs(
    code: int,
    curve: int,
    records: pd.DataFrame,
    calendar: Sequence[OperativeStage],
) -> list[list[tuple[float, float]]]:
    """A curve's ``(limit %, cost)`` pairs as ``[stage][block]``, each stage read
    through its own block count; refused when the record in effect leaves a
    block's cost or limit blank, which reaches here as NaN or, when no record of
    the deck is that wide, as a missing column."""
    pairs: list[list[tuple[float, float]]] = []
    for stage in calendar:
        row = _record_in_effect(records, stage.index)
        stage_pairs: list[tuple[float, float]] = []
        for block in range(len(stage.block_hours)):
            cost = row.get(f"custo_{block + 1}")
            limit = row.get(f"limite_superior_{block + 1}")
            for what, field, value in (
                ("cost", "CD custo", cost),
                ("limit", "CD limite_superior", limit),
            ):
                if pd.isna(value):
                    raise FieldParseError(
                        f"dadger.rvN gives CD deficit curve {curve} of subsystem "
                        f"{code} no {what} for load block {block + 1} of stage "
                        f"{stage.index + 1}; the record in effect must give a "
                        "cost and a limit for each load block of the stage.",
                        path=_DADGER,
                        field=field,
                    )
            stage_pairs.append((as_float(limit), as_float(cost)))
        pairs.append(stage_pairs)
    return pairs


def _single_cost(
    code: int, curve: int, pairs: Sequence[Sequence[tuple[float, float]]]
) -> float:
    costs = {cost for stage in pairs for _, cost in stage}
    if len(costs) > 1:
        listed = ", ".join(f"{cost:g}" for cost in sorted(costs))
        # TRACKED NOVOMODELO-GAP (C38): the source model prices the deficit
        # per stage and block, novomodelo takes one cost per bus deficit
        # segment. Remove when novomodelo accepts stage-varying deficit costs.
        raise UnsupportedSourceError(
            f"dadger.rvN gives CD deficit curve {curve} of subsystem {code} "
            f"different costs across load blocks and stages ({listed}). The "
            "case carries one cost per deficit curve, so give every load "
            "block and stage of the curve the same cost.",
            path=_DADGER,
            field="CD custo",
        )
    return costs.pop()


def _cell_limits(
    code: int, stage: int, block: int, limits: tuple[float, ...]
) -> tuple[float | None, ...]:
    """A cell's *limits* with the last one open, refused when they sum to under
    the whole load; the sum takes the last limit before it is discarded."""
    total = sum(limits)
    if total < _FULL_DEPTH_PERCENT - _LIMIT_SUM_TOLERANCE:
        raise UnsupportedSourceError(
            f"dadger.rvN gives subsystem {code} CD deficit limits that add up "
            f"to {total:g} % of the load at stage {stage + 1}, load block "
            f"{block + 1}. The part of the load above them, which DECOMP "
            "covers only at its maximum deficit cost, is not converted yet, "
            "so make the CD limits of each load block add up to at least "
            f"{_FULL_DEPTH_PERCENT:g} %.",
            path=_DADGER,
            field="CD limite_superior",
        )
    return (*limits[:-1], None)


def _check_cell_curve(
    code: int,
    curves: Sequence[int],
    costs: Sequence[float],
    stage: int,
    block: int,
    limits: Sequence[float],
) -> None:
    """Refuse a cell's curve that novomodelo rejects, the costs before the
    limits. *curves* are the deck curve numbers in the order of *costs*; the
    rule takes *limits* in percent with the last one open."""
    violation = deficit_curve_violation(costs, (*limits[:-1], None))
    if violation is None:
        return
    subject = (
        f"dadger.rvN gives CD deficit curve {curves[violation.segment]} of "
        f"subsystem {code}"
    )
    match violation.kind:
        case DeficitCurveDefect.COST_NOT_POSITIVE:
            raise FieldParseError(
                f"{subject} a cost of {violation.value:.2f}; every deficit cost "
                "must be above 0.",
                path=_DADGER,
                field="CD custo",
            )
        case DeficitCurveDefect.COST_NOT_INCREASING:
            raise FieldParseError(
                f"{subject} a cost of {violation.value:.2f}, not above the "
                f"{violation.previous:.2f} of curve {curves[violation.segment - 1]}; "
                "costs must increase from curve to curve.",
                path=_DADGER,
                field="CD custo",
            )
        case DeficitCurveDefect.DEPTH_NOT_FINITE | DeficitCurveDefect.DEPTH_NEGATIVE:
            raise FieldParseError(
                f"{subject} a limit of {violation.value:g} % at stage "
                f"{stage + 1}, load block {block + 1}; it must be a number of 0 "
                "or more.",
                path=_DADGER,
                field="CD limite_superior",
            )
        case DeficitCurveDefect.DEPTH_MISSING | DeficitCurveDefect.DEPTH_ON_LAST:
            raise AssertionError(f"unreachable deficit-curve defect {violation.kind}")


def _subsystem_curve(
    code: int, records: pd.DataFrame, calendar: Sequence[OperativeStage]
) -> SubsystemDeficitCurve:
    _check_stage_range(code, records, len(calendar))
    curves = [
        as_int(curve) for curve in sorted(records["codigo_curva"].dropna().unique())
    ]
    curve_records = {curve: _curve_records(code, curve, records) for curve in curves}
    curve_pairs = {
        curve: _curve_pairs(code, curve, curve_records[curve], calendar)
        for curve in curves
    }
    costs = tuple(
        _single_cost(code, curve, pairs) for curve, pairs in curve_pairs.items()
    )
    cells = [
        [
            tuple(pairs[t][block][0] for pairs in curve_pairs.values())
            for block in range(len(stage.block_hours))
        ]
        for t, stage in enumerate(calendar)
    ]
    if costs:
        for t, stage_cells in enumerate(cells):
            for block, cell in enumerate(stage_cells):
                _check_cell_curve(code, curves, costs, t, block, cell)
    limits = tuple(
        tuple(
            _cell_limits(code, t, block, cell) for block, cell in enumerate(stage_cells)
        )
        for t, stage_cells in enumerate(cells)
    )
    return SubsystemDeficitCurve(code=code, costs=costs, limits=limits)


def deficit_curves(
    dadger: Dadger,
    calendar: Sequence[OperativeStage],
    dp_loads: Mapping[tuple[int, int], Sequence[float]],
    id_map: DecompIdMap,
) -> DecompDeficitCurves:
    """Each ``CD`` subsystem's deficit curves, the one source of their order.

    A curve's record in effect at a calendar stage is its latest record from
    that stage or earlier, read for the stage's own load blocks. The refusals
    come in this order: stage range, a late curve, blank pairs, differing
    costs, the curve rule, the limit sums, a loaded subsystem with no ``CD``
    record, then a deck with no ``CD`` record. A subsystem with a ``CD``
    record is a real bus whatever its load; one without is fictitious when
    its load is zero at every stage.

    *dp_loads* is ``{(bus_id, stage_index): (MW per block)}`` as
    :func:`~novomodelo_bridge.decomp.load.dp_block_loads` returns it, where a
    missing key is zero load.

    Raises
    ------
    FieldParseError
        A record is on a stage outside the calendar, the record in effect
        leaves a load block's cost or limit blank, costs are not above 0 or do
        not increase from curve to curve, or a limit that is not the last
        curve's is negative or not finite.
    UnsupportedSourceError
        A curve's first record is after stage 1, its cost differs across the
        load blocks and stages it uses, a load block's limits add up to less
        than 100 %, a subsystem with load has no ``CD`` record, or no
        subsystem has one.
    """
    cd = as_frame(dadger.cd(df=True))
    subsystems = (
        ()
        if cd is None or cd.empty
        else tuple(
            _subsystem_curve(as_int(code), records, calendar)
            for code, records in cd.groupby("codigo_submercado")
        )
    )
    priced = {subsystem.code for subsystem in subsystems}
    for code in sorted(id_map.bus_codes):
        if code in priced:
            continue
        bus_id = id_map.bus_id(code)
        for t in range(len(calendar)):
            if any(load > 0.0 for load in dp_loads.get((bus_id, t), ())):
                raise UnsupportedSourceError(
                    f"dadger.rvN gives subsystem {code} a DP load at stage "
                    f"{t + 1} but no CD deficit curve. The DECOMP default "
                    "deficit cost is not converted yet, so give subsystem "
                    f"{code} a CD deficit curve.",
                    path=_DADGER,
                    field="CD codigo_submercado",
                )
    if not subsystems:
        raise UnsupportedSourceError(
            "dadger.rvN gives no subsystem a CD deficit curve. The DECOMP "
            "default deficit cost is not converted yet, so give the "
            "subsystems CD deficit curves.",
            path=_DADGER,
            field="CD codigo_submercado",
        )
    return DecompDeficitCurves(
        subsystems=subsystems,
        max_cost=max(cost for subsystem in subsystems for cost in subsystem.costs),
    )


def bus_deficit_curves(
    curves: DecompDeficitCurves,
    dp_loads: Mapping[tuple[int, int], Sequence[float]],
    id_map: DecompIdMap,
    calendar: Sequence[OperativeStage],
) -> tuple[BusDeficitCurve, ...]:
    """One curve per ``CD`` subsystem that is a bus, each depth in MW.

    The depth of a curve step is its limit, in percent, of the ``DP`` load of
    that stage and block: the step's width, not a cumulative depth, and null
    for the last step. *dp_loads* must be the ``DP``-only mapping of
    :func:`~novomodelo_bridge.decomp.load.dp_block_loads`; a pair it lacks has
    load 0 and a load shorter than the stage's block count raises
    ``IndexError``. A ``CD`` code outside *id_map* gets no curve.
    """
    buses = []
    for subsystem in curves.subsystems:
        if subsystem.code not in id_map.bus_codes:
            continue
        bus_id = id_map.bus_id(subsystem.code)
        depths_mw = []
        for t, stage in enumerate(calendar):
            blocks = len(stage.block_hours)
            loads = dp_loads.get((bus_id, t), (0.0,) * blocks)
            depths_mw.append(
                tuple(
                    tuple(
                        None if limit is None else limit / 100.0 * loads[block]
                        for limit in subsystem.limits[t][block]
                    )
                    for block in range(blocks)
                )
            )
        buses.append(BusDeficitCurve(bus_id, subsystem.costs, tuple(depths_mw)))
    return tuple(buses)


def convert_bus_deficit_overrides(
    curves: DecompDeficitCurves,
    dp_loads: Mapping[tuple[int, int], Sequence[float]],
    id_map: DecompIdMap,
    calendar: Sequence[OperativeStage],
) -> pa.Table | None:
    """Build ``constraints/penalty_overrides_bus_deficit.parquet``.

    One row per (bus with 2 or more curves, calendar stage, block, curve), the
    depths of :func:`bus_deficit_curves`. Returns ``None`` when no bus
    qualifies.
    """
    return bus_deficit_override_table(
        bus_deficit_curves(curves, dp_loads, id_map, calendar),
        [len(stage.block_hours) for stage in calendar],
    )


def _base_depths_mw(
    curve: BusDeficitCurve, calendar: Sequence[OperativeStage]
) -> list[float]:
    """The base depth of every segment of *curve* but the last: its MW depths
    weighted by block hours over every stage and block at once, never a mean of
    stage means."""
    cells = [
        (hours, depths)
        for stage, stage_depths in zip(calendar, curve.depths_mw, strict=True)
        for hours, depths in zip(stage.block_hours, stage_depths, strict=True)
    ]
    total_hours = sum(hours for hours, _ in cells)
    return [
        sum(hours * as_float(depths[segment]) for hours, depths in cells) / total_hours
        for segment in range(len(curve.costs) - 1)
    ]


def convert_buses(
    case: DecompCase,
    id_map: DecompIdMap,
    deficit_curves: DecompDeficitCurves,
    dp_loads: Mapping[tuple[int, int], Sequence[float]],
) -> dict:
    """Build the ``buses.json`` dict from ``SB`` + ``CD`` records.

    Buses model subsystems, which have no commissioning date; the study
    start date serves as the canonical-ordering key. A subsystem with ``CD``
    curves gets one deficit segment per curve, whatever its load. Buses
    without a ``CD`` record (the transhipment bus and any subsystem the deck
    leaves without one) omit ``deficit_segments`` and defer to the global
    default; each has zero ``DP`` load at every stage, because
    :func:`deficit_curves` refuses a subsystem with load and no ``CD`` record.

    *dp_loads* is the ``DP``-only mapping of
    :func:`~novomodelo_bridge.decomp.load.dp_block_loads`.
    """
    curves = {
        curve.bus_id: curve
        for curve in bus_deficit_curves(deficit_curves, dp_loads, id_map, case.calendar)
    }
    op_date = case.start_date.isoformat()

    buses: list[dict] = []
    for code in id_map.bus_codes:
        bus_id = id_map.bus_id(code)
        entry: dict = {
            "id": bus_id,
            "name": id_map.bus_name(bus_id),
            "operational_start_date": op_date,
        }
        if (curve := curves.get(bus_id)) is not None:
            depths = [*_base_depths_mw(curve, case.calendar), None]
            entry["deficit_segments"] = [
                {"depth_mw": depth, "cost": cost}
                for depth, cost in zip(depths, curve.costs, strict=True)
            ]
        buses.append(entry)

    buses.append(
        {
            "id": id_map.transhipment_bus_id,
            "name": id_map.bus_name(id_map.transhipment_bus_id),
            "operational_start_date": op_date,
        }
    )

    return {
        "$schema": novomodelo_schemas.schema_url_for("system/buses.json"),
        "buses": buses,
    }


def fictitious_bus_ids(
    curves: DecompDeficitCurves, id_map: DecompIdMap
) -> frozenset[int]:
    """Bus ids that carry no market: SB subsystems without a CD record, plus the transhipment bus.

    :func:`deficit_curves` refuses an SB subsystem with load and no CD record,
    so every SB bus returned has no CD record and zero load at every stage. A
    subsystem with a CD record is never returned, whatever its load.
    """
    priced = {subsystem.code for subsystem in curves.subsystems}
    return frozenset(
        id_map.bus_id(code) for code in id_map.bus_codes if code not in priced
    ) | {id_map.transhipment_bus_id}


def _ia_dense(
    dadger: Dadger,
    calendar: Sequence[OperativeStage],
) -> dict[tuple[str, str], list[dict]]:
    """Read ``IA`` into dense per-stage per-block limits per exchange pair.

    Returns ``{(name_de, name_para): [{"de_para": [...], "para_de": [...]}
    per stage]}`` with declared stages forward-filled (stage 1 mandatory).
    """
    ia = as_frame(dadger.ia(df=True))
    if ia is None or ia.empty:
        return {}

    declared: dict[tuple[str, str], dict[int, dict]] = {}
    for _, row in ia.iterrows():
        stage_index = int(row["estagio"]) - 1
        if not 0 <= stage_index < len(calendar):
            raise ValueError(
                f"IA stage {int(row['estagio'])} outside the calendar "
                f"(1..{len(calendar)})"
            )
        n_blocks = len(calendar[stage_index].block_hours)

        def _limits(
            prefix: str, row: pd.Series = row, n: int = n_blocks
        ) -> list[float]:
            values = []
            for k in range(1, n + 1):
                value = row[f"{prefix}_{k}"]
                if pd.isna(value):
                    raise ValueError(
                        f"IA {row['nome_submercado_de']}-"
                        f"{row['nome_submercado_para']} stage "
                        f"{int(row['estagio'])}: missing {prefix}_{k}"
                    )
                values.append(float(value))
            return values

        pair = (
            str(row["nome_submercado_de"]).strip(),
            str(row["nome_submercado_para"]).strip(),
        )
        declared.setdefault(pair, {})[stage_index] = {
            "de_para": _limits("limite_de_para"),
            "para_de": _limits("limite_para_de"),
        }

    dense: dict[tuple[str, str], list[dict]] = {}
    for pair, stages in declared.items():
        if 0 not in stages:
            raise ValueError(
                f"IA pair {pair[0]}-{pair[1]} does not declare stage 1; "
                "sparse-stage inheritance has no base"
            )
        per_stage: list[dict] = []
        for stage in calendar:
            per_stage.append(
                stages.get(stage.index, per_stage[-1] if per_stage else {})
            )
        dense[pair] = per_stage
    return dense


_LINE_BOUNDS_SCHEMA = pa.schema(
    [
        pa.field("line_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("block_id", pa.int32(), nullable=True),
        pa.field("direct_mw", pa.float64(), nullable=False),
        pa.field("reverse_mw", pa.float64(), nullable=False),
    ]
)


def convert_lines(
    case: DecompCase,
    id_map: DecompIdMap,
) -> tuple[dict, pa.Table]:
    """Convert the ``IA`` exchange network.

    Returns ``(lines.json dict, line_bounds table)``: one line per declared
    pair, plus a ``line_bounds`` table carrying a stage-level base row
    (``block_id = None``) whose direct/reverse capacity is the maximum block
    limit of each direction, and — only for (line, stage) entries whose
    blocks actually differ from that base — one per-block override row
    (``block_id = 0..n-1``) per declared block. Base and block rows coexist
    (novomodelo rule 36). Block rows carry the ``IA`` record's own per-block
    limit as an absolute MW value, read directly with no factor round-trip.
    The unbounded sentinel (99999) passes through as a plain large capacity.
    """
    calendar = case.calendar
    dense = _ia_dense(case.dadger, calendar)
    op_date = case.start_date.isoformat()

    pairs = sorted(
        dense,
        key=lambda p: (id_map.bus_id_by_name(p[0]), id_map.bus_id_by_name(p[1])),
    )

    lines: list[dict] = []
    bounds_line_ids: list[int] = []
    bounds_stage_ids: list[int] = []
    bounds_direct: list[float] = []
    bounds_reverse: list[float] = []
    bounds_block_ids: list[int | None] = []

    for line_id, pair in enumerate(pairs):
        per_stage = dense[pair]
        base_first = per_stage[0]
        lines.append(
            {
                "id": line_id,
                "name": f"{pair[0]}-{pair[1]}",
                "operational_start_date": op_date,
                "source_bus_id": id_map.bus_id_by_name(pair[0]),
                "target_bus_id": id_map.bus_id_by_name(pair[1]),
                "capacity": {
                    "direct_mw": max(base_first["de_para"]),
                    "reverse_mw": max(base_first["para_de"]),
                },
            }
        )
        for stage in calendar:
            limits = per_stage[stage.index]
            direct_base = max(limits["de_para"])
            reverse_base = max(limits["para_de"])
            bounds_line_ids.append(line_id)
            bounds_stage_ids.append(stage.index)
            bounds_direct.append(direct_base)
            bounds_reverse.append(reverse_base)
            bounds_block_ids.append(None)

            # Per-block rows carry the IA record's own de_para/para_de
            # values directly, as absolute MW — no factor round-trip, so
            # no division and no reconstruction error. A block whose limit
            # is 0.0 is an ordinary bound (direct_mw = 0.0 / reverse_mw = 0.0),
            # not a sentinel to skip.
            blocks = list(zip(limits["de_para"], limits["para_de"], strict=True))
            uniform = all(d == direct_base and r == reverse_base for d, r in blocks)
            if not uniform:
                for b, (d, r) in enumerate(blocks):
                    bounds_line_ids.append(line_id)
                    bounds_stage_ids.append(stage.index)
                    bounds_direct.append(d)
                    bounds_reverse.append(r)
                    bounds_block_ids.append(b)

    bounds = pa.table(
        {
            "line_id": pa.array(bounds_line_ids, type=pa.int32()),
            "stage_id": pa.array(bounds_stage_ids, type=pa.int32()),
            "block_id": pa.array(bounds_block_ids, type=pa.int32()),
            "direct_mw": pa.array(bounds_direct, type=pa.float64()),
            "reverse_mw": pa.array(bounds_reverse, type=pa.float64()),
        },
        schema=_LINE_BOUNDS_SCHEMA,
    )
    return (
        {
            "$schema": novomodelo_schemas.schema_url_for("system/lines.json"),
            "lines": lines,
        },
        bounds,
    )


#: The converter-created SE<->IV line's fixed name -- the
#: transshipment link that carries Itaipu's 60 Hz output into SE, mirroring
#: the ``"{de}-{para}"`` naming convention IA lines get above.
_IV_SE_LINE_NAME = "IV-SE"

#: idecomp's ``df=True`` accessor expands the ``RI`` register's per-patamar
#: ``geracao_maxima_60_hz`` list the same way it expands ``carga_ande``
#: (mirrors ``libs_electrical._CARGA_ANDE_COLUMN``): one
#: ``geracao_maxima_60_hz_{k}`` column per patamar slot, a row's own slots
#: beyond its declared patamar count reading back as ``NaN``.
_GERACAO_MAXIMA_60HZ_COLUMN = re.compile(r"^geracao_maxima_60_hz_(\d+)$")

#: The source model's own "no limit" numeric idiom for an exchange pair --
#: the exact value :func:`convert_lines` already passes through as ordinary
#: ``IA`` data (see its own docstring). Reused verbatim, never invented, as
#: the converter-created SE<->IV line's capacity when the deck carries no
#: ``RI`` register to size the 60 Hz half.
_UNBOUNDED_LINE_CAPACITY_MW = 99999.0


class _RiRegisters(Protocol):
    def ri(self, *, df: bool) -> object: ...


def _itaipu_60hz_capacity_mw(dadger: _RiRegisters) -> float:
    """The SE<->IV line's capacity: the largest declared ``RI``
    ``geracao_maxima_60_hz`` value across every stage and patamar, or
    :data:`_UNBOUNDED_LINE_CAPACITY_MW` when the deck carries no ``RI``
    register at all.

    An absent register means "no limit", not zero -- the line must never
    bind the 60 Hz output.
    """
    ri = as_frame(dadger.ri(df=True))
    if ri is None or ri.empty:
        return _UNBOUNDED_LINE_CAPACITY_MW
    columns = [c for c in ri.columns if _GERACAO_MAXIMA_60HZ_COLUMN.match(c)]
    values = [
        float(row[column])
        for _, row in ri.iterrows()
        for column in columns
        if not pd.isna(row[column])
    ]
    return max(values) if values else _UNBOUNDED_LINE_CAPACITY_MW


def append_iv_se_line(
    case: DecompCase,
    *,
    lines_doc: dict,
    line_bounds: pa.Table,
    source_bus_id: int,
    target_bus_id: int,
    capacity_mw: float,
) -> tuple[dict, pa.Table]:
    """Append the converter-created ``IV-SE`` line to a :func:`convert_lines` result.

    Unconditional on Itaipu detection alone: the caller decides whether
    Itaipu (code 66) is operated and only calls this when it is, so a deck
    that never operates Itaipu stays byte-identical to today. But before
    synthesizing, this checks whether *lines_doc*
    already carries a line connecting *source_bus_id* and *target_bus_id*
    (as an unordered pair -- the deck's own ``IA`` line may run either
    direction). When one exists, the ``IV`` bus is not islanded: the deck's
    own line already wires it, and carries the source model's own capacity
    rather than the unbounded sentinel, so this is a no-op --
    *lines_doc*/*line_bounds* are returned unchanged.

    Otherwise (the genuinely-islanded case) it synthesizes exactly as
    before: the new line's id is the next free id after every ``IA`` line
    (``len(lines_doc["lines"])``), so the existing lines are never
    renumbered and ``constraints.build_fi_line_map`` stays stable.

    Mirrors :func:`convert_lines`'s own ``lines.json`` entry and stage-level
    ``line_bounds`` base-row (``block_id = None``) shape -- one base row per
    calendar stage, no per-block override rows (this link carries no
    per-block data of its own). Both directions share *capacity_mw* since
    the source model declares no separate reverse limit for this
    converter-created link.
    """
    calendar = case.calendar
    pair = frozenset({source_bus_id, target_bus_id})
    existing_line = next(
        (
            line
            for line in lines_doc["lines"]
            if frozenset({line["source_bus_id"], line["target_bus_id"]}) == pair
        ),
        None,
    )
    if existing_line is not None:
        # The deck's own IA register already wires this pair (with its real
        # capacity), so the converter-created IV-SE line is a no-op here.
        return lines_doc, line_bounds

    line_id = len(lines_doc["lines"])
    new_line = {
        "id": line_id,
        "name": _IV_SE_LINE_NAME,
        "operational_start_date": case.start_date.isoformat(),
        "source_bus_id": source_bus_id,
        "target_bus_id": target_bus_id,
        "capacity": {"direct_mw": capacity_mw, "reverse_mw": capacity_mw},
    }
    extended_lines_doc = {**lines_doc, "lines": [*lines_doc["lines"], new_line]}

    n_stages = len(calendar)
    new_bounds = pa.table(
        {
            "line_id": pa.array([line_id] * n_stages, type=pa.int32()),
            "stage_id": pa.array([s.index for s in calendar], type=pa.int32()),
            "block_id": pa.array([None] * n_stages, type=pa.int32()),
            "direct_mw": pa.array([capacity_mw] * n_stages, type=pa.float64()),
            "reverse_mw": pa.array([capacity_mw] * n_stages, type=pa.float64()),
        },
        schema=_LINE_BOUNDS_SCHEMA,
    )
    return extended_lines_doc, pa.concat_tables([line_bounds, new_bounds])


class _UeRegisters(Protocol):
    def ue(self, *, df: bool) -> object: ...


def pumping_station_id_map(dadger: _UeRegisters) -> dict[int, int]:
    """``{codigo_usina: 0-based pumping-station id}`` — the single authority
    for ``UE`` id assignment.

    The id is the row's position in ``codigo_usina``-sorted order — exactly
    what :func:`convert_pumping_stations` assigns via ``len(stations)``.
    ``single_term_bounds.single_term_bound_contributions``'s ``QBOM`` path
    resolves its pumping-station entity id through this same map (its
    ``pumping_station_ids`` argument), since the QBOM term's ``code`` is a
    pumping-station ``codigo_usina``, not a hydro one.
    """
    ue = as_frame(dadger.ue(df=True))
    if ue is None or ue.empty:
        return {}
    codes = sorted(int(c) for c in ue["codigo_usina"])
    return {code: station_id for station_id, code in enumerate(codes)}


def convert_pumping_stations(
    case: DecompCase,
    id_map: DecompIdMap,
) -> dict:
    """Convert the ``UE`` pumping stations (1:1).

    Water is lifted from the downstream plant to the upstream one; both
    must be operated plants. Station ids come from
    :func:`pumping_station_id_map`, the single authority for ``UE`` id
    assignment.
    """
    dadger = case.dadger
    ue = as_frame(dadger.ue(df=True))
    if ue is None or ue.empty:
        return {
            "$schema": novomodelo_schemas.schema_url_for(
                "system/pumping_stations.json"
            ),
            "pumping_stations": [],
        }

    station_ids = pumping_station_id_map(dadger)
    op_date = case.start_date.isoformat()
    stations: list[dict] = []
    for _, row in ue.sort_values("codigo_usina").iterrows():
        code = int(row["codigo_usina"])
        name = str(row["nome_usina"]).strip()
        source = int(row["codigo_usina_jusante"])
        destination = int(row["codigo_usina_montante"])
        stations.append(
            {
                "id": station_ids[code],
                "name": name,
                "operational_start_date": op_date,
                "bus_id": id_map.bus_id(int(row["codigo_submercado"])),
                "source_hydro_id": id_map.hydro_id(source),
                "destination_hydro_id": id_map.hydro_id(destination),
                "consumption_mw_per_m3s": float(row["taxa_consumo"]),
                "flow": {
                    "min_m3s": float(row["vazao_minima_bombeavel"]),
                    "max_m3s": float(row["vazao_maxima_bombeavel"]),
                },
            }
        )
    return {
        "$schema": novomodelo_schemas.schema_url_for("system/pumping_stations.json"),
        "pumping_stations": stations,
    }
