"""Network entity converter: maps the source model bus and line data to Novomodelo network
JSON."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime

import pandas as pd
import pyarrow as pa
from inewave.newave.modelos.micropenalidades import (
    BlocoCorteGeracaoEolica,
    BlocoExcessoEnergia,
    BlocoIntercambio,
    BlocoMicropenalidade,
    BlocoTurbinamentoPeriodosIndividualizados,
    BlocoVertimentoControlavel,
    BlocoVertimentoFioDagua,
    BlocoVertimentoPeriodosIndividualizados,
    BlocoVolumeDesviadoCanalDesvio,
)

from novomodelo_bridge.core.bus_deficit import (
    BusDeficitCurve,
    DeficitCurveDefect,
    bus_deficit_override_table,
    deficit_curve_violation,
)
from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    counted,
    emit,
    unreadable_file_diagnostic,
)
from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.core.pandas_utils import is_na
from novomodelo_bridge.core.penalties import (
    PCORTEOL,
    PEXC,
    PINT,
    SOURCE_FLOW_MICRO_PENALTIES,
    FlowMicroPenalties,
    hydro_penalty_costs,
)
from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.filling import month_hours
from novomodelo_bridge.newave.horizon import (
    POST_STUDY_YEAR,
    StudyHorizon,
    historical_start_date,
    stage_dates_for,
    study_start,
)
from novomodelo_bridge.newave.id_map import NewaveIdMap, deficit_block_codes
from novomodelo_bridge.novomodelo import schemas as novomodelo_schemas

_LOG = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Penalty conversion constants
# --------------------------------------------------------------------------
#
# Source: The source model User Manual v30 (the source model/ONS, 2023), section 3.24
# "Penalidades
# (Ex.: Penalid.dat)" and the internal-default tables on pages 87–88.
#
# Time-aspect summary (re-derived from novomodelo's SDDP LP builder, matrix.rs):
#
# Every novomodelo penalty coefficient in penalties.json is multiplied by some
# hours quantity before entering the LP objective. The variable it sits on
# (MW, m³/s, or hm³) and the time multiplier (block_hours, total_stage_hours,
# or none) together determine the unit the user-facing value must be in.
# The pattern is "(penalty × hours) × variable_value = R$":
#
# Family A — Power columns (MW), per block. Variable carries MW for one block.
#   Novomodelo: `objective[col] = penalty × block_hours`
#   Cost  = (penalty × block_h) × MW = penalty × MWh → penalty unit R$/MWh.
#   Affected: bus.deficit_segments[].cost, bus.excess_cost, line.exchange_cost,
# ncs.curtailment_cost, hydro.generation_violation_below_cost,
# hydro.fpha_violation_cost. → Conversion from the source model R$/MWh: **direct**
# (no productivity factor).
#
# Family B — Flow columns (m³/s), per block. Variable carries m³/s for one block.
#   Novomodelo: `objective[col] = penalty × block_hours`
# Cost  = (penalty × block_h) × m³/s.  For this to equal R$ the penalty must be R$/(m³/s
# · h). The source model supplies R$/MWh; the per-flow-per-hour
#   form requires multiplying by ρ [MW/(m³/s)]:
#     R$/MWh × MW/(m³/s) = R$/(m³/s · h).
#   Affected: hydro.spillage_cost, hydro.turbined_cost, hydro.diversion_cost,
#   hydro.outflow_violation_(below|above)_cost, hydro.turbined_violation_below_cost.
#   → Conversion: **× ρ_avg** (`PROD_MEDIA_SIN`).
#
# Family C — Flow columns (m³/s), per stage. Same as B but novomodelo uses
# `total_stage_hours` instead of `block_hours`.
#   Affected: hydro.water_withdrawal_violation_(pos|neg)_cost,
#   hydro.evaporation_violation_(pos|neg)_cost,
# hydro.inflow_nonnegativity_cost. Novomodelo's docstring on evaporation_violation_cost says
# "$/mm" but the actual LP column (matrix.rs) reads f_evap_plus/minus as flow
# rates in m³/s — same unit as withdrawal. The "_m3s" suffix in the simulation output
# `evaporation_violation_pos_m3s` confirms this. → Conversion: **× ρ_max_acum**
# (`MAX_PRODTACUM_SIN`) for DESVIO and evaporation (per source-model manual p.87);
# inflow_nonnegativity_cost is water_withdrawal_violation_cost + 1.
#
# Family D — Volume columns (hm³), per stage. Variable carries hm³ once per stage.
#   Novomodelo: `objective[col] = penalty` (no time multiplier).
#   Cost  = penalty × hm³ = R$ → penalty unit R$/hm³.
#   Affected: hydro.storage_violation_below_cost, hydro.filling_target_violation_cost
#   (priced only on a plant with a filling schedule).
#   Conversion: 1 hm³ × ρ → MWh of energy-equivalent is `(1e6 m³ / 3600 s/h) × ρ`
#   = 277.78 × ρ MWh (purely volumetric — 730h convention cancels). So
#     novomodelo_coef [R$/hm³] = source_R$/MWh × ρ × HM3_TO_MWH_PER_RHO
#   with HM3_TO_MWH_PER_RHO = 1e6/3600 ≈ 277.78.
#   Both slots are derived from the deficit cost via ρ_max_acum; see
#   `core.penalties.hydro_penalty_costs`.
#
# The source model's 730 h-per-month convention vs novomodelo's actual calendar block_hours
# (672–744 h) introduces only a ±2% numerical drift in absolute LP cost for the Families
# above — *because each is converted consistently*: flow/power penalties carry no
# fixed-month factor (novomodelo integrates them with the real per-stage block_hours), and
# volume penalties carry no time multiplier (the 730 cancels in the pure-volumetric HM3
# → MWh conversion). When that holds, all costs scale together and merit order is
# preserved.
#
# ⚠️ CAVEAT — the assumption fails for any energy/STOCK quantity that novomodelo then
# prices *with* a `× block_hours` time multiplier. There the fixed 730 does NOT
# cancel: the converted energy uses 730 while novomodelo integrates the slack with
# the actual month hours, so the effective penalty drifts by block_hours/730 and
# CAN flip merit order. This bit the VminOP generic constraint (security curve):
# its LHS `Σ ρ_acum·storage` was left in ρ_acum·hm³ (≈ 2.628× the true MWmonth)
# while novomodelo priced the slack `× block_hours`, pushing the effective curve
# penalty above the deficit cost so novomodelo deficited instead of drawing down.
# Fixed by pricing each VminOP stage at R$/MWh ÷ that stage's real hours — see
# `convert_vminop_constraints`. Any future LP constraint or penalty on a stock
# (storage/energy) priced `× block_hours` must do the same.
#
# Merit order from the source model micro-penalty values ("the source model
# individualizado"
# column, manual §3.24 p.88, v30 defaults), with p_CORTEOL lowered to zero:
#   p_CORTEOL (0) < p_INT (0.000273) < p_PFIO = p_EVERT (0.000300)
#   < p_TURB (0.000333) < p_EXC (0.000355)

# The source model halves the intercâmbio penalty on lines that touch a fictitious
# submercado (e.g. NOFICT1). Rationale: a fictitious node is a routing-only hop with no
# demand or generation of its own, so a real → fict → real path would otherwise
# accumulate twice the penalty of an equivalent direct real → real link. The 0.5
# discount restores cost-parity between the two topologies.  Emitted as the per-line
# `exchange_cost` override defined in lines.schema.json; absence falls back to the
# global exchange cost.
_PINT_FICTITIOUS_DISCOUNT = 0.5


def line_ids(case: NewaveCase) -> dict[tuple[int, int], int]:
    """``(smaller, larger)`` submarket code pair -> 0-based line id.

    The one numbering of the lines: ``lines.json``, the line bounds and every
    constraint term that names a pair use it. It numbers the pairs of every
    date of ``sistema.dat``'s interchange limits, not only the first month's,
    so a pair that first appears later does not shift the others.
    """
    limites_df = case.interchange_limits
    if limites_df is None or limites_df.empty:
        return {}

    all_pairs: set[tuple[int, int]] = set()
    for _, row in limites_df.iterrows():
        de = int(row["submercado_de"])
        para = int(row["submercado_para"])
        src, tgt = (de, para) if de < para else (para, de)
        all_pairs.add((src, tgt))

    return {pair: lid for lid, pair in enumerate(sorted(all_pairs))}


def mean_bus_load_mw(load_table: pa.Table, horizon: StudyHorizon) -> dict[int, float]:
    """Hours-weighted mean of each bus's ``mean_mw`` over the study stages."""
    stage_hours = [month_hours(d.year, d.month) for d in stage_dates_for(horizon)]
    totals: dict[int, float] = {}
    hours: dict[int, float] = {}
    for bus_id, stage_id, mean_mw in zip(
        load_table["bus_id"].to_pylist(),
        load_table["stage_id"].to_pylist(),
        load_table["mean_mw"].to_pylist(),
        strict=True,
    ):
        if horizon.is_post_study(stage_id):
            continue
        weight = stage_hours[stage_id]
        totals[bus_id] = totals.get(bus_id, 0.0) + mean_mw * weight
        hours[bus_id] = hours.get(bus_id, 0.0) + weight
    return {bus_id: totals[bus_id] / hours[bus_id] for bus_id in totals}


@dataclass(frozen=True)
class DeficitSegment:
    """One deficit segment: *cost* in R$/MWh, *depth_pu* a fraction of load."""

    cost: float
    depth_pu: float | None


@dataclass(frozen=True)
class SubmarketDeficitCurve:
    """A submarket's deficit curve."""

    code: int
    name: str
    fictitious: bool
    segments: tuple[DeficitSegment, ...]
    """The declared tiers in tier order; empty for a fictitious submarket."""


@dataclass(frozen=True)
class DeficitCurves:
    """The deficit curves in ``sistema.dat`` order and ``max_cost``, the highest
    segment cost of the real submarkets in R$/MWh."""

    submarkets: tuple[SubmarketDeficitCurve, ...]
    max_cost: float


def _check_deficit_curve(
    code: int, name: str, tiered: Sequence[tuple[int, DeficitSegment]]
) -> None:
    """Refuse a curve novomodelo rejects, the costs before the depths.

    *tiered* pairs each segment with its ``patamar_deficit`` number, the one the
    messages cite. The last segment's depth is never checked.
    """
    subject = f"sistema.dat gives submarket {code} {name}"
    violation = deficit_curve_violation(
        [segment.cost for _, segment in tiered],
        [segment.depth_pu for _, segment in tiered],
    )
    if violation is None:
        return
    tier = tiered[violation.segment][0]
    match violation.kind:
        case DeficitCurveDefect.COST_NOT_INCREASING:
            raise FieldParseError(
                f"{subject} a deficit cost of {violation.value:.2f} for tier "
                f"{tier}, not above the {violation.previous:.2f} of tier "
                f"{tiered[violation.segment - 1][0]}; costs must increase from "
                "tier to tier.",
                path="sistema.dat",
                field="CUSTO DE DEFICIT POR PATAMAR",
            )
        case DeficitCurveDefect.DEPTH_MISSING:
            raise FieldParseError(
                f"{subject} no depth for deficit tier {tier}; every tier but the "
                "last needs one.",
                path="sistema.dat",
                field="P.U. CORTE POR PATAMAR",
            )
        case DeficitCurveDefect.DEPTH_NOT_FINITE | DeficitCurveDefect.DEPTH_NEGATIVE:
            raise FieldParseError(
                f"{subject} a depth of {violation.value} for deficit tier {tier}; "
                "it must be a number of 0 or more.",
                path="sistema.dat",
                field="P.U. CORTE POR PATAMAR",
            )
        case _:
            raise ValueError(f"unreachable deficit-curve defect {violation.kind}")


def deficit_curves(case: NewaveCase) -> DeficitCurves:
    """Each submarket's deficit segments, the one source of their order.

    The segments are tiers 1 to the count ``sistema.dat`` declares; a fictitious
    submarket has none, as the source model ignores its deficit fields.

    Raises:
        FieldParseError: the count or the cost block is missing, a submarket
            has no readable code, a real submarket leaves a declared tier
            unpriced, its costs do not increase from tier to tier, a tier before
            the last has no depth or a negative or non-finite one, or no
            submarket is real.
    """
    tiers = case.sistema.numero_patamares_deficit
    if isinstance(tiers, bool) or not isinstance(tiers, int) or tiers < 1:
        raise FieldParseError(
            "sistema.dat declares no number of deficit tiers.",
            path="sistema.dat",
            field="NUMERO DE PATAMARES DE DEFICIT",
        )
    deficit_df = case.sistema.custo_deficit
    if deficit_df is None or deficit_df.empty:
        raise FieldParseError(
            "sistema.dat has no deficit cost block.",
            path="sistema.dat",
            field="CUSTO DO DEFICIT",
        )

    rows_by_code: dict[int, list[pd.Series]] = {}
    for code, (_, row) in zip(
        deficit_block_codes(deficit_df), deficit_df.iterrows(), strict=True
    ):
        rows_by_code.setdefault(code, []).append(row)

    submarkets: list[SubmarketDeficitCurve] = []
    for code, rows in rows_by_code.items():
        name = str(rows[0]["nome_submercado"]).strip()
        fictitious = any(not is_na(r["ficticio"]) and bool(r["ficticio"]) for r in rows)
        tiered: list[tuple[int, DeficitSegment]] = []
        if not fictitious:
            row_by_tier = {int(r["patamar_deficit"]): r for r in rows}
            for tier in range(1, tiers + 1):
                row = row_by_tier.get(tier)
                if row is None or is_na(row["custo"]) or float(row["custo"]) <= 0:
                    raise FieldParseError(
                        f"sistema.dat declares {counted(tiers, 'deficit tier')}, "
                        f"but submarket {code} {name} has no positive cost for "
                        f"tier {tier}.",
                        path="sistema.dat",
                        field="CUSTO DE DEFICIT POR PATAMAR",
                    )
                tiered.append(
                    (
                        tier,
                        DeficitSegment(
                            cost=float(row["custo"]),
                            depth_pu=None
                            if tier == tiers or is_na(row.get("corte"))
                            else float(row["corte"]),
                        ),
                    )
                )
            _check_deficit_curve(code, name, tiered)
        submarkets.append(
            SubmarketDeficitCurve(
                code=code,
                name=name,
                fictitious=fictitious,
                segments=tuple(segment for _, segment in tiered),
            )
        )

    real_costs = [s.cost for c in submarkets for s in c.segments]
    if not real_costs:
        raise FieldParseError(
            "sistema.dat declares no submarket that is not fictitious, so it "
            "gives no deficit cost.",
            path="sistema.dat",
            field="CUSTO DE DEFICIT POR PATAMAR",
        )
    return DeficitCurves(submarkets=tuple(submarkets), max_cost=max(real_costs))


def convert_buses(
    case: NewaveCase,
    id_map: NewaveIdMap,
    *,
    reference_load_mw: Mapping[int, float],
) -> dict:
    """Convert the source model subsystem data to a Novomodelo ``buses.json`` dict.

    Reads ``sistema.dat`` from *case*.  Each subsystem (including
    fictitious ones) becomes a bus.  Deficit segments are extracted from
    ``Sistema.custo_deficit``.

    Parameters
    ----------
    case:
        Parsed the source model case.
    id_map:
        Pre-built ID mapping for bus IDs.
    reference_load_mw:
        Load per bus id (MW) that turns each segment's depth, a fraction of
        load in the source model, into MW.
    """
    curves = deficit_curves(case)

    # Buses model network subsystems, which have no commissioning date; treat them
    # as in service since the historical record (Novomodelo uses the date only as a
    # canonical-ordering key, tiebroken by id).
    op_date = historical_start_date(case.dger)

    buses: list[dict] = []
    fictitious_bus_ids: list[int] = []
    for curve in curves.submarkets:
        bus_id = id_map.bus_id(curve.code)

        deficit_segments: list[dict] = []
        if curve.fictitious:
            # TRACKED NOVOMODELO-GAP (C50): the source model ignores a fictitious
            # submarket's deficit fields, but novomodelo needs a deficit curve on every
            # bus, so its one uncapped segment costs the highest real-submarket deficit
            # cost. Remove when novomodelo accepts a bus without deficit.
            deficit_segments.append({"depth_mw": None, "cost": curves.max_cost})
            fictitious_bus_ids.append(bus_id)
        for seg in curve.segments:
            depth_mw: float | None = None
            if seg.depth_pu is not None:
                depth_mw = seg.depth_pu * reference_load_mw[bus_id]
            deficit_segments.append({"depth_mw": depth_mw, "cost": seg.cost})

        buses.append(
            {
                "id": bus_id,
                "name": curve.name,
                "operational_start_date": op_date,
                "deficit_segments": deficit_segments,
            }
        )

    buses.sort(key=lambda b: b["id"])

    if fictitious_bus_ids:
        _LOG.info(
            "Fictitious bus ids %s: one uncapped deficit segment at %.2f R$/MWh, "
            "the highest deficit cost of the real submarkets.",
            sorted(fictitious_bus_ids),
            curves.max_cost,
        )

    return {
        "$schema": novomodelo_schemas.schema_url_for("system/buses.json"),
        "buses": buses,
    }


def convert_bus_penalty_overrides(
    case: NewaveCase,
    id_map: NewaveIdMap,
) -> pa.Table | None:
    """Build ``constraints/penalty_overrides_bus.parquet`` for fictitious buses.

    The source model fictitious submarkets (``custo_deficit.ficticio``) are pure
    transshipment nodes: no real load/generation, and the source model forbids energy
    excess there.  Novomodelo has no hard per-bus "no excess" flag, so we override the
    per-bus ``excess_cost`` (sparse, per stage) to the deficit cost
    ``convert_buses`` gives that bus — symmetric with unserved energy — without
    which Novomodelo dumps surplus energy at the fictitious node for ~free.

    Returns ``None`` when the case has no fictitious submarkets (no file
    emitted, mirroring the sparse-override contract).

    Returns
    -------
    pyarrow.Table | None
        Columns: ``bus_id`` (INT32), ``stage_id`` (INT32),
        ``excess_cost`` (DOUBLE) — one row per (fictitious bus, stage).
    """
    curves = deficit_curves(case)
    fictitious_codes = {c.code for c in curves.submarkets if c.fictitious}
    if not fictitious_codes:
        return None

    # TRACKED NOVOMODELO-GAP (C50): excess at a fictitious bus costs the price of
    # the one deficit segment convert_buses gives it, as dear as unserved energy.
    # When novomodelo accepts a bus without deficit, this price follows whatever
    # novomodelo then requires there.
    excess_cost = curves.max_cost

    total_stages = case.horizon.total_stages

    bus_ids: list[int] = []
    stage_ids: list[int] = []
    costs: list[float] = []
    for code in sorted(fictitious_codes):
        bus_id = id_map.bus_id(code)
        for stage_id in range(total_stages):
            bus_ids.append(bus_id)
            stage_ids.append(stage_id)
            costs.append(excess_cost)

    schema = pa.schema(
        [
            pa.field("bus_id", pa.int32()),
            pa.field("stage_id", pa.int32()),
            pa.field("excess_cost", pa.float64()),
        ]
    )
    return pa.table(
        {
            "bus_id": pa.array(bus_ids, type=pa.int32()),
            "stage_id": pa.array(stage_ids, type=pa.int32()),
            "excess_cost": pa.array(costs, type=pa.float64()),
        },
        schema=schema,
    )


def convert_bus_deficit_overrides(
    case: NewaveCase,
    id_map: NewaveIdMap,
    block_loads: Mapping[tuple[int, int], Sequence[float]],
) -> pa.Table | None:
    """Build ``constraints/penalty_overrides_bus_deficit.parquet``.

    The source model gives each deficit tier's depth as a fraction of the load
    of each stage and load block; one row per (bus, stage, block, segment)
    carries that depth in MW, the fraction times the block's load in
    *block_loads* (``(bus_id, stage_id)`` to the MW load of each block; a pair
    it lacks has load 0). ``segment_index`` is the 0-based position in the
    bus's ``deficit_segments``, and the last segment's depth is null, as in
    ``system/buses.json``. Bus, stage and block ids are 0-based. Fictitious
    buses and buses with a single segment get no rows.

    Returns ``None`` when no bus qualifies.
    """
    num_blocks = case.patamar.numero_patamares or 1
    zeros = [0.0] * num_blocks
    real_buses = [
        (id_map.bus_id(curve.code), curve.segments)
        for curve in deficit_curves(case).submarkets
        if not curve.fictitious
    ]
    curves = [
        BusDeficitCurve(
            bus_id=bus_id,
            costs=tuple(segment.cost for segment in segments),
            depths_mw=tuple(
                tuple(
                    tuple(
                        None if segment.depth_pu is None else segment.depth_pu * load
                        for segment in segments
                    )
                    for load in block_loads.get((bus_id, stage_id), zeros)
                )
                for stage_id in range(case.horizon.total_stages)
            ),
        )
        for bus_id, segments in real_buses
    ]
    return bus_deficit_override_table(curves, [num_blocks] * case.horizon.total_stages)


def _assign_flow_direction(
    caps: dict[str, float], de: int, para: int, sentido: int, valor: float
) -> None:
    """Assign *valor* into the direct/reverse slot of *caps* in place.

    ``sentido == 0`` is the first inewave block (de -> para) and
    ``sentido == 1`` is the second (para -> de); canonicalized against the
    (src, tgt) ordering with src < tgt used as the dict key.
    """
    if de < para:
        if sentido == 0:
            caps["direct_mw"] = valor
        else:
            caps["reverse_mw"] = valor
    else:
        if sentido == 0:
            caps["reverse_mw"] = valor
        else:
            caps["direct_mw"] = valor


def convert_lines(
    case: NewaveCase, id_map: NewaveIdMap, *, micro_penalties: MicroPenalties
) -> dict:
    """Convert the source model interchange limits to a Novomodelo ``lines.json`` dict.

    Reads ``sistema.dat`` from *case*.  Each directional interchange
    pair becomes a line using the first study month's limits as static
    capacities.

    Parameters
    ----------
    case:
        Parsed the source model case.
    id_map:
        Pre-built ID mapping for bus IDs.
    micro_penalties:
        The exchange cost a line carries, halved on a fictitious submarket's.
    """
    limites_df = case.interchange_limits

    if limites_df is None or limites_df.empty:
        return {
            "$schema": novomodelo_schemas.schema_url_for("system/lines.json"),
            "lines": [],
        }

    # Lines touching these get half the exchange penalty (`_PINT_FICTITIOUS_DISCOUNT`).
    fictitious_codes = {c.code for c in deficit_curves(case).submarkets if c.fictitious}

    # Use the study start month from dger.dat as the reference for static
    # capacities.  sistema.dat always contains full calendar years, so
    # pre-study months (before mes_inicio_estudo) may have NaN values.
    study_start_dt = datetime(*study_start(case.dger), 1)
    first_month = limites_df[limites_df["data"] == study_start_dt]
    if first_month.empty:
        first_month = limites_df.dropna(subset=["valor"])
        if not first_month.empty:
            first_date = first_month["data"].min()
            first_month = limites_df[limites_df["data"] == first_date]

    # Build a (source, target) -> {direct_mw, reverse_mw} structure.
    # In inewave's parsed SISTEMA.DAT, sentido == 0 is the first block
    # (de -> para, i.e. A->B) and sentido == 1 is the second block
    # (para -> de, i.e. B->A).
    # We normalise all pairs so source_code < target_code to deduplicate.
    pair_map: dict[tuple[int, int], dict[str, float]] = {}

    for _, row in first_month.iterrows():
        de = int(row["submercado_de"])
        para = int(row["submercado_para"])
        valor = float(row["valor"])
        sentido = int(row["sentido"])

        # Canonical key: smaller ID first.
        src, tgt = (de, para) if de < para else (para, de)
        key = (src, tgt)

        if key not in pair_map:
            pair_map[key] = {"direct_mw": 0.0, "reverse_mw": 0.0}

        _assign_flow_direction(pair_map[key], de, para, sentido, valor)

    # Use the shared canonical mapping for consistent line IDs.
    canonical_map = line_ids(case)

    # Interconnections have no commissioning date; treat every line as in service
    # since the historical record (Novomodelo uses the date only as a canonical-ordering
    # key, tiebroken by id).
    op_date = historical_start_date(case.dger)

    lines: list[dict] = []
    for (src, tgt), line_id in sorted(canonical_map.items(), key=lambda x: x[1]):
        caps = pair_map.get((src, tgt), {"direct_mw": 0.0, "reverse_mw": 0.0})
        src_bus = id_map.bus_id(src)
        tgt_bus = id_map.bus_id(tgt)
        line_entry: dict = {
            "id": line_id,
            "name": f"{src}_{tgt}",
            "operational_start_date": op_date,
            "source_bus_id": src_bus,
            "target_bus_id": tgt_bus,
            "capacity": {
                "direct_mw": caps["direct_mw"],
                "reverse_mw": caps["reverse_mw"],
            },
        }
        if src in fictitious_codes or tgt in fictitious_codes:
            line_entry["exchange_cost"] = (
                micro_penalties.exchange * _PINT_FICTITIOUS_DISCOUNT
            )
        lines.append(line_entry)

    return {
        "$schema": novomodelo_schemas.schema_url_for("system/lines.json"),
        "lines": lines,
    }


def _read_penalid_costs(case: NewaveCase) -> dict[str, float]:
    """Pull ``{variable_name: first non-null R$/MWh value}`` from PENALID.DAT.

    Falls back to an empty dict if the file is absent or unparseable. Each PENALID
    variable can have per-REE / per-patamar values; we pick the first non-null R$/MWh
    entry as the global default the same way the source model does for REE-aggregated
    penalty handling.
    """
    if case.files.penalid is None:
        return {}
    try:
        penalid = case.penalid
    except (OSError, ValueError) as exc:
        emit(
            unreadable_file_diagnostic(
                code="penalid-unreadable",
                file_name="penalid.dat",
                category="Penalties",
                effect=(
                    "the case prices the penalties it sets at the bridge's "
                    "defaults, and the penalty costs differ from NEWAVE's."
                ),
                exc=exc,
            ),
            logger=_LOG,
        )
        return {}

    pen_df = penalid.penalidades if penalid is not None else None
    if pen_df is None or pen_df.empty:
        return {}

    out: dict[str, float] = {}
    for var in pen_df["variavel"].unique():
        rows = pen_df[(pen_df["variavel"] == var) & pen_df["valor_R$_MWh"].notna()]
        if not rows.empty:
            out[str(var).strip()] = float(rows.iloc[0]["valor_R$_MWh"])
    return out


@dataclass(frozen=True)
class MicroPenalties:
    """The micro-penalties a conversion prices in R$/MWh, before the ×ρ that
    makes the flow ones R$/(m³/s·h)."""

    exchange: float
    excess: float
    flow: FlowMicroPenalties


DEFAULT_MICRO_PENALTIES = MicroPenalties(PINT, PEXC, SOURCE_FLOW_MICRO_PENALTIES)

# (block, label, what the conversion prices with it), in file order. `None` marks
# an entry the conversion leaves out: the equivalent-reservoir spillage entries,
# and wind curtailment, which stays `PCORTEOL`, not the file's value.
_MICRO_PENALTY_ENTRIES: tuple[
    tuple[type[BlocoMicropenalidade], str, str | None], ...
] = (
    (BlocoIntercambio, "INTERCAMBIO", "Exchange between submarkets"),
    (BlocoVertimentoFioDagua, "VERTIMENTO FIO DAGUA", None),
    (BlocoVertimentoControlavel, "VERTIMENTO CONTROLAVEL", None),
    (
        BlocoVertimentoPeriodosIndividualizados,
        "VERTIMENTO EM PERIODOS INDIV.",
        "Spillage at every hydro",
    ),
    (
        BlocoTurbinamentoPeriodosIndividualizados,
        "TURBINAMENTO EM PERIODOS INDIV.",
        "Turbining at every hydro",
    ),
    (BlocoCorteGeracaoEolica, "CORTE DE GERACAO EOLICA", None),
    (
        BlocoExcessoEnergia,
        "EXCESSO DE ENERGIA",
        "Excess energy at every real submarket",
    ),
    (
        BlocoVolumeDesviadoCanalDesvio,
        "VOLUME DESV. CANAL DE DESVIO",
        "Diverted water at every hydro",
    ),
)

_ZERO_REFUSED_MICRO_PENALTIES: frozenset[type[BlocoMicropenalidade]] = frozenset(
    {
        # TRACKED NOVOMODELO-GAP (C51): novomodelo refuses a 0 exchange cost on a
        # line. Remove when novomodelo accepts a 0 in that field.
        BlocoIntercambio,
        # TRACKED NOVOMODELO-GAP (C52): novomodelo refuses a 0 spillage cost at a
        # hydro. Remove when novomodelo accepts a 0 in that field.
        BlocoVertimentoPeriodosIndividualizados,
        # TRACKED NOVOMODELO-GAP (C53): novomodelo refuses a 0 excess cost at a
        # bus. Remove when novomodelo accepts a 0 in that field.
        BlocoExcessoEnergia,
    }
)


def micropenalty_values(case: NewaveCase) -> MicroPenalties:
    """The micro-penalties of ``micropenalidades.dat`` in R$/MWh, before the ×ρ
    of the flow ones.

    An absent file, an unreadable one (with a WARNING) and an entry the file
    lacks take NEWAVE's default; a blank value reads 0. An INFO lists the entries
    the file gives.

    Raises:
        FieldParseError: an entry is below 0.
        UnsupportedSourceError: an entry that novomodelo prices only above 0 is 0.
    """
    try:
        micropenalidades = case.micropenalidades
    except (OSError, ValueError) as exc:
        emit(
            unreadable_file_diagnostic(
                code="micropenalidades-unreadable",
                file_name="micropenalidades.dat",
                category="Penalties",
                effect=(
                    "the conversion uses NEWAVE's default micro-penalties in "
                    "place of the file's, and the penalty costs can differ from "
                    "NEWAVE's."
                ),
                exc=exc,
            ),
            logger=_LOG,
        )
        return DEFAULT_MICRO_PENALTIES
    if micropenalidades is None:
        return DEFAULT_MICRO_PENALTIES

    given: dict[type[BlocoMicropenalidade], float] = {}
    rows: list[list[object]] = []
    for block, label, used_for in _MICRO_PENALTY_ENTRIES:
        entry = next(micropenalidades.data.of_type(block), None)
        if entry is None:
            continue
        value = 0.0 if entry.valor is None else entry.valor
        if value < 0:
            raise FieldParseError(
                f"micropenalidades.dat gives {label} a value of {value:g}; a "
                "micro-penalty must be 0 or more.",
                path="micropenalidades.dat",
                field=label,
            )
        if value == 0 and block in _ZERO_REFUSED_MICRO_PENALTIES:
            raise UnsupportedSourceError(
                f"micropenalidades.dat gives {label} a value of 0 (a blank field "
                "reads as 0), which novomodelo does not accept. Give it a "
                "positive value.",
                path="micropenalidades.dat",
                field=label,
            )
        given[block] = value
        rows.append([label, value, used_for or "Not used"])

    if rows:
        emit(
            Diagnostic(
                code="newave-micropenalties-read",
                severity=Severity.INFO,
                category="Penalties",
                title=f"Micro-penalties taken from micropenalidades.dat ({len(rows)})",
                summary=(
                    "micropenalidades.dat gives the listed micro-penalties, and "
                    "the conversion uses each one in place of NEWAVE's default, "
                    "as NEWAVE does. The entries marked Not used are left out: "
                    "the equivalent-reservoir spillage entries, and wind "
                    "curtailment, which a converted case does not price."
                ),
                table=DiagnosticTable(
                    columns=["Entry", "Value (R$/MWh)", "Used for"],
                    rows=rows,
                    justify=["left", "right", "left"],
                ),
            ),
            logger=_LOG,
        )

    default = DEFAULT_MICRO_PENALTIES
    return MicroPenalties(
        exchange=given.get(BlocoIntercambio, default.exchange),
        excess=given.get(BlocoExcessoEnergia, default.excess),
        flow=FlowMicroPenalties(
            spillage=given.get(
                BlocoVertimentoPeriodosIndividualizados, default.flow.spillage
            ),
            turbined=given.get(
                BlocoTurbinamentoPeriodosIndividualizados, default.flow.turbined
            ),
            diversion=given.get(BlocoVolumeDesviadoCanalDesvio, default.flow.diversion),
        ),
    )


# Hydro penalty columns that scale with ρ_avg or ρ_max_acum, so they can differ
# per stage. ``generation_violation_below_cost`` and ``fpha_violation_cost`` are
# energy-domain, never differ per stage, and are excluded.
_RHO_SCALED_HYDRO_COLUMNS: tuple[str, ...] = (
    "spillage_cost",
    "turbined_cost",
    "diversion_cost",
    "storage_violation_below_cost",
    "filling_target_violation_cost",
    "turbined_violation_below_cost",
    "outflow_violation_below_cost",
    "outflow_violation_above_cost",
    "evaporation_violation_cost",
    "water_withdrawal_violation_cost",
    "inflow_nonnegativity_cost",
)


def hard_tier_cost(max_deficit: float) -> float:
    """The source model's hard-slack price in R$/MWh.

    Ten times the largest deficit cost (manual p.87, K = 10).
    """
    return 10.0 * max_deficit


# inflow_nonnegativity_cost prices the inflow slack at ``water_withdrawal_violation_cost
# + 1`` (R$/m³/s). The slack *generates* water where every other flow slack only
# *absorbs* a violation, so pricing it even infinitesimally below withdrawal would
# make lifting the inflow a cheaper substitute for failing the withdrawal
# schedule; the +1 offset breaks that tie deterministically.
_INFLOW_NN_OFFSET_R_PER_M3S = 1.0


def hydro_penalty_block(
    *,
    rho_avg: float,
    rho_max_acum: float,
    penalid_costs: Mapping[str, float],
    max_deficit_cost: float,
    flow_micro_penalties: FlowMicroPenalties,
) -> dict[str, float]:
    """The 13-key ``penalties.json:hydro`` block, in file order."""
    costs = hydro_penalty_costs(
        hard_tier_price=hard_tier_cost(max_deficit_cost),
        flow_slack_rho=rho_avg,
        rho_max_acum=rho_max_acum,
        penalid_costs=penalid_costs,
        max_deficit_cost=max_deficit_cost,
        flow_micro_penalties=flow_micro_penalties,
    )
    return {
        **costs,
        "inflow_nonnegativity_cost": costs["water_withdrawal_violation_cost"]
        + _INFLOW_NN_OFFSET_R_PER_M3S,
    }


def rhq_slack_cost(case: NewaveCase, *, prod_media_sin: float) -> float:
    """The price of an RHQ flow-constraint slack in R$/(m³/s·h), the unit of a
    ``per_hour`` generic-constraint slack: the RESTHQ price of ``penalid.dat``
    (R$/MWh), else the price of the outflow-floor slack (VAZMIN, or the hard-slack
    price), times *prod_media_sin* (MW/(m³/s)) as :func:`hydro_penalty_block`
    prices VAZMIN.
    """
    costs = _read_penalid_costs(case)
    max_deficit = deficit_curves(case).max_cost
    return (
        costs.get("RESTHQ", costs.get("VAZMIN", hard_tier_cost(max_deficit)))
        * prod_media_sin
    )


def convert_penalties(
    case: NewaveCase,
    *,
    max_accumulated_productivity: float,
    prod_media_sin: float,
    micro_penalties: MicroPenalties,
) -> dict:
    """Generate a Novomodelo ``penalties.json`` dict from the source model data.

    Faithful to the source model User Manual v30 section 3.24:

    - The bus deficit segment is the first declared tier of the lowest-code
      real submarket, read through :func:`deficit_curves` (R$/MWh on both
      sides, no conversion).
    - PENALID-sourced flow-domain penalties are converted to novomodelo's
      coefficient slot via ``× ρ`` (where ρ is ``PROD_MEDIA_SIN`` or
      ``MAX_PRODTACUM_SIN`` per source-model conversion table on page 87).
    - The micro-penalties (``pINT``, ``pEVERT``, ``pTURB``, ``pEXC``, ``pCDESV``)
      are *micro_penalties*: the values of ``micropenalidades.dat``, else the
      source model's internal defaults (page 88, current v30 values). They are
      written directly to novomodelo and, as defaults, preserve the source
      model's merit order: exchange < spillage < FPHA < excess. ``pCORTEOL`` is
      zero instead, so curtailment comes first.
    - Evaporation, storage-floor and filling-target slots without a PENALID
      source are DERIVED from the deficit cost via ``ρ_max_acum``, by
      :func:`hydro_penalty_block`.
    - ``hydro.fpha_violation_cost`` has no PENALID source either: the manual p.87
      FPHA folga tier, raised above the deficit plus GHMIN where that is higher.

    Parameters
    ----------
    case:
        Parsed the source model case.
    max_accumulated_productivity:
        ``MAX_PRODTACUM_SIN`` (see ``constraints.compute_max_prodtacum_sin``).
    prod_media_sin:
        ``PROD_MEDIA_SIN`` (see ``hydro.compute_prodt_sin_mean``).
    micro_penalties:
        The R$/MWh micro-penalties (see :func:`micropenalty_values`).
    """
    curves = deficit_curves(case)
    lowest_code_real = min(
        (c for c in curves.submarkets if not c.fictitious), key=lambda c: c.code
    )
    primary_deficit_cost = lowest_code_real.segments[0].cost

    penalid_costs = _read_penalid_costs(case)

    # The ρ-scaled hydro penalty block is computed by a pure helper so the
    # global (base) penalties.json and the per-stage override parquet built by
    # ``convert_hydro_penalty_overrides`` apply byte-identical formulas — see
    # ``hydro_penalty_block``.
    hydro_costs = hydro_penalty_block(
        rho_avg=prod_media_sin,
        rho_max_acum=max_accumulated_productivity,
        penalid_costs=penalid_costs,
        max_deficit_cost=curves.max_cost,
        flow_micro_penalties=micro_penalties.flow,
    )

    # The energy-domain micro-penalties (R$/MWh) pass through directly: no
    # productivity multiplier, hence not stage-varying and not part of the hydro
    # override.
    excess_cost = micro_penalties.excess
    exchange_cost = micro_penalties.exchange
    curtailment_cost = PCORTEOL

    return {
        "$schema": novomodelo_schemas.schema_url_for("penalties.json"),
        "bus": {
            "deficit_segments": [
                {
                    "cost": primary_deficit_cost,
                    "depth_mw": None,
                }
            ],
            "excess_cost": excess_cost,
        },
        "hydro": hydro_costs,
        "line": {
            "exchange_cost": exchange_cost,
        },
        "non_controllable_source": {
            "curtailment_cost": curtailment_cost,
        },
    }


def convert_hydro_penalty_overrides(
    case: NewaveCase,
    hydro_ids: Sequence[int],
    base_hydro_penalties: Mapping[str, float],
    per_stage_rho_avg: Sequence[float],
    per_stage_rho_max_acum: Sequence[float],
    *,
    micro_penalties: MicroPenalties,
) -> pa.Table | None:
    """Build ``constraints/penalty_overrides_hydro.parquet`` (per-stage ρ).

    The source model converts its flow-domain hydro penalties (spillage, turbined,
    diversion, the outflow/turbined/storage/withdrawal/evaporation slacks) using the
    **SIN-aggregate** productivity constants ``PROD_MEDIA_SIN`` and
    ``MAX_PRODTACUM_SIN``. ``PROD_MEDIA_SIN`` is not fixed across the horizon:
    the plants carrying CFUGA/CMONT tailrace/forebay overrides move the SIN mean
    from stage to stage (PRODT ignores VOLREF_SAZ). This override converts the
    penalties with each stage's own pair instead of one static fleet mean.

    The override is SIN-uniform (one value per stage, applied to every hydro, matching
    the source model's use of a single SIN constant) and **sparse**: a row is emitted
    only for ``(hydro, stage)`` pairs and columns whose value actually differs from the
    global ``penalties.json`` default. ``generation_violation_below_cost`` and
    ``fpha_violation_cost`` (energy-domain, ρ-independent) are never emitted.

    Parameters
    ----------
    case:
        Parsed the source model case (reads the max deficit cost through
        :func:`deficit_curves` and PENALID for the violation-slack base rates).
    hydro_ids:
        Every Novomodelo hydro id the SIN-uniform override must cover. Sorted
        ascending internally so output obeys the ``(hydro_id, stage_id)``
        ordering contract.
    base_hydro_penalties:
        The global ``penalties.json:hydro`` block — used as the diff baseline
        so only genuinely stage-varying values are emitted.
    per_stage_rho_avg:
        ``PROD_MEDIA_SIN[s]`` — mean own ρ over online plants at stage ``s``.
    per_stage_rho_max_acum:
        ``MAX_PRODTACUM_SIN[s]`` — max accumulated cascade ρ at stage ``s``.
    micro_penalties:
        The R$/MWh micro-penalties; their flow ones are scaled by each stage's ρ.

    Returns
    -------
    pyarrow.Table | None
        Columns ``hydro_id`` (INT32), ``stage_id`` (INT32), and one DOUBLE
        column per ρ-scaled penalty that varies. ``None`` when nothing differs
        from the base (e.g. no seasonal/temporal productivity effects).
    """
    if not hydro_ids or not per_stage_rho_avg:
        return None
    n_stages = len(per_stage_rho_avg)
    if len(per_stage_rho_max_acum) != n_stages:
        raise ValueError(
            "per_stage_rho_avg and per_stage_rho_max_acum must be the same "
            f"length ({n_stages} vs {len(per_stage_rho_max_acum)})"
        )

    max_deficit_cost = deficit_curves(case).max_cost
    penalid_costs = _read_penalid_costs(case)

    # Recompute the full hydro penalty block per stage and keep only ρ-scaled
    # columns that differ from the global base (sparse-override contract).
    stage_overrides: list[tuple[int, dict[str, float]]] = []
    for s in range(n_stages):
        stage_costs = hydro_penalty_block(
            rho_avg=per_stage_rho_avg[s],
            rho_max_acum=per_stage_rho_max_acum[s],
            penalid_costs=penalid_costs,
            max_deficit_cost=max_deficit_cost,
            flow_micro_penalties=micro_penalties.flow,
        )
        diff: dict[str, float] = {}
        for col in _RHO_SCALED_HYDRO_COLUMNS:
            base_v = base_hydro_penalties.get(col)
            new_v = stage_costs.get(col)
            if base_v is None or new_v is None:
                continue
            if not math.isclose(new_v, base_v, rel_tol=1e-12, abs_tol=0.0):
                diff[col] = new_v
        if diff:
            stage_overrides.append((s, diff))

    if not stage_overrides:
        return None

    present_cols = [
        c for c in _RHO_SCALED_HYDRO_COLUMNS if any(c in d for _, d in stage_overrides)
    ]

    hydro_id_col: list[int] = []
    stage_id_col: list[int] = []
    value_cols: dict[str, list[float | None]] = {c: [] for c in present_cols}
    for hid in sorted(int(h) for h in hydro_ids):
        for stage_id, diff in stage_overrides:
            hydro_id_col.append(hid)
            stage_id_col.append(stage_id)
            for c in present_cols:
                value_cols[c].append(diff.get(c))

    schema = pa.schema(
        [pa.field("hydro_id", pa.int32()), pa.field("stage_id", pa.int32())]
        + [pa.field(c, pa.float64()) for c in present_cols]
    )
    data: dict[str, pa.Array] = {
        "hydro_id": pa.array(hydro_id_col, type=pa.int32()),
        "stage_id": pa.array(stage_id_col, type=pa.int32()),
    }
    for c in present_cols:
        data[c] = pa.array(value_cols[c], type=pa.float64())
    return pa.table(data, schema=schema)


_LINE_BOUNDS_SCHEMA = pa.schema(
    [
        pa.field("line_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("block_id", pa.int32(), nullable=True),
        pa.field("direct_mw", pa.float64(), nullable=False),
        pa.field("reverse_mw", pa.float64(), nullable=False),
    ]
)


def _latest_year_values[K: tuple[int, ...], V](
    by_year: Mapping[K, V],
) -> dict[tuple[int, ...], V]:
    """Re-key a ``(src, tgt, year, cal_month, ...)`` lookup without its year,
    keeping the latest year's value for each remaining key."""
    latest: dict[tuple[int, ...], tuple[int, V]] = {}
    for key, value in by_year.items():
        yr = key[2]
        seasonal_key = key[:2] + key[3:]
        existing = latest.get(seasonal_key)
        if existing is None or yr > existing[0]:
            latest[seasonal_key] = (yr, value)
    return {k: v for k, (_, v) in latest.items()}


@dataclass(frozen=True)
class _InterchangeCaps:
    """``sistema.dat::limites_intercambio`` as ``{direct_mw, reverse_mw}`` caps.

    ``by_date`` is keyed by canonical ``(src, tgt, year, cal_month)``;
    ``last_year`` by ``(src, tgt, cal_month)``, holding the latest listed year.
    """

    by_date: dict[tuple[int, int, int, int], dict[str, float]]
    last_year: dict[tuple[int, ...], dict[str, float]]

    @classmethod
    def from_limites(cls, limites_df: pd.DataFrame) -> _InterchangeCaps:
        date_lookup: dict[tuple[int, int, int, int], dict[str, float]] = {}

        for _, row in limites_df.iterrows():
            de = int(row["submercado_de"])
            para = int(row["submercado_para"])
            valor = float(row["valor"])
            sentido = int(row["sentido"])
            dt = row["data"]
            yr = int(dt.year)
            cal_month = int(dt.month)

            src, tgt = (de, para) if de < para else (para, de)
            key = (src, tgt, yr, cal_month)

            if key not in date_lookup:
                date_lookup[key] = {"direct_mw": 0.0, "reverse_mw": 0.0}

            _assign_flow_direction(date_lookup[key], de, para, sentido, valor)

        return cls(by_date=date_lookup, last_year=_latest_year_values(date_lookup))

    def at(self, src: int, tgt: int, y: int, m: int) -> dict[str, float]:
        """Caps of a study month, falling back to the last listed year's month."""
        caps = self.by_date.get((src, tgt, y, m))
        if caps is None:
            caps = self.last_year.get(
                (src, tgt, m), {"direct_mw": 0.0, "reverse_mw": 0.0}
            )
        return caps

    def frozen_at(self, src: int, tgt: int, y: int, m: int) -> dict[str, float]:
        """Caps the post-study tail freezes at, taken at the last study stage."""
        return self.by_date.get((src, tgt, y, m)) or self.last_year.get(
            (src, tgt, m), {"direct_mw": 0.0, "reverse_mw": 0.0}
        )


@dataclass(frozen=True)
class _ExchangeBlockFactors:
    """Per-block direct/reverse multipliers (novomodelo decision 10) folded from
    ``patamar.dat::intercambio_patamares``, keyed like :class:`_InterchangeCaps`
    plus a block so block rows derive as base × factor.

    ``direct``/``reverse`` are keyed by ``(src, tgt, year, cal_month, block_id)``;
    ``block_id`` is 0-based (patamar is 1-based in the source).
    """

    direct: dict[tuple[int, int, int, int, int], float]
    reverse: dict[tuple[int, int, int, int, int], float]
    num_blocks: int
    last_direct: dict[tuple[int, ...], float]
    last_reverse: dict[tuple[int, ...], float]

    @classmethod
    def from_patamar(cls, factors_df: pd.DataFrame | None) -> _ExchangeBlockFactors:
        direct_factor_map: dict[tuple[int, int, int, int, int], float] = {}
        reverse_factor_map: dict[tuple[int, int, int, int, int], float] = {}
        num_blocks = 0

        if factors_df is not None and not factors_df.empty:
            all_blocks: set[int] = set()
            for _, row in factors_df.iterrows():
                de = int(row["submercado_de"])
                para = int(row["submercado_para"])
                val = float(row["valor"])
                block_id = int(row["patamar"]) - 1
                dt = row["data"]
                yr = int(dt.year)
                cal_month = int(dt.month)
                all_blocks.add(block_id)

                src, tgt = (de, para) if de < para else (para, de)
                key = (src, tgt, yr, cal_month, block_id)
                if de < para:
                    direct_factor_map[key] = val
                else:
                    reverse_factor_map[key] = val

            num_blocks = max(all_blocks) + 1

        return cls(
            direct=direct_factor_map,
            reverse=reverse_factor_map,
            num_blocks=num_blocks,
            last_direct=_latest_year_values(direct_factor_map),
            last_reverse=_latest_year_values(reverse_factor_map),
        )

    def for_month(
        self, src: int, tgt: int, y: int, m: int, is_post_study: bool
    ) -> list[tuple[int, float, float]]:
        """Per-block ``(block_id, direct_factor, reverse_factor)`` for one
        ``(src, tgt, year, month)``. A post-study stage, or a month the deck
        omits, repeats the last listed year's factor for the same calendar month.
        """
        out: list[tuple[int, float, float]] = []
        for block_id in range(self.num_blocks):
            if is_post_study:
                d_factor = self.last_direct.get((src, tgt, m, block_id), 1.0)
                r_factor = self.last_reverse.get((src, tgt, m, block_id), 1.0)
            else:
                key_lookup = (src, tgt, y, m, block_id)
                d_factor = self.direct.get(
                    key_lookup,
                    self.last_direct.get((src, tgt, m, block_id), 1.0),
                )
                r_factor = self.reverse.get(
                    key_lookup,
                    self.last_reverse.get((src, tgt, m, block_id), 1.0),
                )
            out.append((block_id, d_factor, r_factor))
        return out


@dataclass
class _LineBoundRows:
    """Column buffers of ``line_bounds.parquet``."""

    line_id: list[int] = field(default_factory=list)
    stage_id: list[int] = field(default_factory=list)
    block_id: list[int | None] = field(default_factory=list)
    direct_mw: list[float] = field(default_factory=list)
    reverse_mw: list[float] = field(default_factory=list)
    block_rows_emitted: int = 0

    def _append(
        self,
        line_id: int,
        stage_id: int,
        block_id: int | None,
        direct_mw: float,
        reverse_mw: float,
    ) -> None:
        self.line_id.append(line_id)
        self.stage_id.append(stage_id)
        self.direct_mw.append(direct_mw)
        self.reverse_mw.append(reverse_mw)
        self.block_id.append(block_id)

    def add_stage(
        self,
        line_id: int,
        stage_id: int,
        caps: dict[str, float],
        block_factors: list[tuple[int, float, float]],
    ) -> None:
        """Append one line-stage's base row and its per-block override rows."""
        base_direct = caps["direct_mw"]
        base_reverse = caps["reverse_mw"]

        # Stage-level base row (block_id = None) — kept unchanged and
        # unconditionally, per novomodelo rule 36.
        self._append(line_id, stage_id, None, base_direct, base_reverse)

        # Per-block override rows, only where the factor differs from the
        # base (i.e. is not 1.0 in both directions).
        for block_id, d_factor, r_factor in block_factors:
            if d_factor == 1.0 and r_factor == 1.0:
                continue
            self._append(
                line_id,
                stage_id,
                block_id,
                base_direct * d_factor,
                base_reverse * r_factor,
            )
            self.block_rows_emitted += 1

    def to_table(self) -> pa.Table:
        return pa.table(
            {
                "line_id": pa.array(self.line_id, type=pa.int32()),
                "stage_id": pa.array(self.stage_id, type=pa.int32()),
                "block_id": pa.array(self.block_id, type=pa.int32()),
                "direct_mw": pa.array(self.direct_mw, type=pa.float64()),
                "reverse_mw": pa.array(self.reverse_mw, type=pa.float64()),
            },
            schema=_LINE_BOUNDS_SCHEMA,
        )


def _rows_before_cutoff(frame: pd.DataFrame, horizon: StudyHorizon) -> pd.DataFrame:
    """Rows dated before the cutoff of a horizon that differs from the deck's, and
    the year-9999 post-study rows unless the study is shortened; the frame itself
    otherwise."""
    if not horizon.differs_from_deck or frame.empty:
        return frame
    return frame[
        frame["data"].map(lambda dt: not horizon.drops_record(dt.year, dt.month))
    ]


def convert_line_bounds(
    case: NewaveCase,
    id_map: NewaveIdMap,
) -> pa.Table:
    """Convert the source model interchange limits to a Novomodelo ``line_bounds.parquet``
    table, folding in the per-block exchange factors as absolute-MW override rows.

    Reads ``sistema.dat::limites_intercambio`` and ``dger.dat`` to produce one
    stage-level base row per (line, stage) with ``block_id = None`` and direct/
    reverse MW bounds. Novomodelo rule 36 treats ``block_id = None`` as a key
    distinct from ``Some(b)``, so this base row is load-bearing: without it, a
    stage whose blocks are all uniform would fall back to ``lines.json``'s
    declared (stage-0) capacity for every later stage. It also reads
    ``patamar.dat::intercambio_patamares`` and folds each per-block
    multiplicative factor into an absolute-MW override row, ``direct_mw =
    base_direct_mw × direct_factor`` (and the reverse equivalent), per novomodelo
    decision 10. A block row is emitted only where it differs
    from the base (i.e. the factor is not 1.0 for both directions); a
    line-stage whose blocks are all uniform gets no block rows, since the base
    row alone is equivalent.

    The canonical pair logic (``src < tgt``) and line ID assignment exactly
    mirror ``convert_lines`` so that line IDs are consistent.  Interchange
    limits have no seasonalize flag, so post-study base bounds freeze at the
    last study stage's value — but the per-block factors do **not** share
    that freeze: they seasonally repeat the last study year's per-calendar-
    month pattern instead, so a post-study stage can still carry a non-trivial
    block override even though its base bounds are frozen at the (possibly
    zero) freeze-point value. On a resized horizon the limits and factors
    dated at or after the cutoff are left out, and a shortened study also
    leaves out the year-9999 post-study ones.

    Parameters
    ----------
    case:
        Parsed the source model case.
    id_map:
        Entity ID map.  Used to resolve subsystem codes to Novomodelo bus IDs
        (indirectly, via the same canonical-pair ordering used in
        ``convert_lines``).

    Returns
    -------
    pyarrow.Table
        Columns: ``line_id`` (INT32), ``stage_id`` (INT32),
        ``direct_mw`` (DOUBLE), ``reverse_mw`` (DOUBLE), ``block_id``
        (INT32, nullable — ``None`` for the stage-level base row).
    """
    limites_df = case.interchange_limits

    if limites_df is None or limites_df.empty:
        return pa.table(
            {
                "line_id": pa.array([], type=pa.int32()),
                "stage_id": pa.array([], type=pa.int32()),
                "block_id": pa.array([], type=pa.int32()),
                "direct_mw": pa.array([], type=pa.float64()),
                "reverse_mw": pa.array([], type=pa.float64()),
            },
            schema=_LINE_BOUNDS_SCHEMA,
        )

    horizon = case.horizon
    start_month = horizon.start_month
    start_year = horizon.start_year
    total_stages = horizon.total_stages

    pair_to_line_id = line_ids(case)
    caps = _InterchangeCaps.from_limites(_rows_before_cutoff(limites_df, horizon))
    factors_df = case.patamar.intercambio_patamares
    if factors_df is not None:
        factors_df = _rows_before_cutoff(factors_df, horizon)
    factors = _ExchangeBlockFactors.from_patamar(factors_df)

    rows = _LineBoundRows()

    # Last study stage's (year, calendar month). Interchange limits have no
    # seasonalize flag, so the post-study tail freezes at this stage's value
    # rather than repeating the last study year's seasonal pattern.
    ls_y, ls_m = horizon.year_month(horizon.last_study_stage)

    for pair, line_id in sorted(pair_to_line_id.items(), key=lambda x: x[1]):
        src, tgt = pair
        freeze_caps = caps.frozen_at(src, tgt, ls_y, ls_m)
        y, m = start_year, start_month
        for stage_id in range(total_stages):
            is_post_study = horizon.is_post_study(stage_id)
            stage_caps = freeze_caps if is_post_study else caps.at(src, tgt, y, m)
            rows.add_stage(
                line_id,
                stage_id,
                stage_caps,
                factors.for_month(src, tgt, y, m, is_post_study),
            )

            m += 1
            if m > 12:
                m = 1
                y += 1

    _LOG.info(
        "line_bounds: per-block override rows folded from patamar.dat "
        "exchange factors (novomodelo decision 10): %d; stage-level base "
        "rows: %d.",
        rows.block_rows_emitted,
        len(rows.line_id) - rows.block_rows_emitted,
    )

    return rows.to_table()


def _in_study_horizon(dt: object, horizon: StudyHorizon) -> bool:
    """Return True if *dt* falls within the deck's study + post-study horizon.

    Bounded by ``deck_total_stages``, not ``total_stages``: the entity set and its
    ids come from the whole deck at every study length.
    Year == ``POST_STUDY_YEAR`` marks a post-study entry (inewave convention).
    """
    if not isinstance(dt, date) or is_na(dt):
        return False
    yr = dt.year
    if yr == POST_STUDY_YEAR:
        return True
    return 0 <= horizon.stage_of(yr, dt.month) < horizon.deck_total_stages


def _build_ncs_group_to_id(
    case: NewaveCase,
    id_map: NewaveIdMap,
) -> dict[tuple[int, int], int]:
    """Build the canonical (codigo_submercado, indice_bloco) -> ncs_id mapping.

    Applies the same horizon filtering and bus_id validation used by
    ``convert_non_controllable_sources``.  This is the single authoritative
    NCS group mapping shared by ``convert_ncs_factors`` and
    ``convert_ncs_stats``.
    """
    sistema = case.sistema
    df_ncs: pd.DataFrame | None = sistema.geracao_usinas_nao_simuladas
    if df_ncs is None or df_ncs.empty:
        return {}

    horizon = case.horizon

    df_filtered = df_ncs[
        df_ncs["data"].apply(lambda dt: _in_study_horizon(dt, horizon))
    ].copy()
    groups = df_filtered.groupby(["codigo_submercado", "indice_bloco"], sort=True)

    result: dict[tuple[int, int], int] = {}
    ncs_id = 0
    for (sub_code, bloco), _group in groups:
        sub_code_int = int(sub_code)
        try:
            id_map.bus_id(sub_code_int)
        except KeyError:
            continue
        result[(sub_code_int, int(bloco))] = ncs_id
        ncs_id += 1

    return result


def convert_non_controllable_sources(
    case: NewaveCase,
    id_map: NewaveIdMap,
) -> dict:
    """Convert the source model non-simulated generation to a Novomodelo NCS entity JSON
    dict.

    Reads ``sistema.dat::geracao_usinas_nao_simuladas``.  Each unique
    ``(codigo_submercado, indice_bloco)`` pair becomes one NCS entity.

    Parameters
    ----------
    case:
        Parsed the source model case.
    id_map:
        Entity ID map.  Used to resolve subsystem codes to 0-based Novomodelo bus
        IDs.

    Returns
    -------
    dict
        JSON-serializable dict with key ``"non_controllable_sources"``
        containing a list of NCS entity dicts.
    """
    sistema = case.sistema
    df_ncs: pd.DataFrame | None = sistema.geracao_usinas_nao_simuladas

    if df_ncs is None or df_ncs.empty:
        return {
            "$schema": novomodelo_schemas.schema_url_for(
                "system/non_controllable_sources.json"
            ),
            "non_controllable_sources": [],
        }

    horizon = case.horizon

    # Filter to study + post-study horizon only.
    # Rows with year == 9999 are post-study entries in inewave convention.
    df_filtered = df_ncs[
        df_ncs["data"].apply(lambda dt: _in_study_horizon(dt, horizon))
    ].copy()

    # The source model carries no per-source commissioning date for the aggregated
    # non-controllable generation; treat every NCS as in service since the
    # historical record (Novomodelo uses the date only as a canonical-ordering key,
    # tiebroken by id).
    op_date = historical_start_date(case.dger)

    # Columns: codigo_submercado, indice_bloco, fonte, data, valor
    # Group by (codigo_submercado, indice_bloco) — each unique pair is one NCS.
    ncs_list: list[dict] = []
    ncs_id = 0
    undeclared: list[list[object]] = []

    groups = df_filtered.groupby(["codigo_submercado", "indice_bloco"], sort=True)

    for (sub_code, bloco), group in groups:
        sub_code_int = int(sub_code)
        try:
            bus_id = id_map.bus_id(sub_code_int)
        except KeyError:
            undeclared.append([sub_code_int, bloco])
            continue

        # fonte: use the first non-null value in the group.
        fonte_series = group["fonte"].dropna()
        fonte = str(fonte_series.iloc[0]).strip() if not fonte_series.empty else "NCS"

        # max_generation_mw: maximum non-NaN value across all rows in the group.
        valores = pd.to_numeric(group["valor"], errors="coerce")
        valid_vals = valores.dropna()
        max_gen = float(valid_vals.max()) if not valid_vals.empty else 0.0

        ncs_list.append(
            {
                "id": ncs_id,
                "name": f"{fonte}_{sub_code_int}",
                "operational_start_date": op_date,
                "bus_id": bus_id,
                "max_generation_mw": max_gen,
                # The source model pre-nets `geracao_usinas_nao_simuladas` from MERC
                # before the dispatch LP runs, so the aggregate is implicitly must-run.
                # Setting allow_curtailment=False instructs Novomodelo's LP to pin dispatch
                # to the realized availability for every scenario; otherwise the LP
                # discovers that curtailing NCS is one of the cheapest slacks and
                # produces a +15 % hydro / -23 % spillage divergence vs the source model
                # on this case family.
                "allow_curtailment": False,
            }
        )
        ncs_id += 1

    if undeclared:
        emit(
            Diagnostic(
                code="ncs-subsystem-undeclared",
                severity=Severity.INFO,
                category="Network",
                title=(
                    "Non-simulated generation of undeclared subsystems "
                    f"({len(undeclared)})"
                ),
                summary=(
                    "sistema.dat gives non-simulated generation for the listed "
                    "subsystems but declares no such subsystem, so neither "
                    "model has a bus for them and the case leaves that "
                    "generation out."
                ),
                table=DiagnosticTable(
                    columns=["Subsystem code", "Plant block"], rows=undeclared
                ),
                remediation=(
                    "Declare each listed subsystem in sistema.dat, or remove its "
                    "non-simulated generation."
                ),
            ),
            logger=_LOG,
        )
    return {
        "$schema": novomodelo_schemas.schema_url_for(
            "system/non_controllable_sources.json"
        ),
        "non_controllable_sources": ncs_list,
    }


def convert_ncs_factors(
    case: NewaveCase,
    id_map: NewaveIdMap,
) -> dict:
    """Convert patamar.dat NCS block factors to a Novomodelo non_controllable_factors dict.

    Reads ``patamar.dat::usinas_nao_simuladas``.  NCS entity IDs are assigned
    using the same ``(codigo_submercado, indice_bloco)`` sorted grouping as
    ``convert_non_controllable_sources`` in this module.

    Parameters
    ----------
    case:
        Parsed the source model case.
    id_map:
        Entity ID map.  Used for subsystem code validation.

    Returns
    -------
    dict
        JSON-serializable dict with key ``"non_controllable_factors"``.
    """
    patamar_file = case.patamar
    df: pd.DataFrame | None = patamar_file.usinas_nao_simuladas

    if df is None or df.empty:
        return {
            "$schema": novomodelo_schemas.schema_url_for(
                "scenarios/non_controllable_factors.json"
            ),
            "non_controllable_factors": [],
        }

    horizon = case.horizon
    start_month = horizon.start_month
    start_year = horizon.start_year
    total_stages = horizon.total_stages

    # Filter to study + post-study horizon (year == 9999 is post-study).
    df = df[df["data"].apply(lambda dt: _in_study_horizon(dt, horizon))].copy()

    if df.empty:
        return {
            "$schema": novomodelo_schemas.schema_url_for(
                "scenarios/non_controllable_factors.json"
            ),
            "non_controllable_factors": [],
        }

    # Columns: codigo_submercado, indice_bloco, data, patamar, valor
    # The ``patamar`` field is a GLOBAL running index across all NCS sources:
    # source 1 -> patamares 1..P, source 2 -> P+1..2P, etc. (P = number of load blocks).
    # The per-source block ordinal is therefore ``(patamar - 1) % P``, NOT ``patamar -
    # 1`` — using the raw index parks every source past the first on out-of-range
    # blocks, flattening its per-block NCS profile (so Novomodelo could not reshape per-block
    # load the way the source model does, the so_se divergence).
    num_blocks = patamar_file.numero_patamares or 1

    # Build per-(sub_code, bloco, yr, cal_month, block_id) -> factor lookup.
    NcsKey = tuple  # (sub_code, bloco, yr, cal_month, block_id)
    factor_map: dict[NcsKey, float] = {}

    for _, row in _rows_before_cutoff(df, horizon).iterrows():
        sub_code = int(row["codigo_submercado"])
        bloco = int(row["indice_bloco"])
        block_id = (int(row["patamar"]) - 1) % num_blocks
        val = float(row["valor"])
        dt = row["data"]
        yr = int(dt.year)
        cal_month = int(dt.month)
        factor_map[(sub_code, bloco, yr, cal_month, block_id)] = val

    # Last-year seasonal fallback.
    last_yr_map: dict[tuple[int, int, int, int], tuple[int, float]] = {}
    for (sub_code, bloco, yr, cal_month, block_id), val in factor_map.items():
        k4 = (sub_code, bloco, cal_month, block_id)
        existing = last_yr_map.get(k4)
        if existing is None or yr > existing[0]:
            last_yr_map[k4] = (yr, val)

    last_factor: dict[tuple[int, int, int, int], float] = {
        k: v for k, (_, v) in last_yr_map.items()
    }

    # Use the shared canonical NCS group -> ID mapping to guarantee consistency
    # with convert_non_controllable_sources and convert_ncs_stats.
    ncs_group_map = _build_ncs_group_to_id(case, id_map)

    results: list[dict] = []

    for (sub_code, bloco), ncs_id in sorted(ncs_group_map.items(), key=lambda x: x[1]):
        y, m = start_year, start_month
        for stage_id in range(total_stages):
            is_post_study = horizon.is_post_study(stage_id)

            block_factors: list[dict] = []
            for block_id in range(num_blocks):
                if is_post_study:
                    factor = last_factor.get((sub_code, bloco, m, block_id), 1.0)
                else:
                    factor = factor_map.get(
                        (sub_code, bloco, y, m, block_id),
                        last_factor.get((sub_code, bloco, m, block_id), 1.0),
                    )
                block_factors.append(
                    {
                        "block_id": block_id,
                        "factor": max(factor, 1e-6),
                    }
                )

            results.append(
                {
                    "ncs_id": ncs_id,
                    "stage_id": stage_id,
                    "block_factors": block_factors,
                }
            )

            m += 1
            if m > 12:
                m = 1
                y += 1

    return {
        "$schema": novomodelo_schemas.schema_url_for(
            "scenarios/non_controllable_factors.json"
        ),
        "non_controllable_factors": results,
    }


def _ncs_bounds_by_month(
    frame: pd.DataFrame,
) -> dict[tuple[int, int, int, int], float]:
    """``(sub_code, bloco, year, cal_month)`` -> MW of the listed rows; year 9999
    keeps its own key, the post-study entries."""
    bounds: dict[tuple[int, int, int, int], float] = {}
    for _, row in frame.iterrows():
        val_raw = row["valor"]
        if is_na(val_raw):
            continue
        dt = row["data"]
        bounds[
            (
                int(row["codigo_submercado"]),
                int(row["indice_bloco"]),
                int(dt.year),
                int(dt.month),
            )
        ] = float(val_raw)
    return bounds


def convert_ncs_stats(
    case: NewaveCase,
    id_map: NewaveIdMap,
) -> pa.Table:
    """Convert sistema.dat NCS generation to ``non_controllable_stats.parquet``.

    Produces the stochastic availability model for each NCS entity.  Since the source
    model NCS generation is deterministic, ``std`` is always 0.0 and ``mean`` is the
    availability factor: ``available_mw / max_generation_mw``.

    NCS IDs are assigned using the same ``(codigo_submercado, indice_bloco)``
    sorted grouping as ``convert_non_controllable_sources``.

    Parameters
    ----------
    case:
        Parsed the source model case.
    id_map:
        Entity ID map (unused directly; kept for API consistency).

    Returns
    -------
    pyarrow.Table
        Columns: ``ncs_id`` (INT32), ``stage_id`` (INT32),
        ``mean`` (DOUBLE), ``std`` (DOUBLE).
    """
    _NCS_STATS_SCHEMA = pa.schema(
        [
            pa.field("ncs_id", pa.int32()),
            pa.field("stage_id", pa.int32()),
            pa.field("mean", pa.float64()),
            pa.field("std", pa.float64()),
        ]
    )

    sistema = case.sistema
    df_raw: pd.DataFrame | None = sistema.geracao_usinas_nao_simuladas

    if df_raw is None or df_raw.empty:
        return pa.table(
            {
                "ncs_id": pa.array([], type=pa.int32()),
                "stage_id": pa.array([], type=pa.int32()),
                "mean": pa.array([], type=pa.float64()),
                "std": pa.array([], type=pa.float64()),
            },
            schema=_NCS_STATS_SCHEMA,
        )

    horizon = case.horizon
    start_month = horizon.start_month
    start_year = horizon.start_year
    total_stages = horizon.total_stages

    deck_bounds = _ncs_bounds_by_month(df_raw)
    bounds_map = _ncs_bounds_by_month(_rows_before_cutoff(df_raw, horizon))

    # Build last-year seasonal fallback (for post-study and missing study stages).
    # Use year == 9999 rows preferentially as post-study entries; otherwise use
    # the highest real year available.
    last_yr_bounds: dict[tuple[int, int, int], tuple[int, float]] = {}
    for (sub_code, bloco, yr, cal_month), val in bounds_map.items():
        k3 = (sub_code, bloco, cal_month)
        existing = last_yr_bounds.get(k3)
        if existing is None or yr > existing[0]:
            last_yr_bounds[k3] = (yr, val)

    last_bounds: dict[tuple[int, int, int], float] = {
        k: v for k, (_, v) in last_yr_bounds.items()
    }

    # Use the shared canonical NCS group -> ID mapping.
    ncs_group_map = _build_ncs_group_to_id(case, id_map)

    # Capacity is the entity's max_generation_mw: it reads the whole deck, not the
    # rows before the cutoff, so it does not shrink with the horizon.
    max_gen_per_ncs: dict[int, float] = {}
    for (sub_code, bloco), ncs_id in ncs_group_map.items():
        vals = [
            v
            for (sc, bl, _yr, _cm), v in deck_bounds.items()
            if sc == sub_code and bl == bloco
        ]
        max_gen_per_ncs[ncs_id] = max(vals) if vals else 0.0

    rows_ncs_id: list[int] = []
    rows_stage_id: list[int] = []
    rows_mean: list[float] = []
    rows_std: list[float] = []

    for (sub_code, bloco), ncs_id in sorted(ncs_group_map.items(), key=lambda x: x[1]):
        max_gen = max_gen_per_ncs[ncs_id]
        rows_before_block = len(rows_ncs_id)

        y, m = start_year, start_month
        for stage_id in range(total_stages):
            is_post_study = horizon.is_post_study(stage_id)

            if is_post_study:
                gen_mw = last_bounds.get((sub_code, bloco, m))
            else:
                gen_mw = bounds_map.get((sub_code, bloco, y, m))
                if gen_mw is None:
                    gen_mw = last_bounds.get((sub_code, bloco, m))

            # Dated only after the transition: must not generate in the post-study.
            if gen_mw is None and horizon.after_transition(stage_id):
                gen_mw = 0.0

            if gen_mw is not None:
                mean = gen_mw / max_gen if max_gen > 0 else 0.0
                mean = max(0.0, min(1.0, mean))
                rows_ncs_id.append(ncs_id)
                rows_stage_id.append(stage_id)
                rows_mean.append(mean)
                rows_std.append(0.0)

            m += 1
            if m > 12:
                m = 1
                y += 1

        if horizon.differs_from_deck and len(rows_ncs_id) == rows_before_block:
            # novomodelo runs a source with no stats row at its installed capacity.
            rows_ncs_id += [ncs_id] * total_stages
            rows_stage_id += range(total_stages)
            rows_mean += [0.0] * total_stages
            rows_std += [0.0] * total_stages

    return pa.table(
        {
            "ncs_id": pa.array(rows_ncs_id, type=pa.int32()),
            "stage_id": pa.array(rows_stage_id, type=pa.int32()),
            "mean": pa.array(rows_mean, type=pa.float64()),
            "std": pa.array(rows_std, type=pa.float64()),
        },
        schema=_NCS_STATS_SCHEMA,
    )
