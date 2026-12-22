"""Novomodelo-to-DECOMP mapping rules, one named function per premise.

Each premise lives in exactly one function so it stays individually testable,
documented and revertible. Nothing here performs I/O.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from novomodelo_bridge.core.calendar_months import first_of_next_month
from novomodelo_bridge.core.case_identity import CaseIds, name_key
from novomodelo_bridge.core.diagnostics import counted
from novomodelo_bridge.core.errors import StaleRunOutputError
from novomodelo_bridge.core.policy_dates import (
    UNDATED,
    date_from_yyyymmdd,
    hours_between,
)
from novomodelo_bridge.core.tolerances import floats_differ
from novomodelo_bridge.core.transhipment_bus import (
    TRANSHIPMENT_BUS_ID,
    TRANSHIPMENT_BUS_NAME,
)
from novomodelo_bridge.core.units import MEAN_MONTH_HOURS
from novomodelo_bridge.decomp.case_identity import SourceHydro
from novomodelo_bridge.dessem.exporters.fcf.core.layout import (
    GNL_EXPORT_MIDDLE_OFFSET,
    cortdeco_gnl_offset,
)

if TYPE_CHECKING:
    from novomodelo_bridge.dessem.exporters.fcf.core.inputs_reader import (
        BusInfo,
        CommitmentWindow,
        HydroInfo,
        StageInfo,
        ThermalInfo,
    )
    from novomodelo_bridge.dessem.exporters.fcf.core.layout import CutBlockOffsets
    from novomodelo_bridge.dessem.exporters.fcf.core.reader import (
        AffinePieceRecord,
        EntitySlotRecord,
        PolicyManifest,
        StageCutPool,
    )

_LOG = logging.getLogger(__name__)

# Premise P2: DECOMP works in 10^3 R$ while Novomodelo works in R$.
DECOMP_COST_DIVISOR = 1000.0

# Premise P9: Day-count basis 365.25.
DAYS_PER_YEAR = 365.25

# Premise P6: the transhipment bus is the interconnection node, not a submarket.
EXCLUDED_BUS_ID = TRANSHIPMENT_BUS_ID
EXCLUDED_BUS_NAME = TRANSHIPMENT_BUS_NAME
SUBMARKET_COUNT = 5

# Entity type codes
ENTITY_TYPE_HYDRO_STORAGE = 0
ENTITY_TYPE_HYDRO_INFLOW_LAG = 1
ENTITY_TYPE_ANTICIPATED_THERMAL = 2
ENTITY_TYPE_HYDRO_TRANSIT_BUCKET = 3


class MappingError(Exception):
    """Raised when an input violates a mapping rule."""


@dataclass(frozen=True)
class SlotIndex:
    """Entity-manifest positions grouped by axis, ascending within each group."""

    storage: tuple[int, ...]
    inflow_lag: tuple[int, ...]
    anticipated_thermal: tuple[int, ...]
    transit_bucket: tuple[int, ...]


@dataclass(frozen=True)
class InflowLagAudit:
    """Counted record of inflow-lag coefficients premise P8 drops."""

    per_pool: tuple[tuple[int, int], ...]
    total: int


@dataclass(frozen=True)
class GnlDropAudit:
    """Counted record of anticipated-thermal coefficients premise P14 drops."""

    per_pool: tuple[tuple[int, int], ...]
    total: int


def index_slots(slots: Sequence[EntitySlotRecord]) -> SlotIndex:
    """Group slot positions by axis."""
    storage: list[int] = []
    inflow_lag: list[int] = []
    anticipated_thermal: list[int] = []
    transit_bucket: list[int] = []

    for position, slot in enumerate(slots):
        if slot.entity_type == ENTITY_TYPE_HYDRO_STORAGE:
            storage.append(position)
        elif slot.entity_type == ENTITY_TYPE_HYDRO_INFLOW_LAG:
            inflow_lag.append(position)
        elif slot.entity_type == ENTITY_TYPE_ANTICIPATED_THERMAL:
            anticipated_thermal.append(position)
        elif slot.entity_type == ENTITY_TYPE_HYDRO_TRANSIT_BUCKET:
            transit_bucket.append(position)

    return SlotIndex(
        storage=tuple(storage),
        inflow_lag=tuple(inflow_lag),
        anticipated_thermal=tuple(anticipated_thermal),
        transit_bucket=tuple(transit_bucket),
    )


def has_interval(slot: EntitySlotRecord) -> bool:
    """Whether the slot's `interval_start` is set rather than `UNDATED`."""
    return slot.interval_start != UNDATED


# ---------------------------------------------------------------------------
# Premise P2: Cost unit conversion
# ---------------------------------------------------------------------------


def to_decomp_cost(value: float) -> float:
    """Convert one Novomodelo currency value to DECOMP's 10^3 R$ (premise P2)."""
    return value / DECOMP_COST_DIVISOR


def to_decomp_costs(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert a coefficient vector to DECOMP's 10^3 R$ (premise P2)."""
    return np.asarray(values, dtype=np.float64) / DECOMP_COST_DIVISOR


# ---------------------------------------------------------------------------
# Premise P4: GNL sign convention
# ---------------------------------------------------------------------------


def negate_gnl_array(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Flip a GNL coefficient vector's sign (premise P4)."""
    return -np.asarray(values, dtype=np.float64)


# ---------------------------------------------------------------------------
# Premise P6: Submarket mapping
# ---------------------------------------------------------------------------


def submarket_for_bus(bus_id: int, case_ids: CaseIds) -> int:
    """The DECOMP submarket number of a case bus: the ``SB`` code of the deck
    bus *case_ids* pairs it with (premise P6)."""
    code = case_ids.deck_bus(bus_id)
    if code == EXCLUDED_BUS_ID:
        raise MappingError(
            f"bus {bus_id} is the interconnection node and has no submarket"
        )
    if code is None or code <= 0:
        raise MappingError(f"bus {bus_id} is no submarket of the deck")
    return code


def select_submarket_buses(buses: Sequence[BusInfo]) -> tuple[BusInfo, ...]:
    """Return buses that become DECOMP submarkets: all but the interconnection
    node, which a case names :data:`EXCLUDED_BUS_NAME` whatever its id."""
    excluded = [bus for bus in buses if name_key(bus.name) == EXCLUDED_BUS_NAME]
    if len(excluded) != 1:
        raise MappingError(
            f"expected exactly one bus named {EXCLUDED_BUS_NAME}, the "
            f"interconnection node, found {len(excluded)}"
        )
    selected = tuple(bus for bus in buses if bus.id != excluded[0].id)
    if len(selected) != SUBMARKET_COUNT:
        raise MappingError(
            f"expected {SUBMARKET_COUNT} submarket buses, found {len(selected)}"
        )
    return selected


# ---------------------------------------------------------------------------
# Premise P7: Cut-building pools
# ---------------------------------------------------------------------------


def cut_building_pools(pools: Mapping[int, StageCutPool]) -> tuple[int, ...]:
    """Return the pools holding cuts past their warm-start slots, ascending."""
    return tuple(
        sorted(
            pool_id
            for pool_id, pool in pools.items()
            if pool.populated_count > pool.warm_start_count
        )
    )


# ---------------------------------------------------------------------------
# Premise P8: Inflow lag audit
# ---------------------------------------------------------------------------


def inflow_lag_drop_audit(pools: Mapping[int, StageCutPool]) -> InflowLagAudit:
    """Count the inflow-lag coefficients premise P8 drops, per pool."""
    per_pool = []
    for pool_id in sorted(pools):
        pool = pools[pool_id]
        lag_slots = len(index_slots(pool.slots).inflow_lag)
        per_pool.append((pool_id, lag_slots * len(pool.pieces)))

    total = sum(count for _, count in per_pool)
    if total:
        _LOG.info(
            "premise P8 drops %d inflow-lag coefficients: %s",
            total,
            ", ".join(
                f"pool {pool_id}={count}" for pool_id, count in per_pool if count
            ),
        )
    else:
        _LOG.info("premise P8 drops no inflow-lag coefficients on this case")
    return InflowLagAudit(per_pool=tuple(per_pool), total=total)


# ---------------------------------------------------------------------------
# Premise P14: GNL drop audit
# ---------------------------------------------------------------------------


def gnl_drop_audit(
    pools: Mapping[int, StageCutPool],
    trunk_pool_ids: Sequence[int],
    deliveries: GnlDeliveries,
) -> GnlDropAudit:
    """Count the GNL coefficients the written cuts leave out, per cut-building pool."""
    delivered = sum(slot is not None for slot in deliveries.slots)
    per_pool = []
    for node, pool_id in enumerate(trunk_pool_ids):
        pool = pools[pool_id]
        written_cuts = sum(
            piece.slot_index >= pool.warm_start_count for piece in pool.pieces
        )
        gnl_slots = len(index_slots(pool.slots).anticipated_thermal)
        written_slots = delivered if node == 0 else 0
        per_pool.append((pool_id, (gnl_slots - written_slots) * written_cuts))

    total = sum(count for _, count in per_pool)
    if total:
        _LOG.info(
            "premise P14 drops %d anticipated-thermal coefficients: %s",
            total,
            ", ".join(
                f"pool {pool_id}={count}" for pool_id, count in per_pool if count
            ),
        )
    else:
        _LOG.info("premise P14 drops no anticipated-thermal coefficients on this case")
    return GnlDropAudit(per_pool=tuple(per_pool), total=total)


# ---------------------------------------------------------------------------
# Premise P9: Discount factors
# ---------------------------------------------------------------------------


def parse_start_date(stage: StageInfo) -> date:
    """Parse a stage's start_date as ISO-8601."""
    try:
        return date.fromisoformat(stage.start_date)
    except ValueError as exc:
        raise MappingError(
            f"stage {stage.id} start_date {stage.start_date!r} is not ISO-8601"
        ) from exc


def parse_end_date(stage: StageInfo) -> date:
    """Parse a stage's end_date as ISO-8601."""
    try:
        return date.fromisoformat(stage.end_date)
    except ValueError as exc:
        raise MappingError(
            f"stage {stage.id} end_date {stage.end_date!r} is not ISO-8601"
        ) from exc


def discount_factors(
    stages: Sequence[StageInfo], annual_rate: float
) -> tuple[float, ...]:
    """Per-stage discount factors, duration-proportional on 365.25-day year."""
    if not stages:
        return ()
    if annual_rate <= -1.0:
        raise MappingError(f"annual discount rate must exceed -1, got {annual_rate}")

    origin = parse_start_date(stages[0])
    factors = []
    for stage in stages:
        elapsed_days = (parse_start_date(stage) - origin).days
        if elapsed_days < 0:
            raise MappingError(
                f"stage {stage.id} starts {abs(elapsed_days)} days before stage 0"
            )
        factors.append(_discount_factor(elapsed_days, annual_rate))
    return tuple(factors)


def _discount_factor(elapsed_days: int, annual_rate: float) -> float:
    return (1.0 + annual_rate) ** (-elapsed_days / DAYS_PER_YEAR)


# ---------------------------------------------------------------------------
# Premise P15: GNL lag months
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceGnlThermal:
    """A GNL plant as the source deck declares it: `TG` code and name, `NL` lag."""

    code: int
    name: str
    lag_months: int | None


def gnl_lag_months(
    gnl_thermals: Sequence[ThermalInfo], source: Sequence[SourceGnlThermal]
) -> tuple[int, ...]:
    """Each anticipated thermal's lag in whole months, from the deck's `NL` register.

    *gnl_thermals* ascend by novomodelo id and *source* by deck code; they pair by
    position because a case numbers its GNL plants in ascending code order,
    by their codes or, converted before ids took the deck's codes, after its
    `CT` plants. The names must agree.

    Raises:
        MappingError: the plant counts or names differ, or a plant has no `NL` lag.
    """
    if len(gnl_thermals) != len(source):
        raise MappingError(
            f"the deck declares {len(source)} GNL plants but the case holds "
            f"{len(gnl_thermals)} anticipated thermals; export from the deck the "
            "case was converted from"
        )
    lags: list[int] = []
    for thermal, plant in zip(gnl_thermals, source, strict=True):
        if thermal.name != plant.name:
            raise MappingError(
                f"anticipated thermal {thermal.id} is {thermal.name!r} in the case "
                f"but GNL plant {plant.code} in the deck is {plant.name!r}; export "
                "from the deck the case was converted from"
            )
        if plant.lag_months is None:
            raise MappingError(
                f"GNL plant {plant.code} ({plant.name}) has no NL record in the "
                "deck's dadgnl file, so its dispatch-anticipation lag in months "
                "is unknown"
            )
        lags.append(plant.lag_months)
    _LOG.info("premise P15: GNL lag months %s from the deck's NL records", lags)
    return tuple(lags)


# ---------------------------------------------------------------------------
# Premise P14: GNL delivery selection
# ---------------------------------------------------------------------------


class GnlDelivery(NamedTuple):
    """A delivery interval of a GNL plant; *end* is exclusive."""

    start: date
    end: date

    @property
    def hours(self) -> float:
        """The interval's hours, the divisor of the plant's GNL coefficient."""
        return hours_between(self.start, self.end)


@dataclass(frozen=True)
class GnlSlot:
    """A GNL thermal's priced slot: its position in the pool and its delivery interval."""

    position: int
    delivery: GnlDelivery


@dataclass(frozen=True)
class GnlDeliveries:
    """Each GNL thermal's slot for the delivery decided in the first stage.

    `slots` holds one entry per GNL thermal, in the thermals' order, `None` where
    the pool has no such slot. `first_stage` is `None` only when the case has no
    GNL thermal.
    """

    first_stage: StageInfo | None
    slots: tuple[GnlSlot | None, ...]

    @property
    def first_stage_hours(self) -> float:
        """The first stage's calendar hours, `0.0` when there is no stage."""
        if self.first_stage is None:
            return 0.0
        return hours_between(
            parse_start_date(self.first_stage), parse_end_date(self.first_stage)
        )


@dataclass(frozen=True)
class GnlPlant:
    """A GNL plant of the deck paired with its anticipated thermal in the case."""

    code: int
    """The deck's TG code."""
    name: str
    lag: int
    """The deck's NL lag, in months."""
    thermal: ThermalInfo
    submarket: int
    """The deck's SB code of the thermal's bus (premise P6)."""
    slot: GnlSlot | None
    """The slot of the delivery the first stage decides, whose coefficient the
    cuts carry; `None` when the policy holds no slot for it."""


def _decided_in_first_stage(
    delivery_end: date, lead_hours: float, first_start: date, first_end: date
) -> bool:
    """Whether novomodelo's lead-time resolver names the first stage as the decider
    of a delivery ending at *delivery_end*.

    The decider is the stage holding `delivery end - lead`, anchored at the
    delivery's end, not its start; a boundary resolves to the earlier stage, so the
    first stage holds the target in `(start, end]`.
    """
    target = hours_between(first_start, delivery_end) - lead_hours
    span = hours_between(first_start, first_end)
    after_start = target > 0.0 and floats_differ(target, 0.0)
    up_to_end = target < span or not floats_differ(target, span)
    return after_start and up_to_end


def _dated_slots(
    pool: StageCutPool, thermal: ThermalInfo
) -> list[tuple[int, date, date]]:
    """The thermal's delivery slots with an interval, as `(position, start, end)`."""
    dated: list[tuple[int, date, date]] = []
    for position, slot in enumerate(pool.slots):
        if (
            slot.entity_type != ENTITY_TYPE_ANTICIPATED_THERMAL
            or slot.entity_id != thermal.id
            or not has_interval(slot)
        ):
            continue
        try:
            start = date_from_yyyymmdd(slot.interval_start)
        except ValueError as exc:
            raise MappingError(
                f"GNL thermal {thermal.id} ({thermal.name}) has a delivery slot "
                f"starting {slot.interval_start}, which is not a YYYYMMDD date"
            ) from exc
        try:
            end = date_from_yyyymmdd(slot.interval_end)
        except ValueError as exc:
            raise MappingError(
                f"GNL thermal {thermal.id} ({thermal.name}) has a slot delivering "
                f"from {start} whose end {slot.interval_end} is not a YYYYMMDD date"
            ) from exc
        dated.append((position, start, end))
    return dated


def _first_stage_slot(
    pool: StageCutPool, thermal: ThermalInfo, first_start: date, first_end: date
) -> GnlSlot | None:
    """The thermal's slot of the delivery it commits in the first stage, if any."""
    lead = thermal.lead_time_hours
    if lead is None:
        raise ValueError(f"GNL thermal {thermal.id} ({thermal.name}) has no lead time")
    dated = _dated_slots(pool, thermal)
    decided = [
        slot
        for slot in dated
        if _decided_in_first_stage(slot[2], lead, first_start, first_end)
    ]
    if len(decided) > 1:
        starts = ", ".join(str(start) for _, start, _ in decided)
        raise MappingError(
            f"GNL thermal {thermal.id} ({thermal.name}) has {len(decided)} slots "
            f"decided in the first stage, delivering from {starts}; exactly one is "
            "expected, so the coefficient to export is ambiguous"
        )
    if not decided:
        return None

    position, start, end = decided[0]
    later_starts = [other for _, other, _ in dated if other > start]
    if later_starts:
        raise StaleRunOutputError(
            f"GNL thermal {thermal.id} ({thermal.name}) has a slot delivering from "
            f"{max(later_starts)}, later than the slot decided in the first stage, "
            f"which delivers from {start}. The policy does not match the case's "
            f"lead time of {lead:g} h."
        )
    return GnlSlot(position=position, delivery=GnlDelivery(start, end))


def select_gnl_deliveries(
    pool: StageCutPool,
    gnl_thermals: Sequence[ThermalInfo],
    stages: Sequence[StageInfo],
) -> GnlDeliveries:
    """Each GNL thermal's slot for the delivery it commits in the first stage.

    *pool* is the first cut-building pool. A slot is found by its delivery
    interval, never by its rotating ring index, which names a different delivery
    in every pool.

    Raises:
        MappingError: the pool is not at stage 0, a thermal has more than one slot
            decided in the first stage, or a candidate's dates are not valid.
        StaleRunOutputError: a thermal has a slot delivering later than the one
            decided in the first stage.
    """
    if not gnl_thermals:
        return GnlDeliveries(first_stage=None, slots=())
    if pool.graph_stage_id != 0:
        raise MappingError(
            f"the first cut-building pool is at stage {pool.graph_stage_id}, but "
            "GNL coefficients are exported only from a pool at stage 0, whose "
            "decisions they price"
        )

    first_stage = stages[0]
    first_start = parse_start_date(first_stage)
    first_end = parse_end_date(first_stage)
    return GnlDeliveries(
        first_stage=first_stage,
        slots=tuple(
            _first_stage_slot(pool, thermal, first_start, first_end)
            for thermal in gnl_thermals
        ),
    )


# ---------------------------------------------------------------------------
# Premise P12: GNL load-block hours of the month after the study
# ---------------------------------------------------------------------------


def month_after_study(stages: Sequence[StageInfo]) -> date:
    """The first day of the first calendar month starting on or after the day
    the case's last stage ends."""
    study_end = parse_end_date(stages[-1])
    return study_end if study_end.day == 1 else first_of_next_month(study_end)


def month_after_study_block_hours(
    stages: Sequence[StageInfo],
    patamar_fractions: Mapping[tuple[int, int], Sequence[float]],
    n_patamares: int,
) -> tuple[float, ...]:
    """The load-block hours of the month after the study.

    The short-term case holds no load blocks past its study, so they are
    DECOMP's mean month split by the deck's `cortesh.dat` shares.

    Raises:
        MappingError: *patamar_fractions* holds no shares for that month, or
            not *n_patamares* of them.
    """
    return month_block_hours(
        patamar_fractions,
        month_after_study(stages),
        n_patamares,
        month_label="the month after the study",
        purpose="Register 9 of mapcut carries that month's load-block hours.",
    )


def second_month_after_study_block_hours(
    stages: Sequence[StageInfo],
    patamar_fractions: Mapping[tuple[int, int], Sequence[float]],
    n_patamares: int,
) -> tuple[float, ...]:
    """The load-block hours of the month after the month after the study, the
    month whose generation the last stage signals (P25).

    Raises:
        MappingError: *patamar_fractions* holds no shares for that month, or
            not *n_patamares* of them.
    """
    return month_block_hours(
        patamar_fractions,
        first_of_next_month(month_after_study(stages)),
        n_patamares,
        month_label="the second month after the study",
        purpose=(
            "Register 10 of mapcut prices the GNL generation the last stage "
            "signals for that month."
        ),
    )


def _year_month(key: tuple[int, int]) -> str:
    return f"{key[0]}-{key[1]:02d}"


def month_block_hours(
    patamar_fractions: Mapping[tuple[int, int], Sequence[float]],
    month_start: date,
    n_patamares: int,
    *,
    month_label: str,
    purpose: str,
) -> tuple[float, ...]:
    """The load-block hours of the calendar month starting on *month_start*.

    Each is its patamar's share in *patamar_fractions*, keyed by calendar
    `(year, month)`, of DECOMP's mean month (`MEAN_MONTH_HOURS`), never of the
    month's calendar hours: the `mapcut` DECOMP writes and the `infofcf.dat`
    DECODESS writes split that mean month. *month_label* names that month and
    *purpose* is the sentence saying what its hours feed, for the refusal.

    Raises:
        MappingError: *patamar_fractions* holds no shares for that month, or
            not *n_patamares* of them.
    """
    key = (month_start.year, month_start.month)
    shares = patamar_fractions.get(key)
    if shares is None:
        covered = (
            f", where it covers {_year_month(min(patamar_fractions))} to "
            f"{_year_month(max(patamar_fractions))}"
            if patamar_fractions
            else ""
        )
        raise MappingError(
            f"The deck's cortesh.dat gives no patamar durations for "
            f"{_year_month(key)}, {month_label}{covered}. {purpose} This "
            "cortesh.dat is not the one that comes with the NEWAVE cuts the "
            "deck's FC NEWV21 record names, or those cuts do not reach the "
            "month. Get the cortesh.dat that comes with those cuts."
        )
    if len(shares) != n_patamares:
        raise MappingError(
            f"The deck's cortesh.dat gives {counted(len(shares), 'patamar duration')} "
            f"for {_year_month(key)}, but the case's stages have "
            f"{counted(n_patamares, 'load block')}. This cortesh.dat is not the "
            "one that comes with the NEWAVE cuts the deck's FC NEWV21 record "
            "names. Get the cortesh.dat that comes with those cuts."
        )
    return tuple(share * MEAN_MONTH_HOURS for share in shares)


def gnl_block(
    deliveries: GnlDeliveries,
    coefficients: NDArray[np.float64],
    offsets: CutBlockOffsets,
) -> NDArray[np.float64]:
    """One cut's `pi_gnl` block, each GNL coefficient in R$/MWh on every load block.

    Divides the R$/MW coefficient by the hours of the plant's own slot, never by
    the stage's or the month's; a multiply by the reciprocal is 1 ulp off. The sign
    is kept: the writer negates it (premise P4).

    Raises:
        MappingError: the slot count does not match `offsets.n_sbm_gnl`, a slot
            position is outside *coefficients*, or a slot has no hours.
    """
    if len(deliveries.slots) != offsets.n_sbm_gnl:
        raise MappingError(
            f"{len(deliveries.slots)} GNL delivery slots but the cut layout "
            f"holds {offsets.n_sbm_gnl} GNL entries"
        )
    block = np.zeros(offsets.ncoef - offsets.pi_gnl)
    for entry, slot in enumerate(deliveries.slots):
        if slot is None:
            continue
        if not 0 <= slot.position < len(coefficients):
            raise MappingError(
                f"GNL entry {entry} points at coefficient {slot.position} but the "
                f"coefficient vector has {len(coefficients)} elements"
            )
        hours = slot.delivery.hours
        if hours <= 0.0:
            raise MappingError(
                f"GNL entry {entry} is priced on a delivery of {hours:g} "
                "hours, which cannot convert R$/MW to R$/MWh"
            )
        value = coefficients[slot.position] / hours
        # TRACKED NOVOMODELO-GAP (C24): novomodelo prices one value per delivery, not per load block.
        for patamar in range(offsets.n_patamares):
            index = cortdeco_gnl_offset(
                offsets, entry, GNL_EXPORT_MIDDLE_OFFSET, patamar
            )
            block[index - offsets.pi_gnl] = value
    return block


# ---------------------------------------------------------------------------
# Tree traversal
# ---------------------------------------------------------------------------


def tree_indices(manifest: PolicyManifest) -> tuple[int, ...]:
    """DECOMP's 1-based parent index per node, from the policy graph edges."""
    node_ids = [node.id for node in manifest.nodes]
    if node_ids != list(range(len(node_ids))):
        raise MappingError(
            f"node ids must be contiguous 0..{len(node_ids) - 1}; got {node_ids[:8]}..."
        )
    known = set(node_ids)

    parents: dict[int, int] = {}
    for edge in manifest.edges:
        if edge.source_id not in known:
            raise MappingError(
                f"edge {edge.source_id} -> {edge.target_id} names unknown source"
            )
        if edge.target_id not in known:
            raise MappingError(
                f"edge {edge.source_id} -> {edge.target_id} names unknown target"
            )
        if edge.target_id in parents:
            raise MappingError(
                f"node {edge.target_id} has more than one parent "
                f"({parents[edge.target_id]} and {edge.source_id})"
            )
        parents[edge.target_id] = edge.source_id

    roots = [node_id for node_id in node_ids if node_id not in parents]
    if len(roots) != 1:
        raise MappingError(f"expected exactly one root node, found {len(roots)}")
    return tuple(parents.get(node_id, node_id) + 1 for node_id in node_ids)


def first_node_per_stage(manifest: PolicyManifest) -> tuple[int, ...]:
    """DECOMP's 1-based first-node id per stage, ordered by stage_id ascending."""
    node_ids = [node.id for node in manifest.nodes]
    if node_ids != list(range(len(node_ids))):
        raise MappingError(
            f"node ids must be contiguous 0..{len(node_ids) - 1}; got {node_ids[:8]}..."
        )

    stage_sequence = [node.stage_id for node in manifest.nodes]
    for prev_stage, next_stage in itertools.pairwise(stage_sequence):
        if next_stage < prev_stage:
            raise MappingError(
                f"stage ids must be non-decreasing in node-id order; "
                f"got {stage_sequence[:8]}..."
            )

    first_by_stage: dict[int, int] = {}
    for node in manifest.nodes:
        current = first_by_stage.get(node.stage_id)
        if current is None or node.id < current:
            first_by_stage[node.stage_id] = node.id

    observed = sorted(first_by_stage)
    expected = list(range(manifest.num_stages))
    if observed != expected:
        raise MappingError(
            f"stage ids must be contiguous 0..{manifest.num_stages - 1}; got {observed}"
        )
    return tuple(first_by_stage[stage_id] + 1 for stage_id in observed)


# ---------------------------------------------------------------------------
# Hydro codes
# ---------------------------------------------------------------------------


def storage_plant_ids(slots: Sequence[EntitySlotRecord]) -> tuple[int, ...]:
    """The hydro ids of a pool's storage axes, in slot order.

    Slot order is novomodelo's plant order, not ascending id order, and it orders
    every per-plant `mapcut` record and each cut's `pi_varm` block.

    Raises:
        MappingError: storage is not one block at the head of the slots.
    """
    positions = index_slots(slots).storage
    if positions != tuple(range(len(positions))):
        raise MappingError(
            f"storage occupies slot positions {positions[:4]}... "
            f"({len(positions)} slots) instead of leading the slots as one block"
        )
    return tuple(slots[position].entity_id for position in positions)


def plant_codes(
    plant_ids: Sequence[int], source: Mapping[int, SourceHydro]
) -> tuple[int, ...]:
    """The `mapcut` plant-code record: each storage axis's deck plant code.

    Raises:
        MappingError: the storage axes and the deck's plants differ.
    """
    if sorted(plant_ids) != sorted(source):
        missing = sorted(set(source) - set(plant_ids))
        unknown = sorted(set(plant_ids) - set(source))
        raise MappingError(
            f"the cuts carry storage for {len(plant_ids)} hydros but the deck "
            f"operates {len(source)} (deck hydro ids without storage: "
            f"{missing[:10]}; storage hydro ids not in the deck: {unknown[:10]})"
        )
    return tuple(source[hydro_id].code for hydro_id in plant_ids)


def downstream_positions(
    hydros: Sequence[HydroInfo], plant_ids: Sequence[int]
) -> tuple[int, ...]:
    """The `mapcut` downstream-plant record, one entry per plant of *plant_ids*.

    Each entry is the downstream plant's 1-based position in *plant_ids*, the
    order of the plant-code record (0 = no downstream plant), never its plant
    code: DECOMP writes positions into this record, and a code reads as a
    different plant wherever code and position differ.

    Raises:
        MappingError: a plant names a downstream id outside *plant_ids*.
    """
    by_id = {hydro.id: hydro for hydro in hydros}
    position_of = {hydro_id: position for position, hydro_id in enumerate(plant_ids, 1)}
    positions = []
    for hydro_id in plant_ids:
        hydro = by_id[hydro_id]
        if hydro.downstream_id is None:
            positions.append(0)
        elif hydro.downstream_id in position_of:
            positions.append(position_of[hydro.downstream_id])
        else:
            raise MappingError(
                f"hydro {hydro.id} ({hydro.name}) names downstream hydro "
                f"{hydro.downstream_id}, which the case does not hold"
            )
    return tuple(positions)


# ---------------------------------------------------------------------------
# Premise P16: Hydros that never enter the horizon
# ---------------------------------------------------------------------------


def never_active_hydro_ids(
    hydros: Sequence[HydroInfo], n_stages: int
) -> frozenset[int]:
    """The ids of the hydros whose entry stage is at or past the stage count."""
    return frozenset(
        hydro.id
        for hydro in hydros
        if hydro.entry_stage_id is not None and hydro.entry_stage_id >= n_stages
    )


def _hydro_label(hydro: HydroInfo, source: Mapping[int, SourceHydro]) -> str:
    return f"hydro {hydro.id} ({hydro.name}, plant {source[hydro.id].code})"


def check_never_active_hydros(
    hydros: Sequence[HydroInfo],
    source: Mapping[int, SourceHydro],
    dormant_codes: Collection[int],
    dropped: Collection[int],
) -> None:
    """Refuse a *dropped* set that is not the deck's `NW` plants, or a drain into it.

    *source* is keyed by novomodelo hydro id and *dormant_codes* are the deck
    codes of its `NW` plants.

    Raises:
        MappingError: a dropped hydro's deck code is not in *dormant_codes*, a
            hydro with such a code is not dropped, or a kept hydro drains into a
            dropped one.
    """
    by_id = {hydro.id: hydro for hydro in hydros}
    for hydro in sorted(hydros, key=lambda hydro: hydro.id):
        label = _hydro_label(hydro, source)
        is_dropped = hydro.id in dropped
        is_dormant = source[hydro.id].code in dormant_codes
        if is_dropped and not is_dormant:
            raise MappingError(
                f"{label} never enters the horizon but the deck does not mark "
                "it NW; export from the deck the case was converted from"
            )
        if is_dormant and not is_dropped:
            raise MappingError(
                f"{label} is an NW plant of the deck but the case brings it "
                "into the horizon; export from the deck the case was "
                "converted from"
            )
        downstream_id = hydro.downstream_id
        if not is_dropped and downstream_id is not None and downstream_id in dropped:
            target = _hydro_label(by_id[downstream_id], source)
            raise MappingError(
                f"{label} drains into {target}, which never enters the "
                "horizon, so the pair would route its outflow to a plant it "
                "does not hold"
            )


def refuse_priced_dropped_buckets(
    pools: Mapping[int, StageCutPool],
    trunk_pool_ids: Sequence[int],
    dropped: Collection[int],
) -> None:
    """Refuse a trunk pool whose written cuts price in-transit water to a dropped hydro.

    Raises:
        MappingError: a cut past the warm-start slots has a nonzero coefficient
            on a transit bucket of a dropped hydro.
    """
    for pool_id in trunk_pool_ids:
        pool = pools[pool_id]
        written = [
            piece for piece in pool.pieces if piece.slot_index >= pool.warm_start_count
        ]
        for position in index_slots(pool.slots).transit_bucket:
            hydro_id = pool.slots[position].entity_id
            if hydro_id in dropped and any(
                piece.coefficients[position] != 0.0 for piece in written
            ):
                raise MappingError(
                    f"pool {pool_id} prices a transit bucket of hydro "
                    f"{hydro_id}, which never enters the horizon, so its cuts "
                    "carry in-transit water to a plant the pair does not hold"
                )


# ---------------------------------------------------------------------------
# Premises P16 and P17: storage folded into the intercept
# ---------------------------------------------------------------------------


def folded_storage_term(
    piece: AffinePieceRecord,
    slots: Sequence[EntitySlotRecord],
    folded_storage_hm3: Mapping[int, float],
) -> float:
    """The cut's storage term at *folded_storage_hm3*, which joins its intercept.

    R$/hm³ × hm³ = R$, so the term is added before premise P2's division by 1000.
    """
    return sum(
        float(piece.coefficients[position])
        * folded_storage_hm3[slots[position].entity_id]
        for position in index_slots(slots).storage
        if slots[position].entity_id in folded_storage_hm3
    )


def written_min_storage_hm3(
    hydros: Sequence[HydroInfo],
    plant_ids: Collection[int],
    reservoir_min_storage_hm3: Mapping[int, Sequence[float]],
    stage: int,
    n_stages: int,
    *,
    stage_floors_hm3: Mapping[int, Mapping[int, float]],
) -> dict[int, float]:
    """Each written plant's minimum storage at the end of *stage*, in hm³.

    A cut pool prices the storage at the end of its stage, so a reservoir takes
    the minimum in force at that stage from *reservoir_min_storage_hm3*, its
    per-stage minima keyed by hydro id; any other plant takes its floor at
    *stage* in *stage_floors_hm3*, keyed by hydro id and stage id, the storage
    locked on that stage when `constraints/hydro_bounds.parquet` locks the
    plant at one value on each stage of the study, a value that may change
    between stages (`read_novomodelo_stage_storage_floors`), and otherwise
    keeps its `reservoir.min_storage_hm3`.

    Raises:
        MappingError: *stage* is not one of the case's *n_stages*, or the deck
            holds another number of stages.
    """
    if not 0 <= stage < n_stages:
        raise MappingError(
            f"a cut pool belongs to stage {stage}, which is not one of the "
            f"case's {counted(n_stages, 'stage')}"
        )
    for minima in reservoir_min_storage_hm3.values():
        if len(minima) != n_stages:
            raise MappingError(
                f"the deck holds {counted(len(minima), 'stage')} but the case "
                f"holds {counted(n_stages, 'stage')}; export from the deck the "
                "case was converted from"
            )
    return {
        hydro.id: (
            reservoir_min_storage_hm3[hydro.id][stage]
            if hydro.id in reservoir_min_storage_hm3
            else stage_floors_hm3.get(hydro.id, {}).get(stage, hydro.min_storage_hm3)
        )
        for hydro in hydros
        if hydro.id in plant_ids
    }


# ---------------------------------------------------------------------------
# Premise P11: committed GNL generation cost
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GnlCommittedCost:
    """One stage's committed GNL cost; `value` is in 10^3 R$, and `committed_mw`
    follows the GNL plants' order, `None` where no window covers the stage.
    """

    stage: StageInfo
    hours: float
    committed_mw: tuple[float | None, ...]
    value: float


def _covers_whole(window: CommitmentWindow, start: date, end: date) -> bool | None:
    """Whether *window* covers `[start, end)`: `True` whole, `False` in part, `None` not at all."""
    if window.end_date <= start or window.start_date >= end:
        return None
    return window.start_date <= start and window.end_date >= end


def _refuse_window_set(
    stages: Sequence[StageInfo],
    gnl_thermals: Sequence[ThermalInfo],
    by_thermal: Mapping[int, Sequence[CommitmentWindow]],
) -> None:
    """Refuse the window sets novomodelo's anticipated-commitment checks reject."""
    gnl_ids = {thermal.id for thermal in gnl_thermals}
    for thermal_id, thermal_windows in by_thermal.items():
        if thermal_id not in gnl_ids:
            window = thermal_windows[0]
            raise MappingError(
                f"a commitment window from {window.start_date} to {window.end_date} "
                f"names thermal {thermal_id}, which is not a GNL thermal of the "
                "case; the case's commitment windows (`thermals[].commitments` of "
                "boundary_conditions.json, or `past_anticipated_commitments` of "
                "the deprecated initial_conditions.json) hold windows only for "
                "GNL thermals"
            )
    for thermal in gnl_thermals:
        if thermal.id not in by_thermal:
            raise MappingError(
                f"GNL thermal {thermal.id} ({thermal.name}) has no commitment "
                "window in the case's commitment windows (`thermals[].commitments` "
                "of boundary_conditions.json, or `past_anticipated_commitments` of "
                "the deprecated initial_conditions.json); a solved case holds one "
                "for every GNL thermal"
            )
    horizon_end = parse_end_date(stages[-1])
    for thermal in gnl_thermals:
        for window in by_thermal[thermal.id]:
            if window.start_date < horizon_end < window.end_date:
                raise MappingError(
                    f"GNL thermal {thermal.id} ({thermal.name}) has a commitment "
                    f"window from {window.start_date} to {window.end_date} that "
                    f"runs past the study's end {horizon_end}"
                )


def gnl_committed_costs(
    stages: Sequence[StageInfo],
    gnl_plants: Sequence[GnlPlant],
    windows: Sequence[CommitmentWindow],
) -> tuple[GnlCommittedCost, ...]:
    """The cost of the GNL generation committed before the study, per stage.

    Raises:
        MappingError: a window names a thermal that is not a GNL thermal; a GNL
            thermal has no window; a window covers the last stage and runs past
            the study's end; two windows of one thermal cover the same stage
            whole; a window covers a stage only in part; or a stage that holds
            committed generation has block hours that differ from its calendar span.
    """
    if not stages:
        return ()
    gnl_thermals = [plant.thermal for plant in gnl_plants]
    by_thermal: dict[int, list[CommitmentWindow]] = {}
    for window in windows:
        by_thermal.setdefault(window.thermal_id, []).append(window)
    _refuse_window_set(stages, gnl_thermals, by_thermal)

    costs: list[GnlCommittedCost] = []
    for stage in stages:
        start = parse_start_date(stage)
        end = parse_end_date(stage)
        hours = math.fsum(block.hours for block in stage.blocks)
        committed_mw: list[float | None] = []
        for thermal in gnl_thermals:
            whole: list[float] = []
            for window in by_thermal[thermal.id]:
                covers = _covers_whole(window, start, end)
                if covers is False:
                    raise MappingError(
                        f"GNL thermal {thermal.id} ({thermal.name}) has a commitment "
                        f"window from {window.start_date} to {window.end_date} that "
                        f"covers stage {stage.id} ({start} to {end}) only in part; a "
                        "commitment window must cover each stage it touches whole"
                    )
                if covers:
                    whole.append(window.value_mw)
            if len(whole) > 1:
                raise MappingError(
                    f"GNL thermal {thermal.id} ({thermal.name}) has {len(whole)} "
                    f"commitment windows covering stage {stage.id} ({start} to "
                    f"{end}); a stage is committed by one window at most"
                )
            committed_mw.append(whole[0] if whole else None)

        if any(mw is not None for mw in committed_mw):
            span = hours_between(start, end)
            if floats_differ(hours, span):
                raise MappingError(
                    f"stage {stage.id} ({start} to {end}) holds committed GNL "
                    f"generation, but its load blocks sum to {hours:g} h against "
                    f"{span:g} h between its dates; the committed cost is priced on "
                    "the stage's hours, so both must agree"
                )

        value = to_decomp_cost(
            math.fsum(
                mw * hours * thermal.cost_per_mwh
                for mw, thermal in zip(committed_mw, gnl_thermals, strict=True)
                if mw is not None
            )
        )
        costs.append(
            GnlCommittedCost(
                stage=stage,
                hours=hours,
                committed_mw=tuple(committed_mw),
                value=value,
            )
        )
    return tuple(costs)


# ---------------------------------------------------------------------------
# Premise P25: signalled GNL generation cost
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GnlSignal:
    """What the study decides for one GNL plant past its horizon.

    `mw` is the generation the first stage decides for the delivery P14
    prices, the value of infofcf.dat's GTERF; `decided_starts` are the start
    days of every delivery the study's stages decide.
    """

    plant: GnlPlant
    mw: float
    decided_starts: frozenset[date]


@dataclass(frozen=True)
class GnlSignalledCost:
    """One stage's signalled GNL cost; `value` is in 10^3 R$, discounted.

    `month_start` is the first day of the month whose generation the stage
    signals, `None` for a stage that signals none. `shares` follows the signals'
    order: the part of that month's deliveries priced.
    """

    stage: StageInfo
    month_start: date | None
    hours: float
    shares: tuple[Fraction, ...]
    discount: float
    value: float


def _in_month(day: date, month_start: date) -> bool:
    return (day.year, day.month) == (month_start.year, month_start.month)


def _decided_share(
    signal: GnlSignal, windows: Sequence[CommitmentWindow], month_start: date
) -> Fraction:
    """The month's deliveries the study decides, over those it decides plus
    those the commitment windows already hold, `0` when the month has none."""
    decided = sum(1 for day in signal.decided_starts if _in_month(day, month_start))
    committed = sum(
        1
        for window in windows
        if window.thermal_id == signal.plant.thermal.id
        and _in_month(window.start_date, month_start)
    )
    total = decided + committed
    return Fraction(decided, total) if total else Fraction(0)


def _signalled_cost(
    stage: StageInfo,
    month_start: date,
    block_hours: Sequence[float],
    shares: tuple[Fraction, ...],
    discount: float,
    signals: Sequence[GnlSignal],
) -> GnlSignalledCost:
    hours = math.fsum(block_hours)
    cost = math.fsum(
        signal.mw * hours * signal.plant.thermal.cost_per_mwh * float(share)
        for signal, share in zip(signals, shares, strict=True)
    )
    return GnlSignalledCost(
        stage=stage,
        month_start=month_start,
        hours=hours,
        shares=shares,
        discount=discount,
        value=to_decomp_cost(cost) * discount,
    )


def gnl_signalled_costs(
    stages: Sequence[StageInfo],
    signals: Sequence[GnlSignal] | None,
    windows: Sequence[CommitmentWindow],
    month_patamar_hours: Sequence[float],
    next_month_patamar_hours: Sequence[float],
    annual_rate: float,
) -> tuple[GnlSignalledCost, ...]:
    """The cost of the GNL generation each stage signals past the study.

    The first stage signals the month after the study (P12), for the share of
    that month's deliveries the study decides, discounted from the study's
    start to that month's first day. The last stage, when it is not the first,
    signals the next month whole, at its own stage discount factor. Both price
    each plant's *signals* MW over the month's load-block hours at the
    thermal's cost_per_mwh; the other stages signal nothing. *signals* is `None`
    when the simulation gives no decision, and empty when the case has no GNL
    plant: every stage then gets 0.0. *month_patamar_hours* and
    *next_month_patamar_hours* are the load-block hours of those two months.
    """
    factors = discount_factors(stages, annual_rate)
    if not signals:
        return tuple(
            GnlSignalledCost(stage, None, 0.0, (), factor, 0.0)
            for stage, factor in zip(stages, factors, strict=True)
        )
    month_start = month_after_study(stages)
    elapsed_days = (month_start - parse_start_date(stages[0])).days
    costs = [
        _signalled_cost(
            stages[0],
            month_start,
            month_patamar_hours,
            tuple(_decided_share(signal, windows, month_start) for signal in signals),
            _discount_factor(elapsed_days, annual_rate),
            signals,
        )
    ]
    costs.extend(
        GnlSignalledCost(stage, None, 0.0, (), factor, 0.0)
        for stage, factor in zip(stages[1:-1], factors[1:-1], strict=True)
    )
    if len(stages) > 1:
        costs.append(
            _signalled_cost(
                stages[-1],
                first_of_next_month(month_start),
                next_month_patamar_hours,
                tuple(Fraction(1) for _ in signals),
                factors[-1],
                signals,
            )
        )
    return tuple(costs)
