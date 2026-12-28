"""Load conversion for DECOMP-like decks (``DP`` → loads).

The ``DP`` records carry the deterministic per-block demand per
(subsystem, stage). A load takes, per stage, the energy-weighted mean
``Σ_b MW_b·h_b / H`` and, for a non-zero mean, the block factors
``MW_b / mean``.

The emission invariant ``Σ_b factor_b·h_b = H`` (per bus, stage) holds by
construction and is asserted anyway: a violation means the block data and
the calendar disagree.

Every bus of the id map has an own load, zero where ``DP`` gives no demand (the
fictitious subsystem, the transhipment bus), as on the NEWAVE track for a
submarket without a market. The zero loads must stay: the system demand terms of
the electrical constraints read ``load_value`` of every bus of the submarket
table (:func:`~novomodelo_bridge.core.electrical_translate.own_load_sum`).

A bus's own load is its ``DP`` demand alone. Itaipu's ``RI`` register ANDE load
is a load of its own on Itaipu's SE bus (:func:`additional_load_entry`), never
summed into that demand, so *dp_loads* is the ``DP``-only mapping of
:func:`dp_block_loads`. The transhipment (``IV``) bus is absent from ``DP`` by
construction and hosts only the 60 Hz Itaipu group's generation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import pandas as pd
import pyarrow as pa

from novomodelo_bridge.core.loads import LoadEntry, additional_load_id
from novomodelo_bridge.core.pandas_utils import as_frame
from novomodelo_bridge.decomp.temporal import hours_weighted

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.id_map import DecompIdMap
    from novomodelo_bridge.decomp.temporal import OperativeStage

_INVARIANT_RTOL = 1e-9


class _DemandRegisters(Protocol):
    def dp(self, *, df: bool) -> object: ...


def dp_block_loads(
    dadger: _DemandRegisters,
    id_map: DecompIdMap,
    calendar: Sequence[OperativeStage],
) -> dict[tuple[int, int], tuple[float, ...]]:
    """Read ``DP`` into ``{(bus_id, stage_index): (MW per block)}``, no ANDE.

    A load no record gives (a blank field, as the fictitious subsystem leaves
    them, or a column absent from ``DP``) reads as 0.0. Block counts must match
    the calendar's per-stage block structure.
    """
    dp = as_frame(dadger.dp(df=True))
    if dp is None or dp.empty:
        raise ValueError("the deck has no DP records; cannot convert load")

    loads: dict[tuple[int, int], tuple[float, ...]] = {}
    for _, row in dp.iterrows():
        stage_index = int(row["estagio"]) - 1
        if not 0 <= stage_index < len(calendar):
            raise ValueError(
                f"DP stage {int(row['estagio'])} outside the calendar "
                f"(1..{len(calendar)})"
            )
        n_blocks = int(row["numero_patamares"])
        stage_blocks = len(calendar[stage_index].block_hours)
        if n_blocks != stage_blocks:
            raise ValueError(
                f"DP stage {int(row['estagio'])}: {n_blocks} blocks vs "
                f"{stage_blocks} in the calendar"
            )
        bus = id_map.bus_id(int(row["codigo_submercado"]))
        loads[(bus, stage_index)] = tuple(
            0.0 if pd.isna(load := row.get(f"carga_{k}")) else float(load)
            for k in range(1, n_blocks + 1)
        )
    return loads


def _stage_profile(
    block_loads: Sequence[float], stage: OperativeStage, *, bus: int
) -> tuple[float, list[float]]:
    """The hours-weighted mean of *block_loads* over *stage* and its block factors.

    The factors are ``MW_b / mean`` and empty for a zero mean, where they are
    undefined.

    Raises:
        ValueError: *block_loads* does not hold one value per block of *stage*,
            or the factors violate ``Σ f·h = H``.
    """
    if len(block_loads) != len(stage.block_hours):
        raise ValueError(
            f"bus {bus} stage {stage.index}: {len(block_loads)} block loads vs "
            f"{len(stage.block_hours)} blocks in the calendar"
        )
    mean = hours_weighted(block_loads, stage)
    if mean == 0.0:
        return mean, []
    factors = [mw / mean for mw in block_loads]
    weighted = sum(
        f * hours for f, hours in zip(factors, stage.block_hours, strict=True)
    )
    if abs(weighted - stage.total_hours) > _INVARIANT_RTOL * stage.total_hours:
        raise ValueError(
            f"bus {bus} stage {stage.index}: block factors violate "
            f"the hours invariant (Σ f·h = {weighted}, expected "
            f"{stage.total_hours})"
        )
    return mean, factors


def convert_load_stats(
    case: DecompCase,
    id_map: DecompIdMap,
    dp_loads: Mapping[tuple[int, int], tuple[float, ...]],
) -> pa.Table:
    """Build the per-bus load table: one row per (bus, stage), ``std = 0``.

    Every bus in the id map gets a row for every stage; a bus absent from
    ``DP`` entirely (the transhipment bus, in practice) carries zero load.
    """
    bus_ids: list[int] = []
    stage_ids: list[int] = []
    means: list[float] = []
    for bus in range(id_map.n_buses):
        for stage in case.calendar:
            block_loads = dp_loads.get((bus, stage.index))
            mean = (
                0.0
                if block_loads is None
                else _stage_profile(block_loads, stage, bus=bus)[0]
            )
            bus_ids.append(bus)
            stage_ids.append(stage.index)
            means.append(mean)

    return pa.table(
        {
            "bus_id": pa.array(bus_ids, type=pa.int32()),
            "stage_id": pa.array(stage_ids, type=pa.int32()),
            "mean_mw": pa.array(means, type=pa.float64()),
            "std_mw": pa.array([0.0] * len(means), type=pa.float64()),
        }
    )


def convert_load_factors(
    case: DecompCase,
    dp_loads: Mapping[tuple[int, int], tuple[float, ...]],
) -> dict:
    """Build the intermediate ``{"load_factors": entries}`` dict from the ``DP`` block loads.

    The per-bus block factors feed the load emission and the preflight
    load-factor check; no case file carries the dict. Entries exist only for
    (bus, stage) pairs with load; factors of a zero mean are undefined and
    deliberately absent.
    """
    entries: list[dict] = []
    for (bus, stage_index), block_loads in sorted(dp_loads.items()):
        _, factors = _stage_profile(block_loads, case.calendar[stage_index], bus=bus)
        if not factors:
            continue
        entries.append(
            {
                "bus_id": bus,
                "stage_id": stage_index,
                "block_factors": [
                    {"block_id": b, "factor": factor}
                    for b, factor in enumerate(factors)
                ],
            }
        )

    return {"load_factors": entries}


def additional_load_entry(
    case: DecompCase,
    *,
    name: str,
    bus_id: int,
    block_loads: Mapping[int, Sequence[float]],
) -> LoadEntry:
    """The load *name* on bus *bus_id*, from *block_loads* (stage → MW per block).

    ``values`` holds the hours-weighted mean of every calendar stage, 0.0 where
    *block_loads* has no record; ``block_factors`` only the stages of a non-zero
    mean.

    Raises:
        ValueError: a stage's block count differs from the calendar's, naming
            *bus_id* and the stage, or its factors violate ``Σ f·h = H``.
    """
    values: dict[int, float] = {}
    block_factors: dict[int, list[float]] = {}
    for stage in case.calendar:
        loads = block_loads.get(stage.index)
        if loads is None:
            values[stage.index] = 0.0
            continue
        values[stage.index], factors = _stage_profile(loads, stage, bus=bus_id)
        if factors:
            block_factors[stage.index] = factors
    return LoadEntry(
        id=additional_load_id(name, bus_id),
        name=name,
        bus_id=bus_id,
        values=values,
        block_factors=block_factors,
    )
