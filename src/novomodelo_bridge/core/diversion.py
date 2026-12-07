"""Diversion-channel flow limits and canal-plant outflow floors, shared by both tracks.

The source models write :data:`UNLIMITED_FLOW_M3S` m³/s as a diversion
channel's flow limit when the channel has none. A novomodelo channel without a
limit carries ``max_flow_m3s: null``, so that value, and any larger one, is
converted to ``None`` rather than emitted as a finite bound.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final

from novomodelo_bridge.core.diagnostics import Diagnostic, DiagnosticTable, Severity

UNLIMITED_FLOW_M3S: Final = 9_999_999.0
"""The source models' "no limit" value for a diversion channel's flow."""


def channel_flow_limit(flow_m3s: float | None) -> float | None:
    """The novomodelo ``max_flow_m3s`` for a channel whose source limit is ``flow_m3s``.

    ``None`` (no limit) when the source gives none or gives at least
    :data:`UNLIMITED_FLOW_M3S`.
    """
    if flow_m3s is None or flow_m3s >= UNLIMITED_FLOW_M3S:
        return None
    return float(flow_m3s)


def is_unlimited_flow(flow_m3s: float | None) -> bool:
    """Whether a source limit of ``flow_m3s`` is the "no limit" value."""
    return flow_m3s is not None and flow_m3s >= UNLIMITED_FLOW_M3S


def unlimited_channels_diagnostic(
    channels: Iterable[tuple[int, str, int, str, float]],
    *,
    source: str,
) -> Diagnostic:
    """INFO listing the ``(code, name, target code, target name, given flow)``
    channels whose ``source`` limit means no limit."""
    rows = [
        [code, name, target, target_name, f"{flow:.0f}"]
        for code, name, target, target_name, flow in channels
    ]
    return Diagnostic(
        code="diversion-channel-unlimited",
        severity=Severity.INFO,
        category="Diversion channels",
        title=f"Diversion channels without a flow limit ({len(rows)})",
        summary=(
            "The listed diversion channels give a flow limit of "
            f"{UNLIMITED_FLOW_M3S:.0f} m³/s or more in {source}, the source "
            "model's value for no limit, so they are converted without one."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Target code", "Target name", "Given (m³/s)"],
            rows=rows,
            justify=["right", "left", "right", "left", "right"],
        ),
    )


@dataclass(frozen=True)
class OutflowFloor:
    """One minimum outflow, in m³/s, that a deck record sets on a plant.

    ``record`` is the deck name the user knows: NEWAVE ``hidr.dat``, ``VAZMIN``,
    ``VAZMINT``; DECOMP ``UH``, ``RQ``, ``RHQ <n>``.
    """

    code: int
    floor_m3s: float
    record: str


def _natural_key(text: str) -> list[str | int]:
    parts = re.split(r"(\d+)", text.casefold())
    return [int(part) if index % 2 else part for index, part in enumerate(parts)]


def canal_plant_outflow_floor_diagnostic(
    channels: Mapping[int, int],
    floors: Iterable[OutflowFloor],
    names: Mapping[int, str],
) -> Diagnostic | None:
    """WARNING listing the canal plants whose deck gives a positive outflow floor.

    ``channels`` maps a canal plant's code to its target's code; ``names`` holds
    the name of every plant in ``channels``, keys and targets. A row is one
    (plant, record) with that record's largest floor. ``None`` when no floor
    of a canal plant is positive.
    """
    largest: dict[tuple[int, str], float] = {}
    for floor in floors:
        if floor.code in channels and floor.floor_m3s > 0:
            key = (floor.code, floor.record)
            largest[key] = max(largest.get(key, 0.0), floor.floor_m3s)
    if not largest:
        return None
    rows = [
        [code, names[code], channels[code], names[channels[code]], floor, record]
        for (code, record), floor in sorted(
            largest.items(), key=lambda item: (item[0][0], _natural_key(item[0][1]))
        )
    ]
    plants = len({code for code, _ in largest})
    return Diagnostic(
        code="hydro-canal-plant-outflow-floor",
        severity=Severity.WARNING,
        category="Diversion channels",
        title=f"Canal plants with a minimum outflow ({plants})",
        summary=(
            "Each listed plant diverts water through a channel and has a minimum "
            "outflow. The floor binds the plant's river outflow, its turbined "
            "plus spilled flow, and not the flow it sends down the channel, so "
            "the converted case releases at least the floor to the river "
            "whatever the plant diverts."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "Target code",
                "Target name",
                "Floor (m³/s)",
                "Record",
            ],
            rows=rows,
            justify=["right", "left", "right", "left", "right", "left"],
        ),
    )
