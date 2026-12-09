"""Entity alignment between the source model codes and Novomodelo IDs.

Builds aligned entity pairs for hydros, thermals, and exchange lines from a
NewaveIdMap that answers the compared case's ids (paired by name through
:func:`deck_entity_names`), plus the parsed ``NewaveCase`` for human-readable
names.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from novomodelo_bridge.core.case_identity import EntityNames
from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
)
from novomodelo_bridge.newave.id_map import deficit_block_codes

if TYPE_CHECKING:
    from novomodelo_bridge.newave.case import NewaveCase
    from novomodelo_bridge.newave.id_map import NewaveIdMap

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class HydroEntity:
    """Aligned hydro plant pair."""

    newave_code: int
    novomodelo_id: int
    name: str


@dataclass(frozen=True)
class ThermalEntity:
    """Aligned thermal plant pair."""

    newave_code: int
    novomodelo_id: int
    name: str


@dataclass(frozen=True)
class LineEntity:
    """Aligned exchange line pair.

    The source model models exchange as bidirectional flow between subsystem pairs.
    Novomodelo models each normalized pair as a single line where positive flow goes from
    source_bus to target_bus.

    ``newave_de`` / ``newave_para`` are the source model subsystem codes of the Novomodelo
    line's ``source_bus_id`` / ``target_bus_id``, so the Novomodelo orientation ``(source,
    target)`` always corresponds to the source model ``(de, para)`` by construction.
    The source model result files (NWLISTOP) may list a pair in either ``(de, para)`` or
    ``(para, de)`` order; that file-ordering is handled where the rows are read
    (sign-flipped on the reverse-ordered match), not here.
    """

    novomodelo_line_id: int
    name: str
    source_bus_id: int
    target_bus_id: int
    newave_de: int
    newave_para: int


@dataclass
class EntityAlignment:
    """Complete entity alignment between the source model and Novomodelo."""

    hydros: list[HydroEntity] = field(default_factory=list)
    thermals: list[ThermalEntity] = field(default_factory=list)
    lines: list[LineEntity] = field(default_factory=list)


def read_reference_names(
    case: NewaveCase,
) -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
    """Read entity names from the source model input files via inewave.

    Returns (hydro_names, thermal_names, subsystem_names) dicts mapping the source model
    codes to human-readable names.
    """
    hydro_names: dict[int, str] = {}
    thermal_names: dict[int, str] = {}
    subsystem_names: dict[int, str] = {}

    for _, row in case.hydro_plants.iterrows():
        hydro_names[int(row["codigo_usina"])] = str(row["nome_usina"]).strip()

    for _, row in case.thermal_plants.iterrows():
        thermal_names[int(row["codigo_usina"])] = str(row["nome_usina"]).strip()

    # Subsystem names from sistema.dat (deduplicate from custo_deficit rows)
    deficit_df = case.sistema.custo_deficit
    if deficit_df is not None:
        for code, name in zip(
            deficit_block_codes(deficit_df), deficit_df["nome_submercado"], strict=True
        ):
            if code not in subsystem_names:
                subsystem_names[code] = str(name).strip()

    return hydro_names, thermal_names, subsystem_names


def deck_entity_names(case: NewaveCase, id_map: NewaveIdMap) -> EntityNames:
    """The hydros, thermals and subsystems *id_map* registers, each under its
    code and the name ``convert newave`` writes for it.

    *id_map* is the deck's own map, whose ids are the codes. A subsystem
    ``sistema.dat`` gives no name is left out.
    """
    hydro_names, thermal_names, subsystem_names = read_reference_names(case)
    return EntityNames(
        hydros={code: hydro_names[code] for code in id_map.all_hydro_codes},
        thermals={code: thermal_names[code] for code in id_map.all_thermal_codes},
        buses={
            code: subsystem_names[code]
            for code in id_map.all_bus_ids
            if code in subsystem_names
        },
    )


def build_entity_alignment(
    id_map: NewaveIdMap,
    case: NewaveCase,
    lines_json: list[dict],
) -> EntityAlignment:
    """Build entity alignment from the ID map and the parsed the source model case.

    Parameters
    ----------
    id_map:
        The NewaveIdMap of the deck, paired with the compared case.
    case:
        Parsed the source model case.
    lines_json:
        The ``lines`` list from the converted Novomodelo ``lines.json``.
    """
    hydro_names, thermal_names, subsystem_names = read_reference_names(case)

    alignment = EntityAlignment()

    for nw_code in id_map.all_hydro_codes:
        try:
            novomodelo_id = id_map.hydro_id(nw_code)
        except KeyError:
            continue

        name = hydro_names.get(nw_code, f"code_{nw_code}")
        alignment.hydros.append(
            HydroEntity(
                newave_code=nw_code,
                novomodelo_id=novomodelo_id,
                name=name,
            )
        )

    for nw_code in id_map.all_thermal_codes:
        try:
            novomodelo_id = id_map.thermal_id(nw_code)
        except KeyError:
            continue

        name = thermal_names.get(nw_code, f"code_{nw_code}")
        alignment.thermals.append(
            ThermalEntity(
                newave_code=nw_code,
                novomodelo_id=novomodelo_id,
                name=name,
            )
        )

    bus_id_to_nw: dict[int, int] = {}
    for nw_code in id_map.all_bus_ids:
        bus_id_to_nw[id_map.bus_id(nw_code)] = nw_code

    unmapped: list[list[object]] = []
    for line in lines_json:
        line_id = int(line["id"])
        src_bus = int(line["source_bus_id"])
        tgt_bus = int(line["target_bus_id"])
        line_name = line["name"]

        nw_de = bus_id_to_nw.get(src_bus)
        nw_para = bus_id_to_nw.get(tgt_bus)
        if nw_de is None or nw_para is None:
            unmapped.append([line_id, line_name, src_bus, tgt_bus])
            continue

        alignment.lines.append(
            LineEntity(
                novomodelo_line_id=line_id,
                name=line_name,
                source_bus_id=src_bus,
                target_bus_id=tgt_bus,
                newave_de=nw_de,
                newave_para=nw_para,
            )
        )

    if unmapped:
        emit(
            Diagnostic(
                code="line-bus-unmapped",
                severity=Severity.WARNING,
                category="Compare data",
                title=f"Lines to buses with no NEWAVE submarket ({len(unmapped)})",
                summary=(
                    "Each listed line of the case ends at a bus that matches "
                    "no NEWAVE submarket, so the comparison leaves the line "
                    "out."
                ),
                table=DiagnosticTable(
                    columns=["Line ID", "Name", "Source bus ID", "Target bus ID"],
                    rows=unmapped,
                    justify=["right", "left", "right", "right"],
                ),
            ),
            logger=_LOG,
        )

    _LOG.debug(
        "Alignment: %d hydros, %d thermals, %d lines",
        len(alignment.hydros),
        len(alignment.thermals),
        len(alignment.lines),
    )

    return alignment
