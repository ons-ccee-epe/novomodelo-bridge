"""The deck's entities paired with a converted case's: hydros, thermals and buses
by code, lines by the buses at their ends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from novomodelo_bridge.comparators.alignment_findings import (
    TWIN_WARNING_REASON,
    NotConverted,
)
from novomodelo_bridge.comparators.code_alignment import (
    Alignment,
    CodedEntity,
    LineAlignment,
    LineEnds,
    align_by_code,
    align_lines,
)
from novomodelo_bridge.core.case_identity import EntityNames
from novomodelo_bridge.core.errors import NovomodeloPartitionMissingError
from novomodelo_bridge.core.pandas_utils import require_frame
from novomodelo_bridge.newave.converters.network import line_ids
from novomodelo_bridge.newave.id_map import deficit_block_codes
from novomodelo_bridge.newave.plants import unit_only_ne_codes
from novomodelo_bridge.novomodelo.readers import (
    read_novomodelo_case_names,
    read_novomodelo_hydro_bus_labels,
    read_novomodelo_lines,
    read_novomodelo_output_ids,
    read_novomodelo_thermals,
)

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path

    from novomodelo_bridge.newave.case import NewaveCase

_FICTITIOUS_REASON = (
    "fictitious plant: it generates nothing and shares a real plant's posto"
)
_UNITS_ONLY_REASON = "future plant whose exph.dat adds units but no filling schedule"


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


def deck_entity_names(case: NewaveCase) -> EntityNames:
    """The hydros, thermals and subsystems of the case's own id map, each under
    its code and the name ``convert newave`` writes for it.

    The ids are the codes of that map. A subsystem ``sistema.dat`` gives no
    name is left out.
    """
    id_map = case.id_map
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


def plants_left_out(case: NewaveCase) -> tuple[NotConverted, ...]:
    """The plants of the deck that the case leaves out although they run in the
    source model or share a posto with one that does: the fictitious plants, the
    real plants they displace and the future plants that only get units. ``NC``
    plants and ``NE`` plants without an exph.dat row are idle in both."""
    reasons = dict.fromkeys(
        unit_only_ne_codes(case.hydro_plants, case.exph_expansions),
        _UNITS_ONLY_REASON,
    )
    reasons |= dict.fromkeys(case.fictitious_codes, _FICTITIOUS_REASON)
    displaced = case.displaced_fictitious
    reasons |= dict.fromkeys((*displaced, *displaced.values()), TWIN_WARNING_REASON)
    hydro_names, _, _ = read_reference_names(case)
    return tuple(
        NotConverted("hydro", code, hydro_names.get(code, ""), reason)
        for code, reason in sorted(reasons.items())
    )


@dataclass(frozen=True)
class NewaveAlignment:
    """The deck's entities (reference) and the case's (compared), paired by code."""

    hydros: Alignment
    thermals: Alignment
    buses: Alignment
    lines: LineAlignment


def line_entity_ids(lines: LineAlignment) -> dict[LineEnds, int]:
    """The id the report gives each line: the case's for a pair or a line only
    the case has, and one past the case's ids for a line only the deck has.

    The deck numbers its lines on its own, so its ids can repeat the case's.
    """
    case_lines = [*(pair.compared for pair in lines.pairs), *lines.only_in_compared]
    first_free = max((line.code for line in case_lines), default=-1) + 1
    return {
        **{pair.reference: pair.compared.code for pair in lines.pairs},
        **{line: line.code for line in lines.only_in_compared},
        **{line: first_free + k for k, line in enumerate(lines.only_in_reference)},
    }


def plant_submarkets(case: NewaveCase) -> dict[int, int]:
    """``{plant code: submarket code}`` through each plant's ``confhd`` REE."""
    rees = require_frame(case.ree.rees, "REE table in ree.dat")
    ree_submarket = {
        int(code): int(submarket)
        for code, submarket in zip(rees["codigo"], rees["submercado"], strict=True)
    }
    plants = case.hydro_plants
    return {
        int(code): ree_submarket[int(ree)]
        for code, ree in zip(plants["codigo_usina"], plants["ree"], strict=True)
        if int(ree) in ree_submarket
    }


def align_case_entities(
    case: NewaveCase, novomodelo_output_dir: Path
) -> NewaveAlignment:
    """Pair the hydros, thermals and buses the conversion takes from the deck with
    those of the compared case, by code, each with the bus its own side gives it,
    and the lines by the buses at their ends."""
    deck_hydros, deck_thermals, deck_buses = _deck_entities(case)
    hydros, thermals, buses = _case_entities(novomodelo_output_dir)
    aligned_buses = align_by_code("bus", deck_buses, buses)
    return NewaveAlignment(
        hydros=align_by_code("hydro", deck_hydros, hydros),
        thermals=align_by_code("thermal", deck_thermals, thermals),
        buses=aligned_buses,
        lines=align_lines(
            _deck_lines(case), _case_lines(novomodelo_output_dir), aligned_buses
        ),
    )


def _deck_lines(case: NewaveCase) -> list[LineEnds]:
    return [
        LineEnds(line_id, f"{source}_{target}", source, target)
        for (source, target), line_id in line_ids(case).items()
    ]


def _case_lines(novomodelo_output_dir: Path) -> list[LineEnds]:
    return [
        LineEnds(line["id"], line["name"], line["source_bus_id"], line["target_bus_id"])
        for line in read_novomodelo_lines(novomodelo_output_dir)
    ]


def _deck_entities(
    case: NewaveCase,
) -> tuple[list[CodedEntity], list[CodedEntity], list[CodedEntity]]:
    id_map = case.id_map
    hydro_names, thermal_names, subsystem_names = read_reference_names(case)
    hydro_buses = plant_submarkets(case)
    thermal_buses = {
        int(row["codigo_usina"]): int(row["submercado"])
        for _, row in case.thermal_plants.iterrows()
    }
    return (
        [
            CodedEntity(code, hydro_names.get(code, ""), hydro_buses.get(code))
            for code in id_map.all_hydro_codes
        ],
        [
            CodedEntity(code, thermal_names.get(code, ""), thermal_buses.get(code))
            for code in id_map.all_thermal_codes
        ],
        [
            CodedEntity(code, subsystem_names.get(code, ""))
            for code in id_map.all_bus_ids
        ],
    )


def _case_entities(
    novomodelo_output_dir: Path,
) -> tuple[list[CodedEntity], list[CodedEntity], list[CodedEntity]]:
    """The case's ``system/`` entities; without them, the ids the run wrote
    results for, unnamed."""
    names = read_novomodelo_case_names(novomodelo_output_dir)
    thermal_buses: dict[int, int] = {}
    if names is None:
        names = EntityNames(
            *(
                dict.fromkeys(
                    read_novomodelo_output_ids(novomodelo_output_dir, entity, column),
                    "",
                )
                for entity, column in (
                    ("hydros", "hydro_id"),
                    ("thermals", "thermal_id"),
                    ("buses", "bus_id"),
                )
            )
        )
    else:
        thermal_buses = {
            thermal["id"]: thermal["bus_id"]
            for thermal in read_novomodelo_thermals(novomodelo_output_dir)
            if "bus_id" in thermal
        }
    hydro_buses = _case_hydro_buses(novomodelo_output_dir, names.hydros)
    return (
        [CodedEntity(i, name, hydro_buses.get(i)) for i, name in names.hydros.items()],
        [
            CodedEntity(i, name, thermal_buses.get(i))
            for i, name in names.thermals.items()
        ],
        [CodedEntity(i, name) for i, name in names.buses.items()],
    )


def _case_hydro_buses(
    novomodelo_output_dir: Path, hydro_ids: Collection[int]
) -> dict[int, int]:
    """The bus of each hydro the run dispatched on one bus only."""
    if not hydro_ids:
        return {}
    try:
        labels = read_novomodelo_hydro_bus_labels(novomodelo_output_dir)
    except NovomodeloPartitionMissingError:
        # ``compare_results`` reads the same partition and refuses the run when
        # it is missing; the alignment leaves the buses unknown.
        return {}
    return {
        hydro_id: next(iter(buses))
        for hydro_id, buses in labels.items()
        if len(buses) == 1
    }
