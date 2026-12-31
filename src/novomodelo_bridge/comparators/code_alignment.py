"""Pairing of the entities two sides hold, by code.

A code both sides hold is a pair and a code one side holds is one-sided. A name
labels an entity and never makes or breaks a pair. A transmission line pairs by
the buses at its two ends. The compared side is read from the converted case
beside the run.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from novomodelo_bridge.core.case_identity import EntityNames, name_key
from novomodelo_bridge.core.errors import NovomodeloPartitionMissingError
from novomodelo_bridge.novomodelo.readers import (
    read_novomodelo_case_names,
    read_novomodelo_hydro_bus_labels,
    read_novomodelo_lines,
    read_novomodelo_output_ids,
    read_novomodelo_thermals,
)

Side = Literal["reference", "compared"]
REFERENCE: Side = "reference"
COMPARED: Side = "compared"


def _label(code: int, *names: str) -> str:
    return next((name.strip() for name in names if name.strip()), str(code))


@dataclass(frozen=True)
class CodedEntity:
    """One entity as one side holds it; ``bus`` is a bus code of that side."""

    code: int
    name: str
    bus: int | None = None


@dataclass(frozen=True)
class CodePair:
    """The two sides' entities of one code."""

    code: int
    reference: CodedEntity
    compared: CodedEntity

    @property
    def label(self) -> str:
        return _label(self.code, self.reference.name, self.compared.name)


@dataclass(frozen=True)
class OneSided:
    """An entity whose code only one side holds."""

    entity: CodedEntity
    side: Side

    @property
    def label(self) -> str:
        return _label(self.entity.code, self.entity.name)


@dataclass(frozen=True)
class Renamed:
    """A pair that the two sides name differently."""

    code: int
    reference_name: str
    compared_name: str


@dataclass(frozen=True)
class Alignment:
    """The alignment of one entity type, each tuple ordered by code."""

    entity_type: str
    pairs: tuple[CodePair, ...]
    only_in_reference: tuple[CodedEntity, ...]
    only_in_compared: tuple[CodedEntity, ...]

    @property
    def one_sided(self) -> tuple[OneSided, ...]:
        return (
            *(OneSided(entity, REFERENCE) for entity in self.only_in_reference),
            *(OneSided(entity, COMPARED) for entity in self.only_in_compared),
        )

    @property
    def renamed(self) -> tuple[Renamed, ...]:
        """The pairs with two non-empty names of different :func:`name_key`."""
        return tuple(
            Renamed(pair.code, pair.reference.name, pair.compared.name)
            for pair in self.pairs
            if name_key(pair.reference.name)
            and name_key(pair.compared.name)
            and name_key(pair.reference.name) != name_key(pair.compared.name)
        )


@dataclass(frozen=True)
class LineEnds:
    """A line as one side holds it, between two bus codes of that side."""

    code: int
    name: str
    source_bus: int
    target_bus: int


@dataclass(frozen=True)
class LinePair:
    """One line on both sides.

    ``reversed``: the two sides define it in opposite directions, so a positive
    flow of one is a negative flow of the other.
    """

    reference: LineEnds
    compared: LineEnds
    reversed: bool

    @property
    def label(self) -> str:
        return _label(self.reference.code, self.reference.name, self.compared.name)


@dataclass(frozen=True)
class LineAlignment:
    """The alignment of the lines, each tuple ordered by the lower bus code, the
    higher bus code and the line code."""

    pairs: tuple[LinePair, ...]
    only_in_reference: tuple[LineEnds, ...]
    only_in_compared: tuple[LineEnds, ...]

    @property
    def one_sided(self) -> tuple[tuple[LineEnds, Side], ...]:
        return (
            *((line, REFERENCE) for line in self.only_in_reference),
            *((line, COMPARED) for line in self.only_in_compared),
        )


def _index[T: (CodedEntity, LineEnds)](
    kind: str, side: Side, items: Iterable[T]
) -> dict[int, T]:
    index: dict[int, T] = {}
    for item in items:
        if item.code in index:
            raise ValueError(
                f"{kind} code {item.code} appears twice on the {side} side"
            )
        index[item.code] = item
    return index


def align_by_code(
    entity_type: str,
    reference: Iterable[CodedEntity],
    compared: Iterable[CodedEntity],
) -> Alignment:
    """Pair two sides' entities of one type by code.

    Raises:
        ValueError: a side repeats a code.
    """
    ref = _index(entity_type, REFERENCE, reference)
    com = _index(entity_type, COMPARED, compared)
    return Alignment(
        entity_type,
        tuple(
            CodePair(code, ref[code], com[code])
            for code in sorted(ref.keys() & com.keys())
        ),
        tuple(ref[code] for code in sorted(ref.keys() - com.keys())),
        tuple(com[code] for code in sorted(com.keys() - ref.keys())),
    )


def _order(line: LineEnds) -> tuple[int, int, int]:
    return (
        min(line.source_bus, line.target_bus),
        max(line.source_bus, line.target_bus),
        line.code,
    )


def _by_paired_ends(
    lines: Iterable[LineEnds], paired_buses: set[int]
) -> dict[frozenset[int], list[LineEnds]]:
    by_ends: dict[frozenset[int], list[LineEnds]] = {}
    for line in lines:
        ends = frozenset((line.source_bus, line.target_bus))
        if ends <= paired_buses:
            by_ends.setdefault(ends, []).append(line)
    return by_ends


def _match_same_ends(
    reference: list[LineEnds], compared: list[LineEnds]
) -> list[tuple[LineEnds, LineEnds]]:
    if len(reference) == len(compared) == 1:
        return [(reference[0], compared[0])]
    by_code = {line.code: line for line in compared}
    return [(line, by_code[line.code]) for line in reference if line.code in by_code]


def align_lines(
    reference: Iterable[LineEnds],
    compared: Iterable[LineEnds],
    buses: Alignment,
) -> LineAlignment:
    """Pair two sides' lines by the buses at their ends.

    Only a line whose two buses are pairs of *buses* can pair, in either
    direction. Where a side has more than one line between the same two buses,
    those lines pair by line code.

    Raises:
        ValueError: a side repeats a line code.
    """
    ref = _index("line", REFERENCE, reference)
    com = _index("line", COMPARED, compared)
    paired_buses = {pair.code for pair in buses.pairs}
    ref_by_ends = _by_paired_ends(ref.values(), paired_buses)
    com_by_ends = _by_paired_ends(com.values(), paired_buses)
    pairs = sorted(
        (
            LinePair(line, other, line.source_bus != other.source_bus)
            for ends in ref_by_ends.keys() & com_by_ends.keys()
            for line, other in _match_same_ends(ref_by_ends[ends], com_by_ends[ends])
        ),
        key=lambda pair: _order(pair.reference),
    )
    return LineAlignment(
        tuple(pairs),
        tuple(sorted(set(ref.values()) - {p.reference for p in pairs}, key=_order)),
        tuple(sorted(set(com.values()) - {p.compared for p in pairs}, key=_order)),
    )


@dataclass(frozen=True)
class SystemEntities:
    """One side's hydro plants, thermal plants, buses and lines."""

    hydros: Sequence[CodedEntity]
    thermals: Sequence[CodedEntity]
    buses: Sequence[CodedEntity]
    lines: Sequence[LineEnds]


@dataclass(frozen=True)
class SystemAlignment:
    """The deck's entities (reference) and the case's (compared), paired."""

    hydros: Alignment
    thermals: Alignment
    buses: Alignment
    lines: LineAlignment


def align_systems(
    reference: SystemEntities, compared: SystemEntities
) -> SystemAlignment:
    """Pair two sides' hydros, thermals and buses by code and their lines by the
    buses at their ends.

    Raises:
        ValueError: a side repeats a code.
    """
    buses = align_by_code("bus", reference.buses, compared.buses)
    return SystemAlignment(
        hydros=align_by_code("hydro", reference.hydros, compared.hydros),
        thermals=align_by_code("thermal", reference.thermals, compared.thermals),
        buses=buses,
        lines=align_lines(reference.lines, compared.lines, buses),
    )


def line_flows(
    flows: Iterable[tuple[int, int, int, float]], lines: Iterable[LineEnds]
) -> dict[tuple[int, int], float]:
    """Net flow by ``(line code, stage)``, positive from the line's source bus.

    *flows* holds ``(from bus, to bus, stage, value)`` rows, positive from the
    first bus to the second. The rows of one line and stage add up, and a row
    between buses no line joins is left out. A line declared in a row's
    direction wins over one declared the other way.
    """
    lines = list(lines)
    directions = {
        (line.source_bus, line.target_bus): (line.code, 1.0) for line in lines
    }
    for line in lines:
        directions.setdefault((line.target_bus, line.source_bus), (line.code, -1.0))
    totals: dict[tuple[int, int], float] = {}
    for source, target, stage, value in flows:
        if (source, target) not in directions:
            continue
        code, sign = directions[(source, target)]
        totals[(code, stage)] = totals.get((code, stage), 0.0) + sign * value
    return totals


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


def case_entities(novomodelo_output_dir: Path) -> SystemEntities:
    """The case's ``system/`` entities, each with the bus the case or the run
    gives it; without ``system/``, the ids the run wrote results for, unnamed."""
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
    hydro_buses = case_hydro_buses(novomodelo_output_dir, names.hydros)
    return SystemEntities(
        hydros=[
            CodedEntity(i, name, hydro_buses.get(i)) for i, name in names.hydros.items()
        ],
        thermals=[
            CodedEntity(i, name, thermal_buses.get(i))
            for i, name in names.thermals.items()
        ],
        buses=[CodedEntity(i, name) for i, name in names.buses.items()],
        lines=[
            LineEnds(
                line["id"], line["name"], line["source_bus_id"], line["target_bus_id"]
            )
            for line in read_novomodelo_lines(novomodelo_output_dir)
        ],
    )


def case_hydro_buses(
    novomodelo_output_dir: Path, hydro_ids: Collection[int]
) -> dict[int, int]:
    """The bus of each hydro the run dispatched on one bus only; ``{}`` when the
    run wrote no per-bus hydro generation."""
    if not hydro_ids:
        return {}
    try:
        labels = read_novomodelo_hydro_bus_labels(novomodelo_output_dir)
    except NovomodeloPartitionMissingError:
        # The comparison reads the same partition and refuses the run when it is
        # missing; the alignment leaves the buses unknown.
        return {}
    return {
        hydro_id: next(iter(buses))
        for hydro_id, buses in labels.items()
        if len(buses) == 1
    }
