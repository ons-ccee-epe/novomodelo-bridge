"""Pairing of the entities two sides hold, by code.

A code both sides hold is a pair and a code one side holds is one-sided. A name
labels an entity and never makes or breaks a pair. A transmission line pairs by
the buses at its two ends.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from novomodelo_bridge.core.case_identity import name_key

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
