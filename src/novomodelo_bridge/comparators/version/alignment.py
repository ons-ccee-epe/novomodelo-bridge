"""Alignment of the entities and stages of two Novomodelo runs.

Plants and buses pair by case id and lines by the buses at their ends, through
:mod:`~novomodelo_bridge.comparators.code_alignment`, the baseline being its
reference side. A generic constraint pairs by :func:`name_key`; a name key held by
more than one entry on either side is ambiguous, so it is reported in
``duplicates`` and appears in no other field. The functions are pure; they emit no
Diagnostic and log nothing, and the caller reports what they return.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from novomodelo_bridge.comparators.code_alignment import (
    COMPARED,
    REFERENCE,
    Alignment,
    CodedEntity,
    LineAlignment,
    LineEnds,
    OneSided,
    Side,
    align_by_code,
    align_lines,
)
from novomodelo_bridge.core.case_identity import name_key

if TYPE_CHECKING:
    from novomodelo_bridge.comparators.version.sides import SideInputs

# Stripped spelling and id of each entry sharing a name key, in file order.
_Index = dict[str, list[tuple[str, int]]]


@dataclass(frozen=True)
class AlignedPair:
    """One entity found on both sides: the baseline's spelling and both ids."""

    name: str
    baseline_id: int
    candidate_id: int


@dataclass(frozen=True)
class DuplicateName:
    """A name key held by several entries; every stripped spelling, in file order."""

    name_key: str
    baseline_names: tuple[str, ...]
    candidate_names: tuple[str, ...]


@dataclass(frozen=True)
class NameAlignment:
    """The alignment of one entity type.

    Attributes:
        entity_type: The caller's label for the type, as passed in.
        pairs: Entities on both sides, in baseline file order.
        only_in_baseline: Stripped baseline spellings, sorted by name key.
        only_in_candidate: Stripped candidate spellings, sorted by name key.
        duplicates: Name keys excluded from the other fields, sorted by key.
    """

    entity_type: str
    pairs: tuple[AlignedPair, ...]
    only_in_baseline: tuple[str, ...]
    only_in_candidate: tuple[str, ...]
    duplicates: tuple[DuplicateName, ...]


@dataclass(frozen=True)
class OneSidedNames:
    """The names of the entities of one type that one side only holds."""

    entity_type: str
    only_in_baseline: tuple[str, ...]
    only_in_candidate: tuple[str, ...]


@dataclass(frozen=True)
class SideAlignment:
    """The two sides' plants, buses and lines, paired.

    Attributes:
        thermals: ``None`` when a side's thermal list is unusable.
        lines: As *thermals*, for the lines.
    """

    hydros: Alignment
    buses: Alignment
    thermals: Alignment | None
    lines: LineAlignment | None

    @property
    def entities(self) -> tuple[Alignment, ...]:
        """The aligned plant and bus types."""
        types = (self.hydros, self.buses, self.thermals)
        return tuple(alignment for alignment in types if alignment is not None)

    def pairs(self, entity_type: str) -> tuple[AlignedPair, ...] | None:
        """*entity_type*'s pairs under the baseline's name, each with its id on
        both sides (a line's two ids differ); ``None`` when it was not aligned."""
        if entity_type == "line":
            if self.lines is None:
                return None
            return tuple(
                AlignedPair(pair.label, pair.reference.code, pair.compared.code)
                for pair in self.lines.pairs
            )
        for alignment in self.entities:
            if alignment.entity_type == entity_type:
                return tuple(
                    AlignedPair(pair.label, pair.code, pair.code)
                    for pair in alignment.pairs
                )
        return None

    def one_sided_names(self) -> list[OneSidedNames]:
        """One entry per aligned type: hydro, bus, thermal, then line."""
        found = {
            alignment.entity_type: [
                (one.side, one.label) for one in alignment.one_sided
            ]
            for alignment in self.entities
        }
        if self.lines is not None:
            found["line"] = [
                (side, OneSided(CodedEntity(line.code, line.name), side).label)
                for line, side in self.lines.one_sided
            ]

        def names(labels: list[tuple[Side, str]], side: Side) -> tuple[str, ...]:
            return tuple(label for held_by, label in labels if held_by == side)

        return [
            OneSidedNames(
                entity_type, names(labels, REFERENCE), names(labels, COMPARED)
            )
            for entity_type, labels in found.items()
        ]


def _plants_or_buses(
    entries: Sequence[dict], buses: Mapping[int, int] | None = None
) -> list[CodedEntity]:
    buses = buses or {}
    return [
        CodedEntity(entry["id"], entry["name"], buses.get(entry["id"]))
        for entry in entries
    ]


def _thermals(entries: Sequence[dict]) -> list[CodedEntity]:
    return [CodedEntity(e["id"], e["name"], e.get("bus_id")) for e in entries]


def _lines(entries: Sequence[dict]) -> list[LineEnds]:
    return [
        LineEnds(e["id"], e["name"], e["source_bus_id"], e["target_bus_id"])
        for e in entries
    ]


def align_sides(
    baseline: SideInputs,
    candidate: SideInputs,
    hydro_buses: tuple[Mapping[int, int], Mapping[int, int]] = ({}, {}),
) -> SideAlignment:
    """Pair the two sides' plants and buses by case id and their lines by the
    buses at their ends.

    *hydro_buses* gives the baseline's and the candidate's single-bus hydro
    plants their bus. A type whose list either side cannot use is not aligned.

    Raises:
        ValueError: a side repeats an id.
    """
    buses = align_by_code(
        "bus", _plants_or_buses(baseline.buses), _plants_or_buses(candidate.buses)
    )
    thermals = None
    if baseline.thermals is not None and candidate.thermals is not None:
        thermals = align_by_code(
            "thermal", _thermals(baseline.thermals), _thermals(candidate.thermals)
        )
    lines = None
    if baseline.lines is not None and candidate.lines is not None:
        lines = align_lines(_lines(baseline.lines), _lines(candidate.lines), buses)
    return SideAlignment(
        hydros=align_by_code(
            "hydro",
            _plants_or_buses(baseline.hydros, hydro_buses[0]),
            _plants_or_buses(candidate.hydros, hydro_buses[1]),
        ),
        buses=buses,
        thermals=thermals,
        lines=lines,
    )


@dataclass(frozen=True)
class StageAlignment:
    """Stage ids (0-based) present on both sides and on one side only, sorted."""

    common: tuple[int, ...]
    only_in_baseline: tuple[int, ...]
    only_in_candidate: tuple[int, ...]


def _index(
    entity_type: str, side: str, entries: Sequence[Mapping[str, object]]
) -> _Index:
    index: _Index = {}
    for position, entry in enumerate(entries, start=1):
        entry_id = entry.get("id")
        name = entry.get("name")
        if type(entry_id) is not int or not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"{entity_type}: {side} entry {position} has no integer id "
                "or no non-empty name"
            )
        index.setdefault(name_key(name), []).append((name.strip(), entry_id))
    return index


def _only_in(side: _Index, other: _Index, duplicated: set[str]) -> tuple[str, ...]:
    return tuple(
        side[key][0][0]
        for key in sorted(side)
        if key not in other and key not in duplicated
    )


def _spellings(side: _Index, key: str) -> tuple[str, ...]:
    return tuple(name for name, _ in side.get(key, ()))


def align_by_name(
    entity_type: str,
    baseline: Sequence[Mapping[str, object]],
    candidate: Sequence[Mapping[str, object]],
) -> NameAlignment:
    """Pair the entries of two runs by :func:`name_key`.

    Entries are mappings with an integer ``id`` and a string ``name``; other
    keys are ignored. A ``bool`` is not an integer id.

    Raises:
        ValueError: an entry of either list has no integer ``id`` or no
            non-empty ``name``; the message names *entity_type*. Both lists are
            checked before anything is paired.
    """
    base = _index(entity_type, "baseline", baseline)
    cand = _index(entity_type, "candidate", candidate)
    duplicated = {
        key for index in (base, cand) for key, held in index.items() if len(held) > 1
    }
    pairs = tuple(
        AlignedPair(held[0][0], held[0][1], cand[key][0][1])
        for key, held in base.items()
        if key in cand and key not in duplicated
    )
    duplicates = tuple(
        DuplicateName(key, _spellings(base, key), _spellings(cand, key))
        for key in sorted(duplicated)
    )
    return NameAlignment(
        entity_type,
        pairs,
        _only_in(base, cand, duplicated),
        _only_in(cand, base, duplicated),
        duplicates,
    )


def align_stages(baseline: Iterable[int], candidate: Iterable[int]) -> StageAlignment:
    """Split two runs' stage ids into those both have and those one side has."""
    base, cand = set(baseline), set(candidate)
    return StageAlignment(
        tuple(sorted(base & cand)),
        tuple(sorted(base - cand)),
        tuple(sorted(cand - base)),
    )
