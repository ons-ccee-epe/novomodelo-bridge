"""How a converted case, its source deck and its run output identify the same
entities.

A conversion writes each entity's id and name from the deck: the id is the
deck's code, and a case converted before ids took the deck's codes numbers its
hydro plants, thermal plants and buses by position. A command that reads a
deck and a case together therefore pairs them by name (:func:`name_key`), and
refuses a case numbered by position (:func:`refuse_positional_case`, code
``case-numbered-by-position``). A deck the case was
not converted from shows as a different set of hydro plant names, or as a
thermal plant or bus name the case lacks. Every command that reads a run output
checks that it holds only the case's hydros.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property

from novomodelo_bridge.core.diagnostics import counted
from novomodelo_bridge.core.errors import (
    CaseIdentityError,
    CaseNumberedByPositionError,
    RepeatedEntityNameError,
    StaleRunOutputError,
)

FIRST_VERSION_NUMBERED_BY_CODE = (0, 24)


def name_key(name: str) -> str:
    """The form in which a deck and a case compare an entity's name: without
    the blanks around it, in upper case."""
    return name.strip().upper()


@dataclass(frozen=True)
class EntityNames:
    """The name of each hydro plant, thermal plant and bus of a deck or a case,
    by id; a deck's id is the one the conversion gives the entity, its code."""

    hydros: Mapping[int, str] = field(default_factory=dict)
    thermals: Mapping[int, str] = field(default_factory=dict)
    buses: Mapping[int, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CaseIds:
    """The id a converted case gives each entity of its deck, keyed by the
    deck's id. A deck id the maps lack is the entity's id in the case too, as
    every id is in the default ``CaseIds()``."""

    hydros: Mapping[int, int] = field(default_factory=dict)
    thermals: Mapping[int, int] = field(default_factory=dict)
    buses: Mapping[int, int] = field(default_factory=dict)

    def hydro(self, deck_id: int) -> int:
        """The case's id of the deck's hydro *deck_id*."""
        return self.hydros.get(deck_id, deck_id)

    def thermal(self, deck_id: int) -> int:
        """The case's id of the deck's thermal *deck_id*."""
        return self.thermals.get(deck_id, deck_id)

    def bus(self, deck_id: int) -> int:
        """The case's id of the deck's bus *deck_id*."""
        return self.buses.get(deck_id, deck_id)

    def deck_hydro(self, case_id: int) -> int | None:
        """The deck's id of the case's hydro *case_id*; ``None`` when no
        entity of the deck has that id in the case."""
        return _deck_id(self.hydros, self._deck_hydros, case_id)

    def deck_thermal(self, case_id: int) -> int | None:
        """The deck's id of the case's thermal *case_id*, as :meth:`deck_hydro`."""
        return _deck_id(self.thermals, self._deck_thermals, case_id)

    def deck_bus(self, case_id: int) -> int | None:
        """The deck's id of the case's bus *case_id*, as :meth:`deck_hydro`."""
        return _deck_id(self.buses, self._deck_buses, case_id)

    @cached_property
    def _deck_hydros(self) -> dict[int, int]:
        return {case_id: deck_id for deck_id, case_id in self.hydros.items()}

    @cached_property
    def _deck_thermals(self) -> dict[int, int]:
        return {case_id: deck_id for deck_id, case_id in self.thermals.items()}

    @cached_property
    def _deck_buses(self) -> dict[int, int]:
        return {case_id: deck_id for deck_id, case_id in self.buses.items()}


def _deck_id(
    case_of: Mapping[int, int], deck_of: Mapping[int, int], case_id: int
) -> int | None:
    if case_id in deck_of:
        return deck_of[case_id]
    # A deck id the pairing moved names no entity of the case under that id.
    return None if case_id in case_of else case_id


def pair_by_name(deck: EntityNames, case: EntityNames) -> CaseIds:
    """The id *case* gives each entity of *deck*: the id of the case entity of
    the same name, family by family.

    The deck must hold the case's hydro plants, no more and no fewer, and the
    case every thermal plant and bus of the deck; a thermal plant or bus only
    the case holds, such as a GNL plant the source model declares apart from
    the thermal names it gives, keeps its id. A family the case holds nothing
    of, such as a run output without its case, keeps every deck id.

    Raises:
        RepeatedEntityNameError: two entities of one family share a name the
            pairing needs, in the deck or in the case.
        CaseIdentityError: the deck and the case hold different hydro plant
            names, or the case lacks the name of a deck thermal plant or bus.
    """
    return CaseIds(
        hydros=_hydro_ids(deck.hydros, case.hydros),
        thermals=_ids_by_name("thermal plant", deck.thermals, case.thermals),
        buses=_ids_by_name("bus", deck.buses, case.buses),
    )


def pair_with_case(
    case: EntityNames | None, deck: Callable[[], EntityNames]
) -> tuple[CaseIds, list[int]]:
    """The ids *case* gives the entities of the *deck* names, paired by name,
    and the case's hydro ids.

    With no *case* every deck id stands in for the case's and *deck* is not
    called.

    Raises:
        CaseIdentityError: the case was not converted from the deck, or a
            name repeats (:func:`pair_by_name`).
    """
    if case is None:
        return CaseIds(), []
    return pair_by_name(deck(), case), list(case.hydros)


def _hydro_ids(deck: Mapping[int, str], case: Mapping[int, str]) -> dict[int, int]:
    if not case:
        return {}
    deck_by_name, case_by_name = _by_name("hydro plant", deck, case)
    if deck_by_name.keys() != case_by_name.keys():
        raise CaseIdentityError(
            "the hydro plant names differ between the case and the deck: the "
            f"deck converts {counted(len(deck), 'hydro plant')} and the case "
            f"holds {len(case)}; names only the case holds: "
            f"{sorted(case_by_name.keys() - deck_by_name.keys())[:5]}; names "
            f"only the deck holds: "
            f"{sorted(deck_by_name.keys() - case_by_name.keys())[:5]}"
        )
    return {deck_by_name[key]: case_by_name[key] for key in deck_by_name}


def _ids_by_name(
    family: str, deck: Mapping[int, str], case: Mapping[int, str]
) -> dict[int, int]:
    if not case:
        return {}
    deck_by_name, case_by_name = _by_name(family, deck, case)
    missing = sorted(
        deck_by_name.keys() - case_by_name.keys(), key=deck_by_name.__getitem__
    )
    if missing:
        raise CaseIdentityError(
            f"the {family} names differ between the case and the deck: the deck "
            f"converts {counted(len(missing), family)} the case does not hold; "
            f"names only the deck holds: {missing[:5]}"
        )
    return {deck_by_name[key]: case_by_name[key] for key in deck_by_name}


def _by_name(
    family: str, deck: Mapping[int, str], case: Mapping[int, str]
) -> tuple[dict[str, int], dict[str, int]]:
    """The deck's and the case's ids of *family*, keyed by :func:`name_key`.

    Raises:
        RepeatedEntityNameError: a name two deck entities share, or two case
            entities share and the deck holds.
    """
    deck_counts = Counter(name_key(name) for name in deck.values())
    case_counts = Counter(name_key(name) for name in case.values())
    for side, repeated in (
        ("deck", sorted(key for key, n in deck_counts.items() if n > 1)),
        (
            "case",
            sorted(
                key for key, n in case_counts.items() if n > 1 and key in deck_counts
            ),
        ),
    ):
        if repeated:
            raise RepeatedEntityNameError(
                f"the {side} gives one name to more than one {family}: "
                f"{', '.join(repr(key) for key in repeated[:5])}, so the deck "
                "and the case cannot be paired by name"
            )
    return (
        {name_key(name): entity_id for entity_id, name in deck.items()},
        {name_key(name): entity_id for entity_id, name in case.items()},
    )


def refuse_positional_case(
    bridge_version: str | None,
    hydro_ids: Iterable[int],
    *,
    output: str = "the run output",
) -> None:
    """Refuse a case that numbers its plants by position, not by deck code.

    The version that converted the case decides. Without a readable one
    (``None``, or no leading ``major.minor``), a hydro id 0 does, since no deck
    code is 0. *output* names the run output, as in :func:`match_output_hydros`.

    Raises:
        CaseNumberedByPositionError: the case was converted before 0.24.0.
    """
    recorded = re.match(r"^(\d+)\.(\d+)", bridge_version or "")
    if recorded:
        if (int(recorded[1]), int(recorded[2])) < FIRST_VERSION_NUMBERED_BY_CODE:
            raise CaseNumberedByPositionError(
                f"The case of {output} was converted by version {bridge_version} "
                "of the bridge, before 0.24.0, so it numbers its plants by "
                "position, not by plant code."
            )
    elif 0 in hydro_ids:
        raise CaseNumberedByPositionError(
            f"The case of {output} has no readable conversion record and holds a "
            "hydro plant with id 0, so it was converted before 0.24.0 and numbers "
            "its plants by position, not by plant code."
        )


def match_output_hydros(
    case_hydro_ids: Iterable[int],
    output_ids: Iterable[int],
    *,
    output: str = "the run output",
) -> None:
    """Refuse a run output that holds a hydro id its case does not hold.

    A subset test, not equality: a run may report fewer plants than the case
    holds. A run of an earlier conversion of a case whose ids changed holds
    ids the case no longer holds, so it does not pass. *output* names the run
    output in the message, for a command that reads more than one.

    Raises:
        StaleRunOutputError: *output_ids* holds an id *case_hydro_ids* lacks.
    """
    stray = sorted(set(output_ids) - set(case_hydro_ids))
    if stray:
        raise StaleRunOutputError(
            f"{output} holds {counted(len(stray), 'hydro id')} the case "
            f"does not hold: {stray[:5]}; "
            "it was written from an earlier conversion of the case, so its "
            "results would be read under other plants: run novomodelo on the "
            "case again"
        )


def match_policy_hydros(
    policy_hydro_ids: Iterable[int], case_hydro_ids: Iterable[int]
) -> None:
    """Refuse a policy checkpoint that stores other hydros than the case holds.

    Equality, where :func:`match_output_hydros` tests a subset: a simulation may
    report fewer plants than the case holds, but the storage hydros of a policy
    are those of the case it was trained on, so any difference means it was
    written from an earlier conversion of the case.

    Raises:
        StaleRunOutputError: the policy's hydros and the case's differ.
    """
    stored = set(policy_hydro_ids)
    held = set(case_hydro_ids)
    if stored == held:
        return
    raise StaleRunOutputError(
        f"the policy checkpoint stores {counted(len(stored), 'hydro')} and the "
        f"case holds {len(held)}; hydro ids only in the policy: "
        f"{sorted(stored - held)[:5]}; only in the case: "
        f"{sorted(held - stored)[:5]}. The policy was written from an earlier "
        "conversion of the case, so its cuts would be read under other "
        "plants: run novomodelo on the case again"
    )
