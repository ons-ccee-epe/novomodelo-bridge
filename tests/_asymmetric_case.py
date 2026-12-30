"""Two sides that differ by one removed, renumbered, renamed and added entity per family."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from novomodelo_bridge.core.case_identity import EntityNames
from novomodelo_bridge.core.coupling_auxiliary import COUPLING_AUXILIARY_ID_OFFSET
from tests.novomodelo_output_builders import SolvedCaseSpec

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

FAMILIES = ("hydros", "thermals", "buses")


@dataclass(frozen=True)
class AsymmetricScenario:
    """Both sides, and the codes of each family that the sides disagree on."""

    reference: EntityNames
    compared: EntityNames
    only_in_reference: Mapping[str, frozenset[int]]
    only_in_compared: Mapping[str, frozenset[int]]
    renamed: Mapping[str, frozenset[int]]


@dataclass(frozen=True)
class _Skewed:
    compared: Mapping[int, str]
    only_in_reference: frozenset[int]
    only_in_compared: frozenset[int]
    renamed: frozenset[int]


def asymmetric_scenario(reference: EntityNames) -> AsymmetricScenario:
    """Per family, of the three lowest reference codes the first is removed, the
    second takes a new code and the third a new name; one more entity is added."""
    skewed = {family: _skew(family, getattr(reference, family)) for family in FAMILIES}
    return AsymmetricScenario(
        reference=EntityNames(
            **{family: dict(getattr(reference, family)) for family in FAMILIES}
        ),
        compared=EntityNames(**{f: dict(skewed[f].compared) for f in FAMILIES}),
        only_in_reference={f: skewed[f].only_in_reference for f in FAMILIES},
        only_in_compared={f: skewed[f].only_in_compared for f in FAMILIES},
        renamed={f: skewed[f].renamed for f in FAMILIES},
    )


def solved_case_spec(
    compared: EntityNames,
    lines: Sequence[tuple[str, int, int]],
    **overrides: Any,
) -> SolvedCaseSpec:
    """The case of *compared*, its entities in code order.

    *lines* holds ``(line name, source bus code, target bus code)``; a line with
    an end bus that *compared* lacks is left out.
    """
    hydro_ids = tuple(sorted(compared.hydros))
    thermal_ids = tuple(sorted(compared.thermals))
    bus_ids = tuple(sorted(compared.buses))
    return SolvedCaseSpec(
        hydros=tuple(compared.hydros[code] for code in hydro_ids),
        thermals=tuple(compared.thermals[code] for code in thermal_ids),
        buses=tuple(compared.buses[code] for code in bus_ids),
        lines=tuple(
            (name, compared.buses[source], compared.buses[target])
            for name, source, target in lines
            if source in compared.buses and target in compared.buses
        ),
        hydro_ids=hydro_ids,
        thermal_ids=thermal_ids,
        bus_ids=bus_ids,
        **overrides,
    )


def _skew(family: str, names: Mapping[int, str]) -> _Skewed:
    if len(names) < 3:
        raise ValueError(f"{family} needs at least 3 entities, got {len(names)}")
    removed, renumbered, renamed = sorted(names)[:3]
    added = max(names) + 1
    new_code = added + 1
    if new_code >= COUPLING_AUXILIARY_ID_OFFSET:
        raise ValueError(
            f"{family} code {new_code} would read as a coupling auxiliary plant"
        )
    compared = {
        code: name for code, name in names.items() if code not in (removed, renumbered)
    }
    compared[renamed] = f"{names[renamed]} RENAMED"
    compared[added] = f"EXTRA {family} {added}"
    compared[new_code] = names[renumbered]
    return _Skewed(
        compared=compared,
        only_in_reference=frozenset({removed, renumbered}),
        only_in_compared=frozenset({added, new_code}),
        renamed=frozenset({renamed}),
    )
