"""Ids and names of the auxiliary coupling plants, the hydros a converted case
adds so the boundary cuts read each plant's inflow on its coupling posto.

Every reader of a converted case recognizes one by :func:`is_coupling_auxiliary`,
never by its name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from novomodelo_bridge.core.errors import UnsupportedSourceError

if TYPE_CHECKING:
    from collections.abc import Iterable

#: An auxiliary's hydro id is this offset plus its plant's deck code, so no
#: plant with a code at or above it can have one.
COUPLING_AUXILIARY_ID_OFFSET = 1000


def coupling_auxiliary_id(plant_code: int) -> int:
    """The hydro id of *plant_code*'s auxiliary coupling plant.

    Raises
    ------
    UnsupportedSourceError
        The code is not below :data:`COUPLING_AUXILIARY_ID_OFFSET`.
    """
    if not 0 < plant_code < COUPLING_AUXILIARY_ID_OFFSET:
        raise UnsupportedSourceError(
            f"plant {plant_code} reads the boundary cuts on a coupling posto "
            "that differs from its own inflow; a plant code outside "
            f"1..{COUPLING_AUXILIARY_ID_OFFSET - 1} with such a posto is not "
            "converted yet, so convert the deck with --no-fcf"
        )
    return COUPLING_AUXILIARY_ID_OFFSET + plant_code


def refuse_auxiliary_range_codes(
    plant_codes: Iterable[int], *, path: str, field: str
) -> None:
    """Refuse a deck whose hydro plant codes reach the auxiliaries' ids.

    A converted hydro takes its deck code as id, so a plant coded at or above
    :data:`COUPLING_AUXILIARY_ID_OFFSET` would read as an auxiliary.

    Raises
    ------
    UnsupportedSourceError
        Some code is at or above :data:`COUPLING_AUXILIARY_ID_OFFSET`.
    """
    refused = sorted(
        code for code in plant_codes if code >= COUPLING_AUXILIARY_ID_OFFSET
    )
    if refused:
        raise UnsupportedSourceError(
            f"{path} declares the hydro plant codes {refused}. A hydro plant "
            f"coded {COUPLING_AUXILIARY_ID_OFFSET} or above is not converted "
            "yet. A converted hydro takes its deck code as id, and a converted "
            f"case reserves the ids from {COUPLING_AUXILIARY_ID_OFFSET} up for "
            "the auxiliary coupling plants: a conversion that imports boundary "
            f"cuts adds one, with id {COUPLING_AUXILIARY_ID_OFFSET} plus the "
            "plant code, for each plant whose cut row reads its inflow on a "
            "coupling posto other than the posto the plant operates on. A "
            "plant coded in that range would be taken for an auxiliary plant "
            "and left out of the reports.",
            path=path,
            field=field,
        )


def coupling_auxiliary_name(plant_code: int, plant_name: str) -> str:
    """The auxiliary's name: ``ACOPL-<code> <plant name>``."""
    return f"ACOPL-{plant_code} {plant_name.strip()}".rstrip()


def is_coupling_auxiliary(hydro_id: int) -> bool:
    """Whether *hydro_id* is an auxiliary coupling plant."""
    return hydro_id >= COUPLING_AUXILIARY_ID_OFFSET
