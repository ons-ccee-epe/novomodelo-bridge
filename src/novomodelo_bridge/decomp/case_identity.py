"""The plants and buses a DECOMP deck converts, under the names
:func:`~novomodelo_bridge.core.case_identity.pair_by_name` pairs them by with
a converted case."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from novomodelo_bridge.core.case_identity import EntityNames, SourceHydro
from novomodelo_bridge.core.errors import CaseIdentityError, FieldParseError
from novomodelo_bridge.core.pandas_utils import as_frame
from novomodelo_bridge.core.transhipment_bus import (
    TRANSHIPMENT_BUS_ID,
    TRANSHIPMENT_BUS_NAME,
)

if TYPE_CHECKING:
    from novomodelo_bridge.decomp.case import DecompCase

__all__ = [
    "SourceHydro",
    "deck_entity_names",
    "deck_hydros",
    "require_registered_hydros",
]


def require_registered_hydros(case: DecompCase) -> None:
    """Refuse a deck whose `UH` records give a converted plant `hidr.dat` lacks.

    Raises:
        FieldParseError: `hidr.dat` misses a converted plant.
    """
    hidr = case.hidr
    for code in case.id_map.hydro_codes:
        if code not in hidr.index:
            raise FieldParseError(
                f"converted plant {code} is not in the hydro registry",
                field="UH register",
            )


def deck_hydros(case: DecompCase) -> dict[int, SourceHydro]:
    """The deck's converted hydros keyed by novomodelo hydro id, in ascending code order.

    Ids come from `DecompIdMap.hydro_id` and names from `hidr.dat`, the same
    sources `convert decomp` writes `hydros.json` from.

    Raises:
        FieldParseError: `hidr.dat` misses a converted plant.
    """
    require_registered_hydros(case)
    hidr = case.hidr
    hydros: dict[int, SourceHydro] = {}
    for code in case.id_map.hydro_codes:
        name = str(hidr.loc[code, "nome_usina"]).strip()
        hydros[case.id_map.hydro_id(code)] = SourceHydro(code=code, name=name)
    return hydros


def match_case_hydros(
    case_names: Mapping[int, str], deck: Mapping[int, SourceHydro]
) -> None:
    """Refuse a deck other than the one the case was converted from.

    *case_names* maps each of the case's hydro ids to its name; *deck* is keyed by
    novomodelo hydro id. The deck must convert exactly the case's hydros, each
    under the name the case gives it.

    Raises:
        CaseIdentityError: the plant sets or any plant name differ.
    """
    if case_names.keys() != deck.keys():
        raise CaseIdentityError(
            f"the deck converts {len(deck)} hydro plants but the case holds "
            f"{len(case_names)}"
        )
    renamed = [
        (hydro_id, case_names[hydro_id], deck[hydro_id])
        for hydro_id in sorted(case_names)
        if case_names[hydro_id] != deck[hydro_id].name
    ]
    if renamed:
        hydro_id, case_name, plant = renamed[0]
        raise CaseIdentityError(
            f"{len(renamed)} hydro plant names differ between the case and the "
            f"deck, first hydro {hydro_id}: {case_name!r} in the case, "
            f"{plant.name!r} (plant {plant.code}) in the deck"
        )


def deck_entity_names(case: DecompCase) -> EntityNames:
    """The converted hydros, the `CT` thermals and the buses of the deck, each
    under its deck code and the name `convert decomp` writes for it.

    A hydro's name is its `hidr.dat` one, a thermal's the one of its first
    `CT` record and a bus's its `SB` one; the transhipment bus is
    :data:`~novomodelo_bridge.core.transhipment_bus.TRANSHIPMENT_BUS_NAME`
    under
    :data:`~novomodelo_bridge.core.transhipment_bus.TRANSHIPMENT_BUS_ID`.

    Raises:
        FieldParseError: `hidr.dat` misses a converted plant.
    """
    require_registered_hydros(case)
    id_map = case.id_map
    hidr = case.hidr
    thermals: dict[int, str] = {}
    ct = as_frame(case.dadger.ct(df=True))
    if ct is not None:
        for code, name in zip(ct["codigo_usina"], ct["nome_usina"], strict=True):
            thermals.setdefault(int(code), str(name).strip())
    return EntityNames(
        hydros={
            code: str(hidr.loc[code, "nome_usina"]).strip()
            for code in id_map.hydro_codes
        },
        thermals=thermals,
        buses={
            **dict(zip(id_map.bus_codes, id_map.bus_names, strict=True)),
            TRANSHIPMENT_BUS_ID: TRANSHIPMENT_BUS_NAME,
        },
    )
