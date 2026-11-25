"""NewaveIdMap: deterministic 1-based-to-0-based entity ID remapping.

Accepts sorted lists of the source model entity IDs and provides 0-based lookups that
are consistent across all entity files.  Both conversion tracks import this class
to share the same mapping produced during entity conversion.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
)
from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.core.pandas_utils import is_na
from novomodelo_bridge.newave.case import hydro_plant_table, thermal_plant_table
from novomodelo_bridge.newave.plants import active_hydro_codes

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

    import pandas as pd
    from inewave.newave import Confhd, Conft, Exph, Ree, Sistema

_LOG = logging.getLogger(__name__)


class NewaveIdMap:
    """Bidirectional ID map from the source model 1-based codes to Novomodelo 0-based IDs.

    Subsystems, thermals, and hydros are all remapped deterministically by sorting
    the source model IDs (``codigo_usina``) ascending and assigning Novomodelo IDs
    0, 1, 2, … in that order.  Sorting hydros by code — rather than by the
    ``confhd.dat`` declaration order — makes the Novomodelo hydro id follow the
    ``hidr.dat`` registry order and keeps the mapping independent of how a
    particular deck happens to order ``confhd.dat``.

    Parameters
    ----------
    subsystem_ids:
        Iterable of the source model subsystem (submercado) codes to register, including
        fictitious ones.  Each unique code maps to one bus ID.
    hydro_codes:
        The source model hydro plant codes (``codigo_usina`` from ``confhd.dat``).
        Novomodelo hydro IDs are assigned in ascending code order (the codes are sorted
        here), so the caller need not pre-sort them.
    thermal_codes:
        Iterable of the source model thermal plant codes (``codigo_usina`` from
        ``conft.dat``).
    """

    def __init__(
        self,
        subsystem_ids: list[int],
        hydro_codes: list[int],
        thermal_codes: list[int],
    ) -> None:
        self._bus: dict[int, int] = {
            newave_id: novomodelo_id
            for novomodelo_id, newave_id in enumerate(sorted(subsystem_ids))
        }
        self._hydro: dict[int, int] = {
            newave_id: novomodelo_id
            for novomodelo_id, newave_id in enumerate(sorted(hydro_codes))
        }
        self._thermal: dict[int, int] = {
            newave_id: novomodelo_id
            for novomodelo_id, newave_id in enumerate(sorted(thermal_codes))
        }

    def bus_id(self, newave_subsystem_id: int) -> int:
        """Return the 0-based Novomodelo bus ID for a source-model subsystem code.

        Raises
        ------
        KeyError
            If ``newave_subsystem_id`` was not registered at construction.
        """
        return self._bus[newave_subsystem_id]

    def hydro_id(self, newave_hydro_code: int) -> int:
        """Return the 0-based Novomodelo hydro ID for a source-model plant code.

        Raises
        ------
        KeyError
            If ``newave_hydro_code`` was not registered at construction.
        """
        return self._hydro[newave_hydro_code]

    def thermal_id(self, newave_thermal_code: int) -> int:
        """Return the 0-based Novomodelo thermal ID for a source-model plant code.

        Raises
        ------
        KeyError
            If ``newave_thermal_code`` was not registered at construction.
        """
        return self._thermal[newave_thermal_code]

    @property
    def all_bus_ids(self) -> list[int]:
        """Sorted list of registered the source model subsystem codes."""
        return sorted(self._bus)

    @property
    def all_hydro_codes(self) -> list[int]:
        """The source model hydro codes in Novomodelo-ID order (ascending ``codigo_usina``,
        matching ``hidr.dat`` registry order)."""
        return list(self._hydro)

    @property
    def all_thermal_codes(self) -> list[int]:
        """Sorted list of registered the source model thermal codes."""
        return sorted(self._thermal)


def deficit_block_codes(deficit_df: pd.DataFrame) -> list[int]:
    """The submarket code of each row of ``sistema.dat``'s deficit cost block.

    The one reader of that column: the id map and the deficit curves both take
    their codes from it, so a code the deck leaves unreadable is refused alike
    by ``check newave`` and ``convert newave``.

    Raises:
        FieldParseError: a row has a blank code or one that is not a whole number.
    """
    codes: list[int] = []
    for _, row in deficit_df.iterrows():
        if is_na(row["codigo_submercado"]):
            raise FieldParseError(
                "sistema.dat gives the submarket named "
                f"'{str(row['nome_submercado']).strip()}' no readable code in the "
                "deficit cost block; every submarket needs a whole-number code.",
                path="sistema.dat",
                field="NUM",
            )
        codes.append(int(row["codigo_submercado"]))
    return codes


def build_id_map_from_readers(
    confhd: Confhd,
    conft: Conft,
    sistema: Sistema,
    ree_file: Ree,
    *,
    fictitious: AbstractSet[int],
    exph: Exph | None = None,
) -> NewaveIdMap:
    """Build the canonical :class:`NewaveIdMap` from already-parsed readers.

    :attr:`NewaveCase.id_map` calls this with the case's cached readers and its
    ``fictitious_codes``; the hydros are the existing plants minus *fictitious*.

    When *exph* (the case's ``Exph`` reader) is supplied, its ``expansoes`` table is
    threaded into :func:`plants.active_hydro_codes`, admitting the ``NE`` plants that
    carry a dead-volume filling row (each at its confhd declaration position). With
    ``exph is None`` the enumeration is the in-service set: no ``NE`` plant is
    admitted.
    """
    confhd_df = hydro_plant_table(confhd)
    if fictitious:
        rows = sorted(
            (
                (int(r["codigo_usina"]), str(r["nome_usina"]).strip())
                for _, r in confhd_df.iterrows()
                if int(r["codigo_usina"]) in fictitious
            ),
            key=lambda pair: pair[0],
        )
        emit(
            Diagnostic(
                code="fictitious-plants-excluded",
                severity=Severity.INFO,
                category="Entity exclusion",
                title=f"Fictitious plants left out ({len(rows)})",
                summary=(
                    "The listed fictitious plants, accounting nodes with zero "
                    "productivity that share a real plant's posto, are left out "
                    "of the case; the cascade links past them to the next real "
                    "plant downstream."
                ),
                table=DiagnosticTable(
                    columns=["Code", "Name"],
                    rows=[[code, name] for code, name in rows],
                    justify=["right", "left"],
                ),
            ),
            logger=_LOG,
        )
    hydro_codes = active_hydro_codes(
        confhd_df,
        fictitious=fictitious,
        exph_df=exph.expansoes if exph else None,
    )

    # Thermal codes from conft.
    conft_df = thermal_plant_table(conft)
    thermal_codes = [int(r["codigo_usina"]) for _, r in conft_df.iterrows()]

    # Subsystem codes from sistema deficit table.
    deficit_df = sistema.custo_deficit
    if deficit_df is not None:
        subsystem_ids = sorted(set(deficit_block_codes(deficit_df)))
    else:
        subsystem_ids = []

    # Also include subsystem codes referenced in ree.dat (for completeness).
    ree_df = ree_file.rees
    if ree_df is not None:
        for _, row in ree_df.iterrows():
            code = int(row["submercado"])
            if code not in subsystem_ids:
                subsystem_ids.append(code)

    return NewaveIdMap(
        subsystem_ids=subsystem_ids,
        hydro_codes=hydro_codes,
        thermal_codes=thermal_codes,
    )
