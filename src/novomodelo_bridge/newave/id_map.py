"""NewaveIdMap: the entity ids of a converted case, each the entity's deck code.

Registers the source model codes a deck converts and answers the id every case
file uses for them, or, paired with a converted case by name, the id that case
gives them.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import TYPE_CHECKING, Final

from novomodelo_bridge.core.case_identity import CaseIds
from novomodelo_bridge.core.coupling_auxiliary import refuse_auxiliary_range_codes
from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
)
from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.core.pandas_utils import is_na
from novomodelo_bridge.core.repeated_codes import refuse_found_repeated_codes
from novomodelo_bridge.newave.case import hydro_plant_table, thermal_plant_table
from novomodelo_bridge.newave.plants import active_hydro_codes

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet

    import pandas as pd
    from inewave.newave import Confhd, Conft, Exph, Ree, Sistema

_LOG = logging.getLogger(__name__)

#: The note on the fictitious plants an id map leaves out.
FICTITIOUS_PLANTS_EXCLUDED: Final = "fictitious-plants-excluded"


class NewaveIdMap:
    """The registered source model codes, each mapped to its Novomodelo id.

    A subsystem, thermal or hydro keeps its source model code as id, so the id
    of an entity does not depend on which other entities the deck declares, nor
    on how the deck orders them.

    Parameters
    ----------
    subsystem_ids:
        Iterable of the source model subsystem (submercado) codes to register, including
        fictitious ones.  Each unique code maps to one bus ID.
    hydro_codes:
        The source model hydro plant codes (``codigo_usina`` from ``confhd.dat``).
        The caller need not pre-sort them.
    thermal_codes:
        Iterable of the source model thermal plant codes (``codigo_usina`` from
        ``conft.dat``).
    case_ids:
        The ids a converted case gives these entities, when the map answers
        for that case (:meth:`with_case_ids`); by default each id is its code.
    """

    def __init__(
        self,
        subsystem_ids: list[int],
        hydro_codes: list[int],
        thermal_codes: list[int],
        *,
        case_ids: CaseIds = CaseIds(),
    ) -> None:
        self._bus: dict[int, int] = {
            code: case_ids.bus(code) for code in sorted(subsystem_ids)
        }
        self._hydro: dict[int, int] = {
            code: case_ids.hydro(code) for code in sorted(hydro_codes)
        }
        self._thermal: dict[int, int] = {
            code: case_ids.thermal(code) for code in sorted(thermal_codes)
        }

    def with_case_ids(self, case_ids: CaseIds) -> NewaveIdMap:
        """The map of the same codes, answering the ids *case_ids* gives them."""
        return NewaveIdMap(
            self.all_bus_ids,
            self.all_hydro_codes,
            self.all_thermal_codes,
            case_ids=case_ids,
        )

    def bus_id(self, newave_subsystem_id: int) -> int:
        """Return the Novomodelo bus ID of a source-model subsystem code.

        Raises
        ------
        KeyError
            If ``newave_subsystem_id`` was not registered at construction.
        """
        return self._bus[newave_subsystem_id]

    def hydro_id(self, newave_hydro_code: int) -> int:
        """Return the Novomodelo hydro ID of a source-model plant code.

        Raises
        ------
        KeyError
            If ``newave_hydro_code`` was not registered at construction.
        """
        return self._hydro[newave_hydro_code]

    def thermal_id(self, newave_thermal_code: int) -> int:
        """Return the Novomodelo thermal ID of a source-model plant code.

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

    The block holds one row per submarket and deficit level, so a submarket
    declared twice gives one level two rows.

    Raises:
        FieldParseError: a row has a blank code or one that is not a whole
            number, or two rows of the file declare one code.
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
    declared = Counter(zip(codes, deficit_df["patamar_deficit"], strict=True))
    refuse_found_repeated_codes(
        sorted({code for (code, _), rows in declared.items() if rows > 1}),
        path="sistema.dat",
        field="NUM",
        entity="submarket",
    )
    return codes


def _twin_not_converted_diagnostic(
    confhd_df: pd.DataFrame, displaced: Mapping[int, int]
) -> Diagnostic:
    """*displaced* maps each fictitious plant to its real twin."""
    name_of = {
        int(row["codigo_usina"]): str(row["nome_usina"]).strip()
        for _, row in confhd_df.iterrows()
    }
    return Diagnostic(
        code="fictitious-plant-twin-not-converted",
        severity=Severity.WARNING,
        category="Entity exclusion",
        title=f"Future plants left out with their fictitious twins ({len(displaced)})",
        summary=(
            "exph.dat gives the listed fictitious plants a filling, but gives the "
            "real plants on the same posto only machines, which is not converted "
            "yet. The case leaves out both, and the inflow of their posto goes to "
            "the next plant downstream, so the generation and the storage NEWAVE "
            "gives the real plants are missing from the results."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Real plant code", "Real plant name"],
            rows=[
                [code, name_of[code], twin, name_of[twin]]
                for code, twin in displaced.items()
            ],
            justify=["right", "left", "right", "left"],
        ),
        remediation="Give each listed real plant its own filling record in exph.dat.",
    )


def build_id_map_from_readers(
    confhd: Confhd,
    conft: Conft,
    sistema: Sistema,
    ree_file: Ree,
    *,
    fictitious: AbstractSet[int],
    displaced: Mapping[int, int],
    exph: Exph | None = None,
) -> NewaveIdMap:
    """Build the canonical :class:`NewaveIdMap` from already-parsed readers.

    :attr:`NewaveCase.id_map` calls this with the case's cached readers and its
    ``fictitious_codes``; the hydros are the existing plants minus *fictitious*.
    *displaced* is the case's ``displaced_fictitious``, which this function only
    reports.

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
                code=FICTITIOUS_PLANTS_EXCLUDED,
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
    exph_df = exph.expansoes if exph else None
    if displaced:
        emit(_twin_not_converted_diagnostic(confhd_df, displaced), logger=_LOG)
    hydro_codes = active_hydro_codes(confhd_df, fictitious=fictitious, exph_df=exph_df)
    refuse_auxiliary_range_codes(hydro_codes, path="confhd.dat", field="codigo_usina")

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
