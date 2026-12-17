"""Entity ids of a DECOMP-like deck: each plant and bus keeps its deck code.

Buses: the deck's declared subsystems (``SB`` records — real subsystems
plus the fictitious accounting one), each under its own code, and one
converter-created transhipment bus (the implicit exchange node the deck
references only by name in ``IA`` records) under
:data:`~novomodelo_bridge.core.transhipment_bus.TRANSHIPMENT_BUS_ID`.
Paired with a converted case by name (:meth:`DecompIdMap.with_case_ids`), the
map answers the ids that case gives these entities instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Protocol

from novomodelo_bridge.core.case_identity import CaseIds
from novomodelo_bridge.core.coupling_auxiliary import refuse_auxiliary_range_codes
from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.core.pandas_utils import as_frame
from novomodelo_bridge.core.repeated_codes import (
    refuse_repeated_codes,
    refuse_repeated_stage_records,
)
from novomodelo_bridge.core.transhipment_bus import (
    TRANSHIPMENT_BUS_ID,
    TRANSHIPMENT_BUS_NAME,
)
from novomodelo_bridge.decomp import plants

_DADGER = "dadger.rvN"


class _IdMapRegisters(Protocol):
    def sb(self, *, df: bool) -> object: ...

    def uh(self, *, df: bool) -> object: ...

    def ct(self, *, df: bool) -> object: ...


@dataclass(frozen=True)
class DecompIdMap:
    """The converted entities of a deck, each identified by its deck code.

    Hydro codes are the *converted* ``UH`` plants (see
    :mod:`novomodelo_bridge.decomp.plants`): the operated rows carrying an
    initial volume, and the dormant rows marked ``NW``, which DECOMP does not
    operate but whose cut terms the case prices. Thermal codes are the
    ``CT``-declared plants. The id of a plant or declared bus is its code, so
    it does not depend on which other entities the deck declares; the tuples
    are sorted ascending and fix only the order the case lists them in.
    ``dormant_hydro_codes`` are the dormant plants, a subset of the hydro
    codes. Coupling-only codes are the ``UH`` rows without an initial volume
    that are not dormant, which DECOMP keeps only for the coupling with
    NEWAVE; they get no id. ``case_ids`` turns each of these ids into the one
    a converted case gives the entity; by default every id is the case's.
    """

    bus_codes: tuple[int, ...]
    bus_names: tuple[str, ...]
    hydro_codes: tuple[int, ...] = ()
    thermal_codes: tuple[int, ...] = ()
    coupling_only_codes: tuple[int, ...] = ()
    dormant_hydro_codes: tuple[int, ...] = ()
    case_ids: CaseIds = field(default_factory=CaseIds)

    def __post_init__(self) -> None:
        if len(self.bus_codes) != len(self.bus_names):
            raise ValueError(
                f"{len(self.bus_codes)} bus codes for {len(self.bus_names)} names"
            )
        for label, codes in (
            ("bus", self.bus_codes),
            ("hydro", self.hydro_codes),
            ("thermal", self.thermal_codes),
            ("coupling-only", self.coupling_only_codes),
            ("dormant", self.dormant_hydro_codes),
        ):
            if list(codes) != sorted(set(codes)):
                raise ValueError(
                    f"{label} codes must be strictly ascending; got {codes}"
                )
        if not set(self.dormant_hydro_codes) <= set(self.hydro_codes):
            raise ValueError(
                f"dormant codes {self.dormant_hydro_codes} are not all hydro "
                f"codes {self.hydro_codes}"
            )
        if set(self.dormant_hydro_codes) & set(self.coupling_only_codes):
            raise ValueError(
                f"dormant codes {self.dormant_hydro_codes} overlap the "
                f"coupling-only codes {self.coupling_only_codes}"
            )

    @classmethod
    def from_dadger(cls, dadger: _IdMapRegisters) -> DecompIdMap:
        """Build the map from a deck's ``SB`` + ``UH`` + ``CT`` records.

        Raises:
            FieldParseError: the deck has no ``SB`` record, or declares one
                code twice: on two ``SB`` or ``UH`` records, or a ``CT`` plant
                under two subsystems or twice for one stage.
            UnsupportedSourceError: a subsystem named like the transhipment
                bus, subsystem 6 in ``SB``, or a converted ``UH`` hydro coded
                1000 or above.
        """
        sb = as_frame(dadger.sb(df=True))
        if sb is None or sb.empty:
            raise FieldParseError(
                "the deck has no SB records; cannot build the id map",
                field="SB register",
            )
        rows = sorted(
            (int(r["codigo_submercado"]), str(r["nome_submercado"]).strip())
            for _, r in sb.iterrows()
        )
        refuse_repeated_codes(
            (code for code, _ in rows),
            path=_DADGER,
            field="SB codigo_submercado",
            entity="subsystem",
        )

        uh = as_frame(dadger.uh(df=True))
        hydro_codes: tuple[int, ...] = ()
        coupling_only_codes: tuple[int, ...] = ()
        dormant_hydro_codes: tuple[int, ...] = ()
        if uh is not None and not uh.empty:
            refuse_repeated_codes(
                (int(c) for c in uh["codigo_usina"]),
                path=_DADGER,
                field="UH codigo_usina",
                entity="hydro plant",
            )
            hydro_codes = plants.converted_codes(uh)
            coupling_only_codes = plants.coupling_only_codes(uh)
            dormant_hydro_codes = plants.dormant_codes(uh)

        ct = as_frame(dadger.ct(df=True))
        thermal_codes: tuple[int, ...] = ()
        if ct is not None and not ct.empty:
            refuse_repeated_stage_records(
                zip(
                    (int(c) for c in ct["codigo_usina"]),
                    (int(c) for c in ct["codigo_submercado"]),
                    (int(c) for c in ct["estagio"]),
                    strict=True,
                ),
                path=_DADGER,
                record="CT",
                entity="thermal plant",
            )
            thermal_codes = tuple(sorted({int(c) for c in ct["codigo_usina"]}))

        id_map = cls(
            bus_codes=tuple(code for code, _ in rows),
            bus_names=tuple(name for _, name in rows),
            hydro_codes=hydro_codes,
            thermal_codes=thermal_codes,
            coupling_only_codes=coupling_only_codes,
            dormant_hydro_codes=dormant_hydro_codes,
        )
        if TRANSHIPMENT_BUS_NAME in {n.strip() for n in id_map.bus_names}:
            raise UnsupportedSourceError(
                f"dadger.rvN declares a subsystem named {TRANSHIPMENT_BUS_NAME} in "
                "SB, the name the conversion gives the transhipment node it adds. "
                "Rename that subsystem in SB and in the records that name it.",
                path="dadger.rvN",
                field="SB nome_submercado",
            )
        if TRANSHIPMENT_BUS_ID in id_map.bus_codes:
            raise UnsupportedSourceError(
                f"dadger.rvN declares subsystem {TRANSHIPMENT_BUS_ID} in SB, the "
                f"id the conversion gives the {TRANSHIPMENT_BUS_NAME} "
                "transhipment node it adds; a deck with that subsystem code is "
                "not converted yet.",
                path="dadger.rvN",
                field="SB codigo_submercado",
            )
        refuse_auxiliary_range_codes(id_map.hydro_codes, path="dadger.rvN", field="UH")
        return id_map

    def with_case_ids(self, case_ids: CaseIds) -> DecompIdMap:
        """The map of the same entities, answering the ids *case_ids* gives them."""
        return replace(self, case_ids=case_ids)

    @property
    def operated_hydro_codes(self) -> tuple[int, ...]:
        """The hydro codes DECOMP operates: every hydro code but the dormant ones."""
        dormant = set(self.dormant_hydro_codes)
        return tuple(code for code in self.hydro_codes if code not in dormant)

    @property
    def idle_hydro_codes(self) -> tuple[int, ...]:
        """The plants DECOMP does not operate: the coupling-only and the dormant ones."""
        return tuple(sorted({*self.coupling_only_codes, *self.dormant_hydro_codes}))

    def hydro_id(self, code: int) -> int:
        """The id of a converted hydro, operated or dormant."""
        if code in self.hydro_codes:
            return self.case_ids.hydro(code)
        raise KeyError(f"unknown hydro code {code}")

    def hydro_code(self, hydro_id: int) -> int:
        """The deck code of a converted hydro id."""
        code = self.case_ids.deck_hydro(hydro_id)
        if code is not None and code in self.hydro_codes:
            return code
        raise KeyError(f"unknown hydro id {hydro_id}")

    @property
    def hydro_ids(self) -> tuple[int, ...]:
        """The id of every converted hydro, in ``hydro_codes`` order."""
        return tuple(self.hydro_id(code) for code in self.hydro_codes)

    def thermal_id(self, code: int) -> int:
        """The id of a ``CT`` thermal."""
        if code in self.thermal_codes:
            return self.case_ids.thermal(code)
        raise KeyError(f"unknown thermal code {code}")

    def thermal_code(self, thermal_id: int) -> int:
        """The deck code of a ``CT`` thermal id."""
        code = self.case_ids.deck_thermal(thermal_id)
        if code is not None and code in self.thermal_codes:
            return code
        raise KeyError(f"unknown thermal id {thermal_id}")

    @property
    def n_buses(self) -> int:
        """Total bus count, including the transhipment bus."""
        return len(self.bus_codes) + 1

    @property
    def transhipment_bus_id(self) -> int:
        """Id of the converter-created transhipment bus."""
        return self.case_ids.bus(TRANSHIPMENT_BUS_ID)

    def bus_id(self, code: int) -> int:
        """The bus id of a declared subsystem."""
        if code in self.bus_codes:
            return self.case_ids.bus(code)
        raise KeyError(f"unknown subsystem code {code}")

    @property
    def declared_bus_ids(self) -> tuple[int, ...]:
        """The bus id of every declared subsystem, in ``bus_codes`` order."""
        return tuple(self.bus_id(code) for code in self.bus_codes)

    @property
    def bus_ids(self) -> tuple[int, ...]:
        """Every bus id, ascending: the declared subsystems and the transhipment bus."""
        return tuple(sorted((*self.declared_bus_ids, self.transhipment_bus_id)))

    def bus_id_by_name(self, name: str) -> int:
        """Map a subsystem name (or the transhipment name) to its bus id."""
        stripped = name.strip()
        if stripped == TRANSHIPMENT_BUS_NAME:
            return self.transhipment_bus_id
        for code, declared in zip(self.bus_codes, self.bus_names, strict=True):
            if declared == stripped:
                return self.bus_id(code)
        raise KeyError(f"unknown subsystem name {name!r}")

    def bus_name(self, bus_id: int) -> str:
        """Return the display name of a bus id (declared or transhipment)."""
        if bus_id == self.transhipment_bus_id:
            return TRANSHIPMENT_BUS_NAME
        for code, declared in zip(self.bus_codes, self.bus_names, strict=True):
            if self.bus_id(code) == bus_id:
                return declared
        raise KeyError(f"unknown bus id {bus_id}")
