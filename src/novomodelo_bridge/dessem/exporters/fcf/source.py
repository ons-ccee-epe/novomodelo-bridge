"""The source deck a case was converted from: its revision, hydro and GNL
plants and its buses."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from novomodelo_bridge.core.case_identity import EntityNames
from novomodelo_bridge.decomp.case_identity import (
    SourceHydro,
    deck_entity_names,
    deck_hydros,
)
from novomodelo_bridge.dessem.exporters.fcf.core.mapper import SourceGnlThermal

if TYPE_CHECKING:
    from novomodelo_bridge.core.case_identity import CaseIds


@dataclass(frozen=True)
class SourceDeck:
    """A deck revision, its converted hydros keyed by novomodelo hydro id, and its GNL plants.

    *gnl_thermals* ascend by deck code and are empty when the deck commits no
    GNL dispatch. *travel_time_codes* are the plant codes of the deck's `VI`
    records, in record order, the order DECOMP numbers travel-time plants in.
    *dormant_codes* ascend and are the codes of the `UH` records marked `NW`.
    *reservoir_min_storage_hm3* holds each reservoir plant's minimum storage in
    force at each stage, in hm³, keyed by novomodelo hydro id; a run-of-river
    plant is absent. *names* holds the deck's converted hydros, `CT` thermals
    and buses under their deck codes, as `deck_entity_names` gives them.
    *bus_codes* and *bus_names* are the subsystem codes and names of the deck's
    `SB` records (names without surrounding spaces), in the order `convert
    decomp` numbers the case's buses: bus *i* of the case is the *i*-th entry.
    The transhipment bus the conversion adds last is not among them.
    """

    directory: Path
    revision: str
    hydros: Mapping[int, SourceHydro]
    gnl_thermals: tuple[SourceGnlThermal, ...]
    names: EntityNames
    travel_time_codes: tuple[int, ...] = ()
    dormant_codes: tuple[int, ...] = ()
    bus_codes: tuple[int, ...] = ()
    bus_names: tuple[str, ...] = ()
    reservoir_min_storage_hm3: Mapping[int, tuple[float, ...]] = field(
        default_factory=dict
    )

    def with_case_ids(self, case_ids: CaseIds) -> SourceDeck:
        """The deck with its hydros keyed by the ids *case_ids* gives them.

        The names stay keyed by deck code, the keys the pairing reads.
        """
        return replace(
            self,
            hydros={
                case_ids.hydro(hydro_id): hydro
                for hydro_id, hydro in self.hydros.items()
            },
            reservoir_min_storage_hm3={
                case_ids.hydro(hydro_id): storage
                for hydro_id, storage in self.reservoir_min_storage_hm3.items()
            },
        )


def read_source_deck(directory: Path) -> SourceDeck:
    """Read the revision named by *directory*'s `caso.dat`, its hydro and GNL plants.

    Hydro ids come from `DecompIdMap.hydro_id` and names from `hidr.dat`, the
    same sources `convert decomp` writes `hydros.json` from. A reservoir's
    minimum storage at each stage is its `hidr.dat` `volume_minimo` with the
    dated `AC VOLMIN` records applied; `convert decomp` writes the smallest of
    these to `hydros.json`.

    Raises:
        SourceFileError: *directory* is not a deck directory.
        FieldParseError: `hidr.dat` holds no plant or misses a converted one,
            or `dadgnl` has a malformed record.
    """
    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.converters.anticipated import read_gnl_model
    from novomodelo_bridge.decomp.converters.cadastro import (
        build_effective_cadastro,
        is_reservoir,
    )
    from novomodelo_bridge.decomp.converters.travel_time import read_travel_times

    case = DecompCase.from_directory(directory)
    hydros = deck_hydros(case)
    effective, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)
    dadgnl = case.dadgnl
    gnl_model = None if dadgnl is None else read_gnl_model(dadgnl)
    gnl_thermals = (
        ()
        if gnl_model is None
        else tuple(
            SourceGnlThermal(
                code=thermal.code,
                name=thermal.name,
                lag_months=gnl_model.nl_lag_months.get(thermal.code),
            )
            for thermal in gnl_model.thermals
        )
    )
    return SourceDeck(
        directory=directory,
        revision=case.files.revision,
        hydros=hydros,
        gnl_thermals=gnl_thermals,
        travel_time_codes=tuple(read_travel_times(case.dadger)),
        dormant_codes=case.id_map.dormant_hydro_codes,
        bus_codes=case.id_map.bus_codes,
        bus_names=tuple(name.strip() for name in case.id_map.bus_names),
        reservoir_min_storage_hm3={
            hydro_id: tuple(effective.series(plant.code, "volume_minimo"))
            for hydro_id, plant in hydros.items()
            if is_reservoir(effective, plant.code)
        },
        names=deck_entity_names(case),
    )
