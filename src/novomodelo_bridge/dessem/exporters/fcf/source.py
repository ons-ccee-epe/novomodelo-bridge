"""The source deck a case was converted from: its revision, hydro and GNL
plants, its buses and the patamar durations of its boundary cuts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from novomodelo_bridge.core.case_identity import EntityNames
from novomodelo_bridge.core.errors import FieldParseError, SourceFileError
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
    *patamar_fractions* holds the patamar duration shares of each calendar
    `(year, month)` in the deck's `cortesh.dat`; it is empty for a deck with
    no GNL plant, whose `cortesh.dat` is not read.
    """

    directory: Path
    revision: str
    hydros: Mapping[int, SourceHydro]
    gnl_thermals: tuple[SourceGnlThermal, ...]
    names: EntityNames
    travel_time_codes: tuple[int, ...] = ()
    dormant_codes: tuple[int, ...] = ()
    reservoir_min_storage_hm3: Mapping[int, tuple[float, ...]] = field(
        default_factory=dict
    )
    patamar_fractions: Mapping[tuple[int, int], tuple[float, ...]] = field(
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

    A deck with GNL plants must hold the `cortesh.dat` its `FC NEWV21` record
    names: its patamar durations give the load-block hours of the months after
    the study.

    Raises:
        SourceFileError: *directory* is not a deck directory, or the deck has
            GNL plants and no `cortesh.dat`.
        FieldParseError: `hidr.dat` holds no plant or misses a converted one,
            `dadgnl` has a malformed record, or `cortesh.dat` cannot be read.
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
        reservoir_min_storage_hm3={
            hydro_id: tuple(effective.series(plant.code, "volume_minimo"))
            for hydro_id, plant in hydros.items()
            if is_reservoir(effective, plant.code)
        },
        names=deck_entity_names(case),
        patamar_fractions=_patamar_fractions(case.files.cortesh, directory)
        if gnl_thermals
        else {},
    )


def _patamar_fractions(
    cortesh: Path | None, directory: Path
) -> dict[tuple[int, int], tuple[float, ...]]:
    """The patamar duration shares per calendar month of the deck's `cortesh.dat`.

    Raises:
        SourceFileError: the deck holds no `cortesh.dat`.
        FieldParseError: `cortesh.dat` cannot be read.
    """
    from novomodelo_bridge.decomp.fcf.cortes import patamar_fractions_at

    # inewave's Cortesh reader raises a bare ValueError on a short or foreign file.
    try:
        fractions = patamar_fractions_at(cortesh)
    except ValueError as exc:
        raise FieldParseError(
            f"cortesh.dat cannot be read as a NEWAVE cut header: {exc}.",
            path=str(cortesh),
        ) from exc
    if fractions is None:
        raise SourceFileError(
            "The DECOMP deck has GNL plants but no cortesh.dat, the header of "
            "the NEWAVE cuts its dadger FC NEWV21 record names. Its patamar "
            "durations split the hours of the months after the study that "
            "mapcut and infofcf.dat carry. Put cortesh.dat where that record "
            "points, relative to the deck folder.",
            path=str(directory),
            field="FC NEWV21",
        )
    return fractions
