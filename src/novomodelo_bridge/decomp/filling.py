"""The dead-volume filling of a DECOMP plant that starts below its minimum storage.

Three dadger records describe it (Manual do Usuário, Versão 31):

- ``UH`` (section 3.4.6.1): field 7 (``estagio_inicio_producao``) is the stage,
  counted from 1 and inclusive, from which the plant produces; field 8
  (``volume_morto_inicial``, VMORTOINI) is the initial dead volume in hm³, and
  DECOMP then ignores field 4. A plant that enters past the horizon gives a
  stage past the last one and stays in the case without operating.
- ``VM`` (section 3.4.6.10.1): the filling rate in m³/s of each stage up to the
  plant's entry or the last stage.
- ``DF`` (section 3.4.6.10.2): the minimum compulsory outflow in m³/s of each
  stage during the filling.

:func:`read_filling` decides which path each operated ``UH`` row with a VMORTOINI
takes. The reader is pure: it logs and emits nothing, and writes nothing to the
case.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from idecomp.decomp.modelos.dadger import DF, VM

from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.core.pandas_utils import as_frame, as_int
from novomodelo_bridge.core.tolerances import relative_tolerance
from novomodelo_bridge.core.units import HM3_PER_M3S_HOUR
from novomodelo_bridge.decomp import plants
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    effective_storage_range,
    storage_envelope,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.converters.cadastro.effective import (
        EffectiveCadastro,
    )


@dataclass(frozen=True)
class FillingPlant:
    """A plant that fills its dead volume before it produces from ``entry_stage_id``.

    ``seed_hm3`` is VMORTOINI as read and ``min_storage_hm3`` the minimum the
    plant fills to. ``rates_m3s`` (``VM``) and ``bottom_outflows_m3s`` (``DF``)
    hold one value per filling stage: position i is stage i.
    """

    code: int
    seed_hm3: float
    min_storage_hm3: float
    entry_stage_id: int
    rates_m3s: tuple[float, ...]
    bottom_outflows_m3s: tuple[float, ...]


@dataclass(frozen=True)
class NonFillingPlant:
    """A VMORTOINI plant the case does not fill.

    ``storage_hm3`` is VMORTOINI clamped into the plant's stage-0 storage range.
    ``entry_stage_id`` is 0 for a plant that produces from the first stage and
    ``n_stages`` for one that enters past the case.
    """

    code: int
    dead_volume_hm3: float
    storage_hm3: float
    entry_stage_id: int


@dataclass(frozen=True)
class DeckFilling:
    """Which path each VMORTOINI plant of a deck takes, each tuple ascending by code.

    ``full`` holds the plants at or above their minimum storage; ``unconverted``
    the plants below it with no ``VM`` record or only zero rates before the entry.
    ``unused_records`` holds the ``(code, register)`` of every ``VM`` and ``DF``
    record whose plant is in neither ``plants`` nor ``unconverted``.
    """

    n_stages: int
    plants: tuple[FillingPlant, ...]
    full: tuple[NonFillingPlant, ...]
    unconverted: tuple[NonFillingPlant, ...]
    unused_records: tuple[tuple[int, str], ...]

    @property
    def past_case_codes(self) -> tuple[int, ...]:
        """The codes of the filling plants that enter at ``n_stages``."""
        return tuple(p.code for p in self.plants if p.entry_stage_id == self.n_stages)


def entry_stage_id(field_7: float | None, n_stages: int) -> int:
    """The 0-based stage a plant produces from, read from ``UH`` field 7.

    Field 7 counts from 1 and a blank reads 1. A value past the last stage gives
    ``n_stages``.
    """
    first_producing_stage = 1 if field_7 is None or pd.isna(field_7) else int(field_7)
    return max(0, min(first_producing_stage - 1, n_stages))


def _registers[T](result: object, kind: type[T]) -> list[T]:
    """The *kind* registers of an idecomp accessor, which gives none as ``None``,
    one bare and several as a list."""
    found = result if isinstance(result, list) else [result]
    return [register for register in found if isinstance(register, kind)]


def _plant_code(register: str, code: object, path: str) -> int:
    if code is None or pd.isna(code):
        raise FieldParseError(
            f"{Path(path).name} has a {register} record with no plant code;"
            " give it the code of its plant.",
            path=path,
            field=f"{register} codigo_usina",
        )
    return as_int(code)


def _by_plant(
    register: str,
    records: Iterable[tuple[object, list[float | None] | None]],
    path: str,
) -> dict[int, list[float | None]]:
    by_plant: dict[int, list[float | None]] = {}
    for raw_code, values in records:
        code = _plant_code(register, raw_code, path)
        if code in by_plant:
            raise FieldParseError(
                f"The dadger gives plant {code} more than one {register} record;"
                f" give each plant a single {register} record.",
                path=path,
                field=f"{register} codigo_usina",
            )
        by_plant[code] = values or []
    return by_plant


def _until_entry(values: Sequence[float | None], entry: int) -> tuple[float, ...]:
    """Positions 0 to *entry* - 1 of *values*; a blank or missing one reads 0.0."""
    kept = [0.0 if v is None else float(v) for v in values[:entry]]
    return tuple(kept + [0.0] * (entry - len(kept)))


def _non_filling(
    effective: EffectiveCadastro, code: int, dead_volume: float, entry: int
) -> NonFillingPlant:
    low, high = effective_storage_range(effective, code, 0)
    return NonFillingPlant(code, dead_volume, min(max(dead_volume, low), high), entry)


def _refusal(
    code: int, dead_volume: float, minimum: float, field_7: float | None, path: str
) -> FieldParseError:
    read = "blank" if field_7 is None or pd.isna(field_7) else f"{int(field_7)}"
    return FieldParseError(
        f"UH plant {code} starts at a dead volume of {dead_volume:g} hm³, below its"
        f" minimum storage of {minimum:g} hm³, so it must fill before it produces,"
        f" but UH field 7 (the first producing stage) is {read}: no stage is left"
        " to fill in. Give field 7 a stage after the first.",
        path=path,
        field="UH field 7",
    )


def read_filling(case: DecompCase, effective: EffectiveCadastro) -> DeckFilling:
    """Classify every operated ``UH`` row with a VMORTOINI, in ascending code order.

    A plant at or above its minimum storage is full. One below it fills when some
    ``VM`` rate before its entry is nonzero, and is otherwise unconverted. ``VM``
    and ``DF`` values are kept as written.

    Raises:
        FieldParseError: a plant below its minimum storage enters at stage 0, a
            plant has two ``VM`` records or two ``DF`` records, or one of them
            has no plant code.
    """
    dadger = case.dadger
    path = str(case.files.dadger)
    vm = _by_plant(
        "VM",
        ((r.codigo_usina, r.taxa_enchimento) for r in _registers(dadger.vm(), VM)),
        path,
    )
    df = _by_plant(
        "DF",
        (
            (r.codigo_usina, r.vazao_defluente_minima)
            for r in _registers(dadger.df_(), DF)
        ),
        path,
    )

    filling: list[FillingPlant] = []
    full: list[NonFillingPlant] = []
    unconverted: list[NonFillingPlant] = []
    uh = as_frame(dadger.uh(df=True))
    if uh is not None and not uh.empty:
        operated = plants.operated_uh(uh).sort_values("codigo_usina")
        rows = [
            (int(code), float(dead_volume), field_7)
            for code, dead_volume, field_7 in zip(
                operated["codigo_usina"],
                operated["volume_morto_inicial"],
                operated["estagio_inicio_producao"],
                strict=True,
            )
            if not pd.isna(dead_volume)
        ]
        minimum = {code: storage_envelope(effective, code)[0] for code, _, _ in rows}
        below = set(plants.filling_codes(uh, minimum))
        for code, dead_volume, field_7 in rows:
            entry = entry_stage_id(field_7, effective.n_stages)
            if code not in below:
                full.append(_non_filling(effective, code, dead_volume, entry))
            elif entry == 0:
                raise _refusal(code, dead_volume, minimum[code], field_7, path)
            else:
                rates = _until_entry(vm.get(code, []), entry)
                if any(rates):
                    bottom_outflows = _until_entry(df.get(code, []), entry)
                    filling.append(
                        FillingPlant(
                            code,
                            dead_volume,
                            minimum[code],
                            entry,
                            rates,
                            bottom_outflows,
                        )
                    )
                else:
                    unconverted.append(
                        _non_filling(effective, code, dead_volume, entry)
                    )

    used = {p.code for p in filling} | {p.code for p in unconverted}
    unused = sorted(
        (code, register)
        for register, records in (("DF", df), ("VM", vm))
        for code in records
        if code not in used
    )
    return DeckFilling(
        n_stages=effective.n_stages,
        plants=tuple(filling),
        full=tuple(full),
        unconverted=tuple(unconverted),
        unused_records=tuple(unused),
    )


def filling_shortfall(
    filling: DeckFilling,
    stage_hours: Sequence[float],
    *,
    names: Mapping[int, str],
    path: Path,
) -> None:
    """Refuse a filling that does not reach its minimum storage by its entry.

    A plant that enters inside the case must store its minimum storage less its
    seed by stage ``entry_stage_id``: the sum, over the stages before the entry,
    of its ``VM`` rate times the hours the stage is written with (*stage_hours*,
    one per stage, in the calendar's stage order). A plant that enters past the
    case is not checked. Called by ``convert decomp`` and by ``check decomp``,
    so both give one verdict.

    Raises:
        UnsupportedSourceError: one or more plants are short, all named in code
            order.
        ValueError: *stage_hours* is not one value per stage of *filling*.
    """
    if len(stage_hours) != filling.n_stages:
        raise ValueError(
            f"{len(stage_hours)} stage hours for a filling read over"
            f" {filling.n_stages} stages"
        )
    short: list[str] = []
    for plant in filling.plants:
        if plant.entry_stage_id >= filling.n_stages:
            continue
        required = plant.min_storage_hm3 - plant.seed_hm3
        capacity = sum(
            hours * HM3_PER_M3S_HOUR * rate
            for hours, rate in zip(
                stage_hours[: plant.entry_stage_id], plant.rates_m3s, strict=True
            )
        )
        if capacity < required - relative_tolerance(required):
            short.append(
                f"plant {plant.code} ({names[plant.code]}) starts at a dead volume"
                f" of {plant.seed_hm3:.1f} hm³ (UH field 8) and its VM rates store"
                f" {plant.seed_hm3 + capacity:.1f} hm³ by the end of stage"
                f" {plant.entry_stage_id}, {required - capacity:.1f} hm³ short of"
                f" its minimum storage of {plant.min_storage_hm3:.1f} hm³, but UH"
                f" field 7 = {plant.entry_stage_id + 1} enters it after that stage"
            )
    if short:
        # TRACKED NOVOMODELO-GAP (C54): novomodelo refuses a filling whose seed
        # plus its minimum rate over the hours before the entry falls short of
        # the minimum storage. Remove when novomodelo accepts, for an entry
        # inside the case, a filling schedule whose seed plus its rate × hours
        # falls short of the minimum storage.
        raise UnsupportedSourceError(
            f"In {path.name}, {'; '.join(short)}. novomodelo refuses a plant that"
            " enters below its minimum storage, so raise the VM rates or move"
            " UH field 7 later.",
            path=str(path),
            field="VM",
        )
