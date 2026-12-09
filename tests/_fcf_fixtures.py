"""Shared synthetic builders for the boundary-cut import tests.

Every deck-independent FCF test needs the same synthetic building blocks: a
:class:`~novomodelo_bridge.decomp.fcf.cortes.CortesHeader`, per-cut
:class:`CutRow` rows stacked into a columnar
:class:`~novomodelo_bridge.decomp.fcf.cortes.BoundaryCuts`, a
:class:`~novomodelo_bridge.decomp.fcf.bootstrap.TerminalManifest` (with
correctly-shaped slot dicts), per-cut :class:`MappedRow` rows stacked into a
columnar :class:`~novomodelo_bridge.decomp.fcf.mapper.MappedCuts` (and
unstacked back by :func:`mapped_rows`), a minimal
:class:`~novomodelo_bridge.decomp.id_map.DecompIdMap`, the own-row
:class:`~novomodelo_bridge.decomp.fcf.mapper.HydroCoupling` set, a synthetic
``cortesh.dat``/``cortes.dat`` pair for the cut reader — plus, for the tier-2
round-trip, :func:`synthetic_roundtrip`, which runs
``map_boundary_cuts -> build_stage_cuts_payload -> build_metadata ->
write_boundary_checkpoint -> novomodelo.results.load_policy`` end to end.

These are plain functions, not pytest fixtures — mirrors
``tests/conftest.py``'s "plain builder functions imported by name"
convention (``make_case``, ``make_nw_files``, ``hydro_with_group``). Import
them with ``from tests._fcf_fixtures import ...``.

The module imports cleanly with novomodelo absent: every top-level import here
touches only novomodelo-free symbols (``fcf/bootstrap.py``, ``fcf/cortes.py``,
``fcf/mapper.py``, ``fcf/writer.py``, and ``id_map.py`` all import novomodelo only
inside function bodies, never at module scope). :func:`synthetic_roundtrip`
is the only function in this module that touches novomodelo, and it does so via a
call-site ``import novomodelo`` inside the function — it must only be called from
a ``@requires_novomodelo_python``-guarded test.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from novomodelo_bridge.core.policy_dates import UNDATED
from novomodelo_bridge.decomp.fcf.bootstrap import TerminalManifest
from novomodelo_bridge.decomp.fcf.cortes import BoundaryCuts, CortesHeader
from novomodelo_bridge.decomp.fcf.mapper import (
    GnlRingPlan,
    HydroCoupling,
    MappedCuts,
    map_boundary_cuts,
)
from novomodelo_bridge.decomp.fcf.writer import (
    build_metadata,
    build_stage_cuts_payload,
    write_boundary_checkpoint,
)
from novomodelo_bridge.decomp.id_map import DecompIdMap

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from inewave.newave import Cortesh

#: Fixed timestamp handed to `build_metadata`'s `created_at` — this module
#: never calls `datetime.now()` (matches `fcf/writer.py`'s own convention of
#: taking `created_at` as a caller-supplied parameter).
_CREATED_AT = "2026-08-03T00:00:00Z"


def make_cortes_header(
    plant_codes: tuple[int, ...],
    *,
    lag_maximo_gnl: int = 0,
    n_patamares: int = 3,
    submercado_codes: tuple[int, ...] = (1,),
    record_size: int = 112,
) -> CortesHeader:
    """A synthetic source header carrying only `plant_codes` meaningfully."""
    return CortesHeader(
        plant_codes=plant_codes,
        submercado_codes=submercado_codes,
        n_patamares=n_patamares,
        lag_maximo_gnl=lag_maximo_gnl,
        n_plants=len(plant_codes),
        individualized=True,
        record_size=record_size,
        last_cut_record_by_stage=(1,),
    )


@dataclass(frozen=True)
class CutRow:
    """One source cut, a row of `BoundaryCuts`; `pi_qafl` is per plant, lags 1..12."""

    cut_id: int
    iteration: int
    forward_pass_index: int
    is_active: bool
    rhs: float
    pi_varm: tuple[float, ...]
    pi_qafl: tuple[tuple[float, ...], ...]
    pi_gnl: tuple[float, ...]


def make_cut_record(
    *,
    pi_varm: tuple[float, ...],
    pi_qafl: tuple[tuple[float, ...], ...] | None = None,
    pi_gnl: tuple[float, ...] = (),
    rhs: float = 0.0,
    cut_id: int = 1,
    iteration: int = 1,
    forward_pass_index: int = 1,
    is_active: bool = True,
) -> CutRow:
    """A synthetic `CutRow`; `pi_qafl` defaults to all-zero lags."""
    n_plants = len(pi_varm)
    return CutRow(
        cut_id=cut_id,
        iteration=iteration,
        forward_pass_index=forward_pass_index,
        is_active=is_active,
        rhs=rhs,
        pi_varm=pi_varm,
        pi_qafl=(
            pi_qafl
            if pi_qafl is not None
            else tuple((0.0,) * 12 for _ in range(n_plants))
        ),
        pi_gnl=pi_gnl,
    )


def pack_boundary_cuts(
    header: CortesHeader, records: Sequence[CutRow], *, boundary_stage: int = 10
) -> BoundaryCuts:
    """Stack `records` into a `BoundaryCuts` over `header`, row `i` = `records[i]`."""
    n_cuts = len(records)
    gnl_width = len(records[0].pi_gnl) if records else 0
    return BoundaryCuts(
        header=header,
        boundary_stage=boundary_stage,
        cut_id=np.array([row.cut_id for row in records], dtype=np.int64),
        iteration=np.array([row.iteration for row in records], dtype=np.int64),
        forward_pass_index=np.array(
            [row.forward_pass_index for row in records], dtype=np.int64
        ),
        is_active=np.array([row.is_active for row in records], dtype=np.bool_),
        rhs=np.array([row.rhs for row in records], dtype=np.float64),
        pi_varm=np.array([row.pi_varm for row in records], dtype=np.float64).reshape(
            n_cuts, header.n_plants
        ),
        pi_qafl=np.array([row.pi_qafl for row in records], dtype=np.float64).reshape(
            n_cuts, header.n_plants, 12
        ),
        pi_gnl=np.array([row.pi_gnl for row in records], dtype=np.float64).reshape(
            n_cuts, gnl_width
        ),
    )


def make_boundary_cuts(
    plant_codes: tuple[int, ...],
    records: Sequence[CutRow],
    *,
    boundary_stage: int = 10,
) -> BoundaryCuts:
    """A synthetic `BoundaryCuts` over `plant_codes`."""
    return pack_boundary_cuts(
        make_cortes_header(plant_codes), records, boundary_stage=boundary_stage
    )


def _next_month_anchor(yyyymmdd: int) -> int:
    """The `YYYYMM01` of the month after `yyyymmdd`'s — a valid interval end
    strictly after any `interval_start` inside that month.

    Mirrors novomodelo's own `[stage.start_date, stage.end_date)` interval dating,
    whose exclusive `end_date` for a monthly delivery stage is the next
    month's first day.
    """
    year, month = divmod(yyyymmdd // 100, 100)
    return (
        (year + 1) * 10_000 + 101
        if month == 12
        else year * 10_000 + (month + 1) * 100 + 1
    )


def make_slot(
    entity_type: int,
    entity_id: int,
    subindex: int,
    *,
    was_active: bool = True,
    interval_start: int = UNDATED,
    interval_end: int | None = None,
) -> dict[str, object]:
    """One hand-authored terminal-manifest slot dict.

    Carries `was_active`, `interval_start`, and `interval_end` alongside the
    positional key (`entity_type`, `entity_id`, `subindex`). `interval_start`
    is the slot's delivery-stage start day, the per-slot date field the GNL
    ring placement (`fcf/mapper.py`) keys covered/non-covered lanes off.
    `interval_end` defaults to the next-month anchor when `interval_start` is
    live and left unset — novomodelo's checkpoint writer rejects a live
    `interval_start` with no paired `interval_end` — and to the sentinel
    otherwise. The default `UNDATED` is novomodelo's
    `ENTITY_SLOT_DATE_SENTINEL` for "no date" — the same value
    `write_policy_checkpoint` itself defaults to when a slot omits the key.
    """
    if interval_end is None:
        interval_end = (
            _next_month_anchor(interval_start) if interval_start != UNDATED else UNDATED
        )
    return {
        "entity_type": entity_type,
        "entity_id": entity_id,
        "subindex": subindex,
        "was_active": was_active,
        "interval_start": interval_start,
        "interval_end": interval_end,
    }


#: The absent season descriptor (novomodelo's `SEASON_CYCLE_CODE_ABSENT` == 255,
#: no seasons, no hydros) — the seasonless-study default for a synthetic
#: manifest; a seasonless loading study never fires the season gate.
_ABSENT_SEASON_MANIFEST: dict[str, object] = {
    "cycle_code": 255,
    "n_seasons": 0,
    "hydro_orders": [],
}


def make_manifest(
    slots: Sequence[dict[str, object]],
    *,
    node_id: int = 0,
    graph_stage_id: int = 10,
    priced_state_date: int = 20_261_101,
    season_manifest: dict[str, object] | None = None,
) -> TerminalManifest:
    """A synthetic terminal manifest; `state_dimension` == slot count.

    `node_id`/`graph_stage_id` default to a real single node and this
    module's own terminal-stage convention (`make_boundary_cuts`'s
    `boundary_stage` and `synthetic_roundtrip`'s `stage_id` both default to
    `10`), never the `-1` shared-pool sentinel `TerminalManifest` forbids.
    `priced_state_date` defaults to an arbitrary real `YYYYMMDD` (never the
    undated sentinel `bootstrap_terminal_manifest` rejects). `season_manifest`
    defaults to the absent descriptor (a seasonless synthetic study).
    """
    return TerminalManifest(
        entity_manifest=tuple(slots),
        state_dimension=len(slots),
        node_id=node_id,
        graph_stage_id=graph_stage_id,
        priced_state_date=priced_state_date,
        season_manifest=(
            _ABSENT_SEASON_MANIFEST if season_manifest is None else season_manifest
        ),
    )


@dataclass(frozen=True)
class MappedRow:
    """One mapped cut, a row of `MappedCuts`, its values plain Python."""

    intercept: float
    coefficients: tuple[float, ...]
    cut_id: int
    iteration: int
    forward_pass_index: int
    is_active: bool
    inflow_lag_coefficients: Mapping[int, tuple[float, ...]] = field(
        default_factory=dict
    )


def make_mapped_cut(
    *,
    coefficients: tuple[float, ...],
    intercept: float = 1.0,
    cut_id: int = 1,
    iteration: int = 1,
    forward_pass_index: int = 0,
    is_active: bool = True,
    inflow_lag_coefficients: Mapping[int, tuple[float, ...]] | None = None,
) -> MappedRow:
    """One hand-authored `MappedRow`."""
    return MappedRow(
        intercept=intercept,
        coefficients=coefficients,
        cut_id=cut_id,
        iteration=iteration,
        forward_pass_index=forward_pass_index,
        is_active=is_active,
        inflow_lag_coefficients=dict(inflow_lag_coefficients or {}),
    )


def pack_mapped_cuts(rows: Sequence[MappedRow]) -> MappedCuts:
    """Stack `rows` into a `MappedCuts`; every row carries the same lag hydros."""
    n_cuts = len(rows)
    width = len(rows[0].coefficients) if rows else 0
    hydro_ids = tuple(rows[0].inflow_lag_coefficients) if rows else ()
    if any(tuple(row.inflow_lag_coefficients) != hydro_ids for row in rows):
        raise ValueError("every MappedRow must carry the same inflow-lag hydros")
    return MappedCuts(
        intercept=np.array([row.intercept for row in rows], dtype=np.float64),
        coefficients=np.array(
            [row.coefficients for row in rows], dtype=np.float64
        ).reshape(n_cuts, width),
        cut_id=np.array([row.cut_id for row in rows], dtype=np.int64),
        iteration=np.array([row.iteration for row in rows], dtype=np.int64),
        forward_pass_index=np.array(
            [row.forward_pass_index for row in rows], dtype=np.int64
        ),
        is_active=np.array([row.is_active for row in rows], dtype=np.bool_),
        inflow_lag_coefficients={
            hydro_id: np.array(
                [row.inflow_lag_coefficients[hydro_id] for row in rows],
                dtype=np.float64,
            )
            for hydro_id in hydro_ids
        },
    )


def mapped_rows(cuts: MappedCuts) -> tuple[MappedRow, ...]:
    """Unstack `cuts` into one `MappedRow` per cut, exact values as Python floats."""
    lags = {
        hydro_id: block.tolist()
        for hydro_id, block in cuts.inflow_lag_coefficients.items()
    }
    return tuple(
        MappedRow(
            intercept=intercept,
            coefficients=tuple(coefficients),
            cut_id=cut_id,
            iteration=iteration,
            forward_pass_index=forward_pass_index,
            is_active=is_active,
            inflow_lag_coefficients={
                hydro_id: tuple(block[index]) for hydro_id, block in lags.items()
            },
        )
        for index, (
            intercept,
            coefficients,
            cut_id,
            iteration,
            forward_pass_index,
            is_active,
        ) in enumerate(
            zip(
                cuts.intercept.tolist(),
                cuts.coefficients.tolist(),
                cuts.cut_id.tolist(),
                cuts.iteration.tolist(),
                cuts.forward_pass_index.tolist(),
                cuts.is_active.tolist(),
                strict=True,
            )
        )
    )


def make_id_map(
    hydro_codes: tuple[int, ...],
    *,
    bus_codes: tuple[int, ...] = (1,),
    bus_names: tuple[str, ...] = ("SE",),
) -> DecompIdMap:
    """A minimal `DecompIdMap` carrying only the hydro-code join surface."""
    return DecompIdMap(
        bus_codes=bus_codes, bus_names=bus_names, hydro_codes=hydro_codes
    )


def make_couplings(
    cuts: BoundaryCuts,
    id_map: DecompIdMap,
    *,
    storage_floor_hm3: float | None = 0.0,
) -> tuple[HydroCoupling, ...]:
    """Each hydro whose code has a cut row takes that row, all with one floor.

    The default floor ``0.0`` makes every taker a reservoir priced on its total
    volume, so the storage coefficient is the scaled ``pi_varm`` and the
    intercept takes no floor fold.
    """
    row_of = {code: index for index, code in enumerate(cuts.header.plant_codes)}
    return tuple(
        HydroCoupling(hydro_id, row_of[code], storage_floor_hm3)
        for hydro_id, code in enumerate(id_map.hydro_codes)
        if code in row_of
    )


def synthetic_roundtrip(
    boundary_dir: Path,
    cuts: BoundaryCuts,
    manifest: TerminalManifest,
    id_map: DecompIdMap,
    *,
    stage_id: int = 10,
    cost_scale_factor: float = 1.0,
    couplings: Sequence[HydroCoupling] | None = None,
    gnl_plan: GnlRingPlan | None = None,
    inflow_lag_depth: int = 0,
) -> dict[str, Any]:
    """Map, write, and reload a synthetic boundary checkpoint; no deck, no
    novomodelo binary.

    Runs `map_boundary_cuts -> build_stage_cuts_payload -> build_metadata ->
    write_boundary_checkpoint -> novomodelo.results.load_policy` against
    `boundary_dir` and returns the reloaded policy dict verbatim. `couplings`
    defaults to :func:`make_couplings`. `inflow_lag_depth` is forwarded to the
    mapper and the writer, which reserves that many ``HydroInflowLag`` slots a
    manifest lacks. `novomodelo` is imported inside the body, so only call this
    from a `@requires_novomodelo_python`-guarded test.
    """
    import novomodelo

    mapping = map_boundary_cuts(
        cuts,
        manifest,
        make_couplings(cuts, id_map) if couplings is None else couplings,
        inflow_lag_depth=inflow_lag_depth,
        gnl_plan=gnl_plan,
    )
    stage_cuts_payload = build_stage_cuts_payload(
        mapping,
        manifest,
        stage_id=stage_id,
        cost_scale_factor=cost_scale_factor,
        node_id=manifest.node_id,
        graph_stage_id=manifest.graph_stage_id,
        priced_state_date=manifest.priced_state_date,
    )
    completed_iterations = int(mapping.cuts.iteration.max()) if len(mapping.cuts) else 0
    metadata = build_metadata(
        num_stages=1,
        cost_scale_factor=cost_scale_factor,
        completed_iterations=completed_iterations,
        final_lower_bound=0.0,
        max_iterations=completed_iterations,
        forward_passes=0,
        warm_start_cuts=0,
        rng_seed=0,
        created_at=_CREATED_AT,
        season_manifest=manifest.season_manifest,
    )
    write_boundary_checkpoint(
        boundary_dir, stage_cuts_payload, metadata, inflow_lag_depth=inflow_lag_depth
    )

    return novomodelo.results.load_policy(
        boundary_dir.parent, policy_subdir=boundary_dir.name
    )


def cortes_coefficient_count(
    n_plants: int, *, gnl_width: int = 0, extra_coefficients: int = 0
) -> int:
    """The float64 slots of one individualized cut record.

    ``rhs · PIGTAD(gnl_width) · reserved · PIVARM · PIAFL(12 per plant) ·
    unnamed(extra_coefficients) · PIMX_SAR``, the source model's layout.
    """
    return 2 + gnl_width + n_plants * (2 + 12) + extra_coefficients


class _FakeCortesh:
    """The ``Cortesh`` surface the cut reader reads, typed as the header is."""

    def __init__(self, ordem_maxima_parp: int, **fields: object) -> None:
        self.__dict__.update(fields)
        self._ordem_maxima_parp = ordem_maxima_parp

    def ordem_maxima_parp(self) -> np.int32:
        return np.int32(self._ordem_maxima_parp)


def make_fake_cortesh(
    plant_codes: Sequence[int],
    *,
    stage_heads: Mapping[int, int],
    numero_submercados: int = 1,
    numero_patamares: int = 3,
    lag_maximo_gnl: int = 0,
    ordem_maxima_parp: int = 12,
    record_size: int | None = None,
    indice_usina: Sequence[int] | None = None,
    ficticia: Sequence[int] | None = None,
    ano_inicio_estudo: int = 2024,
) -> Cortesh:
    """A synthetic ``cortesh.dat`` header for a cut file built by ``write_cortes``.

    ``plant_codes`` is ``dados_uhes`` in row order; ``indice_usina`` defaults
    to ``1..N`` and ``ficticia`` to none. ``stage_heads`` maps each study
    stage to its chain head. ``record_size`` defaults to the layout's own size
    for the non-fictitious plants. The record size, the chain heads and the
    study year are numpy ``int32``, as ``Cortesh.read`` returns them.
    """
    flags = list(ficticia) if ficticia is not None else [0] * len(plant_codes)
    n_plants = len(plant_codes) - sum(flags)
    if record_size is None:
        gnl_width = numero_submercados * numero_patamares * lag_maximo_gnl
        record_size = 16 + 8 * (2 + gnl_width + n_plants * (2 + ordem_maxima_parp))
    return cast(
        "Cortesh",
        _FakeCortesh(
            ordem_maxima_parp,
            tipo_agregacao_caso=1,
            numero_maximo_uhes=len(plant_codes),
            dados_uhes=pd.DataFrame(
                {
                    "codigo_usina": list(plant_codes),
                    "indice_usina": (
                        list(indice_usina)
                        if indice_usina is not None
                        else list(range(1, len(plant_codes) + 1))
                    ),
                    "ficticia": flags,
                }
            ),
            dados_submercados=pd.DataFrame(
                {"codigo_submercado": list(range(1, numero_submercados + 1))}
            ),
            numero_submercados=numero_submercados,
            numero_patamares=numero_patamares,
            lag_maximo_gnl=lag_maximo_gnl,
            tamanho_registro_individualizado=np.int32(record_size),
            estagio_individualizado_inicial=1,
            estagio_individualizado_final=120,
            ultimo_registro_cortes_estagio=pd.DataFrame(
                {
                    "tipo_estagio": ["estudo"] * len(stage_heads),
                    "estagio": list(stage_heads),
                    "indice_ultimo_corte": np.array(
                        list(stage_heads.values()), dtype=np.int32
                    ),
                }
            ),
            ano_inicio_estudo=np.int32(ano_inicio_estudo),
            mes_inicio_estudo=np.int32(1),
        ),
    )


def cut_coefficients(
    n_coefficients: int,
    *,
    rhs: float,
    pi_gnl: Sequence[float] = (),
    pi_varm: Sequence[float] = (),
    pi_qafl: Sequence[Sequence[float]] = (),
    pi_mx_sar: Sequence[float] = (),
) -> list[float]:
    """One record's float64 block, ``pi_qafl`` plant-major and ``pi_mx_sar`` at
    the tail; the reserved slot and any unnamed slot stay ``0.0``."""
    values = [0.0] * n_coefficients
    values[0] = rhs
    values[1 : 1 + len(pi_gnl)] = pi_gnl
    varm_start = 2 + len(pi_gnl)
    values[varm_start : varm_start + len(pi_varm)] = pi_varm
    qafl = [value for lags in pi_qafl for value in lags]
    qafl_start = varm_start + len(pi_varm)
    values[qafl_start : qafl_start + len(qafl)] = qafl
    if pi_mx_sar:
        values[-len(pi_mx_sar) :] = pi_mx_sar
    return values


def encode_cut_record(
    record_size: int,
    *,
    pointer: int,
    coefficients: Sequence[float],
    iteration: int = 1,
    forward_pass_index: int = 1,
    deactivation: int = 0,
) -> bytes:
    """One cut record: the int32 prefix, then ``coefficients`` zero-padded.

    ``pointer`` is the 1-based position of the stage's previous record, ``0``
    at the chain's tail.
    """
    n_coefficients = (record_size - 16) // 8
    padded = [*coefficients, *([0.0] * (n_coefficients - len(coefficients)))]
    return struct.pack(
        f"<4i{n_coefficients}d",
        pointer,
        iteration,
        forward_pass_index,
        deactivation,
        *padded,
    )


def write_cortes(
    path: Path, records: Mapping[int, bytes], *, record_size: int, n_positions: int
) -> None:
    """Write each record at its 1-based position into an ``n_positions`` file.

    Every other position is a hole of zeros, so a file with few records past a
    large offset stays sparse.
    """
    with path.open("wb") as stream:
        for position, record in sorted(records.items()):
            stream.seek((position - 1) * record_size)
            stream.write(record)
        stream.truncate(n_positions * record_size)


def consolidated_records(
    stage_sequence: Sequence[int],
    record_size: int,
    coefficients_of: Callable[[int, int], Sequence[float]],
    *,
    first_position: int = 1,
) -> tuple[dict[int, bytes], dict[int, int]]:
    """The records of a consolidated archive whose stage chains interleave.

    One record per ``stage_sequence`` entry, from ``first_position`` on; the
    ``k``-th record of a stage (oldest first, from 0) carries
    ``coefficients_of(stage, k)`` and iteration ``k + 1`` and points at the
    stage's previous record. Returns the records by position and each stage's
    chain head.
    """
    records: dict[int, bytes] = {}
    heads: dict[int, int] = {}
    counts: dict[int, int] = {}
    for offset, stage in enumerate(stage_sequence):
        position = first_position + offset
        k = counts.get(stage, 0)
        records[position] = encode_cut_record(
            record_size,
            pointer=heads.get(stage, 0),
            coefficients=coefficients_of(stage, k),
            iteration=k + 1,
        )
        heads[stage] = position
        counts[stage] = k + 1
    return records, heads
