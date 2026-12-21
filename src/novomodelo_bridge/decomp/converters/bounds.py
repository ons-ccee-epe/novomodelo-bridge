"""Minimum-outflow bounds for DECOMP-like decks (``RQ`` defaults).

Semantics pinned against the reference manual (§4.5.11):

- the default minimum defluence is zero;
- ``RQ`` supplies, per REE, per-stage percentages of the registry's
  historical minimum flow (``vazao_minima_historica`` — *not* the
  long-term mean), after ``AC VAZMIN`` overrides patch that registry field.
  One percentage per study stage (``vazao_1`` → stage 0, ``vazao_2`` →
  stage 1, …); a blank stage, or one past the record, reads the manual's
  80 % default;
- a ``UH``-declared minimum has priority over ``RQ`` and is fixed for all
  stages;
- a plant with an explicit defluence window in the flow-constraint family
  (``HQ``/``LQ``/``CQ`` on QDEF) **co-applies** that window with its
  ``RQ``/``UH`` default rather than either one replacing the other: both
  constraints hold on the same ``(hydro, stage, block)`` cell, so this module
  emits the ``RQ``/``UH`` contribution unconditionally, and the accumulator (``bounds_accumulator.resolve`` /
  :func:`~novomodelo_bridge.decomp.bounds_accumulator.intersect`) composes it
  with the RHQ ``QDEF``-derived ``outflow`` contribution
  (``single_term_bounds.single_term_bound_contributions``) via
  max-of-lowers/min-of-uppers — the tighter side of each source wins, never
  one source displacing the other. Skipping the ``RQ``/``UH`` contribution for
  a plant with a ``CQ`` ``QDEF`` window would encode the wrong "the window
  replaces the default" reading of the reference manual;
- the ``RQ``/``UH`` minimum-outflow default is released for a run-of-river
  plant from the cascade headwater down to — but excluding — the first
  reservoir, to avoid infeasibility on a stage/scenario with zero inflow.
  Such a plant
  (:func:`~novomodelo_bridge.decomp.converters.cadastro.unregulated_runofriver_codes`)
  contributes no ``outflow`` floor here (neither RQ nor UH). An explicit RHQ
  ``QDEF`` window is a user-declared constraint and is **not** released — it
  still lowers to its ``outflow`` bound in ``single_term_bounds``.

Both emitters here return :class:`~novomodelo_bridge.decomp.bounds_accumulator.
BoundContribution` lists — the accumulator, not this module, resolves
per-cell collisions and fans them into the novomodelo bound parquet rows.

The ``RQ``/``UH`` minimum-outflow floor is a stage-level value
(``block_id = None``) that holds across every block. ``block_id`` on the
``outflow`` axis is materialised by a per-patamar ``LU``/``LQ`` window
(``single_term_bounds``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa

from novomodelo_bridge.core.diagnostics import Diagnostic
from novomodelo_bridge.core.diversion import (
    OutflowFloor,
    canal_plant_outflow_floor_diagnostic,
)
from novomodelo_bridge.core.pandas_utils import as_frame
from novomodelo_bridge.core.tolerances import floats_differ
from novomodelo_bridge.decomp import plants
from novomodelo_bridge.decomp.bounds_accumulator import (
    BoundContribution,
    bound_source_label,
)
from novomodelo_bridge.decomp.converters.cadastro import (
    declared_storage_range,
    effective_storage_range,
    is_reservoir,
    storage_envelope,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.converters.cadastro import EffectiveCadastro
    from novomodelo_bridge.decomp.filling import DeckFilling
    from novomodelo_bridge.decomp.id_map import DecompIdMap

# DECOMP user manual, section 3.4.6.14 (RQ): "Valor default = 80%"; a stage the
# record leaves blank or does not reach reads it, not 0 % and not the last
# declared percentage.
_RQ_DEFAULT_PERCENT = 80.0


def convert_hydro_bounds(
    case: DecompCase,
    id_map: DecompIdMap,
    *,
    effective: EffectiveCadastro,
    unregulated_codes: set[int] | None = None,
) -> list[BoundContribution]:
    """Minimum-outflow contributions from the ``RQ``/``UH`` defaults.

    A ``UH``-declared plant contributes a constant stage-level
    (``block_id = None``) value every stage. An ``RQ``-derived plant
    contributes one stage-level (``block_id = None``) value per stage — the
    REE's per-stage percentage (``vazao_1`` → stage 0, …; a blank stage, or
    one past the record, reads the manual's 80 % default) times the
    plant's effective ``vazao_minima_historica`` for that stage. A plant
    with an explicit ``QDEF`` flow window still contributes its RQ/UH value
    here; the accumulator co-applies it with that window's own contribution
    (``single_term_bounds``) via max-of-lowers/min-of-uppers rather than
    either one replacing the other. Any stage whose effective floor is
    non-positive (or ``NaN``) emits no contribution.

    *unregulated_codes* (see
    :func:`~novomodelo_bridge.decomp.converters.cadastro.unregulated_runofriver_codes`)
    is the set of run-of-river plant codes whose minimum-outflow floor is
    released: a plant in it contributes no ``outflow`` floor here at all, RQ
    or UH alike.
    """
    unregulated_codes = unregulated_codes or set()
    calendar = case.calendar
    dadger = case.dadger
    rq = as_frame(dadger.rq(df=True))
    if rq is None or rq.empty:
        return []

    uh = as_frame(dadger.uh(df=True))
    if uh is None:
        return []
    operated = plants.operated_uh(uh)
    ree_by_code: dict[int, int] = {}
    uh_declared: dict[int, float] = {}
    for _, row in operated.iterrows():
        code = int(row["codigo_usina"])
        ree_by_code[code] = int(row["codigo_ree"])
        declared = row.get("vazao_defluente_minima")
        if declared is not None and not pd.isna(declared):
            uh_declared[code] = float(declared)

    # ``pct_by_ree[ree][stage]`` is the REE's percentage of the historical
    # minimum flow at that stage (``vazao_1`` → stage 0, ``vazao_2`` → stage 1,
    # …); a blank (NaN) field has no entry, so it keeps its own stage.
    pct_by_ree: dict[int, dict[int, float]] = {}
    for _, row in rq.iterrows():
        ree_pct_by_stage: dict[int, float] = {}
        k = 1
        while f"vazao_{k}" in rq.columns:
            value = row[f"vazao_{k}"]
            if not pd.isna(value):
                ree_pct_by_stage[k - 1] = float(value)
            k += 1
        pct_by_ree[int(row["codigo_ree"])] = ree_pct_by_stage

    contributions: list[BoundContribution] = []
    for code in id_map.operated_hydro_codes:
        # A run-of-river plant above the first cascade reservoir has its
        # minimum-outflow restriction released — no RQ/UH floor.
        if code in unregulated_codes:
            continue
        # ``per_stage[stage.index]`` is the effective minimum-outflow floor
        # (m3/s) for this plant at that stage — a UH-declared constant, or
        # the RQ per-stage percentage times the effective historical minimum.
        if code in uh_declared:
            per_stage = [uh_declared[code]] * len(calendar)
            contributor = "UH"
        else:
            ree = ree_by_code.get(code)
            if ree is None or ree not in pct_by_ree or code not in effective.base.index:
                continue
            pct_by_stage = pct_by_ree[ree]
            per_stage = []
            for stage in calendar:
                pct = pct_by_stage.get(stage.index, _RQ_DEFAULT_PERCENT)
                base = effective.value(code, "vazao_minima_historica", stage.index)
                per_stage.append(pct / 100.0 * base)
            contributor = "RQ"

        hydro_id = id_map.hydro_id(code)
        for stage in calendar:
            value = per_stage[stage.index]
            if pd.isna(value) or value <= 0.0:
                continue
            contributions.append(
                BoundContribution(
                    family="hydro",
                    entity_id=hydro_id,
                    stage_id=stage.index,
                    block_id=None,
                    axis="outflow",
                    lower=value,
                    upper=None,
                    contributor=contributor,
                )
            )

    return contributions


def canal_plant_floor_finding(
    contributions: Iterable[BoundContribution],
    effective: EffectiveCadastro,
    id_map: DecompIdMap,
) -> Diagnostic | None:
    """The WARNING for the canal plants whose deck sets a positive minimum
    outflow, or ``None`` when there is none.

    A canal plant is a plant of the case whose ``AC DESVIO`` or ``hidr.dat``
    diversion, at its first stage with one, targets another plant of the case.
    Its floors are the positive ``outflow`` lower bounds in *contributions*, each
    named by the deck record behind it (``UH``, ``RQ`` or ``RHQ <n>``).
    """
    in_case = set(id_map.hydro_codes)
    channels: dict[int, int] = {}
    for code, per_stage in effective.diversions.items():
        channel = next((c for c in per_stage if c is not None), None)
        if code in in_case and channel is not None and channel.downstream in in_case:
            channels[code] = channel.downstream
    floors = [
        OutflowFloor(
            id_map.hydro_code(c.entity_id),
            c.lower,
            bound_source_label(c.contributor),
        )
        for c in contributions
        if c.family == "hydro"
        and c.axis == "outflow"
        and c.lower is not None
        and c.lower > 0.0
        and id_map.hydro_code(c.entity_id) in channels
    ]
    return canal_plant_outflow_floor_diagnostic(
        channels, floors, effective.plant_names()
    )


def convert_storage_bounds(
    case: DecompCase,
    id_map: DecompIdMap,
    *,
    effective: EffectiveCadastro,
) -> list[BoundContribution]:
    """Per-stage storage contributions: declared-range overrides and storage locks.

    A stage of an operated hydro *code* whose effective range
    (:func:`~novomodelo_bridge.decomp.converters.cadastro.effective_storage_range`)
    differs (past float noise) from the range the entity ``reservoir`` block
    declares
    (:func:`~novomodelo_bridge.decomp.converters.cadastro.declared_storage_range`)
    contributes a stage-level (``block_id = None``) override; a stage equal to
    it contributes nothing and simply inherits it. Outside
    ``effective.stage_level_codes`` that range is the plant's
    :func:`~novomodelo_bridge.decomp.converters.cadastro.storage_envelope`, so a
    plant with no temporal ``VOLMIN``/``VOLMAX`` override contributes nothing
    at all — and neither does such a run-of-river (``D``) plant, whose
    per-stage range is already the same single-point collapse as its envelope.
    A reservoir in ``stage_level_codes`` is held the same way at each stage's
    effective range: ``(X, X)`` where ``AC VOLMIN = VOLMAX`` sets the level X,
    its operating range at any other stage. Storage is a stage-level axis
    (``block_eligible=False``), so no ``block_id`` is ever emitted here.

    A run-of-river plant in ``stage_level_codes`` instead contributes a
    ``storage-lock`` with both sides at ``volume_referencia`` at every stage,
    whatever its declared range: the lock holds its storage, while the wide
    declared range only bounds the FPHA fitting window.

    Raises:
        FieldParseError: as
            :func:`~novomodelo_bridge.decomp.converters.cadastro.declared_storage_range`.
        ValueError: as
            :func:`~novomodelo_bridge.decomp.converters.cadastro.declared_storage_range`.
    """
    calendar = case.calendar
    contributions: list[BoundContribution] = []
    for code in id_map.operated_hydro_codes:
        hydro_id = id_map.hydro_id(code)
        if code in effective.stage_level_codes and not is_reservoir(effective, code):
            vol_ref = float(effective.base.loc[code, "volume_referencia"])
            contributions.extend(
                BoundContribution(
                    family="hydro",
                    entity_id=hydro_id,
                    stage_id=stage_index,
                    block_id=None,
                    axis="storage",
                    lower=vol_ref,
                    upper=vol_ref,
                    contributor="storage-lock",
                )
                for stage_index in range(len(calendar))
            )
            continue
        env_min, env_max = declared_storage_range(effective, code)
        for stage_index in range(len(calendar)):
            vmin, vmax = effective_storage_range(effective, code, stage_index)
            if not (floats_differ(vmin, env_min) or floats_differ(vmax, env_max)):
                continue
            contributions.append(
                BoundContribution(
                    family="hydro",
                    entity_id=hydro_id,
                    stage_id=stage_index,
                    block_id=None,
                    axis="storage",
                    lower=vmin,
                    upper=vmax,
                    contributor="storage-envelope",
                )
            )

    return contributions


def convert_volume_espera_bounds(
    case: DecompCase,
    id_map: DecompIdMap,
    *,
    effective: EffectiveCadastro,
) -> list[BoundContribution]:
    """Per-stage max-storage contributions from the ``VE`` (volume de espera).

    The ``VE`` register (manual §3.4.6.15) declares a flood-control storage
    ceiling for a hydro *with reservoir*, as a percentage of the plant's
    **useful** volume for each of the study's ``N`` stages (``volume_k`` →
    stage ``k − 1``). It is a **hard** maximum-storage limit — the register
    carries no penalty field — so the reservoir may not fill above it, which
    forces releases during the flood season (verified: DECOMP pins ITAPARICA
    at its 55.1 % VE ceiling every flood-season stage). novomodelo has no other
    input for it, so it is emitted here as a per-stage ``max_storage_hm3``
    upper bound in absolute hm³ (``env_min + VE% · (env_max − env_min)``, the
    same ``volume útil`` base the source reports storage against), one-sided
    (no lower — the floor stays the plant's own), and composed by the
    accumulator's min-of-uppers so it only ever tightens the declared
    reservoir ceiling.

    A stage the record leaves blank, or does not reach, reads 0 % (the manual
    gives no default): a ceiling at the envelope minimum.

    Sparse by construction: a stage whose VE ceiling is not strictly below the
    plant's storage envelope max (a ``VE = 100 %`` no-op) contributes nothing,
    and neither does a plant absent from the register or without a
    useful-volume reservoir.
    """
    calendar = case.calendar
    ve = as_frame(case.dadger.ve(df=True))
    if ve is None or ve.empty:
        return []

    operated = set(id_map.operated_hydro_codes)
    n_stages = len(calendar)

    contributions: list[BoundContribution] = []
    for _, row in ve.iterrows():
        code = int(row["codigo_usina"])
        if code not in operated:
            continue
        env_min, env_max = storage_envelope(effective, code)
        useful = env_max - env_min
        if useful <= 0.0:
            continue
        hydro_id = id_map.hydro_id(code)
        for stage_index in range(n_stages):
            pct = row.get(f"volume_{stage_index + 1}")
            if pd.isna(pct):
                pct = 0.0
            ceiling = env_min + float(pct) / 100.0 * useful
            # Only tightens: a VE ≥ the envelope max is a no-op, and the
            # bound must never *raise* the declared ceiling.
            if ceiling >= env_max or not floats_differ(ceiling, env_max):
                continue
            contributions.append(
                BoundContribution(
                    family="hydro",
                    entity_id=hydro_id,
                    stage_id=stage_index,
                    block_id=None,
                    axis="storage",
                    lower=None,
                    upper=ceiling,
                    contributor="VE",
                )
            )

    return contributions


def convert_spillage_upper_bounds(
    declared_ceilings: Mapping[int, float],
    other_contributions: Sequence[BoundContribution],
) -> list[BoundContribution]:
    """One-sided, stage-level ``spillage`` ceiling (m³/s) from ``UH`` field 9,
    emitted only where it must intersect another spillage contributor.

    The finite ceiling already lives on the hydro entity in ``hydros.json``,
    but a ``hydro_bounds`` spillage row replaces that entity value on its
    cell. One base ``UH_vert`` contribution is therefore emitted for each
    ``(hydro, stage)`` that *other_contributions* already bound on the
    ``spillage`` axis (at any block), so the resolved row keeps the tighter of
    the two. A cell the ``UH`` ceiling alone bounds emits nothing.

    *declared_ceilings* maps a novomodelo hydro id to its ``hydros.json``
    ``max_spillage_m3s``.
    """
    shared = {
        (c.entity_id, c.stage_id)
        for c in other_contributions
        if c.family == "hydro"
        and c.axis == "spillage"
        and c.entity_id in declared_ceilings
    }
    return [
        BoundContribution(
            family="hydro",
            entity_id=entity_id,
            stage_id=stage_id,
            block_id=None,
            axis="spillage",
            lower=None,
            upper=declared_ceilings[entity_id],
            contributor="UH_vert",
        )
        for entity_id, stage_id in sorted(shared)
    ]


#: novomodelo ``hydro_bounds`` column for a consumptive water withdrawal, in m³/s
#: (positive = water removed from the plant's balance). The DECOMP ``TI``
#: irrigation rate and the source model's ``dsvagua`` file both land here.
_WATER_WITHDRAWAL_SCHEMA = pa.schema(
    [
        pa.field("hydro_id", pa.int32()),
        pa.field("stage_id", pa.int32()),
        pa.field("water_withdrawal_m3s", pa.float64()),
    ]
)


def convert_irrigation_withdrawal(
    case: DecompCase,
    id_map: DecompIdMap,
) -> pa.Table | None:
    """Per-(hydro, stage) consumptive irrigation withdrawal from the ``TI`` register.

    The ``TI`` register (*taxas de irrigação por UHE*) declares the water a hydro
    loses to irrigation, one rate (m³/s) per study stage (``taxa_k`` → stage
    ``k − 1``). It is a **consumptive** withdrawal — the water leaves the river
    and is unavailable for generation downstream — so it maps 1:1 to novomodelo's
    ``hydro_bounds`` ``water_withdrawal_m3s`` column, the DECOMP counterpart of
    the source model's ``dsvagua`` water-withdrawal file
    (:func:`novomodelo_bridge.newave.converters.hydro.convert_water_withdrawal`). Omitting it
    leaves that flow in the balance, so novomodelo turbines it and over-generates.

    The ``TI`` rate is already a positive withdrawal, matching novomodelo's positive
    ``water_withdrawal_m3s`` convention (no sign flip — unlike the source model's
    negative-``valor`` ``dsvagua`` convention). A stage the record leaves blank,
    or does not reach, reads 0 m³/s (the manual gives no default), like a zero
    rate: a ``(hydro, stage)`` with no withdrawal contributes no row.

    Returns the table sorted by ``(hydro_id, stage_id)`` with schema
    ``(hydro_id: int32, stage_id: int32, water_withdrawal_m3s: float64)``, or
    ``None`` when the deck carries no ``TI`` register or no operated plant
    withdraws (so the pipeline leaves ``hydro_bounds`` unchanged).
    """
    calendar = case.calendar
    ti = as_frame(case.dadger.ti(df=True))
    if ti is None or ti.empty:
        return None

    operated = set(id_map.operated_hydro_codes)
    n_stages = len(calendar)

    rows_hydro: list[int] = []
    rows_stage: list[int] = []
    rows_value: list[float] = []
    for _, row in ti.iterrows():
        code = int(row["codigo_usina"])
        if code not in operated:
            continue
        hydro_id = id_map.hydro_id(code)
        for stage_index in range(n_stages):
            value = row.get(f"taxa_{stage_index + 1}")
            if pd.isna(value) or float(value) == 0.0:
                continue
            rows_hydro.append(hydro_id)
            rows_stage.append(stage_index)
            rows_value.append(float(value))

    if not rows_hydro:
        return None

    order = sorted(range(len(rows_hydro)), key=lambda i: (rows_hydro[i], rows_stage[i]))
    return pa.table(
        {
            "hydro_id": pa.array([rows_hydro[i] for i in order], type=pa.int32()),
            "stage_id": pa.array([rows_stage[i] for i in order], type=pa.int32()),
            "water_withdrawal_m3s": pa.array(
                [rows_value[i] for i in order], type=pa.float64()
            ),
        },
        schema=_WATER_WITHDRAWAL_SCHEMA,
    )


def convert_filling_rates(
    filling: DeckFilling | None,
    id_map: DecompIdMap,
) -> list[BoundContribution]:
    """Stage-level ``filling`` rate (m³/s) of each filling plant from ``VM``.

    One contribution per plant and stage before its entry, ascending by hydro
    id then stage. A stage whose rate is 0.0 still contributes it, so every
    filling stage carries a value.
    """
    if filling is None:
        return []
    return [
        BoundContribution(
            family="hydro",
            entity_id=id_map.hydro_id(plant.code),
            stage_id=stage_id,
            block_id=None,
            axis="filling",
            lower=rate,
            upper=None,
            contributor="VM",
        )
        for plant in filling.plants
        for stage_id, rate in enumerate(plant.rates_m3s)
    ]


def convert_filling_bottom_outflows(
    filling: DeckFilling | None,
    id_map: DecompIdMap,
) -> list[BoundContribution]:
    """Stage-level ``outflow`` floor (m³/s) of each filling plant from ``DF``.

    One contribution per plant and stage before its entry whose ``DF`` value is
    above 0.0, ascending by hydro id then stage. A blank or zero position is no
    floor.
    """
    if filling is None:
        return []
    return sorted(
        (
            BoundContribution(
                family="hydro",
                entity_id=id_map.hydro_id(plant.code),
                stage_id=stage_id,
                block_id=None,
                axis="outflow",
                lower=floor,
                upper=None,
                contributor="DF",
            )
            for plant in filling.plants
            for stage_id, floor in enumerate(plant.bottom_outflows_m3s)
            if floor > 0.0
        ),
        key=lambda c: (c.entity_id, c.stage_id),
    )
