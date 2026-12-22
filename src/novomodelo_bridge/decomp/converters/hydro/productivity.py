"""Hydro productivity: per-plant/per-stage equivalent-productivity (rho_eq)
machinery, the productivity-override parquet, and the production-model JSON.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import pyarrow as pa

from novomodelo_bridge.core.productivity import equivalent_productivity_from_coeffs
from novomodelo_bridge.decomp.converters.cadastro.effective import is_reservoir
from novomodelo_bridge.novomodelo import schemas as novomodelo_schemas

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from novomodelo_bridge.decomp.converters.cadastro import EffectiveCadastro
    from novomodelo_bridge.decomp.id_map import DecompIdMap


def _equivalent_productivity_mw_per_m3s(
    effective: EffectiveCadastro,
    code: int,
    stage_index: int,
    reference_volume_hm3: float | None = None,
) -> float:
    """``ρ_eq = ρ_esp · h_net`` for one plant at one stage.

    The gross head is an upstream cota minus the mean tailrace level, with the
    hydraulic-loss model applied. The cota anchor depends on
    *reference_volume_hm3*:

    * ``None`` (the engolimento anchor) — the volume-averaged cota over the
      **full** operating range (``volume_minimo``..``volume_maximo``). This is
      the value the head-aware ``max_turbined`` envelope and
      :func:`convert_hydro_group_availability`'s hydraulic cap consume,
      validated against the source model's ``Qtur Maxima``.
    * a volume (the **generation** anchor) — the cota at that single volume.
      :func:`convert_energy_productivity` passes the plant's initial reservoir
      volume because the source model anchors each plant's hydro production
      function (FPHA) at the initial volume ± a fit window (manual §3.4.6.4,
      ``FP`` fields 10-11), **not** the full-range mean. For a reservoir
      starting far from mid-range the two heads differ materially — validated
      against ``dec_oper_usih`` effective productivity, the initial-volume
      anchor cuts the reservoir median error 4.3% -> 2.6% and the worst case
      (BARRA BONITA, 87% full) 22.7% -> 5.9%.

    Every other input is read at *stage_index* through *effective*, so an
    ``AC PROESP``/``PERHID``/``JUSMED``/``COTVOL``/``VOLMIN``/``VOLMAX``
    override shifts this stage's ρ_eq; ``tipo_perda`` carries no ``AC`` register
    of its own and stays a base read.
    """
    return _stage_productivity(effective, code, stage_index)(
        volume_min_hm3=effective.value(code, "volume_minimo", stage_index),
        volume_max_hm3=effective.value(code, "volume_maximo", stage_index),
        reference_volume_hm3=reference_volume_hm3,
    )


def _stage_productivity(
    effective: EffectiveCadastro, code: int, stage_index: int
) -> Callable[..., float]:
    """:func:`equivalent_productivity_from_coeffs` bound to plant *code*'s
    stage inputs, left to take the volume anchors."""
    return partial(
        equivalent_productivity_from_coeffs,
        effective.cota_polynomial(code, stage_index),
        rho_esp=effective.value(code, "produtibilidade_especifica", stage_index),
        canal_fuga_m=effective.value(code, "canal_fuga_medio", stage_index),
        tipo_perda=int(effective.base.loc[code, "tipo_perda"]),
        perdas=effective.value(code, "perdas", stage_index),
    )


def _stored_energy_productivity_mw_per_m3s(
    effective: EffectiveCadastro, code: int, stage_index: int
) -> float:
    """The source model's own stored-energy ρ for plant *code* at one stage.

    A reservoir (:func:`is_reservoir`, ``"M"`` or ``"S"``) averages the head
    over the stage's ``[volume_minimo, volume_maximo]``; a run-of-river ``"D"``
    plant takes the point head at ``volume_referencia``. Every other input is
    the stage's effective value, as in :func:`_equivalent_productivity_mw_per_m3s`.
    """
    reference = (
        None
        if is_reservoir(effective, code)
        else effective.value(code, "volume_referencia", stage_index)
    )
    return _equivalent_productivity_mw_per_m3s(
        effective, code, stage_index, reference_volume_hm3=reference
    )


def stored_energy_productivity_at_storage(
    effective: EffectiveCadastro, code: int, stage_index: int
) -> Callable[[float], float]:
    """Plant *code*'s stored-energy ρ at one stage, as a function of the
    useful volume it holds (hm³).

    The source model values the energies it reports per REE at the current
    storage: a reservoir (:func:`is_reservoir`) whose stage range spans more
    than one volume averages the head over the filled part of the range,
    ``[volume_minimo, volume_minimo + useful]`` with the useful volume clipped
    to the range. Any other plant keeps the constant
    :func:`_stored_energy_productivity_mw_per_m3s`.
    """
    v_min = effective.value(code, "volume_minimo", stage_index)
    v_max = effective.value(code, "volume_maximo", stage_index)
    if not is_reservoir(effective, code) or v_max <= v_min:
        constant = _stored_energy_productivity_mw_per_m3s(effective, code, stage_index)
        return lambda _useful_hm3: constant
    productivity = _stage_productivity(effective, code, stage_index)

    def at_storage(useful_hm3: float) -> float:
        filled = min(max(useful_hm3, 0.0), v_max - v_min)
        return productivity(volume_min_hm3=v_min, volume_max_hm3=v_min + filled)

    return at_storage


def convert_energy_productivity(
    effective: EffectiveCadastro,
    id_map: DecompIdMap,
    initial_volumes: dict[int, float] | None = None,
) -> pa.Table:
    """Per-plant equivalent generation productivity, anchored at initial volume.

    ``ρ_eq = ρ_esp · h_net`` with the head taken at the plant's **initial
    reservoir volume** — the source model's FPHA fit anchor (see
    :func:`_equivalent_productivity_mw_per_m3s`). *initial_volumes*
    (``{code: hm³}``, from :func:`converted_initial_volumes`) supplies that
    anchor; a plant absent from it — or the whole map being ``None`` — falls
    back to the full-range mean anchor (``reference_volume_hm3=None``), the
    pre-FPHA-fix behaviour.

    Every operated plant is listed, FPHA included, so the system ρ_max that
    prices the hard-tier flow slacks covers the whole fleet; the case parquet is
    :func:`convert_hydro_energy_productivity`. The per-stage head variation
    instead feeds :func:`convert_hydro_group_availability`'s own hydraulic
    ceiling.
    """
    vols = initial_volumes or {}
    hydro_ids = [id_map.hydro_id(code) for code in id_map.operated_hydro_codes]
    values = [
        _equivalent_productivity_mw_per_m3s(
            effective, code, 0, reference_volume_hm3=vols.get(code)
        )
        for code in id_map.operated_hydro_codes
    ]
    return pa.table(
        {
            "hydro_id": pa.array(hydro_ids, type=pa.int32()),
            "stage_id": pa.array([None] * len(hydro_ids), type=pa.int32()),
            "equivalent_productivity_mw_per_m3s": pa.array(values, type=pa.float64()),
        }
    )


def convert_hydro_energy_productivity(
    effective: EffectiveCadastro,
    id_map: DecompIdMap,
    initial_volumes: dict[int, float] | None = None,
    fpha_codes: set[int] | None = None,
) -> pa.Table:
    """The ``hydro_energy_productivity.parquet`` table, one or more rows per plant.

    Each plant has a ``stage_id = NULL`` default row carrying:

    - ``equivalent_productivity_mw_per_m3s`` — the generation ρ_eq of
      :func:`convert_energy_productivity`; NULL for a plant in *fpha_codes*,
      which carries ``model: "fpha"`` and whose ρ_eq novomodelo derives from the
      geometry it fits the production function on.
    - ``integrated_equivalent_productivity_mw_per_m3s`` — the plant's own
      stored-energy ρ (:func:`_stored_energy_productivity_mw_per_m3s`), which
      novomodelo sums down the cascade for the integrated tags and the maximum
      stored energy that RHE reads. novomodelo's own integral over the VHA geometry
      ignores the per-stage ``AC`` overrides and integrates ``"D"`` plants, so
      the value is always supplied.

    When an ``AC`` override makes the stored-energy ρ vary by stage, the
    default row's integrated value is NULL and one row per stage carries it
    instead; novomodelo resolves each column per stage before the default.
    """
    vols = initial_volumes or {}
    fpha = fpha_codes or set()
    hydro_ids: list[int] = []
    stage_ids: list[int | None] = []
    rho_eq: list[float | None] = []
    integrated: list[float | None] = []
    for code in id_map.hydro_codes:
        hydro_id = id_map.hydro_id(code)
        series = [
            _stored_energy_productivity_mw_per_m3s(effective, code, stage)
            for stage in range(effective.n_stages)
        ]
        varies = len(set(series)) > 1
        hydro_ids.append(hydro_id)
        stage_ids.append(None)
        rho_eq.append(
            None
            if code in fpha
            else _equivalent_productivity_mw_per_m3s(
                effective, code, 0, reference_volume_hm3=vols.get(code)
            )
        )
        integrated.append(None if varies or not series else series[0])
        if varies:
            for stage, value in enumerate(series):
                hydro_ids.append(hydro_id)
                stage_ids.append(stage)
                rho_eq.append(None)
                integrated.append(value)

    nulls = [None] * len(hydro_ids)
    return pa.table(
        {
            "hydro_id": pa.array(hydro_ids, type=pa.int32()),
            "stage_id": pa.array(stage_ids, type=pa.int32()),
            "equivalent_productivity_mw_per_m3s": pa.array(rho_eq, type=pa.float64()),
            "reference_outflow_m3s": pa.array(nulls, type=pa.float64()),
            "specific_productivity_mw_per_m3s_per_m": pa.array(
                nulls, type=pa.float64()
            ),
            "integrated_equivalent_productivity_mw_per_m3s": pa.array(
                integrated, type=pa.float64()
            ),
        }
    )


def outage_stage_model() -> dict:
    """The stage model of an FPHA plant whose turbined-flow limit is zero: the
    source model builds it no production-function planes."""
    return {"model": "constant_productivity", "productivity_mw_per_m3s": 0.0}


def convert_production_models(
    id_map: DecompIdMap,
    stage_models: Mapping[int, Sequence[dict]] | None = None,
) -> dict:
    """Per-plant production-model selection.

    A plant in *stage_models* (``{code: model entry per study stage}``, built by
    the pipeline: an ``fpha`` entry with its ``fpha_config`` and
    ``reference_volume``, :func:`outage_stage_model`, or a
    ``constant_productivity`` entry, the last two carrying a
    ``reference_volume`` for a plant whose ``AC`` registers set its level) gets one stage
    range per run of equal entries, the last open-ended. Every other converted
    plant keeps one open-ended ``constant_productivity`` range, its ρ_eq riding
    in ``hydro_energy_productivity.parquet``.
    """
    stage_models = stage_models or {}
    models: list[dict] = []
    for code in id_map.hydro_codes:
        models.append(
            {
                "hydro_id": id_map.hydro_id(code),
                "selection_mode": "stage_ranges",
                "stage_ranges": _stage_ranges(
                    stage_models.get(code, [{"model": "constant_productivity"}])
                ),
            }
        )
    return {
        "$schema": novomodelo_schemas.schema_url_for(
            "system/hydro_production_models.json"
        ),
        "production_models": models,
    }


def _stage_ranges(per_stage: Sequence[dict]) -> list[dict]:
    ranges: list[dict] = []
    for stage_id, entry in enumerate(per_stage):
        if ranges and ranges[-1]["entry"] == entry:
            ranges[-1]["end"] = stage_id
        else:
            ranges.append({"start": stage_id, "end": stage_id, "entry": entry})
    return [
        {
            "start_stage_id": r["start"],
            "end_stage_id": None if i == len(ranges) - 1 else r["end"],
            **r["entry"],
        }
        for i, r in enumerate(ranges)
    ]
