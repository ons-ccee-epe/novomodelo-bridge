"""Hydro capacity caps and the bounds converters they feed: a bound family
(turbined flow, generation, storage, outflow) emitted against a per-plant or
per-(hydro, stage) ceiling into ``hydros.json`` and ``hydro_bounds.parquet``.

Depends on ``.overrides``, ``.geometry``, and ``.productivity``; imports
nothing from ``.entity`` — kept acyclic so ``entity.convert_hydros`` can
import from here, never the reverse.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import NamedTuple

import pandas as pd
import pyarrow as pa

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
    format_stage_ranges,
)
from novomodelo_bridge.core.emission_checks import BOUND_LIMIT_LABELS
from novomodelo_bridge.core.pandas_utils import is_na
from novomodelo_bridge.core.productivity import (
    KTURB_BY_TIPO_TURBINA,
    apply_hydraulic_loss,
    evaluate_cota,
    mean_cota,
)
from novomodelo_bridge.core.tolerances import BIG_M, beyond_written_precision
from novomodelo_bridge.core.turbine import (
    MachineSet,
    power_limited_flow,
    turbine_limit_gap_diagnostic,
)
from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.converters.hydro.geometry import _expansion_configs
from novomodelo_bridge.newave.converters.hydro.overrides import (
    _apply_permanent_overrides,
    _extract_temporal_overrides,
    _per_stage_drop_overrides,
    _read_ghmin_per_stage,
    percent_of_useful_volume,
    read_cadastro,
)
from novomodelo_bridge.newave.filling import (
    exph_dropped_machines,
    exph_unit_rows,
    filling_schedule,
    hreg_with_machines,
    online_machines,
)
from novomodelo_bridge.newave.horizon import StudyHorizon, seasonal_step_function
from novomodelo_bridge.newave.id_map import NewaveIdMap
from novomodelo_bridge.newave.plants import filling_hydro_codes
from novomodelo_bridge.newave.switches import DgerSwitches, switch_off_diagnostic

_LOG = logging.getLogger(__name__)


_OUTAGE_FIELDS = (("teif", "TEIF"), ("ip", "IP"))


def _clamp_outage_pct(value: float) -> float:
    """A TEIF/IP percentage clamped into ``[0, 100]``;
    :func:`_report_outage_overshoots` reports a value above 100."""
    if math.isnan(value) or value < 0.0:
        return 0.0
    return min(value, 100.0)


def _availability(hreg: pd.Series) -> float:
    """Joint TEIF/IP availability factor — both apply multiplicatively."""
    teif, ip = (
        _clamp_outage_pct(float(hreg.get(field, 0.0) or 0.0))
        for field, _label in _OUTAGE_FIELDS
    )
    return ((100.0 - teif) / 100.0) * ((100.0 - ip) / 100.0)


def _report_outage_overshoots(cadastro: pd.DataFrame, codes: Iterable[int]) -> None:
    """Emit ``hydro-outage-rate-clamped`` over the TEIF and IP of *codes* in
    *cadastro* that exceed 100%, one row per plant and field."""
    rows: list[list[object]] = []
    for code in codes:
        hreg = cadastro.loc[code]
        for field, label in _OUTAGE_FIELDS:
            value = float(hreg.get(field, 0.0) or 0.0)
            if value > 100.0:
                name = str(hreg.get("nome_usina", "")).strip()
                rows.append([code, name, label, round(value, 2)])
    if not rows:
        return
    emit(
        Diagnostic(
            code="hydro-outage-rate-clamped",
            severity=Severity.WARNING,
            category="Hydro bounds",
            title=f"Outage rates above 100% ({len(rows)})",
            summary=(
                "The listed hidr.dat outage rates, TEIF or IP, exceed 100%, "
                "so the conversion takes them as 100% and the plant has no "
                "available capacity."
            ),
            table=DiagnosticTable(
                columns=["Code", "Name", "Rate", "Declared (%)"],
                rows=rows,
                justify=["right", "left", "left", "right"],
            ),
            remediation="Give the listed plants a TEIF and IP of at most 100% in hidr.dat.",
        ),
        logger=_LOG,
    )


def _operating_head(
    hreg: pd.Series,
    *,
    canal_fuga_override: float | None,
    cmont_override: float | None,
) -> float | None:
    """The net head (m) the source model rates the machines of *hreg* at, or
    ``None`` when the cota polynomial or the tailrace is missing.

    The forebay level is ``cmont_override`` when given, else the mean cota over
    ``[V_min, V_65]`` for a reservoir plant (``tipo_regulacao == 'M'``), else
    the cota at ``volume_referencia`` (the mean over ``[V_min, V_max]`` without
    one). The tailrace is ``canal_fuga_override`` when given, else
    ``canal_fuga_medio``. A seasonal reference volume never enters it.
    """
    if not all(f"a{i}_volume_cota" in hreg.index for i in range(5)):
        return None
    tailrace = (
        hreg.get("canal_fuga_medio")
        if canal_fuga_override is None
        else canal_fuga_override
    )
    if tailrace is None or is_na(tailrace):
        return None
    vol_min = float(hreg["volume_minimo"])
    vol_max = float(hreg["volume_maximo"])
    coeffs = [float(hreg[f"a{i}_volume_cota"]) for i in range(5)]
    vol_ref = hreg.get("volume_referencia")
    if cmont_override is not None:
        forebay = cmont_override
    elif str(hreg.get("tipo_regulacao", "")).strip() == "M":
        forebay = mean_cota(coeffs, vol_min, vol_min + 0.65 * (vol_max - vol_min))
    elif vol_ref is None or is_na(vol_ref) or float(vol_ref) <= 0.0:
        forebay = mean_cota(coeffs, vol_min, vol_max)
    else:
        forebay = evaluate_cota(coeffs, float(vol_ref))
    return apply_hydraulic_loss(
        forebay - float(tailrace),
        int(hreg.get("tipo_perda", 0) or 0),
        float(hreg.get("perdas", 0.0) or 0.0),
    )


def _rating_head(
    hreg: pd.Series,
    *,
    canal_fuga_override: float | None,
    cmont_override: float | None,
) -> tuple[float | None, str | None]:
    """``(h_op, None)`` with the positive :func:`_operating_head` the
    engolimento rates the machines of *hreg* at, or ``(None, datum)`` naming
    the ``hidr.dat`` datum whose absence leaves the engolimento without one."""
    if not all(f"queda_nominal_conjunto_{i}" in hreg.index for i in range(1, 6)):
        return None, "queda_nominal_conjunto_*"
    rho_esp = hreg.get("produtibilidade_especifica")
    if rho_esp is None or is_na(rho_esp) or float(rho_esp) <= 0.0:
        return None, "produtibilidade_especifica"
    h_op = _operating_head(
        hreg, canal_fuga_override=canal_fuga_override, cmont_override=cmont_override
    )
    if h_op is None:
        return None, "a0_volume_cota … a4_volume_cota, canal_fuga_medio"
    if h_op <= 0.0:
        return None, "positive operating head"
    return h_op, None


def _turbine_limit_gap(
    hreg: pd.Series,
    *,
    canal_fuga_override: float | None = None,
    cmont_override: float | None = None,
) -> tuple[str, str] | None:
    """``(missing datum, turbined cap used)`` when :func:`_operational_caps`
    cannot apply the engolimento to the machines of *hreg* in full, else
    ``None``. A set with machines and no rated head keeps its rated flow."""
    n_sets = int(hreg["numero_conjuntos_maquinas"])
    units = [int(hreg[f"maquinas_conjunto_{i}"]) for i in range(1, n_sets + 1)]
    if sum(units) <= 0:
        return None
    _h_op, missing = _rating_head(
        hreg, canal_fuga_override=canal_fuga_override, cmont_override=cmont_override
    )
    if missing is not None:
        return missing, "rated flow × availability"
    unrated = [
        i
        for i, n in enumerate(units, start=1)
        if n > 0 and not float(hreg[f"queda_nominal_conjunto_{i}"]) > 0.0
    ]
    if unrated:
        return (
            ", ".join(f"queda_nominal_conjunto_{i}" for i in unrated),
            "rated flow of those sets, not head-corrected",
        )
    return None


def _operational_caps(
    hreg: pd.Series,
    *,
    canal_fuga_override: float | None = None,
    cmont_override: float | None = None,
) -> tuple[float, float]:
    """Return the ``(max_turbined, max_generation)`` the source model dispatches
    the machines of *hreg* against, under either production function.

    The generation cap is the available power ``Σ_c n_c · p_nom_c ·
    availability``, the TEIF/IP availability of :func:`_availability`. The
    turbined cap is the engolimento, the
    :func:`~novomodelo_bridge.core.turbine.power_limited_flow` with both heads at
    the :func:`_operating_head` ``h_op``: for each machine set *c* with ``n_c``
    units of nominal head ``h_nom_c`` and nominal flow ``q_nom_c``, the
    affinity-law flow ``q_eff_c = n_c · q_nom_c · (h_op / h_nom_c)^k`` (``k`` =
    0.5 Francis/Pelton, 0.2 Kaplan), and::

        max_turbined = min(Σ_c q_eff_c, p_inst / (ρ_esp · h_op)) · availability

    The turbined cap falls back to the available flow ``Σ_c n_c · q_nom_c ·
    availability`` without a :func:`_rating_head`; :func:`_turbine_limit_gap`
    names what is missing.
    """
    sets = [
        (
            int(hreg[f"maquinas_conjunto_{i}"]),
            float(hreg[f"vazao_nominal_conjunto_{i}"]),
            float(hreg[f"potencia_nominal_conjunto_{i}"]),
        )
        for i in range(1, int(hreg["numero_conjuntos_maquinas"]) + 1)
    ]
    availability = _availability(hreg)
    rated_flow = sum(n * q for n, q, _p in sets)
    rated_power = sum(n * p for n, _q, p in sets)
    available_power = rated_power * availability

    h_op, _missing = _rating_head(
        hreg, canal_fuga_override=canal_fuga_override, cmont_override=cmont_override
    )
    if h_op is None:
        return rated_flow * availability, available_power

    engolimento = power_limited_flow(
        h_op,
        [
            MachineSet(
                units=n,
                flow_m3s=q,
                head_m=float(hreg[f"queda_nominal_conjunto_{i}"]),
                power_mw=p,
            )
            for i, (n, q, p) in enumerate(sets, start=1)
        ],
        generator_head_m=h_op,
        specific_productivity=float(hreg["produtibilidade_especifica"]),
        exponent=KTURB_BY_TIPO_TURBINA.get(int(hreg.get("tipo_turbina", 0) or 0), 0.5),
    )
    return engolimento * availability, available_power


def _reduced_caps(hreg: pd.Series, online: dict[int, int]) -> tuple[float, float]:
    """Return ``(max_turbined, max_generation)`` over the online machine subset.

    Computes the :func:`_operational_caps` of a filling plant at a ramp stage
    where only ``online`` of its machines are in service. Rather than threading
    an override count through the load-bearing shared helpers, it copies the
    cadastro ``hreg`` Series and rewrites each ``maquinas_conjunto_{c}`` (for
    ``c`` in ``1..numero_conjuntos_maquinas``) to the online count (``0`` for any
    group absent from the dict), then re-runs the exact full-capacity helpers — so
    the all-online stage equals the base cap by construction. With an empty
    ``online`` dict every count is ``0`` and both caps are ``0.0`` (an explicit
    zero-capacity stage, not a skip).
    """
    n_sets = int(hreg["numero_conjuntos_maquinas"])
    hreg_copy = hreg_with_machines(
        hreg, {c: online.get(c, 0) for c in range(1, n_sets + 1)}
    )
    return _operational_caps(hreg_copy)


class _StageCap(NamedTuple):
    """A plant's :func:`_operational_caps` at one stage. ``expanding`` marks a
    stage of an ``EE`` plant before its last machine enters, rated with the
    machines in service; ``gap`` is the stage's :func:`_turbine_limit_gap`."""

    code: int
    name: str
    hydro_id: int
    stage_id: int
    max_turbined_m3s: float
    max_generation_mw: float
    expanding: bool
    gap: tuple[str, str] | None


def _stage_caps(
    case: NewaveCase, id_map: NewaveIdMap, codes: Collection[int] | None = None
) -> list[_StageCap]:
    """Every stage's :class:`_StageCap` of each active plant, or of those in
    *codes*."""
    cadastro = _apply_permanent_overrides(case.hidr.cadastro, case)
    confhd_codes = [
        code
        for code in (int(r["codigo_usina"]) for _, r in case.active_hydros.iterrows())
        if codes is None or code in codes
    ]
    temporal_overrides = _extract_temporal_overrides(case, confhd_codes)
    expansion = _expansion_configs(case, cadastro)
    total_stages = case.horizon.total_stages
    stage_caps: list[_StageCap] = []
    if total_stages <= 0:
        return stage_caps

    for newave_code in sorted(confhd_codes):
        if newave_code not in cadastro.index:
            continue
        try:
            hydro_id = id_map.hydro_id(newave_code)
        except KeyError:
            continue
        hreg = cadastro.loc[newave_code]
        name = str(hreg.get("nome_usina", newave_code))
        config = expansion.get(newave_code)
        ramp_end = 0 if config is None else config.full_online_stage
        drop_overrides = [
            o
            for o in temporal_overrides.get(newave_code, [])
            if o["type"] in ("CFUGA", "CMONT")
        ]
        drops = _per_stage_drop_overrides(drop_overrides, case, total_stages)
        caps: dict[tuple[int, float | None, float | None], tuple[float, float]] = {}
        gaps: dict[tuple[int, float | None, float | None], tuple[str, str] | None] = {}
        for stage_id, (cfuga, cmont) in enumerate(drops):
            key = (min(stage_id, ramp_end), cfuga, cmont)
            if key not in caps:
                rated = hreg if config is None else config.hreg_at(hreg, stage_id)
                caps[key] = _operational_caps(
                    rated, canal_fuga_override=cfuga, cmont_override=cmont
                )
                gaps[key] = _turbine_limit_gap(
                    rated, canal_fuga_override=cfuga, cmont_override=cmont
                )
            max_turbined, max_generation = caps[key]
            stage_caps.append(
                _StageCap(
                    newave_code,
                    name,
                    hydro_id,
                    stage_id,
                    max_turbined,
                    max_generation,
                    stage_id < ramp_end,
                    gaps[key],
                )
            )
    return stage_caps


def convert_per_stage_capacity_caps(
    case: NewaveCase, id_map: NewaveIdMap
) -> pa.Table | None:
    """Per-stage :func:`_operational_caps` the static ``hydros.json``
    declaration cannot carry.

    Every plant gets its available power as ``max_generation_mw`` and its
    turbined limit as ``max_turbined_m3s`` at every stage, binding or not. The
    available power sits below the rated power ``hydros.json`` declares as the
    FPHA fit's ceiling. A plant whose MODIF.DAT CFUGA/CMONT records move its
    operating head has its turbined limit at the stage's tailrace and upstream
    level; an expanding plant is rated with the machines in service at each
    stage.

    Returns a ``(hydro_id, stage_id, max_turbined_m3s, max_generation_mw)``
    table, or ``None`` when the case has no plant or no stage.
    """
    stage_caps = _stage_caps(case, id_map)
    gap_stages: dict[tuple[int, str, str, str], list[int]] = {}
    for cap in stage_caps:
        if cap.gap is not None:
            gap_stages.setdefault((cap.code, cap.name, *cap.gap), []).append(
                cap.stage_id
            )
    if gap_stages:
        emit(
            turbine_limit_gap_diagnostic(
                [
                    [code, name.strip(), missing, used, format_stage_ranges(stages)]
                    for (code, name, missing, used), stages in gap_stages.items()
                ]
            ),
            logger=_LOG,
        )
    if not stage_caps:
        return None

    return pa.table(
        {
            "hydro_id": pa.array([c.hydro_id for c in stage_caps], type=pa.int32()),
            "stage_id": pa.array([c.stage_id for c in stage_caps], type=pa.int32()),
            "max_turbined_m3s": pa.array(
                [c.max_turbined_m3s for c in stage_caps], type=pa.float64()
            ),
            "max_generation_mw": pa.array(
                [c.max_generation_mw for c in stage_caps], type=pa.float64()
            ),
        }
    )


def _per_stage_turbined_envelope(
    case: NewaveCase, id_map: NewaveIdMap
) -> dict[int, float]:
    """Return ``{novomodelo_hydro_id: max per-stage max_turbined_m3s}`` from the
    per-stage capacity table.

    Delegates to :func:`convert_per_stage_capacity_caps` — the exact
    function the pipeline uses to emit the per-(hydro, stage)
    ``hydro_bounds`` rows — instead of re-deriving the per-stage head. This is
    what lets :func:`convert_hydros` raise its declared
    ``generation.max_turbined_m3s`` to cover every emitted per-stage row
    (novomodelo rule 43) with zero risk of the two ever drifting apart: they are
    two views of the same table, not two formulas that happen to agree today.

    A plant the table skips is absent, so callers must treat a missing key
    as "no per-stage variation", not as zero.
    """
    table = convert_per_stage_capacity_caps(case, id_map)
    if table is None:
        return {}
    envelope: dict[int, float] = {}
    for hydro_id, value in zip(
        table["hydro_id"].to_pylist(),
        table["max_turbined_m3s"].to_pylist(),
        strict=True,
    ):
        current = envelope.get(hydro_id)
        if current is None or value > current:
            envelope[hydro_id] = value
    return envelope


def convert_water_withdrawal(case: NewaveCase, id_map: NewaveIdMap) -> pa.Table | None:
    """Convert the source model water withdrawal data to a hydro_bounds Parquet table.

    Reads ``dsvagua.dat`` (optional) from *case* and produces a
    ``pa.Table`` with columns ``(hydro_id: INT32, stage_id: INT32,
    water_withdrawal_m3s: DOUBLE)`` suitable for writing to
    ``constraints/hydro_bounds.parquet``.

    The ``codigo_usina`` field in ``dsvagua.dat`` is a source-model 1-based *plant* code
    (matching ``confhd``), not a posto. Each plant may contribute multiple rows per
    stage (one per consumptive-use or remaining-flow component) which are summed before
    the sign is negated to convert the source model's "withdrawal = negative valor"
    convention into Novomodelo's positive ``water_withdrawal_m3s``.

    Parameters
    ----------
    case:
        Parsed the source model case.
    id_map:
        Pre-built entity ID map.

    Returns
    -------
    pa.Table | None
        Table with schema ``(hydro_id: INT32, stage_id: INT32,
        water_withdrawal_m3s: DOUBLE)`` sorted by ``(hydro_id, stage_id)``,
        or ``None`` when ``dsvagua.dat`` is absent, empty, or yields no
        valid rows after filtering.
    """
    if case.files.dsvagua is None:
        _LOG.debug("dsvagua.dat not found; no water withdrawal.")
        return None

    # Read dger upfront so the ``outros_usos_da_agua`` switch can short-circuit before
    # any dsvagua I/O. The source model treats 0 as "ignore dsvagua.dat" — mirror that
    # here so Novomodelo's hydro_bounds match The source model's actual run instead of the
    # file contents.
    dger = case.dger
    if int(getattr(dger, "outros_usos_da_agua", 1) or 0) == 0:
        _LOG.info("dger.outros_usos_da_agua == 0; skipping dsvagua.dat conversion.")
        return None

    dsvagua = case.dsvagua
    if dsvagua is None:
        return None
    df = dsvagua.desvios
    if df is None or df.empty:
        return None

    horizon = case.horizon
    start_year = horizon.start_year
    start_month = horizon.start_month
    num_study_stages = horizon.study_months
    num_post_study_stages = horizon.pos_months
    num_total_stages = horizon.total_stages

    # Build a cascade map so NC (Não Construída) plant dsvagua entries can be propagated
    # to the immediately downstream EX plant — the source model applies NC withdrawals
    # to the next real plant in the cascade, while FICT entries are not propagated and
    # are silently dropped.
    confhd_df = case.hydro_plants
    fict_set = case.fictitious_codes
    plant_downstream: dict[int, int] = {}
    for _, r in confhd_df.iterrows():
        code = int(r["codigo_usina"])
        jus = r["codigo_usina_jusante"]
        plant_downstream[code] = int(jus) if jus is not None and not pd.isna(jus) else 0

    def _resolve_to_hydro_id(start_code: int) -> int | None:
        """Walk downstream from *start_code* until reaching a plant present
        in ``id_map``. Fictitious plants are never propagated. Returns the
        hydro_id of the first reachable EX plant, or ``None`` if the chain hits
        a terminus or a fictitious node first.
        """
        visited: set[int] = set()
        cur = start_code
        while cur and cur not in visited:
            visited.add(cur)
            if cur in fict_set:
                return None
            try:
                return id_map.hydro_id(cur)
            except KeyError:
                pass
            cur = plant_downstream.get(cur, 0)
        return None

    grouped = df.groupby(["codigo_usina", "data"], as_index=False)["valor"].sum()

    # Accumulate by (hydro_id, stage_id) so propagated NC entries merge
    # cleanly with the downstream plant's own dsvagua row.
    accumulated: dict[tuple[int, int], float] = {}

    for _, row in grouped.iterrows():
        hydro_code = int(row["codigo_usina"])
        hydro_id = _resolve_to_hydro_id(hydro_code)
        if hydro_id is None:
            continue

        dt = row["data"]
        stage_id = (dt.year - start_year) * 12 + (dt.month - start_month)
        if stage_id < 0 or stage_id >= num_study_stages:
            continue

        # Negate: The source model negative valor = withdrawal; Novomodelo positive =
        # withdrawal.
        withdrawal = -float(row["valor"])
        key = (hydro_id, stage_id)
        accumulated[key] = accumulated.get(key, 0.0) + withdrawal

    hydro_ids: list[int] = [k[0] for k in accumulated]
    stage_ids: list[int] = [k[1] for k in accumulated]
    values: list[float] = list(accumulated.values())

    if not hydro_ids:
        return None

    # Extrapolate to post-study period by cycling a per-plant Jan–Dec template
    # keyed by calendar month (1–12); each post-study stage takes the value of
    # its calendar month.  The template is the last calendar year present in
    # dsvagua; on a shortened horizon it is the 12 stages before the transition,
    # because the transition cuts the last year short.
    if num_post_study_stages > 0:
        # Build per-plant template: hydro_id -> {calendar_month: value}.
        plant_by_date: dict[int, dict[tuple[int, int], float]] = {}
        for hid, sid, val in zip(hydro_ids, stage_ids, values):
            # Recover calendar (year, month) from stage_id.
            total_month = start_month + sid  # 1-based month offset from year start
            cal_year = start_year + (total_month - 1) // 12
            cal_month = (total_month - 1) % 12 + 1
            plant_by_date.setdefault(hid, {})[(cal_year, cal_month)] = val

        # Build per-plant set of stages that already have data.
        existing_stages: dict[int, set[int]] = {}
        for hid, sid in zip(hydro_ids, stage_ids):
            existing_stages.setdefault(hid, set()).add(sid)

        for hid, date_map in plant_by_date.items():
            template: dict[int, float] = {}
            if horizon.is_shortened:
                for t in range(horizon.study_months, horizon.study_months + 12):
                    source = horizon.post_study_source_stage(t, seasonalize=True)
                    if source is not None and (hid, source) in accumulated:
                        template[horizon.year_month(t)[1]] = accumulated[(hid, source)]
            else:
                last_year = max(y for y, _m in date_map)
                for m in range(1, 13):
                    if (last_year, m) in date_map:
                        template[m] = date_map[(last_year, m)]

            if not template:
                continue

            have = existing_stages.get(hid, set())
            for s in range(num_total_stages):
                if s in have:
                    continue
                total_month = start_month + s
                cal_month = (total_month - 1) % 12 + 1
                val = template.get(cal_month)
                if val is not None:
                    hydro_ids.append(hid)
                    stage_ids.append(s)
                    values.append(val)

        _LOG.info(
            "Extrapolated water withdrawal to %d post-study stages "
            "(%d -> %d total stages).",
            num_post_study_stages,
            num_study_stages,
            num_total_stages,
        )

    table = pa.table(
        {
            "hydro_id": pa.array(hydro_ids, type=pa.int32()),
            "stage_id": pa.array(stage_ids, type=pa.int32()),
            "water_withdrawal_m3s": pa.array(values, type=pa.float64()),
        }
    )
    # Sort by (hydro_id, stage_id) for deterministic output.
    return table.sort_by([("hydro_id", "ascending"), ("stage_id", "ascending")])


_RECORD_SWITCH = {
    "TURBMAXT": "turbined_max",
    "TURBMINT": "turbined_min",
    "VAZMAXT": "max_outflow",
    "VAZMINT": "min_outflow",
}


def _drop_switched_off_records(
    overrides: dict[int, list[dict]],
    switches: DgerSwitches,
    hydro_plants: pd.DataFrame,
) -> dict[int, list[dict]]:
    """MODIF.DAT dated records whose ``dger.dat`` switch is off, removed and
    reported once per record type; the report of VAZMAXT lists the plants
    whose records go, named from *hydro_plants* (``confhd.dat``'s table)."""
    dropped: set[str] = set()
    max_outflow_plants: set[int] = set()
    kept: dict[int, list[dict]] = {}
    for code, records in overrides.items():
        survivors = []
        for record in records:
            name = _RECORD_SWITCH.get(record["type"])
            if name is not None and not getattr(switches, name).on:
                dropped.add(name)
                if name == "max_outflow":
                    max_outflow_plants.add(code)
                continue
            survivors.append(record)
        if survivors:
            kept[code] = survivors
    plants: list[tuple[int, str]] = []
    if max_outflow_plants:
        names = {
            int(code): str(name).strip()
            for code, name in zip(
                hydro_plants["codigo_usina"], hydro_plants["nome_usina"], strict=True
            )
        }
        plants = [(code, names[code]) for code in sorted(max_outflow_plants)]
    for name in sorted(dropped):
        listed = plants if name == "max_outflow" else []
        emit(switch_off_diagnostic(getattr(switches, name), listed), logger=_LOG)
    return kept


class _BoundRow(NamedTuple):
    """One ``hydro_bounds.parquet`` row."""

    hydro_id: int
    stage_id: int
    min_storage_hm3: float | None = None
    max_storage_hm3: float | None = None
    min_turbined_m3s: float | None = None
    max_turbined_m3s: float | None = None
    min_outflow_m3s: float | None = None
    max_outflow_m3s: float | None = None
    min_generation_mw: float | None = None
    max_generation_mw: float | None = None
    filling_min_rate_m3s: float | None = None


def _step_function(
    recs: list[dict], horizon: StudyHorizon, *, seasonalize: bool
) -> dict[int, float]:
    """Thin adapter over :func:`novomodelo_bridge.newave.horizon.seasonal_step_function`:
    dated records become ``(year, month, value)`` change-points and
    ``PRE``/``POS`` records ``(month, value)`` steps.
    """

    def steps(period: str) -> list[tuple[int, float]]:
        return [(r["month"], r["value"]) for r in recs if r["period"] == period]

    return seasonal_step_function(
        [(r["year"], r["month"], r["value"]) for r in recs if r["period"] is None],
        lambda v: v,
        seasonalize=seasonalize,
        horizon=horizon,
        pre_recs=steps("PRE"),
        pos_recs=steps("POS"),
    )


def vazmint_stage_floors(
    case: NewaveCase, records: Mapping[int, list[dict]]
) -> dict[int, list[float | None]]:
    """The ``VAZMINT`` outflow floor of each study stage, in m³/s, per plant of
    *records*; ``None`` where no record is in force.

    The floor is the step function ``convert_storage_bounds`` writes to
    ``hydro_bounds.parquet``, before the filling and ramp adjustments, and
    follows the ``min_outflow`` switch: the result is empty when it is off. Pure:
    it emits nothing, so a reader outside the conversion can use it.
    """
    if not getattr(case.switches, _RECORD_SWITCH["VAZMINT"]).on:
        return {}
    horizon = case.horizon
    floors: dict[int, list[float | None]] = {}
    for code, recs in records.items():
        vazmint = [rec for rec in recs if rec["type"] == "VAZMINT"]
        if vazmint:
            by_stage = _step_function(vazmint, horizon, seasonalize=False)
            floors[code] = [
                by_stage.get(stage) for stage in range(horizon.total_stages)
            ]
    return floors


def _storage_records_hm3(
    records: list[dict], vol_min: float, vol_max: float
) -> list[dict]:
    """*records* with their volume in hm³, dropping a percentage record on a
    plant without useful volume. A big-M sentinel passes through untouched so
    the step function still reads it as "restore"."""
    useful = vol_max - vol_min
    converted: list[dict] = []
    for rec in records:
        value = float(rec["value"])
        if value >= BIG_M or rec.get("unit", "%") == "h":
            converted.append(rec)
            continue
        if useful <= 0:
            continue
        converted.append(
            {**rec, "value": percent_of_useful_volume(value, vol_min, vol_max)}
        )
    return converted


def _modif_ghmin_rows(
    temporal_overrides: dict[int, list[dict]],
    vazmint_floors: Mapping[int, list[float | None]],
    ghmin_by_plant_stage: dict[int, dict[int, float]],
    cadastro: pd.DataFrame,
    id_map: NewaveIdMap,
    horizon: StudyHorizon,
    *,
    seasonalize_vmaxt: bool,
    seasonalize_vmint: bool,
) -> list[_BoundRow]:
    rows: list[_BoundRow] = []
    plant_codes_with_data = set(temporal_overrides) | set(ghmin_by_plant_stage)
    for newave_code in sorted(plant_codes_with_data):
        overrides = temporal_overrides.get(newave_code, [])
        vmaxt = [o for o in overrides if o["type"] == "VMAXT"]
        vmint = [o for o in overrides if o["type"] == "VMINT"]
        turbmaxt = [o for o in overrides if o["type"] == "TURBMAXT"]
        turbmint = [o for o in overrides if o["type"] == "TURBMINT"]
        vazmint = [o for o in overrides if o["type"] == "VAZMINT"]
        vazmaxt = [o for o in overrides if o["type"] == "VAZMAXT"]
        ghmin_by_stage = ghmin_by_plant_stage.get(newave_code, {})

        if not any(
            (vmaxt, vmint, turbmaxt, turbmint, vazmint, vazmaxt, ghmin_by_stage)
        ):
            continue

        try:
            hydro_id = id_map.hydro_id(newave_code)
        except KeyError:
            continue

        if newave_code not in cadastro.index:
            continue

        hreg = cadastro.loc[newave_code]
        vol_min = float(hreg["volume_minimo"])
        vol_max = float(hreg["volume_maximo"])

        vmaxt_hm3 = _storage_records_hm3(vmaxt, vol_min, vol_max)
        vmint_hm3 = _storage_records_hm3(vmint, vol_min, vol_max)
        # Seasonal post-study iff the corresponding dger flag is set; else freeze.
        vmaxt_by_stage = _step_function(
            vmaxt_hm3, horizon, seasonalize=seasonalize_vmaxt
        )
        vmint_by_stage = _step_function(
            vmint_hm3, horizon, seasonalize=seasonalize_vmint
        )

        # Turbined bounds (absolute m³/s) — no seasonalize flag → freeze.
        turbmaxt_by_stage = _step_function(turbmaxt, horizon, seasonalize=False)
        turbmint_by_stage = _step_function(turbmint, horizon, seasonalize=False)

        # Outflow bounds (absolute m³/s) — no seasonalize flag → freeze.
        vazmint_by_stage = {
            stage: floor
            for stage, floor in enumerate(vazmint_floors.get(newave_code, []))
            if floor is not None
        }
        vazmaxt_by_stage = _step_function(vazmaxt, horizon, seasonalize=False)

        all_stages = sorted(
            set(vmaxt_by_stage)
            | set(vmint_by_stage)
            | set(turbmaxt_by_stage)
            | set(turbmint_by_stage)
            | set(vazmint_by_stage)
            | set(vazmaxt_by_stage)
            | set(ghmin_by_stage)
        )
        rows.extend(
            _BoundRow(
                hydro_id,
                stage_id,
                min_storage_hm3=vmint_by_stage.get(stage_id),
                max_storage_hm3=vmaxt_by_stage.get(stage_id),
                min_turbined_m3s=turbmint_by_stage.get(stage_id),
                max_turbined_m3s=turbmaxt_by_stage.get(stage_id),
                min_outflow_m3s=vazmint_by_stage.get(stage_id),
                max_outflow_m3s=vazmaxt_by_stage.get(stage_id),
                min_generation_mw=ghmin_by_stage.get(stage_id),
            )
            for stage_id in all_stages
        )
    return rows


class _RampCap(NamedTuple):
    """A plant's capacity with the machines in service on a stage before its
    last machine enters. ``min_generation_mw`` is the floor its row carries
    where the deck sets none."""

    code: int
    name: str
    hydro_id: int
    stage_id: int
    max_turbined_m3s: float
    max_generation_mw: float
    min_generation_mw: float | None = None


class _FillingPlant(NamedTuple):
    """A filling plant's ``filling_schedule``: it fills over
    ``[start_sid, entry_sid)`` and operates from ``entry_sid``."""

    code: int
    name: str
    hydro_id: int
    start_sid: int
    entry_sid: int


def _filling_plants(
    exph_df: pd.DataFrame,
    filling_codes: set[int],
    cadastro: pd.DataFrame,
    id_map: NewaveIdMap,
    horizon: StudyHorizon,
) -> list[_FillingPlant]:
    plants: list[_FillingPlant] = []
    for code in sorted(filling_codes):
        try:
            hydro_id = id_map.hydro_id(code)
        except KeyError:
            continue
        if code not in cadastro.index:
            continue
        exph_rows = exph_df.loc[exph_df["codigo_usina"] == code]
        fill_row = exph_rows.loc[exph_rows["data_inicio_enchimento"].notna()].iloc[0]
        ts = fill_row["data_inicio_enchimento"]
        start_sid, entry_sid = filling_schedule(
            ts.year,
            ts.month,
            int(fill_row["duracao_enchimento"]),
            horizon.start_year,
            horizon.start_month,
        )
        name = str(cadastro.loc[code].get("nome_usina", code)).strip()
        plants.append(_FillingPlant(code, name, hydro_id, start_sid, entry_sid))
    return plants


def _filling_ramp_caps(
    plants: Sequence[_FillingPlant],
    exph_df: pd.DataFrame,
    cadastro: pd.DataFrame,
    horizon: StudyHorizon,
) -> list[_RampCap]:
    """Each filling plant's caps over its pre-operating window
    ``[0, full_online_sid)``, clamped to the horizon, so the parquet carries the
    true 0→full capacity profile; from ``full_online_sid`` the ``hydros.json``
    caps apply. A plant with machines dated after a shortened horizon's
    transition keeps its rows to the horizon's end: ``hydros.json`` declares the
    registry, those machines included, and they never enter.

    ``online_machines`` clamps every unit's entry up to ``entry_sid``, so the
    filling stages get zero caps and ``[entry_sid, full_online_sid)`` the caps of
    the machines in service. novomodelo forces turbining to zero before
    ``entry_sid`` on its own, so the zero caps leave the result unchanged.
    """
    caps: list[_RampCap] = []
    for plant in plants:
        unit_rows = exph_unit_rows(exph_df, plant.code, horizon)
        dropped = exph_dropped_machines(exph_df, plant.code, horizon)
        if not (unit_rows or dropped):
            continue
        hreg = cadastro.loc[plant.code]
        # A plant entering at or after the horizon end never operates
        # in-study, so every in-study stage gets a zero-cap row.
        full_online_sid = (
            horizon.total_stages
            if dropped
            else max(max(usid, plant.entry_sid) for _c, usid in unit_rows)
        )
        for s in range(min(full_online_sid, horizon.total_stages)):
            max_turbined, max_generation = _reduced_caps(
                hreg, online_machines(unit_rows, plant.entry_sid, s)
            )
            caps.append(
                _RampCap(
                    plant.code,
                    plant.name,
                    plant.hydro_id,
                    s,
                    max_turbined,
                    max_generation,
                    min_generation_mw=0.0,
                )
            )
    return caps


def _expansion_ramp_caps(
    case: NewaveCase,
    id_map: NewaveIdMap,
    cadastro: pd.DataFrame,
    deck_rows: Sequence[_BoundRow],
) -> list[_RampCap]:
    """Each ``EE`` plant's caps on the stages where a MODIF/GHMIN row meets
    machines still to enter; on its other stages
    :func:`convert_per_stage_capacity_caps` carries the cap alone."""
    codes = set(_expansion_configs(case, cadastro))
    deck_keys = {(row.hydro_id, row.stage_id) for row in deck_rows}
    if not codes or not deck_keys:
        return []
    return [
        _RampCap(
            cap.code,
            cap.name.strip(),
            cap.hydro_id,
            cap.stage_id,
            cap.max_turbined_m3s,
            cap.max_generation_mw,
        )
        for cap in _stage_caps(case, id_map, codes)
        if cap.expanding and (cap.hydro_id, cap.stage_id) in deck_keys
    ]


def _drop_outflow_before_filling(
    rows: list[_BoundRow], plants: Sequence[_FillingPlant], horizon: StudyHorizon
) -> list[_BoundRow]:
    """*rows* without a filling plant's VAZMINT on its stages before filling
    starts, reported in one INFO note: the river passes the site untouched
    there, so the minimum cannot bind. A filling that starts at or after the
    cutoff never starts in the case, so every stage counts."""
    by_hydro = {plant.hydro_id: plant for plant in plants}
    starts = {
        plant.hydro_id: horizon.total_stages
        if horizon.after_cutoff(plant.start_sid)
        else plant.start_sid
        for plant in plants
    }
    kept: list[_BoundRow] = []
    dropped: dict[_FillingPlant, list[tuple[int, float]]] = {}
    for row in rows:
        plant = by_hydro.get(row.hydro_id)
        if (
            plant is None
            or row.stage_id >= starts[row.hydro_id]
            or row.min_outflow_m3s is None
        ):
            kept.append(row)
            continue
        dropped.setdefault(plant, []).append((row.stage_id, row.min_outflow_m3s))
        stripped = row._replace(min_outflow_m3s=None)
        if stripped != _BoundRow(row.hydro_id, row.stage_id):
            kept.append(stripped)
    if dropped:
        emit(_outflow_before_filling_diagnostic(dropped), logger=_LOG)
    return kept


def _outflow_before_filling_diagnostic(
    dropped: dict[_FillingPlant, list[tuple[int, float]]],
) -> Diagnostic:
    rows = [
        [
            plant.code,
            plant.name,
            format_stage_ranges(stage for stage, _ in values),
            round(max(value for _, value in values), 6),
        ]
        for plant, values in sorted(dropped.items(), key=lambda item: item[0].code)
    ]
    return Diagnostic(
        code="hydro-bounds-outflow-before-filling-dropped",
        severity=Severity.INFO,
        category="Hydro bounds",
        title=f"Minimum outflow before filling left out ({len(rows)})",
        summary=(
            "The modif.dat VAZMINT records of the listed plants set a minimum "
            "outflow on stages before their reservoir starts filling. The river "
            "passes the site untouched until then, so the minimum cannot bind, "
            "and constraints/hydro_bounds.parquet leaves it out on those stages."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Stages", "Deck value (m³/s)"],
            rows=rows,
            justify=["right", "left", "left", "right"],
            caption="Stage ids are 0-based; the deck value shown is the highest.",
        ),
    )


def _at_most(value: float | None, cap: float, default: float | None) -> float | None:
    return default if value is None else min(value, cap)


_HELD_FLOORS = ("min_turbined_m3s", "min_generation_mw")


def _merge_ramp_caps(
    deck_rows: list[_BoundRow], caps: Sequence[_RampCap]
) -> list[_BoundRow]:
    """One row per ``(hydro_id, stage_id)``: each ramp cap merges with the
    MODIF/GHMIN row on its stage column by column, and makes a row of its own
    where there is none.

    The deck's storage and outflow bounds stand, and its ceilings where tighter
    than the machines in service. Its floors are held to that capacity, with
    one WARNING: a floor left above it would have
    :func:`~novomodelo_bridge.core.emission_checks.clamp_hydro_bounds_to_declared`
    raise the ceiling to the floor, handing the plant machines it does not have
    yet.
    """
    by_key = {(cap.hydro_id, cap.stage_id): cap for cap in caps}
    rows: list[_BoundRow] = []
    cuts: dict[tuple[int, str, str], list[tuple[int, float, float]]] = {}
    for row in deck_rows:
        cap = by_key.pop((row.hydro_id, row.stage_id), None)
        if cap is None:
            rows.append(row)
            continue
        for column, floor, capacity in (
            ("min_turbined_m3s", row.min_turbined_m3s, cap.max_turbined_m3s),
            ("min_generation_mw", row.min_generation_mw, cap.max_generation_mw),
        ):
            if (
                floor is not None
                and floor > capacity
                and beyond_written_precision(floor, capacity)
            ):
                cuts.setdefault((cap.code, cap.name, column), []).append(
                    (cap.stage_id, floor, capacity)
                )
        rows.append(
            row._replace(
                min_turbined_m3s=_at_most(
                    row.min_turbined_m3s, cap.max_turbined_m3s, None
                ),
                max_turbined_m3s=_at_most(
                    row.max_turbined_m3s, cap.max_turbined_m3s, cap.max_turbined_m3s
                ),
                min_generation_mw=_at_most(
                    row.min_generation_mw, cap.max_generation_mw, cap.min_generation_mw
                ),
                max_generation_mw=_at_most(
                    row.max_generation_mw,
                    cap.max_generation_mw,
                    cap.max_generation_mw,
                ),
            )
        )
    rows.extend(
        _BoundRow(
            cap.hydro_id,
            cap.stage_id,
            max_turbined_m3s=cap.max_turbined_m3s,
            min_generation_mw=cap.min_generation_mw,
            max_generation_mw=cap.max_generation_mw,
        )
        for cap in by_key.values()
    )
    if cuts:
        emit(_floor_cut_diagnostic(cuts), logger=_LOG)
    return rows


def _floor_cut_diagnostic(
    cuts: dict[tuple[int, str, str], list[tuple[int, float, float]]],
) -> Diagnostic:
    rows: list[list[object]] = []
    for (code, name, column), occurrences in sorted(
        cuts.items(), key=lambda item: (item[0][0], _HELD_FLOORS.index(item[0][2]))
    ):
        _, floor, capacity = max(occurrences, key=lambda o: o[1] - o[2])
        rows.append(
            [
                code,
                name,
                BOUND_LIMIT_LABELS[column],
                format_stage_ranges(stage for stage, _, _ in occurrences),
                round(floor, 6),
                round(capacity, 6),
            ]
        )
    return Diagnostic(
        code="hydro-bounds-floor-above-machines-in-service",
        severity=Severity.WARNING,
        category="Hydro bounds",
        title=f"Stage floors above the machines in service lowered ({len(rows)})",
        summary=(
            "The listed plants still have machines to enter, and on the listed "
            "stages a modif.dat TURBMINT or a ghmin.dat minimum asks more than "
            "the machines in service can turbine or generate. The floor was "
            "lowered to that capacity in constraints/hydro_bounds.parquet, so on "
            "those stages the case asks less of the plant than the deck does."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Limit", "Stages", "Deck value", "In service"],
            rows=rows,
            justify=["right", "left", "left", "left", "right", "right"],
            caption="Stage ids are 0-based; the values shown are the largest cut.",
        ),
    )


def _hold_at_dead_volume(
    deck_rows: list[_BoundRow],
    plants: Sequence[_FillingPlant],
    cadastro: pd.DataFrame,
    horizon: StudyHorizon,
) -> list[_BoundRow]:
    """One row per ``(hydro_id, stage_id)``, holding a filling the cutoff
    cuts at its dead volume from the deck's entry to the horizon end.

    Such a plant is written with its entry at the horizon end, so on
    ``[entry_sid, total_stages)`` it must not operate: the stage maximum is its
    minimum storage and the zero filling rate asks the filling target for no
    more water. A held stage keeps the other fields of its MODIF/GHMIN or ramp
    row; its storage floor stays at or below the dead volume, since a floor
    above it would have
    :func:`~novomodelo_bridge.core.emission_checks.clamp_hydro_bounds_to_declared`
    raise the ceiling back.
    """
    dead_volume = {
        (plant.hydro_id, stage_id): float(cadastro.loc[plant.code, "volume_minimo"])
        for plant in plants
        if not horizon.after_cutoff(plant.start_sid)
        and horizon.after_cutoff(plant.entry_sid)
        for stage_id in range(plant.entry_sid, horizon.total_stages)
    }
    rows: list[_BoundRow] = []
    for row in deck_rows:
        volume = dead_volume.pop((row.hydro_id, row.stage_id), None)
        if volume is None:
            rows.append(row)
            continue
        rows.append(
            row._replace(
                min_storage_hm3=_at_most(row.min_storage_hm3, volume, None),
                max_storage_hm3=volume,
                filling_min_rate_m3s=0.0,
            )
        )
    rows.extend(
        _BoundRow(hydro_id, stage_id, max_storage_hm3=volume, filling_min_rate_m3s=0.0)
        for (hydro_id, stage_id), volume in dead_volume.items()
    )
    return rows


def _bounds_table(
    rows: list[_BoundRow],
    *,
    with_max_generation: bool,
    with_max_outflow: bool,
    with_filling_rate: bool,
) -> pa.Table:
    columns = {
        "hydro_id": pa.array([r.hydro_id for r in rows], type=pa.int32()),
        "stage_id": pa.array([r.stage_id for r in rows], type=pa.int32()),
        "min_storage_hm3": pa.array(
            [r.min_storage_hm3 for r in rows], type=pa.float64()
        ),
        "max_storage_hm3": pa.array(
            [r.max_storage_hm3 for r in rows], type=pa.float64()
        ),
        "min_turbined_m3s": pa.array(
            [r.min_turbined_m3s for r in rows], type=pa.float64()
        ),
        "max_turbined_m3s": pa.array(
            [r.max_turbined_m3s for r in rows], type=pa.float64()
        ),
        "min_outflow_m3s": pa.array(
            [r.min_outflow_m3s for r in rows], type=pa.float64()
        ),
        "min_generation_mw": pa.array(
            [r.min_generation_mw for r in rows], type=pa.float64()
        ),
    }
    # Gate the column on a ramp row: a case without one keeps the 8-column
    # schema byte-identical (the regression guard depends on this); novomodelo's
    # parse_hydro_bounds tolerates the absent column.
    if with_max_generation:
        columns["max_generation_mw"] = pa.array(
            [r.max_generation_mw for r in rows], type=pa.float64()
        )
    if with_max_outflow:
        columns["max_outflow_m3s"] = pa.array(
            [r.max_outflow_m3s for r in rows], type=pa.float64()
        )
    if with_filling_rate:
        columns["filling_min_rate_m3s"] = pa.array(
            [r.filling_min_rate_m3s for r in rows], type=pa.float64()
        )
    return pa.table(columns).sort_by(
        [("hydro_id", "ascending"), ("stage_id", "ascending")]
    )


def convert_storage_bounds(
    case: NewaveCase,
    id_map: NewaveIdMap,
) -> pa.Table | None:
    """Build per-stage hydro bounds from MODIF.DAT temporal overrides.

    Handles these override types:

    - **VMAXT / VMINT**: storage volume overrides, in hm³ (unit ``h``) or as a
      percentage of the useful volume (unit ``%``, vol_max - vol_min).  Flood
      control and operational minimums.
    - **TURBMAXT / TURBMINT**: turbined flow overrides in absolute m³/s.
      Values of 99999 mean "no limit" (restore default).
    - **VAZMINT / VAZMAXT**: minimum and maximum outflow overrides in absolute
      m³/s. A VAZMAXT of 99999 means no limit; the ``max_outflow_m3s`` column
      is written only when a plant has a VAZMAXT value.

    Each override acts as a step function: the value persists from its
    effective date until the next override for the same plant.

    Post-study extrapolation is per-quantity: VMINT/VMAXT repeat the last study
    year's seasonal pattern only when their dger ``sazonaliza_*`` flag is set
    (e.g. flood-control "volume de espera"); outflow (VAZMINT/VAZMAXT) and
    turbined (TURBMINT/TURBMAXT) have no seasonalize flag and freeze the last
    study stage value.

    Returns ``None`` if MODIF.DAT is absent or contains no relevant records.
    """
    dger = case.dger
    horizon = case.horizon

    sazonaliza_vmaxt = int(getattr(dger, "sazonaliza_vmaxt", 0) or 0) == 1
    sazonaliza_vmint = int(getattr(dger, "sazonaliza_vmint", 0) or 0) == 1

    # Read hidr.dat with permanent overrides for vol_min/vol_max.
    cadastro = read_cadastro(case)

    # Read confhd for the list of active plant codes.
    confhd_codes = case.active_hydro_codes

    exph_df = case.exph.expansoes if case.exph is not None else None
    filling_codes = filling_hydro_codes(case.hydro_plants, exph_df)

    # Extract temporal overrides — empty dict when MODIF.DAT is absent,
    # which is fine because GHMIN.DAT alone can still produce per-stage
    # rows.
    switches = case.switches
    if case.files.modif is None:
        temporal_overrides: dict[int, list[dict]] = {}
    else:
        temporal_overrides = _drop_switched_off_records(
            _extract_temporal_overrides(case, confhd_codes),
            switches,
            case.hydro_plants,
        )

    # GHMIN.DAT per-stage minimums.  These are not MODIF.DAT overrides
    # but live alongside them at the per-(hydro, stage) granularity, so
    # they merge naturally into this parquet's row set.
    ghmin_by_plant_stage: dict[int, dict[int, float]] = {}
    if case.files.ghmin is not None and not switches.ghmin.on:
        emit(switch_off_diagnostic(switches.ghmin), logger=_LOG)
    else:
        ghmin_by_plant_stage = _read_ghmin_per_stage(case, horizon)

    rows = _modif_ghmin_rows(
        temporal_overrides,
        vazmint_stage_floors(case, temporal_overrides),
        ghmin_by_plant_stage,
        cadastro,
        id_map,
        horizon,
        seasonalize_vmaxt=sazonaliza_vmaxt,
        seasonalize_vmint=sazonaliza_vmint,
    )
    ramp_caps: list[_RampCap] = []
    filling: list[_FillingPlant] = []
    if filling_codes and exph_df is not None:
        filling = _filling_plants(exph_df, filling_codes, cadastro, id_map, horizon)
        rows = _drop_outflow_before_filling(rows, filling, horizon)
        ramp_caps = _filling_ramp_caps(filling, exph_df, cadastro, horizon)
    ramp_caps += _expansion_ramp_caps(case, id_map, cadastro, rows)
    rows = _merge_ramp_caps(rows, ramp_caps)
    rows = _hold_at_dead_volume(rows, filling, cadastro, horizon)

    if not rows:
        return None
    return _bounds_table(
        rows,
        with_max_generation=any(row.max_generation_mw is not None for row in rows),
        with_max_outflow=any(row.max_outflow_m3s is not None for row in rows),
        with_filling_rate=any(row.filling_min_rate_m3s is not None for row in rows),
    )
