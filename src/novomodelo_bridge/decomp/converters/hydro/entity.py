"""Hydro entity-record construction: the ``hydros.json`` per-plant builder
``convert_hydros`` and initial-storage conversion, the registry reader, and
the operated-set / cascade-walk helpers they build on.

Imports the capacity-cap helpers from ``.bounds`` and the
storage-envelope helpers from ``decomp.converters.cadastro``; within the package
only ``.turbine_limit`` imports from here, for the cascade walk.

The cascade walk (:func:`_downstream_in`, shared by this module's own
``downstream_id`` entity field and ``scenarios.py``'s incremental-inflow
attribution) and ``scenarios.py``'s inflow-gauge attribution both read
:class:`~novomodelo_bridge.decomp.converters.cadastro.effective.EffectiveCadastro`'s
``downstream_plant``/``inflow_gauge`` accessors -- the post-``AC
NUMJUS``/``NUMPOS`` link/gauge -- rather than the base ``hidr`` columns
directly. ``AC JUSENA`` is a stored-energy link, not a water-routing one:
only the RHE stored energy reads it. ``AC NPOSNW`` (the boundary-cut coupling
gauge) is read only by the boundary FCF import, never by the operation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, Protocol

import pandas as pd
from inewave.newave import Hidr

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
    format_stage_ranges,
)
from novomodelo_bridge.core.dormant_storage import (
    HeldStorage,
    held_minimum_hm3,
    held_storage_diagnostic,
)
from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.core.generic_constraint_builder import is_bounded
from novomodelo_bridge.core.hydro_units import build_mirror_unit_group
from novomodelo_bridge.core.pandas_utils import as_frame
from novomodelo_bridge.core.productivity import (
    forebay_curve_missing_diagnostic,
    fpha_efficiency,
    fpha_efficiency_capped_diagnostic,
    fpha_efficiency_capped_row,
    has_forebay_curve,
)
from novomodelo_bridge.decomp import plants
from novomodelo_bridge.decomp.converters.cadastro import (
    EVAPORATION_MONTH_COLUMNS,
    declared_storage_range,
    effective_storage_range,
    monthly_reference_volumes,
    plant_stage_volumes,
)
from novomodelo_bridge.decomp.converters.hydro.bounds import (
    _ITAIPU_CODE,
    _build_split_unit_groups,
    _rated_envelope,
    _split_plant_frequencies,
)
from novomodelo_bridge.novomodelo import schemas as novomodelo_schemas
from novomodelo_bridge.novomodelo.case_writer import DEFAULT_FLOAT_DIGITS

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence
    from pathlib import Path

    from idecomp.decomp import Dadger

    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.converters.cadastro import (
        EffectiveCadastro,
    )
    from novomodelo_bridge.decomp.converters.hydro.turbine_limit import TurbineLimits
    from novomodelo_bridge.decomp.converters.tailrace_flow import TailraceFlowEntry
    from novomodelo_bridge.decomp.filling import DeckFilling
    from novomodelo_bridge.decomp.id_map import DecompIdMap
    from novomodelo_bridge.decomp.temporal import OperativeStage

_LOG = logging.getLogger(__name__)

_DADGER = "dadger.rvN"


def read_hidr(path: Path) -> pd.DataFrame:
    """Read the hydro registry file, indexed by plant code."""
    df = Hidr.read(str(path)).cadastro
    if df is None or df.empty:
        raise FieldParseError(
            f"{path.name} holds no hydro plant records -- the file is empty, "
            "truncated, or not a hydro registry.",
            path=str(path),
            field=path.name,
        )
    return df


class UhRegisters(Protocol):
    def uh(self, *, df: bool) -> object: ...


def _uh_frame(dadger: UhRegisters) -> pd.DataFrame:
    uh = as_frame(dadger.uh(df=True))
    if uh is None or uh.empty:
        raise ValueError("the deck has no UH records; cannot convert hydros")
    return uh


def _operated_uh(dadger: UhRegisters) -> pd.DataFrame:
    """The ``UH`` rows of the operated plants (see :mod:`~novomodelo_bridge.decomp.plants`).

    Rows without a volume (coupling-only registrations) and rows marked ``NW``
    (dormant plants) are excluded. :func:`convert_hydros` reports the
    coupling-only set (by name) once.
    """
    return plants.operated_uh(_uh_frame(dadger))


def _converted_uh(dadger: UhRegisters) -> pd.DataFrame:
    """The ``UH`` rows of the converted plants: the operated and the dormant ones."""
    return plants.converted_uh(_uh_frame(dadger))


def _deck_volume_pct(row: pd.Series) -> float:
    """A ``UH`` row's initial volume (field 4) in % of useful volume; 0.0 for a row
    that gives none: a dormant row, or one whose initial dead volume replaces it."""
    volume = row["volume_inicial"]
    return 0.0 if pd.isna(volume) else float(volume)


def initial_volume_percentages(dadger: UhRegisters) -> dict[int, float]:
    """``{code: UH volume_inicial}`` for every converted plant, in % of useful volume.

    A dormant plant whose ``UH`` record gives no volume takes 0.0.
    """
    return {
        int(row["codigo_usina"]): _deck_volume_pct(row)
        for _, row in _converted_uh(dadger).iterrows()
    }


def _coupling_only_codes(dadger: UhRegisters) -> tuple[int, ...]:
    """Operated-set-excluded ``UH`` codes — registrations with no initial volume."""
    uh = as_frame(dadger.uh(df=True))
    if uh is None or uh.empty:
        return ()
    return plants.coupling_only_codes(uh)


def _registry_name(hidr: pd.DataFrame, code: int) -> str:
    """A plant's ``hidr.dat`` name, or ``""`` when the registry lacks it."""
    try:
        return str(hidr.loc[code, "nome_usina"]).strip()
    except KeyError:
        return ""


def _coupling_only_diagnostic(hidr: pd.DataFrame, codes: tuple[int, ...]) -> Diagnostic:
    return Diagnostic(
        code="decomp-coupling-only-plants-excluded",
        severity=Severity.INFO,
        category="Entity exclusion",
        title=f"Plants DECOMP does not operate left out ({len(codes)})",
        summary=(
            "The listed plants have UH records in dadger.rvN with no initial "
            "volume: DECOMP does not operate them and keeps them only for the "
            "coupling with NEWAVE, so the case leaves them out."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name"],
            rows=[[code, _registry_name(hidr, code)] for code in codes],
            justify=["right", "left"],
        ),
    )


class CascadeLinks(Protocol):
    @property
    def base(self) -> pd.DataFrame: ...

    def downstream_plant(self, code: int, stage_index: int) -> int: ...


def _cascade_walk(
    effective: CascadeLinks, code: int, stops: set[int], stage_index: int
) -> tuple[int | None, int | None]:
    """``(next plant of *stops*, invalid link)`` below *code* at *stage_index*.

    *stops* is the set of plants the walk may stop at: the converted plants,
    or the operated ones when a dormant plant must be seen through. Plants
    outside it are skipped through and code 0 is the sink. A link that loops
    back or names a plant missing from ``hidr.dat`` ends the walk as a sink and
    is returned as the invalid link.
    """
    visited = {code}
    current = effective.downstream_plant(code, stage_index)
    while current != 0 and current not in stops:
        if current in visited or current not in effective.base.index:
            return None, current
        visited.add(current)
        current = effective.downstream_plant(current, stage_index)
    return (current if current != 0 else None), None


def _downstream_in(
    effective: CascadeLinks,
    code: int,
    stops: set[int],
    *,
    stage_index: int = 0,
) -> int | None:
    """The next plant of *stops* below *code* on the effective (post-``AC
    NUMJUS``) cascade at *stage_index*, or ``None`` at the sink.

    Every caller reads the first stage: the case has one cascade for the
    whole horizon, and the plants whose ``AC NUMJUS`` changes it on later
    stages are reported
    (:func:`novomodelo_bridge.decomp.converters.cadastro.topology_varies_diagnostic`).
    """
    return _cascade_walk(effective, code, stops, stage_index)[0]


def _cascade_link_invalid_diagnostic(rows: Sequence[Sequence[object]]) -> Diagnostic:
    return Diagnostic(
        code="decomp-cascade-link-invalid",
        severity=Severity.WARNING,
        category="Cadastro overrides",
        title=f"Cascade links that loop or leave hidr.dat ({len(rows)})",
        summary=(
            "Following the downstream links of the listed plants reaches a "
            "plant already passed, or one missing from hidr.dat, so the "
            "conversion ends their cascade at that link and their outflow "
            "leaves the system there."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Invalid link"],
            rows=rows,
            justify=["right", "left", "right"],
        ),
        remediation=(
            "Correct the downstream plant of each listed link in hidr.dat or "
            "its AC NUMJUS register in dadger.rvN."
        ),
    )


def _evaporation_flag_codes(dadger: UhRegisters) -> set[int]:
    """Plant codes whose ``UH`` register sets the reservoir-evaporation flag.

    DECOMP models a plant's evaporation only when its ``UH`` ``evaporacao``
    flag is set; a plant absent from this set is emitted with no evaporation
    regardless of the coefficients ``hidr.dat`` may carry.
    """
    uh = as_frame(dadger.uh(df=True))
    if uh is None or "evaporacao" not in uh.columns or "codigo_usina" not in uh.columns:
        return set()
    return set(uh.loc[uh["evaporacao"].fillna(0) != 0, "codigo_usina"].astype(int))


_MONTH_LABELS = (
    "JAN",
    "FEV",
    "MAR",
    "ABR",
    "MAI",
    "JUN",
    "JUL",
    "AGO",
    "SET",
    "OUT",
    "NOV",
    "DEZ",
)


def _evaporation_coefficients_mm(
    effective: EffectiveCadastro, code: int, stage_months: Sequence[int]
) -> tuple[list[float] | None, list[list[object]]]:
    """The plant's 12 monthly evaporation coefficients [mm/month], Jan..Dec,
    with ``AC COFEVA`` applied — ``None`` when the plant is absent or every
    month is zero — and a row per month whose coefficient changes between the
    stages that read it.

    novomodelo holds one coefficient per plant and calendar month, and a stage
    reads the month its start falls in (*stage_months*, one per stage). A month
    takes the value in force on the first stage that reads it, or on the last
    stage when none does.
    """
    base = effective.base
    if code not in base.index or not all(
        column in base.columns for column in EVAPORATION_MONTH_COLUMNS
    ):
        return None, []
    coefficients: list[float] = []
    varies: list[list[object]] = []
    for month in range(1, 13):
        series = effective.evaporation_coefficient_series(code, month)
        reading = [stage for stage, m in enumerate(stage_months) if m == month]
        used = series[reading[0]] if reading else series[-1]
        coefficients.append(used)
        differs = [stage for stage in reading if series[stage] != used]
        if differs:
            varies.append(
                [
                    code,
                    _registry_name(base, code),
                    _MONTH_LABELS[month - 1],
                    used,
                    format_stage_ranges(differs),
                ]
            )
    if not any(coefficients):
        return None, varies
    return coefficients, varies


def _evaporation_varies_diagnostic(rows: Sequence[Sequence[object]]) -> Diagnostic:
    return Diagnostic(
        code="decomp-ac-cofeva-varies-within-month",
        severity=Severity.WARNING,
        category="Cadastro overrides",
        title=f"Evaporation coefficients that change within a month ({len(rows)})",
        summary=(
            "An AC COFEVA register changes the listed coefficients from a "
            "stage inside the month they apply to. The converted case holds "
            "one coefficient per plant and month and uses the value of the "
            "month's first stage, so on the listed stages the plant "
            "evaporates differently from DECOMP."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Month", "Used (mm)", "Differs on stages"],
            rows=rows,
            justify=["right", "left", "left", "right", "left"],
            caption="Stage ids are 0-based.",
        ),
    )


def _evaporation_references(
    case: DecompCase, effective: EffectiveCadastro
) -> dict[int, float] | None:
    """``{plant code: evaporation reference volume (hm³)}`` from the ``EV``
    record's linear model, or ``None`` when DECOMP evaporates outside the LP
    (no ``EV`` record, or model 0).

    ``INI`` is the plant's initial storage and ``MED`` the middle of its useful
    volume, both at stage 0 (:func:`converted_initial_volumes`; a dormant plant's
    ``INI`` is the volume its ``UH`` record resolves to, not the 0 it starts at);
    DECOMP linearizes every stage at that one volume.

    Raises
    ------
    FieldParseError
        If the ``EV`` record gives another model, or model 1 without ``INI``
        or ``MED``.
    """
    register = case.dadger.ev
    if register is None or register.modelo in (None, 0):
        return None
    model = register.modelo
    reference = str(register.volume_referencia or "").strip().upper()
    if model != 1 or reference not in ("INI", "MED"):
        raise FieldParseError(
            f"dadger.rvN's EV record gives model {model} with reference "
            f"'{reference}'; DECOMP accepts model 0, or model 1 with INI or MED",
            field="EV",
        )
    initial = converted_initial_volumes(case, effective=effective)
    if reference == "INI":
        return initial
    return {code: _initial_volume_hm3(effective, code, 50.0) for code in initial}


def _evaporation_outside_lp_diagnostic(rows: Sequence[Sequence[object]]) -> Diagnostic:
    return Diagnostic(
        code="decomp-evaporation-outside-lp",
        severity=Severity.WARNING,
        category="Evaporation",
        title=f"Evaporation linearized where DECOMP computes it outside the LP ({len(rows)})",
        summary=(
            "Without an EV record selecting the linear model in dadger.rvN, "
            "DECOMP computes the listed plants' evaporation outside the LP "
            "from each stage's initial storage. Novomodelo has no such model: the case "
            "linearizes it at the middle of the plant's storage range, so "
            "evaporation, storage and generation differ from DECOMP's."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name"], rows=rows, justify=["right", "left"]
        ),
        remediation=(
            "To compare against the linear model the case converts, set EV "
            "model 1 with INI or MED in dadger.rvN and rerun DECOMP."
        ),
    )


@dataclass(frozen=True)
class _HydroContext:
    """The case-wide inputs every plant's ``hydros.json`` entry reads."""

    hidr: pd.DataFrame
    effective: EffectiveCadastro
    turbine_limits: TurbineLimits
    converted_codes: set[int]
    dormant_codes: set[int]
    n_stages: int
    stage_dates: tuple[str, ...]
    min_outflow_by_code: dict[int, float]
    max_spillage_by_code: dict[int, float]
    mp: pd.DataFrame | None
    fd: pd.DataFrame | None
    op_date: str
    evaporation_codes: set[int]
    stage_months: tuple[int, ...]
    calendar: tuple[OperativeStage, ...]
    evaporation_references: dict[int, float] | None
    float_digits: int | None
    travel_time_hours: dict[int, float] | None
    fpha_codes: set[int] | None
    tailrace_flows: Mapping[int, TailraceFlowEntry] | None
    entry_stages: Mapping[int, int]
    filling_codes: frozenset[int]


def _hydro_context(
    case: DecompCase,
    id_map: DecompIdMap,
    *,
    effective: EffectiveCadastro,
    turbine_limits: TurbineLimits,
    travel_time_hours: dict[int, float] | None,
    fpha_codes: set[int] | None,
    tailrace_flows: Mapping[int, TailraceFlowEntry] | None,
    filling: DeckFilling | None,
    float_digits: int | None,
) -> _HydroContext:
    """Read the operated plants' ``UH`` minimum outflows and spill ceilings,
    and every converted plant's evaporation flag (and, for Itaipu, the
    ``MP``/``FD`` registers), noting every coupling-only ``UH`` registration.

    ``stage_dates`` holds each stage's start date and then the horizon end, so
    the entry stage of a plant that enters past the case reads the horizon end."""
    dadger = case.dadger
    hidr = case.hidr
    operated = _operated_uh(dadger)
    coupling_only = _coupling_only_codes(dadger)
    if coupling_only:
        emit(_coupling_only_diagnostic(hidr, coupling_only), logger=_LOG)
    converted_codes = set(id_map.hydro_codes)
    min_outflow_by_code: dict[int, float] = {}
    max_spillage_by_code: dict[int, float] = {}
    for _, row in operated.iterrows():
        value = row.get("vazao_defluente_minima")
        if not pd.isna(value):
            min_outflow_by_code[int(row["codigo_usina"])] = float(value)
        ceiling = row.get("limite_superior_vertimento")
        if not pd.isna(ceiling) and is_bounded(float(ceiling)):
            max_spillage_by_code[int(row["codigo_usina"])] = float(ceiling)

    mp, fd = _split_registers(dadger, converted_codes)
    evaporation_codes = _evaporation_flag_codes(dadger)
    evaporation_references = (
        _evaporation_references(case, effective) if evaporation_codes else None
    )

    return _HydroContext(
        hidr=hidr,
        effective=effective,
        turbine_limits=turbine_limits,
        converted_codes=converted_codes,
        dormant_codes=set(id_map.dormant_hydro_codes),
        n_stages=len(case.calendar),
        stage_dates=(
            *(stage.start_date.isoformat() for stage in case.calendar),
            case.calendar[-1].end_date.isoformat(),
        ),
        min_outflow_by_code=min_outflow_by_code,
        max_spillage_by_code=max_spillage_by_code,
        mp=mp,
        fd=fd,
        op_date=case.start_date.isoformat(),
        evaporation_codes=evaporation_codes,
        stage_months=tuple(stage.start_date.month for stage in case.calendar),
        calendar=tuple(case.calendar),
        evaporation_references=evaporation_references,
        float_digits=float_digits,
        travel_time_hours=travel_time_hours,
        fpha_codes=fpha_codes,
        tailrace_flows=tailrace_flows,
        entry_stages=(
            {}
            if filling is None
            else {
                plant.code: plant.entry_stage_id
                for plant in (*filling.plants, *filling.full, *filling.unconverted)
                if plant.entry_stage_id > 0
            }
        ),
        filling_codes=(
            frozenset()
            if filling is None
            else frozenset(plant.code for plant in filling.plants)
        ),
    )


def _split_registers(
    dadger: Dadger, converted_codes: Collection[int]
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """The ``MP`` and ``FD`` registers, read only when the split plant is
    converted, so a caller without it needs no stub for them."""
    if _ITAIPU_CODE not in converted_codes:
        return None, None
    return as_frame(dadger.mp(df=True)), as_frame(dadger.fd(df=True))


def _split_frequencies(
    code: int,
    hidr: pd.DataFrame,
    effective: EffectiveCadastro,
    mp: pd.DataFrame | None,
    fd: pd.DataFrame | None,
) -> list[float] | None:
    """The frequencies of plant *code*'s unit groups, the group of id ``i``
    at the ``i``-th, or ``None`` for a plant with one mirror group, id 0.

    Raises
    ------
    FieldParseError
        As :func:`_split_plant_frequencies`.
    ValueError
        The split plant is not in *hidr*.
    """
    if code != _ITAIPU_CODE:
        return None
    return _split_plant_frequencies(_registry_row(hidr, code), code, effective, mp, fd)


def _group_buses(
    submarket_bus_id: int, frequencies: list[float] | None, id_map: DecompIdMap
) -> list[int]:
    """The bus of each unit group of a plant on bus *submarket_bus_id*, the
    group of id ``i`` at the ``i``-th (:func:`_split_frequencies`).

    Itaipu's 60 Hz unit group (group id 1, the higher of the two ascending
    frequencies) is unconditionally relocated to the transshipment bus -- the
    AC corridor into Ivaiporã -- so novomodelo's ``HydroGeneration{bus}``
    selector can separate the two groups; the 50 Hz group (group id 0) stays
    on the plant's own submarket bus, where its HVDC Elo delivers directly and
    the ``carga_ande`` load nets in.
    """
    if frequencies is None:
        return [submarket_bus_id]
    return [submarket_bus_id, id_map.transhipment_bus_id]


def unit_group_buses(
    case: DecompCase, id_map: DecompIdMap, *, effective: EffectiveCadastro
) -> dict[int, tuple[int, ...]]:
    """The bus of each unit group :func:`convert_hydros` gives each converted
    plant, by plant code, the group of id ``i`` at the ``i``-th.

    Raises
    ------
    FieldParseError, ValueError
        As :func:`_split_frequencies`.
    """
    converted_codes = id_map.hydro_codes
    mp, fd = _split_registers(case.dadger, converted_codes)
    registry = case.hidr
    return {
        code: tuple(
            _group_buses(
                id_map.bus_id(int(_registry_row(registry, code)["submercado"])),
                _split_frequencies(code, registry, effective, mp, fd),
                id_map,
            )
        )
        for code in converted_codes
    }


def _registry_row(hidr: pd.DataFrame, code: int) -> pd.Series:
    """Plant *code*'s ``hidr.dat`` row.

    Raises
    ------
    ValueError
        The registry has no row for *code*.
    """
    if code not in hidr.index:
        raise ValueError(f"UH plant {code} is not in the hydro registry")
    return hidr.loc[code]


def _unit_groups(
    code: int,
    hreg: pd.Series,
    name: str,
    context: _HydroContext,
    id_map: DecompIdMap,
) -> tuple[list[dict], float, float]:
    """The plant's unit groups, with its entity ``max_turbined_m3s`` and
    ``max_generation_mw``: Itaipu's two per-frequency groups, or one mirror
    group for every other plant (:func:`_split_frequencies`)."""
    frequencies = _split_frequencies(
        code, context.hidr, context.effective, context.mp, context.fd
    )
    group_buses = _group_buses(
        id_map.bus_id(int(hreg["submercado"])), frequencies, id_map
    )
    if frequencies is not None:
        return _build_split_unit_groups(
            hreg,
            code,
            name,
            group_buses,
            frequencies,
            context.effective,
            context.turbine_limits,
        )
    _, max_generation = _rated_envelope(hreg, code, context.effective)
    max_turbined = context.turbine_limits.envelope(code, 0)
    unit_groups = [
        build_mirror_unit_group(
            name=name,
            bus_id=group_buses[0],
            min_generation_mw=0.0,
            max_generation_mw=max_generation,
            min_turbined_m3s=0.0,
            max_turbined_m3s=max_turbined,
        )
    ]
    return unit_groups, max_turbined, max_generation


def _hydraulic_losses(effective: EffectiveCadastro, code: int) -> dict:
    """The plant's penstock hydraulic losses, explicitly lossless when it
    declares none."""
    # Penstock hydraulic losses — a computed FPHA requires the field
    # (novomodelo rejects an FPHA plant without it). tipo_perda 1 = a % of
    # gross head (factor); 2 = constant metres; anything else / no loss
    # emits an explicit lossless factor so the required field is present.
    perdas = effective.value(code, "perdas", 0)
    tipo_perda = int(effective.base.loc[code, "tipo_perda"])
    if tipo_perda == 1 and perdas > 0.0:
        return {"type": "factor", "value": perdas / 100.0}
    if tipo_perda == 2 and perdas > 0.0:
        return {"type": "constant", "value_m": perdas}
    return {"type": "factor", "value": 0.0}


def _fpha_fields(code: int, effective: EffectiveCadastro) -> dict:
    """The computed-FPHA entry fields: specific productivity, turbine
    efficiency, the inline constant tailrace, and hydraulic losses."""
    rho_esp = effective.value(code, "produtibilidade_especifica", 0)
    fields: dict = {
        "specific_productivity_mw_per_m3s_per_m": rho_esp,
        "efficiency": {"type": "constant", "value": fpha_efficiency(rho_esp)},
    }
    # Inline constant tailrace = mean canal de fuga: novomodelo's FPHA
    # fallback for a plant whose tailrace_curves.parquet family is
    # absent (all this deck's FPHA plants do carry a family, so it is
    # only a safety net).
    cf = effective.value(code, "canal_fuga_medio", 0)
    if cf > 0.0:
        fields["tailrace"] = {"type": "polynomial", "coefficients": [cf]}
    fields["hydraulic_losses"] = _hydraulic_losses(effective, code)
    return fields


class _PlantEntry(NamedTuple):
    """A plant's ``hydros.json`` entry, whether :func:`declared_storage_range`
    collapsed its run-of-river registry band to the reference volume, and the
    rows it adds to :func:`convert_hydros`'s capped-FPHA-efficiency,
    invalid-cascade-link and held-storage reports.

    A plant in ``stage_level_codes`` is never collapsed: a run-of-river one
    declares its base cadastro range widened out to its stage volumes, and a
    ``storage-lock`` bound contribution holds that run-of-river plant's storage
    at the reference volume."""

    entry: dict
    runofriver_collapsed: bool
    efficiency_row: list[object] | None
    invalid_link_row: list[object] | None
    evaporation_varies_rows: list[list[object]]
    held_storage: HeldStorage | None


def _hydro_entry(code: int, context: _HydroContext, id_map: DecompIdMap) -> _PlantEntry:
    """Plant *code*'s ``hydros.json`` entry."""
    effective = context.effective
    hreg = _registry_row(context.hidr, code)
    name = str(hreg["nome_usina"]).strip()
    is_fpha = context.fpha_codes is not None and code in context.fpha_codes
    dormant = code in context.dormant_codes
    entry_stage = context.n_stages if dormant else context.entry_stages.get(code)
    downstream, invalid_link = _cascade_walk(
        effective, code, context.converted_codes, 0
    )
    stage_level = code in effective.stage_level_codes
    declared_range = declared_storage_range(effective, code)
    min_storage_hm3, max_storage_hm3 = declared_range
    held_storage: HeldStorage | None = None
    if dormant:
        deck_minimum_hm3 = min_storage_hm3
        min_storage_hm3 = held_minimum_hm3(deck_minimum_hm3, plants.NW_STORAGE_HM3)
        if min_storage_hm3 < deck_minimum_hm3:
            held_storage = HeldStorage(
                code, name, plants.NW_STORAGE_HM3, deck_minimum_hm3
            )
    runofriver_collapsed = (
        not stage_level
        and str(hreg.get("tipo_regulacao", "")).strip() == "D"
        and float(hreg["volume_minimo"]) != float(hreg["volume_maximo"])
    )
    unit_groups, max_turbined, max_generation = _unit_groups(
        code, hreg, name, context, id_map
    )
    entry: dict = {
        "id": id_map.hydro_id(code),
        "name": name,
        "operational_start_date": (
            context.op_date if entry_stage is None else context.stage_dates[entry_stage]
        ),
        "downstream_id": (None if downstream is None else id_map.hydro_id(downstream)),
        "reservoir": {
            "min_storage_hm3": min_storage_hm3,
            "max_storage_hm3": max_storage_hm3,
        },
        "outflow": {
            "min_outflow_m3s": context.min_outflow_by_code.get(code, 0.0),
            "max_outflow_m3s": None,
        },
        "generation": {
            "model": "fpha" if is_fpha else "constant_productivity",
            "min_turbined_m3s": 0.0,
            "max_turbined_m3s": max_turbined,
            "min_generation_mw": 0.0,
            "max_generation_mw": max_generation,
        },
        "unit_groups": unit_groups,
    }
    if entry_stage is not None:
        entry["entry_stage_id"] = entry_stage
    if code in context.filling_codes:
        entry["filling"] = {"start_stage_id": 0, "filling_min_rate_m3s": 0.0}
    efficiency_row: list[object] | None = None
    if is_fpha:
        entry.update(_fpha_fields(code, effective))
        efficiency_row = fpha_efficiency_capped_row(
            code, name, entry["specific_productivity_mw_per_m3s_per_m"]
        )
        flow = (context.tailrace_flows or {}).get(code)
        if flow is not None:
            if flow.polynomial is not None:
                entry["tailrace"] = {
                    "type": "polynomial",
                    "coefficients": list(flow.polynomial),
                }
            if flow.tailrace_flow is not None:
                entry["tailrace_flow"] = flow.tailrace_flow
    travel_time_hours = context.travel_time_hours
    if travel_time_hours and code in travel_time_hours and downstream is not None:
        entry["travel_time_hours"] = travel_time_hours[code]
    evaporation_varies_rows: list[list[object]] = []
    if code in context.evaporation_codes:
        evaporation_mm, evaporation_varies_rows = _evaporation_coefficients_mm(
            effective, code, context.stage_months
        )
        if evaporation_mm is not None:
            evaporation: dict = {"coefficients_mm": evaporation_mm}
            references = context.evaporation_references
            reference = None if references is None else references.get(code)
            if stage_level:
                # TRACKED NOVOMODELO-GAP (C58): novomodelo reads one evaporation
                # reference volume per calendar month, so a plant whose AC sets
                # its level evaporates at the hours-weighted mean of the volumes
                # of the stages that start in the month; a note of
                # decomp-ac-cotvol-held-levels says so.
                if reference is None:
                    reference = float(effective.base.loc[code, "volume_referencia"])
                reference = min(max(reference, declared_range[0]), declared_range[1])
                monthly = monthly_reference_volumes(
                    plant_stage_volumes(effective, code),
                    context.calendar,
                    float_digits=context.float_digits,
                )
                evaporation["reference_volumes_hm3"] = [
                    monthly.get(month, reference) for month in range(1, 13)
                ]
            elif reference is not None:
                evaporation["reference_volumes_hm3"] = [reference] * 12
            entry["evaporation"] = evaporation
    if code in context.max_spillage_by_code:
        entry["spillage"] = {
            "min_spillage_m3s": None,
            "max_spillage_m3s": context.max_spillage_by_code[code],
        }
    invalid_link_row: list[object] | None = (
        None if invalid_link is None else [code, name, invalid_link]
    )
    return _PlantEntry(
        entry,
        runofriver_collapsed,
        efficiency_row,
        invalid_link_row,
        evaporation_varies_rows,
        held_storage,
    )


def _refuse_unsupported_dormant_plants(
    case: DecompCase, id_map: DecompIdMap, effective: EffectiveCadastro
) -> None:
    """Refuse the plants marked ``NW`` whose conversion would misstate the case.

    Each refusal names the plant: one named by a ``VI`` record, or an operated
    plant whose ``VI`` record delays an arc that ends at a dormant plant, which
    ``novomodelo validate`` refuses.

    Raises:
        UnsupportedSourceError: either.
    """
    dormant = set(id_map.dormant_hydro_codes)
    if not dormant:
        return
    hidr = case.hidr

    vi = as_frame(case.dadger.vi(df=True))
    vi_codes = set() if vi is None or vi.empty else {int(c) for c in vi["codigo_usina"]}
    for code in sorted(vi_codes):
        if code in dormant:
            raise UnsupportedSourceError(
                f"UH plant {code} ({_registry_name(hidr, code)}) is marked NW "
                "and has a VI record: a water travel time on a plant DECOMP "
                "does not operate is not converted yet, so remove the VI "
                "record or the NW mark.",
                path=_DADGER,
                field="VI codigo_usina",
            )
        if code in id_map.operated_hydro_codes and code in hidr.index:
            below, _ = _cascade_walk(effective, code, set(id_map.hydro_codes), 0)
            if below in dormant:
                # TRACKED NOVOMODELO-GAP (C41): novomodelo refuses a water travel
                # time into a hydro that has not entered yet. Remove when
                # novomodelo accepts such an arc.
                raise UnsupportedSourceError(
                    f"UH plant {code} ({_registry_name(hidr, code)}) has a VI "
                    f"record whose arc ends at plant {below} "
                    f"({_registry_name(hidr, below)}), marked NW and never "
                    "operated: novomodelo refuses a travel time into a plant "
                    "that enters after the horizon, so remove the VI record or "
                    "the NW mark.",
                    path=_DADGER,
                    field="VI codigo_usina",
                )


def _report_machine_set_overrides(
    effective: EffectiveCadastro, operated_codes: set[int]
) -> None:
    """Log how many operated plants carry an ``AC`` machine-configuration
    override."""
    affected_codes = set(effective.machine_conjunto_counts) | {
        code for code, _ in effective.machine_sets
    }
    n_ac_affected = len(affected_codes & operated_codes)
    if n_ac_affected:
        _LOG.info(
            "plants with AC NUMCON/NUMMAQ/POTEFE/VAZEFE/ALTEFE "
            "machine-configuration overrides applied: %d",
            n_ac_affected,
        )


def _report_runofriver_collapse(n_runofriver_collapsed: int) -> None:
    """Log how many run-of-river storage ranges collapsed to a single volume."""
    if n_runofriver_collapsed:
        _LOG.info(
            "run-of-river ('D') plants whose storage range collapsed to their "
            "reference volume (volume_referencia): %d; the hidr registry's "
            "(volume_minimo, volume_maximo) band would otherwise emit a "
            "phantom weekly storage buffer the plant does not have",
            n_runofriver_collapsed,
        )


def convert_hydros(
    case: DecompCase,
    id_map: DecompIdMap,
    *,
    effective: EffectiveCadastro,
    turbine_limits: TurbineLimits,
    travel_time_hours: dict[int, float] | None = None,
    fpha_codes: set[int] | None = None,
    tailrace_flows: Mapping[int, TailraceFlowEntry] | None = None,
    filling: DeckFilling | None = None,
    float_digits: int | None = DEFAULT_FLOAT_DIGITS,
) -> dict:
    """Build ``hydros.json`` for the converted plants: the operated ones and
    the plants marked ``NW``, which enter after the horizon.

    A dormant plant carries ``entry_stage_id`` = the stage count and
    ``operational_start_date`` = the horizon end, so novomodelo keeps it filling
    at every stage and passes its inflow to the first operating plant below. A
    plant marked ``NW`` that is named by a ``VI`` record, and an operated plant whose
    ``VI`` arc ends at a dormant plant, raise
    :class:`~novomodelo_bridge.core.errors.UnsupportedSourceError` before any
    entry is built. A dormant plant starts at :data:`~novomodelo_bridge.decomp.plants.NW_STORAGE_HM3`
    (:func:`convert_initial_storage`), so its reservoir minimum is lowered to that
    storage and the plants it lowers it for are reported once.

    *fpha_codes* (from :func:`novomodelo_bridge.decomp.converters.fpha.fpha_eligible_codes`)
    selects the plants emitted with novomodelo's computed-FPHA generation model:
    their ``generation.model`` is ``"fpha"`` and they carry the turbine
    ``efficiency`` (η = ρ_esp / K), the ``specific_productivity_mw_per_m3s_per_m``
    novomodelo derives ρ_eq from, and an inline constant ``tailrace`` (the
    ``canal_fuga_medio`` fallback used when ``tailrace_curves.parquet`` carries
    no family for the plant). Plants absent from it — or the whole set being
    ``None`` — keep the constant-productivity model whose ρ_eq rides in
    ``hydro_energy_productivity.parquet``.

    *travel_time_hours* (``{plant code: hours}``, from
    :func:`novomodelo_bridge.decomp.converters.travel_time.convert_travel_time`) stamps the
    ``VI`` water travel time onto each arc plant's entry; a plant absent from it
    — or the whole map being ``None`` — emits no ``travel_time_hours`` key
    (novomodelo defaults it to instantaneous). The key is emitted only when the plant
    also has a downstream arc for the delay to act on.

    *tailrace_flows* (``{plant code: entry}``, from
    :func:`novomodelo_bridge.decomp.converters.tailrace_flow.convert_tailrace_flow`)
    stamps each FPHA plant's ``tailrace_flow`` and replaces its constant ``tailrace``
    with the ``VL`` polynomial when the entry carries one; a plant absent from it, or
    the map being ``None``, leaves its entry unchanged.

    *filling* (from :func:`~novomodelo_bridge.decomp.filling.read_filling`) gives
    each plant filling its dead volume its ``entry_stage_id`` and a ``filling``
    block that starts at stage 0 with no rate floor, and each plant with an
    initial dead volume that enters after the first stage its ``entry_stage_id``
    alone. ``operational_start_date`` is the start of the entry stage, or the
    horizon end when the plant enters past the case. ``None`` converts no plant as
    filling.

    A plant in ``stage_level_codes`` (its ``AC`` sets its level: a ``COTVOL``,
    or ``VOLMIN`` equal to ``VOLMAX``) with evaporation reads, in each month
    :func:`monthly_reference_volumes` gives, that month's evaporation reference
    volume, rounded at *float_digits* (the case writer's ``float_digits``) so a
    parquet row written from the same volume matches the ``hydros.json``
    value; in every other month it reads the ``EV`` reference volume, or
    ``volume_referencia`` without an ``EV`` linear model, limited to the range
    its ``reservoir`` block declares (:func:`declared_storage_range`), outside
    which novomodelo refuses a monthly volume.

    ``max_generation_mw`` is the installed (un-derated, ``TEIF``/``IP``-free)
    max-over-stages envelope of the AC-adjusted rated unit-power sum,
    sourced per stage from *effective*'s machine-set view
    (:func:`_rated_envelope`, mirroring :func:`storage_envelope`'s
    outer-bound construction for the reservoir block) — some plants' *true*
    in-service machine configuration differs from ``hidr.dat``'s nameplate
    conjunto sum, and/or changes mid-horizon. ``max_turbined_m3s`` is
    instead the max-over-stages envelope of the plant's turbined-flow limit
    (*turbine_limits*, from
    :func:`~novomodelo_bridge.decomp.converters.hydro.turbine_limit.compute_turbine_limits`).
    A stage whose effective capacity (installed power or turbined-flow limit)
    drops below its own envelope gets a sparse per-stage overlay instead
    (:func:`convert_hydro_group_availability`), never a change to the
    declared envelope itself. The production model is constant
    productivity, with the value emitted separately
    (:func:`convert_hydro_energy_productivity`).

    Every plant declares one mirror unit group, except the per-frequency
    split plant (Itaipu, code 66), which declares two conjunto-backed groups
    instead (:func:`_build_split_unit_groups`), whose summed
    ``max_turbined_m3s``/``max_generation_mw`` *are* the entity envelope by
    construction — novomodelo rule 41 holds even though the two groups' own
    per-stage machine-set changes (if any) need not peak on the same stage,
    nor their turbined-flow limits peak on the same stage as their rated
    power. Itaipu's 60 Hz group (group id 1) is placed on
    ``id_map.transhipment_bus_id`` — the ``IV`` bus modeling the 765 kV
    corridor into Ivaiporã — rather than the plant's own submercado bus; the
    50 Hz group (group id 0) stays on the plant's own SE bus, where the HVDC
    Elo delivers directly and the ``carga_ande`` load nets in
    (:func:`~novomodelo_bridge.decomp.pipeline._convert_scenarios`). This
    relocation is unconditional whenever Itaipu is operated. The entity
    ``reservoir`` block is :func:`declared_storage_range`: the plant's outer
    per-stage storage envelope (:func:`storage_envelope`), so per-stage bound
    overrides
    (:func:`novomodelo_bridge.decomp.converters.bounds.convert_storage_bounds`)
    always sit inside it. A plant in ``stage_level_codes`` declares that
    envelope, or its base cadastro range ``(volume_minimo, volume_maximo)``
    when run-of-river, widened out to its stage volumes: the range novomodelo
    clamps its FPHA fitting window to. That same emitter holds a run-of-river
    one at ``volume_referencia`` (``storage-lock``) and a reservoir at each
    stage's effective range. Per-family ``AC`` coverage is reported by ``check
    decomp`` (:mod:`novomodelo_bridge.decomp.preflight`), not logged here.
    """
    _refuse_unsupported_dormant_plants(case, id_map, effective)
    context = _hydro_context(
        case,
        id_map,
        effective=effective,
        turbine_limits=turbine_limits,
        travel_time_hours=travel_time_hours,
        fpha_codes=fpha_codes,
        tailrace_flows=tailrace_flows,
        filling=filling,
        float_digits=float_digits,
    )
    hydros: list[dict] = []
    n_runofriver_collapsed = 0
    efficiency_rows: list[list[object]] = []
    no_curve_rows: list[list[object]] = []
    invalid_link_rows: list[list[object]] = []
    evaporation_varies_rows: list[list[object]] = []
    outside_lp_rows: list[list[object]] = []
    held_rows: list[HeldStorage] = []
    for code in id_map.hydro_codes:
        plant = _hydro_entry(code, context, id_map)
        hydros.append(plant.entry)
        evaporation_varies_rows.extend(plant.evaporation_varies_rows)
        if (
            "evaporation" in plant.entry
            and context.evaporation_references is None
            and code not in effective.stage_level_codes
        ):
            outside_lp_rows.append([code, plant.entry["name"]])
        if plant.runofriver_collapsed:
            n_runofriver_collapsed += 1
        if plant.efficiency_row is not None:
            efficiency_rows.append(plant.efficiency_row)
        if plant.invalid_link_row is not None:
            invalid_link_rows.append(plant.invalid_link_row)
        if plant.held_storage is not None:
            held_rows.append(plant.held_storage)
        no_curve = [
            stage.index
            for stage in case.calendar
            if not has_forebay_curve(effective.cota_polynomial(code, stage.index))
        ]
        if no_curve:
            no_curve_rows.append(
                [code, plant.entry["name"], format_stage_ranges(no_curve)]
            )

    _report_machine_set_overrides(effective, set(id_map.operated_hydro_codes))
    _report_runofriver_collapse(n_runofriver_collapsed)
    if efficiency_rows:
        emit(fpha_efficiency_capped_diagnostic(efficiency_rows), logger=_LOG)
    if no_curve_rows:
        emit(forebay_curve_missing_diagnostic(no_curve_rows), logger=_LOG)
    if invalid_link_rows:
        emit(_cascade_link_invalid_diagnostic(invalid_link_rows), logger=_LOG)
    held = held_storage_diagnostic(held_rows)
    if held is not None:
        emit(held, logger=_LOG)
    if evaporation_varies_rows:
        emit(_evaporation_varies_diagnostic(evaporation_varies_rows), logger=_LOG)
    if outside_lp_rows:
        # TRACKED NOVOMODELO-GAP (C43): novomodelo has no evaporation computed
        # outside the LP at each stage's initial storage, so the listed plants
        # keep the linear model at novomodelo's default reference volume. A
        # plant whose AC sets its level is left out: it is linearized at its
        # monthly level.
        emit(_evaporation_outside_lp_diagnostic(outside_lp_rows), logger=_LOG)

    return {
        "$schema": novomodelo_schemas.schema_url_for("system/hydros.json"),
        "hydros": hydros,
    }


def _initial_volume_hm3(effective: EffectiveCadastro, code: int, pct: float) -> float:
    """The ``UH`` ``volume_inicial`` percentage resolved to hm³ at stage 0.

    ``pct`` is a percentage of the *initial stage's* effective useful volume,
    not the plant's outer envelope, so the range is read from
    :func:`~novomodelo_bridge.decomp.converters.cadastro.effective.
    effective_storage_range` at stage ``0``. A run-of-river (``D``) plant's
    stage-0 range is already the single-point collapse
    ``(vol_ref, vol_ref)``, so its initial
    value is ``vol_ref`` regardless of *pct*. Shared by
    :func:`_row_initial_volume_hm3`, so :func:`convert_initial_storage` (the
    initial condition of an operated plant) and :func:`converted_initial_volumes`
    (the generation-productivity anchor) resolve an operated plant's initial
    volume identically.
    """
    v_min, v_max = effective_storage_range(effective, code, 0)
    return min(max(v_min + (pct / 100.0) * (v_max - v_min), v_min), v_max)


def _row_initial_volume_hm3(effective: EffectiveCadastro, row: pd.Series) -> float:
    """A ``UH`` row's initial volume in hm³ at stage 0.

    A row that gives an initial dead volume (field 8) starts at it clamped into
    the stage-0 storage range, since DECOMP then ignores the initial volume
    (field 4); any other row resolves its field 4 percentage.
    """
    code = int(row["codigo_usina"])
    dead = row.get("volume_morto_inicial")
    if dead is None or pd.isna(dead):
        return _initial_volume_hm3(effective, code, _deck_volume_pct(row))
    v_min, v_max = effective_storage_range(effective, code, 0)
    return min(max(float(dead), v_min), v_max)


def converted_initial_volumes(
    case: DecompCase, *, effective: EffectiveCadastro
) -> dict[int, float]:
    """``{code: initial reservoir volume hm³}`` for every converted ``UH`` plant.

    The volume :func:`convert_energy_productivity` anchors each plant's
    generation productivity on. For an operated plant it is the value
    :func:`convert_initial_storage` emits as the initial condition, or for a plant
    filling its dead volume the one it holds when it enters; a dormant plant
    starts empty but keeps the anchor its ``UH`` record resolves to.
    """
    return {
        int(row["codigo_usina"]): _row_initial_volume_hm3(effective, row)
        for _, row in _converted_uh(case.dadger).iterrows()
    }


def convert_filling_storage(
    filling: DeckFilling | None, id_map: DecompIdMap
) -> list[dict]:
    """The ``filling_storage`` entries of the plants filling their dead volume,
    ascending by ``hydro_id``; none for ``None``.

    The value is the initial dead volume as ``UH`` gives it, below the plant's
    minimum storage, which only ``filling_storage`` accepts. A plant sits in
    exactly one of this list and :func:`convert_initial_storage`'s.
    """
    if filling is None:
        return []
    return sorted(
        (
            {"hydro_id": id_map.hydro_id(plant.code), "value_hm3": plant.seed_hm3}
            for plant in filling.plants
        ),
        key=lambda entry: entry["hydro_id"],
    )


def convert_initial_storage(
    case: DecompCase,
    id_map: DecompIdMap,
    *,
    effective: EffectiveCadastro,
    filling: DeckFilling | None = None,
) -> list[dict]:
    """Initial reservoir volumes from ``UH`` (% of useful → hm³).

    The percentage is resolved by :func:`_initial_volume_hm3` against the
    stage-0 effective useful volume (run-of-river plants collapse to their
    reference volume), and a row that gives an initial dead volume starts at it
    clamped into that range (:func:`_row_initial_volume_hm3`). A dormant plant
    starts at :data:`~novomodelo_bridge.decomp.plants.NW_STORAGE_HM3` whatever its
    record gives, and the volumes it ignores are reported once.

    *filling* (from :func:`~novomodelo_bridge.decomp.filling.read_filling`) leaves
    the plants filling their dead volume out, which :func:`convert_filling_storage`
    seeds instead, and gives the other plants with a dead volume the storage it
    decided. The plants of each kind of ``UH`` dead volume are reported once.
    """
    dormant = set(id_map.dormant_hydro_codes)
    filling_codes = set() if filling is None else {p.code for p in filling.plants}
    decided = (
        {}
        if filling is None
        else {p.code: p.storage_hm3 for p in (*filling.full, *filling.unconverted)}
    )
    storage: list[dict] = []
    ignored: list[list[object]] = []
    for _, row in _converted_uh(case.dadger).iterrows():
        code = int(row["codigo_usina"])
        if code in filling_codes:
            continue
        if code in dormant:
            value = plants.NW_STORAGE_HM3
            volume_pct = row["volume_inicial"]
            dead = row.get("volume_morto_inicial")
            if not (pd.isna(volume_pct) and pd.isna(dead)):
                ignored.append(
                    [
                        code,
                        _registry_name(case.hidr, code),
                        "" if pd.isna(volume_pct) else float(volume_pct),
                        "" if pd.isna(dead) else float(dead),
                    ]
                )
        elif code in decided:
            value = decided[code]
        else:
            value = _row_initial_volume_hm3(effective, row)
        storage.append({"hydro_id": id_map.hydro_id(code), "value_hm3": value})
    storage.sort(key=lambda e: e["hydro_id"])
    if ignored:
        emit(_dormant_volume_ignored_diagnostic(ignored), logger=_LOG)
    if filling is not None:
        _report_filling(case.hidr, filling)
    return storage


def _dormant_volume_ignored_diagnostic(rows: Sequence[Sequence[object]]) -> Diagnostic:
    return Diagnostic(
        code="decomp-dormant-plant-volume-ignored",
        severity=Severity.INFO,
        category="Initial conditions",
        title=f"UH volumes ignored for plants marked NW ({len(rows)})",
        summary=(
            "DECOMP's NW plants start empty, so the case starts each listed "
            "plant at 0 hm³ and ignores the initial volume and the initial "
            "dead volume its UH record gives."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "Initial volume (%)",
                "Initial dead volume (hm³)",
            ],
            rows=rows,
            justify=["right", "left", "right", "right"],
        ),
    )


_STAGE_CAPTION = "Stage ids are 0-based."


def _report_filling(hidr: pd.DataFrame, filling: DeckFilling) -> None:
    """Emit each kind of dead-volume finding once, one row per plant."""
    unconverted = [
        [p.code, _registry_name(hidr, p.code), p.dead_volume_hm3, p.entry_stage_id]
        for p in filling.unconverted
    ]
    filling_rows = [
        [
            p.code,
            _registry_name(hidr, p.code),
            p.entry_stage_id,
            p.seed_hm3,
            p.min_storage_hm3,
        ]
        for p in filling.plants
    ]
    full = [
        [p.code, _registry_name(hidr, p.code), p.entry_stage_id, p.dead_volume_hm3]
        for p in filling.full
    ]
    unused = [
        [code, _registry_name(hidr, code), register]
        for code, register in filling.unused_records
    ]
    if unconverted:
        emit(_dead_volume_filling_diagnostic(unconverted), logger=_LOG)
    if filling_rows:
        emit(_filling_plant_diagnostic(filling_rows), logger=_LOG)
    if full:
        emit(_filling_dead_volume_full_diagnostic(full), logger=_LOG)
    if unused:
        emit(_filling_records_unused_diagnostic(unused), logger=_LOG)


def _dead_volume_filling_diagnostic(rows: Sequence[Sequence[object]]) -> Diagnostic:
    return Diagnostic(
        code="decomp-dead-volume-filling-unconverted",
        severity=Severity.WARNING,
        category="Filling plants",
        title=f"Dead-volume filling not converted ({len(rows)})",
        summary=(
            "The listed plants give an initial dead volume in UH field 8 below "
            "their minimum storage, but no VM filling rate before the stage "
            "they operate from. The case starts each at its minimum storage as "
            "if its dead volume were full, so the plant holds more water than "
            "in DECOMP until it operates."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Initial dead volume (hm³)", "Operates from"],
            rows=rows,
            justify=["right", "left", "right", "right"],
            caption=_STAGE_CAPTION,
        ),
        remediation=(
            "Give each listed plant a VM record with its filling rates in dadger.rvN."
        ),
    )


def _filling_plant_diagnostic(rows: Sequence[Sequence[object]]) -> Diagnostic:
    return Diagnostic(
        code="decomp-filling-plant",
        severity=Severity.INFO,
        category="Filling plants",
        title=f"Plants filling their dead volume ({len(rows)})",
        summary=(
            "The case fills each listed plant from the initial dead volume its "
            "UH field 8 gives, at its VM filling rates and with its DF bottom "
            "outflows, until the stage its UH field 7 gives, as DECOMP does."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "Operates from",
                "Initial dead volume (hm³)",
                "Minimum storage (hm³)",
            ],
            rows=rows,
            justify=["right", "left", "right", "right", "right"],
            caption=_STAGE_CAPTION,
        ),
    )


def _filling_dead_volume_full_diagnostic(
    rows: Sequence[Sequence[object]],
) -> Diagnostic:
    return Diagnostic(
        code="decomp-filling-dead-volume-full",
        severity=Severity.INFO,
        category="Filling plants",
        title=f"Plants with their dead volume already full ({len(rows)})",
        summary=(
            "The initial dead volume UH field 8 gives each listed plant is at or "
            "above its minimum storage, so nothing is left to fill and the "
            "results do not differ from DECOMP's."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Operates from", "Initial dead volume (hm³)"],
            rows=rows,
            justify=["right", "left", "right", "right"],
            caption=_STAGE_CAPTION,
        ),
    )


def _filling_records_unused_diagnostic(rows: Sequence[Sequence[object]]) -> Diagnostic:
    return Diagnostic(
        code="decomp-filling-records-unused",
        severity=Severity.INFO,
        category="Filling plants",
        title=f"VM and DF records of no filling plant ({len(rows)})",
        summary=(
            "The manual defines the VM and DF records only for a plant filling "
            "its dead volume, so the case ignores the listed ones."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Record"],
            rows=rows,
            justify=["right", "left", "left"],
        ),
        remediation=(
            "Remove the listed records from dadger.rvN, or give the plant its "
            "initial dead volume in UH field 8."
        ),
    )
