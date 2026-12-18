"""Conversion pipeline: orchestrates entity and temporal/stochastic converters.

Reads a source-model case directory and writes a complete Novomodelo case directory.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core import emission_checks
from novomodelo_bridge.core.bound_merge import merge_bound_tables
from novomodelo_bridge.core.conversion import (
    LEGACY_BOUNDARY_FILES,
    ClearedArtifacts,
    ConversionReport,
    run_conversion,
)
from novomodelo_bridge.core.generic_constraint_builder import (
    ConstraintIdAllocator,
    GenericConstraintResult,
)
from novomodelo_bridge.core.loads import LoadFiles, load_files, own_load_entries
from novomodelo_bridge.core.source_text import tab_character_diagnostic
from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.converters import constraints as constraints_conv
from novomodelo_bridge.newave.converters import hydro as hydro_conv
from novomodelo_bridge.newave.converters import inflow_windows
from novomodelo_bridge.newave.converters import initial_conditions as ic_conv
from novomodelo_bridge.newave.converters import network as network_conv
from novomodelo_bridge.newave.converters import pumping as pumping_conv
from novomodelo_bridge.newave.converters import stochastic as stochastic_conv
from novomodelo_bridge.newave.converters import tailrace as tailrace_conv
from novomodelo_bridge.newave.converters import temporal as temporal_conv
from novomodelo_bridge.newave.converters import thermal as thermal_conv
from novomodelo_bridge.newave.files import unindexed_libs_diagnostic
from novomodelo_bridge.newave.id_map import NewaveIdMap
from novomodelo_bridge.newave.transition_census import transition_diagnostics
from novomodelo_bridge.novomodelo import scalar_parameters as scalar_params_conv
from novomodelo_bridge.novomodelo import schemas as novomodelo_schemas
from novomodelo_bridge.novomodelo.boundary_conditions import plant_keyed_boundary
from novomodelo_bridge.novomodelo.case_writer import DEFAULT_FLOAT_DIGITS, CaseWriter

logger = logging.getLogger(__name__)

#: Coarse conversion phases reported to an optional ``on_phase`` callback (drives the
#: CLI progress bar). The order matches the boundaries in
#: :func:`_convert_newave_case_impl`; the count is the progress-bar total.
CONVERSION_PHASE_LABELS: tuple[str, ...] = (
    "Discovering files",
    "Converting entities",
    "Converting temporal & stochastic",
    "Converting constraints",
    "Writing JSON",
    "Writing Parquet",
)


def _compute_per_stage_sin_productivities(
    case: NewaveCase,
) -> tuple[list[float], list[float]] | None:
    """Return ``(PROD_MEDIA_SIN[s], MAX_PRODTACUM_SIN[s])`` per stage, or None.

    These SIN-aggregate productivity constants are what the source model uses to convert
    its flow-domain hydro penalties (manual §3.24 p.87).

    - ``PROD_MEDIA_SIN[s]`` = the stage's mean **PRODT** (equivalent ρ
      vol_min→vol_max) over the existing plants
      (:func:`hydro_conv.compute_per_stage_prodt_sin_mean`). PRODT is
      **structural**: it ignores VOLREF_SAZ and moves only with CFUGA/CMONT, so
      the series is nearly flat. pmo.dat confirms it: the applied
      VAZMIN/TURBMN/TURBMX penalties vary only 0.15% over the whole study, not
      the ~2% that a seasonal point-reference ρ implies.
    - ``MAX_PRODTACUM_SIN`` = max accumulated cascade ρ at **altura máxima**,
      **constant** over the horizon. It governs the DESVIO ("outros usos") and
      evaporation penalties, which pmo.dat reports as *fixed* — the max is
      ITAIPU's cascade, which carries no CFUGA/CMONT override, so it never moves.
      (See :func:`constraints.compute_max_prodtacum_sin`.)

    Both lists span the full horizon (``case.horizon.total_stages``, incl. post-study).
    ``None`` when the case has no existing plants.
    """
    rho_avg = hydro_conv.compute_per_stage_prodt_sin_mean(case)
    if not rho_avg:
        return None
    return rho_avg, [constraints_conv.compute_max_prodtacum_sin(case)] * len(rho_avg)


def _merge_hydro_bounds(
    withdrawal: pa.Table | None,
    storage: pa.Table | None,
) -> pa.Table | None:
    """Merge water withdrawal and storage bounds into one table.

    Both inputs are optional.  When both are present, they are outer-joined
    on ``(hydro_id, stage_id)`` so that rows from either source appear in the
    result with nulls for missing columns.
    """
    if withdrawal is None and storage is None:
        return None
    if withdrawal is None:
        return storage
    if storage is None:
        return withdrawal

    import polars as pl

    w = pl.DataFrame(withdrawal)
    s = pl.DataFrame(storage)
    merged = merge_bound_tables(w, s, on=["hydro_id", "stage_id"], precedence="base")
    merged = merged.sort("hydro_id", "stage_id")
    return merged.to_arrow()


def _fold_per_stage_capacity_caps(
    base: pa.Table | None,
    capacity_caps: pa.Table | None,
) -> pa.Table | None:
    """Fold the per-stage capacity caps into the hydro bounds.

    ``capacity_caps`` carries the per-(hydro, stage) engolimento cap derived from
    the per-stage operating head and every plant's available power. A value
    already present in ``base`` (from ``convert_storage_bounds``) takes
    precedence — an explicit TURBMAXT override is a deliberate operational
    limit, already held to the machines in service on a stage where some are
    still to enter — so the derived value only fills cells ``base`` leaves
    empty (the common case: plants with CFUGA/CMONT but no TURBMAXT).
    """
    if capacity_caps is None:
        return base

    import polars as pl

    h = pl.DataFrame(capacity_caps)
    if base is None:
        return h.sort("hydro_id", "stage_id").to_arrow()

    b = pl.DataFrame(base)
    merged = merge_bound_tables(b, h, on=["hydro_id", "stage_id"], precedence="base")
    merged = merged.sort("hydro_id", "stage_id")
    return merged.to_arrow()


@dataclass(frozen=True)
class _EntityArtifacts:
    """What the ``step("Converting entities")`` phase produces."""

    hydros: dict
    geometry: pa.Table
    thermals: dict
    load_stats: pa.Table
    """The load of each bus as the deficit reference and the load blocks read it:
    the market plus every ``c_adic.dat`` record."""
    cadic_records: dict[tuple[int, str, int, int], float]
    buses: dict
    lines: dict
    pumping: dict
    pumping_bounds: pa.Table | None
    penalties: dict
    micro_penalties: network_conv.MicroPenalties
    prod_media_sin: float
    """Mean SIN productivity in MW/(m³/s), as the penalties and the flow
    constraints' slack price read it."""


@dataclass(frozen=True)
class _TemporalStochasticArtifacts:
    """What the ``step("Converting temporal & stochastic")`` phase produces."""

    stages: dict
    config: dict
    initial_conditions: dict
    inflow_history: pa.Table
    water_withdrawal: pa.Table | None
    storage_bounds: pa.Table | None
    capacity_caps: pa.Table | None


@dataclass(frozen=True)
class _ConstraintArtifacts:
    """What the ``step("Converting constraints")`` phase produces."""

    vminop: constraints_conv.VminopResult | None
    electric: constraints_conv.ElectricConstraintResult | None
    flow: GenericConstraintResult | None
    agrint: GenericConstraintResult | None
    load_files: LoadFiles
    line_bounds: pa.Table
    ncs: dict
    ncs_factors: dict
    ncs_stats: pa.Table
    production_models: dict
    hydro_energy_productivity: pa.Table
    tailrace: pa.Table | None
    thermal_bounds: pa.Table | None
    block_loads: dict[tuple[int, int], list[float]]


@dataclass(frozen=True)
class _PenaltyOverrideArtifacts:
    """The penalty-override tables the "Converting constraints" step builds."""

    bus: pa.Table | None
    bus_deficit: pa.Table | None
    hydro: pa.Table | None


def _discover(
    src: Path, study_months: int | None, post_study_months: int | None
) -> tuple[NewaveCase, NewaveIdMap]:
    """The ``step("Discovering files")`` phase: bind *src* into one
    :class:`NewaveCase`, emit its deck-hygiene diagnostics, and build its id map.
    """
    logger.debug("Discovering NEWAVE files from %s", src)
    # Build the parsed-case object once; every converter reads its parsed inputs from
    # ``case`` (each source-model file parsed once and cached).
    case = NewaveCase.from_directory(
        src, study_months=study_months, post_study_months=post_study_months
    )
    tabs = tab_character_diagnostic(case.files.fixed_column_files)
    if tabs is not None:
        dx.emit(tabs, logger=logger)
    unindexed = unindexed_libs_diagnostic(case.files)
    if unindexed is not None:
        dx.emit(unindexed, logger=logger)
    # After the diagnostics above, so a dger.dat a tab breaks still reports the tab;
    # before the id map and every converter, so a *study_months* above the deck
    # stops here with no converter diagnostic ahead of it, and a shortened
    # study's summary leads the converters' diagnostics.
    case.horizon
    for diagnostic in transition_diagnostics(case):
        dx.emit(diagnostic, logger=logger)

    logger.debug("Building NewaveIdMap from %s", src)
    return case, case.id_map


def _convert_core_entities(case: NewaveCase, id_map: NewaveIdMap) -> _EntityArtifacts:
    """The ``step("Converting entities")`` phase: hydros and their geometry,
    thermals, the load statistics, buses, lines, pumping stations, and
    ``penalties.json``.
    """
    logger.debug("Converting hydros")
    hydros_dict = hydro_conv.convert_hydros(case, id_map)

    logger.debug("Generating hydro geometry")
    cadastro = hydro_conv.read_cadastro(case)
    geometry_table = hydro_conv.generate_hydro_geometry(
        cadastro,
        id_map,
        hydro_conv.fpha_reference_volumes(case, cadastro),
        hydros=hydros_dict["hydros"],
    )

    logger.debug("Converting thermals")
    thermals_dict = thermal_conv.convert_thermals(case, id_map)

    logger.debug("Converting load stats")
    cadic_records = stochastic_conv.read_cadic_records(case)
    load_table = stochastic_conv.convert_load_stats(
        case, id_map, additional=stochastic_conv.cadic_totals(cadic_records)
    )

    logger.debug("Converting buses")
    buses_dict = network_conv.convert_buses(
        case,
        id_map,
        reference_load_mw=network_conv.mean_bus_load_mw(load_table, case.horizon),
    )

    micro_penalties = network_conv.micropenalty_values(case)

    logger.debug("Converting lines")
    lines_dict = network_conv.convert_lines(
        case, id_map, micro_penalties=micro_penalties
    )

    logger.debug("Converting pumping stations")
    pumping_inputs = pumping_conv.read_pumping_inputs(case)
    pumping_station_ids = (
        pumping_conv.pumping_station_id_map(pumping_inputs)
        if pumping_inputs is not None
        else {}
    )
    pumping_dict = pumping_conv.convert_pumping_stations(
        case, id_map, pumping_inputs, pumping_station_ids
    )
    pumping_bounds_table = pumping_conv.convert_pumping_bounds(
        case, pumping_inputs, pumping_station_ids
    )

    logger.debug("Converting penalties")
    # DESVIO ("outros usos") + evaporation use MAX_PRODTACUM_SIN (max accumulated ρ at
    # altura máxima, constant); VAZMIN/TURBMN/TURBMX use PROD_MEDIA_SIN (mean PRODT,
    # drifting per CFUGA/CMONT config).
    prod_media_sin = hydro_conv.compute_prodt_sin_mean(case)
    penalties_dict = network_conv.convert_penalties(
        case,
        max_accumulated_productivity=constraints_conv.compute_max_prodtacum_sin(case),
        prod_media_sin=prod_media_sin,
        micro_penalties=micro_penalties,
    )

    return _EntityArtifacts(
        hydros=hydros_dict,
        geometry=geometry_table,
        thermals=thermals_dict,
        load_stats=load_table,
        cadic_records=cadic_records,
        buses=buses_dict,
        lines=lines_dict,
        pumping=pumping_dict,
        pumping_bounds=pumping_bounds_table,
        penalties=penalties_dict,
        micro_penalties=micro_penalties,
        prod_media_sin=prod_media_sin,
    )


def _convert_temporal_and_stochastic(
    case: NewaveCase, id_map: NewaveIdMap
) -> _TemporalStochasticArtifacts:
    """The ``step("Converting temporal & stochastic")`` phase: stages, config,
    initial conditions, the inflow history, and the per-stage hydro bound
    sources.
    """
    logger.debug("Converting stages")
    stages_dict = temporal_conv.convert_stages(case, id_map)

    logger.debug("Converting config")
    config_dict = temporal_conv.convert_config(case)

    logger.debug("Converting initial conditions")
    ic_dict = ic_conv.convert_initial_conditions(case, id_map)

    logger.debug("Converting the hydrological tendency to conditioning windows")
    observation_windows = inflow_windows.convert_recent_observation_windows(
        case, id_map
    )
    if observation_windows:
        ic_dict["recent_observations"] = observation_windows

    logger.debug("Converting inflow history from vazoes.dat")
    inflow_history_table = inflow_windows.convert_inflow_history_windows(case, id_map)
    history_years = temporal_conv.convert_history_years(
        case, id_map, inflow_history_table
    )
    if history_years is not None:
        config_dict["estimation"]["history_years"] = history_years

    logger.debug("Converting water withdrawal")
    withdrawal_table = hydro_conv.convert_water_withdrawal(case, id_map)

    logger.debug("Converting storage bounds from VMAXT/VMINT")
    storage_bounds_table = hydro_conv.convert_storage_bounds(case, id_map)

    logger.debug("Converting per-stage capacity caps")
    capacity_caps_table = hydro_conv.convert_per_stage_capacity_caps(case, id_map)

    return _TemporalStochasticArtifacts(
        stages=stages_dict,
        config=config_dict,
        initial_conditions=ic_dict,
        inflow_history=inflow_history_table,
        water_withdrawal=withdrawal_table,
        storage_bounds=storage_bounds_table,
        capacity_caps=capacity_caps_table,
    )


def _convert_constraints(
    case: NewaveCase,
    id_map: NewaveIdMap,
    load_stats: pa.Table,
    cadic_records: Mapping[tuple[int, str, int, int], float],
    buses: list[dict],
    prod_media_sin: float,
) -> _ConstraintArtifacts:
    """The ``step("Converting constraints")`` phase: the VminOP, electric, flow
    and AGRINT generic constraints over one shared :class:`ConstraintIdAllocator`,
    plus the load files, line and thermal bounds, non-controllable sources,
    production models, energy-productivity overrides, and tailrace curves.
    *load_stats* gives the load blocks the bus deficit depths are sized on,
    *cadic_records* the additional loads, *buses* is the ``buses`` list of
    ``system/buses.json``, which names the loads, and *prod_media_sin* the flow
    constraints' slack price.
    """
    allocator = ConstraintIdAllocator()

    logger.debug("Converting load factors")
    load_factors_dict = stochastic_conv.convert_load_factors(case, id_map)

    logger.debug("Converting VminOP constraints")
    vminop_result = constraints_conv.convert_vminop_constraints(
        case, id_map, allocator=allocator
    )

    block_loads = stochastic_conv.block_loads(
        load_stats, load_factors_dict, case.patamar.numero_patamares or 1
    )
    own_load_stats = stochastic_conv.convert_load_stats(case, id_map, additional={})
    loads = load_files(
        [
            *own_load_entries(own_load_stats, load_factors_dict["load_factors"], buses),
            *stochastic_conv.cadic_load_entries(
                case, id_map, cadic_records, load_factors_dict["load_factors"]
            ),
        ],
        schema_url=novomodelo_schemas.schema_url_for("system/loads.json"),
    )

    logger.debug("Converting electric constraints")
    electric_result = constraints_conv.convert_electric_constraints(
        case, id_map, allocator=allocator
    )

    logger.debug("Converting flow constraints")
    flow_result = constraints_conv.convert_flow_constraints(
        case, id_map, allocator=allocator, prod_media_sin=prod_media_sin
    )

    logger.debug("Converting AGRINT group constraints")
    agrint_result = constraints_conv.convert_agrint_constraints(
        case, id_map, allocator=allocator
    )

    logger.debug("Converting line bounds (folds in per-block exchange factors)")
    line_bounds_table = network_conv.convert_line_bounds(case, id_map)

    logger.debug("Converting non-controllable sources")
    ncs_dict = network_conv.convert_non_controllable_sources(case, id_map)

    logger.debug("Converting NCS block factors")
    ncs_factors_dict = network_conv.convert_ncs_factors(case, id_map)

    logger.debug("Converting NCS stats")
    ncs_stats_table = network_conv.convert_ncs_stats(case, id_map)

    logger.debug("Converting production models")
    production_models_dict = hydro_conv.convert_production_models(case, id_map)

    logger.debug("Converting hydro energy productivity overrides")
    hydro_energy_productivity_table = hydro_conv.convert_hydro_energy_productivity(
        case, id_map
    )

    logger.debug("Converting tailrace curves from polinjus")
    tailrace_table = tailrace_conv.convert_tailrace_curves(case, id_map)

    logger.debug("Converting thermal bounds from expt.dat and manutt.dat")
    thermal_bounds_table = thermal_conv.convert_thermal_bounds(case, id_map)

    return _ConstraintArtifacts(
        vminop=vminop_result,
        electric=electric_result,
        flow=flow_result,
        agrint=agrint_result,
        load_files=loads,
        line_bounds=line_bounds_table,
        ncs=ncs_dict,
        ncs_factors=ncs_factors_dict,
        ncs_stats=ncs_stats_table,
        production_models=production_models_dict,
        hydro_energy_productivity=hydro_energy_productivity_table,
        tailrace=tailrace_table,
        thermal_bounds=thermal_bounds_table,
        block_loads=block_loads,
    )


def _resolve_hydro_bounds(
    hydros_dict: dict,
    temporal: _TemporalStochasticArtifacts,
    id_map: NewaveIdMap,
    modif: Path | None,
) -> pa.Table | None:
    """Merge the per-stage hydro bound sources into ``hydro_bounds.parquet``.

    Resolved before the write phase so the post-emission self-checks see the
    exact table that will be written. *modif* is the ``modif.dat`` whose
    ``VMINT``/``VMAXT`` a refused storage limit comes from.
    """
    hydro_bounds_table = _merge_hydro_bounds(
        temporal.water_withdrawal, temporal.storage_bounds
    )
    hydro_bounds_table = _fold_per_stage_capacity_caps(
        hydro_bounds_table, temporal.capacity_caps
    )

    # Hold every per-stage limit to the plant's declared envelope, so the
    # rule-43 self-check in ``_run_emission_checks`` passes on the result.
    return emission_checks.clamp_hydro_bounds_to_declared(
        hydros_dict,
        hydro_bounds_table,
        source_codes={id_map.hydro_id(code): code for code in id_map.all_hydro_codes},
        raise_to_minimum=True,
        deck_file=modif,
    )


def _convert_penalty_overrides(
    case: NewaveCase,
    id_map: NewaveIdMap,
    entities: _EntityArtifacts,
    block_loads: dict[tuple[int, int], list[float]],
) -> _PenaltyOverrideArtifacts:
    """Build the per-bus, per-bus deficit-depth and per-stage hydro penalty
    overrides."""
    # Per-bus excess-cost override: forbid energy excess at fictitious
    # submarkets (pure transshipment nodes) by pricing it prohibitively.
    bus_penalty_table = network_conv.convert_bus_penalty_overrides(case, id_map)

    bus_deficit_table = network_conv.convert_bus_deficit_overrides(
        case, id_map, block_loads=block_loads
    )

    # Per-stage hydro penalty override: PROD_MEDIA_SIN moves with the temporal
    # (CFUGA/CMONT) productivity overrides, so the ρ_avg-scaled flow-domain hydro
    # penalties vary by stage. Emitted sparsely (only stages/columns that differ
    # from penalties.json).
    hydro_penalty_table = None
    per_stage_sin = _compute_per_stage_sin_productivities(case)
    if per_stage_sin is not None:
        per_stage_rho_avg, per_stage_rho_max_acum = per_stage_sin
        hydro_ids = [
            int(h["id"]) for h in entities.hydros.get("hydros", []) if "id" in h
        ]
        hydro_penalty_table = network_conv.convert_hydro_penalty_overrides(
            case,
            hydro_ids,
            entities.penalties["hydro"],
            per_stage_rho_avg,
            per_stage_rho_max_acum,
            micro_penalties=entities.micro_penalties,
        )
    return _PenaltyOverrideArtifacts(
        bus=bus_penalty_table, bus_deficit=bus_deficit_table, hydro=hydro_penalty_table
    )


def _run_emission_checks(
    entities: _EntityArtifacts,
    temporal: _TemporalStochasticArtifacts,
    constraints: _ConstraintArtifacts,
    hydro_bounds_table: pa.Table | None,
    overrides: _PenaltyOverrideArtifacts,
) -> None:
    """Gate the write phase on the post-emission self-checks.

    They mirror cheap novomodelo load invariants over the in-memory artifacts
    before anything is written. ``novomodelo_bridge.core.emission_checks`` owns
    the rule list.
    """
    hydros_dict = entities.hydros
    bound_families = [
        emission_checks.BoundFamily("Hydro", "hydro_id", hydro_bounds_table),
        emission_checks.BoundFamily(
            "Thermal", "thermal_id", constraints.thermal_bounds
        ),
        emission_checks.BoundFamily("Line", "line_id", constraints.line_bounds),
        emission_checks.BoundFamily(
            "Bus deficit",
            "bus_id",
            overrides.bus_deficit,
            group_column="segment_index",
            key_only=True,
        ),
    ]

    def _run_checks() -> None:
        emission_checks.check_hydro_bounds_no_raising(hydros_dict, hydro_bounds_table)
        emission_checks.check_unit_group_envelope(hydros_dict)
        emission_checks.check_bound_row_uniqueness(bound_families)
        emission_checks.check_bound_block_id_range(temporal.stages, bound_families)
        emission_checks.check_bus_deficit_curves(entities.buses, overrides.bus_deficit)
        emission_checks.check_diversion_has_channel(hydros_dict, hydro_bounds_table)

    emission_checks.run_and_gate(_run_checks)


def _scalar_parameters(constraints: _ConstraintArtifacts) -> dict:
    """Build ``constraints/generic_parameters.json``.

    novomodelo rejects an undeclared @name, so the file always declares the
    per-hydro computed parameters of every hydro a VminOP share references
    or a production model names (for handwritten constraints), plus the
    VminOP curve fractions and coupled-cascade shares.
    """
    vminop_result = constraints.vminop
    vminop_referenced_ids: list[int] = []
    vminop_per_stage_parameters: dict[str, list[float]] = {}
    if vminop_result is not None:
        vminop_referenced_ids = list(vminop_result.referenced_hydro_ids)
        vminop_per_stage_parameters = vminop_result.per_stage_parameters

    all_hydro_ids = sorted(
        set(vminop_referenced_ids)
        | {
            int(m["hydro_id"])
            for m in constraints.production_models.get("production_models", [])
        }
    )
    return scalar_params_conv.build_scalar_parameters(
        all_hydro_ids,
        per_stage=vminop_per_stage_parameters,
    )


def _write_json_outputs(
    writer: CaseWriter,
    entities: _EntityArtifacts,
    temporal: _TemporalStochasticArtifacts,
    constraints: _ConstraintArtifacts,
) -> None:
    """The ``step("Writing JSON")`` phase."""
    writer.write_json("config.json", temporal.config)
    writer.write_json("stages.json", temporal.stages)
    writer.write_json("penalties.json", entities.penalties)
    writer.write_json(
        "boundary_conditions.json",
        plant_keyed_boundary(
            temporal.initial_conditions, None, temporal.stages
        ).boundary_conditions,
    )
    writer.write_json("system/hydros.json", entities.hydros)
    if entities.thermals["thermals"]:
        writer.write_json("system/thermals.json", entities.thermals)
    writer.write_json("system/buses.json", entities.buses)
    if entities.lines["lines"]:
        writer.write_json("system/lines.json", entities.lines)
    writer.write_json("system/pumping_stations.json", entities.pumping)
    writer.write_json("system/non_controllable_sources.json", constraints.ncs)
    writer.write_json("system/loads.json", constraints.load_files.loads)
    writer.write_json(
        "scenarios/non_controllable_factors.json", constraints.ncs_factors
    )

    writer.write_json(
        "system/hydro_production_models.json", constraints.production_models
    )
    writer.write_json(
        "constraints/generic_parameters.json", _scalar_parameters(constraints)
    )


def _write_parquet_outputs(
    writer: CaseWriter,
    entities: _EntityArtifacts,
    temporal: _TemporalStochasticArtifacts,
    constraints: _ConstraintArtifacts,
    hydro_bounds_table: pa.Table | None,
) -> None:
    """Write the ``step("Writing Parquet")`` phase's converted tables, skipping
    the optional ones the case does not ship."""
    writer.write_parquet("system/hydro_geometry.parquet", entities.geometry)

    hydro_energy_productivity_table = constraints.hydro_energy_productivity
    if hydro_energy_productivity_table.num_rows > 0:
        writer.write_parquet(
            "system/hydro_energy_productivity.parquet",
            hydro_energy_productivity_table,
        )

    tailrace_table = constraints.tailrace
    if tailrace_table is not None and tailrace_table.num_rows > 0:
        writer.write_parquet("system/tailrace_curves.parquet", tailrace_table)

    writer.write_parquet("system/load_series.parquet", constraints.load_files.series)
    if constraints.load_files.block_factors is not None:
        writer.write_parquet(
            "system/load_block_factors.parquet",
            constraints.load_files.block_factors,
            round_columns=("factor",),
        )

    writer.write_parquet("scenarios/inflow_history.parquet", temporal.inflow_history)

    writer.write_parquet("constraints/line_bounds.parquet", constraints.line_bounds)

    writer.write_parquet(
        "scenarios/non_controllable_stats.parquet", constraints.ncs_stats
    )

    if hydro_bounds_table is not None:
        writer.write_parquet("constraints/hydro_bounds.parquet", hydro_bounds_table)

    thermal_bounds_table = constraints.thermal_bounds
    if thermal_bounds_table is not None:
        writer.write_parquet("constraints/thermal_bounds.parquet", thermal_bounds_table)

    pumping_bounds_table = entities.pumping_bounds
    if pumping_bounds_table is not None and pumping_bounds_table.num_rows > 0:
        writer.write_parquet("constraints/pumping_bounds.parquet", pumping_bounds_table)


def _write_penalty_overrides(
    writer: CaseWriter, overrides: _PenaltyOverrideArtifacts
) -> None:
    """Write the per-bus, per-bus deficit-depth and per-stage hydro penalty
    overrides."""
    if overrides.bus is not None:
        writer.write_parquet("constraints/penalty_overrides_bus.parquet", overrides.bus)
    if overrides.bus_deficit is not None:
        writer.write_parquet(
            "constraints/penalty_overrides_bus_deficit.parquet", overrides.bus_deficit
        )
    if overrides.hydro is not None:
        writer.write_parquet(
            "constraints/penalty_overrides_hydro.parquet", overrides.hydro
        )


def _write_generic_constraints(
    writer: CaseWriter, constraints: _ConstraintArtifacts
) -> None:
    """Merge the VminOP, electric, flow and AGRINT generic constraints into one
    ``generic_constraints.json``, with the expressions the electric
    constraints read, and one bounds parquet."""
    all_constraints: list[dict] = []
    bounds_tables: list[pa.Table] = []
    expressions: list[dict] = []

    vminop_result = constraints.vminop
    if vminop_result is not None:
        all_constraints.extend(vminop_result.constraints_dict.get("constraints", []))
        bounds_tables.append(vminop_result.bounds)

    electric_result = constraints.electric
    if electric_result is not None:
        all_constraints.extend(electric_result.constraints)
        bounds_tables.append(electric_result.bounds)
        expressions = electric_result.expressions

    flow_result = constraints.flow
    if flow_result is not None:
        all_constraints.extend(flow_result.constraints)
        bounds_tables.append(flow_result.bounds)

    agrint_result = constraints.agrint
    if agrint_result is not None:
        all_constraints.extend(agrint_result.constraints)
        bounds_tables.append(agrint_result.bounds)

    if all_constraints:
        writer.write_json(
            "constraints/generic_constraints.json",
            novomodelo_schemas.generic_constraints_document(
                all_constraints, expressions
            ),
        )

        merged_bounds = pa.concat_tables(bounds_tables)
        writer.write_parquet(
            "constraints/generic_constraint_bounds.parquet", merged_bounds
        )


def _build_report(
    entities: _EntityArtifacts,
    temporal: _TemporalStochasticArtifacts,
    writer: CaseWriter,
) -> ConversionReport:
    return ConversionReport(
        hydro_count=len(entities.hydros.get("hydros", [])),
        thermal_count=len(entities.thermals.get("thermals", [])),
        bus_count=len(entities.buses.get("buses", [])),
        line_count=len(entities.lines.get("lines", [])),
        stage_count=len(temporal.stages.get("stages", [])),
        would_write_paths=[str(p) for p in writer.would_write],
    )


def convert_newave_case(
    src: Path,
    dst: Path,
    *,
    force: bool = False,
    on_phase: Callable[[str], None] | None = None,
    dry_run: bool = False,
    float_digits: int | None = DEFAULT_FLOAT_DIGITS,
    study_months: int | None = None,
    post_study_months: int | None = None,
) -> ConversionReport:
    """Convert a source-model case directory to a Novomodelo case directory.

    Runs under :func:`~novomodelo_bridge.core.conversion.run_conversion`,
    which refuses an occupied output and rolls back a failed run.

    Parameters
    ----------
    src:
        Path to the source model case directory.  Must exist and contain every
        required source-model input file.
    dst:
        Path to the output Novomodelo case directory.  Must not exist or must be
        empty unless *force*.
    dry_run:
        When ``True``, run the full in-memory conversion but write nothing to
        *dst* (no files, no subdirectories). The would-write paths are still
        recorded in :attr:`ConversionReport.would_write_paths`.
    float_digits:
        Significant digits of the floats in the case's JSON files; ``None``
        keeps full precision.
    study_months:
        Number of study stages to convert, counted from the deck's start month;
        the deck's own study months when ``None``.
    post_study_months:
        Number of post-study months, the deck's 12 × ``num_anos_pos_estudo`` when
        ``None``.

    Returns
    -------
    ConversionReport
        Summary of what was converted, including a ``warnings`` list of every
        degraded-input substitution that occurred (empty when the conversion
        ran clean).

    Raises
    ------
    FileNotFoundError
        If *src* does not exist, is not a directory, or a required source-model
        file is missing.
    ~novomodelo_bridge.core.errors.EmissionCheckError
        A ``ValueError``: a post-emission self-check in
        :mod:`novomodelo_bridge.core.emission_checks` found an ``ERROR``-severity
        violation in the converted artifacts. No report is returned.
    ~novomodelo_bridge.core.errors.OutputExistsError
        A ``FileExistsError``: *dst* already holds files and ``force`` is not
        set.
    ~novomodelo_bridge.core.errors.StudyMonthsError
        A ``ValueError``: *study_months* is above the deck's study months.
    """
    return run_conversion(
        lambda: _convert_newave_case_impl(
            src,
            dst,
            on_phase,
            dry_run=dry_run,
            float_digits=float_digits,
            study_months=study_months,
            post_study_months=post_study_months,
        ),
        dst,
        NEWAVE_CLEARED_ARTIFACTS,
        force=force,
        dry_run=dry_run,
    )


def _convert_newave_case_impl(
    src: Path,
    dst: Path,
    on_phase: Callable[[str], None] | None = None,
    *,
    dry_run: bool = False,
    float_digits: int | None = DEFAULT_FLOAT_DIGITS,
    study_months: int | None = None,
    post_study_months: int | None = None,
) -> ConversionReport:
    """Run the conversion pipeline (warning capture handled by the wrapper).

    ``on_phase`` (when given) is called once at each boundary in
    :data:`CONVERSION_PHASE_LABELS`, so the CLI can advance a progress bar without
    the pipeline knowing anything about rendering.

    When ``dry_run`` is ``True``, the build phases run exactly as for a real run,
    but the write phase creates no directories and writes no files; the paths that
    would have been written are still accumulated and recorded on the report.
    """
    step = on_phase if on_phase is not None else (lambda _label: None)

    step("Discovering files")
    case, id_map = _discover(src, study_months, post_study_months)

    step("Converting entities")
    entities = _convert_core_entities(case, id_map)

    step("Converting temporal & stochastic")
    temporal = _convert_temporal_and_stochastic(case, id_map)

    step("Converting constraints")
    constraints = _convert_constraints(
        case,
        id_map,
        entities.load_stats,
        entities.cadic_records,
        entities.buses["buses"],
        entities.prod_media_sin,
    )
    hydro_bounds_table = _resolve_hydro_bounds(
        entities.hydros, temporal, id_map, case.files.modif
    )
    overrides = _convert_penalty_overrides(
        case, id_map, entities, constraints.block_loads
    )
    _run_emission_checks(entities, temporal, constraints, hydro_bounds_table, overrides)

    # Every output path is routed through one ``CaseWriter`` so the
    # would-write listing, the byte format, and the dry-run gate live in
    # exactly one place, rather than guarding ~30 individual write sites.
    writer = CaseWriter(dst, dry_run=dry_run, float_digits=float_digits)

    step("Writing JSON")
    _write_json_outputs(writer, entities, temporal, constraints)

    step("Writing Parquet")
    _write_parquet_outputs(writer, entities, temporal, constraints, hydro_bounds_table)
    _write_penalty_overrides(writer, overrides)
    _write_generic_constraints(writer, constraints)

    return _build_report(entities, temporal, writer)


NEWAVE_CLEARED_ARTIFACTS = ClearedArtifacts(
    subdirs=("system", "scenarios", "constraints"),
    files=(
        "config.json",
        "stages.json",
        "penalties.json",
        "boundary_conditions.json",
        *LEGACY_BOUNDARY_FILES,
        "conversion_manifest.json",
    ),
)
