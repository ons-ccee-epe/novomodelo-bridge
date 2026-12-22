"""Pipeline orchestration: full export from Novomodelo policy to DECOMP binaries."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Self

import numpy as np

from novomodelo_bridge.core.case_identity import (
    CaseIds,
    EntityNames,
    match_policy_hydros,
    pair_by_name,
)
from novomodelo_bridge.core.coupling_auxiliary import is_coupling_auxiliary
from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    counted,
    emit,
    exception_reason,
)
from novomodelo_bridge.core.errors import NovomodeloOutputError
from novomodelo_bridge.dessem.exporters.fcf.content.audit_binary_mirror import (
    content_csv_path,
    write_cortdeco_content_csv,
    write_mapcut_content_csv,
)
from novomodelo_bridge.dessem.exporters.fcf.core.cortdeco_writer import (
    CutInput,
    node_and_iteration,
    storage_coefficients,
    write_cortdeco,
)
from novomodelo_bridge.dessem.exporters.fcf.core.cross_check import (
    CortdecoContents,
    MapcutContents,
    cross_check_pair,
    reject_pair,
)
from novomodelo_bridge.dessem.exporters.fcf.core.infofcf_assembly import (
    GnlDelivery,
    GnlPlant,
    GnlVariation,
    InfofcfOutcome,
    InfofcfUnwritten,
    InfofcfWritten,
    PtoperRecords,
    PtoperVariation,
    SimulationGaps,
    build_infofcf,
)
from novomodelo_bridge.dessem.exporters.fcf.core.infofcf_writer import (
    format_fixed,
    write_infofcf,
)
from novomodelo_bridge.dessem.exporters.fcf.core.inputs_reader import (
    CaseInputs,
    InputReadError,
    StageInfo,
    ThermalInfo,
    anticipated_thermals,
    read_case_inputs,
)
from novomodelo_bridge.dessem.exporters.fcf.core.layout import (
    COST_FIELDS,
    GNL_EXPORT_MIDDLE_OFFSET,
    PHYSICAL_RECORD_FIRST,
    PHYSICAL_RECORD_LAST,
    CutBlockOffsets,
    LayoutError,
    assert_uniform_blocks,
    cortdeco_block_offsets,
    cortdeco_gnl_offset,
    cut_head_indices,
)
from novomodelo_bridge.dessem.exporters.fcf.core.mapcut_writer import (
    MapcutHeader,
    write_mapcut,
)
from novomodelo_bridge.dessem.exporters.fcf.core.mapper import (
    GnlCommittedCost,
    GnlDeliveries,
    GnlSignal,
    GnlSignalledCost,
    InflowLagAudit,
    MappingError,
    SourceGnlThermal,
    check_never_active_hydros,
    cut_building_pools,
    discount_factors,
    downstream_positions,
    first_node_per_stage,
    folded_storage_term,
    gnl_block,
    gnl_committed_costs,
    gnl_drop_audit,
    gnl_lag_months,
    gnl_signalled_costs,
    inflow_lag_drop_audit,
    month_after_study_block_hours,
    never_active_hydro_ids,
    plant_codes,
    refuse_priced_dropped_buckets,
    second_month_after_study_block_hours,
    select_gnl_deliveries,
    select_submarket_buses,
    storage_plant_ids,
    submarket_for_bus,
    tree_indices,
    written_min_storage_hm3,
)
from novomodelo_bridge.dessem.exporters.fcf.core.ptoper_writer import write_ptoper
from novomodelo_bridge.dessem.exporters.fcf.core.reader import (
    PolicyFormatError,
    PolicyManifest,
    StageCutPool,
    nodes_by_pool,
    read_policy,
    select_pools,
)
from novomodelo_bridge.dessem.exporters.fcf.core.travel_time import (
    TravelTimePlant,
    UndatedBucketAudit,
    max_lag,
    release_lag_weights,
    travel_time_plants,
    undated_bucket_audit,
)
from novomodelo_bridge.dessem.exporters.fcf.eco.audit_raw_cuts import emit_eco_csvs
from novomodelo_bridge.dessem.exporters.fcf.manifest import (
    build_export_manifest,
    write_export_manifest,
)
from novomodelo_bridge.novomodelo.readers import read_novomodelo_stage_storage_floors

if TYPE_CHECKING:
    from novomodelo_bridge.dessem.exporters.fcf.source import SourceDeck

_LOG = logging.getLogger(__name__)


def _emit_travel_time_info(
    plants: tuple[TravelTimePlant, ...], undated: UndatedBucketAudit
) -> None:
    """Report the plants whose in-transit water the cuts price (premise P3)."""
    if not plants:
        return
    notes = [
        f"Plant {plant.code}: its water reaches the plant downstream "
        f"{plant.hours} h after release."
        for plant in plants
    ] + [
        "Premise P3: a release spread evenly over its stage arrives "
        "spread evenly over an equally long span; release periods "
        "before the study are as long as its first stage."
    ]
    if undated.total_buckets:
        notes.append(
            "Transit buckets with no arrival window "
            f"({undated.total_buckets}) are Novomodelo's placeholders for water "
            "that would arrive after the study ends; they take no part in "
            "pi_qdefp."
        )
    emit(
        Diagnostic(
            code="dessem-fcf-travel-time-exported",
            severity=Severity.INFO,
            category="FCF export",
            title="Travel-time coefficients exported",
            summary=(
                "The cuts value the water in transit from "
                f"{counted(len(plants), 'plant')}, by the stage it was released "
                f"in, up to {counted(max_lag(plants), 'stage')} back."
            ),
            notes=notes,
        ),
        logger=_LOG,
    )


def _emit_undated_bucket_warning(undated: UndatedBucketAudit) -> None:
    """Warn when cuts price transit buckets premise P3 gives no weight."""
    if not undated.total_priced:
        return
    emit(
        Diagnostic(
            code="dessem-fcf-undated-buckets-priced",
            severity=Severity.WARNING,
            category="FCF export",
            title=(
                "Coefficients on undated transit buckets dropped "
                f"({undated.total_priced})"
            ),
            summary=(
                "The policy's cuts price transit buckets with no arrival window, "
                "and the export leaves those coefficients out of pi_qdefp. The "
                "exported cuts carry no value for the water they priced, so "
                "they can overstate the future cost and are no longer a "
                "guaranteed lower bound on it."
            ),
            notes=[
                f"Pool {count.pool_id}: {counted(count.priced, 'coefficient')} "
                f"on {counted(count.buckets, 'undated bucket')}."
                for count in undated.per_pool
                if count.priced
            ]
            + [
                "Premise P3: a release is priced through the buckets its water "
                "arrives in; a bucket with no arrival window has no release to "
                "charge.",
                "Such coefficients usually mean the case's boundary future-cost "
                "function prices water that arrives after the study ends.",
            ],
        ),
        logger=_LOG,
    )


def _emit_cut_pool_mismatch(trunk_pool_ids: tuple[int, ...], expected: int) -> None:
    """Warn when the pools holding cuts are not the policy's cut-building stages."""
    if len(trunk_pool_ids) == expected:
        return
    emit(
        Diagnostic(
            code="dessem-fcf-cut-pools-unexpected",
            severity=Severity.WARNING,
            category="FCF export",
            title="Cut pools that do not match the policy's stages",
            summary=(
                f"The policy builds cuts on {counted(expected, 'stage')}, but "
                f"{counted(len(trunk_pool_ids), 'pool')} hold cuts past their "
                "warm-start slots, so the exported pair holds the cuts of those "
                "pools only and its stages differ from the policy's."
            ),
            notes=[
                "Pools holding cuts: "
                f"{', '.join(str(pool_id) for pool_id in trunk_pool_ids) or 'none'}."
            ],
        ),
        logger=_LOG,
    )


def _emit_inflow_lag_drop_warning(audit: InflowLagAudit) -> None:
    """Warn when premise P8 drops non-zero-count inflow-lag coefficients."""
    if not audit.total:
        return
    emit(
        Diagnostic(
            code="dessem-fcf-inflow-lag-coefficients-dropped",
            severity=Severity.WARNING,
            category="FCF export",
            title=f"Inflow-lag coefficients dropped ({audit.total})",
            summary=(
                "The policy's cuts carry coefficients on past inflows, which "
                "the export leaves out, so the exported cuts ignore how the "
                "future cost depends on recent inflows and differ from the "
                "policy's."
            ),
            notes=[
                f"Pool {pool_id}: {counted(count, 'coefficient')}."
                for pool_id, count in audit.per_pool
                if count
            ]
            + ["Premise P8: inflow-lag coefficients are dropped and counted."],
        ),
        logger=_LOG,
    )


#: mapcut register 10's cost parcels other than the GNL costs, with the names
#: docs/dessem.md gives them.
_ZERO_COST_PARCELS = {
    "parcela_custo_geracao_termica_minima": "thermal minimum-generation cost",
    "parcela_custo_contrato_importacao_minimo": "import contract minimum cost",
    "parcela_custo_contrato_exportacao_minimo": "export contract minimum cost",
}


def _mapcut_zero_fields_diagnostic(mapcut_name: str) -> Diagnostic:
    """The WARNING listing the mapcut fields premises P1 and P11 write as zeros."""
    return Diagnostic(
        code="dessem-fcf-mapcut-fields-zero",
        severity=Severity.WARNING,
        category="FCF export",
        title=f"{mapcut_name} fields written as zeros",
        summary=(
            f"{mapcut_name} holds zeros in the listed fields, where DECOMP's own "
            "file holds the deck's values, because a Novomodelo policy does not "
            "hold them. How DESSEM uses these fields is not documented, so the "
            "effect on its results is not known."
        ),
        table=DiagnosticTable(
            columns=["Location", "Field", "Premise"],
            rows=[
                [
                    f"records {PHYSICAL_RECORD_FIRST}-{PHYSICAL_RECORD_LAST}",
                    "physical hydro data",
                    "P1",
                ],
                *(
                    ["reg 10, one record per stage", name, "P11"]
                    for name in _ZERO_COST_PARCELS.values()
                ),
            ],
            caption=(
                "Record indices are 0-based; reg numbers are DECOMP's register numbers."
            ),
        ),
    )


_GNL_MISSING_SHORT_LEAD = "lead time shorter than the first stage"
_GNL_MISSING_NO_SLOT = "no slot decided in the first stage"
_GNL_MISSING_NOTES = {
    _GNL_MISSING_SHORT_LEAD: (
        "A plant whose lead time is shorter than the first stage delivers what "
        "it commits there inside that stage, so the policy holds no slot for it "
        "and 0.0 is its exact coefficient."
    ),
    _GNL_MISSING_NO_SLOT: (
        "The policy should hold a slot for the delivery the plant commits in the "
        "first stage and does not; 0.0 is written, so the cuts do not price that "
        "plant's commitment. Check that the policy was produced from this case."
    ),
}


def _emit_gnl_delivery_missing(
    gnl_thermals: Sequence[ThermalInfo],
    source_plants: Sequence[SourceGnlThermal],
    deliveries: GnlDeliveries,
) -> None:
    """Report the GNL plants whose cuts carry 0.0 for want of a delivery slot."""
    stage = deliveries.first_stage
    if stage is None or None not in deliveries.slots:
        return
    rows: list[list[object]] = []
    causes: set[str] = set()
    for thermal, plant, slot in zip(
        gnl_thermals, source_plants, deliveries.slots, strict=True
    ):
        if slot is not None:
            continue
        lead = thermal.lead_time_hours
        assert lead is not None  # anticipated_thermals keeps only thermals with a lead
        cause = (
            _GNL_MISSING_SHORT_LEAD
            if lead < deliveries.first_stage_hours
            else _GNL_MISSING_NO_SLOT
        )
        causes.add(cause)
        rows.append(
            [
                plant.code,
                thermal.name,
                f"{stage.start_date} to {stage.end_date}",
                lead,
                cause,
            ]
        )
    emit(
        Diagnostic(
            code="dessem-fcf-gnl-delivery-missing",
            severity=Severity.WARNING,
            category="FCF export",
            title=f"GNL delivery missing from the policy ({len(rows)})",
            summary=(
                "The listed GNL plants have no coefficient for the delivery they "
                "commit in the case's first stage, so their cuts carry 0.0 for GNL "
                "and infofcf.dat, when written, gives them an FCFFIX GTERF of 0.00."
            ),
            table=DiagnosticTable(
                columns=[
                    "Code",
                    "Name",
                    "First stage",
                    "Lead time (h)",
                    "Cause",
                ],
                rows=rows,
                justify=["right", "left", "left", "right", "left"],
            ),
            notes=[
                note for cause, note in _GNL_MISSING_NOTES.items() if cause in causes
            ],
        ),
        logger=_LOG,
    )


def _first_node_gnl_values(
    cortdeco: CortdecoContents,
    n_nodes: int,
    offsets: CutBlockOffsets,
    deliveries: GnlDeliveries,
) -> dict[int, tuple[float, ...]]:
    """Each delivered GNL entry's R$/MWh values over the first node's written cuts.

    Read from the validated pair, never from the in-memory `CutInput.pi_gnl`,
    which holds novomodelo's sign: `write_cortdeco` owns the on-disk sign and scale.
    """
    first_node = [
        cut
        for cut in cortdeco.cuts
        if not cut.is_extra_record
        and node_and_iteration(cut.record_index, n_nodes)[0] == 0
    ]
    values: dict[int, tuple[float, ...]] = {}
    for entry, slot in enumerate(deliveries.slots):
        if slot is None:
            continue
        index = (
            cortdeco_gnl_offset(offsets, entry, GNL_EXPORT_MIDDLE_OFFSET, 0)
            - offsets.pi_gnl
        )
        values[entry] = tuple(float(cut.pi_gnl[index]) for cut in first_node)
    return values


def _emit_gnl_coefficients_exported(
    cortdeco: CortdecoContents,
    n_nodes: int,
    offsets: CutBlockOffsets,
    deliveries: GnlDeliveries,
    gnl_thermals: Sequence[ThermalInfo],
    source_plants: Sequence[SourceGnlThermal],
    submarket_codes: Sequence[int],
    dropped: int,
) -> None:
    """Report the GNL coefficients the file holds and those it leaves out."""
    values = _first_node_gnl_values(cortdeco, n_nodes, offsets, deliveries)
    rows: list[list[object]] = []
    for entry, (thermal, plant, submarket, slot) in enumerate(
        zip(gnl_thermals, source_plants, submarket_codes, deliveries.slots, strict=True)
    ):
        if slot is None:
            continue
        rows.append(
            [
                plant.code,
                thermal.name,
                submarket,
                f"{slot.start} to {slot.end}",
                slot.hours,
                min(values[entry]),
                max(values[entry]),
            ]
        )
    if not rows:
        return
    notes = [
        "Only the first cut-building node's cuts carry GNL coefficients.",
        "The policy holds one coefficient per delivery; the file divides it by "
        "the delivery's own hours and writes the same value on every load block.",
    ]
    if dropped:
        notes.append(
            f"{dropped} other GNL coefficients of the exported cuts are not "
            "written: the first cut-building node's other deliveries and every "
            "GNL coefficient of the later nodes' cuts. They are not folded into "
            "the cut intercept, so the cuts price those commitments as zero."
        )
    emit(
        Diagnostic(
            code="dessem-fcf-gnl-coefficients-exported",
            severity=Severity.INFO,
            category="FCF export",
            title=f"GNL coefficients exported ({len(rows)})",
            summary=(
                "The cuts of the first cut-building node carry GNL coefficients "
                "for the listed plants, at the delivery each commits in the "
                "case's first stage."
            ),
            table=DiagnosticTable(
                columns=[
                    "Code",
                    "Name",
                    "Submarket",
                    "Delivery",
                    "Hours",
                    "Min R$/MWh",
                    "Max R$/MWh",
                ],
                rows=rows,
                justify=["right", "left", "right", "left", "right", "right", "right"],
            ),
            notes=notes,
        ),
        logger=_LOG,
    )


def _emit_gnl_committed_cost(
    mapcut: MapcutContents,
    costs: Sequence[GnlCommittedCost],
    source_plants: Sequence[SourceGnlThermal],
) -> None:
    """Report each stage's committed GNL cost as read back from `mapcut` register 10."""
    if not source_plants:
        return
    value_field = COST_FIELDS.index("geracao_termica_minima_gerada_gnl")
    rows: list[list[object]] = []
    for index, cost in enumerate(costs):
        entries = [
            f"{plant.code} {plant.name}: " + ("-" if mw is None else f"{mw:g} MW")
            for plant, mw in zip(source_plants, cost.committed_mw, strict=True)
        ]
        rows.append(
            [
                cost.stage.id,
                f"{cost.stage.start_date} to {cost.stage.end_date}",
                cost.hours,
                ", ".join(entries),
                mapcut.cost_records[index][value_field],
            ]
        )
    emit(
        Diagnostic(
            code="dessem-fcf-gnl-committed-cost-exported",
            severity=Severity.INFO,
            category="FCF export",
            title=f"GNL committed cost exported ({len(rows)})",
            summary=(
                "Reg 10 of mapcut holds the cost of the GNL generation "
                "committed before the study for each listed stage."
            ),
            table=DiagnosticTable(
                columns=["Stage", "Period", "Hours", "GNL plants", "10³ R$"],
                rows=rows,
                justify=["right", "left", "right", "left", "right"],
            ),
            notes=[
                "Each stage's value is the sum, over the GNL plants, of the "
                "committed MW times the stage's load-block hours times the "
                "plant's unit cost in the case, in 10³ R$ and not discounted.",
                "A stage no commitment window covers is written as 0.0.",
            ],
        ),
        logger=_LOG,
    )


def _emit_gnl_signalled_cost(
    mapcut: MapcutContents,
    costs: Sequence[GnlSignalledCost],
    signals: Sequence[GnlSignal] | None,
    source_plants: Sequence[SourceGnlThermal],
) -> None:
    """Report each signalling stage's GNL cost as read back from `mapcut` register 10."""
    if not source_plants or not signals:
        return
    value_field = COST_FIELDS.index("geracao_termica_minima_sinalizada_gnl")
    rows: list[list[object]] = []
    for index, cost in enumerate(costs):
        if cost.month_start is None:
            continue
        entries = [
            f"{plant.code} {plant.name}: {signal.mw:g} MW x {share}"
            for plant, signal, share in zip(
                source_plants, signals, cost.shares, strict=True
            )
        ]
        rows.append(
            [
                cost.stage.id,
                f"{cost.month_start:%Y-%m}",
                cost.hours,
                ", ".join(entries),
                f"{cost.discount:.6f}",
                mapcut.cost_records[index][value_field],
            ]
        )
    emit(
        Diagnostic(
            code="dessem-fcf-gnl-signalled-cost-exported",
            severity=Severity.INFO,
            category="FCF export",
            title=f"GNL signalled cost exported ({len(rows)})",
            summary=(
                "Reg 10 of mapcut holds the cost of the GNL generation each "
                "listed stage signals past the study; the other stages hold 0.0."
            ),
            table=DiagnosticTable(
                columns=[
                    "Stage",
                    "Month",
                    "Hours",
                    "GNL plants",
                    "Discount factor",
                    "10³ R$",
                ],
                rows=rows,
                justify=["right", "left", "right", "left", "right", "right"],
                caption="Stage ids are 0-based.",
            ),
            notes=[
                "Each plant's MW is its FCFFIX GTERF value in infofcf.dat, the "
                "generation the first stage decides for the delivery the cuts "
                "price; it stands for the whole month.",
                "The first stage prices the month after the study, for the "
                "share of that month's deliveries the study decides rather than "
                "those committed before it, discounted to the month's first day. "
                "The last stage prices the month after that one whole, at its "
                "own discount factor.",
                "Each value is the sum, over the GNL plants, of the MW times the "
                "share times the month's hours times the plant's unit cost in "
                "the case, in 10³ R$. The month's hours are DECOMP's mean month of "
                "730.5 h, split by the patamar durations of the deck's cortesh.dat.",
            ],
        ),
        logger=_LOG,
    )


def _emit_gnl_submarket_repeated(
    submarket_codes: Sequence[int], source_plants: Sequence[SourceGnlThermal]
) -> None:
    """Report GNL plants that share a submarket code."""
    plants_by_submarket: dict[int, list[int]] = {}
    for submarket, plant in zip(submarket_codes, source_plants, strict=True):
        plants_by_submarket.setdefault(submarket, []).append(plant.code)
    rows: list[list[object]] = [
        [submarket, ", ".join(str(code) for code in codes)]
        for submarket, codes in sorted(plants_by_submarket.items())
        if len(codes) > 1
    ]
    if not rows:
        return
    emit(
        Diagnostic(
            code="dessem-fcf-gnl-submarket-repeated",
            severity=Severity.WARNING,
            category="FCF export",
            title=f"GNL plants sharing a submarket ({len(rows)})",
            summary="The listed submarkets hold more than one GNL plant.",
            table=DiagnosticTable(
                columns=["Submarket", "GNL plants"],
                rows=rows,
                justify=["right", "left"],
            ),
            notes=[
                "Each plant keeps its own entry in the file. Readers that key the "
                "GNL block by submarket code merge the plants of a submarket."
            ],
        ),
        logger=_LOG,
    )


class ExportPhase(StrEnum):
    """The phases of an export run in order, each valued as the label progress
    shows and carrying the step name a failure reports."""

    step_name: str

    def __new__(cls, label: str, step_name: str) -> Self:
        member = str.__new__(cls, label)
        member._value_ = label
        member.step_name = step_name
        return member

    READING_INPUTS = ("Reading inputs", "read settings-derived inputs")
    READING_POLICY = ("Reading policy checkpoint", "read the policy checkpoint")
    SELECTING_POOLS = ("Selecting pools", "select the trunk pools")
    VALIDATING_PREMISES = ("Validating premises", "validate premises")
    READING_SIMULATION = ("Reading simulation results", "assemble infofcf.dat")
    EMITTING_ECO_CSVS = ("Emitting ECO CSVs", "emit ECO CSVs")
    BUILDING_MAPPINGS = ("Building mappings", "build mapping quantities")
    ASSEMBLING_MAPCUT_HEADER = ("Assembling mapcut header", "assemble mapcut header")
    WRITING_MAPCUT = ("Writing mapcut", "write mapcut")
    ASSEMBLING_CUT_INPUTS = ("Assembling cut inputs", "assemble cut inputs")
    WRITING_CORTDECO = ("Writing cortdeco", "write cortdeco")
    CROSS_CHECKING_PAIR = ("Cross-checking pair", "cross-check the pair")
    WRITING_INFOFCF = ("Writing infofcf.dat", "write infofcf.dat")
    WRITING_PTOPER = ("Writing ptoper.dat", "write ptoper.dat")
    WRITING_CONTENT_CSVS = ("Writing content CSVs", "write content CSVs")
    WRITING_MANIFEST = ("Writing manifest", "write export manifest")


EXPORT_PHASE_LABELS: tuple[str, ...] = tuple(phase.value for phase in ExportPhase)


@dataclass(frozen=True)
class ExportSettings:
    """Export pipeline settings."""

    eco_subdirectory: str = "eco"
    content_subdirectory: str = "content"
    include_terminal_pool: bool = False
    emit_audit_csv: bool = False


class ProtectedOutputs(NamedTuple):
    """The files an export replaces only under ``--force``, in the order the
    guard names them."""

    mapcut: Path
    cortdeco: Path
    infofcf: Path
    ptoper: Path
    manifest: Path


def protected_output_paths(output_dir: Path, revision: str) -> ProtectedOutputs:
    """The files an export of *revision* writes into *output_dir* that it
    refuses to overwrite without ``--force``.

    The content CSVs and the ECO directory are not among them.
    """
    return ProtectedOutputs(
        mapcut=output_dir / f"mapcut.{revision}",
        cortdeco=output_dir / f"cortdeco.{revision}",
        infofcf=output_dir / "infofcf.dat",
        ptoper=output_dir / "ptoper.dat",
        manifest=output_dir / "export_manifest.json",
    )


@dataclass(frozen=True)
class OutputPaths:
    """Paths to output artifacts."""

    mapcut: Path
    cortdeco: Path
    manifest: Path
    infofcf: Path
    ptoper: Path
    mapcut_content: Path
    cortdeco_content: Path


def _resolve_output_paths(
    output_dir: Path, revision: str, settings: ExportSettings
) -> OutputPaths:
    """Resolve all output paths."""
    protected = protected_output_paths(output_dir, revision)
    return OutputPaths(
        mapcut=protected.mapcut,
        cortdeco=protected.cortdeco,
        manifest=protected.manifest,
        infofcf=protected.infofcf,
        ptoper=protected.ptoper,
        mapcut_content=content_csv_path(
            output_dir, settings.content_subdirectory, "mapcut_content.csv"
        ),
        cortdeco_content=content_csv_path(
            output_dir, settings.content_subdirectory, "cortdeco_content.csv"
        ),
    )


@contextmanager
def _log_step(step_name: str) -> Generator[None, None, None]:
    """Context manager that logs step start/finish with timing."""
    _LOG.info("starting: %s", step_name)
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        _LOG.info("finished: %s (%.3fs)", step_name, elapsed)


def _write_failure_manifest(
    case_dir: Path,
    source: SourceDeck,
    settings: ExportSettings,
    paths: OutputPaths,
    failed_step: str,
) -> None:
    """Write a failure manifest, suppressing errors."""
    try:
        manifest = build_export_manifest(
            case_path=case_dir,
            source_path=source.directory,
            revision=source.revision,
            settings_snapshot=asdict(settings),
            outputs={
                "mapcut": paths.mapcut,
                "cortdeco": paths.cortdeco,
            },
            status="failed",
            failed_step=failed_step,
        )
        write_export_manifest(manifest, paths.manifest)
    except OSError as exc:
        emit(
            Diagnostic(
                code="dessem-fcf-failure-manifest-unwritten",
                severity=Severity.WARNING,
                category="Export failure",
                title=f"{paths.manifest.name} could not be written",
                summary=(
                    f"The export failed, and {paths.manifest.name} could not "
                    "record the failure either, so the file is missing or still "
                    "describes an earlier export."
                ),
                notes=[f"Reason: {exception_reason(exc)}"],
            ),
            logger=_LOG,
        )


def _assemble_mapcut_header(
    manifest: PolicyManifest,
    pools: dict,
    trunk_pool_ids: tuple[int, ...],
    inputs: CaseInputs,
    plant_ids: tuple[int, ...],
    hydro_codes: tuple[int, ...],
    gnl_thermals: tuple,
    gnl_submarket_codes: tuple[int, ...],
    gnl_lags: tuple[int, ...],
    gnl_patamar_hours: tuple[float, ...],
    gnl_committed_cost: tuple[float, ...],
    gnl_signalled_cost: tuple[float, ...],
    n_patamares: int,
    travel_time: tuple[TravelTimePlant, ...],
) -> MapcutHeader:
    """Assemble the mapcut header from all sources."""

    n_nodes = len(trunk_pool_ids)
    numero_cortes = sum(
        pools[pid].populated_count - pools[pid].warm_start_count
        for pid in trunk_pool_ids
    )
    numero_cenarios = len(manifest.nodes)
    n_estagios = manifest.num_stages

    patamares_gnl = tuple(n_patamares for _ in gnl_thermals)

    factors = discount_factors(inputs.stages, inputs.annual_discount_rate)

    heads = cut_head_indices(numero_cortes, n_nodes, numero_cenarios)

    start_date = inputs.stages[0].start_date
    dia = int(start_date[8:10])
    mes = int(start_date[5:7])
    ano = int(start_date[0:4])

    return MapcutHeader(
        numero_iteracoes=manifest.completed_iterations,
        numero_cortes=numero_cortes,
        numero_submercados=len(select_submarket_buses(inputs.buses)),
        numero_uhes=len(hydro_codes),
        numero_cenarios=numero_cenarios,
        numero_estagios=n_estagios,
        numero_semanas=n_nodes,
        dia=dia,
        mes=mes,
        ano=ano,
        codigos_uhes=hydro_codes,
        codigos_uhes_jusante=downstream_positions(inputs.hydros, plant_ids),
        indice_no_arvore=tree_indices(manifest),
        indice_primeiro_no_estagio=first_node_per_stage(manifest),
        patamares_por_estagio=tuple(len(s.blocks) for s in inputs.stages),
        registro_ultimo_corte_no=heads,
        codigos_submercados_gnl=gnl_submarket_codes,
        lag_meses_gnl=gnl_lags,
        patamares_gnl=patamares_gnl,
        gnl_patamar_hours=gnl_patamar_hours,
        taxa_desconto=factors,
        geracao_termica_minima_gerada_gnl=gnl_committed_cost,
        geracao_termica_minima_sinalizada_gnl=gnl_signalled_cost,
        tempo_viagem=travel_time,
    )


def _assemble_cuts(
    pools: dict,
    trunk_pool_ids: tuple[int, ...],
    plant_ids: tuple[int, ...],
    omitted_storage: frozenset[int],
    folded_storage_hm3: Mapping[int, Mapping[int, float]],
    offsets: Any,
    travel_time: tuple[TravelTimePlant, ...],
    stages: tuple[StageInfo, ...],
    gnl_deliveries: GnlDeliveries,
) -> list[list[CutInput]]:
    """Assemble cut inputs from pools.

    *folded_storage_hm3* holds, per pool id, the volume each folded hydro's
    storage is valued at in that pool's cuts.
    """
    cuts: list[list[CutInput]] = []
    for pool_id in trunk_pool_ids:
        pool = pools[pool_id]
        release_weights = release_lag_weights(
            pool.slots, travel_time, stages, pool.graph_stage_id, pool_id
        )
        node_cuts: list[CutInput] = []
        for piece in pool.pieces:
            if piece.slot_index < pool.warm_start_count:
                continue
            # Only the first cut-building node prices the first-stage delivery.
            pi_gnl = (
                gnl_block(gnl_deliveries, piece.coefficients, offsets)
                if pool_id == trunk_pool_ids[0]
                else np.zeros(offsets.ncoef - offsets.pi_gnl)
            )
            node_cuts.append(
                CutInput(
                    intercept=piece.intercept
                    + folded_storage_term(
                        piece, pool.slots, folded_storage_hm3[pool_id]
                    ),
                    pi_varm=storage_coefficients(
                        piece, pool.slots, plant_ids, omitted_storage
                    ),
                    pi_qdefp=release_weights @ piece.coefficients,
                    pi_gnl=pi_gnl,
                )
            )
        cuts.append(node_cuts)
    return cuts


@dataclass
class _ExportProgress:
    """The step an export run is in, which ``run_export``'s failure handlers read."""

    on_phase: Callable[[str], None] | None
    current_step: str = "create the output directory"
    unvalidated_pair_published: bool = False
    stale_removed: list[Path] = field(default_factory=list)
    rejected: list[Path] = field(default_factory=list)

    @contextmanager
    def step(self, phase: ExportPhase) -> Generator[None, None, None]:
        """Enter *phase*, report its label, log timing."""
        self.current_step = phase.step_name
        if self.on_phase is not None:
            self.on_phase(phase.value)
        with _log_step(phase.step_name):
            yield


@dataclass(frozen=True)
class _ExportPlan:
    """What the binary pair, infofcf.dat, ptoper.dat, the GNL reports and the content CSVs come from."""

    pools: dict[int, StageCutPool]
    trunk_pool_ids: tuple[int, ...]
    plant_ids: tuple[int, ...]
    omitted_storage: frozenset[int]
    folded_storage_hm3: Mapping[int, Mapping[int, float]]
    travel_time: tuple[TravelTimePlant, ...]
    stages: tuple[StageInfo, ...]
    n_patamares: int
    offsets: CutBlockOffsets
    header: MapcutHeader
    gnl_thermals: tuple[ThermalInfo, ...]
    gnl_deliveries: GnlDeliveries
    gnl_dropped: int
    committed_costs: tuple[GnlCommittedCost, ...]
    signalled_costs: tuple[GnlSignalledCost, ...]
    infofcf: InfofcfOutcome


def _build_infofcf(
    case_dir: Path,
    inputs: CaseInputs,
    source: SourceDeck,
    case_ids: CaseIds,
    travel_time: tuple[TravelTimePlant, ...],
    gnl_thermals: Sequence[ThermalInfo],
    gnl_lags: Sequence[int],
    gnl_deliveries: GnlDeliveries,
    gnl_patamar_hours: Sequence[float],
) -> InfofcfOutcome:
    submarket_buses = select_submarket_buses(inputs.buses)
    return build_infofcf(
        case_dir / "output",
        stages=inputs.stages,
        buses=submarket_buses,
        travel_time_codes=tuple(plant.code for plant in travel_time),
        gnl_plants=tuple(
            GnlPlant(
                code=plant.code,
                name=plant.name,
                thermal_id=thermal.id,
                bus_id=thermal.bus_id,
                lag=lag,
                delivery=None if slot is None else GnlDelivery(slot.start, slot.end),
            )
            for thermal, plant, lag, slot in zip(
                gnl_thermals,
                source.gnl_thermals,
                gnl_lags,
                gnl_deliveries.slots,
                strict=True,
            )
        ),
        gnl_block_hours=gnl_patamar_hours,
        submarket_codes={
            bus.id: submarket_for_bus(bus.id, case_ids) for bus in submarket_buses
        },
    )


def _gnl_signals(infofcf: InfofcfOutcome) -> tuple[GnlSignal, ...] | None:
    """The simulation's GNL decisions, or ``None`` when infofcf.dat is not written."""
    match infofcf:
        case InfofcfWritten(gnl_signals=signals):
            return signals
        case InfofcfUnwritten():
            return None


def _drop_never_active(
    inputs: CaseInputs, source: SourceDeck
) -> tuple[CaseInputs, SourceDeck, frozenset[int], dict[int, float]]:
    """Leave out the hydros that never enter the horizon (P16).

    Returns the case and deck without them, their ids, and their initial
    storage in hm³, which each cut's intercept takes.
    """
    dropped = never_active_hydro_ids(inputs.hydros, len(inputs.stages))
    check_never_active_hydros(
        inputs.hydros, source.hydros, source.dormant_codes, dropped
    )
    for hydro in inputs.hydros:
        if hydro.id in dropped and hydro.id not in inputs.initial_storage_hm3:
            raise MappingError(
                f"hydro {hydro.id} ({hydro.name}, plant "
                f"{source.hydros[hydro.id].code}) never enters the horizon "
                "but the case's boundary_conditions.json (or deprecated "
                "initial_conditions.json) holds no storage for it"
            )
    never_active_storage_hm3 = {
        hydro_id: inputs.initial_storage_hm3[hydro_id] for hydro_id in sorted(dropped)
    }
    return (
        replace(inputs, hydros=tuple(h for h in inputs.hydros if h.id not in dropped)),
        replace(
            source,
            hydros={i: h for i, h in source.hydros.items() if i not in dropped},
        ),
        dropped,
        never_active_storage_hm3,
    )


def _plan_export(
    case_dir: Path,
    source: SourceDeck,
    output_dir: Path,
    settings: ExportSettings,
    progress: _ExportProgress,
) -> _ExportPlan:
    """Read the case and its policy, check the premises, and lay out the pair."""
    with progress.step(ExportPhase.READING_INPUTS):
        inputs = read_case_inputs(case_dir)
        case_ids = pair_by_name(
            source.names,
            EntityNames(
                hydros={hydro.id: hydro.name for hydro in inputs.hydros},
                buses={bus.id: bus.name for bus in inputs.buses},
            ),
        )
        inputs, source, dropped, never_active_storage_hm3 = _drop_never_active(
            inputs, source.with_case_ids(case_ids)
        )

    with progress.step(ExportPhase.READING_POLICY):
        checkpoint = read_policy(case_dir)
        manifest = checkpoint.manifest

    with progress.step(ExportPhase.SELECTING_POOLS):
        pool_ids = sorted(nodes_by_pool(manifest))
        pools = select_pools(
            checkpoint, pool_ids, include_terminal=settings.include_terminal_pool
        )
        trunk_pool_ids = cut_building_pools(pools)
        if not trunk_pool_ids:
            raise PolicyFormatError(
                "no pool of the policy checkpoint holds cuts past its warm-start "
                "slots, so the run trained no cuts and there is no trunk to export"
            )
        refuse_priced_dropped_buckets(pools, trunk_pool_ids, dropped)
        _emit_cut_pool_mismatch(trunk_pool_ids, len(pool_ids) - 1)
        terminal_pool_id = pool_ids[-1]

    with progress.step(ExportPhase.VALIDATING_PREMISES):
        travel_time = travel_time_plants(
            inputs.hydros, source.hydros, source.travel_time_codes, inputs.stages
        )
        undated = undated_bucket_audit(
            {pool_id: pools[pool_id] for pool_id in trunk_pool_ids}
        )
        _emit_travel_time_info(travel_time, undated)
        _emit_undated_bucket_warning(undated)

        _emit_inflow_lag_drop_warning(inflow_lag_drop_audit(pools))

        gnl_thermals = anticipated_thermals(inputs)
        gnl_lags = gnl_lag_months(gnl_thermals, source.gnl_thermals)
        gnl_deliveries = select_gnl_deliveries(
            pools[trunk_pool_ids[0]], gnl_thermals, inputs.stages
        )
        _emit_gnl_delivery_missing(gnl_thermals, source.gnl_thermals, gnl_deliveries)
        gnl_drop = gnl_drop_audit(pools, trunk_pool_ids, gnl_deliveries)
        committed_costs = gnl_committed_costs(
            inputs.stages, gnl_thermals, inputs.past_anticipated_commitments
        )
        n_patamares = assert_uniform_blocks(tuple(len(s.blocks) for s in inputs.stages))
        gnl_patamar_hours = (
            month_after_study_block_hours(
                inputs.stages, source.patamar_fractions, n_patamares
            )
            if gnl_thermals
            else ()
        )
        gnl_next_month_hours = (
            second_month_after_study_block_hours(
                inputs.stages, source.patamar_fractions, n_patamares
            )
            if gnl_thermals and len(inputs.stages) > 1
            else ()
        )

    with progress.step(ExportPhase.READING_SIMULATION):
        infofcf = _build_infofcf(
            case_dir,
            inputs,
            source,
            case_ids,
            travel_time,
            gnl_thermals,
            gnl_lags,
            gnl_deliveries,
            gnl_patamar_hours,
        )

    with progress.step(ExportPhase.EMITTING_ECO_CSVS):
        if settings.emit_audit_csv:
            emit_eco_csvs(
                pools,
                pool_ids,
                output_dir,
                settings.eco_subdirectory,
                terminal_pool_id,
                settings.include_terminal_pool,
            )

    with progress.step(ExportPhase.BUILDING_MAPPINGS):
        storage_ids = storage_plant_ids(pools[trunk_pool_ids[0]].slots)
        # A coupling auxiliary plant's storage is held at zero, so leaving its
        # axis out changes no cut's value.
        omitted_storage = dropped | frozenset(
            filter(is_coupling_auxiliary, storage_ids)
        )
        plant_ids = tuple(h for h in storage_ids if h not in omitted_storage)
        match_policy_hydros(plant_ids, source.hydros.keys())
        hydro_codes = plant_codes(plant_ids, source.hydros)
        stage_floors_hm3 = read_novomodelo_stage_storage_floors(case_dir / "output")
        folded_storage_hm3: dict[int, Mapping[int, float]] = {}
        for pool_id in trunk_pool_ids:
            written_hm3 = written_min_storage_hm3(
                inputs.hydros,
                plant_ids,
                source.reservoir_min_storage_hm3,
                pools[pool_id].graph_stage_id,
                len(inputs.stages),
                stage_floors_hm3=stage_floors_hm3,
            )
            if both := never_active_storage_hm3.keys() & written_hm3.keys():
                raise ValueError(
                    f"hydros {sorted(both)} are both left out of the pair and written to it"
                )
            folded_storage_hm3[pool_id] = {**never_active_storage_hm3, **written_hm3}

        # P6: GNL submarket codes
        gnl_submarket_codes = tuple(
            submarket_for_bus(t.bus_id, case_ids) for t in gnl_thermals
        )
        _emit_gnl_submarket_repeated(gnl_submarket_codes, source.gnl_thermals)

        offsets = cortdeco_block_offsets(
            n_uhes=len(hydro_codes),
            n_utv=len(travel_time),
            max_lag=max_lag(travel_time),
            n_sbm_gnl=len(gnl_submarket_codes),
            n_estagios=manifest.num_stages,
            n_patamares=n_patamares,
        )

    with progress.step(ExportPhase.ASSEMBLING_MAPCUT_HEADER):
        signalled_costs = gnl_signalled_costs(
            inputs.stages,
            gnl_thermals,
            _gnl_signals(infofcf),
            inputs.past_anticipated_commitments,
            gnl_patamar_hours,
            gnl_next_month_hours,
            inputs.annual_discount_rate,
        )
        header = _assemble_mapcut_header(
            manifest,
            pools,
            trunk_pool_ids,
            inputs,
            plant_ids,
            hydro_codes,
            gnl_thermals,
            gnl_submarket_codes,
            gnl_lags,
            gnl_patamar_hours,
            tuple(cost.value for cost in committed_costs),
            tuple(cost.value for cost in signalled_costs),
            n_patamares,
            travel_time,
        )

    return _ExportPlan(
        pools=pools,
        trunk_pool_ids=trunk_pool_ids,
        plant_ids=plant_ids,
        omitted_storage=omitted_storage,
        folded_storage_hm3=folded_storage_hm3,
        travel_time=travel_time,
        stages=inputs.stages,
        n_patamares=n_patamares,
        offsets=offsets,
        header=header,
        gnl_thermals=gnl_thermals,
        gnl_deliveries=gnl_deliveries,
        gnl_dropped=gnl_drop.total,
        committed_costs=committed_costs,
        signalled_costs=signalled_costs,
        infofcf=infofcf,
    )


def _remove_stale(path: Path) -> bool:
    """Delete *path* if it exists, and say whether it did."""
    existed = path.exists()
    path.unlink(missing_ok=True)
    return existed


def _write_validated_pair(
    plan: _ExportPlan, paths: OutputPaths, progress: _ExportProgress
) -> tuple[MapcutContents, CortdecoContents]:
    """Write mapcut and cortdeco, then cross-check the pair as read back."""
    with progress.step(ExportPhase.WRITING_MAPCUT):
        # Deleted before the pair is marked published, so that a failed deletion
        # does not rename the earlier pair to .rejected in `run_export`.
        for stale in (paths.infofcf, paths.ptoper):
            if _remove_stale(stale):
                progress.stale_removed.append(stale)
        progress.unvalidated_pair_published = True
        write_mapcut(plan.header, paths.mapcut)

    with progress.step(ExportPhase.ASSEMBLING_CUT_INPUTS):
        cuts = _assemble_cuts(
            plan.pools,
            plan.trunk_pool_ids,
            plan.plant_ids,
            plan.omitted_storage,
            plan.folded_storage_hm3,
            plan.offsets,
            plan.travel_time,
            plan.stages,
            plan.gnl_deliveries,
        )

    with progress.step(ExportPhase.WRITING_CORTDECO):
        write_cortdeco(
            cuts,
            paths.cortdeco,
            numero_cortes=plan.header.numero_cortes,
            offsets=plan.offsets,
        )

    with progress.step(ExportPhase.CROSS_CHECKING_PAIR):
        contents = cross_check_pair(paths.mapcut, paths.cortdeco)
        progress.unvalidated_pair_published = False
    return contents


def _emit_gnl_reports(
    plan: _ExportPlan,
    source_plants: Sequence[SourceGnlThermal],
    mapcut_contents: MapcutContents,
    cortdeco_contents: CortdecoContents,
) -> None:
    """Report the GNL values the validated pair holds."""
    n_nodes = len(plan.trunk_pool_ids)
    _emit_gnl_coefficients_exported(
        cortdeco_contents,
        n_nodes,
        plan.offsets,
        plan.gnl_deliveries,
        plan.gnl_thermals,
        source_plants,
        plan.header.codigos_submercados_gnl,
        plan.gnl_dropped,
    )
    _emit_gnl_committed_cost(mapcut_contents, plan.committed_costs, source_plants)
    _emit_gnl_signalled_cost(
        mapcut_contents, plan.signalled_costs, _gnl_signals(plan.infofcf), source_plants
    )


_STALE_REMOVED_NOTE = (
    "An earlier {name} in the output directory was deleted so that "
    "it is not read with the new pair."
)


def _stale_removed_notes(progress: _ExportProgress) -> list[str]:
    return [
        _STALE_REMOVED_NOTE.format(name=path.name) for path in progress.stale_removed
    ]


_SIGNALLED_COST_ZERO_NOTE = (
    "Reg 10 of mapcut holds 0.0 for the signalled GNL generation in every "
    "stage, since the simulation's GNL decisions price it."
)


def _emit_infofcf_unwritten(
    gaps: SimulationGaps,
    paths: OutputPaths,
    stale_notes: Sequence[str],
    *,
    has_gnl: bool,
) -> None:
    """Report an export that wrote the pair without infofcf.dat and ptoper.dat."""
    table = (
        DiagnosticTable(
            columns=[
                "File",
                "Entity ID",
                "Stage",
                "Block",
                "Scenarios without a value",
            ],
            rows=[
                [
                    value.file,
                    value.entity_id,
                    value.stage_id,
                    "-" if value.block_id is None else value.block_id,
                    ", ".join(str(scenario) for scenario in value.scenarios),
                ]
                for value in gaps.missing
            ],
            justify=["left", "right", "right", "right", "left"],
            caption="Stage and block ids are 0-based.",
        )
        if gaps.missing
        else None
    )
    notes = [
        *gaps.problems,
        *([_SIGNALLED_COST_ZERO_NOTE] if has_gnl else []),
        *stale_notes,
    ]
    emit(
        Diagnostic(
            code="dessem-fcf-infofcf-unwritten",
            severity=Severity.WARNING,
            category="FCF export",
            title=(
                f"infofcf.dat and ptoper.dat not written ({len(gaps.missing)})"
                if gaps.missing
                else "infofcf.dat and ptoper.dat not written"
            ),
            summary=(
                "The case's simulation output is absent, unreadable or "
                f"incomplete, so the export wrote {paths.mapcut.name} and "
                f"{paths.cortdeco.name} without infofcf.dat and ptoper.dat, and "
                "DESSEM reads no FCFFIX GTERF, BENFUT or PTOPER record from this "
                "export."
            ),
            table=table,
            notes=notes,
        ),
        logger=_LOG,
    )


def _emit_gnl_generation_varies(variation: Sequence[GnlVariation]) -> None:
    """Report the GNL plants whose decided delivery differs between the scenarios."""
    if not variation:
        return
    emit(
        Diagnostic(
            code="dessem-fcf-gnl-generation-varies",
            severity=Severity.WARNING,
            category="FCF export",
            title=f"GNL generation varies across scenarios ({len(variation)})",
            summary=(
                "The listed GNL plants decide a different generation across the "
                "simulation scenarios for the delivery the first study stage "
                "commits, so infofcf.dat's FCFFIX GTERF records carry the "
                "probability-weighted mean, and DESSEM sees one value where the "
                "scenarios differ."
            ),
            table=DiagnosticTable(
                columns=[
                    "Code",
                    "Name",
                    "Delivery",
                    "Mean (MW)",
                    "Min (MW)",
                    "Max (MW)",
                ],
                rows=[
                    [
                        plant.code,
                        plant.name,
                        f"{plant.delivery.start} to {plant.delivery.end}",
                        format_fixed(plant.mean),
                        format_fixed(plant.minimum),
                        format_fixed(plant.maximum),
                    ]
                    for plant in variation
                ],
                justify=["right", "left", "left", "right", "right", "right"],
            ),
        ),
        logger=_LOG,
    )


def _emit_ptoper_removed(paths: OutputPaths) -> None:
    """Report the earlier ptoper.dat deleted from a case that has no GNL plant."""
    emit(
        Diagnostic(
            code="dessem-fcf-ptoper-removed",
            severity=Severity.INFO,
            category="FCF export",
            title="Earlier ptoper.dat deleted",
            summary=(
                f"The output directory held a {paths.ptoper.name} and the case "
                "has no GNL plant, so --force deleted it and the export wrote "
                "no replacement; DESSEM reads no PTOPER record from this export."
            ),
        ),
        logger=_LOG,
    )


def _emit_ptoper_generation_varies(variation: Sequence[PtoperVariation]) -> None:
    """Report the GNL plants whose first-stage generation differs between the
    scenarios or the blocks."""
    if not variation:
        return
    emit(
        Diagnostic(
            code="dessem-fcf-ptoper-generation-varies",
            severity=Severity.WARNING,
            category="FCF export",
            title=f"GNL generation varies over the first study stage ({len(variation)})",
            summary=(
                "The listed GNL plants generate differently across the simulation "
                "scenarios or the load blocks of the first study stage, so "
                "ptoper.dat fixes the mean weighted by scenario probability and "
                "block hours, and DESSEM sees one value where they differ."
            ),
            table=DiagnosticTable(
                columns=["Code", "Name", "Mean (MW)", "Min (MW)", "Max (MW)"],
                rows=[
                    [
                        plant.code,
                        plant.name,
                        format_fixed(plant.mean),
                        format_fixed(plant.minimum),
                        format_fixed(plant.maximum),
                    ]
                    for plant in variation
                ],
                justify=["right", "left", "right", "right", "right"],
            ),
        ),
        logger=_LOG,
    )


def _write_content_csvs(
    plan: _ExportPlan,
    mapcut_contents: MapcutContents,
    cortdeco_contents: CortdecoContents,
    paths: OutputPaths,
) -> None:
    """Write the audit CSV mirrors of the read-back pair."""
    write_mapcut_content_csv(mapcut_contents, paths.mapcut_content)
    write_cortdeco_content_csv(
        cortdeco_contents,
        paths.cortdeco_content,
        hydro_codes=plan.header.codigos_uhes,
        submarket_codes=plan.header.codigos_submercados_gnl,
        n_estagios=plan.header.numero_estagios,
        n_patamares=plan.n_patamares,
        travel_time_codes=tuple(plant.code for plant in plan.travel_time),
        max_lag=plan.header.max_lag,
    )


def _write_success_manifest(
    case_dir: Path,
    source: SourceDeck,
    settings: ExportSettings,
    paths: OutputPaths,
    infofcf: InfofcfOutcome,
) -> None:
    """Write the manifest of a completed export."""
    outputs: dict[str, Path] = {
        "mapcut": paths.mapcut,
        "cortdeco": paths.cortdeco,
    }
    if isinstance(infofcf, InfofcfWritten):
        outputs["infofcf"] = paths.infofcf
        if infofcf.ptoper is not None:
            outputs["ptoper"] = paths.ptoper
    if settings.emit_audit_csv:
        outputs["mapcut_content"] = paths.mapcut_content
        outputs["cortdeco_content"] = paths.cortdeco_content
    manifest = build_export_manifest(
        case_path=case_dir,
        source_path=source.directory,
        revision=source.revision,
        settings_snapshot=asdict(settings),
        outputs=outputs,
    )
    write_export_manifest(manifest, paths.manifest)


def run_export(
    case_dir: Path,
    source: SourceDeck,
    output_dir: Path,
    settings: ExportSettings,
    *,
    on_phase: Callable[[str], None] | None = None,
) -> int:
    """Run full export pipeline.

    *on_phase* is an optional callback invoked at the start of each phase with the
    phase label (see EXPORT_PHASE_LABELS). Used by the CLI to drive a progress bar.

    *source* is the deck the case was converted from; it supplies the output
    revision, the plant codes and the patamar durations of the months after the
    study (premise P12).

    Returns exit code: 0 success, non-zero failure.

    Raises:
        CaseIdentityError: *case_dir* was not converted from *source*'s deck.
        StaleRunOutputError: the policy was written from an earlier
            conversion of *case_dir*.
    """
    paths = _resolve_output_paths(output_dir, source.revision, settings)
    progress = _ExportProgress(on_phase)

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        plan = _plan_export(case_dir, source, output_dir, settings, progress)
        mapcut_contents, cortdeco_contents = _write_validated_pair(
            plan, paths, progress
        )
        emit(_mapcut_zero_fields_diagnostic(paths.mapcut.name), logger=_LOG)
        _emit_gnl_reports(plan, source.gnl_thermals, mapcut_contents, cortdeco_contents)

        with progress.step(ExportPhase.WRITING_INFOFCF):
            match plan.infofcf:
                case InfofcfUnwritten(gaps=gaps):
                    _emit_infofcf_unwritten(
                        gaps,
                        paths,
                        _stale_removed_notes(progress),
                        has_gnl=bool(plan.gnl_thermals),
                    )
                case InfofcfWritten() as written:
                    try:
                        write_infofcf(written.data, written.content, paths.infofcf)
                    except LayoutError:
                        progress.rejected.append(paths.infofcf)
                        raise
                    _emit_gnl_generation_varies(written.gnl_variation)

        with progress.step(ExportPhase.WRITING_PTOPER):
            match plan.infofcf:
                case InfofcfWritten(ptoper=PtoperRecords() as ptoper):
                    try:
                        write_ptoper(ptoper.data, ptoper.records, paths.ptoper)
                    except LayoutError:
                        progress.rejected.append(paths.ptoper)
                        raise
                    _emit_ptoper_generation_varies(ptoper.variation)
                case InfofcfWritten(ptoper=None) if (
                    paths.ptoper in progress.stale_removed
                ):
                    _emit_ptoper_removed(paths)

        with progress.step(ExportPhase.WRITING_CONTENT_CSVS):
            if settings.emit_audit_csv:
                _write_content_csvs(plan, mapcut_contents, cortdeco_contents, paths)

        with progress.step(ExportPhase.WRITING_MANIFEST):
            _write_success_manifest(
                case_dir,
                source,
                settings,
                paths,
                plan.infofcf,
            )

        _LOG.info("export completed successfully")
        return 0

    except (
        InputReadError,
        LayoutError,
        MappingError,
        PolicyFormatError,
        NovomodeloOutputError,
        OSError,
    ) as exc:
        pair_rejected = (
            reject_pair(paths.mapcut, paths.cortdeco)
            if progress.unvalidated_pair_published
            else []
        )
        rejected = [*pair_rejected, *progress.rejected]
        notes = [f"Failed step: {progress.current_step}"] + [
            f"{path.name} is kept as {path.name}.rejected, so DESSEM "
            "cannot read it by mistake."
            for path in rejected
        ]
        notes += _stale_removed_notes(progress)
        emit(
            Diagnostic(
                code="dessem-fcf-export-failed",
                severity=Severity.ERROR,
                category="Export failure",
                title="Export failed",
                summary=str(exc),
                notes=notes,
            ),
            logger=_LOG,
        )
        _write_failure_manifest(
            case_dir, source, settings, paths, progress.current_step
        )
        return 1

    except BaseException:
        _LOG.info("export stopped at step '%s'", progress.current_step)
        if progress.unvalidated_pair_published:
            reject_pair(paths.mapcut, paths.cortdeco)
        _write_failure_manifest(
            case_dir, source, settings, paths, progress.current_step
        )
        raise
