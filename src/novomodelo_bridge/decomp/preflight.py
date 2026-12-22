"""``check decomp`` — validate a deck revision without converting it.

Answers one question cheaply: *would this deck convert, and what will the
conversion silently leave behind?* The checks are the subset of the
cross-input validation matrix that can be decided from the deck alone, so a
malformed calendar or an unusable scenario tree fails in milliseconds with
deck-side context instead of surfacing later as a solver diagnostic.

The deferred-feature inventory is deliberately part of the report. A deck
carrying anticipation records or a plant with per-group availability converts
fine today — but not *completely*, and the difference is invisible unless the
preflight names it.

The solver remains the authority on the converted case; this is a courtesy
mirror, never a substitute.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    collect,
    counted,
    emit,
)
from novomodelo_bridge.core.errors import (
    BridgeError,
    FieldParseError,
    UnsupportedSourceError,
    diagnostic_from_exception,
)
from novomodelo_bridge.core.libs_index import unread_lines_diagnostic
from novomodelo_bridge.core.preflight import (
    CheckItem,
    PreflightResult,
    PreflightVerdict,
    optional_input_advisory,
    tab_character_advisory,
    unindexed_libs_advisory,
)
from novomodelo_bridge.decomp import constraint_registers
from novomodelo_bridge.decomp.converters.cadastro import (
    AC_REGISTER_BY_PARAM,
    ALL_AC_CLASSES,
    APPLIED_AC_CLASSES,
    DEFERRED_AC_CLASSES,
    AcRegisters,
    ac_overrides_deferred_diagnostic,
    ac_register_table,
    ac_registers_present,
    stage_level_findings,
    stage_level_volumes,
    topology_varies_diagnostic,
    unregulated_runofriver_codes,
)
from novomodelo_bridge.decomp.converters.tailrace_flow import (
    piecewise_tailrace_codes,
    resolve_tailrace_flow,
)
from novomodelo_bridge.decomp.fcf.coupling import plan_case_coupling_auxiliaries
from novomodelo_bridge.decomp.files import (
    REGISTER_COMMENT_PREFIX,
    boundary_not_imported_diagnostic,
    discover_decomp_files,
    unindexed_libs_diagnostic,
)
from novomodelo_bridge.decomp.filling import filling_shortfall, read_filling

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from idecomp.decomp import Dadger, Vazoes

    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.constraint_registers import ConstraintCensus
    from novomodelo_bridge.decomp.converters.cadastro import (
        CadastroResolutionReport,
        EffectiveCadastro,
        StageVolumes,
    )
    from novomodelo_bridge.decomp.converters.electrical_constraints import (
        TranslationInputs,
    )
    from novomodelo_bridge.decomp.converters.libs_electrical import (
        LibsElectricalModel,
    )
    from novomodelo_bridge.decomp.converters.tailrace_flow import TailraceRegisters
    from novomodelo_bridge.decomp.files import DecompFiles
    from novomodelo_bridge.decomp.id_map import DecompIdMap
    from novomodelo_bridge.decomp.temporal import OperativeStage

_LOG = logging.getLogger(__name__)

_CONTEXT = "Preflight"

#: Per-stage scenario probabilities must sum to 1 within this absolute
#: tolerance — the deck writes them rounded to four decimals.
_PROBABILITY_ATOL = 1e-4

#: Relative tolerance on the block-factor identity ``Σ_b f_b·h_b = H``.
_FACTOR_RTOL = 1e-9


def _verdict(
    checks: list[CheckItem], diagnostics: list[Diagnostic]
) -> PreflightVerdict:
    if any(not check.passed for check in checks):
        return PreflightVerdict.WILL_NOT_CONVERT
    if any(diag.severity is Severity.WARNING for diag in diagnostics):
        return PreflightVerdict.WARNINGS
    return PreflightVerdict.OK


_CALENDAR_LABEL = "Operative calendar (operative weeks, then whole months)"
_DEFICIT_LABEL = "CD deficit curves are convertible"
_TREE_SHAPE_LABEL = "Tree shape is a trunk with one terminal fan"
_TAILRACE_LABEL = "VL/VU/VA tailrace lateral-flow records"
_SPLIT_PLANT_LABEL = "Split plant frequency halves resolvable"
_COUPLING_AUXILIARIES_LABEL = "Coupling auxiliaries"
_CUT_FILES_LABEL = "Boundary FCF cut files"
_FILLING_LABEL = "Dead-volume filling"


def _cut_files_advisory(
    files: DecompFiles,
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """Passing check + the missing-cut-files WARNING, if any."""
    diagnostics: list[Diagnostic] = []
    if files.boundary_cut_files() is not None:
        detail = "found"
    else:
        not_imported = boundary_not_imported_diagnostic(files)
        if not_imported.severity is Severity.WARNING:
            detail = "not found; see the warning"
            diagnostics.append(not_imported)
        else:
            detail = "none declared"
    check = CheckItem(label=_CUT_FILES_LABEL, passed=True, detail=detail)
    return [check], diagnostics


def _typed_failure_diagnostics(exc: Exception) -> list[Diagnostic]:
    """The diagnostic ``convert decomp`` reports for a typed refusal, else none."""
    if isinstance(exc, BridgeError):
        return [diagnostic_from_exception(exc, context=_CONTEXT)]
    return []


def _calendar_check(
    dadger: Dadger,
) -> tuple[CheckItem, list[OperativeStage], list[Diagnostic]]:
    """Build the operative calendar, turning its validation into one check."""
    from novomodelo_bridge.decomp.temporal import operative_calendar_from_dadger

    try:
        calendar = operative_calendar_from_dadger(dadger)
    except (ValueError, AttributeError, TypeError) as exc:
        return (
            CheckItem(
                label=_CALENDAR_LABEL,
                passed=False,
                detail=str(exc),
            ),
            [],
            _typed_failure_diagnostics(exc),
        )
    span = f"{calendar[0].start_date} → {calendar[-1].end_date}"
    return (
        CheckItem(
            label=_CALENDAR_LABEL,
            passed=True,
            detail=f"{len(calendar)} stages, {span}",
        ),
        calendar,
        [],
    )


def _deficit_check(
    dadger: Dadger, calendar: list[OperativeStage], id_map: DecompIdMap
) -> tuple[CheckItem, list[Diagnostic]]:
    """Read each subsystem's ``CD`` curves as ``convert decomp`` does."""
    from novomodelo_bridge.decomp.converters.network import deficit_curves
    from novomodelo_bridge.decomp.load import dp_block_loads

    try:
        dp_loads = dp_block_loads(dadger, id_map, calendar)
        curves = deficit_curves(dadger, calendar, dp_loads, id_map)
    except (BridgeError, ValueError, KeyError, AttributeError) as exc:
        return (
            CheckItem(label=_DEFICIT_LABEL, passed=False, detail=str(exc)),
            _typed_failure_diagnostics(exc),
        )
    return (
        CheckItem(
            label=_DEFICIT_LABEL,
            passed=True,
            detail=f"{counted(len(curves.subsystems), 'subsystem')} priced",
        ),
        [],
    )


def _probability_checks(
    vazoes: Vazoes, calendar: list[OperativeStage]
) -> list[CheckItem]:
    """Per-stage probability mass of the deck's scenario tree."""
    from novomodelo_bridge.decomp.scenarios import convert_scenario_probabilities

    try:
        table = convert_scenario_probabilities(vazoes, calendar).to_pydict()
    except (ValueError, KeyError, AttributeError) as exc:
        return [
            CheckItem(
                label="Scenario tree probabilities",
                passed=False,
                detail=str(exc),
            )
        ]

    per_stage: dict[int, float] = {}
    for stage_id, probability in zip(
        table["stage_id"], table["probability"], strict=True
    ):
        per_stage[stage_id] = per_stage.get(stage_id, 0.0) + probability

    worst = max(
        (abs(total - 1.0) for total in per_stage.values()),
        default=0.0,
    )
    return [
        CheckItem(
            label="Scenario probabilities sum to 1 per stage",
            passed=worst <= _PROBABILITY_ATOL,
            detail=f"worst |Σp − 1| = {worst:.2e}",
        )
    ]


def _tree_shape_check(
    vazoes: Vazoes, calendar: list[OperativeStage]
) -> tuple[CheckItem, list[Diagnostic]]:
    """Build the terminal fan ``convert decomp`` builds, which refuses a tree
    that branches before the last stage."""
    from novomodelo_bridge.decomp.scenarios import terminal_fan_probabilities

    try:
        fan = terminal_fan_probabilities(vazoes, calendar)
    except (ValueError, KeyError, AttributeError) as exc:
        return (
            CheckItem(label=_TREE_SHAPE_LABEL, passed=False, detail=str(exc)),
            _typed_failure_diagnostics(exc),
        )
    return (
        CheckItem(
            label=_TREE_SHAPE_LABEL,
            passed=True,
            detail=f"a terminal fan of {counted(len(fan), 'scenario')}",
        ),
        [],
    )


def _load_factor_check(case: DecompCase, id_map: DecompIdMap) -> CheckItem:
    """The per-(bus, stage) identity ``Σ_b f_b·h_b = H`` (matrix row 17)."""
    from novomodelo_bridge.decomp.load import convert_load_factors, dp_block_loads

    try:
        dp_loads = dp_block_loads(case.dadger, id_map, case.calendar)
        document = convert_load_factors(case, dp_loads)
    except (ValueError, KeyError, AttributeError) as exc:
        return CheckItem(label="Load block factors", passed=False, detail=str(exc))

    calendar = case.calendar
    hours = {stage.index: list(stage.block_hours) for stage in calendar}
    worst = 0.0
    for entry in document.get("load_factors", []):
        stage_hours = hours.get(entry["stage_id"])
        if stage_hours is None:
            continue
        total = sum(
            factor["factor"] * hour
            for factor, hour in zip(entry["block_factors"], stage_hours, strict=False)
        )
        span = sum(stage_hours)
        worst = max(worst, abs(total - span) / span)
    return CheckItem(
        label="Load block factors reproduce the stage span",
        passed=worst <= _FACTOR_RTOL,
        detail=f"worst relative deviation {worst:.2e}",
    )


class _SpecialConstraintRegisters(
    constraint_registers.ConstraintRegisters,
    constraint_registers.RhaRegisters,
    Protocol,
):
    """The deck accessors the special-constraint coverage check reads."""


def _ac_coverage(
    dadger: AcRegisters,
    effective: EffectiveCadastro,
    report: CadastroResolutionReport,
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """Report which applied and which unconverted ``AC`` registers the deck
    declares, the ones taking effect after the horizon, and the cascade
    registers that change between stages.

    The two buckets diff the idecomp ``AC`` universe against the resolver's
    own :data:`~novomodelo_bridge.decomp.converters.cadastro.APPLIED_AC_CLASSES`,
    never a hand-maintained list. The unconverted-register and cascade
    WARNINGs are the ones ``convert decomp`` raises, from the same builders.
    Always returns exactly one passing summary :class:`CheckItem`: coverage
    never blocks conversion.
    """
    applied = ALL_AC_CLASSES & APPLIED_AC_CLASSES
    applied_present = ac_registers_present(dadger, applied)
    deferred_present = ac_registers_present(dadger, DEFERRED_AC_CLASSES)

    checks = [
        CheckItem(
            label="AC cadastro-override coverage",
            passed=True,
            detail=(
                f"{len(applied_present)} of {len(applied)} applied and "
                f"{len(deferred_present)} of {len(DEFERRED_AC_CLASSES)} "
                "unconverted AC registers present in the deck"
            ),
        )
    ]
    diagnostics: list[Diagnostic] = []

    if applied_present:
        diagnostics.append(
            Diagnostic(
                code="decomp-ac-overrides-applied",
                severity=Severity.INFO,
                category=_CONTEXT,
                title=f"AC registers applied ({len(applied_present)})",
                summary=(
                    "The deck declares the listed AC registers, which the "
                    "conversion applies from the stage each takes effect, as "
                    "in DECOMP."
                ),
                table=ac_register_table(applied_present),
            )
        )

    deferred_diagnostic = ac_overrides_deferred_diagnostic(dadger)
    if deferred_diagnostic is not None:
        diagnostics.append(deferred_diagnostic)

    if report.out_of_horizon:
        diagnostics.append(
            Diagnostic(
                code="decomp-ac-out-of-horizon",
                severity=Severity.INFO,
                category=_CONTEXT,
                title=(
                    "AC registers taking effect after the study horizon "
                    f"({len(report.out_of_horizon)})"
                ),
                summary=(
                    "The listed AC registers take effect after the last stage "
                    "of the study, so, as in DECOMP, they change nothing."
                ),
                table=DiagnosticTable(
                    columns=["Code", "AC register", "Month", "Year"],
                    rows=[
                        [
                            oh.code,
                            AC_REGISTER_BY_PARAM.get(oh.param, oh.param),
                            oh.mes,
                            oh.ano,
                        ]
                        for oh in report.out_of_horizon
                    ],
                    justify=["right", "left", "right", "right"],
                ),
                remediation=(
                    "Check the month, week and year of each listed AC register "
                    "in dadger.rvN against the study horizon."
                ),
            )
        )

    varies_diagnostic = topology_varies_diagnostic(effective)
    if varies_diagnostic is not None:
        diagnostics.append(varies_diagnostic)

    return checks, diagnostics


def _tailrace_records(
    dadger: TailraceRegisters,
    effective: EffectiveCadastro,
    case: DecompCase,
    id_map: DecompIdMap,
) -> tuple[CheckItem, list[Diagnostic]]:
    """Report the ``VL``, ``VU`` and ``VA`` records of the deck and the findings
    ``convert decomp`` raises for them, from the same resolver.

    Always returns exactly one passing summary :class:`CheckItem`: the findings
    never block conversion. ``tailrace-constant-productivity-omitted`` is not
    reported, since it needs the per-stage production models only the
    conversion builds.

    Raises
    ------
    FieldParseError
        When a record carries a negative or non-finite factor, as conversion does.
    """
    resolution = resolve_tailrace_flow(
        dadger,
        effective,
        id_map.operated_hydro_codes,
        piecewise_tailrace_codes(case, id_map),
    )
    counts = Counter(register for register, _ in resolution.records)
    detail = (
        f"{counts['VL']} VL, {counts['VU']} VU, {counts['VA']} VA records; "
        f"{len(resolution.declarations)} plants declare a lateral flow"
        if resolution.records
        else "no VL, VU or VA records"
    )
    return (
        CheckItem(label=_TAILRACE_LABEL, passed=True, detail=detail),
        list(resolution.diagnostics),
    )


def _special_constraint_coverage(
    dadger: _SpecialConstraintRegisters,
    id_map: DecompIdMap,
    pumping_codes: frozenset[int],
    *,
    gnl_generation: Mapping[int, Sequence[Sequence[float] | None]] | None = None,
    gnl_submarkets: Mapping[int, int] | None = None,
    ct_submarkets: Mapping[int, Collection[int]],
    dadger_path: str,
    dadgnl_path: str | None,
    plant_names: Mapping[int, str] | None = None,
    diversion_codes: Collection[int] | None = None,
) -> tuple[list[CheckItem], list[Diagnostic], ConstraintCensus | None]:
    """Classify the deck's special constraints into converted (RE/HQ/HV/HE,
    split into bounds-lowered vs generic-emitted), left out (a term on an
    entity the case lacks) and deferred (RHA), without running a conversion.

    Counts the census ``convert decomp`` consumes:
    :func:`~novomodelo_bridge.decomp.constraint_registers.read_constraints`
    with the GNL terms of *gnl_generation* folded by
    :func:`~novomodelo_bridge.decomp.converters.constraints.fold_commanded_gnl_terms`
    under *gnl_submarkets* and *ct_submarkets*,
    screened by
    :func:`~novomodelo_bridge.decomp.constraint_registers.screen_constraints`
    against *id_map*, the ``UE`` codes of *pumping_codes* and the plants with a
    diversion, *diversion_codes* (``None`` when the cadastro did not
    resolve). Returns one summary :class:`CheckItem`, failed only when the
    read, the fold or the screen stops the conversion, an ``INFO`` for the converted split when any constraint
    converts, and, verbatim as ``convert decomp`` raises them, the fold's and
    the screen's diagnostics (conflicting restrictions under *plant_names*),
    the one of
    :func:`~novomodelo_bridge.decomp.converters.constraints.re_gnl_patamar_diagnostic`
    and the one of
    :func:`~novomodelo_bridge.decomp.constraint_registers.detect_unconverted_rha`,
    then the screened census, ``None`` when the check fails.
    :func:`_libs_electrical_read` raises the LIBS file's own WARNINGs.
    """
    from novomodelo_bridge.decomp.converters.constraints import (
        fold_commanded_gnl_terms,
        re_gnl_patamar_diagnostic,
    )

    try:
        census, gnl_only = fold_commanded_gnl_terms(
            constraint_registers.read_constraints(dadger, dadger_path=dadger_path),
            gnl_generation or {},
            gnl_submarkets=gnl_submarkets or {},
            ct_submarkets=ct_submarkets,
            dadger_path=dadger_path,
            dadgnl_path=dadgnl_path,
        )
        census, screened = constraint_registers.screen_constraints(
            census,
            hydro_codes=id_map.operated_hydro_codes,
            coupling_only_codes=id_map.idle_hydro_codes,
            thermal_codes=id_map.thermal_codes,
            pumping_codes=pumping_codes,
            diversion_codes=diversion_codes,
            plant_names={} if plant_names is None else plant_names,
            dadger_path=dadger_path,
        )
    except (FieldParseError, UnsupportedSourceError) as exc:
        failed = CheckItem(
            label="Special-constraint coverage", passed=False, detail=str(exc)
        )
        return [failed], [diagnostic_from_exception(exc, context=_CONTEXT)], None

    bounds_by_family: dict[str, int] = {}
    generic_by_family: dict[str, int] = {}
    for record in census.to_bounds:
        bounds_by_family[record.family] = bounds_by_family.get(record.family, 0) + 1
    for record in census.to_generic:
        generic_by_family[record.family] = generic_by_family.get(record.family, 0) + 1
    present_families = sorted(
        fam for fam, records in census.by_family.items() if records
    )
    converted_families = sorted(bounds_by_family.keys() | generic_by_family.keys())

    n_bounds = len(census.to_bounds)
    n_generic = len(census.to_generic)

    checks = [
        CheckItem(
            label="Special-constraint coverage",
            passed=True,
            detail=(
                f"{counted(n_bounds, 'record')} lowered to bounds, {n_generic} "
                "emitted as generic constraints, "
                f"{counted(len(present_families), 'family', 'families')} present "
                "in the deck"
            ),
        )
    ]
    diagnostics: list[Diagnostic] = []

    if converted_families:
        diagnostics.append(
            Diagnostic(
                code="decomp-special-constraints-converted",
                severity=Severity.INFO,
                category=_CONTEXT,
                title=f"Special constraints converted ({n_bounds + n_generic})",
                summary=(
                    "The table counts how the deck's special constraints "
                    "convert: each restriction on a single variable becomes a "
                    "bound on it, and the others become generic constraints. "
                    "Both bind as DECOMP's restrictions do."
                ),
                table=DiagnosticTable(
                    columns=["Register", "As bounds", "As generic constraints"],
                    rows=[
                        [
                            fam,
                            bounds_by_family.get(fam, 0),
                            generic_by_family.get(fam, 0),
                        ]
                        for fam in converted_families
                    ],
                    justify=["left", "right", "right"],
                ),
            )
        )
    diagnostics.extend((*gnl_only, *screened))
    patamar_values = re_gnl_patamar_diagnostic(census, gnl_generation or {})
    if patamar_values is not None:
        diagnostics.append(patamar_values)

    rha_diagnostic = constraint_registers.detect_unconverted_rha(dadger)
    if rha_diagnostic is not None:
        diagnostics.append(rha_diagnostic)

    return checks, diagnostics, census


def _libs_electrical_read(
    case: DecompCase, calendar: list[OperativeStage]
) -> tuple[LibsElectricalModel | None, list[CheckItem], list[Diagnostic]]:
    """Read the LIBS ``RESTRICAO-ELETRICA-ESPECIAL`` file as ``convert decomp`` does.

    Returns the model read, ``None`` without one, and the WARNINGs the read
    raises, the lines it does not read among them. A file it cannot read gives
    no model and a failed check, since ``convert decomp`` stops on it.
    """
    from novomodelo_bridge.decomp.converters import libs_electrical

    path = case.files.libs_restricao_eletrica
    model: LibsElectricalModel | None = None
    found: list[Diagnostic] = []
    try:
        with collect() as found:
            restricoes = case.libs_restricao_eletrica
            if path is not None and restricoes is not None:
                unread = unread_lines_diagnostic(path, restricoes.data)
                if unread is not None:
                    emit(unread, logger=_LOG)
                try:
                    model = libs_electrical.read_libs_electrical(restricoes, calendar)
                except FieldParseError as err:
                    raise FieldParseError(
                        f"{path.name}: {err}", path=str(path), field=err.field
                    ) from err
    except Exception as exc:
        failed = CheckItem(
            label="LIBS electrical restrictions readable",
            passed=False,
            detail=str(exc),
        )
        return (
            None,
            [failed],
            [*found, diagnostic_from_exception(exc, context=_CONTEXT)],
        )
    return model, [], found


def _translation_inputs(
    case: DecompCase,
    id_map: DecompIdMap,
    calendar: list[OperativeStage],
    *,
    effective: EffectiveCadastro,
    stage_volumes: StageVolumes,
    census: ConstraintCensus,
    unit_group_buses: Mapping[int, Sequence[int]],
) -> TranslationInputs:
    """The inputs ``convert decomp`` translates the LIBS electrical model with,
    built from *case* by the converters it builds them with."""
    from novomodelo_bridge.decomp.converters import (
        anticipated,
        constraints,
        electrical_constraints,
        hydro,
        libs_electrical,
        network,
        penalties,
    )
    from novomodelo_bridge.decomp.converters.contracts import read_contracts
    from novomodelo_bridge.decomp.load import dp_block_loads

    dadger = case.dadger
    curves = network.deficit_curves(
        dadger, calendar, dp_block_loads(dadger, id_map, calendar), id_map
    )
    productivity = hydro.convert_energy_productivity(
        effective,
        id_map,
        hydro.converted_initial_volumes(case, effective=effective),
    )
    lines_doc, _ = network.convert_lines_with_itaipu_link(case, id_map)
    lines_doc = penalties.with_fictitious_exchange_cost(
        lines_doc, network.fictitious_bus_ids(curves, id_map)
    )
    shared = constraints.shared_emitter_inputs(
        dadger,
        curves.max_cost,
        penalties.max_equivalent_productivity(productivity),
        lines_doc,
    )
    contracts = read_contracts(dadger, calendar)
    special = constraints.emit_special_generics(
        case,
        id_map,
        shared,
        census=census,
        contracts=contracts,
        effective=effective,
        stage_volumes=stage_volumes,
        ande_bus_load=libs_electrical.ande_bus_load(case, id_map),
    )
    gnl_model = (
        anticipated.read_gnl_model(case.dadgnl) if case.dadgnl is not None else None
    )
    gnl_codes: frozenset[int] = frozenset()
    if gnl_model is not None:
        anticipated.refuse_ct_coded_gnl_plants(gnl_model, ct_codes=id_map.thermal_codes)
        gnl_codes = frozenset(thermal.code for thermal in gnl_model.thermals)
    return electrical_constraints.translation_inputs(
        case,
        id_map,
        calendar,
        contracts=contracts,
        unit_group_buses=unit_group_buses,
        gnl_codes=gnl_codes,
        line_map=shared.line_map,
        reserved=special.reserved,
        taken=special.taken,
        default_penalty=shared.big_m,
    )


def _libs_electrical_translation(
    case: DecompCase,
    id_map: DecompIdMap,
    calendar: list[OperativeStage],
    model: LibsElectricalModel,
    *,
    source: Path,
    effective: EffectiveCadastro,
    stage_volumes: StageVolumes,
    census: ConstraintCensus,
    unit_group_buses: Mapping[int, Sequence[int]],
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """*model*, read from *source*, translated as ``convert decomp`` translates
    it, writing nothing: the diagnostics the translation raises, and a failed
    check with its diagnostic where it stops. What building the inputs of
    :func:`_translation_inputs` reports is left to the conversion."""
    from novomodelo_bridge.decomp.converters.electrical_constraints import (
        translate_libs_electrical,
    )

    found: list[Diagnostic] = []
    try:
        with collect():
            inputs = _translation_inputs(
                case,
                id_map,
                calendar,
                effective=effective,
                stage_volumes=stage_volumes,
                census=census,
                unit_group_buses=unit_group_buses,
            )
        with collect() as found:
            translate_libs_electrical(model, calendar, inputs, source=source)
    except Exception as exc:
        failed = CheckItem(
            label="LIBS electrical restrictions translatable",
            passed=False,
            detail=str(exc),
        )
        return [failed], [*found, diagnostic_from_exception(exc, context=_CONTEXT)]
    return [], found


def _gnl_generation_read(
    case: DecompCase, calendar: list[OperativeStage], ct_codes: Collection[int]
) -> tuple[
    Mapping[int, Sequence[Sequence[float] | None]] | None,
    Mapping[int, int],
    list[CheckItem],
    list[Diagnostic],
]:
    """Each GNL plant's commanded generation per stage and block, and each
    plant's subsystem, read from ``dadgnl`` as ``convert decomp`` does, a week
    that declares no patamar duration given the hours the conversion gives it
    (:func:`~novomodelo_bridge.decomp.converters.anticipated.fill_undeclared_block_hours`);
    empty without the file. The warnings of that fill are left to the
    conversion.

    A file it cannot read, or one whose ``TG`` declares a code of *ct_codes*
    (the ``CT`` thermal codes), gives ``None``, no subsystem and a failed
    check, since ``convert decomp`` stops on it.
    """
    from novomodelo_bridge.decomp.converters.anticipated import (
        fill_undeclared_block_hours,
        gnl_block_commitments,
        gnl_submarkets,
        read_gnl_model,
        refuse_ct_coded_gnl_plants,
    )
    from novomodelo_bridge.decomp.fcf.cortes import patamar_fractions_at

    try:
        dadgnl = case.dadgnl
        model = read_gnl_model(dadgnl) if dadgnl is not None else None
        if model is not None:
            refuse_ct_coded_gnl_plants(model, ct_codes=ct_codes)
            with collect():
                model = fill_undeclared_block_hours(
                    model, calendar, patamar_fractions_at(case.files.cortesh)
                )
        generation = gnl_block_commitments(model, calendar) if model is not None else {}
    except Exception as exc:
        failed = CheckItem(
            label="GNL commitments readable", passed=False, detail=str(exc)
        )
        return None, {}, [failed], [diagnostic_from_exception(exc, context=_CONTEXT)]
    return generation, gnl_submarkets(model) if model is not None else {}, [], []


def _split_plant_unit_groups(
    case: DecompCase, id_map: DecompIdMap, effective: EffectiveCadastro
) -> tuple[dict[int, tuple[int, ...]] | None, list[CheckItem], list[Diagnostic]]:
    """The unit-group buses ``convert decomp`` gives every converted plant
    (:func:`~novomodelo_bridge.decomp.converters.hydro.unit_group_buses`), or
    ``None`` with a failed check and its diagnostic where it stops on the
    split plant's ``MP``/``FD`` frequency rows or machine sets."""
    from novomodelo_bridge.decomp.converters.hydro import unit_group_buses

    try:
        return unit_group_buses(case, id_map, effective=effective), [], []
    except (FieldParseError, ValueError) as exc:
        failed = CheckItem(label=_SPLIT_PLANT_LABEL, passed=False, detail=str(exc))
        return None, [failed], [diagnostic_from_exception(exc, context=_CONTEXT)]


def _coupling_auxiliaries_check(
    case: DecompCase, vazoes: Vazoes, effective: EffectiveCadastro
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """Plan the auxiliary coupling plants the boundary cuts need, as the default
    conversion (the one that imports the cuts) does: a refusal fails the check
    with the text ``convert decomp`` reports. No item without cut files."""
    if case.files.boundary_cut_files() is None:
        return [], []
    try:
        auxiliaries = plan_case_coupling_auxiliaries(case, vazoes, effective)
    except (FieldParseError, ValueError) as exc:
        detail = str(exc)
        if "--no-fcf" not in detail:
            detail += (
                "; convert decomp --no-fcf converts the deck without the boundary cuts"
            )
        failed = CheckItem(
            label=_COUPLING_AUXILIARIES_LABEL, passed=False, detail=detail
        )
        return [failed], _typed_failure_diagnostics(exc)
    detail = (
        f"{counted(len(auxiliaries), 'coupling auxiliary', 'coupling auxiliaries')}"
        " planned"
        if auxiliaries
        else "no coupling auxiliary is needed"
    )
    planned = CheckItem(label=_COUPLING_AUXILIARIES_LABEL, passed=True, detail=detail)
    return [planned], []


def _dead_volume_filling_check(
    case: DecompCase, effective: EffectiveCadastro, calendar: list[OperativeStage]
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """Read the dead-volume filling and weigh its ``VM`` rates by the calendar's
    stage hours, as ``convert decomp`` does: a refusal fails the check with the
    text it reports. No item without a filling plant that enters inside the case."""
    try:
        filling = read_filling(case, effective)
        filling_shortfall(
            filling,
            [stage.total_hours for stage in calendar],
            names=effective.plant_names(),
            path=case.files.dadger,
        )
    except (FieldParseError, UnsupportedSourceError) as exc:
        failed = CheckItem(label=_FILLING_LABEL, passed=False, detail=str(exc))
        return [failed], [diagnostic_from_exception(exc, context=_CONTEXT)]
    in_case = len(filling.plants) - len(filling.past_case_codes)
    if not in_case:
        return [], []
    filled = CheckItem(
        label=_FILLING_LABEL,
        passed=True,
        detail=f"{counted(in_case, 'plant')} filled by the entry",
    )
    return [filled], []


def _canal_plant_floor_check(
    case: DecompCase,
    id_map: DecompIdMap,
    *,
    effective: EffectiveCadastro,
    census: ConstraintCensus,
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """The canal plants with a minimum outflow, found as ``convert decomp`` finds
    them from the same ``RQ``/``UH`` and single-plant ``HQ`` floors, writing
    nothing: the WARNING, and a failed check where the floors cannot be read.
    What the conversion reports while reading them is left to it."""
    from novomodelo_bridge.decomp.converters.bounds import (
        canal_plant_floor_finding,
        convert_hydro_bounds,
    )
    from novomodelo_bridge.decomp.converters.single_term_bounds import (
        single_term_bound_contributions,
    )

    try:
        with collect():
            default_floors = convert_hydro_bounds(
                case,
                id_map,
                effective=effective,
                unregulated_codes=unregulated_runofriver_codes(
                    effective, id_map.operated_hydro_codes
                ),
            )
            single_term = single_term_bound_contributions(
                case,
                id_map,
                census=census,
                effective=effective,
            )
            finding = canal_plant_floor_finding(
                [*default_floors, *single_term], effective, id_map
            )
    except Exception as exc:
        failed = CheckItem(
            label="Canal-plant outflow floors", passed=False, detail=str(exc)
        )
        return [failed], [diagnostic_from_exception(exc, context=_CONTEXT)]
    return [], [] if finding is None else [finding]


def _stage_level_checks(
    id_map: DecompIdMap, effective: EffectiveCadastro
) -> tuple[list[CheckItem], list[Diagnostic], StageVolumes | None]:
    """The findings on the plants whose ``AC`` registers set their level that
    ``convert decomp`` reports, from the same builder, and their stage
    volumes: a stage volume that cannot be resolved fails the check with the
    text the conversion stops with, and leaves no stage volumes. No item
    otherwise."""
    try:
        stage_volumes = stage_level_volumes(effective, id_map.hydro_codes)
        findings = stage_level_findings(effective, id_map.hydro_codes, stage_volumes)
    except (FieldParseError, ValueError) as exc:
        failed = CheckItem(
            label="AC level stage volumes resolvable", passed=False, detail=str(exc)
        )
        return [failed], [diagnostic_from_exception(exc, context=_CONTEXT)], None
    return [], findings, stage_volumes


def _cadastro_and_constraint_checks(
    case: DecompCase,
    dadger: Dadger,
    id_map: DecompIdMap,
    pumping_codes: frozenset[int],
    calendar: list[OperativeStage],
    vazoes: Vazoes | None,
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """The checks that read the cadastro and the split plant's frequency
    halves, the LIBS electrical file, ``dadgnl`` and the special constraints,
    then :func:`_canal_plant_floor_check` and :func:`_libs_electrical_translation`,
    which need what they read and run only when it was read. The coupling
    auxiliaries need the effective cadastro and *vazoes* (``None`` when
    unreadable)."""
    from novomodelo_bridge.decomp.converters.cadastro import (
        build_effective_cadastro,
    )
    from novomodelo_bridge.decomp.converters.hydro import read_hidr
    from novomodelo_bridge.decomp.converters.thermal import ct_submarkets

    files = case.files
    checks: list[CheckItem] = []
    diagnostics: list[Diagnostic] = []
    plant_names: dict[int, str] = {}
    diversion_codes: frozenset[int] | None = None
    effective: EffectiveCadastro | None = None
    stage_volumes: StageVolumes | None = None
    unit_group_buses: dict[int, tuple[int, ...]] | None = None
    try:
        hidr = read_hidr(files.hidr)
        effective, cadastro_report = build_effective_cadastro(dadger, hidr, calendar)
    except (ValueError, KeyError, OSError, FieldParseError) as exc:
        checks.append(
            CheckItem(
                label="AC cadastro overrides resolvable",
                passed=False,
                detail=str(exc),
            )
        )
    else:
        plant_names = effective.plant_names()
        diversion_codes = frozenset(effective.diversions)
        cov_checks, cov_diags = _ac_coverage(dadger, effective, cadastro_report)
        checks.extend(cov_checks)
        diagnostics.extend(cov_diags)
        cota_checks, cota_diags, stage_volumes = _stage_level_checks(id_map, effective)
        checks.extend(cota_checks)
        diagnostics.extend(cota_diags)

        try:
            tailrace_check, tailrace_diags = _tailrace_records(
                dadger, effective, case, id_map
            )
        except FieldParseError as exc:
            checks.append(
                CheckItem(label=_TAILRACE_LABEL, passed=False, detail=str(exc))
            )
            diagnostics.append(diagnostic_from_exception(exc, context=_CONTEXT))
        else:
            checks.append(tailrace_check)
            diagnostics.extend(tailrace_diags)

        unit_group_buses, split_checks, split_diags = _split_plant_unit_groups(
            case, id_map, effective
        )
        checks.extend(split_checks)
        diagnostics.extend(split_diags)

        filling_checks, filling_diags = _dead_volume_filling_check(
            case, effective, calendar
        )
        checks.extend(filling_checks)
        diagnostics.extend(filling_diags)

        if vazoes is not None:
            coupling_checks, coupling_diags = _coupling_auxiliaries_check(
                case, vazoes, effective
            )
            checks.extend(coupling_checks)
            diagnostics.extend(coupling_diags)

    model, electrical_checks, electrical_diags = _libs_electrical_read(case, calendar)
    checks.extend(electrical_checks)
    diagnostics.extend(electrical_diags)

    gnl_generation, gnl_submarkets, gnl_checks, gnl_diags = _gnl_generation_read(
        case, calendar, id_map.thermal_codes
    )
    checks.extend(gnl_checks)
    diagnostics.extend(gnl_diags)

    sc_checks, sc_diags, census = _special_constraint_coverage(
        dadger,
        id_map,
        pumping_codes,
        gnl_generation=gnl_generation,
        gnl_submarkets=gnl_submarkets,
        ct_submarkets=ct_submarkets(dadger),
        dadger_path=str(files.dadger),
        dadgnl_path=str(files.dadgnl) if files.dadgnl is not None else None,
        plant_names=plant_names,
        diversion_codes=diversion_codes,
    )
    checks.extend(sc_checks)
    diagnostics.extend(sc_diags)

    if effective is not None and census is not None:
        canal_checks, canal_diags = _canal_plant_floor_check(
            case,
            id_map,
            effective=effective,
            census=census,
        )
        checks.extend(canal_checks)
        diagnostics.extend(canal_diags)

    source = files.libs_restricao_eletrica
    if (
        model is not None
        and source is not None
        and effective is not None
        and stage_volumes is not None
        and unit_group_buses is not None
        and census is not None
        and not gnl_checks
    ):
        translation_checks, translation_diags = _libs_electrical_translation(
            case,
            id_map,
            calendar,
            model,
            source=source,
            effective=effective,
            stage_volumes=stage_volumes,
            census=census,
            unit_group_buses=unit_group_buses,
        )
        checks.extend(translation_checks)
        diagnostics.extend(translation_diags)
    return checks, diagnostics


def run_decomp_preflight(src: Path) -> PreflightResult:
    """Validate the deck at *src*, writing nothing and raising nothing.

    A discovery failure is terminal and returns immediately; everything after
    it needs the resolved files. Later checks degrade independently — a
    malformed calendar blocks the deficit, tree and load checks (all need it)
    but still reports alongside the inventory.
    """
    from idecomp.decomp import Dadger, Vazoes

    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.converters.network import pumping_station_codes
    from novomodelo_bridge.decomp.id_map import DecompIdMap

    try:
        files = discover_decomp_files(src)
    except Exception as exc:
        return PreflightResult(
            verdict=PreflightVerdict.WILL_NOT_CONVERT,
            diagnostics=[diagnostic_from_exception(exc, context=_CONTEXT)],
            checks=[
                CheckItem(
                    label="Deck discovery (caso.dat → revision index)",
                    passed=False,
                    detail=str(exc),
                )
            ],
        )

    checks: list[CheckItem] = [
        CheckItem(
            label="Deck discovery (caso.dat → revision index)",
            passed=True,
            detail=f"revision {files.revision}",
        )
    ]
    diagnostics: list[Diagnostic] = []

    optional_checks, optional_diags = optional_input_advisory(files)
    checks.extend(optional_checks)
    diagnostics.extend(optional_diags)

    tab_checks, tab_diags = tab_character_advisory(
        files.fixed_column_files, comment_prefix=REGISTER_COMMENT_PREFIX
    )
    checks.extend(tab_checks)
    diagnostics.extend(tab_diags)

    libs_checks, libs_diags = unindexed_libs_advisory(unindexed_libs_diagnostic(files))
    checks.extend(libs_checks)
    diagnostics.extend(libs_diags)

    cut_checks, cut_diags = _cut_files_advisory(files)
    checks.extend(cut_checks)
    diagnostics.extend(cut_diags)

    try:
        dadger = Dadger.read(str(files.dadger))
    except Exception as exc:
        checks.append(
            CheckItem(label="Deck registers readable", passed=False, detail=str(exc))
        )
        diagnostics.append(diagnostic_from_exception(exc, context=_CONTEXT))
        return PreflightResult(
            verdict=PreflightVerdict.WILL_NOT_CONVERT,
            diagnostics=diagnostics,
            checks=checks,
        )

    case = DecompCase(files=files)

    try:
        id_map = DecompIdMap.from_dadger(dadger)
        pumping_codes = pumping_station_codes(dadger)
    except (FieldParseError, ValueError) as exc:
        checks.append(CheckItem(label="Entity id map", passed=False, detail=str(exc)))
        diagnostics.append(diagnostic_from_exception(exc, context=_CONTEXT))
        return PreflightResult(
            verdict=PreflightVerdict.WILL_NOT_CONVERT,
            diagnostics=diagnostics,
            checks=checks,
        )

    checks.append(
        CheckItem(
            label="Entity id map",
            passed=True,
            detail=(
                f"{len(id_map.bus_codes)} subsystems, "
                f"{len(id_map.hydro_codes)} hydros, "
                f"{len(id_map.thermal_codes)} thermals"
            ),
        )
    )

    calendar_check, calendar, calendar_diags = _calendar_check(dadger)
    checks.append(calendar_check)
    diagnostics.extend(calendar_diags)

    if calendar_check.passed:
        deficit_check, deficit_diags = _deficit_check(dadger, calendar, id_map)
        checks.append(deficit_check)
        diagnostics.extend(deficit_diags)

        checks.append(_load_factor_check(case, id_map))
        vazoes: Vazoes | None = None
        try:
            vazoes = Vazoes.read(str(files.vazoes))
        except Exception as exc:
            checks.append(
                CheckItem(label="Scenario tree readable", passed=False, detail=str(exc))
            )
        else:
            checks.extend(_probability_checks(vazoes, calendar))
            shape_check, shape_diags = _tree_shape_check(vazoes, calendar)
            checks.append(shape_check)
            diagnostics.extend(shape_diags)

        content_checks, content_diags = _cadastro_and_constraint_checks(
            case, dadger, id_map, pumping_codes, calendar, vazoes
        )
        checks.extend(content_checks)
        diagnostics.extend(content_diags)

    return PreflightResult(
        verdict=_verdict(checks, diagnostics),
        diagnostics=diagnostics,
        checks=checks,
    )
