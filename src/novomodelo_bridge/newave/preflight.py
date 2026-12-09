"""Pure pre-conversion validation of a source-model case directory.

The ``check`` command must answer "would this case convert?" *without* running
the whole conversion or writing any output. This module is that validation
engine: it resolves files via :meth:`NewaveFiles.from_directory`, confirms the
required inputs are present, raises a per-file advisory for each absent
optional input, runs a couple of structural sanity checks, and returns a
structured :class:`PreflightResult` — a ``✓/✗`` :class:`CheckItem` list plus the
:class:`Diagnostic` list and an overall :class:`PreflightVerdict`.

It contains no Typer code and writes no file, so it is unit-testable with mocks
and reusable by both the CLI command and, later, the ``--dry-run`` path. It reads
the contents of ``dger.dat``, of the deficit curves of ``sistema.dat`` and of
the electrical-constraint file, and runs ``convert newave``'s electric-constraint
step on a file that holds records, its flow-constraint step on a
restricao-vazao.csv that ``dger.dat`` switches on, and its report of the canal
plants with a minimum outflow on a modif.dat; the inputs those steps do not read
are checked only at the discovery/structural level.

The verdict is ``WILL_NOT_CONVERT`` if any check failed, else ``WARNINGS`` if any
``WARNING`` diagnostic was emitted, else ``OK``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    Severity,
    collect,
    counted,
    finalize_diagnostics,
)
from novomodelo_bridge.core.errors import BridgeError, diagnostic_from_exception
from novomodelo_bridge.core.libs_index import unread_lines_diagnostic
from novomodelo_bridge.core.preflight import (
    CheckItem,
    PreflightResult,
    PreflightVerdict,
    optional_input_advisory,
    tab_character_advisory,
    unindexed_libs_advisory,
)
from novomodelo_bridge.newave.files import NewaveFiles, unindexed_libs_diagnostic
from novomodelo_bridge.newave.switches import (
    DgerSwitches,
    Switch,
    switch_off_diagnostic,
    switched_off_inputs,
)

if TYPE_CHECKING:
    from novomodelo_bridge.newave.case import NewaveCase

_DISCOVERY_LABEL = "File discovery (caso.dat → arquivos.dat)"
_PREFLIGHT_CONTEXT = "Preflight"
_DEFICIT_LABEL = "Deficit curve of each submarket in sistema.dat"
_MICROPENALTY_LABEL = "Micro-penalties in micropenalidades.dat"
_ID_MAP_LABEL = "Entity id map"
_PUMPING_LABEL = "Pumping stations readable"


def _structural_checks(src: Path, files: NewaveFiles) -> list[CheckItem]:
    """Discovery-level structural sanity checks that read no file contents.

    Confirms *src* is a directory and that ``caso.dat`` resolved (``files`` only
    exists once discovery succeeded, so its directory entry point is present).
    Deep field parsing is out of scope.
    """
    return [
        CheckItem(
            label="Source path is a directory",
            passed=src.is_dir(),
            detail=str(src),
        ),
        CheckItem(
            label="caso.dat resolved",
            passed=True,
            detail=str(files.directory),
        ),
    ]


def _verdict_from(
    checks: list[CheckItem], diagnostics: list[Diagnostic]
) -> PreflightVerdict:
    """Compute the verdict: a failed check blocks, else a warning warns, else OK."""
    if any(not check.passed for check in checks):
        return PreflightVerdict.WILL_NOT_CONVERT
    if any(diag.severity is Severity.WARNING for diag in diagnostics):
        return PreflightVerdict.WARNINGS
    return PreflightVerdict.OK


def run_preflight(
    src: Path,
    *,
    study_months: int | None = None,
    post_study_months: int | None = None,
) -> PreflightResult:
    """Validate the source-model case at *src* without converting or writing.

    Resolves the case files via :meth:`NewaveFiles.from_directory`; on a
    discovery failure (a missing required input, or any unexpected parse error)
    the failure is captured as a failed :class:`CheckItem` plus an ``ERROR``
    :class:`Diagnostic` and the result is returned immediately with verdict
    ``WILL_NOT_CONVERT`` — nothing propagates. On successful discovery it adds the
    required-files-present check, a per-absent-optional advisory (``INFO``),
    the entity id map check, the ``dger.dat`` advisories, the ``sistema.dat``
    deficit-curve check, the ``micropenalidades.dat`` check and structural
    sanity checks, then computes the verdict. *study_months* and
    *post_study_months* are ``convert newave``'s options as given; ``None``
    checks the deck's study and post-study.

    This function writes no file and raises nothing for a missing input.
    """
    from novomodelo_bridge.newave.case import NewaveCase

    try:
        files = NewaveFiles.from_directory(src)
    except Exception as exc:
        # Any discovery failure — a missing required input (SourceFileError, a
        # FileNotFoundError subclass) or an unexpected parse error — is non-
        # recoverable for preflight; surface it as a blocking verdict.
        return _discovery_failure(exc)

    checks: list[CheckItem] = [
        CheckItem(
            label="Required files present",
            passed=True,
            detail="none missing",
        )
    ]
    diagnostics: list[Diagnostic] = []

    optional_checks, optional_diags = optional_input_advisory(files)
    checks.extend(optional_checks)
    diagnostics.extend(optional_diags)

    tab_checks, tab_diags = tab_character_advisory(files.fixed_column_files)
    checks.extend(tab_checks)
    diagnostics.extend(tab_diags)

    libs_checks, libs_diags = unindexed_libs_advisory(unindexed_libs_diagnostic(files))
    checks.extend(libs_checks)
    diagnostics.extend(libs_diags)

    case = NewaveCase(
        files=files, study_months=study_months, post_study_months=post_study_months
    )
    id_map_check, id_map_diags = _id_map_check(case)
    checks.append(id_map_check)
    diagnostics.extend(id_map_diags)
    if id_map_check.passed:
        pumping_checks, pumping_diags = _pumping_station_check(case)
        checks.extend(pumping_checks)
        diagnostics.extend(pumping_diags)

    dger_checks, dger_diags = _dger_advisories(case, id_map_builds=id_map_check.passed)
    checks.extend(dger_checks)
    diagnostics.extend(dger_diags)

    deficit_check, deficit_diags = _deficit_curve_check(case)
    checks.append(deficit_check)
    diagnostics.extend(deficit_diags)

    micropenalty_checks, micropenalty_diags = _micropenalty_check(case)
    checks.extend(micropenalty_checks)
    diagnostics.extend(micropenalty_diags)

    checks.extend(_structural_checks(src, files))

    # The id map and the deficit curves both read sistema.dat: a row both
    # refuse is one finding.
    diagnostics = finalize_diagnostics(diagnostics)
    return PreflightResult(
        verdict=_verdict_from(checks, diagnostics),
        diagnostics=diagnostics,
        checks=checks,
    )


def _dger_advisories(
    case: NewaveCase, *, id_map_builds: bool
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """The advisories that follow ``dger.dat``'s switches; a ``dger.dat`` that
    does not parse is a failed check. The flow translation and the canal-plant
    floor check read the id map, so they run only when *id_map_builds*."""
    try:
        switches = case.switches
    except Exception as exc:
        # Any parse failure means the conversion would fail on the same read.
        return (
            [CheckItem(label="dger.dat readable", passed=False, detail=str(exc))],
            [diagnostic_from_exception(exc, context=_PREFLIGHT_CONTEXT)],
        )
    horizon_checks, horizon_diags = _horizon_advisory(case)
    switch_checks, switch_diags = _switch_advisory(case.files, switches)
    horizon_passed = all(check.passed for check in horizon_checks)
    electric_checks, electric_diags = (
        _electric_file_advisory(case, switches.restricao_eletrica)
        if horizon_passed
        else ([], [])
    )
    flow_checks, flow_diags = (
        _flow_translation(case)
        if horizon_passed
        and id_map_builds
        and case.files.restricao_vazao is not None
        and switches.restricao_vazao.on
        else ([], [])
    )
    canal_checks, canal_diags = (
        _canal_floor_check(case)
        if horizon_passed and id_map_builds and case.files.modif is not None
        else ([], [])
    )
    return [
        *horizon_checks,
        *switch_checks,
        *electric_checks,
        *flow_checks,
        *canal_checks,
    ], finalize_diagnostics(
        [*horizon_diags, *switch_diags, *electric_diags, *flow_diags, *canal_diags]
    )


def _horizon_advisory(
    case: NewaveCase,
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """The horizon of the options given, read as ``convert newave`` reads it:
    one check stating them, and the summaries ``convert newave`` reports
    without the per-file counts. A horizon that cannot be built is a failed
    check."""
    if case.study_months is None and case.post_study_months is None:
        return [], []
    from novomodelo_bridge.newave.transition_census import horizon_summaries

    try:
        horizon = case.horizon
    except Exception as exc:
        # A horizon that cannot be built stops the conversion on the same read.
        return (
            [CheckItem(label="Study horizon", passed=False, detail=str(exc))],
            [diagnostic_from_exception(exc, context=_PREFLIGHT_CONTEXT)],
        )
    facts: list[str] = []
    if case.study_months is not None:
        facts.append(
            f"{horizon.study_months} of the deck's {horizon.deck_study_months} "
            "study months"
        )
    if case.post_study_months is not None:
        facts.append(
            f"{counted(horizon.pos_months, 'post-study month')} where the deck has "
            f"{horizon.deck_pos_months}"
        )
    return (
        [CheckItem(label="Study horizon", passed=True, detail="; ".join(facts))],
        horizon_summaries(horizon, None),
    )


def _switch_advisory(
    files: NewaveFiles, switches: DgerSwitches
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """INFO advisory per optional input that is present but switched off in
    ``dger.dat``."""
    off = switched_off_inputs(files, switches)
    detail = (
        f"{counted(len(off), 'present input')} switched off"
        if off
        else "every present optional input is switched on"
    )
    return (
        [CheckItem(label="dger.dat switches", passed=True, detail=detail)],
        [switch_off_diagnostic(switch) for switch in off],
    )


def _electric_file_advisory(
    case: NewaveCase, switch: Switch
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """The electrical-constraint file read as ``convert newave`` reads it, when
    *switch* lets the conversion read it: the WARNING for the lines it does not
    read, a failed check for a file that does not parse, and, when it holds
    records, :func:`_electric_translation`."""
    from novomodelo_bridge.newave.converters.constraints import has_electric_records

    path = case.files.restricao_eletrica
    if path is None or not switch.on:
        return [], []
    try:
        restricoes = case.restricao_eletrica
    except Exception as exc:
        return (
            [
                CheckItem(
                    label="LIBS electrical restrictions readable",
                    passed=False,
                    detail=str(exc),
                )
            ],
            [diagnostic_from_exception(exc, context=_PREFLIGHT_CONTEXT)],
        )
    if restricoes is None:
        return [], []
    unread = unread_lines_diagnostic(path, restricoes.data)
    read = [] if unread is None else [unread]
    if not has_electric_records(restricoes):
        return [], read
    translation_checks, translation_diags = _electric_translation(case)
    return translation_checks, [*read, *translation_diags]


def _electric_translation(
    case: NewaveCase,
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """The electric constraints converted as ``convert newave`` converts them,
    writing nothing: the diagnostics the conversion raises, and a failed check
    with its diagnostic where it stops. What building the id map reports is
    left to the conversion."""
    from novomodelo_bridge.newave.converters.constraints import (
        convert_electric_constraints,
    )

    found: list[Diagnostic] = []
    try:
        with collect():
            id_map = case.id_map
        with collect() as found:
            convert_electric_constraints(case, id_map)
    except Exception as exc:
        failed = CheckItem(
            label="LIBS electrical restrictions translatable",
            passed=False,
            detail=str(exc),
        )
        return [failed], [
            *found,
            diagnostic_from_exception(exc, context=_PREFLIGHT_CONTEXT),
        ]
    return [], found


def _flow_translation(
    case: NewaveCase,
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """The flow constraints converted as ``convert newave`` converts them,
    writing nothing: the diagnostics the conversion raises, and a failed check
    with its diagnostic where it stops. What building the id map reports is
    left to the conversion."""
    from novomodelo_bridge.newave.converters.constraints import (
        convert_flow_constraints,
    )
    from novomodelo_bridge.newave.converters.hydro.productivity import (
        compute_prodt_sin_mean,
    )

    found: list[Diagnostic] = []
    try:
        with collect():
            id_map = case.id_map
        with collect() as found:
            convert_flow_constraints(
                case, id_map, prod_media_sin=compute_prodt_sin_mean(case)
            )
    except Exception as exc:
        failed = CheckItem(
            label="LIBS flow restrictions translatable",
            passed=False,
            detail=str(exc),
        )
        return [failed], [
            *found,
            diagnostic_from_exception(exc, context=_PREFLIGHT_CONTEXT),
        ]
    return [], found


def _canal_floor_check(
    case: NewaveCase,
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """The canal plants with a minimum outflow, found as ``convert newave`` finds
    them, writing nothing: the WARNING, and a failed check with its diagnostic
    where the ``CDESVIO`` records cannot be read. What building the id map
    reports is left to the conversion."""
    from novomodelo_bridge.newave.converters.hydro.entity import (
        canal_plant_floor_finding,
    )

    try:
        with collect():
            id_map = case.id_map
        finding = canal_plant_floor_finding(case, id_map)
    except Exception as exc:
        failed = CheckItem(
            label="modif.dat diversion records readable",
            passed=False,
            detail=str(exc),
        )
        return [failed], [diagnostic_from_exception(exc, context=_PREFLIGHT_CONTEXT)]
    return [], [] if finding is None else [finding]


def _id_map_check(case: NewaveCase) -> tuple[CheckItem, list[Diagnostic]]:
    """The deck's codes made ids as ``convert newave`` makes them: a failed
    check carrying the conversion's diagnostic for a code it refuses. What
    building the id map reports is left to the conversion."""
    try:
        with collect():
            id_map = case.id_map
    except Exception as exc:
        # Not only BridgeError: the id map reads dger.dat, whose parse failures
        # are any exception, and the conversion stops on the same read.
        return (
            CheckItem(label=_ID_MAP_LABEL, passed=False, detail=str(exc)),
            [diagnostic_from_exception(exc, context=_PREFLIGHT_CONTEXT)],
        )
    return (
        CheckItem(
            label=_ID_MAP_LABEL,
            passed=True,
            detail=(
                f"{counted(len(id_map.all_bus_ids), 'subsystem')}, "
                f"{counted(len(id_map.all_hydro_codes), 'hydro')}, "
                f"{counted(len(id_map.all_thermal_codes), 'thermal')}"
            ),
        ),
        [],
    )


def _pumping_station_check(
    case: NewaveCase,
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """The pumping stations read as ``convert newave`` reads them: a failed
    check carrying the conversion's diagnostic for a station it refuses, and
    nothing for a deck it accepts."""
    from novomodelo_bridge.newave.converters.pumping import read_pumping_inputs

    try:
        read_pumping_inputs(case)
    except Exception as exc:
        # Not only BridgeError: the read parses the LIBS files, and the
        # conversion stops on the same read.
        return (
            [CheckItem(label=_PUMPING_LABEL, passed=False, detail=str(exc))],
            [diagnostic_from_exception(exc, context=_PREFLIGHT_CONTEXT)],
        )
    return [], []


def _deficit_curve_check(case: NewaveCase) -> tuple[CheckItem, list[Diagnostic]]:
    """The deficit curves read as ``convert newave`` reads them: a failed check
    carrying the conversion's diagnostic for a curve it refuses."""
    from novomodelo_bridge.newave.converters.network import deficit_curves

    try:
        curves = deficit_curves(case)
    except BridgeError as exc:
        return (
            CheckItem(label=_DEFICIT_LABEL, passed=False, detail=str(exc)),
            [diagnostic_from_exception(exc, context=_PREFLIGHT_CONTEXT)],
        )
    real = sum(not curve.fictitious for curve in curves.submarkets)
    return (
        CheckItem(
            label=_DEFICIT_LABEL,
            passed=True,
            detail=f"{counted(real, 'submarket')} priced",
        ),
        [],
    )


def _micropenalty_check(
    case: NewaveCase,
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """The micro-penalties of ``micropenalidades.dat`` read as ``convert newave``
    reads them, writing nothing: what the read reports, and a failed check with
    its diagnostic for an entry the conversion refuses. No check without the
    file."""
    from novomodelo_bridge.newave.converters.network import micropenalty_values

    if case.files.micropenalidades is None:
        return [], []
    try:
        with collect() as found:
            micropenalty_values(case)
    except BridgeError as exc:
        return (
            [CheckItem(label=_MICROPENALTY_LABEL, passed=False, detail=str(exc))],
            [*found, diagnostic_from_exception(exc, context=_PREFLIGHT_CONTEXT)],
        )
    return (
        [
            CheckItem(
                label=_MICROPENALTY_LABEL,
                passed=True,
                detail="every entry convertible",
            )
        ],
        found,
    )


def _discovery_failure(exc: Exception) -> PreflightResult:
    """Build the blocking result for a failed file-discovery step."""
    return PreflightResult(
        verdict=PreflightVerdict.WILL_NOT_CONVERT,
        diagnostics=[diagnostic_from_exception(exc, context=_PREFLIGHT_CONTEXT)],
        checks=[
            CheckItem(label=_DISCOVERY_LABEL, passed=False, detail=str(exc)),
        ],
    )
