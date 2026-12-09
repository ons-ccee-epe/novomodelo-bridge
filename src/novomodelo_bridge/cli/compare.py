"""Compare-command handlers for ``compare newave`` / ``compare decomp``."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from novomodelo_bridge.cli.args import CompareArgs, ResolvedCompareArgs, _parse_formats
from novomodelo_bridge.cli.config import load_config
from novomodelo_bridge.cli.failure import _emit_convert_json, _fail
from novomodelo_bridge.cli.verdict import (
    build_verdict,
    decomp_dataset_summary,
    newave_dataset_summary,
)
from novomodelo_bridge.core.agreement import DEFAULT_TOLERANCE
from novomodelo_bridge.core.provenance import hash_input_files
from novomodelo_bridge.ui.console import print_status, render_diagnostics, spinner

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from novomodelo_bridge.cli.conversion_manifest import RecordedHorizon
    from novomodelo_bridge.comparators.charts.costs import PairedCost
    from novomodelo_bridge.comparators.dataset import ComparisonDataset
    from novomodelo_bridge.core.case_identity import CaseIds, EntityNames
    from novomodelo_bridge.core.diagnostics import Diagnostic
    from novomodelo_bridge.newave.case import NewaveCase
    from novomodelo_bridge.newave.horizon import StudyHorizon
    from novomodelo_bridge.newave.id_map import NewaveIdMap
    from novomodelo_bridge.novomodelo.readers import StageCount

_LOG = logging.getLogger(__name__)

_MANIFEST_EFFECT = (
    "the comparison takes the deck's study and post-study months, which a case "
    "converted with --study-months or --post-study-months does not have."
)


def _mismatch_diagnostic(
    reason: str, stage_count: StageCount, horizon: StudyHorizon
) -> Diagnostic:
    from novomodelo_bridge.core.diagnostics import Diagnostic, Severity, counted

    study = counted(horizon.deck_study_months, "study month")
    post = counted(horizon.deck_pos_months, "post-study month")
    return Diagnostic(
        code="study-horizon-mismatch",
        severity=Severity.WARNING,
        category="Study horizon",
        title="Case compared on the deck's horizon",
        summary=(
            f"{reason}, so the comparison takes the deck's {study} and {post}. "
            "The inputs it rebuilds from the deck, such as the block durations of "
            "the Productivity tab's operating points, follow the deck's horizon, "
            "not the case's."
        ),
        notes=[f"Path: {stage_count.directory}"],
        remediation=(
            "Compare the case against the NEWAVE deck it was converted from, with "
            "conversion_manifest.json kept beside its stages.json."
        ),
    )


def _misfit_reason(
    recorded: RecordedHorizon, stage_count: StageCount, horizon: StudyHorizon
) -> str | None:
    from novomodelo_bridge.core.diagnostics import counted
    from novomodelo_bridge.newave.horizon import MIN_STUDY_MONTHS

    if recorded.command != "convert newave":
        return "The case's conversion_manifest.json was not written by convert newave"
    months = recorded.months()
    if months is None:
        return (
            "The case's conversion_manifest.json gives a study or post-study "
            "length that is not a whole number of months"
        )
    deck_study = horizon.deck_study_months
    n = deck_study if months[0] is None else months[0]
    q = horizon.deck_pos_months if months[1] is None else months[1]
    first_start = stage_count.first_start
    if n > deck_study:
        return (
            f"The case's conversion_manifest.json gives {counted(n, 'study month')}, "
            f"more than the deck's {deck_study}"
        )
    if n < MIN_STUDY_MONTHS and n != deck_study:
        return (
            f"The case's conversion_manifest.json gives {counted(n, 'study month')}, "
            f"fewer than the {MIN_STUDY_MONTHS} a shortened study needs"
        )
    if q < 0:
        return (
            "The case's conversion_manifest.json gives a negative number of "
            "post-study months"
        )
    if first_start is None:
        return "The case's stages.json gives no start date for its first stage"
    deck_year, deck_month = horizon.year_month(0)
    if (first_start.year, first_start.month) != (deck_year, deck_month):
        return (
            f"The case's stages.json starts in {first_start.year:04d}-"
            f"{first_start.month:02d}, where the deck starts in {deck_year:04d}-"
            f"{deck_month:02d}"
        )
    if stage_count.count != n + q:
        return (
            f"The case's stages.json has {counted(stage_count.count, 'stage')}, "
            f"where its conversion_manifest.json gives {counted(n, 'study month')} "
            f"and {counted(q, 'post-study month')}, {n + q} in all"
        )
    return None


def compared_newave_case(case: NewaveCase, novomodelo_output_dir: Path) -> NewaveCase:
    """The case ``compare newave`` compares on: *case*, or the deck rebuilt on the
    study and post-study months the converted case was made with.

    The months come from the ``conversion_manifest.json`` beside the
    ``stages.json`` of *novomodelo_output_dir*, when that file's stage count is
    their sum. Any other outcome returns *case*, with a ``study-horizon-mismatch``
    warning when the case does not fit the deck or its manifest, and a
    ``report-file-missing`` or ``report-file-unreadable`` finding when the manifest
    cannot be used.
    """
    from novomodelo_bridge.cli.conversion_manifest import (
        MANIFEST_FILE,
        read_recorded_horizon,
    )
    from novomodelo_bridge.core.diagnostics import (
        counted,
        emit,
        report_file_missing_diagnostic,
        report_file_unreadable_diagnostic,
    )
    from novomodelo_bridge.newave.case import NewaveCase
    from novomodelo_bridge.novomodelo.readers import read_novomodelo_stage_count

    stage_count = read_novomodelo_stage_count(novomodelo_output_dir)
    if stage_count is None:
        return case
    horizon = case.horizon
    manifest_path = stage_count.directory / MANIFEST_FILE
    recorded = read_recorded_horizon(stage_count.directory)
    if recorded is None:
        finding = report_file_missing_diagnostic(
            MANIFEST_FILE, manifest_path, _MANIFEST_EFFECT
        )
    elif recorded.unreadable is not None:
        finding = report_file_unreadable_diagnostic(
            MANIFEST_FILE, manifest_path, _MANIFEST_EFFECT, recorded.unreadable
        )
    else:
        reason = _misfit_reason(recorded, stage_count, horizon)
        if reason is not None:
            emit(_mismatch_diagnostic(reason, stage_count, horizon), logger=_LOG)
            return case
        months = recorded.months()
        assert months is not None
        study, post = months
        if study in (None, horizon.deck_study_months) and post in (
            None,
            horizon.deck_pos_months,
        ):
            return case
        return NewaveCase.from_directory(
            case.files.directory, study_months=study, post_study_months=post
        )
    emit(finding, logger=_LOG)
    if stage_count.count != horizon.deck_total_stages:
        reason = (
            f"The case's stages.json has {counted(stage_count.count, 'stage')}, "
            f"where the deck has {horizon.deck_total_stages}, and no "
            "conversion_manifest.json beside it gives the case's own study and "
            "post-study months"
        )
        emit(_mismatch_diagnostic(reason, stage_count, horizon), logger=_LOG)
    return case


def _load_compare_context(
    newave_dir: Path,
    novomodelo_output_dir: Path,
    *,
    command: str,
    args: CompareArgs,
) -> tuple[NewaveCase, NewaveIdMap]:
    """Load the source model case and its own id map, whose ids are the codes.

    Setup for `compare newave`. Builds the parsed case once (so the id-map
    reuses its cached readers) on the horizon the converted case was made
    with.

    Exits the process with code 1 via :func:`_fail` (a rendered diagnostic, or
    under ``--json`` a verdict envelope) if the source model case is missing
    (``FileNotFoundError`` from ``NewaveCase.from_directory``), holds no
    result table (``SourceRunIncompleteError`` from ``require_run_results``),
    or is refused (a ``BridgeError`` raised while the id-map parses the deck).
    """
    from novomodelo_bridge.comparators.newave.readers import require_run_results
    from novomodelo_bridge.core.errors import BridgeError
    from novomodelo_bridge.newave.case import NewaveCase

    try:
        case = NewaveCase.from_directory(newave_dir)
        require_run_results(newave_dir)
        id_map = case.id_map
    except (FileNotFoundError, BridgeError) as exc:
        _fail(command, args, exc, 1)

    case = compared_newave_case(case, novomodelo_output_dir)
    id_map = case.id_map
    return case, id_map


def _case_ids(
    novomodelo_output_dir: Path, deck: Callable[[], EntityNames]
) -> tuple[CaseIds, list[int]]:
    """The ids the case of *novomodelo_output_dir* gives the entities of the
    *deck* names, paired by name, and the case's hydro ids.

    Without a ``system/hydros.json`` holding a plant there is no case to pair
    with: every deck id stands in for the case's and the deck is not read.

    Raises:
        CaseIdentityError: the case was not converted from the deck, or a
            name repeats (:func:`~novomodelo_bridge.core.case_identity.pair_by_name`).
    """
    from novomodelo_bridge.core.case_identity import (
        CaseIds,
        EntityNames,
        pair_by_name,
    )
    from novomodelo_bridge.novomodelo.readers import (
        read_novomodelo_buses,
        read_novomodelo_hydros,
        read_novomodelo_thermals,
    )

    hydros = read_novomodelo_hydros(novomodelo_output_dir)
    if not hydros:
        return CaseIds(), []
    case = EntityNames(
        hydros={hydro["id"]: str(hydro.get("name", "")) for hydro in hydros},
        thermals={
            thermal["id"]: str(thermal.get("name", ""))
            for thermal in read_novomodelo_thermals(novomodelo_output_dir)
        },
        buses={
            bus["id"]: str(bus.get("name", ""))
            for bus in read_novomodelo_buses(novomodelo_output_dir)
        },
    )
    return pair_by_name(deck(), case), list(case.hydros)


def _resolve_compare_formats(command: str, args: CompareArgs) -> set[str]:
    """Parse ``--format`` before the comparison runs; a bad token exits 2."""
    try:
        return _parse_formats(args.format)
    except ValueError as exc:
        _fail(command, args, exc, 2)


def _export_compare_artifacts(
    dataset: ComparisonDataset,
    *,
    formats: set[str],
    args: CompareArgs,
    command: str,
    source_dir: Path,
    novomodelo_output_dir: Path,
    tolerance: float,
    out_dir_arg: Path | None,
    input_files: list[dict[str, object]] | None = None,
    diagnostics: list[dict[str, object]] | None = None,
    quiet_status: bool = False,
) -> Path:
    """Write the machine-readable comparison artifacts *formats* asks for.

    Shared by `compare newave` and `compare decomp` (``source_dir`` names the
    source-case directory generically — the manifest field itself is
    reused across both callers). Returns the resolved out_dir for the
    handler's HTML report.

    A write failure must NOT change the comparison exit code, so an
    ``OSError`` is warned and swallowed.

    *quiet_status* (set by ``--json``) gates ONLY the ``Artifacts written to …``
    stdout status line so stdout stays pure JSON; the file export still runs and
    the ``OSError`` write-failure warning still reaches stderr.
    """
    from novomodelo_bridge.comparators.export import write_artifacts

    out_dir: Path = out_dir_arg or (novomodelo_output_dir / "comparison_artifacts")
    export_formats = formats & {"csv", "parquet", "json"}

    try:
        write_artifacts(
            dataset,
            command=command,
            source_dir=source_dir,
            novomodelo_output_dir=novomodelo_output_dir,
            tolerance=tolerance,
            out_dir=out_dir,
            formats=sorted(export_formats),
            input_files=input_files,
            diagnostics=diagnostics,
        )
        if not quiet_status:
            print_status(f"Artifacts written to {out_dir}")
    except OSError as exc:
        print_status(
            f"Warning: failed to write artifacts: {exc}",
            console=args.err_console(),
            style="#F5A623",
        )

    return out_dir


def _build_html_compare_report(
    dataset: ComparisonDataset, formats: set[str], *, reference_label: str
) -> str | None:
    """Build the HTML report when *formats* asks for it (``html``/``all``).

    Call it inside the run's ``diagnostics.collect()`` block: the report's
    charts emit diagnostics, which outside a sink are only logged and never
    reach the comparison notes, the ``comparison.json`` manifest or the
    ``--json`` envelope.
    """
    if "html" not in formats:
        return None
    from novomodelo_bridge.comparators.report_builder import build_comparison_report

    return build_comparison_report(dataset, reference_label=reference_label)


def _write_html_compare_report(html: str, out_dir: Path, args: CompareArgs) -> None:
    """Write the HTML report built by :func:`_build_html_compare_report`.

    The file is still written under ``--json`` (it is a ``--format``
    artifact); only its stdout advisory is routed to stderr so stdout stays
    pure JSON.
    """
    report_path = out_dir / "report.html"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html, encoding="utf-8")
    print_status(
        f"HTML report written to {report_path}",
        console=args.err_console() if args.json_output else None,
    )


def _resolve_compare_settings(args: CompareArgs) -> ResolvedCompareArgs:
    """Return *args* with tolerance/format/out_dir filled in from config.

    Implements the bottom two rungs of the precedence chain
    **CLI flag > env var > config file > built-in default**: Typer has already
    resolved flag-or-env into ``args`` (a non-``None`` value means the flag or
    env var supplied it), so this fills in the config-file value, then the
    built-in default, for whatever is still ``None``. ``args`` is frozen, so
    the resolved settings come back as a new instance; the input is untouched.

    Loads the config once via :func:`load_config` (discovery from cwd) and emits
    one stderr WARNING note per load warning (e.g. a malformed config file). It
    never raises and never changes the exit code; config provenance stays off
    stdout so a ``--json``-style payload remains deterministic.
    """
    cfg = load_config()

    if args.tolerance is not None:
        resolved_tolerance = args.tolerance
    elif cfg.results_tolerance is not None:
        resolved_tolerance = cfg.results_tolerance
    else:
        resolved_tolerance = DEFAULT_TOLERANCE

    # Format: only consult config when neither flag nor env supplied it. Leave
    # ``None`` (rather than pre-expanding) so ``_parse_formats`` stays the single
    # validator/expander downstream.
    resolved_format = args.format
    if resolved_format is None and cfg.formats is not None:
        resolved_format = list(cfg.formats)

    # Out-dir: only consult config when neither flag nor env supplied it. The
    # config value may itself be ``None``, which keeps the derived
    # ``<novomodelo_output_dir>/comparison_artifacts`` default downstream.
    resolved_out_dir = args.out_dir if args.out_dir is not None else cfg.out_dir

    # Surface any config-load warnings on stderr only (never stdout), matching
    # the side-file advisory pattern used by ``_export_compare_artifacts``.
    for warning in cfg.warnings:
        print_status(
            warning,
            console=args.err_console(),
            style="#F5A623",
        )

    return ResolvedCompareArgs(
        json_output=args.json_output,
        verbose=args.verbose,
        log_file=args.log_file,
        no_color=args.no_color,
        quiet=args.quiet,
        source_dir=args.source_dir,
        novomodelo_output_dir=args.novomodelo_output_dir,
        tolerance=resolved_tolerance,
        format=resolved_format,
        out_dir=resolved_out_dir,
    )


def _training_costs(dataset: ComparisonDataset) -> tuple[PairedCost, ...]:
    from novomodelo_bridge.comparators.charts.costs import training_costs

    render = dataset.render
    return training_costs(
        render.nw_convergence,
        render.novomodelo_convergence,
        render.nw_costs,
        render.novomodelo_costs,
    )


def _run_newave_comparison(args: CompareArgs) -> None:
    """Execute the compare newave subcommand.

    ``compare newave`` is informational (a descriptive NEWAVE-vs-Novomodelo
    divergence report), so a divergence never changes the exit code (0). Only a
    failure to compare does, routed through :func:`_fail`: a source case that is
    missing or refused (1), and a case converted from another deck or whose
    entities cannot be paired with the deck's by name, a run output written
    from an earlier conversion of the case or an unreadable Novomodelo output
    (2). The deck and the case pair by name, so a case converted before ids
    took the deck's codes is compared like one converted after.
    """
    args = _resolve_compare_settings(args)

    from novomodelo_bridge.comparators.export import MANIFEST_FILE
    from novomodelo_bridge.comparators.newave.alignment import (
        build_entity_alignment,
        deck_entity_names,
    )
    from novomodelo_bridge.comparators.newave.results import compare_results
    from novomodelo_bridge.comparators.verdict import (
        build_compare_verdict,
        compare_status,
    )
    from novomodelo_bridge.core import diagnostics as dx
    from novomodelo_bridge.core.case_identity import match_output_hydros
    from novomodelo_bridge.core.errors import (
        CaseIdentityError,
        NovomodeloPartitionMissingError,
    )
    from novomodelo_bridge.novomodelo.readers import (
        NovomodeloReadError,
        read_novomodelo_lines,
        read_novomodelo_output_hydro_ids,
    )
    from novomodelo_bridge.ui.compare_summary import print_results_summary_from_dataset

    newave_dir: Path = args.source_dir
    novomodelo_output_dir: Path = args.novomodelo_output_dir
    tolerance: float = args.tolerance
    formats = _resolve_compare_formats("compare newave", args)

    # NovomodeloPartitionMissingError (the run did not write a partition this
    # compare needs) is not a NovomodeloOutputError, unlike NovomodeloReadError (a
    # malformed output file): both must stay in the ``except``, or the dropped
    # one crashes with a bare traceback instead of exit 2.
    with dx.collect() as compare_diagnostics:
        case, deck_id_map = _load_compare_context(
            newave_dir, novomodelo_output_dir, command="compare newave", args=args
        )
        try:
            case_ids, case_hydro_ids = _case_ids(
                novomodelo_output_dir, lambda: deck_entity_names(case, deck_id_map)
            )
            id_map = deck_id_map.with_case_ids(case_ids)
            alignment = build_entity_alignment(
                id_map, case, read_novomodelo_lines(novomodelo_output_dir)
            )
            output_ids = read_novomodelo_output_hydro_ids(novomodelo_output_dir)
            if output_ids:
                match_output_hydros(
                    case_hydro_ids
                    or [entity.novomodelo_id for entity in alignment.hydros],
                    output_ids,
                )
            with spinner(
                "Comparing results…",
                verbose=args.verbose > 0,
                quiet=args.quiet,
                no_color=args.no_color,
            ):
                dataset = compare_results(
                    case=case,
                    id_map=id_map,
                    alignment=alignment,
                    novomodelo_output_dir=novomodelo_output_dir,
                    tolerance=tolerance,
                )
        except (
            CaseIdentityError,
            NovomodeloReadError,
            NovomodeloPartitionMissingError,
        ) as exc:
            _fail("compare newave", args, exc, 2, found_before=compare_diagnostics)
        report_html = _build_html_compare_report(
            dataset, formats, reference_label="NEWAVE"
        )
    compare_diagnostics = dx.finalize_diagnostics(compare_diagnostics)

    verdict = build_compare_verdict(dataset)

    # Print text summary (sourced from the dataset). Under --json the Rich tables
    # are suppressed in favour of a single machine-readable verdict on stdout;
    # under --quiet the summary is suppressed too, but diagnostics still render.
    if not args.json_output:
        if not args.quiet:
            print_results_summary_from_dataset(
                dataset,
                newave_dir,
                novomodelo_output_dir,
                verdict=verdict,
                training=_training_costs(dataset),
                verbose=args.verbose > 0,
                console=args.out_console(),
            )
        render_diagnostics(
            compare_diagnostics,
            heading="Comparison notes",
            console=args.err_console(),
            quiet=args.quiet,
            verbose=args.verbose > 0,
            details_file=MANIFEST_FILE,
        )

    out_dir = _export_compare_artifacts(
        dataset,
        formats=formats,
        args=args,
        command="compare newave",
        source_dir=newave_dir,
        novomodelo_output_dir=novomodelo_output_dir,
        tolerance=tolerance,
        out_dir_arg=args.out_dir,
        input_files=hash_input_files(case.files),
        diagnostics=[d.to_dict() for d in compare_diagnostics],
        quiet_status=args.json_output,
    )

    if report_html is not None:
        _write_html_compare_report(report_html, out_dir, args)

    if args.json_output:
        # ``status`` is DECOUPLED from the exit code (this command always
        # exits 0) and uses the shared ``compare_status`` vocabulary, so an
        # empty dataset reports "no-comparable-rows", not "mismatch".
        status = compare_status(dataset)
        _emit_convert_json(
            build_verdict(
                "compare newave",
                status,
                newave_dataset_summary(dataset),
                compare_diagnostics,
            )
        )


def _run_decomp_comparison(args: CompareArgs) -> None:
    """Execute the compare decomp subcommand.

    Informational like ``compare newave``: divergences never change the exit
    code (0) -- the command describes them rather than judging them. These
    failures stop it: a source deck that is missing, refused, or left no
    results by its run (exit 1), and a case converted from another deck or
    whose entities cannot be paired with the deck's by name, a run output
    written from an earlier conversion of the case or an unreadable *existing*
    output file (exit 2) -- reporting a match on data we could not read, or on
    a different deck's plants, would be worse than stopping. The deck and the
    case pair by name, as in ``compare newave``.
    """
    from novomodelo_bridge.comparators.decomp.readers import require_run_results
    from novomodelo_bridge.comparators.decomp.results import build_decomp_dataset
    from novomodelo_bridge.comparators.export import MANIFEST_FILE
    from novomodelo_bridge.comparators.verdict import (
        build_compare_verdict,
        compare_status,
    )
    from novomodelo_bridge.core import diagnostics as dx
    from novomodelo_bridge.core.case_identity import match_output_hydros
    from novomodelo_bridge.core.errors import (
        BridgeError,
        CaseIdentityError,
        NovomodeloOutputError,
        NovomodeloPartitionMissingError,
        SourceRunIncompleteError,
    )
    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.case_identity import deck_entity_names
    from novomodelo_bridge.novomodelo.readers import (
        NovomodeloReadError,
        read_novomodelo_output_hydro_ids,
    )
    from novomodelo_bridge.ui.compare_summary import print_results_summary_from_dataset

    # Resolved first so ``build_decomp_dataset`` gets a concrete tolerance, not
    # the raw, possibly-``None`` CLI value.
    args = _resolve_compare_settings(args)
    formats = _resolve_compare_formats("compare decomp", args)

    try:
        decomp_case = DecompCase.from_directory(args.source_dir)
        require_run_results(args.source_dir)
    except (FileNotFoundError, SourceRunIncompleteError) as exc:
        _fail("compare decomp", args, exc, 1)

    with dx.collect() as compare_diagnostics:
        try:
            case_ids, case_hydro_ids = _case_ids(
                args.novomodelo_output_dir, lambda: deck_entity_names(decomp_case)
            )
            output_ids = read_novomodelo_output_hydro_ids(args.novomodelo_output_dir)
            if output_ids:
                match_output_hydros(
                    case_hydro_ids or decomp_case.id_map.hydro_ids, output_ids
                )
            with spinner(
                "Comparing results…",
                verbose=args.verbose > 0,
                quiet=args.quiet,
                no_color=args.no_color,
            ):
                dataset = build_decomp_dataset(
                    args.source_dir,
                    args.novomodelo_output_dir,
                    tolerance=args.tolerance,
                    case_ids=case_ids,
                )
        except (
            CaseIdentityError,
            NovomodeloReadError,
            NovomodeloOutputError,
            NovomodeloPartitionMissingError,
        ) as exc:
            _fail("compare decomp", args, exc, 2, found_before=compare_diagnostics)
        except BridgeError as exc:
            _fail("compare decomp", args, exc, 1, found_before=compare_diagnostics)
        except (FileNotFoundError, ValueError) as exc:
            _fail("compare decomp", args, exc, 2, found_before=compare_diagnostics)
        report_html = _build_html_compare_report(
            dataset, formats, reference_label="DECOMP"
        )
    compare_diagnostics = dx.finalize_diagnostics(compare_diagnostics)

    verdict = build_compare_verdict(dataset)

    if not args.json_output:
        if not args.quiet:
            print_results_summary_from_dataset(
                dataset,
                args.source_dir,
                args.novomodelo_output_dir,
                verdict=verdict,
                training=_training_costs(dataset),
                verbose=args.verbose > 0,
                reference_label="DECOMP",
                console=args.out_console(),
            )
        render_diagnostics(
            compare_diagnostics,
            heading="Comparison notes",
            console=args.err_console(),
            quiet=args.quiet,
            verbose=args.verbose > 0,
            details_file=MANIFEST_FILE,
        )

    out_dir = _export_compare_artifacts(
        dataset,
        formats=formats,
        args=args,
        command="compare decomp",
        source_dir=args.source_dir,
        novomodelo_output_dir=args.novomodelo_output_dir,
        tolerance=args.tolerance,
        out_dir_arg=args.out_dir,
        input_files=hash_input_files(decomp_case.files),
        diagnostics=[d.to_dict() for d in compare_diagnostics],
        quiet_status=args.json_output,
    )

    if report_html is not None:
        _write_html_compare_report(report_html, out_dir, args)

    if args.json_output:
        # ``status`` is DECOUPLED from the exit code (this command always
        # exits 0, mirroring ``compare newave``) and uses the shared
        # ``compare_status`` vocabulary.
        summary = decomp_dataset_summary(dataset)
        status = compare_status(dataset)
        _emit_convert_json(
            build_verdict("compare decomp", status, summary, compare_diagnostics)
        )
