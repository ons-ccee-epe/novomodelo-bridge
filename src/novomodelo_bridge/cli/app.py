"""Command-line interface entry point for novomodelo-bridge."""

from __future__ import annotations

import codecs
import io
import logging
import sys
from pathlib import Path
from typing import Annotated

import typer

from novomodelo_bridge import __version__
from novomodelo_bridge.cli.args import (
    CheckArgs,
    CompareArgs,
    DashboardArgs,
    DecompConvertArgs,
    NewaveCheckArgs,
    NewaveConvertArgs,
)
from novomodelo_bridge.cli.check import _run_check, _run_decomp_check
from novomodelo_bridge.cli.compare import _run_decomp_comparison, _run_newave_comparison
from novomodelo_bridge.cli.compare_version import _run_novomodelo_comparison
from novomodelo_bridge.cli.convert import _run_decomp_conversion, _run_newave_conversion
from novomodelo_bridge.cli.dashboard import _run_dashboard
from novomodelo_bridge.cli.export import export_app
from novomodelo_bridge.cli.failure import JsonUsageErrorGroup

# Re-exported so ``cli._NULL_HANDLER`` keeps resolving for the
# ``test_configure_logging_levels`` import + the ``cli._configure_logging`` spy sites.
from novomodelo_bridge.cli.logging_config import NULL_HANDLER as _NULL_HANDLER  # noqa: F401
from novomodelo_bridge.cli.logging_config import configure_logging as _configure_logging
from novomodelo_bridge.cli.logging_config import restore_log_file_handler
from novomodelo_bridge.cli.validate import (
    _partition_validation_warnings as _partition_validation_warnings,
)
from novomodelo_bridge.newave.horizon import MIN_STUDY_MONTHS
from novomodelo_bridge.novomodelo.case_writer import (
    DEFAULT_FLOAT_DIGITS,
    MAX_FLOAT_DIGITS,
)
from novomodelo_bridge.novomodelo.compat import (
    MIN_NOVOMODELO_VERSION as MIN_NOVOMODELO_VERSION,
)
from novomodelo_bridge.ui.console import print_status

# ---------------------------------------------------------------------------
# Typer application
# ---------------------------------------------------------------------------

_VerboseOpt = Annotated[
    int,
    typer.Option(
        "--verbose",
        "-v",
        count=True,
        help="Print warnings and notes in full and raise the console log level (-v INFO, -vv DEBUG).",
    ),
]
_LogFileOpt = Annotated[
    Path | None,
    typer.Option(
        "--log-file",
        metavar="PATH",
        help="Write the full DEBUG log to PATH (the console verbosity is unaffected).",
    ),
]
_NoColorOpt = Annotated[
    bool,
    typer.Option(
        "--no-color",
        help="Disable coloured output (also honoured via the NO_COLOR env var).",
    ),
]
_QuietOpt = Annotated[
    bool,
    typer.Option(
        "--quiet",
        help="Suppress the summary and info notes; warnings/errors still show.",
    ),
]
_JsonFloatDigitsOpt = Annotated[
    int,
    typer.Option(
        "--json-float-digits",
        metavar="N",
        min=1,
        max=MAX_FLOAT_DIGITS,
        help=(
            "Write every float in the case's JSON files with N significant "
            f"digits (1-{MAX_FLOAT_DIGITS}); {MAX_FLOAT_DIGITS} keeps full "
            "precision. Parquet files are unaffected. Below 10 digits novomodelo may "
            "reject the case, since it cross-checks JSON values against Parquet "
            "tables and unit-group sums to a 1e-9 relative tolerance."
        ),
    ),
]
_StudyMonthsOpt = Annotated[
    int | None,
    typer.Option(
        "--study-months",
        metavar="N",
        min=MIN_STUDY_MONTHS,
        help=(
            f"Keep only the first N study months ({MIN_STUDY_MONTHS} up to the "
            "deck's study months in dger.dat). Below the deck's, the post-study "
            "months follow month N and take their values from the last study "
            "year in place of the deck's POS records, and plants that enter "
            "from month N on stay in the case without operating. Results "
            "differ from the NEWAVE run of the same deck unless N equals the "
            "deck's study months."
        ),
    ),
]
_PostStudyMonthsOpt = Annotated[
    int | None,
    typer.Option(
        "--post-study-months",
        metavar="Q",
        min=0,
        help=(
            "Use Q post-study months in place of the 12 x num_anos_pos_estudo "
            "in dger.dat; plants that enter in the months cut stay in the case "
            "without operating, and added months repeat the post-study values "
            "month by month. Results differ from the NEWAVE run of the same "
            "deck unless Q equals 12 x num_anos_pos_estudo."
        ),
    ),
]
_FormatOpt = Annotated[
    list[str] | None,
    typer.Option(
        "--format",
        metavar="FORMAT",
        envvar="NOVOMODELO_BRIDGE_FORMAT",
        help=(
            "Output formats: console,html,csv,parquet,json,all. "
            "Comma-separated and/or repeatable. Overridable via "
            "NOVOMODELO_BRIDGE_FORMAT or novomodelo-bridge.toml. "
            "(default: console,parquet,json)"
        ),
    ),
]
_OutDirOpt = Annotated[
    Path | None,
    typer.Option(
        "--out-dir",
        envvar="NOVOMODELO_BRIDGE_OUT_DIR",
        help=(
            "Directory for file artifacts. Overridable via NOVOMODELO_BRIDGE_OUT_DIR "
            "or novomodelo-bridge.toml. "
            "(default: <novomodelo_output_dir>/comparison_artifacts)."
        ),
    ),
]
_VersionOutDirOpt = Annotated[
    Path | None,
    typer.Option(
        "--out-dir",
        envvar="NOVOMODELO_BRIDGE_OUT_DIR",
        help=(
            "Directory for file artifacts. Overridable via NOVOMODELO_BRIDGE_OUT_DIR "
            "or novomodelo-bridge.toml. "
            "(default: <candidate_output>/version_comparison_artifacts)."
        ),
    ),
]
_JsonOpt = Annotated[
    bool,
    typer.Option(
        "--json",
        help=(
            "Emit a single machine-readable JSON verdict to stdout and "
            "suppress the human-readable (Rich) output."
        ),
    ),
]
_ToleranceOpt = Annotated[
    float | None,
    typer.Option(
        envvar="NOVOMODELO_BRIDGE_RESULTS_TOLERANCE",
        help=(
            "Largest gap, as a fraction, at which a variable counts as close "
            "(default 0.05); beyond four times it a variable is far. Overridable "
            "via NOVOMODELO_BRIDGE_RESULTS_TOLERANCE or novomodelo-bridge.toml."
        ),
    ),
]

app = typer.Typer(
    name="novomodelo-bridge",
    cls=JsonUsageErrorGroup,
    help="Convert power system data to Novomodelo input format.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    add_completion=True,
)
convert_app = typer.Typer(help="Convert data from a source format to Novomodelo JSON.")
compare_app = typer.Typer(
    help="Compare source model inputs/results against Novomodelo, "
    "or two Novomodelo outputs against each other."
)
check_app = typer.Typer(help="Validate source-model inputs without converting.")
app.add_typer(convert_app, name="convert")
app.add_typer(compare_app, name="compare")
app.add_typer(check_app, name="check")
app.add_typer(export_app, name="export")


def _version_callback(value: bool) -> None:
    if value:
        print_status(f"novomodelo-bridge {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Convert power system data to Novomodelo input format."""


@convert_app.command("newave")
def _convert_newave(
    src: Annotated[Path, typer.Argument(help="Path to the NEWAVE case directory.")],
    dst: Annotated[
        Path, typer.Argument(help="Path to the output Novomodelo case directory.")
    ],
    validate: Annotated[
        bool,
        typer.Option(
            "--validate",
            help="After conversion, validate the output with the novomodelo package.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Overwrite destination directory if it already contains files.",
        ),
    ] = False,
    diagnostics_json: Annotated[
        Path | None,
        typer.Option(
            "--diagnostics-json",
            metavar="PATH",
            help=(
                "Also write the conversion diagnostics (counts + findings) as "
                "JSON once the conversion completes."
            ),
        ),
    ] = None,
    json_output: _JsonOpt = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help=(
                "Run the full conversion in memory and report what would be "
                "written, without creating or modifying the destination directory."
            ),
        ),
    ] = False,
    json_float_digits: _JsonFloatDigitsOpt = DEFAULT_FLOAT_DIGITS,
    study_months: _StudyMonthsOpt = None,
    post_study_months: _PostStudyMonthsOpt = None,
    verbose: _VerboseOpt = 0,
    log_file: _LogFileOpt = None,
    no_color: _NoColorOpt = False,
    quiet: _QuietOpt = False,
) -> None:
    """Convert a NEWAVE case directory to a Novomodelo case directory."""
    _configure_logging(verbose, log_file)
    _run_newave_conversion(
        NewaveConvertArgs(
            src=src,
            dst=dst,
            validate=validate,
            force=force,
            diagnostics_json=diagnostics_json,
            json_output=json_output,
            dry_run=dry_run,
            json_float_digits=json_float_digits,
            study_months=study_months,
            post_study_months=post_study_months,
            verbose=verbose,
            log_file=log_file,
            no_color=no_color,
            quiet=quiet,
        )
    )


@convert_app.command("decomp")
def _convert_decomp(
    src: Annotated[Path, typer.Argument(help="Path to the DECOMP deck directory.")],
    dst: Annotated[
        Path, typer.Argument(help="Path to the output Novomodelo case directory.")
    ],
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Overwrite destination directory if it already contains files.",
        ),
    ] = False,
    validate: Annotated[
        bool,
        typer.Option(
            "--validate",
            help="After conversion, validate the output with the novomodelo package.",
        ),
    ] = False,
    diagnostics_json: Annotated[
        Path | None,
        typer.Option(
            "--diagnostics-json",
            metavar="PATH",
            help=(
                "Also write the conversion diagnostics (counts + findings) as "
                "JSON once the conversion completes."
            ),
        ),
    ] = None,
    json_output: _JsonOpt = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help=(
                "Run the full conversion in memory and report what would be "
                "written, without creating or modifying the destination directory."
            ),
        ),
    ] = False,
    json_float_digits: _JsonFloatDigitsOpt = DEFAULT_FLOAT_DIGITS,
    no_fcf: Annotated[
        bool,
        typer.Option(
            "--no-fcf",
            help=(
                "Skip importing the deck's boundary FCF. By default, when the "
                "deck declares cortes/cortesh files (its FC records), they are "
                "imported as a terminal-stage novomodelo policy checkpoint via an "
                "in-process 1-iteration novomodelo pass (slow; requires novomodelo-python). "
                "Pass this for a quick conversion without the terminal FCF. "
                "The FCF is always skipped under --dry-run."
            ),
        ),
    ] = False,
    verbose: _VerboseOpt = 0,
    log_file: _LogFileOpt = None,
    no_color: _NoColorOpt = False,
    quiet: _QuietOpt = False,
) -> None:
    """Convert a DECOMP deck revision to a Novomodelo case directory.

    Deck features the conversion leaves out (``check decomp`` lists them per
    deck) are reported as warnings, never dropped silently. The boundary FCF is
    imported by default whenever the deck declares its cut files; ``--no-fcf``
    skips it.
    """
    _configure_logging(verbose, log_file)
    _run_decomp_conversion(
        DecompConvertArgs(
            src=src,
            dst=dst,
            force=force,
            validate=validate,
            diagnostics_json=diagnostics_json,
            json_output=json_output,
            dry_run=dry_run,
            no_fcf=no_fcf,
            json_float_digits=json_float_digits,
            verbose=verbose,
            log_file=log_file,
            no_color=no_color,
            quiet=quiet,
        )
    )


@compare_app.command("decomp")
def _compare_decomp(
    decomp_dir: Annotated[
        Path,
        typer.Argument(
            help="Path to the DECOMP deck directory (deck + dec_oper_*.csv "
            "result files, all directly in it)."
        ),
    ],
    novomodelo_output_dir: Annotated[
        Path, typer.Argument(help="Path to the Novomodelo output directory.")
    ],
    tolerance: _ToleranceOpt = None,
    fmt: _FormatOpt = None,
    out_dir: _OutDirOpt = None,
    json_output: _JsonOpt = False,
    verbose: _VerboseOpt = 0,
    log_file: _LogFileOpt = None,
    no_color: _NoColorOpt = False,
    quiet: _QuietOpt = False,
) -> None:
    """Compare a DECOMP run's published operation against Novomodelo's simulation.

    Informational: divergences never change the exit code. Exits 1 if the source
    case is not found or is refused, or holds no dec_oper_*.csv table (the DECOMP
    run did not finish), and 2 if the case numbers its plants by position, the
    Novomodelo output was written from an earlier conversion of the case, or the
    output cannot be read.

    The Overview tab's cost breakdown is at present value on both sides:
    each stage's DECOMP parcels are discounted by that stage's ratio of
    present-value to nominal cost, both printed in DECOMP's cost report.
    Percentile bands are omitted (or labelled low-N where one would
    otherwise appear) for a deterministic tree with too few scenarios to
    report a spread without synthesizing it.
    """
    _configure_logging(verbose, log_file)
    _run_decomp_comparison(
        CompareArgs(
            source_dir=decomp_dir,
            novomodelo_output_dir=novomodelo_output_dir,
            format=fmt,
            out_dir=out_dir,
            tolerance=tolerance,
            json_output=json_output,
            verbose=verbose,
            log_file=log_file,
            no_color=no_color,
            quiet=quiet,
        )
    )


@compare_app.command("newave")
def _compare_newave(
    newave_dir: Annotated[
        Path,
        typer.Argument(
            help="Path to the NEWAVE case directory (case + MEDIAS-*.CSV "
            "result files, all directly in it)."
        ),
    ],
    novomodelo_output_dir: Annotated[
        Path, typer.Argument(help="Path to the Novomodelo output directory.")
    ],
    tolerance: _ToleranceOpt = None,
    fmt: _FormatOpt = None,
    out_dir: _OutDirOpt = None,
    json_output: _JsonOpt = False,
    verbose: _VerboseOpt = 0,
    log_file: _LogFileOpt = None,
    no_color: _NoColorOpt = False,
    quiet: _QuietOpt = False,
) -> None:
    """Compare NEWAVE published results against Novomodelo simulation output.

    Informational: divergences never change the exit code. Exits 1 if the source
    case is not found or is refused, or holds no MEDIAS-*.CSV table (the NEWAVE
    run, or nwlistop on it, did not finish), and 2 if the case numbers its plants
    by position, the Novomodelo output was written from an earlier conversion of
    the case, or the output cannot be read.
    """
    _configure_logging(verbose, log_file)
    _run_newave_comparison(
        CompareArgs(
            source_dir=newave_dir,
            novomodelo_output_dir=novomodelo_output_dir,
            tolerance=tolerance,
            format=fmt,
            out_dir=out_dir,
            json_output=json_output,
            verbose=verbose,
            log_file=log_file,
            no_color=no_color,
            quiet=quiet,
        )
    )


@compare_app.command("novomodelo")
def _compare_novomodelo(
    baseline_output: Annotated[
        Path,
        typer.Argument(
            help="Path to the Novomodelo output directory of the baseline run."
        ),
    ],
    candidate_output: Annotated[
        Path,
        typer.Argument(
            help="Path to the Novomodelo output directory of the candidate run."
        ),
    ],
    baseline_label: Annotated[
        str | None,
        typer.Option(
            "--baseline-label",
            help=(
                "Name of the baseline run in the report and the terminal "
                "(default: Novomodelo <version> when the versions differ, else "
                "the case directory name)."
            ),
        ),
    ] = None,
    candidate_label: Annotated[
        str | None,
        typer.Option(
            "--candidate-label",
            help="Name of the candidate run, defaulting as --baseline-label.",
        ),
    ] = None,
    tolerance: _ToleranceOpt = None,
    fmt: _FormatOpt = None,
    out_dir: _VersionOutDirOpt = None,
    json_output: _JsonOpt = False,
    verbose: _VerboseOpt = 0,
    log_file: _LogFileOpt = None,
    no_color: _NoColorOpt = False,
    quiet: _QuietOpt = False,
) -> None:
    """Compare the results of two Novomodelo runs.

    The first directory is the baseline and the second the candidate; the two
    runs may come from different novomodelo versions or from the same one.

    Informational: divergences never change the exit code. Exits 1 if an output
    directory is not found or lacks its hydro or bus list, and 2 if a directory
    is not a Novomodelo output, one of its files cannot be read, it was written
    from an earlier conversion of its case, or its case numbers its entities by
    position or gives one id to two of them.
    """
    _configure_logging(verbose, log_file)
    _run_novomodelo_comparison(
        CompareArgs(
            source_dir=baseline_output,
            novomodelo_output_dir=candidate_output,
            tolerance=tolerance,
            format=fmt,
            out_dir=out_dir,
            json_output=json_output,
            verbose=verbose,
            log_file=log_file,
            no_color=no_color,
            quiet=quiet,
        ),
        labels=(baseline_label, candidate_label),
    )


@check_app.command("newave")
def _check_newave(
    src: Annotated[Path, typer.Argument(help="Path to the NEWAVE case directory.")],
    json_output: _JsonOpt = False,
    study_months: _StudyMonthsOpt = None,
    post_study_months: _PostStudyMonthsOpt = None,
    verbose: _VerboseOpt = 0,
    log_file: _LogFileOpt = None,
    no_color: _NoColorOpt = False,
    quiet: _QuietOpt = False,
) -> None:
    """Validate a NEWAVE case directory without converting or writing any files."""
    _configure_logging(verbose, log_file)
    _run_check(
        NewaveCheckArgs(
            src=src,
            json_output=json_output,
            study_months=study_months,
            post_study_months=post_study_months,
            verbose=verbose,
            log_file=log_file,
            no_color=no_color,
            quiet=quiet,
        )
    )


@check_app.command("decomp")
def _check_decomp(
    src: Annotated[Path, typer.Argument(help="Path to the DECOMP deck directory.")],
    json_output: _JsonOpt = False,
    verbose: _VerboseOpt = 0,
    log_file: _LogFileOpt = None,
    no_color: _NoColorOpt = False,
    quiet: _QuietOpt = False,
) -> None:
    """Validate a DECOMP deck revision without converting or writing any files.

    Also reports what the conversion will leave behind, so a deferred feature
    is never a silent omission.
    """
    _configure_logging(verbose, log_file)
    _run_decomp_check(
        CheckArgs(
            src=src,
            json_output=json_output,
            verbose=verbose,
            log_file=log_file,
            no_color=no_color,
            quiet=quiet,
        )
    )


@app.command("dashboard")
def _dashboard(
    case_dir: Annotated[
        Path, typer.Argument(help="Path to the Novomodelo case directory.")
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help=(
                "Output HTML file path (default: <case_dir>/dashboard.html); "
                "the inflow indicators file takes its name and folder."
            ),
        ),
    ] = None,
    open_browser: Annotated[
        bool,
        typer.Option(
            "--open",
            help=(
                "Open the generated dashboard in the default web browser "
                "after writing it."
            ),
        ),
    ] = False,
    json_output: _JsonOpt = False,
    verbose: _VerboseOpt = 0,
    log_file: _LogFileOpt = None,
    no_color: _NoColorOpt = False,
    quiet: _QuietOpt = False,
) -> None:
    """Generate an interactive HTML dashboard from Novomodelo simulation results.

    Also writes the inflow statistics as <stem>_inflow_indicators.parquet beside
    the HTML file.
    """
    _configure_logging(verbose, log_file)
    _run_dashboard(
        DashboardArgs(
            case_dir=case_dir,
            output=output,
            open_browser=open_browser,
            json_output=json_output,
            verbose=verbose,
            log_file=log_file,
            no_color=no_color,
            quiet=quiet,
        )
    )


def _use_utf8_streams() -> None:
    """Write stdout and stderr as UTF-8 whatever their encoding: a Windows pipe
    or redirect otherwise takes the ANSI code page, which cannot encode the
    status glyphs."""
    for stream in (sys.stdout, sys.stderr):
        if (
            isinstance(stream, io.TextIOWrapper)
            and codecs.lookup(stream.encoding).name != "utf-8"
        ):
            stream.reconfigure(encoding="utf-8")


def main() -> None:
    """Console entry point: run the Typer app, restoring the logger afterwards.

    The thin wrapper restores the ``novomodelo_bridge`` logger ``propagate`` flag that
    ``_configure_logging`` flips, and removes + closes any ``--log-file``
    ``FileHandler`` it attached, so a real CLI run never leaks logging state.
    """
    _use_utf8_streams()
    pkg_logger = logging.getLogger("novomodelo_bridge")
    prior_propagate = pkg_logger.propagate
    try:
        app()
    finally:
        pkg_logger.propagate = prior_propagate
        restore_log_file_handler(pkg_logger)


if __name__ == "__main__":
    main()
