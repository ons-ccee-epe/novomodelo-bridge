"""Export commands for novomodelo-bridge: export Novomodelo artifacts to other formats."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

from novomodelo_bridge.cli.args import CommonArgs
from novomodelo_bridge.cli.failure import _emit_convert_json, _fail
from novomodelo_bridge.cli.logging_config import configure_logging as _configure_logging
from novomodelo_bridge.cli.verdict import build_verdict
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.errors import (
    NovomodeloOutputError,
    OutputExistsError,
    SourceFileError,
)
from novomodelo_bridge.dessem.exporters.fcf import EXPORT_PHASE_LABELS
from novomodelo_bridge.dessem.exporters.fcf.pipeline import ExportSettings, run_export
from novomodelo_bridge.dessem.exporters.fcf.source import read_source_deck
from novomodelo_bridge.ui.console import (
    conversion_progress,
    print_status,
    render_diagnostics,
)

export_app = typer.Typer(
    help="Export Novomodelo artifacts to external formats (DESSEM, etc.)."
)


@dataclass(frozen=True)
class ExportDessemArgs(CommonArgs):
    """Options for ``export dessem``."""

    medium_term_dir: Path
    decomp_dir: Path
    case_dir: Path
    output: Path | None
    force: bool
    include_terminal: bool


# Shared flags (re-use from app.py pattern)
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
        help="Write the full DEBUG log to PATH.",
    ),
]
_NoColorOpt = Annotated[
    bool,
    typer.Option("--no-color", help="Disable coloured output."),
]
_QuietOpt = Annotated[
    bool,
    typer.Option("--quiet", help="Suppress info messages; warnings/errors still show."),
]
_JsonOpt = Annotated[
    bool,
    typer.Option(
        "--json",
        help="Emit a single machine-readable JSON verdict to stdout.",
    ),
]


def _existing_outputs(output_dir: Path, revision: str) -> list[str]:
    """The names of the files an export of *revision* writes that already exist."""
    names = (
        f"mapcut.{revision}",
        f"cortdeco.{revision}",
        "infofcf.dat",
        "ptoper.dat",
        "export_manifest.json",
    )
    return [name for name in names if (output_dir / name).exists()]


def _require_input_directories(command: str, args: ExportDessemArgs) -> None:
    """Fail the command, exit 1, on the first of its input directories that is missing."""
    checks: list[tuple[Path, Exception]] = [
        (
            args.medium_term_dir,
            SourceFileError(
                f"medium-term case directory '{args.medium_term_dir}' does not exist"
            ),
        ),
        (
            args.decomp_dir,
            SourceFileError(
                f"DECOMP deck directory '{args.decomp_dir}' does not exist"
            ),
        ),
        (
            args.case_dir,
            NovomodeloOutputError(f"case directory '{args.case_dir}' does not exist"),
        ),
    ]
    for directory, error in checks:
        if not directory.is_dir():
            _fail(command, args, error, 1)


@export_app.command("dessem")
def _export_dessem(
    medium_term_dir: Annotated[
        Path,
        typer.Argument(
            help=(
                "Path to the medium-term Novomodelo case; only its stages.json is read."
            )
        ),
    ],
    decomp_dir: Annotated[
        Path,
        typer.Argument(
            help="Path to the DECOMP deck directory the case was converted from."
        ),
    ],
    case_dir: Annotated[
        Path, typer.Argument(help="Path to the solved Novomodelo case directory.")
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Output directory. Default: CASE_DIR/dessem_fcf/",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite existing outputs."),
    ] = False,
    include_terminal: Annotated[
        bool,
        typer.Option(
            "--include-terminal",
            help="Include terminal pool in ECO CSV output.",
        ),
    ] = False,
    audit_csv: Annotated[
        bool,
        typer.Option(
            "--audit-csv",
            help="Emit audit CSVs (eco/ and content/ directories).",
        ),
    ] = False,
    json_output: _JsonOpt = False,
    verbose: _VerboseOpt = 0,
    log_file: _LogFileOpt = None,
    no_color: _NoColorOpt = False,
    quiet: _QuietOpt = False,
) -> None:
    """Export Novomodelo FCF to DESSEM-compatible mapcut, cortdeco, infofcf.dat and ptoper.dat files.

    Reads a Novomodelo policy checkpoint from a solved case directory and writes
    DECOMP-format mapcut and cortdeco binary files that DESSEM can consume. The
    arguments follow the chain of models: the medium-term case, the DECOMP deck,
    then the solved short-term case.

    MEDIUM_TERM_DIR is the medium-term Novomodelo case, such as one converted
    from NEWAVE. Only its stages.json is read, so a directory holding that file
    alone is enough.

    DECOMP_DIR is the deck the case was converted from. Its caso.dat names the
    revision, which sets the output file extension (mapcut.rv0, cortdeco.rv0,
    etc.), its hidr.dat codes label the hydro plants in the cut files, its
    dadgnl NL records give each GNL plant's lag in months, and the order of
    its VI records numbers the plants with a water travel time.

    The cuts of the first cut-building node carry each GNL plant's coefficient
    for the delivery the plant commits in the case's first stage, in R$/MWh
    and the same on every load block. mapcut register 9 carries the load-block
    hours of the month after the study, from the stage of MEDIUM_TERM_DIR's
    stages.json that runs that whole month. The policy's other GNL
    coefficients are left out and counted in the export notes. A plant with
    no coefficient for that delivery gets 0.0 and a warning. Each stage's mapcut
    register 10 also carries the cost of the GNL generation committed before
    the study, from the case's boundary_conditions.json (or the deprecated
    initial_conditions.json), in 10³ R$. Every export warns that mapcut's
    physical records and register 10's remaining cost parcels are zeros.

    When the case holds its simulation output, the export also writes
    infofcf.dat: the GNL generation the first study stage decides for the
    delivery the cuts price (FCFFIX GTERF), the load-block hours of register 9
    (DURPAT) and each submarket's mean spot price per stage (BENFUT), with
    submarkets numbered by the deck's SB records. It writes ptoper.dat too: the
    GNL generation of the first study stage, PTOPER, which fixes the GNL plants
    over the DESSEM horizon, from the day that stage starts to the end of the
    study. The export assumes the DESSEM study starts on that day and reads no
    DESSEM deck. Register 10 then prices the GTERF generation for the month
    after the study and, in the last stage, the month after that one. A case
    without simulation output, or with an incomplete one, gets the pair and a
    warning instead, and an earlier infofcf.dat or ptoper.dat in the output
    directory is deleted. --force is needed to write into a directory that
    holds any of these files.
    """
    _configure_logging(verbose, log_file)

    args = ExportDessemArgs(
        medium_term_dir=medium_term_dir,
        decomp_dir=decomp_dir,
        case_dir=case_dir,
        output=output,
        force=force,
        include_terminal=include_terminal,
        json_output=json_output,
        verbose=verbose,
        log_file=log_file,
        no_color=no_color,
        quiet=quiet,
    )

    command = "export dessem"
    _require_input_directories(command, args)

    # Broad by design, as around `run_export` below: the deck reader surfaces
    # idecomp's own parse errors, which must still reach the user as one
    # rendered diagnostic or `--json` envelope, exit 1.
    try:
        source = read_source_deck(decomp_dir)
    except Exception as exc:
        _fail(command, args, exc, 1)
    revision = source.revision

    output_dir = output or (case_dir / "dessem_fcf")

    existing = _existing_outputs(output_dir, revision)
    if existing and not force:
        _fail(
            command,
            args,
            OutputExistsError(f"'{output_dir}' already holds {', '.join(existing)}."),
            1,
        )

    settings = ExportSettings(
        eco_subdirectory="eco",
        content_subdirectory="content",
        include_terminal_pool=include_terminal,
        emit_audit_csv=audit_csv,
    )

    # Minimum delay per phase (seconds) to keep progress readable in interactive use.
    # Only applied when progress is visible (TTY, not quiet, not verbose).
    show_progress = (
        sys.stderr.isatty() and not quiet and verbose == 0 and not json_output
    )
    min_phase_delay = 0.12 if show_progress else 0.0

    def _paced_step(step_fn):
        """Wrap step callback with minimum delay for readability."""

        def wrapper(label: str) -> None:
            step_fn(label)
            if min_phase_delay > 0:
                time.sleep(min_phase_delay)

        return wrapper

    try:
        with dx.collect() as export_diags:
            with conversion_progress(
                len(EXPORT_PHASE_LABELS),
                verbose=verbose > 0,
                quiet=quiet or json_output,
                no_color=no_color,
            ) as step:
                exit_code = run_export(
                    medium_term_dir=medium_term_dir,
                    case_dir=case_dir,
                    source=source,
                    output_dir=output_dir,
                    settings=settings,
                    on_phase=_paced_step(step),
                )
    # Broad by design, as in `convert`: an unexpected export failure must still
    # reach the user as one rendered diagnostic or `--json` envelope, exit 1.
    except Exception as exc:
        _fail(command, args, exc, 1, found_before=export_diags)
    export_diags = dx.finalize_diagnostics(export_diags)

    status = "ok" if exit_code == 0 else "error"
    if json_output:
        _emit_convert_json(
            build_verdict(
                command,
                status,
                {"output_dir": str(output_dir), "revision": revision},
                export_diags,
            )
        )
    else:
        if exit_code == 0 and not quiet:
            print_status(f"Export completed: {output_dir}", console=args.out_console())
        render_diagnostics(
            export_diags,
            heading="Export notes",
            console=args.err_console(),
            quiet=quiet,
            verbose=verbose > 0,
        )
    raise typer.Exit(exit_code)
