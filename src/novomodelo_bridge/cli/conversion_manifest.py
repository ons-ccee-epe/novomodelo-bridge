"""Provenance manifest for a conversion run.

Defines :class:`ConversionManifest`, a provenance record emitted alongside a
converted Novomodelo case directory so that a downstream agent can know exactly which
bridge version, git state, source-model case directory, and input files produced
a given conversion, plus the entity counts and the diagnostics raised during the
run. It mirrors :mod:`novomodelo_bridge.comparators.manifest`; both subclass
:class:`novomodelo_bridge.core.provenance.ProvenanceManifest` for their shared
``to_json``/``from_json`` behaviour.

The shared :func:`novomodelo_bridge.core.git.git_sha` runs the git subprocess only
inside :meth:`ConversionManifest.create`, never at import time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import novomodelo_bridge
from novomodelo_bridge.core.git import git_sha
from novomodelo_bridge.core.provenance import ProvenanceManifest
from novomodelo_bridge.novomodelo.case_io import CONVERSION_MANIFEST_FILE
from novomodelo_bridge.novomodelo.compat import MIN_NOVOMODELO_VERSION
from novomodelo_bridge.ui.console import print_status

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from rich.console import Console

    from novomodelo_bridge.core.conversion import ConversionReport
    from novomodelo_bridge.core.diagnostics import Diagnostic
    from novomodelo_bridge.decomp.files import DecompFiles
    from novomodelo_bridge.newave.files import NewaveFiles


#: Basename of the manifest every successful conversion writes into the case.
MANIFEST_FILE = CONVERSION_MANIFEST_FILE


@dataclass
class ConversionManifest(ProvenanceManifest):
    """Provenance record for a conversion run.

    Carries the originating command, the source-model and output paths, the
    bridge version and git SHA, a UTC timestamp, the converted entity counts,
    the hashed input files, a per-severity diagnostic summary, and the full
    diagnostic list.
    """

    command: str
    source_dir: str
    output_dir: str
    bridge_version: str
    git_sha: str | None
    timestamp: str
    entity_counts: dict[str, int] = field(default_factory=dict)
    input_files: list[dict[str, object]] = field(default_factory=list)
    diagnostics_summary: dict[str, int] = field(default_factory=dict)
    diagnostics: list[dict[str, object]] = field(default_factory=list)
    # Minimum novomodelo version the converted output requires; ``convert`` sets it
    # on every case.
    min_novomodelo_version: str | None = None
    # The ``--study-months`` value as given; ``None`` without it and on DECOMP.
    study_months: int | None = None
    # The ``--post-study-months`` value as given; ``None`` without it and on DECOMP.
    post_study_months: int | None = None

    _NOT_FOUND_LABEL: ClassVar[str] = "Conversion manifest"

    @classmethod
    def create(
        cls,
        command: str,
        source_dir: Path,
        output_dir: Path,
        *,
        entity_counts: dict[str, int],
        input_files: list[dict[str, object]],
        diagnostics_summary: dict[str, int],
        diagnostics: list[dict[str, object]],
        min_novomodelo_version: str | None = None,
        study_months: int | None = None,
        post_study_months: int | None = None,
    ) -> ConversionManifest:
        """Build a manifest, capturing bridge version, git SHA, and UTC time.

        ``bridge_version`` is taken from :data:`novomodelo_bridge.__version__`,
        ``timestamp`` from :func:`datetime.now` in UTC (ISO 8601) — the only
        non-deterministic field — and ``git_sha`` from
        :func:`novomodelo_bridge.core.git.git_sha`. The
        ``source_dir`` / ``output_dir`` paths are stringified via ``str(...)``.
        ``min_novomodelo_version`` records the minimum novomodelo version the output
        requires (``None`` only when omitted, e.g. by an older caller), and
        ``study_months`` and ``post_study_months`` the ``--study-months`` and
        ``--post-study-months`` values as given. The remaining data fields are
        caller-supplied.
        """
        return cls(
            command=command,
            source_dir=str(source_dir),
            output_dir=str(output_dir),
            bridge_version=novomodelo_bridge.__version__,
            git_sha=git_sha(),
            timestamp=datetime.now(tz=UTC).isoformat(),
            entity_counts=entity_counts,
            input_files=input_files,
            diagnostics_summary=diagnostics_summary,
            diagnostics=diagnostics,
            min_novomodelo_version=min_novomodelo_version,
            study_months=study_months,
            post_study_months=post_study_months,
        )


@dataclass(frozen=True)
class RecordedHorizon:
    """The command and horizon keys of a conversion manifest, as stored and unchecked."""

    command: object = None
    study_months: object = None
    post_study_months: object = None
    unreadable: OSError | ValueError | None = None

    def months(self) -> tuple[int | None, int | None] | None:
        """Return ``(study_months, post_study_months)`` when each is ``None`` or an int.

        ``None`` otherwise; ``True``, ``24.0`` and ``"24"`` are not ints. An
        unreadable record holds no values, so test ``unreadable`` first.
        """
        study, post = self.study_months, self.post_study_months
        if (study is None or type(study) is int) and (
            post is None or type(post) is int
        ):
            return study, post
        return None


_JSON_TYPE_NAMES: dict[type, str] = {
    list: "array",
    str: "string",
    type(None): "null",
    bool: "boolean",
    int: "number",
    float: "number",
}


def read_recorded_horizon(directory: Path) -> RecordedHorizon | None:
    """Read the horizon a conversion recorded in ``directory / MANIFEST_FILE``.

    Returns ``None`` when the file is absent; a :class:`RecordedHorizon`
    with ``unreadable`` set when the path cannot be opened or parsed or holds
    something other than a JSON object; otherwise one holding ``command``,
    ``study_months`` and ``post_study_months`` as stored, a missing key
    reading as ``None``.
    """
    path = directory / MANIFEST_FILE
    try:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return RecordedHorizon(unreadable=exc)
    except RecursionError:
        return RecordedHorizon(
            unreadable=ValueError(f"{MANIFEST_FILE} is nested too deeply to parse")
        )
    if not isinstance(data, dict):
        found = _JSON_TYPE_NAMES[type(data)]
        return RecordedHorizon(
            unreadable=ValueError(
                f"{MANIFEST_FILE} holds a JSON {found}, not an object"
            )
        )
    return RecordedHorizon(
        data.get("command"), data.get("study_months"), data.get("post_study_months")
    )


def _write_conversion_manifest(
    report: ConversionReport,
    src: Path,
    dst: Path,
    *,
    command: str,
    discover: Callable[[Path], NewaveFiles | DecompFiles],
    console: Console,
    diagnostics: Sequence[Diagnostic] | None = None,
    study_months: int | None = None,
    post_study_months: int | None = None,
) -> None:
    """Write the conversion provenance manifest into ``dst`` as JSON.

    Rediscovers the source-model input files via *discover* (each command
    passes its own files-dataclass constructor) to hash, builds a
    :class:`ConversionManifest` labelled with *command* from the bridge
    version/git SHA, the entity counts in *report*, and the run's
    *diagnostics* (``report.diagnostics`` when omitted), then writes it to
    ``dst / "conversion_manifest.json"``.

    Both a discovery failure and a write failure are reported as warnings and
    swallowed — the conversion itself already succeeded, so neither changes the
    exit code.
    """
    from novomodelo_bridge.core.provenance import (
        hash_input_files,
        summarize_diagnostics,
    )

    try:
        files = discover(src)
    except OSError as exc:
        print_status(
            f"Warning: failed to discover source files for conversion manifest: {exc}",
            console=console,
            style="#F5A623",
        )
        return

    entity_counts = {
        "hydros": report.hydro_count,
        "thermals": report.thermal_count,
        "buses": report.bus_count,
        "lines": report.line_count,
        "stages": report.stage_count,
    }
    run_diagnostics = report.diagnostics if diagnostics is None else diagnostics
    # The output is only loadable by novomodelo >= MIN_NOVOMODELO_VERSION.
    manifest = ConversionManifest.create(
        command,
        src,
        dst,
        entity_counts=entity_counts,
        input_files=hash_input_files(files),
        diagnostics_summary=summarize_diagnostics(run_diagnostics),
        diagnostics=[d.to_dict() for d in run_diagnostics],
        min_novomodelo_version=MIN_NOVOMODELO_VERSION,
        study_months=study_months,
        post_study_months=post_study_months,
    )

    path = dst / MANIFEST_FILE
    try:
        manifest.to_json(path)
    except OSError as exc:
        print_status(
            f"Warning: failed to write conversion manifest: {exc}",
            console=console,
            style="#F5A623",
        )
    else:
        print_status(f"Conversion manifest written to {path}", console=console)
