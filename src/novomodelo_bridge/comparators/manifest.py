"""Provenance manifest for comparison artifacts.

Defines :class:`ComparisonManifest`, a provenance record emitted alongside
comparison artifacts so that a divergence-investigation agent can know exactly
which cases, tolerance, tool versions, and git state produced a given set of
artifacts, plus which artifacts were emitted and the headline divergences. It
mirrors :mod:`novomodelo_bridge.cli.conversion_manifest`; both subclass
:class:`novomodelo_bridge.core.provenance.ProvenanceManifest` for their shared
``to_json``/``from_json`` behaviour.

:func:`novomodelo_bridge.comparators.export.write_artifacts` is the sole caller;
this module never runs the git subprocess at import time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import novomodelo_bridge
from novomodelo_bridge.core.git import git_sha
from novomodelo_bridge.core.provenance import ProvenanceManifest


@dataclass
class ComparisonManifest(ProvenanceManifest):
    """Provenance record for a comparison run.

    Carries the command, case paths, tolerance, tool/git versions, a UTC
    timestamp, the emitted artifact filenames, the headline divergences, the
    hashed source-deck input files, a per-severity diagnostic summary, the
    full diagnostic list, and the study-horizon record of a ``compare newave``
    (:meth:`~novomodelo_bridge.core.compared_horizon.ComparedHorizon.to_dict`),
    ``None`` without one.
    """

    command: str
    source_dir: str
    novomodelo_output_dir: str
    tolerance: float
    bridge_version: str
    git_sha: str | None
    timestamp: str
    novomodelo_version: str | None = None
    newave_version: str | None = None
    artifacts: list[str] = field(default_factory=list)
    top_divergences: list[dict[str, object]] = field(default_factory=list)
    input_files: list[dict[str, object]] = field(default_factory=list)
    diagnostics_summary: dict[str, int] = field(default_factory=dict)
    diagnostics: list[dict[str, object]] = field(default_factory=list)
    study_horizon: dict[str, object] | None = None

    _NOT_FOUND_LABEL: ClassVar[str] = "Comparison manifest"

    @classmethod
    def create(
        cls,
        command: str,
        source_dir: Path,
        novomodelo_output_dir: Path,
        tolerance: float,
        *,
        novomodelo_version: str | None = None,
        newave_version: str | None = None,
        input_files: list[dict[str, object]] | None = None,
        diagnostics_summary: dict[str, int] | None = None,
        diagnostics: list[dict[str, object]] | None = None,
        study_horizon: dict[str, object] | None = None,
    ) -> ComparisonManifest:
        """Build a manifest, capturing bridge version, git SHA, and UTC time.

        ``bridge_version`` is taken from :data:`novomodelo_bridge.__version__`,
        ``timestamp`` from :func:`datetime.now` in UTC (ISO 8601), and
        ``git_sha`` from :func:`novomodelo_bridge.core.git.git_sha`. ``novomodelo_version`` /
        ``newave_version`` remain caller-supplied (default ``None``); deriving
        them is out of scope for this module. ``input_files`` /
        ``diagnostics_summary`` / ``diagnostics`` default to ``None``, which
        this method normalizes to an empty list/dict, mirroring
        :meth:`novomodelo_bridge.cli.conversion_manifest.ConversionManifest.create`.
        """
        return cls(
            command=command,
            source_dir=str(source_dir),
            novomodelo_output_dir=str(novomodelo_output_dir),
            tolerance=tolerance,
            bridge_version=novomodelo_bridge.__version__,
            git_sha=git_sha(),
            timestamp=datetime.now(tz=UTC).isoformat(),
            novomodelo_version=novomodelo_version,
            newave_version=newave_version,
            input_files=input_files if input_files is not None else [],
            diagnostics_summary=(
                diagnostics_summary if diagnostics_summary is not None else {}
            ),
            diagnostics=diagnostics if diagnostics is not None else [],
            study_horizon=study_horizon,
        )
