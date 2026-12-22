"""The unified ``--json`` verdict envelope shared by every command.

Each command's machine-readable ``--json`` output is one self-describing
document with EXACTLY five top-level keys, in this fixed insertion order::

    {
        "schema_version": <int>,   # always first; discriminator version
        "command": <str>,          # which command produced this document
        "status": <str>,           # command-specific outcome ("ok", "error", …)
        "summary": <object>,       # ALL command-specific payload lives here
        "diagnostics": [<object>]  # zero or more Diagnostic.to_dict() entries
    }

``schema_version`` is ALWAYS the first key so a consumer can read it before
deciding how to interpret the rest.

The nesting rule (the single design rule every command obeys): the ONLY
top-level keys that ever appear are the five envelope keys above. Every
command-specific payload — convert's counts, check's checklist, compare's
headline, dashboard's artifact — lives UNDER ``summary``. A new command adds
its payload by supplying a ``summary`` dict, never a new top-level key.

The envelope itself is deterministic: it carries no timestamp, no git SHA, no
absolute path. Determinism of the ``summary`` contents is the caller's
responsibility; provenance (if ever needed) lives in
:mod:`novomodelo_bridge.cli.conversion_manifest`, never here.

Version bump policy for :data:`SCHEMA_VERSION`: increment it when a key is
renamed or removed, or when an existing key's meaning changes — a breaking
change for consumers. Adding a NEW optional key under ``summary`` is
backward-compatible and does NOT bump the version.

This is a pure leaf: besides :class:`~novomodelo_bridge.core.diagnostics.Severity` (the
runtime dependency of ``_convert_status``), it imports stdlib only — the
cross-module ``Diagnostic`` / ``ConversionReport`` / ``CompareVerdict`` types
are referenced under ``TYPE_CHECKING``. It reads its inputs, allocates fresh
dicts/lists, mutates nothing, and does no I/O. The CLI layer serializes
the returned dict to stdout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, SupportsInt

from novomodelo_bridge.core.diagnostics import Severity

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from novomodelo_bridge.comparators.dataset import ComparisonDataset
    from novomodelo_bridge.comparators.verdict import CompareVerdict
    from novomodelo_bridge.core.conversion import ConversionReport
    from novomodelo_bridge.core.diagnostics import Diagnostic

SCHEMA_VERSION: int = 2

_Code = SupportsInt | str


def build_verdict(
    command: str,
    status: str,
    summary: Mapping[str, object],
    diagnostics: Sequence[Diagnostic] = (),
) -> dict[str, object]:
    """Build the unified verdict envelope for one command invocation.

    Returns a JSON-serializable dict with the five fixed top-level keys in fixed
    insertion order, so ``json.dump(..., sort_keys=False)`` is byte-stable:
    ``schema_version`` (always first), ``command``, ``status``, ``summary``,
    ``diagnostics``.

    Args:
        command: The command discriminator (e.g. ``"convert newave"``). Passed
            through verbatim — NOT validated against an allow-list.
        status: The command-specific outcome (e.g. ``"ok"`` / ``"error"`` /
            ``"dry-run"``). Passed through verbatim — NOT validated.
        summary: The command-specific payload. Copied via ``dict(summary)`` so the
            caller's key insertion order is preserved and the caller's mapping is
            never aliased or mutated by the returned document.
        diagnostics: The findings to serialize, each via :meth:`Diagnostic.to_dict`.
            Defaults to the empty tuple (no mutable default); empty → ``[]``.

    Returns:
        A new dict with exactly ``{schema_version, command, status, summary,
        diagnostics}``. Adds NO timestamp, provenance, or absolute path.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "command": command,
        "status": status,
        "summary": dict(summary),
        "diagnostics": [d.to_dict() for d in diagnostics],
    }


def convert_summary(
    hydros: int,
    thermals: int,
    buses: int,
    lines: int,
    stages: int,
) -> dict[str, object]:
    """The ``convert`` command's ``summary`` block — entity counts in fixed order.

    Returns ``{"hydros", "thermals", "buses", "lines", "stages"}`` in that
    insertion order. The ``--dry-run`` / ``validation`` sub-keys are appended
    inline by the convert retrofit; they are not constructed here.
    """
    return {
        "hydros": hydros,
        "thermals": thermals,
        "buses": buses,
        "lines": lines,
        "stages": stages,
    }


def check_summary(checks: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """The ``check`` command's ``summary`` block — the checklist under ``checks``.

    Each row is copied via ``dict(c)`` so the returned document never aliases the
    caller's check mappings. Returns ``{"checks": [...]}``.
    """
    return {"checks": [dict(c) for c in checks]}


def compare_summary(verdict: CompareVerdict) -> dict[str, object]:
    """The ``compare`` command's ``summary`` block — the headline verdict.

    Returns ``{"tolerance", "total", "close", "moderate", "far",
    "far_variables"}`` in that order: the operation variables counted by
    agreement band, and each far one as ``{"entity_type", "variable",
    "gap", "gap_excl_ties"}``, largest gap first. ``gap`` is a ratio (not a
    percentage), null when undefined; ``gap_excl_ties`` is the gap over the
    points that are not ties, null when the tie mask does not cover the
    variable.
    """
    return {
        "tolerance": verdict.tolerance,
        "total": verdict.total,
        "close": verdict.close,
        "moderate": verdict.moderate,
        "far": verdict.far,
        "far_variables": [
            {
                "entity_type": v.entity_type,
                "variable": v.variable,
                "gap": v.gap,
                "gap_excl_ties": v.gap_excl_ties,
            }
            for v in verdict.far_variables
        ],
    }


def _study_horizon_summary(dataset: ComparisonDataset) -> dict[str, object] | None:
    """The dataset's study-horizon record as a fresh dict, never the metadata's own
    object; ``None`` when the dataset holds none."""
    from novomodelo_bridge.core.compared_horizon import compared_horizon_of

    record = compared_horizon_of(dataset.metadata)
    return None if record is None else record.to_dict()


def newave_dataset_summary(dataset: ComparisonDataset) -> dict[str, object]:
    """The ``compare newave`` command's dataset-sourced ``summary`` block.

    Returns the headline fields from :func:`compare_summary`, sourced via
    :func:`~novomodelo_bridge.comparators.verdict.build_compare_verdict`, then
    ``study_horizon`` last: the dataset's
    :class:`~novomodelo_bridge.core.compared_horizon.ComparedHorizon` record as
    its ``to_dict()``, or null when the dataset holds none.
    """
    from novomodelo_bridge.comparators.verdict import build_compare_verdict

    summary = compare_summary(build_compare_verdict(dataset))
    summary["study_horizon"] = _study_horizon_summary(dataset)
    return summary


def _coerce_unmapped_code(
    code: _Code | list[_Code] | tuple[_Code, ...],
) -> int | list[int]:
    """JSON-friendly coercion for one ``unmapped`` entry.

    Most levels list scalar entity codes (coerced to ``int``); the network
    (``line``) level lists ``[submarket_de, submarket_para]`` corridor **pairs**
    — lists, not scalar codes — so those are coerced element-wise and kept as
    lists of ``int`` rather than forced through ``int(...)``.
    """
    if isinstance(code, list | tuple):
        return [int(c) for c in code]
    return int(code)


def decomp_dataset_summary(dataset: ComparisonDataset) -> dict[str, object]:
    """The ``compare decomp`` command's dataset-sourced ``summary`` block.

    Returns the shared headline fields from :func:`compare_summary` —
    sourced via
    :func:`~novomodelo_bridge.comparators.verdict.build_compare_verdict`, so the
    headline is computed once from ``dataset.summary`` and matches
    ``compare newave``'s — PLUS the three DECOMP-specific keys read straight
    from *dataset*, in this fixed order: ``stages`` (the count of distinct
    ``dataset.tidy["stage"]`` values), ``variables``
    (``dataset.summary.to_dicts()`` verbatim), and ``unmapped``
    (``dataset.metadata["unmapped"]``, with every entity id coerced to
    ``int``) -- then ``study_horizon`` as in :func:`newave_dataset_summary`,
    null since a DECOMP dataset holds no record.
    """
    from novomodelo_bridge.comparators.verdict import build_compare_verdict

    summary = compare_summary(build_compare_verdict(dataset))
    summary["stages"] = int(dataset.tidy["stage"].n_unique())
    summary["variables"] = dataset.summary.to_dicts()
    unmapped = dataset.metadata["unmapped"]
    if not isinstance(unmapped, dict):
        raise TypeError(
            f"dataset metadata 'unmapped' must be a dict, got {type(unmapped).__name__}"
        )
    summary["unmapped"] = {
        level: [_coerce_unmapped_code(code) for code in codes]
        for level, codes in unmapped.items()
    }
    summary["study_horizon"] = _study_horizon_summary(dataset)
    return summary


def version_dataset_summary(dataset: ComparisonDataset) -> dict[str, object]:
    """The ``compare novomodelo`` command's dataset-sourced ``summary`` block.

    Returns the headline from :func:`compare_summary`, sourced via
    :func:`~novomodelo_bridge.comparators.verdict.build_compare_verdict`, with keys
    of the dataset's facts record
    (:func:`~novomodelo_bridge.comparators.version.facts.facts_of`) appended after
    it unchanged. A gap is in percent and ``gap_delta_pp`` in percentage points;
    each is null when undefined.

    The ``final_bounds`` rows count in the headline beside the operation
    variables, so ``no-comparable-rows`` means neither kind of row was compared.

    Raises:
        TypeError: *dataset* holds no facts record.
    """
    from novomodelo_bridge.comparators.verdict import build_compare_verdict
    from novomodelo_bridge.comparators.version.facts import facts_of

    summary = compare_summary(build_compare_verdict(dataset))
    facts = facts_of(dataset)
    summary["baseline_version"] = facts.baseline_version
    summary["candidate_version"] = facts.candidate_version
    summary["only_in_baseline"] = facts.only_in_baseline
    summary["only_in_candidate"] = facts.only_in_candidate
    summary["upper_bound_comparable"] = facts.upper_bound_comparable
    summary["baseline_gap_percent"] = facts.baseline_gap_percent
    summary["candidate_gap_percent"] = facts.candidate_gap_percent
    summary["gap_delta_pp"] = facts.gap_delta_pp
    return summary


def dashboard_summary(
    output: str, size_kb: float, inflow_indicators: str
) -> dict[str, object]:
    """The ``dashboard`` command's ``summary`` block — the written artifacts.

    ``output`` and ``inflow_indicators`` are the HTML and indicators-file paths
    as strings (the caller passes ``str(path)``); ``size_kb`` is the HTML size
    in kibibytes as a float. Returns ``{"output", "size_kb",
    "inflow_indicators"}``; every successful run writes both files, so all
    three keys are always present.
    """
    return {
        "output": output,
        "size_kb": size_kb,
        "inflow_indicators": inflow_indicators,
    }


def _convert_verdict_summary(report: ConversionReport | None) -> dict[str, object]:
    """The convert ``summary`` block — entity counts, zeroed when *report* is None.

    A thin wrapper over :func:`convert_summary` that supplies the five counts
    from a :class:`ConversionReport` (or all zeros on the failure path, where
    ``report`` is ``None``). Keeping the count plumbing here lets the
    real-run, failure, and dry-run call sites share one source of truth while
    the key order itself stays owned by :func:`convert_summary`.
    """
    if report is None:
        return convert_summary(0, 0, 0, 0, 0)
    return convert_summary(
        report.hydro_count,
        report.thermal_count,
        report.bus_count,
        report.line_count,
        report.stage_count,
    )


def _convert_status(diagnostics: Sequence[Diagnostic], *, success: str) -> str:
    """Derive the convert verdict ``status`` from diagnostic severity ONLY.

    Returns ``"error"`` when any diagnostic has ``ERROR`` severity, otherwise the
    caller's *success* token (``"ok"`` for a real run, ``"dry-run"`` for a dry
    run). Validation outcome never enters here — it lands in ``summary.validation``
    and the exit code, keeping ``status`` a pure diagnostics signal.
    """
    if any(d.severity is Severity.ERROR for d in diagnostics):
        return "error"
    return success
