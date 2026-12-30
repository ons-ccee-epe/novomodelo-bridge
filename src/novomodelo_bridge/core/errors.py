"""Typed conversion/compare failures and their mapping to :class:`Diagnostic`.

A hard failure — a required source-model input file missing, a field that could
not be parsed, an existing Novomodelo output that was unreadable — is raised as a
:class:`BridgeError` subclass carrying the location detail (path, field, row)
that a flat ``str(exc)`` would lose. :func:`diagnostic_from_exception` then maps a
caught ``(exception, context)`` pair into a single ``ERROR``-severity
:class:`Diagnostic` (cause → location → remediation), so the same rich rendering
path used for warnings also carries terminal failures.

This module is pure data + mapping: it performs no I/O and no CLI wiring. The
exception types stay catchable by the existing discovery handlers —
:class:`SourceFileError` deliberately also subclasses :class:`FileNotFoundError`
so an ``except FileNotFoundError`` site keeps catching it unchanged.
"""

from __future__ import annotations

from novomodelo_bridge.core.diagnostics import Diagnostic, Severity


class BridgeError(Exception):
    """Base class for typed conversion/compare failures raised by the bridge."""


class SourceFileError(BridgeError, FileNotFoundError):
    """A required source-model input file was missing, or its discovery failed.

    Raised when a required input of the source model is absent, or when the
    indirect file-discovery chain (``caso.dat`` → ``arquivos.dat`` → data files)
    could not be resolved. Also subclasses :class:`FileNotFoundError` so existing
    ``except FileNotFoundError`` discovery handlers keep catching it.
    """

    def __init__(
        self,
        message: str,
        *,
        path: str | None = None,
        field: str | None = None,
    ) -> None:
        super().__init__(message)
        self.path = path
        self.field = field


class CorteshMissingError(SourceFileError):
    """A DECOMP deck with GNL plants that holds no ``cortesh.dat``, the header
    of the NEWAVE cuts its ``FC NEWV21`` record names."""


class FieldParseError(BridgeError):
    """A field in a source-model file could not be parsed."""

    def __init__(
        self,
        message: str,
        *,
        path: str | None = None,
        field: str | None = None,
        row: int | None = None,
    ) -> None:
        super().__init__(message)
        self.path = path
        self.field = field
        self.row = row


class UnsupportedSourceError(BridgeError, ValueError):
    """A valid source-model input the conversion does not convert.

    Unlike :class:`FieldParseError`, the value is well formed: the source model
    accepts it, but either the case cannot represent it or the conversion does
    not convert it yet. Also subclasses :class:`ValueError` so existing
    ``except ValueError`` handlers keep catching it.
    """

    def __init__(
        self,
        message: str,
        *,
        path: str | None = None,
        field: str | None = None,
    ) -> None:
        super().__init__(message)
        self.path = path
        self.field = field


class NovomodeloOutputError(BridgeError):
    """An existing Novomodelo output file was unreadable or malformed."""

    def __init__(self, message: str, *, path: str | None = None) -> None:
        super().__init__(message)
        self.path = path


class NovomodeloPartitionMissingError(BridgeError):
    """A required Novomodelo output simulation partition does not exist.

    Raised by readers that must fail loudly instead of silently returning an
    empty frame when their source partition is absent. The message names the
    missing directory, so the caller learns the *output* lacks it rather than
    concluding there is nothing to report.
    """

    def __init__(self, message: str, *, path: str | None = None) -> None:
        super().__init__(message)
        self.path = path


class SourceRunIncompleteError(BridgeError):
    """A source-model run left none of the result tables a comparison reads."""

    def __init__(self, message: str, *, path: str | None = None) -> None:
        super().__init__(message)
        self.path = path


class OutputWriteError(BridgeError):
    """A command could not write the file it produces."""

    def __init__(self, message: str, *, path: str | None = None) -> None:
        super().__init__(message)
        self.path = path


class EmissionCheckError(BridgeError, ValueError):
    """A self-check on the converted case found an ``ERROR``-severity defect.

    Each failed check is emitted as its own diagnostic before this is raised;
    the message names their codes only.
    """


class CaseIdentityError(BridgeError, ValueError):
    """A case and a source deck that hold different plants, buses or names."""


class RepeatedEntityNameError(CaseIdentityError):
    """A deck or a case that gives one name to two entities of one family, so
    a command that pairs the two by name cannot pair them."""


class StaleRunOutputError(CaseIdentityError):
    """A run output written from an earlier conversion of its case."""


class CaseNumberedByPositionError(CaseIdentityError):
    """A case converted before ids took the deck's codes."""


class StudyMonthsError(BridgeError, ValueError):
    """The study months asked for exceed the deck's study months.

    Only a count above the deck raises it; the floor of 12 belongs to the
    option parser.
    """


class OutputExistsError(BridgeError, FileExistsError):
    """The output directory already holds files and ``force`` was not set.

    Raised before anything is written, so the earlier run is left as it was.
    """


# Per-type mapping: exception type → (code, remediation). Looked up by walking
# ``type(exc).__mro__`` so a subclass still resolves to its base's entry. An
# exception not present here falls back to ``_FALLBACK`` ("unexpected-error").
_TYPE_MAP: dict[type[BaseException], tuple[str, str | None]] = {
    SourceFileError: (
        "source-file-missing",
        "Check the named file or directory exists.",
    ),
    CorteshMissingError: (
        "source-file-missing",
        "Copy the cortesh.dat of the NEWAVE run whose cuts the deck uses to where "
        "the FC NEWV21 record of the dadger points, relative to the deck folder, "
        "then run this command again. The file comes with the NEWAVE cuts, and "
        "ONS's DECOMP zip does not include it.",
    ),
    FieldParseError: (
        "source-field-parse",
        "Check the named field in the source file for a malformed value.",
    ),
    UnsupportedSourceError: (
        "source-unsupported",
        "Change the named field as the message says: the source model accepts "
        "this value, but the conversion does not convert it.",
    ),
    SourceRunIncompleteError: (
        "source-run-incomplete",
        "Fix what stopped the run, run the source model on the deck again, and "
        "compare once it finishes.",
    ),
    NovomodeloOutputError: (
        "novomodelo-output-unreadable",
        "Re-run novomodelo with --output to regenerate the output directory.",
    ),
    NovomodeloPartitionMissingError: (
        "novomodelo-partition-missing",
        "Re-run novomodelo to produce this partition.",
    ),
    OutputWriteError: (
        "output-write-failed",
        "Check that the named file's directory can be written, or write to "
        "another path.",
    ),
    OutputExistsError: (
        "output-exists",
        "Pass --force to overwrite, or choose another output directory.",
    ),
    # No remediation: each failed check carries its own.
    EmissionCheckError: ("case-self-check-failed", None),
    CaseIdentityError: (
        "case-deck-mismatch",
        "Run the command against the deck the case was converted from.",
    ),
    RepeatedEntityNameError: (
        "case-deck-mismatch",
        "Give each plant and subsystem of the deck a name of its own, convert "
        "the deck again, run novomodelo on the new case, then run this command "
        "again.",
    ),
    StaleRunOutputError: (
        "case-deck-mismatch",
        "Run novomodelo on the case again, then run this command again.",
    ),
    CaseNumberedByPositionError: (
        "case-numbered-by-position",
        "Convert the deck again with this version of the bridge, run novomodelo on "
        "the new case, then run this command again.",
    ),
    StudyMonthsError: (
        "study-months-out-of-range",
        "Pass --study-months between 12 and the deck's study months, or leave it "
        "out to convert the whole study.",
    ),
    # Base-class fallback (last, for readability — a concrete subclass above
    # always wins the MRO walk regardless of dict order). No remediation: an
    # unmapped BridgeError has no knowable specific fix.
    BridgeError: ("conversion-error", None),
}

_FALLBACK: tuple[str, str | None] = ("unexpected-error", None)

# Location attributes mapped to their note label, in note-rendering order.
_LOCATION_LABELS: tuple[tuple[str, str], ...] = (
    ("path", "file"),
    ("field", "field"),
    ("row", "row"),
)


def _resolve(exc: Exception) -> tuple[str, str | None]:
    """Return ``(code, remediation)`` for *exc*, walking its MRO."""
    for ancestor in type(exc).__mro__:
        entry = _TYPE_MAP.get(ancestor)
        if entry is not None:
            return entry
    return _FALLBACK


def _location_notes(exc: Exception) -> list[str]:
    """Render the present location attributes of *exc* as ``"<label>: <value>"``."""
    notes: list[str] = []
    for attr, label in _LOCATION_LABELS:
        value = getattr(exc, attr, None)
        if value is not None:
            notes.append(f"{label}: {value}")
    return notes


def diagnostic_from_exception(exc: Exception, *, context: str) -> Diagnostic:
    """Map a caught exception to an ``ERROR``-severity :class:`Diagnostic`.

    The ``code`` and ``remediation`` are chosen per exception type (a subclass
    resolves to its base's entry); an unrecognised exception falls back to
    ``"unexpected-error"`` with no remediation. *context* names the operation
    that failed (``"Conversion"``, ``"Dashboard"``, …) and drives both the
    ``category`` and the ``title``, so the same exception reads correctly under
    every command. ``summary`` is ``str(exc)``, and ``notes`` lists any present
    location attributes (``path``, ``field``, ``row``) as ``"<label>: <value>"``.
    """
    code, remediation = _resolve(exc)
    return Diagnostic(
        code=code,
        severity=Severity.ERROR,
        category=f"{context} failure",
        title=f"{context} failed",
        summary=str(exc),
        notes=_location_notes(exc),
        remediation=remediation,
    )
