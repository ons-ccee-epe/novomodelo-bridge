"""Unit tests for the typed-failure model (``novomodelo_bridge.core.errors``)."""

from __future__ import annotations

import pytest

from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.core.errors import (
    BridgeError,
    CaseIdentityError,
    CaseNumberedByPositionError,
    CorteshMissingError,
    EmissionCheckError,
    FieldParseError,
    NovomodeloOutputError,
    NovomodeloPartitionMissingError,
    RepeatedEntityNameError,
    SourceFileError,
    StaleRunOutputError,
    StudyMonthsError,
    UnsupportedSourceError,
    diagnostic_from_exception,
)

#: References a pip-installed user cannot resolve: doc paths, worktrees,
#: planning codes and private symbols.
_REPO_INTERNAL_LEAKS = ("docs/", "plans/", "~/git", "feat/", "ticket-", "epic-", "_")


class TestExceptionHierarchy:
    def test_source_file_error_is_filenotfounderror(self) -> None:
        assert isinstance(SourceFileError("x"), FileNotFoundError)

    def test_unsupported_source_error_is_valueerror(self) -> None:
        assert isinstance(UnsupportedSourceError("x"), ValueError)

    def test_source_file_error_stores_location_attrs(self) -> None:
        exc = SourceFileError("caso.dat not found", path="/case", field="caso.dat")
        assert exc.path == "/case"
        assert exc.field == "caso.dat"
        assert str(exc) == "caso.dat not found"

    def test_novomodelo_partition_missing_error_is_bridge_error(self) -> None:
        exc = NovomodeloPartitionMissingError("partition not found", path="/out/sim/x")
        assert isinstance(exc, BridgeError)
        assert exc.path == "/out/sim/x"
        assert str(exc) == "partition not found"

    def test_study_months_error_is_valueerror(self) -> None:
        assert issubclass(StudyMonthsError, ValueError)
        assert issubclass(StudyMonthsError, BridgeError)


class TestDiagnosticFromException:
    def test_diagnostic_from_source_file_error_code_and_severity(self) -> None:
        exc = SourceFileError("caso.dat not found", path="/case")
        diag = diagnostic_from_exception(exc, context="Conversion")
        assert diag.code == "source-file-missing"
        assert diag.severity is Severity.ERROR
        assert diag.category == "Conversion failure"
        assert diag.title == "Conversion failed"
        assert diag.summary == "caso.dat not found"
        assert any("/case" in note for note in diag.notes)
        assert diag.remediation is not None

    def test_diagnostic_from_unknown_exception_falls_back(self) -> None:
        diag = diagnostic_from_exception(ValueError("boom"), context="Conversion")
        assert diag.code == "unexpected-error"
        assert diag.severity is Severity.ERROR
        assert diag.summary == "boom"
        assert diag.remediation is None

    def test_diagnostic_from_plain_bridge_error_uses_the_base_fallback(self) -> None:
        diag = diagnostic_from_exception(BridgeError("boom"), context="Conversion")
        assert diag.code == "conversion-error"
        assert diag.category == "Conversion failure"
        assert diag.severity is Severity.ERROR
        assert diag.remediation is None
        assert diag.summary == "boom"

    def test_diagnostic_notes_list_location_attrs(self) -> None:
        exc = FieldParseError(
            "bad value",
            path="/case/dger.dat",
            field="dger.dat line 96",
            row=12,
        )
        diag = diagnostic_from_exception(exc, context="Conversion")
        assert "file: /case/dger.dat" in diag.notes
        assert "field: dger.dat line 96" in diag.notes
        assert "row: 12" in diag.notes

    def test_diagnostic_notes_omit_absent_location_attrs(self) -> None:
        exc = FieldParseError("bad value", field="dger.dat line 96")
        diag = diagnostic_from_exception(exc, context="Conversion")
        assert diag.notes == ["field: dger.dat line 96"]
        assert not any(note.startswith("file:") for note in diag.notes)
        assert not any(note.startswith("row:") for note in diag.notes)

    def test_unsupported_source_error_names_the_field_to_change(self) -> None:
        exc = UnsupportedSourceError(
            "plants differ", path="confhd.dat", field="INIC.HIST/FIM HIST"
        )
        diag = diagnostic_from_exception(exc, context="Conversion")
        assert isinstance(exc, BridgeError)
        assert diag.code == "source-unsupported"
        assert diag.notes == ["file: confhd.dat", "field: INIC.HIST/FIM HIST"]
        assert diag.remediation is not None
        assert "malformed" not in diag.remediation

    def test_novomodelo_output_error_category(self) -> None:
        exc = NovomodeloOutputError("bad parquet", path="/out/bounds.parquet")
        diag = diagnostic_from_exception(exc, context="Comparison")
        assert diag.code == "novomodelo-output-unreadable"
        assert diag.category == "Comparison failure"
        assert "file: /out/bounds.parquet" in diag.notes

    def test_category_and_title_follow_the_failing_operation(self) -> None:
        exc = NovomodeloOutputError("no simulation output found")
        diag = diagnostic_from_exception(exc, context="Dashboard")
        assert diag.category == "Dashboard failure"
        assert diag.title == "Dashboard failed"

    def test_failed_self_check_has_its_own_code_and_no_remediation(self) -> None:
        exc = EmissionCheckError("The converted case failed 1 self-check (x).")
        diag = diagnostic_from_exception(exc, context="Conversion")
        assert isinstance(exc, ValueError)
        assert diag.code == "case-self-check-failed"
        assert diag.remediation is None

    def test_case_identity_error_has_its_own_code(self) -> None:
        exc = CaseIdentityError("the deck converts 3 hydro plants but the case holds 2")
        diag = diagnostic_from_exception(exc, context="Comparison")
        assert isinstance(exc, ValueError)
        assert diag.code == "case-deck-mismatch"
        assert diag.remediation

    def test_stale_run_output_error_shares_the_code_with_its_own_remediation(
        self,
    ) -> None:
        exc = StaleRunOutputError(
            "the run output holds 1 hydro id the case does not hold: [0]"
        )
        diag = diagnostic_from_exception(exc, context="Comparison")
        parent = diagnostic_from_exception(
            CaseIdentityError("the plant sets differ"), context="Comparison"
        )
        assert isinstance(exc, CaseIdentityError)
        assert diag.code == parent.code == "case-deck-mismatch"
        assert diag.remediation == (
            "Run novomodelo on the case again, then run this command again."
        )
        assert diag.remediation != parent.remediation

    def test_case_numbered_by_position_has_its_own_code_and_remediation(
        self,
    ) -> None:
        exc = CaseNumberedByPositionError("x")
        diag = diagnostic_from_exception(exc, context="compare newave")
        assert isinstance(exc, CaseIdentityError)
        assert diag.code == "case-numbered-by-position"
        assert diag.remediation == (
            "Convert the deck again with this version of the bridge, run novomodelo "
            "on the new case, then run this command again."
        )

    def test_missing_cortesh_keeps_the_missing_source_code_with_its_own_remediation(
        self,
    ) -> None:
        exc = CorteshMissingError(
            "The DECOMP deck has GNL plants but no cortesh.dat.",
            path="/deck",
            field="FC NEWV21",
        )
        diag = diagnostic_from_exception(exc, context="Export")
        parent = diagnostic_from_exception(SourceFileError("x"), context="Export")
        assert isinstance(exc, SourceFileError)
        assert diag.code == parent.code == "source-file-missing"
        assert diag.notes == ["file: /deck", "field: FC NEWV21"]
        assert diag.remediation is not None
        assert "NEWAVE cuts" in diag.remediation
        assert diag.remediation != parent.remediation

    def test_study_months_error_has_its_own_code(self) -> None:
        exc = StudyMonthsError("--study-months 54 is above the deck's 53 study months")
        diag = diagnostic_from_exception(exc, context="Conversion")
        assert diag.code == "study-months-out-of-range"
        assert diag.severity is Severity.ERROR
        assert diag.summary == str(exc)
        assert diag.remediation is not None
        assert "--study-months" in diag.remediation

    def test_novomodelo_partition_missing_error_category(self) -> None:
        exc = NovomodeloPartitionMissingError(
            "Novomodelo output partition not found: /out/simulation/hydro_bus_generation. "
            "novomodelo >= 0.13.0",
            path="/out/simulation/hydro_bus_generation",
        )
        diag = diagnostic_from_exception(exc, context="Comparison")
        assert diag.code == "novomodelo-partition-missing"
        assert diag.category == "Comparison failure"
        assert "file: /out/simulation/hydro_bus_generation" in diag.notes


@pytest.mark.parametrize(
    "error",
    [
        CaseIdentityError,
        StaleRunOutputError,
        RepeatedEntityNameError,
        CaseNumberedByPositionError,
        CorteshMissingError,
    ],
)
def test_remediation_has_no_repo_internal_references(
    error: type[BridgeError],
) -> None:
    """The remediation reaches pip-installed users, who have no repo checkout."""
    remediation = diagnostic_from_exception(
        error("a mismatch"), context="Comparison"
    ).remediation
    assert remediation is not None
    for leak in _REPO_INTERNAL_LEAKS:
        assert leak not in remediation, (
            f"remediation leaks repo-internal reference {leak!r}: {remediation!r}"
        )


def test_no_source_string_carries_the_remediation_arrow() -> None:
    """Remediation hints are plain sentences: the console adds the ``→``
    marker, so a literal starting with it renders as ``→ →``."""
    import ast
    from pathlib import Path

    import novomodelo_bridge

    package = Path(novomodelo_bridge.__file__).parent
    offenders = [
        f"{path.relative_to(package)}:{node.lineno}"
        for path in sorted(package.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.startswith("→")
        and path.name != "console.py"
    ]
    assert offenders == []
