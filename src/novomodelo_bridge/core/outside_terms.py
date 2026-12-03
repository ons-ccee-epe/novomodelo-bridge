"""How both tracks treat a constraint term on an entity outside the case.

The treatment follows the term's cause, not the track or file it comes from:
a term that is zero in the source model too is left out of its sum with a
note, and a term whose value the case cannot give leaves the whole constraint
out with a warning, rather than convert a sum the source model does not bound. A
constraint left with no LP term once the zero terms are left out is left out
too, under the same warning. The two builders word those diagnostics for
DECOMP's electrical constraints, under its own codes; NEWAVE reports the same
causes in its own diagnostics, which name the plant code or subsystem pair.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

from novomodelo_bridge.core.diagnostics import Diagnostic, DiagnosticTable, Severity

if TYPE_CHECKING:
    from collections.abc import Sequence


class OutsideTerm(Enum):
    """Why a constraint term is not written as the source model reads it: the
    entity it names is not in the case, or novomodelo cannot select it."""

    #: An interchange term on a subsystem pair no line joins: no flow runs.
    NO_LINE = "no-line"
    #: A plant the source model holds but that generates nothing.
    NOT_GENERATING = "not-generating"
    #: A code absent from the source model's configuration.
    ABSENT = "absent"
    #: A machine set whose bus another set of its plant shares.
    SHARED_BUS = "shared-bus"

    @property
    def drops_constraint(self) -> bool:
        """Whether the term leaves its whole constraint out, not only itself."""
        return self in (OutsideTerm.ABSENT, OutsideTerm.SHARED_BUS)

    @property
    def severity(self) -> Severity:
        """WARNING when the case loses the constraint, INFO when only a term
        that is zero in the source model too."""
        return Severity.WARNING if self.drops_constraint else Severity.INFO


#: ``(title, summary)`` of the terms of each cause that leaves only the term out.
_ZERO_TERMS: dict[OutsideTerm, tuple[str, str]] = {
    OutsideTerm.NOT_GENERATING: (
        "Electrical-constraint terms on plants that generate nothing left out",
        "The listed constraints of {source} have a term on a plant the case "
        "leaves out because it generates nothing in the source model, so the "
        "term adds nothing there either. The conversion leaves the term out "
        "and keeps the rest of the constraint, so the results do not change.",
    ),
    OutsideTerm.NO_LINE: (
        "Electrical-constraint interchange terms without a line left out",
        "The listed constraints of {source} have an interchange term between "
        "two submarkets no line of the case joins, so no flow runs between "
        "them in the source model either. The conversion leaves the term out "
        "and keeps the rest of the constraint, so the results do not change.",
    ),
}


def zero_terms_diagnostic(
    code: str, cause: OutsideTerm, rows: Sequence[tuple[int, str]], *, source: str
) -> Diagnostic:
    """The note for the terms of kept constraints that are zero in the source
    model too, one ``(constraint, term)`` row each, the term as *source*, the
    file that holds the constraints, writes it.

    Raises
    ------
    ValueError
        *cause* leaves the whole constraint out.
    """
    if cause.drops_constraint:
        raise ValueError(f"a {cause.value} term leaves its constraint out")
    title, summary = _ZERO_TERMS[cause]
    unique = list(dict.fromkeys(rows))
    return Diagnostic(
        code=code,
        severity=cause.severity,
        category="Special constraints",
        title=f"{title} ({len(unique)})",
        summary=summary.format(source=source),
        table=DiagnosticTable(
            columns=["Constraint", "Term"],
            rows=[list(row) for row in unique],
            justify=["right", "left"],
        ),
    )


def left_out_constraints_diagnostic(
    code: str, rows: Sequence[tuple[int, str, str]], *, source: str
) -> Diagnostic:
    """The warning for the constraints left out over their terms outside the
    case, one ``(constraint, term, missing)`` row each, *missing* naming what
    the case lacks: each term on an entity the case does not hold, or each
    zero term of a constraint left with no LP term. *source* names the file
    that holds the constraints."""
    unique = list(dict.fromkeys(rows))
    return Diagnostic(
        code=code,
        severity=OutsideTerm.ABSENT.severity,
        category="Special constraints",
        title=f"Electrical constraints on entities outside the case left out "
        f"({len(unique)})",
        summary=(
            f"The listed constraints of {source} have a term on an entity the "
            "case does not hold, or no term left once the terms that are zero "
            "in the source model too are left out. The conversion leaves each "
            "constraint out rather than convert it without those terms, so the "
            "case runs without these limits."
        ),
        table=DiagnosticTable(
            columns=["Constraint", "Term", "Missing"],
            rows=[list(row) for row in unique],
            justify=["right", "left", "left"],
        ),
        remediation=(
            f"Correct each listed code in {source}, or remove the term or the "
            "constraint."
        ),
    )
