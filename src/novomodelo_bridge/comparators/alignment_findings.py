"""The findings of aligning two sides by code, one Diagnostic per kind.

Each builder is pure: it returns a Diagnostic, or ``None`` when there is nothing
to report, and emits nothing. ``side_labels`` is what the report calls the
reference side and the compared side, in that order. The codes and severities
are persisted in the ``--json`` output: a one-way contract.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from novomodelo_bridge.comparators.code_alignment import (
    COMPARED,
    REFERENCE,
    Alignment,
    CodedEntity,
    LineAlignment,
    OneSided,
)
from novomodelo_bridge.core.diagnostics import Diagnostic, DiagnosticTable, Severity

_CATEGORY = "Compare data"

# The reason of every plant the ``fictitious-plant-twin-not-converted`` warning
# lists, so that its row points at the warning instead of explaining it again.
TWIN_WARNING_REASON: Final[str] = (
    "left out with its fictitious twin; see the warning on future plants left out "
    "with their fictitious twins"
)


@dataclass(frozen=True)
class NotConverted:
    """A plant of the source deck that the case does not hold."""

    entity_type: str
    code: int
    name: str
    reason: str


def one_sided_entities(
    alignments: Sequence[Alignment],
    side_labels: tuple[str, str],
    lines: LineAlignment | None = None,
) -> Diagnostic | None:
    """The entities, and the lines of *lines*, that only one side holds."""
    entities = [
        (alignment.entity_type, one)
        for alignment in alignments
        for one in alignment.one_sided
    ]
    if lines is not None:
        entities += [
            ("line", OneSided(CodedEntity(line.code, line.name), side))
            for line, side in lines.one_sided
        ]
    label_of = {REFERENCE: side_labels[0], COMPARED: side_labels[1]}
    found = sorted(
        (entity_type, one.entity.code, label_of[one.side], one.label)
        for entity_type, one in entities
    )
    if not found:
        return None
    return Diagnostic(
        code="entity-one-sided",
        severity=Severity.WARNING,
        category=_CATEGORY,
        title=f"Entities found on one side only ({len(found)})",
        summary=(
            "The listed entities have a code that only one side holds, so nothing "
            "is compared with them. The report shows each of them alone, with the "
            "values of its own side, and the verdict does not cover them."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Entity type", "Side"],
            rows=[
                [code, name, entity_type, side]
                for entity_type, code, side, name in found
            ],
            justify=["right", "left", "left", "left"],
        ),
    )


def renamed_entities(
    alignments: Sequence[Alignment], side_labels: tuple[str, str]
) -> Diagnostic | None:
    """The pairs the two sides name differently, under the reference's name."""
    found = sorted(
        (
            alignment.entity_type,
            renamed.code,
            renamed.reference_name.strip(),
            renamed.compared_name.strip(),
        )
        for alignment in alignments
        for renamed in alignment.renamed
    )
    if not found:
        return None
    return Diagnostic(
        code="entity-renamed",
        severity=Severity.INFO,
        category=_CATEGORY,
        title=f"Entities named differently on the two sides ({len(found)})",
        summary=(
            "The listed entities have the same code on both sides and are compared "
            f"as one, under the name {side_labels[0]} gives them."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Entity type", f"Name in {side_labels[1]}"],
            rows=[
                [code, name, entity_type, compared_name]
                for entity_type, code, name, compared_name in found
            ],
            justify=["right", "left", "left", "left"],
        ),
    )


def plants_not_converted(
    plants: Sequence[NotConverted], source_model: str
) -> Diagnostic | None:
    """The plants of the *source_model* deck that the case leaves out."""
    if not plants:
        return None
    return Diagnostic(
        code="plants-not-converted",
        severity=Severity.INFO,
        category=_CATEGORY,
        title=(
            f"{source_model} plants the conversion leaves out of the case "
            f"({len(plants)})"
        ),
        summary=(
            "The conversion does not carry the listed plants of the "
            f"{source_model} deck to the case, for the reason given. The comparison "
            "has no case plant to compare them with, so they are not listed among "
            "the entities found on one side only."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Entity type", "Reason"],
            rows=[
                [plant.code, plant.name.strip(), plant.entity_type, plant.reason]
                for plant in sorted(plants, key=lambda p: (p.entity_type, p.code))
            ],
            justify=["right", "left", "left", "left"],
        ),
    )
