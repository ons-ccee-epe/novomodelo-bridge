"""The source model's dormant plants held at their deck storage."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from novomodelo_bridge.core.diagnostics import Diagnostic, DiagnosticTable, Severity


@dataclass(frozen=True)
class HeldStorage:
    """A dormant plant held at its deck initial storage, below its minimum."""

    code: int
    name: str
    storage_hm3: float
    deck_minimum_hm3: float


def held_minimum_hm3(deck_minimum_hm3: float, storage_hm3: float) -> float:
    """The reservoir minimum of a dormant plant: its deck minimum, lowered to
    its initial storage when that is lower."""
    # TRACKED NOVOMODELO-GAP (C42): novomodelo refuses an initial storage below
    # the reservoir minimum. Remove when novomodelo accepts an initial storage
    # below the reservoir minimum for a hydro that does not operate within the
    # horizon.
    return min(deck_minimum_hm3, storage_hm3)


def held_storage_diagnostic(rows: Sequence[HeldStorage]) -> Diagnostic | None:
    """The finding for the plants held at their deck storage, for the caller to
    emit; ``None`` when there are none."""
    if not rows:
        return None
    return Diagnostic(
        code="hydro-dormant-storage-held",
        severity=Severity.INFO,
        category="Initial conditions",
        title=f"Dormant plants held at their deck initial storage ({len(rows)})",
        summary=(
            "The listed plants do not operate within the horizon and start at "
            "the storage the source model gives, below their reservoir minimum. "
            "The case lowers each one's minimum to that initial storage, which "
            "cannot bind before the plant enters."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "Initial storage (hm³)",
                "Deck minimum (hm³)",
            ],
            rows=[
                [row.code, row.name, row.storage_hm3, row.deck_minimum_hm3]
                for row in sorted(rows, key=lambda row: row.code)
            ],
            justify=["right", "left", "right", "right"],
        ),
    )
