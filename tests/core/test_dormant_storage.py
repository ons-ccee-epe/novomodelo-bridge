"""Tests for the dormant plants held at their deck storage
(``core/dormant_storage.py``)."""

from __future__ import annotations

import pytest

from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.core.dormant_storage import (
    HeldStorage,
    held_minimum_hm3,
    held_storage_diagnostic,
)


@pytest.mark.parametrize(
    ("deck_minimum", "storage", "expected"),
    [(120.0, 0.0, 0.0), (120.0, 150.0, 120.0), (120.0, 120.0, 120.0)],
)
def test_held_minimum_is_the_lower_of_deck_minimum_and_storage(
    deck_minimum: float, storage: float, expected: float
) -> None:
    assert held_minimum_hm3(deck_minimum, storage) == expected


def test_no_held_plant_gives_no_diagnostic() -> None:
    assert held_storage_diagnostic([]) is None


def test_held_storage_diagnostic_lists_the_plants_by_code() -> None:
    diagnostic = held_storage_diagnostic(
        [
            HeldStorage(288, "BELO MONTE", 0.0, 120.0),
            HeldStorage(6, "FURNAS", 4.5, 17.2),
        ]
    )
    assert diagnostic is not None
    assert diagnostic.code == "hydro-dormant-storage-held"
    assert diagnostic.severity is Severity.INFO
    assert diagnostic.category == "Initial conditions"
    assert diagnostic.title == "Dormant plants held at their deck initial storage (2)"
    assert diagnostic.table is not None
    assert diagnostic.table.columns == [
        "Code",
        "Name",
        "Initial storage (hm³)",
        "Deck minimum (hm³)",
    ]
    assert diagnostic.table.rows == [
        [6, "FURNAS", 4.5, 17.2],
        [288, "BELO MONTE", 0.0, 120.0],
    ]
    assert diagnostic.remediation is None


def test_held_storage_summary_speaks_of_the_source_model_not_a_track() -> None:
    diagnostic = held_storage_diagnostic([HeldStorage(6, "FURNAS", 4.5, 17.2)])
    assert diagnostic is not None
    assert "the source model" in diagnostic.summary
    assert "NEWAVE" not in diagnostic.summary
    assert "DECOMP" not in diagnostic.summary
