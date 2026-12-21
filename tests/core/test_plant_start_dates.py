"""Tests for ``core/plant_start_dates.py`` and its packaged registry."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import date
from importlib import resources
from typing import Any

import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.plant_start_dates import (
    PlantType,
    apply_start_dates,
    registered_plants,
)

_DECK_DATE = "1931-01-01"


def _entry(code: int, name: str) -> dict[str, Any]:
    return {"id": code, "name": name, "operational_start_date": _DECK_DATE}


def _findings(
    plant_type: PlantType, entries: Sequence[dict[str, Any]]
) -> list[dx.Diagnostic]:
    with dx.collect() as findings:
        apply_start_dates(plant_type, entries, logger=logging.getLogger(__name__))
    return findings


def _start_date(plant_type: PlantType, code: int, name: str) -> str:
    entry = _entry(code, name)
    assert _findings(plant_type, [entry]) == []
    return entry["operational_start_date"]


def _registry_rows() -> list[dict[str, Any]]:
    source = resources.files("novomodelo_bridge.core") / "data/plant_start_dates.json"
    return json.loads(source.read_text(encoding="utf-8"))["plants"]


def test_registry_lists_each_plant_once_with_a_name_and_a_source() -> None:
    rows = _registry_rows()

    assert len(registered_plants()) == len(rows)
    for row in rows:
        assert row["type"] in ("hydro", "thermal")
        assert row["names"] and all(row["names"])
        assert row["source"]


def test_registry_dates_are_iso_and_absent_only_for_fictitious_plants() -> None:
    for row in _registry_rows():
        start = row["operational_start_date"]
        if start is None:
            assert row["source"] == "fictitious plant"
        else:
            assert date.fromisoformat(start).isoformat() == start


def test_a_registered_plant_takes_its_registered_date() -> None:
    assert _start_date("hydro", 1, "CAMARGOS") == "1960-01-01"


def test_hydro_and_thermal_of_one_code_take_different_dates() -> None:
    assert _start_date("hydro", 260, "ESTRELA") == "2027-06-01"
    assert _start_date("thermal", 260, "AZULAO") == "2026-08-04"


@pytest.mark.parametrize("name", ["JUIZ DE FORA", "J.FORA", "j. fora"])
def test_every_deck_spelling_of_a_plant_is_recognised(name: str) -> None:
    assert _start_date("thermal", 54, name) != _DECK_DATE


def test_a_fictitious_plant_keeps_the_deck_date_without_a_finding() -> None:
    assert _start_date("hydro", 291, "FICT.SERRA M") == _DECK_DATE


def test_a_code_reused_by_another_plant_keeps_the_deck_date_and_is_reported() -> None:
    entry = _entry(490, "T.MACAE_F")

    [finding] = _findings("thermal", [entry])

    assert entry["operational_start_date"] == _DECK_DATE
    assert finding.table is not None
    assert finding.table.rows == [[490, "T.MACAE_F", "W. ARJONA II", _DECK_DATE]]


@pytest.mark.parametrize("plant_type", ["hydro", "thermal"])
def test_unregistered_plants_are_one_finding_in_code_order(
    plant_type: PlantType,
) -> None:
    entries = [_entry(9002, "NEW B"), _entry(9001, "NEW A")]

    [finding] = _findings(plant_type, entries)

    assert finding.code == f"{plant_type}-start-date-unregistered"
    assert finding.severity is dx.Severity.INFO
    assert finding.title.endswith("(2)")
    assert finding.table is not None
    assert [row[0] for row in finding.table.rows] == [9001, 9002]
    assert {entry["operational_start_date"] for entry in entries} == {_DECK_DATE}


def test_hydro_and_thermal_findings_both_survive_finalizing() -> None:
    hydro = _findings("hydro", [_entry(9001, "NEW")])
    thermal = _findings("thermal", [_entry(9001, "NEW")])

    assert len(dx.finalize_diagnostics([*hydro, *thermal])) == 2
