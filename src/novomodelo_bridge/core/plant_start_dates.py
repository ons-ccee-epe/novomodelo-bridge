"""Registered start dates of the source model's plants.

The decks carry no start date for a plant already in operation, so the package
ships ``data/plant_start_dates.json``: one date per plant, with its source. Both
tracks overwrite the converters' deck-derived ``operational_start_date`` with it.
novomodelo orders the plants by that date and id; ``entry_stage_id`` alone decides
when a plant enters.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any, Literal

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
)

PlantType = Literal["hydro", "thermal"]


@dataclass(frozen=True)
class RegisteredPlant:
    """A plant of the packaged registry; ``start_date`` is ISO ``YYYY-MM-DD``, or
    ``None`` for a fictitious plant, which has none."""

    names: tuple[str, ...]
    start_date: str | None

    def is_named(self, name: str) -> bool:
        """Whether *name* is one of the plant's deck names, spelling aside."""
        return _comparable(name) in {_comparable(known) for known in self.names}


def _comparable(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Z0-9]", "", ascii_name.upper())


@lru_cache(maxsize=1)
def registered_plants() -> Mapping[tuple[PlantType, int], RegisteredPlant]:
    """The packaged registry, keyed by plant type and deck code: hydros and
    thermals share code numbers."""
    source = resources.files("novomodelo_bridge.core") / "data/plant_start_dates.json"
    plants = json.loads(source.read_text(encoding="utf-8"))["plants"]
    return {
        (plant["type"], plant["code"]): RegisteredPlant(
            tuple(plant["names"]), plant["operational_start_date"]
        )
        for plant in plants
    }


def registered_plant(
    plant_type: PlantType, code: int, name: str
) -> RegisteredPlant | None:
    """The registry's plant of that type and *code*, or ``None`` when it lists none
    or lists another plant: decks reuse codes, so the code alone would give one
    plant the start date of another."""
    plant = registered_plants().get((plant_type, code))
    return plant if plant is not None and plant.is_named(name) else None


def apply_start_dates(
    plant_type: PlantType,
    entries: Sequence[dict[str, Any]],
    *,
    logger: logging.Logger,
) -> None:
    """Give each of *entries* its registered start date, in place, and report the
    plants that keep the converter's date. A plant's id is its deck code."""
    unregistered_rows = []
    for entry in entries:
        plant = registered_plant(plant_type, entry["id"], entry["name"])
        if plant is None:
            unregistered_rows.append(_unregistered_row(plant_type, entry))
        elif plant.start_date is not None:
            entry["operational_start_date"] = plant.start_date
    if unregistered_rows:
        emit(_unregistered_diagnostic(plant_type, unregistered_rows), logger=logger)


def _unregistered_row(plant_type: PlantType, entry: Mapping[str, Any]) -> list[Any]:
    code = entry["id"]
    same_code = registered_plants().get((plant_type, code))
    registered_name = "" if same_code is None else same_code.names[0]
    return [code, entry["name"], registered_name, entry["operational_start_date"]]


_UNREGISTERED_CODES: Mapping[PlantType, str] = {
    "hydro": "hydro-start-date-unregistered",
    "thermal": "thermal-start-date-unregistered",
}


def _unregistered_diagnostic(
    plant_type: PlantType, rows: Sequence[list[Any]]
) -> Diagnostic:
    return Diagnostic(
        code=_UNREGISTERED_CODES[plant_type],
        severity=Severity.INFO,
        category="Start dates",
        title=f"{plant_type.capitalize()} plants without a registered start date "
        f"({len(rows)})",
        summary=(
            f"The bridge has no start date for the listed {plant_type} plants, or has "
            "their code under another plant's name, so each takes a date derived from "
            "the deck. The date orders the plants in the case and does not change "
            "when they enter operation."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Registered name", "Start date used"],
            rows=sorted(rows, key=lambda row: row[0]),
            justify=["right", "left", "left", "left"],
        ),
    )
