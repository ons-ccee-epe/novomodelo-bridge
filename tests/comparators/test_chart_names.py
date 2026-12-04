"""Tests for ``comparators.charts.names``."""

from __future__ import annotations

from novomodelo_bridge.comparators.charts.names import SOURCE_MODEL_NAMES, ChartNames


def test_a_tag_joins_the_codes_it_is_given() -> None:
    assert SOURCE_MODEL_NAMES.tag("EARM", "ENA") == " (EARM / ENA)"
    assert SOURCE_MODEL_NAMES.tag("SIN") == " (SIN)"


def test_a_tag_of_empty_codes_is_nothing() -> None:
    names = ChartNames(stored_energy_code="", inflow_energy_code="")

    assert names.tag(names.stored_energy_code, names.inflow_energy_code) == ""
