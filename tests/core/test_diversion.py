"""Tests for the shared diversion-channel flow-limit rule."""

from __future__ import annotations

import pytest

from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.core.diversion import (
    OutflowFloor,
    canal_plant_outflow_floor_diagnostic,
    channel_flow_limit,
    is_unlimited_flow,
    unlimited_channels_diagnostic,
)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (None, None),
        (100.0, 100.0),
        (0.0, 0.0),
        (9_999_998.0, 9_999_998.0),
        (9_999_999.0, None),
        (99_999_999.0, None),
    ],
)
def test_channel_flow_limit(given: float | None, expected: float | None) -> None:
    assert channel_flow_limit(given) == expected


@pytest.mark.parametrize(
    ("given", "expected"),
    [(None, False), (100.0, False), (9_999_999.0, True), (1e9, True)],
)
def test_is_unlimited_flow(given: float | None, expected: bool) -> None:
    assert is_unlimited_flow(given) is expected


def test_unlimited_channels_diagnostic_lists_each_channel() -> None:
    diagnostic = unlimited_channels_diagnostic(
        [(314, "PIMENTAL", 288, "BELO MONTE", 9_999_999.0)], source="AC DESVIO"
    )
    assert diagnostic.code == "diversion-channel-unlimited"
    assert diagnostic.severity is Severity.INFO
    assert "AC DESVIO" in diagnostic.summary
    assert diagnostic.table is not None
    assert diagnostic.table.rows == [[314, "PIMENTAL", 288, "BELO MONTE", "9999999"]]


def test_canal_plant_floor_diagnostic_keeps_each_records_largest_floor() -> None:
    diagnostic = canal_plant_outflow_floor_diagnostic(
        {10: 20},
        [
            OutflowFloor(10, 10.0, "hidr.dat"),
            OutflowFloor(10, 4.0, "VAZMINT"),
            OutflowFloor(10, 6.0, "VAZMINT"),
        ],
        {10: "JORDAO", 20: "SEGREDO"},
    )
    assert diagnostic is not None
    assert diagnostic.code == "hydro-canal-plant-outflow-floor"
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.category == "Diversion channels"
    assert diagnostic.title.endswith("(1)")
    assert diagnostic.table is not None
    assert diagnostic.table.rows == [
        [10, "JORDAO", 20, "SEGREDO", 10.0, "hidr.dat"],
        [10, "JORDAO", 20, "SEGREDO", 6.0, "VAZMINT"],
    ]


def test_canal_plant_floor_diagnostic_sorts_rows_by_code() -> None:
    diagnostic = canal_plant_outflow_floor_diagnostic(
        {30: 20, 10: 20},
        [OutflowFloor(30, 1.0, "UH"), OutflowFloor(10, 2.0, "UH")],
        {10: "A", 20: "B", 30: "C"},
    )
    assert diagnostic is not None
    assert diagnostic.table is not None
    assert [row[0] for row in diagnostic.table.rows] == [10, 30]
    assert diagnostic.title.endswith("(2)")


def test_canal_plant_floor_diagnostic_sorts_a_numeric_record_suffix_by_value() -> None:
    diagnostic = canal_plant_outflow_floor_diagnostic(
        {10: 20},
        [
            OutflowFloor(10, 3.0, "UH"),
            OutflowFloor(10, 1.0, "RHQ 10"),
            OutflowFloor(10, 2.0, "RHQ 2"),
        ],
        {10: "JORDAO", 20: "SEGREDO"},
    )
    assert diagnostic is not None
    assert diagnostic.table is not None
    assert [row[5] for row in diagnostic.table.rows] == ["RHQ 2", "RHQ 10", "UH"]


def test_canal_plant_floor_diagnostic_leaves_out_unbinding_floors() -> None:
    assert (
        canal_plant_outflow_floor_diagnostic(
            {10: 20},
            [OutflowFloor(10, 0.0, "hidr.dat"), OutflowFloor(30, 5.0, "hidr.dat")],
            {10: "JORDAO", 20: "SEGREDO", 30: "LAJES"},
        )
        is None
    )


def test_canal_plant_floor_diagnostic_table_layout_and_summary() -> None:
    diagnostic = canal_plant_outflow_floor_diagnostic(
        {10: 20}, [OutflowFloor(10, 1.0, "UH")], {10: "JORDAO", 20: "SEGREDO"}
    )
    assert diagnostic is not None
    assert diagnostic.table is not None
    assert diagnostic.table.columns == [
        "Code",
        "Name",
        "Target code",
        "Target name",
        "Floor (m³/s)",
        "Record",
    ]
    assert diagnostic.table.justify == [
        "right",
        "left",
        "right",
        "left",
        "right",
        "left",
    ]
    assert "river outflow" in diagnostic.summary
    assert "channel" in diagnostic.summary
