"""Tier-1 tests for the load entity module: id rule, name table and emission."""

from __future__ import annotations

import pyarrow as pa
import pytest

from novomodelo_bridge.core.errors import UnsupportedSourceError
from novomodelo_bridge.core.loads import (
    LoadEntry,
    additional_load_code,
    additional_load_id,
    load_files,
    own_load_entries,
)

SERIES_SCHEMA = pa.schema(
    [
        pa.field("load_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("value_mw", pa.float64(), nullable=False),
    ]
)
FACTORS_SCHEMA = pa.schema(
    [
        pa.field("load_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("block_id", pa.int32(), nullable=False),
        pa.field("factor", pa.float64(), nullable=False),
    ]
)
BUSES = [{"id": 0, "name": "SE"}, {"id": 1, "name": "S"}]


def _stats(rows: list[tuple[int, int, float, float]]) -> pa.Table:
    return pa.table(
        {
            "bus_id": pa.array([r[0] for r in rows], type=pa.int32()),
            "stage_id": pa.array([r[1] for r in rows], type=pa.int32()),
            "mean_mw": pa.array([r[2] for r in rows], type=pa.float64()),
            "std_mw": pa.array([r[3] for r in rows], type=pa.float64()),
        }
    )


def _two_buses_two_stages() -> pa.Table:
    return _stats(
        [
            (0, 0, 100.0, 0.0),
            (0, 1, 0.0, 0.0),
            (1, 0, 50.0, 0.0),
            (1, 1, 60.0, 0.0),
        ]
    )


def _entry(
    load_id: int,
    name: str = "L",
    *,
    values: dict[int, float] | None = None,
    block_factors: dict[int, list[float]] | None = None,
) -> LoadEntry:
    return LoadEntry(
        id=load_id,
        name=name,
        bus_id=load_id % 100,
        values={0: 1.0} if values is None else values,
        block_factors={} if block_factors is None else block_factors,
    )


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("ANDE", 1),
        ("CONS.ITAIPU", 2),
        ("BOA VISTA", 3),
        ("Boa Vista", 3),
        ("  ande ", 1),
        ("MMGD SE", 4),
        ("MMGD S", 4),
        (" mmgd se ", 4),
    ],
)
def test_additional_load_code_matches_the_name_table_and_the_mmgd_prefix(
    name: str, code: int
) -> None:
    assert additional_load_code(name) == code


@pytest.mark.parametrize(
    ("name", "bus_id", "load_id"),
    [
        ("ANDE", 2, 102),
        ("CONS.ITAIPU", 0, 200),
        ("boa vista", 3, 303),
        ("MMGD SE", 1, 401),
    ],
)
def test_additional_load_id_is_one_hundred_times_the_code_plus_the_bus(
    name: str, bus_id: int, load_id: int
) -> None:
    assert additional_load_id(name, bus_id) == load_id


def test_additional_load_code_refuses_a_name_outside_the_table() -> None:
    with pytest.raises(UnsupportedSourceError) as caught:
        additional_load_code("  Foo Bar ")

    message = str(caught.value)
    assert '"Foo Bar"' in message
    for known in ("ANDE", "CONS.ITAIPU", "BOA VISTA", "MMGD"):
        assert known in message
    assert "Add the name to the table" in message
    assert "core/loads.py" in message


def test_additional_load_id_refuses_a_name_outside_the_table() -> None:
    with pytest.raises(UnsupportedSourceError, match='"Foo"'):
        additional_load_id("Foo", 0)


def test_own_load_entries_adapts_the_per_bus_table_and_the_factor_list() -> None:
    factors = [
        {
            "bus_id": 1,
            "stage_id": 0,
            "block_factors": [
                {"block_id": 0, "factor": 1.1},
                {"block_id": 1, "factor": 0.9},
            ],
        },
        {
            "bus_id": 1,
            "stage_id": 1,
            "block_factors": [
                {"block_id": 0, "factor": 1.0},
                {"block_id": 1, "factor": 1.0},
            ],
        },
    ]

    entries = own_load_entries(_two_buses_two_stages(), factors, BUSES)

    assert entries == [
        LoadEntry(0, "SE", 0, {0: 100.0, 1: 0.0}, {}),
        LoadEntry(1, "S", 1, {0: 50.0, 1: 60.0}, {0: [1.1, 0.9], 1: [1.0, 1.0]}),
    ]


def test_own_load_entries_orders_each_stage_factors_by_block_id() -> None:
    factors = [
        {
            "bus_id": 0,
            "stage_id": 0,
            "block_factors": [
                {"block_id": 2, "factor": 0.8},
                {"block_id": 0, "factor": 1.2},
                {"block_id": 1, "factor": 1.0},
            ],
        }
    ]

    (entry,) = own_load_entries(_stats([(0, 0, 10.0, 0.0)]), factors, BUSES)

    assert entry.block_factors == {0: [1.2, 1.0, 0.8]}


def test_own_load_entries_keeps_a_zero_mean_intact() -> None:
    (entry,) = own_load_entries(_stats([(0, 0, 0.0, 0.0)]), [], BUSES)

    assert entry.values == {0: 0.0}


def test_own_load_entries_refuses_a_row_with_a_deviation() -> None:
    stats = _stats([(0, 0, 10.0, 0.0), (0, 1, 10.0, 2.5)])

    with pytest.raises(ValueError, match=r"bus 0 stage 1.*std_mw.*2\.5"):
        own_load_entries(stats, [], BUSES)


def test_own_load_entries_refuses_a_bus_missing_from_the_bus_list() -> None:
    with pytest.raises(ValueError, match=r"bus 7 .*not in the case"):
        own_load_entries(_stats([(7, 0, 10.0, 0.0)]), [], BUSES)


def test_load_files_of_two_buses_gives_a_profile_only_for_bus_one() -> None:
    factors = [
        {
            "bus_id": 1,
            "stage_id": 0,
            "block_factors": [
                {"block_id": 0, "factor": 1.1},
                {"block_id": 1, "factor": 0.9},
            ],
        }
    ]

    files = load_files(
        own_load_entries(_two_buses_two_stages(), factors, BUSES), schema_url="u"
    )

    assert files.loads == {
        "$schema": "u",
        "loads": [
            {"id": 0, "name": "SE", "bus_id": 0},
            {"id": 1, "name": "S", "bus_id": 1},
        ],
    }
    assert files.series.schema == SERIES_SCHEMA
    assert files.series.to_pylist() == [
        {"load_id": 0, "stage_id": 0, "value_mw": 100.0},
        {"load_id": 0, "stage_id": 1, "value_mw": 0.0},
        {"load_id": 1, "stage_id": 0, "value_mw": 50.0},
        {"load_id": 1, "stage_id": 1, "value_mw": 60.0},
    ]
    assert files.block_factors is not None
    assert files.block_factors.schema == FACTORS_SCHEMA
    assert files.block_factors.to_pylist() == [
        {"load_id": 1, "stage_id": 0, "block_id": 0, "factor": 1.1},
        {"load_id": 1, "stage_id": 0, "block_id": 1, "factor": 0.9},
    ]


def test_load_files_without_any_profile_has_no_block_factors_table() -> None:
    files = load_files(
        own_load_entries(_two_buses_two_stages(), [], BUSES), schema_url="u"
    )

    assert files.block_factors is None
    assert files.series.num_rows == 4


def test_load_files_sorts_loads_series_and_block_factors() -> None:
    entries = [
        _entry(
            102,
            "ANDE",
            values={1: 3.0, 0: 2.0},
            block_factors={1: [1.5, 0.5], 0: [1.0, 1.0]},
        ),
        _entry(1, "S", values={0: 5.0}),
        _entry(0, "SE", values={1: 7.0, 0: 6.0}, block_factors={0: [0.25, 0.75]}),
    ]

    files = load_files(entries, schema_url="u")

    assert [load["id"] for load in files.loads["loads"]] == [0, 1, 102]
    assert [
        (row["load_id"], row["stage_id"], row["value_mw"])
        for row in files.series.to_pylist()
    ] == [
        (0, 0, 6.0),
        (0, 1, 7.0),
        (1, 0, 5.0),
        (102, 0, 2.0),
        (102, 1, 3.0),
    ]
    assert files.block_factors is not None
    assert [
        (row["load_id"], row["stage_id"], row["block_id"], row["factor"])
        for row in files.block_factors.to_pylist()
    ] == [
        (0, 0, 0, 0.25),
        (0, 0, 1, 0.75),
        (102, 0, 0, 1.0),
        (102, 0, 1, 1.0),
        (102, 1, 0, 1.5),
        (102, 1, 1, 0.5),
    ]


def test_load_files_refuses_a_repeated_id_naming_both_loads() -> None:
    entries = [_entry(102, "ANDE"), _entry(1, "S"), _entry(102, "OTHER")]

    with pytest.raises(ValueError, match=r"102.*ANDE.*OTHER"):
        load_files(entries, schema_url="u")


def test_load_files_does_not_round_values_or_factors() -> None:
    value = 0.1 + 0.2
    factor = 1.0 / 3.0
    entry = _entry(0, values={0: value}, block_factors={0: [factor]})

    files = load_files([entry], schema_url="u")

    assert files.series.column("value_mw").to_pylist() == [value]
    assert files.block_factors is not None
    assert files.block_factors.column("factor").to_pylist() == [factor]


def test_load_files_of_no_entries_keeps_the_exact_series_schema() -> None:
    files = load_files([], schema_url="u")

    assert files.loads == {"$schema": "u", "loads": []}
    assert files.series.schema == SERIES_SCHEMA
    assert files.series.num_rows == 0
    assert files.block_factors is None
