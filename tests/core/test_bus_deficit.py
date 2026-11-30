"""Tier-1 tests for the dense bus-deficit override builder and curve rule."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import pyarrow as pa
import pytest

from novomodelo_bridge.core.bus_deficit import (
    BusDeficitCurve,
    DeficitCurveDefect,
    DeficitCurveViolation,
    bus_deficit_override_table,
    deficit_curve_violation,
)

_LITERAL_SCHEMA = pa.schema(
    [
        pa.field("bus_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("block_id", pa.int32(), nullable=True),
        pa.field("segment_index", pa.int32(), nullable=False),
        pa.field("depth_mw", pa.float64(), nullable=True),
    ]
)
_KEY_ORDER = [
    ("bus_id", "ascending"),
    ("stage_id", "ascending"),
    ("block_id", "ascending"),
    ("segment_index", "ascending"),
]
_BLOCKS_PER_STAGE = [3, 2]


def _curve(
    bus_id: int, segments: int, blocks_per_stage: Sequence[int]
) -> BusDeficitCurve:
    """Depth ``stage * 100 + block * 10 + segment``; the last segment's is null."""
    depths = tuple(
        tuple(
            tuple(
                None
                if segment == segments - 1
                else stage * 100.0 + block * 10.0 + segment
                for segment in range(segments)
            )
            for block in range(blocks)
        )
        for stage, blocks in enumerate(blocks_per_stage)
    )
    return BusDeficitCurve(
        bus_id, tuple(1000.0 * (s + 1) for s in range(segments)), depths
    )


def _two_curve_table() -> pa.Table:
    table = bus_deficit_override_table(
        [_curve(3, 2, _BLOCKS_PER_STAGE), _curve(1, 3, _BLOCKS_PER_STAGE)],
        _BLOCKS_PER_STAGE,
    )
    assert table is not None
    return table


def test_schema_equals_the_literal_layout_and_row_count_is_dense() -> None:
    table = _two_curve_table()

    assert table.schema.equals(_LITERAL_SCHEMA, check_metadata=True)
    assert table.num_rows == (3 + 2) * (2 + 3)


def test_rows_come_out_already_in_key_order() -> None:
    table = _two_curve_table()

    assert table.equals(table.sort_by(_KEY_ORDER))
    assert table.column("bus_id").to_pylist()[0] == 1


def test_each_group_has_complete_segment_indices_and_a_null_last_depth() -> None:
    groups: dict[tuple[int, int, int], list[tuple[int, float | None]]] = defaultdict(
        list
    )
    for row in _two_curve_table().to_pylist():
        key = (row["bus_id"], row["stage_id"], row["block_id"])
        groups[key].append((row["segment_index"], row["depth_mw"]))

    segments_per_bus = {1: 3, 3: 2}
    for (bus_id, _stage, _block), rows in groups.items():
        count = segments_per_bus[bus_id]
        assert [index for index, _ in rows] == list(range(count))
        assert rows[-1][1] is None
        assert all(depth is not None for _, depth in rows[:-1])


def test_block_counts_may_differ_between_stages() -> None:
    table = _two_curve_table()

    blocks_by_stage: dict[int, set[int]] = defaultdict(set)
    for row in table.to_pylist():
        blocks_by_stage[row["stage_id"]].add(row["block_id"])

    assert blocks_by_stage == {0: {0, 1, 2}, 1: {0, 1}}


def test_depths_are_indexed_by_stage_block_and_segment() -> None:
    rows = {
        (r["bus_id"], r["stage_id"], r["block_id"], r["segment_index"]): r["depth_mw"]
        for r in _two_curve_table().to_pylist()
    }

    assert rows[(1, 1, 1, 0)] == 110.0
    assert rows[(1, 0, 2, 1)] == 21.0
    assert rows[(3, 1, 0, 0)] == 100.0
    assert rows[(3, 1, 0, 1)] is None


@pytest.mark.parametrize(
    "curves",
    [[], [_curve(1, 1, _BLOCKS_PER_STAGE), _curve(2, 1, _BLOCKS_PER_STAGE)]],
    ids=["no-curves", "only-single-segment-curves"],
)
def test_no_qualifying_curve_returns_none(curves: list[BusDeficitCurve]) -> None:
    assert bus_deficit_override_table(curves, _BLOCKS_PER_STAGE) is None


def test_single_segment_curves_are_dropped_beside_qualifying_ones() -> None:
    table = bus_deficit_override_table(
        [_curve(2, 1, _BLOCKS_PER_STAGE), _curve(5, 2, _BLOCKS_PER_STAGE)],
        _BLOCKS_PER_STAGE,
    )

    assert table is not None
    assert set(table.column("bus_id").to_pylist()) == {5}


def test_zero_depth_stays_zero_and_none_stays_null() -> None:
    curve = BusDeficitCurve(7, (1000.0, 2000.0, 3000.0), (((0.0, 5.0, None),),))

    table = bus_deficit_override_table([curve], [1])

    assert table is not None
    assert table.column("depth_mw").to_pylist() == [0.0, 5.0, None]
    assert table.schema.field("depth_mw").type == pa.float64()


def test_all_null_depths_keep_the_float64_type() -> None:
    curve = BusDeficitCurve(7, (1000.0, 2000.0), (((None, None),),))

    table = bus_deficit_override_table([curve], [1])

    assert table is not None
    assert table.schema.equals(_LITERAL_SCHEMA, check_metadata=True)


def test_depths_shorter_than_the_block_counts_raise_instead_of_truncating() -> None:
    curve = _curve(1, 2, [2])

    with pytest.raises(IndexError):
        bus_deficit_override_table([curve], [3])


@pytest.mark.parametrize(
    ("costs", "depths", "expected"),
    [
        pytest.param(
            [0.0, 10.0],
            [1.0, None],
            DeficitCurveViolation(DeficitCurveDefect.COST_NOT_POSITIVE, 0, 0.0, None),
            id="cost-not-positive",
        ),
        pytest.param(
            [10.0, 20.0],
            [1.0, 5.0],
            DeficitCurveViolation(DeficitCurveDefect.DEPTH_ON_LAST, 1, 5.0, None),
            id="depth-on-last",
        ),
        pytest.param(
            [10.0, 10.0],
            [1.0, None],
            DeficitCurveViolation(
                DeficitCurveDefect.COST_NOT_INCREASING, 1, 10.0, 10.0
            ),
            id="cost-not-increasing",
        ),
        pytest.param(
            [10.0, 20.0],
            [None, None],
            DeficitCurveViolation(DeficitCurveDefect.DEPTH_MISSING, 0, None, None),
            id="depth-missing",
        ),
        pytest.param(
            [10.0, 20.0],
            [math.inf, None],
            DeficitCurveViolation(
                DeficitCurveDefect.DEPTH_NOT_FINITE, 0, math.inf, None
            ),
            id="depth-not-finite",
        ),
        pytest.param(
            [10.0, 20.0],
            [-1.0, None],
            DeficitCurveViolation(DeficitCurveDefect.DEPTH_NEGATIVE, 0, -1.0, None),
            id="depth-negative",
        ),
    ],
)
def test_each_defect_kind_is_reported_with_its_segment_and_value(
    costs: list[float],
    depths: list[float | None],
    expected: DeficitCurveViolation,
) -> None:
    assert deficit_curve_violation(costs, depths) == expected


def test_cost_checks_run_before_depth_checks() -> None:
    violation = deficit_curve_violation([10.0, 0.0], [None, 1.0])

    assert violation == DeficitCurveViolation(
        DeficitCurveDefect.COST_NOT_POSITIVE, 1, 0.0, None
    )


def test_a_nan_cost_is_no_defect() -> None:
    assert deficit_curve_violation([math.nan, 20.0], [1.0, None]) is None
