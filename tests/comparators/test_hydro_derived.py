"""Tests for ``comparators.hydro_derived``."""

from __future__ import annotations

import polars as pl

from novomodelo_bridge.comparators.hydro_derived import with_realized_slack_flows

_SLACKS = {
    "evaporation_violation_pos_m3s": [2.0, None],
    "evaporation_violation_neg_m3s": [0.5, 1.0],
    "water_withdrawal_violation_pos_m3s": [None, 3.0],
    "water_withdrawal_violation_neg_m3s": [1.0, None],
}


def test_each_flow_is_the_scheduled_one_plus_pos_minus_neg_with_null_as_zero() -> None:
    frame = pl.DataFrame(
        {"evaporation_m3s": [10.0, None], "withdrawal_m3s": [4.0, 5.0], **_SLACKS}
    )

    folded = with_realized_slack_flows(frame)

    assert folded["evaporation_m3s"].to_list() == [11.5, -1.0]
    assert folded["withdrawal_m3s"].to_list() == [3.0, 8.0]
    assert folded.columns == frame.columns


def test_a_flow_without_both_of_its_slacks_is_left_as_it_is() -> None:
    frame = pl.DataFrame(
        {
            "evaporation_m3s": [10.0],
            "evaporation_violation_pos_m3s": [2.0],
            "withdrawal_m3s": [None],
        },
        schema_overrides={"withdrawal_m3s": pl.Float64},
    )

    assert with_realized_slack_flows(frame).equals(frame)
