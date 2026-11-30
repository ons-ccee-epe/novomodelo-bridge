"""Hydro quantities the comparators derive from Novomodelo's simulated operation."""

from __future__ import annotations

import polars as pl

#: m³/s: at or below it generation and turbined flow are both about zero, so their
#: ratio is an undefined 0/0 and no productivity is derived.
MIN_TURBINED_M3S: float = 1.0e-6

# Realized flow, its positive slack, its negative slack; every column in m³/s.
_REALIZED_FLOWS = (
    (
        "evaporation_m3s",
        "evaporation_violation_pos_m3s",
        "evaporation_violation_neg_m3s",
    ),
    (
        "withdrawal_m3s",
        "water_withdrawal_violation_pos_m3s",
        "water_withdrawal_violation_neg_m3s",
    ),
)


def with_realized_slack_flows(frame: pl.DataFrame) -> pl.DataFrame:
    """*frame* with the evaporation and withdrawal slacks folded into their flows.

    The realized flow is the scheduled one plus the positive slack minus the
    negative one, the signs of the slacks in Novomodelo's water-balance row; a null
    flow or slack reads as 0. A flow is folded only when *frame* holds it and both
    of its slacks.
    """
    realized = [
        (
            pl.col(flow).fill_null(0.0)
            + pl.col(positive).fill_null(0.0)
            - pl.col(negative).fill_null(0.0)
        ).alias(flow)
        for flow, positive, negative in _REALIZED_FLOWS
        if {flow, positive, negative} <= set(frame.columns)
    ]
    return frame.with_columns(realized) if realized else frame
