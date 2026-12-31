"""The generic-constraint panels of the comparison report."""

from __future__ import annotations

import polars as pl
import pytest

from novomodelo_bridge.comparators.charts import constraints_comparison_chart


@pytest.mark.parametrize(("omits", "partial"), [(True, True), (False, False)])
def test_a_panel_says_when_the_reference_sum_is_partial(
    omits: bool, partial: bool
) -> None:
    lhs = pl.DataFrame({"constraint_id": [0], "stage_id": [0], "lhs_value": [10.0]})

    html = constraints_comparison_chart(
        [{"id": 0, "name": "RE_1"}],
        lhs.with_columns(omits_terms=pl.lit(omits)),
        lhs,
        {},
    )

    assert ("partial NEWAVE sum" in html) is partial
