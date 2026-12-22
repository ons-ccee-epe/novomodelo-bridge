"""Tests for :func:`indicator_table`, the sides completed into one grid."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import polars as pl
import pytest

from novomodelo_bridge.novomodelo import inflow_indicators_schema as schema_module
from novomodelo_bridge.novomodelo.inflow_indicator_table import (
    IndicatorSource,
    indicator_table,
)
from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INDICATOR_UNITS,
    INFLOW_INDICATORS_SCHEMA,
    ORIGINS_BY_SIDE,
    SORT_KEY,
    IndicatorTableError,
    validate_indicator_table,
)

JAN: dict[str, Any] = {"season_id": 0, "season_label": "jan"}
FEB: dict[str, Any] = {"season_id": 1, "season_label": "feb"}
JAN_MWMED: dict[str, Any] = {**JAN, "unit": "MWmed"}
SYSTEM: dict[str, Any] = {
    "indicator": "std",
    "entity_type": "system",
    "entity_id": None,
    "entity_name": "system",
    **JAN,
}


def _source(side: str, origin: str, *rows: dict[str, Any]) -> IndicatorSource:
    base: dict[str, Any] = {
        "indicator": "mean",
        "side": side,
        "origin": origin,
        "entity_type": "hydro",
        "entity_id": 1,
        "entity_name": "Plant",
        "peer_entity_id": None,
        "peer_entity_name": None,
        "season_id": 0,
        "season_label": "jan",
        "lag": None,
        "value": 2.5,
        "sample_size": 10,
        "unit": "m3/s",
        "null_reason": None,
    }
    frame = pl.DataFrame([base | row for row in rows], schema=INFLOW_INDICATORS_SCHEMA)
    return IndicatorSource(side, origin, frame, None)


def _absent(side: str, origin: str, reason: str) -> IndicatorSource:
    return IndicatorSource(side, origin, None, reason)


def _no_history() -> IndicatorSource:
    return _absent("historical", "inflow_history", "no_history")


def _simulation(*rows: dict[str, Any]) -> IndicatorSource:
    return _source("synthetic", "simulation", *rows)


def _model_fit(*rows: dict[str, Any]) -> IndicatorSource:
    return _source("model", "model_fit", *rows)


def _reasons(table: pl.DataFrame, side: str, origin: str) -> list[str | None]:
    return table.filter((pl.col("side") == side) & (pl.col("origin") == origin))[
        "null_reason"
    ].to_list()


def test_absent_and_missing_sources_become_null_rows_with_their_reason() -> None:
    table = indicator_table([_no_history(), _simulation(JAN, FEB), _model_fit(JAN)])

    assert table.height == 6
    assert validate_indicator_table(table) is None
    assert (
        table.filter(pl.col("side") == "historical")["origin"].to_list()
        == ["inflow_history"] * 2
    )
    assert _reasons(table, "historical", "inflow_history") == ["no_history"] * 2
    assert _reasons(table, "synthetic", "simulation") == [None, None]
    assert _reasons(table, "model", "model_fit") == [None, "no_closed_form"]


def test_a_filler_row_has_no_value_and_no_sample_size() -> None:
    table = indicator_table([_no_history(), _simulation(JAN), _model_fit()])

    filler = table.filter(pl.col("side") != "synthetic")
    assert filler.height == 2
    assert filler["value"].null_count() == 2
    assert filler["sample_size"].null_count() == 2


def test_a_present_sample_source_missing_a_key_is_an_insufficient_sample() -> None:
    historical = _source("historical", "inflow_history", JAN)

    table = indicator_table([historical, _simulation(JAN, FEB), _model_fit(JAN, FEB)])

    assert _reasons(table, "historical", "inflow_history") == [
        None,
        "insufficient_sample",
    ]


def test_a_source_keeps_the_null_reason_of_a_row_it_produced() -> None:
    zero_variance = {"value": None, "sample_size": 3, "null_reason": "zero_variance"}

    table = indicator_table(
        [_no_history(), _simulation({**JAN, **zero_variance}), _model_fit(JAN)]
    )

    row = table.filter(pl.col("side") == "synthetic").row(0, named=True)
    assert row["null_reason"] == "zero_variance"
    assert row["sample_size"] == 3


def test_a_present_source_without_rows_is_null_for_every_key() -> None:
    table = indicator_table([_no_history(), _simulation(JAN, FEB), _model_fit()])

    assert _reasons(table, "model", "model_fit") == ["no_closed_form"] * 2


def test_a_key_with_a_null_entity_is_one_key_across_sources() -> None:
    table = indicator_table([_no_history(), _simulation(SYSTEM), _model_fit(SYSTEM)])

    assert table.height == 3
    assert table["entity_id"].null_count() == 3
    assert _reasons(table, "historical", "inflow_history") == ["no_history"]
    assert _reasons(table, "synthetic", "simulation") == [None]
    assert _reasons(table, "model", "model_fit") == [None]


def test_sources_with_nothing_to_grid_give_an_empty_table_in_the_schema() -> None:
    table = indicator_table(
        [
            _no_history(),
            _absent("synthetic", "simulation", "no_stochastic_export"),
            _absent("model", "model_fit", "no_stochastic_export"),
        ]
    )

    assert table.height == 0
    assert table.schema == INFLOW_INDICATORS_SCHEMA


def test_present_sources_without_rows_give_an_empty_table_in_the_schema() -> None:
    table = indicator_table([_no_history(), _simulation(), _model_fit()])

    assert table.height == 0
    assert table.schema == INFLOW_INDICATORS_SCHEMA


def test_a_side_without_any_source_is_refused() -> None:
    with pytest.raises(ValueError, match="'model'"):
        indicator_table([_no_history(), _simulation(JAN)])


def test_a_repeated_side_and_origin_is_refused() -> None:
    with pytest.raises(ValueError, match="synthetic/simulation"):
        indicator_table(
            [_no_history(), _simulation(JAN), _simulation(FEB), _model_fit(JAN)]
        )


def test_an_absent_reason_outside_the_null_reasons_is_refused() -> None:
    with pytest.raises(ValueError, match="bogus"):
        indicator_table(
            [
                _absent("historical", "inflow_history", "bogus"),
                _simulation(JAN),
                _model_fit(JAN),
            ]
        )


def test_rows_of_another_origin_than_their_source_are_refused() -> None:
    wrong = IndicatorSource(
        "synthetic", "simulation", _source("synthetic", "model_fit", JAN).rows, None
    )

    with pytest.raises(ValueError, match="synthetic/simulation"):
        indicator_table([_no_history(), wrong, _model_fit(JAN)])


def test_rows_of_another_side_than_their_source_are_refused() -> None:
    wrong = IndicatorSource(
        "synthetic", "simulation", _source("historical", "simulation", JAN).rows, None
    )

    with pytest.raises(ValueError, match="synthetic/simulation"):
        indicator_table([_no_history(), wrong, _model_fit(JAN)])


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(
            lambda: IndicatorSource("model", "model_fit", None, None), id="neither"
        ),
        pytest.param(
            lambda: IndicatorSource(
                "model", "model_fit", _model_fit(JAN).rows, "no_history"
            ),
            id="both",
        ),
    ],
)
def test_a_source_needs_exactly_one_of_rows_and_absent_reason(
    build: Callable[[], IndicatorSource],
) -> None:
    with pytest.raises(ValueError, match="model/model_fit"):
        indicator_table([_no_history(), _simulation(JAN), build()])


def test_the_table_does_not_depend_on_the_order_of_rows_or_sources() -> None:
    sources = [
        _no_history(),
        _simulation(JAN, FEB, SYSTEM, {**JAN, "entity_id": 2, "entity_name": "Two"}),
        _model_fit(JAN, SYSTEM),
    ]
    shuffled = [
        IndicatorSource(
            s.side,
            s.origin,
            None
            if s.rows is None
            else s.rows.sample(fraction=1.0, shuffle=True, seed=20261209),
            s.absent_reason,
        )
        for s in reversed(sources)
    ]

    first = indicator_table(sources)

    assert first.equals(indicator_table(sources))
    assert first.equals(indicator_table(shuffled))
    assert first.height == 3 * 4


def test_the_table_is_sorted_by_the_sort_key_with_nulls_first() -> None:
    table = indicator_table(
        [_no_history(), _simulation(JAN, FEB, SYSTEM), _model_fit(JAN)]
    )

    assert table.equals(table.sort(list(SORT_KEY), nulls_last=False))


@pytest.fixture
def extended_vocabulary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        schema_module,
        "ORIGINS_BY_SIDE",
        {**ORIGINS_BY_SIDE, "synthetic": ("simulation", "training_forward")},
    )
    monkeypatch.setattr(
        schema_module,
        "INDICATOR_UNITS",
        {**INDICATOR_UNITS, "mean": ("m3/s", "MWmed")},
    )


def _extended_sources() -> list[IndicatorSource]:
    return [
        _no_history(),
        _simulation(JAN, FEB, JAN_MWMED),
        _model_fit(JAN),
        _source("synthetic", "training_forward", JAN),
    ]


@pytest.mark.usefixtures("extended_vocabulary")
def test_a_second_origin_on_a_side_and_a_second_unit_are_new_rows_of_the_grid() -> None:
    table = indicator_table(_extended_sources())

    assert table.height == 4 * 3
    assert not table.select(list(SORT_KEY)).is_duplicated().any()
    assert (
        _reasons(table, "synthetic", "training_forward").count("insufficient_sample")
        == 2
    )
    assert _reasons(table, "model", "model_fit").count("no_closed_form") == 2
    assert _reasons(table, "historical", "inflow_history") == ["no_history"] * 3
    assert validate_indicator_table(table) is None


def test_an_origin_the_vocabulary_lacks_is_refused_by_the_validator() -> None:
    with pytest.raises(IndicatorTableError, match="origin not valid"):
        indicator_table(_extended_sources())


@pytest.mark.usefixtures("extended_vocabulary")
def test_a_unit_row_beside_another_unit_of_the_same_key_is_not_a_repeat() -> None:
    table = indicator_table([_no_history(), _simulation(JAN, JAN_MWMED), _model_fit()])

    assert sorted(table["unit"].unique().to_list()) == ["MWmed", "m3/s"]
    assert table.height == 3 * 2
