"""Tier-1 tests for the inflow indicator table schema and its validator."""

from __future__ import annotations

from collections.abc import Callable
from types import MappingProxyType
from typing import Any

import polars as pl
import pyarrow as pa
import pytest

from novomodelo_bridge.novomodelo import inflow_indicators_schema as schema_module
from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INDICATOR_UNITS,
    INDICATORS,
    INFLOW_INDICATORS_ARROW_SCHEMA,
    INFLOW_INDICATORS_SCHEMA,
    KERNEL_SCHEMA,
    NULL_REASONS,
    ORIGINS_BY_SIDE,
    SORT_KEY,
    IndicatorTableError,
    kernel_frame,
    kernel_unit,
    validate_indicator_table,
)

_LITERAL_SCHEMA = pl.Schema(
    [
        ("indicator", pl.String),
        ("side", pl.String),
        ("origin", pl.String),
        ("entity_type", pl.String),
        ("entity_id", pl.Int32),
        ("entity_name", pl.String),
        ("peer_entity_id", pl.Int32),
        ("peer_entity_name", pl.String),
        ("season_id", pl.Int32),
        ("season_label", pl.String),
        ("lag", pl.Int32),
        ("value", pl.Float64),
        ("sample_size", pl.Int64),
        ("unit", pl.String),
        ("null_reason", pl.String),
        ("burn_in_occurrences", pl.Int32),
    ]
)


def _row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "indicator": "mean",
        "side": "synthetic",
        "origin": "simulation",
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
        "burn_in_occurrences": None,
    }
    return row | overrides


def _table(*rows: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=INFLOW_INDICATORS_SCHEMA)


def _ordered(*rows: dict[str, Any]) -> pl.DataFrame:
    return _table(*rows).sort(list(SORT_KEY), nulls_last=False)


def _conforming_rows() -> list[dict[str, Any]]:
    return [
        _row(),
        _row(
            indicator="std",
            value=None,
            sample_size=1,
            null_reason="zero_variance",
        ),
        _row(
            indicator="skewness",
            entity_type="system",
            entity_id=None,
            entity_name="SIN",
            unit="1",
            value=-0.2,
        ),
    ]


def _conforming() -> pl.DataFrame:
    return _ordered(*_conforming_rows())


def test_indicator_schema_equals_the_literal_in_polars_and_arrow() -> None:
    assert INFLOW_INDICATORS_SCHEMA == _LITERAL_SCHEMA
    from_arrow = pl.from_arrow(INFLOW_INDICATORS_ARROW_SCHEMA.empty_table())
    assert isinstance(from_arrow, pl.DataFrame)
    assert from_arrow.schema == _LITERAL_SCHEMA
    burn_in = INFLOW_INDICATORS_ARROW_SCHEMA.field("burn_in_occurrences")
    assert burn_in.type == pa.int32()
    assert burn_in.nullable
    assert INFLOW_INDICATORS_ARROW_SCHEMA.names[-1] == "burn_in_occurrences"
    assert schema_module.SCHEMA_VERSION == 1


def test_arrow_schema_requires_the_identifying_columns_only() -> None:
    required = {f.name for f in INFLOW_INDICATORS_ARROW_SCHEMA if not f.nullable}
    assert required == {
        "indicator",
        "side",
        "origin",
        "entity_type",
        "entity_name",
        "unit",
    }


def test_sort_key_is_the_literal_tuple() -> None:
    assert SORT_KEY == (
        "indicator",
        "entity_type",
        "entity_id",
        "peer_entity_id",
        "season_id",
        "lag",
        "side",
        "origin",
        "unit",
    )


def test_vocabulary_spot_values() -> None:
    assert "input_unreadable" in NULL_REASONS
    assert ORIGINS_BY_SIDE["synthetic"] == ("simulation",)
    assert kernel_unit("dry_spell_frequency") == "1/cycle"


def test_every_indicator_has_units_and_the_kernel_unit_is_the_first() -> None:
    assert set(INDICATOR_UNITS) == set(INDICATORS)
    for indicator in INDICATORS:
        assert kernel_unit(indicator) == INDICATOR_UNITS[indicator][0]
    assert kernel_unit("mean") == "m3/s"


def test_kernel_unit_rejects_an_indicator_outside_the_vocabulary() -> None:
    with pytest.raises(KeyError):
        kernel_unit("kurtosis")


def test_vocabulary_mappings_are_read_only_proxies() -> None:
    assert isinstance(ORIGINS_BY_SIDE, MappingProxyType)
    assert isinstance(INDICATOR_UNITS, MappingProxyType)


def test_kernel_schema_takes_its_types_from_the_table_schema() -> None:
    assert list(KERNEL_SCHEMA) == [
        "indicator",
        "entity_id",
        "peer_entity_id",
        "season_id",
        "lag",
        "value",
        "sample_size",
        "null_reason",
    ]
    for name, dtype in KERNEL_SCHEMA.items():
        assert INFLOW_INDICATORS_SCHEMA[name] == dtype


def test_kernel_frame_without_rows_has_the_kernel_schema() -> None:
    frame = kernel_frame([])
    assert frame.height == 0
    assert frame.schema == KERNEL_SCHEMA


def test_kernel_frame_turns_a_missing_key_into_null() -> None:
    frame = kernel_frame(
        [
            {
                "indicator": "mean",
                "entity_id": 1,
                "season_id": 0,
                "value": 2.5,
                "sample_size": 10,
            }
        ]
    )
    assert frame.schema == KERNEL_SCHEMA
    assert frame["lag"].to_list() == [None]
    assert frame["null_reason"].to_list() == [None]


def test_kernel_frame_keeps_the_dtype_of_an_all_null_column() -> None:
    frame = kernel_frame([{"indicator": "mean", "season_id": 0}])
    assert frame.schema == KERNEL_SCHEMA


def test_validator_accepts_a_conforming_table() -> None:
    frame = _conforming()
    assert frame.height == 3
    assert validate_indicator_table(frame) is None


def test_validator_accepts_an_empty_table() -> None:
    assert validate_indicator_table(_table()) is None


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda f: f.drop("lag"), id="missing-column"),
        pytest.param(lambda f: f.select(reversed(f.columns)), id="column-order"),
        pytest.param(
            lambda f: f.with_columns(pl.col("entity_id").cast(pl.Int64)),
            id="column-type",
        ),
        pytest.param(lambda f: f.with_columns(extra=pl.lit(1)), id="extra-column"),
    ],
)
def test_validator_rejects_columns_and_types_that_differ_from_the_schema(
    mutate: Callable[[pl.DataFrame], pl.DataFrame],
) -> None:
    with pytest.raises(IndicatorTableError, match="schema"):
        validate_indicator_table(mutate(_conforming()))


@pytest.mark.parametrize(
    ("column", "bad"),
    [
        ("indicator", "kurtosis"),
        ("side", "observed"),
        ("entity_type", "thermal"),
        ("null_reason", "unknown_reason"),
    ],
)
def test_validator_rejects_a_value_outside_the_vocabulary(
    column: str, bad: str
) -> None:
    frame = _table(_row(value=None, null_reason="zero_variance")).with_columns(
        pl.lit(bad).alias(column)
    )
    with pytest.raises(IndicatorTableError, match=column):
        validate_indicator_table(frame)


def test_validator_rejects_a_null_in_a_vocabulary_column() -> None:
    frame = _table(_row(side=None))
    with pytest.raises(IndicatorTableError, match="side"):
        validate_indicator_table(frame)


def test_validator_rejects_a_null_entity_name_and_names_its_row() -> None:
    rows = [_row(season_id=season) for season in range(4)]
    assert validate_indicator_table(_ordered(*rows)) is None
    rows[3] = _row(season_id=3, entity_name=None)
    with pytest.raises(IndicatorTableError, match="entity_name must not be null") as e:
        validate_indicator_table(_ordered(*rows))
    assert "row 3" in str(e.value)


def test_validator_accepts_a_null_reason_from_the_vocabulary() -> None:
    rows = [_row(value=None, null_reason=reason) for reason in NULL_REASONS]
    rows = [r | {"season_id": i} for i, r in enumerate(rows)]
    assert validate_indicator_table(_ordered(*rows)) is None


def test_validator_rejects_a_null_value_without_a_reason() -> None:
    with pytest.raises(IndicatorTableError, match="null_reason"):
        validate_indicator_table(_ordered(_row(value=None)))


def test_validator_rejects_a_value_beside_a_reason() -> None:
    with pytest.raises(IndicatorTableError, match="null_reason"):
        validate_indicator_table(_ordered(_row(value=0.0, null_reason="zero_variance")))


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_validator_rejects_a_value_that_is_not_finite(bad: float) -> None:
    with pytest.raises(IndicatorTableError, match="finite"):
        validate_indicator_table(_ordered(_row(value=bad)))


def test_validator_rejects_a_unit_the_indicator_does_not_carry() -> None:
    frame = _ordered(_row(indicator="skewness", unit="m3/s"))
    with pytest.raises(IndicatorTableError, match="unit"):
        validate_indicator_table(frame)


def test_validator_accepts_the_unit_the_indicator_carries() -> None:
    frame = _ordered(_row(indicator="skewness", unit="1"))
    assert validate_indicator_table(frame) is None


def test_validator_rejects_an_origin_the_side_does_not_carry() -> None:
    frame = _ordered(_row(side="model", origin="simulation"))
    with pytest.raises(IndicatorTableError, match="origin"):
        validate_indicator_table(frame)


def test_validator_accepts_the_origin_the_side_carries() -> None:
    frame = _ordered(_row(side="model", origin="model_fit"))
    assert validate_indicator_table(frame) is None


def test_the_burn_in_column_is_synthetic_only_and_not_negative() -> None:
    historical = _row(side="historical", origin="inflow_history")
    synthetic = _row()
    model = _row(side="model", origin="model_fit")
    assert (
        validate_indicator_table(
            _ordered(historical, synthetic | {"burn_in_occurrences": 12}, model)
        )
        is None
    )
    with pytest.raises(IndicatorTableError, match="only on the synthetic side"):
        validate_indicator_table(
            _ordered(historical | {"burn_in_occurrences": 12}, synthetic, model)
        )
    with pytest.raises(IndicatorTableError, match="only on the synthetic side"):
        validate_indicator_table(
            _ordered(historical, synthetic, model | {"burn_in_occurrences": 0})
        )
    with pytest.raises(IndicatorTableError, match="must not be negative"):
        validate_indicator_table(
            _ordered(historical, synthetic | {"burn_in_occurrences": -12}, model)
        )


def test_validator_rejects_a_repeated_sort_key() -> None:
    frame = _ordered(*_conforming_rows(), _row())
    with pytest.raises(IndicatorTableError, match="repeated"):
        validate_indicator_table(frame)


def test_validator_treats_null_key_parts_as_equal_when_checking_repeats() -> None:
    frame = _ordered(_row(entity_id=None), _row(entity_id=None, value=3.0))
    with pytest.raises(IndicatorTableError, match="repeated"):
        validate_indicator_table(frame)


def test_validator_rejects_rows_out_of_order() -> None:
    frame = _conforming().reverse()
    with pytest.raises(IndicatorTableError, match="sorted"):
        validate_indicator_table(frame)


def test_validator_names_the_first_offending_row() -> None:
    frame = _ordered(
        _row(season_id=0),
        _row(season_id=1),
        _row(season_id=2, indicator="skewness", unit="m3/s"),
    )
    with pytest.raises(IndicatorTableError, match="row 2"):
        validate_indicator_table(frame)


def test_validator_wants_null_keys_first() -> None:
    nulls_first = _table(
        _row(indicator="spatial_correlation", unit="1", peer_entity_id=None),
        _row(indicator="spatial_correlation", unit="1", peer_entity_id=2),
    )
    assert validate_indicator_table(nulls_first) is None
    with pytest.raises(IndicatorTableError, match="sorted"):
        validate_indicator_table(nulls_first.reverse())


def test_error_is_a_value_error() -> None:
    assert issubclass(IndicatorTableError, ValueError)


def _two_origin_two_unit_table() -> pl.DataFrame:
    return _ordered(
        _row(origin="simulation"),
        _row(origin="training_forward"),
        _row(season_id=1, unit="m3/s"),
        _row(season_id=1, unit="MWmed"),
    )


def test_extended_vocabulary_makes_origin_and_unit_part_of_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    assert validate_indicator_table(_two_origin_two_unit_table()) is None


def test_unextended_vocabulary_rejects_the_table_by_vocabulary_not_by_key() -> None:
    with pytest.raises(IndicatorTableError, match="origin not valid") as caught:
        validate_indicator_table(_two_origin_two_unit_table())
    assert "repeated" not in str(caught.value)


def test_module_docstring_states_the_version_policy() -> None:
    doc = schema_module.__doc__ or ""
    assert "SCHEMA_VERSION" in doc
    assert "vocabulary" in doc
    assert "nullable column" in doc
    assert schema_module.SCHEMA_VERSION == 1
    assert schema_module.METADATA_KEY == "novomodelo_bridge.inflow_indicators"
