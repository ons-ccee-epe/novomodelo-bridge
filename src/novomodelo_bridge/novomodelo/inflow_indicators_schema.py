"""Schema of the inflow indicator table, one tidy row per statistic.

A row is keyed by indicator, entity, peer entity, season, lag, side, origin and
unit (:data:`SORT_KEY`). ``value`` is null if and only if ``null_reason`` is
set: a statistic that cannot be computed, such as a correlation over zero
variance, is null with its reason, never zero.

Origin and unit are part of the key. :data:`ORIGINS_BY_SIDE` lists the origins
valid for each side and :data:`INDICATOR_UNITS` the units valid for each
indicator; a kernel writes :func:`kernel_unit`, the first unit of its
indicator. Rows that differ only in origin or only in unit are distinct keys.

Version policy for :data:`SCHEMA_VERSION`: a new value of a vocabulary
(indicator, side, entity type, origin, unit or null reason) or a new
nullable column does NOT bump it. Renaming or dropping a column, changing a
column type, changing the unit or the meaning of an existing value, and
changing :data:`SORT_KEY` do.

This is a pure leaf: it imports polars, pyarrow and the standard library only,
reads no file and writes none.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from types import MappingProxyType

import polars as pl
import pyarrow as pa

SCHEMA_VERSION: int = 1
METADATA_KEY = "novomodelo_bridge.inflow_indicators"

INDICATORS: tuple[str, ...] = (
    "mean",
    "std",
    "skewness",
    "negative_fraction",
    "autocorrelation",
    "spatial_correlation",
    "bus_correlation",
    "dry_spell_frequency",
    "dry_spell_duration_mean",
    "dry_spell_deficit_mean",
    "dry_spell_intensity_mean",
    "dry_spell_censored_fraction",
)
SIDES: tuple[str, ...] = ("historical", "synthetic", "model")
ENTITY_TYPES: tuple[str, ...] = ("hydro", "bus", "system")
NULL_REASONS: tuple[str, ...] = (
    "zero_variance",
    "insufficient_sample",
    "no_closed_form",
    "no_closed_form_lognormal",
    "noise_variance_inflated",
    "nonperiodic_inputs",
    "model_not_stationary",
    "no_history",
    "unsupported_cycle",
    "no_stochastic_export",
    "burn_in_exceeds_horizon",
    "input_unreadable",
)

ORIGINS_BY_SIDE: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "historical": ("inflow_history",),
        "synthetic": ("simulation",),
        "model": ("model_fit",),
    }
)

INDICATOR_UNITS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "mean": ("m3/s",),
        "std": ("m3/s",),
        "skewness": ("1",),
        "negative_fraction": ("1",),
        "autocorrelation": ("1",),
        "spatial_correlation": ("1",),
        "bus_correlation": ("1",),
        "dry_spell_frequency": ("1/cycle",),
        "dry_spell_duration_mean": ("occurrence",),
        "dry_spell_deficit_mean": ("m3/s*occurrence",),
        "dry_spell_intensity_mean": ("m3/s",),
        "dry_spell_censored_fraction": ("1",),
    }
)

INFLOW_INDICATORS_SCHEMA = pl.Schema(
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

INFLOW_INDICATORS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("indicator", pa.string(), nullable=False),
        pa.field("side", pa.string(), nullable=False),
        pa.field("origin", pa.string(), nullable=False),
        pa.field("entity_type", pa.string(), nullable=False),
        pa.field("entity_id", pa.int32(), nullable=True),
        pa.field("entity_name", pa.string(), nullable=False),
        pa.field("peer_entity_id", pa.int32(), nullable=True),
        pa.field("peer_entity_name", pa.string(), nullable=True),
        pa.field("season_id", pa.int32(), nullable=True),
        pa.field("season_label", pa.string(), nullable=True),
        pa.field("lag", pa.int32(), nullable=True),
        pa.field("value", pa.float64(), nullable=True),
        pa.field("sample_size", pa.int64(), nullable=True),
        pa.field("unit", pa.string(), nullable=False),
        pa.field("null_reason", pa.string(), nullable=True),
        pa.field("burn_in_occurrences", pa.int32(), nullable=True),
    ]
)

KERNEL_SCHEMA = pl.Schema(
    {
        name: INFLOW_INDICATORS_SCHEMA[name]
        for name in (
            "indicator",
            "entity_id",
            "peer_entity_id",
            "season_id",
            "lag",
            "value",
            "sample_size",
            "null_reason",
        )
    }
)

SORT_KEY: tuple[str, ...] = (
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


class IndicatorTableError(ValueError):
    """The table breaks a rule of the indicator schema."""


def kernel_unit(indicator: str) -> str:
    """The unit the kernels write for *indicator*.

    Raises:
        KeyError: when *indicator* is not in :data:`INDICATORS`.
    """
    return INDICATOR_UNITS[indicator][0]


def kernel_frame(rows: Iterable[Mapping[str, object]]) -> pl.DataFrame:
    """A frame of exactly :data:`KERNEL_SCHEMA`; a key a row omits is null."""
    return pl.DataFrame(list(rows), schema=KERNEL_SCHEMA)


def _outside_pairs(
    frame: pl.DataFrame, key: str, column: str, allowed: Mapping[str, tuple[str, ...]]
) -> pl.Series:
    inside = pl.any_horizontal(
        (pl.col(key) == k) & pl.col(column).is_in(list(values))
        for k, values in allowed.items()
    )
    return frame.select(~inside.fill_null(False)).to_series()


def _rule_violations(frame: pl.DataFrame) -> Iterator[tuple[str, pl.Series]]:
    """Each rule with the mask of its offending rows, lazily and in rule order."""
    for column, vocabulary in (
        ("indicator", INDICATORS),
        ("side", SIDES),
        ("entity_type", ENTITY_TYPES),
    ):
        inside = frame[column].is_in(list(vocabulary)).fill_null(False)
        yield f"{column} outside its vocabulary", ~inside
    yield "entity_name must not be null", frame["entity_name"].is_null()
    reason = frame["null_reason"]
    value = frame["value"]
    yield (
        "null_reason outside its vocabulary",
        reason.is_not_null() & ~reason.is_in(list(NULL_REASONS)),
    )
    yield (
        "origin not valid for the side",
        _outside_pairs(frame, "side", "origin", ORIGINS_BY_SIDE),
    )
    yield (
        "unit not valid for the indicator",
        _outside_pairs(frame, "indicator", "unit", INDICATOR_UNITS),
    )
    yield (
        "value is null if and only if null_reason is set",
        value.is_null() == reason.is_null(),
    )
    yield "value must be finite", value.is_not_null() & ~value.is_finite()
    burn_in = frame["burn_in_occurrences"]
    yield (
        "burn_in_occurrences is set only on the synthetic side",
        (burn_in.is_not_null() & (frame["side"] != "synthetic")).fill_null(False),
    )
    yield "burn_in_occurrences must not be negative", (burn_in < 0).fill_null(False)
    yield "sort key repeated", frame.select(list(SORT_KEY)).is_duplicated()
    expected = frame.sort(list(SORT_KEY), nulls_last=False)
    if not frame.equals(expected):
        yield (
            "rows must be sorted by SORT_KEY, nulls first",
            pl.Series(
                [a != b for a, b in zip(frame.iter_rows(), expected.iter_rows())]
            ),
        )


def validate_indicator_table(frame: pl.DataFrame) -> None:
    """Check *frame* against the schema, the vocabularies and the key.

    ``ORIGINS_BY_SIDE`` and ``INDICATOR_UNITS`` are read on each call, so a
    value added to either holds without another change.

    Raises:
        IndicatorTableError: naming the first rule broken and its first row.
    """
    if frame.schema != INFLOW_INDICATORS_SCHEMA:
        actual = ", ".join(f"{name}: {dtype}" for name, dtype in frame.schema.items())
        raise IndicatorTableError(
            f"schema differs from INFLOW_INDICATORS_SCHEMA, got [{actual}]"
        )
    for rule, offending in _rule_violations(frame):
        rows = offending.arg_true()
        if len(rows):
            row = int(rows[0])
            raise IndicatorTableError(f"{rule}: row {row} {frame.row(row, named=True)}")
