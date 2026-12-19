"""The inflow indicator table assembled from the rows of each side.

- :func:`label_indicator_rows` widens kernel rows to the full table schema.
- :func:`indicator_table` completes the sides into one grid, a row per source
  for every key any source produced.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import polars as pl

from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INDICATOR_UNITS,
    INFLOW_INDICATORS_SCHEMA,
    NULL_REASONS,
    ORIGINS_BY_SIDE,
    SIDES,
    SORT_KEY,
    kernel_unit,
    validate_indicator_table,
)

_SYSTEM_NAME = "system"
_GRID_KEY = (
    "indicator",
    "entity_type",
    "entity_id",
    "entity_name",
    "peer_entity_id",
    "peer_entity_name",
    "season_id",
    "season_label",
    "lag",
    "unit",
)
_FOUND = "_found"
SYSTEM_GROUP_ID = 0


@dataclasses.dataclass(frozen=True)
class IndicatorContext:
    """What the rows of a side need beyond the scenario sets."""

    hydro_names: Mapping[int, str]
    bus_names: Mapping[int, str]
    season_labels: Mapping[int, str]
    #: Plant id to bus id; a plant it omits joins the system series only.
    hydro_bus: Mapping[int, int]
    #: Plants of the bus and system series: those present on every side compared.
    aggregate_ids: frozenset[int]
    max_lag: int
    #: Occurrences per historical window; ``None`` takes the whole record as one.
    dry_spell_window: int | None
    #: Season of the first compared synthetic occurrence, where the windows start.
    dry_spell_start_season: int
    #: Window by entity type and id, in occurrences or ``None`` for the whole
    #: record; an entity it omits takes ``dry_spell_window``.
    dry_spell_entity_windows: Mapping[str, Mapping[int, int | None]] = (
        dataclasses.field(default_factory=dict)
    )


def label_indicator_rows(
    rows: pl.DataFrame,
    side: str,
    origin: str,
    entity_type: str,
    context: IndicatorContext,
) -> pl.DataFrame:
    """Kernel *rows* of one level widened to the indicator table schema.

    *origin* is given, never derived from *side*: it is the origin of the set the
    rows were computed from. Entity and peer names come from the *context* names
    of *entity_type*, season labels from its ``season_labels``, each falling back
    to ``str(id)``; the system level has a null ``entity_id`` and the name
    ``system``. The unit is :func:`kernel_unit`. Rows keep their order and are
    neither sorted nor validated.

    Raises:
        ValueError: when *origin* is not one of ``ORIGINS_BY_SIDE[side]``.
    """
    allowed = ORIGINS_BY_SIDE.get(side, ())
    if origin not in allowed:
        raise ValueError(
            f"origin {origin!r} is not valid for side {side!r}, "
            f"expected one of {allowed}"
        )
    names = {"hydro": context.hydro_names, "bus": context.bus_names}.get(
        entity_type, {}
    )
    units = {indicator: kernel_unit(indicator) for indicator in INDICATOR_UNITS}
    is_system = entity_type == "system"
    entity_id = pl.lit(None, dtype=pl.Int32) if is_system else pl.col("entity_id")
    entity_name = (
        pl.lit(_SYSTEM_NAME, dtype=pl.String)
        if is_system
        else _labels(rows["entity_id"], names)
    )
    return rows.with_columns(
        pl.lit(side, dtype=pl.String).alias("side"),
        pl.lit(origin, dtype=pl.String).alias("origin"),
        pl.lit(entity_type, dtype=pl.String).alias("entity_type"),
        entity_id.alias("entity_id"),
        entity_name.alias("entity_name"),
        _labels(rows["peer_entity_id"], names).alias("peer_entity_name"),
        _labels(rows["season_id"], context.season_labels).alias("season_label"),
        pl.col("indicator").replace_strict(units, return_dtype=pl.String).alias("unit"),
        pl.lit(None, dtype=pl.Int32).alias("burn_in_occurrences"),
    ).select(list(INFLOW_INDICATORS_SCHEMA))


@dataclasses.dataclass(frozen=True)
class IndicatorSource:
    """The rows of one (side, origin) pair, or the reason it has none.

    Exactly one of *rows* and *absent_reason* is given; *rows* is in the
    indicator table schema and holds this source's side and origin only.
    """

    side: str
    origin: str
    rows: pl.DataFrame | None
    absent_reason: str | None


def indicator_table(sources: Sequence[IndicatorSource]) -> pl.DataFrame:
    """The sources joined into one complete grid, sorted and validated.

    The key is every column of the indicator table that identifies a statistic
    except side and origin: the union of the keys of all present sources. Each
    source has a row for each key: its own, or else a null row with
    ``sample_size`` null and ``null_reason`` of the source's ``absent_reason``
    when it is absent, ``no_closed_form`` when it is a present ``model``
    source, ``insufficient_sample`` when it is any other present source. A
    reader never meets a missing row for a key another source produced.

    Raises:
        ValueError: naming the side and origin, when a source holds both or
            neither of ``rows`` and ``absent_reason``, repeats a (side, origin)
            pair, holds a row of another side or origin, or has an
            ``absent_reason`` outside ``NULL_REASONS``; or when a side of
            ``SIDES`` has no source. ``IndicatorTableError`` propagates.
    """
    _check_sources(sources)
    present = [source.rows for source in sources if source.rows is not None]
    found = (
        pl.concat(present) if present else pl.DataFrame(schema=INFLOW_INDICATORS_SCHEMA)
    ).with_columns(pl.lit(True).alias(_FOUND))
    roster = pl.DataFrame(
        {
            "side": [source.side for source in sources],
            "origin": [source.origin for source in sources],
            "absent_reason": [source.absent_reason for source in sources],
        },
        schema={"side": pl.String, "origin": pl.String, "absent_reason": pl.String},
    )
    table = (
        found.select(_GRID_KEY)
        .unique()
        .join(roster, how="cross")
        .join(found, on=[*_GRID_KEY, "side", "origin"], how="left", nulls_equal=True)
        .with_columns(
            pl.when(pl.col(_FOUND).is_not_null())
            .then(pl.col("null_reason"))
            .when(pl.col("absent_reason").is_not_null())
            .then(pl.col("absent_reason"))
            .when(pl.col("side") == "model")
            .then(pl.lit("no_closed_form"))
            .otherwise(pl.lit("insufficient_sample"))
            .alias("null_reason")
        )
        .select(list(INFLOW_INDICATORS_SCHEMA))
        .sort(list(SORT_KEY), nulls_last=False)
    )
    validate_indicator_table(table)
    return table


def _check_sources(sources: Sequence[IndicatorSource]) -> None:
    """Raise ``ValueError`` for the first source that breaks an input rule."""
    seen: set[tuple[str, str]] = set()
    for source in sources:
        name = f"source {source.side}/{source.origin}"
        if (source.rows is None) == (source.absent_reason is None):
            raise ValueError(
                f"{name}: exactly one of rows and absent_reason must be given"
            )
        if (
            source.absent_reason is not None
            and source.absent_reason not in NULL_REASONS
        ):
            raise ValueError(
                f"{name}: absent_reason {source.absent_reason!r} is not one of "
                f"{NULL_REASONS}"
            )
        if (source.side, source.origin) in seen:
            raise ValueError(f"{name}: repeated, a side and origin pair is one source")
        seen.add((source.side, source.origin))
        if (
            source.rows is not None
            and source.rows.filter(
                ~(
                    (pl.col("side") == source.side)
                    & (pl.col("origin") == source.origin)
                ).fill_null(False)
            ).height
        ):
            raise ValueError(f"{name}: rows hold another side or origin")
    for side in SIDES:
        if not any(source.side == side for source in sources):
            raise ValueError(f"side {side!r} has no source, present or absent")


def _labels(ids: pl.Series, names: Mapping[int, str]) -> pl.Series:
    """The name of each id, ``str(id)`` for one *names* lacks, null for a null id."""
    as_text = ids.cast(pl.String)
    if not names:
        return as_text
    return ids.replace_strict(names, default=as_text, return_dtype=pl.String)
