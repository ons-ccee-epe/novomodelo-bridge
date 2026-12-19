"""Which row of ``simulation/hydros`` or ``simulation/thermals`` holds a value.

Until 0.23 every block row held every value. From 0.24.0 an entity has a stage
row (null ``block_id``) ahead of its block rows, holding the values that exist
once per stage. Storages and stored energies are on the stage row always and on
the block rows of a chronological stage. Water value and evaporation are on the
stage row of a parallel stage and on the block rows of a chronological one.
Values the stage row does not hold stay on the block rows.

One rule reads both layouts, deciding by which rows hold the value and never by
version: the stage row when it holds the value, otherwise the first block
(:data:`FIRST_BLOCK`), the last block (:data:`LAST_BLOCK`), any block
(:data:`ANY_BLOCK`) or, for every other column, the mean over the blocks
weighted by their hours.
"""

from __future__ import annotations

import polars as pl

#: Initial states of a stage, taken from the first block when the stage row lacks them.
FIRST_BLOCK = (
    "storage_initial_hm3",
    "stored_energy_initial_mwh",
    "stored_energy_initial_mw",
)
#: Final states of a stage, taken from the last block when the stage row lacks them.
LAST_BLOCK = (
    "storage_final_hm3",
    "stored_energy_final_mwh",
    "stored_energy_final_mw",
)
#: Stage values that every block row repeated before 0.24.0.
ANY_BLOCK = (
    "incremental_inflow_m3s",
    "equivalent_productivity_mw_per_m3s",
    "accumulated_productivity_mw_per_m3s",
    "integrated_equivalent_productivity_mw_per_m3s",
    "integrated_accumulated_productivity_mw_per_m3s",
    "incremental_inflow_energy_mw",
    "storage_binding_code",
    "operative_state_code",
    "storage_violation_below_hm3",
    "filling_target_violation_hm3",
    "inflow_nonnegativity_slack_m3s",
    "water_withdrawal_violation_pos_m3s",
    "water_withdrawal_violation_neg_m3s",
)

_HOURS = "_block_hours"
_BLOCK = pl.col("block_id")


def stage_level_rows(
    rows: pl.LazyFrame,
    entity: str,
    columns: list[str],
    block_hours: pl.DataFrame | None = None,
) -> pl.LazyFrame:
    """One row per (``scenario_id``, ``stage_id``, *entity*) with each of *columns*.

    A column takes the value of the stage row when that row holds one, in both
    layouts alike. Otherwise it follows :data:`FIRST_BLOCK`, :data:`LAST_BLOCK` and
    :data:`ANY_BLOCK`, and any other column is the mean over the blocks that hold
    it, weighted by the hours of *block_hours* (``stage_id``, ``block_id``,
    ``hours``). Without *block_hours* that mean is the first block that holds
    the value, and a block without hours is left out of the mean. An entity with
    no value on any row gets null.

    A column that a reader attaches to the rows must be null outside its class:
    a 0.0 on the stage row would be taken as the stage value. A column the rows
    lack raises :class:`polars.exceptions.ColumnNotFoundError`.
    """
    keys = ["scenario_id", "stage_id", entity]
    if block_hours is not None:
        rows = rows.join(
            _hours_of(rows, block_hours), on=["stage_id", "block_id"], how="left"
        )
    resolved = [_resolve(column, block_hours is not None) for column in columns]
    return rows.sort("block_id").group_by(keys).agg(resolved).sort(keys)


def with_stage_values(
    rows: pl.LazyFrame, entity: str, columns: list[str]
) -> pl.LazyFrame:
    """The block rows of *rows*, each null value of *columns* filled from the
    stage row of the same (``scenario_id``, ``stage_id``, *entity*).

    A value a block row holds is kept. Rows of a file without stage rows come
    back unchanged. A column the rows lack raises
    :class:`polars.exceptions.ColumnNotFoundError`.
    """
    keys = ["scenario_id", "stage_id", entity]
    stage_names = {column: f"_stage_{column}" for column in columns}
    stage = rows.filter(_BLOCK.is_null()).select(
        *keys, *(pl.col(c).alias(n) for c, n in stage_names.items())
    )
    return (
        rows.filter(_BLOCK.is_not_null())
        .join(stage, on=keys, how="left", maintain_order="left")
        .with_columns(pl.coalesce(c, n).alias(c) for c, n in stage_names.items())
        .drop(stage_names.values())
    )


def has_stage_rows(rows: pl.LazyFrame) -> bool:
    """Whether any row of *rows* has a null ``block_id``, which only a file of 0.24.0
    or later has. It tells the total inflow in ``inflow_m3s`` of such a file from
    the incremental inflow of an older one."""
    return bool(rows.select(_BLOCK.is_null().any()).collect().item())


def _hours_of(rows: pl.LazyFrame, block_hours: pl.DataFrame) -> pl.LazyFrame:
    schema = rows.collect_schema()
    return block_hours.lazy().select(
        pl.col("stage_id").cast(schema["stage_id"]),
        pl.col("block_id").cast(schema["block_id"]),
        pl.col("hours").alias(_HOURS),
    )


def _held(column: str) -> pl.Expr:
    return pl.col(column).is_not_null() & _BLOCK.is_not_null()


def _resolve(column: str, weighted: bool) -> pl.Expr:
    on_stage_row = pl.col(column).filter(_BLOCK.is_null()).drop_nulls().first()
    on_blocks = pl.col(column).filter(_held(column))
    if column in LAST_BLOCK:
        fallback = on_blocks.last()
    elif column in FIRST_BLOCK or column in ANY_BLOCK or not weighted:
        fallback = on_blocks.first()
    else:
        counted = _held(column) & pl.col(_HOURS).is_not_null()
        fallback = (
            pl.when(counted.any())
            .then(
                (pl.col(column) * pl.col(_HOURS)).filter(counted).sum()
                / pl.col(_HOURS).filter(counted).sum()
            )
            .otherwise(None)
        )
    return pl.coalesce(on_stage_row, fallback).alias(column)
