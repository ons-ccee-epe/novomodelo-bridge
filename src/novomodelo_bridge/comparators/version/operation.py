"""Operation rows of a version comparison: hydro plants, thermal plants, buses,
lines and system spillage.

Each side's values come from the readers' native-unit frames, so two identical
runs differ by exactly zero; nothing is converted or rounded. The hydro frame
folds the evaporation and withdrawal slacks into realized flows and derives the
productivity with ``novomodelo.hydro_derived``, as the track comparators do.
The functions emit no Diagnostic of their own: those of the readers reach the
enclosing sink tagged with the side.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import polars as pl

from novomodelo_bridge.comparators.code_alignment import (
    COMPARED,
    REFERENCE,
    LineAlignment,
)
from novomodelo_bridge.comparators.model import (
    ResultComparison,
    SideValue,
    line_side_values,
    side_values,
    unmatched_values,
)
from novomodelo_bridge.comparators.version.alignment import (
    AlignedPair,
    SideAlignment,
)
from novomodelo_bridge.comparators.version.availability import SectionAvailability
from novomodelo_bridge.comparators.version.requirements import (
    BUS,
    BUS_NET_IMPORT,
    HYDRO,
    HYDRO_BOUNDS,
    LINE,
    SYSTEM_SPILLAGE,
    THERMAL,
)
from novomodelo_bridge.comparators.version.rows import paired_stage_rows
from novomodelo_bridge.comparators.version.sides import SideInputs, side_tagged
from novomodelo_bridge.novomodelo.hydro_derived import (
    MIN_TURBINED_M3S,
    with_realized_slack_flows,
)
from novomodelo_bridge.novomodelo.readers import (
    read_novomodelo_bus_means,
    read_novomodelo_hydro_means,
    read_novomodelo_hydro_total_flows,
    read_novomodelo_hydro_withdrawal,
    read_novomodelo_line_means,
    read_novomodelo_spillage_energy,
    read_novomodelo_thermal_means,
)

ROW_GROUPS: tuple[str, ...] = (
    "hydro",
    "thermal",
    "bus",
    "line",
    "system_spillage",
)

_KEYS = ["entity_id", "stage_id"]

_SPILLAGE_COLUMNS = {
    "total_mw": "spill_energy_total_mw",
    "reservoir_mw": "spill_energy_reservoir_mw",
    "rorov_mw": "spill_energy_rorov_mw",
}


def _only(section: SectionAvailability, variable: str) -> tuple[str, ...]:
    return (variable,) if variable in section.variables else ()


def operation_variables(
    sections: Mapping[str, SectionAvailability],
) -> dict[str, tuple[str, ...]]:
    """The cleared variables of each entity type in :data:`ROW_GROUPS` order.

    An entity type without a cleared variable is left out. ``withdrawal_m3s``
    joins the hydro variables and ``net_import_mw`` the bus variables only when
    their own section cleared them.
    """
    cleared = {
        "hydro": (
            *sections[HYDRO].variables,
            *_only(sections[HYDRO_BOUNDS], "withdrawal_m3s"),
        ),
        "thermal": sections[THERMAL].variables,
        "bus": (
            *sections[BUS].variables,
            *_only(sections[BUS_NET_IMPORT], "net_import_mw"),
        ),
        "line": sections[LINE].variables,
        "system_spillage": sections[SYSTEM_SPILLAGE].variables,
    }
    return {group: variables for group, variables in cleared.items() if variables}


def _keyed(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(pl.col(key).cast(pl.Int64) for key in _KEYS)


def _hydro_frame(output_dir: Path, variables: Sequence[str]) -> pl.DataFrame:
    frame = _keyed(read_novomodelo_hydro_means(output_dir))
    if "total_inflow_m3s" in variables:
        total_flows = read_novomodelo_hydro_total_flows(output_dir, frame)
        frame = frame.join(_keyed(total_flows), on=_KEYS, how="left")
    if "withdrawal_m3s" in variables:
        withdrawal = read_novomodelo_hydro_withdrawal(output_dir)
        frame = frame.join(_keyed(withdrawal), on=_KEYS, how="left")
    productivity = (
        pl.when(pl.col("turbined_m3s") > MIN_TURBINED_M3S)
        .then(pl.col("generation_mw") / pl.col("turbined_m3s"))
        .alias("productivity_mw_per_m3s")
    )
    return with_realized_slack_flows(frame).with_columns(productivity)


def _spillage_frame(output_dir: Path) -> pl.DataFrame:
    return (
        read_novomodelo_spillage_energy(output_dir)
        .rename(_SPILLAGE_COLUMNS)
        .with_columns(pl.lit(0, dtype=pl.Int64).alias("entity_id"))
    )


def read_operation_frames(
    side: SideInputs, variables: Mapping[str, Sequence[str]]
) -> dict[str, pl.DataFrame]:
    """One frame of *side* per entity type that is a key of *variables*.

    Each holds ``entity_id``, ``stage_id`` and a column per variable of its type,
    in the readers' native units; the hydro frame also holds the realized
    ``evaporation_m3s`` and ``productivity_mw_per_m3s``. No reader runs for an
    entity type outside *variables*, so a section that is unavailable never
    reaches its reader's warning; the bus frame reads ``system/lines.json`` only
    when ``net_import_mw`` is among its variables, and holds it null otherwise.
    Reader failures propagate unchanged.
    """
    output_dir = side.output_dir
    frames: dict[str, pl.DataFrame] = {}
    with side_tagged(side.side):
        if "hydro" in variables:
            frames["hydro"] = _hydro_frame(output_dir, variables["hydro"])
        if "thermal" in variables:
            frames["thermal"] = read_novomodelo_thermal_means(output_dir)
        if "bus" in variables:
            frames["bus"] = read_novomodelo_bus_means(
                output_dir, include_net_import="net_import_mw" in variables["bus"]
            )
        if "line" in variables:
            frames["line"] = read_novomodelo_line_means(output_dir)
        if "system_spillage" in variables:
            frames["system_spillage"] = _spillage_frame(output_dir)
    return frames


def _baseline_line_frame(frame: pl.DataFrame, lines: LineAlignment) -> pl.DataFrame:
    """*frame* with ``net_flow_mw`` negated on each line the candidate runs the
    other way round.

    ``net_flow_mw`` is positive from the source bus to the target bus, so the
    baseline follows the candidate's direction.
    """
    reversed_ids = [pair.reference.code for pair in lines.pairs if pair.reversed]
    return frame.with_columns(
        pl.when(pl.col("entity_id").is_in(reversed_ids))
        .then(-pl.col("net_flow_mw"))
        .otherwise(pl.col("net_flow_mw"))
    )


def operation_rows(
    baseline_frames: Mapping[str, pl.DataFrame],
    candidate_frames: Mapping[str, pl.DataFrame],
    alignment: SideAlignment,
    variables: Mapping[str, Sequence[str]],
    stages: Collection[int],
) -> list[ResultComparison]:
    """The comparison rows of every entity type that *variables* and both frame
    mappings hold, in :data:`ROW_GROUPS` order and then the order of
    :func:`~novomodelo_bridge.comparators.version.rows.paired_stage_rows`.

    Hydro, thermal, bus and line rows are the pairs of *alignment*, and a type it
    did not align builds nothing; system spillage is the single pair ``SIN``, id 0
    on both sides. The baseline flow of a line the two cases define in opposite
    directions is negated first. *stages* are the stages both sides hold.
    """
    rows: list[ResultComparison] = []
    for entity_type in ROW_GROUPS:
        if any(
            entity_type not in held
            for held in (variables, baseline_frames, candidate_frames)
        ):
            continue
        pairs = (
            (AlignedPair("SIN", 0, 0),)
            if entity_type == "system_spillage"
            else alignment.pairs(entity_type)
        )
        if pairs is None:
            continue
        baseline_frame = baseline_frames[entity_type]
        if entity_type == "line" and alignment.lines is not None:
            baseline_frame = _baseline_line_frame(baseline_frame, alignment.lines)
        rows += paired_stage_rows(
            entity_type,
            baseline_frame,
            candidate_frames[entity_type],
            pairs,
            variables[entity_type],
            stages,
        )
    return rows


def _values(
    frame: pl.DataFrame, variables: Sequence[str], stages: Collection[int]
) -> dict[tuple[int, int, str], float]:
    """The finite values of *frame* at *stages*, by ``(entity_id, stage_id,
    variable)``."""
    rows = frame.filter(pl.col("stage_id").is_in(list(stages)))
    return {
        (row["entity_id"], row["stage_id"], variable): row[variable]
        for row in rows.iter_rows(named=True)
        for variable in variables
        if row[variable] is not None and math.isfinite(row[variable])
    }


def one_sided_values(
    baseline_frames: Mapping[str, pl.DataFrame],
    candidate_frames: Mapping[str, pl.DataFrame],
    alignment: SideAlignment,
    variables: Mapping[str, Sequence[str]],
    stages: Collection[int],
) -> tuple[list[SideValue], list[SideValue]]:
    """What the sides hold at *stages* that no row compares: the values of the
    entities only one side has, and the values of a paired plant or bus that the
    other side lacks.

    A line only the baseline has keeps the baseline's own direction.
    """
    lone: list[SideValue] = []
    unmatched: list[SideValue] = []
    for entity_type, entities in (
        ("hydro", alignment.hydros),
        ("thermal", alignment.thermals),
        ("bus", alignment.buses),
    ):
        if entities is None or entity_type not in variables:
            continue
        reference, compared = (
            _values(frames[entity_type], variables[entity_type], stages)
            for frames in (baseline_frames, candidate_frames)
        )
        lone += side_values(
            entity_type, entities.only_in_reference, reference, REFERENCE
        )
        lone += side_values(entity_type, entities.only_in_compared, compared, COMPARED)
        labels = {pair.code: pair.label for pair in entities.pairs}
        unmatched += unmatched_values(entity_type, labels, reference, compared)
    if alignment.lines is not None and "line" in variables:
        reference_flows, compared_flows = (
            {
                (line_id, stage): flow
                for (line_id, stage, _), flow in _values(
                    frames["line"], variables["line"], stages
                ).items()
            }
            for frames in (baseline_frames, candidate_frames)
        )
        lone += line_side_values(alignment.lines, reference_flows, compared_flows)
    return lone, unmatched
