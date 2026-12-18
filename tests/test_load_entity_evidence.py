"""A DECOMP load declared as a zero-deviation external and the same load read
from ``system/load_series.parquet`` train to the same bounds, cuts and bases.
Every file of ``policy/`` is compared byte for byte, the manifest with its
creation time masked.

The ANDE load of the ``RI`` register, kept apart from the load of its bus, gives
the engine the same load at every bus and block as the two summed into one, to
within a tolerance: the engine adds the loads of a bus, which can move the last bit.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from novomodelo_bridge.core.loads import LoadEntry, load_files
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.pipeline import convert_decomp_case
from novomodelo_bridge.decomp.scenarios import deterministic_external_scenarios
from novomodelo_bridge.decomp.temporal import OperativeStage, hours_weighted
from tests.conftest import requires_novomodelo_python


def _scenario_counts(case: Path) -> list[int]:
    """Columns per stage of the external NCS library, which the external load
    library must match."""
    counts = (
        pq.read_table(case / "scenarios" / "external_ncs_scenarios.parquet")
        .group_by("stage_id")
        .aggregate([("scenario_id", "count_distinct")])
        .sort_by("stage_id")
    )
    return counts["scenario_id_count_distinct"].to_pylist()


def _swap_series_for_external(case: Path) -> None:
    series = pq.read_table(case / "system" / "load_series.parquet")
    stats = pa.table(
        {
            "load_id": series["load_id"],
            "stage_id": series["stage_id"],
            "mean_mw": series["value_mw"],
            "std_mw": pa.array([0.0] * series.num_rows, type=pa.float64()),
        }
    )
    external = deterministic_external_scenarios(
        stats,
        entity_column="load_id",
        value_in="mean_mw",
        value_out="value_mw",
        scenario_counts=_scenario_counts(case),
    )
    pq.write_table(stats, case / "scenarios" / "load_seasonal_stats.parquet")
    pq.write_table(external, case / "scenarios" / "external_load_scenarios.parquet")
    (case / "system" / "load_series.parquet").unlink()
    config = json.loads((case / "config.json").read_text())
    config["training"]["scenario_source"]["load"] = {"scheme": "external"}
    (case / "config.json").write_text(json.dumps(config))


def _convergence_without_times(out: Path) -> pa.Table:
    table = pq.read_table(out / "training" / "convergence.parquet")
    return table.drop_columns(
        [name for name in table.column_names if name.startswith("time_")]
    )


_CREATED_AT = re.compile(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
_MASKED_CREATED_AT = b"0000-00-00T00:00:00Z"


def _policy_bytes(out: Path) -> dict[str, bytes]:
    """Bytes of each file of ``policy/``; the manifest's ``created_at`` is the
    wall-clock time of the run, so it is masked, and it must occur once."""
    root = out / "policy"
    files = {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    manifest, stamps = _CREATED_AT.subn(_MASKED_CREATED_AT, files["manifest.bin"])
    assert stamps == 1
    files["manifest.bin"] = manifest
    return files


@requires_novomodelo_python
def test_a_zero_deviation_external_load_trains_like_the_load_series(
    tmp_path: Path, decomp_mini_deck: Path
) -> None:
    import novomodelo.io
    import novomodelo.run

    series_case = tmp_path / "series"
    convert_decomp_case(decomp_mini_deck, series_case, force=True)
    config = json.loads((series_case / "config.json").read_text())
    config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 3}]
    config["simulation"]["enabled"] = False
    (series_case / "config.json").write_text(json.dumps(config))
    external_case = tmp_path / "external"
    shutil.copytree(series_case, external_case)
    _swap_series_for_external(external_case)

    outputs: dict[str, Path] = {}
    for name, case in (("series", series_case), ("external", external_case)):
        assert novomodelo.io.validate(str(case))["valid"], name
        outputs[name] = tmp_path / f"out-{name}"
        novomodelo.run.run(str(case), output_dir=str(outputs[name]))

    assert _convergence_without_times(outputs["series"]).equals(
        _convergence_without_times(outputs["external"])
    )
    series_policy = _policy_bytes(outputs["series"])
    external_policy = _policy_bytes(outputs["external"])
    assert series_policy
    assert series_policy.keys() == external_policy.keys()
    assert [
        name for name, data in series_policy.items() if data != external_policy[name]
    ] == []


_FIRST_ADDITIONAL_LOAD_ID = 100
_LOAD_TOLERANCE_MW = 1e-9
_BUS_LOAD_KEYS = ["scenario_id", "stage_id", "node_id", "block_id", "bus_id"]


def _read_load_entries(case: Path) -> list[LoadEntry]:
    system = case / "system"
    values: dict[int, dict[int, float]] = {}
    for row in pq.read_table(system / "load_series.parquet").to_pylist():
        values.setdefault(row["load_id"], {})[row["stage_id"]] = row["value_mw"]
    factors: dict[int, dict[int, list[float]]] = {}
    for row in pq.read_table(system / "load_block_factors.parquet").to_pylist():
        by_stage = factors.setdefault(row["load_id"], {})
        by_stage.setdefault(row["stage_id"], []).append(row["factor"])
    declared = json.loads((system / "loads.json").read_text())["loads"]
    return [
        LoadEntry(
            id=load["id"],
            name=load["name"],
            bus_id=load["bus_id"],
            values=values.get(load["id"], {}),
            block_factors=factors.get(load["id"], {}),
        )
        for load in declared
    ]


def _block_loads(entry: LoadEntry, stage: OperativeStage) -> list[float]:
    factors = entry.block_factors.get(stage.index)
    if factors is None:
        return [0.0] * len(stage.block_hours)
    return [entry.values[stage.index] * factor for factor in factors]


def _sum_additional_loads_into_the_bus_load(
    case: Path, calendar: Sequence[OperativeStage]
) -> None:
    """Rewrite the load files of *case* with each additional load summed per block
    into the load of its bus, own load first."""
    entries = _read_load_entries(case)
    own = {
        entry.bus_id: entry for entry in entries if entry.id < _FIRST_ADDITIONAL_LOAD_ID
    }
    additional = [entry for entry in entries if entry.id >= _FIRST_ADDITIONAL_LOAD_ID]
    summed = dict(own)
    for extra in sorted(additional, key=lambda entry: entry.id):
        base = summed[extra.bus_id]
        values: dict[int, float] = {}
        block_factors: dict[int, list[float]] = {}
        for stage in calendar:
            blocks = [
                a + b
                for a, b in zip(
                    _block_loads(base, stage), _block_loads(extra, stage), strict=True
                )
            ]
            values[stage.index] = hours_weighted(blocks, stage)
            if values[stage.index] != 0.0:
                block_factors[stage.index] = [mw / values[stage.index] for mw in blocks]
        summed[extra.bus_id] = LoadEntry(
            base.id, base.name, base.bus_id, values, block_factors
        )
    system = case / "system"
    schema_url = json.loads((system / "loads.json").read_text())["$schema"]
    files = load_files(list(summed.values()), schema_url=schema_url)
    (system / "loads.json").write_text(json.dumps(files.loads))
    pq.write_table(files.series, system / "load_series.parquet")
    assert files.block_factors is not None
    pq.write_table(files.block_factors, system / "load_block_factors.parquet")


def _bus_loads(out: Path) -> pa.Table:
    return pa.concat_tables(
        pq.read_table(path)
        for path in sorted((out / "simulation" / "buses").glob("*/data.parquet"))
    )


@requires_novomodelo_python
def test_the_ande_as_a_load_of_its_own_matches_the_ande_summed_into_the_bus_load(
    tmp_path: Path, decomp_mini_deck: Path, decomp_mini_case: DecompCase
) -> None:
    import novomodelo.io
    import novomodelo.run

    separate_case = tmp_path / "separate"
    convert_decomp_case(decomp_mini_deck, separate_case, force=True)
    config = json.loads((separate_case / "config.json").read_text())
    config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 2}]
    config["simulation"]["enabled"] = True
    (separate_case / "config.json").write_text(json.dumps(config))
    summed_case = tmp_path / "summed"
    shutil.copytree(separate_case, summed_case)
    _sum_additional_loads_into_the_bus_load(summed_case, decomp_mini_case.calendar)

    loads: dict[str, pa.Table] = {}
    for name, case in (("separate", separate_case), ("summed", summed_case)):
        assert novomodelo.io.validate(str(case))["valid"], name
        out = tmp_path / f"out-{name}"
        novomodelo.run.run(str(case), output_dir=str(out))
        loads[name] = _bus_loads(out)

    separate, summed = loads["separate"], loads["summed"]
    assert separate.num_rows > 0
    assert separate.select(_BUS_LOAD_KEYS).equals(summed.select(_BUS_LOAD_KEYS))
    difference = separate["load_mw"].to_numpy() - summed["load_mw"].to_numpy()
    assert np.abs(difference).max() <= _LOAD_TOLERANCE_MW
