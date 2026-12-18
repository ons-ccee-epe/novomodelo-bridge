"""Tests for dessem/exporters/fcf/core/infofcf_assembly.py."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from itertools import product
from pathlib import Path

import polars as pl
import pytest

from novomodelo_bridge.core.diagnostics import collect
from novomodelo_bridge.dessem.exporters.fcf.core.infofcf_assembly import (
    ExpectedGrid,
    GnlBlockValue,
    GnlPlant,
    GnlVariation,
    InfofcfOutcome,
    MissingValues,
    PtoperVariation,
    SimulationGaps,
    assemble_infofcf,
    build_infofcf,
    check_simulation,
    gnl_block_values,
    ptoper_generation,
    submarket_codes,
)
from novomodelo_bridge.dessem.exporters.fcf.core.infofcf_writer import (
    Benfut,
    Durpat,
    Gterf,
    InfofcfContent,
    Sisgnl,
    Tviag,
    read_infofcf,
)
from novomodelo_bridge.dessem.exporters.fcf.core.inputs_reader import (
    BlockInfo,
    BusInfo,
    StageInfo,
)
from novomodelo_bridge.dessem.exporters.fcf.core.mapper import MappingError
from novomodelo_bridge.dessem.exporters.fcf.core.ptoper_writer import (
    Ptoper,
    read_ptoper,
    render_ptoper,
)
from novomodelo_bridge.novomodelo.readers import (
    SimulationRun,
    read_novomodelo_simulation_run,
)
from novomodelo_bridge.novomodelo.scenario_weights import UNIFORM, ScenarioWeights
from tests.novomodelo_output_builders import (
    write_corrupt_sim_parquet,
    write_infofcf_simulation,
    write_sim_entity_partition,
)

_BUSES = "output/simulation/buses"
_THERMALS = "output/simulation/thermals"
_GNL = 7
_GRID = ExpectedGrid(
    stage_blocks=((0, (0, 1)), (1, (0, 1))),
    bus_ids=(1, 2),
    gnl_thermal_ids=(_GNL,),
)
_RUN = SimulationRun("complete", 0, (0, 1))
_BUS_SCHEMA = pl.Schema(
    {
        "scenario_id": pl.Int64,
        "stage_id": pl.Int64,
        "block_id": pl.Int64,
        "bus_id": pl.Int64,
        "spot_price": pl.Float64,
    }
)
_THERMAL_SCHEMA = pl.Schema(
    {
        "scenario_id": pl.Int64,
        "stage_id": pl.Int64,
        "block_id": pl.Int64,
        "thermal_id": pl.Int64,
        "generation_mw": pl.Float64,
    }
)

_Row = tuple[int, int, int, int, float | None]

# Scenario 1 rows each defect drops, by (stage, block, entity id).
_DROPS: dict[str, Callable[[int, int, int], bool]] = {
    "scenario": lambda stage, block, entity: True,
    "stage": lambda stage, block, entity: stage == 1,
    "bus": lambda stage, block, entity: entity == 2,
    "block": lambda stage, block, entity: block == 1,
    "plant": lambda stage, block, entity: entity == _GNL,
    "first_stage": lambda stage, block, entity: entity == _GNL and stage == 0,
}
# The one scenario 1 value each defect replaces: (entity id, stage, block, value).
_BLANKS: dict[str, tuple[int, int, int, float | None]] = {
    "null": (1, 0, 1, None),
    "nan": (_GNL, 1, 0, math.nan),
}


def _frames(defect: str | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Bus prices and GNL generation over `_GRID` and `_RUN`, with *defect* injected.

    GNL generation has rows at every stage, as the reader returns them.
    """
    drop = _DROPS.get(defect or "", lambda stage, block, entity: False)
    blank = _BLANKS.get(defect or "")
    bus_rows: list[_Row] = []
    gnl_rows: list[_Row] = []
    for scenario, stage, block in product((0, 1), (0, 1), (0, 1)):
        for entity, rows, value in (
            (1, bus_rows, 101.0),
            (2, bus_rows, 102.0),
            (_GNL, gnl_rows, 50.0),
        ):
            if scenario == 1 and drop(stage, block, entity):
                continue
            if scenario == 1 and blank and blank[:3] == (entity, stage, block):
                value = blank[3]
            rows.append((scenario, stage, block, entity, value))
    return (
        pl.DataFrame(bus_rows, schema=_BUS_SCHEMA, orient="row"),
        pl.DataFrame(gnl_rows, schema=_THERMAL_SCHEMA, orient="row"),
    )


def _bus(bus: int, stage: int, block: int) -> MissingValues:
    return MissingValues(_BUSES, bus, stage, block, (1,))


def _gnl(stage: int, block: int) -> MissingValues:
    return MissingValues(_THERMALS, _GNL, stage, block, (1,))


_EXPECTED_MISSING: dict[str, list[MissingValues]] = {
    "scenario": [
        _bus(bus, stage, block) for bus, stage, block in product((1, 2), (0, 1), (0, 1))
    ]
    + [_gnl(stage, block) for stage, block in product((0, 1), (0, 1))],
    "stage": [_bus(bus, 1, block) for bus, block in product((1, 2), (0, 1))]
    + [_gnl(1, 0), _gnl(1, 1)],
    "bus": [_bus(2, stage, block) for stage, block in product((0, 1), (0, 1))],
    "block": [_bus(bus, stage, 1) for bus, stage in product((1, 2), (0, 1))]
    + [_gnl(0, 1), _gnl(1, 1)],
    "plant": [_gnl(stage, block) for stage, block in product((0, 1), (0, 1))],
    "null": [_bus(1, 0, 1)],
    "nan": [_gnl(1, 0)],
}


class TestCheckSimulation:
    """Test the completeness check over the grid from the case inputs."""

    def test_complete_simulation_has_no_gap(self) -> None:
        gaps = check_simulation(_RUN, *_frames(), _GRID)

        assert gaps == SimulationGaps()
        assert gaps.complete

    @pytest.mark.parametrize("defect", list(_EXPECTED_MISSING))
    def test_missing_value_is_reported(self, defect: str) -> None:
        gaps = check_simulation(_RUN, *_frames(defect), _GRID)

        assert not gaps.complete
        assert gaps.problems == ()
        assert gaps.missing == tuple(_EXPECTED_MISSING[defect])

    def test_gnl_generation_missing_at_the_first_stage_is_a_gap(self) -> None:
        gaps = check_simulation(_RUN, *_frames("first_stage"), _GRID)

        assert gaps.problems == ()
        assert gaps.missing == (_gnl(0, 0), _gnl(0, 1))

    def test_single_stage_study_reports_a_gap_once(self) -> None:
        one_stage = ExpectedGrid(
            stage_blocks=((0, (0, 1)),), bus_ids=(1, 2), gnl_thermal_ids=(_GNL,)
        )

        gaps = check_simulation(_RUN, *_frames("first_stage"), one_stage)

        assert gaps.missing == (_gnl(0, 0), _gnl(0, 1))

    def test_empty_frames_miss_every_key(self) -> None:
        empty_buses = pl.DataFrame(schema=_BUS_SCHEMA)
        empty_generation = pl.DataFrame(schema=_THERMAL_SCHEMA)

        gaps = check_simulation(_RUN, empty_buses, empty_generation, _GRID)

        both = (0, 1)
        assert gaps.missing == (
            *(
                MissingValues(_BUSES, bus, stage, block, both)
                for bus, stage, block in product((1, 2), (0, 1), (0, 1))
            ),
            *(
                MissingValues(_THERMALS, _GNL, stage, block, both)
                for stage, block in product((0, 1), (0, 1))
            ),
        )

    def test_missing_summary_is_a_problem(self) -> None:
        run = SimulationRun(None, 0, None)

        gaps = check_simulation(run, *_frames(), _GRID)

        assert gaps.problems == (
            "output/simulation/scenario_summary.parquet is missing",
        )
        assert gaps.missing == ()

    @pytest.mark.parametrize(
        ("run", "problem"),
        [
            (
                SimulationRun("running", 0, (0, 1)),
                "output/simulation/metadata.json reports the simulation as 'running'",
            ),
            (
                SimulationRun("complete", 2, (0, 1)),
                "output/simulation/metadata.json reports 2 failed scenarios",
            ),
            (
                SimulationRun("complete", 1, (0, 1)),
                "output/simulation/metadata.json reports 1 failed scenario",
            ),
        ],
        ids=["running", "two_failed", "one_failed"],
    )
    def test_unfinished_or_failed_run_is_a_problem(
        self, run: SimulationRun, problem: str
    ) -> None:
        gaps = check_simulation(run, *_frames(), _GRID)

        assert gaps.problems == (problem,)
        assert not gaps.complete

    def test_summary_without_scenarios_is_a_problem(self) -> None:
        run = SimulationRun("complete", 0, ())

        gaps = check_simulation(run, *_frames(), _GRID)

        assert gaps.problems == (
            "output/simulation/scenario_summary.parquet lists no scenarios",
        )
        assert gaps.missing == ()

    def test_problems_keep_their_order(self) -> None:
        run = SimulationRun("failed", 3, None)

        gaps = check_simulation(run, *_frames(), _GRID)

        assert gaps.problems == (
            "output/simulation/metadata.json reports the simulation as 'failed'",
            "output/simulation/metadata.json reports 3 failed scenarios",
            "output/simulation/scenario_summary.parquet is missing",
        )

    @pytest.mark.parametrize(
        ("extra", "problem"),
        [
            (
                (0, 1, 0, 2, 102.0),
                f"{_BUSES} repeats 1 scenario, stage, block and bus key",
            ),
            (
                (9, 0, 0, 1, 101.0),
                f"{_BUSES} has rows for 1 scenario absent from"
                " output/simulation/scenario_summary.parquet: 9",
            ),
        ],
        ids=["duplicate", "unknown_scenario"],
    )
    def test_duplicate_and_unknown_scenarios_are_problems(
        self, extra: _Row, problem: str
    ) -> None:
        bus_prices, generation = _frames()
        bus_prices = pl.concat(
            [bus_prices, pl.DataFrame([extra], schema=_BUS_SCHEMA, orient="row")]
        )

        gaps = check_simulation(_RUN, bus_prices, generation, _GRID)

        assert gaps.problems == (problem,)
        assert gaps.missing == ()

    def test_problems_name_each_file(self) -> None:
        bus_prices, generation = _frames()
        unknown = [(scenario, 1, 1, 1, 1.0) for scenario in (9, 8)]
        bus_prices = pl.concat(
            [bus_prices, pl.DataFrame(unknown, schema=_BUS_SCHEMA, orient="row")]
        )
        last_stage = generation.filter(pl.col("stage_id") == 1)
        generation = pl.concat([generation, last_stage.head(2)])

        gaps = check_simulation(_RUN, bus_prices, generation, _GRID)

        assert gaps.problems == (
            f"{_BUSES} has rows for 2 scenarios absent from"
            " output/simulation/scenario_summary.parquet: 8, 9",
            f"{_THERMALS} repeats 2 scenario, stage, block and thermal keys",
        )

    def test_rows_outside_the_grid_are_ignored(self) -> None:
        bus_prices, generation = _frames()
        outside_buses = [(scenario, 0, 0, 5, 1.0) for scenario in (0, 1)] + [
            (scenario, 2, 0, 1, 1.0) for scenario in (0, 1)
        ]
        outside_generation = [(scenario, 2, 0, _GNL, 1.0) for scenario in (0, 1)]
        bus_prices = pl.concat(
            [bus_prices, pl.DataFrame(outside_buses, schema=_BUS_SCHEMA, orient="row")]
        )
        generation = pl.concat(
            [
                generation,
                pl.DataFrame(outside_generation, schema=_THERMAL_SCHEMA, orient="row"),
            ]
        )

        assert check_simulation(_RUN, bus_prices, generation, _GRID).complete

    def test_rows_outside_the_grid_are_not_checked_for_repeats_or_scenarios(
        self,
    ) -> None:
        bus_prices, generation = _frames()
        outside_buses = [(0, 0, 0, 5, 1.0), (0, 0, 0, 5, 1.0), (9, 0, 0, 5, 1.0)]
        outside_generation = [(0, 0, 0, 8, 1.0), (0, 0, 0, 8, math.nan)]
        bus_prices = pl.concat(
            [bus_prices, pl.DataFrame(outside_buses, schema=_BUS_SCHEMA, orient="row")]
        )
        generation = pl.concat(
            [
                generation,
                pl.DataFrame(outside_generation, schema=_THERMAL_SCHEMA, orient="row"),
            ]
        )

        assert check_simulation(_RUN, bus_prices, generation, _GRID).complete

    def test_null_probabilities_do_not_affect_the_check(self, tmp_path: Path) -> None:
        summary = tmp_path / "output" / "simulation" / "scenario_summary.parquet"
        summary.parent.mkdir(parents=True)
        pl.DataFrame(
            {"scenario_id": [1, 0], "probability": [None, None]},
            schema={"scenario_id": pl.Int32, "probability": pl.Float64},
        ).write_parquet(summary)
        run = read_novomodelo_simulation_run(tmp_path / "output")
        assert run is not None

        assert check_simulation(run, *_frames(), _GRID) == SimulationGaps()


def _generation(*rows: _Row) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=_THERMAL_SCHEMA, orient="row")


def _two_scenarios(first: float, second: float) -> pl.DataFrame:
    return _generation((0, 1, 0, _GNL, first), (1, 1, 0, _GNL, second))


class TestGnlBlockValues:
    """Test the generation statistics of the last stage."""

    def test_weighted_mean_with_min_and_max(self) -> None:
        weights = ScenarioWeights.from_probabilities([0, 1], [0.25, 0.75])

        values = gnl_block_values(_two_scenarios(10.0, 20.0), weights, 1)

        assert values == {(_GNL, 0): GnlBlockValue(17.5, 10.0, 20.0)}
        assert values[(_GNL, 0)].varies

    def test_uniform_weights_take_the_plain_mean(self) -> None:
        values = gnl_block_values(_two_scenarios(10.0, 20.0), UNIFORM, 1)

        assert values[(_GNL, 0)].mean == 15.0

    @pytest.mark.parametrize(
        ("first", "second", "varies"),
        [
            (1.001, 1.004, False),
            (-0.0, 0.0, False),
            (-0.001, 0.001, False),
            (1.004, 1.006, True),
        ],
        ids=["same_hundredth", "signed_zero", "negative_rounds_to_zero", "differs"],
    )
    def test_variation_is_judged_at_two_decimals(
        self, first: float, second: float, varies: bool
    ) -> None:
        values = gnl_block_values(_two_scenarios(first, second), UNIFORM, 1)

        assert values[(_GNL, 0)].varies is varies

    def test_only_the_last_stage_counts(self) -> None:
        generation = _generation(
            (0, 0, 0, _GNL, 100.0),
            (1, 0, 0, _GNL, 200.0),
            (0, 0, 0, 8, 5.0),
            (1, 0, 0, 8, 6.0),
            (0, 1, 0, _GNL, 10.0),
            (1, 1, 0, _GNL, 20.0),
        )

        values = gnl_block_values(generation, UNIFORM, 1)

        assert values == {(_GNL, 0): GnlBlockValue(15.0, 10.0, 20.0)}


_CASE_BUSES = tuple(
    BusInfo(i, name) for i, name in enumerate(["SE", "S", "NE", "N", "FC"])
)
_SB_NAMES = ["SE", "S", "NE", "N", "FC"]
_SB_CODES = [1, 2, 3, 4, 11]


def _study_stage(
    stage_id: int, *hours: float, start_date: str = "2026-08-01"
) -> StageInfo:
    return StageInfo(
        id=stage_id,
        start_date=start_date,
        end_date="2026-08-08",
        blocks=tuple(BlockInfo(i, f"b{i}", h) for i, h in enumerate(hours)),
        storage_state=True,
        inflow_lags_state=False,
    )


_STAGES = (_study_stage(0, 90.0, 240.0, 270.0), _study_stage(1, 102.0, 250.0, 272.0))


def _prices(stages: tuple[StageInfo, ...] = _STAGES) -> dict[tuple[int, int], float]:
    return {
        (bus.id, stage.id): bus.id * 10.0 + stage.id + 0.5
        for bus in _CASE_BUSES
        for stage in stages
    }


def _plant(
    code: int, bus_id: int, lag: int = 2, thermal_id: int | None = None
) -> GnlPlant:
    return GnlPlant(code, f"G{code}", thermal_id or code, bus_id, lag)


def _gnl_values(*thermal_ids: int) -> dict[tuple[int, int], GnlBlockValue]:
    return {
        (thermal_id, block): GnlBlockValue(thermal_id + block / 10, 0.0, 1000.0)
        for thermal_id in thermal_ids
        for block in range(3)
    }


def _assemble(
    *,
    stages: Sequence[StageInfo] = _STAGES,
    sb_codes: Sequence[int] = _SB_CODES,
    sb_names: Sequence[str] = _SB_NAMES,
    travel_time_codes: Sequence[int] = (),
    gnl_plants: Sequence[GnlPlant] = (),
    gnl_values: Mapping[tuple[int, int], GnlBlockValue] | None = None,
    bus_spot_prices: Mapping[tuple[int, int], float] | None = None,
) -> InfofcfContent:
    return assemble_infofcf(
        stages=stages,
        buses=_CASE_BUSES,
        sb_codes=sb_codes,
        sb_names=sb_names,
        travel_time_codes=travel_time_codes,
        gnl_plants=gnl_plants,
        gnl_values={} if gnl_values is None else gnl_values,
        bus_spot_prices=_prices(tuple(stages))
        if bus_spot_prices is None
        else bus_spot_prices,
    )


class TestAssemble:
    """Test the records built from the checked simulation data."""

    def test_benfut_is_stage_major_in_sb_order(self) -> None:
        content = _assemble()

        assert [(r.stage, r.submarket) for r in content.benfut] == [
            (stage, sb) for stage in (1, 2) for sb in (1, 2, 3, 4, 11)
        ]
        assert content.benfut[0] == Benfut(1, 1, 0.5)
        assert content.benfut[4] == Benfut(11, 1, 40.5)
        assert content.benfut[5] == Benfut(1, 2, 1.5)

    def test_benfut_stage_is_the_position_not_the_case_id(self) -> None:
        stages = (_study_stage(4, 100.0), _study_stage(5, 100.0))

        content = _assemble(stages=stages, bus_spot_prices=_prices(stages))

        assert {r.stage for r in content.benfut} == {1, 2}
        assert content.benfut[0] == Benfut(1, 1, 4.5)

    def test_two_plants_in_one_submarket_share_one_sisgnl(self) -> None:
        content = _assemble(
            gnl_plants=[_plant(86, 0), _plant(224, 2), _plant(225, 0)],
            gnl_values=_gnl_values(86, 224, 225),
        )

        assert content.sisgnl == (Sisgnl(1, 2, 3), Sisgnl(3, 2, 3))
        assert (
            content.durpat
            == (
                Durpat(2, 1, 102.0),
                Durpat(2, 2, 250.0),
                Durpat(2, 3, 272.0),
            )
            * 2
        )

    def test_plants_with_different_lags_get_their_own_sisgnl_and_durpat(self) -> None:
        content = _assemble(
            gnl_plants=[_plant(86, 0, lag=1), _plant(87, 0, lag=2)],
            gnl_values=_gnl_values(86, 87),
        )

        assert content.sisgnl == (Sisgnl(1, 1, 3), Sisgnl(1, 2, 3))
        assert [(d.lag, d.block, d.hours) for d in content.durpat] == [
            (lag, block, hours)
            for lag in (1, 2)
            for block, hours in enumerate((102.0, 250.0, 272.0), 1)
        ]

    def test_gterf_lists_each_plant_in_code_order_with_blocks_one_to_n(self) -> None:
        content = _assemble(
            gnl_plants=[
                _plant(86, 0, lag=1, thermal_id=4),
                _plant(224, 2, thermal_id=5),
            ],
            gnl_values=_gnl_values(4, 5),
        )

        assert content.gterf == (
            Gterf(86, 1, 1, 4.0),
            Gterf(86, 1, 2, 4.1),
            Gterf(86, 1, 3, 4.2),
            Gterf(224, 2, 1, 5.0),
            Gterf(224, 2, 2, 5.1),
            Gterf(224, 2, 3, 5.2),
        )

    def test_case_without_gnl_has_no_gnl_records(self) -> None:
        content = _assemble()

        assert (content.sisgnl, content.durpat, content.gterf) == ((), (), ())
        assert content.benfut

    def test_case_without_travel_time_has_no_tviag(self) -> None:
        assert _assemble().tviag == ()

    def test_travel_time_codes_keep_their_order(self) -> None:
        assert _assemble(travel_time_codes=[240, 6, 66]).tviag == (
            Tviag(240),
            Tviag(6),
            Tviag(66),
        )

    def test_values_are_not_rounded(self) -> None:
        content = _assemble(
            gnl_plants=[_plant(86, 0)],
            gnl_values={(86, b): GnlBlockValue(1 / 3, 0.0, 1.0) for b in range(3)},
            bus_spot_prices=dict.fromkeys(_prices(), 2 / 3),
        )

        assert content.gterf[0].mw == 1 / 3
        assert content.benfut[0].cmo == 2 / 3

    def test_bus_without_sb_code_raises(self) -> None:
        with pytest.raises(MappingError, match="bus 4") as error:
            _assemble(sb_codes=_SB_CODES[:4], sb_names=_SB_NAMES[:4])

        assert str(error.value).endswith(
            "; export from the deck the case was converted from"
        )

    def test_bus_name_differing_from_sb_raises(self) -> None:
        with pytest.raises(MappingError, match="bus 4.*'FC'.*'NO'") as error:
            _assemble(sb_names=[*_SB_NAMES[:4], "NO"])

        assert str(error.value).endswith(
            "; export from the deck the case was converted from"
        )

    def test_missing_gnl_value_raises(self) -> None:
        with pytest.raises(ValueError, match=r"gnl_values.*\(86, 2\)"):
            _assemble(
                gnl_plants=[_plant(86, 0)],
                gnl_values={k: v for k, v in _gnl_values(86).items() if k[1] != 2},
            )

    def test_missing_spot_price_raises(self) -> None:
        prices = _prices()
        del prices[(2, 1)]

        with pytest.raises(ValueError, match=r"bus_spot_prices.*\(2, 1\)"):
            _assemble(bus_spot_prices=prices)


class TestSubmarketCodes:
    """Test the pairing of case buses with the deck's SB records."""

    def test_bus_takes_the_code_at_its_position(self) -> None:
        assert submarket_codes(_CASE_BUSES, _SB_CODES, _SB_NAMES) == {
            0: 1,
            1: 2,
            2: 3,
            3: 4,
            4: 11,
        }

    def test_case_name_is_compared_stripped(self) -> None:
        assert submarket_codes([BusInfo(0, "SE ")], [1], ["SE"]) == {0: 1}


def _flat_values(
    value: float, thermal_ids: Sequence[int], blocks: int
) -> dict[tuple[int, int], GnlBlockValue]:
    return {
        (thermal_id, block): GnlBlockValue(value, value, value)
        for thermal_id in thermal_ids
        for block in range(blocks)
    }


class TestPtoperGeneration:
    """Test the generation ptoper.dat fixes: the first stage's, per plant."""

    def test_equal_blocks_give_one_record_per_plant_and_no_variation(self) -> None:
        stage = _study_stage(0, 15.0, 64.0, 89.0, start_date="2026-06-06")
        plants = (_plant(86, 0, thermal_id=_GNL), _plant(224, 2, thermal_id=8))

        records, variation = ptoper_generation(
            stage, plants, _flat_values(50.0, (_GNL, 8), 3)
        )

        assert records == (Ptoper(86, 6, 50.0), Ptoper(224, 6, 50.0))
        assert variation == ()

    def test_blocks_are_weighted_by_their_hours(self) -> None:
        stage = _study_stage(0, 1.0, 2.0, 3.0)
        values = {
            (_GNL, block): GnlBlockValue(mw, mw, mw)
            for block, mw in enumerate((30.0, 60.0, 90.0))
        }

        records, variation = ptoper_generation(
            stage, (_plant(86, 0, thermal_id=_GNL),), values
        )

        assert [r.mw for r in records] == [70.0]
        assert variation == (PtoperVariation(86, "G86", 70.0, 30.0, 90.0),)

    def test_scenarios_are_weighted_by_their_probability(self) -> None:
        weights = ScenarioWeights.from_probabilities([0, 1], [0.25, 0.75])
        generation = _generation((0, 0, 0, _GNL, 40.0), (1, 0, 0, _GNL, 60.0))
        values = gnl_block_values(generation, weights, 0)

        records, variation = ptoper_generation(
            _study_stage(0, 168.0), (_plant(86, 0, thermal_id=_GNL),), values
        )

        assert [r.mw for r in records] == [55.0]
        assert variation == (PtoperVariation(86, "G86", 55.0, 40.0, 60.0),)

    def test_variation_is_judged_at_two_decimals(self) -> None:
        values = {(_GNL, 0): GnlBlockValue(50.002, 50.0, 50.004)}

        _, variation = ptoper_generation(
            _study_stage(0, 168.0), (_plant(86, 0, thermal_id=_GNL),), values
        )

        assert variation == ()

    @pytest.mark.parametrize(
        ("start_date", "day"),
        [("2026-06-06", 6), ("2026-08-01", 1), ("2026-06-27", 27)],
    )
    def test_the_day_is_the_day_of_the_first_stage_start(
        self, start_date: str, day: int
    ) -> None:
        stage = _study_stage(0, 168.0, start_date=start_date)

        records, _ = ptoper_generation(
            stage, (_plant(86, 0, thermal_id=_GNL),), _flat_values(1.0, (_GNL,), 1)
        )

        assert [r.start_day for r in records] == [day]

    def test_negative_zero_is_written_as_zero(self) -> None:
        records, variation = ptoper_generation(
            _study_stage(0, 168.0),
            (_plant(86, 0, thermal_id=_GNL),),
            _flat_values(-0.0, (_GNL,), 1),
        )

        assert records[0].mw == 0.0
        assert variation == ()
        assert render_ptoper(records).endswith(b"F               0.")

    def test_a_missing_value_raises(self) -> None:
        with pytest.raises(ValueError, match="first_stage_values has no value"):
            ptoper_generation(
                _study_stage(0, 168.0), (_plant(86, 0, thermal_id=_GNL),), {}
            )


_SUMMARY = "output/simulation/scenario_summary.parquet"
_BUILD_STAGES = (_study_stage(0, 10.0, 30.0), _study_stage(1, 10.0, 30.0))
_BUILD_PLANTS = (_plant(86, 0, thermal_id=_GNL),)


def _block_price(scenario: int, stage: int, block: int, bus: int) -> float:
    return 100.0 if block == 0 else 200.0


def _flat_generation(scenario: int, stage: int, block: int, thermal: int) -> float:
    return 50.0


def _simulation(
    case_dir: Path,
    *,
    scenarios: Sequence[int] = (0, 1),
    probabilities: Sequence[float] | None = (0.5, 0.5),
    generation: Callable[[int, int, int, int], float] = _flat_generation,
    plants: Sequence[GnlPlant] = _BUILD_PLANTS,
) -> Path:
    return write_infofcf_simulation(
        case_dir,
        scenarios=scenarios,
        stage_blocks={s.id: [(b.id, b.hours) for b in s.blocks] for s in _BUILD_STAGES},
        bus_ids=[bus.id for bus in _CASE_BUSES],
        gnl_thermal_ids=[plant.thermal_id for plant in plants],
        spot_price=_block_price,
        generation=generation,
        probabilities=probabilities,
    )


def _build(
    output_dir: Path,
    *,
    sb_codes: Sequence[int] = _SB_CODES,
    sb_names: Sequence[str] = _SB_NAMES,
    plants: Sequence[GnlPlant] = _BUILD_PLANTS,
) -> InfofcfOutcome:
    return build_infofcf(
        output_dir,
        stages=_BUILD_STAGES,
        buses=_CASE_BUSES,
        travel_time_codes=(),
        gnl_plants=plants,
        sb_codes=sb_codes,
        sb_names=sb_names,
    )


def _absent(case_dir: Path) -> Path:
    return case_dir / "output"


def _unreadable(case_dir: Path) -> Path:
    output = _simulation(case_dir)
    write_corrupt_sim_parquet(output, "buses")
    return output


def _incomplete(case_dir: Path) -> Path:
    output = _simulation(case_dir)
    write_sim_entity_partition(
        output,
        "buses",
        1,
        [{"stage_id": 0, "block_id": 0, "bus_id": 0, "spot_price": 100.0}],
    )
    return output


class TestBuildInfofcf:
    """Test the file built from the case's simulation output."""

    def test_complete_simulation_renders_the_file(self, tmp_path: Path) -> None:
        outcome = _build(_simulation(tmp_path))

        assert outcome.gaps.complete
        assert outcome.content is not None
        assert outcome.data is not None
        decoded = read_infofcf(outcome.data)
        assert len(decoded.benfut) == len(_CASE_BUSES) * len(_BUILD_STAGES)
        assert {r.cmo for r in decoded.benfut} == {175.0}
        assert decoded.gterf == (Gterf(86, 2, 1, 50.0), Gterf(86, 2, 2, 50.0))
        assert outcome.gnl_variation == ()
        assert outcome.ptoper is not None
        first_day = int(_BUILD_STAGES[0].start_date[-2:])
        assert read_ptoper(outcome.ptoper.data) == (Ptoper(86, first_day, 50.0),)
        assert outcome.ptoper.records == (Ptoper(86, first_day, 50.0),)
        assert outcome.ptoper.variation == ()

    @pytest.mark.parametrize(
        "damage", [_absent, _unreadable, _incomplete], ids=lambda f: f.__name__[1:]
    )
    def test_unusable_simulation_leaves_infofcf_unwritten(
        self, tmp_path: Path, damage: Callable[[Path], Path]
    ) -> None:
        outcome = _build(damage(tmp_path))

        assert outcome.content is None
        assert outcome.data is None
        assert outcome.ptoper is None
        assert not outcome.gaps.complete

    def test_absent_simulation_directory_is_the_problem(self, tmp_path: Path) -> None:
        outcome = _build(_absent(tmp_path))

        assert outcome.gaps.problems == ("the case has no output/simulation directory",)

    def test_unreadable_simulation_gives_the_reason(self, tmp_path: Path) -> None:
        outcome = _build(_unreadable(tmp_path))

        (problem,) = outcome.gaps.problems
        assert problem.startswith("output/simulation could not be read: ")
        assert "output/simulation/buses" in problem

    def test_incomplete_simulation_lists_the_missing_values(
        self, tmp_path: Path
    ) -> None:
        outcome = _build(_incomplete(tmp_path))

        assert outcome.gaps.problems == ()
        assert MissingValues(_BUSES, 1, 0, 1, (1,)) in outcome.gaps.missing

    def test_simulation_without_scenarios_leaves_infofcf_unwritten(
        self, tmp_path: Path
    ) -> None:
        outcome = _build(_simulation(tmp_path, scenarios=(), probabilities=None))

        assert outcome.content is None
        assert outcome.data is None
        assert outcome.gaps.problems == (f"{_SUMMARY} lists no scenarios",)

    def test_unusable_simulation_emits_no_diagnostic(self, tmp_path: Path) -> None:
        output = _simulation(tmp_path)
        (output / "simulation" / "scenario_summary.parquet").unlink()

        with collect() as diagnostics:
            outcome = _build(output)

        assert outcome.gaps.problems == (f"{_SUMMARY} is missing",)
        assert diagnostics == []

    def test_negative_gnl_generation_leaves_infofcf_unwritten(
        self, tmp_path: Path
    ) -> None:
        negative = _build(_simulation(tmp_path / "a", generation=lambda *_: -0.01))
        rounds_to_zero = _build(
            _simulation(tmp_path / "b", generation=lambda *_: -0.004)
        )

        assert negative.content is None
        assert negative.data is None
        assert negative.ptoper is None
        assert negative.gaps.problems == (
            "GNL plant 86 (G86) has a negative mean generation of -0.01 MW"
            " in the first study stage",
            *(
                f"GNL plant 86 (G86) has a negative mean generation of -0.01 MW"
                f" in block {block}"
                for block in (0, 1)
            ),
        )
        assert rounds_to_zero.data is not None
        assert {g.mw for g in read_infofcf(rounds_to_zero.data).gterf} == {0.0}

    def test_sb_refusal_applies_only_to_a_usable_simulation(
        self, tmp_path: Path
    ) -> None:
        four = {"sb_codes": _SB_CODES[:4], "sb_names": _SB_NAMES[:4]}

        with pytest.raises(MappingError, match="bus 4"):
            _build(_simulation(tmp_path / "complete"), **four)

        outcome = _build(_incomplete(tmp_path / "incomplete"), **four)
        assert outcome.data is None

    def test_varying_generation_is_reported(self, tmp_path: Path) -> None:
        def generation(scenario: int, stage: int, block: int, thermal: int) -> float:
            return 10.0 + 10.0 * scenario if block == 0 else 15.0

        outcome = _build(_simulation(tmp_path, generation=generation))

        assert outcome.gnl_variation == (GnlVariation(86, "G86", 0, 15.0, 10.0, 20.0),)
        assert outcome.data is not None

    def test_a_case_without_gnl_plants_still_builds_infofcf_but_no_ptoper(
        self, tmp_path: Path
    ) -> None:
        output = _simulation(tmp_path, plants=())
        for scenario in (0, 1):
            write_sim_entity_partition(
                output,
                "thermals",
                scenario,
                [
                    {
                        "stage_id": 0,
                        "block_id": 0,
                        "thermal_id": 3,
                        "generation_mw": 10.0,
                        "is_anticipated": False,
                    }
                ],
            )

        outcome = _build(output, plants=())

        assert outcome.gaps.complete
        assert outcome.data is not None
        assert read_infofcf(outcome.data).gterf == ()
        assert outcome.ptoper is None

    def test_negative_first_stage_mean_leaves_both_files_unwritten(
        self, tmp_path: Path
    ) -> None:
        def generation(scenario: int, stage: int, block: int, thermal: int) -> float:
            return -0.01 if stage == 0 else 50.0

        outcome = _build(_simulation(tmp_path, generation=generation))

        assert outcome.content is None
        assert outcome.data is None
        assert outcome.ptoper is None
        assert outcome.gaps.problems == (
            "GNL plant 86 (G86) has a negative mean generation of -0.01 MW"
            " in the first study stage",
        )

    def test_first_stage_mean_that_rounds_to_zero_is_written(
        self, tmp_path: Path
    ) -> None:
        def generation(scenario: int, stage: int, block: int, thermal: int) -> float:
            return -0.004 if stage == 0 else 50.0

        outcome = _build(_simulation(tmp_path, generation=generation))

        assert outcome.data is not None
        assert outcome.ptoper is not None
        assert read_ptoper(outcome.ptoper.data) == (Ptoper(86, 1, 0.0),)
        assert outcome.ptoper.data.endswith(b"F               0.")

    def test_first_stage_variation_is_reported(self, tmp_path: Path) -> None:
        def generation(scenario: int, stage: int, block: int, thermal: int) -> float:
            return 10.0 + 10.0 * scenario if stage == 0 else 50.0

        outcome = _build(_simulation(tmp_path, generation=generation))

        assert outcome.ptoper is not None
        assert outcome.ptoper.variation == (
            PtoperVariation(86, "G86", 15.0, 10.0, 20.0),
        )
        assert [r.mw for r in outcome.ptoper.records] == [15.0]
        assert outcome.gnl_variation == ()
