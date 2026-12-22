"""Tests for ``novomodelo.hydro_derived``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import polars as pl
import pytest

from novomodelo_bridge.novomodelo.hydro_derived import (
    plant_total_inflow,
    prefilling_targets,
    with_pumped_flows,
    with_realized_slack_flows,
    written_total_inflow,
)
from novomodelo_bridge.novomodelo.row_layout import stage_level_rows

_SLACKS = {
    "evaporation_violation_pos_m3s": [2.0, None],
    "evaporation_violation_neg_m3s": [0.5, 1.0],
    "water_withdrawal_violation_pos_m3s": [None, 3.0],
    "water_withdrawal_violation_neg_m3s": [1.0, None],
}


def test_each_flow_is_the_scheduled_one_plus_pos_minus_neg_with_null_as_zero() -> None:
    frame = pl.DataFrame(
        {"evaporation_m3s": [10.0, None], "withdrawal_m3s": [4.0, 5.0], **_SLACKS}
    )

    folded = with_realized_slack_flows(frame)

    assert folded["evaporation_m3s"].to_list() == [11.5, -1.0]
    assert folded["withdrawal_m3s"].to_list() == [3.0, 8.0]
    assert folded.columns == frame.columns


def test_a_flow_without_both_of_its_slacks_is_left_as_it_is() -> None:
    frame = pl.DataFrame(
        {
            "evaporation_m3s": [10.0],
            "evaporation_violation_pos_m3s": [2.0],
            "withdrawal_m3s": [None],
        },
        schema_overrides={"withdrawal_m3s": pl.Float64},
    )

    assert with_realized_slack_flows(frame).equals(frame)


@pytest.mark.filterwarnings("error::polars.exceptions.PerformanceWarning")
def test_a_lazy_frame_folds_as_its_eager_twin() -> None:
    frame = pl.DataFrame(
        {"evaporation_m3s": [10.0, None], "withdrawal_m3s": [4.0, 5.0], **_SLACKS}
    )

    folded = with_realized_slack_flows(frame.lazy())

    assert isinstance(folded, pl.LazyFrame)
    assert folded.collect().equals(with_realized_slack_flows(frame))


_HYDRO_ROW_SCHEMA = {
    "scenario_id": pl.Int64,
    "stage_id": pl.Int32,
    "block_id": pl.Int32,
    "hydro_id": pl.Int32,
    "turbined_m3s": pl.Float64,
}
_PUMPING_ROW_SCHEMA = {
    "scenario_id": pl.Int64,
    "stage_id": pl.Int32,
    "block_id": pl.Int32,
    "pumping_station_id": pl.Int32,
    "pumped_flow_m3s": pl.Float64,
}
_PUMPED_COLUMNS = ["hydro_id", "block_id", "pumped_out_m3s", "pumped_in_m3s"]


def _hydro_rows() -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "scenario_id": [0] * 6,
            "stage_id": [0] * 6,
            "block_id": [0, 1] * 3,
            "hydro_id": [1, 1, 2, 2, 3, 3],
            "turbined_m3s": [10.0, 11.0, 20.0, 21.0, 30.0, 31.0],
        },
        schema=_HYDRO_ROW_SCHEMA,
    )


def _pumping_rows(rows: Sequence[tuple[int, int, float]]) -> pl.LazyFrame:
    """Station rows of scenario 0 and stage 0, as (station, block, flow)."""
    return pl.LazyFrame(
        {
            "scenario_id": [0] * len(rows),
            "stage_id": [0] * len(rows),
            "block_id": [block for _, block, _ in rows],
            "pumping_station_id": [station for station, _, _ in rows],
            "pumped_flow_m3s": [flow for _, _, flow in rows],
        },
        schema=_PUMPING_ROW_SCHEMA,
    )


def _pumped(frame: pl.LazyFrame) -> list[tuple[int, int, float, float]]:
    return frame.sort("hydro_id", "block_id").select(_PUMPED_COLUMNS).collect().rows()


_STATION_0 = {"id": 0, "source_hydro_id": 1, "destination_hydro_id": 2}
_STATION_1 = {"id": 1, "source_hydro_id": 1, "destination_hydro_id": 3}
_STATION_0_ROWS = [(0, 0, 3.0), (0, 1, 1.5)]
_STATION_1_ROWS = [(1, 0, 2.0)]


class TestWithPumpedFlows:
    def test_a_station_pumps_out_of_its_source_and_into_its_destination(
        self,
    ) -> None:
        frame = with_pumped_flows(
            _hydro_rows(), _pumping_rows(_STATION_0_ROWS), [_STATION_0]
        )

        assert _pumped(frame) == [
            (1, 0, 3.0, 0.0),
            (1, 1, 1.5, 0.0),
            (2, 0, 0.0, 3.0),
            (2, 1, 0.0, 1.5),
            (3, 0, 0.0, 0.0),
            (3, 1, 0.0, 0.0),
        ]
        assert frame.collect().height == 6

    def test_two_stations_at_one_plant_add_up(self) -> None:
        frame = with_pumped_flows(
            _hydro_rows(),
            _pumping_rows(_STATION_0_ROWS + _STATION_1_ROWS),
            [_STATION_0, _STATION_1],
        )

        assert _pumped(frame) == [
            (1, 0, 5.0, 0.0),
            (1, 1, 1.5, 0.0),
            (2, 0, 0.0, 3.0),
            (2, 1, 0.0, 1.5),
            (3, 0, 0.0, 2.0),
            (3, 1, 0.0, 0.0),
        ]
        assert frame.collect_schema().names()[: len(_HYDRO_ROW_SCHEMA)] == list(
            _HYDRO_ROW_SCHEMA
        )

    def test_a_case_without_stations_keeps_the_hydro_rows_as_they_are(self) -> None:
        hydros = _hydro_rows()
        pumping = _pumping_rows(_STATION_0_ROWS)
        without_flow_columns = pumping.select("scenario_id", "stage_id", "block_id")

        for pumping_lf, stations in (
            (pumping, []),
            (pl.LazyFrame(), [_STATION_0]),
            (without_flow_columns, [_STATION_0]),
        ):
            frame = with_pumped_flows(hydros, pumping_lf, stations)

            assert frame.collect().equals(hydros.collect())
            assert frame.collect_schema().names() == list(_HYDRO_ROW_SCHEMA)
        no_hydros = pl.LazyFrame()
        assert with_pumped_flows(no_hydros, pumping, [_STATION_0]) is no_hydros

    def test_the_pumped_flows_resolve_alike_in_both_layouts(self) -> None:
        blocks = [0, 1]
        old = pl.LazyFrame(
            {
                "scenario_id": [0] * 4,
                "stage_id": [0] * 4,
                "block_id": blocks * 2,
                "hydro_id": [1, 1, 2, 2],
                "turbined_m3s": [1.0] * 4,
            },
            schema=_HYDRO_ROW_SCHEMA,
        )
        new = pl.concat(
            [
                pl.LazyFrame(
                    {
                        "scenario_id": [0] * 2,
                        "stage_id": [0] * 2,
                        "block_id": [None] * 2,
                        "hydro_id": [1, 2],
                        "turbined_m3s": [None] * 2,
                    },
                    schema=_HYDRO_ROW_SCHEMA,
                ),
                old,
            ]
        )
        pumping = _pumping_rows([(0, 0, 40.0), (0, 1, 80.0)])
        hours = pl.DataFrame(
            {"stage_id": [0, 0], "block_id": blocks, "hours": [100.0, 300.0]}
        )

        for rows in (old, new):
            attached = with_pumped_flows(rows, pumping, [_STATION_0])
            resolved = stage_level_rows(
                attached, "hydro_id", ["pumped_out_m3s", "pumped_in_m3s"], hours
            )

            assert resolved.sort("hydro_id").collect().rows() == [
                (0, 0, 1, 70.0, 0.0),
                (0, 0, 2, 0.0, 70.0),
            ]
        stage_row = attached.filter(pl.col("block_id").is_null()).collect()
        assert stage_row["pumped_out_m3s"].null_count() == 2
        assert stage_row["pumped_in_m3s"].null_count() == 2


# (stage, block, hydro, incremental, slack, diverted in, outflow): plants 0 and 1
# flow into plant 2, none with a travel time; stage 0 has blocks of 100 h and 200 h.
_ROWS = [
    (0, 0, 0, 10.0, 1.0, 0.0, 20.0),
    (0, 1, 0, 10.0, 0.0, 0.0, 10.0),
    (1, 0, 0, 12.0, 0.0, 0.0, 15.0),
    (0, 0, 1, 5.0, 0.0, 2.0, 8.0),
    (0, 1, 1, 5.0, 0.0, 2.0, 6.0),
    (1, 0, 1, 4.0, 0.0, 0.0, 4.0),
    (0, 0, 2, 3.0, 0.0, 0.0, 40.0),
    (0, 1, 2, 3.0, 0.0, 0.0, 30.0),
    (1, 0, 2, 2.0, 0.0, 0.0, 25.0),
]
_RESULT_COLUMNS = ["scenario_id", "stage_id", "hydro_id", "total_inflow_m3s"]


def _flows(
    rows: Sequence[tuple[int, int, int, float, float, float, float]] = _ROWS,
    scenario_id: int = 0,
) -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "scenario_id": [scenario_id] * len(rows),
            "stage_id": [r[0] for r in rows],
            "block_id": [r[1] for r in rows],
            "hydro_id": [r[2] for r in rows],
            "incremental_inflow_m3s": [r[3] for r in rows],
            "inflow_nonnegativity_slack_m3s": [r[4] for r in rows],
            "diverted_inflow_m3s": [r[5] for r in rows],
            "outflow_m3s": [r[6] for r in rows],
        },
        schema_overrides={
            key: pl.Int32 for key in ("scenario_id", "stage_id", "block_id", "hydro_id")
        },
    )


def _block_hours() -> pl.DataFrame:
    return pl.DataFrame(
        {"stage_id": [0, 0, 1], "block_id": [0, 1, 0], "hours": [100.0, 200.0, 300.0]}
    )


def _plants(travel_time: float | None = None) -> list[dict[str, object]]:
    return [
        {"id": 0, "downstream_id": 2, "travel_time_hours": travel_time},
        {"id": 1, "downstream_id": 2},
        {"id": 2, "downstream_id": None},
    ]


def _totals(result: pl.LazyFrame) -> dict[tuple[int, int, int], float | None]:
    return {
        (row["scenario_id"], row["stage_id"], row["hydro_id"]): row["total_inflow_m3s"]
        for row in result.collect().iter_rows(named=True)
    }


def _total_inflow(flows: pl.LazyFrame, method: str = "truncation") -> pl.LazyFrame:
    return plant_total_inflow(flows, _block_hours(), _plants(), inflow_method=method)


# Plants 0 -> 1 -> 2 over stages 0 and 1 of one 100 h block, in _ROWS' layout.
_CHAIN_ROWS = [
    (0, 0, 0, 10.0, 0.0, 0.0, 10.0),
    (0, 0, 1, 4.0, 0.0, 0.0, 0.0),
    (0, 0, 2, 3.0, 0.0, 0.0, 30.0),
    (1, 0, 0, 10.0, 0.0, 0.0, 10.0),
    (1, 0, 1, 4.0, 0.0, 0.0, 6.0),
    (1, 0, 2, 3.0, 0.0, 0.0, 30.0),
]


def _chain(
    plant_1: dict[str, object], travel_time: float | None = None
) -> list[dict[str, object]]:
    return [
        {"id": 0, "downstream_id": 1, "travel_time_hours": travel_time},
        {"id": 1, "downstream_id": 2, **plant_1},
        {"id": 2, "downstream_id": None},
    ]


def _chain_totals(
    plant_1: dict[str, object], travel_time: float | None = None
) -> dict[tuple[int, int, int], float | None]:
    block_hours = pl.DataFrame(
        {"stage_id": [0, 1], "block_id": [0, 0], "hours": [100.0, 100.0]}
    )
    return _totals(
        plant_total_inflow(
            _flows(_CHAIN_ROWS),
            block_hours,
            _chain(plant_1, travel_time),
            inflow_method="none",
        )
    )


def _stages(*spans: tuple[str, str]) -> list[dict[str, object]]:
    return [
        {"id": stage_id, "start_date": start, "end_date": end}
        for stage_id, (start, end) in enumerate(spans)
    ]


def _window(start: str, end: str, value_m3s: float) -> dict[str, object]:
    return {"start_date": start, "end_date": end, "value_m3s": value_m3s}


# Plant 0 releases 100 then 80 m³/s into plant 1 across a 360 h travel time; stage 0
# is 168 h and stage 1 is 528 h, one block each.
_LAGGED_STAGES = _stages(("2026-02-01", "2026-02-08"), ("2026-02-08", "2026-03-02"))
_LAGGED_ROWS = [
    (0, 0, 0, 100.0, 0.0, 0.0, 100.0),
    (0, 0, 1, 10.0, 0.0, 0.0, 0.0),
    (1, 0, 0, 100.0, 0.0, 0.0, 80.0),
    (1, 0, 1, 10.0, 0.0, 0.0, 0.0),
]


def _lagged_totals(
    past_defluences: Mapping[int, Sequence[Mapping[str, object]]] | None = None,
    *,
    stages: Sequence[Mapping[str, object]] | None = _LAGGED_STAGES,
    flows: pl.LazyFrame | None = None,
) -> dict[tuple[int, int, int], float | None]:
    block_hours = pl.DataFrame(
        {"stage_id": [0, 1], "block_id": [0, 0], "hours": [168.0, 528.0]}
    )
    plants: list[dict[str, object]] = [
        {"id": 0, "downstream_id": 1, "travel_time_hours": 360},
        {"id": 1, "downstream_id": None},
    ]
    return _totals(
        plant_total_inflow(
            _flows(_LAGGED_ROWS) if flows is None else flows,
            block_hours,
            plants,
            inflow_method="none",
            stages=stages,
            past_defluences=past_defluences,
        )
    )


class TestWrittenTotalInflow:
    def test_the_written_total_is_the_hours_weighted_mean_of_the_blocks(self) -> None:
        flows = pl.LazyFrame(
            {
                "scenario_id": [0, 0, 0],
                "stage_id": [0, 0, 0],
                "block_id": [None, 0, 1],
                "hydro_id": [0, 0, 0],
                "incremental_inflow_m3s": [10.0, None, None],
                "total_inflow_m3s": [None, 40.0, 48.0],
            },
            schema_overrides={
                key: pl.Int32 for key in ("stage_id", "block_id", "hydro_id")
            },
        )
        hours = pl.DataFrame(
            {"stage_id": [0, 0], "block_id": [0, 1], "hours": [100.0, 300.0]}
        )

        result = written_total_inflow(flows, hours)

        assert result.collect_schema() == _total_inflow(_flows()).collect_schema()
        assert _totals(result) == {(0, 0, 0): 46.0}


class TestPlantTotalInflow:
    def test_a_plant_adds_the_releases_of_the_plants_above_it(self) -> None:
        result = _total_inflow(_flows())

        assert result.collect_schema() == pl.Schema(
            {
                "scenario_id": pl.Int32,
                "stage_id": pl.Int32,
                "hydro_id": pl.Int32,
                "total_inflow_m3s": pl.Float64,
            }
        )
        totals = _totals(result)
        assert len(totals) == 6
        assert totals[(0, 0, 2)] == pytest.approx(23.0)
        assert totals[(0, 1, 2)] == pytest.approx(21.0)
        assert totals[(0, 0, 1)] == pytest.approx(7.0)

    @pytest.mark.parametrize(
        ("method", "plant_0"),
        [
            pytest.param("truncation", 31 / 3, id="truncation"),
            pytest.param(
                "truncation_with_penalty", 31 / 3, id="truncation_with_penalty"
            ),
            pytest.param("penalty", 10.0, id="penalty"),
            pytest.param("none", 10.0, id="none"),
        ],
    )
    def test_the_non_negativity_slack_counts_under_a_truncating_method(
        self, method: str, plant_0: float
    ) -> None:
        totals = _totals(_total_inflow(_flows(), method))

        assert totals[(0, 0, 0)] == pytest.approx(plant_0)
        assert totals[(0, 0, 2)] == pytest.approx(23.0)

    def test_a_plant_counts_the_diverted_flow_it_receives(self) -> None:
        totals = _totals(_total_inflow(_flows()))

        assert totals[(0, 0, 1)] == pytest.approx(7.0)
        assert totals[(0, 1, 1)] == pytest.approx(4.0)

    def test_a_missing_slack_or_diverted_column_reads_as_zero(self) -> None:
        flows = _flows().drop("inflow_nonnegativity_slack_m3s", "diverted_inflow_m3s")

        totals = _totals(_total_inflow(flows))

        assert totals[(0, 0, 0)] == pytest.approx(10.0)
        assert totals[(0, 0, 1)] == pytest.approx(5.0)

    @pytest.mark.parametrize("missing", ["incremental_inflow_m3s", "outflow_m3s"])
    def test_rows_without_a_needed_column_give_no_total(self, missing: str) -> None:
        result = _total_inflow(_flows().drop(missing))

        assert result.collect_schema().names() == _RESULT_COLUMNS
        assert result.collect().height == 0

    def test_a_plant_below_a_travel_time_reads_null_without_its_transit(self) -> None:
        result = plant_total_inflow(
            _flows(),
            _block_hours(),
            _plants(travel_time=360),
            inflow_method="truncation",
        )

        totals = _totals(result)
        assert totals[(0, 0, 2)] is None
        assert totals[(0, 1, 2)] is None
        assert totals[(0, 0, 0)] == pytest.approx(31 / 3)
        assert totals[(0, 0, 1)] == pytest.approx(7.0)

    def test_a_plant_below_a_travel_time_adds_what_arrives_in_the_stage(self) -> None:
        past = {0: [_window("2026-01-01", "2026-02-01", 50.0)]}

        totals = _lagged_totals(past)

        assert totals[(0, 0, 0)] == pytest.approx(100.0)
        assert totals[(0, 1, 0)] == pytest.approx(100.0)
        assert totals[(0, 0, 1)] == pytest.approx(60.0)
        assert totals[(0, 1, 1)] == pytest.approx(10 + 143.424 / 1.9008)

    def test_only_the_release_within_one_travel_time_of_a_stage_arrives_in_it(
        self,
    ) -> None:
        past = {
            0: [
                _window("2026-01-24", "2026-02-01", 100.0),
                _window("2026-01-12", "2026-01-24", 40.0),
            ]
        }

        totals = _lagged_totals(past)

        assert totals[(0, 0, 1)] == pytest.approx(50.0)
        assert totals[(0, 1, 1)] == pytest.approx(10 + 177.984 / 1.9008)

    def test_without_past_outflows_nothing_arrives_from_before_the_study(self) -> None:
        totals = _lagged_totals()

        assert totals[(0, 0, 1)] == pytest.approx(10.0)
        assert totals[(0, 1, 1)] == pytest.approx(10 + 108.864 / 1.9008)

    def test_without_stages_a_plant_below_a_travel_time_reads_null(self) -> None:
        past = {0: [_window("2026-01-01", "2026-02-01", 50.0)]}

        totals = _lagged_totals(past, stages=None)

        assert totals[(0, 0, 1)] is None
        assert totals[(0, 1, 1)] is None
        assert totals[(0, 0, 0)] == pytest.approx(100.0)
        assert totals[(0, 1, 0)] == pytest.approx(100.0)

    def test_each_scenario_receives_only_its_own_arrivals(self) -> None:
        doubled = [(*row[:6], 2 * row[6]) for row in _LAGGED_ROWS]
        flows = pl.concat([_flows(_LAGGED_ROWS), _flows(doubled, scenario_id=1)])

        totals = _lagged_totals(flows=flows)

        assert totals[(0, 1, 1)] == pytest.approx(10 + 108.864 / 1.9008)
        assert totals[(1, 1, 1)] == pytest.approx(10 + 2 * 108.864 / 1.9008)

    def test_each_scenario_adds_only_its_own_releases(self) -> None:
        doubled = [(*row[:6], 2 * row[6]) for row in _ROWS]
        flows = pl.concat([_flows(), _flows(doubled, scenario_id=1)])

        totals = _totals(_total_inflow(flows))

        assert totals[(0, 0, 2)] == pytest.approx(23.0)
        assert totals[(1, 0, 2)] == pytest.approx(43.0)
        assert totals[(1, 1, 2)] == pytest.approx(40.0)

    @pytest.mark.parametrize(
        ("plant_1", "plant_2_stage_1"),
        [
            pytest.param(
                {"filling": {"start_stage_id": 1}, "entry_stage_id": 2},
                9.0,
                id="newave-filling-start",
            ),
            pytest.param(
                {"entry_stage_id": 5}, 23.0, id="decomp-entry-past-the-horizon"
            ),
        ],
    )
    def test_a_pre_filling_plant_passes_its_inflow_whole_to_its_target(
        self, plant_1: dict[str, object], plant_2_stage_1: float
    ) -> None:
        totals = _chain_totals(plant_1)

        assert totals[(0, 0, 2)] == pytest.approx(17.0)
        assert totals[(0, 1, 2)] == pytest.approx(plant_2_stage_1)

    def test_a_pre_filling_plant_keeps_its_own_total_inflow(self) -> None:
        totals = _chain_totals({"entry_stage_id": 5})

        assert totals[(0, 0, 1)] == pytest.approx(14.0)
        assert totals[(0, 0, 0)] == pytest.approx(10.0)

    def test_a_routed_plant_passes_a_lagged_release_whole(self) -> None:
        totals = _chain_totals({"entry_stage_id": 5}, travel_time=360)

        assert totals[(0, 0, 2)] == pytest.approx(17.0)
        assert totals[(0, 1, 2)] == pytest.approx(23.0)
        assert totals[(0, 0, 1)] is None
        assert totals[(0, 1, 1)] is None

    def test_a_plant_receives_the_water_of_every_pre_filling_plant_in_a_row_above_it(
        self,
    ) -> None:
        plants: list[dict[str, object]] = [
            {"id": 0, "downstream_id": 1},
            {"id": 1, "downstream_id": 2, "entry_stage_id": 5},
            {"id": 2, "downstream_id": 3, "entry_stage_id": 5},
            {"id": 3, "downstream_id": 4, "entry_stage_id": 5},
            {"id": 4, "downstream_id": None},
        ]
        flows = _flows(
            [
                (0, 0, 0, 10.0, 0.0, 0.0, 10.0),
                (0, 0, 1, 4.0, 0.0, 0.0, 0.0),
                (0, 0, 2, 2.0, 0.0, 0.0, 0.0),
                (0, 0, 3, 3.0, 0.0, 0.0, 0.0),
                (0, 0, 4, 1.0, 0.0, 0.0, 30.0),
            ]
        )
        block_hours = pl.DataFrame({"stage_id": [0], "block_id": [0], "hours": [100.0]})

        totals = _totals(
            plant_total_inflow(flows, block_hours, plants, inflow_method="none")
        )

        assert totals == pytest.approx(
            {
                (0, 0, 0): 10.0,
                (0, 0, 1): 14.0,
                (0, 0, 2): 2.0,
                (0, 0, 3): 3.0,
                (0, 0, 4): 20.0,
            }
        )


def _target_rows(
    plant_1: dict[str, object],
    plant_2: dict[str, object] | None = None,
    stage_ids: tuple[int, ...] = (0, 1),
) -> list[tuple[int, int, int | None]]:
    plants = _chain(plant_1)
    plants[2].update(plant_2 or {})
    return prefilling_targets(plants, stage_ids).rows()


class TestPrefillingTargets:
    def test_a_plant_before_its_filling_start_routes_to_the_first_plant_below_it(
        self,
    ) -> None:
        rows = _target_rows({"filling": {"start_stage_id": 1}})

        assert rows == [(0, 1, 2)]

    def test_a_plant_entering_after_the_last_stage_routes_at_every_stage(
        self,
    ) -> None:
        frame = prefilling_targets(_chain({"entry_stage_id": 5}), [0, 1])

        assert frame.rows() == [(0, 1, 2), (1, 1, 2)]
        assert frame.schema == pl.Schema(
            {"stage_id": pl.Int32, "hydro_id": pl.Int32, "target_id": pl.Int32}
        )

    def test_a_retired_plant_routes_from_its_exit_stage(self) -> None:
        assert _target_rows({"exit_stage_id": 1}) == [(1, 1, 2)]

    def test_a_walk_that_leaves_the_cascade_has_no_target(self) -> None:
        rows = _target_rows(
            {"entry_stage_id": 5},
            {"filling": {"start_stage_id": 3}},
            stage_ids=(0,),
        )

        assert rows == [(0, 1, None), (0, 2, None)]

    def test_a_filling_plant_is_not_routed(self) -> None:
        rows = _target_rows({"filling": {"start_stage_id": 0}, "entry_stage_id": 5})

        assert rows == []
