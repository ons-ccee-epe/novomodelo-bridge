"""Tests for :func:`historical_occurrences` and
:func:`read_historical_inflow_scenarios`, the inflow scenario set rebuilt from
``scenarios/inflow_history.parquet``."""

from __future__ import annotations

import inspect
import json
import logging
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from novomodelo_bridge.core.season_calendar import monthly_season_definitions
from novomodelo_bridge.novomodelo import inflow_scenarios
from novomodelo_bridge.novomodelo.inflow_indicators import (
    autocorrelation_rows,
    season_moment_rows,
)
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet
from novomodelo_bridge.novomodelo.inflow_scenarios import (
    HistoricalInflowSample,
    historical_occurrences,
    read_historical_inflow_scenarios,
)
from novomodelo_bridge.novomodelo.readers import (
    NovomodeloReadError,
    StageSeasons,
    read_novomodelo_stage_seasons,
)
from tests.inflow_quality_oracle import (
    periodic_acf_reference,
    weighted_moments_reference,
)

SEED = 20261209
SCHEMA = {
    "hydro_id": pl.Int32,
    "start_date": pl.Date,
    "end_date": pl.Date,
    "value_m3s": pl.Float64,
}
CALENDAR_MONTHS = {season: season + 1 for season in range(12)}
Row = tuple[int, date, date, float]


def _frame(rows: Sequence[Row]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=SCHEMA, orient="row")


def _months(
    first: tuple[int, int], last: tuple[int, int]
) -> Iterator[tuple[date, date]]:
    year, month = first
    while (year, month) <= last:
        following = (year + month // 12, month % 12 + 1)
        yield date(year, month, 1), date(*following, 1)
        year, month = following


def _monthly(
    hydro: int,
    first: tuple[int, int],
    last: tuple[int, int],
    value: Callable[[int, int], float],
) -> list[Row]:
    return [
        (hydro, start, end, value(start.year, start.month))
        for start, end in _months(first, last)
    ]


def _occurrences(
    rows: Sequence[Row],
    month_start: Mapping[int, int] = CALENDAR_MONTHS,
    history_years: tuple[int, int] | None = None,
) -> HistoricalInflowSample:
    return historical_occurrences(_frame(rows), month_start, 12, history_years)


def _cell(
    sample: HistoricalInflowSample, hydro: int, year: int, month: int, first_year: int
) -> float:
    """The cell of a set whose axis opens in January of *first_year*."""
    scenarios = sample.scenarios
    entity = int(np.flatnonzero(scenarios.entity_ids == hydro)[0])
    return float(scenarios.values[0, (year - first_year) * 12 + month - 1, entity])


def _write_history(tmp_path: Path, frame: pl.DataFrame) -> Path:
    (tmp_path / "scenarios").mkdir(parents=True, exist_ok=True)
    frame.write_parquet(tmp_path / "scenarios" / "inflow_history.parquet")
    return tmp_path / "output"


def _monthly_seasons(month_start: Mapping[int, int] = CALENDAR_MONTHS) -> StageSeasons:
    return StageSeasons(
        cycle_type="monthly",
        labels={season: str(season) for season in month_start},
        month_start=dict(month_start),
        stage_season={0: 0},
        stage_hours={},
    )


def _same(actual: float | None, expected: float) -> bool:
    if actual is None or math.isnan(actual):
        return math.isnan(expected)
    return abs(actual - expected) <= 1e-12


@pytest.mark.parametrize("with_gaps", [False, True], ids=["complete", "with gaps"])
def test_moments_and_autocorrelation_match_the_reference_to_1e_12(
    with_gaps: bool,
) -> None:
    rng = np.random.default_rng(SEED)
    hydros = (3, 7, 9)
    data = rng.lognormal(mean=5.0, sigma=0.5, size=(40 * 12, 3))
    if with_gaps:
        data[rng.random(data.shape) < 0.08] = np.nan
    rows: list[Row] = []
    for index, (start, end) in enumerate(_months((1980, 1), (2019, 12))):
        rows += [
            (hydro, start, end, float(data[index, e]))
            for e, hydro in enumerate(hydros)
            if not math.isnan(data[index, e])
        ]

    scenarios = _occurrences(rows).scenarios

    season_ids = np.arange(40 * 12) % 12
    moments = {
        (row["indicator"], row["entity_id"], row["season_id"]): row["value"]
        for row in season_moment_rows(scenarios).iter_rows(named=True)
    }
    compared = 0
    for e, hydro in enumerate(hydros):
        for season in range(12):
            x = data[season_ids == season, e]
            reference = weighted_moments_reference(x, np.ones(x.size))
            for name, expected in zip(
                ("mean", "std", "skewness", "negative_fraction"), reference, strict=True
            ):
                assert _same(moments[name, hydro, season], expected)
                compared += 1
    assert compared == 3 * 12 * 4
    correlations = {
        (row["entity_id"], row["season_id"], row["lag"]): (
            row["value"],
            row["sample_size"],
        )
        for row in autocorrelation_rows(scenarios, max_lag=12).iter_rows(named=True)
    }
    for e, hydro in enumerate(hydros):
        reference = periodic_acf_reference(
            data[None, :, e], season_ids, np.ones(1), 12, 12
        )
        for (season, lag), (expected, pairs) in reference.items():
            value, sample_size = correlations[hydro, season, lag]
            assert _same(value, expected)
            assert sample_size == pairs
    if with_gaps:
        assert any(size < 40 for _, size in correlations.values())


def test_the_set_is_one_trajectory_of_weight_one_that_compares_every_occurrence() -> (
    None
):
    sample = _occurrences(_monthly(3, (2000, 1), (2001, 12), lambda y, m: 10.0 * m))

    scenarios = sample.scenarios

    assert scenarios.origin == "inflow_history"
    assert scenarios.values.shape == (1, 24, 1)
    assert scenarios.weights.tolist() == [1.0]
    assert scenarios.compare_start.tolist() == [0]
    assert scenarios.cycle_length == 12
    assert scenarios.entity_ids.tolist() == [3]
    assert scenarios.season_ids.tolist() == list(range(12)) * 2
    assert sample.partial_months == {}


def test_the_sample_names_the_first_and_last_year_with_a_month_covered_whole() -> None:
    rows = _monthly(3, (2000, 3), (2002, 11), lambda y, m: 10.0 * m)

    assert _occurrences(rows).years == (2000, 2002)
    assert _occurrences(rows, history_years=(2001, 2001)).years == (2001, 2001)


def test_a_sample_without_a_month_covered_whole_names_no_year() -> None:
    rows = [(3, date(2000, 1, 1), date(2000, 1, 15), 10.0)]

    assert _occurrences(rows).years is None


def test_a_study_that_opens_in_june_still_gives_june_the_season_of_month_start_6(
    tmp_path: Path,
) -> None:
    study = [
        {
            "id": stage,
            "season_id": (5 + stage) % 12,
            "blocks": [{"id": 0, "hours": 720}],
        }
        for stage in range(12)
    ]
    (tmp_path / "stages.json").write_text(
        json.dumps(
            {"stages": study, "season_definitions": monthly_season_definitions()}
        ),
        encoding="utf-8",
    )
    output_dir = _write_history(
        tmp_path, _frame(_monthly(3, (2000, 1), (2002, 12), lambda y, m: float(m)))
    )
    seasons = read_novomodelo_stage_seasons(output_dir)
    assert seasons is not None
    assert seasons.stage_season[0] == 5

    sample = read_historical_inflow_scenarios(output_dir, seasons, None)

    assert sample is not None
    values = sample.scenarios.values[0, :, 0]
    june = np.arange(36) % 12 == 5
    assert sample.scenarios.season_ids[june].tolist() == [5, 5, 5]
    assert values[june].tolist() == [6.0, 6.0, 6.0]
    assert sample.scenarios.season_ids[0] == 0


def test_a_cycle_that_opens_in_june_starts_and_ends_the_axis_at_its_season_0() -> None:
    june_first = {season: (season + 5) % 12 + 1 for season in range(12)}

    sample = _occurrences(
        _monthly(3, (1990, 8), (1992, 2), lambda y, m: float(m)), june_first
    )

    scenarios = sample.scenarios
    assert scenarios.values.shape == (1, 24, 1)
    assert scenarios.season_ids.tolist() == list(range(12)) * 2
    months = scenarios.values[0, :, 0]
    assert np.isnan(months[:2]).all()
    assert months[2:21].tolist() == [8, 9, 10, 11, 12] + list(range(1, 13)) + [1, 2]
    assert np.isnan(months[21:]).all()


def test_weekly_windows_give_the_day_weighted_mean_of_the_month() -> None:
    weeks = [
        (3, date(2020, 3, 1), date(2020, 3, 8), 10.0),
        (3, date(2020, 3, 8), date(2020, 3, 15), 20.0),
        (3, date(2020, 3, 15), date(2020, 3, 22), 30.0),
        (3, date(2020, 3, 22), date(2020, 4, 1), 40.0),
    ]

    sample = _occurrences(weeks)

    assert sample.partial_months == {}
    assert _cell(sample, 3, 2020, 3, 2020) == pytest.approx(
        (70 + 140 + 210 + 400) / 31, abs=1e-12
    )


def test_a_window_across_months_counts_its_days_in_each_month_it_touches() -> None:
    rows = [
        (3, date(2020, 1, 1), date(2020, 1, 15), 10.0),
        (3, date(2020, 1, 15), date(2020, 2, 15), 50.0),
        (3, date(2020, 2, 15), date(2020, 3, 1), 30.0),
    ]

    sample = _occurrences(rows)

    assert sample.partial_months == {}
    assert _cell(sample, 3, 2020, 1, 2020) == pytest.approx(
        (14 * 10 + 17 * 50) / 31, abs=1e-12
    )
    assert _cell(sample, 3, 2020, 2, 2020) == pytest.approx(
        (14 * 50 + 15 * 30) / 29, abs=1e-12
    )


def test_a_window_across_months_with_nothing_around_it_leaves_both_months_partial() -> (
    None
):
    sample = _occurrences([(3, date(2020, 1, 15), date(2020, 2, 15), 50.0)])

    assert sample.partial_months == {3: 2}
    assert sample.scenarios.entity_ids.tolist() == []


def _three_plants_with_a_short_march_for_plant_7() -> list[Row]:
    rows: list[Row] = []
    for hydro in (3, 7, 9):
        rows += [
            row
            for row in _monthly(hydro, (1979, 1), (1981, 12), lambda y, m: 100.0 + m)
            if not (hydro == 7 and row[1] == date(1980, 3, 1))
        ]
    return rows + [(7, date(1980, 3, 1), date(1980, 3, 25), 10.0)]


def test_a_month_covered_in_part_is_nan_for_that_plant_alone() -> None:
    sample = _occurrences(_three_plants_with_a_short_march_for_plant_7())

    assert sample.partial_months == {7: 1}
    assert math.isnan(_cell(sample, 7, 1980, 3, 1979))
    assert _cell(sample, 3, 1980, 3, 1979) == pytest.approx(103.0)
    assert _cell(sample, 9, 1980, 3, 1979) == pytest.approx(103.0)
    assert _cell(sample, 7, 1980, 2, 1979) == pytest.approx(102.0)
    assert np.isnan(sample.scenarios.values).sum() == 1


def test_a_year_without_rows_for_a_plant_is_nan_and_adds_no_partial_month() -> None:
    rows = [
        row
        for row in _three_plants_with_a_short_march_for_plant_7()
        if not (row[0] == 7 and row[1].year == 1980 and row[1] != date(1980, 3, 1))
    ]

    sample = _occurrences(rows)

    assert sample.partial_months == {7: 1}
    year_1980 = [_cell(sample, 7, 1980, month, 1979) for month in range(1, 13)]
    assert all(math.isnan(cell) for cell in year_1980)
    assert not any(
        math.isnan(_cell(sample, 3, 1980, month, 1979)) for month in range(1, 13)
    )


def test_a_month_no_window_touches_is_nan_and_not_counted() -> None:
    rows = [
        row
        for row in _monthly(3, (2000, 1), (2001, 12), lambda y, m: 5.0)
        if row[1] != date(2000, 6, 1)
    ]

    sample = _occurrences(rows)

    assert sample.partial_months == {}
    assert math.isnan(_cell(sample, 3, 2000, 6, 2000))
    assert np.isnan(sample.scenarios.values).sum() == 1


def test_a_plant_with_no_month_covered_whole_is_counted_but_has_no_entity() -> None:
    rows = _monthly(3, (2000, 1), (2000, 12), lambda y, m: 5.0) + [
        (11, date(2000, 2, 1), date(2000, 2, 10), 1.0),
        (11, date(2000, 5, 1), date(2000, 5, 10), 1.0),
    ]

    sample = _occurrences(rows)

    assert sample.partial_months == {11: 2}
    assert sample.scenarios.entity_ids.tolist() == [3]


def test_the_year_window_applies_before_partial_months_are_counted() -> None:
    rows = _monthly(7, (1980, 1), (1990, 12), lambda y, m: 5.0)
    rows = [row for row in rows if row[1] not in (date(1980, 3, 1), date(1985, 3, 1))]
    rows += [
        (7, date(1980, 3, 1), date(1980, 3, 10), 1.0),
        (7, date(1985, 3, 1), date(1985, 3, 10), 1.0),
    ]

    assert _occurrences(rows).partial_months == {7: 2}
    assert _occurrences(rows, history_years=(1984, 1990)).partial_months == {7: 1}


def test_a_history_without_a_window_gives_a_set_without_occurrences() -> None:
    sample = _occurrences([])

    assert sample.scenarios.values.shape == (1, 0, 0)
    assert sample.partial_months == {}


def test_partial_months_are_ordered_by_plant() -> None:
    rows = [
        (9, date(2000, 1, 1), date(2000, 1, 2), 1.0),
        (3, date(2000, 1, 1), date(2000, 1, 2), 1.0),
    ]

    assert list(_occurrences(rows).partial_months) == [3, 9]


def test_the_axis_spans_whole_cycles_and_the_edge_months_are_nan(
    tmp_path: Path,
) -> None:
    rows = [
        row
        for hydro in (3, 7)
        for row in _monthly(hydro, (1931, 4), (2020, 8), lambda y, m: float(y + m))
    ]
    output_dir = _write_history(tmp_path, _frame(rows))

    sample = read_historical_inflow_scenarios(output_dir, _monthly_seasons(), None)

    assert sample is not None
    values = sample.scenarios.values[0]
    assert values.shape == (1080, 2)
    assert np.isnan(values[:3]).all()
    assert np.isnan(values[-4:]).all()
    assert np.isfinite(values[3:-4]).all()
    assert sample.partial_months == {}
    assert values[3, 0] == 1931 + 4


def test_the_year_window_keeps_the_months_that_start_in_it(tmp_path: Path) -> None:
    rows = _monthly(3, (1931, 4), (2020, 8), lambda y, m: float(y))
    output_dir = _write_history(tmp_path, _frame(rows))

    sample = read_historical_inflow_scenarios(
        output_dir, _monthly_seasons(), (1950, 1959)
    )

    assert sample is not None
    values = sample.scenarios.values[0, :, 0]
    assert values.shape == (120,)
    assert values.tolist() == [float(1950 + t // 12) for t in range(120)]


def test_no_history_file_gives_none(tmp_path: Path) -> None:
    assert (
        read_historical_inflow_scenarios(tmp_path / "output", _monthly_seasons(), None)
        is None
    )


def test_a_column_beyond_the_four_is_not_read(tmp_path: Path) -> None:
    frame = _frame(_monthly(3, (2000, 1), (2000, 12), lambda y, m: 5.0)).with_columns(
        note=pl.lit("x")
    )
    output_dir = _write_history(tmp_path, frame)

    sample = read_historical_inflow_scenarios(output_dir, _monthly_seasons(), None)

    assert sample is not None
    assert sample.scenarios.values.shape == (1, 12, 1)


_OVERLAP = [
    (3, date(2000, 1, 1), date(2000, 1, 20), 1.0),
    (3, date(2000, 1, 15), date(2000, 2, 1), 2.0),
]
_NAN_VALUE = [(3, date(2000, 1, 1), date(2000, 2, 1), math.nan)]
_INFINITE_VALUE = [(3, date(2000, 1, 1), date(2000, 2, 1), math.inf)]
_INVERTED = [(3, date(2000, 2, 1), date(2000, 1, 1), 1.0)]
_EMPTY_WINDOW = [(3, date(2000, 1, 1), date(2000, 1, 1), 1.0)]
_OVERLAP_OF_PLANT_7_BEHIND_PLANT_3 = [
    (3, date(2000, 1, 1), date(2000, 2, 1), 1.0),
    (7, date(2000, 1, 1), date(2000, 1, 20), 1.0),
    (7, date(2000, 1, 19), date(2000, 2, 1), 1.0),
]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (_OVERLAP, "hydro_id 3 has a window that overlaps the one before it"),
        (_OVERLAP_OF_PLANT_7_BEHIND_PLANT_3, "hydro_id 7 has a window that overlaps"),
        (_NAN_VALUE, "has a value_m3s that is not finite"),
        (_INFINITE_VALUE, "has a value_m3s that is not finite"),
        (_INVERTED, "does not end after it starts"),
        (_EMPTY_WINDOW, "does not end after it starts"),
    ],
    ids=["overlap", "overlap of a later plant", "nan", "infinite", "inverted", "empty"],
)
def test_a_file_the_engine_refuses_is_refused(
    tmp_path: Path, rows: list[Row], message: str
) -> None:
    output_dir = _write_history(tmp_path, _frame(rows))

    with pytest.raises(NovomodeloReadError, match=message):
        read_historical_inflow_scenarios(output_dir, _monthly_seasons(), None)


def test_overlapping_windows_are_found_whatever_the_row_order(tmp_path: Path) -> None:
    output_dir = _write_history(tmp_path, _frame(_OVERLAP[::-1]))

    with pytest.raises(NovomodeloReadError, match="overlaps the one before it"):
        read_historical_inflow_scenarios(output_dir, _monthly_seasons(), None)


def test_adjacent_windows_are_not_an_overlap(tmp_path: Path) -> None:
    rows = [
        (3, date(2000, 1, 1), date(2000, 1, 15), 1.0),
        (3, date(2000, 1, 15), date(2000, 2, 1), 1.0),
    ]
    output_dir = _write_history(tmp_path, _frame(rows))

    sample = read_historical_inflow_scenarios(output_dir, _monthly_seasons(), None)

    assert sample is not None
    assert sample.scenarios.values[0, 0, 0] == pytest.approx(1.0)


def test_a_null_in_a_column_is_refused(tmp_path: Path) -> None:
    frame = _frame(_monthly(3, (2000, 1), (2000, 3), lambda y, m: 5.0)).with_columns(
        pl.when(pl.col("start_date") == date(2000, 2, 1))
        .then(None)
        .otherwise(pl.col("value_m3s"))
        .alias("value_m3s")
    )
    output_dir = _write_history(tmp_path, frame)

    with pytest.raises(NovomodeloReadError, match="holds a null"):
        read_historical_inflow_scenarios(output_dir, _monthly_seasons(), None)


def test_a_missing_column_is_refused(tmp_path: Path) -> None:
    frame = _frame(_monthly(3, (2000, 1), (2000, 3), lambda y, m: 5.0)).drop(
        "value_m3s"
    )
    output_dir = _write_history(tmp_path, frame)

    with pytest.raises(NovomodeloReadError, match="Failed to read .*inflow_history"):
        read_historical_inflow_scenarios(output_dir, _monthly_seasons(), None)


def test_a_column_of_another_type_is_refused(tmp_path: Path) -> None:
    frame = _frame(_monthly(3, (2000, 1), (2000, 3), lambda y, m: 5.0)).with_columns(
        pl.col("hydro_id").cast(pl.Int64)
    )
    output_dir = _write_history(tmp_path, frame)

    with pytest.raises(NovomodeloReadError, match="hydro_id is Int64, not Int32"):
        read_historical_inflow_scenarios(output_dir, _monthly_seasons(), None)


def test_an_unreadable_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "inflow_history.parquet").write_bytes(b"not parquet")

    with pytest.raises(NovomodeloReadError, match="Failed to read .*inflow_history"):
        read_historical_inflow_scenarios(tmp_path / "output", _monthly_seasons(), None)


def test_a_cycle_that_is_not_monthly_is_refused() -> None:
    with pytest.raises(ValueError, match="monthly cycle of 12 seasons, got 13"):
        historical_occurrences(_frame([]), CALENDAR_MONTHS, 13, None)


def test_a_month_start_that_names_eleven_months_is_refused() -> None:
    with pytest.raises(ValueError, match="each calendar month 1..12 exactly once"):
        historical_occurrences(
            _frame([]), {season: season + 1 for season in range(11)}, 12, None
        )


def test_the_rebuild_is_logged_at_debug_and_marked_as_a_novomodelo_gap(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rows = [
        row
        for hydro in (3, 7, 9)
        for row in _monthly(hydro, (2000, 1), (2000, 12), lambda y, m: 5.0)
    ]

    with caplog.at_level(logging.DEBUG, logger=inflow_scenarios.__name__):
        _occurrences(rows)

    assert [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG
    ] == ["Rebuilding the inflow estimation sample of 3 plants."]
    assert (
        inspect.getsource(inflow_scenarios).count("TRACKED NOVOMODELO-GAP (C56)") == 1
    )


def test_the_set_is_a_built_inflow_scenario_set() -> None:
    sample = _occurrences(_monthly(3, (2000, 1), (2000, 12), lambda y, m: 5.0))

    assert isinstance(sample.scenarios, InflowScenarioSet)
    assert not sample.scenarios.values.flags.writeable
