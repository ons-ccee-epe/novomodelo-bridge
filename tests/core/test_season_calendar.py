"""Tests for the calendar-month season map and the day split of a window."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from novomodelo_bridge.core.season_calendar import (
    calendar_month_seasons,
    month_day_spans,
    monthly_season_definitions,
)


def test_calendar_month_seasons_of_the_monthly_definitions_is_month_minus_one() -> None:
    month_start = {
        season["id"]: season["month_start"]
        for season in monthly_season_definitions()["seasons"]
    }

    assert calendar_month_seasons(month_start) == {m: m - 1 for m in range(1, 13)}


def test_calendar_month_seasons_follows_a_cycle_that_opens_in_june() -> None:
    month_start = {season: (season + 5) % 12 + 1 for season in range(12)}

    seasons = calendar_month_seasons(month_start)

    assert seasons[6] == 0
    assert seasons[5] == 11
    assert list(seasons) == list(range(1, 13))


@pytest.mark.parametrize(
    "month_start",
    [
        {i: i + 1 for i in range(11)},
        {i: i + 1 for i in range(13)},
        {**{i: i + 1 for i in range(11)}, 11: 5},
        {**{i: i + 1 for i in range(11)}, 11: 13},
    ],
    ids=["eleven months", "thirteen months", "repeated month", "month out of range"],
)
def test_calendar_month_seasons_refuses_months_not_named_exactly_once(
    month_start: dict[int, int],
) -> None:
    with pytest.raises(ValueError, match="each calendar month 1..12 exactly once"):
        calendar_month_seasons(month_start)


def test_month_day_spans_splits_a_window_across_months() -> None:
    assert month_day_spans(date(2020, 1, 15), date(2020, 3, 2)) == [
        (2020, 1, 17),
        (2020, 2, 29),
        (2020, 3, 1),
    ]


def test_month_day_spans_end_is_exclusive() -> None:
    assert month_day_spans(date(2021, 2, 1), date(2021, 3, 1)) == [(2021, 2, 28)]


def test_month_day_spans_of_a_single_day() -> None:
    assert month_day_spans(date(2021, 6, 30), date(2021, 7, 1)) == [(2021, 6, 1)]


def test_month_day_spans_crosses_a_year_end() -> None:
    assert month_day_spans(date(2020, 12, 20), date(2021, 1, 5)) == [
        (2020, 12, 12),
        (2021, 1, 4),
    ]


def test_month_day_spans_days_add_up_to_the_window_length() -> None:
    start, end = date(1999, 11, 17), date(2004, 3, 9)

    spans = month_day_spans(start, end)

    assert sum(days for _, _, days in spans) == (end - start).days
    assert spans[0][:2] == (1999, 11)
    assert spans[-1][:2] == (2004, 3)
    assert len(spans) == 53


def test_month_day_spans_covers_a_leap_february_whole() -> None:
    assert month_day_spans(date(2024, 2, 1), date(2024, 2, 1) + timedelta(days=29)) == [
        (2024, 2, 29)
    ]


@pytest.mark.parametrize("end", [date(2020, 1, 15), date(2020, 1, 14)])
def test_month_day_spans_refuses_a_window_that_is_not_forward(end: date) -> None:
    with pytest.raises(ValueError, match="must be after start"):
        month_day_spans(date(2020, 1, 15), end)
