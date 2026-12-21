"""Tests for core/calendar_months.py."""

from __future__ import annotations

from datetime import date

import pytest

from novomodelo_bridge.core.calendar_months import first_of_next_month, month_hours


@pytest.mark.parametrize(
    ("year", "month", "hours"),
    [
        pytest.param(2026, 8, 744.0, id="31-days"),
        pytest.param(2026, 6, 720.0, id="30-days"),
        pytest.param(2026, 2, 672.0, id="february"),
        pytest.param(2028, 2, 696.0, id="leap-february"),
    ],
)
def test_month_hours_are_the_days_of_the_month_times_24(
    year: int, month: int, hours: float
) -> None:
    assert month_hours(year, month) == hours


def test_month_hours_refuse_a_month_outside_the_calendar() -> None:
    with pytest.raises(ValueError, match="month"):
        month_hours(2026, 13)


@pytest.mark.parametrize(
    ("day", "next_first"),
    [
        pytest.param(date(2026, 6, 1), date(2026, 7, 1), id="first-day"),
        pytest.param(date(2026, 6, 27), date(2026, 7, 1), id="mid-month"),
        pytest.param(date(2026, 12, 31), date(2027, 1, 1), id="december"),
    ],
)
def test_first_of_next_month_rolls_into_the_next_calendar_month(
    day: date, next_first: date
) -> None:
    assert first_of_next_month(day) == next_first
