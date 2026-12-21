"""Calendar-month arithmetic shared by both conversion tracks and the exports."""

from __future__ import annotations

import calendar
from datetime import date


def month_hours(year: int, month: int) -> float:
    """The hours of calendar month *month* of *year*: its days times 24.

    Raises:
        ValueError: *month* is outside 1-12.
    """
    return float(calendar.monthrange(year, month)[1] * 24)


def first_of_next_month(day: date) -> date:
    """The first day of the calendar month after *day*'s month."""
    return date(day.year + (day.month == 12), day.month % 12 + 1, 1)
