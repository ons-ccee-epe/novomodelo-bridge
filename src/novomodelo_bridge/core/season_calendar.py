"""Canonical block-name and season-label conventions shared across the
conversion tracks."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date

from novomodelo_bridge.core.inflow_windows import month_window

_SINGLE_BLOCK_NAMES = ["SINGLE"]
_TWO_BLOCK_NAMES = ["HEAVY", "LIGHT"]
_THREE_BLOCK_NAMES = ["HEAVY", "MEDIUM", "LIGHT"]


def block_names(n: int) -> list[str]:
    """Return a canonical list of block names for *n* blocks.

    Falls back to ``"BLOCK_0"``, ``"BLOCK_1"``, … for uncommon counts.
    """
    if n == 1:
        return _SINGLE_BLOCK_NAMES
    if n == 2:
        return _TWO_BLOCK_NAMES
    if n == 3:
        return _THREE_BLOCK_NAMES
    return [f"BLOCK_{i}" for i in range(n)]


MONTH_LABELS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def monthly_season_definitions() -> dict:
    """Return the canonical calendar-monthly ``season_definitions`` block.

    Twelve seasons with 0-based ids (Jan=0 … Dec=11), shared by every
    converter family so the season convention has a single source.
    """
    return {
        "cycle_type": "monthly",
        "seasons": [
            {"id": i, "month_start": i + 1, "label": MONTH_LABELS[i]} for i in range(12)
        ],
    }


def calendar_month_seasons(month_start: Mapping[int, int]) -> dict[int, int]:
    """Map each calendar month (1..12) to its ``season_id``.

    *month_start* is ``season_id -> month_start`` of a monthly cycle.

    Raises:
        ValueError: when the 12 calendar months do not each appear exactly once.
    """
    if sorted(month_start.values()) != list(range(1, 13)):
        raise ValueError(
            "month_start must name each calendar month 1..12 exactly once, "
            f"got {sorted(month_start.values())}"
        )
    return dict(sorted((month, season) for season, month in month_start.items()))


def month_day_spans(start: date, end: date) -> list[tuple[int, int, int]]:
    """The ``(year, month, days)`` that the window ``[start, end)`` covers, in
    order. *end* is exclusive.

    Raises:
        ValueError: when *end* is not after *start*.
    """
    if end <= start:
        raise ValueError(f"end {end} must be after start {start}")
    spans: list[tuple[int, int, int]] = []
    cursor = start
    while cursor < end:
        month_end = month_window(cursor.year, cursor.month)[1]
        stop = min(end, month_end)
        spans.append((cursor.year, cursor.month, (stop - cursor).days))
        cursor = stop
    return spans
