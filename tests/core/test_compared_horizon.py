"""Tier-1 tests for ``core.compared_horizon``: the study-horizon record of a
``compare newave`` dataset, its JSON form, its gates and its metadata accessor."""

from __future__ import annotations

import json

import pytest

from novomodelo_bridge.core.compared_horizon import (
    METADATA_KEY,
    ComparedHorizon,
    compared_horizon_of,
    month_label,
)


def _month(stage: int) -> str:
    """The ``YYYY-MM`` of 0-based *stage* in a case that starts in August 2026."""
    year, month = divmod(2026 * 12 + 7 + stage, 12)
    return f"{year}-{month + 1:02d}"


def _record(
    study_months: int,
    deck_study_months: int,
    post_study_months: int,
    deck_post_study_months: int,
) -> ComparedHorizon:
    return ComparedHorizon(
        study_months=study_months,
        deck_study_months=deck_study_months,
        transition_month=_month(study_months),
        deck_study_end_month=_month(deck_study_months - 1),
        post_study_months=post_study_months,
        deck_post_study_months=deck_post_study_months,
        case_end_month=_month(study_months + post_study_months - 1),
    )


def test_the_record_round_trips_through_json() -> None:
    record = _record(36, 53, 18, 60)

    assert ComparedHorizon.from_dict(json.loads(json.dumps(record.to_dict()))) == record


def test_from_dict_refuses_a_record_missing_a_field() -> None:
    data = _record(36, 53, 18, 60).to_dict()
    del data["case_end_month"]

    with pytest.raises(KeyError, match="case_end_month"):
        ComparedHorizon.from_dict(data)


@pytest.mark.parametrize(
    ("months", "expected"),
    [
        pytest.param((53, 53, 60, 60), (False, False, False), id="deck"),
        pytest.param((36, 53, 60, 60), (True, False, True), id="shortened"),
        pytest.param((53, 53, 48, 60), (False, True, True), id="post-study-changed"),
        pytest.param((36, 53, 18, 60), (True, True, True), id="both"),
        pytest.param((53, 53, 0, 60), (False, True, True), id="no-post-study"),
    ],
)
def test_the_gates_follow_the_months(
    months: tuple[int, int, int, int], expected: tuple[bool, bool, bool]
) -> None:
    record = _record(*months)

    assert (
        record.is_shortened,
        record.post_study_changed,
        record.differs_from_deck,
    ) == expected


@pytest.mark.parametrize(
    ("month", "expected"),
    [
        pytest.param("2030-12", "Dec 2030", id="2030-12"),
        pytest.param("2026-01", "Jan 2026", id="2026-01"),
    ],
)
def test_month_label_names_the_month_in_english(month: str, expected: str) -> None:
    assert month_label(month) == expected


@pytest.mark.parametrize("month", ["2030-00", "2030-13"])
def test_month_label_refuses_a_month_out_of_range(month: str) -> None:
    with pytest.raises(ValueError, match=month):
        month_label(month)


def test_compared_horizon_of_reads_the_stored_record() -> None:
    record = _record(36, 53, 18, 60)

    stored = compared_horizon_of({METADATA_KEY: record.to_dict(), "tolerance": 0.05})

    assert stored == record


def test_compared_horizon_of_is_none_without_a_record() -> None:
    assert compared_horizon_of({"tolerance": 0.05}) is None


def test_compared_horizon_of_refuses_a_record_that_is_not_a_dict() -> None:
    with pytest.raises(TypeError, match="list"):
        compared_horizon_of({METADATA_KEY: []})
