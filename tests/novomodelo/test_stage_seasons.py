"""Tests for :func:`read_novomodelo_stage_seasons`, the season of each study
stage read from a case's ``stages.json``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from novomodelo_bridge.core.season_calendar import (
    MONTH_LABELS,
    monthly_season_definitions,
)
from novomodelo_bridge.novomodelo.readers import (
    StageSeasons,
    read_novomodelo_stage_seasons,
)


def _stage(stage_id: int, season_id: int | None, *hours: float) -> dict:
    stage: dict = {
        "id": stage_id,
        "blocks": [{"id": block, "hours": h} for block, h in enumerate(hours)],
    }
    if season_id is not None:
        stage["season_id"] = season_id
    return stage


def _write_stages(directory: Path, stages: list[dict], **extra: object) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "stages.json").write_text(
        json.dumps({"stages": stages, **extra}), encoding="utf-8"
    )


def _read(tmp_path: Path) -> StageSeasons:
    seasons = read_novomodelo_stage_seasons(tmp_path / "output")
    assert seasons is not None
    return seasons


def test_monthly_case_reads_the_cycle_the_labels_and_each_stage(
    tmp_path: Path,
) -> None:
    _write_stages(
        tmp_path,
        [_stage(0, 5, 300, 444), _stage(1, 6, 300, 444), _stage(2, 6, 300, 444)],
        season_definitions=monthly_season_definitions(),
    )

    seasons = _read(tmp_path)

    assert seasons.cycle_type == "monthly"
    assert seasons.cycle_length == 12
    assert seasons.labels[5] == MONTH_LABELS[5]
    assert seasons.month_start[5] == 6
    assert seasons.stage_season == {0: 5, 1: 6, 2: 6}
    assert seasons.stage_hours[1] == 744.0
    assert seasons.stages_by_season() == {5: [0], 6: [1, 2]}


def test_season_follows_the_stage_id_not_its_position(tmp_path: Path) -> None:
    _write_stages(tmp_path, [_stage(7, 2, 1), _stage(3, 4, 1), _stage(5, 2, 1)])

    seasons = _read(tmp_path)

    assert seasons.stage_season == {7: 2, 3: 4, 5: 2}
    assert seasons.stages_by_season() == {2: [7, 5], 4: [3]}


def test_stage_without_a_season_is_left_out(tmp_path: Path) -> None:
    _write_stages(tmp_path, [_stage(0, None, 10), _stage(1, 3, 20)])

    seasons = _read(tmp_path)

    assert seasons.stage_season == {1: 3}
    assert seasons.stage_hours == {0: 10.0, 1: 20.0}


def test_stage_hours_sum_the_blocks_of_each_stage(tmp_path: Path) -> None:
    _write_stages(tmp_path, [_stage(0, 0, 100.5, 200.25, 400.25), _stage(1, 1, 720)])

    assert _read(tmp_path).stage_hours == {0: 701.0, 1: 720.0}


def test_stage_without_blocks_has_no_hours(tmp_path: Path) -> None:
    _write_stages(tmp_path, [{"id": 0, "season_id": 0}, _stage(1, 1, 720)])

    seasons = _read(tmp_path)

    assert seasons.stage_season == {0: 0, 1: 1}
    assert seasons.stage_hours == {1: 720.0}


def test_case_without_season_definitions_labels_the_seen_ids(tmp_path: Path) -> None:
    _write_stages(tmp_path, [_stage(0, 5, 1), _stage(1, 6, 1), _stage(2, 5, 1)])

    seasons = _read(tmp_path)

    assert seasons.cycle_type is None
    assert seasons.labels == {5: "5", 6: "6"}
    assert seasons.month_start == {}
    assert seasons.cycle_length == 7


def test_null_season_definitions_read_as_absent(tmp_path: Path) -> None:
    _write_stages(tmp_path, [_stage(0, 1, 1)], season_definitions=None)

    seasons = _read(tmp_path)

    assert seasons.cycle_type is None
    assert seasons.labels == {1: "1"}


def test_custom_cycle_keeps_its_own_length_labels_and_month_starts(
    tmp_path: Path,
) -> None:
    definitions = {
        "cycle_type": "custom",
        "seasons": [
            {"id": 0, "label": "Wet", "month_start": 11},
            {"id": 1, "label": "Dry"},
            {"id": 2},
        ],
    }
    _write_stages(tmp_path, [_stage(0, 1, 1)], season_definitions=definitions)

    seasons = _read(tmp_path)

    assert seasons.cycle_type == "custom"
    assert seasons.cycle_length == 3
    assert seasons.labels == {0: "Wet", 1: "Dry", 2: "2"}
    assert seasons.month_start == {0: 11}


def test_case_directory_file_is_read_before_the_output_directory_file(
    tmp_path: Path,
) -> None:
    _write_stages(tmp_path, [_stage(0, 1, 1)])
    _write_stages(tmp_path / "output", [_stage(0, 9, 1)])

    assert _read(tmp_path).stage_season == {0: 1}


def test_unreadable_file_is_skipped_for_the_next_one(tmp_path: Path) -> None:
    (tmp_path / "stages.json").write_text("not json", encoding="utf-8")
    _write_stages(tmp_path / "output", [_stage(0, 9, 1)])

    assert _read(tmp_path).stage_season == {0: 9}


def test_file_without_a_season_is_skipped_for_the_next_one(tmp_path: Path) -> None:
    _write_stages(tmp_path, [_stage(0, None, 1)])
    _write_stages(tmp_path / "output", [_stage(0, 9, 1)])

    assert _read(tmp_path).stage_season == {0: 9}


def test_case_without_stages_file_reads_as_none(tmp_path: Path) -> None:
    assert read_novomodelo_stage_seasons(tmp_path / "output") is None


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"stages": [_stage(0, None, 1), _stage(1, None, 1)]}),
        json.dumps({"stages": []}),
        json.dumps([]),
        "not json",
    ],
    ids=["no-season-id", "no-stages", "not-an-object", "not-json"],
)
def test_file_without_any_stage_season_reads_as_none(
    tmp_path: Path, content: str
) -> None:
    (tmp_path / "stages.json").write_text(content, encoding="utf-8")

    assert read_novomodelo_stage_seasons(tmp_path / "output") is None
