"""The transition marker of the compare report's per-stage charts."""

from __future__ import annotations

import copy

import pytest

from novomodelo_bridge.comparators.charts._shared import mark_transition
from novomodelo_bridge.comparators.charts.names import ChartNames
from novomodelo_bridge.core.compared_horizon import ComparedHorizon
from novomodelo_bridge.ui.theme import TRANSITION_LINE_COLOR

SHORTENED = ComparedHorizon(36, 53, "2029-08", "2030-12", 18, 60, "2031-01")
POST_ONLY = ComparedHorizon(53, 53, "2031-01", "2030-12", 48, 60, "2034-12")


def _shape(suffix: str = "") -> dict:
    return {
        "type": "line",
        "xref": f"x{suffix}",
        "yref": f"y{suffix} domain",
        "x0": 35.5,
        "x1": 35.5,
        "y0": 0,
        "y1": 1,
        "line": {"color": TRANSITION_LINE_COLOR, "width": 1.5, "dash": "dot"},
    }


@pytest.mark.parametrize("record", [None, POST_ONLY], ids=["no-record", "post-only"])
def test_no_record_leaves_the_layout_unchanged(record):
    layout = {"xaxis": {"title": "Stage"}}
    before = copy.deepcopy(layout)
    mark_transition(layout, record)
    assert layout == before


def test_a_post_study_change_alone_leaves_the_layout_unchanged():
    layout = {"xaxis": {"title": "Stage"}}
    mark_transition(layout, POST_ONLY)
    assert "shapes" not in layout
    assert "annotations" not in layout


def test_a_shortened_study_draws_a_dotted_line_before_the_first_post_study_stage():
    layout = {"xaxis": {"title": "Stage"}}
    mark_transition(layout, SHORTENED)
    assert layout["shapes"] == [_shape()]
    assert len(layout["annotations"]) == 1


def test_every_facet_gets_a_line_and_only_the_first_a_label():
    layout = {f"xaxis{n}" if n > 1 else "xaxis": {} for n in range(1, 5)}
    layout["yaxis"] = {}
    mark_transition(layout, SHORTENED)
    assert [(s["xref"], s["yref"]) for s in layout["shapes"]] == [
        ("x", "y domain"),
        ("x2", "y2 domain"),
        ("x3", "y3 domain"),
        ("x4", "y4 domain"),
    ]
    assert len(layout["annotations"]) == 1
    assert layout["annotations"][0]["xref"] == "x"


def test_a_layout_without_an_axis_is_marked_on_the_first_axis():
    layout: dict = {}
    mark_transition(layout, SHORTENED)
    assert [(s["xref"], s["yref"]) for s in layout["shapes"]] == [("x", "y domain")]


def test_existing_shapes_and_annotations_are_kept():
    old_shape = {"type": "line", "x0": 1}
    old_note = {"text": "bound"}
    layout = {"xaxis": {}, "shapes": [old_shape], "annotations": [old_note]}
    mark_transition(layout, SHORTENED)
    assert layout["shapes"][0] == old_shape
    assert len(layout["shapes"]) == 2
    assert layout["annotations"][0] == old_note
    assert len(layout["annotations"]) == 2


@pytest.mark.parametrize(
    ("record", "anchor"),
    [
        (ComparedHorizon(12, 53, "2027-08", "2030-12", 60, 60, "2032-07"), "left"),
        (SHORTENED, "right"),
        (ComparedHorizon(36, 53, "2029-08", "2030-12", 0, 60, "2029-07"), "right"),
    ],
    ids=["short-study", "long-study", "no-post-study"],
)
def test_the_label_sits_on_the_longer_side_of_the_line(record, anchor):
    layout = {"xaxis": {}}
    mark_transition(layout, record)
    assert layout["annotations"][0]["xanchor"] == anchor


def test_the_label_names_the_candidate_and_both_study_ends():
    layout = {"xaxis": {}}
    mark_transition(layout, SHORTENED)
    note = layout["annotations"][0]
    assert note["text"] == "Novomodelo study ends"
    assert note["hovertext"] == (
        "The Novomodelo study ends before Aug 2029 (stage 36); "
        "the deck's study ends in Dec 2030."
    )


def test_the_label_follows_the_chart_names():
    layout = {"xaxis": {}}
    mark_transition(layout, SHORTENED, names=ChartNames(candidate="Run B"))
    assert layout["annotations"][0]["text"] == "Run B study ends"
