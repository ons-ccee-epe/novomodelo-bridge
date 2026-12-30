"""The Overview tab's notes: the study-horizon note (which options it states, in what
order, and that it reads like the console) and the one-sided entities line."""

from __future__ import annotations

import contextlib
import html
import io
import re

import pytest
from rich.console import Console

from novomodelo_bridge.comparators.analyze import build_results_dataset
from novomodelo_bridge.comparators.charts.overview import (
    one_sided_overview_parts,
    study_horizon_parts,
)
from novomodelo_bridge.comparators.model import SideValue
from novomodelo_bridge.comparators.report_builder import build_comparison_tabs
from novomodelo_bridge.comparators.verdict import build_compare_verdict
from novomodelo_bridge.core.compared_horizon import METADATA_KEY, ComparedHorizon
from novomodelo_bridge.ui.compare_summary import print_results_summary_from_dataset
from novomodelo_bridge.ui.html.document import section_title
from tests.dashboard.test_chart_helpers import (
    _report_fixture_pct,
    _report_fixture_results,
)

DECK = ComparedHorizon(53, 53, "2031-01", "2030-12", 60, 60, "2035-12")
SHORT = ComparedHorizon(36, 53, "2029-08", "2030-12", 60, 60, "2034-07")
POST = ComparedHorizon(53, 53, "2031-01", "2030-12", 48, 60, "2034-12")
LONG_POST = ComparedHorizon(53, 53, "2031-01", "2030-12", 66, 60, "2036-06")
BOTH = ComparedHorizon(36, 53, "2029-08", "2030-12", 18, 60, "2031-01")
NO_POST = ComparedHorizon(53, 53, "2031-01", "2030-12", 0, 60, "2030-12")
ONE_POST = ComparedHorizon(53, 53, "2031-01", "2030-12", 1, 60, "2031-01")
SHORT_NO_POST = ComparedHorizon(36, 53, "2029-08", "2030-12", 0, 60, "2029-07")

_TITLE = section_title("Study horizon")
_OPEN = "Study months: 36, where the deck has 53. With 36 study months the policy "
_STUDY_TAIL = " The two runs' convergence bounds are totals over different horizons."
_POST_HEAD = (
    "the policy differs from NEWAVE's in every stage, most of all in the last "
    "study years. The post-study length shapes the future cost the policy carries "
    "into the study, and the two runs' convergence bounds are totals over "
    "different post-study lengths: the Novomodelo lower bound and cost totals "
    "cover "
)
_CLOSING_TAIL = (
    ". Only the months both runs have count in the gaps and the agreement; NEWAVE "
    "months published after the case's end are drawn without a Novomodelo pair."
)


def _p(text: str) -> str:
    return f'<p style="color:#374151;margin:0 0 12px">{text}</p>'


def _closing(month: str) -> str:
    return _p(f"This Novomodelo case ends in {month}{_CLOSING_TAIL}")


def _dataset(record: ComparedHorizon | None):
    dataset = build_results_dataset(
        _report_fixture_results(), _report_fixture_pct(), 0.05
    )
    if record is not None:
        dataset.metadata[METADATA_KEY] = record.to_dict()
    return dataset


def _values(*entities: tuple[str, int]) -> list[SideValue]:
    return [
        SideValue(entity_type, code, f"E{code}", stage, "v", "reference", 1.0)
        for entity_type, code in entities
        for stage in (0, 1)
    ]


def _linked_tabs(links: list[str]) -> list[str]:
    return [re.findall(r"showTab\('([a-z-]+)'", link)[0] for link in links]


@pytest.mark.parametrize(
    ("entities", "sentence", "tabs"),
    [
        (
            [("hydro", 1), ("hydro", 2), ("hydro", 3), ("bus", 9)],
            "3 hydro plants and 1 bus appear",
            ["tab-hydro-detail", "tab-system"],
        ),
        (
            [("thermal", 4)],
            "1 thermal plant appears",
            ["tab-thermal-detail"],
        ),
        (
            [("line", 0), ("bus", 8), ("bus", 9), ("thermal", 4), ("hydro", 1)],
            "1 hydro plant, 1 thermal plant, 2 buses and 1 line appear",
            ["tab-hydro-detail", "tab-thermal-detail", "tab-system", "tab-network"],
        ),
    ],
)
def test_the_one_sided_line_counts_each_entity_and_links_its_tab(
    entities: list[tuple[str, int]], sentence: str, tabs: list[str]
) -> None:
    line, *links = one_sided_overview_parts(_values(*entities))

    assert line == _p(f"{sentence} on one side only (not covered by the verdict).")
    assert _linked_tabs(links) == tabs


def test_no_one_sided_entity_adds_no_line() -> None:
    assert one_sided_overview_parts([]) == []
    assert one_sided_overview_parts(_values(("generic_constraint", 1))) == []


def test_no_record_adds_no_section() -> None:
    assert study_horizon_parts(None) == []


def test_the_deck_horizon_adds_no_section() -> None:
    assert study_horizon_parts(DECK) == []


def test_a_shortened_study_states_its_months_and_transition() -> None:
    assert study_horizon_parts(SHORT) == [
        _TITLE,
        _p(
            _OPEN
            + "differs from NEWAVE's in every stage, most of all from Aug 2029 on, "
            "where the Novomodelo post-study starts." + _STUDY_TAIL
        ),
        _closing("Jul 2034"),
    ]


@pytest.mark.parametrize(
    ("record", "count", "bias", "end"),
    [
        pytest.param(POST, 48, "down", "Dec 2034", id="shorter"),
        pytest.param(LONG_POST, 66, "up", "Jun 2036", id="longer"),
    ],
)
def test_a_changed_post_study_states_both_counts_and_the_bias(
    record: ComparedHorizon, count: int, bias: str, end: str
) -> None:
    assert study_horizon_parts(record) == [
        _TITLE,
        _p(
            f"Post-study months: {count}, where the deck has 60. "
            f"With {count} post-study months {_POST_HEAD}{count} post-study months "
            f"where NEWAVE's cover 60, which biases them {bias}."
        ),
        _closing(end),
    ]


def test_both_options_state_each_once_then_close_once() -> None:
    parts = study_horizon_parts(BOTH)

    assert len(parts) == 4
    assert parts[0] == _TITLE
    assert parts[1].startswith(_p("Study months: 36")[:-4])
    assert parts[2].startswith(_p("Post-study months: 18")[:-4])
    assert parts[3] == _closing("Jan 2031")
    assert "".join(parts).count("This Novomodelo case ends in") == 1


@pytest.mark.parametrize(
    ("horizon", "present", "absent"),
    [
        pytest.param(
            NO_POST,
            (
                "With 0 post-study months",
                "cover 0 post-study months",
                "With no post-study at all, stored water has no value at the case's end.",
            ),
            (),
            id="none",
        ),
        pytest.param(
            ONE_POST,
            ("With 1 post-study month the policy", "cover 1 post-study month where"),
            ("no post-study at all",),
            id="one",
        ),
    ],
)
def test_the_post_study_counts_agree_in_number(
    horizon: ComparedHorizon, present: tuple[str, ...], absent: tuple[str, ...]
) -> None:
    text = "".join(study_horizon_parts(horizon))

    for phrase in present:
        assert phrase in text
    for phrase in absent:
        assert phrase not in text


def test_a_shortened_study_without_post_study_names_no_transition() -> None:
    parts = study_horizon_parts(SHORT_NO_POST)

    assert "in every stage. The two runs'" in parts[1]
    assert not any("Aug 2029" in part for part in parts)


def _plain(text: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", text)).split())


def test_the_horizon_sentences_match_the_console() -> None:
    dataset = _dataset(BOTH)
    buffer = io.StringIO()
    console = Console(file=buffer, width=120, color_system=None, force_terminal=False)
    with contextlib.redirect_stdout(io.StringIO()):
        print_results_summary_from_dataset(
            dataset,
            "/fake/nw",  # ty: ignore[invalid-argument-type] only printed
            "/fake/novomodelo",  # ty: ignore[invalid-argument-type] only printed
            verdict=build_compare_verdict(dataset),
            console=console,
        )
    lines = [
        " ".join(line.split())
        for line in buffer.getvalue().splitlines()
        if line.startswith(
            (
                "Study months:",
                "Post-study months:",
                "With ",
                "This Novomodelo case ends in",
            )
        )
    ]
    page = _plain("".join(study_horizon_parts(BOTH)))

    assert len(lines) == 5
    for line in lines:
        assert line in page


def test_the_overview_tab_opens_with_the_section() -> None:
    both = build_comparison_tabs(_dataset(BOTH))["tab-overview"]
    none = build_comparison_tabs(_dataset(None))["tab-overview"]
    deck = build_comparison_tabs(_dataset(DECK))["tab-overview"]

    assert both.startswith(_TITLE)
    assert "Study horizon" not in none
    assert "Study horizon" not in deck
