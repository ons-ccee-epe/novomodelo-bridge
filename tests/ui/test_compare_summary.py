"""The horizon lines of the console summary of ``compare newave``."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from rich.console import Console

from novomodelo_bridge.comparators.analyze import build_results_dataset
from novomodelo_bridge.comparators.dataset import NEWAVE_SOURCES, ComparisonDataset
from novomodelo_bridge.comparators.model import PercentileData, ResultComparison
from novomodelo_bridge.comparators.verdict import build_compare_verdict
from novomodelo_bridge.core.compared_horizon import METADATA_KEY, ComparedHorizon
from novomodelo_bridge.ui.compare_summary import print_results_summary_from_dataset

_NW = Path("/fake/nw")
_NOVOMODELO = Path("/fake/novomodelo")

_DECK = ComparedHorizon(53, 53, "2031-01", "2030-12", 60, 60, "2035-12")
_SHORTENED = ComparedHorizon(36, 53, "2029-08", "2030-12", 60, 60, "2034-07")
_POST_CHANGED = ComparedHorizon(53, 53, "2031-01", "2030-12", 48, 60, "2034-12")
_BOTH = ComparedHorizon(36, 53, "2029-08", "2030-12", 18, 60, "2031-01")
_NO_POST = ComparedHorizon(53, 53, "2031-01", "2030-12", 0, 60, "2030-12")
_SHORTENED_NO_POST = ComparedHorizon(36, 53, "2029-08", "2030-12", 0, 60, "2029-07")

_STUDY_LINE = "Study months: 36, where the deck has 53"
_SCOPE_TAIL = (
    "Only the months both runs have count in the gaps and the agreement; "
    "NEWAVE months published after the case's end are drawn without a "
    "Novomodelo pair."
)


def _dataset(record: ComparedHorizon | None) -> ComparisonDataset:
    results = [
        ResultComparison(
            entity_type="hydro",
            entity_name="ITAIPU",
            reference_code=10,
            novomodelo_id=0,
            stage=0,
            variable="generation_mw",
            reference_value=100.0,
            novomodelo_value=110.0,
            abs_diff=10.0,
            rel_diff=0.1,
        )
    ]
    dataset = build_results_dataset(results, PercentileData(), 0.05, NEWAVE_SOURCES)
    if record is not None:
        dataset.metadata[METADATA_KEY] = record.to_dict()
    return dataset


def _render(
    record: ComparedHorizon | None,
    *,
    colour: bool = False,
    reference_label: str = "NEWAVE",
    candidate_label: str = "Novomodelo",
) -> str:
    dataset = _dataset(record)
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=120,
        color_system="standard" if colour else None,
        force_terminal=colour,
    )
    print_results_summary_from_dataset(
        dataset,
        _NW,
        _NOVOMODELO,
        verdict=build_compare_verdict(dataset),
        console=console,
        reference_label=reference_label,
        candidate_label=candidate_label,
    )
    return buffer.getvalue()


def _after_output_line(text: str, label: str = "Novomodelo") -> list[str]:
    lines = text.splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.startswith(f"{label} output:")
    )
    end = next(i for i in range(start + 1, len(lines)) if not lines[i].strip())
    return lines[start + 1 : end]


def test_a_dataset_without_a_record_prints_nothing_extra() -> None:
    for reference in ("NEWAVE", "DECOMP"):
        text = _render(None, reference_label=reference)

        assert _after_output_line(text) == []
        assert "case ends in" not in text


def test_the_deck_horizon_prints_nothing_extra() -> None:
    assert _render(_DECK) == _render(None)


def test_a_shortened_study_prints_its_line_sentence_and_the_closing_line() -> None:
    assert _after_output_line(_render(_SHORTENED)) == [
        _STUDY_LINE,
        "With 36 study months the policy differs from NEWAVE's in every stage, "
        "most of all from Aug 2029 on, where the Novomodelo post-study starts.",
        f"This Novomodelo case ends in Jul 2034. {_SCOPE_TAIL}",
    ]


def test_a_changed_post_study_prints_its_line_sentence_and_the_closing_line() -> None:
    assert _after_output_line(_render(_POST_CHANGED)) == [
        "Post-study months: 48, where the deck has 60",
        "With 48 post-study months the policy differs from NEWAVE's in every "
        "stage, most of all in the last study years.",
        f"This Novomodelo case ends in Dec 2034. {_SCOPE_TAIL}",
    ]


def test_both_options_print_both_lines_then_one_closing_line() -> None:
    lines = _after_output_line(_render(_BOTH))

    assert len(lines) == 5
    assert lines[0] == _STUDY_LINE
    assert lines[1] == "Post-study months: 18, where the deck has 60"
    assert lines[2].startswith("With 36 study months ")
    assert lines[3].startswith("With 18 post-study months ")
    assert lines[4].startswith("This Novomodelo case ends in Jan 2031. ")
    assert sum("case ends in" in line for line in lines) == 1


def test_no_post_study_agrees_in_number() -> None:
    lines = _after_output_line(_render(_NO_POST))

    assert lines[0] == "Post-study months: 0, where the deck has 60"
    assert lines[1].startswith("With 0 post-study months ")


def test_a_shortened_study_without_post_study_names_no_transition() -> None:
    lines = _after_output_line(_render(_SHORTENED_NO_POST))

    sentence = next(line for line in lines if line.startswith("With 36 study months"))
    assert sentence.endswith("in every stage.")
    assert not any("Aug 2029" in line for line in lines)


def test_the_sentences_are_dim_and_the_value_lines_are_not() -> None:
    text = _render(_BOTH, colour=True)
    dim = "\x1b[2m"

    assert "\nStudy months: " in text
    assert "\nPost-study months: " in text
    assert text.count(f"{dim}With ") == 2
    assert f"{dim}This Novomodelo case ends in" in text


@pytest.mark.parametrize("record", [_SHORTENED, _POST_CHANGED])
def test_the_candidate_label_is_printed_as_given(record: ComparedHorizon) -> None:
    text = _render(record, candidate_label="Novomodelo [v2]")

    assert "This Novomodelo [v2] case ends in" in text
