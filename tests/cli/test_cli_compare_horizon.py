"""``compared_newave_case`` takes the compared horizon from a case's conversion manifest.

The last tests run ``compare newave --json`` for real on built cases, with nothing patched.
"""

from __future__ import annotations

import io
import json
import sys
from typing import TYPE_CHECKING, Any, NamedTuple
from unittest.mock import MagicMock, patch

import pytest

from novomodelo_bridge.cli.compare import compared_newave_case
from novomodelo_bridge.cli.conversion_manifest import MANIFEST_FILE, ConversionManifest
from novomodelo_bridge.comparators.dataset import NEWAVE_SOURCES
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.newave.case import NewaveCase
from tests.cli.conftest import _run_cli_subprocess
from tests.conftest import (
    NEWAVE_MINI_DECK,
    finished_run_copy,
    stage_chart_payloads,
    study_end_lines,
    x_axis_refs,
)
from tests.novomodelo_output_builders import (
    SolvedCaseSpec,
    build_solved_case,
    write_minimal_hydros_json,
    write_stages_json,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from novomodelo_bridge.core.diagnostics import Diagnostic

_DECK_STAGES = 113

_TAIL = (
    ", so the comparison takes the deck's 53 study months and 60 post-study months. "
    "The inputs it rebuilds from the deck, such as the block durations of the "
    "Productivity tab's operating points, follow the deck's horizon, not the case's."
)

_NO_MANIFEST_AT_101 = (
    "The case's stages.json has 101 stages, where the deck has 113, and no "
    "conversion_manifest.json beside it gives the case's own study and "
    "post-study months"
)


def _write_manifest(
    case_dir: Path,
    study_months: int | None,
    post_study_months: int | None,
    *,
    command: str = "convert newave",
) -> None:
    ConversionManifest.create(
        command,
        case_dir,
        case_dir,
        entity_counts={},
        input_files=[],
        diagnostics_summary={},
        diagnostics=[],
        study_months=study_months,
        post_study_months=post_study_months,
    ).to_json(case_dir / MANIFEST_FILE)


def _manifest(
    study: int | None, post: int | None, *, command: str = "convert newave"
) -> Callable[[Path], None]:
    return lambda case_dir: _write_manifest(case_dir, study, post, command=command)


def _text(content: str) -> Callable[[Path], None]:
    def write(case_dir: Path) -> None:
        (case_dir / MANIFEST_FILE).write_text(content, encoding="utf-8")

    return write


def _hand_written(content: object) -> Callable[[Path], None]:
    return _text(json.dumps(content))


def _directory(case_dir: Path) -> None:
    (case_dir / MANIFEST_FILE).mkdir()


def _no_manifest(case_dir: Path) -> None:
    return None


def _write_stages(
    case_dir: Path, count: int, start_month: str | None = "2026-08"
) -> None:
    write_stages_json(
        case_dir, {i: [(0, 744.0)] for i in range(count)}, start_month=start_month
    )


def _resolve(case: NewaveCase, case_dir: Path) -> tuple[NewaveCase, list[Diagnostic]]:
    with dx.collect() as found:
        result = compared_newave_case(case, case_dir / "output")
    return result, found


@pytest.fixture(scope="module")
def deck_case() -> NewaveCase:
    return NewaveCase.from_directory(NEWAVE_MINI_DECK)


@pytest.mark.parametrize(
    ("study", "post", "count", "expected"),
    [
        pytest.param(36, 24, 60, (36, 24, 60), id="n36-q24"),
        pytest.param(36, 18, 54, (36, 18, 54), id="n36-q18-part-year"),
        pytest.param(None, 66, 119, (53, 66, 119), id="null-q66"),
        pytest.param(36, None, 96, (36, 60, 96), id="n36-null"),
        pytest.param(None, 0, 53, (53, 0, 53), id="null-q0"),
        pytest.param(None, 48, 101, (53, 48, 101), id="null-q48"),
        pytest.param(12, None, 72, (12, 60, 72), id="n12-floor"),
    ],
)
def test_a_fitting_manifest_gives_the_case_horizon(
    deck_case: NewaveCase,
    tmp_path: Path,
    study: int | None,
    post: int | None,
    count: int,
    expected: tuple[int, int, int],
) -> None:
    _write_stages(tmp_path, count)
    _write_manifest(tmp_path, study, post)

    result, found = _resolve(deck_case, tmp_path)

    horizon = result.horizon
    assert (horizon.study_months, horizon.pos_months, horizon.total_stages) == expected
    assert result is not deck_case
    assert result.files.directory == deck_case.files.directory
    assert found == []


@pytest.mark.parametrize(
    "write",
    [
        pytest.param(_hand_written({"command": "convert newave"}), id="v022-shape"),
        pytest.param(_manifest(None, None), id="null-null"),
        pytest.param(_manifest(53, 60), id="deck-values-explicit"),
    ],
)
def test_the_deck_horizon_keeps_the_deck_case(
    deck_case: NewaveCase, tmp_path: Path, write: Callable[[Path], None]
) -> None:
    _write_stages(tmp_path, _DECK_STAGES)
    write(tmp_path)

    result, found = _resolve(deck_case, tmp_path)

    assert result is deck_case
    assert found == []


_MISFITS: list[tuple[str, Callable[[Path], None], int, str | None, str]] = [
    (
        "count-disagrees",
        _manifest(36, 24),
        61,
        "2026-08",
        "The case's stages.json has 61 stages, where its conversion_manifest.json "
        "gives 36 study months and 24 post-study months, 60 in all",
    ),
    (
        "n11-below-floor",
        _manifest(11, None),
        71,
        "2026-08",
        "The case's conversion_manifest.json gives 11 study months, fewer than "
        "the 12 a shortened study needs",
    ),
    (
        "n54-above-deck",
        _manifest(54, None),
        114,
        "2026-08",
        "The case's conversion_manifest.json gives 54 study months, more than "
        "the deck's 53",
    ),
    (
        "q-negative",
        _manifest(None, -1),
        52,
        "2026-08",
        "The case's conversion_manifest.json gives a negative number of "
        "post-study months",
    ),
    (
        "string-value",
        _hand_written(
            {
                "command": "convert newave",
                "study_months": None,
                "post_study_months": "24",
            }
        ),
        77,
        "2026-08",
        "The case's conversion_manifest.json gives a study or post-study length "
        "that is not a whole number of months",
    ),
    (
        "boolean-value",
        _hand_written(
            {
                "command": "convert newave",
                "study_months": None,
                "post_study_months": True,
            }
        ),
        54,
        "2026-08",
        "The case's conversion_manifest.json gives a study or post-study length "
        "that is not a whole number of months",
    ),
    (
        "float-value",
        _hand_written(
            {
                "command": "convert newave",
                "study_months": None,
                "post_study_months": 24.0,
            }
        ),
        77,
        "2026-08",
        "The case's conversion_manifest.json gives a study or post-study length "
        "that is not a whole number of months",
    ),
    (
        "decomp-manifest",
        _manifest(None, None, command="convert decomp"),
        _DECK_STAGES,
        "2026-08",
        "The case's conversion_manifest.json was not written by convert newave",
    ),
    (
        "start-month-differs",
        _manifest(None, None),
        _DECK_STAGES,
        "2026-09",
        "The case's stages.json starts in 2026-09, where the deck starts in 2026-08",
    ),
    (
        "start-year-differs",
        _manifest(None, None),
        _DECK_STAGES,
        "2027-08",
        "The case's stages.json starts in 2027-08, where the deck starts in 2026-08",
    ),
    (
        "no-start-date",
        _manifest(None, None),
        _DECK_STAGES,
        None,
        "The case's stages.json gives no start date for its first stage",
    ),
    (
        "no-manifest-at-another-count",
        _no_manifest,
        101,
        "2026-08",
        _NO_MANIFEST_AT_101,
    ),
]


@pytest.mark.parametrize(
    ("write", "count", "start", "reason"),
    [pytest.param(*row[1:], id=row[0]) for row in _MISFITS[:-1]],
)
def test_a_misfit_gives_one_mismatch_and_the_deck_case(
    deck_case: NewaveCase,
    tmp_path: Path,
    write: Callable[[Path], None],
    count: int,
    start: str | None,
    reason: str,
) -> None:
    _write_stages(tmp_path, count, start)
    write(tmp_path)

    result, found = _resolve(deck_case, tmp_path)

    (diagnostic,) = found
    assert diagnostic.code == "study-horizon-mismatch"
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.category == "Study horizon"
    assert diagnostic.title == "Case compared on the deck's horizon"
    assert diagnostic.summary == reason + _TAIL
    assert diagnostic.notes == [f"Path: {tmp_path}"]
    assert result is deck_case


def test_a_missing_manifest_at_the_deck_count_is_info_only(
    deck_case: NewaveCase, tmp_path: Path
) -> None:
    _write_stages(tmp_path, _DECK_STAGES)

    result, found = _resolve(deck_case, tmp_path)

    (diagnostic,) = found
    assert diagnostic.code == "report-file-missing"
    assert diagnostic.severity is Severity.INFO
    assert "conversion_manifest.json" in diagnostic.summary
    assert result is deck_case


def test_a_missing_manifest_at_another_count_adds_the_mismatch(
    deck_case: NewaveCase, tmp_path: Path
) -> None:
    _write_stages(tmp_path, 101)

    result, found = _resolve(deck_case, tmp_path)

    assert [d.code for d in found] == ["report-file-missing", "study-horizon-mismatch"]
    assert found[1].summary == _NO_MANIFEST_AT_101 + _TAIL
    assert result is deck_case


_UNREADABLE = [
    pytest.param(_text("{"), id="not-json"),
    pytest.param(_directory, id="directory"),
    pytest.param(_text("[]"), id="array"),
    pytest.param(_text('"x"'), id="string"),
    pytest.param(_text("null"), id="null"),
]


@pytest.mark.parametrize("write", _UNREADABLE)
def test_an_unreadable_manifest_at_the_deck_count_warns_once(
    deck_case: NewaveCase, tmp_path: Path, write: Callable[[Path], None]
) -> None:
    _write_stages(tmp_path, _DECK_STAGES)
    write(tmp_path)

    result, found = _resolve(deck_case, tmp_path)

    (diagnostic,) = found
    assert diagnostic.code == "report-file-unreadable"
    assert diagnostic.severity is Severity.WARNING
    assert "conversion_manifest.json" in diagnostic.summary
    assert result is deck_case


def test_an_unreadable_manifest_at_another_count_adds_the_mismatch(
    deck_case: NewaveCase, tmp_path: Path
) -> None:
    _write_stages(tmp_path, 101)
    _text("{")(tmp_path)

    result, found = _resolve(deck_case, tmp_path)

    assert [d.code for d in found] == [
        "report-file-unreadable",
        "study-horizon-mismatch",
    ]
    assert found[1].summary == _NO_MANIFEST_AT_101 + _TAIL
    assert result is deck_case


def test_no_stages_json_keeps_the_deck_case_silently(
    deck_case: NewaveCase, tmp_path: Path
) -> None:
    _write_manifest(tmp_path, None, None, command="convert decomp")

    result, found = _resolve(deck_case, tmp_path)

    assert result is deck_case
    assert found == []


def test_the_manifest_is_read_beside_the_stages_json_only(
    deck_case: NewaveCase, tmp_path: Path
) -> None:
    _write_stages(tmp_path, 101)
    (tmp_path / "output").mkdir()
    _write_manifest(tmp_path / "output", None, 48)

    result, found = _resolve(deck_case, tmp_path)

    assert [d.code for d in found] == ["report-file-missing", "study-horizon-mismatch"]
    assert found[0].notes == [f"Path: {tmp_path / MANIFEST_FILE}"]
    assert found[1].summary == _NO_MANIFEST_AT_101 + _TAIL
    assert result is deck_case


def test_mismatch_messages_have_no_repo_internal_references(
    deck_case: NewaveCase, tmp_path: Path
) -> None:
    banned = ("plans/", ".claude", "ticket", "epic", "docs/", "src/", ".py")
    messages: list[str] = []
    for index, (_name, write, count, start, _reason) in enumerate(_MISFITS):
        case_dir = tmp_path / str(index)
        case_dir.mkdir()
        _write_stages(case_dir, count, start)
        write(case_dir)
        _, found = _resolve(deck_case, case_dir)
        mismatches = [d for d in found if d.code == "study-horizon-mismatch"]
        messages += [mismatches[0].summary, mismatches[0].remediation or ""]

    assert len(messages) == 2 * len(_MISFITS)
    assert [m for m in messages if any(token in m for token in banned)] == []


def _invoke_main(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> tuple[int, str]:
    from novomodelo_bridge import cli

    monkeypatch.setattr(sys, "argv", ["novomodelo-bridge", *argv])
    stdout = io.StringIO()
    exit_code = 0
    with patch("sys.stdout", stdout), patch("sys.stderr", io.StringIO()):
        try:
            cli.main()
        except SystemExit as exc:
            exit_code = int(exc.code) if exc.code is not None else 0
    return exit_code, stdout.getvalue()


def _compare_newave_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, list[dict[str, object]]], NewaveCase]:
    from novomodelo_bridge.comparators.analyze import build_results_dataset
    from novomodelo_bridge.comparators.model import PercentileData

    compared: list[NewaveCase] = []
    write_minimal_hydros_json(tmp_path, [])

    def compare_results(**kwargs: NewaveCase) -> object:
        compared.append(kwargs["case"])
        return build_results_dataset([], PercentileData(), 0.05, NEWAVE_SOURCES)

    monkeypatch.setattr(
        "novomodelo_bridge.comparators.newave.alignment.build_entity_alignment",
        lambda *_a, **_k: MagicMock(),
    )
    monkeypatch.setattr(
        "novomodelo_bridge.novomodelo.readers.read_novomodelo_lines",
        lambda _dir: [],
    )
    monkeypatch.setattr(
        "novomodelo_bridge.comparators.newave.results.compare_results",
        compare_results,
    )
    code, stdout = _invoke_main(
        [
            "compare",
            "newave",
            str(finished_run_copy(NEWAVE_MINI_DECK, tmp_path / "deck", "newave")),
            str(tmp_path / "output"),
            "--json",
            "--out-dir",
            str(tmp_path / "cmp"),
        ],
        monkeypatch,
    )
    assert code == 0
    return json.loads(stdout), compared[0]


def test_compare_newave_json_compares_on_the_manifest_horizon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "output").mkdir()
    _write_stages(tmp_path, 101)
    _write_manifest(tmp_path, None, 48)

    envelope, case = _compare_newave_json(tmp_path, monkeypatch)

    horizon = case.horizon
    assert (horizon.study_months, horizon.pos_months, horizon.total_stages) == (
        53,
        48,
        101,
    )
    codes = {d["code"] for d in envelope["diagnostics"]}
    assert not codes & {"study-horizon-mismatch", "report-file-missing"}


def test_compare_newave_json_reports_a_non_object_manifest_in_one_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "output").mkdir()
    _write_stages(tmp_path, 101)
    _text("null")(tmp_path)

    envelope, case = _compare_newave_json(tmp_path, monkeypatch)

    codes = {d["code"] for d in envelope["diagnostics"]}
    assert {"report-file-unreadable", "study-horizon-mismatch"} <= codes
    assert case.horizon.total_stages == _DECK_STAGES


def _deck_hydros() -> tuple[tuple[str, ...], tuple[int, ...]]:
    """The names and plant codes of the hydros the mini deck converts."""
    from novomodelo_bridge.comparators.newave.alignment import build_entity_alignment

    case = NewaveCase.from_directory(NEWAVE_MINI_DECK)
    entities = build_entity_alignment(case.id_map, case, []).hydros
    return (
        tuple(entity.name for entity in entities),
        tuple(entity.reference_code for entity in entities),
    )


def _spec(stages: int) -> SolvedCaseSpec:
    """A solved case of *stages* stages holding the hydros, thermals and
    subsystems of the mini deck under their codes."""
    from novomodelo_bridge.comparators.newave.alignment import deck_entity_names

    names, codes = _deck_hydros()
    case = NewaveCase.from_directory(NEWAVE_MINI_DECK)
    deck = deck_entity_names(case)
    return SolvedCaseSpec(
        hydros=names,
        hydro_ids=codes,
        thermals=tuple(deck.thermals.values()),
        thermal_ids=tuple(deck.thermals),
        buses=tuple(deck.buses.values()),
        bus_ids=tuple(deck.buses),
        stages=stages,
        start_month="2026-08",
    )


_FITTING_HORIZON = {
    "study_months": 53,
    "deck_study_months": 53,
    "transition_month": "2031-01",
    "deck_study_end_month": "2030-12",
    "post_study_months": 48,
    "deck_post_study_months": 60,
    "case_end_month": "2034-12",
}

_DECK_HORIZON = {
    "study_months": 53,
    "deck_study_months": 53,
    "transition_month": "2031-01",
    "deck_study_end_month": "2030-12",
    "post_study_months": 60,
    "deck_post_study_months": 60,
    "case_end_month": "2035-12",
}


class _CompareRun(NamedTuple):
    code: int
    envelope: dict[str, Any]
    comparison: dict[str, Any]


def _compare_run(output: Path, deck: Path) -> _CompareRun:
    out_dir = output.parent / "artifacts"
    result = _run_cli_subprocess(
        "compare",
        "newave",
        str(deck),
        str(output),
        "--json",
        "--out-dir",
        str(out_dir),
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    return _CompareRun(
        result.returncode,
        json.loads(result.stdout),
        json.loads((out_dir / "comparison.json").read_text(encoding="utf-8")),
    )


@pytest.fixture(scope="module")
def run_deck(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The NEWAVE mini-deck as the directory of a finished run."""
    return finished_run_copy(
        NEWAVE_MINI_DECK, tmp_path_factory.mktemp("run") / "deck", "newave"
    )


@pytest.fixture(scope="module")
def fitting_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    case_dir = tmp_path_factory.mktemp("fitting")
    output = build_solved_case(case_dir, _spec(101))
    _write_manifest(case_dir, None, 48)
    return output


@pytest.fixture(scope="module")
def mismatched_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    case_dir = tmp_path_factory.mktemp("mismatched")
    output = build_solved_case(case_dir, _spec(101))
    _write_manifest(case_dir, 36, 24)
    return output


@pytest.fixture(scope="module")
def fitting_run(fitting_case: Path, run_deck: Path) -> _CompareRun:
    return _compare_run(fitting_case, run_deck)


@pytest.fixture(scope="module")
def mismatched_run(mismatched_case: Path, run_deck: Path) -> _CompareRun:
    return _compare_run(mismatched_case, run_deck)


def test_compare_newave_json_summary_records_the_case_horizon(
    fitting_run: _CompareRun,
) -> None:
    assert fitting_run.code == 0
    assert fitting_run.envelope["summary"]["study_horizon"] == _FITTING_HORIZON


def test_comparison_json_records_the_same_horizon(fitting_run: _CompareRun) -> None:
    assert (
        fitting_run.comparison["study_horizon"]
        == fitting_run.envelope["summary"]["study_horizon"]
    )


def test_a_fitting_manifest_raises_no_horizon_finding(
    fitting_run: _CompareRun,
) -> None:
    diagnostics = fitting_run.envelope["diagnostics"]

    assert "study-horizon-mismatch" not in {d["code"] for d in diagnostics}
    assert [d for d in diagnostics if MANIFEST_FILE in d["summary"]] == []


def test_a_mismatched_case_records_the_deck_horizon_beside_the_warning(
    mismatched_run: _CompareRun,
) -> None:
    assert mismatched_run.code == 0
    (mismatch,) = (
        d
        for d in mismatched_run.envelope["diagnostics"]
        if d["code"] == "study-horizon-mismatch"
    )
    assert mismatch["severity"] == "warning"
    assert mismatch["summary"].startswith("The case's stages.json has 101 stages")
    assert mismatched_run.envelope["summary"]["study_horizon"] == _DECK_HORIZON


def test_the_console_summary_states_the_case_horizon(
    fitting_case: Path, run_deck: Path, tmp_path: Path
) -> None:
    result = _run_cli_subprocess(
        "compare",
        "newave",
        str(run_deck),
        str(fitting_case),
        "--out-dir",
        str(tmp_path / "artifacts"),
    )

    text = " ".join(result.stdout.split())
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "Post-study months: 48, where the deck has 60" in text
    assert "This Novomodelo case ends in Dec 2034." in text
    assert "Study months:" not in text


def test_quiet_prints_no_horizon_line(
    fitting_case: Path, run_deck: Path, tmp_path: Path
) -> None:
    result = _run_cli_subprocess(
        "compare",
        "newave",
        str(run_deck),
        str(fitting_case),
        "--quiet",
        "--out-dir",
        str(tmp_path / "artifacts"),
    )

    text = " ".join(result.stdout.split())
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "Post-study months" not in text
    assert "case ends in" not in text


_ReportRun = tuple[int, dict[str, Any], str]


@pytest.fixture(scope="module")
def shortened_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    case_dir = tmp_path_factory.mktemp("shortened")
    output = build_solved_case(case_dir, _spec(54))
    _write_manifest(case_dir, 36, 18)
    return output


@pytest.fixture(scope="module")
def shortened_report(shortened_case: Path, run_deck: Path) -> _ReportRun:
    out = shortened_case.parent / "html-report"
    result = _run_cli_subprocess(
        "compare",
        "newave",
        str(run_deck),
        str(shortened_case),
        "--json",
        "--format",
        "html",
        "--out-dir",
        str(out),
    )
    return (
        result.returncode,
        json.loads(result.stdout),
        (out / "report.html").read_text(encoding="utf-8"),
    )


@pytest.fixture(scope="module")
def fitting_report(fitting_case: Path, run_deck: Path) -> _ReportRun:
    out = fitting_case.parent / "html-report"
    result = _run_cli_subprocess(
        "compare",
        "newave",
        str(run_deck),
        str(fitting_case),
        "--json",
        "--format",
        "html",
        "--out-dir",
        str(out),
    )
    return (
        result.returncode,
        json.loads(result.stdout),
        (out / "report.html").read_text(encoding="utf-8"),
    )


def test_a_shortened_case_marks_every_stage_chart_of_the_report(
    shortened_report: _ReportRun,
) -> None:
    code, envelope, html = shortened_report

    assert code == 0
    assert envelope["summary"]["study_horizon"]["study_months"] == 36
    charts = stage_chart_payloads(html)
    assert len(charts) >= 20
    for title, layout in charts:
        assert study_end_lines(layout, 36) == x_axis_refs(layout), title


def test_a_post_study_change_alone_leaves_the_report_unmarked(
    fitting_report: _ReportRun,
) -> None:
    code, _, html = fitting_report

    assert code == 0
    charts = stage_chart_payloads(html)
    assert len(charts) >= 20
    for title, layout in charts:
        assert study_end_lines(layout, 53) == [], title
    assert "shapes: [" not in html
