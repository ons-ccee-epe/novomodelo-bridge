"""``compare decomp`` renders the full shared per-variable table.

Point ``compare decomp`` at the same ``print_results_summary_from_dataset``
renderer ``compare newave`` uses (``reference_label="DECOMP"``), console-
threaded and ``--quiet``-gated. Tier 1 -- pure Python, no ``novomodelo`` import, no
``example/`` deck: the dataset build is stubbed via the same
``novomodelo_bridge.comparators.decomp.results.build_decomp_dataset`` monkeypatch
seam ``TestCompareDecompCommand`` below and ``TestCompareDiagnosticsWiring``
(``tests/comparators/test_compare.py``) already use.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from novomodelo_bridge.core.errors import FieldParseError
from tests.conftest import (
    _empty_fake_dataset,
    _fake_dataset,
    empty_alignment,
    finished_run,
)

if TYPE_CHECKING:
    from novomodelo_bridge.comparators.dataset import ComparisonDataset


def _two_variable_dataset() -> ComparisonDataset:
    """A hermetic dataset with two variables, built through the shared
    ``analyze.build_results_dataset`` assembly kernel (as
    ``build_decomp_dataset`` does), so ``footer_counts`` metadata and the
    per-variable ``summary`` rows the renderer reads are both populated."""
    from novomodelo_bridge.comparators.analyze import build_results_dataset
    from novomodelo_bridge.comparators.model import PercentileData, ResultComparison

    results = [
        ResultComparison(
            entity_type="hydro",
            entity_name="ITAIPU",
            newave_code=10,
            novomodelo_id=0,
            stage=0,
            variable="generation_mw",
            newave_value=100.0,
            novomodelo_value=110.0,
            abs_diff=10.0,
            rel_diff=0.1,
        ),
        ResultComparison(
            entity_type="hydro",
            entity_name="ITAIPU",
            newave_code=10,
            novomodelo_id=0,
            stage=0,
            variable="turbined_m3s",
            newave_value=200.0,
            novomodelo_value=180.0,
            abs_diff=20.0,
            rel_diff=0.1,
        ),
    ]
    dataset = build_results_dataset(results, PercentileData(), 1e-2)
    dataset.metadata["unmapped"] = [86, 224]
    return dataset


def _invoke(argv_tail: list[str], monkeypatch: pytest.MonkeyPatch, deck: Path) -> Any:
    """Invoke ``compare decomp`` through the real Typer app via ``CliRunner``,
    with the dataset build stubbed at its public entry point."""
    from novomodelo_bridge.cli import app
    from novomodelo_bridge.decomp.id_map import DecompIdMap
    from tests.conftest import make_decomp_case

    # ``DecompCase.from_directory`` is re-invoked (for manifest hashing) after
    # ``build_decomp_dataset`` is mocked away; give it a real ``DecompFiles``
    # dataclass instead of trying to discover a deck under the fake ``deck`` dir.
    monkeypatch.setattr(
        "novomodelo_bridge.decomp.case.DecompCase.from_directory",
        classmethod(
            lambda cls, _dir: make_decomp_case(
                Path("decomp"), id_map=DecompIdMap(bus_codes=(), bus_names=())
            )
        ),
    )
    monkeypatch.setattr(
        "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
        lambda *_args, **_kwargs: _two_variable_dataset(),
    )
    monkeypatch.setattr(
        "novomodelo_bridge.comparators.decomp.results.align_case_entities",
        lambda *_a: empty_alignment(),
    )
    argv = [
        "compare",
        "decomp",
        str(finished_run(deck, "decomp")),
        str(deck),
        *argv_tail,
    ]
    return CliRunner().invoke(app, argv)


def test_compare_decomp_renders_the_full_shared_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stdout carries the ``DECOMP``-labelled header and a table row per
    compared variable -- not just the one-line headline."""
    result = _invoke([], monkeypatch, tmp_path)

    assert result.exit_code == 0
    assert "Novomodelo vs DECOMP Results Comparison" in result.stdout
    assert "Generation (MW)" in result.stdout
    assert "Turbined flow (m³/s)" in result.stdout


def test_compare_decomp_quiet_suppresses_header_and_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--quiet`` suppresses both the header and the per-variable table."""
    result = _invoke(["--quiet"], monkeypatch, tmp_path)

    assert result.exit_code == 0
    assert "Novomodelo vs DECOMP Results Comparison" not in result.stdout
    assert "Generation (MW)" not in result.stdout
    assert "Turbined flow (m³/s)" not in result.stdout


def test_compare_decomp_json_emits_one_verdict_and_suppresses_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--json`` emits exactly one JSON verdict on stdout (the full
    table is suppressed) and the process exits 0."""
    result = _invoke(["--json"], monkeypatch, tmp_path)

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["command"] == "compare decomp"
    assert "Novomodelo vs DECOMP Results Comparison" not in result.stdout


class TestCompareDecompCommand:
    """The ``compare decomp`` subcommand, with the dataset build stubbed."""

    @staticmethod
    def _invoke(
        argv: list[str],
        monkeypatch: pytest.MonkeyPatch,
        dataset: ComparisonDataset | None = None,
    ) -> Any:
        from novomodelo_bridge.cli import app
        from novomodelo_bridge.decomp.id_map import DecompIdMap
        from tests.conftest import make_decomp_case

        # ``DecompCase.from_directory`` is re-invoked (for manifest hashing)
        # after ``build_decomp_dataset`` is mocked away; give it a real
        # ``DecompFiles`` dataclass instead of trying to discover a deck under
        # the fake ``tmp_path``.
        monkeypatch.setattr(
            "novomodelo_bridge.decomp.case.DecompCase.from_directory",
            classmethod(
                lambda cls, _dir: make_decomp_case(
                    Path("decomp"), id_map=DecompIdMap(bus_codes=(), bus_names=())
                )
            ),
        )
        resolved_dataset = dataset if dataset is not None else _fake_dataset()
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            lambda *_args, **_kwargs: resolved_dataset,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.align_case_entities",
            lambda *_a: empty_alignment(),
        )
        return CliRunner().invoke(app, argv)

    def test_renders_headline_and_exits_zero(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The shared ``build_compare_verdict`` headline is the sole terminal
        summary: no per-variable table, no bounds table."""
        result = self._invoke(
            ["compare", "decomp", str(finished_run(tmp_path, "decomp")), str(tmp_path)],
            monkeypatch,
        )
        assert result.exit_code == 0
        assert "Operation comparison" not in result.stdout
        assert "Final bounds" not in result.stdout

    def test_headline_leads_stdout_on_a_diverging_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The shared ``build_compare_verdict`` headline, from ``_fake_dataset``'s
        mismatch (``turbined_m3s`` far), is the first line of stdout."""
        result = self._invoke(
            ["compare", "decomp", str(finished_run(tmp_path, "decomp")), str(tmp_path)],
            monkeypatch,
        )
        assert result.exit_code == 0
        lines = result.stdout.splitlines()
        assert lines[0] == "⚠ 1 of 2 variables close (gap ≤ 5%) · 1 far (gap > 20%)"

    def test_headline_leads_stdout_when_all_close(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        result = self._invoke(
            ["compare", "decomp", str(finished_run(tmp_path, "decomp")), str(tmp_path)],
            monkeypatch,
            dataset=_fake_dataset(all_close=True),
        )
        assert result.exit_code == 0
        lines = result.stdout.splitlines()
        assert lines[0] == "✓ 2 of 2 variables close (gap ≤ 5%)"

    def test_json_carries_the_summary_and_unmapped_codes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """``_fake_dataset``'s ``turbined_m3s`` row is far while
        ``generation_mw`` is close, so the default fixture reports a mismatch."""
        result = self._invoke(
            [
                "compare",
                "decomp",
                str(finished_run(tmp_path, "decomp")),
                str(tmp_path),
                "--json",
            ],
            monkeypatch,
        )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert list(payload.keys()) == [
            "schema_version",
            "command",
            "status",
            "summary",
            "diagnostics",
        ]
        assert payload["schema_version"] == 3
        assert payload["command"] == "compare decomp"
        assert payload["status"] == "mismatch"
        summary = payload["summary"]
        assert list(summary.keys()) == [
            "tolerance",
            "total",
            "close",
            "moderate",
            "far",
            "far_variables",
            "stages",
            "variables",
            "unmapped",
            "study_horizon",
        ]
        assert summary["study_horizon"] is None
        assert summary["total"] == 2
        assert summary["close"] == 1
        assert summary["far_variables"] == [
            {
                "entity_type": "hydro",
                "variable": "turbined_m3s",
                "gap": 0.4,
                "gap_excl_ties": 0.2,
            }
        ]
        assert summary["stages"] == 2
        assert {row["variable"] for row in summary["variables"]} == {
            "generation_mw",
            "turbined_m3s",
        }
        assert summary["unmapped"] == [86, 224]

    def test_json_status_is_ok_when_dataset_reports_all_close(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """When the dataset's band is close for every variable (the tolerance
        was already applied upstream when the caller built the dataset), the
        CLI reports ``ok``."""
        result = self._invoke(
            [
                "compare",
                "decomp",
                str(finished_run(tmp_path, "decomp")),
                str(tmp_path),
                "--json",
            ],
            monkeypatch,
            dataset=_fake_dataset(all_close=True),
        )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["status"] == "ok"
        assert payload["summary"]["close"] == payload["summary"]["total"] == 2

    def test_json_reports_no_comparable_rows_when_comparison_is_empty(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        result = self._invoke(
            [
                "compare",
                "decomp",
                str(finished_run(tmp_path, "decomp")),
                str(tmp_path),
                "--json",
            ],
            monkeypatch,
            dataset=_empty_fake_dataset(),
        )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["status"] == "no-comparable-rows"
        assert payload["summary"]["stages"] == 0
        assert payload["summary"]["variables"] == []
        assert payload["summary"]["close"] == 0
        assert payload["summary"]["total"] == 0

    def test_unreadable_output_exits_two(
        self,
        monkeypatch: pytest.MonkeyPatch,
        decomp_mini_run: Path,
        tmp_path: Path,
    ) -> None:
        def _boom(*_args: object, **_kwargs: object) -> ComparisonDataset:
            raise FileNotFoundError("dec_oper_sist.csv not found")

        from novomodelo_bridge.cli import app

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset", _boom
        )
        result = CliRunner().invoke(
            app, ["compare", "decomp", str(decomp_mini_run), str(tmp_path)]
        )
        assert result.exit_code == 2

    def test_field_parse_error_from_dataset_build_exits_one(
        self,
        monkeypatch: pytest.MonkeyPatch,
        decomp_mini_run: Path,
        tmp_path: Path,
    ) -> None:
        """A malformed deck field raised inside ``build_decomp_dataset`` (no
        ``SB`` register for the id map) is a failure of the DECOMP deck, so it
        exits 1, not the exit 2 kept for an unreadable Novomodelo output."""

        def _boom(*_args: object, **_kwargs: object) -> ComparisonDataset:
            raise FieldParseError(
                "the deck has no SB records; cannot build the id map",
                field="SB register",
            )

        from novomodelo_bridge.cli import app

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset", _boom
        )
        result = CliRunner().invoke(
            app, ["compare", "decomp", str(decomp_mini_run), str(tmp_path)]
        )
        assert result.exit_code == 1

    def test_writes_artifacts_to_the_default_out_dir(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        novomodelo_output_dir = tmp_path / "novomodelo"
        result = self._invoke(
            [
                "compare",
                "decomp",
                str(finished_run(tmp_path, "decomp")),
                str(novomodelo_output_dir),
            ],
            monkeypatch,
        )
        assert result.exit_code == 0
        artifacts = novomodelo_output_dir / "comparison_artifacts"
        assert (artifacts / "comparison.parquet").exists()
        assert (artifacts / "comparison.json").exists()

    def test_format_and_out_dir_flags_with_json_keep_stdout_pure(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        novomodelo_output_dir = tmp_path / "novomodelo"
        other = tmp_path / "other"
        result = self._invoke(
            [
                "compare",
                "decomp",
                str(finished_run(tmp_path, "decomp")),
                str(novomodelo_output_dir),
                "--format",
                "json",
                "--out-dir",
                str(other),
                "--json",
            ],
            monkeypatch,
        )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["command"] == "compare decomp"
        assert (other / "summary.json").exists()
        assert "Artifacts written to" not in result.stdout

    def test_format_html_writes_the_shared_multi_tab_report_labelled_decomp(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The HTML block renders the SAME shared multi-tab report as
        ``compare newave`` (``build_comparison_report``), with the reference
        series labelled "DECOMP" (never "NEWAVE")."""
        out_dir = tmp_path / "artifacts"
        result = self._invoke(
            [
                "compare",
                "decomp",
                str(finished_run(tmp_path, "decomp")),
                str(tmp_path),
                "--format",
                "html",
                "--out-dir",
                str(out_dir),
            ],
            monkeypatch,
        )
        assert result.exit_code == 0
        report_path = out_dir / "report.html"
        assert report_path.exists()
        report = report_path.read_text(encoding="utf-8")
        assert "tab-system" in report
        assert "tab-overview" in report
        assert "Storage by Bus" in report
        assert "DECOMP" in report
        assert "NEWAVE" not in report

    def test_format_html_advisory_routes_to_stderr_under_json(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        out_dir = tmp_path / "artifacts"
        result = self._invoke(
            [
                "compare",
                "decomp",
                str(finished_run(tmp_path, "decomp")),
                str(tmp_path),
                "--format",
                "html",
                "--out-dir",
                str(out_dir),
                "--json",
            ],
            monkeypatch,
        )
        assert result.exit_code == 0
        assert (out_dir / "report.html").exists()
        json.loads(result.stdout)  # stdout carries only the JSON verdict
        assert "HTML report written to" not in result.stdout

    def test_partition_missing_output_exits_two(
        self,
        monkeypatch: pytest.MonkeyPatch,
        decomp_mini_run: Path,
        tmp_path: Path,
    ) -> None:
        """Regression: NovomodeloPartitionMissingError is neither a
        NovomodeloOutputError, unlike NovomodeloReadError, nor a
        FileNotFoundError/ValueError. The compare decomp CLI handler
        must catch it too -- a clean ERROR line + exit 2, not an unhandled
        traceback -- mirroring the compare newave fix and this class's own
        NovomodeloReadError-analogue test above."""
        from novomodelo_bridge.core.errors import NovomodeloPartitionMissingError

        sim_dir = tmp_path / "novomodelo" / "simulation" / "hydro_bus_generation"

        def _boom(*_args: object, **_kwargs: object) -> ComparisonDataset:
            raise NovomodeloPartitionMissingError(
                f"Novomodelo output partition not found: {sim_dir}. The "
                "hydro_bus_generation partition is produced by novomodelo "
                ">= 0.13.0; this output directory may predate that novomodelo "
                "version.",
                path=str(sim_dir),
            )

        from novomodelo_bridge.cli import app

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset", _boom
        )
        result = CliRunner().invoke(
            app, ["compare", "decomp", str(decomp_mini_run), str(tmp_path)]
        )
        # exit_code == 2 (not 1) proves this is the clean typer.Exit(code=2)
        # path, not an unhandled exception caught by CliRunner's default
        # catch_exceptions=True (which would report exit_code == 1).
        assert result.exit_code == 2
        assert "Novomodelo output partition not found" in result.stderr
        assert "hydro_bus_generation" in result.stderr
        assert "0.13.0" in result.stderr
