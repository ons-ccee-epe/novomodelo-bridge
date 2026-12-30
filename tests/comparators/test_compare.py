"""Integration tests for the compare results pipeline.

Tests the full comparison flow using mocked inewave readers and fixture
data.  Verifies that the pipeline connects correctly from CLI through
alignment, computation, comparison, and report generation.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import polars as pl
import pyarrow as pa
import pytest
from plotly.offline import get_plotlyjs_version

from novomodelo_bridge.comparators.code_alignment import (
    Alignment,
    CodedEntity,
    align_by_code,
)
from novomodelo_bridge.comparators.model import (
    PercentileData,
    ResultComparison,
    build_results_summary,
)
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.compared_horizon import ComparedHorizon, compared_horizon_of
from novomodelo_bridge.core.tolerances import is_effectively_infinite
from novomodelo_bridge.newave.horizon import StudyHorizon
from tests.conftest import (
    empty_alignment,
    finished_run,
    generic_constraint_echo,
    plotly_payloads,
)
from tests.novomodelo_output_builders import write_minimal_hydros_json

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import JustifyMethod
    from rich.table import Table

    from novomodelo_bridge.comparators.dataset import ComparisonDataset
    from novomodelo_bridge.core.diagnostics import Diagnostic

_LOG = logging.getLogger(__name__)

# -------------------------------------------------------------------
# Horizon bounds-helper unit tests
# -------------------------------------------------------------------


class TestHorizonBoundsHelpers:
    def test_is_effectively_infinite_big_m(self) -> None:
        assert is_effectively_infinite(99999.0)
        assert is_effectively_infinite(99990.0)
        assert not is_effectively_infinite(99989.0)

    def test_is_effectively_infinite_ieee(self) -> None:
        assert is_effectively_infinite(float("inf"))
        assert is_effectively_infinite(float("-inf"))

    def test_is_effectively_infinite_normal(self) -> None:
        assert not is_effectively_infinite(0.0)
        assert not is_effectively_infinite(1000.0)


# -------------------------------------------------------------------
# Results comparison unit tests
# -------------------------------------------------------------------


class TestResultsComparison:
    def test_build_results_summary_empty(self) -> None:
        summary = build_results_summary([])
        assert summary.total == 0
        assert summary.by_entity_type == {}
        assert summary.by_variable == {}

    def test_build_results_summary_counts(self) -> None:
        results = [
            ResultComparison(
                entity_type="hydro",
                entity_name="A",
                newave_code=1,
                novomodelo_id=0,
                stage=0,
                variable="generation_mw",
                newave_value=100.0,
                novomodelo_value=99.5,
                abs_diff=0.5,
                rel_diff=0.005,
            ),
            ResultComparison(
                entity_type="thermal",
                entity_name="B",
                newave_code=10,
                novomodelo_id=0,
                stage=0,
                variable="generation_mw",
                newave_value=50.0,
                novomodelo_value=50.1,
                abs_diff=0.1,
                rel_diff=0.002,
            ),
        ]
        summary = build_results_summary(results)
        assert summary.total == 2
        assert summary.by_entity_type["hydro"] == 1
        assert summary.by_entity_type["thermal"] == 1
        # Hydro and thermal generation are judged apart, one row each.
        assert set(summary.by_variable) == {
            ("hydro", "generation_mw"),
            ("thermal", "generation_mw"),
        }
        hydro = summary.by_variable[("hydro", "generation_mw")]
        assert hydro.count == 1
        assert hydro.max_abs_diff == 0.5
        assert hydro.gap == pytest.approx(0.005)
        assert hydro.band == "close"
        assert summary.by_variable[("thermal", "generation_mw")].count == 1


# -------------------------------------------------------------------
# Report formatting tests
# -------------------------------------------------------------------


class TestReportFormatting:
    def test_print_results_summary_no_crash(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from novomodelo_bridge.comparators.analyze import build_results_dataset
        from novomodelo_bridge.comparators.model import PercentileData
        from novomodelo_bridge.comparators.verdict import build_compare_verdict
        from novomodelo_bridge.ui.compare_summary import (
            print_results_summary_from_dataset,
        )

        dataset = build_results_dataset([], PercentileData(), 1e-2)
        print_results_summary_from_dataset(
            dataset,
            Path("/fake/nw"),
            Path("/fake/novomodelo"),
            verdict=build_compare_verdict(dataset),
        )
        out = capsys.readouterr().out
        assert "Results Comparison" in out

    def test_print_results_summary_with_data(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from novomodelo_bridge.comparators.analyze import build_results_dataset
        from novomodelo_bridge.comparators.model import (
            PercentileData,
            ResultComparison,
        )
        from novomodelo_bridge.comparators.verdict import build_compare_verdict
        from novomodelo_bridge.ui.compare_summary import (
            print_results_summary_from_dataset,
        )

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
                entity_name="TUCURUI",
                newave_code=20,
                novomodelo_id=1,
                stage=1,
                variable="generation_mw",
                newave_value=50.0,
                novomodelo_value=40.0,
                abs_diff=10.0,
                rel_diff=0.2,
            ),
        ]
        dataset = build_results_dataset(results, PercentileData(), 0.05)
        print_results_summary_from_dataset(
            dataset,
            Path("/nw"),
            Path("/novomodelo"),
            verdict=build_compare_verdict(dataset),
        )
        out = capsys.readouterr().out
        assert "Hydro plants" in out
        assert "Generation (MW)" in out
        # Σ|diff| / Σ|ref| = 20 / 150.
        assert "13%" in out
        assert "moderate" in out


# -------------------------------------------------------------------
# Agreement table tests
# -------------------------------------------------------------------


class _MakeTableSpy:
    """Spy that records every ``make_table`` call and delegates to the real one.

    Patched in as ``make_table``'s ``side_effect`` so the printer still renders a
    genuine table while the test inspects the rows and styles of each call.
    """

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def __call__(
        self,
        columns: Sequence[str],
        rows: Sequence[Sequence[object]],
        *,
        title: str | None = None,
        justify: Sequence[JustifyMethod] | None = None,
        caption: str | None = None,
        row_styles: Sequence[str | None] | None = None,
    ) -> Table:
        from novomodelo_bridge.ui.console import make_table

        self.records.append(
            {"columns": columns, "rows": rows, "row_styles": row_styles}
        )
        return make_table(
            columns,
            rows,
            title=title,
            justify=justify,
            caption=caption,
            row_styles=row_styles,
        )


def _hydro_result(
    name: str, variable: str, ref: float, novomodelo: float
) -> ResultComparison:
    return ResultComparison(
        entity_type="hydro",
        entity_name=name,
        newave_code=10,
        novomodelo_id=0,
        stage=0,
        variable=variable,
        newave_value=ref,
        novomodelo_value=novomodelo,
        abs_diff=abs(novomodelo - ref),
        rel_diff=abs(novomodelo - ref) / ref,
    )


class TestAgreementTable:
    """The compare summary table labels each variable with its dataset band."""

    def _print(
        self,
        results: list[ResultComparison],
        pct: PercentileData | None = None,
        **kwargs: Any,
    ) -> tuple[ComparisonDataset, _MakeTableSpy]:
        from novomodelo_bridge.comparators.analyze import build_results_dataset
        from novomodelo_bridge.comparators.verdict import build_compare_verdict
        from novomodelo_bridge.ui.compare_summary import (
            print_results_summary_from_dataset,
        )

        dataset = build_results_dataset(results, pct or PercentileData(), 0.05)
        spy = _MakeTableSpy()
        with patch("novomodelo_bridge.ui.compare_summary.make_table", side_effect=spy):
            print_results_summary_from_dataset(
                dataset,
                Path("/nw"),
                Path("/novomodelo"),
                verdict=build_compare_verdict(dataset),
                **kwargs,
            )
        return dataset, spy

    def test_agreement_cell_is_the_summary_band(self) -> None:
        from rich.text import Text

        from novomodelo_bridge.core.agreement import Band
        from novomodelo_bridge.ui.console import BAND_STYLE

        dataset, spy = self._print(
            [
                _hydro_result("ITAIPU", "gen_within", 100.0, 100.0),
                _hydro_result("TUCURUI", "gen_diverge", 100.0, 150.0),
            ]
        )

        bands = {
            row["variable"]: Band(row["band"]) for row in dataset.summary.to_dicts()
        }
        assert bands == {"gen_diverge": Band.FAR, "gen_within": Band.CLOSE}
        rows = spy.records[0]["rows"]
        cells = {
            str(row[0]).strip(): (row[4].plain, row[4].style)
            for row in rows
            if isinstance(row[4], Text)
        }
        assert cells == {
            variable: (band.value, BAND_STYLE[band]) for variable, band in bands.items()
        }
        # One bold heading row opens the hydro group.
        assert rows[0][0] == "Hydro plants"
        assert spy.records[0]["row_styles"] == ["bold", None, None]
        assert "Excl. ties" not in spy.records[0]["columns"]

    def test_the_gap_without_ties_sits_beside_the_gap(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from novomodelo_bridge.comparators.operating_points import (
            MASKED_HYDRO_SCHEMA,
        )

        thermal = dataclasses.replace(
            _hydro_result("ANGRA", "generation_mw", 100.0, 100.0),
            entity_type="thermal",
        )
        masked = pl.DataFrame(
            [
                dataclasses.asdict(
                    _hydro_result("ITAIPU", "generation_mw", 100.0, 105.0)
                )
            ],
            schema=MASKED_HYDRO_SCHEMA,
        )

        dataset, spy = self._print(
            [_hydro_result("ITAIPU", "generation_mw", 100.0, 150.0), thermal],
            PercentileData(hydro_masked=masked),
            verbose=True,
        )

        record = spy.records[0]
        assert record["columns"] == [
            "Variable",
            "Points",
            "Gap",
            "Excl. ties",
            "r",
            "Agreement",
        ]
        cells = [
            (str(row[0]).strip(), row[2], row[3], str(row[5]))
            for row in record["rows"]
            if str(row[0]).startswith("  ")
        ]
        assert cells == [
            ("Generation (MW)", "50%", "5%", "far"),
            ("Generation (MW)", "0%", "—", "close"),
        ]
        excl = dict(
            zip(
                dataset.summary["entity_type"],
                dataset.summary["gap_excl_ties"],
                strict=True,
            )
        )
        assert excl == {"hydro": pytest.approx(0.05), "thermal": None}
        out = " ".join(capsys.readouterr().out.split())
        assert "Excl. ties is the gap without the points" in out

    def test_the_legend_prints_only_with_verbose(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from novomodelo_bridge.core.agreement import TIED_NET_FLOW

        line = dataclasses.replace(
            _hydro_result("SE-NE", TIED_NET_FLOW, 100.0, 10.0), entity_type="line"
        )
        self._print([_hydro_result("ITAIPU", "generation_mw", 100.0, 150.0), line])
        out = " ".join(capsys.readouterr().out.split())

        assert "Generation (MW)" in out
        assert "Gap = " not in out
        assert "not in the headline:" not in out

    def test_policy_rows_stay_out_of_the_table(self) -> None:
        dataset, spy = self._print(
            [
                _hydro_result("ITAIPU", "generation_mw", 100.0, 100.0),
                _hydro_result("ITAIPU", "water_value_per_hm3", 100.0, 900.0),
            ]
        )

        assert "water_value_per_hm3" in dataset.summary["variable"].to_list()
        labels = [str(row[0]).strip() for row in spy.records[0]["rows"]]
        assert labels == ["Hydro plants", "Generation (MW)"]

    def test_tied_routes_show_dimmed_and_out_of_the_headline(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from novomodelo_bridge.core.agreement import TIED_NET_FLOW

        def line(variable: str, novomodelo: float) -> ResultComparison:
            return dataclasses.replace(
                _hydro_result("SE-NE", variable, 100.0, novomodelo),
                entity_type="line",
            )

        _, spy = self._print(
            [line("net_flow_mw", 100.0), line(TIED_NET_FLOW, 10.0)], verbose=True
        )

        rows = spy.records[0]["rows"]
        cells = [(str(row[0]).strip(), str(row[4])) for row in rows[1:]]
        assert cells == [
            ("Net flow (MW)", "close"),
            ("Net flow on tied routes (MW)", "far, not in headline"),
        ]
        assert spy.records[0]["row_styles"] == ["bold", None, "dim"]
        out = " ".join(capsys.readouterr().out.split())
        assert "1 of 1 variables close" in out
        assert "Net flow on tied routes is not in the headline" in out

    def test_buses_sharing_a_plant_show_dimmed_and_out_of_the_headline(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from novomodelo_bridge.core.agreement import SHARED_PLANT_NET_IMPORT

        def bus(name: str, variable: str, novomodelo: float) -> ResultComparison:
            return dataclasses.replace(
                _hydro_result(name, variable, 100.0, novomodelo),
                entity_type="bus",
            )

        _, spy = self._print(
            [
                bus("SE+IV", "net_import_mw", 100.0),
                bus("SE", SHARED_PLANT_NET_IMPORT, 10.0),
            ],
            verbose=True,
        )

        rows = spy.records[0]["rows"]
        cells = [(str(row[0]).strip(), str(row[4])) for row in rows[1:]]
        assert cells == [
            ("Net import (MW)", "close"),
            ("Net import of a bus sharing a plant (MW)", "far, not in headline"),
        ]
        out = " ".join(capsys.readouterr().out.split())
        assert "1 of 1 variables close" in out
        assert "Net import judges those buses as one group instead" in out

    def test_training_costs_follow_the_table(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from novomodelo_bridge.comparators.charts.costs import PairedCost

        _, spy = self._print(
            [_hydro_result("ITAIPU", "generation_mw", 100.0, 100.0)],
            training=[
                PairedCost("Final lower bound", 2.0e9, 2.2e9),
                PairedCost("Simulated mean cost", 1.0e9, None),
            ],
        )

        assert [record["rows"] for record in spy.records[1:]] == [
            [
                ["Final lower bound", "2.000", "2.200", "+10.0%"],
                ["Simulated mean cost", "1.000", "—", "—"],
            ]
        ]
        assert "Bounds and cost" in capsys.readouterr().out

    def test_no_training_costs_no_second_table(self) -> None:
        _, spy = self._print([_hydro_result("ITAIPU", "generation_mw", 100.0, 100.0)])

        assert len(spy.records) == 1


# -------------------------------------------------------------------
# Compare verdict line tests
# -------------------------------------------------------------------


def _first_nonempty_line(text: str) -> str:
    """Return the first non-blank line of *text*, stripped."""
    for raw in text.splitlines():
        line = raw.strip()
        if line:
            return line
    raise AssertionError("no non-empty output line")


class TestCompareVerdictLine:
    """The verdict headline leads the compare summary printer (stdout)."""

    def test_render_compare_verdict_empty_dataset(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from novomodelo_bridge.comparators.verdict import CompareVerdict
        from novomodelo_bridge.ui.console import render_compare_verdict

        render_compare_verdict(
            CompareVerdict(tolerance=0.05, close=0, moderate=0, far=0, far_variables=())
        )

        assert (
            _first_nonempty_line(capsys.readouterr().out) == "⚠ no variables compared"
        )

    def test_render_compare_verdict_all_close(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from novomodelo_bridge.comparators.verdict import CompareVerdict
        from novomodelo_bridge.ui.console import render_compare_verdict

        render_compare_verdict(
            CompareVerdict(
                tolerance=0.05, close=12, moderate=0, far=0, far_variables=()
            )
        )

        assert (
            _first_nonempty_line(capsys.readouterr().out)
            == "✓ 12 of 12 variables close (gap ≤ 5%)"
        )

    def test_render_compare_verdict_mixed_bands(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from novomodelo_bridge.comparators.verdict import CompareVerdict, FarVariable
        from novomodelo_bridge.ui.console import render_compare_verdict

        render_compare_verdict(
            CompareVerdict(
                tolerance=0.05,
                close=9,
                moderate=4,
                far=3,
                far_variables=(FarVariable("bus", "spot_price", 0.4),) * 3,
            )
        )

        assert _first_nonempty_line(capsys.readouterr().out) == (
            "⚠ 9 of 16 variables close (gap ≤ 5%) · 4 moderate · 3 far (gap > 20%)"
        )

    def test_render_compare_verdict_leaves_out_an_empty_band(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from novomodelo_bridge.comparators.verdict import CompareVerdict, FarVariable
        from novomodelo_bridge.ui.console import render_compare_verdict

        render_compare_verdict(
            CompareVerdict(
                tolerance=0.02,
                close=1,
                moderate=0,
                far=1,
                far_variables=(FarVariable("bus", "spot_price", None),),
            )
        )

        assert _first_nonempty_line(capsys.readouterr().out) == (
            "⚠ 1 of 2 variables close (gap ≤ 2%) · 1 far (gap > 8%)"
        )


class TestCompareVerdictExitCodes:
    """The verdict line does not change the compare exit-code contract."""

    @staticmethod
    def _invoke_main(
        argv: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> tuple[int, str, str]:
        import io
        import sys

        from novomodelo_bridge import cli

        monkeypatch.setattr(sys, "argv", ["novomodelo-bridge", *argv])

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        exit_code = 0

        with patch("sys.stdout", stdout_buf), patch("sys.stderr", stderr_buf):
            try:
                cli.main()
            except SystemExit as exc:
                exit_code = int(exc.code) if exc.code is not None else 0

        return exit_code, stdout_buf.getvalue(), stderr_buf.getvalue()

    @staticmethod
    def _patch_compare_context(monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.conftest import make_nw_files

        # ``.files`` must be a real ``NewaveFiles`` dataclass (not a further
        # MagicMock attribute) — ``hash_input_files`` reflects over it via
        # ``dataclasses.fields``, which raises on a non-dataclass. The paths
        # need not exist: a missing file degrades to a ``None`` hash/size.
        monkeypatch.setattr(
            "novomodelo_bridge.newave.case.NewaveCase.from_directory",
            classmethod(
                lambda cls, _dir: MagicMock(
                    id_map=MagicMock(), files=make_nw_files(Path("nw"))
                )
            ),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.alignment.align_case_entities",
            lambda *_a: empty_alignment(),
        )

    def test_verdict_results_exit_zero_stdout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from novomodelo_bridge.comparators.analyze import build_results_dataset

        self._patch_compare_context(monkeypatch)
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
        ]
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.results.compare_results",
            lambda **k: build_results_dataset(results, PercentileData(), 1e-2),
        )
        novomodelo_dir = tmp_path / "novomodelo"
        novomodelo_dir.mkdir()

        code, stdout, stderr = self._invoke_main(
            [
                "compare",
                "newave",
                str(finished_run(tmp_path / "nw", "newave")),
                str(novomodelo_dir),
            ],
            monkeypatch,
        )

        # compare results is informational -> always exits 0.
        assert code == 0
        # The verdict line is a primary result: on stdout, not stderr.
        verdict_line = _first_nonempty_line(stdout)
        assert verdict_line.startswith(("✓ ", "⚠ "))
        assert "variables close" in verdict_line
        assert "variables close" not in stderr


# -------------------------------------------------------------------
# Compare diagnostics wiring (dx.collect() sink -> render + verdict)
# -------------------------------------------------------------------


def _fake_results_dataset() -> ComparisonDataset:
    """One-row dataset built through the shared dataset-assembly kernel."""
    from novomodelo_bridge.comparators.analyze import build_results_dataset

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
    ]
    return build_results_dataset(results, PercentileData(), 1e-2)


def _fake_decomp_dataset() -> ComparisonDataset:
    """Adds the ``metadata["unmapped"]`` key ``decomp_dataset_summary`` reads."""
    dataset = _fake_results_dataset()
    dataset.metadata["unmapped"] = []
    return dataset


def _dropped_plant_diagnostic() -> Diagnostic:
    from novomodelo_bridge.core.diagnostics import Diagnostic, Severity

    return Diagnostic(
        code="test-dropped-plant",
        severity=Severity.WARNING,
        category="Test",
        title="Dropped test plant",
        summary="one plant was dropped for diagnostics-wiring coverage",
    )


class TestCompareDiagnosticsWiring:
    """A ``Severity.WARNING`` emit() during dataset building must reach both
    the ``--json`` envelope's ``diagnostics`` array and the non-``--json``
    stderr render, on both compare tracks."""

    @staticmethod
    def _patch_decomp_case(monkeypatch: pytest.MonkeyPatch) -> None:
        """Patch ``DecompCase.from_directory`` so the manifest-hashing path
        (``hash_input_files(decomp_case.files)``) reflects over a real
        ``DecompFiles`` dataclass instead of failing on the fake deck dir."""
        from novomodelo_bridge.decomp.id_map import DecompIdMap
        from tests.conftest import make_decomp_case

        monkeypatch.setattr(
            "novomodelo_bridge.decomp.case.DecompCase.from_directory",
            classmethod(
                lambda cls, _dir: make_decomp_case(
                    Path("decomp"), id_map=DecompIdMap(bus_codes=(), bus_names=())
                )
            ),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.align_case_entities",
            lambda *_a: empty_alignment(),
        )

    @staticmethod
    def _invoke(argv: list[str]) -> Any:
        from typer.testing import CliRunner

        from novomodelo_bridge.cli import app

        return CliRunner().invoke(app, argv)

    def test_compare_newave_json_diagnostics_array_is_non_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from novomodelo_bridge.core import diagnostics as dx

        TestCompareVerdictExitCodes._patch_compare_context(monkeypatch)
        diagnostic = _dropped_plant_diagnostic()

        def _compare_results_with_diagnostic(**_kwargs: object) -> ComparisonDataset:
            dx.emit(diagnostic, logger=_LOG)
            return _fake_results_dataset()

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.results.compare_results",
            _compare_results_with_diagnostic,
        )
        novomodelo_dir = tmp_path / "novomodelo"
        write_minimal_hydros_json(novomodelo_dir, [])

        result = self._invoke(
            [
                "compare",
                "newave",
                str(finished_run(tmp_path / "nw", "newave")),
                str(novomodelo_dir),
                "--json",
            ]
        )

        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["diagnostics"]
        assert payload["diagnostics"][0]["code"] == diagnostic.code

    def test_compare_decomp_json_diagnostics_array_is_non_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from novomodelo_bridge.core import diagnostics as dx

        self._patch_decomp_case(monkeypatch)
        diagnostic = _dropped_plant_diagnostic()

        def _build_decomp_dataset_with_diagnostic(
            *_args: object, **_kwargs: object
        ) -> ComparisonDataset:
            dx.emit(diagnostic, logger=_LOG)
            return _fake_decomp_dataset()

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            _build_decomp_dataset_with_diagnostic,
        )

        result = self._invoke(
            [
                "compare",
                "decomp",
                str(finished_run(tmp_path, "decomp")),
                str(tmp_path),
                "--json",
            ]
        )

        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["diagnostics"]
        assert diagnostic.code in [d["code"] for d in payload["diagnostics"]]

    def test_compare_newave_non_json_renders_diagnostic_title_on_stderr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from novomodelo_bridge.core import diagnostics as dx

        TestCompareVerdictExitCodes._patch_compare_context(monkeypatch)
        diagnostic = _dropped_plant_diagnostic()

        def _compare_results_with_diagnostic(**_kwargs: object) -> ComparisonDataset:
            dx.emit(diagnostic, logger=_LOG)
            return _fake_results_dataset()

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.results.compare_results",
            _compare_results_with_diagnostic,
        )
        novomodelo_dir = tmp_path / "novomodelo"
        novomodelo_dir.mkdir()

        result = self._invoke(
            [
                "compare",
                "newave",
                str(finished_run(tmp_path / "nw", "newave")),
                str(novomodelo_dir),
            ]
        )

        assert result.exit_code == 0
        assert diagnostic.title in result.stderr

    def test_compare_decomp_non_json_renders_diagnostic_title_on_stderr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from novomodelo_bridge.core import diagnostics as dx

        self._patch_decomp_case(monkeypatch)
        diagnostic = _dropped_plant_diagnostic()

        def _build_decomp_dataset_with_diagnostic(
            *_args: object, **_kwargs: object
        ) -> ComparisonDataset:
            dx.emit(diagnostic, logger=_LOG)
            return _fake_decomp_dataset()

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            _build_decomp_dataset_with_diagnostic,
        )

        result = self._invoke(
            ["compare", "decomp", str(finished_run(tmp_path, "decomp")), str(tmp_path)]
        )

        assert result.exit_code == 0
        assert diagnostic.title in result.stderr


# -------------------------------------------------------------------
# HTML report tests
# -------------------------------------------------------------------


class TestHtmlReport:
    def test_build_comparison_html_produces_valid_html(self) -> None:
        from novomodelo_bridge.comparators.html_report import (
            build_comparison_html,
        )

        html = build_comparison_html(
            title="Test Report",
            tab_contents={"tab-overview": "<p>Hello</p>"},
        )
        assert "<!DOCTYPE html>" in html
        assert "Test Report" in html
        assert f"plotly-{get_plotlyjs_version()}.min.js" in html
        assert "<p>Hello</p>" in html

    def test_build_comparison_report_no_crash(self) -> None:
        from novomodelo_bridge.comparators.analyze import build_results_dataset
        from novomodelo_bridge.comparators.model import PercentileData
        from novomodelo_bridge.comparators.report_builder import (
            build_comparison_report,
        )

        pct = PercentileData()
        dataset = build_results_dataset([], pct, 0.05)
        html = build_comparison_report(dataset)
        assert "<!DOCTYPE html>" in html
        assert "Novomodelo vs NEWAVE" in html

    def test_build_comparison_report_with_data(self) -> None:
        from novomodelo_bridge.comparators.analyze import build_results_dataset
        from novomodelo_bridge.comparators.model import PercentileData
        from novomodelo_bridge.comparators.report_builder import (
            build_comparison_report,
        )

        results = [
            ResultComparison(
                entity_type="convergence",
                entity_name="iter_1",
                newave_code=1,
                novomodelo_id=1,
                stage=1,
                variable="lower_bound",
                newave_value=1000.0,
                novomodelo_value=1001.0,
                abs_diff=1.0,
                rel_diff=0.001,
            ),
        ]
        pct = PercentileData()
        dataset = build_results_dataset(results, pct, 0.05)
        html = build_comparison_report(dataset)
        assert "<!DOCTYPE html>" in html
        assert "Convergence" in html


class TestCompareHydrosProductivity:
    """Derived operational productivity = generation / turbined (m³/s)."""

    @staticmethod
    def _run():
        from novomodelo_bridge.comparators.newave.results import _compare_hydros

        # stage column min = 9 → offset 9 → stages map to 0 (turb>0) and 1
        # (turb==0, must be filtered out of the productivity comparison).
        nw_hydro = pl.DataFrame(
            {
                "newave_code": [1, 1, 1, 1],
                "stage": [9, 9, 10, 10],
                "variable": ["GHIDUH", "QTURUH", "GHIDUH", "QTURUH"],
                "value": [30.0, 100.0, 0.0, 0.0],
            }
        )
        novomodelo_hydro = pl.DataFrame(
            {
                "entity_id": [1, 1],
                "stage_id": [0, 1],
                "generation_mw": [33.0, 0.0],
                "turbined_m3s": [100.0, 0.0],
            }
        )
        hydros = [CodedEntity(1, "TEST")]
        results, _, _ = _compare_hydros(
            nw_hydro,
            novomodelo_hydro,
            align_by_code("hydro", hydros, hydros),
            {1: {"name": "TEST", "min_storage_hm3": 0.0}},
            {},
        )
        return results

    def test_productivity_emitted_with_ratio_value(self) -> None:
        prod = [r for r in self._run() if r.variable == "productivity_mw_per_m3s"]
        assert len(prod) == 1  # only the turbined>0 stage
        r = prod[0]
        assert r.entity_type == "hydro"
        assert r.stage == 0
        assert r.newave_value == pytest.approx(0.3)  # 30 / 100
        assert r.novomodelo_value == pytest.approx(0.33)  # 33 / 100

    def test_zero_turbined_stage_filtered_out(self) -> None:
        prod = [
            r
            for r in self._run()
            if r.variable == "productivity_mw_per_m3s" and r.stage == 1
        ]
        assert prod == []  # turbined == 0 on both sides → no productivity row


def test_qincruh_is_compared_with_the_incremental_not_the_total_inflow() -> None:
    from novomodelo_bridge.comparators.newave.results import _compare_hydros

    nw_hydro = pl.DataFrame(
        {"newave_code": [1], "stage": [9], "variable": ["QINCRUH"], "value": [10.0]}
    )
    novomodelo_hydro = pl.DataFrame(
        {
            "entity_id": [1],
            "stage_id": [0],
            "inflow_m3s": [40.0],
            "incremental_inflow_m3s": [10.0],
        }
    )

    hydros = [CodedEntity(1, "TEST")]
    [row], _, _ = _compare_hydros(
        nw_hydro,
        novomodelo_hydro,
        align_by_code("hydro", hydros, hydros),
        {1: {"name": "TEST", "min_storage_hm3": 0.0}},
        {},
    )

    assert (row.variable, row.newave_value, row.novomodelo_value) == (
        "incremental_inflow_m3s",
        10.0,
        10.0,
    )


class TestOverviewCostCharts:
    """Overview thermal-cost (CTERM) and other-costs (COPER − CTERM) charts."""

    @staticmethod
    def _data():
        # nw_offset will be 0 (min stage == 0). Distinctive values so the
        # substring assertions can't false-match elsewhere in the plotly JSON.
        nw_sin = pl.DataFrame(
            {
                "newave_code": [0, 0, 0, 0],
                "stage": [0, 0, 1, 1],
                "variable": ["COPER", "CTERM", "COPER", "CTERM"],
                "value": [137.0, 100.0, 70.0, 95.0],  # 10⁶ R$
            }
        )
        novomodelo = pl.DataFrame(
            {
                "stage_id": [0, 1],
                "immediate_cost": [150.0e6, 50.0e6],
                "future_cost": [0.0, 0.0],
                "thermal_cost": [110.0e6, 90.0e6],
                "anticipated_thermal_cost": [0.0, 0.0],
                "thermal_cost_total": [110.0e6, 90.0e6],
            }
        )
        return nw_sin, novomodelo

    def test_thermal_cost_chart_plots_cterm(self) -> None:
        from novomodelo_bridge.comparators.charts import thermal_cost_chart

        html = thermal_cost_chart(*self._data(), nw_offset=0)
        assert "No CTERM" not in html
        assert "NEWAVE CTERM" in html
        assert "100.0" in html and "95.0" in html  # CTERM values
        assert "110.0" in html  # Novomodelo thermal_cost / 1e6

    def test_other_costs_chart_is_coper_minus_cterm(self) -> None:
        from novomodelo_bridge.comparators.charts import other_costs_chart

        html = other_costs_chart(*self._data(), nw_offset=0)
        assert "No COPER" not in html
        # The source model COPER − CTERM: 137−100 = 37, 70−95 = −25 (negative, like the
        # frozen-COPER post-study gap).
        assert "37.0" in html and "-25.0" in html
        # Novomodelo immediate − thermal: 150−110 = 40, 50−90 = −40.
        assert "40.0" in html and "-40.0" in html

    def test_the_immediate_cost_chart_draws_newave_months_past_the_case_end(
        self,
    ) -> None:
        """NEWAVE publishes months a shorter case does not have."""
        from novomodelo_bridge.comparators.charts import immediate_cost_chart

        nw_sin = pl.DataFrame(
            {
                "newave_code": [0, 0, 0],
                "stage": [9, 10, 11],
                "variable": ["COPER"] * 3,
                "value": [1.0, 2.0, 3.0],
            }
        )
        stage_costs = pl.DataFrame(
            {"stage_id": [0, 1], "immediate_cost": [1.0e6, 2.0e6]}
        )

        html = immediate_cost_chart(nw_sin, stage_costs, 9)

        [(traces, _)] = plotly_payloads(html)
        assert [(t["name"], t["x"], t["y"]) for t in traces] == [
            ("NEWAVE COPER", [0, 1, 2], [1.0, 2.0, 3.0]),
            ("Novomodelo immediate_cost", [0, 1, 2], [1.0, 2.0, None]),
        ]

    def test_stage_costs_reader_includes_thermal_cost(self, tmp_path: Path) -> None:
        from novomodelo_bridge.novomodelo.readers import read_novomodelo_stage_costs

        d = tmp_path / "simulation" / "costs" / "scenario_id=0000"
        d.mkdir(parents=True)
        pl.DataFrame(
            {
                "scenario_id": [0, 0],
                "stage_id": [0, 0],
                "block_id": [0, 1],
                "immediate_cost": [10.0, 20.0],
                "future_cost": [5.0, 5.0],
                "thermal_cost": [8.0, 12.0],
                "anticipated_thermal_cost": [0.0, 0.0],
            }
        ).write_parquet(d / "data.parquet")

        df = read_novomodelo_stage_costs(tmp_path)
        assert "thermal_cost" in df.columns
        row = df.filter(pl.col("stage_id") == 0).row(0, named=True)
        assert row["thermal_cost"] == pytest.approx(20.0)  # block sum 8 + 12
        assert row["immediate_cost"] == pytest.approx(30.0)  # 10 + 20
        assert "thermal_cost_total" in df.columns
        assert row["thermal_cost_total"] == pytest.approx(20.0)

    def test_stage_costs_reader_folds_anticipated_into_thermal_total(
        self, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.novomodelo.readers import read_novomodelo_stage_costs

        d = tmp_path / "simulation" / "costs" / "scenario_id=0000"
        d.mkdir(parents=True)
        pl.DataFrame(
            {
                "scenario_id": [0],
                "stage_id": [0],
                "block_id": [0],
                "immediate_cost": [30.0],
                "future_cost": [5.0],
                "thermal_cost": [8.0],
                "anticipated_thermal_cost": [7.0],
            }
        ).write_parquet(d / "data.parquet")

        row = read_novomodelo_stage_costs(tmp_path).row(0, named=True)
        assert row["thermal_cost"] == pytest.approx(8.0)
        assert row["anticipated_thermal_cost"] == pytest.approx(7.0)
        # The source-model-comparable thermal total = live + anticipated GNL fuel.
        assert row["thermal_cost_total"] == pytest.approx(15.0)

    def test_thermal_cost_chart_includes_anticipated_in_novomodelo_series(self) -> None:
        from novomodelo_bridge.comparators.charts import thermal_cost_chart

        nw_sin = pl.DataFrame(
            {
                "newave_code": [0],
                "stage": [0],
                "variable": ["CTERM"],
                "value": [100.0],
            }
        )
        novomodelo = pl.DataFrame(
            {
                "stage_id": [0],
                "immediate_cost": [150.0e6],
                "future_cost": [0.0],
                "thermal_cost": [90.0e6],
                "anticipated_thermal_cost": [10.0e6],
                "thermal_cost_total": [100.0e6],
            }
        )
        html = thermal_cost_chart(nw_sin, novomodelo, nw_offset=0)
        # Novomodelo series plots thermal_cost_total (90 + 10) = 100, not 90.
        assert "100.0" in html
        assert "anticipated" in html  # legend label

    def test_generic_violation_groups_all_source_model_restriction_parcelas(
        self,
    ) -> None:
        from novomodelo_bridge.comparators.charts import _resolve_cost_categories

        # novomodelo-bridge converts the risk-aversion curve/surface (CAR/SAR), electric
        # (RESTELETRICA), interchange (INTERC. MIN.), hydraulic (RHQ/RHV) and
        # piecewise-linear (RLPP) restrictions ALL into generic constraints, so the
        # source model's separate parcelas must sum into the single "Generic
        # Constraints" row to compare against Novomodelo's aggregated
        # generic_violation_cost.
        nw_costs = {
            "VIOLACAO CAR": 1.0e7,
            "VIOLACAO SAR": 2.0e7,
            "VIOL. RESTELETRICA": 3.0e7,
            "VIOL. INTERC. MIN.": 4.0e7,
            "VIOLACAO RHQ": 5.0e7,
            "VIOLACAO RHV": 6.0e7,
            "VIOL.RLPP DEFLMAX": 7.0e7,
            "VIOL.RLPP DEFLMAXU": 8.0e7,
            "VIOL.RLPP TURBMAX": 9.0e7,
            "VIOL.RLPP TURBMAXU": 1.0e8,
        }
        novomodelo_costs = {
            "generic_violation_cost": 5.5e8,
            "storage_violation_cost": 1.0e7,
        }

        cats = {
            label: (nw, cb)
            for label, nw, cb, _ in _resolve_cost_categories(nw_costs, novomodelo_costs)
        }
        # All 10 the source model parcelas land in one row, equal to Novomodelo's aggregate.
        assert cats["Generic Constraints"] == pytest.approx((5.5e8, 5.5e8))
        # CAR/SAR are not storage-bounds parcelas: the row's source-model side is empty
        # and its Novomodelo side carries the individual-reservoir slack.
        assert cats["Storage Bounds"][0] == pytest.approx(0.0)
        assert cats["Storage Bounds"][1] == pytest.approx(1.0e7)

    def test_fpha_violation_compares_with_the_source_model_fpha_parcela(
        self,
    ) -> None:
        from novomodelo_bridge.comparators.charts import _resolve_cost_categories

        cats = {
            label: (nw, cb)
            for label, nw, cb, _ in _resolve_cost_categories(
                {"VIOLACAO FPHA": 3.0e6}, {"fpha_violation_cost": 2.0e6}
            )
        }
        assert cats == {"FPHA Planes": pytest.approx((3.0e6, 2.0e6))}


class TestDecisionBasisThermalRows:
    """A source reporting its thermal cost on the decision basis (DECOMP with
    GNL plants) gets the thermal row split; one reporting it as delivered
    (NEWAVE, DECOMP without GNL) keeps one row against both columns."""

    _NOVOMODELO = {"thermal_cost": 9.0e9, "anticipated_thermal_cost": 1.0e9}

    @staticmethod
    def _rows(nw_costs: dict[str, float], novomodelo: dict[str, float]) -> dict:
        from novomodelo_bridge.comparators.charts import _resolve_cost_categories

        return {
            label: (nw, cb)
            for label, nw, cb, _ in _resolve_cost_categories(nw_costs, novomodelo)
        }

    def test_the_decision_basis_splits_the_thermal_row(self) -> None:
        rows = self._rows(
            {"TERMICA SEM GNL": 8.0e9, "GNL COMANDADO": 2.0e9}, self._NOVOMODELO
        )

        assert rows == {
            "Thermal excl. GNL": pytest.approx((8.0e9, 9.0e9)),
            "GNL committed in study": pytest.approx((2.0e9, 1.0e9)),
        }

    def test_the_delivery_basis_keeps_one_row(self) -> None:
        rows = self._rows({"GERACAO TERMICA": 11.0e9}, self._NOVOMODELO)

        assert rows == {"Thermal": pytest.approx((11.0e9, 10.0e9))}

    def test_both_bases_at_once_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="both"):
            self._rows(
                {"GERACAO TERMICA": 11.0e9, "GNL COMANDADO": 2.0e9}, self._NOVOMODELO
            )

    @pytest.mark.parametrize(
        "nw_costs",
        [
            {"TERMICA SEM GNL": 8.0e9, "GNL COMANDADO": 2.0e9, "DEFICIT": 1.0e9},
            {"GERACAO TERMICA": 10.0e9, "DEFICIT": 1.0e9},
        ],
    )
    def test_the_thermal_cost_sums_the_thermal_rows(
        self, nw_costs: dict[str, float]
    ) -> None:
        from novomodelo_bridge.comparators.charts.costs import thermal_cost

        thermal = thermal_cost(nw_costs, {**self._NOVOMODELO, "deficit_cost": 5.0e9})

        assert (thermal.reference, thermal.novomodelo) == pytest.approx(
            (10.0e9, 10.0e9)
        )

    def test_the_split_rows_are_not_unclassified_in_the_net_bound(self) -> None:
        from novomodelo_bridge.comparators.charts import net_of_penalties_table

        conv = pl.DataFrame({"iteration": [1], "lower_bound": [20.0e9]})
        html = net_of_penalties_table(
            conv,
            conv,
            {"TERMICA SEM GNL": 8.0e9, "GNL COMANDADO": 2.0e9},
            self._NOVOMODELO,
        )

        assert "not classified" not in html

    def test_the_table_shows_gnl_delivered_under_the_total(self) -> None:
        from novomodelo_bridge.comparators.charts.costs import cost_breakdown_table

        html = cost_breakdown_table(
            {"TERMICA SEM GNL": 8.0e9, "GNL COMANDADO": 2.0e9},
            self._NOVOMODELO,
            "DECOMP",
            {"reference": 3.0e9, "novomodelo": 3.3e9},
        )

        total, info = html.split('<tr class="cb-total">')[1].split(
            '<tr class="cb-info">'
        )
        assert ">10.000<" in total  # 8 + 2 on the reference side, without the 3
        assert re.findall(r'<td class="cb-num">(.*?)</td>', info) == [
            "3.000",
            "3.300",
            "0.300",
            "+10.0%",
        ]
        assert "not in the total" in html

    def test_the_table_has_no_gnl_row_without_delivered_gnl(self) -> None:
        from novomodelo_bridge.comparators.charts.costs import cost_breakdown_table

        html = cost_breakdown_table({"GERACAO TERMICA": 10.0e9}, self._NOVOMODELO)

        assert "cb-info" not in html
        assert "GNL delivered" not in html


class TestNetOfPenaltiesTable:
    """Overview table of each model's lower bound net of its expected
    constraint-violation penalties."""

    @staticmethod
    def _conv(bounds: dict[int, float | None]) -> pl.DataFrame:
        return pl.DataFrame(
            {"iteration": list(bounds), "lower_bound": list(bounds.values())},
            schema={"iteration": pl.Int64, "lower_bound": pl.Float64},
        )

    @staticmethod
    def _cells(html: str, row: str) -> list[str]:
        match = re.search(rf'<td class="cb-cat">{row}</td>(.*?)</tr>', html)
        assert match is not None, row
        return re.findall(r'<td class="cb-num">(.*?)</td>', match.group(1))

    def test_nets_the_violation_categories_out_of_each_final_bound(self) -> None:
        from novomodelo_bridge.comparators.charts import net_of_penalties_table

        html = net_of_penalties_table(
            # Out of iteration order, with a trailing null bound, so the final
            # bound is the last non-null one by iteration.
            self._conv({3: 120e9, 1: 100e9, 4: None}),
            self._conv({1: 90e9, 2: 118e9}),
            {"GERACAO TERMICA": 10e9, "FOLGA RESTRICOES": 60e9},
            {"thermal_cost": 9e9, "generic_violation_cost": 1e9},
            reference_label="DECOMP",
        )

        assert self._cells(html, "Final lower bound") == [
            "120.000",
            "118.000",
            "-2.000",
            "-1.7%",
        ]
        assert self._cells(html, "Expected violation penalties")[:2] == [
            "60.000",
            "1.000",
        ]
        assert self._cells(html, "Lower bound net of penalties")[:2] == [
            "60.000",
            "117.000",
        ]
        assert "DECOMP" in html
        assert "Unitemized Constr. Slack" in html
        assert "Generic Constraints" in html
        assert "Thermal" not in html

    def test_empty_when_neither_model_reports_a_lower_bound(self) -> None:
        from novomodelo_bridge.comparators.charts import net_of_penalties_table

        html = net_of_penalties_table(
            None, self._conv({1: None}), {"GERACAO TERMICA": 1e9}, {}
        )

        assert html == ""

    def test_a_missing_cost_breakdown_reads_as_unknown_not_zero(self) -> None:
        from novomodelo_bridge.comparators.charts import net_of_penalties_table

        html = net_of_penalties_table(
            self._conv({1: 50e9}),
            self._conv({1: 49e9}),
            {"FOLGA RESTRICOES": 5e9},
            {},
        )

        assert self._cells(html, "Expected violation penalties") == [
            "5.000",
            "—",
            "—",
            "—",
        ]
        assert self._cells(html, "Lower bound net of penalties")[:2] == [
            "45.000",
            "—",
        ]

    def test_unclassified_categories_are_named_in_the_caption(self) -> None:
        from novomodelo_bridge.comparators.charts import net_of_penalties_table

        html = net_of_penalties_table(
            self._conv({1: 50e9}),
            self._conv({1: 49e9}),
            {"PARCELA NOVA": 5e9},
            {"thermal_cost": 1e9},
        )

        assert "not classified: Parcela Nova" in html
        assert self._cells(html, "Expected violation penalties")[:2] == [
            "0.000",
            "0.000",
        ]

    def test_every_violation_category_is_a_cost_map_label(self) -> None:
        from novomodelo_bridge.comparators.charts.costs import (
            _COST_MAP,
            _VIOLATION_CATEGORIES,
        )

        assert _VIOLATION_CATEGORIES <= {label for label, *_ in _COST_MAP}


# -------------------------------------------------------------------
# Edge cases and error handling
# -------------------------------------------------------------------


class TestEdgeCases:
    """Test graceful handling of missing/empty data."""

    def test_newave_readers_missing_dir(self, tmp_path: Path) -> None:
        """The source model readers return empty DataFrames when dir missing."""
        from novomodelo_bridge.comparators.newave.readers import (
            read_medias_hydro,
            read_medias_market,
            read_medias_thermal,
            read_pmo_convergence,
            read_pmo_productivity_detail,
        )

        fake_dir = tmp_path / "nonexistent"
        assert read_medias_hydro(fake_dir).is_empty()
        assert read_medias_thermal(fake_dir).is_empty()
        assert read_medias_market(fake_dir).is_empty()
        assert read_pmo_convergence(fake_dir).is_empty()
        assert read_pmo_productivity_detail(fake_dir).is_empty()

    def test_novomodelo_readers_missing_dir(self, tmp_path: Path) -> None:
        """Novomodelo readers return empty DataFrames when dir missing."""
        from novomodelo_bridge.novomodelo.readers import (
            read_novomodelo_bus_means,
            read_novomodelo_convergence,
            read_novomodelo_hydro_means,
            read_novomodelo_hydro_metadata,
            read_novomodelo_thermal_means,
        )

        fake_dir = tmp_path / "nonexistent"
        assert read_novomodelo_hydro_means(fake_dir).is_empty()
        assert read_novomodelo_thermal_means(fake_dir).is_empty()
        assert read_novomodelo_bus_means(fake_dir).is_empty()
        assert read_novomodelo_convergence(fake_dir).is_empty()
        assert read_novomodelo_hydro_metadata(fake_dir) == {}

    def test_novomodelo_convergence_reads_upper_bound(self, tmp_path: Path) -> None:
        """The reader takes ``upper_bound`` itself, not the prefix-sharing
        ``upper_bound_std``/``upper_bound_kind`` columns beside it — the failure
        mode is a silently empty convergence frame."""
        import polars as pl

        from novomodelo_bridge.novomodelo.readers import read_novomodelo_convergence

        training = tmp_path / "training"
        training.mkdir()
        pl.DataFrame(
            {
                "iteration": [1, 2],
                "lower_bound": [10.0, 20.0],
                "upper_bound_std": [1.0, 0.5],
                "upper_bound_kind": ["statistical", "statistical"],
                "upper_bound": [15.0, 22.0],
            }
        ).write_parquet(training / "convergence.parquet")

        df = read_novomodelo_convergence(tmp_path)
        assert not df.is_empty()
        assert df["iteration"].to_list() == [1, 2]
        assert df["lower_bound"].to_list() == [10.0, 20.0]
        assert df["upper_bound"].to_list() == [15.0, 22.0]

    def test_empty_alignment_produces_no_results(self) -> None:
        """Alignment with no entities produces empty comparison."""
        summary = build_results_summary([])
        assert summary.total == 0

    def test_html_report_with_empty_results(self) -> None:
        """HTML report renders without error on empty results."""
        from novomodelo_bridge.comparators.analyze import build_results_dataset
        from novomodelo_bridge.comparators.model import PercentileData
        from novomodelo_bridge.comparators.report_builder import (
            build_comparison_report,
        )

        pct = PercentileData()
        dataset = build_results_dataset([], pct, 0.05)
        html = build_comparison_report(dataset)
        assert "<!DOCTYPE html>" in html

    def test_metric_card_html(self) -> None:
        """metric_card produces expected HTML structure."""
        from novomodelo_bridge.comparators.html_report import metric_card

        html = metric_card("42", "Total")
        assert "42" in html
        assert "Total" in html
        assert "metric-card" in html


# -------------------------------------------------------------------
# Integration tests — full report pipeline
# -------------------------------------------------------------------


class TestComparisonReportIntegration:
    """Integration tests for build_comparison_report() with realistic data.

    Exercises the full pipeline: ResultComparison entries across multiple
    entity types, PercentileData with non-empty DataFrames, and the HTML
    assembly that calls all 8 tab builders.
    """

    @staticmethod
    def _make_results() -> list[ResultComparison]:
        """Build a representative set of comparison results across entity types."""
        return [
            ResultComparison(
                entity_type="hydro",
                entity_name="PLANT_A",
                newave_code=1,
                novomodelo_id=0,
                stage=0,
                variable="generation_mw",
                newave_value=1200.0,
                novomodelo_value=1195.0,
                abs_diff=5.0,
                rel_diff=0.004,
            ),
            ResultComparison(
                entity_type="hydro",
                entity_name="PLANT_A",
                newave_code=1,
                novomodelo_id=0,
                stage=1,
                variable="storage_final_hm3",
                newave_value=4500.0,
                novomodelo_value=4510.0,
                abs_diff=10.0,
                rel_diff=0.002,
            ),
            ResultComparison(
                entity_type="thermal",
                entity_name="GAS_A",
                newave_code=10,
                novomodelo_id=0,
                stage=0,
                variable="generation_mw",
                newave_value=300.0,
                novomodelo_value=298.0,
                abs_diff=2.0,
                rel_diff=0.007,
            ),
            ResultComparison(
                entity_type="bus",
                entity_name="SE",
                newave_code=1,
                novomodelo_id=0,
                stage=0,
                variable="spot_price",
                newave_value=150.0,
                novomodelo_value=152.0,
                abs_diff=2.0,
                rel_diff=0.013,
            ),
            ResultComparison(
                entity_type="convergence",
                entity_name="iteration_1",
                newave_code=1,
                novomodelo_id=1,
                stage=1,
                variable="lower_bound",
                newave_value=50000.0,
                novomodelo_value=50100.0,
                abs_diff=100.0,
                rel_diff=0.002,
            ),
        ]

    @staticmethod
    def _make_percentile_data() -> PercentileData:
        """Build a PercentileData with minimal non-empty polars DataFrames."""
        hydro_df = pl.DataFrame(
            {
                "entity_id": [0, 0, 0],
                "stage_id": [0, 1, 2],
                "generation_mw_p10": [1000.0, 1050.0, 1100.0],
                "generation_mw_p50": [1200.0, 1250.0, 1300.0],
                "generation_mw_p90": [1400.0, 1450.0, 1500.0],
                "storage_final_hm3_p10": [4000.0, 4100.0, 4200.0],
                "storage_final_hm3_p50": [4500.0, 4550.0, 4600.0],
                "storage_final_hm3_p90": [5000.0, 5050.0, 5100.0],
            }
        )
        thermal_df = pl.DataFrame(
            {
                "entity_id": [0, 0, 0],
                "stage_id": [0, 1, 2],
                "generation_mw_p10": [250.0, 260.0, 270.0],
                "generation_mw_p50": [300.0, 310.0, 320.0],
                "generation_mw_p90": [350.0, 360.0, 370.0],
            }
        )
        return PercentileData(hydro=hydro_df, thermal=thermal_df)

    def test_comparison_report_full_pipeline(self) -> None:
        """Full pipeline: multi-entity data renders all 8 tab sections."""
        from novomodelo_bridge.comparators.analyze import build_results_dataset
        from novomodelo_bridge.comparators.html_report import COMPARISON_TABS
        from novomodelo_bridge.comparators.report_builder import build_comparison_report

        results = self._make_results()
        pctiles = self._make_percentile_data()

        dataset = build_results_dataset(results, pctiles, 0.05)
        html = build_comparison_report(dataset)

        assert "<!DOCTYPE html>" in html
        for tab_id, _label in COMPARISON_TABS:
            assert tab_id in html, f"Tab section '{tab_id}' missing from HTML output"

    def test_comparison_report_contains_plotly_chart(self) -> None:
        """Full pipeline with real data produces at least one Plotly chart."""
        from novomodelo_bridge.comparators.analyze import build_results_dataset
        from novomodelo_bridge.comparators.report_builder import build_comparison_report

        results = self._make_results()
        pctiles = self._make_percentile_data()

        dataset = build_results_dataset(results, pctiles, 0.05)
        html = build_comparison_report(dataset)

        assert "Plotly.newPlot" in html


class TestCompareResultsReturnsDataset:
    """``compare_results`` returns a validated ``ComparisonDataset``.

    Drives the REAL ``compare_results`` with every reader patched to empty so the
    return-type contract is exercised end-to-end without any case files: every
    Novomodelo and source-model reader (MEDIAS / nwlistop / pmo included) returns an
    empty frame/dict, and the generic-constraint loaders are empty.
    """

    _MINI_DECK_HORIZON = StudyHorizon(
        start_year=2026,
        start_month=8,
        num_anos=5,
        pos_months=60,
        study_months=53,
        total_stages=113,
        deck_study_months=53,
        deck_pos_months=60,
    )

    @staticmethod
    def _patch_all_readers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        import pandas as pd

        from novomodelo_bridge.novomodelo.plant_bounds import PlantBounds

        cr = "novomodelo_bridge.novomodelo.readers."
        nr = "novomodelo_bridge.comparators.newave.readers."
        empty_pl = pl.DataFrame
        empty_pd = lambda *a, **k: pd.DataFrame()  # noqa: E731

        # The source-model MEDIAS / nwlistop readers return empty (no result
        # files in the case dir); the MEDIAS block still runs (no saidas/ gate).
        medias_schema = {
            "newave_code": pl.Int64,
            "stage": pl.Int64,
            "variable": pl.Utf8,
            "value": pl.Float64,
        }
        for name in (
            "read_medias_hydro",
            "read_medias_thermal",
            "read_medias_market",
            "read_medias_sin",
        ):
            monkeypatch.setattr(
                nr + name, lambda *a, **k: pl.DataFrame(schema=medias_schema)
            )
        monkeypatch.setattr(
            nr + "read_nwlistop_intercambio", lambda *a, **k: empty_pl()
        )

        # Frame-returning Novomodelo readers.
        for name in (
            "read_novomodelo_hydro_means",
            "read_novomodelo_thermal_means",
            "read_novomodelo_bus_means",
            "read_novomodelo_hydro_percentiles",
            "read_novomodelo_thermal_percentiles",
            "read_novomodelo_bus_percentiles",
            "read_novomodelo_line_means",
            "read_novomodelo_line_percentiles",
            "read_novomodelo_hydro_total_flows",
            "read_novomodelo_hydro_withdrawal",
            "read_novomodelo_hydro_per_stage_bounds",
            "read_novomodelo_spillage_energy",
            "read_novomodelo_stage_costs",
            "read_novomodelo_bus_aggregates",
            "read_novomodelo_convergence",
            "read_novomodelo_iteration_timing",
            "read_novomodelo_productivity_detail",
        ):
            monkeypatch.setattr(cr + name, lambda *a, **k: empty_pl())
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.plant_bounds.read_novomodelo_plant_bounds",
            lambda *a, **k: PlantBounds(hydro=empty_pl(), thermal=empty_pl()),
        )
        # Dict / scalar Novomodelo readers.
        monkeypatch.setattr(cr + "read_novomodelo_hydro_metadata", lambda *a, **k: {})
        monkeypatch.setattr(cr + "read_novomodelo_hydro_bus_labels", lambda *a, **k: {})
        monkeypatch.setattr(cr + "read_novomodelo_thermal_metadata", lambda *a, **k: {})
        monkeypatch.setattr(cr + "read_novomodelo_bus_metadata", lambda *a, **k: {})
        monkeypatch.setattr(cr + "read_novomodelo_cost_breakdown", lambda *a, **k: {})
        monkeypatch.setattr(
            cr + "read_novomodelo_training_duration", lambda *a, **k: 0.0
        )

        # The remaining source-model readers (pmo / net-load / tim).
        monkeypatch.setattr(nr + "read_pmo_convergence", lambda *a, **k: empty_pl())
        monkeypatch.setattr(
            nr + "read_pmo_productivity_detail", lambda *a, **k: empty_pl()
        )
        monkeypatch.setattr(nr + "read_newave_net_load", lambda *a, **k: empty_pl())
        monkeypatch.setattr(
            nr + "read_newave_tim_iterations", lambda *a, **k: empty_pl()
        )
        monkeypatch.setattr(nr + "read_pmo_cost_breakdown", lambda *a, **k: {})
        monkeypatch.setattr(nr + "read_newave_tim_stages", lambda *a, **k: {})

        # Names / cadastro.
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.alignment.read_reference_names",
            lambda _case: ({}, {}, {}),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.newave.converters.hydro.read_cadastro",
            lambda _case: empty_pd(),
        )

        # Generic-constraint loaders (case dir resolves under tmp_path).
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.case_io.case_dir_for", lambda _d: tmp_path
        )
        from novomodelo_bridge.novomodelo.constraint_expr import (
            resolve_generic_constraints,
        )

        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_resolved_generic_constraints",
            lambda *_a: resolve_generic_constraints([], None, {}),
        )

    def test_compare_results_returns_validated_dataset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from novomodelo_bridge.comparators.dataset import ComparisonDataset
        from novomodelo_bridge.comparators.newave.results import compare_results

        self._patch_all_readers(monkeypatch, tmp_path)

        case = MagicMock()
        case.files.directory = tmp_path
        case.horizon = self._MINI_DECK_HORIZON

        out = compare_results(
            case=case,
            aligned=empty_alignment(),
            novomodelo_output_dir=tmp_path,
            tolerance=0.05,
        )

        assert isinstance(out, ComparisonDataset)
        out.validate()
        # The render inputs round-trip through the serialized artifact's
        # nested render payload; "results" never appears as a top-level key.
        assert out.render.results == []
        paths = out.to_dir(tmp_path / "artifacts")
        written = json.loads(paths[2].read_text(encoding="utf-8"))
        assert "results" not in written
        assert "top_divergences" in written
        deck_record = ComparedHorizon(
            study_months=53,
            deck_study_months=53,
            transition_month="2031-01",
            deck_study_end_month="2030-12",
            post_study_months=60,
            deck_post_study_months=60,
            case_end_month="2035-12",
        )
        assert compared_horizon_of(out.metadata) == deck_record
        reread = ComparisonDataset.from_dir(tmp_path / "artifacts")
        assert compared_horizon_of(reread.metadata) == deck_record

    def test_the_plant_bounds_reach_the_render_inputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from novomodelo_bridge.comparators.dataset import ComparisonDataset
        from novomodelo_bridge.comparators.newave.results import compare_results
        from novomodelo_bridge.novomodelo.plant_bounds import PlantBounds

        self._patch_all_readers(monkeypatch, tmp_path)
        bounds = PlantBounds(
            hydro=pl.DataFrame(
                {
                    "entity_id": [0, 0, 0],
                    "stage_id": [0, 1, 2],
                    "max_storage_hm3": [10.0, 11.0, None],
                }
            ),
            thermal=pl.DataFrame(
                {
                    "entity_id": [3, 3, 3],
                    "stage_id": [0, 1, 2],
                    "max_generation_mw": [300.0, 310.0, 320.0],
                }
            ),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.plant_bounds.read_novomodelo_plant_bounds",
            lambda *_a, **_k: bounds,
        )
        # MEDIAS labels stages 3 and 4: the source model's last stage is 0-based 1.
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.readers.read_medias_hydro",
            lambda *_a, **_k: pl.DataFrame(
                {
                    "newave_code": [1, 1],
                    "stage": [3, 4],
                    "variable": ["VTURB", "VTURB"],
                    "value": [1.0, 1.0],
                }
            ),
        )
        case = MagicMock()
        case.files.directory = tmp_path
        case.horizon = self._MINI_DECK_HORIZON

        out = compare_results(
            case=case,
            aligned=empty_alignment(),
            novomodelo_output_dir=tmp_path,
            tolerance=0.05,
        )

        assert out.render.novomodelo_hydro_bounds.to_dicts() == [
            {"entity_id": 0, "stage_id": 0, "max_storage_hm3": 10.0},
            {"entity_id": 0, "stage_id": 1, "max_storage_hm3": 11.0},
        ]
        assert out.render.novomodelo_thermal_bounds["stage_id"].to_list() == [0, 1]
        paths = out.to_dir(tmp_path / "artifacts")
        written = json.loads(paths[2].read_text(encoding="utf-8"))["__render__"]
        assert {"novomodelo_hydro_bounds", "novomodelo_thermal_bounds"} <= set(written)
        assert "novomodelo_hydro_per_stage_bounds" not in written
        reread = ComparisonDataset.from_dir(tmp_path / "artifacts")
        assert reread.render.novomodelo_hydro_bounds.equals(
            out.render.novomodelo_hydro_bounds
        )

    def test_productivity_tab_uses_the_case_fictitious_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The tab's accumulated productivities are computed with the case's
        fictitious set and reach the tab."""
        import pandas as pd

        from novomodelo_bridge.comparators.newave.results import compare_results

        self._patch_all_readers(monkeypatch, tmp_path)
        monkeypatch.setattr(
            "novomodelo_bridge.newave.converters.hydro.read_cadastro",
            lambda _case: pd.DataFrame({"produtibilidade_especifica": [0.01]}),
        )
        seen: dict[str, object] = {}

        def _accumulated(
            cadastro: pd.DataFrame, confhd_df: pd.DataFrame, *, fictitious: object
        ) -> dict[int, float]:
            seen["fictitious"] = fictitious
            return {1: 2.5}

        monkeypatch.setattr(
            "novomodelo_bridge.newave.converters.constraints."
            "compute_accumulated_integrated_productivities",
            _accumulated,
        )
        import novomodelo_bridge.comparators.analyze as analyze

        real_detail = analyze.build_productivity_detail

        def _detail(
            hydros: Alignment,
            nw_prod_detail: pl.DataFrame,
            nw_cadastro: pd.DataFrame,
            novomodelo_prod_detail: dict[int, dict],
            cb_accumulated: dict[int, float],
        ) -> pl.DataFrame:
            seen["accumulated"] = cb_accumulated
            return real_detail(
                hydros,
                nw_prod_detail,
                nw_cadastro,
                novomodelo_prod_detail,
                cb_accumulated,
            )

        monkeypatch.setattr(analyze, "build_productivity_detail", _detail)

        case = MagicMock()
        case.files.directory = tmp_path
        case.horizon = self._MINI_DECK_HORIZON
        case.fictitious_codes = frozenset({7})

        compare_results(
            case=case,
            aligned=empty_alignment(),
            novomodelo_output_dir=tmp_path,
            tolerance=0.05,
        )

        assert seen["fictitious"] == frozenset({7})
        assert seen["accumulated"] == {1: 2.5}

    def test_accumulated_productivities_that_fail_are_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import pandas as pd

        from novomodelo_bridge.comparators.newave.results import compare_results

        self._patch_all_readers(monkeypatch, tmp_path)
        monkeypatch.setattr(
            "novomodelo_bridge.newave.converters.hydro.read_cadastro",
            lambda _case: pd.DataFrame({"produtibilidade_especifica": [0.01]}),
        )

        def _fail(*_args: object, **_kwargs: object) -> dict[int, float]:
            raise KeyError("codigo_usina")

        monkeypatch.setattr(
            "novomodelo_bridge.newave.converters.constraints."
            "compute_accumulated_integrated_productivities",
            _fail,
        )
        case = MagicMock()
        case.files.directory = tmp_path
        case.horizon = self._MINI_DECK_HORIZON

        with dx.collect() as collected:
            compare_results(
                case=case,
                aligned=empty_alignment(),
                novomodelo_output_dir=tmp_path,
                tolerance=0.05,
            )

        [diag] = [
            d for d in collected if d.code == "productivity-accumulated-unavailable"
        ]
        assert diag.severity is dx.Severity.WARNING
        assert diag.notes == ["Reason: KeyError: 'codigo_usina'"]

    def test_the_thermal_means_reach_the_render_inputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from novomodelo_bridge.comparators.newave.results import compare_results

        self._patch_all_readers(monkeypatch, tmp_path)
        thermal_means = pl.DataFrame(
            {
                "entity_id": [0, 0, 0],
                "stage_id": [0, 1, 2],
                "generation_mw": [17.5, 18.5, 19.5],
                "generation_cost": [40_000.0, 41_000.0, 42_000.0],
                "generation_mwh": [7_000.0, 7_100.0, 7_200.0],
            }
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_thermal_means",
            lambda *_a, **_k: thermal_means,
        )
        # MEDIAS stages 1 and 2 are the 1-based labels of stages 0 and 1.
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.readers.read_medias_hydro",
            lambda *_a, **_k: pl.DataFrame(
                {
                    "newave_code": [1, 1],
                    "stage": [1, 2],
                    "variable": ["GHIDUH"] * 2,
                    "value": [0.0, 0.0],
                }
            ),
        )
        case = MagicMock()
        case.files.directory = tmp_path
        case.horizon = self._MINI_DECK_HORIZON

        dataset = compare_results(
            case=case,
            aligned=empty_alignment(),
            novomodelo_output_dir=tmp_path,
            tolerance=0.05,
        )

        assert dataset.render.novomodelo_thermal_means.equals(
            thermal_means.filter(pl.col("stage_id") <= 1)
        )


class TestProductivityDetail:
    """Productivity-tab readers, assembly, and charts.

    The Productivity tab is a *static* conversion-fidelity check: The source model pmo
    productivities vs what novomodelo-bridge computes from the same HIDR cadastro, plus a
    per-stage realized-productivity line chart and a grouped building-blocks table.
    """

    @staticmethod
    def _write_hydros_json(tmp_path: Path) -> None:
        """Write a tiny ``system/hydros.json`` (building blocks only)."""
        system = tmp_path / "system"
        system.mkdir(parents=True, exist_ok=True)
        (system / "hydros.json").write_text(
            json.dumps(
                {
                    "hydros": [
                        {
                            "id": 0,
                            "name": "ALPHA",
                            "reservoir": {
                                "min_storage_hm3": 100.0,
                                "max_storage_hm3": 500.0,
                            },
                            "specific_productivity_mw_per_m3s_per_m": 0.009,
                            "tailrace": {
                                "type": "polynomial",
                                "coefficients": [672.0],
                            },
                            "hydraulic_losses": {"type": "constant", "value_m": 0.8},
                        },
                        {
                            "id": 1,
                            "name": "BETA",
                            "reservoir": {
                                "min_storage_hm3": 0.0,
                                "max_storage_hm3": 0.0,
                            },
                            "specific_productivity_mw_per_m3s_per_m": 0.01,
                            "tailrace": {
                                "type": "polynomial",
                                "coefficients": [400.0],
                            },
                            "hydraulic_losses": {"type": "constant", "value_m": 0.0},
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )

    def test_novomodelo_productivity_detail_reader(self, tmp_path: Path) -> None:
        """Novomodelo reader surfaces the converted building blocks per hydro."""
        from novomodelo_bridge.novomodelo.readers import (
            read_novomodelo_productivity_detail,
        )

        out = tmp_path / "output"
        out.mkdir()
        self._write_hydros_json(tmp_path)  # hydros.json resolves from case_dir

        detail = read_novomodelo_productivity_detail(out)
        assert set(detail) == {0, 1}
        alpha = detail[0]
        assert alpha["name"] == "ALPHA"
        assert alpha["specific_productivity"] == pytest.approx(0.009)
        assert alpha["tailwater_m"] == pytest.approx(672.0)
        assert alpha["losses_m"] == pytest.approx(0.8)
        assert alpha["vmin_hm3"] == pytest.approx(100.0)
        assert alpha["vmax_hm3"] == pytest.approx(500.0)
        # Point/equivalent/accumulated productivity is the bridge's own computation.
        assert "point" not in alpha
        assert "equivalent" not in alpha
        assert "accumulated" not in alpha

    def test_novomodelo_productivity_detail_missing_dir(self, tmp_path: Path) -> None:
        from novomodelo_bridge.novomodelo.readers import (
            read_novomodelo_productivity_detail,
        )

        assert read_novomodelo_productivity_detail(tmp_path / "nope") == {}

    def test_pmo_productivity_detail_missing_pmo(self, tmp_path: Path) -> None:
        from novomodelo_bridge.comparators.newave.readers import (
            read_pmo_productivity_detail,
        )

        df = read_pmo_productivity_detail(tmp_path / "nope")
        assert df.is_empty()
        assert df.columns == [
            "plant_name",
            "altura_min",
            "altura_65",
            "altura_max",
            "equivalent",
            "accumulated_earm",
        ]

    @staticmethod
    def _detail_df():
        """A small productivity_detail frame for the chart/table smoke tests.

        ``cb_point`` / ``cb_equivalent`` / ``cb_accumulated`` are the
        novomodelo-bridge *static* values (here close to the pmo side, so the
        scatters cluster on y = x).
        """
        from novomodelo_bridge.comparators.analyze import _PRODUCTIVITY_DETAIL_SCHEMA

        return pl.DataFrame(
            {
                "plant_name": ["ALPHA", "BETA"],
                "newave_code": [1, 2],
                "novomodelo_id": [0, 1],
                "nw_altura_min": [0.69, None],
                "nw_altura_65": [0.81, 0.40],
                "nw_altura_max": [0.85, None],
                "nw_equivalent": [0.7865, 0.50],
                "nw_accumulated_earm": [5.35, 0.50],
                "nw_specific_productivity": [0.009, 0.0102],
                "nw_tailwater_m": [672.0, 400.0],
                "nw_losses_m": [0.8, 0.0],
                "nw_vmin_hm3": [100.0, 0.0],
                "nw_vmax_hm3": [500.0, 0.0],
                "cb_point": [0.811, 0.401],
                "cb_equivalent": [0.7860, 0.50],
                "cb_accumulated": [5.349, 0.50],
                "cb_specific_productivity": [0.009, 0.0098],
                "cb_tailwater_m": [672.0, 405.0],
                "cb_losses_m": [0.8, 0.0],
                "cb_vmin_hm3": [100.0, 0.0],
                "cb_vmax_hm3": [500.0, 0.0],
                "side": [None, None],
            },
            schema=_PRODUCTIVITY_DETAIL_SCHEMA,
        )

    def test_build_productivity_detail_computes_novomodelo_bridge_side(self) -> None:
        """cb_point/equivalent/accumulated come from the converter, not Novomodelo."""
        import pandas as pd

        from novomodelo_bridge.comparators.analyze import build_productivity_detail
        from novomodelo_bridge.core.productivity import compute_productivity

        hydros = align_by_code(
            "hydro", [CodedEntity(6, "ALPHA")], [CodedEntity(6, "ALPHA")]
        )
        nw_detail = pl.DataFrame(
            {
                "plant_name": ["ALPHA"],
                "altura_min": [0.6926],
                "altura_65": [0.813],
                "altura_max": [0.8545],
                "equivalent": [0.7865],
                "accumulated_earm": [5.3517],
            }
        )
        # Monthly-regulated plant with a simple linear volume→cota polynomial:
        #   h(v) = 600 + 0.2 v ;  v_65 = vmin + 0.65 (vmax − vmin) = 360 ;
        #   h(360) = 672 ; net_drop = 672 − 200 = 472 ; additive losses 0.8 ;
        #   ρ_point = 0.009 × (472 − 0.8) = 4.2408
        cadastro = pd.DataFrame(
            {
                "produtibilidade_especifica": [0.009],
                "canal_fuga_medio": [200.0],
                "perdas": [0.8],
                "tipo_perda": [2],
                "tipo_regulacao": ["M"],
                "volume_minimo": [100.0],
                "volume_maximo": [500.0],
                "volume_referencia": [360.0],
                "a0_volume_cota": [600.0],
                "a1_volume_cota": [0.2],
                "a2_volume_cota": [0.0],
                "a3_volume_cota": [0.0],
                "a4_volume_cota": [0.0],
            },
            index=pd.Index([6], name="codigo_usina"),
        )
        novomodelo_detail = {
            6: {
                "name": "ALPHA",
                "specific_productivity": 0.009,
                "tailwater_m": 200.0,
                "losses_m": 0.8,
                "vmin_hm3": 100.0,
                "vmax_hm3": 500.0,
            }
        }
        cb_accumulated = {6: 12.34}
        df = build_productivity_detail(
            hydros, nw_detail, cadastro, novomodelo_detail, cb_accumulated
        )
        assert df.height == 1
        row = df.row(0, named=True)
        assert row["side"] is None
        # The source model pmo side carried through.
        assert row["nw_altura_65"] == pytest.approx(0.813)
        assert row["nw_equivalent"] == pytest.approx(0.7865)
        assert row["nw_accumulated_earm"] == pytest.approx(5.3517)
        # novomodelo-bridge side computed from the cadastro / cascade map.
        expected_point = compute_productivity(cadastro.loc[6])
        assert row["cb_point"] == pytest.approx(expected_point)
        assert row["cb_point"] == pytest.approx(4.2408)
        # Monthly plant → stored_energy_productivity integrates; just assert
        # it is populated and finite.
        assert row["cb_equivalent"] is not None
        assert row["cb_accumulated"] == pytest.approx(12.34)
        # Building blocks from system/hydros.json.
        assert row["cb_tailwater_m"] == pytest.approx(200.0)

    def test_a_plant_only_one_side_has_fills_that_sides_columns(self) -> None:
        import pandas as pd

        from novomodelo_bridge.comparators.analyze import build_productivity_detail

        hydros = align_by_code(
            "hydro",
            [CodedEntity(6, "ALPHA"), CodedEntity(66, "BETA")],
            [CodedEntity(6, "ALPHA"), CodedEntity(302, "GAMMA")],
        )
        cadastro = pd.DataFrame(
            {
                "tipo_regulacao": ["M", "M"],
                "volume_minimo": [100.0, 40.0],
                "volume_maximo": [500.0, 90.0],
            },
            index=pd.Index([6, 66], name="codigo_usina"),
        )
        converted = {
            6: {"vmin_hm3": 100.0},
            302: {"vmin_hm3": 7.0},
        }

        df = build_productivity_detail(
            hydros,
            pl.DataFrame({"plant_name": ["ALPHA"], "altura_min": [0.69]}),
            cadastro,
            converted,
            {6: 1.5, 66: 2.5},
        )

        rows = {row["newave_code"]: row for row in df.iter_rows(named=True)}
        assert [(c, r["plant_name"], r["side"]) for c, r in rows.items()] == [
            (6, "ALPHA", None),
            (66, "BETA", "reference"),
            (302, "GAMMA", "compared"),
        ]
        assert (rows[6]["nw_altura_min"], rows[6]["cb_accumulated"]) == (0.69, 1.5)
        assert rows[66]["nw_vmin_hm3"] == 40.0
        assert [rows[66][c] for c in rows[66] if c.startswith("cb_")] == [None] * 8
        assert rows[302]["cb_vmin_hm3"] == 7.0
        assert [rows[302][c] for c in rows[302] if c.startswith("nw_")] == [None] * 10

    def test_build_detail_run_of_river_uses_volume_referencia(self) -> None:
        """Daily-regulation ('D') plants compare against volume_referencia, not
        the dead-storage volume_minimo/maximo the converter freezes them off."""
        import pandas as pd

        from novomodelo_bridge.comparators.analyze import build_productivity_detail

        hydros = align_by_code(
            "hydro", [CodedEntity(4, "ROR")], [CodedEntity(4, "ROR")]
        )
        cadastro = pd.DataFrame(
            {
                "tipo_regulacao": ["D"],
                "volume_minimo": [304.0],
                "volume_maximo": [304.0],
                "volume_referencia": [265.9],
            },
            index=pd.Index([4], name="codigo_usina"),
        )
        novomodelo_detail = {4: {"name": "ROR", "vmin_hm3": 265.9, "vmax_hm3": 265.9}}
        df = build_productivity_detail(
            hydros,
            pl.DataFrame({"plant_name": ["ROR"]}),
            cadastro,
            novomodelo_detail,
            {},
        )
        row = df.row(0, named=True)
        # The source model side uses volume_referencia (265.9), matching Novomodelo — no
        # spurious delta vs the cadastro volume_minimo/maximo (304).
        assert row["nw_vmin_hm3"] == pytest.approx(265.9)
        assert row["nw_vmax_hm3"] == pytest.approx(265.9)
        assert row["cb_vmin_hm3"] == pytest.approx(265.9)

    def test_comparison_scatter_renders_series_and_stats(self) -> None:
        from novomodelo_bridge.comparators.charts import (
            productivity_comparison_scatter,
        )

        df = self._detail_df()
        for kind, nw_label, cb_label in (
            ("point", "produtibilidade_altura_65", "compute_productivity"),
            (
                "equivalent",
                "produtibilidade_equivalente_volmin_volmax",
                "stored_energy_productivity",
            ),
            (
                "accumulated",
                "produtibilidade_acumulada_calculo_earm",
                "accumulated_integrated_productivity",
            ),
        ):
            html = productivity_comparison_scatter(df, kind)
            assert "Plotly.newPlot" in html
            assert nw_label in html
            assert cb_label in html
            assert "rel. err" in html
            assert "y = x" in html

    def test_comparison_scatter_empty_and_bad_kind(self) -> None:
        from novomodelo_bridge.comparators.charts import (
            productivity_comparison_scatter,
        )

        assert "No productivity data" in productivity_comparison_scatter(
            pl.DataFrame(), "point"
        )
        with pytest.raises(ValueError, match="Unknown productivity kind"):
            productivity_comparison_scatter(self._detail_df(), "bogus")

    @staticmethod
    def _per_stage_results():
        """Per-stage productivity_mw_per_m3s ResultComparison rows, 2 plants."""
        from novomodelo_bridge.comparators.model import ResultComparison

        rows: list[ResultComparison] = []
        for name, code, cid, base in (("ALPHA", 1, 0, 0.78), ("BETA", 2, 1, 0.40)):
            for stage in range(3):
                nw = base + 0.01 * stage
                cb = base + 0.012 * stage
                rows.append(
                    ResultComparison(
                        entity_type="hydro",
                        entity_name=name,
                        newave_code=code,
                        novomodelo_id=cid,
                        stage=stage,
                        variable="productivity_mw_per_m3s",
                        newave_value=nw,
                        novomodelo_value=cb,
                        abs_diff=abs(nw - cb),
                        rel_diff=abs(nw - cb) / nw,
                    )
                )
        return rows

    def test_per_stage_chart_reuses_shared_per_plant_dropdown(self) -> None:
        from novomodelo_bridge.comparators.analyze import productivity_per_stage_frame
        from novomodelo_bridge.comparators.charts import productivity_per_stage_chart

        html = productivity_per_stage_chart(
            productivity_per_stage_frame(self._per_stage_results())
        )
        # Reuses the shared interactive per-plant <select> dropdown widget
        # (same as the hydro/thermal detail tabs) — every plant is selectable.
        assert "<select" in html
        assert "ALPHA (1)" in html and "BETA (2)" in html
        assert "prodstage-chart-productivity-mw-per-m3s" in html
        assert "Realized productivity" in html
        # Per-stage the source model + Novomodelo arrays embedded for the JS to plot.
        assert "productivity_mw_per_m3s_nw" in html
        assert "productivity_mw_per_m3s_cb" in html

    def test_per_stage_chart_no_rows(self) -> None:
        from novomodelo_bridge.comparators.analyze import productivity_per_stage_frame
        from novomodelo_bridge.comparators.charts import productivity_per_stage_chart

        empty = productivity_per_stage_frame([])
        assert "No per-stage productivity data" in productivity_per_stage_chart(empty)

    def test_blocks_table_grouped_header_and_highlight(self) -> None:
        from novomodelo_bridge.comparators.charts import productivity_blocks_table

        html = productivity_blocks_table(self._detail_df())
        assert "cost-breakdown-table" in html
        assert "prod-blocks-table" in html
        assert "Productivity Building Blocks" in html
        # Two-level grouped header: metric label spans 3 sub-columns.
        assert 'colspan="3"' in html
        assert "ρ_esp" in html
        assert "Tailwater" in html
        # Per-group sub-columns and group tint/separator cues.
        assert ">Δ%<" in html
        assert "cb-group-tint" in html
        assert "cb-group-sep" in html
        # BETA: ρ_esp 0.0102 vs 0.0098 (~−3.9%) → Δ% cell highlighted.
        assert "cb-diff-pos" in html
        assert "ALPHA" in html and "BETA" in html

    def test_blocks_table_empty(self) -> None:
        import polars as pl

        from novomodelo_bridge.comparators.charts import productivity_blocks_table

        assert "No productivity data" in productivity_blocks_table(pl.DataFrame())

    def test_blocks_table_lists_the_differing_plants_and_folds_the_rest(self) -> None:
        from novomodelo_bridge.comparators.charts import productivity_blocks_table

        html = productivity_blocks_table(self._detail_df())

        shown, full = html.split('<details class="fold">')
        assert (
            "1 of 2 plants match NEWAVE on every building block; the one that "
            "differs is listed below."
        ) in shown
        assert "Plants that differ" in shown
        assert "BETA" in shown and "ALPHA" not in shown
        assert "<summary>All 2 plants</summary>" in full
        assert "ALPHA" in full and "BETA" in full

    def test_blocks_table_all_matching_shows_only_the_fold(self) -> None:
        from novomodelo_bridge.comparators.charts import productivity_blocks_table

        alpha = self._detail_df().filter(pl.col("plant_name") == "ALPHA")
        df = pl.concat([alpha, alpha.with_columns(plant_name=pl.lit("GAMMA"))])

        html = productivity_blocks_table(df)

        assert html.startswith(
            '<p class="fold-summary">All 2 plants match NEWAVE on every building '
            'block.</p><details class="fold">'
        )

    def test_blocks_table_none_matching_is_shown_unfolded(self) -> None:
        from novomodelo_bridge.comparators.charts import productivity_blocks_table

        df = self._detail_df().with_columns(cb_vmax_hm3=pl.lit(1.0))

        html = productivity_blocks_table(df, reference_label="DECOMP")

        assert "None of the 2 plants matches DECOMP on every building block." in html
        assert "<details" not in html
        assert "ALPHA" in html and "BETA" in html


class TestProductivityBlocksOneSided:
    """A plant only one side has is listed with that side's values and stays
    out of the count of matching plants."""

    @staticmethod
    def _pairs() -> pl.DataFrame:
        alpha = TestProductivityDetail._detail_df().filter(
            pl.col("plant_name") == "ALPHA"
        )
        return pl.concat([alpha, alpha.with_columns(plant_name=pl.lit("GAMMA"))])

    @classmethod
    def _with_lone(
        cls, side: str, *, name: str = "DELTA", pairs: pl.DataFrame | None = None
    ) -> pl.DataFrame:
        absent = "nw_" if side == "compared" else "cb_"
        paired = cls._pairs() if pairs is None else pairs
        lone = (
            cls._pairs()
            .head(1)
            .with_columns(plant_name=pl.lit(name))
            .with_columns(
                pl.lit(None, pl.Float64).alias(column)
                for column in cls._pairs().columns
                if column.startswith(absent)
            )
        )
        return pl.concat(
            [
                paired.with_columns(side=pl.lit(None, pl.Utf8)),
                lone.with_columns(side=pl.lit(side)),
            ]
        )

    @staticmethod
    def _body_rows(html: str) -> list[str]:
        return re.findall(r"<tr>.*?</tr>", html.split("<tbody>")[-1])

    def test_the_absent_side_cell_names_that_side(self) -> None:
        from novomodelo_bridge.comparators.charts._shared import missing_side_cell

        assert missing_side_cell("NEWAVE") == (
            '<td class="cb-num" title="Not in NEWAVE" aria-label="Not in NEWAVE">—</td>'
        )

    @pytest.mark.parametrize(
        ("side", "absent"), [("compared", "NEWAVE"), ("reference", "Novomodelo")]
    )
    def test_a_lone_plant_is_listed_last_and_not_counted(
        self, side: str, absent: str
    ) -> None:
        from novomodelo_bridge.comparators.charts import productivity_blocks_table

        html = productivity_blocks_table(self._with_lone(side))

        assert (
            "All 2 plants match NEWAVE on every building block. 1 plant on one side "
            "only is listed in the full table."
        ) in html
        assert "<summary>All 3 plants</summary>" in html
        rows = self._body_rows(html)
        assert [row.count(f'title="Not in {absent}"') for row in rows] == [0, 0, 10]
        assert "DELTA" in rows[2]
        assert "A dash is a value the plant does not have" in html

    def test_lone_plants_are_listed_by_name_and_left_out_of_the_differing(
        self,
    ) -> None:
        from novomodelo_bridge.comparators.charts import productivity_blocks_table

        lone = self._with_lone(
            "compared", name="ZULU", pairs=TestProductivityDetail._detail_df()
        )
        df = pl.concat([lone, lone.tail(1).with_columns(plant_name=pl.lit("ALFA"))])

        html = productivity_blocks_table(df)

        shown, full = html.split('<details class="fold">')
        assert (
            "1 of 2 plants match NEWAVE on every building block; the one that "
            "differs is listed below. 2 plants on one side only are listed in the "
            "full table."
        ) in shown
        assert "ZULU" not in shown and "ALFA" not in shown
        assert "A dash is" not in shown
        names = [
            re.findall(r'<td class="cb-cat">([^<]*)</td>', row)
            for row in self._body_rows(full)
        ]
        assert names == [["ALPHA"], ["BETA"], ["ALFA"], ["ZULU"]]

    def test_no_matching_pair_still_lists_the_lone_plant(self) -> None:
        from novomodelo_bridge.comparators.charts import productivity_blocks_table

        pairs = self._pairs().with_columns(cb_vmax_hm3=pl.lit(1.0))

        html = productivity_blocks_table(self._with_lone("compared", pairs=pairs))

        assert (
            "None of the 2 plants matches NEWAVE on every building block. 1 plant "
            "on one side only is listed in the full table."
        ) in html
        assert len(self._body_rows(html)) == 3

    def test_no_paired_plant_shows_the_full_table_without_a_count(self) -> None:
        from novomodelo_bridge.comparators.charts import productivity_blocks_table

        html = productivity_blocks_table(self._with_lone("compared").tail(1))

        assert html.startswith("<table")
        assert "fold-summary" not in html
        assert "DELTA" in html

    def test_a_frame_with_no_lone_plant_has_no_dash_note(self) -> None:
        from novomodelo_bridge.comparators.charts import productivity_blocks_table

        plain = productivity_blocks_table(self._pairs())
        with_side = productivity_blocks_table(
            self._pairs().with_columns(side=pl.lit(None, pl.Utf8))
        )

        assert with_side == plain
        assert plain.startswith(
            '<p class="fold-summary">All 2 plants match NEWAVE on every building '
            'block.</p><details class="fold"><summary>All 2 plants</summary>'
        )
        assert "Not in" not in plain and "A dash is" not in plain

    def test_a_null_value_of_the_plant_s_own_side_is_a_plain_dash(self) -> None:
        from novomodelo_bridge.comparators.charts import productivity_blocks_table

        df = self._with_lone("compared").with_columns(
            cb_losses_m=pl.when(pl.col("plant_name") != "DELTA").then("cb_losses_m")
        )

        lone = self._body_rows(productivity_blocks_table(df))[2]

        assert lone.count('title="Not in NEWAVE"') == 10
        assert re.findall(r'<td class="[^"]*">—</td>', lone) != []

    def test_an_unknown_side_is_refused(self) -> None:
        from novomodelo_bridge.comparators.charts import productivity_blocks_table

        with pytest.raises(ValueError, match="unknown side 'both'"):
            productivity_blocks_table(self._with_lone("both"))


class TestEvaluateLhsNovomodelo:
    """Regression cover for evaluate_lhs_novomodelo's simulation-scan paths.

    The real-LazyFrame path was untested and regressed once: `lf or
    pl.LazyFrame()` evaluated bool(lf), which polars rejects.
    """

    @staticmethod
    def _storage_constraint():
        from novomodelo_bridge.novomodelo.constraint_expr import (
            resolve_generic_constraints,
        )

        echo = generic_constraint_echo(
            [
                (0, "HV_1", stage, None, "hydro_storage(id=0)", 1.0, 50.0, None)
                for stage in (0, 1)
            ]
        )
        return resolve_generic_constraints(
            [{"id": 0, "name": "HV_1", "slack": {"enabled": False}}], echo, {}
        )

    def test_evaluates_lhs_from_a_real_simulation_lazyframe(self) -> None:
        """A present simulation (LazyFrame, not None) must evaluate, not raise."""
        from novomodelo_bridge.comparators.constraints import evaluate_lhs_novomodelo

        hydros = pl.DataFrame(
            {
                "scenario_id": [0, 0],
                "stage_id": [0, 1],
                "block_id": [0, 0],
                "hydro_id": [0, 0],
                "storage_final_hm3": [100.0, 200.0],
                "generation_mw": [10.0, 20.0],
            }
        ).lazy()

        def fake_scan(_output_dir, entity):
            return hydros if entity == "hydros" else None

        hours = pl.DataFrame(
            {"stage_id": [0, 1], "block_id": [0, 0], "hours": [730.0, 730.0]},
            schema={"stage_id": pl.Int32, "block_id": pl.Int32, "hours": pl.Float64},
        )
        with (
            patch(
                "novomodelo_bridge.comparators.constraints.scan_simulation_entity",
                side_effect=fake_scan,
            ),
            patch(
                "novomodelo_bridge.novomodelo.readers.read_novomodelo_block_hours",
                return_value=hours,
            ),
        ):
            result = evaluate_lhs_novomodelo(self._storage_constraint(), Path("/out"))

        rows = {
            (r["constraint_id"], r["stage_id"]): r["lhs_value"]
            for r in result.iter_rows(named=True)
        }
        assert rows[(0, 0)] == pytest.approx(100.0)
        assert rows[(0, 1)] == pytest.approx(200.0)

    def test_takes_the_expectation_under_the_scenario_probabilities(self) -> None:
        """An enumerated run's stage LHS is novomodelo's expectation, so it
        compares with the source model's probability-weighted value."""
        from novomodelo_bridge.comparators.constraints import evaluate_lhs_novomodelo
        from novomodelo_bridge.novomodelo.scenario_weights import ScenarioWeights

        hydros = pl.DataFrame(
            {
                "scenario_id": [0, 1],
                "stage_id": [0, 0],
                "block_id": [0, 0],
                "hydro_id": [0, 0],
                "storage_final_hm3": [100.0, 300.0],
            }
        ).lazy()
        hours = pl.DataFrame(
            {"stage_id": [0], "block_id": [0], "hours": [730.0]},
            schema={"stage_id": pl.Int32, "block_id": pl.Int32, "hours": pl.Float64},
        )
        with (
            patch(
                "novomodelo_bridge.comparators.constraints.scan_simulation_entity",
                side_effect=lambda _out, entity: hydros if entity == "hydros" else None,
            ),
            patch(
                "novomodelo_bridge.novomodelo.readers.read_novomodelo_block_hours",
                return_value=hours,
            ),
            patch(
                "novomodelo_bridge.novomodelo.readers.read_novomodelo_scenario_weights",
                return_value=ScenarioWeights.from_probabilities([0, 1], [0.25, 0.75]),
            ),
        ):
            result = evaluate_lhs_novomodelo(self._storage_constraint(), Path("/out"))

        assert result.filter(pl.col("stage_id") == 0)["lhs_value"].item() == (
            pytest.approx(0.25 * 100.0 + 0.75 * 300.0)
        )

    def test_missing_simulation_returns_empty(self) -> None:
        """Both entities absent (None) → empty frame, no error."""
        from novomodelo_bridge.comparators.constraints import evaluate_lhs_novomodelo

        with patch(
            "novomodelo_bridge.comparators.constraints.scan_simulation_entity",
            return_value=None,
        ):
            result = evaluate_lhs_novomodelo(self._storage_constraint(), Path("/out"))
        assert result.is_empty()

    def test_no_constraints_returns_empty_without_scanning(self) -> None:
        from novomodelo_bridge.comparators.constraints import evaluate_lhs_novomodelo
        from novomodelo_bridge.novomodelo.constraint_expr import (
            resolve_generic_constraints,
        )

        with patch(
            "novomodelo_bridge.comparators.constraints.scan_simulation_entity"
        ) as scan:
            result = evaluate_lhs_novomodelo(
                resolve_generic_constraints([], None, {}), Path("/out")
            )
        assert result.is_empty()
        scan.assert_not_called()

    def test_block_lhs_is_hours_weighted_then_averaged_over_scenarios(self) -> None:
        from novomodelo_bridge.comparators.constraints import evaluate_lhs_novomodelo
        from novomodelo_bridge.novomodelo.constraint_expr import (
            resolve_generic_constraints,
        )

        echo = generic_constraint_echo(
            [
                (
                    0,
                    "RE_1",
                    0,
                    block,
                    f"hydro_generation(id=0, bus=all, block={block})",
                    1.0,
                    None,
                    100.0,
                )
                for block in (0, 1)
            ]
        )
        resolved = resolve_generic_constraints(
            [{"id": 0, "name": "RE_1", "slack": {"enabled": False}}], echo, {}
        )
        hydros = pl.LazyFrame(
            {
                "scenario_id": [0, 0, 1, 1],
                "stage_id": [0, 0, 0, 0],
                "block_id": [0, 1, 0, 1],
                "hydro_id": [0, 0, 0, 0],
                "generation_mw": [40.0, 80.0, 60.0, 100.0],
            }
        )
        hours = pl.DataFrame(
            {"stage_id": [0, 0], "block_id": [0, 1], "hours": [100.0, 300.0]},
            schema={"stage_id": pl.Int32, "block_id": pl.Int32, "hours": pl.Float64},
        )

        with (
            patch(
                "novomodelo_bridge.comparators.constraints.scan_simulation_entity",
                side_effect=lambda _d, e: hydros if e == "hydros" else None,
            ),
            patch(
                "novomodelo_bridge.novomodelo.readers.read_novomodelo_block_hours",
                return_value=hours,
            ),
        ):
            result = evaluate_lhs_novomodelo(resolved, Path("/out"))

        # Scenario 0: (40·100 + 80·300)/400 = 70; scenario 1: 90.
        assert result["lhs_value"].to_list() == [pytest.approx(80.0)]

    def test_case_without_block_hours_is_not_compared(self) -> None:
        from novomodelo_bridge.comparators.constraints import evaluate_lhs_novomodelo

        with (
            patch(
                "novomodelo_bridge.comparators.constraints.scan_simulation_entity",
                return_value=None,
            ),
            dx.collect() as collected,
        ):
            result = evaluate_lhs_novomodelo(self._storage_constraint(), Path("/out"))

        assert result.is_empty()
        [diag] = collected
        assert diag.code == "report-file-unreadable"
        assert diag.title == "stages.json could not be read"
        assert "Reason: no stage with block hours" in diag.notes


# -------------------------------------------------------------------
# comparator readers derive shape from the interval
# -------------------------------------------------------------------


class TestShapeFromBounds:
    """Unit tests for the interval -> shape inverse-mapping helper."""

    def test_lower_only_is_ge(self) -> None:
        from novomodelo_bridge.core.generic_constraint_format import shape_from_bounds

        assert shape_from_bounds(10.0, None) == ">="

    def test_upper_only_is_le(self) -> None:
        from novomodelo_bridge.core.generic_constraint_format import shape_from_bounds

        assert shape_from_bounds(None, 10.0) == "<="

    def test_both_equal_is_eq(self) -> None:
        from novomodelo_bridge.core.generic_constraint_format import shape_from_bounds

        assert shape_from_bounds(7.0, 7.0) == "=="

    def test_both_unequal_is_range(self) -> None:
        from novomodelo_bridge.core.generic_constraint_format import shape_from_bounds

        assert shape_from_bounds(1.0, 10.0) == "range"

    def test_both_none_raises_value_error(self) -> None:
        from novomodelo_bridge.core.generic_constraint_format import shape_from_bounds

        with pytest.raises(ValueError, match="at least one endpoint"):
            shape_from_bounds(None, None)


class TestGenericConstraintLoaders:
    """The constraints loader consumes sense-free JSON."""

    def test_constraints_loader_parses_sense_free_json(self, tmp_path: Path) -> None:
        from novomodelo_bridge.novomodelo.readers import (
            read_novomodelo_generic_constraints,
        )

        constraints_dir = tmp_path / "constraints"
        constraints_dir.mkdir()
        (constraints_dir / "generic_constraints.json").write_text(
            json.dumps(
                {
                    "constraints": [
                        {
                            "id": 0,
                            "name": "RE_1",
                            "expression": "hydro_generation(0)",
                            "description": "Electric restriction",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        constraints = read_novomodelo_generic_constraints(tmp_path)
        assert len(constraints) == 1
        assert "sense" not in constraints[0]
        assert constraints[0]["name"] == "RE_1"


class TestPerStageBoundsResolution:
    """per_stage_bounds resolves each constraint direction's limit from its
    interval endpoints."""

    @staticmethod
    def _interval_bounds() -> pl.DataFrame:
        return pl.DataFrame(
            {
                "constraint_id": [0, 0, 1, 1, 2, 2],
                "stage_id": [0, 1, 0, 1, 0, 1],
                "block_id": [0, 0, 0, 0, 0, 0],
                # cid 0: >= (VminOP-style)  -> lower-only
                # cid 1: <= (AGRINT-style)  -> upper-only
                # cid 2: == (equality)      -> both endpoints equal
                "bound_lower": [500.0, 520.0, None, None, 300.0, 300.0],
                "bound_upper": [None, None, 200.0, 210.0, 300.0, 300.0],
            }
        )

    def test_resolves_ge_from_lower_endpoint(self) -> None:
        from novomodelo_bridge.comparators.constraints import per_stage_bounds

        resolved = per_stage_bounds(self._interval_bounds())
        assert resolved[0][0].value == 500.0
        assert resolved[0][0].shape == ">="
        assert resolved[0][1].value == 520.0

    def test_resolves_le_from_upper_endpoint(self) -> None:
        from novomodelo_bridge.comparators.constraints import per_stage_bounds

        resolved = per_stage_bounds(self._interval_bounds())
        assert resolved[1][0].value == 200.0
        assert resolved[1][0].shape == "<="
        assert resolved[1][1].value == 210.0

    def test_resolves_eq_from_either_endpoint(self) -> None:
        from novomodelo_bridge.comparators.constraints import per_stage_bounds

        resolved = per_stage_bounds(self._interval_bounds())
        assert resolved[2][0].value == 300.0
        assert resolved[2][0].shape == "=="


class TestSenseIntervalRoundTrip:
    """(sense, value) pairs written as interval bounds by ``sense_to_interval``
    resolve to the same per-stage limit, shape and pass/fail verdict."""

    def test_interval_bounds_reproduce_sense_limits_and_verdicts(
        self, tmp_path: Path
    ) -> None:
        import pyarrow.parquet as pq

        from novomodelo_bridge.comparators.constraints import per_stage_bounds
        from novomodelo_bridge.core.generic_constraint_format import sense_to_interval

        # Constraint 0 is a VminOP-style `>=` security-curve floor; constraint 1
        # is an AGRINT-style `<=` ceiling.
        sense_bounds = {
            (0, 0): (">=", 500.0),
            (0, 1): (">=", 520.0),
            (1, 0): ("<=", 200.0),
            (1, 1): ("<=", 200.0),
        }
        lhs = {(0, 0): 510.0, (0, 1): 515.0, (1, 0): 190.0, (1, 1): 205.0}

        constraints_dir = tmp_path / "constraints"
        constraints_dir.mkdir()
        cids: list[int] = []
        stages: list[int] = []
        blocks: list[int] = []
        lowers: list[float | None] = []
        uppers: list[float | None] = []
        for (cid, stage), (sense, value) in sense_bounds.items():
            lo, up = sense_to_interval(sense, value)
            cids.append(cid)
            stages.append(stage)
            blocks.append(0)
            lowers.append(lo)
            uppers.append(up)
        pq.write_table(
            pa.table(
                {
                    "constraint_id": pa.array(cids, type=pa.int32()),
                    "stage_id": pa.array(stages, type=pa.int32()),
                    "block_id": pa.array(blocks, type=pa.int32()),
                    "bound_lower": pa.array(lowers, type=pa.float64()),
                    "bound_upper": pa.array(uppers, type=pa.float64()),
                }
            ),
            constraints_dir / "generic_constraint_bounds.parquet",
        )

        gc_bounds = pl.read_parquet(
            constraints_dir / "generic_constraint_bounds.parquet"
        )
        resolved = per_stage_bounds(gc_bounds)

        for (cid, stage), (sense, value) in sense_bounds.items():
            rb = resolved[cid][stage]
            assert rb.value == value
            assert rb.shape == sense
            lhs_value = lhs[(cid, stage)]
            sense_pass = lhs_value >= value if sense == ">=" else lhs_value <= value
            interval_pass = (
                lhs_value >= rb.value if rb.shape == ">=" else lhs_value <= rb.value
            )
            assert interval_pass == sense_pass


class TestConstraintsChartShapeLabelFromBounds:
    """The chart title derives the shape label from the resolved bounds via
    `shape_from_bounds`; the constraint dict carries no sense."""

    def test_chart_title_uses_shape_derived_from_bounds(self) -> None:
        from novomodelo_bridge.comparators.charts import constraints_comparison_chart
        from novomodelo_bridge.comparators.constraints import ResolvedBound

        constraints = [{"id": 0, "name": "VminOP_X"}]  # sense-free
        lhs_newave = pl.DataFrame(
            {"constraint_id": [0], "stage_id": [0], "lhs_value": [510.0]}
        )
        lhs_novomodelo = pl.DataFrame(
            {"constraint_id": [0], "stage_id": [0], "lhs_value": [508.0]}
        )
        bound_by_constraint = {0: {0: ResolvedBound(500.0, ">=")}}

        html = constraints_comparison_chart(
            constraints, lhs_newave, lhs_novomodelo, bound_by_constraint
        )
        # json_for_script escapes `>` as `>` before embedding in <script>.
        assert "VminOP_X (\\u003e=)" in html

    def test_chart_title_defaults_when_no_bound_data(self) -> None:
        from novomodelo_bridge.comparators.charts import constraints_comparison_chart

        constraints = [{"id": 0, "name": "RE_1"}]
        lhs_newave = pl.DataFrame(
            {"constraint_id": [0], "stage_id": [0], "lhs_value": [10.0]}
        )
        lhs_novomodelo = pl.DataFrame(
            schema={
                "constraint_id": pl.Int32,
                "stage_id": pl.Int32,
                "lhs_value": pl.Float64,
            }
        )

        # No bound entries for cid 0 -> the "<=" default is used.
        html = constraints_comparison_chart(constraints, lhs_newave, lhs_novomodelo, {})
        assert "RE_1 (\\u003c=)" in html
