"""Tests for the reference-label indirection.

``build_comparison_report`` and ``print_results_summary_from_dataset`` hard-coded
the reference series' display label as the literal string ``"NEWAVE"`` across
~70 sites in ``charts.py`` / ``report_builder.py`` / ``report.py``. The indirection
threads an additive ``reference_label: str = "NEWAVE"`` keyword through every one
of those sites (explicit parameter passing, no module-level render state, no
post-render string rewrite) so a future DECOMP report can pass
``reference_label="DECOMP"`` instead of mislabeling the DECOMP series as
"NEWAVE".

This module:

* GOLDEN-guards that the default (no ``reference_label`` argument) renders
  byte-identical HTML / terminal output to the baseline behaviour, by reusing
  the exact fixture/golden pair ``tests/dashboard/test_chart_helpers.py`` already uses for
  ``build_comparison_report``'s dataset-seam golden test
  (``tests/golden/build_comparison_report_full.html``) — the ground truth
  captured before the reference_label change.
* Proves every one of the ~70 sites was threaded (no site missed) by asserting
  that ``reference_label="DECOMP"`` leaves zero "NEWAVE" substrings in the
  rendered HTML / printed terminal text, while the Novomodelo-side labels are
  unchanged.

No real NEWAVE/DECOMP case data is read (Tier 1 — CI, no ``example/``); the
dataset is built from the same hermetic in-memory fixtures
``test_chart_helpers.py`` uses for its own golden test.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import polars as pl
import pytest
from rich.console import Console
from typer.testing import CliRunner, Result

from novomodelo_bridge.comparators import report_builder
from novomodelo_bridge.comparators.analyze import build_results_dataset
from novomodelo_bridge.comparators.charts._shared import one_sided_plant_table
from novomodelo_bridge.comparators.charts.costs import PairedCost
from novomodelo_bridge.comparators.dataset import ComparisonDataset
from novomodelo_bridge.comparators.html_report import (
    COMPARISON_TABS,
    build_comparison_html,
)
from novomodelo_bridge.comparators.model import (
    PercentileData,
    ResultComparison,
    SideValue,
)
from novomodelo_bridge.comparators.report_builder import build_comparison_report
from novomodelo_bridge.comparators.verdict import CompareVerdict, build_compare_verdict
from novomodelo_bridge.ui.compare_summary import print_results_summary_from_dataset
from tests import golden_utils
from tests.comparators.conftest import _extract_tab_content
from tests.conftest import empty_alignment, finished_run, plotly_payloads
from tests.dashboard.test_chart_helpers import (
    _report_fixture_pct,
    _report_fixture_results,
)
from tests.golden_utils import assert_html_golden

if TYPE_CHECKING:
    from novomodelo_bridge.comparators.code_alignment import Side

_NW_DIR = Path("/fake/nw")
_NOVOMODELO_DIR = Path("/fake/novomodelo")


def _capture(func: Callable[..., None], *args: object, **kwargs: object) -> str:
    """Run a stdout-writing printer and return the captured text."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        func(*args, **kwargs)
    return buffer.getvalue()


def _build_dataset() -> ComparisonDataset:
    """Build the same hermetic dataset used by test_chart_helpers's own golden test."""
    return build_results_dataset(_report_fixture_results(), _report_fixture_pct(), 0.05)


# ---------------------------------------------------------------------------
# GOLDEN: build_comparison_report(dataset) at the default label is
# byte-identical to the baseline output.
# ---------------------------------------------------------------------------


def test_build_comparison_report_default_label_matches_golden() -> None:
    """No ``reference_label`` argument renders byte-identical to the baseline HTML.

    Reuses the exact golden file
    ``tests/golden/build_comparison_report_full.html`` that
    ``tests.dashboard.test_chart_helpers.test_build_comparison_report_dataset_golden``
    already guards — captured from the baseline ``charts.py`` /
    ``report_builder.py`` — to prove the additive ``reference_label`` parameter
    changes nothing at its ``"NEWAVE"`` default.
    """
    html = build_comparison_report(_build_dataset())

    assert_html_golden(html, "build_comparison_report_full.html")


def test_build_comparison_report_explicit_newave_label_matches_golden() -> None:
    """Explicitly passing ``reference_label="NEWAVE"`` matches the default."""
    html = build_comparison_report(_build_dataset(), reference_label="NEWAVE")

    assert_html_golden(html, "build_comparison_report_full.html")


# ---------------------------------------------------------------------------
# DECOMP label: every reference-series trace name / chart title / report
# title / prose string reads "DECOMP" and zero "NEWAVE" substrings remain,
# proving no site was missed. The Novomodelo-side labels are unchanged.
# ---------------------------------------------------------------------------


def test_build_comparison_report_decomp_label_has_no_newave_substring() -> None:
    """``reference_label="DECOMP"`` relabels every site; none was left behind.

    A single missed site among the ~70 (a trace name, chart title, hover
    template, or prose string still hard-coding "NEWAVE") would surface here as
    a leftover "NEWAVE" substring in the rendered report.
    """
    html = build_comparison_report(_build_dataset(), reference_label="DECOMP")

    assert "NEWAVE" not in html
    assert "DECOMP" in html


def test_build_comparison_report_decomp_label_novomodelo_side_unchanged() -> None:
    """The Novomodelo-side series labels are untouched by the reference_label swap."""
    html_default = build_comparison_report(_build_dataset())
    html_decomp = build_comparison_report(_build_dataset(), reference_label="DECOMP")

    assert "Novomodelo" in html_default
    assert "Novomodelo" in html_decomp
    # "Novomodelo Mean" is the most common reference-series-adjacent trace name;
    # confirm it is present verbatim (untouched) in both renders.
    assert "Novomodelo Mean" in html_default
    assert "Novomodelo Mean" in html_decomp


def test_build_comparison_report_decomp_label_report_title() -> None:
    """The document title and report header read the DECOMP label."""
    html = build_comparison_report(_build_dataset(), reference_label="DECOMP")

    assert "Novomodelo vs DECOMP Results Comparison" in html
    assert "Novomodelo vs NEWAVE Results Comparison" not in html


def test_build_comparison_report_default_label_report_title() -> None:
    """The document title and report header keep the NEWAVE label by default."""
    html = build_comparison_report(_build_dataset())

    assert "Novomodelo vs NEWAVE Results Comparison" in html


def test_build_comparison_tabs_keys_follow_the_tab_order() -> None:
    tabs = report_builder.build_comparison_tabs(_build_dataset())

    assert list(tabs) == [tab_id for tab_id, _ in COMPARISON_TABS]


def test_build_comparison_tabs_content_matches_the_report_tabs() -> None:
    dataset = _build_dataset()
    report = build_comparison_report(dataset)
    assembled = build_comparison_html(
        title="Novomodelo vs NEWAVE Results Comparison",
        tab_contents=report_builder.build_comparison_tabs(dataset),
    )

    for tab_id, _ in COMPARISON_TABS:
        expected = golden_utils._strip_chart_id(_extract_tab_content(report, tab_id))
        actual = golden_utils._strip_chart_id(_extract_tab_content(assembled, tab_id))
        assert expected, tab_id
        assert actual == expected, tab_id


def test_overview_shows_the_bounds_net_of_penalties_after_convergence() -> None:
    dataset = _build_dataset()
    conv = pl.DataFrame(
        {
            "iteration": [1, 2],
            "lower_bound": [40e9, 50e9],
            "upper_bound": [60e9, 55e9],
        }
    )
    dataset.render.nw_convergence = conv
    dataset.render.novomodelo_convergence = conv
    dataset.render.nw_costs = {"FOLGA RESTRICOES": 5e9}
    dataset.render.novomodelo_costs = {"generic_violation_cost": 1e9}

    overview = _extract_tab_content(build_comparison_report(dataset), "tab-overview")

    caption = "Lower bound net of constraint-violation penalties"
    assert caption in overview
    assert overview.index(caption) > overview.index("Convergence")


def test_overview_omits_the_net_bounds_without_convergence() -> None:
    overview = _extract_tab_content(
        build_comparison_report(_build_dataset()), "tab-overview"
    )

    assert "net of constraint-violation penalties" not in overview


# ---------------------------------------------------------------------------
# print_results_summary_from_dataset: default unchanged; "DECOMP" relabels.
# ---------------------------------------------------------------------------


def test_print_results_summary_default_label_unchanged() -> None:
    """No ``reference_label`` argument prints the default "NEWAVE" header/labels."""
    dataset = _build_dataset()

    text = _capture(
        print_results_summary_from_dataset,
        dataset,
        _NW_DIR,
        _NOVOMODELO_DIR,
        verdict=build_compare_verdict(dataset),
    )

    assert "Novomodelo vs NEWAVE Results Comparison" in text
    assert f"NEWAVE case:  {_NW_DIR}" in text
    assert f"Novomodelo output: {_NOVOMODELO_DIR}" in text


def test_print_results_summary_explicit_newave_label_matches_default() -> None:
    """Explicitly passing ``reference_label="NEWAVE"`` matches the default text."""
    dataset = _build_dataset()

    verdict = build_compare_verdict(dataset)
    text_default = _capture(
        print_results_summary_from_dataset,
        dataset,
        _NW_DIR,
        _NOVOMODELO_DIR,
        verdict=verdict,
    )
    text_explicit = _capture(
        print_results_summary_from_dataset,
        dataset,
        _NW_DIR,
        _NOVOMODELO_DIR,
        verdict=verdict,
        reference_label="NEWAVE",
    )

    assert text_default == text_explicit


def test_print_results_summary_decomp_label_relabels_header() -> None:
    """``reference_label="DECOMP"`` relabels the header/labels; no "NEWAVE" remains."""
    dataset = _build_dataset()

    text = _capture(
        print_results_summary_from_dataset,
        dataset,
        _NW_DIR,
        _NOVOMODELO_DIR,
        verdict=build_compare_verdict(dataset),
        reference_label="DECOMP",
    )

    assert "Novomodelo vs DECOMP Results Comparison" in text
    assert f"DECOMP case:  {_NW_DIR}" in text
    assert f"Novomodelo output: {_NOVOMODELO_DIR}" in text
    assert "NEWAVE" not in text


def test_print_results_summary_decomp_label_keeps_newave_dir_param_name() -> None:
    """``newave_dir`` stays the parameter name; only its printed LABEL changes.

    Calling with the ``newave_dir=`` keyword must still work (the
    parameter was NOT renamed to ``reference_dir`` or similar) — only the
    printed prefix in front of the path derives from ``reference_label``.
    """
    dataset = _build_dataset()

    text = _capture(
        print_results_summary_from_dataset,
        dataset,
        newave_dir=_NW_DIR,
        novomodelo_output_dir=_NOVOMODELO_DIR,
        verdict=build_compare_verdict(dataset),
        reference_label="DECOMP",
    )

    assert f"DECOMP case:  {_NW_DIR}" in text


# ---------------------------------------------------------------------------
# console threading: --no-color / --quiet through the CLI
# ---------------------------------------------------------------------------


def _patch_compare_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the shared NEWAVE case/alignment loaders for the CLI."""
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


def _one_row_results_dataset() -> ComparisonDataset:
    """A one-row results dataset built through the shared assembly kernel."""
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


def _invoke_compare_newave(
    argv_tail: list[str], monkeypatch: pytest.MonkeyPatch, novomodelo_dir: Path
) -> Result:
    """Invoke ``compare newave`` through the real Typer app via ``CliRunner``."""
    from novomodelo_bridge.cli import app

    _patch_compare_context(monkeypatch)
    monkeypatch.setattr(
        "novomodelo_bridge.comparators.newave.results.compare_results",
        lambda **_k: _one_row_results_dataset(),
    )
    argv = [
        "compare",
        "newave",
        str(finished_run(novomodelo_dir.parent / "nw", "newave")),
        str(novomodelo_dir),
        *argv_tail,
    ]
    return CliRunner().invoke(app, argv)


def test_compare_newave_no_color_summary_has_no_ansi_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dumb_terminal: None
) -> None:
    """``--no-color`` threads through the results-summary renderer.

    Under ``CliRunner`` the captured stream is never a TTY, so Rich withholds
    ANSI regardless of ``--no-color`` — an ANSI-absence assertion alone is
    tautological and can never fail. Spy on the ``console`` actually handed to
    :func:`print_results_summary_from_dataset` instead, and assert it was
    built with ``no_color=True`` only when the flag is passed (``False``
    without it), so the test genuinely fails if the flag stops threading.
    """
    monkeypatch.delenv("NO_COLOR", raising=False)
    novomodelo_dir_flagged = tmp_path / "novomodelo_no_color"
    novomodelo_dir_flagged.mkdir()
    novomodelo_dir_plain = tmp_path / "novomodelo_plain"
    novomodelo_dir_plain.mkdir()

    captured: list[Console] = []
    original: Callable[..., None] = print_results_summary_from_dataset

    def _spy(
        dataset: ComparisonDataset,
        newave_dir: Path,
        novomodelo_output_dir: Path,
        *,
        verdict: CompareVerdict,
        training: Sequence[PairedCost] = (),
        reference_label: str = "NEWAVE",
        console: Console | None = None,
        verbose: bool = False,
    ) -> None:
        assert isinstance(console, Console)
        captured.append(console)
        original(
            dataset,
            newave_dir,
            novomodelo_output_dir,
            verdict=verdict,
            training=training,
            reference_label=reference_label,
            console=console,
            verbose=verbose,
        )

    monkeypatch.setattr(
        "novomodelo_bridge.ui.compare_summary.print_results_summary_from_dataset", _spy
    )

    no_color_result = _invoke_compare_newave(
        ["--no-color"], monkeypatch, novomodelo_dir_flagged
    )
    plain_result = _invoke_compare_newave([], monkeypatch, novomodelo_dir_plain)

    assert no_color_result.exit_code == 0
    assert plain_result.exit_code == 0
    assert "Novomodelo vs NEWAVE Results Comparison" in no_color_result.stdout
    assert "\x1b[" not in no_color_result.stdout
    assert [c.no_color for c in captured] == [True, False]


def test_compare_newave_quiet_suppresses_summary_but_writes_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--quiet`` suppresses the summary render; artifacts are still written."""
    novomodelo_dir = tmp_path / "novomodelo"
    novomodelo_dir.mkdir()

    result = _invoke_compare_newave(["--quiet"], monkeypatch, novomodelo_dir)

    assert result.exit_code == 0
    assert "Novomodelo vs NEWAVE Results Comparison" not in result.stdout
    assert "generation_mw" not in result.stdout
    artifacts_dir = novomodelo_dir / "comparison_artifacts"
    assert artifacts_dir.exists()
    assert any(artifacts_dir.iterdir())


class TestReportBuilderProductivityGateDecoupling:
    """report_builder decouples its single ``if prod_df.is_empty():
    ... else: ...`` Productivity-tab gate into two independent gates (one per
    frame) so DECOMP's realized-only shape can render. This guards the
    NEWAVE-shaped case -- both frames populated, which is what NEWAVE always
    has -- still renders every section in the exact original order/content,
    i.e. ``compare newave`` is unaffected by the decoupling."""

    @staticmethod
    def _both_frames_dataset() -> ComparisonDataset:
        from novomodelo_bridge.comparators.analyze import (
            _PRODUCTIVITY_DETAIL_SCHEMA,
            build_results_dataset,
        )
        from novomodelo_bridge.comparators.model import PercentileData

        results = [
            ResultComparison(
                entity_type="hydro",
                entity_name="ALPHA",
                newave_code=1,
                novomodelo_id=0,
                stage=0,
                variable="productivity_mw_per_m3s",
                newave_value=0.78,
                novomodelo_value=0.80,
                abs_diff=0.02,
                rel_diff=0.026,
            )
        ]
        prod_detail = pl.DataFrame(
            {
                "plant_name": ["ALPHA"],
                "newave_code": [1],
                "novomodelo_id": [0],
                "nw_altura_min": [0.69],
                "nw_altura_65": [0.81],
                "nw_altura_max": [0.85],
                "nw_equivalent": [0.7865],
                "nw_accumulated_earm": [5.35],
                "nw_specific_productivity": [0.009],
                "nw_tailwater_m": [672.0],
                "nw_losses_m": [0.8],
                "nw_vmin_hm3": [100.0],
                "nw_vmax_hm3": [500.0],
                "cb_point": [0.811],
                "cb_equivalent": [0.7860],
                "cb_accumulated": [5.349],
                "cb_specific_productivity": [0.009],
                "cb_tailwater_m": [672.0],
                "cb_losses_m": [0.8],
                "cb_vmin_hm3": [100.0],
                "cb_vmax_hm3": [500.0],
                "side": [None],
            },
            schema=_PRODUCTIVITY_DETAIL_SCHEMA,
        )
        pct = PercentileData(productivity_detail=prod_detail)
        return build_results_dataset(results, pct, 0.05)

    def test_both_populated_renders_all_three_sections_in_the_original_order(
        self,
    ) -> None:
        dataset = self._both_frames_dataset()

        html = build_comparison_report(dataset)
        productivity_tab = _extract_tab_content(html, "tab-productivity")

        static_idx = productivity_tab.index(
            "Static productivity — pmo vs novomodelo-bridge conversion"
        )
        realized_idx = productivity_tab.index("Realized productivity across stages")
        blocks_idx = productivity_tab.index("Productivity Building Blocks")
        assert static_idx < realized_idx < blocks_idx
        assert "No productivity data available." not in productivity_tab

    def test_only_detail_populated_renders_static_only_no_realized_section(
        self,
    ) -> None:
        """The mirror case: ``prod_df`` non-empty, ``per_stage_df`` empty --
        the realized section must NOT render. Proves the two gates are
        independent, not still coupled to one another."""
        from novomodelo_bridge.comparators.analyze import build_results_dataset
        from novomodelo_bridge.comparators.model import PercentileData

        detail_only = self._both_frames_dataset()
        pct = PercentileData(productivity_detail=detail_only.render.productivity_detail)
        dataset = build_results_dataset([], pct, 0.05)

        html = build_comparison_report(dataset)
        productivity_tab = _extract_tab_content(html, "tab-productivity")

        assert "Productivity Building Blocks" in productivity_tab
        assert "Realized productivity across stages" not in productivity_tab


class TestReportBuilderReeSectionByteIdentityGuard:
    """The REE section is additive and must leave
    ``compare newave`` untouched -- it renders only when ``entity_type ==
    "ree"`` rows exist, which a NEWAVE-shaped dataset never carries."""

    def test_newave_shaped_dataset_has_no_ree_section(self) -> None:
        from novomodelo_bridge.comparators.analyze import build_results_dataset
        from novomodelo_bridge.comparators.model import PercentileData

        results = [
            ResultComparison(
                entity_type="hydro",
                entity_name="CAMARGOS",
                newave_code=1,
                novomodelo_id=0,
                stage=0,
                variable="generation_mw",
                newave_value=100.0,
                novomodelo_value=98.0,
                abs_diff=2.0,
                rel_diff=0.02,
            ),
            ResultComparison(
                entity_type="bus",
                entity_name="SE",
                newave_code=1,
                novomodelo_id=0,
                stage=0,
                variable="deficit_mw",
                newave_value=0.0,
                novomodelo_value=0.0,
                abs_diff=0.0,
                rel_diff=None,
            ),
        ]
        dataset = build_results_dataset(results, PercentileData(), 0.05)
        assert dataset.tidy.filter(pl.col("entity_type") == "ree").is_empty()

        html = build_comparison_report(dataset)

        assert "REE Energy" not in html


class TestPlantExplorerPanels:
    """The Plant Explorer's series are plotted in compare's plant detail tabs,
    each only when the run has a value of its column."""

    @staticmethod
    def _rows(
        entity_type: str, plants: Sequence[tuple[str, int, int]]
    ) -> list[ResultComparison]:
        return [
            ResultComparison(
                entity_type=entity_type,
                entity_name=name,
                newave_code=code,
                novomodelo_id=novomodelo_id,
                stage=stage,
                variable="generation_mw",
                newave_value=100.0,
                novomodelo_value=99.0,
                abs_diff=1.0,
                rel_diff=0.01,
            )
            for name, code, novomodelo_id in plants
            for stage in (0, 1)
        ]

    @staticmethod
    def _means(**columns: Sequence[float | None]) -> pl.DataFrame:
        """Entities 0 and 1 over stages 0 and 1, the columns' four values in that order."""
        return pl.DataFrame(
            {
                "entity_id": [0, 0, 1, 1],
                "stage_id": [0, 1, 0, 1],
                **{
                    name: pl.Series(name, values, dtype=pl.Float64)
                    for name, values in columns.items()
                },
            }
        )

    @staticmethod
    def _plant_data(html: str, prefix: str) -> dict[str, dict]:
        marker = f"var {prefix}Data = "
        data, _ = json.JSONDecoder().raw_decode(
            html[html.index(marker) + len(marker) :]
        )
        return data

    _HYDRO_PLANTS = (("ALPHA", 1, 0), ("BETA", 2, 1))
    _THERMAL_PLANTS = (("GAS_A", 10, 0), ("GAS_B", 11, 1))

    def test_a_hydro_series_the_run_has_gets_a_panel_and_one_it_lacks_gets_none(
        self,
    ) -> None:
        means = self._means(
            diverted_outflow_m3s=[5.0, 6.0, 7.0, 8.0], turbined_slack_m3s=[None] * 4
        )

        html = report_builder.build_hydro_detail_tab(
            self._rows("hydro", self._HYDRO_PLANTS), None, means
        )

        assert 'id="hydro-chart-diverted-outflow-m3s"' in html
        assert "Diverted Outflow (m³/s)" in html
        assert "hydro-chart-turbined-slack-m3s" not in html
        assert "Turbined Minimum Slack" not in html
        alpha = self._plant_data(html, "hydro")["1_ALPHA"]
        assert alpha["diverted_outflow_m3s_stages"] == [0, 1]
        assert alpha["diverted_outflow_m3s_cb"] == [5.0, 6.0]
        assert alpha["diverted_outflow_m3s_nw"] == []
        assert "turbined_slack_m3s_stages" not in alpha

    def test_the_pumped_panels_follow_the_pumping_stations(self) -> None:
        rows = self._rows("hydro", self._HYDRO_PLANTS)
        without_stations = self._means(
            pumped_out_m3s=[None] * 4, pumped_in_m3s=[None] * 4
        )
        with_stations = self._means(
            pumped_out_m3s=[3.0, 4.0, None, None], pumped_in_m3s=[None, None, 3.0, 4.0]
        )

        bare = report_builder.build_hydro_detail_tab(rows, None, without_stations)
        pumped = report_builder.build_hydro_detail_tab(rows, None, with_stations)

        assert "hydro-chart-pumped-out-m3s" not in bare
        assert "hydro-chart-pumped-in-m3s" not in bare
        assert 'id="hydro-chart-pumped-out-m3s"' in pumped
        assert 'id="hydro-chart-pumped-in-m3s"' in pumped
        assert "Pumped Out (m³/s)" in pumped
        assert "Pumped In (m³/s)" in pumped

    def test_a_plant_without_the_series_has_its_panel_cleared(self) -> None:
        rows = self._rows("hydro", self._HYDRO_PLANTS)
        means = self._means(diverted_outflow_m3s=[5.0, 6.0, None, None])

        html = report_builder.build_hydro_detail_tab(rows, None, means)
        unshown = report_builder.build_hydro_detail_tab(rows, None, self._means())

        beta = self._plant_data(html, "hydro")["2_BETA"]
        assert beta["diverted_outflow_m3s_stages"] == []
        assert beta["diverted_outflow_m3s_cb"] == []
        assert html.count("Plotly.purge(") == 1
        assert "Plotly.purge('hydro-chart-diverted-outflow-m3s')" in html
        assert "Plotly.purge(" not in unshown

    def test_the_added_panels_carry_the_percentile_band(self) -> None:
        rows = self._rows("hydro", self._HYDRO_PLANTS)
        means = self._means(diverted_outflow_m3s=[5.0, 6.0, 7.0, 8.0])
        percentiles = self._means(
            diverted_outflow_m3s_p10=[4.0, 5.0, 6.0, 7.0],
            diverted_outflow_m3s_p50=[5.0, 6.0, 7.0, 8.0],
            diverted_outflow_m3s_p90=[6.0, 7.0, 8.0, 9.0],
        )

        html = report_builder.build_hydro_detail_tab(rows, percentiles, means)

        beta = self._plant_data(html, "hydro")["2_BETA"]
        assert beta["diverted_outflow_m3s_p10"] == [6.0, 7.0]
        assert beta["diverted_outflow_m3s_p90"] == [8.0, 9.0]

    def test_the_thermal_detail_draws_the_cost_and_energy_the_run_has(self) -> None:
        rows = self._rows("thermal", self._THERMAL_PLANTS)
        means = self._means(
            generation_cost=[10.0, 20.0, 30.0, 40.0], generation_mwh=[None] * 4
        )
        percentiles = self._means(
            generation_cost_p10=[9.0, 19.0, 29.0, 39.0],
            generation_cost_p90=[11.0, 21.0, 31.0, 41.0],
        )

        html = report_builder.build_thermal_detail_tab(
            rows, percentiles, novomodelo_thermal=means
        )

        assert 'id="thermal-chart-generation-mw"' in html
        assert 'id="thermal-chart-generation-cost"' in html
        assert "Dispatch Cost (R$)" in html
        assert "thermal-chart-generation-mwh" not in html
        assert "Generation Energy (MWh)" not in html
        gap_table = html[: html.index('class="plant-selector"')]
        assert "Dispatch Cost" not in gap_table
        gas_a = self._plant_data(html, "thermal")["10_GAS_A"]
        assert gas_a["generation_cost_cb"] == [10.0, 20.0]
        assert gas_a["generation_cost_nw"] == []
        assert gas_a["generation_cost_p10"] == [9.0, 19.0]
        assert gas_a["generation_cost_p90"] == [11.0, 21.0]

    def test_the_report_hands_the_thermal_means_to_the_thermal_detail(self) -> None:
        rows = self._rows("thermal", self._THERMAL_PLANTS)
        means = self._means(
            generation_mw=[1.0, 2.0, 3.0, 4.0],
            generation_cost=[10.0, 20.0, 30.0, 40.0],
            generation_mwh=[None] * 4,
        )
        dataset = build_results_dataset(
            rows, PercentileData(novomodelo_thermal_means=means), 0.05
        )

        tab = _extract_tab_content(
            build_comparison_report(dataset), "tab-thermal-detail"
        )

        assert 'id="thermal-chart-generation-cost"' in tab
        assert "thermal-chart-generation-mwh" not in tab


class TestPlantBoundLines:
    """Each plant's bounds from the shared reader are drawn as lines on its
    detail panels, null where a side is unbounded."""

    _plant_data = staticmethod(TestPlantExplorerPanels._plant_data)
    _means = staticmethod(TestPlantExplorerPanels._means)
    _HYDRO_PLANTS = TestPlantExplorerPanels._HYDRO_PLANTS
    _THERMAL_PLANTS = TestPlantExplorerPanels._THERMAL_PLANTS
    _HYDRO_VARIABLES = (
        "storage_final_hm3",
        "turbined_m3s",
        "outflow_m3s",
        "generation_mw",
        "spillage_m3s",
    )

    @staticmethod
    def _rows(
        entity_type: str,
        plants: Sequence[tuple[str, int, int]],
        variables: Sequence[str],
        stages: Sequence[int] = (0, 1),
    ) -> list[ResultComparison]:
        return [
            ResultComparison(
                entity_type=entity_type,
                entity_name=name,
                newave_code=code,
                novomodelo_id=novomodelo_id,
                stage=stage,
                variable=variable,
                newave_value=100.0,
                novomodelo_value=99.0,
                abs_diff=1.0,
                rel_diff=0.01,
            )
            for name, code, novomodelo_id in plants
            for variable in variables
            for stage in stages
        ]

    @staticmethod
    def _bounds(
        stages: Sequence[int], **columns: Sequence[float | None]
    ) -> pl.DataFrame:
        """Entities 0 and 1 over *stages*, each column's values entity by entity."""
        return pl.DataFrame(
            {
                "entity_id": [entity for entity in (0, 1) for _ in stages],
                "stage_id": [*stages, *stages],
                **{
                    name: pl.Series(name, values, dtype=pl.Float64)
                    for name, values in columns.items()
                },
            }
        )

    def test_a_hydro_panel_draws_each_bound_the_plant_bounds_give(self) -> None:
        rows = self._rows("hydro", self._HYDRO_PLANTS, self._HYDRO_VARIABLES)
        bounds = self._bounds(
            (0, 1, 2),
            min_storage_hm3=[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            max_storage_hm3=[10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
            max_turbined_m3s=[50.0, 51.0, 52.0, 60.0, 61.0, 62.0],
            min_outflow_m3s=[3.0, 3.0, 3.0, 4.0, 4.0, 4.0],
            min_generation_mw=[5.0, 5.0, 5.0, 6.0, 6.0, 6.0],
            max_generation_mw=[100.123456, 101.0, 102.0, 200.0, 201.0, 202.0],
            max_spillage_m3s=[7.0, 8.0, 9.0, 17.0, 18.0, 19.0],
        )

        html = report_builder.build_hydro_detail_tab(
            rows, None, None, novomodelo_hydro_bounds=bounds
        )

        alpha = self._plant_data(html, "hydro")["1_ALPHA"]
        beta = self._plant_data(html, "hydro")["2_BETA"]
        assert alpha["storage_final_hm3_bound_min"] == [1.0, 1.0]
        assert alpha["storage_final_hm3_bound_max"] == [10.0, 11.0]
        assert alpha["turbined_m3s_bound_max"] == [50.0, 51.0]
        assert alpha["outflow_m3s_bound_min"] == [3.0, 3.0]
        assert alpha["generation_mw_bound_min"] == [5.0, 5.0]
        assert alpha["generation_mw_bound_max"] == [100.1235, 101.0]
        assert alpha["spillage_m3s_bound_max"] == [7.0, 8.0]
        assert beta["storage_final_hm3_bound_max"] == [20.0, 21.0]
        assert beta["generation_mw_bound_max"] == [200.0, 201.0]
        assert "Lower bound" in html
        assert "Upper bound" in html

    def test_a_bound_of_zero_is_drawn(self) -> None:
        rows = self._rows("hydro", self._HYDRO_PLANTS, ("spillage_m3s",))
        bounds = self._bounds(
            (0, 1), min_spillage_m3s=[0.0, 0.0, 0.0, 0.0], max_outflow_m3s=[None] * 4
        )

        html = report_builder.build_hydro_detail_tab(
            rows, None, None, novomodelo_hydro_bounds=bounds
        )

        alpha = self._plant_data(html, "hydro")["1_ALPHA"]
        assert alpha["spillage_m3s_bound_min"] == [0.0, 0.0]

    def test_an_unbounded_side_has_no_bound_array(self) -> None:
        rows = self._rows("hydro", self._HYDRO_PLANTS, ("outflow_m3s",))
        bounds = self._bounds(
            (0, 1), min_outflow_m3s=[1.0] * 4, max_outflow_m3s=[None] * 4
        )

        html = report_builder.build_hydro_detail_tab(
            rows, None, None, novomodelo_hydro_bounds=bounds
        )

        alpha = self._plant_data(html, "hydro")["1_ALPHA"]
        assert alpha["outflow_m3s_bound_min"] == [1.0, 1.0]
        assert "outflow_m3s_bound_max" not in alpha

    def test_an_unbounded_stage_is_a_gap_in_the_bound_line(self) -> None:
        rows = self._rows(
            "hydro", self._HYDRO_PLANTS, ("storage_final_hm3",), stages=(0, 1, 2)
        )
        bounds = self._bounds(
            (0, 1, 2), max_storage_hm3=[5.0, 5.0, None, 6.0, 6.0, 6.0]
        ).filter((pl.col("entity_id") == 0) | (pl.col("stage_id") != 2))

        html = report_builder.build_hydro_detail_tab(
            rows, None, None, novomodelo_hydro_bounds=bounds
        )

        data = self._plant_data(html, "hydro")
        assert data["1_ALPHA"]["storage_final_hm3_bound_max"] == [5.0, 5.0, None]
        assert data["2_BETA"]["storage_final_hm3_bound_max"] == [6.0, 6.0, None]

    def test_the_pumped_and_diverted_panels_carry_their_bound_lines(self) -> None:
        rows = self._rows("hydro", self._HYDRO_PLANTS, ("generation_mw",))
        means = self._means(
            diverted_outflow_m3s=[5.0, 6.0, 7.0, 8.0],
            pumped_out_m3s=[3.0, 4.0, None, None],
            pumped_in_m3s=[None] * 4,
        )
        bounds = self._bounds(
            (0, 1),
            max_diverted_outflow_m3s=[9.0, 9.5, 10.0, 10.5],
            min_pumped_out_m3s=[0.0, 0.0, 0.0, 0.0],
            max_pumped_out_m3s=[30.0, 31.0, None, None],
            max_pumped_in_m3s=[40.0, 41.0, 42.0, 43.0],
            max_diverted_inflow_m3s=[50.0, 51.0, 52.0, 53.0],
        )

        html = report_builder.build_hydro_detail_tab(
            rows, None, means, novomodelo_hydro_bounds=bounds
        )

        alpha = self._plant_data(html, "hydro")["1_ALPHA"]
        assert alpha["diverted_outflow_m3s_bound_max"] == [9.0, 9.5]
        assert alpha["pumped_out_m3s_bound_min"] == [0.0, 0.0]
        assert alpha["pumped_out_m3s_bound_max"] == [30.0, 31.0]
        assert "pumped_in_m3s_bound_max" not in alpha
        assert "diverted_inflow_m3s_bound_max" not in alpha

    def test_a_thermal_panel_draws_its_generation_bounds(self) -> None:
        rows = self._rows(
            "thermal", self._THERMAL_PLANTS, ("generation_mw",), stages=(0, 1)
        )
        bounds = self._bounds(
            (0, 1, 2),
            min_generation_mw=[0.0, 0.0, 0.0, 10.0, 10.0, 10.0],
            max_generation_mw=[300.0, 310.0, 320.0, 400.0, None, 420.0],
        )

        html = report_builder.build_thermal_detail_tab(
            rows, None, novomodelo_thermal_bounds=bounds
        )

        data = self._plant_data(html, "thermal")
        assert data["10_GAS_A"]["generation_mw_bound_min"] == [0.0, 0.0]
        assert data["10_GAS_A"]["generation_mw_bound_max"] == [300.0, 310.0]
        assert data["11_GAS_B"]["generation_mw_bound_max"] == [400.0, None]
        assert "Lower bound" in html
        assert "Upper bound" in html

    def test_the_lp_generation_maximum_trace_is_gone(self) -> None:
        hydro_rows = self._rows("hydro", self._HYDRO_PLANTS, ("generation_mw",))
        thermal_rows = self._rows("thermal", self._THERMAL_PLANTS, ("generation_mw",))
        means = self._means(novomodelo_lp_gen_max_mw=[500.0] * 4)

        hydro = report_builder.build_hydro_detail_tab(hydro_rows, None, means)
        thermal = report_builder.build_thermal_detail_tab(thermal_rows, None)

        assert "LP gen_max" not in hydro
        assert "LP gen_max" not in thermal
        assert "generation_mw_max_cb" not in self._plant_data(hydro, "hydro")["1_ALPHA"]


class TestOneSidedAggregates:
    """The SIN aggregates add the values of the entities only one side has to
    the trace of that side."""

    _ONE_SIDED = (
        SideValue("hydro", 7, "NOVA", 0, "generation_mw", "reference", 5.0, bus=1),
        SideValue("hydro", 9, "OUTRA", 0, "generation_mw", "compared", 2.0, bus=1),
        SideValue("thermal", 30, "T NOVA", 0, "generation_mw", "reference", 40.0),
        SideValue("thermal", 31, "T OUTRA", 0, "generation_mw", "compared", 3.0),
        SideValue("bus", 8, "NORTE", 0, "deficit_mw", "reference", 6.0),
        SideValue("bus", 9, "SUL", 0, "deficit_mw", "compared", 1.0),
    )

    @staticmethod
    def _results() -> list[ResultComparison]:
        rows = [
            ("hydro", "ALPHA", 1, "generation_mw", 10.0, 11.0),
            ("thermal", "GAS_A", 10, "generation_mw", 100.0, 101.0),
            ("bus", "SUDESTE", 1, "deficit_mw", 20.0, 21.0),
        ]
        return [
            ResultComparison(
                entity_type=entity_type,
                entity_name=name,
                newave_code=code,
                novomodelo_id=code,
                stage=0,
                variable=variable,
                newave_value=reference,
                novomodelo_value=compared,
                abs_diff=1.0,
                rel_diff=0.1,
            )
            for entity_type, name, code, variable, reference, compared in rows
        ]

    @pytest.mark.parametrize(
        ("tab", "title", "reference", "compared"),
        [
            ("tab-hydro", "Hydro Generation (MW)", 15.0, 13.0),
            ("tab-thermal", "Thermal Generation", 140.0, 104.0),
            ("tab-system", "Deficit", 26.0, 22.0),
        ],
    )
    def test_an_aggregate_chart_adds_each_one_sided_value_to_its_side(
        self, tab: str, title: str, reference: float, compared: float
    ) -> None:
        dataset = build_results_dataset(
            self._results(), PercentileData(), 0.05, one_sided=self._ONE_SIDED
        )

        html = report_builder.build_comparison_tabs(dataset)[tab]

        traces = next(
            traces
            for traces, layout in plotly_payloads(html)
            if layout.get("title", {}).get("text") == title
        )
        drawn = {trace["name"]: trace["y"] for trace in traces}
        assert drawn == {"NEWAVE": [reference], "Novomodelo Mean": [compared]}

    @pytest.mark.parametrize(
        ("title", "reference", "compared"),
        [
            ("Hydro Generation by Bus (MW)", 15.0, 13.0),
            ("Withdrawal Slack Pos (m³/s) by Bus", 7.0, 3.0),
        ],
    )
    def test_a_per_bus_chart_counts_each_one_sided_value_once_on_its_side(
        self, title: str, reference: float, compared: float
    ) -> None:
        slack = "water_withdrawal_violation_neg_m3s"
        pct = PercentileData(
            novomodelo_hydro_meta={1: {"bus_ids": {1}}, 9: {"bus_ids": {1}}},
            novomodelo_bus_meta={1: {"name": "SUDESTE", "has_load": True}},
            novomodelo_hydro_means=pl.DataFrame(
                {"entity_id": [1, 9], "stage_id": [0, 0], slack: [1.0, 2.0]}
            ),
            nw_hydro_slacks=pl.DataFrame(
                {"entity_id": [1], "stage_id": [0], slack: [3.0]}
            ),
        )
        slack_values = (
            SideValue("hydro", 7, "NOVA", 0, slack, "reference", 4.0, bus=1),
            SideValue("hydro", 9, "OUTRA", 0, slack, "compared", 2.0, bus=1),
        )
        dataset = build_results_dataset(
            self._results(), pct, 0.05, one_sided=self._ONE_SIDED + slack_values
        )

        html = report_builder.build_comparison_tabs(dataset)["tab-hydro"]

        traces = next(
            traces
            for traces, layout in plotly_payloads(html)
            if layout.get("title", {}).get("text") == title
        )
        drawn = {trace["name"]: trace["y"] for trace in traces}
        assert drawn == {"NEWAVE": [reference], "Novomodelo Mean": [compared]}

    @pytest.mark.parametrize(
        ("tab", "title"),
        [
            ("tab-hydro", "Hydro Generation (MW)"),
            ("tab-hydro", "Hydro Generation by Bus (MW)"),
            ("tab-thermal", "Thermal Generation"),
            ("tab-system", "Deficit"),
        ],
    )
    def test_a_side_without_values_draws_no_line(self, tab: str, title: str) -> None:
        pct = PercentileData(novomodelo_bus_meta={1: {"name": "SUDESTE"}})
        compared_only = [v for v in self._ONE_SIDED if v.side == "compared"]
        dataset = build_results_dataset([], pct, 0.05, one_sided=compared_only)

        html = report_builder.build_comparison_tabs(dataset)[tab]

        traces = next(
            traces
            for traces, layout in plotly_payloads(html)
            if layout.get("title", {}).get("text") == title
        )
        assert [trace["name"] for trace in traces] == ["Novomodelo Mean"]

    _BY_BUS_TITLES = (
        "Hydro Generation by Bus (MW)",
        "Withdrawal Slack Pos (m³/s) by Bus",
    )

    @staticmethod
    def _by_bus_panels(dataset: ComparisonDataset, title: str) -> dict[str, list[str]]:
        """The trace names of each panel of the by-bus chart *title*."""
        html = report_builder.build_comparison_tabs(dataset)["tab-hydro"]
        traces, layout = next(
            (traces, layout)
            for traces, layout in plotly_payloads(html)
            if layout.get("title", {}).get("text") == title
        )
        return {
            axis["title"]["text"]: [
                trace["name"]
                for trace in traces
                if trace["xaxis"] == f"x{key.removeprefix('yaxis')}"
            ]
            for key, axis in layout.items()
            if key.startswith("yaxis")
        }

    @pytest.mark.parametrize("title", _BY_BUS_TITLES)
    def test_a_bus_empty_on_one_side_draws_the_other_alone(self, title: str) -> None:
        slack = "water_withdrawal_violation_neg_m3s"
        pct = PercentileData(
            novomodelo_hydro_meta={1: {"bus_ids": {1}}, 9: {"bus_ids": {4}}},
            novomodelo_bus_meta={1: {"name": "SUDESTE"}, 4: {"name": "NORTE"}},
            novomodelo_hydro_means=pl.DataFrame(
                {"entity_id": [1, 9], "stage_id": [0, 0], slack: [1.0, 2.0]}
            ),
            nw_hydro_slacks=pl.DataFrame(
                {"entity_id": [1], "stage_id": [0], slack: [3.0]}
            ),
        )
        one_sided = (
            SideValue("hydro", 9, "OUTRA", 0, "generation_mw", "compared", 2.0, bus=4),
            SideValue("hydro", 9, "OUTRA", 0, slack, "compared", 2.0, bus=4),
        )
        dataset = build_results_dataset(self._results(), pct, 0.05, one_sided=one_sided)

        assert self._by_bus_panels(dataset, title) == {
            "SUDESTE": ["NEWAVE", "Novomodelo Mean"],
            "NORTE": ["Novomodelo Mean"],
        }

    @pytest.mark.parametrize("title", _BY_BUS_TITLES)
    def test_a_renumbered_bus_gets_no_per_bus_panel(self, title: str) -> None:
        slack = "water_withdrawal_violation_neg_m3s"
        pct = PercentileData(
            novomodelo_hydro_meta={1: {"bus_ids": {5}}, 9: {"bus_ids": {2}}},
            novomodelo_bus_meta={2: {"name": "SUL"}, 5: {"name": "SUDESTE"}},
            novomodelo_hydro_means=pl.DataFrame(
                {"entity_id": [1, 9], "stage_id": [0, 0], slack: [1.0, 2.0]}
            ),
            nw_hydro_slacks=pl.DataFrame(
                {"entity_id": [1, 9], "stage_id": [0, 0], slack: [3.0, 4.0]}
            ),
        )
        one_sided = (
            SideValue("bus", 1, "SUDESTE", 0, "deficit_mw", "reference", 6.0),
            SideValue("bus", 5, "SUDESTE", 0, "deficit_mw", "compared", 1.0),
            SideValue("hydro", 9, "OUTRA", 0, "generation_mw", "compared", 2.0, bus=2),
        )
        pairs = [r for r in self._results() if r.entity_type != "bus"]
        dataset = build_results_dataset(pairs, pct, 0.05, one_sided=one_sided)

        assert list(self._by_bus_panels(dataset, title)) == ["SUL"]

    def test_a_stage_one_side_has_no_value_at_is_a_gap(self) -> None:
        values = (
            SideValue("thermal", 30, "T NOVA", 0, "generation_mw", "reference", 4.0),
            SideValue("thermal", 31, "T OUTRA", 0, "generation_mw", "compared", 3.0),
            SideValue("thermal", 31, "T OUTRA", 1, "generation_mw", "compared", 2.0),
        )
        dataset = build_results_dataset([], PercentileData(), 0.05, one_sided=values)

        html = report_builder.build_comparison_tabs(dataset)["tab-thermal"]

        traces, _ = plotly_payloads(html)[0]
        assert {trace["name"]: trace["y"] for trace in traces} == {
            "NEWAVE": [4.0, None],
            "Novomodelo Mean": [3.0, 2.0],
        }


class TestOneSidedPlantSelector:
    """A plant only one side has joins the dropdown of its detail tab, under
    that side's group, with that side's series only."""

    @staticmethod
    def _pairs(entity_type: str) -> list[ResultComparison]:
        return [
            ResultComparison(
                entity_type=entity_type,
                entity_name=name,
                newave_code=code,
                novomodelo_id=code,
                stage=0,
                variable="generation_mw",
                newave_value=100.0,
                novomodelo_value=99.0,
                abs_diff=1.0,
                rel_diff=0.01,
            )
            for name, code in (("ZULU", 1), ("ALPHA", 2))
        ]

    @staticmethod
    def _lone(
        code: int,
        side: Side,
        *,
        name: str = "NOVA",
        entity_type: str = "hydro",
    ) -> list[SideValue]:
        return [
            SideValue(
                entity_type, code, name, stage, "generation_mw", side, 5.0 + stage
            )
            for stage in (1, 0)
        ]

    @staticmethod
    def _groups(html: str) -> dict[str, list[str]]:
        return {
            label: re.findall(r"<option [^>]*>(.*?)</option>", body)
            for label, body in re.findall(
                r'<optgroup label="(.*?)">(.*?)</optgroup>', html
            )
        }

    @staticmethod
    def _plant_data(html: str, prefix: str) -> dict[str, dict]:
        marker = f"var {prefix}Data = "
        data, _ = json.JSONDecoder().raw_decode(
            html[html.index(marker) + len(marker) :]
        )
        return data

    def _hydro_tab(self, one_sided: Sequence[SideValue]) -> str:
        return report_builder.build_hydro_detail_tab(
            self._pairs("hydro"), one_sided=one_sided
        )

    def test_a_reference_only_plant_is_listed_in_the_reference_group(self) -> None:
        html = self._hydro_tab(self._lone(7, "reference"))

        assert self._groups(html) == {
            "Only in NEWAVE": ["NOVA (7) - only in NEWAVE"],
        }
        assert re.findall(r"<option [^>]*>(.*?)</option>", html) == [
            "ALPHA (2)",
            "ZULU (1)",
            "NOVA (7) - only in NEWAVE",
        ]

    def test_a_reference_only_plant_carries_the_reference_series_alone(self) -> None:
        data = self._plant_data(self._hydro_tab(self._lone(7, "reference")), "hydro")

        lone = data["7_NOVA"]
        assert (lone["side"], lone["novomodelo_id"]) == ("reference", -1)
        assert lone["generation_mw_stages"] == [0, 1]
        assert lone["generation_mw_nw"] == [5.0, 6.0]
        assert lone["generation_mw_cb"] == []
        assert "side" not in data["1_ZULU"]
        assert "side" not in data["2_ALPHA"]

    def test_a_reference_only_plant_takes_nothing_from_the_case(self) -> None:
        case_frame = pl.DataFrame(
            {
                "entity_id": [7],
                "stage_id": [0],
                "stored_energy_final_mwh": [3.0],
                "generation_mw_p10": [1.0],
                "generation_mw_p90": [2.0],
            }
        )
        bounds = pl.DataFrame(
            {"entity_id": [7], "stage_id": [0], "max_generation_mw": [9.0]}
        )

        html = report_builder.build_hydro_detail_tab(
            self._pairs("hydro"),
            case_frame,
            case_frame,
            novomodelo_hydro_bounds=bounds,
            one_sided=self._lone(7, "reference"),
        )

        lone = self._plant_data(html, "hydro")["7_NOVA"]
        assert lone["stored_energy_final_mwh_cb"] == []
        assert not [key for key in lone if "_p10" in key or "_bound_" in key]

    def test_a_compared_only_plant_takes_the_case_series_bounds_and_band(
        self,
    ) -> None:
        pct = pl.DataFrame(
            {
                "entity_id": [300, 300],
                "stage_id": [0, 1],
                "generation_mw_p10": [4.0, 5.0],
                "generation_mw_p90": [6.0, 7.0],
            }
        )
        means = pl.DataFrame(
            {
                "entity_id": [300, 300],
                "stage_id": [0, 1],
                "generation_cost": [10.0, 11.0],
            }
        )
        bounds = pl.DataFrame(
            {
                "entity_id": [300, 300],
                "stage_id": [0, 1],
                "max_generation_mw": [50.0, 50.0],
            }
        )

        html = report_builder.build_thermal_detail_tab(
            self._pairs("thermal"),
            pct,
            novomodelo_thermal=means,
            novomodelo_thermal_bounds=bounds,
            one_sided=self._lone(300, "compared", entity_type="thermal"),
        )

        lone = self._plant_data(html, "thermal")["300_NOVA"]
        assert (lone["side"], lone["novomodelo_id"]) == ("compared", 300)
        assert lone["generation_mw_nw"] == []
        assert lone["generation_mw_cb"] == [5.0, 6.0]
        assert lone["generation_mw_p10"] == [4.0, 5.0]
        assert lone["generation_mw_bound_max"] == [50.0, 50.0]
        assert lone["generation_cost_cb"] == [10.0, 11.0]
        assert self._groups(html) == {
            "Only in Novomodelo": ["NOVA (300) - only in Novomodelo"],
        }

    def test_each_group_is_ordered_by_code(self) -> None:
        html = self._hydro_tab(
            self._lone(9, "reference", name="ANA")
            + self._lone(4, "reference", name="ZECA")
        )

        assert self._groups(html)["Only in NEWAVE"] == [
            "ZECA (4) - only in NEWAVE",
            "ANA (9) - only in NEWAVE",
        ]

    def test_a_tab_with_no_pair_lists_the_one_sided_plants(self) -> None:
        html = report_builder.build_thermal_detail_tab(
            [], one_sided=self._lone(300, "compared", entity_type="thermal")
        )

        assert "300_NOVA" in self._plant_data(html, "thermal")

    def test_another_entity_type_leaves_the_tab_unchanged(self) -> None:
        thermal = self._lone(300, "compared", entity_type="thermal")

        assert self._hydro_tab(thermal) == self._hydro_tab(())

    def test_a_tab_without_one_sided_plants_has_neither_group_nor_note(
        self,
    ) -> None:
        html = self._hydro_tab(())

        assert "<optgroup" not in html
        assert "d.side" not in html

    def test_selecting_a_one_sided_plant_says_it_has_no_comparison(self) -> None:
        html = self._hydro_tab(self._lone(7, "reference"))

        marker = "d.side ? "
        notes, _ = json.JSONDecoder().raw_decode(
            html[html.index(marker) + len(marker) :]
        )
        assert notes == {
            "reference": "<span>Only in NEWAVE: shown without comparison</span>"
        }
        assert "[d.side] : '<span>Code: ' + d.code + '</span>';" in html

    def test_a_plant_name_cannot_add_markup_to_the_dropdown(self) -> None:
        html = self._hydro_tab(self._lone(7, "reference", name="<img src=x>"))

        assert "<img" not in html
        assert "&lt;img src=x&gt; (7) - only in NEWAVE" in html

    def test_a_code_both_paired_and_one_sided_is_refused(self) -> None:
        with pytest.raises(ValueError, match="hydro 2 is both paired and on one side"):
            self._hydro_tab(self._lone(2, "reference"))

    def test_the_report_tabs_list_the_one_sided_plants_of_the_dataset(self) -> None:
        dataset = build_results_dataset(
            self._pairs("hydro") + self._pairs("thermal"),
            PercentileData(),
            0.05,
            one_sided=self._lone(7, "reference")
            + self._lone(300, "compared", entity_type="thermal"),
        )

        tabs = report_builder.build_comparison_tabs(dataset)

        assert list(self._groups(tabs["tab-hydro-detail"])) == ["Only in NEWAVE"]
        assert list(self._groups(tabs["tab-thermal-detail"])) == ["Only in Novomodelo"]

    @pytest.mark.parametrize("entity_type", ["hydro", "thermal"])
    def test_a_card_with_no_trace_is_hidden_when_a_lone_plant_can_be_picked(
        self, entity_type: str
    ) -> None:
        build = {
            "hydro": report_builder.build_hydro_detail_tab,
            "thermal": report_builder.build_thermal_detail_tab,
        }[entity_type]

        html = build(
            self._pairs(entity_type),
            one_sided=self._lone(7, "reference", entity_type=entity_type),
        )

        charts = re.findall(rf'<div id="({entity_type}-chart-[\w-]+)"', html)
        assert charts
        for div_id in charts:
            steps = (
                f"var card = document.getElementById('{div_id}').parentNode;",
                "card.style.display = traces.length ? '' : 'none';",
                f"if (!traces.length) {{ Plotly.purge('{div_id}'); return; }}",
                f"Plotly.react('{div_id}', traces,",
            )
            assert re.search(r"\s*".join(map(re.escape, steps)), html), div_id

    def test_without_a_lone_plant_no_card_is_hidden(self) -> None:
        assert "card.style" not in self._hydro_tab(())

    @staticmethod
    def _lone_productivity(code: int, side: Side, name: str) -> list[SideValue]:
        return [
            SideValue(
                "hydro", code, name, stage, "productivity_mw_per_m3s", side, value
            )
            for stage, value in ((1, 0.5), (0, 0.4))
        ]

    def _productivity_tab(
        self, pairs: list[ResultComparison], one_sided: list[SideValue]
    ) -> str:
        dataset = build_results_dataset(
            pairs, PercentileData(), 0.05, one_sided=one_sided
        )
        return report_builder.build_comparison_tabs(dataset)["tab-productivity"]

    def test_a_lone_plant_with_productivity_joins_the_productivity_selector(
        self,
    ) -> None:
        pairs = [
            dataclasses.replace(row, variable="productivity_mw_per_m3s")
            for row in self._pairs("hydro")
        ]

        html = self._productivity_tab(
            pairs,
            self._lone_productivity(7, "reference", "NOVA")
            + self._lone_productivity(300, "compared", "LONE")
            + self._lone(9, "compared", name="DRY"),
        )

        assert self._groups(html) == {
            "Only in NEWAVE": ["NOVA (7) - only in NEWAVE"],
            "Only in Novomodelo": ["LONE (300) - only in Novomodelo"],
        }
        data = self._plant_data(html, "prodstage")
        assert set(data) == {"1_ZULU", "2_ALPHA", "7_NOVA", "300_LONE"}
        assert data["7_NOVA"] == {
            "name": "NOVA",
            "code": 7,
            "novomodelo_id": -1,
            "side": "reference",
            "productivity_mw_per_m3s_stages": [0, 1],
            "productivity_mw_per_m3s_nw": [0.4, 0.5],
            "productivity_mw_per_m3s_cb": [],
        }
        assert data["300_LONE"]["novomodelo_id"] == 300
        assert data["300_LONE"]["productivity_mw_per_m3s_nw"] == []
        assert data["300_LONE"]["productivity_mw_per_m3s_cb"] == [0.4, 0.5]

    def test_lone_productivity_alone_draws_the_per_stage_section(self) -> None:
        html = self._productivity_tab(
            self._pairs("hydro"), self._lone_productivity(7, "reference", "NOVA")
        )

        assert "Realized productivity across stages" in html
        assert set(self._plant_data(html, "prodstage")) == {"7_NOVA"}


class TestOneSidedPlantTable:
    """The plants only one side has are listed under the gap table, which keeps
    the pairs alone."""

    _SELECTOR = TestOneSidedPlantSelector

    def test_rows_go_reference_first_and_open_the_plant(self) -> None:
        html = one_sided_plant_table(
            [(300, "T NOVA", "compared"), (7, "NOVA", "reference")],
            "hydro",
            "hydro",
            "NEWAVE",
        )

        assert 'id="hydro-one-sided" data-prefix="hydro">' in html
        assert re.findall(r"<th [^>]*>(.*?)</th>", html) == [
            "Type",
            "Code",
            "Name",
            "Side",
        ]
        rows = re.findall(r"<tr class=\"gap-row\" (.*?)</tr>", html)
        assert [re.findall(r"<td [^>]*>(.*?)</td>", row) for row in rows] == [
            ["Hydro", "7", "NOVA", "Only in NEWAVE"],
            ["Hydro", "300", "T NOVA", "Only in Novomodelo"],
        ]
        assert re.findall(r'data-plant="(.*?)"', html) == ["7_NOVA", "300_T NOVA"]
        assert html.count('onclick="gapTableOpen(this)"') == 2
        assert "<script>" not in html

    def test_no_plant_gives_no_table(self) -> None:
        assert one_sided_plant_table([], "hydro", "hydro") == ""

    def test_a_name_is_escaped(self) -> None:
        html = one_sided_plant_table([(7, 'A<B"', "reference")], "hydro", "hydro")

        assert 'data-plant="7_A&lt;B&quot;"' in html
        assert "A<B" not in html

    def test_the_table_sits_between_the_gap_table_and_the_dropdown(self) -> None:
        html = report_builder.build_hydro_detail_tab(
            self._SELECTOR._pairs("hydro"),
            one_sided=self._SELECTOR._lone(7, "reference"),
        )

        gap_table = html.index('class="cost-breakdown-table gap-table" data-prefix')
        one_sided = html.index('id="hydro-one-sided"')
        assert gap_table < one_sided < html.index('id="hydro-select"')
        assert 'data-plant="7_NOVA"' not in html[gap_table:one_sided]
        assert html.count("function gapTableOpen") == 1

    def test_a_tab_with_no_pair_defines_the_row_click(self) -> None:
        html = report_builder.build_thermal_detail_tab(
            [],
            one_sided=self._SELECTOR._lone(300, "compared", entity_type="thermal"),
        )

        assert 'id="thermal-one-sided"' in html
        assert html.count("function gapTableOpen") == 1
        assert "No thermal data available." not in html

    def test_the_overview_says_it_before_the_first_metric_card(self) -> None:
        dataset = build_results_dataset(
            self._SELECTOR._pairs("hydro"),
            PercentileData(),
            0.05,
            one_sided=self._SELECTOR._lone(7, "reference"),
        )

        html = report_builder.build_comparison_tabs(dataset)["tab-overview"]

        sentence = "1 hydro plant appears on one side only"
        assert html.index(sentence) < html.index('class="metric-card"')
