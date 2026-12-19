"""Modular dashboard package for Novomodelo simulation results.

Entry point: ``build_dashboard(case_dir, output_path)`` loads data,
discovers renderable tabs, and writes the inflow indicators file and the
assembled HTML file (it loads plotly.js from a CDN, so it is not
self-contained offline).
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

from novomodelo_bridge.core.errors import OutputWriteError
from novomodelo_bridge.dashboard.data import DashboardData
from novomodelo_bridge.dashboard.inflow_indicators_file import (
    inflow_indicators_path,
    write_inflow_indicators,
)
from novomodelo_bridge.dashboard.tabs import collect_required_js, get_renderable_tabs
from novomodelo_bridge.novomodelo.readers import refuse_stale_run_output
from novomodelo_bridge.ui.html.css import dashboard_css
from novomodelo_bridge.ui.html.document import build_html
from novomodelo_bridge.ui.html.js import PLOTLY_TITLE_SHIM_JS, TAB_SWITCH_JS

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class DashboardArtifacts:
    """The files :func:`build_dashboard` wrote."""

    html: Path
    inflow_indicators: Path


def build_dashboard(case_dir: Path, output_path: Path) -> DashboardArtifacts:
    """Build an interactive HTML dashboard from Novomodelo simulation results.

    Writes ``<stem>_inflow_indicators.parquet`` beside *output_path* first and
    *output_path* second, so a failure to write the indicators leaves the HTML
    of an earlier run untouched. The indicators file is written on every
    successful run, with no rows when the case has nothing to compute them
    from. Returns the paths of the two files.

    Raises:
        StaleRunOutputError: the run output holds a hydro id the case lacks.
        NovomodeloOutputError: from :meth:`DashboardData.load`.
        IndicatorTableError: when the inflow indicator table breaks its schema.
        OutputWriteError: the HTML or the indicators file could not be written.
    """
    refuse_stale_run_output(case_dir / "output")
    data = DashboardData.load(case_dir)

    renderable = get_renderable_tabs(data)
    tab_defs = [(tab_id, tab_label) for tab_id, tab_label, _ in renderable]
    tab_contents = {tab_id: html for tab_id, _, html in renderable}

    case_name = case_dir.resolve().name
    html = build_html(
        title=f"Novomodelo Simulation Dashboard \u2014 {case_name}",
        tab_defs=tab_defs,
        tab_contents=tab_contents,
        css=dashboard_css(),
        js=TAB_SWITCH_JS,
        required_js=PLOTLY_TITLE_SHIM_JS + collect_required_js(data),
    )

    indicators_path = inflow_indicators_path(output_path)
    logger.info("Writing dashboard to %s", output_path)
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_inflow_indicators(data.inflow_quality, indicators_path)
        output_path.write_text(html, encoding="utf-8")
    except OSError as exc:
        raise OutputWriteError(
            f"The dashboard could not be written ({exc.strerror or exc}).",
            path=str(output_path),
        ) from exc
    size_kb = output_path.stat().st_size / 1024
    logger.info("Dashboard written (%.0f KB)", size_kb)
    return DashboardArtifacts(html=output_path, inflow_indicators=indicators_path)
