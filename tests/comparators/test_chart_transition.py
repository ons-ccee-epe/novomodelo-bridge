"""The transition marker of the compare report's per-stage charts."""

from __future__ import annotations

import ast
import copy
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest

import novomodelo_bridge
from novomodelo_bridge.comparators.analyze import build_results_dataset
from novomodelo_bridge.comparators.charts import (
    constraints_comparison_chart,
    future_cost_chart,
    hydro_aggregate_chart,
    hydro_per_bus_chart,
    hydro_slack_aggregate_chart,
    hydro_slack_per_bus_chart,
    immediate_cost_chart,
    line_summary_chart,
    novomodelo_aggregate_chart,
    other_costs_chart,
    productivity_per_stage_chart,
    ree_energy_chart,
    system_comparison_chart,
    system_per_bus_chart,
    thermal_cost_chart,
    thermal_generation_chart,
)
from novomodelo_bridge.comparators.charts._shared import (
    _build_interactive_detail_html,
    mark_transition,
)
from novomodelo_bridge.comparators.charts.names import ChartNames
from novomodelo_bridge.comparators.charts.system import one_sided_bus_table
from novomodelo_bridge.comparators.code_alignment import COMPARED, REFERENCE, Side
from novomodelo_bridge.comparators.html_report import COLOR_NEWAVE
from novomodelo_bridge.comparators.model import (
    PercentileData,
    ResultComparison,
    SideValue,
)
from novomodelo_bridge.comparators.report_builder import (
    build_comparison_tabs,
    build_hydro_detail_tab,
    build_thermal_detail_tab,
)
from novomodelo_bridge.core.agreement import SHARED_PLANT_NET_IMPORT
from novomodelo_bridge.core.compared_horizon import METADATA_KEY, ComparedHorizon
from novomodelo_bridge.ui.theme import TRANSITION_LINE_COLOR
from tests.conftest import (
    plotly_payloads,
    stage_chart_payloads,
    study_end_lines,
    x_axis_refs,
)

SHORTENED = ComparedHorizon(36, 53, "2029-08", "2030-12", 18, 60, "2031-01")
POST_ONLY = ComparedHorizon(53, 53, "2031-01", "2030-12", 48, 60, "2034-12")


def _shape() -> dict:
    return {
        "type": "line",
        "xref": "x",
        "yref": "y domain",
        "x0": 35.5,
        "x1": 35.5,
        "y0": 0,
        "y1": 1,
        "line": {"color": TRANSITION_LINE_COLOR, "width": 1.5, "dash": "dot"},
    }


def test_no_record_leaves_the_layout_unchanged():
    layout = {"xaxis": {"title": "Stage"}}
    before = copy.deepcopy(layout)
    mark_transition(layout, None)
    assert layout == before


def test_a_post_study_change_alone_leaves_the_layout_unchanged():
    layout = {"xaxis": {"title": "Stage"}}
    before = copy.deepcopy(layout)
    mark_transition(layout, POST_ONLY)
    assert layout == before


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


def _cost_frames() -> tuple[pl.DataFrame, pl.DataFrame]:
    nw_sin = pl.DataFrame(
        {
            "newave_code": [0, 0, 0, 0],
            "stage": [0, 0, 1, 1],
            "variable": ["COPER", "CTERM", "COPER", "CTERM"],
            "value": [137.0, 100.0, 70.0, 95.0],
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


def _row(
    entity_type: str,
    entity_name: str,
    newave_code: int,
    novomodelo_id: int,
    stage: int,
    variable: str,
    newave_value: float,
    novomodelo_value: float,
) -> ResultComparison:
    abs_diff = abs(newave_value - novomodelo_value)
    return ResultComparison(
        entity_type,
        entity_name,
        newave_code,
        novomodelo_id,
        stage,
        variable,
        newave_value,
        novomodelo_value,
        abs_diff,
        abs_diff / abs(newave_value),
    )


_REPORT_ROWS = [
    _row("hydro", "PLANT_A", 1, 0, 0, "generation_mw", 1200.0, 1195.0),
    _row("hydro", "PLANT_A", 1, 0, 0, "storage_final_hm3", 4500.0, 4510.0),
    _row("thermal", "GAS_A", 10, 0, 0, "generation_mw", 300.0, 298.0),
    _row("bus", "SE", 1, 0, 0, "spot_price", 150.0, 152.0),
]

_PER_STAGE_PRODUCTIVITY = pl.DataFrame(
    {
        "plant_name": ["PLANT_A", "PLANT_A"],
        "newave_code": [1, 1],
        "novomodelo_id": [0, 0],
        "stage": [0, 1],
        "newave_value": [0.9, 0.91],
        "novomodelo_value": [0.89, 0.9],
    }
)


def _report_tabs(record: ComparedHorizon | None) -> dict[str, str]:
    dataset = build_results_dataset(_REPORT_ROWS, PercentileData(), 0.05)
    dataset.render.nw_sin, dataset.render.novomodelo_stage_costs = _cost_frames()
    dataset.render.productivity_per_stage = _PER_STAGE_PRODUCTIVITY
    if record is not None:
        dataset.metadata[METADATA_KEY] = record.to_dict()
    return build_comparison_tabs(dataset)


E = pl.DataFrame()
HYDRO_META = {0: {"bus_ids": {100}}, 1: {"bus_ids": {101}}}
BUS_META = {100: {"name": "SUDESTE"}, 101: {"name": "SUL"}}

_STAGE_CHARTS: dict[str, Callable[..., str]] = {
    "immediate-cost": lambda **kw: immediate_cost_chart(*_cost_frames(), 0, **kw),
    "future-cost": lambda **kw: future_cost_chart(*_cost_frames(), 0, **kw),
    "thermal-cost": lambda **kw: thermal_cost_chart(*_cost_frames(), 0, **kw),
    "other-costs": lambda **kw: other_costs_chart(*_cost_frames(), 0, **kw),
    "system-comparison": lambda **kw: system_comparison_chart(
        [
            _row("bus", "SE", 1, 0, 0, "deficit_mw", 10.0, 12.0),
            _row("bus", "SE", 1, 0, 1, "deficit_mw", 11.0, 12.5),
        ],
        "deficit_mw",
        "Deficit",
        E,
        **kw,
    ),
    "system-per-bus": lambda **kw: system_per_bus_chart(
        [
            _row("bus", "SE", 1, 0, 0, "spot_price", 150.0, 152.0),
            _row("bus", "S", 2, 1, 0, "spot_price", 140.0, 141.0),
        ],
        "spot_price",
        "CMO by Bus",
        E,
        **kw,
    ),
    "ree-energy": lambda **kw: ree_energy_chart(
        [_row("ree", "SUDESTE", 100, 100, 0, "ena_mwmes", 145.0, 150.0)],
        "ena_mwmes",
        "REE ENA",
        **kw,
    ),
    "line-summary": lambda **kw: line_summary_chart(
        [
            _row("line", "L1", 10, 0, 1, "net_flow_mw", 100.0, 95.0),
            _row("line", "L2", 11, 1, 1, "net_flow_mw", -50.0, -48.0),
        ],
        E,
        E,
        [],
        **kw,
    ),
    "hydro-aggregate": lambda **kw: hydro_aggregate_chart(
        [_row("hydro", "PLANT_A", 1, 0, 0, "generation_mw", 1200.0, 1195.0)],
        "generation_mw",
        "Hydro Generation (MW)",
        E,
        **kw,
    ),
    "hydro-per-bus": lambda **kw: hydro_per_bus_chart(
        [
            _row("hydro", "H1", 10, 0, 1, "storage_final_hm3", 100.0, 90.0),
            _row("hydro", "H2", 11, 1, 1, "storage_final_hm3", 200.0, 180.0),
        ],
        "storage_final_hm3",
        "Storage by Bus",
        E,
        HYDRO_META,
        BUS_META,
        **kw,
    ),
    "novomodelo-aggregate": lambda **kw: novomodelo_aggregate_chart(
        pl.DataFrame(
            {
                "entity_id": [0, 0],
                "stage_id": [0, 1],
                "stored_energy_final_mwh": [900.0, 1000.0],
            }
        ),
        "stored_energy_final_mwh",
        "Stored Energy SIN",
        "MWh",
        E,
        **kw,
    ),
    "hydro-slack-aggregate": lambda **kw: hydro_slack_aggregate_chart(
        pl.DataFrame(
            {
                "entity_id": [0],
                "stage_id": [0],
                "water_withdrawal_violation_neg_m3s": [1.5],
            }
        ),
        None,
        "water_withdrawal_violation_neg_m3s",
        "Withdrawal Slack Pos (m³/s)",
        **kw,
    ),
    "hydro-slack-per-bus": lambda **kw: hydro_slack_per_bus_chart(
        pl.DataFrame(
            {
                "entity_id": [0, 1],
                "stage_id": [1, 1],
                "water_withdrawal_violation_pos_m3s": [5.0, 3.0],
            }
        ),
        None,
        "water_withdrawal_violation_pos_m3s",
        "Withdrawal Slack by Bus",
        E,
        HYDRO_META,
        BUS_META,
        **kw,
    ),
    "constraints": lambda **kw: constraints_comparison_chart(
        [{"id": 0, "name": "RE_1"}],
        pl.DataFrame({"constraint_id": [0], "stage_id": [0], "lhs_value": [10.0]}),
        pl.DataFrame({"constraint_id": [0], "stage_id": [0], "lhs_value": [9.0]}),
        {},
        **kw,
    ),
    "thermal-generation": lambda **kw: thermal_generation_chart(
        [_row("thermal", "GAS_A", 10, 0, 0, "generation_mw", 300.0, 298.0)],
        pl.DataFrame(),
        **kw,
    ),
}


@pytest.mark.parametrize("chart", _STAGE_CHARTS.values(), ids=_STAGE_CHARTS.keys())
def test_a_stage_chart_marks_a_shortened_study(chart):
    payloads = plotly_payloads(chart(transition=SHORTENED))
    assert payloads
    for _, layout in payloads:
        assert study_end_lines(layout, SHORTENED.study_months) == x_axis_refs(layout)


@pytest.mark.parametrize("chart", _STAGE_CHARTS.values(), ids=_STAGE_CHARTS.keys())
def test_a_stage_chart_is_unchanged_without_a_shortened_study(chart):
    plain = plotly_payloads(chart())
    assert plotly_payloads(chart(transition=None)) == plain
    assert plotly_payloads(chart(transition=POST_ONLY)) == plain
    assert all("shapes" not in layout for _, layout in plain)


def test_the_overview_tab_marks_its_cost_charts():
    charts = stage_chart_payloads(_report_tabs(SHORTENED)["tab-overview"])
    assert [title for title, _ in charts] == [
        "Immediate Cost — NEWAVE COPER vs Novomodelo",
        "Future Cost — NEWAVE CUSTO_FUTURO vs Novomodelo",
        "Thermal Cost — NEWAVE CTERM vs Novomodelo",
        "Other Costs — COPER − CTERM (non-thermal operation)",
    ]
    for _, layout in charts:
        assert study_end_lines(layout, SHORTENED.study_months) == [("x", "y domain")]


def test_the_system_tab_marks_its_stage_charts():
    charts = stage_chart_payloads(_report_tabs(SHORTENED)["tab-system"])
    assert [title for title, _ in charts] == ["CMO by Bus"]
    for _, layout in charts:
        assert study_end_lines(layout, SHORTENED.study_months) == x_axis_refs(layout)


def test_the_hydro_tab_marks_its_stage_charts():
    charts = stage_chart_payloads(_report_tabs(SHORTENED)["tab-hydro"])
    assert [title for title, _ in charts] == [
        "Total Storage (hm³)",
        "Hydro Generation (MW)",
    ]
    for _, layout in charts:
        assert study_end_lines(layout, SHORTENED.study_months) == x_axis_refs(layout)


def test_the_thermal_tab_marks_its_stage_charts():
    charts = stage_chart_payloads(_report_tabs(SHORTENED)["tab-thermal"])
    assert [title for title, _ in charts] == ["Thermal Generation"]
    for _, layout in charts:
        assert study_end_lines(layout, SHORTENED.study_months) == x_axis_refs(layout)


def test_no_chart_changes_without_a_shortened_study():
    plain, post_only = _report_tabs(None), _report_tabs(POST_ONLY)
    assert plain.keys() == post_only.keys()
    for tab, html in plain.items():
        assert plotly_payloads(post_only[tab]) == plotly_payloads(html), tab


def _react_shapes(html: str) -> list[list[dict[str, Any]]]:
    decoder = json.JSONDecoder()
    return [
        decoder.raw_decode(html, match.end())[0]
        for match in re.finditer(r"shapes: ", html)
    ]


_DETAIL_CHARTS: dict[str, Callable[..., str]] = {
    "hydro-detail": lambda **kw: build_hydro_detail_tab(_REPORT_ROWS, **kw),
    "thermal-detail": lambda **kw: build_thermal_detail_tab(_REPORT_ROWS, **kw),
    "productivity": lambda **kw: productivity_per_stage_chart(
        _PER_STAGE_PRODUCTIVITY, **kw
    ),
}


@pytest.mark.parametrize("chart", _DETAIL_CHARTS.values(), ids=_DETAIL_CHARTS.keys())
def test_a_detail_chart_marks_a_shortened_study(chart):
    html = chart(transition=SHORTENED)
    layouts = html.count("xaxis: {title: 'Stage'")
    shapes = _react_shapes(html)
    assert layouts >= 1
    assert layouts == len(shapes) == html.count("annotations: ")
    for s in shapes:
        assert study_end_lines({"shapes": s}, SHORTENED.study_months) == [
            ("x", "y domain")
        ]


@pytest.mark.parametrize("chart", _DETAIL_CHARTS.values(), ids=_DETAIL_CHARTS.keys())
def test_a_detail_chart_is_unchanged_without_a_shortened_study(chart):
    plain = chart()
    assert chart(transition=None) == plain
    assert chart(transition=POST_ONLY) == plain
    assert "shapes: " not in plain


def test_the_detail_tabs_mark_their_charts():
    marked, plain, post_only = (
        _report_tabs(SHORTENED),
        _report_tabs(None),
        _report_tabs(POST_ONLY),
    )
    for tab in ("tab-hydro-detail", "tab-thermal-detail", "tab-productivity"):
        layouts = marked[tab].count("xaxis: {title: 'Stage'")
        assert layouts >= 1, tab
        assert len(_react_shapes(marked[tab])) == layouts, tab
        assert post_only[tab] == plain[tab], tab


_SRC = Path(novomodelo_bridge.__file__).parent
_REPORT_MODULES = [
    *sorted((_SRC / "comparators" / "charts").glob("*.py")),
    _SRC / "comparators" / "report_builder.py",
]
_UNREPORTED_STAGE_CHARTS = frozenset({"system_spillage_energy_chart"})


def _top_level_functions(path: Path) -> list[ast.FunctionDef]:
    """The module's top-level function definitions."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [node for node in tree.body if isinstance(node, ast.FunctionDef)]


def _draws_a_stage_axis(function: ast.FunctionDef) -> bool:
    """Whether the function spells a stage x axis title, in Python or JavaScript."""
    return any(
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and (
            node.value in {"Stage", "Stage (0-based)"} or "title: 'Stage'" in node.value
        )
        for node in ast.walk(function)
    )


def _callee_name(call: ast.Call) -> str | None:
    """The name a call goes through, bare or as an attribute."""
    match call.func:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
    return None


def test_every_stage_chart_takes_the_study_horizon():
    stage_charts = [
        function
        for path in _REPORT_MODULES
        for function in _top_level_functions(path)
        if _draws_a_stage_axis(function)
    ]
    names = {function.name for function in stage_charts}
    assert {"_stage_cost_subplot", "_build_interactive_detail_html"} <= names
    assert [
        function.name
        for function in stage_charts
        if function.name not in _UNREPORTED_STAGE_CHARTS
        and "transition" not in {arg.arg for arg in function.args.kwonlyargs}
    ] == []


def test_every_call_passes_the_study_horizon():
    marked = {
        function.name
        for path in _REPORT_MODULES
        for function in _top_level_functions(path)
        if "transition" in {arg.arg for arg in function.args.kwonlyargs}
    }
    calls = [
        (path, call)
        for path in sorted(_SRC.rglob("*.py"))
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(call, ast.Call) and _callee_name(call) in marked
    ]
    assert "_build_interactive_detail_html" in {_callee_name(c) for _, c in calls}
    assert [
        f"{path.name}, line {call.lineno}: {_callee_name(call)}"
        for path, call in calls
        if "transition" not in {keyword.arg for keyword in call.keywords}
    ] == []


def test_the_report_reads_the_study_horizon_once():
    readers = [
        function.name
        for path in _REPORT_MODULES
        for function in _top_level_functions(path)
        for call in ast.walk(function)
        if isinstance(call, ast.Call) and _callee_name(call) == "compared_horizon_of"
    ]
    assert readers == ["build_comparison_tabs"]


def test_the_unreported_stage_chart_stays_out_of_the_report():
    """A report that calls one of these charts must pass it the study horizon first."""
    callers = [
        f"{path.name}, line {call.lineno}: {_callee_name(call)}"
        for path in sorted(_SRC.rglob("*.py"))
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(call, ast.Call) and _callee_name(call) in _UNREPORTED_STAGE_CHARTS
    ]
    assert callers == []


class TestDetailSeriesGuards:
    """The detail-chart script draws no trace, and no legend entry, for a side
    a plant has no values on."""

    @staticmethod
    def _script() -> str:
        return _build_interactive_detail_html(
            {"1": {"name": "ALPHA", "code": 1}},
            [("generation_mw", "Generation (MW)"), ("spillage_m3s", "Spillage")],
            "hydro",
            "Plant",
            transition=None,
        )

    @pytest.mark.parametrize("series", ["nw", "cb"])
    def test_a_side_is_pushed_only_when_it_has_values(self, series: str) -> None:
        script = self._script()
        push = rf"traces\.push\(\{{x: s, y: {series},"
        guard = rf"if \({series} && {series}\.length > 0\) \{{\s*"

        assert len(re.findall(push, script)) == 2
        assert len(re.findall(guard + push, script)) == 2


def _lone(
    entity_type: str,
    code: int,
    name: str,
    side: Side,
    variable: str,
    values: tuple[float, ...] = (7.0,),
) -> list[SideValue]:
    return [
        SideValue(entity_type, code, name, stage, variable, side, value)
        for stage, value in enumerate(values)
    ]


def _panels(html: str) -> list[tuple[str, list[dict[str, Any]]]]:
    """The ``(title, traces)`` of each panel of the one figure in *html*."""
    [(traces, layout)] = plotly_payloads(html)
    suffixes = sorted(
        (int(match[1] or 1), match[1])
        for key in layout
        if (match := re.fullmatch(r"yaxis(\d*)", key))
    )
    return [
        (
            layout[f"yaxis{suffix}"]["title"]["text"],
            [trace for trace in traces if trace["yaxis"] == f"y{suffix}"],
        )
        for _, suffix in suffixes
    ]


def _assert_each_legend_entry_is_listed_once(html: str) -> None:
    [(traces, _)] = plotly_payloads(html)
    listed = [t["legendgroup"] for t in traces if t["showlegend"]]
    assert sorted(listed) == sorted({t["legendgroup"] for t in traces})


def _band_frame(
    variable: str, entity_ids: tuple[int, ...], stages: int = 1
) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "entity_id": entity_id,
                "stage_id": stage,
                f"{variable}_p10": 1.0,
                f"{variable}_p90": 9.0,
            }
            for entity_id in entity_ids
            for stage in range(stages)
        ]
    )


_PAIRED_LINES = [
    _row("line", "L1", 10, 0, 0, "net_flow_mw", 100.0, 95.0),
    _row("line", "L2", 11, 1, 0, "net_flow_mw", -50.0, -48.0),
]


class TestLineSummaryOneSided:
    """A line only one side has gets its own panel with that side's series."""

    @staticmethod
    def _html(
        results: list[ResultComparison],
        one_sided: list[SideValue],
        *,
        pct: pl.DataFrame | None = None,
        meta: list[dict] | None = None,
    ) -> str:
        return line_summary_chart(results, pct, None, meta or [], one_sided=one_sided)

    def test_a_reference_only_line_takes_the_panel_after_the_paired_ones(self) -> None:
        values = (1.0, 2.0, 3.0)
        lone = _lone("line", 40, "SE-NOVA", REFERENCE, "net_flow_mw", values)

        panels = _panels(
            self._html(
                _PAIRED_LINES,
                lone,
                pct=_band_frame("net_flow_mw", (40,), 3),
                meta=[{"id": 40, "capacity": {"direct_mw": 5, "reverse_mw": 5}}],
            )
        )

        assert [title for title, _ in panels] == [
            "L1",
            "L2",
            "SE-NOVA (only in NEWAVE)",
        ]
        [trace] = panels[2][1]
        assert trace["line"]["color"] == COLOR_NEWAVE
        assert trace["y"] == list(values)

    def test_a_compared_only_line_takes_the_band_mean_and_bounds(self) -> None:
        lone = _lone("line", 41, "NOVA", COMPARED, "net_flow_mw", (7.0, 8.0))

        panels = _panels(
            self._html(
                _PAIRED_LINES,
                lone,
                pct=_band_frame("net_flow_mw", (41,), 2),
                meta=[{"id": 41, "capacity": {"direct_mw": 100, "reverse_mw": 50}}],
            )
        )

        title, traces = panels[2]
        assert title == "NOVA (only in Novomodelo)"
        assert [t["name"] for t in traces] == [
            "Novomodelo P10–P90",
            "Upper bound",
            "Lower bound",
            "Novomodelo Mean",
        ]
        assert traces[1]["y"] == [100.0, 100.0]
        assert traces[2]["y"] == [-50.0, -50.0]
        assert traces[3]["y"] == [7.0, 8.0]

    def test_a_compared_only_line_without_a_capacity_has_no_bounds(self) -> None:
        lone = _lone("line", 41, "NOVA", COMPARED, "net_flow_mw")

        [(_, traces)] = _panels(self._html([], lone))

        assert [t["name"] for t in traces] == ["Novomodelo Mean"]

    def test_lone_panels_go_reference_first_then_by_id(self) -> None:
        lone = [
            *_lone("line", 41, "C41", COMPARED, "net_flow_mw"),
            *_lone("line", 44, "R44", REFERENCE, "net_flow_mw"),
            *_lone("line", 40, "R40", REFERENCE, "net_flow_mw"),
        ]

        panels = _panels(self._html([], lone))

        assert [title for title, _ in panels] == [
            "R40 (only in NEWAVE)",
            "R44 (only in NEWAVE)",
            "C41 (only in Novomodelo)",
        ]

    @pytest.mark.parametrize(
        ("entity_type", "variable"),
        [("line", "exchange_mw"), ("bus", "net_flow_mw")],
    )
    def test_only_net_flow_values_of_lines_get_a_panel(
        self, entity_type: str, variable: str
    ) -> None:
        html = self._html([], _lone(entity_type, 40, "X", REFERENCE, variable))

        assert html == "<p>No line interchange data available.</p>"

    @pytest.mark.parametrize("paired", [[], _PAIRED_LINES], ids=["alone", "paired"])
    def test_each_legend_entry_is_listed_once(
        self, paired: list[ResultComparison]
    ) -> None:
        lone = [
            *_lone("line", 40, "R", REFERENCE, "net_flow_mw"),
            *_lone("line", 41, "C", COMPARED, "net_flow_mw"),
        ]

        html = self._html(
            paired,
            lone,
            pct=_band_frame("net_flow_mw", (0, 1, 41)),
            meta=[{"id": 41, "capacity": {"direct_mw": 100, "reverse_mw": 50}}],
        )

        _assert_each_legend_entry_is_listed_once(html)

    def test_a_line_both_paired_and_one_sided_is_refused(self) -> None:
        paired = [_row("line", "L", 10, 40, 0, "net_flow_mw", 1.0, 1.0)]
        lone = _lone("line", 40, "L", REFERENCE, "net_flow_mw")

        with pytest.raises(ValueError, match="line 40 is both paired and on one side"):
            self._html(paired, lone)

    def test_a_line_name_cannot_add_markup_to_the_page(self) -> None:
        name = '<b>A & "B"</b>'

        html = self._html([], _lone("line", 40, name, REFERENCE, "net_flow_mw"))

        assert "<b>" not in html
        assert [title for title, _ in _panels(html)] == [f"{name} (only in NEWAVE)"]


def _bus_rows(
    *buses: tuple[str, int], variable: str = "spot_price"
) -> list[ResultComparison]:
    return [
        _row("bus", name, novomodelo_id + 1, novomodelo_id, 0, variable, 10.0, 11.0)
        for name, novomodelo_id in buses
    ]


_THREE_SUBMARKETS = (("SUDESTE", 10), ("SUL", 11), ("NORDESTE", 12))


class TestSystemPerBusOneSided:
    """A bus only one side has takes its submarket's panel when its name stands
    for that bus alone."""

    @staticmethod
    def _html(
        results: list[ResultComparison],
        one_sided: list[SideValue],
        *,
        variable: str = "spot_price",
    ) -> str:
        return system_per_bus_chart(
            results,
            variable,
            "By Bus",
            _band_frame(variable, (3, 10, 11, 12)),
            one_sided=one_sided,
        )

    def test_a_compared_only_bus_takes_its_submarket_panel(self) -> None:
        lone = _lone("bus", 3, "Norte", COMPARED, "spot_price")

        panels = _panels(self._html(_bus_rows(*_THREE_SUBMARKETS), lone))

        assert len(panels) == 4
        title, traces = panels[3]
        assert title == "NORTE (only in Novomodelo)"
        assert [t["name"] for t in traces] == ["Novomodelo P10–P90", "Novomodelo Mean"]
        assert traces[1]["y"] == [7.0]

    def test_a_reference_only_bus_has_its_series_alone_and_no_band(self) -> None:
        lone = _lone("bus", 3, "SUDESTE", REFERENCE, "spot_price")

        html = self._html(_bus_rows(("SUL", 11)), lone)

        panels = _panels(html)
        assert [title for title, _ in panels] == ["SUDESTE (only in NEWAVE)", "SUL"]
        [trace] = panels[0][1]
        assert trace["line"]["color"] == COLOR_NEWAVE
        assert trace["y"] == [7.0]
        _assert_each_legend_entry_is_listed_once(html)

    def test_lone_buses_alone_draw_the_chart_with_one_legend_entry_each(self) -> None:
        lone = [
            *_lone("bus", 3, "SUDESTE", REFERENCE, "spot_price"),
            *_lone("bus", 10, "SUL", COMPARED, "spot_price"),
            *_lone("bus", 11, "NORTE", COMPARED, "spot_price"),
        ]

        html = self._html([], lone)

        assert [title for title, _ in _panels(html)] == [
            "SUDESTE (only in NEWAVE)",
            "SUL (only in Novomodelo)",
            "NORTE (only in Novomodelo)",
        ]
        _assert_each_legend_entry_is_listed_once(html)

    @pytest.mark.parametrize("name", ["FC", "SUL"], ids=["no-submarket", "paired-name"])
    def test_a_lone_bus_without_a_free_submarket_gets_no_panel(self, name: str) -> None:
        lone = _lone("bus", 9, name, COMPARED, "spot_price", (555.0,))

        panels = _panels(self._html(_bus_rows(*_THREE_SUBMARKETS), lone))

        assert [title for title, _ in panels] == ["SUDESTE", "SUL", "NORDESTE"]
        assert all(555.0 not in t["y"] for _, traces in panels for t in traces)

    @pytest.mark.parametrize(
        ("first_side", "first_variable"),
        [
            (REFERENCE, "spot_price"),
            (COMPARED, "spot_price"),
            (REFERENCE, "net_import_mw"),
        ],
        ids=["renumbered", "same-side", "other-chart-variable"],
    )
    def test_two_lone_buses_with_one_name_get_no_panel(
        self, first_side: Side, first_variable: str
    ) -> None:
        lone = [
            *_lone("bus", 1, "SUDESTE", first_side, first_variable, (111.0,)),
            *_lone("bus", 5, "Sudeste", COMPARED, "spot_price", (555.0,)),
        ]
        paired = _bus_rows(("SUL", 11), ("NORDESTE", 12), ("NORTE", 3))

        panels = _panels(self._html(paired, lone))

        assert [title for title, _ in panels] == ["SUL", "NORDESTE", "NORTE"]
        assert all(
            value not in t["y"]
            for _, traces in panels
            for t in traces
            for value in (111.0, 555.0)
        )

    def test_a_value_of_another_variable_gets_no_panel(self) -> None:
        lone = _lone("bus", 3, "NORTE", COMPARED, "net_import_mw")

        panels = _panels(self._html(_bus_rows(("SUL", 11)), lone))

        assert [title for title, _ in panels] == ["SUL"]

    def test_a_value_of_a_variant_of_the_variable_gets_a_panel(self) -> None:
        lone = _lone("bus", 3, "NORTE", COMPARED, SHARED_PLANT_NET_IMPORT)
        paired = _bus_rows(("SUL", 11), variable="net_import_mw")

        panels = _panels(self._html(paired, lone, variable="net_import_mw"))

        assert [title for title, _ in panels] == ["SUL", "NORTE (only in Novomodelo)"]


class TestOneSidedBusTable:
    """The buses only one side has are listed whether or not they have a panel."""

    def test_no_bus_gives_no_table(self) -> None:
        assert one_sided_bus_table([]) == ""

    def test_rows_go_reference_first_then_by_code_without_a_click(self) -> None:
        html = one_sided_bus_table(
            [(5, "B", COMPARED), (7, "C", REFERENCE), (2, "A", REFERENCE)]
        )

        assert re.findall(r'<td class="cb-num">(\d+)</td>', html) == ["2", "7", "5"]
        assert html.count("Only in NEWAVE") == 2
        assert html.count("Only in Novomodelo") == 1
        assert "onclick" not in html

    def test_a_name_is_escaped(self) -> None:
        html = one_sided_bus_table([(1, '<b>A & "B"</b>', REFERENCE)])

        assert "&lt;b&gt;A &amp; &quot;B&quot;&lt;/b&gt;" in html
        assert "<b>" not in html

    @staticmethod
    def _tabs(one_sided: list[SideValue]) -> dict[str, str]:
        rows = _bus_rows(("SUL", 11))
        dataset = build_results_dataset(
            rows, PercentileData(), 0.05, one_sided=one_sided
        )
        return build_comparison_tabs(dataset)

    def test_the_report_lists_each_lone_bus_once_and_draws_lone_lines(self) -> None:
        tabs = self._tabs(
            [
                *_lone("bus", 5, "SUDESTE", COMPARED, "spot_price", (1.0, 2.0)),
                *_lone("bus", 1, "SUDESTE", REFERENCE, "spot_price", (1.0, 2.0)),
                *_lone("bus", 4, "NORTE", COMPARED, "net_import_mw"),
                *_lone("line", 40, "SE-NOVA", REFERENCE, "net_flow_mw"),
            ]
        )

        system = tabs["tab-system"]
        table = system[system.index('id="system-one-sided"') :]
        assert re.findall(
            r'<td class="cb-num">(\d+)</td><td class="cb-cat">(\w+)</td>'
            r'<td class="cb-cat">([^<]+)</td>',
            table,
        ) == [
            ("1", "SUDESTE", "Only in NEWAVE"),
            ("4", "NORTE", "Only in Novomodelo"),
            ("5", "SUDESTE", "Only in Novomodelo"),
        ]
        assert "Plotly.newPlot(" not in table
        assert [title for title, _ in _panels(tabs["tab-network"])] == [
            "SE-NOVA (only in NEWAVE)"
        ]

    def test_a_report_without_lone_buses_has_no_table(self) -> None:
        assert "system-one-sided" not in self._tabs([])["tab-system"]
