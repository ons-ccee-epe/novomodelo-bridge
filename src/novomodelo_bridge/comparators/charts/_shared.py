"""Cross-subject chart render helpers: layer 0 of the ``charts`` package.

Imports no sibling subject submodule, so every subject can depend on this
module without risking a cycle.
"""

from __future__ import annotations

from itertools import groupby
from typing import TYPE_CHECKING, Any

import polars as pl

from novomodelo_bridge.comparators import analyze
from novomodelo_bridge.comparators.charts.names import SOURCE_MODEL_NAMES, ChartNames
from novomodelo_bridge.comparators.code_alignment import COMPARED, REFERENCE
from novomodelo_bridge.comparators.html_report import (
    COLOR_NEWAVE,
    COLOR_NOVOMODELO,
)
from novomodelo_bridge.comparators.model import ResultComparison
from novomodelo_bridge.core import agreement
from novomodelo_bridge.core.compared_horizon import ComparedHorizon, month_label
from novomodelo_bridge.ui.html.document import (
    escape_attr,
    escape_text,
    json_for_script,
)
from novomodelo_bridge.ui.html.plotly import LEGEND_DEFAULTS as _LEGEND
from novomodelo_bridge.ui.html.plotly import MARGIN_DEFAULTS as _MARGIN
from novomodelo_bridge.ui.theme import BAND_FILL, BAND_LINE, TRANSITION_LINE_COLOR

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from novomodelo_bridge.comparators.code_alignment import Side
    from novomodelo_bridge.comparators.model import SideValue

_BAND_FILL = BAND_FILL
_BAND_LINE = BAND_LINE

#: The caption note of a table that has a row of a plant only one side has.
_ONE_SIDED_CAPTION_NOTE = (
    ' <span class="cb-caption-note">A dash is a value the plant does not have '
    "because only one side has the plant; hover it to see which.</span>"
)


def _x_axis_suffixes(layout: dict) -> list[str]:
    numbered = []
    for key in layout:
        if key == "xaxis":
            numbered.append((1, ""))
        elif key.startswith("xaxis") and key[5:].isdigit():
            numbered.append((int(key[5:]), key[5:]))
    return [s for _, s in sorted(numbered)] or [""]


def mark_transition(
    layout: dict,
    transition: ComparedHorizon | None,
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
) -> None:
    """Mark where a shortened study ends on every x axis of *layout*, in place."""
    if transition is None or not transition.is_shortened:
        return
    x = transition.study_months - 0.5
    suffixes = _x_axis_suffixes(layout)
    shapes = layout.setdefault("shapes", [])
    for s in suffixes:
        shapes.append(
            {
                "type": "line",
                "xref": f"x{s}",
                "yref": f"y{s} domain",
                "x0": x,
                "x1": x,
                "y0": 0,
                "y1": 1,
                "line": {"color": TRANSITION_LINE_COLOR, "width": 1.5, "dash": "dot"},
            }
        )
    s = suffixes[0]
    layout.setdefault("annotations", []).append(
        {
            "xref": f"x{s}",
            "yref": f"y{s} domain",
            "x": x,
            "y": 1,
            "xanchor": (
                "right"
                if transition.study_months >= transition.post_study_months
                else "left"
            ),
            "yanchor": "top",
            "text": f"{names.candidate} study ends",
            "showarrow": False,
            "font": {"color": TRANSITION_LINE_COLOR, "size": 11},
            "bgcolor": "rgba(255, 255, 255, 0.8)",
            "hovertext": (
                f"The {names.candidate} study ends before "
                f"{month_label(transition.transition_month)} "
                f"(stage {transition.study_months}); the deck's study ends in "
                f"{month_label(transition.deck_study_end_month)}."
            ),
        }
    )


#: The four real Brazilian submarket buses, for a clean 2x2 facet grid. Shared
#: by ``compare newave`` and ``compare decomp``, whose decks name the same
#: submarkets differently: NEWAVE uses the full names (``SUDESTE``/``SUL``/
#: ``NORDESTE``/``NORTE``), DECOMP the short codes (``SE``/``NE``/``S``/``N``).
#: Both naming conventions are listed — a report only ever carries one — so
#: filtering ``[b for b in _REAL_SUBMARKET_ORDER if b in buses]`` keeps NEWAVE's
#: historical order for a NEWAVE report and yields SE, NE, S, N for a DECOMP one.
#: Any bus NOT listed here — the fictitious transhipment nodes (``FC``/``IV``,
#: NEWAVE ``NOFICT*``) and any unnamed phantom — is excluded, never faceted.
_REAL_SUBMARKET_ORDER: list[str] = [
    # NEWAVE full names, in NEWAVE's historical facet order (unchanged).
    "SUDESTE",
    "SUL",
    "NORDESTE",
    "NORTE",
    # DECOMP short codes, ordered SE, NE, S, N (Sudeste, Nordeste, Sul, Norte).
    "SE",
    "NE",
    "S",
    "N",
]


def band_polygon(
    stages: Sequence[int],
    p10: Sequence[float | None],
    p90: Sequence[float | None],
) -> dict[str, list[float | None]]:
    """The ``x`` and ``y`` of a ``toself`` band: one closed shape per run of
    stages with values, so a stage without them gets no band."""
    x: list[float | None] = []
    y: list[float | None] = []
    points = zip(stages, p10, p90, strict=True)
    for has_values, group in groupby(points, lambda point: None not in point):
        if not has_values:
            continue
        run = list(group)
        if x:
            x.append(None)
            y.append(None)
        x += [stage for stage, _, _ in run + run[::-1]]
        y += [high for _, _, high in run] + [low for _, low, _ in run[::-1]]
    return {"x": x, "y": y}


def _aggregate_percentile_traces(
    pct_df: pl.DataFrame | None,
    variable: str,
    stages: list[int],
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
) -> list[dict]:
    """Build p10-p90 band + p10/p90 line traces from aggregate percentiles.

    Sums the percentiles of every entity of the frame per stage (aggregate view).
    """
    # No band when the percentile frame is missing/empty or lacks the variable's
    # p10/p90 columns. Empty ``stages`` is not such a case — it still yields
    # (empty) band traces, so the check is on the band source, not the returned
    # lists.
    if pct_df is None or pct_df.is_empty():
        return []
    if (
        f"{variable}_p10" not in pct_df.columns
        or f"{variable}_p90" not in pct_df.columns
    ):
        return []

    p10, p90 = analyze.aggregate_percentile_band(pct_df, variable, stages)

    return [
        {
            **band_polygon(stages, p10, p90),
            "fill": "toself",
            "fillcolor": _BAND_FILL,
            "line": {"color": _BAND_LINE},
            "name": f"{names.candidate} P10–P90",
            "type": "scatter",
            "legendgroup": "band",
            "showlegend": True,
            # Wrap-around polygon — skip hover so the cursor's x-position
            # picks up the meaningful p10/p90 line traces instead of the
            # band's literal name.
            "hoverinfo": "skip",
        },
        {
            "x": stages,
            "y": p10,
            "name": f"{names.candidate} P10",
            "type": "scatter",
            "mode": "lines",
            "line": {"color": COLOR_NOVOMODELO, "width": 1, "dash": "dot"},
            "legendgroup": "band",
            "showlegend": False,
        },
        {
            "x": stages,
            "y": p90,
            "name": f"{names.candidate} P90",
            "type": "scatter",
            "mode": "lines",
            "line": {"color": COLOR_NOVOMODELO, "width": 1, "dash": "dot"},
            "legendgroup": "band",
            "showlegend": False,
        },
    ]


def side_line(
    stages: Sequence[int], by_stage: Mapping[int, float], name: str, color: str
) -> list[dict]:
    """One side's mean line over *stages*, or no trace when the side has no value;
    a stage it has no value at is a gap."""
    if not by_stage:
        return []
    return [
        {
            "x": stages,
            "y": [by_stage.get(s) for s in stages],
            "name": name,
            "type": "scatter",
            "mode": "lines",
            "line": {"color": color, "width": 2},
        }
    ]


def show_each_legend_group_once(traces: Sequence[dict]) -> None:
    """Show each legend group on its first trace only, for facets where no one
    panel holds every series."""
    listed: set[str] = set()
    for trace in traces:
        trace["showlegend"] = trace["legendgroup"] not in listed
        listed.add(trace["legendgroup"])


def _enrich_with_percentiles(
    js_plants: dict[str, dict],
    variables: list[tuple[str, str]],
    pct_df: pl.DataFrame | None,
    novomodelo_id_key: str = "novomodelo_id",
) -> None:
    """Add p10/p90 arrays to each plant entry from percentile data.

    The in-place ``js_plants`` mutation lives here; the per-plant numeric
    extraction (the rounded p10/p90 arrays, each aligned to its variable's own
    stage axis) is delegated to :func:`analyze.plant_percentile_arrays`, which
    filters ``pct_df`` ONCE per plant and reuses that subframe across every
    variable.
    """
    if pct_df is None or pct_df.is_empty():
        return

    for _pid, entry in js_plants.items():
        cid = entry.get(novomodelo_id_key)
        if cid is None:
            continue
        var_stages = [
            (var_key, var_label, entry.get(f"{var_key}_stages", []))
            for var_key, var_label in variables
        ]
        entry.update(analyze.plant_percentile_arrays(pct_df, var_stages, cid))


#: Sorts a gap table by the clicked header and opens a plant's charts when its
#: row is clicked, by selecting it in the tab's ``{prefix}-select``.
_GAP_TABLE_JS = """
function gapTableSort(th) {
    var table = th.closest('table');
    var body = table.tBodies[table.tBodies.length - 1];
    var column = th.cellIndex;
    var descending = column > 0 && th.dataset.sort !== 'desc';
    if (column === 0) { descending = th.dataset.sort === 'asc'; }
    Array.prototype.forEach.call(th.parentNode.cells, function (cell) {
        delete cell.dataset.sort;
    });
    th.dataset.sort = descending ? 'desc' : 'asc';
    var rows = Array.prototype.slice.call(body.rows);
    rows.sort(function (a, b) {
        var x = a.cells[column], y = b.cells[column];
        var order = column === 0
            ? x.textContent.localeCompare(y.textContent)
            : parseFloat(x.dataset.gap) - parseFloat(y.dataset.gap);
        return descending ? -order : order;
    });
    rows.forEach(function (row) { body.appendChild(row); });
}
function gapTableOpen(row) {
    var select = document.getElementById(row.closest('table').dataset.prefix + '-select');
    if (!select) { return; }
    select.value = row.dataset.plant;
    select.dispatchEvent(new Event('change'));
    select.scrollIntoView({behavior: 'smooth', block: 'start'});
}
"""


def missing_side_cell(side_label: str, css_class: str = "cb-num") -> str:
    """A table cell for a value that *side_label*, which lacks the plant, would hold."""
    title = escape_attr(f"Not in {side_label}")
    return f'<td class="{css_class}" title="{title}" aria-label="{title}">—</td>'


def _absent_side_label(
    side: str | None, reference_label: str, names: ChartNames
) -> str | None:
    """The label of the side a row's plant lacks, ``None`` for a paired row.

    *side* is the side that has the plant.

    Raises:
        ValueError: *side* is neither ``None`` nor a side.
    """
    if side is None:
        return None
    if side == REFERENCE:
        return names.candidate
    if side == COMPARED:
        return reference_label
    raise ValueError(f"unknown side {side!r}")


def _gap_cell(value: float | None, present: bool, tolerance: float) -> str:
    if not present:
        return '<td class="cb-num" data-gap="-1">—</td>'
    band = agreement.band(value, tolerance)
    sort_key = "Infinity" if value is None else f"{value:.6g}"
    return (
        f'<td class="cb-num gap-{band.value}" data-gap="{sort_key}" '
        f'title="{band.value}">{agreement.format_gap(value)}</td>'
    )


def _plant_gap_table(
    results: list[ResultComparison],
    entity_type: str,
    variables: list[tuple[str, str]],
    prefix: str,
    tolerance: float,
    reference_label: str = "NEWAVE",
    note: str | None = None,
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
) -> str:
    """Per-plant gap table: one row per plant, one column per variable.

    Each cell is the plant's gap over stages (see
    :class:`~novomodelo_bridge.comparators.analyze.PlantGaps`), tinted by
    its band; an "All plants" row pools every plant. Plants come largest gap
    first, a header click sorts by that column, and a row click opens the
    plant in the ``{prefix}-select`` charts below. *note* is appended to the
    caption.
    """
    gaps = analyze.plant_gaps(results, entity_type, variables)
    if not gaps.plants:
        return ""
    shown = [(key, label) for key, label in variables if key in gaps.totals]

    header = '<th class="cb-cat" onclick="gapTableSort(this)">Plant</th>' + "".join(
        f'<th class="cb-num" onclick="gapTableSort(this)">{escape_text(label)}</th>'
        for _, label in shown
    )
    total = '<tr class="cb-total"><td class="cb-cat">All plants</td>' + "".join(
        _gap_cell(gaps.totals[key], True, tolerance) for key, _ in shown
    )
    rows: list[str] = []
    for name, code in gaps.plants:
        cells = "".join(
            _gap_cell(
                gaps.by_plant.get((name, code, key)),
                (name, code, key) in gaps.by_plant,
                tolerance,
            )
            for key, _ in shown
        )
        rows.append(
            f'<tr class="gap-row" data-plant="{escape_attr(f"{code}_{name}")}" '
            'tabindex="0" onclick="gapTableOpen(this)" '
            "onkeydown=\"if (event.key === 'Enter') gapTableOpen(this)\">"
            f'<td class="cb-cat">{escape_text(name)}</td>{cells}</tr>'
        )

    group = "Hydro" if entity_type == "hydro" else "Thermal"
    bands = (
        f"close up to {agreement.format_gap(tolerance)}, far beyond "
        f"{agreement.format_gap(agreement.FAR_FACTOR * tolerance)}; click a plant "
        "to open its charts"
    )
    caption_note = bands if note is None else f"{note}. {bands[0].upper()}{bands[1:]}"
    return (
        '<div class="gap-scroll">'
        f'<table class="cost-breakdown-table gap-table" data-prefix="{prefix}">'
        f"<caption>{group} plants: gap over stages, "
        f"Σ|{names.candidate} − {reference_label}| / Σ|{reference_label}|, "
        f"Σ|{reference_label}| no smaller than the mean plant's"
        f' <span class="cb-caption-note">— {escape_text(caption_note)}</span>'
        "</caption>"
        f"<thead><tr>{header}</tr></thead>"
        f'<tbody class="gap-total">{total}</tr></tbody>'
        "<tbody>" + "".join(rows) + "</tbody>"
        f"</table></div><script>{_GAP_TABLE_JS}</script>"
    )


def one_sided_plant_table(
    plants: Sequence[tuple[int, str, Side]],
    entity_type: str,
    prefix: str,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
) -> str:
    """Table of the ``(code, name, side)`` plants only one side has, ``""`` with
    none. A row click opens the plant in the ``{prefix}-select`` charts through
    ``gapTableOpen``, which the caller's page must define.
    """
    if not plants:
        return ""
    group = "Hydro" if entity_type == "hydro" else "Thermal"
    only_in = {
        REFERENCE: escape_text(f"Only in {reference_label}"),
        COMPARED: escape_text(f"Only in {names.candidate}"),
    }
    rows = "".join(
        f'<tr class="gap-row" data-plant="{escape_attr(f"{code}_{name}")}" '
        'tabindex="0" onclick="gapTableOpen(this)" '
        "onkeydown=\"if (event.key === 'Enter') gapTableOpen(this)\">"
        f'<td class="cb-cat">{group}</td><td class="cb-num">{code}</td>'
        f'<td class="cb-cat">{escape_text(name)}</td>'
        f'<td class="cb-cat">{only_in[side]}</td></tr>'
        for code, name, side in sorted(plants, key=lambda p: (p[2] != REFERENCE, p[0]))
    )
    return (
        '<div class="gap-scroll">'
        '<table class="cost-breakdown-table gap-table one-sided-table" '
        f'id="{prefix}-one-sided" data-prefix="{prefix}">'
        f"<caption>{group} plants on one side only"
        ' <span class="cb-caption-note">— shown without comparison and left out '
        "of the verdict; click a plant to open its charts</span></caption>"
        '<thead><tr><th class="cb-cat">Type</th><th class="cb-num">Code</th>'
        '<th class="cb-cat">Name</th><th class="cb-cat">Side</th></tr></thead>'
        f"<tbody>{rows}</tbody></table></div>"
    )


def lone_option_groups(
    lone: Iterable[tuple[str, str, int, Side]],
    reference_label: str,
    compared_label: str,
) -> str:
    """The ``Only in <side>`` option groups of a plant ``<select>``, for the
    ``(value, name, code, side)`` of each plant only one side has, ordered by
    code; empty without one.
    """
    ordered = sorted(lone, key=lambda entry: entry[2])
    groups: list[str] = []
    for side, side_label in ((REFERENCE, reference_label), (COMPARED, compared_label)):
        suffix = escape_text(f"only in {side_label}")
        options = "".join(
            f'<option value="{escape_attr(value)}">{escape_text(name)} '
            f"({code}) - {suffix}</option>"
            for value, name, code, held in ordered
            if held == side
        )
        if options:
            group = escape_attr(f"Only in {side_label}")
            groups.append(f'<optgroup label="{group}">{options}</optgroup>')
    return "".join(groups)


def one_sided_plants(
    one_sided: Sequence[SideValue],
    entity_type: str,
    paired_codes: Collection[int],
) -> dict[tuple[int, str, Side], dict[str, dict[int, float]]]:
    """The values by variable and stage of each ``(code, name, side)`` of
    *entity_type* in *one_sided*."""
    plants: dict[tuple[int, str, Side], dict[str, dict[int, float]]] = {}
    for v in one_sided:
        if v.entity_type != entity_type:
            continue
        if v.entity_id in paired_codes:
            msg = f"{entity_type} {v.entity_id} is both paired and on one side"
            raise ValueError(msg)
        by_variable = plants.setdefault((v.entity_id, v.entity_name, v.side), {})
        by_variable.setdefault(v.variable, {})[v.stage] = v.value
    return plants


def one_sided_entry(
    code: int,
    name: str,
    side: Side,
    values: Mapping[str, Mapping[int, float]],
    variables: list[tuple[str, str]],
) -> dict[str, Any]:
    """The detail-widget entry of a plant only *side* has: that side's series
    alone, and no id in the case (``novomodelo_id`` -1) for a reference plant."""
    present, absent = ("nw", "cb") if side == REFERENCE else ("cb", "nw")
    entry: dict[str, Any] = {
        "name": name,
        "code": code,
        "novomodelo_id": code if side == COMPARED else -1,
        "side": side,
    }
    for var_key, _var_label in variables:
        stage_data = values.get(var_key, {})
        stages = sorted(stage_data)
        entry[f"{var_key}_stages"] = stages
        entry[f"{var_key}_{present}"] = [stage_data[s] for s in stages]
        entry[f"{var_key}_{absent}"] = []
    return entry


def _build_interactive_detail_html(
    js_plants: dict[str, dict],
    variables: list[tuple[str, str]],
    prefix: str,
    label: str,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None,
    optional: frozenset[str] = frozenset(),
) -> str:
    """Build the HTML/JS for interactive per-plant detail charts.

    *transition* marks a shortened study's end on every chart. A variable in
    *optional* has its chart cleared for a plant with no stage of it. A plant
    with a ``side`` key is one only that side has: it is listed by code in the
    side's option group, after the other plants. When there is such a plant, a
    chart with no trace for the picked plant is hidden with its card.
    """
    data_json = json_for_script(js_plants)
    marks: dict[str, Any] = {}
    mark_transition(marks, transition, names=names)
    mark_js = "".join(
        f"{key}: {json_for_script(value)}, " for key, value in marks.items()
    )

    # Build chart divs.
    chart_divs: list[str] = []
    for var_key, var_label in variables:
        div_id = f"{prefix}-chart-{var_key.replace('_', '-')}"
        chart_divs.append(
            f'<div class="chart-card">'
            f'<div id="{div_id}" style="width:100%;height:350px;"></div>'
            f"</div>"
        )

    n_vars = len(variables)
    grid_class = "chart-grid" if n_vars > 1 else "chart-grid-single"
    charts_html = f'<div class="{grid_class}">{"".join(chart_divs)}</div>'

    # Build option list sorted by name.
    options: list[str] = []
    for pid, entry in sorted(js_plants.items(), key=lambda x: x[1]["name"]):
        if "side" in entry:
            continue
        name = entry["name"]
        code = entry["code"]
        options.append(f'<option value="{pid}">{name} ({code})</option>')

    lone = [
        (pid, entry["name"], entry["code"], entry["side"])
        for pid, entry in js_plants.items()
        if "side" in entry
    ]
    options.append(lone_option_groups(lone, reference_label, names.candidate))
    held = {side for *_, side in lone}
    side_notes = {
        side: f"<span>Only in {escape_text(side_label)}: shown without comparison</span>"
        for side, side_label in (
            (REFERENCE, reference_label),
            (COMPARED, names.candidate),
        )
        if side in held
    }
    info_js = "'<span>Code: ' + d.code + '</span>'"
    if side_notes:
        info_js = f"d.side ? {json_for_script(side_notes)}[d.side] : {info_js}"

    # JS to update charts on selection (with optional p10/p90 bands).
    update_calls: list[str] = []
    for var_key, var_label in variables:
        div_id = f"{prefix}-chart-{var_key.replace('_', '-')}"
        purge_js = (
            f"\n            if (!s.length) {{ Plotly.purge('{div_id}'); return; }}"
            if var_key in optional and not side_notes
            else ""
        )
        hide_js = (
            f"""
            var card = document.getElementById('{div_id}').parentNode;
            card.style.display = traces.length ? '' : 'none';
            if (!traces.length) {{ Plotly.purge('{div_id}'); return; }}"""
            if side_notes
            else ""
        )
        update_calls.append(f"""
        (function() {{
            var s = d['{var_key}_stages'] || [];
            var nw = d['{var_key}_nw'] || [];
            var cb = d['{var_key}_cb'] || [];{purge_js}
            var p10 = d['{var_key}_p10'] || null;
            var p90 = d['{var_key}_p90'] || null;
            var traces = [];
            if (p10 && p90 && p10.length > 0) {{
                traces.push({{
                    x: s.concat(s.slice().reverse()),
                    y: p90.concat(p10.slice().reverse()),
                    fill: 'toself',
                    fillcolor: '{_BAND_FILL}',
                    line: {{color: '{_BAND_LINE}'}},
                    name: '{names.candidate} P10\u2013P90',
                    type: 'scatter',
                    legendgroup: 'band',
                    showlegend: true,
                    // Skip hover on the wrap-around polygon \u2014 its y values
                    // are the reversed-p10 closing edge and have no
                    // meaning at the cursor x.  Real values come from
                    // the visible p10 / p90 line traces below.
                    hoverinfo: 'skip'
                }});
                traces.push({{
                    x: s, y: p10,
                    name: '{names.candidate} P10', type: 'scatter', mode: 'lines',
                    line: {{color: '{COLOR_NOVOMODELO}', width: 1, dash: 'dot'}},
                    legendgroup: 'band', showlegend: false
                }});
                traces.push({{
                    x: s, y: p90,
                    name: '{names.candidate} P90', type: 'scatter', mode: 'lines',
                    line: {{color: '{COLOR_NOVOMODELO}', width: 1, dash: 'dot'}},
                    legendgroup: 'band', showlegend: false
                }});
            }}
            if (nw && nw.length > 0) {{
                traces.push({{x: s, y: nw, name: '{reference_label}', type: 'scatter',
                    mode: 'lines', line: {{color: '{COLOR_NEWAVE}', width: 2}}}});
            }}
            if (cb && cb.length > 0) {{
                traces.push({{x: s, y: cb, name: '{names.candidate} Mean', type: 'scatter',
                    mode: 'lines', line: {{color: '{COLOR_NOVOMODELO}', width: 2}}}});
            }}
            // Plant bounds, null at a stage where the side is unbounded.
            // Rendered in a muted grey so they sit behind the comparison
            // traces without competing for attention.  ``connectgaps:false``
            // leaves a gap in the dashed line at an unbounded stage.
            var bMin = d['{var_key}_bound_min'];
            if (bMin && bMin.length > 0) {{
                traces.push({{x: s, y: bMin, name: 'Lower bound',
                    type: 'scatter', mode: 'lines', connectgaps: false,
                    line: {{color: '#888', width: 1.2, dash: 'dash'}}}});
            }}
            var bMax = d['{var_key}_bound_max'];
            if (bMax && bMax.length > 0) {{
                traces.push({{x: s, y: bMax, name: 'Upper bound',
                    type: 'scatter', mode: 'lines', connectgaps: false,
                    line: {{color: '#888', width: 1.2, dash: 'dash'}}}});
            }}{hide_js}
            Plotly.react('{div_id}', traces, {{
                title: d.name + ' \u2014 {var_label}',
                xaxis: {{title: 'Stage', automargin: true}},
                yaxis: {{title: '{var_label}'}},
                legend: {json_for_script(_LEGEND)},
                margin: {json_for_script(_MARGIN)},
                template: 'plotly_white',
                hovermode: 'x unified',
                {mark_js}height: 350
            }}, {{responsive: true}});
        }})();""")

    js = f"""
    var {prefix}Data = {data_json};
    function update{prefix.title()}Charts() {{
        var sel = document.getElementById('{prefix}-select');
        var pid = sel.value;
        var d = {prefix}Data[pid];
        if (!d) return;
        document.getElementById('{prefix}-info').innerHTML =
            {info_js};
        {"".join(update_calls)}
    }}
    document.addEventListener('DOMContentLoaded', function() {{
        var sel = document.getElementById('{prefix}-select');
        if (sel && sel.options.length > 0) {{
            update{prefix.title()}Charts();
        }}
    }});
    """

    return f"""
    <div class="plant-selector">
        <label for="{prefix}-select">{label}:</label>
        <select id="{prefix}-select"
                onchange="update{prefix.title()}Charts()">
            {"".join(options)}
        </select>
        <div class="plant-info" id="{prefix}-info"></div>
    </div>
    {charts_html}
    <script>{js}</script>
    """
