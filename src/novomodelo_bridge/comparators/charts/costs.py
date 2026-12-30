"""Cost-breakdown chart/table and per-stage cost subplots.

Depends on ``charts._shared`` only for the study-end marker; otherwise external
deps only -- ``analyze`` for the per-row Δ/Δ% arithmetic, ``cost_categories``
for the component names and the aggregate-column exclusion set, and ``ui.theme``
for the component colours.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import polars as pl

from novomodelo_bridge.comparators import analyze
from novomodelo_bridge.comparators.charts._shared import mark_transition
from novomodelo_bridge.comparators.charts.names import SOURCE_MODEL_NAMES, ChartNames
from novomodelo_bridge.comparators.html_report import (
    COLOR_NOVOMODELO,
    COLOR_REFERENCE,
)
from novomodelo_bridge.core.compared_horizon import ComparedHorizon
from novomodelo_bridge.novomodelo.cost_categories import (
    AGGREGATE_COST_COLUMNS,
    COST_CATEGORIES,
    VIOLATIONS,
)
from novomodelo_bridge.ui.html.document import escape_text
from novomodelo_bridge.ui.html.plotly import plotly_div as _plotly_div
from novomodelo_bridge.ui.theme import COST_COMPONENT_COLORS

#: The reference-side labels each Novomodelo cost component compares with, keyed
#: by the component names of :data:`COST_CATEGORIES`: the source-model ``parcela``
#: labels (pmo.dat ``custo_operacao_series_simuladas`` or the DECOMP cost report),
#: or, for a component neither source model reports, the Novomodelo cost column
#: name a Novomodelo reference carries.
_SOURCE_PARCELS: dict[str, list[str]] = {
    # The thermal cost as the source model reports it, with any GNL fuel in it.
    # Novomodelo books GNL fuel on its anticipated column when it is committed,
    # so its side sums both columns.
    "Thermal": ["GERACAO TERMICA"],
    # DECOMP's import/export contract parcels; NEWAVE reports none.
    "Contract": ["CONTRATOS"],
    "Deficit": ["DEFICIT"],
    "Energy Excess": ["EXCESSO ENERGIA"],
    "Outflow Min": ["VIOLACAO VZMIN"],
    "Outflow Max": ["VIOL. DEFL. MAXIMA"],
    "Turbining Bounds": ["VIOL. TURB. MINIMO", "VIOL. TURB. MAXIMO"],
    "Generation Bounds": ["VIOLACAO GHMIN", "VIOLACAO GHMINU"],
    # Neither source model reports this component. The label is the Novomodelo
    # cost column name, for a comparison whose reference is itself a Novomodelo
    # run.
    "Storage Bounds": ["storage_violation_cost"],
    "Filling Target": ["VIOLACAO EVMIN"],
    "Evaporation": ["VIOL. EVAP. UHE"],
    "Water Withdrawal": ["VIOLACAO RETIRADA"],
    "FPHA Planes": ["VIOLACAO FPHA"],
    # Novomodelo-only, as Storage Bounds above.
    "Inflow Penalty": ["inflow_penalty_cost"],
    # The source model reports the risk-aversion curve and surface (CAR/SAR),
    # electric (RESTELETRICA), interchange-group (INTERC. MIN.), hydraulic
    # (RHQ/RHV) and piecewise-linear (RLPP) restriction violations as separate
    # parcelas, but novomodelo-bridge converts them all into Novomodelo generic
    # constraints, so Novomodelo aggregates their slacks into a single
    # `generic_violation_cost`. Sum the source model parcelas to compare
    # like-for-like.
    "Generic Constraints": [
        "VIOLACAO CAR",
        "VIOLACAO SAR",
        "VIOL. RESTELETRICA",
        "VIOL. INTERC. MIN.",
        "VIOLACAO RHQ",
        "VIOLACAO RHV",
        "VIOL.RLPP DEFLMAX",
        "VIOL.RLPP DEFLMAXU",
        "VIOL.RLPP TURBMAX",
        "VIOL.RLPP TURBMAXU",
    ],
    "Spillage": ["VERTIMENTO", "VERTIMENTO UHE", "VERT. FIO N. TURB."],
    "Turbined Reg.": ["TURBINAMENTO UHE"],
    "NCS Curtailment": ["CORTE GER. EOLICA"],
    "Exchange": ["INTERCAMBIO"],
    # Novomodelo-only, as Storage Bounds above.
    "Pumping": ["pumping_cost"],
}

#: Source-model slack parcels with no Novomodelo component: ``(label, parcelas,
#: colour)``, shown on the source side so they are not hidden. Their grays mark
#: them as having no Novomodelo counterpart.
_SOURCE_ONLY_SLACKS: list[tuple[str, list[str], str]] = [
    # DECOMP-only: its unmet water-diversion parcel, and the part of the stage
    # cost its report does not itemize once deficit is priced (the RHQ/RHE/RHV,
    # evaporation and irrigation slacks), which Novomodelo spreads over its
    # violation components.
    ("Diversion Viol.", ["VIOLACAO DESVIO"], "#8f8e89"),
    ("Unitemized Constr. Slack", ["FOLGA RESTRICOES"], "#4a4945"),
]

#: Each breakdown row: ``(label, source parcelas, Novomodelo columns, colour)``,
#: the Novomodelo components in taxonomy order, then the source-only slacks.
_COST_MAP: list[tuple[str, list[str], list[str], str]] = [
    (
        comp.label,
        _SOURCE_PARCELS[comp.label],
        list(comp.columns),
        COST_COMPONENT_COLORS[comp.label],
    )
    for cat in COST_CATEGORIES
    for comp in cat.components
] + [(label, parcels, [], color) for label, parcels, color in _SOURCE_ONLY_SLACKS]

#: The rows that replace ``Thermal`` when the source reports its thermal cost
#: on the decision basis (the DECOMP track on a deck with GNL plants): the
#: thermal cost without GNL, and the GNL fuel committed within the study at
#: its decision stage, as Novomodelo books it.
_DECISION_THERMAL_ROWS: list[tuple[str, list[str], list[str], str]] = [
    (
        "Thermal excl. GNL",
        ["TERMICA SEM GNL"],
        ["thermal_cost"],
        COST_COMPONENT_COLORS["Thermal"],
    ),
    (
        "GNL committed in study",
        ["GNL COMANDADO"],
        ["anticipated_thermal_cost"],
        "#5e3c00",
    ),
]

#: The rows that price thermal generation, on either basis.
_THERMAL_LABELS: frozenset[str] = frozenset(
    {"Thermal", *(label for label, *_ in _DECISION_THERMAL_ROWS)}
)

#: ``_COST_MAP`` rows that price a constraint violation (a slack), as opposed
#: to a real cost or a per-unit-flow regularisation charge.
_VIOLATION_CATEGORIES: frozenset[str] = frozenset(
    {comp.label for comp in VIOLATIONS.components}
    | {label for label, _, _ in _SOURCE_ONLY_SLACKS}
)

_COST_COLOR_DEFAULT = "#6B7280"  # for any unmapped residual category

# Novomodelo cost-record fields that are aggregates / metadata and must not appear as
# their own category in the breakdown (they would double-count or pollute the
# chart). Single-sourced with the dashboard via cost_categories.
_NOVOMODELO_NON_COST_KEYS: frozenset[str] = AGGREGATE_COST_COLUMNS


def _cost_map(
    reference_costs: Mapping[str, float],
) -> list[tuple[str, list[str], list[str], str]]:
    """:data:`_COST_MAP`, with :data:`_DECISION_THERMAL_ROWS` in place of
    ``Thermal`` when *reference_costs* reports the thermal cost on the decision basis.

    Raises:
        ValueError: *reference_costs* reports the thermal cost on both bases.
    """
    decision = {k for _, keys, _, _ in _DECISION_THERMAL_ROWS for k in keys}
    if decision.isdisjoint(reference_costs):
        return _COST_MAP
    if not set(_SOURCE_PARCELS["Thermal"]).isdisjoint(reference_costs):
        raise ValueError(
            "the source costs report the thermal cost both as it is delivered "
            "and on the decision basis"
        )
    return [
        split
        for row in _COST_MAP
        for split in (_DECISION_THERMAL_ROWS if row[0] == "Thermal" else [row])
    ]


def _resolve_cost_categories(
    reference_costs: dict[str, float],
    novomodelo_costs: dict[str, float],
) -> list[tuple[str, float, float, str]]:
    """Resolve the source model/Novomodelo cost dicts into a sorted list of categories.

    Each entry is ``(display_label, reference_sum, novomodelo_sum, color)``. Categories with
    both sides ≤ 0.01 R$ are filtered out. Mapped entries from :func:`_cost_map` come
    first (preserving its logical ordering); unmapped the source model/Novomodelo keys are
    appended at the end.
    """
    cost_map = _cost_map(reference_costs)
    categories: list[tuple[str, float, float, str]] = []
    for display_label, nw_keys, cb_keys, color in cost_map:
        nw_sum = sum(reference_costs.get(k, 0.0) for k in nw_keys)
        cb_sum = sum(novomodelo_costs.get(k, 0.0) for k in cb_keys)
        if abs(nw_sum) < 0.01 and abs(cb_sum) < 0.01:
            continue
        categories.append((display_label, nw_sum, cb_sum, color))

    mapped_nw = {k for _, nw_keys, _, _ in cost_map for k in nw_keys}
    for k, v in sorted(reference_costs.items()):
        if k not in mapped_nw and abs(v) > 0.01:
            categories.append((k.title(), v, 0.0, _COST_COLOR_DEFAULT))

    mapped_cb = {k for _, _, cb_keys, _ in cost_map for k in cb_keys}
    for k, v in sorted(novomodelo_costs.items()):
        if k in _NOVOMODELO_NON_COST_KEYS:
            continue
        if k not in mapped_cb and abs(v) > 0.01:
            categories.append(
                (k.replace("_", " ").title(), 0.0, v, _COST_COLOR_DEFAULT)
            )

    return categories


def cost_breakdown_chart(
    reference_costs: dict[str, float],
    novomodelo_costs: dict[str, float],
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
) -> str:
    """Stacked vertical bar comparing the source model vs Novomodelo per cost category in
    NPV.

    Bars are stacked with the largest-magnitude category at the bottom for
    readability; each category has its own distinct color drawn from
    :data:`_COST_MAP`. Y-axis is 10⁹ R$ for legibility on Brazilian-scale
    cases.
    """
    if not reference_costs and not novomodelo_costs:
        return "<p>No cost data available.</p>"

    categories = _resolve_cost_categories(reference_costs, novomodelo_costs)
    if not categories:
        return "<p>No cost data available.</p>"

    # Sort so largest total cost is at the bottom of the stack (drawn first).
    categories = sorted(categories, key=lambda t: -(t[1] + t[2]))

    x_labels = [reference_label, names.candidate]
    traces: list[dict] = []

    for label, nw_v, cb_v, color in categories:
        traces.append(
            {
                "x": x_labels,
                "y": [round(nw_v / 1e9, 3), round(cb_v / 1e9, 3)],
                "name": label,
                "type": "bar",
                "marker": {"color": color},
                "hovertemplate": (
                    f"%{{x}}<br>{label}: %{{y:.3f}} 10⁹ R$<extra></extra>"
                ),
            }
        )

    layout = {
        "title": "Cost Breakdown (Present Value)",
        "yaxis": {"title": "Cost (10⁹ R$)"},
        "barmode": "stack",
        "bargap": 0.4,
        # Vertical legend on the right — the cost map has 15+ categories,
        # which a horizontal legend wraps into 3+ rows.
        "legend": {
            "orientation": "v",
            "yanchor": "top",
            "y": 1.0,
            "xanchor": "left",
            "x": 1.02,
            "font": {"size": 11},
        },
        "margin": {"l": 60, "r": 220, "t": 60, "b": 50},
    }

    return _plotly_div(traces, layout, height=600)


def cost_breakdown_table(
    reference_costs: dict[str, float],
    novomodelo_costs: dict[str, float],
    reference_label: str = "NEWAVE",
    gnl_delivered: Mapping[str, float] | None = None,
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
) -> str:
    """Per-category NPV diff table — the source model, Novomodelo, Δ, Δ% — sorted by |Δ|.

    Returns an HTML ``<table>`` styled to fit alongside
    :func:`cost_breakdown_chart` inside a 2-column ``chart_grid``. Color swatches
    in the first column mirror the colors used in the bar chart so the reader
    can cross-reference at a glance.

    *gnl_delivered* (``reference``/``novomodelo``, R$) adds a row under the
    total for the GNL fuel delivered in the study, which neither total counts
    when both book GNL at its commitment.
    """
    if not reference_costs and not novomodelo_costs:
        return "<p>No cost data available.</p>"

    categories = _resolve_cost_categories(reference_costs, novomodelo_costs)
    if not categories:
        return "<p>No cost data available.</p>"

    rows, total_nw, total_cb, total_diff, total_pct = analyze.cost_percent_deltas(
        categories
    )

    def _fmt_money(v: float) -> str:
        return f"{v / 1e9:.3f}"

    def _fmt_pct(p: float | None) -> str:
        if p is None:
            return "—"
        return f"{p:+.1f}%"

    def _diff_class(diff: float) -> str:
        if diff > 0.01 * 1e9:
            return "cb-num cb-diff-pos"
        if diff < -0.01 * 1e9:
            return "cb-num cb-diff-neg"
        return "cb-num"

    head = (
        "<thead><tr>"
        '<th class="cb-cat">Component</th>'
        f'<th class="cb-num">{reference_label}</th>'
        f'<th class="cb-num">{names.candidate}</th>'
        '<th class="cb-num">Δ</th>'
        '<th class="cb-num">Δ%</th>'
        "</tr></thead>"
    )

    body_rows: list[str] = []
    for label, nw_v, cb_v, diff, pct, color in rows:
        swatch = f'<span class="cb-swatch" style="background:{color}"></span>'
        diff_cls = _diff_class(diff)
        body_rows.append(
            "<tr>"
            f'<td class="cb-cat">{swatch}{label}</td>'
            f'<td class="cb-num">{_fmt_money(nw_v)}</td>'
            f'<td class="cb-num">{_fmt_money(cb_v)}</td>'
            f'<td class="{diff_cls}">{_fmt_money(diff)}</td>'
            f'<td class="{diff_cls}">{_fmt_pct(pct)}</td>'
            "</tr>"
        )
    body_rows.append(
        '<tr class="cb-total">'
        '<td class="cb-cat">Total</td>'
        f'<td class="cb-num">{_fmt_money(total_nw)}</td>'
        f'<td class="cb-num">{_fmt_money(total_cb)}</td>'
        f'<td class="cb-num">{_fmt_money(total_diff)}</td>'
        f'<td class="cb-num">{_fmt_pct(total_pct)}</td>'
        "</tr>"
    )
    note = ""
    if gnl_delivered:
        info = PairedCost(
            "GNL delivered in the study",
            gnl_delivered.get("reference"),
            gnl_delivered.get("novomodelo"),
        )

        def _cell(v: float | None) -> str:
            return "—" if v is None else _fmt_money(v)

        body_rows.append(
            '<tr class="cb-info">'
            f'<td class="cb-cat">{info.label}</td>'
            f'<td class="cb-num">{_cell(info.reference)}</td>'
            f'<td class="cb-num">{_cell(info.novomodelo)}</td>'
            f'<td class="cb-num">{_cell(info.diff)}</td>'
            f'<td class="cb-num">{_fmt_pct(info.pct)}</td>'
            "</tr>"
        )
        note = (
            ' <span class="cb-caption-note">— GNL is counted when it is '
            "committed; the GNL delivered in the study is not in the total</span>"
        )
    body = "<tbody>" + "".join(body_rows) + "</tbody>"
    caption = f"<caption>NPV by Component (10⁹ R$){note}</caption>"
    return '<table class="cost-breakdown-table">' + caption + head + body + "</table>"


@dataclass(frozen=True)
class PairedCost:
    """One cost of each model, in R$; ``None`` where a model reports none."""

    label: str
    reference: float | None
    novomodelo: float | None

    @property
    def diff(self) -> float | None:
        """Novomodelo minus the reference."""
        if self.reference is None or self.novomodelo is None:
            return None
        return self.novomodelo - self.reference

    @property
    def pct(self) -> float | None:
        """:attr:`diff` in percent of the reference; ``None`` near a zero one."""
        diff = self.diff
        if diff is None or self.reference is None or abs(self.reference) <= 1e-6:
            return None
        return diff / self.reference * 100.0


def _final_lower_bound(conv: pl.DataFrame | None) -> float | None:
    if conv is None or conv.is_empty() or "lower_bound" not in conv.columns:
        return None
    bounds = conv.filter(pl.col("lower_bound").is_not_null()).sort("iteration")
    return None if bounds.is_empty() else float(bounds["lower_bound"][-1])


def training_costs(
    nw_conv: pl.DataFrame | None,
    novomodelo_conv: pl.DataFrame | None,
    reference_costs: dict[str, float] | None,
    novomodelo_costs: dict[str, float] | None,
) -> tuple[PairedCost, ...]:
    """Each model's final lower bound and simulated mean cost.

    The first row of :func:`net_of_penalties_table` and the Total row of
    :func:`cost_breakdown_table`; a row neither model reports is left out.
    """
    _, total_nw, total_cb, _, _ = analyze.cost_percent_deltas(
        _resolve_cost_categories(reference_costs or {}, novomodelo_costs or {})
    )
    rows = (
        PairedCost(
            "Final lower bound",
            _final_lower_bound(nw_conv),
            _final_lower_bound(novomodelo_conv),
        ),
        PairedCost(
            "Simulated mean cost",
            total_nw if reference_costs else None,
            total_cb if novomodelo_costs else None,
        ),
    )
    return tuple(
        row for row in rows if row.reference is not None or row.novomodelo is not None
    )


def thermal_cost(
    reference_costs: dict[str, float] | None,
    novomodelo_costs: dict[str, float] | None,
) -> PairedCost:
    """Each model's thermal cost: the sum of its breakdown's thermal rows."""
    rows = [
        row
        for row in _resolve_cost_categories(
            reference_costs or {}, novomodelo_costs or {}
        )
        if row[0] in _THERMAL_LABELS
    ]
    return PairedCost(
        "Thermal", sum(row[1] for row in rows), sum(row[2] for row in rows)
    )


def net_of_penalties_table(
    nw_conv: pl.DataFrame | None,
    novomodelo_conv: pl.DataFrame | None,
    reference_costs: dict[str, float] | None,
    novomodelo_costs: dict[str, float] | None,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
) -> str:
    """Each model's final lower bound with and without its expected
    constraint-violation penalties.

    The penalties are the :data:`_VIOLATION_CATEGORIES` of the cost breakdown, over
    the horizon that breakdown covers. A slack priced far above any real cost (a
    conflicting pair of constraints, say) can dominate one model's bound; netting
    it out compares the operation both models price. Empty when neither model
    reports a lower bound.
    """
    lower = (_final_lower_bound(nw_conv), _final_lower_bound(novomodelo_conv))
    if lower == (None, None):
        return ""

    categories = _resolve_cost_categories(reference_costs or {}, novomodelo_costs or {})
    counted = [c for c in categories if c[0] in _VIOLATION_CATEGORIES]
    known = {label for label, *_ in _cost_map(reference_costs or {})}
    unclassified = [label for label, *_ in categories if label not in known]
    penalties = (
        sum(nw for _, nw, _, _ in counted) if reference_costs else None,
        sum(cb for _, _, cb, _ in counted) if novomodelo_costs else None,
    )
    net = tuple(
        None if bound is None or penalty is None else bound - penalty
        for bound, penalty in zip(lower, penalties, strict=True)
    )

    def _money(v: float | None) -> str:
        return "—" if v is None else f"{v / 1e9:.3f}"

    def _row(label: str, pair: tuple[float | None, ...], *, total: bool = False) -> str:
        row = PairedCost(label, *pair)
        pct = row.pct
        opening = '<tr class="cb-total">' if total else "<tr>"
        return (
            f"{opening}"
            f'<td class="cb-cat">{label}</td>'
            f'<td class="cb-num">{_money(row.reference)}</td>'
            f'<td class="cb-num">{_money(row.novomodelo)}</td>'
            f'<td class="cb-num">{_money(row.diff)}</td>'
            f'<td class="cb-num">{"—" if pct is None else f"{pct:+.1f}%"}</td>'
            "</tr>"
        )

    notes = []
    if counted:
        notes.append("penalties: " + ", ".join(label for label, *_ in counted))
    if unclassified:
        notes.append("not classified: " + ", ".join(unclassified))
    note = (
        f' <span class="cb-caption-note">— {escape_text("; ".join(notes))}</span>'
        if notes
        else ""
    )
    head = (
        "<thead><tr>"
        '<th class="cb-cat">Bound</th>'
        f'<th class="cb-num">{reference_label}</th>'
        f'<th class="cb-num">{names.candidate}</th>'
        '<th class="cb-num">Δ</th>'
        '<th class="cb-num">Δ%</th>'
        "</tr></thead>"
    )
    body = (
        "<tbody>"
        + _row("Final lower bound", lower)
        + _row("Expected violation penalties", penalties)
        + _row("Lower bound net of penalties", net, total=True)
        + "</tbody>"
    )
    return (
        '<table class="cost-breakdown-table">'
        "<caption>Lower bound net of constraint-violation penalties (10⁹ R$)"
        f"{note}</caption>" + head + body + "</table>"
    )


def _extract_stage_cost_series(
    reference_sin: pl.DataFrame,
    novomodelo_stage_costs: pl.DataFrame,
    reference_offset: int,
    nw_variable: str,
    cb_column: str,
) -> tuple[list[int], dict[int, float], dict[int, float]]:
    """Pull aligned the source model/Novomodelo per-stage cost series.

    Returns the sorted list of 0-based stages present on either side, plus ``{stage:
    R$}`` dicts for the source model (from MEDIAS-SIN, converted from 10⁶ R$) and Novomodelo
    (from the simulation costs parquet).
    """
    nw_by_stage: dict[int, float] = {}
    if reference_sin is not None and not reference_sin.is_empty():
        sub = reference_sin.filter(pl.col("variable") == nw_variable)
        for row in sub.iter_rows(named=True):
            nw_by_stage[int(row["stage"]) - reference_offset] = (
                float(row["value"]) * 1e6
            )

    cb_by_stage: dict[int, float] = {}
    if novomodelo_stage_costs is not None and not novomodelo_stage_costs.is_empty():
        for row in novomodelo_stage_costs.iter_rows(named=True):
            v = row.get(cb_column)
            if v is None:
                continue
            cb_by_stage[int(row["stage_id"])] = float(v)

    stages = sorted(set(nw_by_stage) | set(cb_by_stage))
    return stages, nw_by_stage, cb_by_stage


def _stage_cost_subplot(
    reference_sin: pl.DataFrame,
    novomodelo_stage_costs: pl.DataFrame,
    reference_offset: int,
    *,
    nw_variable: str,
    cb_column: str,
    heading: str,
    reference_series: str,
    candidate_series: str,
    reference_label: str,
    names: ChartNames,
    transition: ComparedHorizon | None,
) -> str:
    """Render a single stage-cost line chart (one variable, both sides)."""
    stages, nw_by_stage, cb_by_stage = _extract_stage_cost_series(
        reference_sin, novomodelo_stage_costs, reference_offset, nw_variable, cb_column
    )
    if not stages:
        return f"<p>No {nw_variable} data available.</p>"

    nw_label = f"{reference_label} {reference_series}"
    cb_label = f"{names.candidate} {candidate_series}"
    named = "" if reference_series == candidate_series else f" {reference_series}"
    title = f"{heading} — {reference_label}{named} vs {names.candidate}"

    def _series(by_stage: dict[int, float]) -> list[float | None]:
        return [round(by_stage[s] / 1e6, 4) if s in by_stage else None for s in stages]

    traces: list[dict] = []
    if nw_by_stage:
        traces.append(
            {
                "x": stages,
                "y": _series(nw_by_stage),
                "name": nw_label,
                "type": "scatter",
                "mode": "lines+markers",
                "line": {"color": COLOR_REFERENCE},
                "hovertemplate": (
                    f"stage %{{x}}<br>{nw_label}: %{{y:.2f}} 10⁶ R$<extra></extra>"
                ),
            }
        )
    if cb_by_stage:
        traces.append(
            {
                "x": stages,
                "y": _series(cb_by_stage),
                "name": cb_label,
                "type": "scatter",
                "mode": "lines+markers",
                "line": {"color": COLOR_NOVOMODELO},
                "hovertemplate": (
                    f"stage %{{x}}<br>{cb_label}: %{{y:.2f}} 10⁶ R$<extra></extra>"
                ),
            }
        )

    layout = {
        "title": title,
        "xaxis": {"title": "Stage (0-based)"},
        "yaxis": {"title": "Cost (10⁶ R$)"},
    }
    mark_transition(layout, transition, names=names)
    return _plotly_div(traces, layout)


def immediate_cost_chart(
    reference_sin: pl.DataFrame,
    novomodelo_stage_costs: pl.DataFrame,
    reference_offset: int = 0,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None = None,
) -> str:
    """Per-stage *immediate* cost: The source model ``COPER`` vs Novomodelo
    ``immediate_cost``.

    The source model values come from MEDIAS-SIN in 10⁶ R$ (converted to R$ here by
    multiplying by 1e6).  Stage numbering on the source model side starts at the study's
    first calendar month — *reference_offset* (the minimum stage in MEDIAS-SIN) is subtracted
    to align with Novomodelo's 0-based ``stage_id``.
    """
    return _stage_cost_subplot(
        reference_sin,
        novomodelo_stage_costs,
        reference_offset,
        nw_variable="COPER",
        cb_column="immediate_cost",
        heading="Immediate Cost",
        reference_series=names.immediate_cost,
        candidate_series="immediate_cost",
        reference_label=reference_label,
        names=names,
        transition=transition,
    )


def future_cost_chart(
    reference_sin: pl.DataFrame,
    novomodelo_stage_costs: pl.DataFrame,
    reference_offset: int = 0,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None = None,
) -> str:
    """Per-stage *future* cost: The source model ``CUSTO_FUTURO`` vs Novomodelo
    ``future_cost``."""
    return _stage_cost_subplot(
        reference_sin,
        novomodelo_stage_costs,
        reference_offset,
        nw_variable="CUSTO_FUTURO",
        cb_column="future_cost",
        heading="Future Cost",
        reference_series=names.future_cost,
        candidate_series="future_cost",
        reference_label=reference_label,
        names=names,
        transition=transition,
    )


def thermal_cost_chart(
    reference_sin: pl.DataFrame,
    novomodelo_stage_costs: pl.DataFrame,
    reference_offset: int = 0,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None = None,
) -> str:
    """Per-stage thermal cost: The source model ``CTERM`` vs Novomodelo thermal (incl.
    anticip.).

    The Novomodelo side is ``thermal_cost_total`` = ``thermal_cost`` +
    ``anticipated_thermal_cost``, with GNL fuel at the stage that commits it.
    The DECOMP track moves its ``CTERM`` to that basis; NEWAVE's ``CTERM`` is
    as NEWAVE reports it. Both are the live thermal generation cost, so the
    comparison holds in the post-study too (where COPER is frozen — see
    :func:`other_costs_chart`).
    """
    return _stage_cost_subplot(
        reference_sin,
        novomodelo_stage_costs,
        reference_offset,
        nw_variable="CTERM",
        cb_column="thermal_cost_total",
        heading="Thermal Cost",
        reference_series=names.thermal_cost,
        candidate_series="thermal (incl. anticipated)",
        reference_label=reference_label,
        names=names,
        transition=transition,
    )


def other_costs_chart(
    reference_sin: pl.DataFrame,
    novomodelo_stage_costs: pl.DataFrame,
    reference_offset: int = 0,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
    transition: ComparedHorizon | None = None,
) -> str:
    """Per-stage non-thermal operation cost: ``COPER − CTERM`` per stage.

    The source model: ``COPER − CTERM``. Novomodelo: ``immediate_cost − thermal_cost_total``
    (``thermal_cost_total`` = live + anticipated GNL fuel, matching the thermal
    category). This isolates everything in the immediate cost that is *not* thermal
    generation (deficit, penalties, slacks). On the source model side it goes
    **negative** in the post-study because COPER is frozen at the last study value while
    CTERM tracks the live post-study thermal cost — so this chart surfaces that
    frozen-COPER gap explicitly.
    """
    _, nw_coper, cb_imm = _extract_stage_cost_series(
        reference_sin,
        novomodelo_stage_costs,
        reference_offset,
        "COPER",
        "immediate_cost",
    )
    _, nw_cterm, cb_therm = _extract_stage_cost_series(
        reference_sin,
        novomodelo_stage_costs,
        reference_offset,
        "CTERM",
        "thermal_cost_total",
    )

    nw_other = {s: nw_coper[s] - nw_cterm[s] for s in nw_coper if s in nw_cterm}
    cb_other = {s: cb_imm[s] - cb_therm[s] for s in cb_imm if s in cb_therm}

    stages = sorted(set(nw_other) | set(cb_other))
    if not stages:
        return f"<p>No {names.immediate_or_thermal_cost} data available.</p>"

    def _series(by_stage: dict[int, float]) -> list[float | None]:
        return [round(by_stage[s] / 1e6, 4) if s in by_stage else None for s in stages]

    traces: list[dict] = []
    if nw_other:
        traces.append(
            {
                "x": stages,
                "y": _series(nw_other),
                "name": f"{reference_label} {names.non_thermal_cost}",
                "type": "scatter",
                "mode": "lines+markers",
                "line": {"color": COLOR_REFERENCE},
                "hovertemplate": (
                    f"stage %{{x}}<br>{reference_label} {names.non_thermal_cost}: "
                    "%{y:.2f} 10⁶ R$<extra></extra>"
                ),
            }
        )
    if cb_other:
        traces.append(
            {
                "x": stages,
                "y": _series(cb_other),
                "name": f"{names.candidate} immediate − thermal",
                "type": "scatter",
                "mode": "lines+markers",
                "line": {"color": COLOR_NOVOMODELO},
                "hovertemplate": (
                    f"stage %{{x}}<br>{names.candidate} immediate − thermal: "
                    "%{y:.2f} 10⁶ R$<extra></extra>"
                ),
            }
        )

    layout = {
        "title": f"Other Costs — {names.non_thermal_cost} (non-thermal operation)",
        "xaxis": {"title": "Stage (0-based)"},
        "yaxis": {"title": "Cost (10⁶ R$)"},
    }
    mark_transition(layout, transition, names=names)
    return _plotly_div(traces, layout)
