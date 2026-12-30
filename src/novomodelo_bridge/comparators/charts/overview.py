"""Overview-tab headline KPI cards and the study-horizon note."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from novomodelo_bridge.comparators.charts.names import SOURCE_MODEL_NAMES, ChartNames
from novomodelo_bridge.comparators.model import ResultsSummary, SideValue
from novomodelo_bridge.core.compared_horizon import ComparedHorizon, month_label
from novomodelo_bridge.core.diagnostics import counted
from novomodelo_bridge.ui.html.document import (
    NOTE_STYLE,
    escape_text,
    section_title,
    tab_link,
)


def study_horizon_parts(
    horizon: ComparedHorizon | None,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
) -> list[str]:
    """The "Study horizon" section for a resized horizon; empty for the deck's."""
    if horizon is None or not horizon.differs_from_deck:
        return []
    ref = reference_label
    cand = names.candidate
    study = counted(horizon.study_months, "study month")
    post = counted(horizon.post_study_months, "post-study month")
    policy = f"the policy differs from {ref}'s in every stage"
    texts: list[str] = []
    if horizon.is_shortened:
        onset = (
            f", most of all from {month_label(horizon.transition_month)} on, where "
            f"the {cand} post-study starts"
            if horizon.post_study_months > 0
            else ""
        )
        texts.append(
            f"Study months: {horizon.study_months}, where the deck has "
            f"{horizon.deck_study_months}. With {study} {policy}{onset}. "
            f"The two runs' convergence bounds are totals over different horizons."
        )
    if horizon.post_study_changed:
        bias = (
            "down"
            if horizon.post_study_months < horizon.deck_post_study_months
            else "up"
        )
        text = (
            f"Post-study months: {horizon.post_study_months}, where the deck has "
            f"{horizon.deck_post_study_months}. With {post} {policy}, most of all in "
            f"the last study years. The post-study length shapes the future cost the "
            f"policy carries into the study, and the two runs' convergence bounds are "
            f"totals over different post-study lengths: the {cand} lower bound and "
            f"cost totals cover {post} where {ref}'s cover "
            f"{horizon.deck_post_study_months}, which biases them {bias}."
        )
        if horizon.post_study_months == 0:
            text += " With no post-study at all, stored water has no value at the case's end."
        texts.append(text)
    texts.append(
        f"This {cand} case ends in {month_label(horizon.case_end_month)}. "
        f"Only the months both runs have count in the gaps and the agreement; "
        f"{ref} months published after the case's end are drawn without a {cand} pair."
    )
    return [
        section_title("Study horizon"),
        *(f'<p style="{NOTE_STYLE}">{escape_text(text)}</p>' for text in texts),
    ]


#: entity_type -> (noun, plural, tab id, link text), in the order they are named.
_ONE_SIDED_KINDS = {
    "hydro": (
        "hydro plant",
        "hydro plants",
        "tab-hydro-detail",
        "Hydro plants on one side only",
    ),
    "thermal": (
        "thermal plant",
        "thermal plants",
        "tab-thermal-detail",
        "Thermal plants on one side only",
    ),
    "bus": ("bus", "buses", "tab-system", "Buses on one side only"),
    "line": ("line", "lines", "tab-network", "Lines on one side only"),
}


def one_sided_overview_parts(one_sided: Sequence[SideValue]) -> list[str]:
    """The sentence counting the entities only one side has and a link to each
    of their tabs; empty with none."""
    entities = {(v.entity_type, v.entity_id) for v in one_sided}
    counts = Counter(entity_type for entity_type, _ in entities)
    present = [kind for kind in _ONE_SIDED_KINDS if counts[kind]]
    if not present:
        return []
    terms = [counted(counts[kind], *_ONE_SIDED_KINDS[kind][:2]) for kind in present]
    listed = " and ".join(
        [", ".join(terms[:-1]), terms[-1]] if len(terms) > 1 else terms
    )
    verb = "appears" if sum(counts[kind] for kind in present) == 1 else "appear"
    return [
        f'<p style="{NOTE_STYLE}">{listed} {verb} on one side only '
        "(not covered by the verdict).</p>",
        *(tab_link(*_ONE_SIDED_KINDS[kind][2:]) for kind in present),
    ]


def overview_metrics(
    summary: ResultsSummary,
    nw_costs: dict[str, float] | None = None,
    novomodelo_costs: dict[str, float] | None = None,
    reference_label: str = "NEWAVE",
    *,
    names: ChartNames = SOURCE_MODEL_NAMES,
) -> str:
    """Headline KPI cards for the overview tab.

    Four cards: total NPV cost on each side, the absolute Δ (10⁹ R$)
    with red/green coloring, and the relative Δ%. The previous
    Total Comparisons / Entity Types / Variables triple was meta about
    the report itself and offered no operational insight.
    """
    from novomodelo_bridge.comparators.charts.costs import thermal_cost
    from novomodelo_bridge.comparators.html_report import (
        metric_card,
        metrics_grid,
    )
    from novomodelo_bridge.ui.theme import COMPARISON_COLORS

    thermal = thermal_cost(nw_costs, novomodelo_costs)
    nw_thermal = thermal.reference or 0.0
    cb_thermal = thermal.novomodelo or 0.0
    diff = cb_thermal - nw_thermal
    pct = (diff / nw_thermal * 100.0) if abs(nw_thermal) > 1e-6 else float("nan")

    def _bn(v: float) -> str:
        return f"{v / 1e9:.3f}"

    def _pct(v: float) -> str:
        if v != v:  # NaN
            return "—"
        return f"{v:+.1f}%"

    # Color the Δ cards based on sign (Novomodelo overshoot = red, undershoot = green).
    diff_color = (
        COMPARISON_COLORS.get("diff", "#DC4C4C")
        if diff > 0
        else COMPARISON_COLORS.get("match", "#3F8E5F")
    )

    cards = [
        metric_card(
            _bn(nw_thermal),
            f"{reference_label} Thermal Cost (10⁹ R$, NPV)",
            color=COMPARISON_COLORS.get("newave"),
        ),
        metric_card(
            _bn(cb_thermal),
            f"{names.candidate} Thermal Cost (10⁹ R$, NPV)",
            color=COMPARISON_COLORS.get("novomodelo"),
        ),
        metric_card(
            f"{diff / 1e9:+.3f}",
            f"Δ Thermal Cost ({names.candidate} − {reference_label}, 10⁹ R$)",
            color=diff_color,
        ),
        metric_card(
            _pct(pct),
            "Δ Thermal Cost (%)",
            color=diff_color,
        ),
    ]
    # Suppress the cards entirely when neither side reports cost data —
    # keeps the overview tidy on training-only outputs.
    if nw_thermal == 0 and cb_thermal == 0:
        if summary.total == 0:
            return ""
        cards = [
            metric_card(str(summary.total), "Comparisons"),
            metric_card(str(len(summary.by_entity_type)), "Entity Types"),
            metric_card(str(len(summary.by_variable)), "Variables"),
        ]
    return metrics_grid(cards)
