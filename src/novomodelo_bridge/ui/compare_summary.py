"""Output formatting for results comparison."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.text import Text

from novomodelo_bridge.core.agreement import (
    ENTITY_GROUPS,
    FAR_FACTOR,
    SHARED_PLANT_NET_FLOW,
    SHARED_PLANT_NET_IMPORT,
    TIED_NET_FLOW,
    VARIABLE_LABELS,
    Band,
    counts_in_headline,
    format_gap,
    is_policy_row,
    variable_label,
)
from novomodelo_bridge.core.compared_horizon import (
    ComparedHorizon,
    compared_horizon_of,
    month_label,
)
from novomodelo_bridge.core.diagnostics import counted
from novomodelo_bridge.core.summary_counts import footer_counts
from novomodelo_bridge.ui.console import (
    BAND_STYLE,
    get_console,
    make_table,
    render_compare_verdict,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import Console

    from novomodelo_bridge.comparators.charts.costs import PairedCost
    from novomodelo_bridge.comparators.dataset import ComparisonDataset
    from novomodelo_bridge.comparators.verdict import CompareVerdict

_VARIABLE_ORDER: dict[str, int] = {name: i for i, name in enumerate(VARIABLE_LABELS)}


def _group_order(entity_type: str) -> tuple[int, str]:
    groups = list(ENTITY_GROUPS)
    return (
        groups.index(entity_type) if entity_type in groups else len(groups),
        entity_type,
    )


def _agreement_rows(
    dataset: ComparisonDataset, *, excl_ties: bool
) -> tuple[list[list[object]], list[str | None]]:
    """The table rows, an unstyled heading row before each entity group, and
    the style of each row; with *excl_ties*, each row carries its
    ``gap_excl_ties`` after the gap."""
    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in dataset.summary.to_dicts():
        entity_type, variable = str(row["entity_type"]), str(row["variable"])
        if not is_policy_row(entity_type, variable):
            by_group.setdefault(entity_type, []).append(row)

    rows: list[list[object]] = []
    styles: list[str | None] = []
    for entity_type in sorted(by_group, key=_group_order):
        blanks = [""] * (5 if excl_ties else 4)
        rows.append([ENTITY_GROUPS.get(entity_type, entity_type), *blanks])
        styles.append("bold")
        for stats in sorted(
            by_group[entity_type],
            key=lambda r: (_VARIABLE_ORDER.get(str(r["variable"]), 99), r["variable"]),
        ):
            row_band = Band(stats["band"])
            gap = stats["gap"]
            excl = stats["gap_excl_ties"]
            correlation = stats["correlation"]
            judged = counts_in_headline(entity_type, str(stats["variable"]))
            gaps: list[object] = [format_gap(None if gap is None else float(gap))]
            if excl_ties:
                gaps.append("—" if excl is None else format_gap(float(excl)))
            rows.append(
                [
                    f"  {variable_label(str(stats['variable']))}",
                    f"{int(stats['count']):,}",
                    *gaps,
                    "—" if correlation is None else f"{float(correlation):.3f}",
                    Text(row_band.value, style=BAND_STYLE[row_band])
                    if judged
                    else Text(f"{row_band.value}, not in headline"),
                ]
            )
            styles.append(None if judged else "dim")
    return rows, styles


def _money(value: float | None) -> str:
    return "—" if value is None else f"{value / 1e9:,.3f}"


def _print_horizon(
    target: Console,
    record: ComparedHorizon,
    reference_label: str,
    candidate_label: str,
) -> None:
    """The case's resized horizon: a value line per option that differs, a dim
    sentence per option in the same order, then the case's end and its scope."""
    study = counted(record.study_months, "study month")
    post = counted(record.post_study_months, "post-study month")
    policy = f"the policy differs from {reference_label}'s in every stage"
    if record.is_shortened:
        target.print(
            f"Study months: {record.study_months}, where the deck has "
            f"{record.deck_study_months}",
            soft_wrap=True,
            markup=False,
        )
    if record.post_study_changed:
        target.print(
            f"Post-study months: {record.post_study_months}, where the deck has "
            f"{record.deck_post_study_months}",
            soft_wrap=True,
            markup=False,
        )
    sentences: list[str] = []
    if record.is_shortened:
        onset = (
            f", most of all from {month_label(record.transition_month)} on, where "
            f"the {candidate_label} post-study starts"
            if record.post_study_months > 0
            else ""
        )
        sentences.append(f"With {study} {policy}{onset}.")
    if record.post_study_changed:
        sentences.append(f"With {post} {policy}, most of all in the last study years.")
    sentences.append(
        f"This {candidate_label} case ends in {month_label(record.case_end_month)}. "
        f"Only the months both runs have count in the gaps and the agreement; "
        f"{reference_label} months published after the case's end are drawn "
        f"without a {candidate_label} pair."
    )
    for sentence in sentences:
        target.print(sentence, soft_wrap=True, markup=False, style="dim")


def print_results_summary_from_dataset(
    dataset: ComparisonDataset,
    newave_dir: Path,
    novomodelo_output_dir: Path,
    *,
    verdict: CompareVerdict,
    training: Sequence[PairedCost] = (),
    reference_label: str = "NEWAVE",
    candidate_label: str = "Novomodelo",
    console: Console | None = None,
    verbose: bool = False,
) -> None:
    """Print the results comparison summary (Rich table) from the canonical dataset.

    The agreement table is read from ``dataset.summary`` rows, grouped by
    entity type, and leaves out the policy rows; the footer comes from
    ``dataset.metadata["footer_counts"]`` (``total`` / ``by_entity_type``,
    populated by ``analyze.build_results_dataset``), so every number traces
    back to a single analysis.

    Parameters
    ----------
    dataset:
        The canonical comparison dataset for the results subcommand.
    newave_dir:
        Path to the source model case directory.
    novomodelo_output_dir:
        Path to the Novomodelo output directory.
    verdict:
        The pre-built compare verdict to render at the top of the summary.
        Built by the caller (``cli/compare.py``) via ``build_compare_verdict``
        so this ``ui`` module never calls into ``comparators``.
    training:
        The final lower bound and simulated mean cost of each model, printed
        below the table; built by the caller for the same reason.
    reference_label:
        Display name for the reference model in the printed header/labels.
        Defaults to ``"NEWAVE"`` (``compare newave``); ``compare decomp``
        overrides it with ``"DECOMP"``.
    candidate_label:
        Display name for the candidate model in the title, the output line,
        the bounds-table header and the legend. Defaults to ``"Novomodelo"``.
        Printed verbatim, brackets included.
    console:
        The stdout console to render through. Defaults to :func:`get_console`
        so direct callers (tests) keep working unchanged; the CLI passes its
        ``--no-color``-aware console so this summary honours the flag.
    verbose:
        Also print the legend below the agreement table (``-v``).
    """
    target = console or get_console()

    render_compare_verdict(verdict, console=target)

    target.print()
    target.print(
        f"{candidate_label} vs {reference_label} Results Comparison",
        soft_wrap=True,
        markup=False,
    )
    target.print("=" * 88, soft_wrap=True)
    target.print(f"{reference_label} case:  {newave_dir}", soft_wrap=True, markup=False)
    target.print(
        f"{candidate_label} output: {novomodelo_output_dir}",
        soft_wrap=True,
        markup=False,
    )
    record = compared_horizon_of(dataset.metadata)
    if record is not None and record.differs_from_deck:
        _print_horizon(target, record, reference_label, candidate_label)

    excl_ties = dataset.summary["gap_excl_ties"].is_not_null().any()
    rows, row_styles = _agreement_rows(dataset, excl_ties=excl_ties)
    if rows:
        target.print(
            make_table(
                ["Variable", "Points", "Gap", "Excl. ties", "r", "Agreement"]
                if excl_ties
                else ["Variable", "Points", "Gap", "r", "Agreement"],
                rows,
                justify=["left", "right", "right", "right", "right", "left"]
                if excl_ties
                else ["left", "right", "right", "right", "left"],
                row_styles=row_styles,
            )
        )
        if verbose:
            _print_legend(
                target,
                dataset,
                verdict,
                reference_label,
                candidate_label,
                excl_ties=excl_ties,
            )

    if training:
        target.print()
        target.print(
            make_table(
                ["Bounds and cost (10⁹ R$)", reference_label, candidate_label, "Δ%"],
                [
                    [
                        row.label,
                        _money(row.reference),
                        _money(row.novomodelo),
                        "—" if row.pct is None else f"{row.pct:+.1f}%",
                    ]
                    for row in training
                ],
                justify=["left", "right", "right", "right"],
            )
        )

    total, by_entity_type = footer_counts(dataset.metadata)

    entity_parts = [
        f"{count} {etype}" for etype, count in sorted(by_entity_type.items())
    ]
    entity_str = ", ".join(entity_parts) if entity_parts else "none"

    target.print()
    target.print(
        f"Summary: {total} comparisons across "
        f"{len(by_entity_type)} entity types ({entity_str})",
        soft_wrap=True,
        markup=False,
    )
    target.print()


def _print_legend(
    target: Console,
    dataset: ComparisonDataset,
    verdict: CompareVerdict,
    reference_label: str,
    candidate_label: str,
    *,
    excl_ties: bool,
) -> None:
    """Explain the agreement table's gap columns and the rows left out of it."""
    target.print(
        f"Gap = Σ|{candidate_label} − {reference_label}| / Σ|{reference_label}| over "
        f"every stage and entity: close up to {format_gap(verdict.tolerance)}, "
        f"far beyond {format_gap(FAR_FACTOR * verdict.tolerance)}.",
        style="dim",
        soft_wrap=True,
        markup=False,
    )
    if excl_ties:
        target.print(
            "Excl. ties is the gap without the points where a plant's "
            "energy or water is worth nothing in either model, so either "
            "may turbine or spill at no cost. The agreement judges the "
            "gap over every point.",
            style="dim",
            soft_wrap=True,
            markup=False,
        )
    if (dataset.summary["variable"] == TIED_NET_FLOW).any():
        target.print(
            "Net flow on tied routes is not in the headline: the two "
            "models can split the same exchanges between those lines "
            "differently at the same cost. Net import judges the buses "
            "instead.",
            style="dim",
            soft_wrap=True,
            markup=False,
        )
    if (
        dataset.summary["variable"].is_in(
            [SHARED_PLANT_NET_IMPORT, SHARED_PLANT_NET_FLOW]
        )
    ).any():
        target.print(
            "Net import of a bus sharing a plant and net flow between "
            "such buses are not in the headline: the two models can place "
            "the plant's output on either bus. Net import judges those "
            "buses as one group instead.",
            style="dim",
            soft_wrap=True,
            markup=False,
        )
