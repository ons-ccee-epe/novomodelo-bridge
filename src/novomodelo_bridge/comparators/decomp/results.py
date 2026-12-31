"""Side-by-side comparison of a DECOMP run against its converted Novomodelo run.

Aligns DECOMP's operation tables (``dec_oper_*.csv``, in the deck directory)
onto Novomodelo's simulation output and reports per-variable divergence.

Three conventions keep either side from being silently privileged:

- **Stage aggregation is taken, not recomputed.** Every ``dec_oper_*`` table
  carries a ``patamar``-null row per (stage, node) holding the source model's
  own duration-weighted stage value; the comparison reads that row instead of
  re-deriving one from the per-block rows, so a block-weighting convention
  cannot drift between the two products.
- **Scenario averaging is probability-weighted on the source side.** The
  monthly fan stage's openings are not equiprobable, so every
  :func:`_scenario_mean` takes the tree ``probabilidade`` of the
  ``relato``/``relato2`` cost tables (:func:`_scenario_probabilities`), and
  the Overview operating cost weights its own cost frame
  (:func:`_probability_weighted_stage_cost`). novomodelo's side is the
  expectation under the same tree probabilities, so the sides stay comparable.
- **Storage is compared as useful volume.** The source model reports useful
  volume; Novomodelo's ``storage_final_hm3`` is absolute, so each plant's
  :func:`_storage_floors` is subtracted before comparing.

Entities the id map cannot resolve are counted and reported, never dropped in
silence.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, TypedDict

import polars as pl

from novomodelo_bridge.comparators.alignment_findings import NotConverted
from novomodelo_bridge.comparators.code_alignment import (
    COMPARED,
    REFERENCE,
    Alignment,
    CodedEntity,
    LineAlignment,
    LineEnds,
    SystemAlignment,
    SystemEntities,
    align_systems,
    case_entities,
    line_flows,
)
from novomodelo_bridge.comparators.decomp.operating_points import (
    compare_operating_points,
)
from novomodelo_bridge.comparators.decomp.readers import (
    DEC_OPER_SIST_EFFECT,
    DEC_OPER_USIH_EFFECT,
    DEC_OPER_USIT_EFFECT,
    read_dec_estatfpha,
    read_dec_oper_evap,
    read_dec_oper_gnl,
    read_dec_oper_interc,
    read_dec_oper_ree,
    read_dec_oper_rhesoft,
    read_dec_oper_sist,
    read_dec_oper_usih,
    read_dec_oper_usit,
    read_decomp_tim,
    read_or_note,
    read_relato2_costs,
    read_relato_convergence,
    read_relato_costs,
    read_relato_membership,
    read_relgnl_operation,
)
from novomodelo_bridge.comparators.decomp.ree_energy import (
    ReeEnergyRule,
    build_ree_energy_rule,
)
from novomodelo_bridge.comparators.line_ties import mark_tied_lines
from novomodelo_bridge.comparators.model import (
    PercentileData,
    ResultComparison,
    SideValue,
    line_side_values,
    realized_productivity,
    result_diff,
    side_values,
    unmatched_values,
)
from novomodelo_bridge.comparators.operating_points import operating_point_fields
from novomodelo_bridge.comparators.plant_buses import merge_shared_plant_buses
from novomodelo_bridge.core.agreement import DEFAULT_TOLERANCE
from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
    report_file_missing_diagnostic,
    report_file_unreadable_diagnostic,
)
from novomodelo_bridge.core.pandas_utils import as_frame, as_int
from novomodelo_bridge.core.units import HM3_PER_M3S_HOUR, MEAN_MONTH_HOURS
from novomodelo_bridge.decomp.case_identity import deck_entity_names
from novomodelo_bridge.decomp.converters.anticipated import read_gnl_model
from novomodelo_bridge.decomp.converters.cadastro import (
    EffectiveCadastro,
    effective_storage_range,
)
from novomodelo_bridge.decomp.converters.libs_electrical import ande_load
from novomodelo_bridge.decomp.converters.network import convert_lines_with_itaipu_link
from novomodelo_bridge.decomp.temporal import hours_weighted
from novomodelo_bridge.novomodelo import readers as novomodelo_readers
from novomodelo_bridge.novomodelo.case_io import case_dir_for
from novomodelo_bridge.novomodelo.hydro_derived import MIN_TURBINED_M3S
from novomodelo_bridge.novomodelo.plant_bounds import read_novomodelo_plant_bounds

if TYPE_CHECKING:
    from novomodelo_bridge.comparators.dataset import ComparisonDataset
    from novomodelo_bridge.core.bus_deficit import BusDeficitCurve
    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.constraint_registers import (
        ConstraintCensus,
        ConstraintRecord,
        ConstraintTerm,
    )
    from novomodelo_bridge.decomp.converters.anticipated import GnlThermal
    from novomodelo_bridge.decomp.id_map import DecompIdMap

_LOG = logging.getLogger(__name__)

# Each ``*_EFFECT`` completes a report-file finding's "<file> was not found,
# so ..." or "could not be read, so ..."; every reader of one file (of one
# relato.rvN table, when unreadable) shares its effect, so the finding is one.
_RELATO_MISSING_EFFECT = (
    "the report leaves out DECOMP's cost breakdown and stage costs, its "
    "convergence, its time per iteration and the REE energy comparison."
)
_RELATO_CONVERGENCE_UNREADABLE_EFFECT = (
    "the report shows Novomodelo's convergence alone, without DECOMP's time per "
    "iteration."
)
_RELATO_COSTS_UNREADABLE_EFFECT = (
    "the report leaves out DECOMP's cost breakdown and stage costs."
)
#: Shared by relato.rvN's REE membership table and ``dec_oper_ree.csv``.
_REE_ENERGY_EFFECT = "the report leaves out the REE energy comparison."
_RELATO2_EFFECT = (
    "the report averages the scenarios of DECOMP's fan stage with equal "
    "weights instead of their probabilities, and leaves that stage out of "
    "DECOMP's cost breakdown and stage costs."
)
_DECOMP_TIM_EFFECT = "the report leaves out DECOMP's run times."
_DEC_OPER_RHESOFT_EFFECT = "the report leaves out DECOMP's side of the RHE constraints."
#: Shared by ``dec_oper_gnl.csv`` and ``relgnl.rvN``, the two that move
#: DECOMP's GNL cost from delivery to commitment.
_GNL_COST_EFFECT = (
    "DECOMP's thermal cost stays one row, with its GNL generation priced when "
    "it is delivered, while Novomodelo prices GNL when it is committed."
)
#: ``dec_oper_gnl.csv`` also holds the only DECOMP generation of the GNL plants.
_DEC_OPER_GNL_EFFECT = (
    "the report leaves out DECOMP's generation of the GNL plants, and "
    + _GNL_COST_EFFECT
)


def _emit_missing(file_name: str, decomp_dir: Path, effect: str) -> None:
    emit(report_file_missing_diagnostic(file_name, decomp_dir, effect), logger=_LOG)


def _emit_unreadable(
    file_name: str, decomp_dir: Path, effect: str, exc: Exception
) -> None:
    emit(
        report_file_unreadable_diagnostic(file_name, decomp_dir, effect, exc),
        logger=_LOG,
    )


@dataclass(frozen=True)
class _Variable:
    """One comparable quantity and its column on each side."""

    level: str
    name: str
    source_column: str
    novomodelo_column: str
    unit: str


#: Turbined plus spilled, novomodelo's outflow; not ``dec_oper_usih``'s
#: defluent flow, which also counts the diversion.
_DECOMP_OUTFLOW_COLUMN = "vazao_turbinada_vertida_m3s"

_HYDRO_VARIABLES: tuple[_Variable, ...] = (
    _Variable("hydro", "generation", "geracao_MW", "generation_mw", "MW"),
    _Variable("hydro", "turbined", "vazao_turbinada_m3s", "turbined_m3s", "m³/s"),
    _Variable("hydro", "spillage", "vazao_vertida_m3s", "spillage_m3s", "m³/s"),
    _Variable("hydro", "outflow", _DECOMP_OUTFLOW_COLUMN, "outflow_m3s", "m³/s"),
    _Variable("hydro", "storage", "volume_util_final_hm3", "useful_storage_hm3", "hm³"),
)

_THERMAL_VARIABLES: tuple[_Variable, ...] = (
    _Variable("thermal", "generation", "geracao_MW", "generation_mw", "MW"),
)

_BUS_VARIABLES: tuple[_Variable, ...] = (
    _Variable("bus", "deficit", "deficit_MW", "deficit_mw", "MW"),
    _Variable("bus", "spot_price", "cmo", "spot_price", "$/MWh"),
    _Variable("bus", "net_import", "intercambio_liquido_MW", "net_import_mw", "MW"),
)

#: (level, ``_Variable.name``) -> the variable name the shared chart layer
#: keys off (``analyze.build_results_dataset``). Storage maps to
#: ``storage_final_hm3`` to match the NEWAVE comparator although the value is
#: *useful* volume — do not "fix" it to the ``_Variable``/column spelling.
_CANONICAL_VARIABLE: dict[tuple[str, str], str] = {
    ("hydro", "generation"): "generation_mw",
    ("hydro", "turbined"): "turbined_m3s",
    ("hydro", "spillage"): "spillage_m3s",
    ("hydro", "outflow"): "outflow_m3s",
    ("hydro", "storage"): "storage_final_hm3",
    ("thermal", "generation"): "generation_mw",
    ("bus", "deficit"): "deficit_mw",
    ("bus", "spot_price"): "spot_price",
    ("bus", "net_import"): "net_import_mw",
}


def _stage_rows(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep the source model's own stage-aggregate rows (``patamar`` null).

    Without them *frame* comes back whole, per-block rows included, so the
    comparison degrades to a computed value instead of an empty frame.
    """
    if "patamar" not in frame.columns:
        return frame
    aggregate = frame.filter(pl.col("patamar").is_null())
    if not aggregate.is_empty():
        return aggregate.drop("patamar")
    _LOG.info(
        "no stage-aggregate rows (patamar null); folding per-block rows by duration"
    )
    return frame


def _weighted_group_mean(
    frame: pl.DataFrame,
    group: list[str],
    columns: list[str],
    *,
    weight_col: str = "probabilidade",
) -> pl.DataFrame:
    """Per-group weighted mean with a zero-weight fallback -- never divide by ~0."""
    weight = pl.col(weight_col)
    weight_sum = weight.sum()
    aggs = [
        pl.when(weight_sum.abs() > 1e-12)
        .then((pl.col(c) * weight).sum() / weight_sum)
        .otherwise(pl.col(c).mean())
        .alias(c)
        for c in columns
    ]
    return frame.group_by(group).agg(aggs).sort(group)


def _scenario_mean(
    frame: pl.DataFrame,
    key: str,
    columns: list[str],
    *,
    entity_column: str | list[str] | None,
    probabilities: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Average the stage rows over the source model's nodes.

    *entity_column* is ``None`` for a table with one row per stage, a column
    name, or a list of columns for a composite key (an interchange corridor's
    ``(codigo_submercado_de, codigo_submercado_para)``).

    With *probabilities* (:func:`_scenario_probabilities`) the fold is the
    probability-weighted mean over *frame*'s ``cenario`` openings, since the
    fan stage's openings are not equiprobable; a scenario absent from
    *probabilities* weighs 1.0 rather than being dropped. ``None``, an empty
    lookup, or a *frame* with no ``cenario`` column keeps the plain mean.
    """
    present = [c for c in columns if c in frame.columns]
    if entity_column is None:
        entity_columns: list[str] = []
    elif isinstance(entity_column, str):
        entity_columns = [entity_column]
    else:
        entity_columns = list(entity_column)
    group = [key, *entity_columns]

    if (
        probabilities is None
        or probabilities.is_empty()
        or "cenario" not in frame.columns
    ):
        return (
            frame.group_by(group)
            .agg([pl.col(c).mean().alias(c) for c in present])
            .sort(group)
        )

    joined = (
        frame.with_columns(pl.col(key).cast(pl.Int64), pl.col("cenario").cast(pl.Int64))
        .join(
            probabilities.rename({"estagio": key}),
            on=[key, "cenario"],
            how="left",
        )
        .with_columns(pl.col("probabilidade").fill_null(1.0))
    )
    return _weighted_group_mean(joined, group, present)


_SCENARIO_PROBABILITY_SCHEMA: dict[str, type[pl.DataType]] = {
    "estagio": pl.Int64,
    "cenario": pl.Int64,
    "probabilidade": pl.Float64,
}


def _relato2_costs(decomp_dir: Path) -> pl.DataFrame:
    """``relato2``'s cost rows, or empty without them.

    A deck with no scenario fan writes no ``relato2``, so its absence or a
    missing cost table is a finding only when :func:`_has_scenario_fan`.
    """
    try:
        return read_relato2_costs(decomp_dir)
    except FileNotFoundError as exc:
        if _has_scenario_fan(decomp_dir):
            _emit_missing("relato2.rvN", decomp_dir, _RELATO2_EFFECT)
        else:
            _LOG.info("No relato2.rvN, and no scenario fan: %s", exc)
    except ValueError as exc:
        if _has_scenario_fan(decomp_dir):
            _emit_unreadable("relato2.rvN", decomp_dir, _RELATO2_EFFECT, exc)
        else:
            _LOG.info("relato2.rvN unread, and no scenario fan: %s", exc)
    return pl.DataFrame()


def _has_scenario_fan(decomp_dir: Path) -> bool:
    """Whether a stage of ``dec_oper_sist.csv`` holds more than one scenario;
    ``False`` without that table, whose own readers report it."""
    try:
        sist = read_dec_oper_sist(decomp_dir)
    except (FileNotFoundError, ValueError):
        return False
    scenarios = sist.group_by("estagio").agg(pl.col("cenario").n_unique())
    return bool((scenarios["cenario"] > 1).any())


def _union_relato_reports(raw: pl.DataFrame, monthly: pl.DataFrame) -> pl.DataFrame:
    """Union ``relato``/``relato2`` -- relato2 wins for stages it covers."""
    if monthly.is_empty():
        return raw
    if raw.is_empty():
        return monthly
    fan_stages = monthly["estagio"].unique().to_list()
    return pl.concat(
        [raw.filter(~pl.col("estagio").is_in(fan_stages)), monthly],
        how="diagonal_relaxed",
    )


def _scenario_probabilities(decomp_dir: Path) -> pl.DataFrame:
    """Real per-(stage, scenario) tree probabilities, from ``relato``/``relato2``.

    The ``dec_oper_*`` tables carry a ``cenario`` index but no
    ``probabilidade``; their indices align with the
    ``relatorio_operacao_custos`` table of ``relato`` (the weekly stages) and
    ``relato2`` (the fan stage), unioned as in :func:`_cost_frames`. Built
    once by :func:`build_decomp_dataset`, since parsing ``relato2`` is not
    free.

    Empty, so :func:`_scenario_mean` keeps its plain mean, when neither report
    gives a cost table; never raises.
    """
    try:
        raw = read_relato_costs(decomp_dir)
    except FileNotFoundError:
        _emit_missing("relato.rvN", decomp_dir, _RELATO_MISSING_EFFECT)
        raw = pl.DataFrame()
    except ValueError as exc:
        _emit_unreadable("relato.rvN", decomp_dir, _RELATO_COSTS_UNREADABLE_EFFECT, exc)
        raw = pl.DataFrame()

    monthly = _relato2_costs(decomp_dir)

    if raw.is_empty() and monthly.is_empty():
        return pl.DataFrame(schema=_SCENARIO_PROBABILITY_SCHEMA)
    combined = _union_relato_reports(raw, monthly)

    return (
        combined.select("estagio", "cenario", "probabilidade")
        .unique()
        .cast(pl.Schema(_SCENARIO_PROBABILITY_SCHEMA))
        .sort(["estagio", "cenario"])
    )


def _result_comparisons(
    source: pl.DataFrame,
    novomodelo: pl.DataFrame,
    variables: tuple[_Variable, ...],
    *,
    names: dict[int, str],
) -> list[ResultComparison]:
    """Join one level's two frames into ``ResultComparison`` rows."""
    if source.is_empty():
        return []
    joined = source.join(novomodelo, on=["entity_id", "stage_id"], how="inner")
    if joined.is_empty():
        return []

    applicable = [
        var
        for var in variables
        if var.source_column in joined.columns
        and var.novomodelo_column in joined.columns
    ]
    if not applicable:
        return []

    results: list[ResultComparison] = []
    for row in joined.iter_rows(named=True):
        entity_id = int(row["entity_id"])
        stage = int(row["stage_id"])
        newave_code = int(row["newave_code"])
        entity_name = names.get(entity_id, "")
        for var in applicable:
            nw_val = row[var.source_column]
            novomodelo_val = row[var.novomodelo_column]
            if any(v is None or math.isnan(v) for v in (nw_val, novomodelo_val)):
                continue
            nw_value = float(nw_val)
            novomodelo_value = float(novomodelo_val)
            abs_diff, rel_diff = result_diff(nw_value, novomodelo_value)
            results.append(
                ResultComparison(
                    entity_type=var.level,
                    entity_name=entity_name,
                    newave_code=newave_code,
                    novomodelo_id=entity_id,
                    stage=stage,
                    variable=_CANONICAL_VARIABLE[(var.level, var.name)],
                    newave_value=nw_value,
                    novomodelo_value=novomodelo_value,
                    abs_diff=abs_diff,
                    rel_diff=rel_diff,
                )
            )
    return results


def _hydro_productivity_results(
    hydro_results: Sequence[ResultComparison],
) -> list[ResultComparison]:
    """Per-(plant, stage) realized productivity, generation / turbined, from
    the hydro rows of :func:`_result_comparisons`.

    A plant/stage whose turbined flow is at or below
    :data:`~novomodelo_bridge.novomodelo.hydro_derived.MIN_TURBINED_M3S` on
    either side, or missing on one, is dropped, never null-kept, as in the NEWAVE
    comparator's ``_compare_hydros``. Append the rows to the main ``results``
    list: no ``PercentileData`` field holds them, and
    :func:`novomodelo_bridge.comparators.analyze.build_results_dataset`
    filters ``results`` for ``variable == "productivity_mw_per_m3s"``.
    """
    generation: dict[tuple[int, int], tuple[float, float, int, str]] = {}
    turbined: dict[tuple[int, int], tuple[float, float]] = {}
    for r in hydro_results:
        if r.entity_type != "hydro":
            continue
        key = (r.newave_code, r.stage)
        if r.variable == "generation_mw":
            generation[key] = (
                r.newave_value,
                r.novomodelo_value,
                r.novomodelo_id,
                r.entity_name,
            )
        elif r.variable == "turbined_m3s":
            turbined[key] = (r.newave_value, r.novomodelo_value)

    productivity: list[ResultComparison] = []
    for key, (nw_gen, cb_gen, novomodelo_id, name) in sorted(generation.items()):
        turb = turbined.get(key)
        if turb is None:
            continue
        nw_turb, cb_turb = turb
        if nw_turb <= MIN_TURBINED_M3S or cb_turb <= MIN_TURBINED_M3S:
            continue
        nw_code, stage = key
        nw_value = nw_gen / nw_turb
        novomodelo_value = cb_gen / cb_turb
        abs_diff, rel_diff = result_diff(nw_value, novomodelo_value)
        productivity.append(
            ResultComparison(
                entity_type="hydro",
                entity_name=name,
                newave_code=nw_code,
                novomodelo_id=novomodelo_id,
                stage=stage,
                variable="productivity_mw_per_m3s",
                newave_value=nw_value,
                novomodelo_value=novomodelo_value,
                abs_diff=abs_diff,
                rel_diff=rel_diff,
            )
        )
    return productivity


def reconcile_kdollars_to_reais(value: float) -> float:
    """Convert a native k$ cost value to R$ (×10³).

    Every cost the source model reports (`read_relato_costs`,
    `read_relato2_costs`) is in k$ (thousands of BRL), while novomodelo reports
    costs in R$. This helper is the single conversion site — readers stay in
    native k$, and callers convert once, explicitly. The Overview cost dict is
    in R$ (this factor), ``nw_sin`` in 10⁶ R$ (a further ÷10⁶).
    """
    return value * 1e3


#: :func:`novomodelo_readers.read_novomodelo_convergence`'s schema plus
#: ``upper_bound_best``, so
#: :func:`~novomodelo_bridge.comparators.charts.convergence_chart` reads either
#: side without a source-specific branch.
_CONVERGENCE_SCHEMA: dict[str, type[pl.DataType]] = {
    "iteration": pl.Int64,
    "lower_bound": pl.Float64,
    "upper_bound": pl.Float64,
    "upper_bound_best": pl.Float64,
}


def _decomp_convergence_frame(decomp_dir: Path) -> pl.DataFrame:
    """DECOMP's ``relato.convergencia`` bounds in :data:`_CONVERGENCE_SCHEMA`.

    ``zsup`` is the lowest upper bound so far and the relato prints no
    per-iteration one, so ``zsup`` is ``upper_bound_best`` and
    ``upper_bound`` stays null. Iterations stay 1-based as reported, no
    offset. Without a readable relato the frame is empty and the chart shows
    Novomodelo alone.
    """
    try:
        source = read_relato_convergence(decomp_dir)
    except FileNotFoundError:
        _emit_missing("relato.rvN", decomp_dir, _RELATO_MISSING_EFFECT)
        return pl.DataFrame(schema=_CONVERGENCE_SCHEMA)
    except ValueError as exc:
        _emit_unreadable(
            "relato.rvN", decomp_dir, _RELATO_CONVERGENCE_UNREADABLE_EFFECT, exc
        )
        return pl.DataFrame(schema=_CONVERGENCE_SCHEMA)

    columns = {c.lower(): c for c in source.columns}
    # zinf/zsup are k$ like every DECOMP cost and novomodelo's bounds are R$;
    # without the factor DECOMP's bounds sit ~1000x below novomodelo's.
    k_to_r = reconcile_kdollars_to_reais(1.0)
    return source.select(
        pl.col(columns["iteracao"]).cast(pl.Int64).alias("iteration"),
        (pl.col(columns["zinf"]).cast(pl.Float64) * k_to_r).alias("lower_bound"),
        pl.lit(None, dtype=pl.Float64).alias("upper_bound"),
        (pl.col(columns["zsup"]).cast(pl.Float64) * k_to_r).alias("upper_bound_best"),
    )


def _hydro_side(
    decomp_dir: Path,
    id_map_hydro: dict[int, int],
    *,
    probabilities: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, list[int]]:
    """Per-(hydro, stage) ``dec_oper_usih`` means, weighted by *probabilities*
    as in :func:`_scenario_mean`; empty, with no unmapped code, without the
    table."""
    table = read_or_note(
        read_dec_oper_usih, "dec_oper_usih.csv", decomp_dir, DEC_OPER_USIH_EFFECT
    )
    if table is None:
        return pl.DataFrame(), []
    frame = _stage_rows(table).with_columns(
        (
            pl.col("vazao_turbinada_m3s").cast(pl.Float64)
            + pl.col("vazao_vertida_m3s").cast(pl.Float64)
        ).alias(_DECOMP_OUTFLOW_COLUMN)
    )
    columns = [v.source_column for v in _HYDRO_VARIABLES]
    aggregated = _scenario_mean(
        frame,
        "estagio",
        columns,
        entity_column="codigo_usina",
        probabilities=probabilities,
    )
    return _map_entities(aggregated, "codigo_usina", id_map_hydro)


def _thermal_side(
    decomp_dir: Path,
    id_map_thermal: dict[int, int],
    *,
    probabilities: pl.DataFrame | None = None,
    gnl_codes: Collection[int] = (),
) -> tuple[pl.DataFrame, list[int]]:
    """Per-(thermal, stage) ``dec_oper_usit`` means, as :func:`_hydro_side`;
    the plants of *gnl_codes* that table lacks come from ``dec_oper_gnl``."""
    frames: list[pl.DataFrame] = []
    table = read_or_note(
        read_dec_oper_usit, "dec_oper_usit.csv", decomp_dir, DEC_OPER_USIT_EFFECT
    )
    if table is not None:
        frames.append(_stage_rows(table))
    if gnl_codes:
        gnl = read_or_note(
            read_dec_oper_gnl, "dec_oper_gnl.csv", decomp_dir, _DEC_OPER_GNL_EFFECT
        )
        if gnl is not None:
            listed = [] if table is None else table["codigo_usina"].unique().to_list()
            frames.append(
                _stage_rows(gnl).filter(
                    pl.col("codigo_usina").is_in(sorted(set(gnl_codes) - set(listed)))
                )
            )
    if not frames:
        return pl.DataFrame(), []
    frame = pl.concat(frames, how="diagonal_relaxed")
    columns = [v.source_column for v in _THERMAL_VARIABLES]
    aggregated = _scenario_mean(
        frame,
        "estagio",
        columns,
        entity_column="codigo_usina",
        probabilities=probabilities,
    )
    return _map_entities(aggregated, "codigo_usina", id_map_thermal)


def _bus_side(
    decomp_dir: Path,
    id_map_bus: dict[int, int],
    *,
    probabilities: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, list[int]]:
    """Per-(bus, stage) ``dec_oper_sist`` means, as :func:`_hydro_side`."""
    table = read_or_note(
        read_dec_oper_sist, "dec_oper_sist.csv", decomp_dir, DEC_OPER_SIST_EFFECT
    )
    if table is None:
        return pl.DataFrame(), []
    frame = _stage_rows(table)
    columns = [v.source_column for v in _BUS_VARIABLES]
    aggregated = _scenario_mean(
        frame,
        "estagio",
        columns,
        entity_column="codigo_submercado",
        probabilities=probabilities,
    )
    return _map_entities(aggregated, "codigo_submercado", id_map_bus)


# --- interchange corridor -> line ---
#
# DECOMP reports exchange per submarket-pair corridor (``dec_oper_interc``),
# the case per directed line (``system/lines.json``, ``net_flow_mw``); the
# conversion writes one line per ``IA`` pair, so each corridor is one line, a
# corridor to the transhipment bus included.
#
# Out-of-file column/direction contracts the orientation depends on:
# - ``system/lines.json`` keys endpoints ``source_bus_id``/``target_bus_id``,
#   not ``from_bus``/``to_bus`` (``convert_lines`` on both tracks).
# - ``net_flow_mw`` is positive in the line's own ``source_bus_id ->
#   target_bus_id`` direction (``comparators/code_alignment.py``'s ``LineEnds``).
# - ``dec_oper_interc`` (``idecomp`` 1.14) names its corridor endpoints
#   ``codigo_submercado_de``/``codigo_submercado_para`` (not
#   ``submercado_de``/``submercado_para``). The transhipment node has no ``SB``
#   code: its endpoint comes with a null code and only
#   ``nome_submercado_de``/``nome_submercado_para``.


#: Stand-in code, in the unresolved-corridor report, for an endpoint
#: ``dec_oper_interc`` names without an ``SB`` code.
_NO_SB_CODE = -1

_INTERC_ENDPOINTS = [
    "codigo_submercado_de",
    "nome_submercado_de",
    "codigo_submercado_para",
    "nome_submercado_para",
]


def _corridor_bus(
    code: float | None, name: str | None, id_map: DecompIdMap
) -> int | None:
    """Bus id of a corridor endpoint, by ``SB`` code or else by name; ``None``
    when neither resolves."""
    try:
        if code is not None:
            return id_map.bus_id(int(code))
        if name is not None:
            return id_map.bus_id_by_name(name)
    except KeyError:
        return None
    return None


def _interc_side(
    decomp_dir: Path,
    deck_lines: Sequence[LineEnds],
    id_map: DecompIdMap,
    *,
    probabilities: pl.DataFrame | None = None,
) -> tuple[dict[tuple[int, int], float], list[tuple[int, int]]]:
    """DECOMP's interchange net flow of each deck line per ``(line code, 0-based
    stage)``, positive from the line's source bus to its target bus.

    ``dec_oper_interc`` is folded like every other ``_*_side`` table, keyed by
    the corridor endpoints, and each corridor is oriented onto its line by
    :func:`~novomodelo_bridge.comparators.code_alignment.line_flows`. An
    endpoint resolves by its ``SB`` code, or by name where the code is null
    (the transhipment node).

    The value is ``intercambio_origem_MW``, the flow at the corridor's origin:
    a novomodelo line has no loss model, so ``perdas_MW`` is not subtracted
    and the post-loss ``intercambio_destino_MW`` is not the comparable figure.
    DECOMP reports each interface as two corridors, one per direction; both
    add up on the same line with opposite signs to
    ``flow(de -> para) - flow(para -> de)``, the lossless ``net_flow_mw``.

    A corridor with an endpoint that resolves to no bus, or whose buses no deck
    line joins, is returned as an unresolved
    ``(codigo_submercado_de, codigo_submercado_para)`` pair, a code-less
    endpoint as :data:`_NO_SB_CODE`.
    """
    frame = _stage_rows(read_dec_oper_interc(decomp_dir))
    aggregated = _scenario_mean(
        frame,
        "estagio",
        ["intercambio_origem_MW", "perdas_MW"],
        entity_column=_INTERC_ENDPOINTS,
        probabilities=probabilities,
    )
    if aggregated.is_empty():
        return {}, []

    joined = {(line.source_bus, line.target_bus) for line in deck_lines}
    joined |= {(target, source) for source, target in joined}
    unresolved: set[tuple[int, int]] = set()
    rows: list[tuple[int, int, int, float]] = []
    for row in aggregated.iter_rows(named=True):
        de_raw = row["codigo_submercado_de"]
        para_raw = row["codigo_submercado_para"]
        bus_de = _corridor_bus(de_raw, row["nome_submercado_de"], id_map)
        bus_para = _corridor_bus(para_raw, row["nome_submercado_para"], id_map)
        if bus_de is None or bus_para is None or (bus_de, bus_para) not in joined:
            unresolved.add(
                (
                    int(de_raw) if de_raw is not None else _NO_SB_CODE,
                    int(para_raw) if para_raw is not None else _NO_SB_CODE,
                )
            )
            continue
        rows.append(
            (
                bus_de,
                bus_para,
                int(row["estagio"]) - 1,
                float(row["intercambio_origem_MW"]),
            )
        )
    return line_flows(rows, deck_lines), sorted(unresolved)


# --- line ResultComparison rows ---


def _line_result_comparisons(
    decomp_dir: Path,
    novomodelo_output_dir: Path,
    id_map: DecompIdMap,
    lines: LineAlignment,
    *,
    probabilities: pl.DataFrame | None = None,
) -> tuple[list[ResultComparison], list[SideValue], list[list[int]]]:
    """Compare DECOMP's interchange on each paired line with Novomodelo's
    per-line means, in the case's direction; a line only one side has keeps its
    own flow, outside the comparison.

    Returns the result rows, the lone lines' values and the unresolved corridors
    (:func:`_interc_side`). ``newave_code`` is the placeholder ``0``, as on the
    SIN rows (:func:`_energy_balance_frames`): a line joins two subsystems, so
    no single source-model code fits. The rows of a line on a tied loop come
    back under the tied-route variable
    (:func:`~novomodelo_bridge.comparators.line_ties.mark_tied_lines`).
    """
    effect = "the report leaves out DECOMP's interchange on the lines."
    deck_flows: dict[tuple[int, int], float] = {}
    unresolved: list[tuple[int, int]] = []
    try:
        deck_flows, unresolved = _interc_side(
            decomp_dir,
            [*(pair.reference for pair in lines.pairs), *lines.only_in_reference],
            id_map,
            probabilities=probabilities,
        )
    except FileNotFoundError:
        _emit_missing("dec_oper_interc.csv", decomp_dir, effect)
    except ValueError as exc:
        _emit_unreadable("dec_oper_interc.csv", decomp_dir, effect, exc)

    case_flows: dict[tuple[int, int], float] = {}
    for row in novomodelo_readers.read_novomodelo_line_means(
        novomodelo_output_dir
    ).iter_rows(named=True):
        value = row["net_flow_mw"]
        if value is not None and not math.isnan(value):
            case_flows[(int(row["entity_id"]), int(row["stage_id"]))] = float(value)

    results: list[ResultComparison] = []
    for pair in sorted(lines.pairs, key=lambda pair: pair.compared.code):
        for (code, stage), value in sorted(deck_flows.items()):
            novomodelo_value = case_flows.get((pair.compared.code, stage))
            if code != pair.reference.code or novomodelo_value is None:
                continue
            nw_value = -value if pair.reversed else value
            abs_diff, rel_diff = result_diff(nw_value, novomodelo_value)
            results.append(
                ResultComparison(
                    entity_type="line",
                    entity_name=pair.reference.name,
                    newave_code=0,
                    novomodelo_id=pair.compared.code,
                    stage=stage,
                    variable="net_flow_mw",
                    newave_value=nw_value,
                    novomodelo_value=novomodelo_value,
                    abs_diff=abs_diff,
                    rel_diff=rel_diff,
                )
            )
    return (
        mark_tied_lines(results, novomodelo_output_dir),
        line_side_values(lines, deck_flows, case_flows),
        [list(pair) for pair in unresolved],
    )


_NW_MARKET_COLUMNS: tuple[str, ...] = (
    "demanda_MW",
    "geracao_hidroeletrica_MW",
    "geracao_termica_MW",
    "geracao_termica_antecipada_MW",
    "geracao_eolica_MW",
    "geracao_pequenas_usinas_MW",
    "deficit_MW",
    "ena_MWmes",
    "earm_final_MWmes",
)


def _empty_market_frame() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "newave_code": pl.Int64,
            "stage": pl.Int64,
            "variable": pl.Utf8,
            "value": pl.Float64,
        }
    )


def _energy_balance_frames(
    decomp_dir: Path,
    bus_codes: dict[int, int],
    *,
    stage_hours: Mapping[int, float],
    extra_demand: Mapping[tuple[int, int], float] | None = None,
    probabilities: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """The Energy Balance tab's DECOMP-side ``(nw_market, nw_net_load, nw_sin)``.

    Each is a long ``newave_code``/``stage``/``variable``/``value`` frame
    :func:`~novomodelo_bridge.comparators.report_builder.build_energy_balance_tab`
    reads: ``GHTOT``/``GTERM``/``DEFT`` (``charts._BALANCE_VARS``),
    ``NET_LOAD`` and ``EARMF``/``ENA``. The tab's ``EXCESSO`` has no DECOMP
    source (neither ``dec_oper_sist`` nor ``relato.balanco_energetico``
    carries an excess column), so it is omitted, not fabricated, and that
    panel shows Novomodelo alone.

    ``newave_code`` is the **Novomodelo bus id** (via *bus_codes*,
    ``{codigo_submercado: novomodelo_bus_id}``), not ``codigo_submercado``:
    ``build_energy_balance_tab`` joins on the bus id. ``nw_sin`` sums every
    submarket. ``stage`` stays the 1-based ``estagio``, not rebased like
    :func:`_map_entities`, to match the charts' ``nw_offset = 1``.

    *stage_hours* (``{estagio: hours}``) turns ``ena_MWmes``, energy over the
    stage, into the stage-mean MW the Novomodelo series is in. *extra_demand*
    (``{(codigo_submercado, estagio): MW}``) is load the converted case
    places on a bus but ``demanda_MW`` leaves out (the ANDE load); it is
    added before NET_LOAD is formed.
    """
    empty = _empty_market_frame()
    table = read_or_note(
        read_dec_oper_sist, "dec_oper_sist.csv", decomp_dir, DEC_OPER_SIST_EFFECT
    )
    if table is None:
        return empty, empty, empty
    frame = _stage_rows(table)
    if frame.is_empty() or "codigo_submercado" not in frame.columns:
        return empty, empty, empty

    aggregated = _scenario_mean(
        frame,
        "estagio",
        list(_NW_MARKET_COLUMNS),
        entity_column="codigo_submercado",
        probabilities=probabilities,
    )
    present = set(aggregated.columns)
    if extra_demand and "demanda_MW" in present:
        extra = pl.DataFrame(
            {
                "codigo_submercado": [code for code, _ in extra_demand],
                "estagio": [stage for _, stage in extra_demand],
                "_extra_demand": list(extra_demand.values()),
            },
            schema={
                "codigo_submercado": pl.Int64,
                "estagio": pl.Int64,
                "_extra_demand": pl.Float64,
            },
        )
        aggregated = (
            aggregated.with_columns(
                pl.col("codigo_submercado").cast(pl.Int64),
                pl.col("estagio").cast(pl.Int64),
            )
            .join(extra, on=["codigo_submercado", "estagio"], how="left")
            .with_columns(
                (pl.col("demanda_MW") + pl.col("_extra_demand").fill_null(0.0)).alias(
                    "demanda_MW"
                )
            )
            .drop("_extra_demand")
        )

    mapped = aggregated.with_columns(
        pl.col("codigo_submercado")
        .map_elements(lambda c: bus_codes.get(int(c)), return_dtype=pl.Int64)
        .alias("newave_code"),
        pl.col("estagio").cast(pl.Int64).alias("stage"),
    ).filter(pl.col("newave_code").is_not_null())

    # GTERM adds the anticipated thermal column: Novomodelo's ``thermal_gen_mw``
    # already includes anticipated GNL generation.
    market_exprs: list[tuple[str, pl.Expr]] = []
    if "geracao_hidroeletrica_MW" in present:
        market_exprs.append(("GHTOT", pl.col("geracao_hidroeletrica_MW")))
    if "geracao_termica_MW" in present and "geracao_termica_antecipada_MW" in present:
        market_exprs.append(
            (
                "GTERM",
                pl.col("geracao_termica_MW") + pl.col("geracao_termica_antecipada_MW"),
            )
        )
    if "deficit_MW" in present:
        market_exprs.append(("DEFT", pl.col("deficit_MW")))

    if market_exprs and not mapped.is_empty():
        wide = mapped.select(
            "newave_code",
            "stage",
            *[expr.alias(name) for name, expr in market_exprs],
        )
        nw_market = wide.unpivot(
            on=[name for name, _ in market_exprs],
            index=["newave_code", "stage"],
            variable_name="variable",
            value_name="value",
        ).with_columns(pl.col("value").cast(pl.Float64))
    else:
        nw_market = _empty_market_frame()

    non_controllable = {"demanda_MW", "geracao_eolica_MW", "geracao_pequenas_usinas_MW"}
    if non_controllable <= present and not mapped.is_empty():
        nw_net_load = mapped.select(
            "newave_code",
            "stage",
            pl.lit("NET_LOAD").alias("variable"),
            (
                pl.col("demanda_MW")
                - pl.col("geracao_eolica_MW")
                - pl.col("geracao_pequenas_usinas_MW")
            )
            .cast(pl.Float64)
            .alias("value"),
        )
    else:
        nw_net_load = _empty_market_frame()

    # The transhipment bus has no ``codigo_submercado`` (``IA`` names it), so
    # the sum excludes it with no filter; ``newave_code`` 0 is the SIN
    # placeholder, as in ``read_medias_sin``.
    system_energy = {"earm_final_MWmes", "ena_MWmes"}
    if system_energy <= present:
        hours = pl.DataFrame(
            {"estagio": list(stage_hours), "_hours": list(stage_hours.values())},
            schema={"estagio": pl.Int64, "_hours": pl.Float64},
        )
        sin_agg = (
            aggregated.group_by(pl.col("estagio").cast(pl.Int64))
            .agg(
                pl.col("earm_final_MWmes").sum().alias("EARMF"),
                pl.col("ena_MWmes").sum().alias("ENA"),
            )
            .join(hours, on="estagio", how="left")
            .with_columns(pl.col("ENA") * MEAN_MONTH_HOURS / pl.col("_hours"))
            .drop("_hours")
        )
        nw_sin = (
            sin_agg.unpivot(
                on=["EARMF", "ENA"], index=["estagio"], variable_name="variable"
            )
            .drop_nulls("value")
            .with_columns(
                pl.lit(0).cast(pl.Int64).alias("newave_code"),
                pl.col("estagio").cast(pl.Int64).alias("stage"),
                pl.col("value").cast(pl.Float64),
            )
            .select("newave_code", "stage", "variable", "value")
            .sort("stage", "variable")
        )
    else:
        nw_sin = _empty_market_frame()

    return nw_market, nw_net_load, nw_sin


# --- Overview cost metadata (nw_costs / nw_sin cost rows) ---

#: Parcels the report itemizes, with the contract balance; idecomp's
#: ``violacao_turbinamento_*`` are the turbining parcels the report prints
#: beside the spillage ones, not bound violations.
_ITEMIZED_PARCELS: tuple[str, ...] = (
    "geracao_termica",
    "contratos",
    "violacao_desvio",
    "penalidade_vertimento_reservatorio",
    "penalidade_vertimento_fio",
    "violacao_turbinamento_reservatorio",
    "violacao_turbinamento_fio",
    "penalidade_intercambio",
)

#: Stage-cost parts priced here, nominal k$, beside the itemized parcels.
_DERIVED_PARCELS: tuple[str, ...] = ("deficit", "folga")

#: ``(display_label, source_columns...)`` for the ``nw_costs`` NPV dict, keyed
#: by the ``charts._COST_MAP`` source-model labels.
_NW_COST_LABELS: tuple[tuple[str, ...], ...] = (
    ("DEFICIT", "deficit"),
    ("CONTRATOS", "contratos"),
    ("INTERCAMBIO", "penalidade_intercambio"),
    (
        "VERTIMENTO",
        "penalidade_vertimento_reservatorio",
        "penalidade_vertimento_fio",
    ),
    (
        "TURBINAMENTO UHE",
        "violacao_turbinamento_reservatorio",
        "violacao_turbinamento_fio",
    ),
    ("VIOLACAO DESVIO", "violacao_desvio"),
    ("FOLGA RESTRICOES", "folga"),
)

#: The thermal entry of ``nw_costs`` as the report prints it, GNL at delivery.
_DELIVERY_THERMAL_LABELS: tuple[tuple[str, ...], ...] = (
    ("GERACAO TERMICA", "geracao_termica"),
)

#: The thermal entries on DECOMP's decision basis: the thermal cost without
#: GNL, and the GNL generation committed within the study, at its decision
#: stage.
_DECISION_THERMAL_LABELS: tuple[tuple[str, ...], ...] = (
    ("TERMICA SEM GNL", "termica_sem_gnl"),
    ("GNL COMANDADO", "gnl_comandado"),
)

#: Per-(stage, scenario) GNL costs, nominal k$: delivered within the study
#: (``dec_oper_gnl``) and committed within it (``relgnl``).
_GNL_PARCELS: tuple[str, ...] = ("gnl_entregue", "gnl_comandado")

#: ``nw_sin`` variable token -> source column, for the per-stage cost rows
#: ``charts._extract_stage_cost_series`` reads. Matches MEDIAS-SIN's tokens on
#: the newave side of ``compare newave``; nominal, like Novomodelo's per-stage
#: costs, and with GNL at commitment, as Novomodelo books it.
_NW_SIN_COST_TOKENS: tuple[tuple[str, str], ...] = (
    ("COPER", "custo_presente_decisao"),
    ("CUSTO_FUTURO", "custo_futuro"),
    ("CTERM", "termica_decisao"),
)


def _probability_weighted_stage_cost(
    frame: pl.DataFrame, columns: list[str]
) -> pl.DataFrame:
    """Per-stage **expected** cost, weighting scenarios by the ``probabilidade``
    of *frame* itself; the unweighted mean when that column is absent or a
    stage's weights sum to ~0."""
    present = [c for c in columns if c in frame.columns]
    if frame.is_empty() or "estagio" not in frame.columns:
        return frame
    if "probabilidade" not in frame.columns:
        return (
            frame.group_by("estagio")
            .agg([pl.col(c).mean().alias(c) for c in present])
            .sort("estagio")
        )
    return _weighted_group_mean(frame, ["estagio"], present)


def _deficit_step_cost(
    costs: Sequence[float], depths_mw: Sequence[float | None], deficit_mw: float
) -> float:
    """R$/h (R$/MWh x MW) of *deficit_mw* filling the steps in order, each up to
    its depth; a ``None`` depth is unbounded and the excess past the last finite
    depth costs the last step's cost."""
    remaining = deficit_mw
    total = 0.0
    for cost, depth in zip(costs, depths_mw, strict=True):
        taken = remaining if depth is None else min(remaining, depth)
        total += taken * cost
        remaining -= taken
    return total + remaining * costs[-1]


def _deficit_cost(
    decomp_dir: Path, deficit_curves_by_code: Mapping[int, BusDeficitCurve]
) -> pl.DataFrame | None:
    """Per-(stage, scenario) deficit cost, k$: each block's ``deficit_MW``
    priced step by step from the subsystem's ``CD`` curves (R$/h,
    :func:`_deficit_step_cost`) x ``duracao`` (h), R$ -> k$.

    The report prints no deficit parcel, so it is priced here from
    ``dec_oper_sist``. Deficit in a subsystem without a ``CD`` curve stays in the
    unitemized slack, and so does every deficit when ``dec_oper_sist`` is
    unavailable (``None``) or reports a block the deck's calendar lacks.
    """
    sist = read_or_note(
        read_dec_oper_sist, "dec_oper_sist.csv", decomp_dir, DEC_OPER_SIST_EFFECT
    )
    if sist is None:
        return None
    blocks = sist.filter(pl.col("patamar").is_not_null() & (pl.col("deficit_MW") > 0.0))
    priced_codes = list(deficit_curves_by_code)
    unpriced = (
        blocks.select(
            pl.col("codigo_submercado").cast(pl.Int64), pl.col("nome_submercado")
        )
        .unique("codigo_submercado")
        .filter(~pl.col("codigo_submercado").is_in(priced_codes))
        .sort("codigo_submercado")
    )
    if not unpriced.is_empty():
        emit(
            Diagnostic(
                code="decomp-deficit-unpriced",
                severity=Severity.WARNING,
                category="Compare data",
                title=f"Deficit in subsystems without a CD cost ({unpriced.height})",
                summary=(
                    "DECOMP reports deficit in the listed subsystems, which "
                    "have no CD record in dadger.rvN, so the cost breakdown "
                    "leaves their deficit cost in the unitemized constraint "
                    "slack."
                ),
                table=DiagnosticTable(
                    columns=["Code", "Name"],
                    rows=[list(row) for row in unpriced.iter_rows()],
                    justify=["right", "left"],
                ),
            ),
            logger=_LOG,
        )
    priced = blocks.filter(pl.col("codigo_submercado").is_in(priced_codes))
    rates: list[float] = []
    for code, estagio, patamar, deficit_mw in priced.select(
        "codigo_submercado",
        pl.col("estagio").cast(pl.Int64),
        pl.col("patamar").cast(pl.Int64),
        "deficit_MW",
    ).iter_rows():
        curve = deficit_curves_by_code[code]
        depths = curve.depths_mw
        if not 1 <= estagio <= len(depths) or not 1 <= patamar <= len(
            depths[estagio - 1]
        ):
            _emit_unreadable(
                "dec_oper_sist.csv",
                decomp_dir,
                DEC_OPER_SIST_EFFECT,
                ValueError(
                    f"dec_oper_sist.csv gives subsystem {code} a deficit at "
                    f"estagio {estagio}, patamar {patamar}, which the deck's "
                    "calendar does not have."
                ),
            )
            return None
        rates.append(
            _deficit_step_cost(
                curve.costs, depths[estagio - 1][patamar - 1], deficit_mw
            )
        )
    return (
        priced.with_columns(pl.Series("rate", rates, dtype=pl.Float64))
        .group_by("estagio", "cenario")
        .agg(
            (pl.col("rate") * pl.col("duracao") / reconcile_kdollars_to_reais(1.0))
            .sum()
            .alias("deficit")
        )
    )


def _gnl_costs(decomp_dir: Path) -> pl.DataFrame | None:
    """Per-(stage, scenario) GNL costs, nominal k$, or ``None`` after the
    finding for a missing or unreadable report.

    ``gnl_entregue`` is the cost of the GNL generation delivered in the stage,
    which the report's thermal parcel holds (``dec_oper_gnl``'s stage rows).
    ``gnl_comandado`` is the cost of the generation the stage commits for
    later delivery (``relgnl``'s periods, less those committed before the
    study, marked ``*``, and the monthly summary line).
    """
    delivered = read_or_note(
        read_dec_oper_gnl, "dec_oper_gnl.csv", decomp_dir, _DEC_OPER_GNL_EFFECT
    )
    signalled = read_or_note(
        read_relgnl_operation, "relgnl.rvN", decomp_dir, _GNL_COST_EFFECT
    )
    if delivered is None or signalled is None:
        return None
    keys = ["estagio", "cenario"]
    period = pl.col("semana").str.strip_chars()
    return (
        delivered.filter(pl.col("patamar").is_null())
        .group_by(keys)
        .agg(pl.col("custo_geracao").sum().alias("gnl_entregue"))
        .join(
            signalled.filter((period != "MENSAL") & ~period.str.ends_with("*"))
            .group_by(keys)
            .agg(pl.col("custo").sum().alias("gnl_comandado")),
            on=keys,
            how="full",
            coalesce=True,
        )
        .with_columns(pl.col(*_GNL_PARCELS).fill_null(0.0))
    )


def _stage_cost_rows(
    relato: pl.DataFrame,
    decomp_dir: Path,
    deficit_curves_by_code: Mapping[int, BusDeficitCurve],
    gnl: pl.DataFrame | None,
) -> pl.DataFrame:
    """*relato*'s cost rows unioned with ``relato2``'s, with the contract
    balance, the priced deficit, the unitemized slack and the present-value
    factor.

    The report's values are native k$; its parcels and ``custo_presente_nominal``
    are nominal, and only ``custo_presente`` is discounted to the study start,
    so ``pv`` is ``custo_presente / custo_presente_nominal``.

    ``contratos`` is the contract term of the stage total. An import counts
    as a cost; an export counts its take-or-pay minimum as a cost and the
    energy above it as revenue, hence the doubled minimum.

    ``folga`` is the nominal stage total less the itemized parcels and the
    deficit: the constraint-slack penalties (RHQ, RHE, RHV, evaporation,
    irrigation) the report does not itemize. It is a sum of non-negative
    penalties, so a negative value is print rounding and reads as zero.

    The report prices GNL generation when it is delivered. *gnl* (from
    :func:`_gnl_costs`, ``None`` for none) moves it to the stage that commits
    it, the basis of DECOMP's own operating cost (``*COP``) and of
    Novomodelo's: ``custo_presente_decisao`` and ``termica_decisao`` are the
    stage total and the thermal cost less the GNL delivered plus the GNL
    committed, and ``termica_sem_gnl`` is the thermal cost without GNL.
    ``folga`` is the same on either basis.
    """
    combined = _union_relato_reports(relato, _relato2_costs(decomp_dir))
    rows = combined.with_columns(
        (
            pl.col("contrato_importacao")
            + 2.0 * pl.col("contrato_exportacao_minimo")
            - pl.col("contrato_exportacao")
        ).alias("contratos")
    )
    deficit = _deficit_cost(decomp_dir, deficit_curves_by_code)
    if deficit is None:
        rows = rows.with_columns(pl.lit(0.0).alias("deficit"))
    else:
        rows = rows.join(deficit, on=["estagio", "cenario"], how="left").with_columns(
            pl.col("deficit").fill_null(0.0)
        )
    if gnl is None:
        rows = rows.with_columns(pl.lit(0.0).alias(c) for c in _GNL_PARCELS)
    else:
        rows = rows.join(gnl, on=["estagio", "cenario"], how="left").with_columns(
            pl.col(*_GNL_PARCELS).fill_null(0.0)
        )
    nominal = pl.col("custo_presente_nominal")
    to_decision = pl.col("gnl_comandado") - pl.col("gnl_entregue")
    return rows.with_columns(
        (nominal - pl.sum_horizontal(_ITEMIZED_PARCELS) - pl.col("deficit"))
        .clip(lower_bound=0.0)
        .alias("folga"),
        pl.when(nominal != 0.0)
        .then(pl.col("custo_presente") / nominal)
        .otherwise(1.0)
        .alias("pv"),
        (pl.col("geracao_termica") - pl.col("gnl_entregue")).alias("termica_sem_gnl"),
        (nominal + to_decision).alias("custo_presente_decisao"),
        (pl.col("geracao_termica") + to_decision).alias("termica_decisao"),
    )


class _DecompCostFrames(NamedTuple):
    """DECOMP's side of the Overview costs (:func:`_cost_frames`)."""

    nw_costs: dict[str, float]
    nw_sin_rows: pl.DataFrame
    #: Present value, R$, of the GNL generation delivered in the study, which
    #: the decision basis leaves out; ``None`` without the GNL reports.
    gnl_delivered: float | None


def _cost_frames(
    decomp_dir: Path,
    deficit_curves_by_code: Mapping[int, BusDeficitCurve],
    *,
    gnl: bool = False,
) -> _DecompCostFrames:
    """DECOMP-side Overview cost metadata: the NPV dict + ``nw_sin`` rows.

    The cost rows are ``relato``'s and ``relato2``'s unioned
    (:func:`_union_relato_reports`), each stage's scenarios weighted by their
    ``probabilidade`` (:func:`_probability_weighted_stage_cost`).
    *deficit_curves_by_code* holds each subsystem's ``CD`` curves, which price
    its deficit step by step, the deficit the report leaves inside the stage
    total (:func:`_stage_cost_rows`).

    - **``nw_costs``** (R$): each parcel discounted by the row's ``pv``, the
      per-stage expectations summed across stages, then
      :func:`reconcile_kdollars_to_reais` -- the present value
      :func:`novomodelo_readers.read_novomodelo_cost_breakdown` reports on the
      Novomodelo side. Categories below 0.01 R$ are excluded, mirroring
      ``newave_readers.read_pmo_cost_breakdown`` and Novomodelo's own floor.
    - **``nw_sin`` rows** (10^6 R$): the nominal per-stage expectations as
      ``COPER``/``CUSTO_FUTURO``/``CTERM`` rows, ``stage`` kept 1-based (the
      consuming charts subtract ``nw_offset``).

    On a deck with GNL plants (*gnl*) both are on DECOMP's decision basis
    (:func:`_stage_cost_rows`): ``nw_costs`` splits the thermal cost into
    ``TERMICA SEM GNL`` and ``GNL COMANDADO``, and ``COPER``/``CTERM`` move GNL
    to its commitment stage. Without GNL plants, or without either GNL
    report, the thermal cost is the report's ``GERACAO TERMICA``.

    A ``relato`` that is missing or has no cost table leaves both frames empty
    after its note, so a ``relato2`` alone never yields partial costs; a missing
    or unreadable ``relato2`` only drops the fan stage(s).
    """
    try:
        relato = read_relato_costs(decomp_dir)
    except FileNotFoundError:
        _emit_missing("relato.rvN", decomp_dir, _RELATO_MISSING_EFFECT)
        return _DecompCostFrames({}, pl.DataFrame(), None)
    except ValueError as exc:
        _emit_unreadable("relato.rvN", decomp_dir, _RELATO_COSTS_UNREADABLE_EFFECT, exc)
        return _DecompCostFrames({}, pl.DataFrame(), None)
    gnl_costs = _gnl_costs(decomp_dir) if gnl else None
    rows = _stage_cost_rows(relato, decomp_dir, deficit_curves_by_code, gnl_costs)
    parcels = [
        *_ITEMIZED_PARCELS,
        *_DERIVED_PARCELS,
        *_GNL_PARCELS,
        "termica_sem_gnl",
        "contrato_exportacao_minimo",
    ]
    discounted = rows.with_columns(pl.col(c) * pl.col("pv") for c in parcels)
    per_stage_pv = _probability_weighted_stage_cost(discounted, parcels)
    totals: dict[str, float] = per_stage_pv.select(
        [pl.col(c).sum().alias(c) for c in parcels]
    ).row(0, named=True)

    thermal_labels = (
        _DELIVERY_THERMAL_LABELS if gnl_costs is None else _DECISION_THERMAL_LABELS
    )
    nw_costs: dict[str, float] = {}
    for label, *columns in (*thermal_labels, *_NW_COST_LABELS):
        value = reconcile_kdollars_to_reais(sum(totals[c] for c in columns))
        if abs(value) > 0.01:
            nw_costs[label] = value

    export_minimum = reconcile_kdollars_to_reais(totals["contrato_exportacao_minimo"])
    if export_minimum > 0.01:
        emit(
            Diagnostic(
                code="decomp-export-contract-cost-convention",
                severity=Severity.WARNING,
                category="Compare data",
                title="Export contract cost higher in DECOMP",
                summary=(
                    "DECOMP counts the take-or-pay minimum of its export "
                    "contracts as a cost and the energy above it as revenue, "
                    "while Novomodelo counts every exported MWh as revenue. "
                    "For the same exports, DECOMP's contract cost in the cost "
                    f"breakdown is 2 × {export_minimum:,.0f} R$ (present "
                    "value) above Novomodelo's."
                ),
            ),
            logger=_LOG,
        )

    per_stage = _probability_weighted_stage_cost(
        rows, [col for _, col in _NW_SIN_COST_TOKENS]
    )
    # k$ -> 10^6 R$ through the single conversion site, never a 1e-3 literal.
    k_to_r6 = reconcile_kdollars_to_reais(1.0) / 1e6
    nw_sin_rows = (
        per_stage.select(
            "estagio",
            *[pl.col(col).alias(var) for var, col in _NW_SIN_COST_TOKENS],
        )
        .unpivot(
            on=[var for var, _ in _NW_SIN_COST_TOKENS],
            index=["estagio"],
            variable_name="variable",
            value_name="value",
        )
        .with_columns(
            pl.lit(0).cast(pl.Int64).alias("newave_code"),
            pl.col("estagio").cast(pl.Int64).alias("stage"),
            (pl.col("value") * k_to_r6).cast(pl.Float64).alias("value"),
        )
        .select("newave_code", "stage", "variable", "value")
        .sort("stage", "variable")
    )

    gnl_delivered = (
        None
        if gnl_costs is None
        else reconcile_kdollars_to_reais(totals["gnl_entregue"])
    )
    return _DecompCostFrames(nw_costs, nw_sin_rows, gnl_delivered)


def _union_cost_rows(nw_sin: pl.DataFrame, cost_rows: pl.DataFrame) -> pl.DataFrame:
    """Add :func:`_cost_frames`'s cost rows beside ``nw_sin``'s EARM/ENA rows,
    never over them. A columnless frame (the dataclass default
    ``pl.DataFrame()``) cannot be concatenated with a typed one, so it counts
    as nothing to add."""
    if not nw_sin.columns:
        return cost_rows
    if not cost_rows.columns:
        return nw_sin
    return pl.concat([nw_sin, cost_rows], how="vertical", rechunk=True)


# --- Performance tab timing metadata ---

#: ``decomp.tim``'s ``Etapa`` -> the key ``charts.performance_metric_cards``
#: reads; ``"Convergencia"``, DECOMP's nested-Benders loop, is the analog of
#: ``newave.tim``'s ``"Calculo da Politica"``.
_DECOMP_TIM_PHASE_MAP: dict[str, str] = {
    "Tempo Total": "Tempo Total",
    "Convergencia": "Calculo da Politica",
}


def _decomp_tim_stages(decomp_dir: Path) -> dict[str, float]:
    """``nw_tim_stages``: DECOMP phase seconds under the
    :data:`_DECOMP_TIM_PHASE_MAP` keys, ``0.0`` for a phase ``decomp.tim``
    lacks; ``{}`` without a readable ``decomp.tim``."""
    try:
        table = read_decomp_tim(decomp_dir)
    except FileNotFoundError:
        _emit_missing("decomp.tim", decomp_dir, _DECOMP_TIM_EFFECT)
        return {}
    except ValueError as exc:
        _emit_unreadable("decomp.tim", decomp_dir, _DECOMP_TIM_EFFECT, exc)
        return {}

    seconds_by_etapa: dict[str, float] = {}
    for row in table.iter_rows(named=True):
        tempo = row["Tempo"]
        seconds_by_etapa[str(row["Etapa"]).strip()] = (
            tempo.total_seconds() if tempo is not None else 0.0
        )
    return {
        key: seconds_by_etapa.get(etapa, 0.0)
        for etapa, key in _DECOMP_TIM_PHASE_MAP.items()
    }


#: Only ``iteration``/``total_seconds``: DECOMP is nested Benders over an
#: explicit tree with no forward/backward pass, so a ``forward_seconds``/
#: ``backward_seconds`` column would be fabricated. Without them
#: ``performance_fwd_bwd_split_chart`` (whose ``has_nw`` guard checks those
#: columns) shows Novomodelo alone.
_DECOMP_TIM_ITERATIONS_SCHEMA: dict[str, type[pl.DataType]] = {
    "iteration": pl.Int64,
    "total_seconds": pl.Float64,
}


def _decomp_tim_iterations(decomp_dir: Path) -> pl.DataFrame:
    """``nw_tim_iterations``: ``relato.convergencia``'s per-iteration seconds,
    empty without a readable relato."""
    empty = pl.DataFrame(schema=_DECOMP_TIM_ITERATIONS_SCHEMA)
    try:
        source = read_relato_convergence(decomp_dir)
    except FileNotFoundError:
        _emit_missing("relato.rvN", decomp_dir, _RELATO_MISSING_EFFECT)
        return empty
    except ValueError as exc:
        _emit_unreadable(
            "relato.rvN", decomp_dir, _RELATO_CONVERGENCE_UNREADABLE_EFFECT, exc
        )
        return empty

    columns = {c.lower(): c for c in source.columns}
    if "iteracao" not in columns or "tempo" not in columns:
        return empty
    return source.select(
        pl.col(columns["iteracao"]).cast(pl.Int64).alias("iteration"),
        pl.col(columns["tempo"]).cast(pl.Float64).alias("total_seconds"),
    )


def _decomp_max_stage(aligned: _AlignedDecompFrames) -> int | None:
    """Max 0-based DECOMP stage of the aligned hydro/thermal/bus frames, as
    neither timing source has a stage axis; ``None`` when every level is
    empty."""
    candidates: list[int] = []
    for frame in (aligned.source_hydro, aligned.source_thermal, aligned.source_bus):
        if frame.is_empty() or "stage_id" not in frame.columns:
            continue
        values = frame["stage_id"].drop_nulls()
        if not values.is_empty():
            candidates.append(as_int(values.max()))
    return max(candidates) if candidates else None


def _map_entities(
    frame: pl.DataFrame, code_column: str, mapping: dict[int, int]
) -> tuple[pl.DataFrame, list[int]]:
    """Translate source codes to Novomodelo ids; report the codes with no mapping.

    The source code stays as ``newave_code``, the shared field for the
    reference model's code, not a NEWAVE one.
    """
    codes = {int(c) for c in frame[code_column].unique()}
    unmapped = sorted(code for code in codes if code not in mapping)
    mapped = (
        frame.with_columns(
            pl.col(code_column)
            .map_elements(lambda c: mapping.get(int(c)), return_dtype=pl.Int64)
            .alias("entity_id"),
            pl.col(code_column).cast(pl.Int64).alias("newave_code"),
            # Stage ids are 0-based in Novomodelo and 1-based in the source deck.
            (pl.col("estagio").cast(pl.Int64) - 1).alias("stage_id"),
        )
        .filter(pl.col("entity_id").is_not_null())
        .drop(code_column, "estagio")
    )
    return mapped, unmapped


def _operated_hydro_ids(id_map: DecompIdMap) -> dict[int, int]:
    """``{codigo_usina: novomodelo hydro id}`` of the plants DECOMP operates."""
    return {code: id_map.hydro_id(code) for code in id_map.operated_hydro_codes}


def _storage_floors(
    frame: pl.DataFrame,
    metadata: Mapping[int, dict],
    stage_floors_hm3: Mapping[int, Mapping[int, float]],
) -> pl.DataFrame:
    """*frame* with the storage floor (hm³) of each ``(entity_id, stage_id)``
    row as ``min_storage_hm3``, the volume DECOMP's useful storage leaves out.

    For a plant that ``constraints/hydro_bounds.parquet`` locks at one value on
    each stage of the study, a value that may change between stages, the floor
    is the storage locked on the row's stage (*stage_floors_hm3*,
    :func:`~novomodelo_bridge.novomodelo.readers.read_novomodelo_stage_storage_floors`),
    as DECOMP measures useful volume from the locked level; for any other
    plant it is the entity's ``min_storage_hm3``, else 0.
    """
    entity_floors = pl.DataFrame(
        {
            "entity_id": list(metadata.keys()),
            "min_storage_hm3": [
                float(m.get("min_storage_hm3") or 0.0) for m in metadata.values()
            ],
        },
        schema={"entity_id": pl.Int64, "min_storage_hm3": pl.Float64},
    )
    locked_floors = pl.DataFrame(
        [
            (entity_id, stage_id, floor)
            for entity_id, stages in stage_floors_hm3.items()
            for stage_id, floor in stages.items()
        ],
        schema={
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            "locked_floor_hm3": pl.Float64,
        },
        orient="row",
    )
    return (
        frame.join(entity_floors, on="entity_id", how="left")
        .join(locked_floors, on=["entity_id", "stage_id"], how="left")
        .with_columns(
            pl.coalesce("locked_floor_hm3", "min_storage_hm3", pl.lit(0.0)).alias(
                "min_storage_hm3"
            )
        )
        .drop("locked_floor_hm3")
    )


def _novomodelo_hydro_percentiles(novomodelo_output_dir: Path) -> pl.DataFrame:
    """Novomodelo hydro p10/p50/p90 bands, with storage on useful volume like
    the means :func:`_novomodelo_hydro` compares."""
    bands = novomodelo_readers.read_novomodelo_hydro_percentiles(novomodelo_output_dir)
    columns = [
        column
        for column in (f"storage_final_hm3_p{q}" for q in (10, 50, 90))
        if column in bands.columns
    ]
    if not columns:
        return bands
    return (
        _storage_floors(
            bands,
            novomodelo_readers.read_novomodelo_hydro_metadata(novomodelo_output_dir),
            novomodelo_readers.read_novomodelo_stage_storage_floors(
                novomodelo_output_dir
            ),
        )
        .with_columns(
            (pl.col(column) - pl.col("min_storage_hm3")).alias(column)
            for column in columns
        )
        .drop("min_storage_hm3")
    )


def _novomodelo_hydro(
    novomodelo_output_dir: Path,
) -> tuple[pl.DataFrame, dict[int, str]]:
    """Novomodelo hydro means with absolute storage converted to useful volume."""
    means = novomodelo_readers.read_novomodelo_hydro_means(novomodelo_output_dir)
    metadata = novomodelo_readers.read_novomodelo_hydro_metadata(novomodelo_output_dir)
    names = {i: str(m.get("name", "")) for i, m in metadata.items()}

    if means.is_empty() or "storage_final_hm3" not in means.columns or not metadata:
        return means, names

    stage_floors = novomodelo_readers.read_novomodelo_stage_storage_floors(
        novomodelo_output_dir
    )
    return (
        _storage_floors(means, metadata, stage_floors).with_columns(
            (pl.col("storage_final_hm3") - pl.col("min_storage_hm3")).alias(
                "useful_storage_hm3"
            )
        ),
        names,
    )


_COUPLING_ONLY_REASON = (
    "no initial volume in UH: DECOMP keeps it only for the coupling with NEWAVE"
)


def plants_left_out(case: DecompCase) -> tuple[NotConverted, ...]:
    """The plants of the deck that the case leaves out: the ``UH`` rows DECOMP
    keeps only for the coupling with NEWAVE. A ``NW`` plant is converted."""
    return tuple(
        NotConverted(
            "hydro",
            code,
            str(case.hidr["nome_usina"].get(code, "")).strip(),
            _COUPLING_ONLY_REASON,
        )
        for code in case.id_map.coupling_only_codes
    )


def align_case_entities(
    case: DecompCase, novomodelo_output_dir: Path
) -> SystemAlignment:
    """Pair the hydros, thermals and buses of the deck with those of the compared
    case, by code, each with the bus its own side gives it, and the lines by the
    buses at their ends.

    The plants DECOMP does not operate are on neither side.
    """
    compared = case_entities(novomodelo_output_dir)
    idle = set(case.id_map.idle_hydro_codes)
    return align_systems(
        _deck_entities(case),
        replace(compared, hydros=[h for h in compared.hydros if h.code not in idle]),
    )


def _gnl_plants(case: DecompCase) -> tuple[GnlThermal, ...]:
    """The thermals DECOMP declares in ``dadgnl`` instead of ``CT``."""
    model = None if case.dadgnl is None else read_gnl_model(case.dadgnl)
    return () if model is None else model.thermals


def _deck_entities(case: DecompCase) -> SystemEntities:
    names = deck_entity_names(case)
    operated = set(case.id_map.operated_hydro_codes)
    hidr = case.hidr
    ct = as_frame(case.dadger.ct(df=True))
    thermal_buses = (
        {}
        if ct is None
        else {
            int(code): int(submarket)
            for code, submarket in zip(
                ct["codigo_usina"], ct["codigo_submercado"], strict=True
            )
        }
    )
    lines_doc, _ = convert_lines_with_itaipu_link(case, case.id_map)
    return SystemEntities(
        hydros=[
            CodedEntity(code, name, int(hidr.at[code, "submercado"]))
            for code, name in names.hydros.items()
            if code in operated
        ],
        thermals=[
            *(
                CodedEntity(code, name, thermal_buses.get(code))
                for code, name in names.thermals.items()
            ),
            *(CodedEntity(t.code, t.name, t.submarket_code) for t in _gnl_plants(case)),
        ],
        buses=[CodedEntity(code, name) for code, name in names.buses.items()],
        lines=[
            LineEnds(
                line["id"], line["name"], line["source_bus_id"], line["target_bus_id"]
            )
            for line in lines_doc["lines"]
        ],
    )


@dataclass(frozen=True)
class _AlignedDecompFrames:
    """One run's DECOMP-side + Novomodelo-side frames, aligned to Novomodelo
    ids/stages."""

    source_hydro: pl.DataFrame
    source_thermal: pl.DataFrame
    source_bus: pl.DataFrame
    novomodelo_hydro: pl.DataFrame
    novomodelo_thermal: pl.DataFrame
    novomodelo_bus: pl.DataFrame
    hydro_names: dict[int, str]
    thermal_names: dict[int, str]
    bus_names: dict[int, str]
    unmapped: dict[str, list[int]]
    alignment: SystemAlignment
    # Defaulted for fixtures that build this without the Energy Balance frames.
    nw_market: pl.DataFrame = field(default_factory=pl.DataFrame)
    nw_net_load: pl.DataFrame = field(default_factory=pl.DataFrame)
    nw_sin: pl.DataFrame = field(default_factory=pl.DataFrame)
    # The DECOMP rows and the codes of the plants it does not operate.
    idle_hydro: pl.DataFrame = field(default_factory=pl.DataFrame)
    idle_hydro_codes: tuple[int, ...] = ()


def _read_aligned_frames(
    case: DecompCase,
    novomodelo_output_dir: Path,
    *,
    probabilities: pl.DataFrame | None = None,
    alignment: SystemAlignment | None = None,
) -> _AlignedDecompFrames:
    """Read and align both sides of one DECOMP-vs-Novomodelo comparison run.

    *case*'s deck directory must also hold the ``dec_oper_*.csv`` tables, and
    *novomodelo_output_dir*'s case directory supplies the entity registries.
    Both sides identify an entity by its code; a plant or bus code a DECOMP
    table gives and the deck does not declare is reported via ``unmapped``.
    A pair of *alignment* goes by its label.
    """
    decomp_dir = case.files.dadger.parent
    if alignment is None:
        alignment = align_case_entities(case, novomodelo_output_dir)
    id_map = case.id_map

    hydro_codes = {code: id_map.hydro_id(code) for code in id_map.hydro_codes}
    gnl_codes = [plant.code for plant in _gnl_plants(case)]
    thermal_codes = {code: id_map.thermal_id(code) for code in id_map.thermal_codes}
    thermal_codes |= {code: code for code in gnl_codes}
    bus_codes = {code: id_map.bus_id(code) for code in id_map.bus_codes}

    source_hydro, unmapped_hydro = _hydro_side(
        decomp_dir, hydro_codes, probabilities=probabilities
    )
    idle_hydro = source_hydro
    if not source_hydro.is_empty():
        dormant = pl.col("entity_id").is_in(id_map.dormant_hydro_codes)
        source_hydro, idle_hydro = (
            source_hydro.filter(~dormant),
            source_hydro.filter(dormant),
        )
    source_thermal, unmapped_thermal = _thermal_side(
        decomp_dir, thermal_codes, probabilities=probabilities, gnl_codes=gnl_codes
    )
    source_bus, unmapped_bus = _bus_side(
        decomp_dir, bus_codes, probabilities=probabilities
    )
    calendar = case.calendar
    extra_demand: dict[tuple[int, int], float] | None = None
    ande = ande_load(case)
    if ande is not None:
        ande_submarket, carga_ande = ande
        extra_demand = {
            (ande_submarket, stage_index + 1): hours_weighted(
                values, calendar[stage_index]
            )
            for stage_index, values in carga_ande.items()
        }
    nw_market, nw_net_load, nw_sin = _energy_balance_frames(
        decomp_dir,
        bus_codes,
        stage_hours={stage.index + 1: stage.total_hours for stage in calendar},
        extra_demand=extra_demand,
        probabilities=probabilities,
    )

    novomodelo_hydro, hydro_names = _novomodelo_hydro(novomodelo_output_dir)
    novomodelo_thermal = novomodelo_readers.read_novomodelo_thermal_means(
        novomodelo_output_dir
    )
    novomodelo_bus = novomodelo_readers.read_novomodelo_bus_means(novomodelo_output_dir)

    thermal_names = {
        i: str(m.get("name", ""))
        for i, m in novomodelo_readers.read_novomodelo_thermal_metadata(
            novomodelo_output_dir
        ).items()
    }
    bus_names = {
        i: str(m.get("name", ""))
        for i, m in novomodelo_readers.read_novomodelo_bus_metadata(
            novomodelo_output_dir
        ).items()
    }

    return _AlignedDecompFrames(
        source_hydro=source_hydro,
        source_thermal=source_thermal,
        source_bus=source_bus,
        novomodelo_hydro=novomodelo_hydro,
        novomodelo_thermal=novomodelo_thermal,
        novomodelo_bus=novomodelo_bus,
        hydro_names=hydro_names | _pair_labels(alignment.hydros),
        thermal_names=thermal_names | _pair_labels(alignment.thermals),
        bus_names=bus_names | _pair_labels(alignment.buses),
        alignment=alignment,
        unmapped={
            "hydro": unmapped_hydro,
            "thermal": unmapped_thermal,
            "bus": unmapped_bus,
        },
        nw_market=nw_market,
        nw_net_load=nw_net_load,
        nw_sin=nw_sin,
        idle_hydro=idle_hydro,
        idle_hydro_codes=id_map.idle_hydro_codes,
    )


# --- Hydro Operation + Plant Details tab metadata ---


def _merge_hydro_bus_ids(
    meta: dict[int, dict], labels: dict[int, frozenset[int]]
) -> dict[int, dict]:
    """Copy each hydro's metadata dict with its novomodelo ``bus_ids``.

    ``read_novomodelo_hydro_metadata`` carries no bus, so the labels come from
    ``read_novomodelo_hydro_bus_labels``, as in the NEWAVE comparator's
    ``compare_results``. Every entry gets ``bus_ids``, an empty list for a
    plant with no label: ``hydro_per_bus_chart``/``hydro_slack_per_bus_chart``
    (via ``analyze._bus_name_lookups``) raise ``KeyError`` without it.
    Neither *meta* nor *labels* is mutated.
    """
    return {
        # Sorted list, not the reader's frozenset: bus_ids lands in the
        # JSON-serialized metadata side-table, which rejects a frozenset.
        hydro_id: {**entry, "bus_ids": sorted(labels.get(hydro_id, []))}
        for hydro_id, entry in meta.items()
    }


def _log_decomp_fpha_deck_summary(decomp_dir: Path) -> None:
    """Log the source model's deck-wide FPHA deviation summary.

    `read_dec_estatfpha`'s table carries no per-hydro or per-stage key, so it
    is surfaced as log context only.
    """
    try:
        summary = read_dec_estatfpha(decomp_dir)
    except (FileNotFoundError, ValueError) as exc:
        _LOG.info("No source-model FPHA deck-wide summary (dec_estatfpha): %s", exc)
        return
    _LOG.info(
        "Source-model deck-wide FPHA deviation summary: %s",
        dict(
            zip(
                summary["variavel"].to_list(),
                summary["valor"].to_list(),
                strict=True,
            )
        ),
    )


# --- REE energies under DECOMP's definition ---
#
# Novomodelo has no REE (reservoir-equivalent-energy) entity, so its
# per-scenario plant storage and inflow are valued with DECOMP's own
# definition (:mod:`.ree_energy`) over relato's REE membership.


def _ree_energy_rule(
    case: DecompCase, id_map: DecompIdMap, membership: pl.DataFrame
) -> ReeEnergyRule:
    """DECOMP's REE energy rule over *case*'s deck."""
    from novomodelo_bridge.decomp.converters.cadastro import build_effective_cadastro
    from novomodelo_bridge.decomp.converters.rhe_shares import read_ez_fractions

    effective, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)
    return build_ree_energy_rule(
        effective,
        id_map.operated_hydro_codes,
        membership,
        read_ez_fractions(case.dadger),
    )


def _novomodelo_ree_energies(
    rule: ReeEnergyRule,
    hydro_codes: Mapping[int, int],
    novomodelo_output_dir: Path,
    stage_hours: Mapping[int, float],
) -> pl.DataFrame:
    """Novomodelo's expected REE ``earm_mwmes``/``ena_mwmes`` per
    (``entity_id`` = REE code, ``stage_id``).

    Each simulated scenario is valued with *rule* and weighted by its
    probability. *hydro_codes* maps each operated ``codigo_usina`` to its
    Novomodelo hydro id.
    """
    block = novomodelo_readers.read_novomodelo_hydro_block_operation(
        novomodelo_output_dir
    )
    code_of = {hydro_id: code for code, hydro_id in hydro_codes.items()}
    plants = (
        block.filter(pl.col("hydro_id").is_in(list(code_of)))
        .group_by(["scenario_id", "stage_id", "hydro_id"])
        .agg(pl.col("storage_final_hm3", "incremental_inflow_m3s").first())
        .with_columns(pl.col("hydro_id").replace_strict(code_of).alias("codigo_usina"))
    )
    weights = novomodelo_readers.read_novomodelo_scenario_weights(novomodelo_output_dir)
    return (
        weights.attach(rule.energies(plants, stage_hours))
        .group_by(["codigo_ree", "stage_id"])
        .agg(weights.mean("earm_mwmes"), weights.mean("ena_mwmes"))
        .rename({"codigo_ree": "entity_id"})
        .sort(["entity_id", "stage_id"])
    )


def _decomp_ree_frame(
    decomp_dir: Path, *, probabilities: pl.DataFrame | None = None
) -> tuple[pl.DataFrame, dict[int, str]]:
    """DECOMP-side per-(codigo_ree, 0-based stage) ENA/EARM, folded like every
    other ``_*_side`` table, plus the REE display-name lookup.

    Raises whatever `read_dec_oper_ree` raises; the caller degrades that to no
    REE rows.
    """
    frame = _stage_rows(read_dec_oper_ree(decomp_dir))

    names: dict[int, str] = {}
    if "nome_ree" in frame.columns:
        for row in (
            frame.select("codigo_ree", "nome_ree").unique().iter_rows(named=True)
        ):
            names[int(row["codigo_ree"])] = str(row["nome_ree"])

    aggregated = _scenario_mean(
        frame,
        "estagio",
        ["ena_MWmes", "earm_final_MWmes"],
        entity_column="codigo_ree",
        probabilities=probabilities,
    )
    if aggregated.is_empty():
        return aggregated, names
    mapped = aggregated.with_columns(
        pl.col("codigo_ree").cast(pl.Int64).alias("entity_id"),
        (pl.col("estagio").cast(pl.Int64) - 1).alias("stage_id"),
    ).drop("codigo_ree", "estagio")
    return mapped, names


def _ree_result_comparisons(
    case: DecompCase,
    id_map: DecompIdMap,
    decomp_dir: Path,
    novomodelo_output_dir: Path,
    *,
    probabilities: pl.DataFrame | None = None,
    stage_hours: dict[int, float] | None = None,
) -> list[ResultComparison]:
    """REE-level ``ena_mwmes``/``earm_final_mwmes`` ``ResultComparison`` rows.

    The DECOMP side is :func:`_decomp_ree_frame`, the Novomodelo side
    :func:`_novomodelo_ree_energies` with ENA over each stage's *stage_hours*
    (one month without them). ``newave_code`` and ``novomodelo_id`` are both
    the ``codigo_ree``: Novomodelo has no REE id of its own.

    A missing or unreadable membership table, ``dec_oper_ree`` table or deck
    energy chain gives no REE rows rather than raising. An operated hydro code
    absent from the membership table is left out of every REE energy and
    reported.
    """
    try:
        membership = read_relato_membership(decomp_dir)
    except FileNotFoundError:
        _emit_missing("relato.rvN", decomp_dir, _RELATO_MISSING_EFFECT)
        return []
    except ValueError as exc:
        _emit_unreadable("relato.rvN", decomp_dir, _REE_ENERGY_EFFECT, exc)
        return []

    hydro_codes = _operated_hydro_ids(id_map)
    members = set(membership["codigo_usina"].to_list()) if membership.height else set()
    unmapped = sorted(code for code in hydro_codes if code not in members)
    if unmapped:
        emit(
            Diagnostic(
                code="ree-membership-plant-unmapped",
                severity=Severity.WARNING,
                category="Compare data",
                title=(
                    f"Hydro plants missing from the REE membership ({len(unmapped)})"
                ),
                summary=(
                    "The listed DECOMP plants have no row in the table of "
                    "relato.rvN that assigns each plant to its REE, so the "
                    "comparison leaves them out of every REE energy."
                ),
                table=DiagnosticTable(
                    columns=["Code"], rows=[[code] for code in unmapped]
                ),
            ),
            logger=_LOG,
        )

    try:
        source_ree, names = _decomp_ree_frame(decomp_dir, probabilities=probabilities)
    except FileNotFoundError:
        _emit_missing("dec_oper_ree.csv", decomp_dir, _REE_ENERGY_EFFECT)
        return []
    except ValueError as exc:
        _emit_unreadable("dec_oper_ree.csv", decomp_dir, _REE_ENERGY_EFFECT, exc)
        return []

    try:
        rule = _ree_energy_rule(case, id_map, membership)
    except ValueError as exc:
        _emit_unreadable("dadger.rvN", decomp_dir, _REE_ENERGY_EFFECT, exc)
        return []
    novomodelo_ree = _novomodelo_ree_energies(
        rule, hydro_codes, novomodelo_output_dir, stage_hours or {}
    )
    joined = source_ree.join(novomodelo_ree, on=["entity_id", "stage_id"], how="inner")

    results: list[ResultComparison] = []
    for row in joined.iter_rows(named=True):
        ree_code = int(row["entity_id"])
        for variable, nw_raw, novomodelo_raw in (
            ("ena_mwmes", row["ena_MWmes"], row["ena_mwmes"]),
            ("earm_final_mwmes", row["earm_final_MWmes"], row["earm_mwmes"]),
        ):
            if nw_raw is None or novomodelo_raw is None:
                continue
            nw_value = float(nw_raw)
            novomodelo_value = float(novomodelo_raw)
            abs_diff, rel_diff = result_diff(nw_value, novomodelo_value)
            results.append(
                ResultComparison(
                    entity_type="ree",
                    entity_name=names.get(ree_code, ""),
                    newave_code=ree_code,
                    novomodelo_id=ree_code,
                    stage=int(row["stage_id"]),
                    variable=variable,
                    newave_value=nw_value,
                    novomodelo_value=novomodelo_value,
                    abs_diff=abs_diff,
                    rel_diff=rel_diff,
                )
            )
    return results


# --- evaporation comparison (hydro, "evaporation_m3s") ---
#
# DECOMP gives a per-stage *volume* in hm³ (`evaporacao_calculada_hm3`, the
# run's own water balance, not the fitted `evaporacao_modelo_hm3`); Novomodelo
# a mean *flow* in m³/s. Divide by the stage's actual hours
# (`_novomodelo_stage_hours`), not the fixed monthly 2.63 of the NEWAVE
# comparator's `_compare_hydros`: DECOMP stages are not all whole months.


def _novomodelo_stage_hours(novomodelo_output_dir: Path) -> dict[int, float]:
    """``{stage_id: total_hours}`` from the Novomodelo case's own ``stages.json``.

    Reuses `novomodelo_readers._load_block_hours`, the one ``stages.json``
    block-hours reader, so the readings cannot drift. Empty when
    ``stages.json`` cannot be read; the evaporation comparison then gives no
    rows rather than fabricating a denominator.
    """
    block_hours = novomodelo_readers._load_block_hours(novomodelo_output_dir)
    if block_hours is None or block_hours.is_empty():
        return {}
    totals = block_hours.group_by("stage_id").agg(pl.col("hours").sum().alias("hours"))
    return {
        int(row["stage_id"]): float(row["hours"])
        for row in totals.iter_rows(named=True)
    }


def _hm3_to_m3s(volume_hm3: float, stage_hours: float) -> float:
    """Convert a stage's evaporated volume (hm³) into a mean flow (m³/s) over
    *stage_hours*."""
    return volume_hm3 / (stage_hours * HM3_PER_M3S_HOUR)


def _evap_side(
    decomp_dir: Path,
    hydro_codes: dict[int, int],
    *,
    probabilities: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, list[int]]:
    """The source model's per-(hydro, stage) evaporated volume (hm³), folded
    like :func:`_hydro_side`.

    Raises whatever `read_dec_oper_evap` raises; the caller degrades that to
    no evaporation rows.
    """
    frame = _stage_rows(read_dec_oper_evap(decomp_dir))
    aggregated = _scenario_mean(
        frame,
        "estagio",
        ["evaporacao_calculada_hm3"],
        entity_column="codigo_usina",
        probabilities=probabilities,
    )
    return _map_entities(aggregated, "codigo_usina", hydro_codes)


def _evaporation_result_comparisons(
    decomp_dir: Path,
    novomodelo_output_dir: Path,
    novomodelo_hydro: pl.DataFrame,
    hydros: Alignment,
    *,
    probabilities: pl.DataFrame | None = None,
) -> tuple[list[ResultComparison], list[SideValue], list[SideValue]]:
    """Per-(hydro, stage) ``evaporation_m3s`` ``ResultComparison`` rows of the
    paired plants, then the values of the plants only one side has and the
    unmatched values of the paired ones, as :func:`_side_only_values`.

    Only DECOMP's hm³ volume (:func:`_evap_side`) is rescaled, to m³/s by
    :func:`_hm3_to_m3s`; *novomodelo_hydro*'s ``evaporation_m3s`` is compared
    UNCHANGED, so a divergence on a sub-monthly stage is reported, never
    rescaled away.

    Returns three empty lists without a readable `dec_oper_evap`, a Novomodelo
    ``evaporation_m3s`` column or the ``stages.json`` hours.
    """
    labels = _pair_labels(hydros)
    deck_codes = {*labels, *(e.code for e in hydros.only_in_reference)}
    hydro_codes = {code: code for code in deck_codes}
    case_codes = [*labels, *(e.code for e in hydros.only_in_compared)]

    try:
        source_evap, _unmapped_hydro_codes = _evap_side(
            decomp_dir, hydro_codes, probabilities=probabilities
        )
    except FileNotFoundError as exc:
        # No finding: DECOMP may omit the file for a deck with no evaporating plant.
        _LOG.info("No dec_oper_evap.csv: %s", exc)
        return [], [], []
    except ValueError as exc:
        _emit_unreadable(
            "dec_oper_evap.csv",
            decomp_dir,
            "the report leaves out the evaporation comparison.",
            exc,
        )
        return [], [], []
    if source_evap.is_empty():
        return [], [], []

    if novomodelo_hydro.is_empty() or "evaporation_m3s" not in novomodelo_hydro.columns:
        _LOG.info("Novomodelo output has no evaporation_m3s column; skipping")
        return [], [], []
    novomodelo_evap = (
        novomodelo_hydro.select("entity_id", "stage_id", "evaporation_m3s")
        .drop_nulls("evaporation_m3s")
        .filter(pl.col("entity_id").is_in(case_codes))
    )

    stage_hours = _novomodelo_stage_hours(novomodelo_output_dir)
    if not stage_hours:
        _LOG.info(
            "No stages.json block-hours available; skipping the evaporation "
            "hm3->m3s reconciliation"
        )
        return [], [], []

    reference_values = {
        (int(row["entity_id"]), int(row["stage_id"]), "evaporation_m3s"): _hm3_to_m3s(
            float(row["evaporacao_calculada_hm3"]), hours
        )
        for row in source_evap.iter_rows(named=True)
        if (hours := stage_hours.get(int(row["stage_id"])) or 0) > 0
    }
    compared_values = _frame_values(
        novomodelo_evap, {"evaporation_m3s": "evaporation_m3s"}
    )

    decomp_ids = set(source_evap["entity_id"].unique().to_list())
    novomodelo_ids = set(novomodelo_evap["entity_id"].unique().to_list())
    one_side_series = sorted(
        int(i) for i in (decomp_ids ^ novomodelo_ids) & labels.keys()
    )
    if one_side_series:
        emit(
            Diagnostic(
                code="evaporation-plant-one-sided",
                severity=Severity.WARNING,
                category="Compare data",
                title=(
                    "Hydro plants with evaporation on one side only "
                    f"({len(one_side_series)})"
                ),
                summary=(
                    "The listed plants have an evaporation series in DECOMP's "
                    "dec_oper_evap.csv or in the run output, not in both, so the "
                    "comparison leaves them out of the evaporation panel."
                ),
                table=DiagnosticTable(
                    columns=["Code", "Name", "Series in"],
                    rows=[
                        [
                            code,
                            labels[code],
                            "DECOMP" if code in decomp_ids else "run output",
                        ]
                        for code in one_side_series
                    ],
                    justify=["right", "left", "left"],
                ),
            ),
            logger=_LOG,
        )

    results: list[ResultComparison] = []
    for key in sorted(reference_values.keys() & compared_values.keys()):
        code, stage, variable = key
        if code not in labels:
            continue
        nw_value, novomodelo_value = reference_values[key], compared_values[key]
        abs_diff, rel_diff = result_diff(nw_value, novomodelo_value)
        results.append(
            ResultComparison(
                entity_type="hydro",
                entity_name=labels[code],
                newave_code=code,
                novomodelo_id=code,
                stage=stage,
                variable=variable,
                newave_value=nw_value,
                novomodelo_value=novomodelo_value,
                abs_diff=abs_diff,
                rel_diff=rel_diff,
            )
        )
    if results:
        _emit_evaporation_calendar_convention()
    one_sided = [
        *side_values("hydro", hydros.only_in_reference, reference_values, REFERENCE),
        *side_values("hydro", hydros.only_in_compared, compared_values, COMPARED),
    ]
    return (
        results,
        one_sided,
        unmatched_values("hydro", labels, reference_values, compared_values),
    )


def _emit_evaporation_calendar_convention() -> None:
    """The evaporation rows also differ by each model's calendar for the
    monthly coefficients, a difference the conversion leaves in place."""
    emit(
        Diagnostic(
            code="decomp-evaporation-calendar-convention",
            severity=Severity.WARNING,
            category="Compare data",
            title="Evaporation computed on different calendars",
            summary=(
                "DECOMP applies to each stage the evaporation coefficient of "
                "the operative month the stage belongs to, over a 730.5-hour "
                "month. Novomodelo applies the coefficient of the calendar "
                "month the stage starts in, over that month's hours. The "
                "evaporation rows differ by this convention even where both "
                "models hold the same storage."
            ),
        ),
        logger=_LOG,
    )


# --- Constraints tab (gc_* metadata, DECOMP-side LHS) ---


def _dec_oper_hydro_stage_frame(
    decomp_dir: Path, *, probabilities: pl.DataFrame | None = None
) -> pl.DataFrame:
    """One row per (source hydro code, stage) of the ``dec_oper_usih``
    columns the constraint terms need, folded like `_hydro_side` but left on
    the source codes the register terms carry, not novomodelo ids; empty
    without the table.
    """
    table = read_or_note(
        read_dec_oper_usih, "dec_oper_usih.csv", decomp_dir, DEC_OPER_USIH_EFFECT
    )
    if table is None:
        return pl.DataFrame()
    frame = _stage_rows(table)
    columns = [
        "geracao_MW",
        "vazao_defluente_m3s",
        "vazao_turbinada_m3s",
        "vazao_desviada_m3s",
        "vazao_vertida_m3s",
        "volume_util_final_hm3",
    ]
    return _scenario_mean(
        frame,
        "estagio",
        columns,
        entity_column="codigo_usina",
        probabilities=probabilities,
    )


def _dec_oper_thermal_stage_frame(
    decomp_dir: Path, *, probabilities: pl.DataFrame | None = None
) -> pl.DataFrame:
    """One row per (source thermal code, stage) of ``dec_oper_usit``'s
    generation, as `_dec_oper_hydro_stage_frame`."""
    table = read_or_note(
        read_dec_oper_usit, "dec_oper_usit.csv", decomp_dir, DEC_OPER_USIT_EFFECT
    )
    if table is None:
        return pl.DataFrame()
    frame = _stage_rows(table)
    return _scenario_mean(
        frame,
        "estagio",
        ["geracao_MW"],
        entity_column="codigo_usina",
        probabilities=probabilities,
    )


def _dec_oper_rhesoft_frame(decomp_dir: Path) -> pl.DataFrame:
    """``dec_oper_rhesoft.csv``, empty when absent or unreadable.

    The source model writes the file only for a deck with RHE (soft
    minimum-stored-energy) constraints, so an absent one is no finding.
    """
    table = read_or_note(
        read_dec_oper_rhesoft,
        "dec_oper_rhesoft.csv",
        decomp_dir,
        _DEC_OPER_RHESOFT_EFFECT,
        note_missing=False,
    )
    return pl.DataFrame() if table is None else table


def _stage_frame_to_lookup(
    frame: pl.DataFrame, value_col: str, *, code_col: str = "codigo_usina"
) -> dict[tuple[int, int], float]:
    """One column of a `_scenario_mean`-folded ``dec_oper_*`` frame as
    ``{(code, stage_0based): value}``, the 1-based ``estagio`` rebased."""
    if (
        frame.is_empty()
        or value_col not in frame.columns
        or code_col not in frame.columns
    ):
        return {}
    return {
        (int(row[code_col]), int(row["estagio"]) - 1): float(row[value_col])
        for row in frame.iter_rows(named=True)
        if row[value_col] is not None
    }


def _storage_lookup(
    hydro_frame: pl.DataFrame,
    id_map: DecompIdMap,
    effective: EffectiveCadastro,
) -> dict[tuple[int, int], float]:
    """``{(source code, stage_0based): absolute storage hm3}`` = useful + the
    stage's effective floor.

    The source model's ``volume_util_final_hm3`` is measured from the stage's
    effective floor (``effective_storage_range`` of *effective*), the floor
    the conversion shifts an HV's ``VARM`` bounds by onto novomodelo's
    absolute ``hydro_storage``. The static ``min_storage_hm3`` of
    ``system/hydros.json`` is the lowest floor over the stages and
    understates storage on a stage an ``AC VOLMIN`` raises.
    """
    useful = _stage_frame_to_lookup(hydro_frame, "volume_util_final_hm3")
    return {
        (code, stage): value + effective_storage_range(effective, code, stage)[0]
        for (code, stage), value in useful.items()
        if code in id_map.hydro_codes
    }


def _hv_storage_lookup(
    case: DecompCase,
    id_map: DecompIdMap,
    census: ConstraintCensus,
    hydro_frame: pl.DataFrame,
) -> dict[tuple[int, int], float]:
    """`_storage_lookup` over *case*'s effective cadastro; empty, with no
    cadastro built, when *census* holds no HV ``VARM`` term."""
    if not any(
        term.variable == "VARM"
        for record in census.by_family.get("HV", ())
        for term in record.terms
    ):
        return {}
    from novomodelo_bridge.decomp.converters.cadastro import build_effective_cadastro

    effective, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)
    return _storage_lookup(hydro_frame, id_map, effective)


@dataclass(frozen=True)
class _DecompConstraintLookups:
    """Per-(source code, stage) means feeding
    `_generic_constraint_lhs_decomp`'s register-term resolution."""

    hydro_generation: dict[tuple[int, int], float] = field(default_factory=dict)
    thermal_generation: dict[tuple[int, int], float] = field(default_factory=dict)
    flow: dict[str, dict[tuple[int, int], float]] = field(default_factory=dict)
    storage: dict[tuple[int, int], float] = field(default_factory=dict)


#: Register term variables `_generic_constraint_lhs_decomp` cannot re-derive from
#: ``dec_oper_*`` output: ``interchange`` (RE ``FI``) needs the bus/line direction
#: resolution `decomp.converters.constraints.resolve_fi_term` does at conversion time;
#: ``contract`` (RE ``FE``) has no contract lookup here; ``QBOM`` (HQ pumping) names
#: a pumping-station code (not a hydro code), and no ``dec_oper_*`` table reports a
#: pumping station's flow. A constraint carrying any of them is skipped whole,
#: never a partial sum.
_UNSUPPORTED_TERM_VARIABLES = frozenset({"interchange", "contract", "QBOM"})

#: A generic constraint ``name`` as the conversion-time emitters write it
#: (``decomp.converters.constraints.emit_re_generics`` -> ``"RE_<id>"``,
#: ``emit_rhq_rhv_generics`` -> ``"HQ_<id>"``/``"HV_<id>"``,
#: ``emit_rhe_generics`` -> ``"RHE_<id>"``), giving back the register family
#: and ``codigo_restricao``.
_CONSTRAINT_NAME_RE = re.compile(r"^(RE|HQ|HV|RHE)_(\d+)$")


def _term_lookup_value(
    term: ConstraintTerm, lookups: _DecompConstraintLookups, stage: int
) -> float | None:
    """One register term's per-stage value, or ``None`` when unavailable."""
    if term.variable == "generation":
        return lookups.hydro_generation.get((term.code, stage))
    if term.variable == "thermal_generation":
        return lookups.thermal_generation.get((term.code, stage))
    if term.variable == "VARM":
        return lookups.storage.get((term.code, stage))
    flow_lookup = lookups.flow.get(term.variable)
    return flow_lookup.get((term.code, stage)) if flow_lookup is not None else None


def _rhe_lhs_lookup(
    dec_oper_rhesoft: pl.DataFrame, *, probabilities: pl.DataFrame | None = None
) -> dict[int, dict[int, float]]:
    """``{codigo_restricao: {stage_0based: valor_MW}}`` from ``DecOperRheSoft``.

    ``valor_MW`` is the achieved Σρ_acum·storage in MWmês, novomodelo's
    slack-free MWh once the caller multiplies it by
    :data:`~novomodelo_bridge.core.units.MEAN_MONTH_HOURS`; it is read here
    rather than re-deriving the cascade sum
    ``decomp.converters.constraints.emit_rhe_generics`` computes.

    Never add ``violacao_absoluta_MW``: it is the shortfall to the bound
    ``Meta`` (``valor_MW + violacao_absoluta_MW == Meta``), so adding it would
    put the reference trace on the bound line in every violation, the moments
    the LHS-vs-bound chart exists to show.
    """
    out: dict[int, dict[int, float]] = {}
    if dec_oper_rhesoft.is_empty():
        return out
    collapsed = _scenario_mean(
        dec_oper_rhesoft,
        "estagio",
        ["valor_MW"],
        entity_column="codigo_restricao",
        probabilities=probabilities,
    )
    for row in collapsed.iter_rows(named=True):
        valor = row["valor_MW"]
        if valor is None:
            continue
        cid = int(row["codigo_restricao"])
        stage0 = int(row["estagio"]) - 1
        out.setdefault(cid, {})[stage0] = float(valor)
    return out


_GC_LHS_SCHEMA = {
    "constraint_id": pl.Int32,
    "stage_id": pl.Int32,
    "lhs_value": pl.Float64,
}


def _generic_constraint_lhs_decomp(
    case: DecompCase,
    id_map: DecompIdMap,
    gc_constraints: list[dict],
    *,
    probabilities: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Evaluate each generic constraint's LHS from the source model's own
    operation output.

    The DECOMP sibling of ``constraints_compare.evaluate_lhs_newave``, which
    needs a ``NewaveIdMap``: the terms come from the special-constraint
    register
    (:func:`~novomodelo_bridge.decomp.constraint_registers.read_constraints`),
    with the coefficients the conversion-time emitters used, and resolve
    against the ``dec_oper_*`` tables:

    - **RE**: ``generation``/``thermal_generation`` against
      ``dec_oper_usih``/``dec_oper_usit``.
    - **HQ**: ``QDEF``/``QTUR``/``QDES``/``QVER`` against the matching
      ``dec_oper_usih`` flow column.
    - **HV**: ``VARM`` against ``dec_oper_usih``'s *useful* stage-final volume
      plus the stage's effective floor, novomodelo's absolute basis (see
      `_storage_lookup`).
    - **RHE**: ``DecOperRheSoft`` directly (see `_rhe_lhs_lookup`), converted
      from MWmês to MWh with the mean month's hours, the unit of novomodelo's
      RHE row.

    A constraint with a term in :data:`_UNSUPPORTED_TERM_VARIABLES`, a name
    outside :data:`_CONSTRAINT_NAME_RE` or no register record is skipped
    whole and renders novomodelo-only, never a partial sum.
    """
    if not gc_constraints:
        return pl.DataFrame(schema=_GC_LHS_SCHEMA)

    from novomodelo_bridge.decomp.constraint_registers import read_constraints

    decomp_dir = case.files.dadger.parent
    census = read_constraints(case.dadger, dadger_path=str(case.files.dadger))
    census_by_key: dict[tuple[str, int], ConstraintRecord] = {}
    for records in census.by_family.values():
        for record in records:
            census_by_key[(record.family, record.constraint_id)] = record

    hydro_frame = _dec_oper_hydro_stage_frame(decomp_dir, probabilities=probabilities)

    thermal_frame = _dec_oper_thermal_stage_frame(
        decomp_dir, probabilities=probabilities
    )
    lookups = _DecompConstraintLookups(
        hydro_generation=_stage_frame_to_lookup(hydro_frame, "geracao_MW"),
        thermal_generation=_stage_frame_to_lookup(thermal_frame, "geracao_MW"),
        flow={
            "QDEF": _stage_frame_to_lookup(hydro_frame, "vazao_defluente_m3s"),
            "QTUR": _stage_frame_to_lookup(hydro_frame, "vazao_turbinada_m3s"),
            "QDES": _stage_frame_to_lookup(hydro_frame, "vazao_desviada_m3s"),
            "QVER": _stage_frame_to_lookup(hydro_frame, "vazao_vertida_m3s"),
        },
        storage=_hv_storage_lookup(case, id_map, census, hydro_frame),
    )
    rhe_lhs = _rhe_lhs_lookup(
        _dec_oper_rhesoft_frame(decomp_dir), probabilities=probabilities
    )
    rows: list[dict[str, object]] = []
    n_skipped = 0
    for c in gc_constraints:
        name = str(c.get("name", ""))
        novomodelo_cid = int(c["id"])
        match = _CONSTRAINT_NAME_RE.match(name)
        if match is None:
            _LOG.info(
                "Generic constraint %d (%r) has no recognized source-model "
                "family/id in its name; rendering novomodelo-only.",
                novomodelo_cid,
                name,
            )
            n_skipped += 1
            continue
        prefix, raw_cid = match.group(1), int(match.group(2))

        if prefix == "RHE":
            stage_values = rhe_lhs.get(raw_cid)
            if not stage_values:
                _LOG.info(
                    "RHE constraint %d (%s) has no dec_oper_rhesoft rows; "
                    "rendering novomodelo-only.",
                    novomodelo_cid,
                    name,
                )
                n_skipped += 1
                continue
            rows.extend(
                {
                    "constraint_id": novomodelo_cid,
                    "stage_id": stage,
                    "lhs_value": value * MEAN_MONTH_HOURS,
                }
                for stage, value in stage_values.items()
            )
            continue

        record = census_by_key.get((prefix, raw_cid))
        if record is None:
            _LOG.info(
                "Generic constraint %d (%s) has no matching source-model "
                "register record (deck unavailable or record not found); "
                "rendering novomodelo-only.",
                novomodelo_cid,
                name,
            )
            n_skipped += 1
            continue
        unsupported = sorted(
            {
                t.variable
                for t in record.terms
                if t.variable in _UNSUPPORTED_TERM_VARIABLES
            }
        )
        if unsupported:
            _LOG.info(
                "Generic constraint %d (%s) carries a term type this "
                "comparator cannot re-derive from dec_oper_* output (%s); "
                "rendering novomodelo-only.",
                novomodelo_cid,
                name,
                ", ".join(unsupported),
            )
            n_skipped += 1
            continue

        constraint_rows = 0
        for stage in range(record.stage_start, record.stage_end + 1):
            lhs = 0.0
            complete = True
            for term in record.terms:
                value = _term_lookup_value(term, lookups, stage)
                if value is None:
                    complete = False
                    break
                lhs += term.coefficient_at(stage) * value
            if complete:
                rows.append(
                    {
                        "constraint_id": novomodelo_cid,
                        "stage_id": stage,
                        "lhs_value": lhs,
                    }
                )
                constraint_rows += 1
        if constraint_rows == 0:
            n_skipped += 1

    if n_skipped:
        _LOG.info(
            "DECOMP-side generic-constraint LHS: constraints rendered "
            "novomodelo-only (no source-model LHS derivable): %d of %d.",
            n_skipped,
            len(gc_constraints),
        )
    if not rows:
        return pl.DataFrame(schema=_GC_LHS_SCHEMA)
    return pl.DataFrame(rows).with_columns(
        pl.col("constraint_id").cast(pl.Int32),
        pl.col("stage_id").cast(pl.Int32),
        pl.col("lhs_value").cast(pl.Float64),
    )


def _pair_labels(alignment: Alignment) -> dict[int, str]:
    return {pair.code: pair.label for pair in alignment.pairs}


def _frame_values(
    frame: pl.DataFrame, columns: Mapping[str, str]
) -> dict[tuple[int, int, str], float]:
    """``{(code, stage, variable): value}`` of *frame*'s *columns*, each under
    the variable it is mapped to."""
    return {
        (int(row["entity_id"]), int(row["stage_id"]), variable): float(row[column])
        for row in frame.iter_rows(named=True)
        for column, variable in columns.items()
        if row.get(column) is not None and not math.isnan(row[column])
    }


def _side_only_values(
    source: pl.DataFrame,
    novomodelo: pl.DataFrame,
    variables: tuple[_Variable, ...],
    alignment: Alignment,
) -> tuple[list[SideValue], list[SideValue]]:
    """The values of the entities only one side has, then those of the paired
    ones that only one side gives: neither is compared."""
    canonical = {v: _CANONICAL_VARIABLE[(v.level, v.name)] for v in variables}
    reference = _frame_values(
        source, {v.source_column: name for v, name in canonical.items()}
    )
    compared = _frame_values(
        novomodelo, {v.novomodelo_column: name for v, name in canonical.items()}
    )
    level = alignment.entity_type
    one_sided = [
        *side_values(
            level,
            alignment.only_in_reference,
            reference | realized_productivity(reference),
            REFERENCE,
        ),
        *side_values(
            level,
            alignment.only_in_compared,
            compared | realized_productivity(compared),
            COMPARED,
        ),
    ]
    return one_sided, unmatched_values(
        level, _pair_labels(alignment), reference, compared
    )


def _idle_hydro_values(aligned: _AlignedDecompFrames) -> list[SideValue]:
    """Each side's values of the plants DECOMP does not operate: they are
    compared with nothing and join that side's aggregates."""
    canonical = {v: _CANONICAL_VARIABLE[(v.level, v.name)] for v in _HYDRO_VARIABLES}
    reference = _frame_values(
        aligned.idle_hydro, {v.source_column: name for v, name in canonical.items()}
    )
    compared = _frame_values(
        aligned.novomodelo_hydro,
        {v.novomodelo_column: name for v, name in canonical.items()},
    )
    labels = {
        code: aligned.hydro_names.get(code, str(code))
        for code in aligned.idle_hydro_codes
    }
    return [
        *unmatched_values("hydro", labels, reference, {}),
        *unmatched_values("hydro", labels, {}, compared),
    ]


def _aligned_result_comparisons(
    aligned: _AlignedDecompFrames,
) -> tuple[list[ResultComparison], list[SideValue], list[SideValue]]:
    """The hydro, realized-productivity, thermal and bus result rows, then the
    values of the entities only one side has, and the values that reach the
    aggregates alone: the unmatched ones of the paired entities
    (:func:`_side_only_values`) and those of the idle plants."""
    results: list[ResultComparison] = []
    hydro_results = _result_comparisons(
        aligned.source_hydro,
        aligned.novomodelo_hydro,
        _HYDRO_VARIABLES,
        names=aligned.hydro_names,
    )
    results.extend(hydro_results)
    results.extend(_hydro_productivity_results(hydro_results))
    results.extend(
        _result_comparisons(
            aligned.source_thermal,
            aligned.novomodelo_thermal,
            _THERMAL_VARIABLES,
            names=aligned.thermal_names,
        )
    )
    results.extend(
        _result_comparisons(
            aligned.source_bus,
            aligned.novomodelo_bus,
            _BUS_VARIABLES,
            names=aligned.bus_names,
        )
    )
    one_sided: list[SideValue] = []
    unmatched: list[SideValue] = []
    for source, novomodelo, variables, alignment in (
        (
            aligned.source_hydro,
            aligned.novomodelo_hydro,
            _HYDRO_VARIABLES,
            aligned.alignment.hydros,
        ),
        (
            aligned.source_thermal,
            aligned.novomodelo_thermal,
            _THERMAL_VARIABLES,
            aligned.alignment.thermals,
        ),
        (
            aligned.source_bus,
            aligned.novomodelo_bus,
            _BUS_VARIABLES,
            aligned.alignment.buses,
        ),
    ):
        lone, extra = _side_only_values(source, novomodelo, variables, alignment)
        one_sided.extend(lone)
        unmatched.extend(extra)
    unmatched.extend(_idle_hydro_values(aligned))
    return results, one_sided, unmatched


class _OverviewCostFields(TypedDict):
    """The Overview tab's cost fields of
    :class:`~novomodelo_bridge.comparators.model.PercentileData`, plus the
    ``nw_sin`` frame their per-stage rows are unioned onto."""

    nw_costs: dict[str, float]
    novomodelo_costs: dict[str, float]
    novomodelo_stage_costs: pl.DataFrame
    nw_sin: pl.DataFrame
    gnl_delivered: dict[str, float]


def _overview_cost_fields(
    case: DecompCase,
    id_map: DecompIdMap,
    decomp_dir: Path,
    novomodelo_output_dir: Path,
    nw_sin: pl.DataFrame,
) -> _OverviewCostFields:
    """Both models' cost breakdowns and Novomodelo's per-stage costs.

    The DECOMP per-stage ``COPER``/``CUSTO_FUTURO``/``CTERM`` rows are unioned
    onto *nw_sin*'s EARM/ENA rows via :func:`_union_cost_rows`. On a deck with
    GNL plants, ``gnl_delivered`` holds each model's GNL delivered in the
    study, under ``reference`` and ``novomodelo``.
    """
    from novomodelo_bridge.decomp.converters.anticipated import is_gnl_enabled
    from novomodelo_bridge.decomp.converters.network import (
        bus_deficit_curves,
        deficit_curves,
    )
    from novomodelo_bridge.decomp.load import dp_block_loads

    dp_loads = dp_block_loads(case.dadger, id_map, case.calendar)
    curves = deficit_curves(case.dadger, case.calendar, dp_loads, id_map)
    by_bus = {
        curve.bus_id: curve
        for curve in bus_deficit_curves(curves, dp_loads, id_map, case.calendar)
    }
    by_code = {
        code: by_bus[id_map.bus_id(code)]
        for code in id_map.bus_codes
        if id_map.bus_id(code) in by_bus
    }
    gnl = is_gnl_enabled(case.dadgnl)
    nw_costs, nw_cost_rows, reference_gnl = _cost_frames(decomp_dir, by_code, gnl=gnl)
    gnl_delivered: dict[str, float] = {}
    if reference_gnl is not None:
        gnl_delivered["reference"] = reference_gnl
    if gnl:
        novomodelo_gnl = novomodelo_readers.read_novomodelo_gnl_delivered_cost(
            novomodelo_output_dir
        )
        if novomodelo_gnl is not None:
            gnl_delivered["novomodelo"] = novomodelo_gnl
    return {
        "gnl_delivered": gnl_delivered,
        "nw_costs": nw_costs,
        "novomodelo_costs": novomodelo_readers.read_novomodelo_cost_breakdown(
            novomodelo_output_dir
        ),
        "novomodelo_stage_costs": novomodelo_readers.read_novomodelo_stage_costs(
            novomodelo_output_dir
        ),
        "nw_sin": _union_cost_rows(nw_sin, nw_cost_rows),
    }


class _PerformanceFields(TypedDict):
    """The Performance tab's timing fields of
    :class:`~novomodelo_bridge.comparators.model.PercentileData`."""

    nw_tim_iterations: pl.DataFrame
    nw_tim_stages: dict[str, float]
    nw_max_stage: int | None
    novomodelo_training_seconds: float
    novomodelo_iteration_timing: pl.DataFrame


def _performance_fields(
    decomp_dir: Path, novomodelo_output_dir: Path, aligned: _AlignedDecompFrames
) -> _PerformanceFields:
    """Both models' wall-clock timings, with no fabricated DECOMP
    forward/backward split."""
    return {
        "nw_tim_stages": _decomp_tim_stages(decomp_dir),
        "nw_tim_iterations": _decomp_tim_iterations(decomp_dir),
        # Doubles as the Constraints tab's stage clamp.
        "nw_max_stage": _decomp_max_stage(aligned),
        "novomodelo_training_seconds": (
            novomodelo_readers.read_novomodelo_training_duration(novomodelo_output_dir)
        ),
        "novomodelo_iteration_timing": (
            novomodelo_readers.read_novomodelo_iteration_timing(novomodelo_output_dir)
        ),
    }


class _GenericConstraintFields(TypedDict):
    """The Constraints tab's ``gc_*`` fields of
    :class:`~novomodelo_bridge.comparators.model.PercentileData`."""

    gc_constraints: list[dict]
    gc_bounds: pl.DataFrame
    gc_lhs_newave: pl.DataFrame
    gc_lhs_novomodelo: pl.DataFrame


def _generic_constraint_fields(
    case: DecompCase,
    id_map: DecompIdMap,
    novomodelo_output_dir: Path,
    *,
    probabilities: pl.DataFrame,
) -> _GenericConstraintFields:
    """Both models' generic-constraint LHS and their bounds."""
    from novomodelo_bridge.comparators.constraints import (
        evaluate_lhs_novomodelo,
        stage_bounds_novomodelo,
    )

    novomodelo_case_dir = case_dir_for(novomodelo_output_dir)
    gc_resolved = novomodelo_readers.read_novomodelo_resolved_generic_constraints(
        novomodelo_case_dir, novomodelo_output_dir
    )
    gc_constraints = gc_resolved.constraints
    if gc_constraints:
        gc_lhs_cb = evaluate_lhs_novomodelo(gc_resolved, novomodelo_output_dir)
        gc_lhs_nw = _generic_constraint_lhs_decomp(
            case, id_map, gc_constraints, probabilities=probabilities
        )
    else:
        gc_lhs_cb = pl.DataFrame()
        gc_lhs_nw = pl.DataFrame()
    return {
        "gc_constraints": gc_constraints,
        "gc_bounds": stage_bounds_novomodelo(gc_resolved, novomodelo_output_dir),
        "gc_lhs_newave": gc_lhs_nw,
        "gc_lhs_novomodelo": gc_lhs_cb,
    }


class _VerbatimReadFields(TypedDict):
    """The :class:`~novomodelo_bridge.comparators.model.PercentileData` fields
    passed through unchanged from a single reader each."""

    bus: pl.DataFrame
    nw_convergence: pl.DataFrame
    novomodelo_convergence: pl.DataFrame
    bus_aggregates: pl.DataFrame
    novomodelo_bus_meta: dict[int, dict]
    novomodelo_hydro_means: pl.DataFrame
    novomodelo_thermal_means: pl.DataFrame
    line: pl.DataFrame
    hydro: pl.DataFrame
    novomodelo_hydro_bounds: pl.DataFrame
    novomodelo_thermal_bounds: pl.DataFrame
    thermal: pl.DataFrame


def _verbatim_read_fields(
    decomp_dir: Path,
    novomodelo_output_dir: Path,
    *,
    bus_labels: Mapping[int, str],
) -> _VerbatimReadFields:
    """The percentile bands, the Convergence overlay, the Energy Balance
    novomodelo-side frames and the plant bounds.

    The hydro frames keep the ``NW`` plants, which are compared with nothing:
    the case's system sums count their inflow. A paired bus goes by its label.
    """
    plant_bounds = read_novomodelo_plant_bounds(novomodelo_output_dir)
    bus_meta = novomodelo_readers.read_novomodelo_bus_metadata(novomodelo_output_dir)
    for code, label in bus_labels.items():
        if code in bus_meta:
            bus_meta[code]["name"] = label
    return {
        "bus": novomodelo_readers.read_novomodelo_bus_percentiles(
            novomodelo_output_dir
        ),
        "nw_convergence": _decomp_convergence_frame(decomp_dir),
        "novomodelo_convergence": novomodelo_readers.read_novomodelo_convergence(
            novomodelo_output_dir
        ),
        "bus_aggregates": novomodelo_readers.read_novomodelo_bus_aggregates(
            novomodelo_output_dir
        ),
        "novomodelo_bus_meta": bus_meta,
        "novomodelo_hydro_means": novomodelo_readers.read_novomodelo_hydro_means(
            novomodelo_output_dir
        ),
        "novomodelo_thermal_means": novomodelo_readers.read_novomodelo_thermal_means(
            novomodelo_output_dir
        ),
        "line": novomodelo_readers.read_novomodelo_line_percentiles(
            novomodelo_output_dir
        ),
        "hydro": _novomodelo_hydro_percentiles(novomodelo_output_dir),
        "novomodelo_hydro_bounds": plant_bounds.hydro,
        "novomodelo_thermal_bounds": plant_bounds.thermal,
        "thermal": novomodelo_readers.read_novomodelo_thermal_percentiles(
            novomodelo_output_dir
        ),
    }


def _report_unresolved_results(
    codes: Mapping[str, Sequence[int]], corridors: Sequence[Sequence[int]]
) -> None:
    """Report the values of DECOMP's result tables that match nothing the deck
    declares: *codes* per entity type, and the interchange *corridors*."""
    rows: list[list[object]] = [
        [entity_type, code]
        for entity_type, entity_codes in codes.items()
        for code in entity_codes
    ]
    rows.extend(["line", f"{de} -> {para}"] for de, para in corridors)
    if not rows:
        return
    emit(
        Diagnostic(
            code="decomp-result-entity-unresolved",
            severity=Severity.WARNING,
            category="Compare data",
            title=f"DECOMP results left out of the comparison ({len(rows)})",
            summary=(
                "DECOMP's result tables give values for the listed plants, buses "
                "or interchange corridors, which the deck does not declare, so the "
                "report leaves them out."
            ),
            table=DiagnosticTable(
                columns=["Entity", "Code"], rows=rows, justify=["left", "right"]
            ),
        ),
        logger=_LOG,
    )


def build_decomp_dataset(
    decomp_dir: Path,
    novomodelo_output_dir: Path,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    alignment: SystemAlignment | None = None,
) -> ComparisonDataset:
    """Build the canonical results dataset for a DECOMP-vs-Novomodelo comparison.

    The deck is parsed once into a
    :class:`~novomodelo_bridge.decomp.case.DecompCase` and
    :func:`_scenario_probabilities` is read once; every section shares both.
    The productivity, REE and evaporation rows have no ``PercentileData``
    field and travel in ``results``. Nothing is fabricated to fill a gap: the
    percentile bands stay empty when the Novomodelo run has none (the
    deterministic 2-node tree), so those sections render their "No data" path.

    Args:
        decomp_dir: The deck directory (results resolved via the deck's
            union discovery).
        tolerance: The close band of each summary row's gap (see
            :mod:`novomodelo_bridge.core.agreement`).
        alignment: :func:`align_case_entities`' result, when the caller
            already has it.

    Returns:
        The validated dataset. ``metadata["unmapped"]`` lists, ascending, the
        codes of the deck plants the case leaves out (:func:`plants_left_out`).
    """
    from novomodelo_bridge.comparators.analyze import build_results_dataset
    from novomodelo_bridge.decomp.case import DecompCase

    case = DecompCase.from_directory(decomp_dir)
    id_map = case.id_map
    probabilities = _scenario_probabilities(decomp_dir)

    aligned = _read_aligned_frames(
        case,
        novomodelo_output_dir,
        probabilities=probabilities,
        alignment=alignment,
    )
    results, one_sided, unmatched = _aligned_result_comparisons(aligned)

    line_bounds, line_meta = novomodelo_readers.read_novomodelo_network_lines(
        novomodelo_output_dir
    )
    line_results, lone_lines, unresolved_lines = _line_result_comparisons(
        decomp_dir,
        novomodelo_output_dir,
        id_map,
        aligned.alignment.lines,
        probabilities=probabilities,
    )
    results.extend(line_results)
    one_sided.extend(lone_lines)
    results = merge_shared_plant_buses(results, novomodelo_output_dir)

    cost_fields = _overview_cost_fields(
        case, id_map, decomp_dir, novomodelo_output_dir, aligned.nw_sin
    )
    performance_fields = _performance_fields(decomp_dir, novomodelo_output_dir, aligned)
    novomodelo_hydro_meta = _merge_hydro_bus_ids(
        novomodelo_readers.read_novomodelo_hydro_metadata(novomodelo_output_dir),
        novomodelo_readers.read_novomodelo_hydro_bus_labels(novomodelo_output_dir),
    )

    operating_points = compare_operating_points(
        decomp_dir,
        case,
        aligned.alignment.hydros,
        novomodelo_output_dir,
        probabilities,
    )
    _log_decomp_fpha_deck_summary(decomp_dir)

    ree_results = _ree_result_comparisons(
        case,
        id_map,
        decomp_dir,
        novomodelo_output_dir,
        probabilities=probabilities,
        stage_hours=_novomodelo_stage_hours(novomodelo_output_dir) or None,
    )
    results.extend(ree_results)

    evaporation_results, lone_evaporation, unmatched_evaporation = (
        _evaporation_result_comparisons(
            decomp_dir,
            novomodelo_output_dir,
            aligned.novomodelo_hydro,
            aligned.alignment.hydros,
            probabilities=probabilities,
        )
    )
    results.extend(evaporation_results)
    one_sided.extend(lone_evaporation)
    unmatched.extend(unmatched_evaporation)

    constraint_fields = _generic_constraint_fields(
        case, id_map, novomodelo_output_dir, probabilities=probabilities
    )

    pct = PercentileData(
        # Paired buses only: the report matches buses by name, so a renumbered
        # bus would take a panel from its case-side namesake.
        nw_bus_names=_pair_labels(aligned.alignment.buses),
        nw_hydro_names=aligned.hydro_names,
        nw_market=aligned.nw_market,
        nw_net_load=aligned.nw_net_load,
        # DECOMP's estagio is 1-based from the deck's first stage: fixed, not
        # derived from the data.
        nw_offset=1,
        line_bounds=line_bounds,
        line_meta=line_meta,
        novomodelo_hydro_meta=novomodelo_hydro_meta,
        # DECOMP has no withdrawal/evaporation-slack analog, so the slack charts
        # show Novomodelo alone.
        nw_hydro_slacks=pl.DataFrame(),
        # DECOMP ships no pmo.dat, so the static productivity table has no
        # counterpart; realized productivity travels as ``results`` rows.
        productivity_detail=pl.DataFrame(),
        **cost_fields,
        **performance_fields,
        **_verbatim_read_fields(
            decomp_dir,
            novomodelo_output_dir,
            bus_labels=_pair_labels(aligned.alignment.buses),
        ),
        **operating_point_fields(operating_points),
        **constraint_fields,
    )
    dataset = build_results_dataset(
        results, pct, tolerance, one_sided=one_sided, unmatched=unmatched
    )
    _report_unresolved_results(
        {
            **aligned.unmapped,
            # An idle plant is in the deck; the report leaves it out by design.
            "hydro": sorted(
                set(aligned.unmapped["hydro"]) - set(id_map.idle_hydro_codes)
            ),
        },
        unresolved_lines,
    )
    dataset.metadata["unmapped"] = [plant.code for plant in plants_left_out(case)]
    return dataset
