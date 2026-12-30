"""Both models compared at the NEWAVE per-block operating points.

Reads the source model's points from the nwlistop plant tables and its
production model from the ``fpha`` reports into the shapes
:mod:`novomodelo_bridge.comparators.operating_points` takes. Its conventions, each
checked against its own printed heads (``hmont``, ``hjus``, ``hliq``) and
exact production (``gh_fphexat``):

- Its planes read ``GH <= fc · (γ0 + γv · V_u + γq · Q + γs · S)``, ``V_u``
  measured above the plant's minimum storage; period ``p`` is stage ``p``
  minus the study's first month.
- Its FPHA storage is the stage's mean: the minimum plus the mean of the
  initial and final useful storage (``varmuh``), the first stage starting
  from the ``confhd`` initial storage. A daily or run-of-river plant is held
  at its reference volume.
- The forebay comes from the cota polynomial. The tailrace is read at
  ``Q + S``, with spill left out where ``hidr.dat`` says it does not reach
  the tailrace, on the ``polinjus`` families (``canal_fuga_medio`` without
  them) interpolated at the downstream plant's forebay at the same point.
  ``G_max`` is the ``fpha_eco`` generation window.
- Generation is printed in MWmes per block: the block's mean MW times its
  share of the month.

Its points are flagged worthless on the submarket CMO (``cmarg``).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import polars as pl

from novomodelo_bridge.comparators.analyze import (
    build_fpha_comparison,
    one_sided_fpha_metrics,
)
from novomodelo_bridge.comparators.code_alignment import (
    COMPARED,
    REFERENCE,
    Alignment,
)
from novomodelo_bridge.comparators.newave.alignment import plant_submarkets
from novomodelo_bridge.comparators.newave.readers import (
    read_fpha_grid,
    read_fpha_planes,
    read_nwlistop_block_cmo,
    read_nwlistop_hydro_blocks,
    read_nwlistop_hydro_storage,
)
from novomodelo_bridge.comparators.operating_points import (
    PLANE_SCHEMA,
    ZERO_PRICE,
    FitWindow,
    Hydraulics,
    OperatingPointComparison,
    ProductivityFrames,
    SourceProductionModel,
    StagePhysics,
    evaluate_both_models,
    evaluate_source_model,
    flag_ties,
    joined_frames,
    masked_hydro,
    novomodelo_only_frames,
    novomodelo_points,
    productivity_frames,
    source_only_frames,
    tie_share,
    window_gh_max,
)
from novomodelo_bridge.core.calendar_months import month_hours
from novomodelo_bridge.core.diagnostics import Diagnostic, Severity, emit
from novomodelo_bridge.core.pandas_utils import (
    as_frame_or_empty,
    as_int,
    is_na,
)
from novomodelo_bridge.core.tailrace import (
    TailraceFamily,
    TailraceSegment,
    tailrace_families_from_polinjus,
)
from novomodelo_bridge.newave.converters.hydro import read_cadastro
from novomodelo_bridge.newave.converters.hydro.geometry import held_volume
from novomodelo_bridge.newave.converters.hydro.reference_volumes import (
    initial_storage_hm3,
)
from novomodelo_bridge.newave.converters.temporal import block_fractions
from novomodelo_bridge.newave.horizon import stage_dates_for
from novomodelo_bridge.novomodelo import readers as novomodelo_readers

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from pathlib import Path

    import pandas as pd

    from novomodelo_bridge.newave.case import NewaveCase

_LOG = logging.getLogger(__name__)


def compare_operating_points(
    case: NewaveCase, hydros: Alignment, novomodelo_output_dir: Path
) -> OperatingPointComparison:
    """Compare both models' FPHA surfaces and, from the nwlistop plant
    tables, their per-block operating points.

    A plant only one side has keeps that side's plane counts in the metrics
    and gets its own rows in the split, fit-input and slice frames; the
    surfaces, tie shares and masked values hold the pairs. Without the plant
    tables only the surface frames are filled, with a note naming the
    ``nwlistop.dat`` plant list.
    """
    names = {pair.code: pair.label for pair in hydros.pairs}
    code_to_novomodelo = {pair.code: pair.code for pair in hydros.pairs}
    newave_dir = case.files.directory
    novomodelo_planes = novomodelo_readers.read_novomodelo_fpha_planes(
        novomodelo_output_dir
    )
    source_planes = read_fpha_planes(newave_dir)
    grid = read_fpha_grid(newave_dir)
    if novomodelo_planes is None or source_planes is None or grid is None:
        return OperatingPointComparison()
    _LOG.info("Comparing fitted production functions (FPHA)...")
    metrics, surface, spill = build_fpha_comparison(
        source_planes, grid, novomodelo_planes, code_to_novomodelo, names
    )
    one_sided = _one_sided_metrics(
        hydros, source_planes, novomodelo_planes, case.horizon.start_month
    )
    surfaces = {
        "metrics": pl.concat([metrics, *one_sided], how="diagonal"),
        "surface": surface,
        "spill": spill,
    }

    horizon = case.horizon
    blocks = read_nwlistop_hydro_blocks(
        newave_dir, horizon.start_year, horizon.start_month
    )
    if blocks.is_empty():
        emit(
            Diagnostic(
                code="nwlistop-plant-tables-missing",
                severity=Severity.INFO,
                category="Compare data",
                title="No nwlistop plant tables",
                summary=(
                    "The source-model run has no per-plant nwlistop tables "
                    "(ghiduh<NNN>.out), so the Productivity tab leaves out "
                    "both models' operating points. Set the plant list in "
                    "nwlistop.dat to 999 (every plant) and rerun nwlistop to "
                    "add them."
                ),
            ),
            logger=_LOG,
        )
        return OperatingPointComparison(**surfaces)

    return OperatingPointComparison(
        **surfaces,
        **_point_frames(
            case,
            hydros,
            blocks,
            source_planes,
            grid,
            novomodelo_planes,
            novomodelo_output_dir,
        ),
    )


def _point_frames(
    case: NewaveCase,
    hydros: Alignment,
    blocks: pl.DataFrame,
    source_planes: pl.DataFrame,
    grid: pl.DataFrame,
    novomodelo_planes: pl.DataFrame,
    novomodelo_output_dir: Path,
) -> dict[str, pl.DataFrame]:
    """The pairs' operating-point frames, with each lone plant's own rows in the
    split, fit-input and slice frames."""
    paired = {pair.code: pair.label for pair in hydros.pairs}
    reference_only = {plant.code: plant.name for plant in hydros.only_in_reference}
    compared_only = {plant.code: plant.name for plant in hydros.only_in_compared}
    cadastro = read_cadastro(case)
    source = _source_points(
        case, cadastro, blocks, {c: c for c in (*paired, *reference_only)}
    )
    novomodelo = novomodelo_points(
        novomodelo_output_dir, {c: c for c in (*paired, *compared_only)}
    )
    source_by_key = {
        (int(k[0]), int(k[1])): v.select(list(PLANE_SCHEMA))
        for k, v in source_planes.with_columns(
            (pl.col("periodo") - case.horizon.start_month).alias("stage")
        )
        .partition_by(["newave_code", "stage"], as_dict=True)
        .items()
    }
    novomodelo_by_key = {
        (int(k[0]), int(k[1])): v
        for k, v in novomodelo_planes.partition_by(
            ["hydro_id", "stage_id"], as_dict=True
        ).items()
    }

    frames: dict[str, pl.DataFrame] = {}
    parts: list[ProductivityFrames] = []
    paired_source = _points_of(source, paired)
    paired_novomodelo = _points_of(novomodelo, paired)
    if not paired_source.is_empty() and not paired_novomodelo.is_empty():
        paired_source, paired_novomodelo = flag_ties(paired_source, paired_novomodelo)
        frames = {
            "tie_share": tie_share(paired_source, paired_novomodelo),
            "masked_hydro": masked_hydro(paired_source, paired_novomodelo, paired),
        }
        keys = {k for k in source_by_key if k[0] in paired and k in novomodelo_by_key}
        model = _source_model(case, cadastro, paired_source, source_by_key, grid, keys)
        if model is not None:
            source_eval, novomodelo_eval = evaluate_both_models(
                paired_source,
                paired_novomodelo,
                model,
                novomodelo_by_key,
                novomodelo_output_dir,
            )
            parts.append(
                productivity_frames(
                    source_eval,
                    novomodelo_eval,
                    model,
                    novomodelo_by_key,
                    novomodelo_output_dir,
                    _exact_check(source_eval),
                    paired,
                )
            )
    if not _points_of(source, reference_only).is_empty():
        keys = {k for k in source_by_key if k[0] in reference_only}
        model = _source_model(case, cadastro, source, source_by_key, grid, keys)
        if model is not None:
            source_eval = evaluate_source_model(source, model)
            parts.append(
                source_only_frames(
                    source_eval, model, _exact_check(source_eval), reference_only
                )
            )
    if not _points_of(novomodelo, compared_only).is_empty():
        parts.append(
            novomodelo_only_frames(
                novomodelo, novomodelo_by_key, novomodelo_output_dir, compared_only
            )
        )
    return {**frames, **joined_frames(*parts)}


def _points_of(points: pl.DataFrame, codes: Collection[int]) -> pl.DataFrame:
    """*points* of the plants in *codes*; an empty point frame has no columns."""
    if points.is_empty():
        return points
    return points.filter(pl.col("code").is_in(list(codes)))


def _one_sided_metrics(
    hydros: Alignment,
    source_planes: pl.DataFrame,
    novomodelo_planes: pl.DataFrame,
    first_month: int,
) -> list[pl.DataFrame]:
    """The metric rows of the plants only one side has, from that side's planes."""
    sides = (
        (
            REFERENCE,
            hydros.only_in_reference,
            source_planes.select(
                pl.col("newave_code").alias("code"),
                (pl.col("periodo") - first_month).alias("stage"),
            ),
        ),
        (
            COMPARED,
            hydros.only_in_compared,
            novomodelo_planes.select(
                pl.col("hydro_id").alias("code"), pl.col("stage_id").alias("stage")
            ),
        ),
    )
    frames = []
    for side, plants, planes in sides:
        names = {plant.code: plant.name for plant in plants}
        counts = {
            (int(code), int(stage)): int(count)
            for code, stage, count in planes.filter(pl.col("code").is_in(list(names)))
            .group_by("code", "stage")
            .len()
            .iter_rows()
        }
        frames.append(one_sided_fpha_metrics(counts, names, side))
    return frames


def _source_points(
    case: NewaveCase,
    cadastro: pd.DataFrame,
    blocks: pl.DataFrame,
    code_to_novomodelo: Mapping[int, int],
) -> pl.DataFrame:
    """The source model's per-block operating points of every plant aligned
    to a Novomodelo hydro, with ``printed_exact_mw`` from ``gh_fphexat``.

    ``v_hm3`` is null for a reservoir without a ``varmuh`` table.
    """
    horizon = case.horizon
    durations = pl.DataFrame(
        [
            (stage, block, fraction, fraction * month_hours(day.year, day.month))
            for stage, (day, fractions) in enumerate(
                zip(stage_dates_for(horizon), block_fractions(case), strict=True)
            )
            for block, fraction in enumerate(fractions)
        ],
        schema={
            "stage": pl.Int64,
            "block": pl.Int64,
            "fraction": pl.Float64,
            "hours": pl.Float64,
        },
        orient="row",
    )
    points = (
        blocks.with_columns(
            pl.col("newave_code").alias("code"),
            pl.col("newave_code")
            .replace_strict(
                dict(code_to_novomodelo), default=None, return_dtype=pl.Int64
            )
            .alias("novomodelo_id"),
        )
        .filter(pl.col("novomodelo_id").is_not_null())
        .join(durations, on=["stage", "block"])
    )
    if points.is_empty():
        return pl.DataFrame()
    held = {
        as_int(code): volume
        for code, hreg in cadastro.iterrows()
        if (volume := held_volume(hreg)) is not None
    }
    cmo = read_nwlistop_block_cmo(
        case.files.directory, horizon.start_year, horizon.start_month
    )
    return (
        points.join(
            _reservoir_storage(case, cadastro),
            on=["code", "stage", "scenario"],
            how="left",
        )
        .with_columns(
            pl.coalesce(
                pl.col("code").replace_strict(
                    held, default=None, return_dtype=pl.Float64
                ),
                pl.col("v_hm3"),
            ).alias("v_hm3"),
            pl.col("code")
            .replace_strict(plant_submarkets(case), default=None, return_dtype=pl.Int64)
            .alias("submarket_code"),
        )
        .join(cmo, on=["submarket_code", "stage", "scenario", "block"], how="left")
        .select(
            "code",
            "novomodelo_id",
            "stage",
            "scenario",
            "block",
            (pl.col("hours") / pl.col("scenario").n_unique().over("stage")).alias(
                "weight"
            ),
            "v_hm3",
            pl.col("turbined_m3s").fill_null(0.0).alias("q_m3s"),
            pl.col("spillage_m3s").fill_null(0.0).alias("s_m3s"),
            (
                pl.col("turbined_m3s").fill_null(0.0)
                + pl.col("spillage_m3s").fill_null(0.0)
            ).alias("outflow_m3s"),
            (pl.col("generation_mwmes").fill_null(0.0) / pl.col("fraction")).alias(
                "gh_mw"
            ),
            (pl.col("exact_generation_mwmes") / pl.col("fraction")).alias(
                "printed_exact_mw"
            ),
            (pl.col("cmo").abs() < ZERO_PRICE).fill_null(False).alias("worthless"),
        )
    )


def _reservoir_storage(case: NewaveCase, cadastro: pd.DataFrame) -> pl.DataFrame:
    """``(code, stage, scenario, v_hm3)``: each reservoir's minimum plus the
    mean of its initial and final useful storage over the stage."""
    horizon = case.horizon
    final = read_nwlistop_hydro_storage(
        case.files.directory, horizon.start_year, horizon.start_month
    )
    plants = case.hydro_plants
    initial_percent = {
        int(code): float(percent)
        for code, percent in zip(
            plants["codigo_usina"], plants["volume_inicial_percentual"], strict=True
        )
    }
    floors = pl.DataFrame(
        [
            (
                as_int(code),
                float(hreg["volume_minimo"]),
                initial_storage_hm3(hreg, initial_percent[as_int(code)])
                - float(hreg["volume_minimo"]),
            )
            for code, hreg in cadastro.iterrows()
            if as_int(code) in initial_percent
        ],
        schema={"code": pl.Int64, "v_min": pl.Float64, "initial_useful": pl.Float64},
        orient="row",
    )
    return (
        final.rename({"newave_code": "code"})
        .join(floors, on="code")
        .sort("code", "scenario", "stage")
        .select(
            "code",
            "stage",
            "scenario",
            (
                pl.col("v_min")
                + (
                    pl.col("useful_storage_final_hm3")
                    .shift(1)
                    .over("code", "scenario")
                    .fill_null(pl.col("initial_useful"))
                    + pl.col("useful_storage_final_hm3")
                )
                / 2.0
            ).alias("v_hm3"),
        )
    )


def _source_model(
    case: NewaveCase,
    cadastro: pd.DataFrame,
    source: pl.DataFrame,
    source_by_key: Mapping[tuple[int, int], pl.DataFrame],
    grid: pl.DataFrame,
    keys: set[tuple[int, int]],
) -> SourceProductionModel | None:
    """The source model's production model at those of *keys* that ``hidr.dat``,
    the ``varmuh`` storage and a tailrace curve cover; ``None`` for none."""
    first_month = case.horizon.start_month
    keys = {(code, stage) for code, stage in keys if code in cadastro.index}
    fitted = {code for code, _ in keys}
    unstored = sorted(
        fitted
        & set(source.filter(pl.col("v_hm3").is_null()).get_column("code").to_list())
    )
    if unstored:
        _LOG.info(
            "No nwlistop storage (varmuh) for plants %s; their FPHA is left out "
            "of the operating-point comparison.",
            unstored,
        )
    hydraulics = _plant_hydraulics(case, cadastro, fitted - set(unstored))
    keys = {(code, stage) for code, stage in keys if code in hydraulics}
    if not keys:
        return None

    windows = {
        (int(r["newave_code"]), int(r["periodo"]) - first_month): FitWindow(
            v_min_hm3=r["v_min_hm3"],
            v_max_hm3=r["v_max_hm3"],
            q_max_m3s=r["q_max_m3s"],
            grid=f"{int(r['n_v'])} × {int(r['n_q'])}",
            gh_max_mw=r["gh_max_mw"],
        )
        for r in grid.iter_rows(named=True)
    }
    cota = {
        as_int(code): tuple(float(hreg[f"a{i}_volume_cota"]) for i in range(5))
        for code, hreg in cadastro.iterrows()
    }
    return SourceProductionModel(
        planes={key: source_by_key[key] for key in keys},
        windows=windows,
        hydraulics=hydraulics,
        physics={
            (code, stage): StagePhysics(
                cota=cota[code],
                rho_esp=float(cadastro.loc[code, "produtibilidade_especifica"]),
                losses=float(cadastro.loc[code, "perdas"] or 0.0),
                max_generation_mw=window_gh_max(windows, code, stage),
            )
            for code, stage in keys
        },
        downstream={(code, stage): _downstream(cadastro, code) for code, stage in keys},
        cota=lambda code, _stage: cota[code],
    )


def _downstream(cadastro: pd.DataFrame, code: int) -> int | None:
    """The plant ``hidr.dat`` names downstream of *code*, ``None`` for none."""
    raw = cadastro.loc[code, "codigo_usina_jusante"]
    if is_na(raw) or int(raw) == 0 or int(raw) not in cadastro.index:
        return None
    return int(raw)


def _plant_hydraulics(
    case: NewaveCase, cadastro: pd.DataFrame, codes: set[int]
) -> dict[int, Hydraulics]:
    """Each plant's exact-function inputs; a plant with neither ``polinjus``
    families nor ``canal_fuga_medio`` is left out and logged."""
    polinjus = case.polinjus
    families = (
        {}
        if polinjus is None
        else tailrace_families_from_polinjus(
            as_frame_or_empty(polinjus.hidreletrica_curvajusante(df=True)),
            as_frame_or_empty(
                polinjus.hidreletrica_curvajusante_polinomio_segmento(df=True)
            ),
        )
    )
    hydraulics: dict[int, Hydraulics] = {}
    missing: list[int] = []
    for code in sorted(codes):
        hreg = cadastro.loc[code]
        plant_families = families.get(code) or _constant_tailrace(hreg)
        if plant_families is None:
            missing.append(code)
            continue
        hydraulics[code] = Hydraulics(
            families=plant_families,
            spill_in_tailrace=bool(int(hreg["influencia_vertimento_canal_fuga"])),
            tipo_perda=int(hreg.get("tipo_perda", 0) or 0),
            volume_floor_hm3=float(hreg["volume_minimo"]),
        )
    if missing:
        _LOG.info(
            "No tailrace curve for plants %s; their FPHA is left out of the "
            "operating-point comparison.",
            missing,
        )
    return hydraulics


def _constant_tailrace(hreg: pd.Series) -> tuple[TailraceFamily, ...] | None:
    """``canal_fuga_medio`` as one constant tailrace family."""
    level = hreg.get("canal_fuga_medio")
    if is_na(level):
        return None
    return (
        TailraceFamily(
            downstream_reference_level_m=math.nan,
            segments=(
                TailraceSegment(
                    outflow_max_m3s=math.inf,
                    coefficients=(float(level), 0.0, 0.0, 0.0, 0.0),
                ),
            ),
        ),
    )


def _exact_check(source_eval: pl.DataFrame) -> dict[tuple[int, int], float]:
    """``{(code, stage): max |exact − printed exact|}`` over the points that
    print ``gh_fphexat``."""
    return {
        (int(code), int(stage)): float(worst)
        for code, stage, worst in source_eval.filter(
            pl.col("printed_exact_mw").is_not_null()
        )
        .group_by("code", "stage")
        .agg((pl.col("exact_mw") - pl.col("printed_exact_mw")).abs().max())
        .iter_rows()
    }
