"""Both models compared at the DECOMP per-block operating points.

Reads the source model's points and production model into the shapes
:mod:`novomodelo_bridge.comparators.operating_points` takes. Its conventions, each
checked against its own printed deviation table (``dec_desvfpha``):

- Its planes read ``GH <= fc · (rhs + cv · V_u + cq · Q + cs · S + cl ·
  Q_lat)``, ``V_u`` measured above the ``hidr.dat`` minimum and ``Q_lat`` the
  ``VU`` share of the influencing plants' turbined plus spilled flow in the
  same block. The ``VA`` gauge flow is folded into ``rhs``.
- Its FPHA storage is the stage's mean, the effective minimum plus the mean of
  the initial and final useful volumes.
- The forebay comes from the effective cota polynomial. The tailrace is read
  at ``VL · (Q + S) + Q_lat + VA flow``, with spill left out where
  ``hidr.dat`` says it does not reach the tailrace. ``G_max`` is the
  ``eco_fpha_`` generation window. The ``VA`` flow is the factor times the
  mapped plant's incremental inflow in the same stage and scenario, the gauge
  mapped through the effective ``AC NUMPOS`` gauge of stage 0.

Its points are flagged worthless on the submarket CMO; the source model
prints no water value.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING

import polars as pl

from novomodelo_bridge.comparators.analyze import (
    build_fpha_comparison,
    novomodelo_fpha_surfaces,
    one_sided_fpha_surfaces,
    one_sided_plant_metrics,
)
from novomodelo_bridge.comparators.code_alignment import COMPARED, REFERENCE
from novomodelo_bridge.comparators.decomp.readers import (
    DEC_OPER_SIST_EFFECT,
    DEC_OPER_USIH_EFFECT,
    read_avl_cortesfpha,
    read_dec_desvfpha,
    read_dec_oper_sist,
    read_dec_oper_usih,
    read_eco_fpha,
    read_or_note,
)
from novomodelo_bridge.comparators.fpha import plant_ranges
from novomodelo_bridge.comparators.operating_points import (
    LINK_SCHEMA,
    POINT_KEYS,
    ZERO_PRICE,
    FitWindow,
    Hydraulics,
    OperatingPointComparison,
    SourceProductionModel,
    StagePhysics,
    evaluate_both_models,
    evaluate_source_model,
    flag_ties,
    head,
    joined_frames,
    masked_hydro,
    novomodelo_only_frames,
    novomodelo_points,
    points_of,
    productivity_frames,
    source_only_frames,
    tie_share,
    weighted_mean,
    window_gh_max,
)
from novomodelo_bridge.core.pandas_utils import as_frame
from novomodelo_bridge.decomp.converters.cadastro import (
    EffectiveCadastro,
    build_effective_cadastro,
    effective_storage_range,
)
from novomodelo_bridge.decomp.converters.hydro.turbine_limit import tailrace_families
from novomodelo_bridge.novomodelo import readers as novomodelo_readers

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from novomodelo_bridge.comparators.code_alignment import Alignment
    from novomodelo_bridge.comparators.operating_points import ProductivityFrames
    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.id_map import DecompIdMap

_LOG = logging.getLogger(__name__)

#: What the report leaves out when an FPHA report does not parse, completing
#: ``"<file> could not be read, so ..."``. These reports are optional: an
#: absent one is no finding.
_AVL_CORTESFPHA_EFFECT = (
    "the report leaves out the comparison with DECOMP's production function."
)
_ECO_FPHA_EFFECT = (
    "the production-function comparison leaves out DECOMP's fitting windows."
)
_DEC_DESVFPHA_EFFECT = (
    "the production-function comparison leaves out its check against "
    "DECOMP's printed deviations."
)

#: ``avl_cortesfpha`` coefficient -> the shared plane column.
_PLANE_COLUMNS = {
    "rhs": "gamma_0",
    "coeficiente_volume_util": "gamma_v",
    "coeficiente_vazao_turbinada": "gamma_q",
    "coeficiente_vazao_vertida": "gamma_s",
    "coeficiente_vazao_lateral": "gamma_lat",
}


def compare_operating_points(
    decomp_dir: Path,
    case: DecompCase,
    hydros: Alignment,
    novomodelo_output_dir: Path,
    probabilities: pl.DataFrame,
) -> OperatingPointComparison | None:
    """Compare both models at their per-block operating points.

    *probabilities* is the source model's ``(estagio, cenario,
    probabilidade)`` tree; when empty, each stage's scenarios weigh equally.
    A plant only one side has keeps that side's plane counts in the metrics
    and gets its own rows in the split, fit-input and slice frames; the
    surfaces, tie shares and masked values hold the pairs. ``None`` when either
    run has no per-block hydro operation. The FPHA frames are empty when either
    model fitted no planes.
    """
    usih = read_or_note(
        read_dec_oper_usih, "dec_oper_usih.csv", decomp_dir, DEC_OPER_USIH_EFFECT
    )
    if usih is None:
        return None
    sist = read_or_note(
        read_dec_oper_sist, "dec_oper_sist.csv", decomp_dir, DEC_OPER_SIST_EFFECT
    )
    if sist is None:
        return None
    eff, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)
    paired = {pair.code: pair.label for pair in hydros.pairs}
    source_codes = [*paired, *(plant.code for plant in hydros.only_in_reference)]
    case_codes = [*paired, *(plant.code for plant in hydros.only_in_compared)]
    source = _source_points(
        usih, sist, {c: c for c in source_codes}, eff, probabilities
    )
    novomodelo = novomodelo_points(novomodelo_output_dir, {c: c for c in case_codes})
    if source.is_empty() or novomodelo.is_empty():
        return None
    source, novomodelo = flag_ties(source, novomodelo)
    paired_source = points_of(source, paired)
    paired_novomodelo = points_of(novomodelo, paired)
    return OperatingPointComparison(
        **_fpha_frames(
            decomp_dir,
            case,
            hydros,
            eff,
            novomodelo_output_dir,
            source,
            novomodelo,
        ),
        tie_share=tie_share(paired_source, paired_novomodelo),
        masked_hydro=masked_hydro(paired_source, paired_novomodelo, paired),
    )


def _source_points(
    usih: pl.DataFrame,
    sist: pl.DataFrame,
    code_to_novomodelo: dict[int, int],
    eff: EffectiveCadastro,
    probabilities: pl.DataFrame,
) -> pl.DataFrame:
    """The source model's per-block operating points, every operated plant."""
    points = (
        usih.filter(pl.col("patamar").is_not_null())
        .with_columns(
            pl.col("codigo_usina").cast(pl.Int64).alias("code"),
            (pl.col("estagio").cast(pl.Int64) - 1).alias("stage"),
            pl.col("cenario").cast(pl.Int64).alias("scenario"),
            (pl.col("patamar").cast(pl.Int64) - 1).alias("block"),
        )
        .with_columns(
            pl.col("code")
            .replace_strict(code_to_novomodelo, default=None, return_dtype=pl.Int64)
            .alias("novomodelo_id")
        )
        .filter(pl.col("novomodelo_id").is_not_null())
    )
    if points.is_empty():
        return pl.DataFrame()
    if probabilities.is_empty():
        points = points.with_columns(
            (1.0 / pl.col("scenario").n_unique().over("stage")).alias("probability")
        )
    else:
        points = points.join(
            probabilities.select(
                (pl.col("estagio").cast(pl.Int64) - 1).alias("stage"),
                pl.col("cenario").cast(pl.Int64).alias("scenario"),
                pl.col("probabilidade").cast(pl.Float64).alias("probability"),
            ),
            on=["stage", "scenario"],
            how="left",
        ).with_columns(pl.col("probability").fill_null(1.0))
    floors = pl.DataFrame(
        [
            (code, stage, effective_storage_range(eff, code, stage)[0])
            for code, stage in points.select("code", "stage").unique().iter_rows()
        ],
        schema={"code": pl.Int64, "stage": pl.Int64, "floor_hm3": pl.Float64},
        orient="row",
    )
    cmo = sist.filter(pl.col("patamar").is_not_null()).select(
        (pl.col("estagio").cast(pl.Int64) - 1).alias("stage"),
        pl.col("cenario").cast(pl.Int64).alias("scenario"),
        (pl.col("patamar").cast(pl.Int64) - 1).alias("block"),
        pl.col("nome_submercado").str.strip_chars().alias("submarket"),
        pl.col("cmo").cast(pl.Float64).alias("price"),
    )
    incremental = usih.filter(pl.col("patamar").is_null()).select(
        pl.col("codigo_usina").cast(pl.Int64).alias("code"),
        (pl.col("estagio").cast(pl.Int64) - 1).alias("stage"),
        pl.col("cenario").cast(pl.Int64).alias("scenario"),
        pl.col("vazao_incremental_m3s").cast(pl.Float64).alias("incremental_m3s"),
    )
    return (
        points.join(floors, on=["code", "stage"], how="left")
        .join(incremental, on=["code", "stage", "scenario"], how="left")
        .with_columns(pl.col("nome_submercado").str.strip_chars().alias("submarket"))
        .join(cmo, on=[*POINT_KEYS, "submarket"], how="left")
        .select(
            "code",
            "novomodelo_id",
            *POINT_KEYS,
            (pl.col("probability") * pl.col("duracao").cast(pl.Float64)).alias(
                "weight"
            ),
            (
                pl.col("floor_hm3")
                + (
                    pl.col("volume_util_inicial_hm3").fill_null(0.0)
                    + pl.col("volume_util_final_hm3").fill_null(0.0)
                )
                / 2.0
            ).alias("v_hm3"),
            pl.col("vazao_turbinada_m3s")
            .cast(pl.Float64)
            .fill_null(0.0)
            .alias("q_m3s"),
            pl.col("vazao_vertida_m3s").cast(pl.Float64).fill_null(0.0).alias("s_m3s"),
            # DECOMP's defluent flow also counts the diversion, which leaves
            # the river above the plant; novomodelo's outflow does not.
            (
                pl.col("vazao_turbinada_m3s").cast(pl.Float64).fill_null(0.0)
                + pl.col("vazao_vertida_m3s").cast(pl.Float64).fill_null(0.0)
            ).alias("outflow_m3s"),
            pl.col("geracao_MW").cast(pl.Float64).fill_null(0.0).alias("gh_mw"),
            "incremental_m3s",
            (pl.col("price").abs() < ZERO_PRICE).fill_null(False).alias("worthless"),
        )
    )


def _fpha_frames(
    decomp_dir: Path,
    case: DecompCase,
    hydros: Alignment,
    eff: EffectiveCadastro,
    novomodelo_output_dir: Path,
    source: pl.DataFrame,
    novomodelo: pl.DataFrame,
) -> dict[str, pl.DataFrame]:
    """The :class:`OperatingPointComparison` FPHA fields; empty when either
    model fitted no planes."""
    source_planes = read_or_note(
        read_avl_cortesfpha,
        "avl_cortesfpha_dec.rvN",
        decomp_dir,
        _AVL_CORTESFPHA_EFFECT,
        note_missing=False,
    )
    if source_planes is None:
        return {}
    novomodelo_planes = novomodelo_readers.read_novomodelo_fpha_planes(
        novomodelo_output_dir
    )
    if (
        novomodelo_planes is None
        or novomodelo_planes.is_empty()
        or source_planes.is_empty()
    ):
        return {}
    eco = read_or_note(
        read_eco_fpha, "eco_fpha_.rvN", decomp_dir, _ECO_FPHA_EFFECT, note_missing=False
    )

    source_planes = source_planes.rename(_PLANE_COLUMNS).with_columns(
        pl.col("codigo_usina").alias("code"),
        (pl.col("estagio") - 1).alias("stage"),
    )
    source_by_key = {
        (int(k[0]), int(k[1])): v
        for k, v in source_planes.partition_by(["code", "stage"], as_dict=True).items()
    }
    novomodelo_by_key = {
        (int(k[0]), int(k[1])): v
        for k, v in novomodelo_planes.partition_by(
            ["hydro_id", "stage_id"], as_dict=True
        ).items()
    }
    paired = {pair.code: pair.label for pair in hydros.pairs}
    reference_only = {plant.code: plant.name for plant in hydros.only_in_reference}
    compared_only = {plant.code: plant.name for plant in hydros.only_in_compared}
    pairs = {
        key for key in source_by_key if key[0] in paired and key in novomodelo_by_key
    }
    lone = {key for key in source_by_key if key[0] in reference_only}
    hydraulics, links, gauge_links = _plant_hydraulics(
        case, case.id_map, {code for code, _ in pairs | lone}, eff
    )
    unfilled: list[tuple[int, int, int]] = []
    for target, plant, _ in gauge_links.iter_rows():
        n_missing = source.filter(
            (pl.col("code") == plant) & pl.col("incremental_m3s").is_null()
        ).height
        if n_missing:
            unfilled.append((target, plant, n_missing))
            _LOG.debug(
                "VA register of plant %d: plant %d has no incremental inflow at "
                "%d source points.",
                target,
                plant,
                n_missing,
            )
    if unfilled:
        _LOG.info(
            "VA registers: the gauge plant has no incremental inflow at %d source "
            "points in all (plant pairs: %d); its flow in the tailrace is taken "
            "as 0.0 there in the exact production function.",
            sum(n for _, _, n in unfilled),
            len(unfilled),
        )
    missing = sorted({code for code, _ in pairs | lone if code not in hydraulics})
    if missing:
        _LOG.info(
            "No tailrace curve for plants %s; their FPHA is left out of the "
            "operating-point comparison.",
            missing,
        )
    pairs = {(code, stage) for code, stage in pairs if code in hydraulics}
    lone = {(code, stage) for code, stage in lone if code in hydraulics}

    windows = {} if eco is None else _fit_windows(eco)

    def _model(keys: set[tuple[int, int]]) -> SourceProductionModel:
        return SourceProductionModel(
            planes={key: source_by_key[key] for key in keys},
            windows=windows,
            hydraulics=hydraulics,
            physics={
                (code, stage): StagePhysics(
                    cota=tuple(eff.cota_polynomial(code, stage)),
                    rho_esp=eff.value(code, "produtibilidade_especifica", stage),
                    losses=eff.value(code, "perdas", stage),
                    max_generation_mw=window_gh_max(windows, code, stage),
                )
                for code, stage in keys
            },
            downstream={
                (code, stage): eff.downstream_plant(code, stage) or None
                for code, stage in keys
            },
            cota=eff.cota_polynomial,
            links=links,
            gauge_links=gauge_links,
        )

    printed = read_or_note(
        read_dec_desvfpha,
        "dec_desvfpha.rvN",
        decomp_dir,
        _DEC_DESVFPHA_EFFECT,
        note_missing=False,
    )
    parts: list[ProductivityFrames] = []
    source_eval = pl.DataFrame()
    if pairs:
        model = _model(pairs)
        source_eval, novomodelo_eval = evaluate_both_models(
            source, novomodelo, model, novomodelo_by_key, novomodelo_output_dir
        )
        parts.append(
            productivity_frames(
                source_eval,
                novomodelo_eval,
                model,
                novomodelo_by_key,
                novomodelo_output_dir,
                _exact_check(printed, eff, model),
                paired,
            )
        )
    lone_eval = pl.DataFrame()
    if lone:
        model = _model(lone)
        lone_eval = evaluate_source_model(source, model)
        parts.append(
            source_only_frames(
                lone_eval,
                model,
                _exact_check(printed, eff, model),
                reference_only,
            )
        )
    if not points_of(novomodelo, compared_only).is_empty():
        parts.append(
            novomodelo_only_frames(
                novomodelo, novomodelo_by_key, novomodelo_output_dir, compared_only
            )
        )

    frames = joined_frames(*parts)
    metrics: list[pl.DataFrame] = []
    surfaces: list[tuple[pl.DataFrame, pl.DataFrame]] = []
    if pairs:
        paired_metrics, surface, spill = build_fpha_comparison(
            _folded_source_planes(source_planes, source_eval, pairs),
            None if eco is None else _source_grid(eco, hydraulics),
            novomodelo_planes,
            {code: code for code in paired},
            paired,
        )
        metrics.append(paired_metrics)
        surfaces.append((surface, spill))
    if lone and eco is not None:
        surfaces.append(
            _reference_surfaces(
                source_planes, lone_eval, lone, eco, hydraulics, reference_only
            )
        )
    metadata = novomodelo_readers.read_novomodelo_hydro_metadata(novomodelo_output_dir)
    surfaces.append(
        novomodelo_fpha_surfaces(
            novomodelo_planes,
            plant_ranges(metadata, compared_only),
            compared_only,
            COMPARED,
        )
    )
    frames["surface"], frames["spill"] = map(pl.concat, zip(*surfaces, strict=True))
    metrics.extend(
        one_sided_plant_metrics(
            hydros,
            source_planes.select("code", "stage"),
            novomodelo_planes.select(
                pl.col("hydro_id").alias("code"), pl.col("stage_id").alias("stage")
            ),
        )
    )
    frames["metrics"] = pl.concat(metrics, how="diagonal")
    return frames


def _reference_surfaces(
    planes: pl.DataFrame,
    source_eval: pl.DataFrame,
    lone: set[tuple[int, int]],
    eco: pl.DataFrame,
    hydraulics: Mapping[int, Hydraulics],
    names: Mapping[int, str],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The surface and spill frames of the deck-only plants, on the report's
    stages (``estagio`` - 1)."""
    folded, grid = (
        frame.with_columns(pl.col("periodo") - 1)
        for frame in (
            _folded_source_planes(planes, source_eval, lone),
            _source_grid(eco, hydraulics),
        )
    )
    return one_sided_fpha_surfaces(folded, grid, names, REFERENCE)


def _fit_windows(eco: pl.DataFrame) -> dict[tuple[int, int], FitWindow]:
    return {
        (int(r["codigo_usina"]), int(r["estagio"]) - 1): FitWindow(
            v_min_hm3=r["volume_armazenado_minimo"],
            v_max_hm3=r["volume_armazenado_maximo"],
            q_max_m3s=r["vazao_turbinada_maxima"],
            grid=(
                f"{int(r['numero_pontos_volume_armazenado'])}"
                f" × {int(r['numero_pontos_vazao_turbinada'])}"
            ),
            gh_max_mw=r["geracao_maxima"],
        )
        for r in eco.iter_rows(named=True)
    }


def _plant_hydraulics(
    case: DecompCase, id_map: DecompIdMap, codes: set[int], eff: EffectiveCadastro
) -> tuple[dict[int, Hydraulics], pl.DataFrame, pl.DataFrame]:
    """Each plant's exact-function inputs, the ``VU`` links and the ``VA``
    links (:data:`~novomodelo_bridge.comparators.operating_points.LINK_SCHEMA`).

    A ``VA`` gauge maps to the operated plant whose effective ``AC NUMPOS``
    gauge of stage 0 it is; one with no single such plant contributes nothing
    and is logged.
    """
    hidr = case.hidr
    families = tailrace_families(case, id_map)
    dadger = case.dadger
    vl = as_frame(dadger.vl(df=True))
    vu = as_frame(dadger.vu(df=True))
    va = as_frame(dadger.va(df=True))
    outflow_factor: dict[int, float] = (
        {}
        if vl is None
        else {
            int(c): float(f)
            for c, f in zip(
                vl["codigo_usina_influenciada"],
                vl["fator_impacto_defluencia"],
                strict=True,
            )
        }
    )
    links = pl.DataFrame(
        []
        if vu is None
        else [
            (int(t), int(i), float(f))
            for t, i, f in zip(
                vu["codigo_usina_influenciada"],
                vu["codigo_usina_influenciadora"],
                vu["fator_impacto_defluencia"],
                strict=True,
            )
        ],
        schema=LINK_SCHEMA,
        orient="row",
    )
    plants_on_gauge: dict[int, list[int]] = defaultdict(list)
    for code in sorted(id_map.operated_hydro_codes):
        plants_on_gauge[eff.inflow_gauge(code, 0)].append(code)
    gauge_rows: list[tuple[int, int, float]] = []
    unmapped: list[tuple[int, int]] = []
    if va is not None:
        for gauge, target, factor in zip(
            va["codigo_posto_influenciador"],
            va["codigo_usina_influenciada"],
            va["fator_impacto_incremental"],
            strict=True,
        ):
            plants = plants_on_gauge.get(int(gauge), [])
            if len(plants) != 1:
                unmapped.append((int(target), int(gauge)))
                _LOG.debug(
                    "VA register of plant %d: no single operated plant on gauge %d.",
                    int(target),
                    int(gauge),
                )
                continue
            gauge_rows.append((int(target), plants[0], float(factor)))
    if unmapped:
        _LOG.info(
            "VA registers with no single operated plant on their gauge: %d; their "
            "flow in the tailrace is left out of the exact production function.",
            len(unmapped),
        )
    gauge_links = pl.DataFrame(gauge_rows, schema=LINK_SCHEMA, orient="row")
    hydraulics = {
        code: Hydraulics(
            families=families[code],
            spill_in_tailrace=bool(
                int(hidr.loc[code, "influencia_vertimento_canal_fuga"])
            ),
            tipo_perda=int(hidr.loc[code, "tipo_perda"]),
            volume_floor_hm3=float(hidr.loc[code, "volume_minimo"]),
            outflow_factor=outflow_factor.get(code, 1.0),
        )
        for code in codes
        if code in families
    }
    return hydraulics, links, gauge_links


def _exact_check(
    printed: pl.DataFrame | None,
    eff: EffectiveCadastro,
    model: SourceProductionModel,
) -> dict[tuple[int, int], float]:
    """``{(code, stage): max |exact − printed FPH|}`` over the source model's
    printed deviation points (``dec_desvfpha``), with its printed storage,
    flows, ``VU`` lateral flow, ``VA`` gauge flow and the downstream plant's
    printed forebay; empty without the table.
    """
    if printed is None:
        return {}
    keys = ["estagio", "no", "patamar"]
    forebay = {
        (code, *key): level
        for code, *key, level in printed.select(
            "codigo_usina", *keys, "altura_montante"
        ).iter_rows()
    }
    worst: dict[tuple[int, int], float] = {}
    for code, estagio, no, patamar, v, q, s, lateral, gauge, fph in printed.select(
        "codigo_usina",
        *keys,
        "volume_total_hm3",
        "vazao_turbinada_m3s",
        "vazao_vertida_m3s",
        "vazao_lateral_usina_m3s",
        "vazao_lateral_posto_m3s",
        "geracao_hidraulica_fph",
    ).iter_rows():
        key = (code, estagio - 1)
        if key not in model.physics or fph is None:
            continue
        downstream = eff.downstream_plant(code, estagio - 1)
        point_head = head(
            model.hydraulics[code],
            model.physics[key],
            v=v,
            q=q,
            s=s,
            lateral_m3s=lateral or 0.0,
            gauge_m3s=gauge or 0.0,
            downstream_level_m=forebay.get((downstream, estagio, no, patamar)),
        )
        worst[key] = max(worst.get(key, 0.0), abs(point_head.generation_mw - fph))
    return worst


def _folded_source_planes(
    planes: pl.DataFrame, source_eval: pl.DataFrame, pairs: set[tuple[int, int]]
) -> pl.DataFrame:
    """The source model's planes in the shared surface comparison's shape, the
    lateral term folded into the intercept at the stage's mean lateral flow."""
    lateral = source_eval.group_by("code", "stage").agg(
        weighted_mean("lateral_m3s").alias("_lateral")
    )
    keep = pl.DataFrame(
        sorted(pairs), schema={"code": pl.Int64, "stage": pl.Int64}, orient="row"
    )
    return (
        planes.join(keep, on=["code", "stage"])
        .join(lateral, on=["code", "stage"], how="left")
        .select(
            pl.col("code").alias("newave_code"),
            pl.col("estagio").alias("periodo"),
            (
                pl.col("gamma_0")
                + pl.col("gamma_lat") * pl.col("_lateral").fill_null(0.0)
            ).alias("gamma_0"),
            "gamma_v",
            "gamma_q",
            "gamma_s",
            "fator_correcao",
        )
    )


def _source_grid(
    eco: pl.DataFrame, hydraulics: Mapping[int, Hydraulics]
) -> pl.DataFrame:
    """The source model's fit windows in the shared surface comparison's shape."""
    offsets = pl.DataFrame(
        [(code, h.volume_floor_hm3) for code, h in hydraulics.items()],
        schema={"newave_code": pl.Int64, "volume_offset_hm3": pl.Float64},
        orient="row",
    )
    return eco.select(
        pl.col("codigo_usina").alias("newave_code"),
        pl.col("estagio").alias("periodo"),
        pl.col("volume_armazenado_minimo").alias("v_min_hm3"),
        pl.col("volume_armazenado_maximo").alias("v_max_hm3"),
        pl.col("vazao_turbinada_minima").alias("q_min_m3s"),
        pl.col("vazao_turbinada_maxima").alias("q_max_m3s"),
        pl.col("numero_pontos_volume_armazenado").cast(pl.Int64).alias("n_v"),
        pl.col("numero_pontos_vazao_turbinada").cast(pl.Int64).alias("n_q"),
    ).join(offsets, on="newave_code")
