"""Operating points of a version comparison: where each case runs its hydro
plants and what each case's fitted planes make of the other's points.

The baseline plays the source role of the shared operating-point analysis and the
candidate the Novomodelo role, so every ``newave_*`` or ``source_*`` field holds
the baseline and every ``novomodelo_*`` field the candidate. The plant's exact
production function is not available between two Novomodelo outputs, so the
columns that need it (``rho_exact_*``, ``fit_error_*``) stay null and the fit
inputs and slice curves stay empty. A plant only one side has gets split rows of
its own side alone. Reader Diagnostics reach the enclosing sink tagged with the
side.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace

import numpy as np
import polars as pl

from novomodelo_bridge.comparators.code_alignment import (
    COMPARED,
    REFERENCE,
    Alignment,
    CodedEntity,
    Side,
)
from novomodelo_bridge.comparators.fpha import (
    FPHA_SPLIT_SCHEMA,
    dense_grid,
    novomodelo_plane_arrays,
    one_sided_productivity_split,
    productivity_split,
)
from novomodelo_bridge.comparators.operating_points import (
    OperatingPointComparison,
    flag_ties,
    masked_hydro,
    novomodelo_points,
    points_of,
    tie_share,
)
from novomodelo_bridge.comparators.version.alignment import AlignedPair
from novomodelo_bridge.comparators.version.sides import SideInputs, side_tagged
from novomodelo_bridge.novomodelo.readers import read_novomodelo_fpha_planes

_NULL_COLUMNS = (
    "rho_exact_at_source",
    "rho_exact_at_novomodelo",
    "fit_error_source",
    "fit_error_novomodelo",
)


def _envelope(planes: pl.DataFrame, points: pl.DataFrame) -> np.ndarray:
    # No volume offset: both sides' gamma_v multiply absolute storage.
    return dense_grid(
        *novomodelo_plane_arrays(planes),
        points.get_column("v_hm3").to_numpy(),
        points.get_column("q_m3s").to_numpy(),
        points.get_column("s_m3s").to_numpy(),
    )


def split_at_points(
    source_points: pl.DataFrame,
    candidate_points: pl.DataFrame,
    baseline_planes: Mapping[tuple[int, int], pl.DataFrame],
    candidate_planes: Mapping[tuple[int, int], pl.DataFrame],
    names: Mapping[int, str],
) -> pl.DataFrame:
    """The productivity gap between the cases, one row per paired plant and stage,
    in ``FPHA_SPLIT_SCHEMA``.

    *source_points* are the baseline's points, ``code`` its hydro id and
    ``novomodelo_id`` the paired candidate id; *candidate_points* carry the
    candidate's id in ``novomodelo_id``; both hold the ``tie`` column of
    ``flag_ties``. The plane mappings are keyed by ``(hydro id, stage)`` with that
    side's own id; each value holds ``gamma_0``, ``gamma_v``, ``gamma_q``,
    ``gamma_s`` and ``kappa``. *names* maps the candidate id to the plant's name.

    ``d_total`` is the candidate's productivity over the baseline's minus one, so
    it is positive when the candidate turbines more generation per m3/s.
    ``d_model`` sets the candidate's planes against the baseline's realized
    generation at the baseline's points; ``d_operating_point`` sets where the
    candidate operates against where the baseline operates, under the candidate's
    planes. A plant-stage without planes on either side has no row.
    """
    parts = []
    for (code, candidate_id, stage), group in source_points.partition_by(
        ["code", "novomodelo_id", "stage"], as_dict=True
    ).items():
        baseline = baseline_planes.get((code, stage))
        candidate = candidate_planes.get((candidate_id, stage))
        if baseline is None or candidate is None:
            continue
        parts.append(
            group.with_columns(
                pl.Series("source_planes_mw", _envelope(baseline, group), pl.Float64),
                pl.Series(
                    "novomodelo_planes_mw", _envelope(candidate, group), pl.Float64
                ),
            )
        )
    if not parts:
        return pl.DataFrame(schema=FPHA_SPLIT_SCHEMA)
    no_exact = pl.lit(None, dtype=pl.Float64).alias("exact_mw")
    split = productivity_split(
        pl.concat(parts).with_columns(no_exact),
        candidate_points.with_columns(no_exact),
    )
    return _named_without_exact(split, names).select(list(FPHA_SPLIT_SCHEMA))


def _named_without_exact(split: pl.DataFrame, names: Mapping[int, str]) -> pl.DataFrame:
    return split.with_columns(
        pl.col("novomodelo_id")
        .replace_strict(dict(names), default=None, return_dtype=pl.Utf8)
        .alias("plant_name"),
        # Overwrites the 0.0 that the shared splits give rho_exact_* for an all-null
        # exact_mw: a zero would read as an exact function producing nothing.
        *(pl.lit(None, dtype=pl.Float64).alias(name) for name in _NULL_COLUMNS),
    )


def _lone_split(
    points: pl.DataFrame,
    planes: Mapping[tuple[int, int], pl.DataFrame],
    plants: Sequence[CodedEntity],
    side: Side,
) -> pl.DataFrame | None:
    """The split rows, with their ``side``, of the *plants* only that side has,
    at the stages it fitted planes for; ``None`` without any."""
    names = {plant.code: plant.name for plant in plants}
    # An output without per-block hydro operation gives a frame with no columns.
    if points.is_empty():
        return None
    parts = [
        group.with_columns(
            pl.col("worthless").alias("tie"),
            pl.lit(None, dtype=pl.Float64).alias("exact_mw"),
            pl.Series("source_planes_mw", _envelope(planes[key], group), pl.Float64),
        )
        for key, group in points_of(points, names)
        .partition_by(["novomodelo_id", "stage"], as_dict=True)
        .items()
        if key in planes
    ]
    if not parts:
        return None
    return _named_without_exact(
        one_sided_productivity_split(pl.concat(parts), side), names
    )


def _read_points(
    side: SideInputs, to_code: Mapping[int, int]
) -> tuple[pl.DataFrame, dict[tuple[int, int], pl.DataFrame]]:
    with side_tagged(side.side):
        points = novomodelo_points(side.output_dir, to_code)
        planes = read_novomodelo_fpha_planes(side.output_dir)
    if planes is None:
        return points, {}
    return points, {
        (int(key[0]), int(key[1])): frame
        for key, frame in planes.partition_by(
            ["hydro_id", "stage_id"], as_dict=True
        ).items()
    }


def _in_stages(points: pl.DataFrame, stages: Collection[int]) -> pl.DataFrame:
    # An output without per-block hydro operation gives a frame with no columns.
    if points.is_empty():
        return points
    return points.filter(pl.col("stage").is_in(list(stages)))


def operating_point_comparison(
    baseline: SideInputs,
    candidate: SideInputs,
    hydro_pairs: Sequence[AlignedPair],
    stages: Collection[int],
    *,
    plants: Alignment,
) -> OperatingPointComparison:
    """The ``split``, ``tie_share`` and ``masked_hydro`` frames of the two cases'
    per-block hydro operation over the *stages* both hold.

    Every other frame of the result keeps its typed empty default. ``tie_share``,
    ``masked_hydro`` and the paired split rows cover the paired plants, and are
    empty when either case has no points for them. ``split`` also holds rows,
    with their ``side``, of the *plants* only one side has, and leaves out the
    plant-stages that lack fitted planes. Reader failures propagate unchanged.
    """
    lone_baseline = {plant.code for plant in plants.only_in_reference}
    lone_candidate = {plant.code for plant in plants.only_in_compared}
    source, baseline_planes = _read_points(
        baseline,
        {
            code: code
            for code in (*(pair.baseline_id for pair in hydro_pairs), *lone_baseline)
        },
    )
    candidate_points, candidate_planes = _read_points(
        candidate,
        {
            **{pair.candidate_id: pair.baseline_id for pair in hydro_pairs},
            **{code: code for code in lone_candidate},
        },
    )
    source = _in_stages(source, stages)
    candidate_points = _in_stages(candidate_points, stages)
    comparison = _paired_comparison(
        points_of(source, [pair.baseline_id for pair in hydro_pairs]),
        points_of(candidate_points, [pair.baseline_id for pair in hydro_pairs]),
        baseline_planes,
        candidate_planes,
        hydro_pairs,
    )
    lone = [
        split
        for split in (
            _lone_split(source, baseline_planes, plants.only_in_reference, REFERENCE),
            _lone_split(
                candidate_points, candidate_planes, plants.only_in_compared, COMPARED
            ),
        )
        if split is not None
    ]
    if not lone:
        return comparison
    return replace(
        comparison, split=pl.concat([comparison.split, *lone], how="diagonal")
    )


def _paired_comparison(
    source: pl.DataFrame,
    candidate_points: pl.DataFrame,
    baseline_planes: Mapping[tuple[int, int], pl.DataFrame],
    candidate_planes: Mapping[tuple[int, int], pl.DataFrame],
    hydro_pairs: Sequence[AlignedPair],
) -> OperatingPointComparison:
    if source.is_empty() or candidate_points.is_empty():
        return OperatingPointComparison()
    source = source.with_columns(
        pl.col("novomodelo_id").replace_strict(
            {pair.baseline_id: pair.candidate_id for pair in hydro_pairs},
            return_dtype=pl.Int64,
        )
    )
    source, candidate_points = flag_ties(source, candidate_points)
    names = {pair.candidate_id: pair.name for pair in hydro_pairs}
    return OperatingPointComparison(
        split=split_at_points(
            source, candidate_points, baseline_planes, candidate_planes, names
        ),
        tie_share=tie_share(source, candidate_points),
        masked_hydro=masked_hydro(source, candidate_points, names),
    )
