"""Tests for :func:`model_side_rows`, the model side in the indicator schema.

Models are built from literal arrays. The base case is a pair of PAR(1) plants,
``ψ`` 0.7 and 0.3 in every season, with noise correlation 0.6, mean 100 and std
30 m³/s, both on bus 10. Expectations are the closed forms of the PAR(1) process
and, for the periodic case, a plain-loop recursion of the process covariance.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl
import pytest

from novomodelo_bridge.novomodelo.inflow_dry_spells import DrySpellSettings
from novomodelo_bridge.novomodelo.inflow_indicators import (
    IndicatorContext,
    IndicatorSource,
    indicator_table,
    label_indicator_rows,
    sample_side_rows,
)
from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INFLOW_INDICATORS_SCHEMA,
    kernel_frame,
    validate_indicator_table,
)
from novomodelo_bridge.novomodelo.inflow_model_moments import (
    FittedInflowModel,
    implied_response,
    model_side_rows,
)
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet

_CYCLE = 12
_CORRELATED = [[1.0, 0.6], [0.6, 1.0]]
_MODEL_INDICATORS = {
    "mean",
    "std",
    "skewness",
    "negative_fraction",
    "autocorrelation",
    "spatial_correlation",
    "bus_correlation",
}


def _model(
    psi: np.ndarray | Sequence[float],
    *,
    noise: np.ndarray | Sequence[Sequence[float]] = _CORRELATED,
    mean: np.ndarray | float = 100.0,
    std: np.ndarray | float = 30.0,
    hydro_ids: Sequence[int] = (1, 2),
    inflated: frozenset[int] = frozenset(),
    nonperiodic: frozenset[int] = frozenset(),
    cycle: int = _CYCLE,
) -> FittedInflowModel:
    """A model whose plant ``h`` has the coefficient ``psi[h]`` in every season
    (a vector) or ``psi[season, h, lag]`` (an array)."""
    n_hydro = len(hydro_ids)
    coefficients = np.asarray(psi, dtype=np.float64)
    if coefficients.ndim == 1:
        coefficients = coefficients[None, :, None]
    return FittedInflowModel(
        np.array(hydro_ids),
        cycle,
        np.broadcast_to(np.asarray(mean, dtype=np.float64), (cycle, n_hydro)).copy(),
        np.broadcast_to(np.asarray(std, dtype=np.float64), (cycle, n_hydro)).copy(),
        np.broadcast_to(coefficients, (cycle, n_hydro, coefficients.shape[2])).copy(),
        np.broadcast_to(
            np.asarray(noise, dtype=np.float64), (cycle, n_hydro, n_hydro)
        ).copy(),
        nonperiodic,
        inflated,
    )


def _context(**changes: object) -> IndicatorContext:
    context = IndicatorContext(
        hydro_names={1: "Alpha", 2: "Beta", 3: "Gamma"},
        bus_names={10: "North", 20: "South"},
        season_labels={season: f"S{season:02d}" for season in range(_CYCLE)},
        hydro_bus={1: 10, 2: 10, 3: 20},
        aggregate_ids=frozenset({1, 2}),
        max_lag=2,
        dry_spell_settings=DrySpellSettings(),
        dry_spell_window=None,
        dry_spell_start_season=0,
    )
    return dataclasses.replace(context, **changes)


def _rows(
    model: FittedInflowModel,
    distribution: str = "normal",
    context: IndicatorContext | None = None,
) -> pl.DataFrame:
    return model_side_rows(
        model,
        implied_response(model),
        distribution=distribution,
        context=_context() if context is None else context,
    )


def _row(
    rows: pl.DataFrame,
    indicator: str,
    entity_type: str,
    entity_id: int | None = None,
    *,
    peer: int | None = None,
    season: int = 0,
    lag: int | None = None,
) -> dict[str, Any]:
    key = {
        "indicator": indicator,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "peer_entity_id": peer,
        "season_id": season,
        "lag": lag,
    }
    found = rows.filter(
        pl.col(name).is_null() if value is None else pl.col(name) == value
        for name, value in key.items()
    )
    assert found.height == 1, key
    return found.row(0, named=True)


def _reasons(rows: pl.DataFrame, **where: Any) -> set[str | None]:
    selected = rows.filter(pl.col(name) == value for name, value in where.items())
    assert selected.height > 0, where
    return set(selected["null_reason"])


def _pair_correlation() -> float:
    return math.sqrt(1 - 0.7**2) * math.sqrt(1 - 0.3**2) * 0.6 / (1 - 0.7 * 0.3)


def test_a_normal_par1_pair_has_the_closed_form_indicators_at_every_level() -> None:
    rows = _rows(_model([0.7, 0.3]))

    cdf = NormalDist().cdf
    c = _pair_correlation()
    bus_std = 30 * math.sqrt(2 + 2 * c)
    for season in (0, 5, 11):
        for plant in (1, 2):
            std = _row(rows, "std", "hydro", plant, season=season)
            assert std["value"] == pytest.approx(30.0, abs=1e-9)
            assert _row(rows, "mean", "hydro", plant, season=season)["value"] == 100.0
            fraction = _row(rows, "negative_fraction", "hydro", plant, season=season)
            assert fraction["value"] == pytest.approx(cdf(-100 / 30), abs=1e-12)
            assert _row(rows, "skewness", "hydro", plant, season=season)["value"] == 0
        for entity_type, entity_id in (("bus", 10), ("system", None)):
            assert _row(rows, "mean", entity_type, entity_id, season=season)[
                "value"
            ] == pytest.approx(200.0, abs=1e-12)
            assert _row(rows, "std", entity_type, entity_id, season=season)[
                "value"
            ] == pytest.approx(bus_std, abs=1e-9)
    for lag, psi in ((1, 0.7), (2, 0.49)):
        acf = _row(rows, "autocorrelation", "hydro", 1, season=4, lag=lag)
        assert acf["value"] == pytest.approx(psi, abs=1e-10)
    assert _row(rows, "autocorrelation", "hydro", 2, season=4, lag=2)[
        "value"
    ] == pytest.approx(0.09, abs=1e-10)


def test_the_spatial_correlation_is_the_implied_one_not_the_declared_matrix() -> None:
    rows = _rows(_model([0.7, 0.3]))

    pair = _row(rows, "spatial_correlation", "hydro", 1, peer=2, season=6)

    assert pair["value"] == pytest.approx(_pair_correlation(), abs=1e-10)
    assert abs(pair["value"] - 0.6) > 0.05


def test_a_bus_correlation_is_the_correlation_of_the_two_bus_sums() -> None:
    model = _model(
        [0.7, 0.3, 0.5],
        noise=[[1, 0.6, 0.2], [0.6, 1, 0.3], [0.2, 0.3, 1]],
        hydro_ids=(1, 2, 3),
    )
    rows = _rows(model, context=_context(aggregate_ids=frozenset({1, 3})))

    bus = _row(rows, "bus_correlation", "bus", 10, peer=20, season=2)
    plants = _row(rows, "spatial_correlation", "hydro", 1, peer=3, season=2)

    assert bus["value"] == pytest.approx(plants["value"], abs=1e-12)
    assert rows.filter(pl.col("indicator") == "bus_correlation").height == _CYCLE
    assert _row(rows, "mean", "bus", 10)["value"] == 100.0
    assert _row(rows, "mean", "system", None)["value"] == 200.0


def test_a_lognormal_model_keeps_the_plant_moments_and_nulls_the_rest() -> None:
    rows = _rows(_model([0.7, 0.3]), "lognormal_3p")

    for indicator in ("mean", "std"):
        assert _reasons(rows, indicator=indicator, entity_type="hydro") == {None}
    assert _reasons(rows, indicator="autocorrelation", entity_type="hydro") == {None}
    for indicator in ("skewness", "negative_fraction", "spatial_correlation"):
        assert _reasons(rows, indicator=indicator) == {"no_closed_form_lognormal"}
    for entity_type in ("bus", "system"):
        for indicator in ("std", "autocorrelation"):
            assert _reasons(rows, indicator=indicator, entity_type=entity_type) == {
                "no_closed_form_lognormal"
            }
        assert _reasons(rows, indicator="mean", entity_type=entity_type) == {None}
    assert _row(rows, "mean", "bus", 10)["value"] == 200.0
    assert _row(rows, "std", "bus", 10)["value"] is None
    assert _row(rows, "std", "hydro", 1)["value"] == pytest.approx(30.0, abs=1e-9)


def test_an_inflated_plant_and_the_sums_holding_it_are_null_with_the_reason() -> None:
    rows = _rows(_model([0.7, 0.3], inflated=frozenset({2})))

    reason = "noise_variance_inflated"
    for indicator in ("mean", "std", "negative_fraction"):
        assert _reasons(
            rows, indicator=indicator, entity_type="hydro", entity_id=2
        ) == {reason}
    assert _reasons(
        rows, indicator="autocorrelation", entity_type="hydro", entity_id=2
    ) == {reason}
    assert _reasons(rows, indicator="spatial_correlation") == {reason}
    for entity_type in ("bus", "system"):
        for indicator in ("std", "autocorrelation", "negative_fraction"):
            assert _reasons(rows, indicator=indicator, entity_type=entity_type) == {
                reason
            }
        assert _reasons(rows, indicator="mean", entity_type=entity_type) == {None}
    assert _reasons(rows, indicator="skewness", entity_type="hydro", entity_id=2) == {
        None
    }
    assert _reasons(rows, indicator="std", entity_type="hydro", entity_id=1) == {None}


def test_a_nonperiodic_plant_is_null_in_every_row_that_holds_it() -> None:
    rows = _rows(_model([0.7, 0.3], nonperiodic=frozenset({1})))

    plant = rows.filter((pl.col("entity_type") == "hydro") & (pl.col("entity_id") == 1))
    pairs = rows.filter(pl.col("peer_entity_id") == 2)
    assert plant.height > 0 and pairs.height > 0
    assert set(plant["null_reason"]) == {"nonperiodic_inputs"}
    assert set(pairs["null_reason"]) == {"nonperiodic_inputs"}
    for entity_type in ("bus", "system"):
        assert _reasons(rows, entity_type=entity_type) == {"nonperiodic_inputs"}
    assert _reasons(rows, entity_type="hydro", entity_id=2) == {None}


def test_a_plant_without_a_stationary_response_is_null_as_not_stationary() -> None:
    model = _model([1.0, 0.3])

    rows = _rows(model)

    assert implied_response(model).not_stationary == frozenset({1})
    assert _reasons(rows, entity_type="hydro", entity_id=1) == {"model_not_stationary"}
    assert _reasons(rows, entity_type="bus") == {"model_not_stationary"}
    assert _reasons(rows, entity_type="system") == {"model_not_stationary"}
    assert _reasons(rows, indicator="spatial_correlation") == {"model_not_stationary"}
    assert _row(rows, "std", "hydro", 2)["value"] == pytest.approx(30.0, abs=1e-9)


@pytest.mark.parametrize(
    ("aggregate_ids", "expected"),
    [
        ({1, 2, 3}, "nonperiodic_inputs"),
        ({2, 3}, "model_not_stationary"),
        ({3}, "noise_variance_inflated"),
    ],
)
def test_a_sum_takes_the_first_reason_among_its_plants(
    aggregate_ids: set[int], expected: str
) -> None:
    model = _model(
        [0.7, 1.0, 0.3],
        noise=np.eye(3),
        hydro_ids=(1, 2, 3),
        nonperiodic=frozenset({1}),
        inflated=frozenset({1, 3}),
    )
    context = _context(
        aggregate_ids=frozenset(aggregate_ids), hydro_bus={1: 10, 2: 10, 3: 10}
    )

    rows = _rows(model, context=context)

    assert _reasons(rows, indicator="autocorrelation", entity_type="bus") == {expected}
    assert _reasons(rows, indicator="std", entity_type="system") == {expected}


def test_a_plant_reason_outranks_the_lognormal_reason_where_it_applies() -> None:
    rows = _rows(_model([0.7, 0.3], inflated=frozenset({2})), "lognormal_3p")

    assert _reasons(rows, indicator="std", entity_type="hydro", entity_id=2) == {
        "noise_variance_inflated"
    }
    assert _reasons(rows, indicator="std", entity_type="bus") == {
        "noise_variance_inflated"
    }
    assert _reasons(rows, indicator="skewness", entity_type="hydro", entity_id=2) == {
        "no_closed_form_lognormal"
    }
    assert _reasons(rows, indicator="skewness", entity_type="hydro", entity_id=1) == {
        "no_closed_form_lognormal"
    }


def test_the_aggregates_cover_the_aggregate_plants_the_model_holds() -> None:
    model = _model(
        [0.7, 0.3, 0.5],
        noise=np.eye(3),
        hydro_ids=(1, 2, 3),
    )
    context = _context(aggregate_ids=frozenset({1, 3, 99}))

    rows = _rows(model, context=context)

    assert set(rows.filter(pl.col("entity_type") == "bus")["entity_id"]) == {10, 20}
    assert _row(rows, "mean", "bus", 10)["value"] == 100.0
    assert _row(rows, "mean", "system", None)["value"] == 200.0
    assert set(rows.filter(pl.col("entity_type") == "hydro")["entity_id"]) == {1, 2, 3}


def test_a_plant_without_a_bus_joins_the_system_sum_only() -> None:
    rows = _rows(_model([0.7, 0.3]), context=_context(hydro_bus={1: 10}))

    assert _row(rows, "mean", "bus", 10)["value"] == 100.0
    assert _row(rows, "mean", "system", None)["value"] == 200.0


def test_without_aggregate_plants_only_the_plant_rows_remain() -> None:
    rows = _rows(_model([0.7, 0.3]), context=_context(aggregate_ids=frozenset()))

    assert set(rows["entity_type"]) == {"hydro"}
    assert validate_indicator_table(rows) is None


def test_a_periodic_model_matches_the_recursion_of_the_process_covariance() -> None:
    psi = np.array([[0.5, 0.3], [0.6, 0.4], [0.4, 0.7], [0.5, 0.2]])
    std = np.array([[10.0, 20.0], [15.0, 25.0], [12.0, 18.0], [30.0, 22.0]])
    noise = np.array([[1.0, 0.5], [0.5, 1.0]])
    model = _model(psi[:, :, None], noise=noise, std=std, cycle=4)
    response = implied_response(model)
    context = _context(max_lag=5, season_labels={})
    rows = model_side_rows(model, response, distribution="normal", context=context)

    n_season = 4
    ratio = response.residual_ratio
    sigma = [np.eye(2)] * n_season
    for _ in range(400):
        for season in range(n_season):
            drift = np.diag(psi[season])
            innovation = np.diag(ratio[season])
            sigma[season] = (
                drift @ sigma[season - 1] @ drift + innovation @ noise @ innovation
            )

    def lagged(season: int, lag: int) -> np.ndarray:
        covariance = sigma[(season - lag) % n_season]
        for step in range(lag - 1, -1, -1):
            covariance = np.diag(psi[(season - step) % n_season]) @ covariance
        return covariance

    for season in range(n_season):
        scale = std[season]
        total = scale @ sigma[season] @ scale
        assert _row(rows, "std", "bus", 10, season=season)["value"] == pytest.approx(
            math.sqrt(total), abs=1e-9
        )
        correlation = sigma[season][0, 1] / math.sqrt(
            sigma[season][0, 0] * sigma[season][1, 1]
        )
        assert _row(rows, "spatial_correlation", "hydro", 1, peer=2, season=season)[
            "value"
        ] == pytest.approx(correlation, abs=1e-10)
        for lag in range(1, 6):
            earlier = (season - lag) % n_season
            covariance = scale @ lagged(season, lag) @ std[earlier]
            variance_earlier = std[earlier] @ sigma[earlier] @ std[earlier]
            expected = covariance / math.sqrt(total * variance_earlier)
            got = _row(rows, "autocorrelation", "bus", 10, season=season, lag=lag)
            assert got["value"] == pytest.approx(expected, abs=1e-9)
            plant = lagged(season, lag)[0, 0] / math.sqrt(
                sigma[season][0, 0] * sigma[earlier][0, 0]
            )
            got = _row(rows, "autocorrelation", "hydro", 1, season=season, lag=lag)
            assert got["value"] == pytest.approx(plant, abs=1e-9)


def test_a_zero_std_season_keeps_the_moments_and_nulls_the_ratios() -> None:
    std = np.full((_CYCLE, 2), 30.0)
    std[3, 0] = 0.0
    mean = np.full((_CYCLE, 2), 100.0)
    mean[3, 0] = -5.0
    rows = _rows(_model([0.7, 0.3], std=std, mean=mean))

    assert _row(rows, "std", "hydro", 1, season=3)["value"] == 0.0
    assert _row(rows, "mean", "hydro", 1, season=3)["value"] == -5.0
    assert _row(rows, "negative_fraction", "hydro", 1, season=3)["value"] == 1.0
    assert _row(rows, "negative_fraction", "hydro", 1, season=2)[
        "value"
    ] == pytest.approx(NormalDist().cdf(-100 / 30), abs=1e-12)
    for kind in (
        _row(rows, "skewness", "hydro", 1, season=3),
        _row(rows, "autocorrelation", "hydro", 1, season=3, lag=1),
        _row(rows, "autocorrelation", "hydro", 1, season=4, lag=1),
        _row(rows, "spatial_correlation", "hydro", 1, peer=2, season=3),
    ):
        assert kind["null_reason"] == "zero_variance"
        assert kind["value"] is None
    assert _row(rows, "std", "bus", 10, season=3)["value"] == pytest.approx(
        30.0, abs=1e-9
    )
    assert _row(rows, "skewness", "hydro", 2, season=3)["value"] == 0.0


def test_seasons_the_study_does_not_cover_have_no_closed_form() -> None:
    model = _model([0.7, 0.3])
    for array in (model.mean, model.std, model.psi, model.noise_covariance):
        array[6:] = np.nan

    rows = _rows(model)

    assert _row(rows, "mean", "hydro", 1, season=0)["value"] == 100.0
    for season in (0, 7):
        for indicator in ("std", "skewness", "negative_fraction"):
            got = _row(rows, indicator, "hydro", 1, season=season)
            assert got["null_reason"] == "no_closed_form"
    assert _row(rows, "mean", "hydro", 1, season=7)["null_reason"] == "no_closed_form"
    assert _row(rows, "mean", "bus", 10, season=7)["null_reason"] == "no_closed_form"
    assert _row(rows, "mean", "bus", 10, season=0)["value"] == 200.0
    assert implied_response(model).not_stationary == frozenset()
    assert validate_indicator_table(rows) is None


def test_a_plant_without_statistics_in_a_season_leaves_the_others_valued() -> None:
    model = _model([0.7, 0.3])
    model.mean[5, 1] = model.std[5, 1] = np.nan

    rows = _rows(model)

    assert _row(rows, "mean", "hydro", 1, season=5)["value"] == 100.0
    assert _row(rows, "std", "hydro", 1, season=5)["value"] == pytest.approx(
        30.0, abs=1e-9
    )
    assert _row(rows, "autocorrelation", "hydro", 1, season=6, lag=1)[
        "value"
    ] == pytest.approx(0.7, abs=1e-10)
    for entity_type, entity_id in (("hydro", 2), ("bus", 10), ("system", None)):
        for indicator in ("mean", "std"):
            got = _row(rows, indicator, entity_type, entity_id, season=5)
            assert got["null_reason"] == "no_closed_form"
    for lag_row in (
        _row(rows, "autocorrelation", "bus", 10, season=6, lag=1),
        _row(rows, "autocorrelation", "hydro", 2, season=6, lag=1),
        _row(rows, "spatial_correlation", "hydro", 1, peer=2, season=5),
    ):
        assert lag_row["null_reason"] == "no_closed_form"
    assert _row(rows, "mean", "bus", 10, season=4)["value"] == 200.0


def test_the_table_has_only_model_rows_without_sample_size_or_dry_spells() -> None:
    rows = _rows(_model([0.7, 0.3]))

    assert validate_indicator_table(rows) is None
    assert rows.schema == INFLOW_INDICATORS_SCHEMA
    assert set(rows["side"]) == {"model"}
    assert set(rows["origin"]) == {"model_fit"}
    assert rows["sample_size"].null_count() == rows.height
    assert set(rows["indicator"]) == _MODEL_INDICATORS - {"bus_correlation"}
    counts = rows.group_by("indicator", "entity_type").len()
    assert dict(
        counts.select(
            pl.concat_str("indicator", "entity_type", separator="/"), "len"
        ).iter_rows()
    ) == {
        "mean/hydro": 24,
        "std/hydro": 24,
        "skewness/hydro": 24,
        "negative_fraction/hydro": 24,
        "mean/bus": 12,
        "std/bus": 12,
        "skewness/bus": 12,
        "negative_fraction/bus": 12,
        "mean/system": 12,
        "std/system": 12,
        "skewness/system": 12,
        "negative_fraction/system": 12,
        "autocorrelation/hydro": 48,
        "autocorrelation/bus": 24,
        "autocorrelation/system": 24,
        "spatial_correlation/hydro": 12,
    }


def test_a_zero_max_lag_leaves_no_autocorrelation_rows() -> None:
    rows = _rows(_model([0.7, 0.3]), context=_context(max_lag=0))

    assert "autocorrelation" not in set(rows["indicator"])
    assert validate_indicator_table(rows) is None


def test_names_labels_and_units_come_from_the_context() -> None:
    rows = _rows(_model([0.7, 0.3]))

    assert set(rows.filter(pl.col("entity_id") == 2)["entity_name"]) == {"Beta"}
    assert set(rows.filter(pl.col("entity_type") == "bus")["entity_name"]) == {"North"}
    system = rows.filter(pl.col("entity_type") == "system")
    assert set(system["entity_name"]) == {"system"}
    assert system["entity_id"].null_count() == system.height
    pair = rows.filter(pl.col("indicator") == "spatial_correlation")
    assert set(pair["peer_entity_name"]) == {"Beta"}
    assert set(rows.filter(pl.col("season_id") == 3)["season_label"]) == {"S03"}
    assert set(rows.filter(pl.col("indicator") == "std")["unit"]) == {"m3/s"}
    assert set(rows.filter(pl.col("indicator") == "mean")["unit"]) == {"m3/s"}
    assert set(rows.filter(pl.col("indicator") == "skewness")["unit"]) == {"1"}


def test_the_grid_pairs_each_model_row_with_the_sample_rows_of_its_key() -> None:
    model = _model([0.7, 0.3])
    context = _context()
    model_rows = _rows(model, context=context)
    cube = np.random.default_rng(20261209).gamma(4.0, 25.0, (4, 24, 2))
    scenarios = InflowScenarioSet.build(
        "simulation", cube, np.arange(24) % _CYCLE, (1, 2), _CYCLE
    )
    synthetic = sample_side_rows(scenarios, "synthetic", context, None)

    table = indicator_table(
        [
            IndicatorSource("synthetic", "simulation", synthetic, None),
            IndicatorSource("model", "model_fit", model_rows, None),
            IndicatorSource("historical", "inflow_history", None, "no_history"),
        ]
    )

    on_model = table.filter(pl.col("side") == "model")
    assert set(on_model["origin"]) == {"model_fit"}
    key = ["indicator", "entity_type", "entity_id", "peer_entity_id", "season_id"]
    paired = on_model.join(
        table.filter(pl.col("side") == "synthetic"),
        on=[*key, "lag", "unit"],
        how="left",
        nulls_equal=True,
        suffix="_synthetic",
    )
    assert paired.height == on_model.height
    for column in ("entity_name", "peer_entity_name", "season_label"):
        assert paired[column].equals(paired[f"{column}_synthetic"])
    dry = on_model.filter(pl.col("indicator").str.starts_with("dry_spell_"))
    assert dry.height > 0
    assert set(dry["null_reason"]) == {"no_closed_form"}
    assert (
        on_model.filter(~pl.col("indicator").str.starts_with("dry_spell_")).height
        == model_rows.height
    )


def test_a_distribution_outside_the_vocabulary_is_refused() -> None:
    model = _model([0.7, 0.3])

    with pytest.raises(ValueError, match="gamma"):
        _rows(model, "gamma")


def test_labelling_refuses_an_origin_of_another_side() -> None:
    rows = kernel_frame([{"indicator": "mean", "entity_id": 1, "season_id": 0}])

    with pytest.raises(ValueError, match=r"simulation.*model"):
        label_indicator_rows(rows, "model", "simulation", "hydro", _context())
    with pytest.raises(ValueError, match="other"):
        label_indicator_rows(rows, "other", "model_fit", "hydro", _context())


def test_labelling_names_the_levels_and_nulls_the_system_id() -> None:
    kernel = kernel_frame(
        [
            {"indicator": "mean", "entity_id": 7, "season_id": 3},
            {"indicator": "skewness", "entity_id": 0, "season_id": 12},
        ]
    )

    hydro = label_indicator_rows(kernel, "model", "model_fit", "hydro", _context())
    system = label_indicator_rows(kernel, "model", "model_fit", "system", _context())

    assert hydro["entity_name"].to_list() == ["7", "0"]
    assert hydro["season_label"].to_list() == ["S03", "12"]
    assert hydro["unit"].to_list() == ["m3/s", "1"]
    assert set(hydro["origin"]) == {"model_fit"}
    assert system["entity_id"].to_list() == [None, None]
    assert system["entity_name"].to_list() == ["system", "system"]
    assert hydro.schema == INFLOW_INDICATORS_SCHEMA
