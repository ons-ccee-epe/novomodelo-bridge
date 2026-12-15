"""Tests for :func:`sample_side_rows`, one sample side in the indicator schema.

The synthetic set is 4 trajectories of 24 occurrences over 12 seasons for the
plants 1, 2 and 3, with plants 1 and 2 on bus 10 and plant 3 on bus 20. The
historical set is one trajectory of 60 occurrences of the same plants.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from novomodelo_bridge.novomodelo import inflow_indicators, inflow_indicators_schema
from novomodelo_bridge.novomodelo.inflow_dry_spells import (
    DrySpellSettings,
    dry_spell_rows,
    sliding_windows,
)
from novomodelo_bridge.novomodelo.inflow_indicators import (
    SYSTEM_GROUP_ID,
    IndicatorContext,
    aggregate_entities,
    sample_side_rows,
    season_moment_rows,
    system_groups,
)
from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INFLOW_INDICATORS_SCHEMA,
    ORIGINS_BY_SIDE,
    kernel_unit,
    validate_indicator_table,
)
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet

CYCLE = 12
HYDRO_BUS = {1: 10, 2: 10, 3: 20}
MOMENTS = ("mean", "std", "skewness", "negative_fraction")
DRY_SPELLS = (
    "dry_spell_frequency",
    "dry_spell_duration_mean",
    "dry_spell_deficit_mean",
    "dry_spell_intensity_mean",
    "dry_spell_censored_fraction",
)


def _set(
    origin: str,
    n_trajectories: int,
    n_occurrences: int,
    *,
    entity_ids: tuple[int, ...] = (1, 2, 3),
    compare_start: int = 0,
    seed: int = 0,
) -> InflowScenarioSet:
    cube = np.random.default_rng(seed).gamma(
        4.0, 25.0, (n_trajectories, n_occurrences, len(entity_ids))
    )
    return InflowScenarioSet.build(
        origin,
        cube,
        np.arange(n_occurrences) % CYCLE,
        entity_ids,
        CYCLE,
        compare_start=compare_start,
    )


def _synthetic() -> InflowScenarioSet:
    return _set("simulation", 4, 24, seed=1)


def _history(entity_ids: tuple[int, ...] = (1, 2, 3)) -> InflowScenarioSet:
    return _set("inflow_history", 1, 60, entity_ids=entity_ids, seed=2)


def _context(
    *,
    aggregate_ids: frozenset[int] = frozenset({1, 2, 3}),
    window: int | None = None,
    hydro_bus: dict[int, int] | None = None,
    entity_windows: dict[str, dict[int, int | None]] | None = None,
) -> IndicatorContext:
    return IndicatorContext(
        hydro_names={1: "Alpha", 2: "Beta", 3: "Gamma"},
        bus_names={10: "North", 20: "South"},
        season_labels={season: f"S{season:02d}" for season in range(CYCLE)},
        hydro_bus=HYDRO_BUS if hydro_bus is None else hydro_bus,
        aggregate_ids=aggregate_ids,
        max_lag=2,
        dry_spell_settings=DrySpellSettings(),
        dry_spell_window=window,
        dry_spell_start_season=0,
        dry_spell_entity_windows={} if entity_windows is None else entity_windows,
    )


def _counts(frame: pl.DataFrame) -> dict[tuple[str, str], int]:
    return {
        (indicator, entity_type): n
        for indicator, entity_type, n in frame.group_by("indicator", "entity_type")
        .len()
        .iter_rows()
    }


def _dry_reasons(frame: pl.DataFrame, entity_type: str, entity_id: int | None):
    rows = frame.filter(
        pl.col("indicator").is_in(DRY_SPELLS)
        & (pl.col("entity_type") == entity_type)
        & (
            pl.col("entity_id").is_null()
            if entity_id is None
            else pl.col("entity_id") == entity_id
        )
    )
    assert rows.height == len(DRY_SPELLS)
    return rows


def test_synthetic_side_has_the_rows_of_every_level_and_validates() -> None:
    result = sample_side_rows(_synthetic(), "synthetic", _context(), _history())

    assert validate_indicator_table(result) is None
    assert result.schema == INFLOW_INDICATORS_SCHEMA
    expected = {
        **{
            (m, t): n
            for m in MOMENTS
            for t, n in (("hydro", 36), ("bus", 24), ("system", 12))
        },
        **{
            ("autocorrelation", t): n
            for t, n in (("hydro", 72), ("bus", 48), ("system", 24))
        },
        ("spatial_correlation", "hydro"): 36,
        ("bus_correlation", "bus"): 12,
        **{
            (d, t): n
            for d in DRY_SPELLS
            for t, n in (("hydro", 3), ("bus", 2), ("system", 1))
        },
    }
    assert _counts(result) == expected
    assert set(result["side"]) == {"synthetic"}


def test_names_labels_and_units_are_filled_with_a_fallback_to_the_id() -> None:
    context = _context()
    named = sample_side_rows(_synthetic(), "synthetic", context, _history())

    mean = named.filter(pl.col("indicator") == "mean")
    assert mean.filter(pl.col("entity_id") == 2)["entity_name"].unique().to_list() == [
        "Beta"
    ]
    assert mean.filter(pl.col("entity_id") == 20)["entity_name"].unique().to_list() == [
        "South"
    ]
    assert mean.filter(pl.col("season_id") == 3)["season_label"].unique().to_list() == [
        "S03"
    ]
    pair = named.filter(
        (pl.col("indicator") == "spatial_correlation")
        & (pl.col("entity_id") == 1)
        & (pl.col("peer_entity_id") == 3)
    )
    assert pair["peer_entity_name"].unique().to_list() == ["Gamma"]
    assert all(
        unit == kernel_unit(indicator)
        for indicator, unit in named.select("indicator", "unit").iter_rows()
    )

    bare = IndicatorContext(
        hydro_names={},
        bus_names={},
        season_labels={},
        hydro_bus=HYDRO_BUS,
        aggregate_ids=frozenset({1, 2, 3}),
        max_lag=2,
        dry_spell_settings=DrySpellSettings(),
        dry_spell_window=None,
        dry_spell_start_season=0,
    )
    fallback = sample_side_rows(_synthetic(), "synthetic", bare, _history())
    mean = fallback.filter(pl.col("indicator") == "mean")
    assert mean.filter(pl.col("entity_id") == 2)["entity_name"].unique().to_list() == [
        "2"
    ]
    assert mean.filter(pl.col("season_id") == 3)["season_label"].unique().to_list() == [
        "3"
    ]
    assert fallback["entity_name"].null_count() == 0


def test_bus_and_system_rows_are_the_kernels_over_the_aggregated_set() -> None:
    synthetic = _synthetic()
    result = sample_side_rows(synthetic, "synthetic", _context(), _history())

    by_hand = season_moment_rows(
        aggregate_entities(synthetic.select_entities([1, 2, 3]), HYDRO_BUS)
    )
    for entity_id in (10, 20):
        got = result.filter(
            (pl.col("indicator") == "mean")
            & (pl.col("entity_type") == "bus")
            & (pl.col("entity_id") == entity_id)
        ).sort("season_id")["value"]
        want = by_hand.filter(
            (pl.col("indicator") == "mean") & (pl.col("entity_id") == entity_id)
        ).sort("season_id")["value"]
        assert got.to_numpy() == pytest.approx(want.to_numpy(), abs=1e-12)

    system = result.filter(pl.col("entity_type") == "system")
    assert system["entity_id"].null_count() == system.height
    assert set(system["entity_name"]) == {"system"}
    assert system["peer_entity_id"].null_count() == system.height
    assert system["peer_entity_name"].null_count() == system.height


def test_only_the_aggregate_ids_enter_the_bus_and_system_series() -> None:
    synthetic = _synthetic()
    result = sample_side_rows(
        synthetic, "synthetic", _context(aggregate_ids=frozenset({1, 2})), _history()
    )

    assert set(
        result.filter(pl.col("entity_type") == "bus")["entity_id"].drop_nulls()
    ) == {10}
    assert set(
        result.filter(pl.col("entity_type") == "hydro")["entity_id"].drop_nulls()
    ) == {1, 2, 3}
    by_hand = season_moment_rows(
        aggregate_entities(synthetic.select_entities([1, 2]), system_groups([1, 2]))
    ).filter(pl.col("indicator") == "mean")
    got = result.filter(
        (pl.col("indicator") == "mean") & (pl.col("entity_type") == "system")
    ).sort("season_id")["value"]
    assert got.to_numpy() == pytest.approx(
        by_hand.sort("season_id")["value"].to_numpy(), abs=1e-12
    )
    assert ("bus_correlation", "bus") not in _counts(result)


def test_a_plant_outside_the_bus_map_joins_the_system_series_only() -> None:
    result = sample_side_rows(
        _synthetic(), "synthetic", _context(hydro_bus={1: 10, 2: 10}), _history()
    )

    assert set(
        result.filter(pl.col("entity_type") == "bus")["entity_id"].drop_nulls()
    ) == {10}
    assert (
        result.filter(
            (pl.col("indicator") == "mean") & (pl.col("entity_type") == "system")
        ).height
        == CYCLE
    )


def test_a_missing_history_nulls_every_dry_spell_row_with_no_history() -> None:
    result = sample_side_rows(_synthetic(), "synthetic", _context(), None)

    dry = result.filter(pl.col("indicator").is_in(DRY_SPELLS))
    assert dry.height == 6 * len(DRY_SPELLS)
    assert set(dry["null_reason"]) == {"no_history"}
    assert set(dry["sample_size"]) == {0}
    assert dry["value"].null_count() == dry.height
    others = result.filter(~pl.col("indicator").is_in(DRY_SPELLS))
    assert "no_history" not in set(others["null_reason"])
    assert others["value"].null_count() < others.height


def test_an_entity_absent_from_history_gets_no_history_rows_beside_the_others() -> None:
    history = _history((1, 2))
    result = sample_side_rows(_synthetic(), "synthetic", _context(), history)

    for entity_type, entity_id, lost in (
        ("hydro", 1, False),
        ("hydro", 2, False),
        ("hydro", 3, True),
        ("bus", 10, False),
        ("bus", 20, True),
        ("system", None, True),
    ):
        rows = _dry_reasons(result, entity_type, entity_id)
        if lost:
            assert set(rows["null_reason"]) == {"no_history"}
            assert set(rows["sample_size"]) == {0}
        else:
            assert "no_history" not in set(rows["null_reason"])
            assert rows["sample_size"].max() > 0


def test_a_bus_keeps_its_threshold_only_when_history_holds_all_its_plants() -> None:
    history = _history((1, 3))
    result = sample_side_rows(_synthetic(), "synthetic", _context(), history)

    assert set(_dry_reasons(result, "bus", 10)["null_reason"]) == {"no_history"}
    assert set(_dry_reasons(result, "bus", 20)["null_reason"]) != {"no_history"}
    assert set(_dry_reasons(result, "hydro", 2)["null_reason"]) == {"no_history"}

    narrowed = sample_side_rows(
        _synthetic(),
        "synthetic",
        _context(aggregate_ids=frozenset({1, 3})),
        history,
    )
    assert "no_history" not in set(
        _dry_reasons(narrowed, "system", None)["null_reason"]
    )


def test_a_system_threshold_is_the_history_summed_over_the_same_plants() -> None:
    synthetic, history = _synthetic(), _history()
    result = sample_side_rows(synthetic, "synthetic", _context(), history)

    summed = aggregate_entities(history, system_groups([1, 2, 3]))
    reference = (
        season_moment_rows(summed)
        .filter(pl.col("indicator") == "mean")
        .sort("season_id")["value"]
        .to_numpy()[:, None]
    )
    by_hand = dry_spell_rows(
        aggregate_entities(synthetic, system_groups([1, 2, 3])),
        reference,
        DrySpellSettings(),
    )
    got = _dry_reasons(result, "system", None).sort("indicator")
    want = by_hand.sort("indicator")
    assert got["value"].to_list() == want["value"].to_list()
    assert got["sample_size"].to_list() == want["sample_size"].to_list()


def _complete_spells(series: np.ndarray, threshold: np.ndarray) -> int:
    below = series < threshold
    complete = 0
    start = None
    for index, flag in enumerate([*below, False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            complete += start > 0 and index < len(series)
            start = None
    return complete


def test_historical_windows_count_the_complete_spells_of_each_window() -> None:
    history = _history()
    result = sample_side_rows(history, "historical", _context(window=24), history)

    total = history.values[0].sum(axis=1)
    mean = np.array([total[history.season_ids == s].mean() for s in range(CYCLE)])
    expected = sum(
        _complete_spells(
            total[start : start + 24], mean[history.season_ids[start : start + 24]]
        )
        for start in (0, 12, 24, 36)
    )
    assert expected > 0
    frequency = _dry_reasons(result, "system", None).filter(
        pl.col("indicator") == "dry_spell_frequency"
    )
    assert frequency["sample_size"].to_list() == [expected]
    assert set(result["origin"]) == {"inflow_history"}
    assert set(result["side"]) == {"historical"}


def test_the_whole_record_is_one_window_when_none_is_set() -> None:
    history = _history()
    result = sample_side_rows(history, "historical", _context(window=None), history)

    total = history.values[0].sum(axis=1)
    mean = np.array([total[history.season_ids == s].mean() for s in range(CYCLE)])
    frequency = _dry_reasons(result, "system", None).filter(
        pl.col("indicator") == "dry_spell_frequency"
    )
    assert frequency["sample_size"].to_list() == [
        _complete_spells(total, mean[history.season_ids])
    ]


def test_windows_that_do_not_fit_null_the_dry_spell_rows_as_insufficient() -> None:
    history = _history()
    result = sample_side_rows(history, "historical", _context(window=61), history)

    dry = result.filter(pl.col("indicator").is_in(DRY_SPELLS))
    assert dry.height == 6 * len(DRY_SPELLS)
    assert set(dry["null_reason"]) == {"insufficient_sample"}
    assert set(dry["sample_size"]) == {0}
    assert result.filter(pl.col("indicator") == "mean")["value"].null_count() == 0


def _reference_means(scenarios: InflowScenarioSet, entity_id: int) -> np.ndarray:
    return (
        season_moment_rows(scenarios)
        .filter((pl.col("indicator") == "mean") & (pl.col("entity_id") == entity_id))
        .sort("season_id")["value"]
        .to_numpy()[:, None]
    )


def test_historical_windows_follow_each_entity_window() -> None:
    history = _set("inflow_history", 1, 240, seed=2)
    context = _context(window=36, entity_windows={"hydro": {1: 24, 2: 12}})

    result = sample_side_rows(history, "historical", context, history)

    fractions = []
    for entity_id, window in ((1, 24), (2, 12), (3, 36)):
        windows = sliding_windows(
            history.select_entities([entity_id]), window, CYCLE, 0
        )
        assert windows is not None
        alone = dry_spell_rows(
            windows,
            _reference_means(history, entity_id),
            DrySpellSettings(),
        ).sort("indicator")
        got = _dry_reasons(result, "hydro", entity_id).sort("indicator")
        for column in ("value", "sample_size", "null_reason"):
            assert got[column].to_list() == alone[column].to_list()
        fractions.append(
            got.filter(pl.col("indicator") == "dry_spell_censored_fraction")[
                "value"
            ].item()
        )
    assert len(set(fractions)) == 3


def test_an_entity_without_a_window_takes_the_whole_record() -> None:
    history = _history()
    context = _context(window=24, entity_windows={"system": {SYSTEM_GROUP_ID: None}})

    result = sample_side_rows(history, "historical", context, history)

    summed = aggregate_entities(history, system_groups([1, 2, 3]))
    whole = dry_spell_rows(
        summed, _reference_means(summed, SYSTEM_GROUP_ID), DrySpellSettings()
    ).sort("indicator")
    got = _dry_reasons(result, "system", None).sort("indicator")
    for column in ("value", "sample_size", "null_reason"):
        assert got[column].to_list() == whole[column].to_list()

    windowed = sample_side_rows(history, "historical", _context(window=24), history)
    assert (
        _dry_reasons(windowed, "system", None)["sample_size"].to_list()
        != got["sample_size"].to_list()
    )
    assert result.filter(pl.col("entity_type") != "system").equals(
        windowed.filter(pl.col("entity_type") != "system")
    )


def test_an_entity_whose_window_does_not_fit_is_insufficient_beside_the_others() -> (
    None
):
    history = _history()
    context = _context(window=24, entity_windows={"hydro": {2: 61}})

    result = sample_side_rows(history, "historical", context, history)

    lost = _dry_reasons(result, "hydro", 2)
    assert set(lost["null_reason"]) == {"insufficient_sample"}
    assert set(lost["sample_size"]) == {0}
    plain = sample_side_rows(history, "historical", _context(window=24), history)
    assert _dry_reasons(result, "hydro", 1).equals(_dry_reasons(plain, "hydro", 1))
    assert _dry_reasons(result, "hydro", 1)["sample_size"].max() > 0


def test_windows_apply_to_the_historical_side_only() -> None:
    synthetic, history = _synthetic(), _history()

    windowed = sample_side_rows(synthetic, "synthetic", _context(window=61), history)
    plain = sample_side_rows(synthetic, "synthetic", _context(), history)

    assert windowed.equals(plain)


def test_origin_must_belong_to_the_side_and_names_both_in_the_error() -> None:
    wrong = _set("inflow_history", 4, 24, seed=1)

    with pytest.raises(ValueError, match=r"inflow_history.*synthetic"):
        sample_side_rows(wrong, "synthetic", _context(), _history())
    with pytest.raises(ValueError, match=r"simulation.*historical"):
        sample_side_rows(_synthetic(), "historical", _context(), _history())


def test_the_origin_of_a_row_is_the_origin_of_the_set_not_a_function_of_the_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    widened = {**ORIGINS_BY_SIDE, "synthetic": ("simulation", "training_forward")}
    monkeypatch.setattr(inflow_indicators, "ORIGINS_BY_SIDE", widened)
    monkeypatch.setattr(inflow_indicators_schema, "ORIGINS_BY_SIDE", widened)
    forward = _set("training_forward", 4, 24, seed=1)

    result = sample_side_rows(forward, "synthetic", _context(), _history())

    assert set(result["origin"]) == {"training_forward"}
    assert set(result["side"]) == {"synthetic"}


def test_a_side_other_than_the_two_sample_sides_is_refused() -> None:
    with pytest.raises(ValueError, match="model"):
        sample_side_rows(_synthetic(), "model", _context(), _history())


def test_context_occurrences_stay_out_of_the_compared_sample_sizes() -> None:
    synthetic = _set("simulation", 4, 36, compare_start=12, seed=3)

    result = sample_side_rows(synthetic, "synthetic", _context(), _history())

    assert set(result["origin"]) == {"simulation"}
    mean = result.filter(pl.col("indicator") == "mean")
    assert set(mean["sample_size"]) == {4 * 2}
    assert all(
        unit == kernel_unit(indicator)
        for indicator, unit in result.select("indicator", "unit").iter_rows()
    )
    assert validate_indicator_table(result) is None


def test_the_side_rows_take_the_group_starts() -> None:
    synthetic = _set("simulation", 4, 36, compare_start=12, seed=3)
    starts = {
        "bus": {bus: 24 for bus in set(HYDRO_BUS.values())},
        "system": {SYSTEM_GROUP_ID: 24},
    }

    result = sample_side_rows(synthetic, "synthetic", _context(), _history(), starts)

    mean = result.filter((pl.col("indicator") == "mean") & (pl.col("season_id") == 0))
    sizes = {
        entity_type: set(
            mean.filter(pl.col("entity_type") == entity_type)["sample_size"]
        )
        for entity_type in ("hydro", "bus", "system")
    }
    assert sizes == {"hydro": {4 * 2}, "bus": {4 * 1}, "system": {4 * 1}}


def test_a_single_plant_has_no_correlation_rows_and_still_validates() -> None:
    synthetic = _set("simulation", 4, 24, entity_ids=(1,), seed=1)
    history = _set("inflow_history", 1, 60, entity_ids=(1,), seed=2)

    result = sample_side_rows(
        synthetic,
        "synthetic",
        _context(aggregate_ids=frozenset({1}), hydro_bus={1: 10}),
        history,
    )

    assert validate_indicator_table(result) is None
    counted = _counts(result)
    assert ("spatial_correlation", "hydro") not in counted
    assert ("bus_correlation", "bus") not in counted
    assert counted[("mean", "system")] == CYCLE
