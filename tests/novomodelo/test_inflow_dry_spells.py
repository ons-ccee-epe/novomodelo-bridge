"""Tests for :func:`dry_spell_rows` and :func:`sliding_windows`.

A spell is a run strictly below the season threshold. One that holds the first
compared occurrence, the last occurrence or a ``NaN`` neighbour is censored:
counted, never averaged. The series below are hand-made, with a flat
threshold of 10.0 unless a test says otherwise.
"""

from __future__ import annotations

import warnings

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from novomodelo_bridge.novomodelo.inflow_dry_spells import (
    DrySpellSettings,
    dry_spell_rows,
    sliding_windows,
)
from novomodelo_bridge.novomodelo.inflow_indicators_schema import KERNEL_SCHEMA
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet

INDICATORS = (
    "dry_spell_frequency",
    "dry_spell_duration_mean",
    "dry_spell_deficit_mean",
    "dry_spell_intensity_mean",
    "dry_spell_censored_fraction",
)
NAN = float("nan")
FLAT_YEAR = [12.0, 8.0, 7.0, 11.0, 13.0, 9.0, 6.0, 5.0, 12.0, 14.0, 15.0, 11.0]
SETTINGS = DrySpellSettings()


def _set(
    values: npt.ArrayLike,
    *,
    weights: npt.ArrayLike | None = None,
    compare_start: int = 0,
    cycle_length: int = 12,
) -> InflowScenarioSet:
    """*values* is ``(trajectory, occurrence)`` for one entity or with an entity axis."""
    cube = np.asarray(values, dtype=np.float64)
    if cube.ndim == 2:
        cube = cube[:, :, None]
    return InflowScenarioSet.build(
        "simulation",
        cube,
        np.arange(cube.shape[1]) % cycle_length,
        np.arange(cube.shape[2]) + 1,
        cycle_length,
        weights,
        compare_start,
    )


def _flat(level: float = 10.0, n_entities: int = 1) -> np.ndarray:
    return np.full((12, n_entities), level)


def _rows(
    inflow: InflowScenarioSet,
    means: np.ndarray | None = None,
    settings: DrySpellSettings = SETTINGS,
) -> pl.DataFrame:
    n_entities = len(inflow.entity_ids)
    return dry_spell_rows(
        inflow, _flat(n_entities=n_entities) if means is None else means, settings
    )


def _row(frame: pl.DataFrame, indicator: str, entity_id: int = 1) -> dict[str, object]:
    rows = frame.filter(
        (pl.col("indicator") == indicator) & (pl.col("entity_id") == entity_id)
    )
    assert rows.height == 1
    return rows.row(0, named=True)


def _values(frame: pl.DataFrame, entity_id: int = 1) -> dict[str, object]:
    return {
        indicator: _row(frame, indicator, entity_id)["value"]
        for indicator in INDICATORS
    }


def test_hand_series_gives_each_spell_its_duration_deficit_and_intensity() -> None:
    frame = _rows(_set([FLAT_YEAR]))

    assert _values(frame) == pytest.approx(
        {
            "dry_spell_frequency": 2.0,
            "dry_spell_duration_mean": 2.5,
            "dry_spell_deficit_mean": 7.5,
            "dry_spell_intensity_mean": (2.5 + 10 / 3) / 2,
            "dry_spell_censored_fraction": 0.0,
        },
        abs=1e-12,
    )
    assert _row(frame, "dry_spell_duration_mean")["sample_size"] == 2
    assert _row(frame, "dry_spell_censored_fraction")["sample_size"] == 2


def test_intensity_mean_averages_per_spell_ratios_not_the_two_means() -> None:
    frame = _rows(_set([FLAT_YEAR]))

    ratio_of_means = 7.5 / 2.5
    assert _values(frame)["dry_spell_intensity_mean"] != pytest.approx(ratio_of_means)


def test_spells_at_the_edges_are_counted_but_not_averaged() -> None:
    inflow = _set([[8, 9, 12, 7, 12, 12, 12, 12, 12, 12, 12, 6]])

    frame = _rows(inflow)

    assert _values(frame) == pytest.approx(
        {
            "dry_spell_frequency": 1.0,
            "dry_spell_duration_mean": 1.0,
            "dry_spell_deficit_mean": 3.0,
            "dry_spell_intensity_mean": 3.0,
            "dry_spell_censored_fraction": 2 / 3,
        },
        abs=1e-12,
    )
    assert _row(frame, "dry_spell_frequency")["sample_size"] == 1
    assert _row(frame, "dry_spell_censored_fraction")["sample_size"] == 3


def test_trajectory_weights_weigh_the_spells_of_each() -> None:
    short = [12, 8, *[12] * 10]
    long = [12, 7, 7, 7, *[12] * 8]

    frame = _rows(_set([short, long], weights=[0.25, 0.75]))

    assert _row(frame, "dry_spell_duration_mean")["value"] == pytest.approx(2.5)
    assert _row(frame, "dry_spell_frequency")["value"] == pytest.approx(1.0)


def test_weight_renormalises_over_trajectories_with_a_compared_cell() -> None:
    short = [12, 8, *[12] * 10]
    long = [12, 7, 7, 7, *[12] * 8]
    absent = [NAN] * 12

    frame = _rows(_set([short, long, absent], weights=[0.125, 0.375, 0.5]))

    assert _row(frame, "dry_spell_duration_mean")["value"] == pytest.approx(2.5)


def test_series_without_a_dry_spell_has_zero_frequency_and_null_means() -> None:
    frame = _rows(_set([[12.0] * 12]))

    frequency = _row(frame, "dry_spell_frequency")
    assert (frequency["value"], frequency["sample_size"], frequency["null_reason"]) == (
        0.0,
        0,
        None,
    )
    for indicator in INDICATORS[1:]:
        row = _row(frame, indicator)
        assert (row["value"], row["sample_size"], row["null_reason"]) == (
            None,
            0,
            "insufficient_sample",
        )


def test_series_with_only_censored_spells_has_zero_frequency_and_full_censoring() -> (
    None
):
    frame = _rows(_set([[8, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 8]]))

    assert _values(frame) == pytest.approx(
        {
            "dry_spell_frequency": 0.0,
            "dry_spell_duration_mean": None,
            "dry_spell_deficit_mean": None,
            "dry_spell_intensity_mean": None,
            "dry_spell_censored_fraction": 1.0,
        }
    )
    assert _row(frame, "dry_spell_duration_mean")["null_reason"] == (
        "insufficient_sample"
    )


def test_a_value_equal_to_the_threshold_is_not_dry() -> None:
    frame = _rows(_set([[12, 10, 10, 12, 8, 12, *[12] * 6]]))

    assert _row(frame, "dry_spell_frequency")["value"] == pytest.approx(1.0)
    assert _row(frame, "dry_spell_duration_mean")["value"] == pytest.approx(1.0)


def test_threshold_is_the_mean_of_each_occurrences_own_season() -> None:
    means = _flat()
    means[3, 0] = 6.0
    inflow = _set([[12, 8, 12, 7, 12, 12, 12, 12, 12, 12, 12, 12]])

    frame = _rows(inflow, means)

    assert _row(frame, "dry_spell_frequency")["value"] == pytest.approx(1.0)
    assert _row(frame, "dry_spell_deficit_mean")["value"] == pytest.approx(2.0)


def test_threshold_factor_scales_the_threshold() -> None:
    frame = _rows(_set([FLAT_YEAR]), settings=DrySpellSettings(threshold_factor=0.9))

    assert _values(frame) == pytest.approx(
        {
            "dry_spell_frequency": 2.0,
            "dry_spell_duration_mean": 2.0,
            "dry_spell_deficit_mean": ((9 - 8) + (9 - 7) + (9 - 6) + (9 - 5)) / 2,
            "dry_spell_intensity_mean": (3 / 2 + 7 / 2) / 2,
            "dry_spell_censored_fraction": 0.0,
        }
    )


def test_frequency_is_per_compared_cycle() -> None:
    year = [12, 8, 7, 11, 13, 12, 12, 12, 12, 12, 12, 12]

    frame = _rows(_set([year * 2]))

    assert _row(frame, "dry_spell_frequency")["value"] == pytest.approx(1.0)
    assert _row(frame, "dry_spell_frequency")["sample_size"] == 2


def test_context_occurrences_do_not_extend_a_spell_across_the_compare_start() -> None:
    inflow = _set([[5.0] * 12 + [8, 12, *FLAT_YEAR[2:]]], compare_start=12)

    frame = _rows(inflow)

    assert _values(frame) == pytest.approx(
        {
            "dry_spell_frequency": 2.0,
            "dry_spell_duration_mean": 2.0,
            "dry_spell_deficit_mean": 6.5,
            "dry_spell_intensity_mean": (3 + 10 / 3) / 2,
            "dry_spell_censored_fraction": 1 / 3,
        },
        abs=1e-12,
    )


def _two_entities_with_dry_cells(dry: dict[int, float]) -> npt.NDArray[np.float64]:
    column = np.full(36, 12.0)
    for index, value in dry.items():
        column[index] = value
    return np.stack([column, column], axis=1)[None, :, :]


def test_each_entity_is_measured_from_its_own_start() -> None:
    cube = _two_entities_with_dry_cells(
        {3: 5.0, 4: 5.0, 5: 5.0, 25: 5.0, 26: 5.0, 27: 5.0}
    )
    inflow = _set(cube).with_compare_start([0, 24])

    frame = _rows(inflow)

    assert _values(frame, 2) == pytest.approx(
        {
            "dry_spell_frequency": 1.0,
            "dry_spell_duration_mean": 3.0,
            "dry_spell_deficit_mean": 15.0,
            "dry_spell_intensity_mean": 5.0,
            "dry_spell_censored_fraction": 0.0,
        },
        abs=1e-12,
    )
    assert _row(frame, "dry_spell_frequency", 2)["sample_size"] == 1
    assert _row(frame, "dry_spell_frequency", 1)["value"] == pytest.approx(2 / 3)
    assert _row(frame, "dry_spell_frequency", 1)["sample_size"] == 2


def test_a_spell_crossing_an_entity_start_is_censored_for_that_entity() -> None:
    cube = _two_entities_with_dry_cells({index: 5.0 for index in range(22, 27)})
    inflow = _set(cube).with_compare_start([0, 24])

    frame = _rows(inflow)

    assert _row(frame, "dry_spell_censored_fraction", 1)["value"] == 0.0
    assert _row(frame, "dry_spell_duration_mean", 1)["value"] == pytest.approx(5.0)
    assert _row(frame, "dry_spell_censored_fraction", 2)["value"] == 1.0
    assert _row(frame, "dry_spell_frequency", 2)["value"] == 0.0
    assert _row(frame, "dry_spell_duration_mean", 2)["null_reason"] == (
        "insufficient_sample"
    )


def test_an_entity_without_compared_occurrences_has_no_dry_spells() -> None:
    cube = _two_entities_with_dry_cells({3: 5.0, 4: 5.0, 5: 5.0})
    inflow = _set(cube).with_compare_start([0, 36])

    frame = _rows(inflow)

    for indicator in INDICATORS:
        row = _row(frame, indicator, 2)
        assert (row["value"], row["sample_size"], row["null_reason"]) == (
            None,
            0,
            "insufficient_sample",
        )
    assert _row(frame, "dry_spell_frequency", 1)["value"] == pytest.approx(1 / 3)


def test_a_nan_cell_ends_the_run_and_censors_the_spells_beside_it() -> None:
    series = list(FLAT_YEAR)
    series[6] = NAN

    frame = _rows(_set([series]))

    assert _values(frame) == pytest.approx(
        {
            "dry_spell_frequency": 1.0,
            "dry_spell_duration_mean": 2.0,
            "dry_spell_deficit_mean": 5.0,
            "dry_spell_intensity_mean": 2.5,
            "dry_spell_censored_fraction": 2 / 3,
        },
        abs=1e-12,
    )


def test_a_nan_cell_reads_without_warnings() -> None:
    series = list(FLAT_YEAR)
    series[6] = NAN

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _rows(_set([series]))


def test_unusable_reference_mean_nulls_every_row_of_its_entity() -> None:
    cube = np.stack([FLAT_YEAR, FLAT_YEAR], axis=1)[None, :, :]
    for bad in (NAN, np.inf, 0.0, -1.0):
        means = _flat(n_entities=2)
        means[5, 1] = bad

        frame = _rows(_set(cube), means)

        assert frame.height == 2 * len(INDICATORS)
        for indicator in INDICATORS:
            row = _row(frame, indicator, 2)
            assert (row["value"], row["sample_size"], row["null_reason"]) == (
                None,
                0,
                "insufficient_sample",
            )
        assert _row(frame, "dry_spell_frequency", 1)["value"] == pytest.approx(2.0)


def test_entity_without_any_compared_cell_is_insufficient_not_a_zero_frequency() -> (
    None
):
    cube = np.stack([FLAT_YEAR, [NAN] * 12], axis=1)[None, :, :]

    frame = _rows(_set(cube))

    for indicator in INDICATORS:
        assert _row(frame, indicator, 2)["null_reason"] == "insufficient_sample"
    assert _row(frame, "dry_spell_frequency", 1)["null_reason"] is None


def test_spells_only_in_a_zero_weight_trajectory_leave_the_means_null() -> None:
    frame = _rows(_set([[12.0] * 12, [12, 8, *[12] * 10]], weights=[1.0, 0.0]))

    assert _row(frame, "dry_spell_frequency")["value"] == 0.0
    assert _row(frame, "dry_spell_duration_mean")["null_reason"] == (
        "insufficient_sample"
    )
    assert _row(frame, "dry_spell_censored_fraction")["null_reason"] == (
        "insufficient_sample"
    )


def test_rows_run_by_entity_then_indicator_with_null_keys() -> None:
    cube = np.stack([FLAT_YEAR, FLAT_YEAR], axis=1)[None, :, :]

    frame = _rows(_set(cube), _flat(n_entities=2))

    assert frame.schema == KERNEL_SCHEMA
    assert frame["entity_id"].to_list() == [1] * 5 + [2] * 5
    assert frame["indicator"].to_list() == list(INDICATORS) * 2
    for key in ("season_id", "lag", "peer_entity_id"):
        assert frame[key].null_count() == frame.height


def test_wrong_reference_shape_is_refused() -> None:
    with pytest.raises(ValueError, match=r"reference_means must have shape \(12, 1\)"):
        dry_spell_rows(_set([FLAT_YEAR]), np.full((1, 12), 10.0), SETTINGS)


def _reference_rows(
    weights: np.ndarray, cells: np.ndarray, threshold: np.ndarray, cycle_length: int
) -> dict[str, float | None]:
    """The five indicators by scanning each trajectory cell by cell."""
    n = cells.shape[1]
    has_cell = ~np.isnan(cells).all(axis=1)
    spells: list[tuple[float, int, float, bool]] = []
    for c in np.flatnonzero(has_cell):
        p = weights[c] / weights[has_cell].sum()
        dry = [bool(not np.isnan(x) and x < t) for x, t in zip(cells[c], threshold)]
        t = 0
        while t < n:
            if not dry[t]:
                t += 1
                continue
            start = t
            while t < n and dry[t]:
                t += 1
            deficit = sum(threshold[k] - cells[c, k] for k in range(start, t))
            censored = (
                start == 0
                or t == n
                or bool(np.isnan(cells[c, start - 1]))
                or bool(np.isnan(cells[c, t]))
            )
            spells.append((p, t - start, deficit, censored))
    complete = [s for s in spells if not s[3]]
    weight = sum(s[0] for s in complete)

    def mean(per_spell: list[float]) -> float | None:
        return (
            sum(s[0] * x for s, x in zip(complete, per_spell)) / weight
            if weight > 0
            else None
        )

    total = sum(s[0] for s in spells)
    return {
        "dry_spell_frequency": weight / (n / cycle_length),
        "dry_spell_duration_mean": mean([s[1] for s in complete]),
        "dry_spell_deficit_mean": mean([s[2] for s in complete]),
        "dry_spell_intensity_mean": mean([s[2] / s[1] for s in complete]),
        "dry_spell_censored_fraction": (
            sum(s[0] for s in spells if s[3]) / total if total > 0 else None
        ),
    }


@pytest.mark.parametrize("seed", range(25))
def test_kernel_matches_a_cell_by_cell_scan_on_random_sets(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_trajectories = int(rng.integers(1, 9))
    n_occurrences = 12 * int(rng.integers(1, 4))
    cube = rng.normal(10.0, 3.0, size=(n_trajectories, n_occurrences, 2))
    cube[rng.random(cube.shape) < rng.choice([0.0, 0.1, 0.3])] = np.nan
    compare_start = int(rng.integers(0, n_occurrences - 5))
    weights = rng.uniform(0.1, 1.0, size=n_trajectories)
    means = rng.uniform(8.0, 12.0, size=(12, 2))
    inflow = InflowScenarioSet.build(
        "simulation",
        cube,
        np.arange(n_occurrences) % 12,
        [1, 2],
        12,
        weights,
        compare_start,
    )

    frame = dry_spell_rows(inflow, means, DrySpellSettings(threshold_factor=1.1))

    for e, entity_id in enumerate((1, 2)):
        expected = _reference_rows(
            inflow.weights,
            cube[:, compare_start:, e],
            1.1 * means[np.arange(n_occurrences)[compare_start:] % 12, e],
            12,
        )
        actual = _values(frame, entity_id)
        for indicator in INDICATORS:
            if expected[indicator] is None:
                assert actual[indicator] is None
            else:
                assert actual[indicator] == pytest.approx(expected[indicator], abs=1e-9)


def _history(n_occurrences: int, n_entities: int = 1) -> InflowScenarioSet:
    values = np.arange(n_occurrences * n_entities, dtype=np.float64)
    return InflowScenarioSet.build(
        "inflow_history",
        values.reshape(1, n_occurrences, n_entities),
        np.arange(n_occurrences) % 12,
        np.arange(n_entities) + 7,
        12,
    )


def test_sliding_windows_cut_the_record_every_cycle_with_equal_weights() -> None:
    history = _history(60)

    windows = sliding_windows(history, length=24, step=12, start_season=0)

    assert windows is not None
    assert windows.values.shape == (4, 24, 1)
    for k in range(4):
        np.testing.assert_array_equal(
            windows.values[k], history.values[0, 12 * k : 12 * k + 24]
        )
    np.testing.assert_allclose(windows.weights, 0.25)
    assert windows.compare_start.tolist() == [0]
    assert windows.origin == "inflow_history"
    assert windows.cycle_length == 12
    np.testing.assert_array_equal(windows.entity_ids, history.entity_ids)
    np.testing.assert_array_equal(windows.season_ids, np.arange(24) % 12)


def test_sliding_windows_start_at_the_first_occurrence_of_the_season() -> None:
    history = _history(60)

    windows = sliding_windows(history, length=24, step=12, start_season=3)

    assert windows is not None
    assert windows.values.shape == (3, 24, 1)
    np.testing.assert_array_equal(windows.values[0], history.values[0, 3:27])
    np.testing.assert_array_equal(windows.season_ids[:2], [3, 4])


def test_sliding_windows_keep_only_starts_of_the_season_when_step_is_not_a_cycle() -> (
    None
):
    windows = sliding_windows(_history(60), length=12, step=18, start_season=0)

    assert windows is not None
    assert windows.values[:, 0, 0].tolist() == [0.0, 36.0]


def test_sliding_windows_are_none_when_no_window_fits() -> None:
    history = _history(60)

    assert sliding_windows(history, length=72, step=12, start_season=0) is None
    assert sliding_windows(_history(5), length=3, step=12, start_season=9) is None


def test_sliding_windows_refuse_a_set_that_is_not_the_history() -> None:
    history = _history(60)
    two_trajectories = InflowScenarioSet.build(
        "simulation", np.zeros((2, 24, 1)), np.arange(24) % 12, [1], 12
    )
    unequal_starts = InflowScenarioSet.build(
        "simulation", np.zeros((1, 36, 2)), np.arange(36) % 12, [1, 2], 12
    ).with_compare_start([0, 12])

    with pytest.raises(ValueError, match="one trajectory with compare_start 0"):
        sliding_windows(history.with_compare_start(12), 24, 12, 0)
    with pytest.raises(ValueError, match="one trajectory with compare_start 0"):
        sliding_windows(two_trajectories, 24, 12, 0)
    with pytest.raises(ValueError, match="one trajectory with compare_start 0"):
        sliding_windows(unequal_starts, 24, 12, 0)


@pytest.mark.parametrize(("length", "step"), [(0, 12), (24, 0), (-1, 12)])
def test_sliding_windows_refuse_a_length_or_step_below_one(
    length: int, step: int
) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        sliding_windows(_history(60), length, step, 0)


def test_windows_feed_the_kernel_as_equal_weight_trajectories() -> None:
    values = [12, 8, *[12] * 10, *[12] * 12, 12, 7, 7, 7, *[12] * 8]
    history = InflowScenarioSet.build(
        "inflow_history",
        np.array(values, dtype=np.float64).reshape(1, 36, 1),
        np.arange(36) % 12,
        [1],
        12,
    )

    windows = sliding_windows(history, length=12, step=12, start_season=0)
    assert windows is not None
    frame = _rows(windows)

    assert _row(frame, "dry_spell_frequency")["value"] == pytest.approx(2 / 3)
    assert _row(frame, "dry_spell_duration_mean")["value"] == pytest.approx(2.0)
