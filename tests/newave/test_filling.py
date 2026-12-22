"""Unit tests for the stage-math and ζ pure helpers in ``novomodelo_bridge.newave.filling``."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pandas as pd
import pytest

from novomodelo_bridge.newave.filling import (
    expansion_machine_counts,
    exph_dropped_machines,
    exph_first_operation_stage,
    exph_machine_stages,
    exph_unit_rows,
    filling_completion_date,
    filling_min_rate_m3s,
    filling_schedule,
    filling_seed_hm3,
    online_machines,
    stage_id,
    zeta,
)
from novomodelo_bridge.newave.horizon import study_horizon

if TYPE_CHECKING:
    from inewave.newave import Dger

    from novomodelo_bridge.newave.horizon import StudyHorizon


def test_filling_completion_date_adds_duration_months() -> None:
    # JURUENA: Oct 2024 start + 1 month filling -> enters service Nov 2024.
    assert filling_completion_date(2024, 10, 1) == date(2024, 11, 1)


def test_filling_completion_date_wraps_across_year_boundary() -> None:
    # Nov 2024 + 3 months -> Feb 2025.
    assert filling_completion_date(2024, 11, 3) == date(2025, 2, 1)


def test_filling_completion_date_zero_duration_is_start_month() -> None:
    # A degenerate (no-filling) window completes in its own start month.
    assert filling_completion_date(2025, 6, 0) == date(2025, 6, 1)


def test_stage_id_study_start_is_zero() -> None:
    assert stage_id(2024, 9, 2024, 9) == 0


def test_stage_id_jan_2025_is_four() -> None:
    assert stage_id(2025, 1, 2024, 9) == 4


def test_stage_id_pre_start_is_negative() -> None:
    # No clamping in this helper: dates before the study start go negative.
    assert stage_id(2024, 8, 2024, 9) == -1


def test_zeta_october_31_days() -> None:
    # October has 31 days -> 744 h -> 744 * 3600 / 1e6 == 2.6784.
    assert abs(zeta(2024, 10) - 2.6784) < 1e-9


def test_zeta_leap_february() -> None:
    # 2024 is a leap year: February has 29 days -> 696 h -> 2.5056.
    assert abs(zeta(2024, 2) - 2.5056) < 1e-9


def test_zeta_non_leap_february() -> None:
    # 2023 is not a leap year: February has 28 days -> 672 h -> 2.4192.
    assert abs(zeta(2023, 2) - 2.4192) < 1e-9


def test_fill_rate_juruena_single_stage() -> None:
    # JURUENA single-stage window [1, 2) = Oct 2024: 2.93 / 2.6784 ≈ 1.09.
    result = filling_min_rate_m3s(2.93, 0.0, 1, 2, lambda t: (2024, 10))
    assert abs(result - 2.93 / 2.6784) < 1e-6


def test_fill_rate_empty_window_is_zero() -> None:
    # Empty window (start >= entry): "no Filling phase" signal, not ZeroDivision.
    assert filling_min_rate_m3s(2.93, 0.0, 2, 2, lambda t: (2024, 10)) == 0.0


def test_fill_rate_nonzero_volume_morto() -> None:
    # 50% dead volume halves remaining: (2.93 * 0.5) / 2.6784.
    result = filling_min_rate_m3s(2.93, 50.0, 1, 2, lambda t: (2024, 10))
    assert abs(result - (2.93 * 0.5) / 2.6784) < 1e-6


@pytest.mark.parametrize(
    ("volume_morto_pct", "value_hm3", "used_pct", "dead_volume_full"),
    [
        (0.0, 0.0, 0.0, False),
        (50.0, 1.465, 50.0, False),
        (100.0, 2.93, 100.0, True),
        (150.0, 2.93, 100.0, True),
        (-5.0, 0.0, 0.0, False),
    ],
    ids=["empty", "half", "exactly-full", "above-full", "negative"],
)
def test_filling_seed_clamps_the_percentage_then_scales_the_minimum(
    volume_morto_pct: float,
    value_hm3: float,
    used_pct: float,
    dead_volume_full: bool,
) -> None:
    seed = filling_seed_hm3(volume_morto_pct, 2.93)

    assert seed.value_hm3 == pytest.approx(value_hm3)
    assert seed.used_pct == pytest.approx(used_pct)
    assert seed.dead_volume_full is dead_volume_full


def test_filling_schedule_juruena() -> None:
    # JURUENA: Oct 2024 start, duracao 1, study start Sep 2024 -> (1, 2).
    assert filling_schedule(2024, 10, 1, 2024, 9) == (1, 2)


def test_filling_schedule_pre_start_clamp() -> None:
    # Start before study start (raw_start = -2): start clamps to 0,
    # entry = raw_start + duracao = -2 + 3 = 1 (pre-start clamp).
    assert filling_schedule(2024, 7, 3, 2024, 9) == (0, 1)


def test_filling_schedule_zero_duration_equal_pair() -> None:
    # duracao 0: equal pair, the empty-window "no Filling phase" signal.
    assert filling_schedule(2024, 10, 0, 2024, 9) == (1, 1)


def test_filling_schedule_multi_month_window() -> None:
    # Jan 2025 start (raw_start = 4), duracao 6 -> entry = 4 + 6 = 10.
    assert filling_schedule(2025, 1, 6, 2024, 9) == (4, 10)


def test_online_machines_none_before_unit_entry() -> None:
    # Both units enter stage 4; querying stage 3 -> no group online.
    assert online_machines([(1, 4), (1, 4)], 2, 3) == {}


def test_online_machines_full_count_at_entry() -> None:
    # At stage 4 both conjunto-1 units are online.
    assert online_machines([(1, 4), (1, 4)], 2, 4) == {1: 2}


def test_online_machines_clamps_to_entry_stage() -> None:
    # Unit nominally enters stage 1 but is clamped up to entry_stage_id=2,
    # so it is not online when querying stage 1.
    assert online_machines([(1, 1)], 2, 1) == {}


def test_online_machines_partial_groups() -> None:
    # Two conjuntos entering different stages; query stage 5 -> only group 1.
    assert online_machines([(1, 5), (2, 7)], 2, 5) == {1: 1}


def _exph_horizon(
    study_months: int | None, *, post_study_months: int | None = None
) -> StudyHorizon:
    dger = SimpleNamespace(
        ano_inicio_estudo=2024,
        mes_inicio_estudo=1,
        num_anos_estudo=3,
        num_anos_pos_estudo=1,
    )
    return study_horizon(
        cast("Dger", dger),
        study_months=study_months,
        post_study_months=post_study_months,
    )


def _exph_machines() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "codigo_usina": [10, 10],
            "data_inicio_enchimento": pd.NaT,
            "data_entrada_operacao": [
                pd.Timestamp(2025, 3, 1),
                pd.Timestamp(2026, 5, 1),
            ],
            "conjunto_maquina_entrada": [1, 1],
        }
    )


def _late_exph_machines() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "codigo_usina": [10, 10, 10, 10],
            "data_inicio_enchimento": pd.NaT,
            "data_entrada_operacao": [
                pd.Timestamp(2025, 3, 1),
                pd.Timestamp(2026, 5, 1),
                pd.Timestamp(2027, 3, 1),
                pd.Timestamp(2028, 2, 1),
            ],
            "conjunto_maquina_entrada": [1, 1, 1, 1],
        }
    )


def test_exph_machine_stages_lists_every_dated_machine() -> None:
    assert exph_machine_stages(_late_exph_machines(), 10, _exph_horizon(None)) == [
        (1, 14),
        (1, 28),
        (1, 38),
        (1, 49),
    ]


def test_exph_unit_rows_leaves_out_machines_after_the_transition() -> None:
    # The deck has 36 study stages; at 24 the 2026-05 machine (stage 28) is
    # dated after the transition, the 2025-03 one (stage 14) is not.
    assert exph_unit_rows(_exph_machines(), 10, _exph_horizon(24)) == ((1, 14),)


def test_exph_first_operation_stage_is_the_first_machine_entry() -> None:
    assert (
        exph_first_operation_stage(_late_exph_machines(), 10, _exph_horizon(None)) == 14
    )


def test_exph_first_operation_stage_is_none_without_a_dated_machine() -> None:
    assert exph_first_operation_stage(_exph_machines(), 99, _exph_horizon(None)) is None


def test_exph_first_operation_stage_skips_machines_after_the_transition() -> None:
    # At 12 study stages both machines (stages 14 and 28) fall after the cutoff.
    assert exph_first_operation_stage(_exph_machines(), 10, _exph_horizon(12)) is None


def _exph_filling_then_machine(filling_start: str) -> pd.DataFrame:
    # Two months of filling from *filling_start*, machine at stage 24 (Jan 2026).
    return pd.DataFrame(
        {
            "codigo_usina": [10, 10],
            "data_inicio_enchimento": [pd.Timestamp(filling_start), pd.NaT],
            "duracao_enchimento": [2.0, float("nan")],
            "data_entrada_operacao": [pd.NaT, pd.Timestamp(2026, 1, 1)],
            "conjunto_maquina_entrada": [float("nan"), 1.0],
        }
    )


@pytest.mark.parametrize(
    ("filling_start", "study_months", "expected"),
    [
        pytest.param("2024-11", None, 12, id="full-horizon"),
        pytest.param("2024-11", 24, 12, id="machine-past-the-cutoff"),
        pytest.param("2024-11", 12, None, id="filling-ends-at-the-cutoff"),
        pytest.param("2023-12", None, 1, id="filling-from-before-the-study"),
    ],
)
def test_exph_first_operation_stage_follows_the_filling_when_there_is_one(
    filling_start: str, study_months: int | None, expected: int | None
) -> None:
    assert (
        exph_first_operation_stage(
            _exph_filling_then_machine(filling_start), 10, _exph_horizon(study_months)
        )
        == expected
    )


def test_exph_unit_rows_keeps_every_machine_on_the_full_horizon() -> None:
    assert exph_unit_rows(_exph_machines(), 10, _exph_horizon(None)) == (
        (1, 14),
        (1, 28),
    )


def test_exph_dropped_machines_counts_the_machines_after_the_transition() -> None:
    assert exph_dropped_machines(_exph_machines(), 10, _exph_horizon(24)) == {1: 1}
    assert exph_dropped_machines(_exph_machines(), 10, _exph_horizon(12)) == {1: 2}


def test_exph_dropped_machines_is_empty_on_the_full_horizon() -> None:
    assert not exph_dropped_machines(_exph_machines(), 10, _exph_horizon(None))


@pytest.mark.parametrize(
    ("post_study_months", "expected"),
    [
        pytest.param(0, ((1, 14), (1, 28)), id="q-zero"),
        pytest.param(6, ((1, 14), (1, 28), (1, 38)), id="part-year"),
    ],
)
def test_exph_unit_rows_leaves_out_machines_past_fewer_post_study_months(
    post_study_months: int, expected: tuple[tuple[int, int], ...]
) -> None:
    # The deck's post-study ends at stage 48; at Q = 0 (cutoff 36) and Q = 6
    # (cutoff 42) the machines at or after the cutoff never enter.
    horizon = _exph_horizon(None, post_study_months=post_study_months)

    assert exph_unit_rows(_late_exph_machines(), 10, horizon) == expected


@pytest.mark.parametrize(
    "post_study_months",
    [pytest.param(24, id="two-years"), pytest.param(18, id="part-year")],
)
def test_exph_unit_rows_leaves_out_machines_past_the_decks_end_in_added_months(
    post_study_months: int,
) -> None:
    # The cutoff stays at the deck's end (stage 48): the 2028-02 machine (stage
    # 49) is past it and never enters, though the case runs on.
    horizon = _exph_horizon(None, post_study_months=post_study_months)

    assert exph_unit_rows(_late_exph_machines(), 10, horizon) == (
        (1, 14),
        (1, 28),
        (1, 38),
    )


def test_exph_dropped_machines_counts_the_machines_at_or_after_the_cutoff() -> None:
    dropped = {
        q: exph_dropped_machines(
            _late_exph_machines(), 10, _exph_horizon(None, post_study_months=q)
        )
        for q in (0, 6, 18, 24)
    }

    assert dropped == {0: {1: 2}, 6: {1: 1}, 18: {1: 1}, 24: {1: 1}}


@pytest.mark.parametrize(
    ("post_study_months", "kept"),
    [pytest.param(12, 4, id="deck-post-study"), pytest.param(0, 2, id="one-year-less")],
)
def test_exph_unit_rows_follows_the_post_study_gate(
    post_study_months: int, kept: int
) -> None:
    horizon = _exph_horizon(None, post_study_months=post_study_months)

    assert len(exph_unit_rows(_late_exph_machines(), 10, horizon)) == kept


class TestExpansionMachineCounts:
    """``expansion_machine_counts`` resolves the three machine sources of an
    expanding plant: the final registry, the study-start configuration, and the
    dated entries."""

    _REGISTRY = {1: 4, 2: 3}
    _UNITS = ((2, 48), (2, 48), (2, 48))

    def test_declared_start_configuration_holds_before_entry(self) -> None:
        # modif.dat states conjunto 2 is empty at the study start.
        start = {1: 4, 2: 0}
        assert expansion_machine_counts(self._REGISTRY, start, self._UNITS, 47) == {
            1: 4,
            2: 0,
        }

    def test_registry_is_reached_at_the_entry_stage(self) -> None:
        start = {1: 4, 2: 0}
        assert expansion_machine_counts(self._REGISTRY, start, self._UNITS, 48) == {
            1: 4,
            2: 3,
        }

    def test_undeclared_start_falls_back_to_registry_minus_entering(self) -> None:
        # No NUMMAQ, so the start configuration equals the final registry; the
        # floor keeps the entering machines from being counted twice.
        assert expansion_machine_counts(
            self._REGISTRY, dict(self._REGISTRY), self._UNITS, 47
        ) == {1: 4, 2: 0}
        assert expansion_machine_counts(
            self._REGISTRY, dict(self._REGISTRY), self._UNITS, 48
        ) == {1: 4, 2: 3}

    def test_never_exceeds_the_registry(self) -> None:
        # A deck whose entries would overshoot the registry is capped, not trusted.
        overshoot = ((2, 0), (2, 0), (2, 0), (2, 0), (2, 0))
        counts = expansion_machine_counts(self._REGISTRY, {1: 4, 2: 0}, overshoot, 0)
        assert counts[2] == 3

    def test_partial_entry_counts_only_what_has_entered(self) -> None:
        units = ((2, 10), (2, 20), (2, 30))
        start = {1: 4, 2: 0}
        assert expansion_machine_counts(self._REGISTRY, start, units, 20)[2] == 2
