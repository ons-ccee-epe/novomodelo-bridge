"""Tests for the canonical study-horizon module."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from novomodelo_bridge.core.errors import StudyMonthsError
from novomodelo_bridge.core.tolerances import BIG_M
from novomodelo_bridge.newave.horizon import (
    MIN_STUDY_MONTHS,
    POST_STUDY_YEAR,
    build_stage_dates,
    historical_start_date,
    seasonal_step_function,
    stage_dates_for,
    study_horizon,
)

if TYPE_CHECKING:
    from inewave.newave import Dger


def test_historical_start_date_is_jan_1_of_ano_inicial_historico() -> None:
    dger = cast("Dger", SimpleNamespace(ano_inicial_historico=1931))
    assert historical_start_date(dger) == "1931-01-01"


def test_historical_start_date_falls_back_when_absent() -> None:
    dger = cast("Dger", SimpleNamespace(ano_inicial_historico=None))
    assert historical_start_date(dger) == "1931-01-01"


def _dger(start_year=2024, start_month=9, num_anos=3, num_anos_pos=3):
    return SimpleNamespace(
        ano_inicio_estudo=start_year,
        mes_inicio_estudo=start_month,
        num_anos_estudo=num_anos,
        num_anos_pos_estudo=num_anos_pos,
    )


def test_sentinels():
    assert POST_STUDY_YEAR == 9999
    assert BIG_M == 99990.0


def test_study_horizon_example_case():
    # Sept-start, 3 study years, 3 post-study years (the example case shape).
    h = study_horizon(_dger())
    assert h.start_year == 2024
    assert h.start_month == 9
    assert h.study_months == (13 - 9) + (3 - 1) * 12  # 28
    assert h.total_stages == 28 + 3 * 12  # 64
    assert h.last_study_stage == 27
    assert h.first_year_stages == 4
    assert h.pos_months == 36


def test_january_start_has_full_first_year():
    h = study_horizon(_dger(start_month=1, num_anos=5, num_anos_pos=0))
    assert h.study_months == 12 + (5 - 1) * 12  # 60
    assert h.total_stages == 60
    assert h.first_year_stages == 12


@pytest.mark.parametrize(
    "num_anos,num_anos_pos",
    [(None, None), (0, 0)],
)
def test_falsy_year_counts_default(num_anos, num_anos_pos):
    h = study_horizon(_dger(num_anos=num_anos, num_anos_pos=num_anos_pos))
    assert h.num_anos == 1  # falls back to one study year
    assert h.pos_months == 0
    assert h.study_months == 13 - 9
    assert h.total_stages == h.study_months


def test_is_post_study_boundary():
    h = study_horizon(_dger())  # study_months == 28
    assert not h.is_post_study(27)  # last study stage
    assert h.is_post_study(28)  # first post-study stage
    assert h.is_post_study(63)


_DECKS = [(1, 60), (7, 54), (12, 49)]  # (start month, D) at num_anos = 5
_STUDY_MONTHS_CASES = [(m, d, n) for m, d in _DECKS for n in (12, 30, d - 1, d)]


def test_min_study_months_is_a_year():
    assert MIN_STUDY_MONTHS == 12


@pytest.mark.parametrize("start_month,deck_months,n", _STUDY_MONTHS_CASES)
def test_study_horizon_with_study_months(start_month, deck_months, n):
    dger = _dger(start_month=start_month, num_anos=5, num_anos_pos=5)
    h = study_horizon(dger, study_months=n)
    assert h.study_months == n
    assert h.total_stages == n + 60
    assert h.deck_study_months == deck_months
    assert h.deck_total_stages == deck_months + 60
    assert h.is_shortened == (n < deck_months)
    expected = build_stage_dates(2024, start_month, n + 1)[-1]
    assert h.year_month(n) == (expected.year, expected.month)
    assert h.stage_of(expected.year, expected.month) == n
    if n == deck_months:
        assert h == study_horizon(dger)


@pytest.mark.parametrize("start_month,deck_months", _DECKS)
def test_calendar_years(start_month, deck_months):
    dger = _dger(start_month=start_month, num_anos=5, num_anos_pos=5)
    assert study_horizon(dger, study_months=deck_months).calendar_years == 10


def test_calendar_years_of_a_shortened_july_start():
    h = study_horizon(_dger(start_month=7, num_anos=5, num_anos_pos=5), study_months=12)
    assert h.total_stages == 72
    assert h.calendar_years == 7


def test_post_study_source_stage_window_and_freeze():
    h = study_horizon(_dger(start_month=7, num_anos=5, num_anos_pos=5), study_months=30)
    assert [h.post_study_source_stage(t, seasonalize=True) for t in (30, 41, 42)] == [
        18,
        29,
        18,
    ]
    assert h.post_study_source_stage(30, seasonalize=False) == 29
    assert not h.after_transition(29)
    assert h.after_transition(30)
    full = study_horizon(_dger(start_month=7, num_anos=5, num_anos_pos=5))
    assert not full.after_transition(full.study_months)


def test_post_study_source_stage_refuses_a_study_stage():
    h = study_horizon(_dger(start_month=7, num_anos=5, num_anos_pos=5), study_months=30)
    with pytest.raises(ValueError, match="29"):
        h.post_study_source_stage(29, seasonalize=True)


@pytest.mark.parametrize(
    (
        "start_month",
        "num_anos",
        "num_anos_pos",
        "study_months",
        "post_study_months",
        "expected",
    ),
    [
        pytest.param(
            1,
            3,
            1,
            None,
            24,
            {t: 36 + (t - 48) % 12 for t in range(48, 60)},
            id="added-months",
        ),
        pytest.param(
            1,
            3,
            1,
            None,
            18,
            {t: 36 + (t - 48) % 12 for t in range(48, 54)},
            id="added-part-year",
        ),
        pytest.param(
            1,
            3,
            0,
            None,
            12,
            {t: 24 + (t - 36) % 12 for t in range(36, 48)},
            id="added-months-no-deck-post-study",
        ),
        pytest.param(
            12,
            1,
            0,
            None,
            12,
            dict.fromkeys(range(1, 12)) | {12: 0},
            id="deck-shorter-than-a-year",
        ),
        pytest.param(
            1,
            3,
            1,
            20,
            None,
            {t: 8 + (t - 20) % 12 for t in range(20, 32)},
            id="shortened",
        ),
        pytest.param(
            9,
            3,
            1,
            20,
            24,
            {t: 8 + (t - 20) % 12 for t in range(20, 44)},
            id="both-options-off-a-year-boundary",
        ),
    ],
)
def test_cutoff_source_stage_repeats_the_year_before_the_cutoff(
    start_month, num_anos, num_anos_pos, study_months, post_study_months, expected
):
    h = study_horizon(
        _dger(start_month=start_month, num_anos=num_anos, num_anos_pos=num_anos_pos),
        study_months=study_months,
        post_study_months=post_study_months,
    )
    assert {
        t: h.cutoff_source_stage(t) for t in range(h.cutoff_stage, h.total_stages)
    } == expected


@pytest.mark.parametrize(
    ("study_months", "post_study_months"),
    [
        pytest.param(None, None, id="deck"),
        pytest.param(None, 0, id="cut-months"),
        pytest.param(None, 6, id="cut-part-year"),
        pytest.param(None, 24, id="added-months"),
        pytest.param(20, None, id="shortened"),
    ],
)
def test_cutoff_source_stage_is_the_stage_itself_before_the_cutoff(
    study_months, post_study_months
):
    h = study_horizon(
        _dger(start_month=1, num_anos=3, num_anos_pos=1),
        study_months=study_months,
        post_study_months=post_study_months,
    )
    assert [h.cutoff_source_stage(s) for s in range(h.cutoff_stage)] == list(
        range(h.cutoff_stage)
    )


@pytest.mark.parametrize(
    (
        "start_month",
        "num_anos",
        "num_anos_pos",
        "study_months",
        "post_study_months",
        "in_force",
        "reaches",
        "entry",
        "after",
    ),
    [
        pytest.param(
            1,
            3,
            1,
            20,
            None,
            set(range(20)),
            True,
            None,
            {t: t - 12 for t in range(20, 32)},
            id="in-force-over-the-year-before",
        ),
        pytest.param(
            1,
            3,
            1,
            20,
            None,
            set(range(14, 20)),
            True,
            None,
            dict.fromkeys(range(20, 26), 19) | {t: t - 12 for t in range(26, 32)},
            id="enters-in-the-year-before",
        ),
        pytest.param(
            1,
            3,
            1,
            20,
            None,
            set(range(14, 20)),
            False,
            None,
            dict.fromkeys(range(20, 26)) | {t: t - 12 for t in range(26, 32)},
            id="enters-and-ends-before-the-cutoff",
        ),
        pytest.param(
            1,
            3,
            1,
            20,
            None,
            set(range(2, 11)) | set(range(14, 20)),
            True,
            None,
            {t: t - 12 for t in range(20, 23)}
            | dict.fromkeys(range(23, 26))
            | {t: t - 12 for t in range(26, 32)},
            id="seasonal",
        ),
        pytest.param(
            1,
            3,
            1,
            20,
            None,
            set(range(2, 11)) | set(range(14, 20)),
            True,
            14,
            {t: t - 12 for t in range(20, 23)}
            | dict.fromkeys(range(23, 26), 19)
            | {t: t - 12 for t in range(26, 32)},
            id="entry-given",
        ),
        pytest.param(
            1,
            3,
            1,
            20,
            None,
            set(range(14, 20)),
            True,
            11,
            dict.fromkeys(range(20, 23), 19)
            | dict.fromkeys(range(23, 26))
            | {t: t - 12 for t in range(26, 32)},
            id="entry-not-in-force",
        ),
        pytest.param(
            12,
            1,
            0,
            None,
            12,
            {0},
            True,
            None,
            dict.fromkeys(range(1, 13), 0),
            id="cutoff-below-a-year",
        ),
        pytest.param(
            12,
            1,
            0,
            None,
            12,
            {0},
            False,
            None,
            dict.fromkeys(range(1, 12)) | {12: 0},
            id="cutoff-below-a-year-not-reaching",
        ),
    ],
)
def test_bound_source_stage_carries_a_bound_that_enters_in_the_year_before(
    start_month,
    num_anos,
    num_anos_pos,
    study_months,
    post_study_months,
    in_force,
    reaches,
    entry,
    after,
):
    h = study_horizon(
        _dger(start_month=start_month, num_anos=num_anos, num_anos_pos=num_anos_pos),
        study_months=study_months,
        post_study_months=post_study_months,
    )
    assert {
        t: h.bound_source_stage(t, in_force, reaches_cutoff=reaches, entry=entry)
        for t in range(h.total_stages)
    } == {t: (t if t in in_force else None) for t in range(h.cutoff_stage)} | after


def test_study_months_above_the_deck_is_refused():
    dger = _dger(start_month=8, num_anos=5, num_anos_pos=5)  # D = 5 + 48 = 53
    with pytest.raises(StudyMonthsError, match="53") as excinfo:
        study_horizon(dger, study_months=54)
    assert "54" in str(excinfo.value)
    assert study_horizon(dger, study_months=53) == study_horizon(dger)


def test_short_deck_accepts_its_own_study_months():
    dger = _dger(start_month=12, num_anos=1, num_anos_pos=1)  # D = 1
    h = study_horizon(dger)
    assert h == study_horizon(dger, study_months=1)
    assert h.study_months == 1
    assert h.total_stages == 13
    assert not h.is_shortened
    assert h.post_study_source_stage(1, seasonalize=True) is None
    assert h.post_study_source_stage(12, seasonalize=True) == 0


_AUG_DECK = (8, 5, 5)  # D = 53, T_deck = 113
_JAN_SHORT_DECK = (1, 3, 1)  # D = 36, T_deck = 48
_RESIZE_CASES = [
    pytest.param(
        *_AUG_DECK, None, None, (113, 60, 113, 113, False, False, False), id="deck"
    ),
    pytest.param(
        *_AUG_DECK, None, 60, (113, 60, 113, 113, False, False, False), id="q-equal"
    ),
    pytest.param(
        *_AUG_DECK, None, 48, (101, 48, 113, 101, True, True, True), id="q-cut"
    ),
    pytest.param(
        *_AUG_DECK,
        None,
        54,
        (107, 54, 113, 107, True, True, True),
        id="q-cut-part-year",
    ),
    pytest.param(
        *_AUG_DECK, None, 72, (125, 72, 113, 113, True, True, False), id="q-added"
    ),
    pytest.param(
        *_AUG_DECK,
        None,
        66,
        (119, 66, 113, 113, True, True, False),
        id="q-added-part-year",
    ),
    pytest.param(*_AUG_DECK, None, 0, (53, 0, 113, 53, True, True, True), id="q-zero"),
    pytest.param(
        *_AUG_DECK, 36, None, (96, 60, 113, 36, True, False, True), id="n-only"
    ),
    pytest.param(
        *_AUG_DECK, 36, 24, (60, 24, 113, 36, True, True, True), id="n-and-q-cut"
    ),
    pytest.param(
        *_AUG_DECK, 36, 120, (156, 120, 113, 36, True, True, True), id="n-and-q-added"
    ),
    pytest.param(
        *_AUG_DECK, 36, 18, (54, 18, 113, 36, True, True, True), id="n-and-q-part-year"
    ),
    pytest.param(
        *_JAN_SHORT_DECK, None, 0, (36, 0, 48, 36, True, True, True), id="jan-q-zero"
    ),
    pytest.param(
        *_JAN_SHORT_DECK,
        None,
        6,
        (42, 6, 48, 42, True, True, True),
        id="jan-q-part-year-less",
    ),
    pytest.param(
        *_JAN_SHORT_DECK,
        None,
        18,
        (54, 18, 48, 48, True, True, False),
        id="jan-q-part-year-more",
    ),
    pytest.param(
        *_JAN_SHORT_DECK,
        None,
        24,
        (60, 24, 48, 48, True, True, False),
        id="jan-q-added",
    ),
]


@pytest.mark.parametrize(
    "start_month,num_anos,num_anos_pos,n,q,expected", _RESIZE_CASES
)
def test_post_study_months_resizes_the_horizon(
    start_month, num_anos, num_anos_pos, n, q, expected
):
    dger = _dger(start_month=start_month, num_anos=num_anos, num_anos_pos=num_anos_pos)
    h = study_horizon(dger, n, q)
    assert (
        h.total_stages,
        h.pos_months,
        h.deck_total_stages,
        h.cutoff_stage,
        h.differs_from_deck,
        h.post_study_changed,
        h.leaves_out_deck_stages,
    ) == expected


def test_after_cutoff_and_left_out_bound_the_cut_months():
    dger = _dger(start_month=8, num_anos=5, num_anos_pos=5)
    h = study_horizon(dger, None, 48)
    assert not h.after_cutoff(100)
    assert h.after_cutoff(101)
    assert h.left_out(112)
    assert not h.left_out(113)
    h = study_horizon(dger, None, 54)
    assert not h.after_cutoff(106)
    assert h.after_cutoff(107)


def test_after_cutoff_and_left_out_bound_the_added_months():
    dger = _dger(start_month=8, num_anos=5, num_anos_pos=5)
    for q in (72, 66):
        h = study_horizon(dger, None, q)
        assert not h.after_cutoff(112)
        assert h.after_cutoff(113)
        assert not h.left_out(113)


def test_after_cutoff_is_false_on_the_decks_horizon():
    dger = _dger(start_month=8, num_anos=5, num_anos_pos=5)
    for q in (None, 60):
        h = study_horizon(dger, None, q)
        assert not any(h.after_cutoff(s) or h.left_out(s) for s in range(130))


def test_after_transition_ignores_the_post_study_months():
    dger = _dger(start_month=8, num_anos=5, num_anos_pos=5)
    for q in (48, 72):
        h = study_horizon(dger, None, q)
        assert not h.is_shortened
        assert not any(h.after_transition(s) for s in range(130))
    h = study_horizon(dger, 36, 24)
    assert h.after_transition(36)
    assert h.after_cutoff(36)


_DROP_DECK = {"start_month": 8, "num_anos": 5, "num_anos_pos": 5}

_CUT_HORIZONS = [
    pytest.param(36, None, id="shortened"),
    pytest.param(None, 48, id="shorter-post-study"),
    pytest.param(None, 72, id="longer-post-study"),
    pytest.param(36, 120, id="shortened-and-longer-post-study"),
]


@pytest.mark.parametrize("n,q", _CUT_HORIZONS)
def test_drops_record_bounds_a_dated_row_at_the_cutoff(n, q):
    h = study_horizon(_dger(**_DROP_DECK), n, q)
    assert not h.drops_record(*h.year_month(-3))
    assert not h.drops_record(*h.year_month(h.cutoff_stage - 1))
    assert h.drops_record(*h.year_month(h.cutoff_stage))
    assert h.drops_record(*h.year_month(h.cutoff_stage + 30))


@pytest.mark.parametrize(
    "n,q,dropped",
    [
        pytest.param(None, 48, False, id="shorter-post-study"),
        pytest.param(None, 72, False, id="longer-post-study"),
        pytest.param(36, None, True, id="shortened"),
        pytest.param(36, 120, True, id="shortened-and-longer-post-study"),
    ],
)
def test_drops_record_leaves_out_post_study_year_rows_only_when_shortened(
    n, q, dropped
):
    h = study_horizon(_dger(**_DROP_DECK), n, q)
    assert all(h.drops_record(POST_STUDY_YEAR, m) is dropped for m in range(1, 13))


@pytest.mark.parametrize("q", [None, 60])
def test_drops_record_drops_nothing_on_the_decks_horizon(q):
    h = study_horizon(_dger(**_DROP_DECK), None, q)
    assert not any(
        h.drops_record(*h.year_month(s)) for s in range(-12, h.total_stages + 30)
    )
    assert not any(h.drops_record(POST_STUDY_YEAR, m) for m in range(1, 13))


def test_post_study_months_zero_is_not_the_decks_value():
    h = study_horizon(_dger(num_anos_pos=3), post_study_months=0)
    assert h.pos_months == 0
    assert h.deck_pos_months == 36
    h = study_horizon(_dger(num_anos_pos=None))
    assert h.pos_months == h.deck_pos_months == 0


def test_build_stage_dates_wraps_year():
    dates = build_stage_dates(2024, 11, 4)
    assert dates == [
        date(2024, 11, 1),
        date(2024, 12, 1),
        date(2025, 1, 1),
        date(2025, 2, 1),
    ]


def test_stage_dates_for_matches_horizon_length():
    h = study_horizon(_dger())
    dates = stage_dates_for(h)
    assert len(dates) == h.total_stages
    assert dates[0] == date(2024, 9, 1)


def test_seasonal_step_function_forward_fills_and_clears_on_big_m():
    h = study_horizon(_dger(num_anos_pos=0))  # study-only, 28 stages
    # value 100 from Sept-2024 (stage 0); big-M at Jan-2025 (stage 4) clears it.
    recs = [(2024, 9, 100.0), (2025, 1, BIG_M)]
    out = seasonal_step_function(recs, lambda v: v, seasonalize=False, horizon=h)
    assert out[0] == 100.0
    assert out[3] == 100.0  # forward-filled through Dec-2024
    assert 4 not in out  # big-M cleared the fill from Jan-2025 on


def test_seasonal_step_function_freeze_vs_seasonal_post_study():
    h = study_horizon(_dger())  # study_months 28, total 64
    recs = [(2024, 9, 10.0), (2025, 1, 50.0)]  # 10 then 50 from Jan onward
    frozen = seasonal_step_function(recs, lambda v: v, seasonalize=False, horizon=h)
    seasonal = seasonal_step_function(recs, lambda v: v, seasonalize=True, horizon=h)
    # freeze: every post-study stage holds the last study stage's value
    assert frozen[h.study_months - 1] == 50.0
    assert all(frozen[s] == 50.0 for s in range(h.study_months, h.total_stages))
    # seasonal: post-study repeats the last study year's monthly pattern (all 50)
    assert all(seasonal[s] == 50.0 for s in range(h.study_months, h.total_stages))


def test_seasonal_step_function_empty_recs():
    h = study_horizon(_dger())
    assert seasonal_step_function([], lambda v: v, seasonalize=False, horizon=h) == {}


def test_seasonal_step_function_pre_holds_until_first_study_record():
    # Jan-start, 1 study year, no post-study. PRE steps Mar=100, Nov=200 over a
    # repeating year: December (the month before the start) is in force at 200.
    h = study_horizon(_dger(start_month=1, num_anos=1, num_anos_pos=0))
    out = seasonal_step_function(
        [(2024, 6, 300.0)],
        lambda v: v,
        seasonalize=False,
        horizon=h,
        pre_recs=[(3, 100.0), (11, 200.0)],
    )
    assert [out[s] for s in range(5)] == [200.0] * 5
    assert all(out[s] == 300.0 for s in range(5, 12))


def test_seasonal_step_function_pos_steps_wrap_and_replace_freeze():
    # Jan-start, 1 study year, 2 post-study years. POS Jun=500, Dec=100: every
    # post-study June-November is 500 and December-May wraps to 100, instead of
    # freezing the last study value (300).
    h = study_horizon(_dger(start_month=1, num_anos=1, num_anos_pos=2))
    out = seasonal_step_function(
        [(2024, 1, 300.0)],
        lambda v: v,
        seasonalize=False,
        horizon=h,
        pos_recs=[(6, 500.0), (12, 100.0)],
    )
    expected = [100.0] * 5 + [500.0] * 6 + [100.0]
    assert [out[s] for s in range(12, 36)] == expected * 2


def test_seasonal_step_function_big_m_steps_clear_their_months():
    h = study_horizon(_dger(start_month=1, num_anos=1, num_anos_pos=1))
    out = seasonal_step_function(
        [],
        lambda v: v,
        seasonalize=False,
        horizon=h,
        pre_recs=[(1, BIG_M)],
        pos_recs=[(1, 40.0), (7, BIG_M)],
    )
    assert all(s not in out for s in range(12))
    assert [s for s in range(12, 24) if s in out] == list(range(12, 18))


def test_seasonal_step_function_a_later_record_for_the_same_month_wins():
    h = study_horizon(_dger(num_anos_pos=0))
    recs = [(2024, 10, 300.0), (2024, 10, 200.0)]
    out = seasonal_step_function(recs, lambda v: v, seasonalize=False, horizon=h)
    assert out[1] == 200.0


def test_seasonal_step_function_the_latest_record_before_the_study_holds():
    h = study_horizon(_dger(num_anos_pos=0))  # study starts Sept-2024
    recs = [(2024, 7, 300.0), (2024, 8, 200.0)]
    out = seasonal_step_function(recs, lambda v: v, seasonalize=False, horizon=h)
    assert out[0] == 200.0


_JAN_DECK = {"start_month": 1, "num_anos": 3, "num_anos_pos": 1}  # D = 36
_DISTINCT_CHANGEPOINTS = [(2024 + s // 12, s % 12 + 1, 100.0 + s) for s in range(36)]
_POS_999 = [(month, 999.0) for month in range(1, 13)]


@pytest.mark.parametrize("seasonalize", [True, False])
@pytest.mark.parametrize("n", [20, 35])
def test_seasonal_step_function_shortened_ignores_pos(n, seasonalize):
    h = study_horizon(_dger(**_JAN_DECK), study_months=n)
    out = seasonal_step_function(
        _DISTINCT_CHANGEPOINTS,
        lambda v: v,
        seasonalize=seasonalize,
        horizon=h,
        pos_recs=_POS_999,
    )
    assert [out[s] for s in range(n)] == [100.0 + s for s in range(n)]
    for t in range(n, h.total_stages):
        source = n - 12 + (t - n) % 12 if seasonalize else n - 1
        assert out[t] == 100.0 + source
    assert 999.0 not in out.values()


@pytest.mark.parametrize("seasonalize", [True, False])
def test_seasonal_step_function_at_deck_months_keeps_pos(seasonalize):
    h = study_horizon(_dger(**_JAN_DECK), study_months=36)
    out = seasonal_step_function(
        _DISTINCT_CHANGEPOINTS,
        lambda v: v,
        seasonalize=seasonalize,
        horizon=h,
        pos_recs=_POS_999,
    )
    assert [out[s] for s in range(36)] == [100.0 + s for s in range(36)]
    assert [out[t] for t in range(36, 48)] == [999.0] * 12


@pytest.mark.parametrize(
    "seasonalize,expected", [(True, list(range(36, 42))), (False, [])]
)
def test_seasonal_step_function_cleared_source_stage_leaves_post_study_empty(
    seasonalize, expected
):
    h = study_horizon(_dger(**_JAN_DECK))
    recs = [(2024, 1, 10.0), (2026, 7, BIG_M)]  # cleared from stage 30 on
    out = seasonal_step_function(recs, lambda v: v, seasonalize=seasonalize, horizon=h)
    assert [t for t in out if t >= 36] == expected


def test_seasonal_step_function_window_before_stage_zero_leaves_post_study_empty():
    h = study_horizon(_dger(start_month=12, num_anos=1, num_anos_pos=1))  # D = 1
    out = seasonal_step_function(
        [(2024, 12, 7.0)], lambda v: v, seasonalize=True, horizon=h
    )
    assert out == {0: 7.0, 12: 7.0}
