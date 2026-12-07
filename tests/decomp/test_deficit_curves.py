"""Tests for the DECOMP ``CD`` deficit-curve reader and its depths in MW."""

from __future__ import annotations

import dataclasses
from datetime import date
from typing import TYPE_CHECKING, cast

import pandas as pd
import pytest
from idecomp.decomp import Dadger

from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.decomp.converters.network import (
    DecompDeficitCurves,
    bus_deficit_curves,
    convert_bus_deficit_overrides,
    deficit_curves,
)
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.temporal import OperativeStage, build_operative_calendar
from tests.decomp.test_network_load import _calendar_rv3, _StubDadger

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

_BLOCKS = 3
_NAN = float("nan")


def _per_block(value: float | tuple[float, ...]) -> tuple[float, ...]:
    return value if isinstance(value, tuple) else (value,) * _BLOCKS


def _cd_rows(
    codes: Sequence[int],
    *,
    curve: int = 1,
    stage: int = 1,
    limit: float | tuple[float, ...] = 100.0,
    cost: float | tuple[float, ...] = 8291.25,
) -> list[dict[str, object]]:
    limits, costs = _per_block(limit), _per_block(cost)
    return [
        {
            "codigo_curva": curve,
            "codigo_submercado": code,
            "estagio": stage,
            "nome_curva": f"{curve}PDEF",
            **{f"custo_{k}": costs[k - 1] for k in range(1, _BLOCKS + 1)},
            **{f"limite_superior_{k}": limits[k - 1] for k in range(1, _BLOCKS + 1)},
        }
        for code in codes
    ]


def _dadger(*rows: list[dict[str, object]]) -> _StubDadger:
    return _StubDadger(cd=pd.DataFrame([row for group in rows for row in group]))


def _id_map(*codes: int) -> DecompIdMap:
    return DecompIdMap(bus_codes=codes, bus_names=tuple(str(code) for code in codes))


def _stub_codes(dadger: _StubDadger) -> tuple[int, ...]:
    cd = dadger.cd(df=True)
    return () if cd is None else tuple(sorted(set(cd["codigo_submercado"])))


def _loads(
    id_map: DecompIdMap, code: int, *stage_loads: tuple[float, ...]
) -> dict[tuple[int, int], tuple[float, ...]]:
    return {(id_map.bus_id(code), t): load for t, load in enumerate(stage_loads)}


def _read(
    dadger: _StubDadger,
    calendar: Sequence[OperativeStage],
    *,
    dp_loads: Mapping[tuple[int, int], Sequence[float]] | None = None,
    id_map: DecompIdMap | None = None,
) -> DecompDeficitCurves:
    return deficit_curves(
        cast("Dadger", dadger),
        calendar,
        {} if dp_loads is None else dp_loads,
        _id_map(*_stub_codes(dadger)) if id_map is None else id_map,
    )


def test_each_curve_is_a_deficit_step_and_the_last_limit_is_open() -> None:
    dadger = _dadger(
        _cd_rows((1, 2), curve=1, limit=1.0, cost=4145.63),
        _cd_rows((1, 2), curve=2, limit=100.0, cost=8291.25),
    )

    curves = _read(dadger, _calendar_rv3())

    assert [s.code for s in curves.subsystems] == [1, 2]
    for subsystem in curves.subsystems:
        assert subsystem.costs == (4145.63, 8291.25)
        assert len(subsystem.limits) == 3
        for stage_limits in subsystem.limits:
            assert stage_limits == ((1.0, None),) * _BLOCKS
    assert curves.max_cost == 8291.25


def test_a_later_record_changes_the_limit_from_its_stage_on() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, stage=1, limit=(1.0, 2.0, 3.0), cost=1000.0),
        _cd_rows((1,), curve=1, stage=3, limit=5.0, cost=1000.0),
        _cd_rows((1,), curve=2, stage=1, cost=2000.0),
    )

    (subsystem,) = _read(dadger, _calendar_rv3()).subsystems

    assert subsystem.limits[0][1][0] == 2.0
    assert subsystem.limits[1][2][0] == 3.0
    assert subsystem.limits[2][0][0] == 5.0


def test_a_curve_priced_differently_across_stages_is_refused() -> None:
    dadger = _dadger(
        _cd_rows((1,), stage=1, cost=4145.63),
        _cd_rows((1,), stage=3, cost=5000.0),
    )

    with pytest.raises(UnsupportedSourceError) as raised:
        _read(dadger, _calendar_rv3())

    assert (raised.value.path, raised.value.field) == ("dadger.rvN", "CD custo")
    assert "curve 1 of subsystem 1" in str(raised.value)
    assert "(4145.63, 5000)" in str(raised.value)


def test_a_curve_priced_differently_across_blocks_is_refused() -> None:
    dadger = _dadger(_cd_rows((2,), cost=(100.0, 100.0, 150.0)))

    with pytest.raises(
        UnsupportedSourceError, match=r"curve 1 of subsystem 2.*\(100, 150\)"
    ):
        _read(dadger, _calendar_rv3())


def test_a_curve_first_declared_after_stage_one_is_refused() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, stage=1, limit=5.0),
        _cd_rows((1,), curve=2, stage=2),
    )

    with pytest.raises(UnsupportedSourceError) as raised:
        _read(dadger, _calendar_rv3())

    assert (raised.value.path, raised.value.field) == ("dadger.rvN", "CD estagio")
    assert "curve 2 of subsystem 1 at stage 2" in str(raised.value)
    assert "not converted yet" in str(raised.value)


def test_a_subsystem_whose_only_curve_starts_late_is_refused() -> None:
    dadger = _dadger(_cd_rows((1,), stage=3))

    with pytest.raises(
        UnsupportedSourceError, match=r"curve 1 of subsystem 1 at stage 3"
    ) as raised:
        _read(dadger, _calendar_rv3())

    assert (raised.value.path, raised.value.field) == ("dadger.rvN", "CD estagio")


def test_limits_adding_up_to_less_than_the_whole_load_are_refused() -> None:
    dadger = _dadger(_cd_rows((1,), limit=50.0))

    with pytest.raises(UnsupportedSourceError) as raised:
        _read(dadger, _calendar_rv3())

    assert (raised.value.path, raised.value.field) == (
        "dadger.rvN",
        "CD limite_superior",
    )
    assert "add up to 50 % of the load at stage 1, load block 1" in str(raised.value)
    assert "not converted yet" in str(raised.value)


@pytest.mark.parametrize(
    ("first", "second"), [(1.0, 100.0), (40.0, 60.0)], ids=["1+100", "40+60"]
)
def test_limits_reaching_the_whole_load_leave_the_last_one_open(
    first: float, second: float
) -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, limit=first, cost=1000.0),
        _cd_rows((1,), curve=2, limit=second, cost=2000.0),
    )

    (subsystem,) = _read(dadger, _calendar_rv3()).subsystems

    assert subsystem.limits == (((first, None),) * _BLOCKS,) * 3


def test_decimal_limits_adding_up_to_the_whole_load_are_not_refused() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, limit=0.1, cost=1000.0),
        _cd_rows((1,), curve=2, limit=35.3, cost=2000.0),
        _cd_rows((1,), curve=3, limit=64.6, cost=3000.0),
    )

    (subsystem,) = _read(dadger, _calendar_rv3()).subsystems

    assert subsystem.limits == (((0.1, 35.3, None),) * _BLOCKS,) * 3


def test_a_shortfall_of_one_decimal_in_the_limits_is_still_refused() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, limit=0.1, cost=1000.0),
        _cd_rows((1,), curve=2, limit=35.3, cost=2000.0),
        _cd_rows((1,), curve=3, limit=64.5, cost=3000.0),
    )

    with pytest.raises(UnsupportedSourceError, match=r"add up to 99\.9 % of the load"):
        _read(dadger, _calendar_rv3())


def test_a_refused_cell_is_named_by_its_stage_and_load_block() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, stage=1, limit=40.0, cost=1000.0),
        _cd_rows((1,), curve=1, stage=3, limit=(40.0, 30.0, 40.0), cost=1000.0),
        _cd_rows((1,), curve=2, stage=1, limit=60.0, cost=2000.0),
    )

    with pytest.raises(
        UnsupportedSourceError,
        match=r"add up to 90 % of the load at stage 3, load block 2\.",
    ):
        _read(dadger, _calendar_rv3())


def test_each_curve_may_have_its_own_cost() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, limit=5.0, cost=1000.0),
        _cd_rows((1,), curve=2, limit=100.0, cost=2000.0),
    )

    (subsystem,) = _read(dadger, _calendar_rv3()).subsystems

    assert subsystem.costs == (1000.0, 2000.0)


def test_one_full_depth_curve_per_subsystem_has_an_open_limit() -> None:
    dadger = _dadger(_cd_rows((1, 2, 3, 4), cost=8291.25))

    curves = _read(dadger, _calendar_rv3())

    assert len(curves.subsystems) == 4
    for subsystem in curves.subsystems:
        assert subsystem.costs == (8291.25,)
        assert all(block == (None,) for stage in subsystem.limits for block in stage)
    assert curves.max_cost == 8291.25


def test_subsystems_and_curves_come_back_in_ascending_code_order() -> None:
    dadger = _dadger(
        _cd_rows((3, 1), curve=2, cost=2000.0),
        _cd_rows((3, 1), curve=1, limit=10.0, cost=1000.0),
    )

    curves = _read(dadger, _calendar_rv3())

    assert [s.code for s in curves.subsystems] == [1, 3]
    assert all(s.costs == (1000.0, 2000.0) for s in curves.subsystems)
    assert all(s.limits[0][0] == (10.0, None) for s in curves.subsystems)


def test_max_cost_is_the_highest_cost_over_every_curve_of_every_subsystem() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, limit=5.0, cost=1000.0),
        _cd_rows((1,), curve=2, cost=2000.0),
        _cd_rows((2,), cost=3000.0),
    )

    assert _read(dadger, _calendar_rv3()).max_cost == 3000.0


def test_pairs_are_read_through_each_stages_own_block_count() -> None:
    calendar = build_operative_calendar(
        date(2026, 7, 18), [[60.0, 108.0]] * 2 + [[300.0, 444.0]]
    )
    dadger = _dadger(
        _cd_rows((1,), curve=1, limit=(1.0, 2.0, 3.0), cost=(1000.0, 1000.0, 9.0)),
        _cd_rows((1,), curve=2, cost=2000.0),
    )

    (subsystem,) = _read(dadger, calendar).subsystems

    assert subsystem.costs == (1000.0, 2000.0)
    assert subsystem.limits == (((1.0, None), (2.0, None)),) * 3


def test_the_result_is_frozen_and_hashable() -> None:
    curves = _read(_dadger(_cd_rows((1,))), _calendar_rv3())

    with pytest.raises(dataclasses.FrozenInstanceError):
        curves.max_cost = 0.0  # ty: ignore[invalid-assignment] frozen on purpose
    assert hash(curves) == hash(_read(_dadger(_cd_rows((1,))), _calendar_rv3()))


@pytest.mark.parametrize(
    ("rows", "field", "fragment"),
    [
        (
            [_cd_rows((1,), stage=1), _cd_rows((1,), stage=9)],
            "CD estagio",
            "1 of subsystem 1 a record at stage 9, outside the study's stages 1 to 3.",
        ),
        (
            [_cd_rows((1,), cost=(8291.25, _NAN, 8291.25))],
            "CD custo",
            "1 of subsystem 1 no cost for load block 2 of stage 1; the "
            "record in effect must give a cost and a limit for each load block "
            "of the stage.",
        ),
        (
            [_cd_rows((1,), limit=(100.0, 100.0, _NAN))],
            "CD limite_superior",
            "1 of subsystem 1 no limit for load block 3 of stage 1;",
        ),
        (
            [_cd_rows((1,), cost=_NAN)],
            "CD custo",
            "1 of subsystem 1 no cost for load block 1 of stage 1;",
        ),
        (
            [_cd_rows((1,), cost=0.0)],
            "CD custo",
            "1 of subsystem 1 a cost of 0.00; every deficit cost must be above 0.",
        ),
        (
            [
                _cd_rows((1,), curve=1, limit=50.0, cost=8291.25),
                _cd_rows((1,), curve=2, limit=100.0, cost=4145.63),
            ],
            "CD custo",
            "2 of subsystem 1 a cost of 4145.63, not above the 8291.25 of "
            "curve 1; costs must increase from curve to curve.",
        ),
        (
            [
                _cd_rows((1,), curve=1, limit=-1.0, cost=4145.63),
                _cd_rows((1,), curve=2, limit=100.0, cost=8291.25),
            ],
            "CD limite_superior",
            "1 of subsystem 1 a limit of -1 % at stage 1, load block 1; "
            "it must be a number of 0 or more.",
        ),
        (
            [
                _cd_rows((1,), curve=1, limit=(50.0, float("inf"), 50.0), cost=4145.63),
                _cd_rows((1,), curve=2, limit=100.0, cost=8291.25),
            ],
            "CD limite_superior",
            "1 of subsystem 1 a limit of inf % at stage 1, load block 2; "
            "it must be a number of 0 or more.",
        ),
    ],
    ids=[
        "stage-outside-the-calendar",
        "blank-cost-before-the-differing-costs-rule",
        "blank-limit",
        "subsystem-without-a-cost",
        "cost-not-positive",
        "costs-not-increasing",
        "negative-limit",
        "limit-not-finite",
    ],
)
def test_a_malformed_cd_curve_is_refused_as_a_field_error(
    rows: list[list[dict[str, object]]], field: str, fragment: str
) -> None:
    with pytest.raises(FieldParseError) as raised:
        _read(_dadger(*rows), _calendar_rv3())

    assert (raised.value.path, raised.value.field) == ("dadger.rvN", field)
    assert f"dadger.rvN gives CD deficit curve {fragment}" in str(raised.value)


def test_costs_are_refused_before_limits() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, limit=-1.0, cost=4145.63),
        _cd_rows((1,), curve=2, limit=100.0, cost=4145.63),
    )

    with pytest.raises(FieldParseError) as raised:
        _read(dadger, _calendar_rv3())

    assert raised.value.field == "CD custo"


def test_a_malformed_curve_is_refused_before_the_limit_sum() -> None:
    dadger = _dadger(_cd_rows((1,), limit=50.0, cost=0.0))

    with pytest.raises(FieldParseError) as raised:
        _read(dadger, _calendar_rv3())

    assert raised.value.field == "CD custo"


def test_a_malformed_limit_is_refused_before_an_earlier_short_sum() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, stage=1, limit=10.0, cost=1000.0),
        _cd_rows((1,), curve=1, stage=3, limit=-1.0, cost=1000.0),
        _cd_rows((1,), curve=2, stage=1, limit=50.0, cost=2000.0),
    )

    with pytest.raises(FieldParseError, match=r"stage 3, load block 1"):
        _read(dadger, _calendar_rv3())


def test_a_stage_outside_the_calendar_is_refused_before_a_late_curve() -> None:
    dadger = _dadger(_cd_rows((1,), stage=9))

    with pytest.raises(FieldParseError) as raised:
        _read(dadger, _calendar_rv3())

    assert raised.value.field == "CD estagio"


def test_a_late_curve_is_refused_before_a_blank_pair_of_another_curve() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, limit=5.0, cost=(1000.0, _NAN, 1000.0)),
        _cd_rows((1,), curve=2, stage=2, cost=2000.0),
    )

    with pytest.raises(UnsupportedSourceError, match=r"curve 2 of subsystem 1"):
        _read(dadger, _calendar_rv3())


def test_a_blank_pair_in_a_superseded_record_is_not_read() -> None:
    dadger = _dadger(
        _cd_rows((1,), stage=1, cost=(8291.25, _NAN, 8291.25)),
        _cd_rows((1,), stage=1),
    )

    (subsystem,) = _read(dadger, _calendar_rv3()).subsystems

    assert subsystem.costs == (8291.25,)


@pytest.mark.parametrize(
    ("missing", "field", "what"),
    [
        ("custo_3", "CD custo", "cost"),
        ("limite_superior_3", "CD limite_superior", "limit"),
    ],
    ids=["cost-column", "limit-column"],
)
def test_a_pair_no_record_of_the_deck_is_wide_enough_for_is_refused_as_blank(
    missing: str, field: str, what: str
) -> None:
    rows = _cd_rows((1,))
    for row in rows:
        del row[missing]

    with pytest.raises(FieldParseError) as raised:
        _read(_dadger(rows), _calendar_rv3())

    assert (raised.value.path, raised.value.field) == ("dadger.rvN", field)
    assert f"no {what} for load block 3 of stage 1" in str(raised.value)


_CD_MID = "CD   1    1   1PDEF      1    100.   7810.62        7810.62 100.   7810.62"


def test_a_blank_cd_limit_read_from_the_deck_is_refused_as_a_field_error(
    tmp_path: Path,
) -> None:
    path = tmp_path / "dadger.rv0"
    path.write_text(_CD_MID + "\n", encoding="latin-1")
    dadger = _StubDadger(cd=Dadger.read(str(path)).cd(df=True))

    with pytest.raises(FieldParseError) as raised:
        _read(dadger, _calendar_rv3())

    assert (raised.value.path, raised.value.field) == (
        "dadger.rvN",
        "CD limite_superior",
    )
    assert "no limit for load block 2 of stage 1" in str(raised.value)


def test_a_subsystem_whose_records_name_no_curve_is_refused_by_the_limit_sum() -> None:
    rows = _cd_rows((1,))
    rows[0]["codigo_curva"] = None

    with pytest.raises(UnsupportedSourceError, match=r"add up to 0 %"):
        _read(_dadger(rows), _calendar_rv3())


_ZERO = (0.0, 0.0, 0.0)


def test_a_loaded_subsystem_without_a_cd_curve_is_refused() -> None:
    id_map = _id_map(1, 2, 3, 11)
    loads = _loads(id_map, 3, _ZERO, (100.0, 0.0, 0.0), _ZERO)

    with pytest.raises(UnsupportedSourceError) as raised:
        _read(_dadger(_cd_rows((1, 2))), _calendar_rv3(), dp_loads=loads, id_map=id_map)

    assert (raised.value.path, raised.value.field) == (
        "dadger.rvN",
        "CD codigo_submercado",
    )
    assert "subsystem 3 a DP load at stage 2" in str(raised.value)
    assert "not converted yet" in str(raised.value)


def test_the_lowest_code_loaded_subsystem_without_a_cd_curve_is_named() -> None:
    id_map = _id_map(1, 2, 3, 11)
    loads = _loads(id_map, 11, (5.0, 0.0, 0.0)) | _loads(
        id_map, 3, _ZERO, _ZERO, (7.0,) * 3
    )

    with pytest.raises(UnsupportedSourceError) as raised:
        _read(_dadger(_cd_rows((1, 2))), _calendar_rv3(), dp_loads=loads, id_map=id_map)

    assert "subsystem 3 a DP load at stage 3" in str(raised.value)


def test_a_deck_without_cd_curves_names_its_loaded_subsystem() -> None:
    id_map = _id_map(1, 2, 3, 11)
    loads = _loads(id_map, 1, (100.0, 0.0, 0.0)) | _loads(id_map, 11, (5.0, 0.0, 0.0))

    with pytest.raises(UnsupportedSourceError) as raised:
        _read(_StubDadger(), _calendar_rv3(), dp_loads=loads, id_map=id_map)

    assert (raised.value.path, raised.value.field) == (
        "dadger.rvN",
        "CD codigo_submercado",
    )
    assert "subsystem 1 a DP load at stage 1" in str(raised.value)
    assert "not converted yet" in str(raised.value)


@pytest.mark.parametrize("zero_loads", [True, False], ids=["zero-loads", "no-loads"])
def test_a_deck_without_cd_curves_is_refused(zero_loads: bool) -> None:
    id_map = _id_map(1, 2, 3, 11)
    loads = (
        {(bus, t): _ZERO for bus in range(len(id_map.bus_codes)) for t in range(3)}
        if zero_loads
        else {}
    )

    with pytest.raises(UnsupportedSourceError) as raised:
        _read(_StubDadger(), _calendar_rv3(), dp_loads=loads, id_map=id_map)

    assert (raised.value.path, raised.value.field) == (
        "dadger.rvN",
        "CD codigo_submercado",
    )
    assert "gives no subsystem a CD deficit curve" in str(raised.value)
    assert "not converted yet" in str(raised.value)


def test_the_empty_cd_frame_idecomp_returns_is_a_deck_without_cd_curves() -> None:
    id_map = _id_map(1, 2, 3, 11)
    loads = _loads(id_map, 1, (100.0, 0.0, 0.0))

    with pytest.raises(UnsupportedSourceError) as raised:
        _read(
            _StubDadger(cd=pd.DataFrame()),
            _calendar_rv3(),
            dp_loads=loads,
            id_map=id_map,
        )

    assert (raised.value.path, raised.value.field) == (
        "dadger.rvN",
        "CD codigo_submercado",
    )
    assert "subsystem 1 a DP load at stage 1" in str(raised.value)


def test_a_subsystem_without_a_cd_curve_and_without_load_is_fictitious() -> None:
    id_map = _id_map(1, 2, 3, 11)
    loads = (
        _loads(id_map, 1, (100.0, 0.0, 0.0))
        | _loads(id_map, 2, _ZERO, _ZERO, _ZERO)
        | _loads(id_map, 11, _ZERO, _ZERO, _ZERO)
    )

    curves = _read(
        _dadger(_cd_rows((1, 2))), _calendar_rv3(), dp_loads=loads, id_map=id_map
    )

    assert [s.code for s in curves.subsystems] == [1, 2]
    assert curves.max_cost == 8291.25


def test_a_malformed_cd_curve_is_refused_before_a_loaded_subsystem_without_one() -> (
    None
):
    id_map = _id_map(1, 3)
    loads = _loads(id_map, 3, (100.0, 0.0, 0.0))

    with pytest.raises(FieldParseError) as raised:
        _read(
            _dadger(_cd_rows((1,), cost=0.0)),
            _calendar_rv3(),
            dp_loads=loads,
            id_map=id_map,
        )

    assert raised.value.field == "CD custo"


def _calendar(*block_counts: int) -> list[OperativeStage]:
    return [
        OperativeStage(
            index=t,
            start_date=date(2026, 7, 1),
            end_date=date(2026, 7, 2),
            season_id=6,
            block_hours=(1.0,) * blocks,
        )
        for t, blocks in enumerate(block_counts)
    ]


def _two_curves(*codes: int) -> _StubDadger:
    return _dadger(
        _cd_rows(codes, curve=1, limit=25.0, cost=1000.0),
        _cd_rows(codes, curve=2, limit=100.0, cost=2000.0),
    )


def test_each_deficit_step_is_as_deep_as_its_limit_times_the_load() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, limit=20.0, cost=1000.0),
        _cd_rows((1,), curve=2, limit=30.0, cost=2000.0),
        _cd_rows((1,), curve=3, limit=100.0, cost=3000.0),
    )
    calendar = _calendar(1)
    id_map = _id_map(1)
    dp_loads = {(0, 0): (1000.0,)}

    (bus,) = bus_deficit_curves(
        _read(dadger, calendar, id_map=id_map), dp_loads, id_map, calendar
    )

    assert bus.bus_id == 0
    assert bus.costs == (1000.0, 2000.0, 3000.0)
    assert bus.depths_mw == (((200.0, 300.0, None),),)


def test_the_override_table_follows_each_stages_own_block_count() -> None:
    calendar = _calendar(3, 2)
    id_map = _id_map(1, 2)
    dp_loads = {
        (0, 0): (1000.0, 2000.0, 4000.0),
        (0, 1): (800.0, 1600.0),
        (1, 0): (400.0, 800.0, 1600.0),
        (1, 1): (200.0, 400.0),
    }

    table = convert_bus_deficit_overrides(
        _read(_two_curves(1, 2), calendar, id_map=id_map), dp_loads, id_map, calendar
    )

    assert table is not None
    rows = table.to_pylist()
    assert len(rows) == 2 * (3 + 2) * 2
    assert {row["block_id"] for row in rows if row["stage_id"] == 1} == {0, 1}
    assert max(row["stage_id"] for row in rows) < len(calendar)
    assert [row["depth_mw"] for row in rows] == [
        *(250.0, None, 500.0, None, 1000.0, None, 200.0, None, 400.0, None),
        *(100.0, None, 200.0, None, 400.0, None, 50.0, None, 100.0, None),
    ]


def test_no_override_table_when_no_bus_has_two_curves() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, limit=100.0),
        _cd_rows((9,), curve=1, limit=25.0, cost=1000.0),
        _cd_rows((9,), curve=2, limit=100.0, cost=2000.0),
    )
    calendar = _calendar(3)
    id_map = _id_map(1)
    curves = _read(dadger, calendar, id_map=id_map)

    assert [s.code for s in curves.subsystems] == [1, 9]
    buses = bus_deficit_curves(curves, {}, id_map, calendar)
    assert [bus.bus_id for bus in buses] == [0]
    assert convert_bus_deficit_overrides(curves, {}, id_map, calendar) is None


def test_a_stage_without_a_dp_load_has_zero_depth() -> None:
    calendar = _calendar_rv3()
    id_map = _id_map(1)
    dp_loads = {(0, 1): (1000.0, 2000.0, 4000.0)}

    table = convert_bus_deficit_overrides(
        _read(_two_curves(1), calendar, id_map=id_map), dp_loads, id_map, calendar
    )

    assert table is not None
    first_curve = [row for row in table.to_pylist() if row["segment_index"] == 0]
    assert [row["depth_mw"] for row in first_curve if row["stage_id"] == 0] == [0.0] * 3
    assert [row["depth_mw"] for row in first_curve if row["stage_id"] == 1] == [
        250.0,
        500.0,
        1000.0,
    ]


def test_depth_is_a_share_of_the_dp_only_load() -> None:
    dadger = _dadger(
        _cd_rows((1,), curve=1, limit=1.0, cost=1000.0),
        _cd_rows((1,), curve=2, limit=100.0, cost=2000.0),
    )
    calendar = _calendar_rv3()
    id_map = _id_map(1)
    dp_loads = {(0, 0): (51259.0, 51387.0, 42510.0)}

    (bus,) = bus_deficit_curves(
        _read(dadger, calendar, id_map=id_map), dp_loads, id_map, calendar
    )

    assert [cell[0] for cell in bus.depths_mw[0]] == pytest.approx(
        [512.59, 513.87, 425.10]
    )
    assert bus.depths_mw[0][0][1] is None


def test_a_dp_load_shorter_than_the_stage_block_count_is_an_internal_error() -> None:
    calendar = _calendar(3)
    id_map = _id_map(1)

    with pytest.raises(IndexError):
        bus_deficit_curves(
            _read(_two_curves(1), calendar, id_map=id_map),
            {(0, 0): (1000.0, 2000.0)},
            id_map,
            calendar,
        )
