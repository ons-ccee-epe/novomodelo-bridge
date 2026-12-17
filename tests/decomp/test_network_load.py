"""Tests for the DECOMP bus and load converters."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from idecomp.decomp import Dadger

from novomodelo_bridge.core.errors import UnsupportedSourceError
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.converters.network import (
    DecompDeficitCurves,
    SubsystemDeficitCurve,
    bus_deficit_curves,
    convert_buses,
    convert_lines,
    deficit_curves,
    fictitious_bus_ids,
)
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.load import (
    convert_load_factors,
    convert_load_stats,
    dp_block_loads,
)
from novomodelo_bridge.decomp.temporal import OperativeStage, build_operative_calendar
from tests.conftest import make_decomp_case

_ID_MAP = DecompIdMap(
    bus_codes=(1, 2, 3, 4, 11),
    bus_names=("SE", "S", "NE", "N", "FC"),
)


def _calendar_rv3():
    hours = [[15.0, 64.0, 89.0]] * 2 + [[63.0, 280.0, 401.0]]
    return build_operative_calendar(date(2026, 7, 18), hours)


def _single_stage_calendar(start_date: date) -> list[OperativeStage]:
    """A minimal one-stage calendar carrying only *start_date* — for tests
    that assert on ``operational_start_date`` without needing a real
    DECOMP-shaped (weekly + aggregated-month) calendar."""
    return [
        OperativeStage(
            index=0,
            start_date=start_date,
            end_date=start_date,
            season_id=start_date.month - 1,
            block_hours=(1.0,),
        )
    ]


class _StubDadger:
    """Minimal Dadger stand-in carrying sb/cd/dp/ia DataFrames and empty uh/ct."""

    def __init__(
        self,
        sb: pd.DataFrame | None = None,
        cd: pd.DataFrame | None = None,
        dp: pd.DataFrame | None = None,
        ia: pd.DataFrame | None = None,
    ) -> None:
        self._sb, self._cd, self._dp, self._ia = sb, cd, dp, ia

    def sb(self, df: bool = False) -> pd.DataFrame | None:
        return self._sb

    def cd(self, df: bool = False) -> pd.DataFrame | None:
        return self._cd

    def dp(self, df: bool = False) -> pd.DataFrame | None:
        return self._dp

    def ia(self, df: bool = False) -> pd.DataFrame | None:
        return self._ia

    def uh(self, df: bool = False) -> None:
        return None

    def ct(self, df: bool = False) -> None:
        return None


def _cd_frame(
    cost: float = 7810.62,
    limit: float = 100.0,
    codes: tuple[int, ...] = (1, 2, 3, 4),
    curve: int = 1,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "codigo_curva": curve,
                "codigo_submercado": code,
                "estagio": 1,
                "nome_curva": "1PDEF",
                "custo_1": cost,
                "custo_2": cost,
                "custo_3": cost,
                "limite_superior_1": limit,
                "limite_superior_2": limit,
                "limite_superior_3": limit,
            }
            for code in codes
        ]
    )


def _dp_frame(calendar_stages: int = 3) -> pd.DataFrame:
    rows = []
    weekly = {"duracao_1": 15.0, "duracao_2": 64.0, "duracao_3": 89.0}
    monthly = {"duracao_1": 63.0, "duracao_2": 280.0, "duracao_3": 401.0}
    for estagio in range(1, calendar_stages + 1):
        durations = monthly if estagio == calendar_stages else weekly
        for sbm, base in ((1, 40000.0), (2, 15000.0), (11, None)):
            rows.append(
                {
                    "codigo_submercado": sbm,
                    "estagio": estagio,
                    "numero_patamares": 3,
                    "carga_1": None if base is None else base * 1.2,
                    "carga_2": None if base is None else base,
                    "carga_3": None if base is None else base * 0.8,
                    **durations,
                }
            )
    return pd.DataFrame(rows)


def _dp_loads(case: DecompCase) -> dict[tuple[int, int], tuple[float, ...]]:
    return dp_block_loads(case.dadger, _ID_MAP, case.calendar)


_DP_SE = (
    "DP   1    1   3       45000.0      40.0   44000.0      48.0   43000.0      80.0"
)
_DP_S_BLANK_LOADS_1_3 = (
    "DP   1    2   3                    40.0   34000.0      48.0                80.0"
)


def _read_dp(tmp_path: Path, *lines: str) -> Dadger:
    path = tmp_path / "dadger.rv0"
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return Dadger.read(str(path))


class TestDecompIdMap:
    def test_bus_ids_are_the_subsystem_codes_and_the_transhipment_bus_is_6(
        self,
    ) -> None:
        assert _ID_MAP.bus_id(1) == 1
        assert _ID_MAP.bus_id(11) == 11
        assert _ID_MAP.transhipment_bus_id == 6
        assert _ID_MAP.n_buses == 6
        assert _ID_MAP.bus_id_by_name("SE") == 1
        assert _ID_MAP.bus_id_by_name("IV") == 6
        assert _ID_MAP.bus_name(6) == "IV"

    def test_unknown_code_raises(self) -> None:
        with pytest.raises(KeyError, match="99"):
            _ID_MAP.bus_id(99)

    def test_reserved_name_rejected(self) -> None:
        with pytest.raises(UnsupportedSourceError, match="named IV") as raised:
            DecompIdMap.from_dadger(
                _StubDadger(
                    sb=pd.DataFrame(
                        {"codigo_submercado": [1, 2], "nome_submercado": ["SE", "IV"]}
                    )
                )
            )
        assert (raised.value.path, raised.value.field) == (
            "dadger.rvN",
            "SB nome_submercado",
        )


class TestConvertBuses:
    def test_buses_with_and_without_deficit(self) -> None:
        dadger = _StubDadger(cd=_cd_frame())
        case = make_decomp_case(
            Path("unused"),
            dadger=dadger,
            calendar=_single_stage_calendar(date(2024, 8, 31)),
        )
        curves = deficit_curves(case.dadger, case.calendar, {}, _ID_MAP)
        doc = convert_buses(case, _ID_MAP, curves, {})
        buses = doc["buses"]
        assert [b["id"] for b in buses] == [1, 2, 3, 4, 6, 11]
        assert buses[0]["deficit_segments"] == [{"depth_mw": None, "cost": 7810.62}]
        by_name = {b["name"]: b for b in buses}
        assert by_name["IV"]["id"] == 6
        assert "deficit_segments" not in by_name["FC"]
        assert "deficit_segments" not in by_name["IV"]
        assert buses[0]["operational_start_date"] == "2024-08-31"

    def test_two_curves_give_two_segments_with_the_hours_weighted_base_depth(
        self,
    ) -> None:
        cd = pd.concat(
            [
                _cd_frame(cost=4145.63, limit=1.0, codes=(1, 2)),
                _cd_frame(cost=8291.25, limit=100.0, codes=(1, 2), curve=2),
            ],
            ignore_index=True,
        )
        case = make_decomp_case(
            Path("unused"),
            dadger=_StubDadger(cd=cd, dp=_dp_frame()),
            calendar=_calendar_rv3(),
        )
        loads = _dp_loads(case)
        curves = deficit_curves(case.dadger, case.calendar, loads, _ID_MAP)

        buses = convert_buses(case, _ID_MAP, curves, loads)["buses"]

        assert buses[0]["deficit_segments"] == [
            {"depth_mw": pytest.approx(364.0), "cost": 4145.63},
            {"depth_mw": None, "cost": 8291.25},
        ]
        assert buses[1]["deficit_segments"] == [
            {"depth_mw": pytest.approx(136.5), "cost": 4145.63},
            {"depth_mw": None, "cost": 8291.25},
        ]
        assert "deficit_segments" not in buses[4]

    def test_a_zero_load_subsystem_with_a_cd_curve_stays_a_real_bus(self) -> None:
        cd = pd.concat(
            [
                _cd_frame(cost=4145.63, limit=1.0, codes=(1, 2)),
                _cd_frame(cost=8291.25, limit=100.0, codes=(1, 2), curve=2),
            ],
            ignore_index=True,
        )
        case = make_decomp_case(
            Path("unused"),
            dadger=_StubDadger(cd=cd, dp=_dp_frame()),
            calendar=_calendar_rv3(),
        )
        s_bus = _ID_MAP.bus_id(2)
        loads = {
            key: (0.0,) * len(load) if key[0] == s_bus else load
            for key, load in _dp_loads(case).items()
        }
        curves = deficit_curves(case.dadger, case.calendar, loads, _ID_MAP)

        buses = convert_buses(case, _ID_MAP, curves, loads)["buses"]

        assert s_bus not in fictitious_bus_ids(curves, _ID_MAP)
        [s_entry] = [bus for bus in buses if bus["id"] == s_bus]
        assert s_entry["deficit_segments"] == [
            {"depth_mw": 0.0, "cost": 4145.63},
            {"depth_mw": None, "cost": 8291.25},
        ]
        (s_curve,) = (
            curve
            for curve in bus_deficit_curves(curves, loads, _ID_MAP, case.calendar)
            if curve.bus_id == s_bus
        )
        assert all(
            depth == 0.0
            for stage in s_curve.depths_mw
            for depths in stage
            for depth in depths[:-1]
        )


def _curves(*codes: int) -> DecompDeficitCurves:
    return DecompDeficitCurves(
        subsystems=tuple(
            SubsystemDeficitCurve(code=code, costs=(1.0,), limits=(((None,),),))
            for code in codes
        ),
        max_cost=1.0,
    )


class TestFictitiousBusIds:
    def test_fictitious_buses_are_cd_less_subsystems_and_the_transhipment_bus(
        self,
    ) -> None:
        assert fictitious_bus_ids(_curves(1, 2, 3, 4), _ID_MAP) == frozenset({6, 11})

    def test_cd_code_outside_sb_is_ignored(self) -> None:
        curves = _curves(*_ID_MAP.bus_codes, 99)
        assert fictitious_bus_ids(curves, _ID_MAP) == frozenset(
            {_ID_MAP.transhipment_bus_id}
        )

    def test_no_cd_marks_every_bus_fictitious(self) -> None:
        assert fictitious_bus_ids(_curves(), _ID_MAP) == frozenset({1, 2, 3, 4, 6, 11})


class TestConvertLoad:
    def test_stats_cover_every_bus_and_stage(self) -> None:
        case = make_decomp_case(
            Path("unused"), dadger=_StubDadger(dp=_dp_frame()), calendar=_calendar_rv3()
        )
        table = convert_load_stats(case, _ID_MAP, _dp_loads(case))
        df = table.to_pandas()
        assert len(df) == 6 * 3
        assert set(df["std_mw"]) == {0.0}
        # SE stage 0: (48000·15 + 40000·64 + 32000·89)/168
        se = df[(df["bus_id"] == 1) & (df["stage_id"] == 0)]["mean_mw"].iloc[0]
        assert se == pytest.approx((48000 * 15 + 40000 * 64 + 32000 * 89) / 168)
        # FC (NaN cargas) and IV (absent from DP) carry zero load.
        assert set(df[df["bus_id"].isin([6, 11])]["mean_mw"]) == {0.0}

    def test_factors_invariant_and_zero_mean_omission(self) -> None:
        calendar = _calendar_rv3()
        case = make_decomp_case(
            Path("unused"), dadger=_StubDadger(dp=_dp_frame()), calendar=calendar
        )
        doc = convert_load_factors(case, _dp_loads(case))
        entries = doc["load_factors"]
        assert {e["bus_id"] for e in entries} == {1, 2}
        for entry in entries:
            stage = calendar[entry["stage_id"]]
            weighted = sum(
                bf["factor"] * stage.block_hours[bf["block_id"]]
                for bf in entry["block_factors"]
            )
            assert weighted == pytest.approx(stage.total_hours, rel=1e-12)

    def test_a_blank_dp_load_reads_0_mw_at_its_own_patamar(
        self, tmp_path: Path
    ) -> None:
        dadger = _read_dp(tmp_path, _DP_SE, _DP_S_BLANK_LOADS_1_3)
        loads = dp_block_loads(dadger, _ID_MAP, _calendar_rv3())
        assert loads[(2, 0)] == (0.0, 34000.0, 0.0)
        assert loads[(1, 0)] == (45000.0, 44000.0, 43000.0)

    def test_a_dp_load_no_record_gives_reads_0_mw(self, tmp_path: Path) -> None:
        dadger = _read_dp(tmp_path, _DP_S_BLANK_LOADS_1_3)
        loads = dp_block_loads(dadger, _ID_MAP, _calendar_rv3())
        assert loads[(2, 0)] == (0.0, 34000.0, 0.0)

    def test_rejects_block_count_mismatch(self) -> None:
        dp = _dp_frame()
        dp.loc[0, "numero_patamares"] = 2
        case = make_decomp_case(
            Path("unused"), dadger=_StubDadger(dp=dp), calendar=_calendar_rv3()
        )
        with pytest.raises(ValueError, match="blocks"):
            convert_load_stats(case, _ID_MAP, _dp_loads(case))

    def test_rejects_stage_outside_calendar(self) -> None:
        dp = _dp_frame(calendar_stages=4)
        case = make_decomp_case(
            Path("unused"), dadger=_StubDadger(dp=dp), calendar=_calendar_rv3()
        )
        with pytest.raises(ValueError, match="outside the calendar"):
            convert_load_stats(case, _ID_MAP, _dp_loads(case))

    def test_extra_bus_loads_add_to_existing_dp_row(self) -> None:
        """``extra_bus_loads`` on a bus ``DP`` already declares (Itaipu's SE
        bus, for ``carga_ande``) sums element-wise onto the ``DP`` row
        rather than replacing it -- a regression to a plain ``dict.update``
        merge would silently erase SE's declared demand."""
        calendar = _calendar_rv3()
        case = make_decomp_case(
            Path("unused"), dadger=_StubDadger(dp=_dp_frame()), calendar=calendar
        )
        extra = {0: [500.0, 400.0, 300.0], 1: [10.0, 10.0, 10.0], 2: [0.0, 0.0, 0.0]}
        extra_bus_loads = {(1, stage): values for stage, values in extra.items()}

        dp_only = convert_load_stats(case, _ID_MAP, _dp_loads(case)).to_pandas()
        combined = convert_load_stats(
            case, _ID_MAP, _dp_loads(case), extra_bus_loads=extra_bus_loads
        ).to_pandas()

        dp_se = dp_only[dp_only["bus_id"] == 1].set_index("stage_id")["mean_mw"]
        combined_se = combined[combined["bus_id"] == 1].set_index("stage_id")["mean_mw"]
        for stage in calendar:
            expected_extra = (
                sum(
                    v * h
                    for v, h in zip(extra[stage.index], stage.block_hours, strict=True)
                )
                / stage.total_hours
            )
            assert combined_se.loc[stage.index] == pytest.approx(
                dp_se.loc[stage.index] + expected_extra
            )

        # Every other bus's row is untouched by the SE-keyed addition.
        pd.testing.assert_frame_equal(
            combined[combined["bus_id"] != 1].reset_index(drop=True),
            dp_only[dp_only["bus_id"] != 1].reset_index(drop=True),
        )

    def test_extra_bus_loads_insert_for_bus_absent_from_dp(self) -> None:
        """A bus ``DP`` never declares (the ``IV`` transhipment bus) has no
        row to collide with, so ``extra_bus_loads`` is simply inserted --
        the backward-compatible shape for a deck with no colliding demand."""
        calendar = _calendar_rv3()
        case = make_decomp_case(
            Path("unused"), dadger=_StubDadger(dp=_dp_frame()), calendar=calendar
        )
        iv_bus = _ID_MAP.transhipment_bus_id
        extra = {0: [50.0, 40.0, 30.0], 1: [50.0, 40.0, 30.0], 2: [50.0, 40.0, 30.0]}
        extra_bus_loads = {(iv_bus, stage): values for stage, values in extra.items()}

        combined = convert_load_stats(
            case, _ID_MAP, _dp_loads(case), extra_bus_loads=extra_bus_loads
        ).to_pandas()
        iv_rows = combined[combined["bus_id"] == iv_bus]
        assert (iv_rows["mean_mw"] > 0).all()

    def test_extra_bus_loads_reject_block_count_mismatch(self) -> None:
        """A colliding key whose ``extra_bus_loads`` block count disagrees
        with ``DP``'s own for that (bus, stage) fails loud instead of
        silently zipping a truncated/padded sum."""
        calendar = _calendar_rv3()
        case = make_decomp_case(
            Path("unused"), dadger=_StubDadger(dp=_dp_frame()), calendar=calendar
        )
        extra_bus_loads = {(1, 0): [500.0, 400.0]}  # 2 values vs DP's 3

        with pytest.raises(ValueError, match="block"):
            convert_load_stats(
                case, _ID_MAP, _dp_loads(case), extra_bus_loads=extra_bus_loads
            )

    def test_dp_block_loads_leave_ande_to_the_writers(self) -> None:
        calendar = _calendar_rv3()
        case = make_decomp_case(
            Path("unused"), dadger=_StubDadger(dp=_dp_frame()), calendar=calendar
        )

        loads = _dp_loads(case)
        assert loads[(1, 0)] == (48000.0, 40000.0, 32000.0)

        table = convert_load_stats(
            case, _ID_MAP, loads, extra_bus_loads={(1, 0): [1000.0] * 3}
        ).to_pandas()
        se_mean = table[(table["bus_id"] == 1) & (table["stage_id"] == 0)][
            "mean_mw"
        ].iloc[0]
        assert se_mean == pytest.approx(6128000 / 168 + 1000)

    @pytest.mark.parametrize(
        "writer",
        [
            pytest.param(
                lambda case, loads, extra: convert_load_stats(
                    case, _ID_MAP, loads, extra_bus_loads=extra
                ),
                id="load-stats",
            ),
            pytest.param(
                lambda case, loads, extra: convert_load_factors(
                    case, loads, extra_bus_loads=extra
                ),
                id="load-factors",
            ),
        ],
    )
    def test_extra_bus_loads_never_mutate_the_dp_mapping(self, writer) -> None:
        """The ``dp_block_loads`` result is shared with the deficit depths;
        ANDE leaking into it would deepen the deficit."""
        case = make_decomp_case(
            Path("unused"),
            dadger=_StubDadger(dp=_dp_frame()),
            calendar=_calendar_rv3(),
        )
        dp_loads = _dp_loads(case)
        before = dict(dp_loads)

        writer(
            case,
            dp_loads,
            {
                (1, 0): [1000.0] * 3,
                (_ID_MAP.transhipment_bus_id, 1): [5.0] * 3,
            },
        )

        assert dp_loads == before


def _ia_zero_block_frame() -> pd.DataFrame:
    """One SE-IV exchange row whose block-0 ``de_para`` limit sits at
    exactly zero and whose other blocks are non-zero and distinct from the
    base -- the shape the deleted multiplicative-factor encoding could
    never represent (factors are strictly positive)."""
    return pd.DataFrame(
        [
            {
                "estagio": 1,
                "nome_submercado_de": "SE",
                "nome_submercado_para": "IV",
                "limite_de_para_1": 0.0,
                "limite_de_para_2": 5000.0,
                "limite_de_para_3": 6000.0,
                "limite_para_de_1": 9000.0,
                "limite_para_de_2": 9000.0,
                "limite_para_de_3": 9000.0,
            }
        ]
    )


class TestConvertLinesZeroCapability:
    """``direct_mw = 0.0`` is an ordinary novomodelo bound, so ``convert_lines``
    converts a zero IA limit like any other. No current deck exercises a zero IA
    limit (measured: zero zeros in both production decks' ``IA`` records), so
    this synthetic fixture pins it."""

    def test_zero_block_limit_converts_without_raising(self) -> None:
        calendar = _calendar_rv3()
        case = make_decomp_case(
            Path("unused"),
            dadger=_StubDadger(ia=_ia_zero_block_frame()),
            calendar=calendar,
        )
        lines_doc, bounds = convert_lines(case, _ID_MAP)  # must not raise
        line_id = lines_doc["lines"][0]["id"]
        df = bounds.to_pandas()

        zero_row = df[
            (df["line_id"] == line_id) & (df["stage_id"] == 0) & (df["block_id"] == 0)
        ]
        assert len(zero_row) == 1
        assert zero_row.iloc[0]["direct_mw"] == 0.0
        assert zero_row.iloc[0]["reverse_mw"] == 9000.0

        # Block 1 is non-zero and distinct from the base (6000.0), proving
        # it is genuinely unaffected rather than coincidentally matching it.
        other_block = df[
            (df["line_id"] == line_id) & (df["stage_id"] == 0) & (df["block_id"] == 1)
        ]
        assert len(other_block) == 1
        assert other_block.iloc[0]["direct_mw"] == 5000.0
        assert other_block.iloc[0]["reverse_mw"] == 9000.0
