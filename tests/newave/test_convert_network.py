"""Unit tests for the source model network converter (buses, lines, penalties)."""

from __future__ import annotations

import datetime
import math
from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pytest

from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.core.penalties import FlowMicroPenalties
from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.converters.network import (
    DEFAULT_MICRO_PENALTIES,
    MicroPenalties,
)
from novomodelo_bridge.newave.horizon import POST_STUDY_YEAR, study_horizon
from novomodelo_bridge.newave.id_map import NewaveIdMap
from tests.conftest import (
    MICROPENALIDADES_GUIDE_ENTRIES,
    make_case,
    make_nw_files,
    write_micropenalidades,
)
from tests.newave.conftest import (
    _make_deficit_df,
    _make_dger_mock,
    _make_sistema_mock,
)

if TYPE_CHECKING:
    from novomodelo_bridge.core.diagnostics import Diagnostic

_BUS_LOAD_MW = {0: 2000.0, 1: 1000.0, 2: 0.0}
_DECKS_DIR = Path(__file__).parents[1] / "decks"
_FIXTURES_DIR = Path(__file__).parents[1] / "fixtures"
_GIVEN_MICRO_PENALTIES = MicroPenalties(
    exchange=0.0004, excess=0.0006, flow=FlowMicroPenalties(0.0004, 0.0005, 0.0)
)


def _deficit_rows(
    *submarkets: tuple[int | None, str, int, list[float]],
) -> pd.DataFrame:
    """``custo_deficit`` rows from ``(code, name, ficticio, costs by tier)``.

    A ``None`` code is a blank one in the deck.
    """
    return pd.DataFrame(
        {
            "codigo_submercado": code,
            "nome_submercado": name,
            "ficticio": ficticio,
            "patamar_deficit": tier,
            "custo": cost,
            "corte": 0.5,
        }
        for code, name, ficticio, costs in submarkets
        for tier, cost in enumerate(costs, start=1)
    )


# ---------------------------------------------------------------------------
# Bus conversion
# ---------------------------------------------------------------------------


class TestConvertBuses:
    def _make_id_map(self) -> NewaveIdMap:
        # Subsystems: 1, 2, 99 (fictitious)
        return NewaveIdMap(
            subsystem_ids=[1, 2, 99],
            hydro_codes=[],
            thermal_codes=[],
        )

    def test_returns_buses_key(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_buses

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_buses(
            case, self._make_id_map(), reference_load_mw=_BUS_LOAD_MW
        )
        assert "buses" in result

    def test_bus_count_includes_fictitious(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_buses

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_buses(
            case, self._make_id_map(), reference_load_mw=_BUS_LOAD_MW
        )
        assert len(result["buses"]) == 3

    def test_bus_ids_are_zero_based_sorted(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_buses

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_buses(
            case, self._make_id_map(), reference_load_mw=_BUS_LOAD_MW
        )
        ids = [b["id"] for b in result["buses"]]
        assert ids == sorted(ids)
        assert ids[0] == 0

    def test_bus_has_deficit_segments(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_buses

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_buses(
            case, self._make_id_map(), reference_load_mw=_BUS_LOAD_MW
        )
        southeast, south, fictitious = result["buses"]
        assert len(southeast["deficit_segments"]) == 2
        assert len(south["deficit_segments"]) == 2
        assert fictitious["deficit_segments"] == [{"depth_mw": None, "cost": 1000.0}]

    def test_last_deficit_segment_depth_is_null(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_buses

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_buses(
            case, self._make_id_map(), reference_load_mw=_BUS_LOAD_MW
        )
        for b in result["buses"]:
            last_seg = b["deficit_segments"][-1]
            assert last_seg["depth_mw"] is None

    def test_segment_depth_is_fraction_of_mean_load(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_buses

        deficit = _make_deficit_df(n_patamares=2)
        deficit.loc[deficit["patamar_deficit"] == 1, "corte"] = 0.05
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))
        result = convert_buses(
            case, self._make_id_map(), reference_load_mw=_BUS_LOAD_MW
        )
        depths = {
            b["id"]: b["deficit_segments"][0]["depth_mw"] for b in result["buses"]
        }
        assert depths[0] == pytest.approx(0.05 * 2000.0)
        assert depths[1] == pytest.approx(0.05 * 1000.0)

    def test_converting_the_buses_reports_no_finding(self, tmp_path) -> None:
        from novomodelo_bridge.core import diagnostics as dx
        from novomodelo_bridge.newave.converters.network import convert_buses

        deficit = _make_deficit_df(n_patamares=2)
        deficit.loc[deficit["patamar_deficit"] == 1, "corte"] = 0.05
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))

        with dx.collect() as collected:
            convert_buses(case, self._make_id_map(), reference_load_mw=_BUS_LOAD_MW)

        assert collected == []

    def test_the_fictitious_bus_price_is_logged_once(self, tmp_path, caplog) -> None:
        from novomodelo_bridge.newave.converters.network import convert_buses

        case = make_case(tmp_path, sistema=_make_sistema_mock())

        with caplog.at_level(
            "INFO", logger="novomodelo_bridge.newave.converters.network"
        ):
            convert_buses(case, self._make_id_map(), reference_load_mw=_BUS_LOAD_MW)

        messages = [
            r.getMessage()
            for r in caplog.records
            if r.getMessage().startswith("Fictitious bus ids")
        ]
        assert len(messages) == 1
        assert messages[0].startswith("Fictitious bus ids [2]")
        assert "1000.00" in messages[0]


def _with_tier(
    deficit: pd.DataFrame, code: int, tier: int, **values: float
) -> pd.DataFrame:
    """*deficit* with the given columns of one submarket's tier replaced."""
    row = (deficit["codigo_submercado"] == code) & (deficit["patamar_deficit"] == tier)
    for column, value in values.items():
        deficit.loc[row, column] = value
    return deficit


class TestDeficitCurves:
    def test_active_tiers_follow_the_tier_order(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            DeficitSegment,
            deficit_curves,
        )

        deficit = _make_deficit_df(n_patamares=3)
        deficit["corte"] = deficit["patamar_deficit"] * 0.1
        deficit = deficit.sort_values(
            ["codigo_submercado", "patamar_deficit"], ascending=[True, False]
        )
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=3))

        southeast = deficit_curves(case).submarkets[0]

        assert southeast.segments == (
            DeficitSegment(cost=500.0, depth_pu=0.1),
            DeficitSegment(cost=1000.0, depth_pu=0.2),
            DeficitSegment(cost=1500.0, depth_pu=None),
        )

    def test_the_declared_count_sets_the_active_tiers(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _make_deficit_df(n_patamares=4)
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))

        real = [c for c in deficit_curves(case).submarkets if not c.fictitious]

        assert [len(c.segments) for c in real] == [2, 2]

    def test_the_maximum_cost_ignores_fictitious_and_undeclared_tiers(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _deficit_rows(
            (0, "FICT", 1, [9000.0]), (1, "SE", 0, [500.0, 1000.0, 7000.0])
        )
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))

        assert deficit_curves(case).max_cost == 1000.0

    def test_a_fictitious_submarket_has_no_segments_of_its_own(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _deficit_rows(
            (0, "FICT", 1, [0.0, float("nan")]), (1, "SE", 0, [500.0, 1000.0])
        )
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))

        fictitious = deficit_curves(case).submarkets[0]

        assert fictitious.fictitious
        assert fictitious.segments == ()

    @pytest.mark.parametrize("unpriced", [0.0, float("nan"), -1.0])
    def test_a_declared_tier_without_a_positive_cost_is_refused(
        self, tmp_path, unpriced: float
    ) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _with_tier(_make_deficit_df(n_patamares=2), 1, 2, custo=unpriced)
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))

        with pytest.raises(FieldParseError) as refused:
            deficit_curves(case)

        assert refused.value.path == "sistema.dat"
        assert refused.value.field == "CUSTO DE DEFICIT POR PATAMAR"
        assert "submarket 1 SE" in str(refused.value)
        assert "tier 2" in str(refused.value)

    def test_a_declared_tier_without_a_row_is_refused(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        case = make_case(
            tmp_path,
            sistema=_make_sistema_mock(_make_deficit_df(n_patamares=2), n_tiers=3),
        )

        with pytest.raises(FieldParseError, match="no positive cost for tier 3"):
            deficit_curves(case)

    @pytest.mark.parametrize("second_cost", [500.0, 400.0], ids=["equal", "below"])
    def test_costs_that_do_not_increase_are_refused(
        self, tmp_path, second_cost: float
    ) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _with_tier(_make_deficit_df(n_patamares=2), 1, 2, custo=second_cost)
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))

        with pytest.raises(FieldParseError) as refused:
            deficit_curves(case)

        assert refused.value.path == "sistema.dat"
        assert refused.value.field == "CUSTO DE DEFICIT POR PATAMAR"
        assert "submarket 1 SE" in str(refused.value)
        assert "tier 2" in str(refused.value)

    @pytest.mark.parametrize(
        ("tier", "values", "message", "field"),
        [
            pytest.param(
                2,
                {"custo": 400.0},
                "sistema.dat gives submarket 1 SE a deficit cost of 400.00 for "
                "tier 2, not above the 500.00 of tier 1; costs must increase "
                "from tier to tier.",
                "CUSTO DE DEFICIT POR PATAMAR",
                id="cost-not-increasing",
            ),
            pytest.param(
                1,
                {"corte": math.nan},
                "sistema.dat gives submarket 1 SE no depth for deficit tier 1; "
                "every tier but the last needs one.",
                "P.U. CORTE POR PATAMAR",
                id="depth-missing",
            ),
            pytest.param(
                1,
                {"corte": -0.1},
                "sistema.dat gives submarket 1 SE a depth of -0.1 for deficit "
                "tier 1; it must be a number of 0 or more.",
                "P.U. CORTE POR PATAMAR",
                id="depth-negative",
            ),
            pytest.param(
                1,
                {"corte": math.inf},
                "sistema.dat gives submarket 1 SE a depth of inf for deficit "
                "tier 1; it must be a number of 0 or more.",
                "P.U. CORTE POR PATAMAR",
                id="depth-not-finite",
            ),
        ],
    )
    def test_each_deficit_curve_refusal_keeps_its_message(
        self,
        tmp_path,
        tier: int,
        values: dict[str, float],
        message: str,
        field: str,
    ) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _with_tier(_make_deficit_df(n_patamares=2), 1, tier, **values)
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))

        with pytest.raises(FieldParseError) as refused:
            deficit_curves(case)

        assert str(refused.value) == message
        assert refused.value.path == "sistema.dat"
        assert refused.value.field == field

    def test_the_cost_order_is_checked_before_the_depths(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _make_deficit_df(n_patamares=2)
        _with_tier(deficit, 1, 2, custo=400.0)
        _with_tier(deficit, 1, 1, corte=math.nan)
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))

        with pytest.raises(FieldParseError) as refused:
            deficit_curves(case)

        assert refused.value.field == "CUSTO DE DEFICIT POR PATAMAR"

    @pytest.mark.parametrize("last_depth", [math.nan, -1.0])
    def test_the_last_tier_depth_is_never_checked(
        self, tmp_path, last_depth: float
    ) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _with_tier(_make_deficit_df(n_patamares=2), 1, 2, corte=last_depth)
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))

        southeast = deficit_curves(case).submarkets[0]

        assert [s.depth_pu for s in southeast.segments] == [1000.0, None]

    def test_a_fictitious_submarket_is_never_checked(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _make_deficit_df(n_patamares=2)
        _with_tier(deficit, 99, 2, custo=400.0)
        _with_tier(deficit, 99, 1, corte=math.nan)
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))

        submarkets = {c.code: c for c in deficit_curves(case).submarkets}

        assert submarkets[99].segments == ()
        assert all(submarkets[code].segments for code in (1, 2))

    @pytest.mark.parametrize("count", [None, 0, True])
    def test_a_missing_or_invalid_tier_count_is_refused(
        self, tmp_path, count: object
    ) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        sistema = _make_sistema_mock(_make_deficit_df(n_patamares=2))
        sistema.numero_patamares_deficit = count
        case = make_case(tmp_path, sistema=sistema)

        with pytest.raises(FieldParseError) as refused:
            deficit_curves(case)

        assert refused.value.path == "sistema.dat"
        assert refused.value.field == "NUMERO DE PATAMARES DE DEFICIT"

    @pytest.mark.parametrize("block", [None, pd.DataFrame()])
    def test_a_sistema_without_the_deficit_block_is_refused(
        self, tmp_path, block: pd.DataFrame | None
    ) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        sistema = _make_sistema_mock()
        sistema.custo_deficit = block
        case = make_case(tmp_path, sistema=sistema)

        with pytest.raises(FieldParseError) as refused:
            deficit_curves(case)

        assert refused.value.path == "sistema.dat"
        assert refused.value.field == "CUSTO DO DEFICIT"

    @pytest.mark.parametrize("unreadable", [None, math.nan], ids=["none", "nan"])
    def test_a_submarket_without_a_readable_code_is_refused(
        self, tmp_path, unreadable: float | None
    ) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _make_deficit_df(n_patamares=2).astype({"codigo_submercado": object})
        deficit.loc[deficit["codigo_submercado"] == 2, "codigo_submercado"] = unreadable
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))

        with pytest.raises(FieldParseError) as refused:
            deficit_curves(case)

        assert refused.value.path == "sistema.dat"
        assert refused.value.field == "NUM"
        assert "submarket named 'S' no readable code" in str(refused.value)

    def test_a_code_the_reader_cannot_parse_is_refused(self, tmp_path) -> None:
        from inewave.newave import Sistema

        from novomodelo_bridge.newave.converters.network import deficit_curves

        lines = (
            (_DECKS_DIR / "newave_mini" / "sistema.dat")
            .read_text(encoding="latin-1")
            .splitlines(keepends=True)
        )
        [row] = [i for i, line in enumerate(lines) if line.startswith(" 2   SUL")]
        lines[row] = "ab" + lines[row][2:]
        sistema_dat = tmp_path / "sistema.dat"
        sistema_dat.write_text("".join(lines), encoding="latin-1")
        case = make_case(tmp_path, sistema=Sistema.read(str(sistema_dat)))

        with pytest.raises(FieldParseError) as refused:
            deficit_curves(case)

        assert refused.value.field == "NUM"
        assert "submarket named 'SUL' no readable code" in str(refused.value)

    def test_a_sistema_without_a_real_submarket_is_refused(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _make_deficit_df(n_patamares=2)
        deficit = deficit[deficit["codigo_submercado"] == 99]
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))

        with pytest.raises(FieldParseError) as refused:
            deficit_curves(case)

        assert refused.value.path == "sistema.dat"
        assert refused.value.field == "CUSTO DE DEFICIT POR PATAMAR"

    @pytest.mark.parametrize(
        "sistema_dat",
        [
            _DECKS_DIR / "newave_mini" / "sistema.dat",
            _FIXTURES_DIR / "newave_results" / "sistema.dat",
        ],
        ids=["mini deck", "results fixture"],
    )
    def test_the_maximum_cost_is_the_highest_priced_tier_on_the_committed_decks(
        self, tmp_path, sistema_dat: Path
    ) -> None:
        from inewave.newave import Sistema

        from novomodelo_bridge.newave.converters.network import deficit_curves

        sistema = Sistema.read(str(sistema_dat))
        case = make_case(tmp_path, sistema=sistema)
        raw = sistema.custo_deficit
        assert raw is not None
        highest_priced = max(float(cost) for cost in raw["custo"] if cost > 0)

        assert deficit_curves(case).max_cost == highest_priced

    def test_the_last_segment_has_no_depth(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _make_deficit_df(n_patamares=3)
        deficit["corte"] = 0.05
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=3))

        real = [c for c in deficit_curves(case).submarkets if not c.fictitious]
        assert real
        for curve in real:
            assert [s.depth_pu for s in curve.segments] == [0.05, 0.05, None]

    def test_submarkets_keep_the_file_order(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import deficit_curves

        deficit = _make_deficit_df(n_patamares=2)
        deficit["nome_submercado"] = deficit["nome_submercado"].str.ljust(8)
        deficit = deficit.sort_values(
            ["codigo_submercado", "patamar_deficit"], ascending=[False, True]
        )
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit))

        submarkets = deficit_curves(case).submarkets

        assert [(c.code, c.name, c.fictitious) for c in submarkets] == [
            (99, "FICT", True),
            (2, "S", False),
            (1, "SE", False),
        ]


class TestConvertBusPenaltyOverrides:
    def test_excess_cost_equals_the_maximum_deficit_cost(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_bus_penalty_overrides,
            deficit_curves,
        )

        id_map = NewaveIdMap(subsystem_ids=[1, 2, 99], hydro_codes=[], thermal_codes=[])
        case = make_case(
            tmp_path, sistema=_make_sistema_mock(), dger=_make_dger_mock(2024, 1, 1)
        )

        table = convert_bus_penalty_overrides(case, id_map)

        assert table is not None
        assert set(table["bus_id"].to_pylist()) == {id_map.bus_id(99)}
        costs = set(table["excess_cost"].to_pylist())
        assert costs == {1000.0}
        assert costs == {deficit_curves(case).max_cost}


_BUS_DEFICIT_OVERRIDE_FILE = "constraints/penalty_overrides_bus_deficit.parquet"


class TestConvertBusDeficitOverrides:
    @staticmethod
    def _id_map() -> NewaveIdMap:
        return NewaveIdMap(subsystem_ids=[1, 2, 99], hydro_codes=[], thermal_codes=[])

    @staticmethod
    def _make_case(
        tmp_path: Path,
        deficit: pd.DataFrame,
        *,
        stages: int,
        blocks: int,
        study_months: int | None = None,
        n_tiers: int = 2,
    ) -> NewaveCase:
        from novomodelo_bridge.newave.horizon import StudyHorizon

        horizon = StudyHorizon(
            start_year=2024,
            start_month=1,
            num_anos=1,
            pos_months=stages - (study_months or stages),
            study_months=study_months or stages,
            total_stages=stages,
            deck_study_months=study_months or stages,
            deck_pos_months=stages - (study_months or stages),
        )
        return make_case(
            tmp_path,
            sistema=_make_sistema_mock(deficit, n_tiers=n_tiers),
            horizon=horizon,
            patamar=MagicMock(numero_patamares=blocks),
        )

    @staticmethod
    def _depths(
        table: pa.Table, bus_id: int, stage_id: int, segment_index: int
    ) -> list[float | None]:
        return [
            row["depth_mw"]
            for row in table.to_pylist()
            if (row["bus_id"], row["stage_id"], row["segment_index"])
            == (bus_id, stage_id, segment_index)
        ]

    def test_depth_is_the_tier_fraction_of_each_block_load(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_bus_deficit_overrides,
        )

        deficit = _make_deficit_df(n_patamares=2)
        deficit.loc[deficit["patamar_deficit"] == 1, "corte"] = 0.05
        case = self._make_case(tmp_path, deficit, stages=1, blocks=3)

        table = convert_bus_deficit_overrides(
            case, self._id_map(), {(0, 0): [100.0, 80.0, 60.0]}
        )

        assert table is not None
        assert self._depths(table, 0, 0, 0) == pytest.approx([5.0, 4.0, 3.0])

    def test_the_last_segment_depth_is_null(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_bus_deficit_overrides,
        )

        deficit = _make_deficit_df(n_patamares=3)
        deficit["corte"] = 0.05
        case = self._make_case(tmp_path, deficit, stages=2, blocks=2, n_tiers=3)
        loads = {(bus, stage): [100.0, 80.0] for bus in (0, 1) for stage in (0, 1)}

        table = convert_bus_deficit_overrides(case, self._id_map(), loads)

        assert table is not None
        by_segment = {
            index: [
                row["depth_mw"]
                for row in table.to_pylist()
                if row["segment_index"] == index
            ]
            for index in range(3)
        }
        assert by_segment[0] == pytest.approx([5.0, 4.0] * 4)
        assert by_segment[1] == pytest.approx([5.0, 4.0] * 4)
        assert by_segment[2] == [None] * 8

    def test_an_absent_or_zero_load_gives_depth_zero(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_bus_deficit_overrides,
        )

        deficit = _make_deficit_df(n_patamares=2)
        deficit["corte"] = 0.05
        case = self._make_case(tmp_path, deficit, stages=2, blocks=2)
        loads = {(0, 0): [0.0, 0.0]}

        table = convert_bus_deficit_overrides(case, self._id_map(), loads)

        assert table is not None
        assert [row["depth_mw"] for row in table.to_pylist()] == [0.0, None] * 8

    def test_every_stage_including_post_study_gets_a_curve(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_bus_deficit_overrides,
        )

        deficit = _make_deficit_df(n_patamares=2)
        deficit = deficit[deficit["codigo_submercado"] != 2]
        deficit["corte"] = 0.05
        case = self._make_case(tmp_path, deficit, stages=3, study_months=2, blocks=2)
        loads = {
            (0, stage): [100.0 * (stage + 1), 50.0 * (stage + 1)] for stage in range(3)
        }

        table = convert_bus_deficit_overrides(case, self._id_map(), loads)

        assert table is not None
        assert table.num_rows == 3 * 2 * 2
        assert set(table["stage_id"].to_pylist()) == {0, 1, 2}
        assert self._depths(table, 0, 2, 0) == pytest.approx([15.0, 7.5])

    def test_fictitious_buses_get_no_rows(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_bus_deficit_overrides,
        )

        case = self._make_case(
            tmp_path, _make_deficit_df(n_patamares=2), stages=1, blocks=1
        )

        table = convert_bus_deficit_overrides(case, self._id_map(), {})

        assert table is not None
        assert set(table["bus_id"].to_pylist()) == {
            self._id_map().bus_id(1),
            self._id_map().bus_id(2),
        }

    def test_no_bus_with_two_segments_returns_none(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_bus_deficit_overrides,
        )

        single = self._make_case(
            tmp_path, _make_deficit_df(n_patamares=1), stages=1, blocks=1, n_tiers=1
        )

        assert convert_bus_deficit_overrides(single, self._id_map(), {}) is None

    def test_written_schema_is_the_on_disk_contract(self, tmp_path) -> None:
        import pyarrow.parquet as pq

        from novomodelo_bridge.newave.converters.network import (
            convert_bus_deficit_overrides,
        )
        from novomodelo_bridge.novomodelo.case_writer import CaseWriter

        case = self._make_case(
            tmp_path, _make_deficit_df(n_patamares=2), stages=2, blocks=2
        )
        table = convert_bus_deficit_overrides(
            case, self._id_map(), {(0, 0): [1.0, 2.0]}
        )
        assert table is not None

        CaseWriter(tmp_path / "case").write_parquet(_BUS_DEFICIT_OVERRIDE_FILE, table)

        literal = pa.schema(
            [
                pa.field("bus_id", pa.int32(), nullable=False),
                pa.field("stage_id", pa.int32(), nullable=False),
                pa.field("block_id", pa.int32(), nullable=True),
                pa.field("segment_index", pa.int32(), nullable=False),
                pa.field("depth_mw", pa.float64(), nullable=True),
            ]
        )
        written = pq.read_schema(tmp_path / "case" / _BUS_DEFICIT_OVERRIDE_FILE)
        assert written.equals(literal, check_metadata=False)

    def test_two_builds_write_identical_bytes(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_bus_deficit_overrides,
        )
        from novomodelo_bridge.novomodelo.case_writer import CaseWriter

        deficit = _make_deficit_df(n_patamares=3)
        deficit["corte"] = 0.05
        loads = {(bus, stage): [100.0, 80.0] for bus in (0, 1) for stage in (0, 1)}

        for name in ("first", "second"):
            case = self._make_case(tmp_path, deficit, stages=2, blocks=2, n_tiers=3)
            table = convert_bus_deficit_overrides(case, self._id_map(), loads)
            assert table is not None
            CaseWriter(tmp_path / name).write_parquet(_BUS_DEFICIT_OVERRIDE_FILE, table)

        assert (tmp_path / "first" / _BUS_DEFICIT_OVERRIDE_FILE).read_bytes() == (
            tmp_path / "second" / _BUS_DEFICIT_OVERRIDE_FILE
        ).read_bytes()

    def test_written_rows_follow_the_key_order(self, tmp_path) -> None:
        import pyarrow.parquet as pq

        from novomodelo_bridge.newave.converters.network import (
            convert_bus_deficit_overrides,
        )
        from novomodelo_bridge.novomodelo.case_writer import CaseWriter

        deficit = _make_deficit_df(n_patamares=3).sort_values(
            ["codigo_submercado", "patamar_deficit"], ascending=[False, False]
        )
        case = self._make_case(tmp_path, deficit, stages=2, blocks=2, n_tiers=3)
        table = convert_bus_deficit_overrides(case, self._id_map(), {})
        assert table is not None

        CaseWriter(tmp_path / "case").write_parquet(_BUS_DEFICIT_OVERRIDE_FILE, table)
        written = pq.read_table(tmp_path / "case" / _BUS_DEFICIT_OVERRIDE_FILE)

        keys = [
            (row["bus_id"], row["stage_id"], row["block_id"], row["segment_index"])
            for row in written.to_pylist()
        ]
        assert len(keys) == 2 * 2 * 2 * 3
        assert keys == sorted(keys)
        assert len(set(keys)) == len(keys)
        assert all(None not in key for key in keys)

    def test_constant_load_matches_the_base_curve_depth(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_bus_deficit_overrides,
            convert_buses,
        )

        deficit = _make_deficit_df(n_patamares=3)
        deficit["corte"] = deficit["patamar_deficit"] * 0.05
        case = self._make_case(tmp_path, deficit, stages=2, blocks=2, n_tiers=3)
        id_map = self._id_map()
        load = 200.0
        buses = convert_buses(
            case, id_map, reference_load_mw={0: load, 1: load, 2: load}
        )["buses"]
        base = {
            bus["id"]: [seg["depth_mw"] for seg in bus["deficit_segments"]]
            for bus in buses
        }
        loads = {(bus, stage): [load, load] for bus in (0, 1) for stage in (0, 1)}

        table = convert_bus_deficit_overrides(case, id_map, loads)

        assert table is not None
        for row in table.to_pylist():
            expected = base[row["bus_id"]][row["segment_index"]]
            if expected is None:
                assert row["depth_mw"] is None
            else:
                assert row["depth_mw"] == pytest.approx(expected)
        assert base[0][:2] == pytest.approx([10.0, 20.0])
        assert base[0][2] is None

    def test_the_deficit_table_equals_its_literal_reference(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_bus_deficit_overrides,
        )

        deficit = _make_deficit_df(n_patamares=3)
        for code, depths in {1: (0.25, 0.5), 2: (0.125, 0.75)}.items():
            for tier, depth in enumerate(depths, start=1):
                deficit.loc[
                    (deficit["codigo_submercado"] == code)
                    & (deficit["patamar_deficit"] == tier),
                    "corte",
                ] = depth
        case = self._make_case(tmp_path, deficit, stages=2, blocks=2, n_tiers=3)
        loads = {(0, 0): [100.0, 80.0], (0, 1): [60.0, 40.0], (1, 0): [200.0, 120.0]}

        table = convert_bus_deficit_overrides(case, self._id_map(), loads)

        bus0_stage0 = [25.0, 50.0, None, 20.0, 40.0, None]
        bus0_stage1 = [15.0, 30.0, None, 10.0, 20.0, None]
        bus1_stage0 = [25.0, 150.0, None, 15.0, 90.0, None]
        bus1_stage1 = [0.0, 0.0, None, 0.0, 0.0, None]
        reference = pa.table(
            {
                "bus_id": [0] * 12 + [1] * 12,
                "stage_id": ([0] * 6 + [1] * 6) * 2,
                "block_id": ([0] * 3 + [1] * 3) * 4,
                "segment_index": [0, 1, 2] * 8,
                "depth_mw": bus0_stage0 + bus0_stage1 + bus1_stage0 + bus1_stage1,
            },
            schema=pa.schema(
                [
                    pa.field("bus_id", pa.int32(), nullable=False),
                    pa.field("stage_id", pa.int32(), nullable=False),
                    pa.field("block_id", pa.int32(), nullable=True),
                    pa.field("segment_index", pa.int32(), nullable=False),
                    pa.field("depth_mw", pa.float64(), nullable=True),
                ]
            ),
        )
        assert table is not None
        assert table.equals(reference, check_metadata=True)


class TestMeanBusLoad:
    def test_weights_each_bus_by_stage_hours(self) -> None:
        from novomodelo_bridge.newave.converters.network import mean_bus_load_mw
        from novomodelo_bridge.newave.horizon import StudyHorizon

        horizon = StudyHorizon(
            start_year=2023,
            start_month=1,
            num_anos=1,
            pos_months=0,
            study_months=2,
            total_stages=2,
            deck_study_months=2,
            deck_pos_months=0,
        )
        load_table = pa.table(
            {
                "bus_id": pa.array([0, 0], pa.int32()),
                "stage_id": pa.array([0, 1], pa.int32()),
                "mean_mw": pa.array([100.0, 300.0]),
                "std_mw": pa.array([0.0, 0.0]),
            }
        )
        jan_hours, feb_hours = 744, 672
        expected = (100.0 * jan_hours + 300.0 * feb_hours) / (jan_hours + feb_hours)
        assert mean_bus_load_mw(load_table, horizon) == pytest.approx({0: expected})

    def test_leaves_post_study_stages_out(self) -> None:
        from novomodelo_bridge.newave.converters.network import mean_bus_load_mw
        from novomodelo_bridge.newave.horizon import StudyHorizon

        horizon = StudyHorizon(
            start_year=2023,
            start_month=1,
            num_anos=1,
            pos_months=12,
            study_months=1,
            total_stages=2,
            deck_study_months=1,
            deck_pos_months=12,
        )
        load_table = pa.table(
            {
                "bus_id": pa.array([0, 0], pa.int32()),
                "stage_id": pa.array([0, 1], pa.int32()),
                "mean_mw": pa.array([100.0, 900.0]),
                "std_mw": pa.array([0.0, 0.0]),
            }
        )
        assert mean_bus_load_mw(load_table, horizon) == pytest.approx({0: 100.0})


# ---------------------------------------------------------------------------
# Line conversion
# ---------------------------------------------------------------------------


class TestConvertLines:
    def _make_id_map(self) -> NewaveIdMap:
        return NewaveIdMap(
            subsystem_ids=[1, 2, 99],
            hydro_codes=[],
            thermal_codes=[],
        )

    def _make_case(self, tmp_path):
        dger = MagicMock()
        dger.mes_inicio_estudo = 1
        dger.ano_inicio_estudo = 2023
        return make_case(tmp_path, sistema=_make_sistema_mock(), dger=dger)

    def test_returns_lines_key(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_lines

        result = convert_lines(
            self._make_case(tmp_path),
            self._make_id_map(),
            micro_penalties=DEFAULT_MICRO_PENALTIES,
        )
        assert "lines" in result

    def test_line_count_three_pairs(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_lines

        result = convert_lines(
            self._make_case(tmp_path),
            self._make_id_map(),
            micro_penalties=DEFAULT_MICRO_PENALTIES,
        )
        assert len(result["lines"]) == 3

    def test_line_capacity_structure(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_lines

        result = convert_lines(
            self._make_case(tmp_path),
            self._make_id_map(),
            micro_penalties=DEFAULT_MICRO_PENALTIES,
        )
        for line in result["lines"]:
            assert "capacity" in line
            assert "direct_mw" in line["capacity"]
            assert "reverse_mw" in line["capacity"]
            assert "source_bus_id" in line
            assert "target_bus_id" in line

    def test_line_ids_sequential(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_lines

        result = convert_lines(
            self._make_case(tmp_path),
            self._make_id_map(),
            micro_penalties=DEFAULT_MICRO_PENALTIES,
        )
        ids = [ln["id"] for ln in result["lines"]]
        assert ids == list(range(len(ids)))

    def test_first_month_used_for_capacity(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_lines

        result = convert_lines(
            self._make_case(tmp_path),
            self._make_id_map(),
            micro_penalties=DEFAULT_MICRO_PENALTIES,
        )
        line_12 = next(
            ln
            for ln in result["lines"]
            if ln["source_bus_id"] == 0 and ln["target_bus_id"] == 1
        )
        assert line_12["capacity"]["direct_mw"] == pytest.approx(3000.0)
        assert line_12["capacity"]["reverse_mw"] == pytest.approx(2500.0)

    def test_fictitious_lines_get_half_exchange_cost(self, tmp_path) -> None:
        from novomodelo_bridge.core.penalties import PINT
        from novomodelo_bridge.newave.converters.network import (
            _PINT_FICTITIOUS_DISCOUNT,
            convert_lines,
        )

        id_map = self._make_id_map()
        result = convert_lines(
            self._make_case(tmp_path), id_map, micro_penalties=DEFAULT_MICRO_PENALTIES
        )

        fict_bus_id = id_map.bus_id(99)
        expected = PINT * _PINT_FICTITIOUS_DISCOUNT
        for ln in result["lines"]:
            touches_fict = (
                ln["source_bus_id"] == fict_bus_id or ln["target_bus_id"] == fict_bus_id
            )
            if touches_fict:
                assert ln["exchange_cost"] == pytest.approx(expected)
            else:
                assert "exchange_cost" not in ln

    def test_a_fictitious_line_takes_half_the_given_exchange_cost(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.network import convert_lines

        id_map = self._make_id_map()
        result = convert_lines(
            self._make_case(tmp_path), id_map, micro_penalties=_GIVEN_MICRO_PENALTIES
        )

        fict_bus_id = id_map.bus_id(99)
        fictitious = [
            ln
            for ln in result["lines"]
            if fict_bus_id in (ln["source_bus_id"], ln["target_bus_id"])
        ]
        assert fictitious
        assert [ln["exchange_cost"] for ln in fictitious] == [0.0002] * len(fictitious)

    def test_a_submarket_without_a_readable_code_stops_the_line_conversion(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.network import convert_lines

        frame = _deficit_rows(
            (1, "SUDESTE", 0, [3000.0, 8000.0]),
            (None, "SUL", 0, [3000.0, 8000.0]),
            (99, "NOFICT1", 1, [0.0, 0.0]),
        )
        dger = MagicMock()
        dger.mes_inicio_estudo = 1
        dger.ano_inicio_estudo = 2023
        case = make_case(tmp_path, sistema=_make_sistema_mock(frame), dger=dger)

        with pytest.raises(FieldParseError) as err:
            convert_lines(
                case, self._make_id_map(), micro_penalties=DEFAULT_MICRO_PENALTIES
            )

        assert err.value.field == "NUM"
        assert err.value.path == "sistema.dat"

    def _case_with_rows(self, tmp_path, rows: list[dict]) -> NewaveCase:
        sistema = _make_sistema_mock()
        sistema.limites_intercambio = pd.DataFrame(
            [{"data": datetime.datetime(2023, 1, 1), **row} for row in rows]
        )
        dger = MagicMock()
        dger.mes_inicio_estudo = 1
        dger.ano_inicio_estudo = 2023
        return make_case(tmp_path, sistema=sistema, dger=dger)

    def test_sentido_1_is_the_reverse_of_the_record_pair(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_lines

        pair = {"submercado_de": 2, "submercado_para": 1, "flag": 0}
        case = self._case_with_rows(
            tmp_path,
            [
                {**pair, "sentido": 0, "valor": 2500.0},
                {**pair, "sentido": 1, "valor": 3000.0},
            ],
        )

        (line,) = convert_lines(
            case, self._make_id_map(), micro_penalties=DEFAULT_MICRO_PENALTIES
        )["lines"]
        assert line["capacity"] == {"direct_mw": 3000.0, "reverse_mw": 2500.0}

    def test_minimum_interchange_record_is_not_read_as_a_limit(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_line_bounds,
            convert_lines,
        )

        pair = {"submercado_de": 1, "submercado_para": 2}
        case = self._case_with_rows(
            tmp_path,
            [
                {**pair, "flag": 0, "sentido": 0, "valor": 3000.0},
                {**pair, "flag": 0, "sentido": 1, "valor": 2500.0},
                {**pair, "flag": 1, "sentido": 0, "valor": 400.0},
            ],
        )
        case.__dict__["patamar"] = MagicMock(intercambio_patamares=None)

        (line,) = convert_lines(
            case, self._make_id_map(), micro_penalties=DEFAULT_MICRO_PENALTIES
        )["lines"]
        bounds = convert_line_bounds(case, self._make_id_map()).to_pandas()

        assert line["capacity"] == {"direct_mw": 3000.0, "reverse_mw": 2500.0}
        first_stage = bounds[(bounds["stage_id"] == 0) & bounds["block_id"].isna()]
        assert list(first_stage["direct_mw"]) == [3000.0]


# ---------------------------------------------------------------------------
# Line bounds conversion (folds patamar.dat exchange factors into per-block
# rows)
# ---------------------------------------------------------------------------


def _make_line_bounds_patamar_df() -> pd.DataFrame:
    """Per-block exchange factors for line (1, 2) and line (2, 99).

    Line (1, 2) [line_id=0]: block 0 has a non-uniform direct factor (0.9),
    block 1 is uniform (1.0/1.0) and so should emit no row.
    Line (2, 99) [line_id=2]: both blocks differ (direct and reverse).
    Line (1, 99) [line_id=1] gets no rows at all: every block defaults to
    factor 1.0 (uniform), so it must emit zero block rows.
    """
    d = datetime.datetime(2023, 1, 1)
    rows = [
        # Line (1, 2): block 0 (patamar=1) direct factor 0.9; block 1 uniform.
        {
            "submercado_de": 1,
            "submercado_para": 2,
            "patamar": 1,
            "data": d,
            "valor": 0.9,
        },
        {
            "submercado_de": 1,
            "submercado_para": 2,
            "patamar": 2,
            "data": d,
            "valor": 1.0,
        },
        # Line (2, 99): block 0 differs in both directions.
        {
            "submercado_de": 2,
            "submercado_para": 99,
            "patamar": 1,
            "data": d,
            "valor": 0.8,
        },
        {
            "submercado_de": 99,
            "submercado_para": 2,
            "patamar": 1,
            "data": d,
            "valor": 0.95,
        },
        # Line (2, 99): block 1 differs in the direct direction only.
        {
            "submercado_de": 2,
            "submercado_para": 99,
            "patamar": 2,
            "data": d,
            "valor": 1.1,
        },
    ]
    return pd.DataFrame(rows)


class TestConvertLineBounds:
    def _make_id_map(self) -> NewaveIdMap:
        return NewaveIdMap(
            subsystem_ids=[1, 2, 99],
            hydro_codes=[],
            thermal_codes=[],
        )

    def _make_case(self, tmp_path, patamar_df: pd.DataFrame):
        dger = MagicMock()
        dger.mes_inicio_estudo = 1
        dger.ano_inicio_estudo = 2023
        patamar = MagicMock()
        patamar.intercambio_patamares = patamar_df
        return make_case(
            tmp_path, sistema=_make_sistema_mock(), dger=dger, patamar=patamar
        )

    def test_block_id_column_is_nullable_int32(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_line_bounds

        case = self._make_case(tmp_path, _make_line_bounds_patamar_df())
        table = convert_line_bounds(case, self._make_id_map())
        field = table.schema.field("block_id")
        assert field.type == pa.int32()
        assert field.nullable

    def test_stage_level_base_rows_carry_none_block_id(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_line_bounds

        case = self._make_case(tmp_path, _make_line_bounds_patamar_df())
        table = convert_line_bounds(case, self._make_id_map())
        df = table.to_pandas()

        base_rows = df[df["block_id"].isna()]
        # One base row per (line, stage): 3 lines x 24 stages (12 study +
        # 12 post-study, per the dger fixture below).
        assert len(base_rows) == 3 * 24

    def test_differing_block_factor_folds_into_absolute_mw(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_line_bounds

        case = self._make_case(tmp_path, _make_line_bounds_patamar_df())
        table = convert_line_bounds(case, self._make_id_map())
        df = table.to_pandas()

        # Line 0 = (1, 2): base direct=3000.0, reverse=2500.0 at stage 0.
        row = df[(df["line_id"] == 0) & (df["stage_id"] == 0) & (df["block_id"] == 0)]
        assert len(row) == 1
        assert row.iloc[0]["direct_mw"] == pytest.approx(3000.0 * 0.9, rel=1e-9)
        assert row.iloc[0]["reverse_mw"] == pytest.approx(2500.0 * 1.0, rel=1e-9)

        # Line 2 = (2, 99): base direct=1500.0, reverse=1200.0 at stage 0.
        row_b0 = df[
            (df["line_id"] == 2) & (df["stage_id"] == 0) & (df["block_id"] == 0)
        ]
        assert row_b0.iloc[0]["direct_mw"] == pytest.approx(1500.0 * 0.8, rel=1e-9)
        assert row_b0.iloc[0]["reverse_mw"] == pytest.approx(1200.0 * 0.95, rel=1e-9)

        row_b1 = df[
            (df["line_id"] == 2) & (df["stage_id"] == 0) & (df["block_id"] == 1)
        ]
        assert row_b1.iloc[0]["direct_mw"] == pytest.approx(1500.0 * 1.1, rel=1e-9)
        assert row_b1.iloc[0]["reverse_mw"] == pytest.approx(1200.0 * 1.0, rel=1e-9)

    def test_uniform_block_factor_emits_no_block_row(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_line_bounds

        case = self._make_case(tmp_path, _make_line_bounds_patamar_df())
        table = convert_line_bounds(case, self._make_id_map())
        df = table.to_pandas()

        # Line 0's block 1 (patamar=2, factor 1.0/1.0) is uniform with the
        # base, so it must not appear.
        rows = df[(df["line_id"] == 0) & (df["stage_id"] == 0) & (df["block_id"] == 1)]
        assert rows.empty

        # Line 1 = (1, 99) never appears in the patamar fixture: every block
        # defaults to factor 1.0, so it must get zero block rows entirely.
        rows = df[(df["line_id"] == 1) & df["block_id"].notna()]
        assert rows.empty

    def test_block_row_count_matches_differing_combinations(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_line_bounds

        case = self._make_case(tmp_path, _make_line_bounds_patamar_df())
        table = convert_line_bounds(case, self._make_id_map())
        df = table.to_pandas()

        block_rows = df[df["block_id"].notna()]
        # line 0 block 0 + line 2 blocks 0 and 1 = 3 differing combinations,
        # each recurring twice: at stage 0 (January 2023, the fixture's dated
        # record) and at stage 12 (January 2024). Unlike the base direct/
        # reverse bounds — which freeze at the last study stage's value for
        # the whole post-study tail — the factor lookup seasonally repeats by
        # calendar month post-study (ported unchanged from the deleted
        # ``convert_exchange_factors``), so January's factor recurs every
        # January thereafter. 3 combinations x 2 recurrences = 6.
        assert len(block_rows) == 6

    def test_block_id_within_declared_block_count(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_line_bounds

        case = self._make_case(tmp_path, _make_line_bounds_patamar_df())
        table = convert_line_bounds(case, self._make_id_map())
        df = table.to_pandas()

        block_rows = df[df["block_id"].notna()]
        # The fixture declares 2 blocks (patamar 1 and 2).
        assert (block_rows["block_id"] >= 0).all()
        assert (block_rows["block_id"] < 2).all()

    def test_no_patamar_data_emits_only_base_rows(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_line_bounds

        case = self._make_case(tmp_path, pd.DataFrame())
        table = convert_line_bounds(case, self._make_id_map())
        df = table.to_pandas()

        assert df["block_id"].isna().all()
        assert len(df) == 3 * 24


# ---------------------------------------------------------------------------
# line_bounds zero-capability.
#
# The synthetic shape tests above (``TestConvertLineBounds``) pin the folding
# mechanics on a small hand-built fixture. This class pins one more claim: a
# synthetic zero block factor -- unrepresentable in the deleted
# strictly-positive-factor encoding -- converts to an ordinary
# ``direct_mw == 0.0`` bound without raising.
# ---------------------------------------------------------------------------


def _newave_raw_factor_tables(
    factors_df: pd.DataFrame,
) -> tuple[
    dict[tuple[int, int, int, int, int], float],
    dict[tuple[int, int, int, int, int], float],
    dict[tuple[int, int, int, int], float],
    dict[tuple[int, int, int, int], float],
]:
    """Independent per-block direct/reverse factor tables read straight off
    ``patamar.dat`` -- built fresh here, never touching
    ``convert_line_bounds``'s own ``direct_factor_map``/``last_direct_factor``
    state.

    Returns ``(raw_direct, raw_reverse, latest_direct, latest_reverse)``:
    the first two keyed ``(src, tgt, year, month, block_id)`` for an exact
    dated hit, the last two keyed ``(src, tgt, month, block_id)`` holding the
    most recent year on file for that calendar month (the seasonal-repeat
    fallback the module docstring documents for post-study stages).
    """
    raw_direct: dict[tuple[int, int, int, int, int], float] = {}
    raw_reverse: dict[tuple[int, int, int, int, int], float] = {}
    for _, row in factors_df.iterrows():
        de, para = int(row["submercado_de"]), int(row["submercado_para"])
        block_id = int(row["patamar"]) - 1
        year, month = int(row["data"].year), int(row["data"].month)
        val = float(row["valor"])
        src, tgt = (de, para) if de < para else (para, de)
        key = (src, tgt, year, month, block_id)
        if de < para:
            raw_direct[key] = val
        else:
            raw_reverse[key] = val

    def _latest_by_month(
        raw: dict[tuple[int, int, int, int, int], float],
    ) -> dict[tuple[int, int, int, int], float]:
        latest: dict[tuple[int, int, int, int], tuple[int, float]] = {}
        for (src, tgt, year, month, block_id), val in raw.items():
            k = (src, tgt, month, block_id)
            cur = latest.get(k)
            if cur is None or year > cur[0]:
                latest[k] = (year, val)
        return {k: v for k, (_, v) in latest.items()}

    return (
        raw_direct,
        raw_reverse,
        _latest_by_month(raw_direct),
        _latest_by_month(raw_reverse),
    )


def _newave_expected_factor(
    raw: dict[tuple[int, int, int, int, int], float],
    latest_by_month: dict[tuple[int, int, int, int], float],
    src: int,
    tgt: int,
    year: int,
    month: int,
    block_id: int,
    *,
    is_post_study: bool,
) -> float:
    """The documented factor-resolution rule (``convert_line_bounds``'s own
    docstring): post-study stages seasonally repeat the latest recorded
    value for the same calendar month; study-period stages take an exact
    ``(year, month)`` hit, else fall back to the same seasonal repeat, else
    the neutral factor ``1.0`` (uniform, no override).
    """
    if is_post_study:
        return latest_by_month.get((src, tgt, month, block_id), 1.0)
    exact = raw.get((src, tgt, year, month, block_id))
    if exact is not None:
        return exact
    return latest_by_month.get((src, tgt, month, block_id), 1.0)


class TestConvertLineBoundsZeroCapability:
    """``direct_mw = 0.0`` is an ordinary novomodelo bound. No current deck
    records a zero exchange factor (measured: 1152 factors across the converted
    example cases, zero zeros, min 0.5582), so only a synthetic fixture can pin
    it."""

    def _make_id_map(self) -> NewaveIdMap:
        return NewaveIdMap(subsystem_ids=[1, 2, 99], hydro_codes=[], thermal_codes=[])

    def _make_case(self, tmp_path: Path, patamar_df: pd.DataFrame) -> NewaveCase:
        dger = MagicMock()
        dger.mes_inicio_estudo = 1
        dger.ano_inicio_estudo = 2023
        patamar = MagicMock()
        patamar.intercambio_patamares = patamar_df
        return make_case(
            tmp_path, sistema=_make_sistema_mock(), dger=dger, patamar=patamar
        )

    def test_zero_block_factor_converts_without_raising(self, tmp_path: Path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_line_bounds

        d = datetime.datetime(2023, 1, 1)
        patamar_df = pd.DataFrame(
            [
                # Line (1, 2) [line_id=0]: block 0's direct factor is
                # exactly zero -- a line fully out in that block, the shape
                # the deleted strictly-positive factor encoding could never
                # represent. Block 1 is non-zero and distinct from 1.0, to
                # prove it is genuinely unaffected rather than coincidentally
                # matching the base.
                {
                    "submercado_de": 1,
                    "submercado_para": 2,
                    "patamar": 1,
                    "data": d,
                    "valor": 0.0,
                },
                {
                    "submercado_de": 1,
                    "submercado_para": 2,
                    "patamar": 2,
                    "data": d,
                    "valor": 0.75,
                },
            ]
        )
        case = self._make_case(tmp_path, patamar_df)

        table = convert_line_bounds(case, self._make_id_map())
        df = table.to_pandas()

        # Base for line (1, 2) at stage 0: direct=3000.0, reverse=2500.0
        # (see `_make_intercambio_df`).
        zero_row = df[
            (df["line_id"] == 0) & (df["stage_id"] == 0) & (df["block_id"] == 0)
        ]
        assert len(zero_row) == 1
        assert zero_row.iloc[0]["direct_mw"] == 0.0
        # The reverse direction has no patamar row for this block => factor
        # 1.0 => untouched by the zero direct factor.
        assert zero_row.iloc[0]["reverse_mw"] == pytest.approx(2500.0)

        other_block = df[
            (df["line_id"] == 0) & (df["stage_id"] == 0) & (df["block_id"] == 1)
        ]
        assert len(other_block) == 1
        assert other_block.iloc[0]["direct_mw"] == pytest.approx(
            3000.0 * 0.75, rel=1e-9
        )


# ---------------------------------------------------------------------------
# Line bounds on a shortened horizon: January 2024 deck, three study years
# and one post-study year, so stage s is month s of 2024 onwards.
# ---------------------------------------------------------------------------


def _stage_date(stage: int) -> datetime.datetime:
    return datetime.datetime(2024 + stage // 12, stage % 12 + 1, 1)


def _limit_rows(
    pair: tuple[int, int], stages: range, base: float = 1000.0
) -> list[dict]:
    """Direct limits of ``base + stage`` MW, one row per stage."""
    return [
        {
            "submercado_de": pair[0],
            "submercado_para": pair[1],
            "flag": 0,
            "sentido": 0,
            "data": _stage_date(s),
            "valor": base + s,
        }
        for s in stages
    ]


def _factor_rows(stages: range, value: Callable[[int], float]) -> list[dict]:
    """Block 1 direct factors of pair (1, 2), one row per stage."""
    return [
        {
            "submercado_de": 1,
            "submercado_para": 2,
            "patamar": 1,
            "data": _stage_date(s),
            "valor": value(s),
        }
        for s in stages
    ]


class TestConvertLineBoundsShortened:
    def _make_case(
        self,
        tmp_path: Path,
        limits: list[dict],
        factors: list[dict],
        study_months: int | None,
    ) -> NewaveCase:
        dger = _make_dger_mock(2024, 1, 3)
        dger.num_anos_pos_estudo = 1
        sistema = MagicMock()
        sistema.limites_intercambio = pd.DataFrame(limits)
        patamar = MagicMock()
        patamar.intercambio_patamares = pd.DataFrame(factors)
        return make_case(
            tmp_path,
            sistema=sistema,
            dger=dger,
            patamar=patamar,
            horizon=study_horizon(dger, study_months=study_months),
        )

    def _convert(self, case: NewaveCase) -> pd.DataFrame:
        from novomodelo_bridge.newave.converters.network import convert_line_bounds

        id_map = NewaveIdMap(subsystem_ids=[1, 2, 3], hydro_codes=[], thermal_codes=[])
        return convert_line_bounds(case, id_map).to_pandas()

    def test_post_study_freezes_at_the_last_study_stage(self, tmp_path) -> None:
        case = self._make_case(tmp_path, _limit_rows((1, 2), range(36)), [], 18)

        df = self._convert(case)

        base = df[df["block_id"].isna()].set_index("stage_id")["direct_mw"]
        assert base.to_dict() == {s: 1000.0 + min(s, 17) for s in range(30)}

    def test_change_at_the_last_study_stage_is_frozen(self, tmp_path) -> None:
        case = self._make_case(tmp_path, _limit_rows((1, 2), range(36)), [], 19)

        df = self._convert(case)

        base = df[df["block_id"].isna()].set_index("stage_id")["direct_mw"]
        assert base.to_dict() == {s: 1000.0 + min(s, 18) for s in range(31)}

    def test_pair_listed_after_the_transition_carries_no_flow(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import line_ids

        limits = _limit_rows((1, 2), range(36)) + _limit_rows(
            (1, 3), range(18, 36), base=500.0
        )
        case = self._make_case(tmp_path, limits, [], 18)
        whole_deck_id = line_ids(self._make_case(tmp_path, limits, [], None))[(1, 3)]

        df = self._convert(case)

        assert line_ids(case)[(1, 3)] == whole_deck_id
        dormant = df[(df["line_id"] == whole_deck_id) & df["block_id"].isna()]
        assert list(dormant["stage_id"]) == list(range(30))
        assert (dormant["direct_mw"] == 0.0).all()
        assert (dormant["reverse_mw"] == 0.0).all()

    def test_block_factors_repeat_the_window(self, tmp_path) -> None:
        factors = _factor_rows(range(36), lambda s: 0.5 + s / 100)
        case = self._make_case(tmp_path, _limit_rows((1, 2), range(36)), factors, 18)

        df = self._convert(case)

        block0 = df[df["block_id"] == 0].set_index("stage_id")["direct_mw"]
        for t in range(18, 30):
            window_stage = case.horizon.post_study_source_stage(t, seasonalize=True)
            assert window_stage is not None
            assert block0[t] == pytest.approx(1017 * (0.5 + window_stage / 100))

    def test_absent_factor_table_emits_only_base_rows(self, tmp_path) -> None:
        case = self._make_case(tmp_path, _limit_rows((1, 2), range(36)), [], 18)
        case.patamar.intercambio_patamares = None  # ty: ignore[invalid-assignment] a deck without the table

        df = self._convert(case)

        assert df["block_id"].isna().all()
        assert len(df) == 30

    def test_post_study_factor_rows_are_read_only_at_the_deck_length(
        self, tmp_path
    ) -> None:
        limits = _limit_rows((1, 2), range(36))
        factors = _factor_rows(range(36), lambda s: 0.5 + s / 100) + _factor_rows(
            range(36, 48), lambda s: 0.3
        )

        deck_length = self._convert(self._make_case(tmp_path, limits, factors, None))
        one_short_case = self._make_case(tmp_path, limits, factors, 35)
        one_short = self._convert(one_short_case)

        block0 = deck_length[deck_length["block_id"] == 0].set_index("stage_id")
        assert block0.loc[36:47, "direct_mw"].to_list() == pytest.approx(
            [1035 * 0.3] * 12
        )
        block0 = one_short[one_short["block_id"] == 0].set_index("stage_id")
        for t in range(35, 47):
            window_stage = one_short_case.horizon.post_study_source_stage(
                t, seasonalize=True
            )
            assert window_stage is not None
            assert block0.loc[t, "direct_mw"] == pytest.approx(
                1034 * (0.5 + window_stage / 100)
            )


class TestRowsBeforeCutoff:
    @staticmethod
    def _dger(deck_post_study_years: int) -> MagicMock:
        dger = _make_dger_mock(2024, 1, 3)
        dger.num_anos_pos_estudo = deck_post_study_years
        return dger

    @staticmethod
    def _frame() -> pd.DataFrame:
        return pd.DataFrame(
            {"data": [_stage_date(s) for s in (47, 48, 59, 60)], "valor": 1.0}
        )

    def _kept_stages(
        self, deck_post_study_years: int, post_study_months: int
    ) -> list[int]:
        from novomodelo_bridge.newave.converters.network import _rows_before_cutoff

        horizon = study_horizon(
            self._dger(deck_post_study_years), post_study_months=post_study_months
        )
        kept = _rows_before_cutoff(self._frame(), horizon)
        return [horizon.stage_of(dt.year, dt.month) for dt in kept["data"]]

    @pytest.mark.parametrize(
        ("post_study_months", "kept"),
        [
            pytest.param(12, [47], id="one-year"),
            pytest.param(18, [47, 48], id="part-year"),
        ],
    )
    def test_cut_months_leave_out_the_rows_at_or_after_the_horizon_end(
        self, post_study_months, kept
    ) -> None:
        assert self._kept_stages(2, post_study_months) == kept

    @pytest.mark.parametrize(
        "post_study_months",
        [pytest.param(24, id="two-years"), pytest.param(18, id="part-year")],
    )
    def test_added_months_leave_out_the_rows_at_or_after_the_decks_end(
        self, post_study_months
    ) -> None:
        assert self._kept_stages(1, post_study_months) == [47]

    def test_the_decks_horizon_returns_the_frame_itself(self) -> None:
        from novomodelo_bridge.newave.converters.network import _rows_before_cutoff

        dger = self._dger(2)
        frame = self._frame()

        for post_study_months in (None, 24):
            horizon = study_horizon(dger, post_study_months=post_study_months)
            assert _rows_before_cutoff(frame, horizon) is frame

    @pytest.mark.parametrize(
        ("deck_post_study_years", "study_months", "post_study_months", "kept_years"),
        [
            pytest.param(
                2, None, 12, [2024, 2027, POST_STUDY_YEAR], id="below-the-deck"
            ),
            pytest.param(
                1, None, 24, [2024, 2027, POST_STUDY_YEAR], id="above-the-deck"
            ),
            pytest.param(1, 20, None, [2024], id="shortened-study"),
        ],
    )
    def test_post_study_rows_are_left_out_only_by_a_shortened_study(
        self, deck_post_study_years, study_months, post_study_months, kept_years
    ) -> None:
        from novomodelo_bridge.newave.converters.network import _rows_before_cutoff

        horizon = study_horizon(
            self._dger(deck_post_study_years),
            study_months=study_months,
            post_study_months=post_study_months,
        )
        frame = pd.DataFrame(
            {
                "data": [
                    _stage_date(10),
                    _stage_date(47),
                    datetime.datetime(POST_STUDY_YEAR, 1, 1),
                ],
                "valor": 1.0,
            }
        )

        kept = _rows_before_cutoff(frame, horizon)

        assert [dt.year for dt in kept["data"]] == kept_years


def _ncs_rows(
    block: int, stages: range, value: Callable[[int], float], sub: int = 1
) -> list[dict]:
    return [
        {
            "codigo_submercado": sub,
            "indice_bloco": block,
            "fonte": "PCH",
            "data": _stage_date(s),
            "valor": value(s),
        }
        for s in stages
    ]


def _ncs_pos_rows(block: int, value: float) -> list[dict]:
    return [
        {
            "codigo_submercado": 1,
            "indice_bloco": block,
            "fonte": "PCH",
            "data": datetime.datetime(POST_STUDY_YEAR, month, 1),
            "valor": value,
        }
        for month in range(1, 13)
    ]


def _ncs_factor_rows(stages: range, value: Callable[[int], float]) -> list[dict]:
    return [
        {
            "codigo_submercado": 1,
            "indice_bloco": 1,
            "patamar": 1,
            "data": _stage_date(s),
            "valor": value(s),
        }
        for s in stages
    ]


def _ncs_pos_factor_rows(value: float) -> list[dict]:
    return [
        {
            "codigo_submercado": 1,
            "indice_bloco": 1,
            "patamar": 1,
            "data": datetime.datetime(POST_STUDY_YEAR, month, 1),
            "valor": value,
        }
        for month in range(1, 13)
    ]


class TestNcsShortenedHorizon:
    _ID_MAP = NewaveIdMap(subsystem_ids=[1, 2], hydro_codes=[], thermal_codes=[])

    def _make_case(
        self,
        tmp_path: Path,
        ncs_rows: list[dict],
        factor_rows: list[dict],
        study_months: int | None,
        *,
        post_study_months: int | None = None,
        num_anos_pos: int = 1,
    ) -> NewaveCase:
        dger = _make_dger_mock(2024, 1, 3)
        dger.num_anos_pos_estudo = num_anos_pos
        dger.ano_inicial_historico = 1931
        sistema = MagicMock()
        sistema.geracao_usinas_nao_simuladas = pd.DataFrame(ncs_rows)
        patamar = MagicMock()
        patamar.usinas_nao_simuladas = pd.DataFrame(factor_rows)
        patamar.numero_patamares = 1
        return make_case(
            tmp_path,
            sistema=sistema,
            dger=dger,
            patamar=patamar,
            horizon=study_horizon(
                dger, study_months=study_months, post_study_months=post_study_months
            ),
        )

    def _sources(self, case: NewaveCase) -> list[dict]:
        from novomodelo_bridge.newave.converters.network import (
            convert_non_controllable_sources,
        )

        doc = convert_non_controllable_sources(case, self._ID_MAP)
        return doc["non_controllable_sources"]

    def _stats(self, case: NewaveCase) -> pd.DataFrame:
        from novomodelo_bridge.newave.converters.network import convert_ncs_stats

        return convert_ncs_stats(case, self._ID_MAP).to_pandas()

    def _means(self, case: NewaveCase) -> dict[Hashable, dict[int, float]]:
        stats = self._stats(case)
        return {
            ncs_id: rows.set_index("stage_id")["mean"].to_dict()
            for ncs_id, rows in stats.groupby("ncs_id")
        }

    def _factor_rows(self, case: NewaveCase) -> list[dict]:
        from novomodelo_bridge.newave.converters.network import convert_ncs_factors

        return convert_ncs_factors(case, self._ID_MAP)["non_controllable_factors"]

    def _factors(self, case: NewaveCase) -> dict[int, float]:
        return {
            r["stage_id"]: r["block_factors"][0]["factor"]
            for r in self._factor_rows(case)
            if r["ncs_id"] == 0
        }

    def test_post_study_generation_repeats_the_window(self, tmp_path) -> None:
        rows = _ncs_rows(1, range(36), lambda s: 200.0 + s) + _ncs_pos_rows(1, 400.0)
        case = self._make_case(tmp_path, rows, [], 20)

        means = self._means(case)[0]

        assert self._sources(case)[0]["max_generation_mw"] == 400.0
        for s in range(20):
            assert means[s] == pytest.approx((200 + s) / 400)
        for t in range(20, 32):
            window_stage = case.horizon.post_study_source_stage(t, seasonalize=True)
            assert window_stage is not None
            assert means[t] == pytest.approx((200 + window_stage) / 400)

    def test_full_horizon_reads_pos(self, tmp_path) -> None:
        rows = _ncs_rows(1, range(36), lambda s: 200.0 + s) + _ncs_pos_rows(1, 400.0)

        deck_length = self._means(self._make_case(tmp_path, rows, [], None))[0]
        one_short_case = self._make_case(tmp_path, rows, [], 35)
        one_short = self._means(one_short_case)[0]

        assert [deck_length[t] for t in range(36, 48)] == [1.0] * 12
        for t in range(35, 47):
            window_stage = one_short_case.horizon.post_study_source_stage(
                t, seasonalize=True
            )
            assert window_stage is not None
            assert one_short[t] == pytest.approx((200 + window_stage) / 400)
            assert one_short[t] != 1.0

    def test_block_listed_after_the_transition_keeps_its_id_and_does_not_generate(
        self, tmp_path
    ) -> None:
        rows = (
            _ncs_rows(1, range(36), lambda s: 200.0 + s)
            + _ncs_pos_rows(1, 400.0)
            + _ncs_rows(2, range(24, 36), lambda s: 50.0 + s)
        )
        case = self._make_case(tmp_path, rows, [], 20)

        sources = self._sources(case)
        means = self._means(case)

        assert sources == self._sources(self._make_case(tmp_path, rows, [], None))
        assert [n["max_generation_mw"] for n in sources] == [400.0, 85.0]
        assert means[1] == dict.fromkeys(range(20, 32), 0.0)

    def test_post_study_ignores_generation_listed_in_the_cut_months(
        self, tmp_path
    ) -> None:
        rows = _ncs_rows(1, range(60), lambda s: 200.0 + s)
        case = self._make_case(
            tmp_path, rows, [], None, post_study_months=12, num_anos_pos=2
        )

        means = self._means(case)[0]

        assert self._sources(case)[0]["max_generation_mw"] == 259.0
        assert len(means) == 48
        for s in range(48):
            assert means[s] == pytest.approx((200 + s) / 259)

    @pytest.mark.parametrize(
        "post_study_months",
        [pytest.param(6, id="below-the-deck"), pytest.param(24, id="above-the-deck")],
    )
    def test_post_study_generation_is_kept_when_only_the_post_study_length_changes(
        self, tmp_path, post_study_months
    ) -> None:
        rows = _ncs_rows(1, range(36), lambda s: 200.0 + s) + _ncs_pos_rows(1, 400.0)
        case = self._make_case(
            tmp_path, rows, [], None, post_study_months=post_study_months
        )

        means = self._means(case)[0]

        assert len(means) == 36 + post_study_months
        assert means[35] == pytest.approx(235 / 400)
        for t in range(36, 36 + post_study_months):
            assert means[t] == 1.0

    @pytest.mark.parametrize(
        ("num_anos_pos", "study_months", "post_study_months", "block_2", "stages"),
        [
            pytest.param(2, None, 12, range(48, 60), 48, id="cut-months"),
            pytest.param(
                1, 20, 0, range(24, 36), 20, id="shortened-without-post-study"
            ),
        ],
    )
    def test_block_listed_only_from_the_cutoff_is_written_at_zero_on_every_stage(
        self,
        tmp_path,
        num_anos_pos,
        study_months,
        post_study_months,
        block_2,
        stages,
    ) -> None:
        rows = _ncs_rows(1, range(36 + 12 * num_anos_pos), lambda s: 200.0 + s)
        rows += _ncs_rows(2, block_2, lambda s: 50.0 + s)
        case = self._make_case(
            tmp_path,
            rows,
            [],
            study_months,
            post_study_months=post_study_months,
            num_anos_pos=num_anos_pos,
        )

        stats = self._stats(case)
        block_2_stats = stats[stats["ncs_id"] == 1]

        assert block_2_stats.set_index("stage_id")["mean"].to_dict() == dict.fromkeys(
            range(stages), 0.0
        )
        assert (block_2_stats["std"] == 0.0).all()
        deck = self._make_case(tmp_path, rows, [], None, num_anos_pos=num_anos_pos)
        assert self._sources(case) == self._sources(deck)

    @pytest.mark.parametrize("study_months", [12, 20, 35])
    def test_entity_set_and_ids_do_not_depend_on_the_study_months(
        self, tmp_path, study_months
    ) -> None:
        rows = (
            _ncs_rows(1, range(30, 36), lambda s: 100.0 + s)
            + _ncs_rows(2, range(36), lambda s: 200.0 + s)
            + _ncs_pos_rows(2, 400.0)
            + _ncs_rows(1, range(36), lambda s: 300.0, sub=2)
        )
        factors = _ncs_factor_rows(range(36), lambda s: 0.5)
        case = self._make_case(tmp_path, rows, factors, study_months)

        sources = self._sources(case)

        assert sources == self._sources(self._make_case(tmp_path, rows, factors, None))
        assert [n["id"] for n in sources] == [0, 1, 2]
        assert set(self._means(case)) == {0, 1, 2}
        assert {r["ncs_id"] for r in self._factor_rows(case)} == {0, 1, 2}

    def test_post_study_factors_repeat_the_window(self, tmp_path) -> None:
        ncs = _ncs_rows(1, range(36), lambda s: 200.0)
        factors = _ncs_factor_rows(
            range(36), lambda s: 0.5 + s / 100
        ) + _ncs_pos_factor_rows(0.2)
        case = self._make_case(tmp_path, ncs, factors, 20)

        shortened = self._factors(case)
        deck_length = self._factors(self._make_case(tmp_path, ncs, factors, None))
        one_short_case = self._make_case(tmp_path, ncs, factors, 35)
        one_short = self._factors(one_short_case)

        for s in range(20):
            assert shortened[s] == pytest.approx(0.5 + s / 100)
        for t in range(20, 32):
            window_stage = case.horizon.post_study_source_stage(t, seasonalize=True)
            assert window_stage is not None
            assert shortened[t] == pytest.approx(0.5 + window_stage / 100)
        assert [deck_length[t] for t in range(36, 48)] == [0.2] * 12
        for t in range(35, 47):
            window_stage = one_short_case.horizon.post_study_source_stage(
                t, seasonalize=True
            )
            assert window_stage is not None
            assert one_short[t] == pytest.approx(0.5 + window_stage / 100)
            assert one_short[t] != 0.2

    def test_a_zero_ncs_factor_is_written_as_zero(self, tmp_path) -> None:
        ncs = _ncs_rows(1, range(36), lambda s: 200.0)
        factors = _ncs_factor_rows(range(36), lambda s: 0.0 if s % 2 == 0 else 0.8)
        case = self._make_case(tmp_path, ncs, factors, None)

        written = self._factors(case)

        for s in range(36):
            assert written[s] == (0.0 if s % 2 == 0 else 0.8)


# ---------------------------------------------------------------------------
# Penalties conversion
# ---------------------------------------------------------------------------


class TestConvertPenalties:
    def test_returns_required_keys(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_penalties

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_penalties(
            case,
            max_accumulated_productivity=1.0,
            prod_media_sin=1.0,
            micro_penalties=DEFAULT_MICRO_PENALTIES,
        )
        for key in ("bus", "hydro", "line", "non_controllable_source"):
            assert key in result

    def test_the_global_deficit_cost_is_the_first_tier_of_the_lowest_code_real_submarket(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.network import convert_penalties

        deficit = pd.concat(
            [_deficit_rows((0, "FICT", 1, [100.0, 100.0])), _make_deficit_df()],
            ignore_index=True,
        )
        case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))
        result = convert_penalties(
            case,
            max_accumulated_productivity=1.0,
            prod_media_sin=1.0,
            micro_penalties=DEFAULT_MICRO_PENALTIES,
        )
        seg = result["bus"]["deficit_segments"][0]
        assert seg["cost"] == pytest.approx(500.0)

    def test_tiers_past_the_declared_count_leave_the_penalties_unchanged(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.network import convert_penalties

        frame = _make_deficit_df(n_patamares=2)
        past_the_count = _deficit_rows((1, "SE", 0, [500.0, 1000.0, 9999.0])).iloc[[2]]
        with_tier_3 = pd.concat([frame, past_the_count], ignore_index=True)

        def penalties(deficit: pd.DataFrame) -> dict:
            case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))
            return convert_penalties(
                case,
                max_accumulated_productivity=1.0,
                prod_media_sin=1.0,
                micro_penalties=DEFAULT_MICRO_PENALTIES,
            )

        assert penalties(with_tier_3) == penalties(frame)

    def test_hydro_has_all_penalty_fields(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_penalties

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_penalties(
            case,
            max_accumulated_productivity=1.0,
            prod_media_sin=1.0,
            micro_penalties=DEFAULT_MICRO_PENALTIES,
        )
        required = {
            "spillage_cost",
            "turbined_cost",
            "diversion_cost",
            "storage_violation_below_cost",
            "filling_target_violation_cost",
            "turbined_violation_below_cost",
            "outflow_violation_below_cost",
            "outflow_violation_above_cost",
            "generation_violation_below_cost",
            "fpha_violation_cost",
            "evaporation_violation_cost",
            "water_withdrawal_violation_cost",
            "inflow_nonnegativity_cost",
        }
        assert required == set(result["hydro"].keys())

    def test_the_given_micro_penalties_price_the_bus_line_and_hydro_costs(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.network import convert_penalties

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_penalties(
            case,
            max_accumulated_productivity=1.0,
            prod_media_sin=2.0,
            micro_penalties=_GIVEN_MICRO_PENALTIES,
        )

        hydro = result["hydro"]
        assert result["bus"]["excess_cost"] == 0.0006
        assert result["line"] == {"exchange_cost": 0.0004}
        assert (hydro["spillage_cost"], hydro["turbined_cost"]) == (0.0008, 0.001)
        assert hydro["diversion_cost"] == 0.0
        assert result["non_controllable_source"] == {"curtailment_cost": 0.0}

    def test_ncs_curtailment_is_free(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_penalties

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_penalties(
            case,
            max_accumulated_productivity=1.0,
            prod_media_sin=1.0,
            micro_penalties=DEFAULT_MICRO_PENALTIES,
        )
        assert result["non_controllable_source"] == {"curtailment_cost": 0.0}


class TestHardTierCost:
    def test_hard_tier_cost_is_ten_times_the_deficit(self) -> None:
        from novomodelo_bridge.newave.converters.network import hard_tier_cost

        assert hard_tier_cost(500.0) == 5000.0
        assert hard_tier_cost(0.0) == 0.0


class TestHydroPenaltyCosts:
    """The pure ρ-scaling helper shared by the base and per-stage paths."""

    def test_flow_penalties_scale_linearly_with_rho_avg(self) -> None:
        from novomodelo_bridge.core.penalties import SOURCE_FLOW_MICRO_PENALTIES
        from novomodelo_bridge.newave.converters.network import hydro_penalty_block

        single = hydro_penalty_block(
            rho_avg=1.0,
            rho_max_acum=2.0,
            penalid_costs={},
            max_deficit_cost=100.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        double = hydro_penalty_block(
            rho_avg=2.0,
            rho_max_acum=2.0,
            penalid_costs={},
            max_deficit_cost=100.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        # spillage_cost = the spillage micro-penalty * rho_avg → doubles with rho_avg.
        assert single["spillage_cost"] == pytest.approx(
            SOURCE_FLOW_MICRO_PENALTIES.spillage * 1.0
        )
        assert double["spillage_cost"] == pytest.approx(2.0 * single["spillage_cost"])
        # water_withdrawal uses rho_max_acum (held fixed) → unchanged.
        assert double["water_withdrawal_violation_cost"] == pytest.approx(
            single["water_withdrawal_violation_cost"]
        )

    def test_water_withdrawal_scales_with_rho_max_acum(self) -> None:
        from novomodelo_bridge.newave.converters.network import hydro_penalty_block

        low = hydro_penalty_block(
            rho_avg=1.0,
            rho_max_acum=1.0,
            penalid_costs={},
            max_deficit_cost=100.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        high = hydro_penalty_block(
            rho_avg=1.0,
            rho_max_acum=3.0,
            penalid_costs={},
            max_deficit_cost=100.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        assert high["water_withdrawal_violation_cost"] == pytest.approx(
            3.0 * low["water_withdrawal_violation_cost"]
        )
        # spillage (rho_avg only) is unaffected by rho_max_acum.
        assert high["spillage_cost"] == pytest.approx(low["spillage_cost"])

    def test_storage_floor_derived_from_deficit_at_evaporation_tier(self) -> None:
        from novomodelo_bridge.core.units import HM3_TO_MWH_PER_RHO
        from novomodelo_bridge.newave.converters.network import (
            hard_tier_cost,
            hydro_penalty_block,
        )

        max_deficit_cost, rho_max_acum = 100.0, 2.0
        costs = hydro_penalty_block(
            rho_avg=1.0,
            rho_max_acum=rho_max_acum,
            penalid_costs={},
            max_deficit_cost=max_deficit_cost,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        # storage == 10 × max_deficit × rho_max_acum × 277.78 (energy-equivalent).
        expected = hard_tier_cost(max_deficit_cost) * rho_max_acum * HM3_TO_MWH_PER_RHO
        assert costs["storage_violation_below_cost"] == pytest.approx(expected)
        # ... which is exactly the evaporation energy-equivalent.
        assert costs["storage_violation_below_cost"] == pytest.approx(
            costs["evaporation_violation_cost"] * HM3_TO_MWH_PER_RHO
        )

    def test_filling_target_derived_a_little_below_deficit(self) -> None:
        from novomodelo_bridge.core.penalties import _FILLING_TARGET_DEFICIT_FRACTION
        from novomodelo_bridge.core.units import HM3_TO_MWH_PER_RHO
        from novomodelo_bridge.newave.converters.network import hydro_penalty_block

        max_deficit_cost, rho_max_acum = 100.0, 2.0
        costs = hydro_penalty_block(
            rho_avg=1.0,
            rho_max_acum=rho_max_acum,
            penalid_costs={},
            max_deficit_cost=max_deficit_cost,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        expected = (
            _FILLING_TARGET_DEFICIT_FRACTION
            * max_deficit_cost
            * rho_max_acum
            * HM3_TO_MWH_PER_RHO
        )
        assert costs["filling_target_violation_cost"] == pytest.approx(expected)

    def test_storage_floor_is_the_largest_hydro_penalty(self) -> None:
        from novomodelo_bridge.core.units import HM3_TO_MWH_PER_RHO
        from novomodelo_bridge.newave.converters.network import hydro_penalty_block

        costs = hydro_penalty_block(
            rho_avg=1.0,
            rho_max_acum=2.0,
            penalid_costs={},
            max_deficit_cost=100.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        storage = costs["storage_violation_below_cost"]
        # The storage floor is the strictest deterrent: it dominates every other
        # hydro penalty, including the evaporation energy-equivalent it is derived
        # from and the (cheaper) filling target.
        others = [v for k, v in costs.items() if k != "storage_violation_below_cost"]
        assert storage == pytest.approx(max(costs.values()))
        assert all(storage > v for v in others)
        assert storage > costs["evaporation_violation_cost"]
        assert storage > costs["filling_target_violation_cost"]
        # Sanity: the ordering above is the energy-equiv blow-up (×277.78), not a
        # coincidence of the chosen ρ.
        assert storage == pytest.approx(
            costs["evaporation_violation_cost"] * HM3_TO_MWH_PER_RHO
        )

    def test_storage_penalid_volmin_uses_rho_max_acum(self) -> None:
        from novomodelo_bridge.core.units import HM3_TO_MWH_PER_RHO
        from novomodelo_bridge.newave.converters.network import hydro_penalty_block

        volmin_rate = 5.0
        penalid = {"VOLMIN": volmin_rate}
        # rho_avg deliberately != rho_max_acum so the two are distinguishable.
        costs = hydro_penalty_block(
            rho_avg=1.0,
            rho_max_acum=2.0,
            penalid_costs=penalid,
            max_deficit_cost=100.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        assert costs["storage_violation_below_cost"] == pytest.approx(
            volmin_rate * 2.0 * HM3_TO_MWH_PER_RHO
        )
        # Changing rho_avg alone must NOT move the storage floor (rho_max_acum-only).
        moved_rho_avg = hydro_penalty_block(
            rho_avg=9.0,
            rho_max_acum=2.0,
            penalid_costs=penalid,
            max_deficit_cost=100.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        assert moved_rho_avg["storage_violation_below_cost"] == pytest.approx(
            costs["storage_violation_below_cost"]
        )
        # Doubling rho_max_acum doubles the storage floor.
        doubled = hydro_penalty_block(
            rho_avg=1.0,
            rho_max_acum=4.0,
            penalid_costs=penalid,
            max_deficit_cost=100.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        assert doubled["storage_violation_below_cost"] == pytest.approx(
            2.0 * costs["storage_violation_below_cost"]
        )


class TestConvertHydroPenaltyOverrides:
    """Per-stage, SIN-uniform hydro penalty override parquet."""

    @patch(
        "novomodelo_bridge.newave.converters.network._read_penalid_costs",
        return_value={},
    )
    def test_sin_uniform_sparse_per_stage(self, _mock_penalid, tmp_path) -> None:
        from novomodelo_bridge.core.penalties import SOURCE_FLOW_MICRO_PENALTIES
        from novomodelo_bridge.newave.converters.network import (
            convert_hydro_penalty_overrides,
            hydro_penalty_block,
        )

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        # Build the base via the same helper the override diffs against, with
        # the mocked max_deficit_cost (max custo = 500*2 = 1000). Stage 1 then
        # uses exactly the base (ρ_avg=0.6, ρ_max_acum=2.0) → no override.
        base = hydro_penalty_block(
            rho_avg=0.6,
            rho_max_acum=2.0,
            penalid_costs={},
            max_deficit_cost=1000.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        table = convert_hydro_penalty_overrides(
            case,
            hydro_ids=[0, 1],
            base_hydro_penalties=base,
            per_stage_rho_avg=[0.5, 0.6, 0.55],
            per_stage_rho_max_acum=[2.0, 2.0, 2.0],
            micro_penalties=DEFAULT_MICRO_PENALTIES,
        )
        assert table is not None
        df = table.to_pandas()

        # Required key columns + only ρ-scaled columns that differ are present.
        assert {"hydro_id", "stage_id"}.issubset(df.columns)
        assert "generation_violation_below_cost" not in df.columns
        assert "filling_target_violation_cost" not in df.columns
        assert "fpha_violation_cost" not in df.columns

        # Stage 1 matches the base exactly → no rows emitted for it (sparse).
        assert sorted(df["stage_id"].unique().tolist()) == [0, 2]

        # SIN-uniform: both hydros share one value per stage.
        s0 = df[df["stage_id"] == 0]
        assert s0["hydro_id"].tolist() == [0, 1]
        assert s0["spillage_cost"].nunique() == 1
        assert s0["spillage_cost"].iloc[0] == pytest.approx(
            SOURCE_FLOW_MICRO_PENALTIES.spillage * 0.5
        )

        # Output obeys the (hydro_id, stage_id) ordering contract.
        ordered = df.sort_values(["hydro_id", "stage_id"]).reset_index(drop=True)
        assert df.reset_index(drop=True).equals(ordered)

    @patch(
        "novomodelo_bridge.newave.converters.network._read_penalid_costs",
        return_value={},
    )
    def test_the_given_flow_micro_penalties_follow_the_stage_rho(
        self, _mock_penalid, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_hydro_penalty_overrides,
            hydro_penalty_block,
        )

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        default_base = hydro_penalty_block(
            rho_avg=0.6,
            rho_max_acum=2.0,
            penalid_costs={},
            max_deficit_cost=1000.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        table = convert_hydro_penalty_overrides(
            case,
            hydro_ids=[0],
            base_hydro_penalties=default_base,
            per_stage_rho_avg=[0.5, 0.6, 0.55],
            per_stage_rho_max_acum=[2.0, 2.0, 2.0],
            micro_penalties=_GIVEN_MICRO_PENALTIES,
        )
        assert table is not None
        df = table.to_pandas()

        assert df["stage_id"].tolist() == [0, 1, 2]
        assert df["spillage_cost"].tolist() == [
            pytest.approx(0.0004 * rho) for rho in (0.5, 0.6, 0.55)
        ]
        assert df["turbined_cost"].tolist() == [
            pytest.approx(0.0005 * rho) for rho in (0.5, 0.6, 0.55)
        ]
        assert df["diversion_cost"].tolist() == [0.0, 0.0, 0.0]

    @patch(
        "novomodelo_bridge.newave.converters.network._read_penalid_costs",
        return_value={},
    )
    def test_filling_target_follows_per_stage_rho_max_acum(
        self, _mock_penalid, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_hydro_penalty_overrides,
            hydro_penalty_block,
        )

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        base = hydro_penalty_block(
            rho_avg=0.6,
            rho_max_acum=2.0,
            penalid_costs={},
            max_deficit_cost=1000.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        moved = hydro_penalty_block(
            rho_avg=0.6,
            rho_max_acum=3.0,
            penalid_costs={},
            max_deficit_cost=1000.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        table = convert_hydro_penalty_overrides(
            case,
            hydro_ids=[0, 1],
            base_hydro_penalties=base,
            per_stage_rho_avg=[0.6, 0.6, 0.6],
            per_stage_rho_max_acum=[2.0, 2.0, 3.0],
            micro_penalties=DEFAULT_MICRO_PENALTIES,
        )
        assert table is not None
        df = table.to_pandas()

        assert sorted(df["stage_id"].unique().tolist()) == [2]
        assert (
            df["filling_target_violation_cost"].tolist()
            == [pytest.approx(moved["filling_target_violation_cost"])] * 2
        )
        assert (
            df["storage_violation_below_cost"].tolist()
            == [pytest.approx(moved["storage_violation_below_cost"])] * 2
        )
        assert "inflow_nonnegativity_cost" in df.columns
        assert (
            df["inflow_nonnegativity_cost"]
            == df["water_withdrawal_violation_cost"] + 1.0
        ).all()
        assert df["inflow_nonnegativity_cost"].tolist() == [30001.0, 30001.0]
        assert "generation_violation_below_cost" not in df.columns
        assert "fpha_violation_cost" not in df.columns

    @patch(
        "novomodelo_bridge.newave.converters.network._read_penalid_costs",
        return_value={},
    )
    def test_returns_none_when_no_stage_differs(self, _mock_penalid, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_hydro_penalty_overrides,
            hydro_penalty_block,
        )

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        # max_deficit_cost from the mocked deficit df (max custo = 500*2 = 1000).
        base = hydro_penalty_block(
            rho_avg=0.6,
            rho_max_acum=2.0,
            penalid_costs={},
            max_deficit_cost=1000.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )
        # Every stage uses exactly the base ρ → fully sparse → None.
        table = convert_hydro_penalty_overrides(
            case,
            hydro_ids=[0, 1],
            base_hydro_penalties=base,
            per_stage_rho_avg=[0.6, 0.6],
            per_stage_rho_max_acum=[2.0, 2.0],
            micro_penalties=DEFAULT_MICRO_PENALTIES,
        )
        assert table is None

    def test_tiers_past_the_declared_count_leave_the_overrides_unchanged(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.network import (
            convert_hydro_penalty_overrides,
            hydro_penalty_block,
        )

        frame = _make_deficit_df(n_patamares=2)
        past_the_count = _deficit_rows((1, "SE", 0, [500.0, 1000.0, 9999.0])).iloc[[2]]
        with_tier_3 = pd.concat([frame, past_the_count], ignore_index=True)
        base = hydro_penalty_block(
            rho_avg=0.6,
            rho_max_acum=2.0,
            penalid_costs={},
            max_deficit_cost=1000.0,
            flow_micro_penalties=DEFAULT_MICRO_PENALTIES.flow,
        )

        def overrides(deficit: pd.DataFrame) -> pa.Table | None:
            case = make_case(tmp_path, sistema=_make_sistema_mock(deficit, n_tiers=2))
            return convert_hydro_penalty_overrides(
                case,
                hydro_ids=[0, 1],
                base_hydro_penalties=base,
                per_stage_rho_avg=[0.5, 0.6, 0.55],
                per_stage_rho_max_acum=[2.0, 2.0, 2.0],
                micro_penalties=DEFAULT_MICRO_PENALTIES,
            )

        unchanged = overrides(frame)
        assert unchanged is not None
        assert overrides(with_tier_3) == unchanged


class TestNetworkInputFindings:
    """Deck inputs the network converters cannot place are reported, not logged."""

    _ID_MAP = NewaveIdMap(subsystem_ids=[1], hydro_codes=[], thermal_codes=[])

    def test_non_simulated_generation_of_an_undeclared_subsystem(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.core.diagnostics import collect
        from novomodelo_bridge.newave.converters.network import (
            convert_non_controllable_sources,
        )

        sistema = _make_sistema_mock()
        sistema.geracao_usinas_nao_simuladas = pd.DataFrame(
            [
                {
                    "codigo_submercado": sub,
                    "indice_bloco": 1,
                    "fonte": "PCH",
                    "data": datetime.datetime(2024, 1, 1),
                    "valor": 100.0,
                }
                for sub in (1, 9)
            ]
        )
        dger = _make_dger_mock(2024, 1, 1)
        dger.num_anos_pos_estudo = 0
        dger.ano_inicial_historico = 1931
        case = make_case(tmp_path, sistema=sistema, dger=dger)

        with collect() as found:
            result = convert_non_controllable_sources(case, self._ID_MAP)

        assert [n["bus_id"] for n in result["non_controllable_sources"]] == [0]
        [undeclared] = found
        assert undeclared.code == "ncs-subsystem-undeclared"
        assert undeclared.table is not None
        assert undeclared.table.rows == [[9, 1]]

    def test_unreadable_penalty_file_falls_back_to_defaults(self, tmp_path) -> None:
        from novomodelo_bridge.core.diagnostics import collect
        from novomodelo_bridge.newave.converters.network import _read_penalid_costs

        case = make_case(make_nw_files(tmp_path, penalid=tmp_path / "penalid.dat"))

        with (
            patch("novomodelo_bridge.newave.case.Penalid.read", side_effect=ValueError),
            collect() as found,
        ):
            assert _read_penalid_costs(case) == {}

        assert [d.code for d in found] == ["penalid-unreadable"]


# ---------------------------------------------------------------------------
# Micro-penalty values
# ---------------------------------------------------------------------------

_ZERO_REFUSED_ENTRIES = (
    "INTERCAMBIO",
    "VERTIMENTO EM PERIODOS INDIV.",
    "EXCESSO DE ENERGIA",
)
_UNUSED_ENTRIES = (
    "VERTIMENTO FIO DAGUA",
    "VERTIMENTO CONTROLAVEL",
    "CORTE DE GERACAO EOLICA",
)
_ZERO_VALUE = ".000000"
_BLANK_VALUE = ""
_NEGATIVE_VALUE = "-.00010"  # the reader takes columns 33 to 39


class TestMicropenaltyValues:
    """``micropenalty_values``: the file's R$/MWh values, else NEWAVE's defaults."""

    @staticmethod
    def _values(
        tmp_path: Path, entries: Sequence[tuple[str, str]]
    ) -> tuple[MicroPenalties, list[Diagnostic]]:
        from novomodelo_bridge.core.diagnostics import collect
        from novomodelo_bridge.newave.converters.network import micropenalty_values

        path = write_micropenalidades(tmp_path / "micropenalidades.dat", entries)
        case = make_case(make_nw_files(tmp_path, micropenalidades=path))
        with collect() as found:
            return micropenalty_values(case), found

    def test_a_deck_without_the_file_gets_the_defaults_silently(self, tmp_path) -> None:
        from novomodelo_bridge.core.diagnostics import collect
        from novomodelo_bridge.newave.converters.network import (
            DEFAULT_MICRO_PENALTIES,
            micropenalty_values,
        )

        with collect() as found:
            result = micropenalty_values(make_case(tmp_path))

        assert result == DEFAULT_MICRO_PENALTIES
        assert found == []

    def test_the_user_guide_values_are_used_and_reported(self, tmp_path) -> None:
        from novomodelo_bridge.core.diagnostics import Severity
        from novomodelo_bridge.core.penalties import FlowMicroPenalties
        from novomodelo_bridge.newave.converters.network import MicroPenalties

        result, [info] = self._values(tmp_path, MICROPENALIDADES_GUIDE_ENTRIES)

        assert result == MicroPenalties(
            exchange=0.000273,
            excess=0.000355,
            flow=FlowMicroPenalties(
                spillage=0.000300, turbined=0.000333, diversion=0.0
            ),
        )
        assert info.code == "newave-micropenalties-read"
        assert info.severity is Severity.INFO
        assert info.title == "Micro-penalties taken from micropenalidades.dat (8)"
        assert info.remediation is None
        assert info.table is not None
        assert info.table.columns == ["Entry", "Value (R$/MWh)", "Used for"]
        assert info.table.rows == [
            ["INTERCAMBIO", 0.000273, "Exchange between submarkets"],
            ["VERTIMENTO FIO DAGUA", 0.000300, "Not used"],
            ["VERTIMENTO CONTROLAVEL", 0.000327, "Not used"],
            ["VERTIMENTO EM PERIODOS INDIV.", 0.000300, "Spillage at every hydro"],
            ["TURBINAMENTO EM PERIODOS INDIV.", 0.000333, "Turbining at every hydro"],
            ["CORTE DE GERACAO EOLICA", 0.000344, "Not used"],
            ["EXCESSO DE ENERGIA", 0.000355, "Excess energy at every real submarket"],
            ["VOLUME DESV. CANAL DE DESVIO", 0.0, "Diverted water at every hydro"],
        ]

    def test_each_used_entry_feeds_its_own_value_and_the_others_feed_nothing(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.core.penalties import FlowMicroPenalties
        from novomodelo_bridge.newave.converters.network import MicroPenalties

        distinct = [
            (label, f".0000{index}{index}")
            for index, (label, _) in enumerate(MICROPENALIDADES_GUIDE_ENTRIES, start=1)
        ]

        result, _ = self._values(tmp_path, distinct)

        assert result == MicroPenalties(
            exchange=0.000011,
            excess=0.000077,
            flow=FlowMicroPenalties(
                spillage=0.000044, turbined=0.000055, diversion=0.000088
            ),
        )

    def test_an_absent_entry_keeps_its_default_and_a_blank_one_reads_zero(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.core.penalties import FlowMicroPenalties
        from novomodelo_bridge.newave.converters.network import (
            DEFAULT_MICRO_PENALTIES as default,
        )
        from novomodelo_bridge.newave.converters.network import MicroPenalties

        result, [info] = self._values(
            tmp_path,
            [
                ("INTERCAMBIO", ".000400"),
                ("TURBINAMENTO EM PERIODOS INDIV.", _BLANK_VALUE),
            ],
        )

        assert result == MicroPenalties(
            exchange=0.0004,
            excess=default.excess,
            flow=FlowMicroPenalties(
                spillage=default.flow.spillage,
                turbined=0.0,
                diversion=default.flow.diversion,
            ),
        )
        assert info.title == "Micro-penalties taken from micropenalidades.dat (2)"
        assert info.table is not None
        assert [row[:2] for row in info.table.rows] == [
            ["INTERCAMBIO", 0.0004],
            ["TURBINAMENTO EM PERIODOS INDIV.", 0.0],
        ]

    def test_a_file_that_gives_no_entry_changes_nothing_and_is_silent(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.network import DEFAULT_MICRO_PENALTIES

        result, found = self._values(tmp_path, [])

        assert result == DEFAULT_MICRO_PENALTIES
        assert found == []

    @pytest.mark.parametrize(
        "value", [_ZERO_VALUE, _BLANK_VALUE], ids=["zero", "blank"]
    )
    @pytest.mark.parametrize("entry", _ZERO_REFUSED_ENTRIES)
    def test_a_zero_novomodelo_refuses_names_the_file_and_the_entry(
        self, tmp_path, entry: str, value: str
    ) -> None:
        with pytest.raises(UnsupportedSourceError, match="positive") as raised:
            self._values(tmp_path, [(entry, value)])

        assert raised.value.path == "micropenalidades.dat"
        assert raised.value.field == entry
        assert "micropenalidades.dat" in str(raised.value)
        assert entry in str(raised.value)

    @pytest.mark.parametrize(
        "entry",
        [
            *_ZERO_REFUSED_ENTRIES,
            *_UNUSED_ENTRIES,
            "TURBINAMENTO EM PERIODOS INDIV.",
            "VOLUME DESV. CANAL DE DESVIO",
        ],
    )
    def test_a_negative_value_is_malformed_in_every_entry(
        self, tmp_path, entry: str
    ) -> None:
        with pytest.raises(FieldParseError) as raised:
            self._values(tmp_path, [(entry, _NEGATIVE_VALUE)])

        assert raised.value.path == "micropenalidades.dat"
        assert raised.value.field == entry
        assert "micropenalidades.dat" in str(raised.value)
        assert entry in str(raised.value)

    def test_a_refusal_stops_the_conversion_even_when_the_other_entries_are_valid(
        self, tmp_path
    ) -> None:
        entries = [
            (
                label,
                _NEGATIVE_VALUE if label == "VOLUME DESV. CANAL DE DESVIO" else value,
            )
            for label, value in MICROPENALIDADES_GUIDE_ENTRIES
        ]

        with pytest.raises(FieldParseError, match="VOLUME DESV. CANAL DE DESVIO"):
            self._values(tmp_path, entries)

    @pytest.mark.parametrize("entry", _UNUSED_ENTRIES)
    def test_a_zero_in_an_entry_the_conversion_does_not_use_changes_nothing(
        self, tmp_path, entry: str
    ) -> None:
        from novomodelo_bridge.newave.converters.network import DEFAULT_MICRO_PENALTIES

        result, _ = self._values(tmp_path, [(entry, _ZERO_VALUE)])

        assert result == DEFAULT_MICRO_PENALTIES

    @pytest.mark.parametrize(
        ("entry", "field"),
        [
            ("TURBINAMENTO EM PERIODOS INDIV.", "turbined"),
            ("VOLUME DESV. CANAL DE DESVIO", "diversion"),
        ],
    )
    def test_a_zero_turbining_or_diversion_price_converts_as_zero(
        self, tmp_path, entry: str, field: str
    ) -> None:
        from novomodelo_bridge.newave.converters.network import DEFAULT_MICRO_PENALTIES

        result, _ = self._values(tmp_path, [(entry, _ZERO_VALUE)])

        assert getattr(result.flow, field) == 0.0
        assert result.exchange == DEFAULT_MICRO_PENALTIES.exchange
        assert result.excess == DEFAULT_MICRO_PENALTIES.excess

    def test_an_unreadable_file_falls_back_to_the_defaults_with_a_warning(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.core.diagnostics import Severity, collect
        from novomodelo_bridge.newave.converters.network import (
            DEFAULT_MICRO_PENALTIES,
            micropenalty_values,
        )

        case = make_case(
            make_nw_files(tmp_path, micropenalidades=tmp_path / "micropenalidades.dat")
        )

        with (
            patch(
                "novomodelo_bridge.newave.case.Micropenalidades.read",
                side_effect=ValueError,
            ),
            collect() as found,
        ):
            result = micropenalty_values(case)

        assert result == DEFAULT_MICRO_PENALTIES
        [warning] = found
        assert warning.code == "micropenalidades-unreadable"
        assert warning.severity is Severity.WARNING
