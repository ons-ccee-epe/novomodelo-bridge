"""Unit tests for the source model network converter (buses, lines, penalties)."""

from __future__ import annotations

import datetime
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pytest

from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.horizon import POST_STUDY_YEAR, study_horizon
from novomodelo_bridge.newave.id_map import NewaveIdMap
from tests.conftest import make_case, make_nw_files
from tests.newave.conftest import (
    _make_deficit_df,
    _make_dger_mock,
    _make_sistema_mock,
)

_BUS_LOAD_MW = {0: 2000.0, 1: 1000.0, 2: 0.0}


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
        # 3 subsystems total: 1, 2, 99.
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
        for b in result["buses"]:
            assert "deficit_segments" in b
            assert isinstance(b["deficit_segments"], list)
            assert len(b["deficit_segments"]) == 2  # 2 patamares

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
        sistema = MagicMock()
        sistema.custo_deficit = deficit
        case = make_case(tmp_path, sistema=sistema)
        result = convert_buses(
            case, self._make_id_map(), reference_load_mw=_BUS_LOAD_MW
        )
        depths = {
            b["id"]: b["deficit_segments"][0]["depth_mw"] for b in result["buses"]
        }
        assert depths[0] == pytest.approx(0.05 * 2000.0)
        assert depths[1] == pytest.approx(0.05 * 1000.0)

    def test_depths_scaled_from_the_mean_load_are_one_warning(self, tmp_path) -> None:
        from novomodelo_bridge.core import diagnostics as dx
        from novomodelo_bridge.core.diagnostics import Severity
        from novomodelo_bridge.newave.converters.network import convert_buses

        deficit = _make_deficit_df(n_patamares=2)
        deficit.loc[deficit["patamar_deficit"] == 1, "corte"] = 0.05
        sistema = MagicMock()
        sistema.custo_deficit = deficit
        case = make_case(tmp_path, sistema=sistema)

        with dx.collect() as collected:
            convert_buses(case, self._make_id_map(), reference_load_mw=_BUS_LOAD_MW)

        [diag] = collected
        assert diag.code == "deficit-depth-from-mean-load"
        assert diag.severity is Severity.WARNING
        assert diag.table is not None
        assert diag.table.rows == [
            [1, "SE", 1, 0.05, 2000.0, pytest.approx(100.0)],
            [2, "S", 1, 0.05, 1000.0, pytest.approx(50.0)],
            [99, "FICT", 1, 0.05, 0.0, 0.0],
        ]

    def test_a_single_unbounded_segment_reports_no_scaled_depth(self, tmp_path) -> None:
        from novomodelo_bridge.core import diagnostics as dx
        from novomodelo_bridge.newave.converters.network import convert_buses

        sistema = MagicMock()
        sistema.custo_deficit = _make_deficit_df(n_patamares=1)
        case = make_case(tmp_path, sistema=sistema)

        with dx.collect() as collected:
            convert_buses(case, self._make_id_map(), reference_load_mw=_BUS_LOAD_MW)

        assert collected == []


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

        result = convert_lines(self._make_case(tmp_path), self._make_id_map())
        assert "lines" in result

    def test_line_count_three_pairs(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_lines

        result = convert_lines(self._make_case(tmp_path), self._make_id_map())
        assert len(result["lines"]) == 3

    def test_line_capacity_structure(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_lines

        result = convert_lines(self._make_case(tmp_path), self._make_id_map())
        for line in result["lines"]:
            assert "capacity" in line
            assert "direct_mw" in line["capacity"]
            assert "reverse_mw" in line["capacity"]
            assert "source_bus_id" in line
            assert "target_bus_id" in line

    def test_line_ids_sequential(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_lines

        result = convert_lines(self._make_case(tmp_path), self._make_id_map())
        ids = [ln["id"] for ln in result["lines"]]
        assert ids == list(range(len(ids)))

    def test_first_month_used_for_capacity(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_lines

        result = convert_lines(self._make_case(tmp_path), self._make_id_map())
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

        id_map = NewaveIdMap(
            subsystem_ids=[1, 2, 99],
            hydro_codes=[],
            thermal_codes=[],
        )
        result = convert_lines(self._make_case(tmp_path), id_map)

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

    def _case_with_rows(self, tmp_path, rows: list[dict]) -> NewaveCase:
        import datetime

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

        (line,) = convert_lines(case, self._make_id_map())["lines"]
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

        (line,) = convert_lines(case, self._make_id_map())["lines"]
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
    import datetime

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
        import datetime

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

        table = convert_line_bounds(case, self._make_id_map())  # must not raise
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
            assert block0[t] == pytest.approx(1017 * (0.5 + window_stage / 100))

    def test_absent_factor_table_emits_only_base_rows(self, tmp_path) -> None:
        case = self._make_case(tmp_path, _limit_rows((1, 2), range(36)), [], 18)
        case.patamar.intercambio_patamares = None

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

    def _means(self, case: NewaveCase) -> dict[int, dict[int, float]]:
        from novomodelo_bridge.newave.converters.network import convert_ncs_stats

        stats = convert_ncs_stats(case, self._ID_MAP).to_pandas()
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
            assert shortened[t] == pytest.approx(0.5 + window_stage / 100)
        assert [deck_length[t] for t in range(36, 48)] == [0.2] * 12
        for t in range(35, 47):
            window_stage = one_short_case.horizon.post_study_source_stage(
                t, seasonalize=True
            )
            assert one_short[t] == pytest.approx(0.5 + window_stage / 100)
            assert one_short[t] != 0.2


# ---------------------------------------------------------------------------
# Penalties conversion
# ---------------------------------------------------------------------------


class TestConvertPenalties:
    def test_returns_required_keys(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_penalties

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_penalties(
            case, max_accumulated_productivity=1.0, prod_media_sin=1.0
        )
        for key in ("bus", "hydro", "line", "non_controllable_source"):
            assert key in result

    def test_bus_deficit_uses_first_subsystem_first_tier(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_penalties

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_penalties(
            case, max_accumulated_productivity=1.0, prod_media_sin=1.0
        )
        # First subsystem=1, patamar=1: custo = 500.0*1 = 500.0
        seg = result["bus"]["deficit_segments"][0]
        assert seg["cost"] == pytest.approx(500.0)

    def test_hydro_has_all_penalty_fields(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_penalties

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_penalties(
            case, max_accumulated_productivity=1.0, prod_media_sin=1.0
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

    def test_ncs_curtailment_is_free(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.network import convert_penalties

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        result = convert_penalties(
            case, max_accumulated_productivity=1.0, prod_media_sin=1.0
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
        from novomodelo_bridge.core.penalties import _PEVERT
        from novomodelo_bridge.newave.converters.network import hydro_penalty_block

        single = hydro_penalty_block(
            rho_avg=1.0, rho_max_acum=2.0, penalid_costs={}, max_deficit_cost=100.0
        )
        double = hydro_penalty_block(
            rho_avg=2.0, rho_max_acum=2.0, penalid_costs={}, max_deficit_cost=100.0
        )
        # spillage_cost = _PEVERT * rho_avg → doubles with rho_avg.
        assert single["spillage_cost"] == pytest.approx(_PEVERT * 1.0)
        assert double["spillage_cost"] == pytest.approx(2.0 * single["spillage_cost"])
        # water_withdrawal uses rho_max_acum (held fixed) → unchanged.
        assert double["water_withdrawal_violation_cost"] == pytest.approx(
            single["water_withdrawal_violation_cost"]
        )

    def test_water_withdrawal_scales_with_rho_max_acum(self) -> None:
        from novomodelo_bridge.newave.converters.network import hydro_penalty_block

        low = hydro_penalty_block(
            rho_avg=1.0, rho_max_acum=1.0, penalid_costs={}, max_deficit_cost=100.0
        )
        high = hydro_penalty_block(
            rho_avg=1.0, rho_max_acum=3.0, penalid_costs={}, max_deficit_cost=100.0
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
            rho_avg=1.0, rho_max_acum=2.0, penalid_costs={}, max_deficit_cost=100.0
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
        from novomodelo_bridge.core.penalties import _PEVERT
        from novomodelo_bridge.newave.converters.network import (
            convert_hydro_penalty_overrides,
            hydro_penalty_block,
        )

        case = make_case(tmp_path, sistema=_make_sistema_mock())
        # Build the base via the same helper the override diffs against, with
        # the mocked max_deficit_cost (max custo = 500*2 = 1000). Stage 1 then
        # uses exactly the base (ρ_avg=0.6, ρ_max_acum=2.0) → no override.
        base = hydro_penalty_block(
            rho_avg=0.6, rho_max_acum=2.0, penalid_costs={}, max_deficit_cost=1000.0
        )
        table = convert_hydro_penalty_overrides(
            case,
            hydro_ids=[0, 1],
            base_hydro_penalties=base,
            per_stage_rho_avg=[0.5, 0.6, 0.55],
            per_stage_rho_max_acum=[2.0, 2.0, 2.0],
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
        assert s0["spillage_cost"].iloc[0] == pytest.approx(_PEVERT * 0.5)

        # Output obeys the (hydro_id, stage_id) ordering contract.
        ordered = df.sort_values(["hydro_id", "stage_id"]).reset_index(drop=True)
        assert df.reset_index(drop=True).equals(ordered)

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
            rho_avg=0.6, rho_max_acum=2.0, penalid_costs={}, max_deficit_cost=1000.0
        )
        moved = hydro_penalty_block(
            rho_avg=0.6, rho_max_acum=3.0, penalid_costs={}, max_deficit_cost=1000.0
        )
        table = convert_hydro_penalty_overrides(
            case,
            hydro_ids=[0, 1],
            base_hydro_penalties=base,
            per_stage_rho_avg=[0.6, 0.6, 0.6],
            per_stage_rho_max_acum=[2.0, 2.0, 3.0],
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
            rho_avg=0.6, rho_max_acum=2.0, penalid_costs={}, max_deficit_cost=1000.0
        )
        # Every stage uses exactly the base ρ → fully sparse → None.
        table = convert_hydro_penalty_overrides(
            case,
            hydro_ids=[0, 1],
            base_hydro_penalties=base,
            per_stage_rho_avg=[0.6, 0.6],
            per_stage_rho_max_acum=[2.0, 2.0],
        )
        assert table is None


class TestNetworkInputFindings:
    """Deck inputs the network converters cannot place are reported, not logged."""

    _ID_MAP = NewaveIdMap(subsystem_ids=[1], hydro_codes=[], thermal_codes=[])

    def test_non_simulated_generation_of_an_undeclared_subsystem(
        self, tmp_path
    ) -> None:
        import datetime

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
