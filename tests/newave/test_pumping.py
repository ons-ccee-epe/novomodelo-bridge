"""Tests for the pumping station converter."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock, PropertyMock

import pandas as pd
import pyarrow as pa
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.core.errors import FieldParseError, SourceFileError
from novomodelo_bridge.newave.converters.pumping import (
    PumpingInputs,
    convert_pumping_bounds,
    convert_pumping_stations,
    pumping_station_id_map,
    read_pumping_inputs,
)
from novomodelo_bridge.newave.horizon import study_horizon

if TYPE_CHECKING:
    from inewave.newave import Dger


def _mock_case(
    *,
    switch_on: bool = True,
    stations_df: pd.DataFrame | None = None,
    submercado_df: pd.DataFrame | None = None,
    confhd_codes: set[int] | None = None,
    limits_df: pd.DataFrame | None = None,
) -> MagicMock:
    """Build a minimal mock NewaveCase for pumping tests."""
    case = MagicMock()

    # switches.bombeamento.on
    case.switches.bombeamento.on = switch_on

    # estacao_bombeamento reader
    if stations_df is not None:
        reader = MagicMock()
        reader.estacao_bombeamento.return_value = stations_df
        reader.estacao_bombeamento_limites_periodo_patamar.return_value = limits_df
        case.estacao_bombeamento = reader
    else:
        case.estacao_bombeamento = None

    # estacao_bombeamento_submercado reader
    if submercado_df is not None:
        submercado_reader = MagicMock()
        submercado_reader.estacao_bombeamento_submercado.return_value = submercado_df
        case.estacao_bombeamento_submercado = submercado_reader
    else:
        case.estacao_bombeamento_submercado = None

    case.hydro_plants = pd.DataFrame({"codigo_usina": sorted(confhd_codes or ())})

    return case


def _pumping_case(
    study_months: int | None = None,
    post_study_months: int | None = None,
    *,
    n_blocks: int = 1,
    start_month: int = 1,
    num_anos: int = 3,
    num_anos_pos: int = 1,
) -> MagicMock:
    dger = cast(
        "Dger",
        SimpleNamespace(
            ano_inicio_estudo=2024,
            mes_inicio_estudo=start_month,
            num_anos_estudo=num_anos,
            num_anos_pos_estudo=num_anos_pos,
        ),
    )
    case = MagicMock()
    case.horizon = study_horizon(dger, study_months, post_study_months)
    case.patamar.numero_patamares = n_blocks
    return case


def _limits(rows: list[tuple[date, date | None, float, float]]) -> PumpingInputs:
    return PumpingInputs(
        stations=pd.DataFrame(),
        limits=pd.DataFrame(
            [
                {
                    "codigo_estacao": 1,
                    "patamar": 1,
                    "data_inicio": start,
                    "data_fim": end,
                    "limite_inferior": lower,
                    "limite_superior": upper,
                }
                for start, end, lower, upper in rows
            ]
        ),
    )


def _by_stage(table: pa.Table, column: str) -> dict[int, float]:
    return dict(
        zip(
            table.column("stage_id").to_pylist(),
            table.column(column).to_pylist(),
            strict=True,
        )
    )


def _stages(table: pa.Table | None) -> list[int]:
    return [] if table is None else sorted(table.column("stage_id").to_pylist())


class TestReadPumpingInputs:
    """Tests for read_pumping_inputs function."""

    def test_none_when_switch_off(self) -> None:
        case = _mock_case(switch_on=False)
        assert read_pumping_inputs(case) is None

    def test_none_when_file_missing(self) -> None:
        case = _mock_case(switch_on=True, stations_df=None)
        assert read_pumping_inputs(case) is None

    def test_none_when_stations_empty(self) -> None:
        case = _mock_case(switch_on=True, stations_df=pd.DataFrame())
        assert read_pumping_inputs(case) is None

    def test_raises_on_missing_submercado_reader(self) -> None:
        stations_df = pd.DataFrame(
            [
                {
                    "codigo_estacao": 1,
                    "nome_estacao": "STATION1",
                    "codigo_usina_origem": 10,
                    "codigo_usina_destino": 20,
                    "consumo_estacao": 1.5,
                    "bombeamento_maximo": 100.0,
                }
            ]
        )
        case = _mock_case(
            switch_on=True,
            stations_df=stations_df,
            submercado_df=None,
            confhd_codes={10, 20},
        )
        with pytest.raises(SourceFileError) as exc_info:
            read_pumping_inputs(case)
        assert "submercado file missing" in str(exc_info.value)

    def test_raises_on_missing_submercado_row(self) -> None:
        stations_df = pd.DataFrame(
            [
                {
                    "codigo_estacao": 1,
                    "nome_estacao": "STATION1",
                    "codigo_usina_origem": 10,
                    "codigo_usina_destino": 20,
                    "consumo_estacao": 1.5,
                    "bombeamento_maximo": 100.0,
                }
            ]
        )
        submercado_df = pd.DataFrame(
            [{"codigo_estacao": 99, "codigo_submercado": 1}]  # wrong station
        )
        case = _mock_case(
            switch_on=True,
            stations_df=stations_df,
            submercado_df=submercado_df,
            confhd_codes={10, 20},
        )
        with pytest.raises(SourceFileError) as exc_info:
            read_pumping_inputs(case)
        assert "no submercado assignment" in str(exc_info.value)

    def test_raises_on_duplicate_submercado(self) -> None:
        stations_df = pd.DataFrame(
            [
                {
                    "codigo_estacao": 1,
                    "nome_estacao": "STATION1",
                    "codigo_usina_origem": 10,
                    "codigo_usina_destino": 20,
                    "consumo_estacao": 1.5,
                    "bombeamento_maximo": 100.0,
                }
            ]
        )
        submercado_df = pd.DataFrame(
            [
                {"codigo_estacao": 1, "codigo_submercado": 1},
                {"codigo_estacao": 1, "codigo_submercado": 2},  # duplicate
            ]
        )
        case = _mock_case(
            switch_on=True,
            stations_df=stations_df,
            submercado_df=submercado_df,
            confhd_codes={10, 20},
        )
        with pytest.raises(SourceFileError) as exc_info:
            read_pumping_inputs(case)
        assert "multiple submercado assignments" in str(exc_info.value)

    def test_raises_on_invalid_hydro_code(self) -> None:
        stations_df = pd.DataFrame(
            [
                {
                    "codigo_estacao": 1,
                    "nome_estacao": "STATION1",
                    "codigo_usina_origem": 10,
                    "codigo_usina_destino": 999,  # not in confhd
                    "consumo_estacao": 1.5,
                    "bombeamento_maximo": 100.0,
                }
            ]
        )
        submercado_df = pd.DataFrame([{"codigo_estacao": 1, "codigo_submercado": 1}])
        case = _mock_case(
            switch_on=True,
            stations_df=stations_df,
            submercado_df=submercado_df,
            confhd_codes={10},  # missing 999
        )
        with pytest.raises(SourceFileError) as exc_info:
            read_pumping_inputs(case)
        assert "unknown hydro 999" in str(exc_info.value)

    def test_joins_submercado_correctly(self) -> None:
        stations_df = pd.DataFrame(
            [
                {
                    "codigo_estacao": 1,
                    "nome_estacao": "STATION1",
                    "codigo_usina_origem": 10,
                    "codigo_usina_destino": 20,
                    "consumo_estacao": 1.5,
                    "bombeamento_maximo": 100.0,
                },
                {
                    "codigo_estacao": 2,
                    "nome_estacao": "STATION2",
                    "codigo_usina_origem": 30,
                    "codigo_usina_destino": 40,
                    "consumo_estacao": 2.0,
                    "bombeamento_maximo": 200.0,
                },
            ]
        )
        submercado_df = pd.DataFrame(
            [
                {"codigo_estacao": 1, "codigo_submercado": 1},
                {"codigo_estacao": 2, "codigo_submercado": 2},
            ]
        )
        case = _mock_case(
            switch_on=True,
            stations_df=stations_df,
            submercado_df=submercado_df,
            confhd_codes={10, 20, 30, 40},
        )
        inputs = read_pumping_inputs(case)
        assert inputs is not None
        assert len(inputs.stations) == 2
        assert "codigo_submercado" in inputs.stations.columns
        row1 = inputs.stations[inputs.stations["codigo_estacao"] == 1].iloc[0]
        assert row1["codigo_submercado"] == 1


class TestPumpingStationIdMap:
    """Tests for pumping_station_id_map function."""

    def test_each_station_takes_its_code_as_id_in_ascending_order(self) -> None:
        stations_df = pd.DataFrame(
            [
                {"codigo_estacao": 30},
                {"codigo_estacao": 10},
                {"codigo_estacao": 20},
            ]
        )
        inputs = PumpingInputs(stations=stations_df, limits=pd.DataFrame())
        id_map = pumping_station_id_map(inputs)
        assert id_map == {10: 10, 20: 20, 30: 30}
        assert list(id_map) == [10, 20, 30]


class TestConvertPumpingStations:
    """Tests for convert_pumping_stations function."""

    def test_empty_when_inputs_none(self) -> None:
        case = MagicMock()
        id_map = MagicMock()
        result = convert_pumping_stations(case, id_map, None, {})
        assert result["pumping_stations"] == []
        assert "$schema" in result

    def test_builds_station_dict_correctly(self) -> None:
        case = MagicMock()
        case.horizon.start_year = 2025
        case.horizon.start_month = 1
        type(case).pumping_related_codes = PropertyMock(
            return_value=frozenset({10, 20})
        )

        id_map = MagicMock()
        id_map.bus_id.return_value = 0
        id_map.hydro_id.side_effect = lambda x: x - 10  # 10->0, 20->10

        stations_df = pd.DataFrame(
            [
                {
                    "codigo_estacao": 1,
                    "nome_estacao": "  STATION1  ",
                    "codigo_usina_origem": 10,
                    "codigo_usina_destino": 20,
                    "codigo_submercado": 1,
                    "consumo_estacao": 1.5,
                    "bombeamento_maximo": 100.0,
                }
            ]
        )
        inputs = PumpingInputs(stations=stations_df, limits=pd.DataFrame())
        station_ids = {1: 0}

        result = convert_pumping_stations(case, id_map, inputs, station_ids)
        assert len(result["pumping_stations"]) == 1

        station = result["pumping_stations"][0]
        assert station["id"] == 0
        assert station["name"] == "STATION1"
        assert station["operational_start_date"] == "2025-01-01"
        assert station["bus_id"] == 0
        assert station["source_hydro_id"] == 0
        assert station["destination_hydro_id"] == 10
        assert station["consumption_mw_per_m3s"] == 1.5
        assert station["flow"]["min_m3s"] == 0.0
        assert station["flow"]["max_m3s"] == 100.0

    def test_converted_stations_are_one_note_listing_each_by_code(self) -> None:
        case = MagicMock()
        case.horizon.start_year = 2025
        case.horizon.start_month = 1
        id_map = MagicMock()
        id_map.bus_id.return_value = 0
        id_map.hydro_id.side_effect = lambda code: code
        stations_df = pd.DataFrame(
            [
                {
                    "codigo_estacao": code,
                    "nome_estacao": f" {name} ",
                    "codigo_usina_origem": origin,
                    "codigo_usina_destino": destination,
                    "codigo_submercado": 1,
                    "consumo_estacao": 1.0,
                    "bombeamento_maximo": 50.0,
                }
                for code, name, origin, destination in [
                    (7, "SANTA CECILIA", 30, 40),
                    (3, "VIGARIO", 10, 20),
                ]
            ]
        )
        inputs = PumpingInputs(stations=stations_df, limits=pd.DataFrame())

        with dx.collect() as collected:
            convert_pumping_stations(case, id_map, inputs, {3: 0, 7: 1})

        [diag] = collected
        assert diag.code == "pumping-stations-converted"
        assert diag.severity is Severity.INFO
        assert diag.title == "Pumping stations converted (2)"
        assert diag.table is not None
        assert diag.table.rows == [
            [3, "VIGARIO", 10, 20, 1],
            [7, "SANTA CECILIA", 30, 40, 1],
        ]

    def test_a_case_without_pumping_reports_nothing(self) -> None:
        with dx.collect() as collected:
            convert_pumping_stations(MagicMock(), MagicMock(), None, {})

        assert collected == []


class TestConvertPumpingBounds:
    """Tests for convert_pumping_bounds function."""

    def test_none_when_inputs_none(self) -> None:
        case = MagicMock()
        result = convert_pumping_bounds(case, None, {})
        assert result is None

    def test_none_when_limits_empty(self) -> None:
        case = MagicMock()
        inputs = PumpingInputs(stations=pd.DataFrame(), limits=pd.DataFrame())
        result = convert_pumping_bounds(case, inputs, {})
        assert result is None

    def test_handles_closed_period(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Stage dates: Jan, Feb, Mar 2025
        stage_dates = [date(2025, 1, 1), date(2025, 2, 1), date(2025, 3, 1)]
        monkeypatch.setattr(
            "novomodelo_bridge.newave.converters.pumping.stage_dates_for",
            lambda _: stage_dates,
        )

        case = _pumping_case(n_blocks=3)

        limits_df = pd.DataFrame(
            [
                {
                    "codigo_estacao": 1,
                    "patamar": 1,
                    "data_inicio": date(2025, 1, 1),
                    "data_fim": date(2025, 2, 1),  # ends in Feb
                    "limite_inferior": 10.0,
                    "limite_superior": 100.0,
                }
            ]
        )
        inputs = PumpingInputs(stations=pd.DataFrame(), limits=limits_df)
        station_ids = {1: 0}

        result = convert_pumping_bounds(case, inputs, station_ids)
        assert result is not None
        # Should only cover Jan and Feb (stages 0 and 1)
        assert result.num_rows == 2
        assert result.column("stage_id").to_pylist() == [0, 1]

    def test_handles_open_ended_period(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stage_dates = [date(2025, 1, 1), date(2025, 2, 1), date(2025, 3, 1)]
        monkeypatch.setattr(
            "novomodelo_bridge.newave.converters.pumping.stage_dates_for",
            lambda _: stage_dates,
        )

        case = _pumping_case(n_blocks=3)

        limits_df = pd.DataFrame(
            [
                {
                    "codigo_estacao": 1,
                    "patamar": 1,
                    "data_inicio": date(2025, 1, 1),
                    "data_fim": None,  # open-ended
                    "limite_inferior": 10.0,
                    "limite_superior": 100.0,
                }
            ]
        )
        inputs = PumpingInputs(stations=pd.DataFrame(), limits=limits_df)
        station_ids = {1: 0}

        result = convert_pumping_bounds(case, inputs, station_ids)
        assert result is not None
        # Should cover all stages (0, 1, 2)
        assert result.num_rows == 3

    def test_correct_block_id_mapping(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stage_dates = [date(2025, 1, 1)]
        monkeypatch.setattr(
            "novomodelo_bridge.newave.converters.pumping.stage_dates_for",
            lambda _: stage_dates,
        )

        case = _pumping_case(n_blocks=3)

        # patamar 2 -> block_id 1
        limits_df = pd.DataFrame(
            [
                {
                    "codigo_estacao": 1,
                    "patamar": 2,
                    "data_inicio": date(2025, 1, 1),
                    "data_fim": None,
                    "limite_inferior": 10.0,
                    "limite_superior": 100.0,
                }
            ]
        )
        inputs = PumpingInputs(stations=pd.DataFrame(), limits=limits_df)
        station_ids = {1: 0}

        result = convert_pumping_bounds(case, inputs, station_ids)
        assert result is not None
        assert result.column("block_id").to_pylist() == [1]

    def test_sorted_output(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stage_dates = [date(2025, 1, 1), date(2025, 2, 1)]
        monkeypatch.setattr(
            "novomodelo_bridge.newave.converters.pumping.stage_dates_for",
            lambda _: stage_dates,
        )

        case = _pumping_case(n_blocks=3)

        # Multiple stations, multiple stages, multiple blocks
        limits_df = pd.DataFrame(
            [
                {
                    "codigo_estacao": 2,
                    "patamar": 2,
                    "data_inicio": date(2025, 1, 1),
                    "data_fim": None,
                    "limite_inferior": 10.0,
                    "limite_superior": 100.0,
                },
                {
                    "codigo_estacao": 1,
                    "patamar": 1,
                    "data_inicio": date(2025, 1, 1),
                    "data_fim": None,
                    "limite_inferior": 5.0,
                    "limite_superior": 50.0,
                },
            ]
        )
        inputs = PumpingInputs(stations=pd.DataFrame(), limits=limits_df)
        station_ids = {1: 0, 2: 1}

        result = convert_pumping_bounds(case, inputs, station_ids)
        assert result is not None
        # Should be sorted by (station_id, stage_id, block_id)
        stations = result.column("pumping_station_id").to_pylist()

        # station 0 rows come before station 1 rows
        assert stations[:2] == [0, 0]  # station 1 -> id 0
        assert stations[2:] == [1, 1]  # station 2 -> id 1

    def test_raises_on_invalid_patamar(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stage_dates = [date(2025, 1, 1)]
        monkeypatch.setattr(
            "novomodelo_bridge.newave.converters.pumping.stage_dates_for",
            lambda _: stage_dates,
        )

        case = _pumping_case(n_blocks=3)

        limits_df = pd.DataFrame(
            [
                {
                    "codigo_estacao": 1,
                    "patamar": 5,  # invalid: n_blocks is 3
                    "data_inicio": date(2025, 1, 1),
                    "data_fim": None,
                    "limite_inferior": 10.0,
                    "limite_superior": 100.0,
                }
            ]
        )
        inputs = PumpingInputs(stations=pd.DataFrame(), limits=limits_df)
        station_ids = {1: 0}

        with pytest.raises(SourceFileError) as exc_info:
            convert_pumping_bounds(case, inputs, station_ids)
        assert "invalid patamar 5" in str(exc_info.value)

    @pytest.mark.parametrize(
        ("study_months", "post_study_months", "cutoff", "total"),
        [
            pytest.param(None, None, 48, 48, id="deck"),
            pytest.param(None, 0, 36, 36, id="q-zero"),
            pytest.param(None, 6, 42, 42, id="q-part-year-less"),
            pytest.param(None, 12, 48, 48, id="deck-post-study"),
            pytest.param(None, 18, 48, 54, id="q-part-year-more"),
            pytest.param(None, 24, 48, 60, id="q-added"),
            pytest.param(20, None, 20, 32, id="shortened"),
            pytest.param(20, 6, 20, 26, id="shortened-part-year"),
            pytest.param(20, 24, 20, 44, id="n-and-q-added"),
        ],
    )
    def test_pumping_limits_follow_the_year_before_the_cutoff(
        self,
        study_months: int | None,
        post_study_months: int | None,
        cutoff: int,
        total: int,
    ) -> None:
        months = [date(2024 + s // 12, s % 12 + 1, 1) for s in range(60)]
        inputs = _limits([(m, m, float(s), 100.0 + s) for s, m in enumerate(months)])

        table = convert_pumping_bounds(
            _pumping_case(study_months, post_study_months), inputs, {1: 0}
        )

        def source(t: int) -> int:
            return t if t < cutoff else cutoff - 12 + (t - cutoff) % 12

        assert table is not None
        assert _by_stage(table, "max_m3s") == {
            t: 100.0 + source(t) for t in range(total)
        }
        assert _by_stage(table, "min_m3s") == {
            t: float(source(t)) for t in range(total)
        }

    @pytest.mark.parametrize(
        ("study_months", "post_study_months", "data_inicio", "data_fim", "stages"),
        [
            pytest.param(
                20, None, date(2024, 1, 1), None, [*range(32)], id="open-ended"
            ),
            pytest.param(
                20,
                None,
                date(2024, 1, 1),
                date(2025, 5, 1),
                [*range(17), *range(20, 29)],
                id="ends-in-the-year-before",
            ),
            pytest.param(
                20, None, date(2025, 9, 1), None, [], id="starts-at-the-transition"
            ),
            pytest.param(
                20,
                None,
                date(2025, 3, 1),
                None,
                [*range(14, 32)],
                id="starts-in-the-year-before",
            ),
            pytest.param(
                20,
                None,
                date(2025, 3, 1),
                date(2025, 11, 1),
                [*range(14, 32)],
                id="closed-starts-in-the-year-before",
            ),
            pytest.param(
                20,
                None,
                date(2025, 3, 1),
                date(2025, 8, 1),
                [*range(14, 20), *range(26, 32)],
                id="closed-ends-at-the-transition",
            ),
            pytest.param(
                None,
                24,
                date(2024, 1, 1),
                date(2027, 5, 1),
                [*range(41), *range(48, 53)],
                id="added-months-ends-in-the-last-year",
            ),
            pytest.param(
                None,
                24,
                date(2027, 5, 1),
                None,
                [*range(40, 60)],
                id="added-months-starts-in-the-last-year",
            ),
            pytest.param(
                None,
                24,
                date(2028, 1, 1),
                None,
                [],
                id="added-months-starts-past-the-deck-end",
            ),
        ],
    )
    def test_pumping_limits_repeat_only_the_months_their_rows_cover(
        self,
        study_months: int | None,
        post_study_months: int | None,
        data_inicio: date,
        data_fim: date | None,
        stages: list[int],
    ) -> None:
        table = convert_pumping_bounds(
            _pumping_case(study_months, post_study_months),
            _limits([(data_inicio, data_fim, 0.0, 100.0)]),
            {1: 0},
        )

        assert _stages(table) == stages

    @pytest.mark.parametrize(
        ("rows", "expected"),
        [
            pytest.param(
                [
                    (date(2024, 3, 1), date(2024, 11, 1), 400.0),
                    (date(2025, 3, 1), date(2025, 11, 1), 500.0),
                ],
                dict.fromkeys([*range(2, 11), *range(20, 23)], 400.0)
                | dict.fromkeys([*range(14, 20), *range(26, 32)], 500.0),
                id="seasonal-closed-rows",
            ),
            pytest.param(
                [
                    (date(2024, 3, 1), date(2024, 11, 1), 400.0),
                    (date(2025, 3, 1), None, 500.0),
                ],
                dict.fromkeys([*range(2, 11), *range(20, 23)], 400.0)
                | dict.fromkeys([*range(14, 20), *range(23, 32)], 500.0),
                id="open-ended-after-a-closed-row",
            ),
        ],
    )
    def test_pumping_limits_of_two_rows_follow_the_year_before_the_cutoff(
        self,
        rows: list[tuple[date, date | None, float]],
        expected: dict[int, float],
    ) -> None:
        inputs = _limits([(start, end, 0.0, upper) for start, end, upper in rows])

        table = convert_pumping_bounds(_pumping_case(20), inputs, {1: 0})

        assert table is not None
        assert _by_stage(table, "max_m3s") == expected

    @pytest.mark.parametrize(
        ("data_fim", "stages"),
        [
            pytest.param(None, [*range(13)], id="open-ended"),
            pytest.param(date(2024, 12, 1), [0, 12], id="ends-before-the-cutoff"),
        ],
    )
    def test_pumping_limits_on_a_deck_shorter_than_a_year(
        self, data_fim: date | None, stages: list[int]
    ) -> None:
        case = _pumping_case(None, 12, start_month=12, num_anos=1, num_anos_pos=0)

        table = convert_pumping_bounds(
            case, _limits([(date(2024, 12, 1), data_fim, 0.0, 100.0)]), {1: 0}
        )

        assert _stages(table) == stages


#: Out of order, with gaps, none at 0.
_STATION_CODES = (30, 7, 12)


def _coded_inputs(codes: tuple[int, ...]) -> PumpingInputs:
    """One station per code, each with a limit row and its code in every value."""
    return PumpingInputs(
        stations=pd.DataFrame(
            [
                {
                    "codigo_estacao": code,
                    "nome_estacao": f"STATION{code}",
                    "codigo_usina_origem": 100 + code,
                    "codigo_usina_destino": 200 + code,
                    "codigo_submercado": 1,
                    "consumo_estacao": code / 10,
                    "bombeamento_maximo": 10.0 * code,
                }
                for code in codes
            ]
        ),
        limits=pd.DataFrame(
            [
                {
                    "codigo_estacao": code,
                    "patamar": 1,
                    "data_inicio": date(2024, 1, 1),
                    "data_fim": None,
                    "limite_inferior": 0.0,
                    "limite_superior": float(code),
                }
                for code in codes
            ]
        ),
    )


def _converted(codes: tuple[int, ...]) -> tuple[dict[int, dict], pa.Table]:
    """The stations by id and the bounds table converted from *codes*."""
    inputs = _coded_inputs(codes)
    station_ids = pumping_station_id_map(inputs)
    case = _pumping_case()
    id_map = MagicMock()
    id_map.bus_id.side_effect = lambda code: code
    id_map.hydro_id.side_effect = lambda code: code
    with dx.collect():
        document = convert_pumping_stations(case, id_map, inputs, station_ids)
    bounds = convert_pumping_bounds(case, inputs, station_ids)
    assert bounds is not None
    return {s["id"]: s for s in document["pumping_stations"]}, bounds


class TestStationsTakeTheirDeckCodeAsId:
    def test_every_station_id_is_the_code_of_the_station_it_names(self) -> None:
        stations, _ = _converted(_STATION_CODES)

        assert {sid: s["name"] for sid, s in stations.items()} == {
            code: f"STATION{code}" for code in _STATION_CODES
        }
        assert list(stations) == sorted(_STATION_CODES)

    def test_the_bounds_of_a_station_are_under_its_code(self) -> None:
        _, bounds = _converted(_STATION_CODES)

        upper = dict(
            zip(
                bounds.column("pumping_station_id").to_pylist(),
                bounds.column("max_m3s").to_pylist(),
                strict=True,
            )
        )
        assert upper == {code: float(code) for code in _STATION_CODES}

    @pytest.mark.parametrize("dropped", _STATION_CODES)
    def test_dropping_a_station_moves_and_changes_no_other_station(
        self, dropped: int
    ) -> None:
        stations, bounds = _converted(_STATION_CODES)
        kept = tuple(code for code in _STATION_CODES if code != dropped)

        fewer, fewer_bounds = _converted(kept)

        assert fewer == {code: stations[code] for code in kept}
        mask = pa.array(
            [sid != dropped for sid in bounds.column("pumping_station_id").to_pylist()]
        )
        assert fewer_bounds.equals(bounds.filter(mask))

    def test_two_stations_declaring_one_code_are_refused(self) -> None:
        stations_df = _coded_inputs((7, 12, 7)).stations
        case = _mock_case(
            stations_df=stations_df.drop(columns="codigo_submercado"),
            submercado_df=stations_df[["codigo_estacao", "codigo_submercado"]],
            confhd_codes={107, 112, 207, 212},
        )

        with pytest.raises(FieldParseError, match=r"pumping station codes \[7\]") as e:
            read_pumping_inputs(case)

        assert e.value.path == "estacao-bombeamento.csv"
        assert e.value.field == "codigo_estacao"
