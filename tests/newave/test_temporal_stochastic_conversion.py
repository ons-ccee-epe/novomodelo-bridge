"""Unit tests for temporal and stochastic conversion functions.

All inewave I/O is mocked via ``unittest.mock.patch`` so no real the source model files
are required.  Synthetic DataFrames exercise the core logic of each converter.
``test_six_hundred_posto_matrix_is_laid_out_at_full_width`` is the one
exception: it has to prove the reader lays a 600-posto matrix out as declared,
which a mock cannot show.
"""

from __future__ import annotations

import calendar
import datetime
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.newave.horizon import POST_STUDY_YEAR, study_horizon
from novomodelo_bridge.newave.id_map import NewaveIdMap
from tests.conftest import make_case, make_nw_files

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_id_map_hydros(hydro_codes: list[int]) -> NewaveIdMap:
    return NewaveIdMap(subsystem_ids=[], hydro_codes=hydro_codes, thermal_codes=[])


def _make_id_map_buses(subsystem_ids: list[int]) -> NewaveIdMap:
    return NewaveIdMap(subsystem_ids=subsystem_ids, hydro_codes=[], thermal_codes=[])


def _make_dger_mock(
    *,
    mes_inicio: int = 1,
    ano_inicio: int = 2020,
    num_anos: int = 5,
    num_anos_pre: int = 0,
    num_anos_pos: int = 0,
    num_forwards: int = 20,
    num_max_iteracoes: int = 200,
    num_series: int = 500,
    taxa_de_desconto: float = 12.0,
    num_aberturas: int = 10,
    cvar: int = 0,
    tipo_execucao: int = 1,
    tipo_simulacao_final: int = 1,
    considera_reamostragem_cenarios: int = 0,
    ano_inicial_historico: int = 1931,
    consideracao_media_anual_afluencias: int | None = None,
    selecao_de_cortes_forward: int = 1,
    selecao_de_cortes_backward: int = 1,
    ordem_maxima_parp: int = 6,
    impressao_estados_geracao_cortes: int | None = None,
    janela_de_cortes: int | None = 0,
) -> MagicMock:
    dger = MagicMock()
    dger.mes_inicio_estudo = mes_inicio
    dger.ano_inicio_estudo = ano_inicio
    dger.num_anos_estudo = num_anos
    dger.num_anos_pre_estudo = num_anos_pre
    dger.num_anos_pos_estudo = num_anos_pos
    dger.num_forwards = num_forwards
    dger.num_max_iteracoes = num_max_iteracoes
    dger.num_series_sinteticas = num_series
    dger.taxa_de_desconto = taxa_de_desconto
    dger.num_aberturas = num_aberturas
    dger.cvar = cvar
    dger.tipo_execucao = tipo_execucao
    dger.tipo_simulacao_final = tipo_simulacao_final
    dger.considera_reamostragem_cenarios = considera_reamostragem_cenarios
    dger.ano_inicial_historico = ano_inicial_historico
    dger.consideracao_media_anual_afluencias = consideracao_media_anual_afluencias
    dger.selecao_de_cortes_forward = selecao_de_cortes_forward
    dger.selecao_de_cortes_backward = selecao_de_cortes_backward
    dger.ordem_maxima_parp = ordem_maxima_parp
    dger.impressao_estados_geracao_cortes = impressao_estados_geracao_cortes
    dger.janela_de_cortes = janela_de_cortes
    return dger


def _make_patamar_mock_single() -> MagicMock:
    """Single block: fraction=1.0 for every calendar month."""
    rows = []
    for month in range(1, 13):
        rows.append(
            {
                "data": datetime.datetime(2020, month, 1),
                "patamar": 1,
                "valor": 1.0,
            }
        )
    df = pd.DataFrame(rows)
    pat = MagicMock()
    pat.duracao_mensal_patamares = df
    pat.numero_patamares = 1
    return pat


def _make_patamar_mock_three_blocks() -> MagicMock:
    """Three blocks: fractions 0.3, 0.4, 0.3 for every calendar month."""
    fractions = [0.3, 0.4, 0.3]
    rows = []
    for month in range(1, 13):
        for pat_idx, frac in enumerate(fractions, start=1):
            rows.append(
                {
                    "data": datetime.datetime(2020, month, 1),
                    "patamar": pat_idx,
                    "valor": frac,
                }
            )
    df = pd.DataFrame(rows)
    pat = MagicMock()
    pat.duracao_mensal_patamares = df
    pat.numero_patamares = 3
    return pat


# ---------------------------------------------------------------------------
# Tests: convert_stages
# ---------------------------------------------------------------------------


class TestConvertStagesSingleBlock:
    def test_stage_count_five_years(self, tmp_path) -> None:
        dger = _make_dger_mock(num_anos=5)
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        assert len(result["stages"]) == 60

    def test_stage_ids_are_sequential_zero_based(self, tmp_path) -> None:
        dger = _make_dger_mock(num_anos=5)
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        ids = [s["id"] for s in result["stages"]]
        assert ids == list(range(60))

    def test_first_stage_dates_jan_2020(self, tmp_path) -> None:
        dger = _make_dger_mock(mes_inicio=1, ano_inicio=2020, num_anos=5)
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        stage0 = result["stages"][0]
        assert stage0["start_date"] == "2020-01-01"
        assert stage0["end_date"] == "2020-02-01"

    def test_last_stage_end_date(self, tmp_path) -> None:
        # 5 years starting Jan 2020 -> last stage is Dec 2024, end = 2025-01-01.
        dger = _make_dger_mock(mes_inicio=1, ano_inicio=2020, num_anos=5)
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        last = result["stages"][-1]
        assert last["end_date"] == "2025-01-01"

    def test_block_hours_january(self, tmp_path) -> None:
        dger = _make_dger_mock(mes_inicio=1, ano_inicio=2020, num_anos=1)
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        stage0 = result["stages"][0]  # January 2020
        assert len(stage0["blocks"]) == 1
        block = stage0["blocks"][0]
        # January 2020 has 31 days * 24 h = 744 h.
        assert block["hours"] == pytest.approx(744.0)
        assert block["name"] == "SINGLE"
        assert block["id"] == 0

    def test_num_openings_from_dger(self, tmp_path) -> None:
        dger = _make_dger_mock(num_aberturas=50)
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        for stage in result["stages"]:
            assert stage["num_openings"] == 50

    def test_discount_rate_percent_to_decimal(self, tmp_path) -> None:
        dger = _make_dger_mock(taxa_de_desconto=12.0)
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        assert result["policy_graph"]["annual_discount_rate"] == pytest.approx(0.12)

    def test_policy_graph_is_finite_horizon(self, tmp_path) -> None:
        dger = _make_dger_mock()
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        assert result["policy_graph"]["type"] == "finite_horizon"

    def test_transitions_are_linear(self, tmp_path) -> None:
        dger = _make_dger_mock(num_anos=2)
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        transitions = result["policy_graph"]["transitions"]
        # 24 stages -> 23 transitions.
        assert len(transitions) == 23
        # Each transition goes from i to i+1 with probability 1.0.
        for i, t in enumerate(transitions):
            assert t["source_id"] == i
            assert t["target_id"] == i + 1
            assert t["probability"] == pytest.approx(1.0)

    def test_risk_measure_is_expectation(self, tmp_path) -> None:
        dger = _make_dger_mock(cvar=0)
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        for stage in result["stages"]:
            assert stage["risk_measure"] == "expectation"

    def test_risk_measure_constant_cvar(self, tmp_path) -> None:
        """dger.cvar == 1 produces constant CVaR risk_measure for all stages."""
        dger = _make_dger_mock(num_anos=1, cvar=1)
        patamar = _make_patamar_mock_single()
        cvar_mock = MagicMock()
        cvar_mock.valores_constantes = [15.0, 40.0]
        case = make_case(tmp_path, dger=dger, patamar=patamar, cvar=cvar_mock)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        for stage in result["stages"]:
            rm = stage["risk_measure"]
            assert isinstance(rm, dict), f"Expected dict, got {rm!r}"
            assert "cvar" in rm
            assert rm["cvar"]["alpha"] == pytest.approx(0.15)
            assert rm["cvar"]["lambda"] == pytest.approx(0.40)

    def test_risk_measure_temporal_cvar_uses_override(self, tmp_path) -> None:
        """dger.cvar==2: temporal alpha/lambda; zero rows fall back to constant."""
        dger = _make_dger_mock(mes_inicio=1, ano_inicio=2020, num_anos=1, cvar=2)
        patamar = _make_patamar_mock_single()

        # Month 1 (Jan 2020): alpha=0 => use constant 0.15; lambda=20% override
        # Month 2 (Feb 2020): alpha=10% override; lambda=0 => use constant 0.40
        alpha_rows = []
        lambda_rows = []
        for m in range(1, 13):
            a_val = 0.0 if m == 1 else (10.0 if m == 2 else 0.0)
            l_val = 20.0 if m == 1 else (0.0 if m == 2 else 0.0)
            alpha_rows.append({"data": datetime.datetime(2020, m, 1), "valor": a_val})
            lambda_rows.append({"data": datetime.datetime(2020, m, 1), "valor": l_val})

        cvar_mock = MagicMock()
        cvar_mock.valores_constantes = [15.0, 40.0]
        cvar_mock.alfa_variavel = pd.DataFrame(alpha_rows)
        cvar_mock.lambda_variavel = pd.DataFrame(lambda_rows)
        case = make_case(tmp_path, dger=dger, patamar=patamar, cvar=cvar_mock)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        stages = result["stages"]
        # Stage 0 (Jan 2020): alpha=0.0 => fallback 0.15; lambda=20.0 => 0.20
        rm0 = stages[0]["risk_measure"]
        assert isinstance(rm0, dict)
        assert rm0["cvar"]["alpha"] == pytest.approx(0.15)
        assert rm0["cvar"]["lambda"] == pytest.approx(0.20)

        # Stage 1 (Feb 2020): alpha=10.0 => 0.10; lambda=0.0 => fallback 0.40
        rm1 = stages[1]["risk_measure"]
        assert isinstance(rm1, dict)
        assert rm1["cvar"]["alpha"] == pytest.approx(0.10)
        assert rm1["cvar"]["lambda"] == pytest.approx(0.40)

    def test_risk_measure_cvar0_without_file_uses_expectation(self, tmp_path) -> None:
        """When cvar.dat is absent, risk_measure defaults to 'expectation'."""
        dger = _make_dger_mock(num_anos=1, cvar=1)
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        with dx.collect() as found:
            result = convert_stages(case, _make_id_map_hydros([]))
        for stage in result["stages"]:
            assert stage["risk_measure"] == "expectation"
        assert [d.code for d in found] == ["cvar-file-absent"]

    def test_shortened_post_study_cvar_repeats_the_window(self, tmp_path) -> None:
        dger = _make_dger_mock(ano_inicio=2024, num_anos=3, num_anos_pos=1, cvar=2)
        deck = study_horizon(dger)

        def percent_rows(base: float) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "data": datetime.datetime(*deck.year_month(stage), 1),
                    "valor": base + stage,
                }
                for stage in range(deck.study_months)
            )

        cvar_mock = MagicMock()
        cvar_mock.valores_constantes = [25.0, 35.0]
        cvar_mock.alfa_variavel = percent_rows(10)
        cvar_mock.lambda_variavel = percent_rows(20)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        def risk_cvars(study_months: int | None) -> list[dict]:
            case = make_case(
                tmp_path,
                dger=dger,
                patamar=_make_patamar_mock_single(),
                cvar=cvar_mock,
                horizon=study_horizon(dger, study_months=study_months),
            )
            stages = convert_stages(case, _make_id_map_hydros([]))["stages"]
            return [stage["risk_measure"]["cvar"] for stage in stages]

        for study_months in (20, 35):
            horizon = study_horizon(dger, study_months=study_months)
            cvars = risk_cvars(study_months)

            assert len(cvars) == horizon.total_stages
            for stage in range(study_months):
                assert cvars[stage]["alpha"] == pytest.approx((10 + stage) / 100)
            for stage in range(study_months, horizon.total_stages):
                source = horizon.post_study_source_stage(stage, seasonalize=True)
                assert source is not None
                assert cvars[stage]["alpha"] == pytest.approx((10 + source) / 100)
                assert cvars[stage]["lambda"] == pytest.approx((20 + source) / 100)

        for cvar in risk_cvars(None)[36:48]:
            assert cvar["alpha"] == pytest.approx(0.25)
            assert cvar["lambda"] == pytest.approx(0.35)

    def test_zero_study_years_raises_value_error(self, tmp_path) -> None:
        dger = _make_dger_mock(num_anos=0)
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        with pytest.raises(ValueError, match="zero study years"):
            convert_stages(case, _make_id_map_hydros([]))


class TestConvertStagesThreeBlocks:
    def test_three_blocks_present(self, tmp_path) -> None:
        dger = _make_dger_mock(num_anos=1)
        patamar = _make_patamar_mock_three_blocks()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        for stage in result["stages"]:
            assert len(stage["blocks"]) == 3

    def test_three_blocks_names(self, tmp_path) -> None:
        dger = _make_dger_mock(num_anos=1)
        patamar = _make_patamar_mock_three_blocks()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        stage0 = result["stages"][0]
        names = [b["name"] for b in stage0["blocks"]]
        assert names == ["HEAVY", "MEDIUM", "LIGHT"]

    def test_block_hours_sum_to_month_hours(self, tmp_path) -> None:
        dger = _make_dger_mock(mes_inicio=1, ano_inicio=2020, num_anos=1)
        patamar = _make_patamar_mock_three_blocks()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        for i, stage in enumerate(result["stages"]):
            year = 2020
            month = i + 1
            expected_total = float(calendar.monthrange(year, month)[1] * 24)
            total_hours = sum(b["hours"] for b in stage["blocks"])
            assert total_hours == pytest.approx(expected_total)


class TestBlockFractions:
    def test_a_later_year_repeats_the_last_listed_year(self, tmp_path) -> None:
        dger = _make_dger_mock(mes_inicio=1, ano_inicio=2020, num_anos=2)
        patamar = _make_patamar_mock_three_blocks()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import block_fractions

        fractions = block_fractions(case)
        assert len(fractions) == 24
        assert fractions[13] == (0.3, 0.4, 0.3)

    def test_a_block_without_a_duration_takes_an_equal_share(self, tmp_path) -> None:
        dger = _make_dger_mock(mes_inicio=1, ano_inicio=2020, num_anos=1)
        patamar = _make_patamar_mock_three_blocks()
        durations = patamar.duracao_mensal_patamares
        patamar.duracao_mensal_patamares = durations[durations["data"].dt.month != 1]
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import block_fractions

        with dx.collect() as found:
            fractions = block_fractions(case)
        assert fractions[0] == pytest.approx((1 / 3, 1 / 3, 1 / 3))
        assert fractions[1] == (0.3, 0.4, 0.3)
        assert [d.code for d in found] == ["patamar-duration-missing"]

    @staticmethod
    def _per_stage_durations(
        dger: MagicMock, listed_stages: Sequence[int]
    ) -> MagicMock:
        """Three blocks; in deck stage s the first lasts 0.1 + s/1000, the second 0.3."""
        deck = study_horizon(dger)
        rows = []
        for stage in listed_stages:
            first = 0.1 + stage / 1000
            month_start = datetime.datetime(*deck.year_month(stage), 1)
            rows += [
                {"data": month_start, "patamar": block, "valor": value}
                for block, value in enumerate((first, 0.3, 1 - first - 0.3), start=1)
            ]
        patamar = MagicMock(numero_patamares=3)
        patamar.duracao_mensal_patamares = pd.DataFrame(rows)
        return patamar

    @staticmethod
    def _fractions(
        tmp_path: Path,
        dger: MagicMock,
        patamar: MagicMock,
        study_months: int | None = None,
        *,
        post_study_months: int | None = None,
    ) -> list[tuple[float, ...]]:
        from novomodelo_bridge.newave.converters.temporal import block_fractions

        horizon = study_horizon(
            dger, study_months=study_months, post_study_months=post_study_months
        )
        case = make_case(tmp_path, dger=dger, patamar=patamar, horizon=horizon)
        return block_fractions(case)

    def test_shortened_post_study_repeats_the_window(self, tmp_path) -> None:
        dger = _make_dger_mock(ano_inicio=2024, num_anos=3, num_anos_pos=1)
        patamar = self._per_stage_durations(dger, range(36))

        for study_months in (20, 35):
            horizon = study_horizon(dger, study_months=study_months)
            fractions = self._fractions(tmp_path, dger, patamar, study_months)

            assert len(fractions) == horizon.total_stages
            for stage in range(study_months):
                assert fractions[stage][0] == pytest.approx(0.1 + stage / 1000)
            for stage in range(study_months, horizon.total_stages):
                source = horizon.post_study_source_stage(stage, seasonalize=True)
                assert source is not None
                assert fractions[stage] == fractions[source]
                assert fractions[stage][0] == pytest.approx(0.1 + source / 1000)

        deck = self._fractions(tmp_path, dger, patamar)
        assert deck[36:48] == deck[24:36]

    def test_a_deck_length_study_reads_the_years_the_deck_lists_after_it(
        self, tmp_path
    ) -> None:
        dger = _make_dger_mock(ano_inicio=2024, num_anos=3, num_anos_pos=1)
        patamar = self._per_stage_durations(dger, range(48))

        for study_months in (None, 36):
            fractions = self._fractions(tmp_path, dger, patamar, study_months)

            assert len(fractions) == 48
            for stage in range(48):
                assert fractions[stage][0] == pytest.approx(0.1 + stage / 1000)

    def test_mid_year_transition_leaves_no_duration_missing(self, tmp_path) -> None:
        dger = _make_dger_mock(
            mes_inicio=7, ano_inicio=2024, num_anos=3, num_anos_pos=1
        )
        patamar = self._per_stage_durations(dger, range(30))

        with dx.collect() as found:
            fractions = self._fractions(tmp_path, dger, patamar, 20)

        assert [d.code for d in found] == []
        assert len(fractions) == 32
        for k in range(12):
            assert fractions[20 + k] == fractions[8 + k]

    def test_a_study_month_without_a_duration_ignores_rows_after_the_transition(
        self, tmp_path
    ) -> None:
        dger = _make_dger_mock(ano_inicio=2024, num_anos=3, num_anos_pos=1)
        march_2025 = 14
        patamar = self._per_stage_durations(
            dger, [stage for stage in range(36) if stage != march_2025]
        )

        with dx.collect() as found:
            fractions = self._fractions(tmp_path, dger, patamar, 20)

        assert fractions[march_2025] == pytest.approx((1 / 3, 1 / 3, 1 / 3))
        assert [d.code for d in found] == ["patamar-duration-missing"]

    def test_added_post_study_months_ignore_durations_listed_past_the_decks_end(
        self, tmp_path
    ) -> None:
        dger = _make_dger_mock(ano_inicio=2024, num_anos=3, num_anos_pos=1)
        patamar = self._per_stage_durations(dger, range(60))

        fractions = self._fractions(tmp_path, dger, patamar, post_study_months=24)

        assert len(fractions) == 60
        assert fractions[36][0] == pytest.approx(0.1 + 36 / 1000)
        assert fractions[48:60] == fractions[36:48]

    @staticmethod
    def _with_post_study_durations(patamar: MagicMock) -> MagicMock:
        """Adds the year-9999 rows of the deck's post-study: 0.5, 0.3, 0.2 in every month."""
        post_study = pd.DataFrame(
            [
                {
                    "data": datetime.datetime(POST_STUDY_YEAR, month, 1),
                    "patamar": block,
                    "valor": value,
                }
                for month in range(1, 13)
                for block, value in enumerate((0.5, 0.3, 0.2), start=1)
            ]
        )
        patamar.duracao_mensal_patamares = pd.concat(
            [patamar.duracao_mensal_patamares, post_study], ignore_index=True
        )
        return patamar

    @pytest.mark.parametrize(
        "post_study_months",
        [pytest.param(6, id="below-the-deck"), pytest.param(24, id="above-the-deck")],
    )
    def test_post_study_durations_are_kept_when_only_the_post_study_length_changes(
        self, tmp_path, post_study_months
    ) -> None:
        dger = _make_dger_mock(ano_inicio=2024, num_anos=3, num_anos_pos=1)
        patamar = self._with_post_study_durations(
            self._per_stage_durations(dger, range(36))
        )

        fractions = self._fractions(
            tmp_path, dger, patamar, post_study_months=post_study_months
        )

        assert len(fractions) == 36 + post_study_months
        assert fractions[35][0] == pytest.approx(0.1 + 35 / 1000)
        for stage in range(36, 36 + post_study_months):
            assert fractions[stage] == pytest.approx((0.5, 0.3, 0.2))

    def test_a_shortened_study_ignores_the_post_study_durations(self, tmp_path) -> None:
        dger = _make_dger_mock(ano_inicio=2024, num_anos=3, num_anos_pos=1)
        march_2025 = 14
        patamar = self._with_post_study_durations(
            self._per_stage_durations(
                dger, [stage for stage in range(36) if stage != march_2025]
            )
        )

        with dx.collect() as found:
            fractions = self._fractions(tmp_path, dger, patamar, 20)

        assert fractions[march_2025] == pytest.approx((1 / 3, 1 / 3, 1 / 3))
        assert [d.code for d in found] == ["patamar-duration-missing"]


class TestConvertStagesPreStudy:
    def test_pre_study_stages_generated(self, tmp_path) -> None:
        dger = _make_dger_mock(
            mes_inicio=1, ano_inicio=2020, num_anos=5, num_anos_pre=1
        )
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        pre = result.get("pre_study_stages", [])
        assert len(pre) == 12

    def test_pre_study_ids_are_negative(self, tmp_path) -> None:
        dger = _make_dger_mock(
            mes_inicio=1, ano_inicio=2020, num_anos=5, num_anos_pre=1
        )
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        pre = result["pre_study_stages"]
        assert all(s["id"] < 0 for s in pre)
        ids = [s["id"] for s in pre]
        assert ids == list(range(-12, 0))

    def test_no_pre_study_key_when_zero(self, tmp_path) -> None:
        dger = _make_dger_mock(num_anos_pre=0)
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(case, _make_id_map_hydros([]))
        assert "pre_study_stages" not in result


# ---------------------------------------------------------------------------
# Tests: convert_config
# ---------------------------------------------------------------------------


class TestConvertConfig:
    def test_forward_passes(self, tmp_path) -> None:
        dger = _make_dger_mock(num_forwards=20)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["training"]["selection"] == {
            "method": "sampled",
            "forward_passes": 20,
        }

    def test_inflow_non_negativity_is_truncation(self, tmp_path) -> None:
        # Pinned literally: NEWAVE's handling, whatever novomodelo's default is.
        case = make_case(tmp_path, dger=_make_dger_mock())

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["modeling"]["inflow_non_negativity"] == {"method": "truncation"}

    @pytest.mark.parametrize(
        ("tipo_execucao", "tipo_simulacao_final", "reamostragem"),
        [(1, 1, 0), (1, 1, 1), (1, 0, 0), (0, 1, 1)],
    )
    def test_stochastic_deck_selects_the_lognormal_inflow_residual(
        self, tmp_path, tipo_execucao: int, tipo_simulacao_final: int, reamostragem: int
    ) -> None:
        dger = _make_dger_mock(
            tipo_execucao=tipo_execucao,
            tipo_simulacao_final=tipo_simulacao_final,
            considera_reamostragem_cenarios=reamostragem,
        )
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        with dx.collect() as found:
            result = convert_config(case)

        assert result["modeling"]["inflow_residual"] == {"distribution": "lognormal_3p"}
        assert "par-residual-lognormal-unavailable" not in {d.code for d in found}

    def test_deterministic_deck_omits_the_inflow_residual_without_a_finding(
        self, tmp_path
    ) -> None:
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            num_forwards=1,
            num_aberturas=1,
        )
        mock_shist = MagicMock()
        mock_shist.varredura = 0
        mock_shist.anos_inicio_simulacoes = [1983]
        mock_shist.ano_inicio_varredura = 1932
        case = make_case(tmp_path, dger=dger, shist=mock_shist)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        with dx.collect() as found:
            result = convert_config(case)

        assert "inflow_residual" not in result["modeling"]
        assert "par-residual-lognormal-unavailable" not in {d.code for d in found}

    def test_training_then_historical_final_simulation_keeps_the_normal_noise_and_warns(
        self, tmp_path
    ) -> None:
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            num_forwards=2,
            num_aberturas=1,
        )
        mock_shist = MagicMock()
        mock_shist.varredura = 0
        mock_shist.anos_inicio_simulacoes = [1983]
        mock_shist.ano_inicio_varredura = 1932
        case = make_case(tmp_path, dger=dger, shist=mock_shist)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        with dx.collect() as found:
            result = convert_config(case)

        assert "inflow_residual" not in result["modeling"]
        warnings = [d for d in found if d.code == "par-residual-lognormal-unavailable"]
        assert [d.severity for d in warnings] == [Severity.WARNING]

    def test_simulation_only_run_on_the_history_omits_the_residual_without_a_finding(
        self, tmp_path
    ) -> None:
        dger = _make_dger_mock(
            tipo_execucao=0,
            tipo_simulacao_final=2,
            num_forwards=2,
            num_aberturas=1,
        )
        mock_shist = MagicMock()
        mock_shist.varredura = 0
        mock_shist.anos_inicio_simulacoes = [1983]
        mock_shist.ano_inicio_varredura = 1932
        case = make_case(tmp_path, dger=dger, shist=mock_shist)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        with dx.collect() as found:
            result = convert_config(case)

        assert "inflow_residual" not in result["modeling"]
        assert "par-residual-lognormal-unavailable" not in {d.code for d in found}

    def test_iteration_limit(self, tmp_path) -> None:
        dger = _make_dger_mock(num_max_iteracoes=200)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        rules = result["training"]["stopping_rules"]
        assert len(rules) == 1
        assert rules[0]["type"] == "iteration_limit"
        assert rules[0]["limit"] == 200

    def test_backward_scheduler_by_node_five_blocks(self, tmp_path) -> None:
        # block_size is ceil(num_aberturas / 5): 20 openings give 5 blocks of 4.
        dger = _make_dger_mock(num_aberturas=20)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        scheduler = result["training"]["parallelism"]["backward_scheduler"]
        assert scheduler == {"method": "by_node", "block_size": 4}

    def test_backward_scheduler_block_size_rounds_up(self, tmp_path) -> None:
        # A count that 5 does not divide rounds up: ceil(21 / 5) == 5.
        dger = _make_dger_mock(num_aberturas=21)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        scheduler = result["training"]["parallelism"]["backward_scheduler"]
        assert scheduler["block_size"] == 5

    def test_backward_scheduler_single_opening(self, tmp_path) -> None:
        # A single backward opening yields block_size 1 (the schema minimum).
        dger = _make_dger_mock(num_aberturas=1)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        scheduler = result["training"]["parallelism"]["backward_scheduler"]
        assert scheduler["block_size"] == 1

    def test_simulation_enabled_default(self, tmp_path) -> None:
        dger = _make_dger_mock(tipo_execucao=1, tipo_simulacao_final=1)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["simulation"]["enabled"] is True

    def test_simulation_uses_the_cuts_active_when_training_ended(
        self, tmp_path
    ) -> None:
        dger = _make_dger_mock(
            selecao_de_cortes_forward=1, selecao_de_cortes_backward=1
        )
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["simulation"]["cut_set"] == "active"

    @pytest.mark.parametrize(
        ("janela", "reported"), [(1, True), (0, False), (None, False)]
    )
    def test_the_cut_window_is_reported_and_changes_no_cut_setting(
        self, tmp_path, janela: int | None, reported: bool
    ) -> None:
        dger = _make_dger_mock(janela_de_cortes=janela)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        with dx.collect() as found:
            result = convert_config(case)

        assert ("cut-window-not-converted" in {d.code for d in found}) is reported
        assert result["simulation"]["cut_set"] == "active"

    def test_num_scenarios_from_num_series(self, tmp_path) -> None:
        dger = _make_dger_mock(num_series=500)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["simulation"]["selection"] == {
            "method": "sampled",
            "num_scenarios": 500,
        }

    # -- impressao_estados_geracao_cortes / exports.states --

    def test_export_states_true_when_flag_zero(self, tmp_path) -> None:
        dger = _make_dger_mock(impressao_estados_geracao_cortes=0)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["exports"]["states"] is True

    def test_export_states_false_when_flag_nonzero(self, tmp_path) -> None:
        dger = _make_dger_mock(impressao_estados_geracao_cortes=1)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["exports"]["states"] is False

    def test_export_states_false_when_flag_absent(self, tmp_path) -> None:
        dger = _make_dger_mock(impressao_estados_geracao_cortes=None)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["exports"]["states"] is False

    # -- tipo_execucao / training.enabled --

    def test_tipo_execucao_1_enables_training(self, tmp_path) -> None:
        dger = _make_dger_mock(tipo_execucao=1)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert (
            "enabled" not in result["training"]
            or result["training"].get("enabled") is not False
        )

    def test_tipo_execucao_0_disables_training(self, tmp_path) -> None:
        dger = _make_dger_mock(tipo_execucao=0, tipo_simulacao_final=1)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["training"]["enabled"] is False
        assert result["simulation"]["enabled"] is True

    # -- tipo_simulacao_final / simulation --

    def test_tipo_simulacao_final_0_disables_simulation(self, tmp_path) -> None:
        dger = _make_dger_mock(tipo_execucao=1, tipo_simulacao_final=0)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["simulation"]["enabled"] is False

    def test_simulation_reamostragem_1_out_of_sample(self, tmp_path) -> None:
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=1,
            considera_reamostragem_cenarios=1,
        )
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["simulation"]["enabled"] is True
        src = result["simulation"]["scenario_source"]
        assert src["seed"] == 42
        assert src["inflow"]["scheme"] == "out_of_sample"
        assert "historical_years" not in src

    def test_simulation_reamostragem_0_in_sample(self, tmp_path) -> None:
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=1,
            considera_reamostragem_cenarios=0,
        )
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["simulation"]["enabled"] is True
        src = result["simulation"]["scenario_source"]
        assert src["seed"] == 42
        assert src["inflow"]["scheme"] == "in_sample"

    def test_tipo_simulacao_final_2_overrides_reamostragem(self, tmp_path) -> None:
        """tipo_simulacao_final=2 forces historical even when reamostragem=1."""
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            considera_reamostragem_cenarios=1,
            ano_inicial_historico=1931,
            ano_inicio=2026,
        )
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["simulation"]["enabled"] is True
        src = result["simulation"]["scenario_source"]
        assert src["seed"] == 42
        assert src["inflow"]["scheme"] == "historical"
        assert src["historical_years"] == {"from": 1932, "to": 2025}

    def test_tipo_simulacao_final_2_without_reamostragem(self, tmp_path) -> None:
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            considera_reamostragem_cenarios=0,
            ano_inicial_historico=1931,
            ano_inicio=2026,
        )
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        src = result["simulation"]["scenario_source"]
        assert src["seed"] == 42
        assert src["inflow"]["scheme"] == "historical"
        assert src["historical_years"] == {"from": 1932, "to": 2025}

    # -- Deterministic mode (1 fwd × 1 abertura × historical × varredura=0 × 1 year) --

    def test_deterministic_mode_mirrors_training_to_simulation(self, tmp_path) -> None:
        """When all five deterministic conditions hold, training reuses the
        simulation's single-year historical scenario_source."""
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            num_forwards=1,
            num_aberturas=1,
        )

        mock_shist = MagicMock()
        mock_shist.varredura = 0
        mock_shist.anos_inicio_simulacoes = [1983]
        mock_shist.ano_inicio_varredura = 1932
        case = make_case(tmp_path, dger=dger, shist=mock_shist)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        src = result["training"]["scenario_source"]
        assert src["inflow"]["scheme"] == "historical"
        assert src["historical_years"] == [1983]
        # Simulation side stays consistent.
        assert result["simulation"]["scenario_source"]["historical_years"] == [1983]
        assert result["simulation"]["selection"] == {"method": "replay"}
        # Deterministic mode also forces estimation.max_order = 0 (workaround
        # for novomodelo's SDDP negative-gap regression when lag-state is present)
        # and pins order_selection to "pacf" to avoid the residual annual
        # coupling that survives even with max_order = 0.
        assert result["estimation"]["max_order"] == 0
        assert result["estimation"]["order_selection"] == "pacf"

    def test_non_deterministic_mode_preserves_estimation_max_order(
        self, tmp_path
    ) -> None:
        """Non-deterministic conversions keep the configured PAR order — the
        max_order override is gated by deterministic mode only.
        """
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            num_forwards=2,  # breaks deterministic mode
            num_aberturas=1,
            ordem_maxima_parp=4,
            consideracao_media_anual_afluencias=0,  # → "pacf"
        )
        mock_shist = MagicMock()
        mock_shist.varredura = 0
        mock_shist.anos_inicio_simulacoes = [1983]
        mock_shist.ano_inicio_varredura = 1932
        case = make_case(tmp_path, dger=dger, shist=mock_shist)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["estimation"]["max_order"] == 4
        assert result["estimation"]["order_selection"] == "pacf"

    def test_deterministic_mode_disabled_when_num_forwards_gt_1(self, tmp_path) -> None:
        """Any one condition false → deterministic mode off; training keeps
        its standard (or absent) scenario_source."""
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            num_forwards=2,  # not 1
            num_aberturas=1,
            considera_reamostragem_cenarios=0,
        )
        mock_shist = MagicMock()
        mock_shist.varredura = 0
        mock_shist.anos_inicio_simulacoes = [1983]
        mock_shist.ano_inicio_varredura = 1932
        case = make_case(tmp_path, dger=dger, shist=mock_shist)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        # With no reamostragem and not deterministic, training has no
        # scenario_source — novomodelo defaults apply.
        assert "scenario_source" not in result["training"]

    def test_deterministic_mode_disabled_when_multiple_historical_years(
        self, tmp_path
    ) -> None:
        """Two-year historical list violates the single-year requirement →
        deterministic mode off."""
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            num_forwards=1,
            num_aberturas=1,
        )
        mock_shist = MagicMock()
        mock_shist.varredura = 0
        mock_shist.anos_inicio_simulacoes = [1983, 1990]
        mock_shist.ano_inicio_varredura = 1932
        case = make_case(tmp_path, dger=dger, shist=mock_shist)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert "scenario_source" not in result["training"]

    def test_deterministic_mode_stages_get_historical_residuals(self, tmp_path) -> None:
        """Every stage in the deterministic case is tagged with
        sampling_method=historical_residuals."""
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            num_forwards=1,
            num_aberturas=1,
            mes_inicio=1,
            ano_inicio=2024,
            num_anos=2,
            num_anos_pos=0,
        )
        mock_shist = MagicMock()
        mock_shist.varredura = 0
        mock_shist.anos_inicio_simulacoes = [1983]
        mock_shist.ano_inicio_varredura = 1932
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, shist=mock_shist, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(
            case,
            NewaveIdMap(subsystem_ids=[1], hydro_codes=[], thermal_codes=[]),
        )
        for stage in result["stages"]:
            assert stage["sampling_method"] == "historical_residuals"

    def test_non_deterministic_mode_stages_omit_sampling_method(self, tmp_path) -> None:
        """Without deterministic mode, sampling_method is omitted so novomodelo
        applies its default (saa)."""
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=1,
            num_forwards=20,  # not deterministic
            mes_inicio=1,
            ano_inicio=2024,
            num_anos=2,
            num_anos_pos=0,
        )
        patamar = _make_patamar_mock_single()
        case = make_case(tmp_path, dger=dger, patamar=patamar)

        from novomodelo_bridge.newave.converters.temporal import convert_stages

        result = convert_stages(
            case,
            NewaveIdMap(subsystem_ids=[1], hydro_codes=[], thermal_codes=[]),
        )
        for stage in result["stages"]:
            assert "sampling_method" not in stage

    # -- Cut selection (selecao_de_cortes_forward / _backward) --

    def test_cut_selection_both_flags_one_enables(self, tmp_path) -> None:
        dger = _make_dger_mock(
            selecao_de_cortes_forward=1, selecao_de_cortes_backward=1
        )
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        cs = result["training"]["cut_selection"]
        assert cs["selection"]["method"] == "level1"
        assert cs["selection"]["check_frequency"] == 1
        assert cs["selection"]["lookback_iterations"] == 10
        assert cs["row_activity_tolerance"] == 1e-6
        assert "enabled" not in cs

    def test_cut_selection_only_forward_enables(self, tmp_path) -> None:
        dger = _make_dger_mock(
            selecao_de_cortes_forward=1, selecao_de_cortes_backward=0
        )
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        cs = result["training"]["cut_selection"]
        assert cs["selection"]["method"] == "level1"
        assert cs["selection"]["check_frequency"] == 1
        assert cs["selection"]["lookback_iterations"] == 10
        assert cs["row_activity_tolerance"] == 1e-6
        assert "enabled" not in cs

    def test_cut_selection_only_backward_enables(self, tmp_path) -> None:
        dger = _make_dger_mock(
            selecao_de_cortes_forward=0, selecao_de_cortes_backward=1
        )
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        cs = result["training"]["cut_selection"]
        assert cs["selection"]["method"] == "level1"
        assert cs["selection"]["check_frequency"] == 1
        assert cs["selection"]["lookback_iterations"] == 10
        assert cs["row_activity_tolerance"] == 1e-6
        assert "enabled" not in cs

    def test_cut_selection_both_zero_disables(self, tmp_path) -> None:
        dger = _make_dger_mock(
            selecao_de_cortes_forward=0, selecao_de_cortes_backward=0
        )
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        cs = result["training"]["cut_selection"]
        assert "selection" not in cs
        assert cs["row_activity_tolerance"] == 1e-6

    def test_cut_selection_none_treated_as_zero(self, tmp_path) -> None:
        """When the dger.dat field is absent (None), treat as 0 so the
        union rule still applies: both None → disabled."""
        dger = _make_dger_mock()
        dger.selecao_de_cortes_forward = None
        dger.selecao_de_cortes_backward = None
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        cs = result["training"]["cut_selection"]
        assert "selection" not in cs
        assert cs["row_activity_tolerance"] == 1e-6

    # -- Shist-driven historical_years (tipo_simulacao_final == 2) --

    def test_shist_varredura_0_emits_explicit_list(self, tmp_path) -> None:
        """shist.varredura=0 → historical_years is the explicit list from
        anos_inicio_simulacoes."""
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            ano_inicio=2024,
            num_anos=3,
            num_anos_pos=3,
        )

        mock_shist = MagicMock()
        mock_shist.varredura = 0
        mock_shist.anos_inicio_simulacoes = [1983, 1985, 1990]
        mock_shist.ano_inicio_varredura = 1932
        case = make_case(tmp_path, dger=dger, shist=mock_shist)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        src = result["simulation"]["scenario_source"]
        assert src["inflow"]["scheme"] == "historical"
        assert src["historical_years"] == [1983, 1985, 1990]

    def test_shist_varredura_1_emits_range_with_horizon_aware_end(
        self, tmp_path
    ) -> None:
        """shist.varredura=1 → historical_years is a range from
        ano_inicio_varredura to ano_inicio_estudo - (num_anos + num_anos_pos),
        the most recent year for which the scenario still fits in history."""
        # Horizon = 3 study + 3 post-study = 6 years.  Latest valid start year
        # = 2024 - 6 = 2018.
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            ano_inicio=2024,
            num_anos=3,
            num_anos_pos=3,
        )

        mock_shist = MagicMock()
        mock_shist.varredura = 1
        mock_shist.ano_inicio_varredura = 1932
        mock_shist.anos_inicio_simulacoes = []
        case = make_case(tmp_path, dger=dger, shist=mock_shist)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        src = result["simulation"]["scenario_source"]
        assert src["inflow"]["scheme"] == "historical"
        assert src["historical_years"] == {"from": 1932, "to": 2018}

    @pytest.mark.parametrize(("study_months", "range_to"), [(None, 2018), (12, 2019)])
    def test_shist_range_follows_the_study_months(
        self, tmp_path, study_months, range_to
    ) -> None:
        """shist.varredura=1 → the range ends ano_inicio_estudo minus the
        calendar years the converted horizon touches, so a shortened study
        reaches a later start year."""
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            mes_inicio=8,
            ano_inicio=2024,
            num_anos=3,
            num_anos_pos=3,
        )

        mock_shist = MagicMock()
        mock_shist.varredura = 1
        mock_shist.ano_inicio_varredura = 1932
        mock_shist.anos_inicio_simulacoes = []
        case = make_case(
            tmp_path,
            dger=dger,
            shist=mock_shist,
            horizon=study_horizon(dger, study_months=study_months),
        )

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        src = result["simulation"]["scenario_source"]
        assert src["historical_years"] == {"from": 1932, "to": range_to}

    @pytest.mark.parametrize(
        ("post_study_months", "range_to"),
        [
            pytest.param(None, 2018, id="deck"),
            pytest.param(0, 2021, id="q-zero"),
            pytest.param(6, 2020, id="q-part-year-less"),
            pytest.param(42, 2017, id="q-part-year-more"),
            pytest.param(60, 2016, id="q-added"),
        ],
    )
    def test_shist_range_follows_the_post_study_months(
        self, tmp_path, post_study_months, range_to
    ) -> None:
        """shist.varredura=1 → the range ends ano_inicio_estudo minus the
        calendar years the stages touch, a part of a year counting as one."""
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            mes_inicio=8,
            ano_inicio=2024,
            num_anos=3,
            num_anos_pos=3,
        )

        mock_shist = MagicMock()
        mock_shist.varredura = 1
        mock_shist.ano_inicio_varredura = 1932
        mock_shist.anos_inicio_simulacoes = []
        case = make_case(
            tmp_path,
            dger=dger,
            shist=mock_shist,
            horizon=study_horizon(dger, post_study_months=post_study_months),
        )

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        src = result["simulation"]["scenario_source"]
        assert src["historical_years"] == {"from": 1932, "to": range_to}

    def test_shist_varredura_1_range_collapse_clamps(self, tmp_path) -> None:
        """When the horizon is wider than the gap between ano_inicio_varredura
        and ano_inicio_estudo, the range collapses to a single year — clamp
        ``to=from`` so novomodelo still accepts the config."""
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            ano_inicio=2024,
            num_anos=100,
            num_anos_pos=0,
        )

        mock_shist = MagicMock()
        mock_shist.varredura = 1
        mock_shist.ano_inicio_varredura = 1932
        mock_shist.anos_inicio_simulacoes = []
        case = make_case(tmp_path, dger=dger, shist=mock_shist)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        with dx.collect() as found:
            result = convert_config(case)
        src = result["simulation"]["scenario_source"]
        assert src["historical_years"] == {"from": 1932, "to": 1932}
        assert [d.code for d in found] == [
            "shist-range-collapsed",
            "par-residual-lognormal-unavailable",
        ]

    def test_shist_empty_start_year_list_simulates_the_year_before_the_study(
        self, tmp_path
    ) -> None:
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            ano_inicio=2026,
        )
        mock_shist = MagicMock()
        mock_shist.varredura = 0
        mock_shist.anos_inicio_simulacoes = []
        case = make_case(tmp_path, dger=dger, shist=mock_shist)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        with dx.collect() as found:
            result = convert_config(case)
        src = result["simulation"]["scenario_source"]
        assert src["historical_years"] == [2025]
        assert [d.code for d in found] == [
            "shist-start-years-empty",
            "par-residual-lognormal-unavailable",
        ]

    def test_shist_absent_falls_back_to_dger_history_range(self, tmp_path) -> None:
        """When shist.dat is not in NewaveFiles, the historical years default to
        ano_inicial_historico+1 .. ano_inicio_estudo-1."""
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=2,
            considera_reamostragem_cenarios=0,
            ano_inicial_historico=1931,
            ano_inicio=2026,
        )
        case = make_case(tmp_path, dger=dger)  # shist absent

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        src = result["simulation"]["scenario_source"]
        assert src["historical_years"] == {"from": 1932, "to": 2025}

    @pytest.mark.parametrize("tipo_execucao", [0, 1])
    def test_historical_simulation_replays_each_listed_start_year_once(
        self, tmp_path, tipo_execucao: int
    ) -> None:
        dger = _make_dger_mock(
            tipo_execucao=tipo_execucao,
            tipo_simulacao_final=2,
            num_series=2000,
            ano_inicio=2024,
            num_anos=3,
            num_anos_pos=3,
        )

        mock_shist = MagicMock()
        mock_shist.varredura = 0
        mock_shist.anos_inicio_simulacoes = [1983, 1985, 1990]
        mock_shist.ano_inicio_varredura = 1932
        case = make_case(tmp_path, dger=dger, shist=mock_shist)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        simulation = convert_config(case)["simulation"]
        assert simulation["selection"] == {"method": "replay"}
        assert simulation["scenario_source"]["historical_years"] == [1983, 1985, 1990]

    def test_non_historical_simulation_samples_num_series_sinteticas(
        self, tmp_path
    ) -> None:
        dger = _make_dger_mock(
            tipo_execucao=1,
            tipo_simulacao_final=1,  # out_of_sample
            num_series=2000,
        )
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["simulation"]["selection"] == {
            "method": "sampled",
            "num_scenarios": 2000,
        }

    # -- considera_reamostragem_cenarios / training.scenario_source --

    def test_reamostragem_adds_training_scenario_source(self, tmp_path) -> None:
        dger = _make_dger_mock(tipo_execucao=1, considera_reamostragem_cenarios=1)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        src = result["training"]["scenario_source"]
        assert src["seed"] == 42
        assert src["inflow"]["scheme"] == "out_of_sample"

    def test_no_reamostragem_no_training_scenario_source(self, tmp_path) -> None:
        dger = _make_dger_mock(tipo_execucao=1, considera_reamostragem_cenarios=0)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert "scenario_source" not in result["training"]

    def test_reamostragem_ignored_when_training_disabled(self, tmp_path) -> None:
        dger = _make_dger_mock(
            tipo_execucao=0,
            considera_reamostragem_cenarios=1,
            tipo_simulacao_final=1,
        )
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["training"]["enabled"] is False
        assert "scenario_source" not in result["training"]

    # -- consideracao_media_anual_afluencias / estimation.order_selection --

    def test_order_selection_omitted_when_field_absent(self, tmp_path) -> None:
        """Old the source model files lacking the field → omit order_selection (novomodelo
        default)."""
        dger = _make_dger_mock(consideracao_media_anual_afluencias=None)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert "order_selection" not in result["estimation"]

    def test_order_selection_pacf_when_zero(self, tmp_path) -> None:
        """consideracao_media_anual_afluencias=0 → classical PAR(p) → 'pacf'."""
        dger = _make_dger_mock(consideracao_media_anual_afluencias=0)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["estimation"]["order_selection"] == "pacf"

    def test_order_selection_pacf_annual_when_three(self, tmp_path) -> None:
        """consideracao_media_anual_afluencias=3 (exact PAR(p)-A) → 'pacf_annual'."""
        dger = _make_dger_mock(consideracao_media_anual_afluencias=3)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        result = convert_config(case)
        assert result["estimation"]["order_selection"] == "pacf_annual"

    def test_order_selection_pacf_annual_when_one_or_two(self, tmp_path) -> None:
        """Approximate PAR(p)-A variants (1, 2) also map to 'pacf_annual'."""
        from novomodelo_bridge.newave.converters.temporal import convert_config

        for value in (1, 2):
            dger = _make_dger_mock(consideracao_media_anual_afluencias=value)
            case = make_case(tmp_path, dger=dger)
            with dx.collect() as found:
                result = convert_config(case)
            assert result["estimation"]["order_selection"] == "pacf_annual"
            assert [d.code for d in found] == ["par-annual-variant-approximated"]

    def test_order_selection_unknown_option_fits_option_three(self, tmp_path) -> None:
        dger = _make_dger_mock(consideracao_media_anual_afluencias=7)
        case = make_case(tmp_path, dger=dger)

        from novomodelo_bridge.newave.converters.temporal import convert_config

        with dx.collect() as found:
            result = convert_config(case)
        assert result["estimation"]["order_selection"] == "pacf_annual"
        assert [d.code for d in found] == ["par-annual-option-unknown"]


# ---------------------------------------------------------------------------
# Tests: convert_history_years
# ---------------------------------------------------------------------------


def _fit_window_confhd(rows: Sequence[tuple[int, str, int | None, int | None]]):
    confhd = MagicMock()
    confhd.usinas = pd.DataFrame(
        rows,
        columns=[
            "codigo_usina",
            "nome_usina",
            "ano_inicio_historico",
            "ano_fim_historico",
        ],
    )
    return confhd


def _history(first_year: int, last_year: int) -> pa.Table:
    starts = [
        datetime.date(y, m, 1)
        for y in range(first_year, last_year + 1)
        for m in (1, 12)
    ]
    return pa.table({"start_date": pa.array(starts, type=pa.date32())})


def _history_until_october(last_year: int) -> pa.Table:
    """January 1931 through October of *last_year*: a study starting in November."""
    starts = [
        *_history(1931, last_year - 1).column("start_date").to_pylist(),
        *(datetime.date(last_year, m, 1) for m in range(1, 11)),
    ]
    return pa.table({"start_date": pa.array(starts, type=pa.date32())})


class TestConvertHistoryYears:
    def _convert(
        self,
        tmp_path: Path,
        rows: Sequence[tuple[int, str, int | None, int | None]],
        history: pa.Table,
        codes: list[int] | None = None,
    ) -> dict[str, int] | None:
        from novomodelo_bridge.newave.converters.temporal import convert_history_years

        case = make_case(tmp_path, confhd=_fit_window_confhd(rows))
        id_map = _make_id_map_hydros(codes or [row[0] for row in rows])
        return convert_history_years(case, id_map, history)

    def test_one_window_for_every_plant_becomes_the_range(self, tmp_path) -> None:
        rows = [(6, "FURNAS", 1931, 2024), (8, "ESTREITO", 1931, 2024)]

        with dx.collect() as found:
            years = self._convert(tmp_path, rows, _history(1931, 2025))

        assert years == {"from": 1931, "to": 2024}
        assert found == []

    def test_plants_left_out_of_the_case_do_not_count(self, tmp_path) -> None:
        rows = [(6, "FURNAS", 1931, 2024), (99, "NOVA", 1950, 2020)]

        years = self._convert(tmp_path, rows, _history(1931, 2025), codes=[6])

        assert years == {"from": 1931, "to": 2024}

    def test_different_windows_refuse_the_deck_naming_the_other_plants(
        self, tmp_path
    ) -> None:
        rows = [
            (6, "FURNAS", 1931, 2024),
            (8, "ESTREITO", 1931, 2024),
            (12, "PEIXOTO  ", 1931, 2022),
        ]

        with pytest.raises(UnsupportedSourceError) as raised:
            self._convert(tmp_path, rows, _history(1931, 2025))

        assert str(raised.value) == (
            "confhd.dat gives the converted plants different fit windows: "
            "1931-2024 for 2 plants; 1931-2022 for PEIXOTO. The case fits the "
            "inflow model on one window for every plant, so give them all the "
            "same INIC.HIST and FIM HIST."
        )
        assert raised.value.field == "INIC.HIST/FIM HIST"

    def test_a_window_beyond_the_history_refuses_the_deck(self, tmp_path) -> None:
        rows = [(6, "FURNAS", 1931, 2025)]

        with pytest.raises(FieldParseError, match="covers the full years 1931-2024"):
            self._convert(tmp_path, rows, _history(1931, 2024))

    def test_a_window_into_the_partial_study_year_refuses_the_deck(
        self, tmp_path
    ) -> None:
        rows = [(6, "FURNAS", 1931, 2026)]

        with pytest.raises(FieldParseError, match="covers the full years 1931-2025"):
            self._convert(tmp_path, rows, _history_until_october(2026))

    def test_a_window_ending_on_the_last_full_year_is_kept(self, tmp_path) -> None:
        rows = [(6, "FURNAS", 1931, 2025)]

        years = self._convert(tmp_path, rows, _history_until_october(2026))

        assert years == {"from": 1931, "to": 2025}

    def test_a_window_before_the_history_refuses_the_deck(self, tmp_path) -> None:
        rows = [(6, "FURNAS", 1930, 2024)]

        with pytest.raises(FieldParseError, match="fits the inflow model on 1930-2024"):
            self._convert(tmp_path, rows, _history(1931, 2025))

    def test_an_inverted_window_refuses_the_deck(self, tmp_path) -> None:
        rows = [(6, "FURNAS", 2024, 1931)]

        with pytest.raises(FieldParseError, match="ends before it starts"):
            self._convert(tmp_path, rows, _history(1931, 2025))

    def test_a_blank_year_fits_on_the_whole_history_and_warns(self, tmp_path) -> None:
        rows = [(6, "FURNAS", 1931, 2024), (8, "ESTREITO", None, 2024)]

        with dx.collect() as found:
            years = self._convert(tmp_path, rows, _history(1931, 2025))

        assert years is None
        [diag] = found
        assert diag.code == "hydro-fit-window-blank"
        assert diag.severity is Severity.WARNING
        assert "1931-2025" in diag.summary
        assert diag.table is not None
        assert diag.table.rows == [[8, "ESTREITO", "", "2024"]]

    def test_an_empty_history_gives_no_range(self, tmp_path) -> None:
        rows = [(6, "FURNAS", 1931, 2024)]
        empty = pa.table({"start_date": pa.array([], type=pa.date32())})

        assert self._convert(tmp_path, rows, empty) is None


# ---------------------------------------------------------------------------
# Tests: convert_load_stats
# ---------------------------------------------------------------------------


def _make_sistema_mock(
    subsystem_codes: list[int],
    num_months: int = 12,
    start_year: int = 2020,
    start_month: int = 1,
) -> MagicMock:
    """Build a synthetic Sistema mock with load data."""
    rows = []
    rng = np.random.default_rng(7)
    year, month = start_year, start_month
    for _ in range(num_months):
        for code in subsystem_codes:
            rows.append(
                {
                    "codigo_submercado": code,
                    "data": datetime.datetime(year, month, 1),
                    "valor": float(rng.uniform(1000.0, 5000.0)),
                }
            )
        month += 1
        if month > 12:
            month = 1
            year += 1
    df = pd.DataFrame(rows)
    mock = MagicMock()
    mock.mercado_energia = df
    return mock


def _make_load_stats_dger_mock(
    *,
    mes_inicio: int = 1,
    ano_inicio: int = 2020,
    num_anos: int = 5,
    num_anos_pos: int = 0,
) -> MagicMock:
    """Minimal Dger mock for convert_load_stats tests."""
    dger = MagicMock()
    dger.mes_inicio_estudo = mes_inicio
    dger.ano_inicio_estudo = ano_inicio
    dger.num_anos_estudo = num_anos
    dger.num_anos_pos_estudo = num_anos_pos
    return dger


class TestConvertLoadStats:
    def test_returns_pyarrow_table(self, tmp_path) -> None:
        case = make_case(
            tmp_path,
            sistema=_make_sistema_mock(subsystem_codes=[1, 2, 3, 4], num_months=60),
            dger=_make_load_stats_dger_mock(num_anos=5),
        )
        id_map = _make_id_map_buses([1, 2, 3, 4])

        from novomodelo_bridge.newave.converters.stochastic import convert_load_stats

        result = convert_load_stats(case, id_map, additional={})
        assert isinstance(result, pa.Table)

    def test_schema_columns(self, tmp_path) -> None:
        case = make_case(
            tmp_path,
            sistema=_make_sistema_mock(subsystem_codes=[1, 2], num_months=12),
            dger=_make_load_stats_dger_mock(num_anos=1),
        )
        id_map = _make_id_map_buses([1, 2])

        from novomodelo_bridge.newave.converters.stochastic import convert_load_stats

        result = convert_load_stats(case, id_map, additional={})
        assert result.column_names == ["bus_id", "stage_id", "mean_mw", "std_mw"]

    def test_column_types(self, tmp_path) -> None:
        case = make_case(
            tmp_path,
            sistema=_make_sistema_mock(subsystem_codes=[1, 2], num_months=12),
            dger=_make_load_stats_dger_mock(num_anos=1),
        )
        id_map = _make_id_map_buses([1, 2])

        from novomodelo_bridge.newave.converters.stochastic import convert_load_stats

        result = convert_load_stats(case, id_map, additional={})
        assert result.schema.field("bus_id").type == pa.int32()
        assert result.schema.field("stage_id").type == pa.int32()
        assert result.schema.field("mean_mw").type == pa.float64()
        assert result.schema.field("std_mw").type == pa.float64()

    def test_row_count_four_subsystems_60_months(self, tmp_path) -> None:
        case = make_case(
            tmp_path,
            sistema=_make_sistema_mock(subsystem_codes=[1, 2, 3, 4], num_months=60),
            dger=_make_load_stats_dger_mock(num_anos=5),
        )
        id_map = _make_id_map_buses([1, 2, 3, 4])

        from novomodelo_bridge.newave.converters.stochastic import convert_load_stats

        result = convert_load_stats(case, id_map, additional={})
        assert result.num_rows == 4 * 60

    def test_std_mw_all_zeros(self, tmp_path) -> None:
        case = make_case(
            tmp_path,
            sistema=_make_sistema_mock(subsystem_codes=[1, 2, 3, 4], num_months=60),
            dger=_make_load_stats_dger_mock(num_anos=5),
        )
        id_map = _make_id_map_buses([1, 2, 3, 4])

        from novomodelo_bridge.newave.converters.stochastic import convert_load_stats

        result = convert_load_stats(case, id_map, additional={})
        std_vals = result.column("std_mw").to_pylist()
        assert all(v == 0.0 for v in std_vals)

    def test_stage_ids_per_bus_sequential(self, tmp_path) -> None:
        case = make_case(
            tmp_path,
            sistema=_make_sistema_mock(subsystem_codes=[1, 2], num_months=12),
            dger=_make_load_stats_dger_mock(num_anos=1),
        )
        id_map = _make_id_map_buses([1, 2])

        from novomodelo_bridge.newave.converters.stochastic import convert_load_stats

        result = convert_load_stats(case, id_map, additional={})
        df = result.to_pydict()
        for bus_id in [0, 1]:
            stages = [
                sid for bid, sid in zip(df["bus_id"], df["stage_id"]) if bid == bus_id
            ]
            assert stages == list(range(12))

    def test_mean_mw_values_match_source(self, tmp_path) -> None:
        """mean_mw values must equal the raw 'valor' from mercado_energia."""
        # Deterministic load: 2 subsystems, 2 months.
        rows = [
            {
                "codigo_submercado": 1,
                "data": datetime.datetime(2020, 1, 1),
                "valor": 3000.0,
            },
            {
                "codigo_submercado": 1,
                "data": datetime.datetime(2020, 2, 1),
                "valor": 2800.0,
            },
            {
                "codigo_submercado": 2,
                "data": datetime.datetime(2020, 1, 1),
                "valor": 1500.0,
            },
            {
                "codigo_submercado": 2,
                "data": datetime.datetime(2020, 2, 1),
                "valor": 1600.0,
            },
        ]
        mock = MagicMock()
        mock.mercado_energia = pd.DataFrame(rows)
        # 1 year study so stage 0=Jan, stage 1=Feb.
        case = make_case(
            tmp_path,
            sistema=mock,
            dger=_make_load_stats_dger_mock(num_anos=1),
        )
        id_map = _make_id_map_buses([1, 2])

        from novomodelo_bridge.newave.converters.stochastic import convert_load_stats

        result = convert_load_stats(case, id_map, additional={})
        df = result.to_pydict()

        # Bus 0 (subsystem 1), stage 0 -> 3000.0; stage 1 -> 2800.0.
        bus0_means = [m for bid, m in zip(df["bus_id"], df["mean_mw"]) if bid == 0]
        assert bus0_means[0] == pytest.approx(3000.0)
        assert bus0_means[1] == pytest.approx(2800.0)

    @staticmethod
    def _market_and_additional_load_means(
        tmp_path, mock_cadic_cls, study_months: int | None
    ) -> list[float]:
        from novomodelo_bridge.newave.converters.stochastic import (
            cadic_totals,
            convert_load_stats,
            read_cadic_records,
        )

        market = [
            {
                "codigo_submercado": 1,
                "data": datetime.datetime(2024 + stage // 12, stage % 12 + 1, 1),
                "valor": 100.0 + stage,
            }
            for stage in range(36)
        ] + [
            {
                "codigo_submercado": 1,
                "data": datetime.datetime(9999, month, 1),
                "valor": 500.0,
            }
            for month in range(1, 13)
        ]
        sistema = MagicMock()
        sistema.mercado_energia = pd.DataFrame(market)
        mock_cadic_cls.read.return_value = _make_cadic_mock(
            [
                {
                    "codigo_submercado": 1,
                    "nome_submercado": "SE",
                    "razao": "X",
                    "data": datetime.datetime(year, month, 1),
                    "valor": value,
                }
                for year, month, value in [(2025, 3, 7.0)]
                + [(9999, month, 9.0) for month in range(1, 13)]
            ]
        )
        dger = _make_load_stats_dger_mock(ano_inicio=2024, num_anos=3, num_anos_pos=1)
        case = make_case(
            make_nw_files(tmp_path, c_adic=tmp_path / "c_adic.dat"),
            sistema=sistema,
            dger=dger,
            horizon=study_horizon(dger, study_months=study_months),
        )
        return convert_load_stats(
            case,
            _make_id_map_buses([1]),
            additional=cadic_totals(read_cadic_records(case)),
        ).to_pydict()["mean_mw"]

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_shortened_post_study_repeats_the_window(
        self, mock_cadic_cls, tmp_path
    ) -> None:
        means = self._market_and_additional_load_means(tmp_path, mock_cadic_cls, 20)

        assert means[:20] == [
            pytest.approx(100 + stage + (7.0 if stage == 14 else 0.0))
            for stage in range(20)
        ]
        assert means[20:] == [
            pytest.approx(100 + 8 + k + (7.0 if k == 6 else 0.0)) for k in range(12)
        ]
        assert not {500.0, 509.0} & set(means)

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_shortened_post_study_ignores_pos(self, mock_cadic_cls, tmp_path) -> None:
        deck = self._market_and_additional_load_means(tmp_path, mock_cadic_cls, None)

        assert deck[36:] == [pytest.approx(509.0)] * 12

        shortened = self._market_and_additional_load_means(tmp_path, mock_cadic_cls, 35)

        assert shortened[35:] == [pytest.approx(100 + 23 + k) for k in range(12)]
        assert 509.0 not in shortened


def _make_cadic_mock(rows: list[dict]) -> MagicMock:
    """Build a Cadic mock whose ``cargas`` matches inewave's schema."""
    mock = MagicMock()
    mock.cargas = pd.DataFrame(rows) if rows else None
    return mock


def _cadic_row(sub: int, razao: str, year: int, month: int, value: float) -> dict:
    return {
        "codigo_submercado": sub,
        "nome_submercado": "SE",
        "razao": razao,
        "data": datetime.datetime(year, month, 1),
        "valor": value,
    }


def _razoes_summed_in_file_order(
    cargas: pd.DataFrame,
) -> dict[tuple[int, int, int], float]:
    """Reference total: every razão of a (subsystem, year, month) summed from
    0.0 in the order of the file's rows, NaN rows skipped."""
    result: dict[tuple[int, int, int], float] = {}
    for _, row in cargas.iterrows():
        value = row["valor"]
        if pd.isna(value):
            continue
        dt = row["data"]
        key = (int(row["codigo_submercado"]), int(dt.year), int(dt.month))
        result[key] = result.get(key, 0.0) + float(value)
    return result


class TestParseCadical:
    """``parse_cadical`` keeps inewave's ``Cadic.cargas`` apart by razão."""

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_keys_records_by_subsystem_razao_year_month(
        self, mock_cadic_cls, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.stochastic import parse_cadical

        # Two razões for (sub 1, 2024-01) stay apart; sub 2 and POS (year 9999) distinct.
        mock_cadic_cls.read.return_value = _make_cadic_mock(
            [
                {
                    "codigo_submercado": 1,
                    "nome_submercado": "SE",
                    "razao": "SMALL PLANTS",
                    "data": datetime.datetime(2024, 1, 1),
                    "valor": 10.0,
                },
                {
                    "codigo_submercado": 1,
                    "nome_submercado": "SE",
                    "razao": "OTHER",
                    "data": datetime.datetime(2024, 1, 1),
                    "valor": 2.5,
                },
                {
                    "codigo_submercado": 2,
                    "nome_submercado": "S",
                    "razao": "SMALL PLANTS",
                    "data": datetime.datetime(2024, 1, 1),
                    "valor": 7.0,
                },
                {
                    "codigo_submercado": 1,
                    "nome_submercado": "SE",
                    "razao": "SMALL PLANTS",
                    "data": datetime.datetime(9999, 6, 1),  # POS sentinel
                    "valor": 4.0,
                },
            ]
        )
        result = parse_cadical(tmp_path / "c_adic.dat")
        assert result == {
            (1, "SMALL PLANTS", 2024, 1): 10.0,
            (1, "OTHER", 2024, 1): 2.5,
            (2, "SMALL PLANTS", 2024, 1): 7.0,
            (1, "SMALL PLANTS", 9999, 6): 4.0,
        }
        assert list(result) == [
            (1, "SMALL PLANTS", 2024, 1),
            (1, "OTHER", 2024, 1),
            (2, "SMALL PLANTS", 2024, 1),
            (1, "SMALL PLANTS", 9999, 6),
        ]

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_two_razoes_in_one_month_are_two_records_with_stripped_names(
        self, mock_cadic_cls, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.stochastic import parse_cadical

        mock_cadic_cls.read.return_value = _make_cadic_mock(
            [
                _cadic_row(1, "MMGD SE   ", 2024, 3, 4.0),
                _cadic_row(1, "CONS.ITAIPU", 2024, 3, 18.0),
            ]
        )

        assert parse_cadical(tmp_path / "c_adic.dat") == {
            (1, "MMGD SE", 2024, 3): 4.0,
            (1, "CONS.ITAIPU", 2024, 3): 18.0,
        }

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_a_repeated_record_key_sums_in_file_order(
        self, mock_cadic_cls, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.stochastic import parse_cadical

        mock_cadic_cls.read.return_value = _make_cadic_mock(
            [
                _cadic_row(1, "MMGD SE", 2024, 3, 0.1),
                _cadic_row(1, "OTHER", 2024, 3, 5.0),
                _cadic_row(1, "MMGD SE", 2024, 3, 0.2),
            ]
        )

        result = parse_cadical(tmp_path / "c_adic.dat")

        assert result == {
            (1, "MMGD SE", 2024, 3): 0.1 + 0.2,
            (1, "OTHER", 2024, 3): 5.0,
        }
        assert list(result) == [(1, "MMGD SE", 2024, 3), (1, "OTHER", 2024, 3)]

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_skips_nan_values(self, mock_cadic_cls, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.stochastic import parse_cadical

        mock_cadic_cls.read.return_value = _make_cadic_mock(
            [
                {
                    "codigo_submercado": 1,
                    "nome_submercado": "SE",
                    "razao": "X",
                    "data": datetime.datetime(2024, 3, 1),
                    "valor": float("nan"),
                },
            ]
        )
        assert parse_cadical(tmp_path / "c_adic.dat") == {}

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_empty_cargas_returns_empty(self, mock_cadic_cls, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.stochastic import parse_cadical

        mock_cadic_cls.read.return_value = _make_cadic_mock([])  # cargas is None
        assert parse_cadical(tmp_path / "c_adic.dat") == {}

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_cadic_additions_reach_load(self, mock_cadic_cls, tmp_path) -> None:
        """C_ADIC must-take energy is added to the per-(subsystem, stage) load."""
        from novomodelo_bridge.newave.converters.stochastic import (
            cadic_totals,
            convert_load_stats,
            read_cadic_records,
        )

        rows = [
            {
                "codigo_submercado": 1,
                "data": datetime.datetime(2024, month, 1),
                "valor": 1000.0,
            }
            for month in (1, 2)
        ]
        mock = MagicMock()
        mock.mercado_energia = pd.DataFrame(rows)
        mock_cadic_cls.read.return_value = _make_cadic_mock(
            [
                {
                    "codigo_submercado": 1,
                    "nome_submercado": "SE",
                    "razao": "SMALL",
                    "data": datetime.datetime(2024, 1, 1),
                    "valor": 50.0,
                },
            ]
        )
        id_map = _make_id_map_buses([1])
        case = make_case(
            make_nw_files(tmp_path, c_adic=tmp_path / "c_adic.dat"),
            sistema=mock,
            dger=_make_load_stats_dger_mock(ano_inicio=2024, num_anos=1),
        )

        df = convert_load_stats(
            case, id_map, additional=cadic_totals(read_cadic_records(case))
        ).to_pydict()
        bus0 = [m for bid, m in zip(df["bus_id"], df["mean_mw"]) if bid == 0]
        assert bus0[0] == pytest.approx(1050.0)  # Jan load + C_ADIC
        assert bus0[1] == pytest.approx(1000.0)  # Feb load, no C_ADIC


_CADIC_FIXTURE = (
    Path(__file__).parent.parent / "fixtures" / "newave_results" / "c_adic.dat"
)


class TestCadicTotals:
    """``cadic_totals`` adds the razões of each (subsystem, year, month) in file
    order, from 0.0."""

    def test_totals_of_the_fixture_equal_the_razao_sum_bit_for_bit(self) -> None:
        from inewave.newave import Cadic

        from novomodelo_bridge.newave.converters.stochastic import (
            cadic_totals,
            parse_cadical,
        )

        cargas = Cadic.read(str(_CADIC_FIXTURE)).cargas
        assert cargas is not None
        expected = _razoes_summed_in_file_order(cargas)

        totals = cadic_totals(parse_cadical(_CADIC_FIXTURE))

        assert totals == expected
        assert list(totals) == list(expected)

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_totals_follow_file_order_where_the_float_sum_depends_on_it(
        self, mock_cadic_cls, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.stochastic import (
            cadic_totals,
            parse_cadical,
        )

        # (0.1 + 0.2) + 0.3 is 0.6000000000000001; 0.1 + (0.2 + 0.3) is 0.6.
        rows = [
            _cadic_row(1, "A", 2024, 1, 0.1),
            _cadic_row(2, "A", 2024, 1, 7.0),
            _cadic_row(1, "B", 2024, 1, 0.2),
            _cadic_row(1, "C", 2024, 1, 0.3),
            _cadic_row(1, "A", 9999, 6, 4.0),
        ]
        mock_cadic_cls.read.return_value = _make_cadic_mock(rows)
        expected = _razoes_summed_in_file_order(pd.DataFrame(rows))
        assert expected[(1, 2024, 1)] == 0.1 + 0.2 + 0.3 != 0.1 + (0.2 + 0.3)

        totals = cadic_totals(parse_cadical(tmp_path / "c_adic.dat"))

        assert totals == expected
        assert list(totals) == [(1, 2024, 1), (2, 2024, 1), (1, 9999, 6)]

    def test_no_records_total_nothing(self) -> None:
        from novomodelo_bridge.newave.converters.stochastic import cadic_totals

        assert cadic_totals({}) == {}


def _cadic_case(
    tmp_path: Path,
    *,
    subsystems: Sequence[int] = (1,),
    study_months: int | None = None,
):
    """A three-year study from 2024 with one post-study year, a market of
    ``100 + stage`` MW in the study and 500 MW in the post-study of each of
    *subsystems*, and a ``c_adic.dat`` for the mocked ``Cadic`` to answer."""
    market = [
        {
            "codigo_submercado": sub,
            "data": datetime.datetime(2024 + stage // 12, stage % 12 + 1, 1),
            "valor": 100.0 + stage,
        }
        for sub in subsystems
        for stage in range(36)
    ] + [
        {
            "codigo_submercado": sub,
            "data": datetime.datetime(POST_STUDY_YEAR, month, 1),
            "valor": 500.0,
        }
        for sub in subsystems
        for month in range(1, 13)
    ]
    sistema = MagicMock()
    sistema.mercado_energia = pd.DataFrame(market)
    dger = _make_load_stats_dger_mock(ano_inicio=2024, num_anos=3, num_anos_pos=1)
    return make_case(
        make_nw_files(tmp_path, c_adic=tmp_path / "c_adic.dat"),
        sistema=sistema,
        dger=dger,
        horizon=study_horizon(dger, study_months=study_months),
    )


class TestReadCadicRecords:
    """``read_cadic_records`` gives ``parse_cadical``'s records and refuses a
    negative one."""

    def test_a_deck_without_c_adic_has_no_records(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.stochastic import read_cadic_records

        assert read_cadic_records(make_case(tmp_path)) == {}

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_the_records_are_the_files(self, mock_cadic_cls, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.stochastic import (
            parse_cadical,
            read_cadic_records,
        )

        mock_cadic_cls.read.return_value = _make_cadic_mock(
            [
                _cadic_row(1, "ANDE", 2024, 1, 5.0),
                _cadic_row(1, "MMGD SE", 2024, 1, 0.0),
                _cadic_row(2, "ANDE", 9999, 6, 4.0),
            ]
        )
        case = _cadic_case(tmp_path)

        records = read_cadic_records(case)

        assert records == parse_cadical(tmp_path / "c_adic.dat")
        assert list(records) == [
            (1, "ANDE", 2024, 1),
            (1, "MMGD SE", 2024, 1),
            (2, "ANDE", 9999, 6),
        ]

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_switched_off_cadic_is_never_read(self, mock_cadic_cls, tmp_path) -> None:
        """``CONS. CARGA ADICIONAL = 0`` leaves a present c_adic.dat unread, with
        one INFO diagnostic naming the switch."""
        from novomodelo_bridge.newave.converters.stochastic import read_cadic_records

        case = _cadic_case(tmp_path)
        case.dger.considera_carga_adicional = 0

        with dx.collect() as collected:
            records = read_cadic_records(case)

        mock_cadic_cls.read.assert_not_called()
        assert records == {}
        assert [d.code for d in collected] == ["dger-switch-off"]
        assert "c_adic.dat" in collected[0].title

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_unreadable_file_is_reported_and_has_no_records(
        self, mock_cadic_cls, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.stochastic import read_cadic_records

        mock_cadic_cls.read.side_effect = ValueError("bad record")
        case = _cadic_case(tmp_path)

        with dx.collect() as found:
            records = read_cadic_records(case)

        assert records == {}
        assert [d.code for d in found] == ["c-adic-unreadable"]

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_a_negative_record_is_refused_naming_it(
        self, mock_cadic_cls, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.stochastic import read_cadic_records

        mock_cadic_cls.read.return_value = _make_cadic_mock(
            [
                _cadic_row(1, "ANDE", 2024, 1, 5.0),
                _cadic_row(2, "MMGD SUL", 2025, 3, -4.5),
            ]
        )
        case = _cadic_case(tmp_path)

        with dx.collect() as found, pytest.raises(UnsupportedSourceError) as refused:
            read_cadic_records(case)

        message = str(refused.value)
        assert '"MMGD SUL"' in message
        assert "subsystem 2" in message
        assert "2025-03" in message
        assert "-4.5" in message
        assert refused.value.path == str(tmp_path / "c_adic.dat")
        assert [d.code for d in found] == []

    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_a_negative_post_study_record_says_post_study(
        self, mock_cadic_cls, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.stochastic import read_cadic_records

        mock_cadic_cls.read.return_value = _make_cadic_mock(
            [_cadic_row(1, "ANDE", POST_STUDY_YEAR, 7, -1.0)]
        )

        with pytest.raises(UnsupportedSourceError, match="post-study month 7"):
            read_cadic_records(_cadic_case(tmp_path))


class TestCadicLoadEntries:
    """``cadic_load_entries`` gives each razão of each subsystem its own load."""

    @staticmethod
    def _entries(tmp_path, rows, *, subsystems=(1,), buses=(1,), study_months=None):
        from novomodelo_bridge.newave.converters.stochastic import (
            cadic_load_entries,
            parse_cadical,
        )

        with patch("novomodelo_bridge.newave.converters.stochastic.Cadic") as cadic:
            cadic.read.return_value = _make_cadic_mock(rows)
            records = parse_cadical(tmp_path / "c_adic.dat")
        case = _cadic_case(tmp_path, subsystems=subsystems, study_months=study_months)
        return cadic_load_entries(
            case, _make_id_map_buses(list(buses)), records, _PROFILE
        )

    def test_each_razao_of_each_subsystem_is_a_load_with_its_id_and_name(
        self, tmp_path
    ) -> None:
        entries = self._entries(
            tmp_path,
            [
                _cadic_row(1, "ANDE", 2024, 1, 5.0),
                _cadic_row(1, "ANDE", 2024, 3, 7.0),
                _cadic_row(1, "CONS.ITAIPU", 2024, 2, 18.0),
                _cadic_row(2, "ANDE", 2024, 1, 2.0),
                _cadic_row(2, "BOA VISTA", 2024, 1, 3.0),
            ],
            subsystems=(1, 2),
            buses=(1, 2),
        )

        assert [(e.id, e.name, e.bus_id) for e in entries] == [
            (100, "ANDE", 0),
            (200, "CONS.ITAIPU", 0),
            (101, "ANDE", 1),
            (301, "BOA VISTA", 1),
        ]
        ande, itaipu, ande_south, _ = entries
        assert dict(ande.values) == {
            stage: {0: 5.0, 2: 7.0}.get(stage, 0.0) for stage in range(48)
        }
        assert dict(itaipu.values) == {
            stage: {1: 18.0}.get(stage, 0.0) for stage in range(48)
        }
        assert ande_south.values[0] == 2.0

    def test_a_razao_with_surrounding_blanks_is_named_without_them(
        self, tmp_path
    ) -> None:
        [entry] = self._entries(tmp_path, [_cadic_row(1, "  ANDE ", 2024, 1, 5.0)])

        assert (entry.id, entry.name) == (100, "ANDE")

    def test_every_mmgd_razao_is_the_mmgd_code(self, tmp_path) -> None:
        [south, southeast] = self._entries(
            tmp_path,
            [
                _cadic_row(2, "MMGD SUL", 2024, 1, 1.0),
                _cadic_row(1, "MMGD SE", 2024, 1, 4.0),
            ],
            subsystems=(1, 2),
            buses=(1, 2),
        )

        assert [(e.id, e.name, e.bus_id) for e in (south, southeast)] == [
            (401, "MMGD SUL", 1),
            (400, "MMGD SE", 0),
        ]

    def test_the_post_study_takes_the_9999_records(self, tmp_path) -> None:
        [entry] = self._entries(
            tmp_path,
            [_cadic_row(1, "ANDE", 2025, 3, 7.0)]
            + [_cadic_row(1, "ANDE", POST_STUDY_YEAR, m, 9.0) for m in range(1, 13)],
        )

        assert [entry.values[stage] for stage in range(48)] == [
            7.0 if stage == 14 else 9.0 if stage >= 36 else 0.0 for stage in range(48)
        ]

    def test_a_shortened_study_repeats_its_last_twelve_stages_in_the_post_study(
        self, tmp_path
    ) -> None:
        [entry] = self._entries(
            tmp_path,
            [_cadic_row(1, "ANDE", 2025, 3, 7.0)]
            + [_cadic_row(1, "ANDE", POST_STUDY_YEAR, m, 9.0) for m in range(1, 13)],
            study_months=20,
        )

        assert [entry.values[stage] for stage in range(32)] == [
            7.0 if stage in (14, 26) else 0.0 for stage in range(32)
        ]

    def test_the_load_has_the_profile_of_its_bus(self, tmp_path) -> None:
        ande, mmgd = self._entries(
            tmp_path,
            [
                _cadic_row(1, "ANDE", 2024, 1, 5.0),
                _cadic_row(2, "MMGD SUL", 2024, 1, 1.0),
            ],
            subsystems=(1, 2),
            buses=(1, 2),
        )

        assert dict(ande.block_factors) == {0: [0.9, 1.1]}
        assert dict(mmgd.block_factors) == {}

    def test_a_subsystem_without_a_bus_or_a_market_has_no_loads(self, tmp_path) -> None:
        entries = self._entries(
            tmp_path,
            [
                _cadic_row(1, "ANDE", 2024, 1, 5.0),
                _cadic_row(2, "ANDE", 2024, 1, 5.0),
                _cadic_row(9, "ANDE", 2024, 1, 5.0),
            ],
            subsystems=(1, 9),
            buses=(1, 2),
        )

        assert [e.id for e in entries] == [100]

    def test_no_records_give_no_loads_and_leave_the_market_unread(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.stochastic import cadic_load_entries

        case = make_case(tmp_path)

        assert cadic_load_entries(case, _make_id_map_buses([1]), {}, _PROFILE) == []

    def test_a_razao_without_a_load_code_is_refused(self, tmp_path) -> None:
        with pytest.raises(UnsupportedSourceError, match='"PCH SUL" has no load code'):
            self._entries(tmp_path, [_cadic_row(1, "PCH SUL", 2024, 1, 5.0)])

    def test_two_razoes_with_one_load_id_in_a_subsystem_are_refused(
        self, tmp_path
    ) -> None:
        with pytest.raises(UnsupportedSourceError) as refused:
            self._entries(
                tmp_path,
                [
                    _cadic_row(1, "MMGD SE", 2024, 1, 4.0),
                    _cadic_row(1, "MMGD SUL", 2024, 1, 1.0),
                ],
            )

        message = str(refused.value)
        assert '"MMGD SE"' in message
        assert '"MMGD SUL"' in message
        assert "400" in message
        assert refused.value.path == str(tmp_path / "c_adic.dat")


_PROFILE = [
    {
        "bus_id": 0,
        "stage_id": 0,
        "block_factors": [
            {"block_id": 1, "factor": 1.1},
            {"block_id": 0, "factor": 0.9},
        ],
    }
]


def _load_stats_before_the_split(
    case, subsystems: Sequence[int], cadical_lookup: dict[tuple[int, int, int], float]
) -> pa.Table:
    """``convert_load_stats`` as it was when it added the ``c_adic.dat`` totals
    itself, with *cadical_lookup* in place of the file; every subsystem of
    *subsystems* has a market and a bus."""
    horizon = case.horizon
    columns: dict[str, list] = {
        "bus_id": [],
        "stage_id": [],
        "mean_mw": [],
        "std_mw": [],
    }
    for sub_int, group in case.sistema.mercado_energia.groupby(
        "codigo_submercado", sort=True
    ):
        sub_int = int(sub_int)
        study_values: dict[tuple[int, int], float] = {}
        pos_values: dict[int, float] = {}
        for _, row in group.iterrows():
            dt = row["data"]
            if dt.year == POST_STUDY_YEAR:
                pos_values[dt.month] = float(row["valor"])
            else:
                study_values[(dt.year, dt.month)] = float(row["valor"])

        y, m = horizon.start_year, horizon.start_month
        for stage_id in range(horizon.total_stages):
            if horizon.is_post_study(stage_id):
                if horizon.is_shortened:
                    source = horizon.post_study_source_stage(stage_id, seasonalize=True)
                    source_year, source_month = horizon.year_month(source)
                    val = study_values.get(
                        (source_year, source_month), 0.0
                    ) + cadical_lookup.get((sub_int, source_year, source_month), 0.0)
                else:
                    val = pos_values.get(m)
                    if val is None:
                        val = study_values.get(
                            (horizon.start_year + horizon.num_anos - 1, m), 0.0
                        )
                    val += cadical_lookup.get((sub_int, POST_STUDY_YEAR, m), 0.0)
            else:
                val = study_values.get((y, m), 0.0)
                val += cadical_lookup.get((sub_int, y, m), 0.0)
            columns["bus_id"].append(subsystems.index(sub_int))
            columns["stage_id"].append(stage_id)
            columns["mean_mw"].append(val)
            columns["std_mw"].append(0.0)
            m += 1
            if m > 12:
                m = 1
                y += 1
    return pa.table(
        {
            "bus_id": pa.array(columns["bus_id"], type=pa.int32()),
            "stage_id": pa.array(columns["stage_id"], type=pa.int32()),
            "mean_mw": pa.array(columns["mean_mw"], type=pa.float64()),
            "std_mw": pa.array(columns["std_mw"], type=pa.float64()),
        }
    )


class TestLoadStatsOfTheWholeBus:
    """The market plus the totals of the records is the table ``convert_load_stats``
    gave when it read ``c_adic.dat`` itself; the market alone is the own load."""

    @staticmethod
    def _tables(case, subsystems):
        from novomodelo_bridge.newave.converters.stochastic import (
            cadic_totals,
            convert_load_stats,
            read_cadic_records,
        )

        id_map = _make_id_map_buses(list(subsystems))
        totals = cadic_totals(read_cadic_records(case))
        return (
            convert_load_stats(case, id_map, additional={}),
            convert_load_stats(case, id_map, additional=totals),
            totals,
        )

    @pytest.mark.parametrize("study_months", [None, 20, 35])
    @patch("novomodelo_bridge.newave.converters.stochastic.Cadic")
    def test_total_table_equals_the_table_the_function_gave_before(
        self, mock_cadic_cls, tmp_path, study_months
    ) -> None:
        # (0.1 + 0.2) + 0.3 is 0.6000000000000001; 0.1 + (0.2 + 0.3) is 0.6.
        mock_cadic_cls.read.return_value = _make_cadic_mock(
            [
                _cadic_row(1, "ANDE", 2024, 1, 0.1),
                _cadic_row(2, "ANDE", 2024, 1, 3.0),
                _cadic_row(1, "CONS.ITAIPU", 2024, 1, 0.2),
                _cadic_row(1, "MMGD SE", 2024, 1, 0.3),
                _cadic_row(1, "ANDE", 2025, 3, 7.0),
                *(
                    _cadic_row(1, "MMGD SE", POST_STUDY_YEAR, m, 9.1)
                    for m in range(1, 13)
                ),
                *(_cadic_row(2, "ANDE", POST_STUDY_YEAR, m, 2.2) for m in range(1, 13)),
            ]
        )
        case = _cadic_case(tmp_path, subsystems=(1, 2), study_months=study_months)

        own, total, totals = self._tables(case, (1, 2))

        assert totals[(1, 2024, 1)] == 0.1 + 0.2 + 0.3
        assert total.equals(_load_stats_before_the_split(case, [1, 2], totals))
        assert own.equals(_load_stats_before_the_split(case, [1, 2], {}))
        assert not own.equals(total)

    def test_total_table_equals_the_table_for_the_fixture_file(self, tmp_path) -> None:
        case = make_case(
            make_nw_files(tmp_path, c_adic=_CADIC_FIXTURE),
            sistema=_make_sistema_mock([1], num_months=12, start_year=2021),
            dger=_make_load_stats_dger_mock(
                ano_inicio=2021, num_anos=1, num_anos_pos=1
            ),
        )

        own, total, totals = self._tables(case, (1,))

        assert totals == {(1, 2021, month): 18.0 for month in range(7, 13)}
        assert total.equals(_load_stats_before_the_split(case, [1], totals))
        assert own.equals(_load_stats_before_the_split(case, [1], {}))

    def test_own_load_is_the_market_alone(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.stochastic import convert_load_stats

        case = _cadic_case(tmp_path)

        own = convert_load_stats(case, _make_id_map_buses([1]), additional={})

        assert (
            own.column("mean_mw").to_pylist()
            == [100.0 + stage for stage in range(36)] + [500.0] * 12
        )


class TestLoadFactorsWithoutBlockFactors:
    """A deck whose patamar file carries no block load factors."""

    _ID_MAP = NewaveIdMap(subsystem_ids=[1], hydro_codes=[], thermal_codes=[])

    def _convert(self, tmp_path, num_blocks: int) -> dict:
        from novomodelo_bridge.newave.converters.stochastic import convert_load_factors

        patamar = MagicMock(numero_patamares=num_blocks, carga_patamares=None)
        case = make_case(
            make_nw_files(tmp_path, patamar=tmp_path / "patamar.eas"),
            patamar=patamar,
            dger=_make_dger_mock(),
        )
        return convert_load_factors(case, self._ID_MAP)

    def test_single_block_needs_no_factors_and_is_not_reported(self, tmp_path) -> None:
        with dx.collect() as found:
            result = self._convert(tmp_path, 1)

        assert result["load_factors"] == []
        assert found == []

    def test_multi_block_without_factors_names_the_deck_file(self, tmp_path) -> None:
        with dx.collect() as found:
            result = self._convert(tmp_path, 3)

        assert result["load_factors"] == []
        [diagnostic] = found
        assert diagnostic.code == "patamar-load-factors-missing"
        assert diagnostic.summary.startswith("patamar.eas declares 3 load blocks")

    def test_factors_of_an_undeclared_subsystem_are_reported(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.stochastic import convert_load_factors

        patamar = MagicMock(
            numero_patamares=2,
            carga_patamares=pd.DataFrame(
                [
                    {
                        "codigo_submercado": sub,
                        "data": datetime.datetime(2020, 1, 1),
                        "patamar": block,
                        "valor": 1.0,
                    }
                    for sub in (1, 9)
                    for block in (1, 2)
                ]
            ),
        )
        case = make_case(tmp_path, patamar=patamar, dger=_make_dger_mock(num_anos=1))

        with dx.collect() as found:
            result = convert_load_factors(case, self._ID_MAP)

        assert {f["bus_id"] for f in result["load_factors"]} == {0}
        [undeclared] = found
        assert undeclared.code == "load-factor-subsystem-undeclared"
        assert undeclared.table is not None
        assert undeclared.table.rows == [[9]]


class TestLoadFactorsOnShortenedHorizon:
    """A study shortened to N stages repeats the 12 stages before N, never a later year or POS."""

    _ID_MAP = NewaveIdMap(subsystem_ids=[1], hydro_codes=[], thermal_codes=[])
    _DGER = _make_dger_mock(ano_inicio=2024, num_anos=3, num_anos_pos=1)
    _DGER_TWO_POS_YEARS = _make_dger_mock(ano_inicio=2024, num_anos=3, num_anos_pos=2)

    def _block_0_factors(
        self,
        tmp_path,
        study_months: int | None,
        *,
        pos_factor: float | None = None,
        post_study_months: int | None = None,
        dger: MagicMock = _DGER,
        listed_stages: int = 36,
    ) -> dict[int, float]:
        from novomodelo_bridge.newave.converters.stochastic import convert_load_factors

        rows = [
            {
                "codigo_submercado": 1,
                "data": datetime.datetime(2024 + stage // 12, stage % 12 + 1, 1),
                "patamar": 1,
                "valor": 1 + stage / 100,
            }
            for stage in range(listed_stages)
        ]
        if pos_factor is not None:
            rows += [
                {
                    "codigo_submercado": 1,
                    "data": datetime.datetime(9999, month, 1),
                    "patamar": 1,
                    "valor": pos_factor,
                }
                for month in range(1, 13)
            ]
        patamar = MagicMock(numero_patamares=1, carga_patamares=pd.DataFrame(rows))
        case = make_case(
            tmp_path,
            patamar=patamar,
            dger=dger,
            horizon=study_horizon(
                dger, study_months=study_months, post_study_months=post_study_months
            ),
        )
        result = convert_load_factors(case, self._ID_MAP)
        return {
            entry["stage_id"]: entry["block_factors"][0]["factor"]
            for entry in result["load_factors"]
        }

    def test_post_study_repeats_the_window(self, tmp_path) -> None:
        horizon = study_horizon(self._DGER, study_months=20)

        factors = self._block_0_factors(tmp_path, 20)

        assert len(factors) == 32
        for stage in range(20):
            assert factors[stage] == pytest.approx(1 + stage / 100)
        for stage in range(20, 32):
            source = horizon.post_study_source_stage(stage, seasonalize=True)
            assert source is not None
            assert factors[stage] == pytest.approx(1 + source / 100)

    def test_pos_is_read_only_at_the_deck_length(self, tmp_path) -> None:
        deck = self._block_0_factors(tmp_path, None, pos_factor=2.0)

        assert [deck[stage] for stage in range(36, 48)] == [pytest.approx(2.0)] * 12

        horizon = study_horizon(self._DGER, study_months=35)
        shortened = self._block_0_factors(tmp_path, 35, pos_factor=2.0)

        assert len(shortened) == 47
        for stage in range(35, 47):
            source = horizon.post_study_source_stage(stage, seasonalize=True)
            assert source is not None
            assert shortened[stage] == pytest.approx(1 + source / 100)
        assert 2.0 not in shortened.values()

    def test_post_study_ignores_factors_listed_in_the_cut_months(
        self, tmp_path
    ) -> None:
        factors = self._block_0_factors(
            tmp_path,
            None,
            post_study_months=12,
            dger=self._DGER_TWO_POS_YEARS,
            listed_stages=60,
        )

        assert len(factors) == 48
        for stage in range(36, 48):
            assert factors[stage] == pytest.approx(1 + stage / 100)
        assert set(factors.values()).isdisjoint(1 + s / 100 for s in range(48, 60))

    @pytest.mark.parametrize(
        ("post_study_months", "latest_year_first_stage"),
        [
            pytest.param(24, 48, id="deck-post-study"),
            pytest.param(12, 36, id="one-year-less"),
        ],
    )
    def test_post_study_factors_follow_the_post_study_gate(
        self, tmp_path, post_study_months, latest_year_first_stage
    ) -> None:
        deck_options = {"dger": self._DGER_TWO_POS_YEARS, "listed_stages": 60}

        deck = self._block_0_factors(tmp_path, None, **deck_options)
        factors = self._block_0_factors(
            tmp_path, None, post_study_months=post_study_months, **deck_options
        )

        assert len(factors) == 36 + post_study_months
        for stage in range(36):
            assert factors[stage] == pytest.approx(1 + stage / 100)
        for stage in range(36, 36 + post_study_months):
            source = latest_year_first_stage + (stage - 36) % 12
            assert factors[stage] == pytest.approx(1 + source / 100)
        if post_study_months == 24:
            assert factors == deck

    @pytest.mark.parametrize(
        "post_study_months",
        [pytest.param(6, id="below-the-deck"), pytest.param(24, id="above-the-deck")],
    )
    def test_post_study_factors_are_kept_when_only_the_post_study_length_changes(
        self, tmp_path, post_study_months
    ) -> None:
        factors = self._block_0_factors(
            tmp_path, None, pos_factor=2.0, post_study_months=post_study_months
        )

        assert len(factors) == 36 + post_study_months
        assert factors[35] == pytest.approx(1 + 35 / 100)
        for stage in range(36, 36 + post_study_months):
            assert factors[stage] == pytest.approx(2.0)


class TestLoadInputFindings:
    """Load and inflow inputs the converters cannot use are reported."""

    _ID_MAP = NewaveIdMap(subsystem_ids=[1], hydro_codes=[], thermal_codes=[])

    @staticmethod
    def _sistema(*subsystems: int) -> MagicMock:
        sistema = MagicMock()
        sistema.mercado_energia = pd.DataFrame(
            [
                {
                    "codigo_submercado": sub,
                    "data": datetime.datetime(2024, month, 1),
                    "valor": 1000.0,
                }
                for sub in subsystems
                for month in (1, 2)
            ]
        )
        return sistema

    def test_energy_market_of_an_undeclared_subsystem(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.stochastic import convert_load_stats

        case = make_case(
            tmp_path,
            sistema=self._sistema(1, 9),
            dger=_make_load_stats_dger_mock(ano_inicio=2024, num_anos=1),
        )

        with dx.collect() as found:
            df = convert_load_stats(case, self._ID_MAP, additional={}).to_pydict()

        assert set(df["bus_id"]) == {0}
        [undeclared] = found
        assert undeclared.code == "load-subsystem-undeclared"
        assert undeclared.table is not None
        assert undeclared.table.rows == [[9]]
